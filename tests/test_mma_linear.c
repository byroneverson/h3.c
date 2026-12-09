// Register-streaming simdgroup MMA dense linear dispatch test (the
// Apple7/8 F16 and Apple8/9 BF16 paths in h3_gpu_linear).
//
// Synthetic shapes at the dispatch gate that hit both tiles:
// rows=4096, K=32, N=128 -> m64n128 (checked against a CPU fp32
// reference); rows=4096, K=4096, N=256 -> m32n256 (checked against
// MPSGraph via the H3_DISABLE_MMA_LINEAR toggle). All input values are
// exact in the element dtype (small integer multiples of powers of
// two); the CPU reference accumulates in fp32. On gated machines the
// test also asserts the MMA dispatch counter actually advanced (F16:
// family 7-8, BF16: family 8-9); elsewhere the gate correctly falls
// through to MPSGraph/the naive shader, the output checks still hold,
// and the counter assertions are skipped. No fixture needed — runs
// unconditionally under make test.
#include "h3_gpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fail(const char *message) {
    fprintf(stderr, "FAIL tests/test_mma_linear.c: %s\n", message);
    exit(1);
}

static void require(int condition, const char *message) {
    if (!condition) fail(message);
}

static void require_gpu(h3_gpu *gpu, int condition, const char *operation) {
    if (condition) return;
    fprintf(stderr, "FAIL tests/test_mma_linear.c: %s: %s\n", operation,
            h3_gpu_error(gpu));
    exit(1);
}

static uint16_t f32_to_f16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exponent = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mantissa = bits & 0x7fffffu;
    if (exponent >= 31) return (uint16_t)(sign | 0x7c00u);
    if (exponent <= 0) {
        // Subnormal or zero f16 result; the test values never produce
        // one, but keep the encoder total.
        if (exponent < -10) return (uint16_t)sign;
        mantissa |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exponent);
        const uint32_t odd = (mantissa >> shift) & 1u;
        mantissa = (mantissa >> shift) + odd;
        return (uint16_t)(sign | mantissa);
    }
    const uint32_t lsb = (mantissa >> 13) & 1u;
    const uint32_t rounded = (mantissa + 0x0fffu + lsb) >> 13;
    if (rounded == 0x400u)
        return (uint16_t)(sign | ((uint32_t)(exponent + 1) << 10));
    return (uint16_t)(sign | ((uint32_t)exponent << 10) | rounded);
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exponent = (h >> 10) & 0x1fu;
    const uint32_t mantissa = h & 0x3ffu;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            uint32_t m = mantissa, s = 0;
            while (m > 1u) { m >>= 1; s++; }
            bits = sign | ((103u + s) << 23) |
                   ((mantissa - (1u << s)) << (23 - s));
        }
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

// bf16 helpers: the same RNE rounding the shader's h3_f32_to_bf16 uses.
static uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static void test_mma_linear(h3_gpu *gpu) {
    h3_gpu_stats before, after;
    require(h3_gpu_get_stats(gpu, &before), "cannot read Metal statistics");
    const int family = h3_gpu_family(gpu);
    const size_t rows = 4096;

    // m64n128 tile: K=32, N=128, bias on, vs CPU fp32 reference.
    {
        const size_t k = 32, n = 128;
        uint16_t *input = malloc(rows * k * sizeof(*input));
        uint16_t *weight = malloc(n * k * sizeof(*weight));
        uint16_t *bias = malloc(n * sizeof(*bias));
        float *reference = malloc(rows * n * sizeof(*reference));
        uint16_t *got = malloc(rows * n * sizeof(*got));
        require(input && weight && bias && reference && got,
                "host allocation failed");
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < k; c++)
                input[r * k + c] = f32_to_f16(
                    (float)(((int)((r * 7 + c * 3) % 17)) - 8) * 0.0625f);
        for (size_t c = 0; c < n; c++)
            for (size_t k2 = 0; k2 < k; k2++)
                weight[c * k + k2] = f32_to_f16(
                    (float)(((int)((c * 5 + k2 * 11) % 13)) - 6) * 0.03125f);
        for (size_t c = 0; c < n; c++)
            bias[c] = f32_to_f16(
                (float)(((int)((c * 3) % 7)) - 3) * 0.0625f);
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < n; c++) {
                float sum = f16_to_f32(bias[c]);
                for (size_t k2 = 0; k2 < k; k2++)
                    sum += f16_to_f32(input[r * k + k2]) *
                           f16_to_f32(weight[c * k + k2]);
                reference[r * n + c] = sum;
            }
        h3_gpu_tensor *t_input =
            h3_gpu_tensor_load(gpu, input, rows * k, H3_GPU_F16);
        h3_gpu_tensor *t_weight =
            h3_gpu_tensor_load(gpu, weight, n * k, H3_GPU_F16);
        h3_gpu_tensor *t_bias =
            h3_gpu_tensor_load(gpu, bias, n, H3_GPU_F16);
        h3_gpu_tensor *t_output =
            h3_gpu_tensor_new(gpu, rows * n, H3_GPU_F16);
        require(t_input && t_weight && t_bias && t_output,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear(gpu, t_output, t_input, t_weight,
                                       t_bias, (uint32_t)rows, (uint32_t)k,
                                       (uint32_t)n),
                    "mma linear m64n128");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_output, got, rows * n), "read failed");
        double worst = 0.0;
        for (size_t i = 0; i < rows * n; i++) {
            double delta = fabs((double)f16_to_f32(got[i]) - reference[i]);
            if (delta > worst) worst = delta;
        }
        printf("mma m64n128 (4096x32x128, bias): max abs %.4g vs CPU fp32\n",
               worst);
        require(worst < 0.02, "mma m64n128 output exceeds f16 rounding bound");
        if (family >= 7 && family <= 8) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches ==
                        before.mma_linear_dispatches + 1,
                    "mma m64n128 did not take the MMA dispatch path");
        }
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_weight);
        h3_gpu_tensor_free(t_bias);
        h3_gpu_tensor_free(t_output);
        free(input); free(weight); free(bias); free(reference); free(got);
    }

    // m32n256 tile: K=4096, N=256, bias off, vs MPSGraph (one call is
    // forced down the MPS path with H3_DISABLE_MMA_LINEAR).
    {
        const size_t k = 4096, n = 256;
        uint16_t *input = malloc(rows * k * sizeof(*input));
        uint16_t *weight = malloc(n * k * sizeof(*weight));
        uint16_t *mps_out = malloc(rows * n * sizeof(*mps_out));
        uint16_t *mma_out = malloc(rows * n * sizeof(*mma_out));
        require(input && weight && mps_out && mma_out,
                "host allocation failed");
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < k; c++)
                input[r * k + c] = f32_to_f16(
                    (float)(((int)((r * 11 + c * 7) % 19)) - 9) * 0.0625f);
        for (size_t c = 0; c < n; c++)
            for (size_t k2 = 0; k2 < k; k2++)
                weight[c * k + k2] = f32_to_f16(
                    (float)(((int)((c * 13 + k2 * 5) % 23)) - 11) * 0.03125f);
        h3_gpu_tensor *t_input =
            h3_gpu_tensor_load(gpu, input, rows * k, H3_GPU_F16);
        h3_gpu_tensor *t_weight =
            h3_gpu_tensor_load(gpu, weight, n * k, H3_GPU_F16);
        h3_gpu_tensor *t_mps =
            h3_gpu_tensor_new(gpu, rows * n, H3_GPU_F16);
        h3_gpu_tensor *t_mma =
            h3_gpu_tensor_new(gpu, rows * n, H3_GPU_F16);
        require(t_input && t_weight && t_mps && t_mma,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        putenv("H3_DISABLE_MMA_LINEAR=1");
        require_gpu(gpu, h3_gpu_linear(gpu, t_mps, t_input, t_weight, NULL,
                                       (uint32_t)rows, (uint32_t)k,
                                       (uint32_t)n),
                    "MPS linear m32n256 reference");
        unsetenv("H3_DISABLE_MMA_LINEAR");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_mps, mps_out, rows * n), "read failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear(gpu, t_mma, t_input, t_weight, NULL,
                                       (uint32_t)rows, (uint32_t)k,
                                       (uint32_t)n),
                    "mma linear m32n256");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_mma, mma_out, rows * n), "read failed");
        double worst = 0.0, scale = 0.0;
        for (size_t i = 0; i < rows * n; i++) {
            const double want = f16_to_f32(mps_out[i]);
            const double delta = fabs(f16_to_f32(mma_out[i]) - want);
            if (delta > worst) worst = delta;
            if (fabs(want) > scale) scale = fabs(want);
        }
        printf("mma m32n256 (4096x4096x256): max abs %.4g vs MPSGraph "
               "(scale %.4g)\n", worst, scale);
        require(worst <= 0.01 * (scale > 1.0 ? scale : 1.0),
                "mma m32n256 output diverges from MPSGraph");
        if (family >= 7 && family <= 8) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches ==
                        before.mma_linear_dispatches + 2,
                    "mma m32n256 did not take the MMA dispatch path");
        }
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_weight);
        h3_gpu_tensor_free(t_mps);
        h3_gpu_tensor_free(t_mma);
        free(input); free(weight); free(mps_out); free(mma_out);
    }
}

static void test_bf16_linear(h3_gpu *gpu) {
    h3_gpu_stats before, after;
    require(h3_gpu_get_stats(gpu, &before), "cannot read Metal statistics");
    const int family = h3_gpu_family(gpu);
    const int gated = family >= 8 && family <= 9;
    const size_t rows = 4096;

    // m64n128 tile: K=32, N=128, bias on, vs CPU fp32 reference.
    {
        const size_t k = 32, n = 128;
        uint16_t *input = malloc(rows * k * sizeof(*input));
        uint16_t *weight = malloc(n * k * sizeof(*weight));
        uint16_t *bias = malloc(n * sizeof(*bias));
        uint16_t *reference = malloc(rows * n * sizeof(*reference));
        uint16_t *got = malloc(rows * n * sizeof(*got));
        require(input && weight && bias && reference && got,
                "host allocation failed");
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < k; c++)
                input[r * k + c] = f32_to_bf16(
                    (float)(((int)((r * 7 + c * 3) % 17)) - 8) * 0.0625f);
        for (size_t c = 0; c < n; c++)
            for (size_t k2 = 0; k2 < k; k2++)
                weight[c * k + k2] = f32_to_bf16(
                    (float)(((int)((c * 5 + k2 * 11) % 13)) - 6) * 0.03125f);
        for (size_t c = 0; c < n; c++)
            bias[c] = f32_to_bf16(
                (float)(((int)((c * 3) % 7)) - 3) * 0.0625f);
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < n; c++) {
                float sum = bf16_to_f32(bias[c]);
                for (size_t k2 = 0; k2 < k; k2++)
                    sum += bf16_to_f32(input[r * k + k2]) *
                           bf16_to_f32(weight[c * k + k2]);
                reference[r * n + c] = f32_to_bf16(sum);
            }
        h3_gpu_tensor *t_input =
            h3_gpu_tensor_load(gpu, input, rows * k, H3_GPU_BF16);
        h3_gpu_tensor *t_weight =
            h3_gpu_tensor_load(gpu, weight, n * k, H3_GPU_BF16);
        h3_gpu_tensor *t_bias =
            h3_gpu_tensor_load(gpu, bias, n, H3_GPU_BF16);
        h3_gpu_tensor *t_output =
            h3_gpu_tensor_new(gpu, rows * n, H3_GPU_BF16);
        require(t_input && t_weight && t_bias && t_output,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear(gpu, t_output, t_input, t_weight,
                                       t_bias, (uint32_t)rows, (uint32_t)k,
                                       (uint32_t)n),
                    "mma linear bf16 m64n128");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_output, got, rows * n), "read failed");
        double worst = 0.0;
        for (size_t i = 0; i < rows * n; i++) {
            double delta = fabs((double)bf16_to_f32(got[i]) -
                                (double)bf16_to_f32(reference[i]));
            if (delta > worst) worst = delta;
        }
        printf("mma bf16 m64n128 (4096x32x128, bias): max abs %.4g vs "
               "CPU fp32 (bf16-rounded)\n", worst);
        require(worst < 0.01,
                "mma bf16 m64n128 output exceeds bf16 rounding bound");
        if (gated) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches ==
                        before.mma_linear_dispatches + 1,
                    "mma bf16 m64n128 did not take the MMA dispatch path");
        }
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_weight);
        h3_gpu_tensor_free(t_bias);
        h3_gpu_tensor_free(t_output);
        free(input); free(weight); free(bias); free(reference); free(got);
    }

    // m32n256 tile: K=4096, N=256, bias off, vs MPSGraph (one call is
    // forced down the MPS path with H3_DISABLE_MMA_LINEAR; on machines
    // outside the BF16 gate both calls take MPS and must still agree).
    {
        const size_t k = 4096, n = 256;
        uint16_t *input = malloc(rows * k * sizeof(*input));
        uint16_t *weight = malloc(n * k * sizeof(*weight));
        uint16_t *mps_out = malloc(rows * n * sizeof(*mps_out));
        uint16_t *mma_out = malloc(rows * n * sizeof(*mma_out));
        require(input && weight && mps_out && mma_out,
                "host allocation failed");
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < k; c++)
                input[r * k + c] = f32_to_bf16(
                    (float)(((int)((r * 11 + c * 7) % 19)) - 9) * 0.0625f);
        for (size_t c = 0; c < n; c++)
            for (size_t k2 = 0; k2 < k; k2++)
                weight[c * k + k2] = f32_to_bf16(
                    (float)(((int)((c * 13 + k2 * 5) % 23)) - 11) * 0.03125f);
        h3_gpu_tensor *t_input =
            h3_gpu_tensor_load(gpu, input, rows * k, H3_GPU_BF16);
        h3_gpu_tensor *t_weight =
            h3_gpu_tensor_load(gpu, weight, n * k, H3_GPU_BF16);
        h3_gpu_tensor *t_mps =
            h3_gpu_tensor_new(gpu, rows * n, H3_GPU_BF16);
        h3_gpu_tensor *t_mma =
            h3_gpu_tensor_new(gpu, rows * n, H3_GPU_BF16);
        require(t_input && t_weight && t_mps && t_mma,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        putenv("H3_DISABLE_MMA_LINEAR=1");
        require_gpu(gpu, h3_gpu_linear(gpu, t_mps, t_input, t_weight, NULL,
                                       (uint32_t)rows, (uint32_t)k,
                                       (uint32_t)n),
                    "MPS linear bf16 m32n256 reference");
        unsetenv("H3_DISABLE_MMA_LINEAR");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_mps, mps_out, rows * n), "read failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear(gpu, t_mma, t_input, t_weight, NULL,
                                       (uint32_t)rows, (uint32_t)k,
                                       (uint32_t)n),
                    "mma linear bf16 m32n256");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_mma, mma_out, rows * n), "read failed");
        double worst = 0.0, scale = 0.0;
        for (size_t i = 0; i < rows * n; i++) {
            const double want = bf16_to_f32(mps_out[i]);
            const double delta = fabs(bf16_to_f32(mma_out[i]) - want);
            if (delta > worst) worst = delta;
            if (fabs(want) > scale) scale = fabs(want);
        }
        printf("mma bf16 m32n256 (4096x4096x256): max abs %.4g vs MPSGraph "
               "(scale %.4g)\n", worst, scale);
        require(worst <= 0.01 * (scale > 1.0 ? scale : 1.0),
                "mma bf16 m32n256 output diverges from MPSGraph");
        if (gated) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches ==
                        before.mma_linear_dispatches + 2,
                    "mma bf16 m32n256 did not take the MMA dispatch path");
        }
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_weight);
        h3_gpu_tensor_free(t_mps);
        h3_gpu_tensor_free(t_mma);
        free(input); free(weight); free(mps_out); free(mma_out);
    }
}

int main(void) {
    char error[512];
    h3_gpu *gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!gpu) {
        fprintf(stderr, "FAIL tests/test_mma_linear.c: %s\n", error);
        return 1;
    }
    test_mma_linear(gpu);
    test_bf16_linear(gpu);
    h3_gpu_free(gpu);
    puts("ok: simdgroup MMA F16/BF16 linear matches references at both tiles");
    return 0;
}