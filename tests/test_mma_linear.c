// Register-streaming simdgroup MMA dense linear dispatch test (the
// Apple7-9 F16 and BF16 paths in h3_gpu_linear).
//
// Synthetic shapes at the dispatch gate that hit both tiles:
// rows=4096, K=32, N=256 -> m64n128 (checked against a CPU fp32
// reference); rows=4096, K=4096, N=256 -> m32n256 (checked against
// the naive 16x16 kernel via the dev-disable-mma-linear toggle; K7
// increment 10 removed MPSGraph from every linear function and added
// the measured small-shape floor rows >= 32, N >= 256). All input
// values are
// exact in the element dtype (small integer multiples of powers of
// two); the CPU reference accumulates in fp32. On gated machines the
// test also asserts the MMA dispatch counter actually advanced (F16
// and BF16: family 7-9); elsewhere the gate correctly falls
// through to the naive shader, the output checks still hold,
// and the counter assertions are skipped. No fixture needed — runs
// unconditionally under make test.
#include "h3_dev.h"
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

/* The naive-linear force used to be the H3_DISABLE_MMA_LINEAR env
 * toggle; dev flags are process-wide and set per render via
 * h3_dev_apply, so the test applies a minimal config each way. */
static void dev_disable_mma_linear(int on) {
    h3_config config = H3_CONFIG_DEFAULT;
    config.dev_disable_mma_linear = on != 0;
    h3_dev_apply(&config);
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
    h3_gpu_caps caps;
    h3_gpu_get_caps(gpu, &caps);
    const size_t rows = 4096;

    // m64n128 tile: K=32, N=256, bias on, vs CPU fp32 reference.
    {
        const size_t k = 32, n = 256;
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
        printf("mma m64n128 (4096x32x256, bias): max abs %.4g vs CPU fp32\n",
               worst);
        require(worst < 0.02, "mma m64n128 output exceeds f16 rounding bound");
        if (caps.apple7 && !caps.apple10) {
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

    // m32n256 tile: K=4096, N=256, bias off, vs the naive 16x16
    // kernel (one call is forced down the naive path with
    // dev-disable-mma-linear).
    {
        const size_t k = 4096, n = 256;
        uint16_t *input = malloc(rows * k * sizeof(*input));
        uint16_t *weight = malloc(n * k * sizeof(*weight));
        uint16_t *naive_out = malloc(rows * n * sizeof(*naive_out));
        uint16_t *mma_out = malloc(rows * n * sizeof(*mma_out));
        require(input && weight && naive_out && mma_out,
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
        h3_gpu_tensor *t_naive =
            h3_gpu_tensor_new(gpu, rows * n, H3_GPU_F16);
        h3_gpu_tensor *t_mma =
            h3_gpu_tensor_new(gpu, rows * n, H3_GPU_F16);
        require(t_input && t_weight && t_naive && t_mma,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        dev_disable_mma_linear(1);
        require_gpu(gpu, h3_gpu_linear(gpu, t_naive, t_input, t_weight, NULL,
                                       (uint32_t)rows, (uint32_t)k,
                                       (uint32_t)n),
                    "naive linear m32n256 reference");
        dev_disable_mma_linear(0);
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_naive, naive_out, rows * n), "read failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear(gpu, t_mma, t_input, t_weight, NULL,
                                       (uint32_t)rows, (uint32_t)k,
                                       (uint32_t)n),
                    "mma linear m32n256");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_mma, mma_out, rows * n), "read failed");
        double worst = 0.0, scale = 0.0;
        for (size_t i = 0; i < rows * n; i++) {
            const double want = f16_to_f32(naive_out[i]);
            const double delta = fabs(f16_to_f32(mma_out[i]) - want);
            if (delta > worst) worst = delta;
            if (fabs(want) > scale) scale = fabs(want);
        }
        printf("mma m32n256 (4096x4096x256): max abs %.4g vs naive 16x16 "
               "(scale %.4g)\n", worst, scale);
        require(worst <= 0.01 * (scale > 1.0 ? scale : 1.0),
                "mma m32n256 output diverges from the naive 16x16 kernel");
        if (caps.apple7 && !caps.apple10) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches ==
                        before.mma_linear_dispatches + 2,
                    "mma m32n256 did not take the MMA dispatch path");
        }
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_weight);
        h3_gpu_tensor_free(t_naive);
        h3_gpu_tensor_free(t_mma);
        free(input); free(weight); free(naive_out); free(mma_out);
    }
}

static void test_linear_bf16(h3_gpu *gpu) {
    h3_gpu_stats before, after;
    require(h3_gpu_get_stats(gpu, &before), "cannot read Metal statistics");
    h3_gpu_caps caps;
    h3_gpu_get_caps(gpu, &caps);
    const int gated = caps.apple7 && !caps.apple10;
    const size_t rows = 4096;

    // m64n128 tile: K=32, N=256, bias on, vs CPU fp32 reference.
    {
        const size_t k = 32, n = 256;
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
        printf("mma bf16 m64n128 (4096x32x256, bias): max abs %.4g vs "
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

    // m32n256 tile: K=4096, N=256, bias off, vs the naive 16x16
    // kernel (one call is forced down the naive path with
    // dev-disable-mma-linear; on machines outside the BF16 gate both
    // calls take the naive kernel and must still agree).
    {
        const size_t k = 4096, n = 256;
        uint16_t *input = malloc(rows * k * sizeof(*input));
        uint16_t *weight = malloc(n * k * sizeof(*weight));
        uint16_t *naive_out = malloc(rows * n * sizeof(*naive_out));
        uint16_t *mma_out = malloc(rows * n * sizeof(*mma_out));
        require(input && weight && naive_out && mma_out,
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
        h3_gpu_tensor *t_naive =
            h3_gpu_tensor_new(gpu, rows * n, H3_GPU_BF16);
        h3_gpu_tensor *t_mma =
            h3_gpu_tensor_new(gpu, rows * n, H3_GPU_BF16);
        require(t_input && t_weight && t_naive && t_mma,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        dev_disable_mma_linear(1);
        require_gpu(gpu, h3_gpu_linear(gpu, t_naive, t_input, t_weight, NULL,
                                       (uint32_t)rows, (uint32_t)k,
                                       (uint32_t)n),
                    "naive linear bf16 m32n256 reference");
        dev_disable_mma_linear(0);
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_naive, naive_out, rows * n), "read failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear(gpu, t_mma, t_input, t_weight, NULL,
                                       (uint32_t)rows, (uint32_t)k,
                                       (uint32_t)n),
                    "mma linear bf16 m32n256");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_mma, mma_out, rows * n), "read failed");
        double worst = 0.0, scale = 0.0;
        for (size_t i = 0; i < rows * n; i++) {
            const double want = bf16_to_f32(naive_out[i]);
            const double delta = fabs(bf16_to_f32(mma_out[i]) - want);
            if (delta > worst) worst = delta;
            if (fabs(want) > scale) scale = fabs(want);
        }
        printf("mma bf16 m32n256 (4096x4096x256): max abs %.4g vs naive 16x16 "
               "(scale %.4g)\n", worst, scale);
        require(worst <= 0.01 * (scale > 1.0 ? scale : 1.0),
                "mma bf16 m32n256 output diverges from the naive 16x16 kernel");
        if (gated) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches ==
                        before.mma_linear_dispatches + 2,
                    "mma bf16 m32n256 did not take the MMA dispatch path");
        }
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_weight);
        h3_gpu_tensor_free(t_naive);
        h3_gpu_tensor_free(t_mma);
        free(input); free(weight); free(naive_out); free(mma_out);
    }
}

// Un-fused f16 MLP test (FC1 / SwiGLU / FC2 as separate dispatches;
// K7 increment 10 made the split the only route — the fused MPSGraph
// is gone). Two shapes:
//   small  4096x128x256x256 — FC1/FC2 land in the m64n128 region; the
//          default run is checked against a CPU reference that mirrors
//          the split's rounding chain (bf16->f16 cast, f16 matmul
//          rounding, fp32 SwiGLU with the 1/256 guard, f16 FC2, x256
//          bf16 output) and against the naive-forced run.
//   prod   4096x5376x14336x5376 — m32n256 region; split-vs-naive
//          agreement only (a CPU reference at this size is too slow).
// On f16-gated machines (family 7-9) the default call advances the MMA
// counter by 2 per MLP; everywhere else (and with dev-disable-mma-linear)
// both calls take the naive path and the MMA counter must not advance.
// Exact
// small-integer data keeps the matmul parts exact in fp32; only the
// SwiGLU exp can differ by an ulp between CPU and GPU, so the bound is
// a few percent of the output scale, not exactness.
static void test_mlp_split_f16(h3_gpu *gpu) {
    h3_gpu_caps caps;
    h3_gpu_get_caps(gpu, &caps);
    const int gated = caps.apple7 && !caps.apple10;
    h3_gpu_stats before, after;
    require(h3_gpu_get_stats(gpu, &before), "cannot read Metal statistics");

    // ---- small shape vs CPU reference and the naive path ----
    {
        const uint32_t rows = 4096, k = 128, hidden = 256, n = 256;
        const size_t fc1_width = (size_t)hidden * 2;
        uint16_t *input = malloc((size_t)rows * k * sizeof(*input));
        uint16_t *fc1 = malloc(fc1_width * k * sizeof(*fc1));
        uint16_t *fc2 = malloc((size_t)n * hidden * sizeof(*fc2));
        uint16_t *reference = malloc((size_t)rows * n * sizeof(*reference));
        uint16_t *fc1_out = malloc((size_t)rows * fc1_width * sizeof(*fc1_out));
        uint16_t *act = malloc((size_t)rows * hidden * sizeof(*act));
        uint16_t *split_out = malloc((size_t)rows * n * sizeof(*split_out));
        uint16_t *naive_out = malloc((size_t)rows * n * sizeof(*naive_out));
        require(input && fc1 && fc2 && reference && fc1_out && act &&
                    split_out && naive_out,
                "host allocation failed");
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < k; c++)
                input[r * k + c] = f32_to_bf16(
                    (float)(((int)((r * 7 + c * 3) % 17)) - 8) * 0.0625f);
        for (size_t c = 0; c < fc1_width; c++)
            for (size_t k2 = 0; k2 < k; k2++)
                fc1[c * k + k2] = f32_to_f16(
                    (float)(((int)((c * 5 + k2 * 11) % 13)) - 6) * 0.03125f);
        for (size_t c = 0; c < n; c++)
            for (size_t k2 = 0; k2 < hidden; k2++)
                fc2[c * hidden + k2] = f32_to_f16(
                    (float)(((int)((c * 3 + k2 * 7) % 11)) - 5) * 0.03125f);
        // CPU reference mirroring the split's rounding boundaries.
        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < fc1_width; c++) {
                float sum = 0.0f;
                for (size_t k2 = 0; k2 < k; k2++)
                    sum += f16_to_f32(f32_to_f16(bf16_to_f32(input[r * k + k2]))) *
                           f16_to_f32(fc1[c * k + k2]);
                fc1_out[r * fc1_width + c] = f32_to_f16(sum);
            }
            for (size_t c = 0; c < hidden; c++) {
                const float gate = f16_to_f32(fc1_out[r * fc1_width + c]);
                const float up =
                    f16_to_f32(fc1_out[r * fc1_width + hidden + c]);
                act[r * hidden + c] = f32_to_f16(gate / (1.0f + expf(-gate)) *
                                                 up * (1.0f / 256.0f));
            }
            for (size_t c = 0; c < n; c++) {
                float sum = 0.0f;
                for (size_t k2 = 0; k2 < hidden; k2++)
                    sum += f16_to_f32(act[r * hidden + k2]) *
                           f16_to_f32(fc2[c * hidden + k2]);
                reference[r * n + c] =
                    f32_to_bf16(f16_to_f32(f32_to_f16(sum)) * 256.0f);
            }
        }
        h3_gpu_tensor *t_input =
            h3_gpu_tensor_load(gpu, input, (size_t)rows * k, H3_GPU_BF16);
        h3_gpu_tensor *t_fc1 =
            h3_gpu_tensor_load(gpu, fc1, fc1_width * k, H3_GPU_F16);
        h3_gpu_tensor *t_fc2 =
            h3_gpu_tensor_load(gpu, fc2, (size_t)n * hidden, H3_GPU_F16);
        h3_gpu_tensor *t_split =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        h3_gpu_tensor *t_naive =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        require(t_input && t_fc1 && t_fc2 && t_split && t_naive,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_mlp_scale_256_f16(gpu, t_split, t_input,
                                                  t_fc1, t_fc2, rows, k,
                                                  hidden, n),
                    "un-fused f16 MLP small");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_split, split_out, (size_t)rows * n),
                "read failed");
        if (gated) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches ==
                        before.mma_linear_dispatches + 2,
                    "un-fused f16 MLP did not take the MMA dispatch path");
            before = after;
        }
        double scale = 0.0, worst = 0.0, worst_naive = 0.0;
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double want = bf16_to_f32(reference[i]);
            if (fabs(want) > scale) scale = fabs(want);
            const double delta = fabs(bf16_to_f32(split_out[i]) - want);
            if (delta > worst) worst = delta;
        }
        printf("f16 MLP split %ux%ux%ux%u: max abs %.4g vs CPU reference "
               "(scale %.4g)\n", rows, k, hidden, n, worst, scale);
        require(worst <= 0.02 * (scale > 16.0 ? scale : 16.0),
                "un-fused f16 MLP diverges from the CPU reference");
        // Graph-forced run (dev-disable-mma-linear) — the established
        // path; the split must agree with it.
        dev_disable_mma_linear(1);
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_mlp_scale_256_f16(gpu, t_naive, t_input,
                                                  t_fc1, t_fc2, rows, k,
                                                  hidden, n),
                    "naive f16 MLP small");
        require(h3_gpu_submit(gpu), "submit failed");
        dev_disable_mma_linear(0);
        require(h3_gpu_tensor_read(t_naive, naive_out, (size_t)rows * n),
                "read failed");
        if (gated) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches == before.mma_linear_dispatches,
                    "naive-forced f16 MLP took the MMA dispatch path");
            require(after.mps_linear_dispatches ==
                        before.mps_linear_dispatches,
                    "naive-forced f16 MLP took an MPSGraph dispatch path");
        }
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double delta = fabs(bf16_to_f32(split_out[i]) -
                                      bf16_to_f32(naive_out[i]));
            if (delta > worst_naive) worst_naive = delta;
        }
        printf("f16 MLP split %ux%ux%ux%u: max abs %.4g vs naive path\n",
               rows, k, hidden, n, worst_naive);
        require(worst_naive <= 0.02 * (scale > 16.0 ? scale : 16.0),
                "un-fused f16 MLP diverges from the naive path");
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_fc1);
        h3_gpu_tensor_free(t_fc2);
        h3_gpu_tensor_free(t_split);
        h3_gpu_tensor_free(t_naive);
        free(input); free(fc1); free(fc2); free(reference);
        free(fc1_out); free(act); free(split_out); free(naive_out);
    }

    // ---- production shape: split vs naive at m32n256 dims ----
    {
        const uint32_t rows = 4096, k = 5376, hidden = 14336, n = 5376;
        const size_t fc1_width = (size_t)hidden * 2;
        uint16_t *input = malloc((size_t)rows * k * sizeof(*input));
        uint16_t *fc1 = malloc(fc1_width * k * sizeof(*fc1));
        uint16_t *fc2 = malloc((size_t)n * hidden * sizeof(*fc2));
        uint16_t *split_out = malloc((size_t)rows * n * sizeof(*split_out));
        uint16_t *naive_out = malloc((size_t)rows * n * sizeof(*naive_out));
        require(input && fc1 && fc2 && split_out && naive_out,
                "host allocation failed");
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < k; c++)
                input[r * k + c] = f32_to_bf16(
                    (float)(((int)((r * 11 + c * 7) % 19)) - 9) * 0.0625f);
        for (size_t c = 0; c < fc1_width; c++)
            for (size_t k2 = 0; k2 < k; k2++)
                fc1[c * k + k2] = f32_to_f16(
                    (float)(((int)((c * 13 + k2 * 5) % 23)) - 11) * 0.03125f);
        for (size_t c = 0; c < n; c++)
            for (size_t k2 = 0; k2 < hidden; k2++)
                fc2[c * hidden + k2] = f32_to_f16(
                    (float)(((int)((c * 3 + k2 * 11) % 17)) - 8) * 0.03125f);
        h3_gpu_tensor *t_input =
            h3_gpu_tensor_load(gpu, input, (size_t)rows * k, H3_GPU_BF16);
        h3_gpu_tensor *t_fc1 =
            h3_gpu_tensor_load(gpu, fc1, fc1_width * k, H3_GPU_F16);
        h3_gpu_tensor *t_fc2 =
            h3_gpu_tensor_load(gpu, fc2, (size_t)n * hidden, H3_GPU_F16);
        h3_gpu_tensor *t_split =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        h3_gpu_tensor *t_naive =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        require(t_input && t_fc1 && t_fc2 && t_split && t_naive,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_mlp_scale_256_f16(gpu, t_split, t_input,
                                                  t_fc1, t_fc2, rows, k,
                                                  hidden, n),
                    "un-fused f16 MLP production shape");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_split, split_out, (size_t)rows * n),
                "read failed");
        if (gated) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches ==
                        before.mma_linear_dispatches + 2,
                    "un-fused f16 MLP production shape did not take the MMA "
                    "dispatch path");
        }
        dev_disable_mma_linear(1);
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_mlp_scale_256_f16(gpu, t_naive, t_input,
                                                  t_fc1, t_fc2, rows, k,
                                                  hidden, n),
                    "naive f16 MLP production shape");
        require(h3_gpu_submit(gpu), "submit failed");
        dev_disable_mma_linear(0);
        require(h3_gpu_tensor_read(t_naive, naive_out, (size_t)rows * n),
                "read failed");
        double scale = 0.0, worst = 0.0;
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double want = bf16_to_f32(split_out[i]);
            if (fabs(want) > scale) scale = fabs(want);
            const double delta = fabs(want - bf16_to_f32(naive_out[i]));
            if (delta > worst) worst = delta;
        }
        printf("f16 MLP split %ux%ux%ux%u: max abs %.4g vs naive path "
               "(scale %.4g)\n", rows, k, hidden, n, worst, scale);
        require(worst <= 0.02 * (scale > 16.0 ? scale : 16.0),
                "un-fused f16 MLP production shape diverges from the naive path");
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_fc1);
        h3_gpu_tensor_free(t_fc2);
        h3_gpu_tensor_free(t_split);
        h3_gpu_tensor_free(t_naive);
        free(input); free(fc1); free(fc2); free(split_out); free(naive_out);
    }
}

// Un-fused bf16 MLP test (FC1 / SwiGLU / FC2 as separate dispatches;
// K7 increment 10 made the split the only route — the fused MPSGraph
// is gone). Same structure as the f16 split test, minus the scale
// chain: bf16 matmuls with fp32 accumulation, fp32 SwiGLU rounded to
// bf16, FC2 writes the output directly. Two shapes:
//   small  4096x128x256x256 — m64n128 region; checked against a CPU
//          reference mirroring the split and against the naive-forced
//          run (the naive kernel rounds per elementwise op boundary,
//          the split rounds once, so ulp-level differences are
//          expected).
//   prod   4096x5376x14336x5376 — m32n256 region; split-vs-naive only.
// On bf16-gated machines (family 7-9) the default call advances the MMA
// counter by 2 per MLP; everywhere else (and with dev-disable-mma-linear)
// both calls take the naive path and the MMA counter must not advance.
static void test_mlp_split_bf16(h3_gpu *gpu) {
    h3_gpu_caps caps;
    h3_gpu_get_caps(gpu, &caps);
    const int gated = caps.apple7 && !caps.apple10;
    h3_gpu_stats before, after;
    require(h3_gpu_get_stats(gpu, &before), "cannot read Metal statistics");

    // ---- small shape vs CPU reference and the naive path ----
    {
        const uint32_t rows = 4096, k = 128, hidden = 256, n = 256;
        const size_t fc1_width = (size_t)hidden * 2;
        uint16_t *input = malloc((size_t)rows * k * sizeof(*input));
        uint16_t *fc1 = malloc(fc1_width * k * sizeof(*fc1));
        uint16_t *fc2 = malloc((size_t)n * hidden * sizeof(*fc2));
        uint16_t *reference = malloc((size_t)rows * n * sizeof(*reference));
        uint16_t *fc1_out = malloc((size_t)rows * fc1_width * sizeof(*fc1_out));
        uint16_t *act = malloc((size_t)rows * hidden * sizeof(*act));
        uint16_t *split_out = malloc((size_t)rows * n * sizeof(*split_out));
        uint16_t *naive_out = malloc((size_t)rows * n * sizeof(*naive_out));
        require(input && fc1 && fc2 && reference && fc1_out && act &&
                    split_out && naive_out,
                "host allocation failed");
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < k; c++)
                input[r * k + c] = f32_to_bf16(
                    (float)(((int)((r * 7 + c * 3) % 17)) - 8) * 0.0625f);
        for (size_t c = 0; c < fc1_width; c++)
            for (size_t k2 = 0; k2 < k; k2++)
                fc1[c * k + k2] = f32_to_bf16(
                    (float)(((int)((c * 5 + k2 * 11) % 13)) - 6) * 0.03125f);
        for (size_t c = 0; c < n; c++)
            for (size_t k2 = 0; k2 < hidden; k2++)
                fc2[c * hidden + k2] = f32_to_bf16(
                    (float)(((int)((c * 3 + k2 * 7) % 11)) - 5) * 0.03125f);
        // CPU reference mirroring the split's rounding boundaries.
        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < fc1_width; c++) {
                float sum = 0.0f;
                for (size_t k2 = 0; k2 < k; k2++)
                    sum += bf16_to_f32(input[r * k + k2]) *
                           bf16_to_f32(fc1[c * k + k2]);
                fc1_out[r * fc1_width + c] = f32_to_bf16(sum);
            }
            for (size_t c = 0; c < hidden; c++) {
                const float gate = bf16_to_f32(fc1_out[r * fc1_width + c]);
                const float up =
                    bf16_to_f32(fc1_out[r * fc1_width + hidden + c]);
                act[r * hidden + c] =
                    f32_to_bf16(gate / (1.0f + expf(-gate)) * up);
            }
            for (size_t c = 0; c < n; c++) {
                float sum = 0.0f;
                for (size_t k2 = 0; k2 < hidden; k2++)
                    sum += bf16_to_f32(act[r * hidden + k2]) *
                           bf16_to_f32(fc2[c * hidden + k2]);
                reference[r * n + c] = f32_to_bf16(sum);
            }
        }
        h3_gpu_tensor *t_input =
            h3_gpu_tensor_load(gpu, input, (size_t)rows * k, H3_GPU_BF16);
        h3_gpu_tensor *t_fc1 =
            h3_gpu_tensor_load(gpu, fc1, fc1_width * k, H3_GPU_BF16);
        h3_gpu_tensor *t_fc2 =
            h3_gpu_tensor_load(gpu, fc2, (size_t)n * hidden, H3_GPU_BF16);
        h3_gpu_tensor *t_split =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        h3_gpu_tensor *t_naive =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        require(t_input && t_fc1 && t_fc2 && t_split && t_naive,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_mlp(gpu, t_split, t_input, t_fc1, t_fc2,
                                    rows, k, hidden, n),
                    "un-fused bf16 MLP small");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_split, split_out, (size_t)rows * n),
                "read failed");
        if (gated) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches ==
                        before.mma_linear_dispatches + 2,
                    "un-fused bf16 MLP did not take the MMA dispatch path");
            before = after;
        }
        double scale = 0.0, worst = 0.0, worst_naive = 0.0;
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double want = bf16_to_f32(reference[i]);
            if (fabs(want) > scale) scale = fabs(want);
            const double delta = fabs(bf16_to_f32(split_out[i]) - want);
            if (delta > worst) worst = delta;
        }
        printf("bf16 MLP split %ux%ux%ux%u: max abs %.4g vs CPU reference "
               "(scale %.4g)\n", rows, k, hidden, n, worst, scale);
        require(worst <= 0.02 * (scale > 16.0 ? scale : 16.0),
                "un-fused bf16 MLP diverges from the CPU reference");
        // Graph-forced run (dev-disable-mma-linear) — the established
        // path; the split must agree with it.
        dev_disable_mma_linear(1);
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_mlp(gpu, t_naive, t_input, t_fc1, t_fc2,
                                    rows, k, hidden, n),
                    "naive bf16 MLP small");
        require(h3_gpu_submit(gpu), "submit failed");
        dev_disable_mma_linear(0);
        require(h3_gpu_tensor_read(t_naive, naive_out, (size_t)rows * n),
                "read failed");
        if (gated) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches == before.mma_linear_dispatches,
                    "naive-forced bf16 MLP took the MMA dispatch path");
            require(after.mps_linear_dispatches ==
                        before.mps_linear_dispatches,
                    "naive-forced bf16 MLP took an MPSGraph dispatch path");
        }
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double delta = fabs(bf16_to_f32(split_out[i]) -
                                      bf16_to_f32(naive_out[i]));
            if (delta > worst_naive) worst_naive = delta;
        }
        printf("bf16 MLP split %ux%ux%ux%u: max abs %.4g vs naive path\n",
               rows, k, hidden, n, worst_naive);
        require(worst_naive <= 0.02 * (scale > 16.0 ? scale : 16.0),
                "un-fused bf16 MLP diverges from the naive path");
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_fc1);
        h3_gpu_tensor_free(t_fc2);
        h3_gpu_tensor_free(t_split);
        h3_gpu_tensor_free(t_naive);
        free(input); free(fc1); free(fc2); free(reference);
        free(fc1_out); free(act); free(split_out); free(naive_out);
    }

    // ---- production shape: split vs naive at m32n256 dims ----
    {
        const uint32_t rows = 4096, k = 5376, hidden = 14336, n = 5376;
        const size_t fc1_width = (size_t)hidden * 2;
        uint16_t *input = malloc((size_t)rows * k * sizeof(*input));
        uint16_t *fc1 = malloc(fc1_width * k * sizeof(*fc1));
        uint16_t *fc2 = malloc((size_t)n * hidden * sizeof(*fc2));
        uint16_t *split_out = malloc((size_t)rows * n * sizeof(*split_out));
        uint16_t *naive_out = malloc((size_t)rows * n * sizeof(*naive_out));
        require(input && fc1 && fc2 && split_out && naive_out,
                "host allocation failed");
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < k; c++)
                input[r * k + c] = f32_to_bf16(
                    (float)(((int)((r * 11 + c * 7) % 19)) - 9) * 0.0625f);
        for (size_t c = 0; c < fc1_width; c++)
            for (size_t k2 = 0; k2 < k; k2++)
                fc1[c * k + k2] = f32_to_bf16(
                    (float)(((int)((c * 13 + k2 * 5) % 23)) - 11) * 0.03125f);
        for (size_t c = 0; c < n; c++)
            for (size_t k2 = 0; k2 < hidden; k2++)
                fc2[c * hidden + k2] = f32_to_bf16(
                    (float)(((int)((c * 3 + k2 * 11) % 17)) - 8) * 0.03125f);
        h3_gpu_tensor *t_input =
            h3_gpu_tensor_load(gpu, input, (size_t)rows * k, H3_GPU_BF16);
        h3_gpu_tensor *t_fc1 =
            h3_gpu_tensor_load(gpu, fc1, fc1_width * k, H3_GPU_BF16);
        h3_gpu_tensor *t_fc2 =
            h3_gpu_tensor_load(gpu, fc2, (size_t)n * hidden, H3_GPU_BF16);
        h3_gpu_tensor *t_split =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        h3_gpu_tensor *t_naive =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        require(t_input && t_fc1 && t_fc2 && t_split && t_naive,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_mlp(gpu, t_split, t_input, t_fc1, t_fc2,
                                    rows, k, hidden, n),
                    "un-fused bf16 MLP production shape");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_split, split_out, (size_t)rows * n),
                "read failed");
        if (gated) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches ==
                        before.mma_linear_dispatches + 2,
                    "un-fused bf16 MLP production shape did not take the "
                    "MMA dispatch path");
        }
        dev_disable_mma_linear(1);
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_mlp(gpu, t_naive, t_input, t_fc1, t_fc2,
                                    rows, k, hidden, n),
                    "naive bf16 MLP production shape");
        require(h3_gpu_submit(gpu), "submit failed");
        dev_disable_mma_linear(0);
        require(h3_gpu_tensor_read(t_naive, naive_out, (size_t)rows * n),
                "read failed");
        double scale = 0.0, worst = 0.0;
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double want = bf16_to_f32(split_out[i]);
            if (fabs(want) > scale) scale = fabs(want);
            const double delta = fabs(want - bf16_to_f32(naive_out[i]));
            if (delta > worst) worst = delta;
        }
        printf("bf16 MLP split %ux%ux%ux%u: max abs %.4g vs naive path "
               "(scale %.4g)\n", rows, k, hidden, n, worst, scale);
        require(worst <= 0.02 * (scale > 16.0 ? scale : 16.0),
                "un-fused bf16 MLP production shape diverges from the naive path");
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_fc1);
        h3_gpu_tensor_free(t_fc2);
        h3_gpu_tensor_free(t_split);
        h3_gpu_tensor_free(t_naive);
        free(input); free(fc1); free(fc2); free(split_out); free(naive_out);
    }
}

// Un-fused scale-64 linear test (input /64, matmul via h3_gpu_linear,
// x64+bias->bf16 epilogue as separate dispatches when the matmul is
// MMA territory; the dedicated fused 16x16 kernel otherwise — K7
// increment 10 removed the MPSGraph route). The split's rounding
// chain: f16 /64 (exact — power of two), f16 matmul with fp32
// accumulation, fp32 x64 + fp32-widened f16 bias, bf16 cast. Bias
// stays out of the matmul in both routes. Two shapes:
//   small  4096x128x256 with bias — m64n128 region; checked against a
//          CPU reference mirroring the chain and against the
//          naive-forced run.
//   prod   4096x7168x5376 no bias — the production attn-out shape
//          (m32n256 region); split-vs-naive only.
// On f16-gated machines (family 7-9) the default call advances the MMA
// counter by 1; everywhere else (and with dev-disable-mma-linear) the
// naive kernel runs and the MMA counter must not advance.
static void test_linear_split_scale_64_f16(h3_gpu *gpu) {
    h3_gpu_caps caps;
    h3_gpu_get_caps(gpu, &caps);
    const int gated = caps.apple7 && !caps.apple10;
    h3_gpu_stats before, after;
    require(h3_gpu_get_stats(gpu, &before), "cannot read Metal statistics");

    // ---- small shape vs CPU reference and the naive path ----
    {
        const uint32_t rows = 4096, k = 128, n = 256;
        uint16_t *input = malloc((size_t)rows * k * sizeof(*input));
        uint16_t *weight = malloc((size_t)n * k * sizeof(*weight));
        uint16_t *bias = malloc(n * sizeof(*bias));
        uint16_t *reference = malloc((size_t)rows * n * sizeof(*reference));
        uint16_t *split_out = malloc((size_t)rows * n * sizeof(*split_out));
        uint16_t *naive_out = malloc((size_t)rows * n * sizeof(*naive_out));
        require(input && weight && bias && reference && split_out &&
                    naive_out,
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
            bias[c] = f32_to_f16((float)(((int)((c * 3) % 7)) - 3) * 0.0625f);
        // CPU reference mirroring the split's rounding chain.
        for (size_t r = 0; r < rows; r++) {
            for (size_t c = 0; c < n; c++) {
                float sum = 0.0f;
                for (size_t k2 = 0; k2 < k; k2++) {
                    const float scaled = f16_to_f32(f32_to_f16(
                        f16_to_f32(input[r * k + k2]) / 64.0f));
                    sum += scaled * f16_to_f32(weight[c * k + k2]);
                }
                const uint16_t mm = f32_to_f16(sum);
                reference[r * n + c] = f32_to_bf16(
                    f16_to_f32(mm) * 64.0f + f16_to_f32(bias[c]));
            }
        }
        h3_gpu_tensor *t_input =
            h3_gpu_tensor_load(gpu, input, (size_t)rows * k, H3_GPU_F16);
        h3_gpu_tensor *t_weight =
            h3_gpu_tensor_load(gpu, weight, (size_t)n * k, H3_GPU_F16);
        h3_gpu_tensor *t_bias =
            h3_gpu_tensor_load(gpu, bias, n, H3_GPU_F16);
        h3_gpu_tensor *t_split =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        h3_gpu_tensor *t_naive =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        require(t_input && t_weight && t_bias && t_split && t_naive,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear_scale_64_f16(gpu, t_split, t_input,
                                                    t_weight, t_bias, rows,
                                                    k, n),
                    "un-fused scale-64 linear small");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_split, split_out, (size_t)rows * n),
                "read failed");
        if (gated) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches ==
                        before.mma_linear_dispatches + 1,
                    "un-fused scale-64 linear did not take the MMA "
                    "dispatch path");
            before = after;
        }
        double scale = 0.0, worst = 0.0, worst_naive = 0.0;
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double want = bf16_to_f32(reference[i]);
            if (fabs(want) > scale) scale = fabs(want);
            const double delta = fabs(bf16_to_f32(split_out[i]) - want);
            if (delta > worst) worst = delta;
        }
        printf("scale-64 linear split %ux%ux%u: max abs %.4g vs CPU "
               "reference (scale %.4g)\n", rows, k, n, worst, scale);
        require(worst <= 0.02 * (scale > 16.0 ? scale : 16.0),
                "un-fused scale-64 linear diverges from the CPU reference");
        // Graph-forced run (dev-disable-mma-linear) — the established
        // path; the split must agree with it.
        dev_disable_mma_linear(1);
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear_scale_64_f16(gpu, t_naive, t_input,
                                                    t_weight, t_bias, rows,
                                                    k, n),
                    "naive scale-64 linear small");
        require(h3_gpu_submit(gpu), "submit failed");
        dev_disable_mma_linear(0);
        require(h3_gpu_tensor_read(t_naive, naive_out, (size_t)rows * n),
                "read failed");
        if (gated) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches == before.mma_linear_dispatches,
                    "naive-forced scale-64 linear took the MMA dispatch path");
            require(after.mps_linear_dispatches ==
                        before.mps_linear_dispatches,
                    "naive-forced scale-64 linear took an MPSGraph dispatch path");
        }
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double delta = fabs(bf16_to_f32(split_out[i]) -
                                      bf16_to_f32(naive_out[i]));
            if (delta > worst_naive) worst_naive = delta;
        }
        printf("scale-64 linear split %ux%ux%u: max abs %.4g vs naive path\n",
               rows, k, n, worst_naive);
        require(worst_naive <= 0.02 * (scale > 16.0 ? scale : 16.0),
                "un-fused scale-64 linear diverges from the naive path");
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_weight);
        h3_gpu_tensor_free(t_bias);
        h3_gpu_tensor_free(t_split);
        h3_gpu_tensor_free(t_naive);
        free(input); free(weight); free(bias); free(reference);
        free(split_out); free(naive_out);
    }

    // ---- production attn-out shape: split vs naive at m32n256 dims ----
    {
        const uint32_t rows = 4096, k = 7168, n = 5376;
        uint16_t *input = malloc((size_t)rows * k * sizeof(*input));
        uint16_t *weight = malloc((size_t)n * k * sizeof(*weight));
        uint16_t *split_out = malloc((size_t)rows * n * sizeof(*split_out));
        uint16_t *naive_out = malloc((size_t)rows * n * sizeof(*naive_out));
        require(input && weight && split_out && naive_out,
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
            h3_gpu_tensor_load(gpu, input, (size_t)rows * k, H3_GPU_F16);
        h3_gpu_tensor *t_weight =
            h3_gpu_tensor_load(gpu, weight, (size_t)n * k, H3_GPU_F16);
        h3_gpu_tensor *t_split =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        h3_gpu_tensor *t_naive =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        require(t_input && t_weight && t_split && t_naive,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear_scale_64_f16(gpu, t_split, t_input,
                                                    t_weight, NULL, rows,
                                                    k, n),
                    "un-fused scale-64 linear production shape");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_split, split_out, (size_t)rows * n),
                "read failed");
        if (gated) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches ==
                        before.mma_linear_dispatches + 1,
                    "un-fused scale-64 linear production shape did not take "
                    "the MMA dispatch path");
        }
        dev_disable_mma_linear(1);
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear_scale_64_f16(gpu, t_naive, t_input,
                                                    t_weight, NULL, rows,
                                                    k, n),
                    "naive scale-64 linear production shape");
        require(h3_gpu_submit(gpu), "submit failed");
        dev_disable_mma_linear(0);
        require(h3_gpu_tensor_read(t_naive, naive_out, (size_t)rows * n),
                "read failed");
        double scale = 0.0, worst = 0.0;
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double want = bf16_to_f32(split_out[i]);
            if (fabs(want) > scale) scale = fabs(want);
            const double delta = fabs(want - bf16_to_f32(naive_out[i]));
            if (delta > worst) worst = delta;
        }
        printf("scale-64 linear split %ux%ux%u: max abs %.4g vs naive path "
               "(scale %.4g)\n", rows, k, n, worst, scale);
        require(worst <= 0.02 * (scale > 16.0 ? scale : 16.0),
                "un-fused scale-64 linear production shape diverges from "
                "the naive path");
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_weight);
        h3_gpu_tensor_free(t_split);
        h3_gpu_tensor_free(t_naive);
        free(input); free(weight); free(split_out); free(naive_out);
    }
}

// Row-tail coverage (splash's paddedRows contract): any rows passes
// the MMA gate (universal since K7 increment 8); the kernels read
// input up to align64(rows) and their store guard keeps writes inside
// the exact-sized output. The
// host supplies the padded capacity — a cached zero-tailed scratch
// copy for exact-sized caller tensors, pre-padded internal MLP
// scratch. Four cases:
//   A  f16  m64n128  4101x32x256   vs CPU fp32 (pad-scratch input)
//   B  bf16 m64n128  4101x32x256   vs CPU fp32 (pad-scratch input)
//   C  f16  m32n256  12291x4096x256 vs the naive 16x16 kernel (>8192:
//      the old f16 cliff regime, now riding the deterministic kernel)
//   D  bf16 MLP split 4101x128x256x256 split-vs-naive (exercises the
//      pre-padded internal act scratch feeding FC2)
// Counter assertions on the gated families prove the unaligned calls
// take the MMA path rather than silently falling back.
static void test_mma_linear_unaligned_rows(h3_gpu *gpu) {
    h3_gpu_caps caps;
    h3_gpu_get_caps(gpu, &caps);
    const int f16_gated = caps.apple7 && !caps.apple10;
    const int bf16_gated = caps.apple7 && !caps.apple10;
    h3_gpu_stats before, after;
    require(h3_gpu_get_stats(gpu, &before), "cannot read Metal statistics");

    // ---- A: f16 m64n128, rows=4101 vs CPU fp32 ----
    if (f16_gated) {
        const uint32_t rows = 4101, k = 32, n = 256;
        uint16_t *input = malloc((size_t)rows * k * sizeof(*input));
        uint16_t *weight = malloc((size_t)n * k * sizeof(*weight));
        uint16_t *bias = malloc((size_t)n * sizeof(*bias));
        float *reference = malloc((size_t)rows * n * sizeof(*reference));
        uint16_t *got = malloc((size_t)rows * n * sizeof(*got));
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
            bias[c] = f32_to_f16((float)(((int)((c * 3) % 7)) - 3) * 0.0625f);
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < n; c++) {
                float sum = f16_to_f32(bias[c]);
                for (size_t k2 = 0; k2 < k; k2++)
                    sum += f16_to_f32(input[r * k + k2]) *
                           f16_to_f32(weight[c * k + k2]);
                reference[r * n + c] = sum;
            }
        h3_gpu_tensor *t_input =
            h3_gpu_tensor_load(gpu, input, (size_t)rows * k, H3_GPU_F16);
        h3_gpu_tensor *t_weight =
            h3_gpu_tensor_load(gpu, weight, (size_t)n * k, H3_GPU_F16);
        h3_gpu_tensor *t_bias =
            h3_gpu_tensor_load(gpu, bias, n, H3_GPU_F16);
        h3_gpu_tensor *t_output =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_F16);
        require(t_input && t_weight && t_bias && t_output,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear(gpu, t_output, t_input, t_weight,
                                       t_bias, rows, k, n),
                    "mma linear f16 unaligned rows");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_output, got, (size_t)rows * n),
                "read failed");
        double worst = 0.0;
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double g = f16_to_f32(got[i]);
            if (!isfinite(g)) fail("f16 unaligned rows produced non-finite output");
            double delta = fabs(g - reference[i]);
            if (delta > worst) worst = delta;
        }
        printf("mma f16 unaligned (4101x32x256, bias): max abs %.4g vs "
               "CPU fp32\n", worst);
        require(worst < 0.02, "f16 unaligned rows exceed f16 rounding bound");
        require(h3_gpu_get_stats(gpu, &after),
                "cannot read Metal statistics");
        require(after.mma_linear_dispatches ==
                    before.mma_linear_dispatches + 1,
                "f16 unaligned rows did not take the MMA dispatch path");
        before = after;
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_weight);
        h3_gpu_tensor_free(t_bias);
        h3_gpu_tensor_free(t_output);
        free(input); free(weight); free(bias); free(reference); free(got);
    }

    // ---- B: bf16 m64n128, rows=4101 vs CPU fp32 ----
    if (bf16_gated) {
        const uint32_t rows = 4101, k = 32, n = 256;
        uint16_t *input = malloc((size_t)rows * k * sizeof(*input));
        uint16_t *weight = malloc((size_t)n * k * sizeof(*weight));
        uint16_t *bias = malloc((size_t)n * sizeof(*bias));
        float *reference = malloc((size_t)rows * n * sizeof(*reference));
        uint16_t *got = malloc((size_t)rows * n * sizeof(*got));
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
            bias[c] = f32_to_bf16((float)(((int)((c * 3) % 7)) - 3) * 0.0625f);
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < n; c++) {
                float sum = bf16_to_f32(bias[c]);
                for (size_t k2 = 0; k2 < k; k2++)
                    sum += bf16_to_f32(input[r * k + k2]) *
                           bf16_to_f32(weight[c * k + k2]);
                reference[r * n + c] = sum;
            }
        h3_gpu_tensor *t_input =
            h3_gpu_tensor_load(gpu, input, (size_t)rows * k, H3_GPU_BF16);
        h3_gpu_tensor *t_weight =
            h3_gpu_tensor_load(gpu, weight, (size_t)n * k, H3_GPU_BF16);
        h3_gpu_tensor *t_bias =
            h3_gpu_tensor_load(gpu, bias, n, H3_GPU_BF16);
        h3_gpu_tensor *t_output =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        require(t_input && t_weight && t_bias && t_output,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear(gpu, t_output, t_input, t_weight,
                                       t_bias, rows, k, n),
                    "mma linear bf16 unaligned rows");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_output, got, (size_t)rows * n),
                "read failed");
        double worst = 0.0;
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double g = bf16_to_f32(got[i]);
            if (!isfinite(g)) fail("bf16 unaligned rows produced non-finite output");
            double delta = fabs(g - reference[i]);
            if (delta > worst) worst = delta;
        }
        printf("mma bf16 unaligned (4101x32x256, bias): max abs %.4g vs "
               "CPU fp32\n", worst);
        require(worst < 0.01, "bf16 unaligned rows exceed bf16 rounding bound");
        require(h3_gpu_get_stats(gpu, &after),
                "cannot read Metal statistics");
        require(after.mma_linear_dispatches ==
                    before.mma_linear_dispatches + 1,
                "bf16 unaligned rows did not take the MMA dispatch path");
        before = after;
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_weight);
        h3_gpu_tensor_free(t_bias);
        h3_gpu_tensor_free(t_output);
        free(input); free(weight); free(bias); free(reference); free(got);
    }

    // ---- C: f16 m32n256, rows=12291 vs naive 16x16 (cliff regime) ----
    if (f16_gated) {
        const uint32_t rows = 12291, k = 4096, n = 256;
        uint16_t *input = malloc((size_t)rows * k * sizeof(*input));
        uint16_t *weight = malloc((size_t)n * k * sizeof(*weight));
        uint16_t *naive_out = malloc((size_t)rows * n * sizeof(*naive_out));
        uint16_t *mma_out = malloc((size_t)rows * n * sizeof(*mma_out));
        require(input && weight && naive_out && mma_out,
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
            h3_gpu_tensor_load(gpu, input, (size_t)rows * k, H3_GPU_F16);
        h3_gpu_tensor *t_weight =
            h3_gpu_tensor_load(gpu, weight, (size_t)n * k, H3_GPU_F16);
        h3_gpu_tensor *t_naive =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_F16);
        h3_gpu_tensor *t_mma =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_F16);
        require(t_input && t_weight && t_naive && t_mma,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        dev_disable_mma_linear(1);
        require_gpu(gpu, h3_gpu_linear(gpu, t_naive, t_input, t_weight, NULL,
                                       rows, k, n),
                    "MPS linear f16 unaligned reference");
        require(h3_gpu_submit(gpu), "submit failed");
        dev_disable_mma_linear(0);
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear(gpu, t_mma, t_input, t_weight, NULL,
                                       rows, k, n),
                    "mma linear f16 unaligned cliff-regime rows");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_get_stats(gpu, &after),
                "cannot read Metal statistics");
        require(after.mma_linear_dispatches ==
                    before.mma_linear_dispatches + 1,
                "f16 cliff-regime unaligned rows did not take the MMA path");
        before = after;
        require(h3_gpu_tensor_read(t_naive, naive_out, (size_t)rows * n),
                "read failed");
        require(h3_gpu_tensor_read(t_mma, mma_out, (size_t)rows * n),
                "read failed");
        double worst = 0.0;
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double g = f16_to_f32(mma_out[i]);
            if (!isfinite(g)) fail("f16 cliff-regime unaligned rows produced non-finite output");
            double delta = fabs(g - (double)f16_to_f32(naive_out[i]));
            if (delta > worst) worst = delta;
        }
        printf("mma f16 unaligned cliff regime (12291x4096x256): max abs "
               "%.4g vs naive 16x16\n", worst);
        require(worst < 0.02,
                "f16 cliff-regime unaligned rows diverge from the naive 16x16 kernel");
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_weight);
        h3_gpu_tensor_free(t_naive);
        h3_gpu_tensor_free(t_mma);
        free(input); free(weight); free(naive_out); free(mma_out);
    }

    // ---- D: bf16 MLP split, rows=4101, split-vs-graph ----
    if (bf16_gated) {
        const uint32_t rows = 4101, k = 128, hidden = 256, n = 256;
        const size_t fc1_width = (size_t)hidden * 2;
        uint16_t *input = malloc((size_t)rows * k * sizeof(*input));
        uint16_t *fc1 = malloc(fc1_width * k * sizeof(*fc1));
        uint16_t *fc2 = malloc((size_t)n * hidden * sizeof(*fc2));
        uint16_t *split_out = malloc((size_t)rows * n * sizeof(*split_out));
        uint16_t *naive_out = malloc((size_t)rows * n * sizeof(*naive_out));
        require(input && fc1 && fc2 && split_out && naive_out,
                "host allocation failed");
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < k; c++)
                input[r * k + c] = f32_to_bf16(
                    (float)(((int)((r * 7 + c * 3) % 17)) - 8) * 0.0625f);
        for (size_t c = 0; c < fc1_width; c++)
            for (size_t k2 = 0; k2 < k; k2++)
                fc1[c * k + k2] = f32_to_bf16(
                    (float)(((int)((c * 5 + k2 * 11) % 13)) - 6) * 0.03125f);
        for (size_t c = 0; c < n; c++)
            for (size_t k2 = 0; k2 < hidden; k2++)
                fc2[c * hidden + k2] = f32_to_bf16(
                    (float)(((int)((c * 3 + k2 * 7) % 11)) - 5) * 0.03125f);
        h3_gpu_tensor *t_input =
            h3_gpu_tensor_load(gpu, input, (size_t)rows * k, H3_GPU_BF16);
        h3_gpu_tensor *t_fc1 =
            h3_gpu_tensor_load(gpu, fc1, fc1_width * k, H3_GPU_BF16);
        h3_gpu_tensor *t_fc2 =
            h3_gpu_tensor_load(gpu, fc2, (size_t)n * hidden, H3_GPU_BF16);
        h3_gpu_tensor *t_split =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        h3_gpu_tensor *t_naive =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        require(t_input && t_fc1 && t_fc2 && t_split && t_naive,
                "tensor allocation failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_mlp(gpu, t_split, t_input, t_fc1, t_fc2,
                                    rows, k, hidden, n),
                    "un-fused bf16 MLP unaligned rows");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_get_stats(gpu, &after),
                "cannot read Metal statistics");
        require(after.mma_linear_dispatches ==
                    before.mma_linear_dispatches + 2,
                "bf16 MLP unaligned rows did not take the MMA dispatch path");
        before = after;
        require(h3_gpu_tensor_read(t_split, split_out, (size_t)rows * n),
                "read failed");
        dev_disable_mma_linear(1);
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_mlp(gpu, t_naive, t_input, t_fc1, t_fc2,
                                    rows, k, hidden, n),
                    "naive bf16 MLP unaligned reference");
        require(h3_gpu_submit(gpu), "submit failed");
        dev_disable_mma_linear(0);
        require(h3_gpu_tensor_read(t_naive, naive_out, (size_t)rows * n),
                "read failed");
        double scale = 0.0, worst = 0.0;
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double g = bf16_to_f32(split_out[i]);
            if (!isfinite(g)) fail("bf16 MLP unaligned rows produced non-finite output");
            const double want = bf16_to_f32(naive_out[i]);
            if (fabs(want) > scale) scale = fabs(want);
            const double delta = fabs(g - want);
            if (delta > worst) worst = delta;
        }
        printf("bf16 MLP split unaligned (4101x128x256x256): max abs %.4g "
               "vs naive path (scale %.4g)\n", worst, scale);
        require(worst <= 0.02 * (scale > 16.0 ? scale : 16.0),
                "bf16 MLP unaligned rows diverge from the naive path");
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_fc1);
        h3_gpu_tensor_free(t_fc2);
        h3_gpu_tensor_free(t_split);
        h3_gpu_tensor_free(t_naive);
        free(input); free(fc1); free(fc2); free(split_out); free(naive_out);
    }
}

// K7 increment 8/10: the routing contract. Since increment 8 the MMA
// tiles are the universal linear kernel (family 7-9, f16/bf16/f32,
// K % 32 == 0, rows >= 32, N >= 256); increment 10 added the measured
// small-shape floor (rows < 32 or N < 256 -> naive 16x16) and removed
// MPSGraph from every linear function. Dispatch-level cases:
//   U1  bf16 m32n256  513x4096x256 bias — off-tile rows plus the
//       row-tail pad blit (align64(513) = 576), vs the naive 16x16
//       kernel through the dev-disable-mma-linear toggle; MMA +1.
//   U2  bf16 m64n128  129x64x260 bias — N tail (260 = 2x128 + 4:
//       clamped weight rows feed only outputs the store guard drops)
//       plus a row-tail blit, vs the CPU fp32 reference; exact on
//       small-integer data; MMA counter +1.
//   U3  16x16 kernel  64x33x256 bias — K % 32 == 1 declines the gate;
//       the shape falls through to the 16x16 direct kernel; direct
//       counter +1, MMA/MPS must not advance.
//   U4  16x16 kernel  16x64x512 and 64x64x128 — the increment-10
//       small-shape floor: rows < 32 (U4a) and N < 256 (U4b) decline
//       the gate even when K and the other dimension are tile-legal;
//       direct +1, MMA/MPS must not advance.
// Output checks hold on every family; the U1/U2 counter checks
// require the gate (family 7-9). Each case reads its own stats
// snapshot so the assertions stay self-contained. No fixture needed —
// runs unconditionally under make test.
static void test_mma_linear_universal(h3_gpu *gpu) {
    h3_gpu_caps caps;
    h3_gpu_get_caps(gpu, &caps);
    const int gated = caps.apple7 && !caps.apple10;
    h3_gpu_stats before, after;

    // ---- U1: off-gate rows, m32n256 pick (K >= 4096, N % 256 == 0) ----
    {
        const uint32_t rows = 513, k = 4096, n = 256;
        uint16_t *input = malloc((size_t)rows * k * sizeof(*input));
        uint16_t *weight = malloc((size_t)n * k * sizeof(*weight));
        uint16_t *bias = malloc((size_t)n * sizeof(*bias));
        uint16_t *naive_out = malloc((size_t)rows * n * sizeof(*naive_out));
        uint16_t *mma_out = malloc((size_t)rows * n * sizeof(*mma_out));
        require(input && weight && bias && naive_out && mma_out,
                "host allocation failed");
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < k; c++)
                input[r * k + c] = f32_to_bf16(
                    (float)(((int)((r * 11 + c * 7) % 19)) - 9) * 0.0625f);
        for (size_t c = 0; c < n; c++)
            for (size_t k2 = 0; k2 < k; k2++)
                weight[c * k + k2] = f32_to_bf16(
                    (float)(((int)((c * 13 + k2 * 5) % 23)) - 11) *
                    0.03125f);
        for (size_t c = 0; c < n; c++)
            bias[c] = f32_to_bf16(
                (float)(((int)((c * 3) % 7)) - 3) * 0.0625f);
        h3_gpu_tensor *t_input =
            h3_gpu_tensor_load(gpu, input, (size_t)rows * k, H3_GPU_BF16);
        h3_gpu_tensor *t_weight =
            h3_gpu_tensor_load(gpu, weight, (size_t)n * k, H3_GPU_BF16);
        h3_gpu_tensor *t_bias =
            h3_gpu_tensor_load(gpu, bias, n, H3_GPU_BF16);
        h3_gpu_tensor *t_naive =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        h3_gpu_tensor *t_mma =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        require(t_input && t_weight && t_bias && t_naive && t_mma,
                "tensor allocation failed");
        require(h3_gpu_get_stats(gpu, &before),
                "cannot read Metal statistics");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        dev_disable_mma_linear(1);
        require_gpu(gpu, h3_gpu_linear(gpu, t_naive, t_input, t_weight,
                                       t_bias, rows, k, n),
                    "MPS linear universal U1 reference");
        dev_disable_mma_linear(0);
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_naive, naive_out, (size_t)rows * n),
                "read failed");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear(gpu, t_mma, t_input, t_weight,
                                       t_bias, rows, k, n),
                    "mma linear universal U1");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_mma, mma_out, (size_t)rows * n),
                "read failed");
        double worst = 0.0, scale = 0.0;
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double want = bf16_to_f32(naive_out[i]);
            if (!isfinite(bf16_to_f32(mma_out[i])))
                fail("bf16 off-gate rows produced non-finite output");
            const double delta = fabs(bf16_to_f32(mma_out[i]) - want);
            if (delta > worst) worst = delta;
            if (fabs(want) > scale) scale = fabs(want);
        }
        printf("mma bf16 off-gate rows (513x4096x256, bias): max abs %.4g "
               "vs naive 16x16 (scale %.4g)\n", worst, scale);
        require(worst <= 0.01 * (scale > 1.0 ? scale : 1.0),
                "bf16 off-gate rows diverge from the naive 16x16 kernel");
        if (gated) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches ==
                        before.mma_linear_dispatches + 1,
                    "off-gate rows did not take the MMA dispatch path");
        }
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_weight);
        h3_gpu_tensor_free(t_bias);
        h3_gpu_tensor_free(t_naive);
        h3_gpu_tensor_free(t_mma);
        free(input); free(weight); free(bias);
        free(naive_out); free(mma_out);
    }

    // ---- U2: N tail + row tail, m64n128, vs CPU fp32 ----
    {
        const uint32_t rows = 129, k = 64, n = 260;
        uint16_t *input = malloc((size_t)rows * k * sizeof(*input));
        uint16_t *weight = malloc((size_t)n * k * sizeof(*weight));
        uint16_t *bias = malloc((size_t)n * sizeof(*bias));
        uint16_t *reference = malloc((size_t)rows * n * sizeof(*reference));
        uint16_t *got = malloc((size_t)rows * n * sizeof(*got));
        require(input && weight && bias && reference && got,
                "host allocation failed");
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < k; c++)
                input[r * k + c] = f32_to_bf16(
                    (float)(((int)((r * 7 + c * 3) % 17)) - 8) * 0.0625f);
        for (size_t c = 0; c < n; c++)
            for (size_t k2 = 0; k2 < k; k2++)
                weight[c * k + k2] = f32_to_bf16(
                    (float)(((int)((c * 5 + k2 * 11) % 13)) - 6) *
                    0.03125f);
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
            h3_gpu_tensor_load(gpu, input, (size_t)rows * k, H3_GPU_BF16);
        h3_gpu_tensor *t_weight =
            h3_gpu_tensor_load(gpu, weight, (size_t)n * k, H3_GPU_BF16);
        h3_gpu_tensor *t_bias =
            h3_gpu_tensor_load(gpu, bias, n, H3_GPU_BF16);
        h3_gpu_tensor *t_output =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        require(t_input && t_weight && t_bias && t_output,
                "tensor allocation failed");
        require(h3_gpu_get_stats(gpu, &before),
                "cannot read Metal statistics");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear(gpu, t_output, t_input, t_weight,
                                       t_bias, rows, k, n),
                    "mma linear universal U2");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_output, got, (size_t)rows * n),
                "read failed");
        double worst = 0.0;
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double g = bf16_to_f32(got[i]);
            if (!isfinite(g))
                fail("bf16 N-tail rows produced non-finite output");
            const double delta = fabs(g - bf16_to_f32(reference[i]));
            if (delta > worst) worst = delta;
        }
        printf("mma bf16 N tail (129x64x260, bias): max abs %.4g vs CPU fp32\n",
               worst);
        // Small-integer data: every product and partial sum is exact
        // in fp32, so the kernel must match the reference bit for bit.
        require(worst == 0.0, "bf16 N-tail rows diverge from the CPU reference");
        if (gated) {
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.mma_linear_dispatches ==
                        before.mma_linear_dispatches + 1,
                    "N-tail rows did not take the MMA dispatch path");
        }
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_weight);
        h3_gpu_tensor_free(t_bias);
        h3_gpu_tensor_free(t_output);
        free(input); free(weight); free(bias); free(reference); free(got);
    }

    // ---- U3: K % 32 != 0 declines the gate -> 16x16 direct ----
    {
        const uint32_t rows = 64, k = 33, n = 256;
        uint16_t *input = malloc((size_t)rows * k * sizeof(*input));
        uint16_t *weight = malloc((size_t)n * k * sizeof(*weight));
        uint16_t *bias = malloc((size_t)n * sizeof(*bias));
        uint16_t *reference = malloc((size_t)rows * n * sizeof(*reference));
        uint16_t *got = malloc((size_t)rows * n * sizeof(*got));
        require(input && weight && bias && reference && got,
                "host allocation failed");
        for (size_t r = 0; r < rows; r++)
            for (size_t c = 0; c < k; c++)
                input[r * k + c] = f32_to_bf16(
                    (float)(((int)((r * 7 + c * 3) % 17)) - 8) * 0.0625f);
        for (size_t c = 0; c < n; c++)
            for (size_t k2 = 0; k2 < k; k2++)
                weight[c * k + k2] = f32_to_bf16(
                    (float)(((int)((c * 5 + k2 * 11) % 13)) - 6) *
                    0.03125f);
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
            h3_gpu_tensor_load(gpu, input, (size_t)rows * k, H3_GPU_BF16);
        h3_gpu_tensor *t_weight =
            h3_gpu_tensor_load(gpu, weight, (size_t)n * k, H3_GPU_BF16);
        h3_gpu_tensor *t_bias =
            h3_gpu_tensor_load(gpu, bias, n, H3_GPU_BF16);
        h3_gpu_tensor *t_output =
            h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
        require(t_input && t_weight && t_bias && t_output,
                "tensor allocation failed");
        require(h3_gpu_get_stats(gpu, &before),
                "cannot read Metal statistics");
        require(h3_gpu_begin(gpu), "begin command stream failed");
        require_gpu(gpu, h3_gpu_linear(gpu, t_output, t_input, t_weight,
                                       t_bias, rows, k, n),
                    "16x16 linear universal U3");
        require(h3_gpu_submit(gpu), "submit failed");
        require(h3_gpu_tensor_read(t_output, got, (size_t)rows * n),
                "read failed");
        double worst = 0.0;
        for (size_t i = 0; i < (size_t)rows * n; i++) {
            const double g = bf16_to_f32(got[i]);
            if (!isfinite(g))
                fail("16x16 K%32!=0 rows produced non-finite output");
            const double delta = fabs(g - bf16_to_f32(reference[i]));
            if (delta > worst) worst = delta;
        }
        printf("16x16 K%%32!=0 fall-through (64x33x256, bias): max abs %.4g "
               "vs CPU fp32\n", worst);
        require(worst == 0.0,
                "16x16 K%32!=0 rows diverge from the CPU reference");
        // Family-independent: the gate declines K % 32 != 0 everywhere,
        // so the shape must ride the 16x16 direct kernel on any family.
        require(h3_gpu_get_stats(gpu, &after),
                "cannot read Metal statistics");
        require(after.direct_dispatches == before.direct_dispatches + 1 &&
                    after.mma_linear_dispatches ==
                        before.mma_linear_dispatches &&
                    after.mps_linear_dispatches ==
                        before.mps_linear_dispatches,
                "K%32!=0 shape did not take the 16x16 fall-through path");
        h3_gpu_tensor_free(t_input);
        h3_gpu_tensor_free(t_weight);
        h3_gpu_tensor_free(t_bias);
        h3_gpu_tensor_free(t_output);
        free(input); free(weight); free(bias); free(reference); free(got);
    }

    // ---- U4: small-shape floor declines the gate -> 16x16 direct ----
    // K7 increment 10 measured floor (2026-12-13): rows < 32 (U4a) or
    // N < 256 (U4b) ride the naive 16x16 kernel even when K and the
    // other dimension are tile-legal — these dispatch-bound shapes
    // measure 1.0-1.2x in naive's favor. Family-independent: the
    // floor applies on every family (below 7 the gate declines all
    // dtypes anyway).
    {
        const struct { uint32_t rows, k, n; } u4_cases[2] = {
            {16, 64, 512}, {64, 64, 128},
        };
        for (int u4_case = 0; u4_case < 2; u4_case++) {
            const uint32_t rows = u4_cases[u4_case].rows;
            const uint32_t k = u4_cases[u4_case].k;
            const uint32_t n = u4_cases[u4_case].n;
            uint16_t *input = malloc((size_t)rows * k * sizeof(*input));
            uint16_t *weight = malloc((size_t)n * k * sizeof(*weight));
            uint16_t *bias = malloc((size_t)n * sizeof(*bias));
            uint16_t *reference = malloc((size_t)rows * n * sizeof(*reference));
            uint16_t *got = malloc((size_t)rows * n * sizeof(*got));
            require(input && weight && bias && reference && got,
                    "host allocation failed");
            for (size_t r = 0; r < rows; r++)
                for (size_t c = 0; c < k; c++)
                    input[r * k + c] = f32_to_bf16(
                        (float)(((int)((r * 7 + c * 3) % 17)) - 8) * 0.0625f);
            for (size_t c = 0; c < n; c++)
                for (size_t k2 = 0; k2 < k; k2++)
                    weight[c * k + k2] = f32_to_bf16(
                        (float)(((int)((c * 5 + k2 * 11) % 13)) - 6) *
                        0.03125f);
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
                h3_gpu_tensor_load(gpu, input, (size_t)rows * k, H3_GPU_BF16);
            h3_gpu_tensor *t_weight =
                h3_gpu_tensor_load(gpu, weight, (size_t)n * k, H3_GPU_BF16);
            h3_gpu_tensor *t_bias =
                h3_gpu_tensor_load(gpu, bias, n, H3_GPU_BF16);
            h3_gpu_tensor *t_output =
                h3_gpu_tensor_new(gpu, (size_t)rows * n, H3_GPU_BF16);
            require(t_input && t_weight && t_bias && t_output,
                    "tensor allocation failed");
            require(h3_gpu_get_stats(gpu, &before),
                    "cannot read Metal statistics");
            require(h3_gpu_begin(gpu), "begin command stream failed");
            require_gpu(gpu, h3_gpu_linear(gpu, t_output, t_input, t_weight,
                                           t_bias, rows, k, n),
                        "16x16 linear universal U4");
            require(h3_gpu_submit(gpu), "submit failed");
            require(h3_gpu_tensor_read(t_output, got, (size_t)rows * n),
                    "read failed");
            double worst = 0.0;
            for (size_t i = 0; i < (size_t)rows * n; i++) {
                const double g = bf16_to_f32(got[i]);
                if (!isfinite(g))
                    fail("16x16 small-shape floor produced non-finite "
                         "output");
                const double delta = fabs(g - bf16_to_f32(reference[i]));
                if (delta > worst) worst = delta;
            }
            printf("16x16 small-shape floor %c (%ux%ux%u, bias): max abs "
                   "%.4g vs CPU fp32\n",
                   u4_case ? 'b' : 'a', rows, k, n, worst);
            // Small-integer data: every product and partial sum is
            // exact in fp32, so the kernel must match bit for bit.
            require(worst == 0.0,
                    "16x16 small-shape floor rows diverge from the CPU "
                    "reference");
            require(h3_gpu_get_stats(gpu, &after),
                    "cannot read Metal statistics");
            require(after.direct_dispatches == before.direct_dispatches + 1 &&
                        after.mma_linear_dispatches ==
                            before.mma_linear_dispatches &&
                        after.mps_linear_dispatches ==
                            before.mps_linear_dispatches,
                    "small-shape floor shape did not take the 16x16 "
                    "fall-through path");
            h3_gpu_tensor_free(t_input);
            h3_gpu_tensor_free(t_weight);
            h3_gpu_tensor_free(t_bias);
            h3_gpu_tensor_free(t_output);
            free(input); free(weight); free(bias); free(reference); free(got);
        }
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
    test_linear_bf16(gpu);
    test_mlp_split_f16(gpu);
    test_mlp_split_bf16(gpu);
    test_linear_split_scale_64_f16(gpu);
    test_mma_linear_unaligned_rows(gpu);
    test_mma_linear_universal(gpu);
    h3_gpu_free(gpu);
    puts("ok: simdgroup MMA F16/BF16 linear and the un-fused f16/bf16 MLPs "
         "and scale-64 linear match references at both tiles, including "
         "unaligned row tails and the off-gate / N-tail / K%32!=0 / "
         "small-shape-floor routing contract");
    return 0;
}