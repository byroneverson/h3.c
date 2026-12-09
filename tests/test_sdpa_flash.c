// K7 increment 4: register-MMA flash attention (bf16) dispatch test —
// h3_gpu_sdpa_flash_bf16 (h3_sdpa_flash_bf16 + h3_sdpa_vt_bf16 in
// h3_shaders.metal), adapted from splash-m1's Apple7/8 register-matrix
// paged attention.
//
// Synthetic shapes at the dispatch gate (bf16, head_dim 128, family
// 7-9) checked against an fp64 CPU reference: S=33 exercises the
// sequence-tail masking and the zero-padded V^T staging, S=129 and
// S=577 exercise multi-tile online-softmax rescaling, and S=96 with
// output_head_major exercises the native [head,row,dimension] store
// the int8 attention-output projection consumes. Input values are
// deterministic and exact in bf16; the reference accumulates in fp64
// and rounds at the bf16 store, so agreement is at the bf16 ulp level.
// On gated machines the test also asserts both dispatches advanced the
// counter; elsewhere the gate correctly returns 0 and the test skips.
// No fixture needed — runs unconditionally under make test.
#include "h3_gpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fail(const char *message) {
    fprintf(stderr, "FAIL tests/test_sdpa_flash.c: %s\n", message);
    exit(1);
}

static void require(int condition, const char *message) {
    if (!condition) fail(message);
}

static void require_gpu(h3_gpu *gpu, int condition, const char *operation) {
    if (condition) return;
    fprintf(stderr, "FAIL tests/test_sdpa_flash.c: %s: %s\n", operation,
            h3_gpu_error(gpu));
    exit(1);
}

static uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float bf16_to_f32(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

// Full non-causal attention over all S keys, fp64 accumulation, row-
// major [row, head, dim] inputs like the M1 bf16 DiT path (the fused
// QKV producer leaves the head-major flag off on family 7-9).
static void cpu_attention(const uint16_t *query, const uint16_t *key,
                          const uint16_t *value, uint32_t sequence,
                          uint32_t heads, uint32_t head_dim,
                          int output_head_major, uint16_t *out) {
    double *scores = malloc((size_t)sequence * sizeof(*scores));
    require(scores != NULL, "reference allocation failed");
    for (uint32_t h = 0; h < heads; h++)
        for (uint32_t r = 0; r < sequence; r++) {
            double max = -INFINITY;
            for (uint32_t c = 0; c < sequence; c++) {
                double dot = 0.0;
                for (uint32_t d = 0; d < head_dim; d++)
                    dot += (double)bf16_to_f32(query[((size_t)r * heads + h) *
                                                         head_dim + d]) *
                           (double)bf16_to_f32(key[((size_t)c * heads + h) *
                                                        head_dim + d]);
                scores[c] = dot / sqrt((double)head_dim);
                if (scores[c] > max) max = scores[c];
            }
            double sum = 0.0;
            for (uint32_t c = 0; c < sequence; c++)
                sum += exp(scores[c] - max);
            for (uint32_t d = 0; d < head_dim; d++) {
                double acc = 0.0;
                for (uint32_t c = 0; c < sequence; c++)
                    acc += exp(scores[c] - max) / sum *
                           (double)bf16_to_f32(value[((size_t)c * heads + h) *
                                                         head_dim + d]);
                const size_t o = output_head_major
                    ? ((size_t)h * sequence + r) * head_dim + d
                    : ((size_t)r * heads + h) * head_dim + d;
                out[o] = f32_to_bf16((float)acc);
            }
        }
    free(scores);
}

static void run_flash_case(h3_gpu *gpu, uint32_t sequence, uint32_t heads,
                           int output_head_major, const char *name) {
    const int family = h3_gpu_family(gpu);
    if (family < 7 || family > 9) {
        printf("note: %s skipped (flash attention gate is family 7-9)\n",
               name);
        return;
    }
    const uint32_t head_dim = 128;
    const size_t count = (size_t)sequence * heads * head_dim;
    uint16_t *query = malloc(count * sizeof(*query));
    uint16_t *key = malloc(count * sizeof(*key));
    uint16_t *value = malloc(count * sizeof(*value));
    uint16_t *reference = malloc(count * sizeof(*reference));
    uint16_t *got = malloc(count * sizeof(*got));
    require(query && key && value && reference && got,
            "host allocation failed");
    for (size_t i = 0; i < count; i++) {
        const float x = (float)((int)((i * 37) % 201) - 100) / 100.0f;
        query[i] = f32_to_bf16(x);
        key[i] = f32_to_bf16(x * 0.5f);
        value[i] = f32_to_bf16(x * 0.25f);
    }
    cpu_attention(query, key, value, sequence, heads, head_dim,
                  output_head_major, reference);
    h3_gpu_tensor *t_query =
        h3_gpu_tensor_load(gpu, query, count, H3_GPU_BF16);
    h3_gpu_tensor *t_key = h3_gpu_tensor_load(gpu, key, count, H3_GPU_BF16);
    h3_gpu_tensor *t_value =
        h3_gpu_tensor_load(gpu, value, count, H3_GPU_BF16);
    h3_gpu_tensor *t_output =
        h3_gpu_tensor_new(gpu, count, H3_GPU_BF16);
    require(t_query && t_key && t_value && t_output,
            "tensor allocation failed");
    h3_gpu_stats before, after;
    require(h3_gpu_get_stats(gpu, &before), "cannot read Metal statistics");
    require(h3_gpu_begin(gpu), "begin command stream failed");
    require_gpu(gpu,
                h3_gpu_sdpa_flash_bf16(gpu, t_output, t_query, t_key,
                                       t_value, sequence, heads, head_dim,
                                       1.0f / sqrtf((float)head_dim),
                                       output_head_major),
                name);
    require(h3_gpu_submit(gpu), "submit failed");
    require(h3_gpu_get_stats(gpu, &after), "cannot read Metal statistics");
    require(after.direct_dispatches >= before.direct_dispatches + 2,
            "flash attention dispatches did not advance");
    require(h3_gpu_tensor_read(t_output, got, count), "read failed");
    double worst = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < count; i++) {
        const double delta = fabs((double)bf16_to_f32(got[i]) -
                                  (double)bf16_to_f32(reference[i]));
        if (delta > worst) {
            worst = delta;
            worst_i = i;
        }
    }
    if (!(worst < 0.01)) {
        fprintf(stderr,
                "FAIL tests/test_sdpa_flash.c: %s: max abs %g at %zu "
                "(got %g, reference %g)\n",
                name, worst, worst_i, (double)bf16_to_f32(got[worst_i]),
                (double)bf16_to_f32(reference[worst_i]));
        exit(1);
    }
    printf("  %s: max abs %.3g\n", name, worst);
    h3_gpu_tensor_free(t_query);
    h3_gpu_tensor_free(t_key);
    h3_gpu_tensor_free(t_value);
    h3_gpu_tensor_free(t_output);
    free(query);
    free(key);
    free(value);
    free(reference);
    free(got);
}

int main(void) {
    char error[512];
    h3_gpu *gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!gpu) {
        fprintf(stderr, "FAIL tests/test_sdpa_flash.c: %s\n", error);
        return 1;
    }
    run_flash_case(gpu, 33, 2, 0, "sdpa flash bf16 tail (S=33)");
    run_flash_case(gpu, 129, 4, 0, "sdpa flash bf16 multi-tile (S=129)");
    run_flash_case(gpu, 577, 2, 0, "sdpa flash bf16 rescale (S=577)");
    run_flash_case(gpu, 96, 4, 1,
                   "sdpa flash bf16 head-major output (S=96)");
    h3_gpu_free(gpu);
    puts("ok: register-MMA bf16 flash attention matches the fp64 reference "
         "at tail, multi-tile, and head-major-output shapes");
    return 0;
}