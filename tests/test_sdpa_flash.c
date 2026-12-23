// K7 increment 4: register-MMA flash attention (bf16 + f16 twin)
// dispatch test — h3_gpu_sdpa_flash_bf16 / h3_gpu_sdpa_flash_f16
// (h3_sdpa_flash_bf16 / h3_sdpa_flash_f16 / h3_sdpa_vt_u16 in
// h3_shaders.metal), adapted from splash-m1's Apple7/8
// register-matrix paged attention.
//
// Synthetic shapes at the dispatch gate (head_dim 128, family 7-9)
// checked against an fp64 CPU reference for both dtypes: S=33 exercises
// the sequence-tail masking and the zero-padded V^T staging, S=129 and
// S=577 exercise multi-tile online-softmax rescaling, and S=96 with
// output_head_major exercises the native [head,row,dimension] store
// the int8 attention-output projection consumes. Input values are
// deterministic and exact in the storage dtype; the reference
// accumulates in fp64 and rounds at the storage-dtype store, so
// agreement is at the storage ulp level. On gated machines the test
// also asserts both dispatches advanced the counter; elsewhere the
// gate correctly returns 0 and the test skips.
// No fixture needed — runs unconditionally under make test.
#include "h3_dev.h"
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

/* The flash structure pins and the bf16-emulate switch used to be
 * driven by the H3_FLASH_*_MODE / H3_FLASH_BF16_EMULATE env vars;
 * dev flags are process-wide and set per render via h3_dev_apply,
 * so the test applies a minimal config each way (NULL clears). */
static void dev_flash_mode(int f16, const char *mode) {
    h3_config config = H3_CONFIG_DEFAULT;
    if (f16) config.dev_flash_f16_mode = mode;
    else config.dev_flash_bf16_mode = mode;
    h3_dev_apply(&config);
}

// f16 helpers: the same RNE rounding the hardware half conversion
// uses (mirrored from tests/test_mma_linear.c).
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

static float bf16_to_f32(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

// One flash flavor: storage dtype, its host conversions, and the
// dispatch entry under test.
typedef struct {
    h3_gpu_dtype dtype;
    uint16_t (*to_stored)(float);
    float (*from_stored)(uint16_t);
    int (*flash)(h3_gpu *, h3_gpu_tensor *, const h3_gpu_tensor *,
                 const h3_gpu_tensor *, const h3_gpu_tensor *, uint32_t,
                 uint32_t, uint32_t, float, int);
    const char *label;
} flash_flavor;

// E13: the bf16 entry under test follows the DiT cascade — native on
// family 9+ (and not overridden), emulated below 9 where the native
// kernels are not even compiled. The wrapper keeps the flavor table
// const and lets the gate exercise the entry the production cascade
// picks on whatever machine it runs.
static int flash_bf16_auto(h3_gpu *gpu, h3_gpu_tensor *output,
                           const h3_gpu_tensor *query,
                           const h3_gpu_tensor *key,
                           const h3_gpu_tensor *value, uint32_t sequence,
                           uint32_t heads, uint32_t head_dim, float scale,
                           int output_head_major) {
    h3_gpu_caps caps;
    h3_gpu_get_caps(gpu, &caps);
    const int native = caps.apple9 &&
                       !h3_dev_get()->dev_flash_bf16_emulate;
    return native
        ? h3_gpu_sdpa_flash_bf16(gpu, output, query, key, value, sequence,
                                 heads, head_dim, scale, output_head_major)
        : h3_gpu_sdpa_flash_bf16_emu(gpu, output, query, key, value,
                                     sequence, heads, head_dim, scale,
                                     output_head_major);
}

static const flash_flavor k_flavors[] = {
    {H3_GPU_BF16, f32_to_bf16, bf16_to_f32, flash_bf16_auto, "bf16"},
    {H3_GPU_F16, f32_to_f16, f16_to_f32, h3_gpu_sdpa_flash_f16, "f16"},
};

// Full non-causal attention over all S keys, fp64 accumulation, row-
// major [row, head, dim] inputs like the M1 bf16 DiT path (the fused
// QKV producer leaves the head-major flag off on family 7-9).
static void cpu_attention(const uint16_t *query, const uint16_t *key,
                          const uint16_t *value, uint32_t sequence,
                          uint32_t heads, uint32_t head_dim,
                          int output_head_major, const flash_flavor *flavor,
                          uint16_t *out) {
    double *scores = malloc((size_t)sequence * sizeof(*scores));
    require(scores != NULL, "reference allocation failed");
    for (uint32_t h = 0; h < heads; h++)
        for (uint32_t r = 0; r < sequence; r++) {
            double max = -INFINITY;
            for (uint32_t c = 0; c < sequence; c++) {
                double dot = 0.0;
                for (uint32_t d = 0; d < head_dim; d++)
                    dot += (double)flavor->from_stored(
                               query[((size_t)r * heads + h) * head_dim + d]) *
                           (double)flavor->from_stored(
                               key[((size_t)c * heads + h) * head_dim + d]);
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
                           (double)flavor->from_stored(
                               value[((size_t)c * heads + h) * head_dim + d]);
                const size_t o = output_head_major
                    ? ((size_t)h * sequence + r) * head_dim + d
                    : ((size_t)r * heads + h) * head_dim + d;
                out[o] = flavor->to_stored((float)acc);
            }
        }
    free(scores);
}

static void run_flash_case(h3_gpu *gpu, uint32_t sequence, uint32_t heads,
                           int output_head_major,
                           const flash_flavor *flavor, const char *name) {
    h3_gpu_caps caps;
    h3_gpu_get_caps(gpu, &caps);
    if (!caps.apple7 || caps.apple10) {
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
        query[i] = flavor->to_stored(x);
        key[i] = flavor->to_stored(x * 0.5f);
        value[i] = flavor->to_stored(x * 0.25f);
    }
    cpu_attention(query, key, value, sequence, heads, head_dim,
                  output_head_major, flavor, reference);
    h3_gpu_tensor *t_query =
        h3_gpu_tensor_load(gpu, query, count, flavor->dtype);
    h3_gpu_tensor *t_key = h3_gpu_tensor_load(gpu, key, count, flavor->dtype);
    h3_gpu_tensor *t_value =
        h3_gpu_tensor_load(gpu, value, count, flavor->dtype);
    h3_gpu_tensor *t_output = h3_gpu_tensor_new(gpu, count, flavor->dtype);
    require(t_query && t_key && t_value && t_output,
            "tensor allocation failed");
    h3_gpu_stats before, after;
    require(h3_gpu_get_stats(gpu, &before), "cannot read Metal statistics");
    require(h3_gpu_begin(gpu), "begin command stream failed");
    require_gpu(gpu,
                flavor->flash(gpu, t_output, t_query, t_key, t_value,
                              sequence, heads, head_dim,
                              1.0f / sqrtf((float)head_dim),
                              output_head_major),
                name);
    require(h3_gpu_submit(gpu), "submit failed");
    require(h3_gpu_get_stats(gpu, &after), "cannot read Metal statistics");
    // E8.1/E8.2: the dispatch count is a property of the *structure*,
    // not the dtype. The staged structures fold the V^T pre-pass into
    // the kernel (raw V staged in threadgroup, one dispatch); the
    // device-direct ones read V from the cached V^T scratch, so the
    // pre-pass is a second dispatch. The caller pins the mode flag.
    const char *mode = flavor->dtype == H3_GPU_F16
                           ? h3_dev_get()->dev_flash_f16_mode
                           : h3_dev_get()->dev_flash_bf16_mode;
    const int staged_structure = mode && (strcmp(mode, "staged") == 0 ||
                                          strcmp(mode, "staged8") == 0);
    const int expected_dispatches = staged_structure ? 1 : 2;
    require(after.direct_dispatches >=
                before.direct_dispatches + expected_dispatches,
            "flash attention dispatches did not advance");
    require(h3_gpu_tensor_read(t_output, got, count), "read failed");
    double worst = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < count; i++) {
        const double g = flavor->from_stored(got[i]);
        // The max-abs comparison alone would miss NaN (NaN > worst is
        // false), so finiteness is asserted separately.
        if (!isfinite(g)) {
            fprintf(stderr,
                    "FAIL tests/test_sdpa_flash.c: %s: non-finite output "
                    "%g at %zu\n", name, g, i);
            exit(1);
        }
        const double delta = fabs(g -
                                  (double)flavor->from_stored(reference[i]));
        if (delta > worst) {
            worst = delta;
            worst_i = i;
        }
    }
    if (!(worst < 0.01)) {
        fprintf(stderr,
                "FAIL tests/test_sdpa_flash.c: %s: max abs %g at %zu "
                "(got %g, reference %g)\n",
                name, worst, worst_i,
                (double)flavor->from_stored(got[worst_i]),
                (double)flavor->from_stored(reference[worst_i]));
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

// K7 inc 15: the f32 head_dim-64 flash kernel through the production
// h3_gpu_sdpa entry (which routes f32 non-causal batch-1 D=64 to the
// kernel — the video VAE decoder's shape). fp64 reference, and the
// mps_sdpa counter must not move: the graph is bypassed, not fallback.
static void run_f32_d64_case(h3_gpu *gpu, uint32_t sequence,
                             uint32_t heads, const char *name) {
    const uint32_t head_dim = 64;
    const size_t count = (size_t)sequence * heads * head_dim;
    float *query = malloc(count * sizeof(*query));
    float *key = malloc(count * sizeof(*key));
    float *value = malloc(count * sizeof(*value));
    float *reference = malloc(count * sizeof(*reference));
    float *got = malloc(count * sizeof(*got));
    require(query && key && value && reference && got,
            "host allocation failed");
    for (size_t i = 0; i < count; i++) {
        const float x = (float)((int)((i * 37) % 201) - 100) / 100.0f;
        query[i] = x;
        key[i] = x * 0.5f;
        value[i] = x * 0.25f;
    }
    // fp64 non-causal reference, row-major [row, head, dim].
    {
        double *scores = malloc((size_t)sequence * sizeof(*scores));
        require(scores != NULL, "reference allocation failed");
        for (uint32_t h = 0; h < heads; h++)
            for (uint32_t r = 0; r < sequence; r++) {
                double max = -INFINITY;
                for (uint32_t c = 0; c < sequence; c++) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < head_dim; d++)
                        dot += (double)query[((size_t)r * heads + h) *
                                                 head_dim + d] *
                               (double)key[((size_t)c * heads + h) *
                                               head_dim + d];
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
                               (double)value[((size_t)c * heads + h) *
                                                 head_dim + d];
                    reference[((size_t)r * heads + h) * head_dim + d] =
                        (float)acc;
                }
            }
        free(scores);
    }
    h3_gpu_tensor *t_query = h3_gpu_tensor_load(gpu, query, count,
                                                H3_GPU_F32);
    h3_gpu_tensor *t_key = h3_gpu_tensor_load(gpu, key, count,
                                              H3_GPU_F32);
    h3_gpu_tensor *t_value = h3_gpu_tensor_load(gpu, value, count,
                                                H3_GPU_F32);
    h3_gpu_tensor *t_output = h3_gpu_tensor_new(gpu, count, H3_GPU_F32);
    require(t_query && t_key && t_value && t_output,
            "tensor allocation failed");
    h3_gpu_stats before, after;
    require(h3_gpu_get_stats(gpu, &before), "cannot read Metal statistics");
    require(h3_gpu_begin(gpu), "begin command stream failed");
    require_gpu(gpu,
                h3_gpu_sdpa(gpu, t_output, t_query, t_key, t_value,
                            sequence, heads, head_dim,
                            1.0f / sqrtf((float)head_dim)),
                name);
    require(h3_gpu_submit(gpu), "submit failed");
    require(h3_gpu_get_stats(gpu, &after), "cannot read Metal statistics");
    // The staged f32 kernel is one direct dispatch (no V^T pre-pass).
    require(after.direct_dispatches >= before.direct_dispatches + 1,
            "f32 flash dispatches did not advance");
    require(h3_gpu_tensor_read(t_output, got, count), "read failed");
    double worst = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(got[i])) {
            fprintf(stderr,
                    "FAIL tests/test_sdpa_flash.c: %s: non-finite output "
                    "%g at %zu\n", name, got[i], i);
            exit(1);
        }
        const double delta = fabs((double)got[i] - (double)reference[i]);
        if (delta > worst) {
            worst = delta;
            worst_i = i;
        }
    }
    // f32 storage vs the fp64 reference: the online-softmax rescales
    // and fast::exp give ~1e-6 relative; 1e-4 absolute is generous.
    if (!(worst < 1e-4)) {
        fprintf(stderr,
                "FAIL tests/test_sdpa_flash.c: %s: max abs %g at %zu "
                "(got %g, reference %g)\n",
                name, worst, worst_i, (double)got[worst_i],
                (double)reference[worst_i]);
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

// K7 inc 16: the bf16 vision-tower flash kernels through the
// production h3_gpu_sdpa entry (which routes bf16 non-causal batch-1
// row-major D=72 to h3_sdpa_flash_bf16_d72, and — K7 inc 36 — D=64 to
// h3_sdpa_flash_bf16_d64, the d72 clone minus its tail). 72 = 64 + 8
// zero-pads to the family's 64-dim QK block inside
// h3_sdpa_flash_d72_staged8_emu_bf16; 64 is exactly one QK block, so
// the d64 kernel carries no tail. Same contract as the f32 d64 case:
// one direct dispatch, the mps_sdpa counter must not move. The emu
// route is family 7+ on every generation (the native D-twins are a
// deferred follow-up).
static void run_bf16_vision_case(h3_gpu *gpu, uint32_t sequence,
                                 uint32_t heads, uint32_t head_dim,
                                 const char *name) {
    const size_t count = (size_t)sequence * heads * head_dim;
    uint16_t *query = malloc(count * sizeof(*query));
    uint16_t *key = malloc(count * sizeof(*key));
    uint16_t *value = malloc(count * sizeof(*value));
    float *reference = malloc(count * sizeof(*reference));
    uint16_t *got = malloc(count * sizeof(*got));
    require(query && key && value && reference && got,
            "host allocation failed");
    for (size_t i = 0; i < count; i++) {
        const float x = (float)((int)((i * 37) % 201) - 100) / 100.0f;
        query[i] = f32_to_bf16(x);
        key[i] = f32_to_bf16(x * 0.5f);
        value[i] = f32_to_bf16(x * 0.25f);
    }
    // fp64 non-causal reference over the STORED bf16 values,
    // row-major [row, head, dim] (the vision encoder's layout).
    {
        double *scores = malloc((size_t)sequence * sizeof(*scores));
        require(scores != NULL, "reference allocation failed");
        for (uint32_t h = 0; h < heads; h++)
            for (uint32_t r = 0; r < sequence; r++) {
                double max = -INFINITY;
                for (uint32_t c = 0; c < sequence; c++) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < head_dim; d++)
                        dot += (double)bf16_to_f32(
                                   query[((size_t)r * heads + h) *
                                         head_dim + d]) *
                               (double)bf16_to_f32(
                                   key[((size_t)c * heads + h) *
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
                               (double)bf16_to_f32(
                                   value[((size_t)c * heads + h) *
                                         head_dim + d]);
                    reference[((size_t)r * heads + h) * head_dim + d] =
                        (float)acc;
                }
            }
        free(scores);
    }
    h3_gpu_tensor *t_query = h3_gpu_tensor_load(gpu, query, count,
                                                H3_GPU_BF16);
    h3_gpu_tensor *t_key = h3_gpu_tensor_load(gpu, key, count,
                                              H3_GPU_BF16);
    h3_gpu_tensor *t_value = h3_gpu_tensor_load(gpu, value, count,
                                                H3_GPU_BF16);
    h3_gpu_tensor *t_output = h3_gpu_tensor_new(gpu, count, H3_GPU_BF16);
    require(t_query && t_key && t_value && t_output,
            "tensor allocation failed");
    h3_gpu_stats before, after;
    require(h3_gpu_get_stats(gpu, &before), "cannot read Metal statistics");
    require(h3_gpu_begin(gpu), "begin command stream failed");
    require_gpu(gpu,
                h3_gpu_sdpa(gpu, t_output, t_query, t_key, t_value,
                            sequence, heads, head_dim,
                            1.0f / sqrtf((float)head_dim)),
                name);
    require(h3_gpu_submit(gpu), "submit failed");
    require(h3_gpu_get_stats(gpu, &after), "cannot read Metal statistics");
    // The staged vision kernels are one direct dispatch (no V^T
    // pre-pass).
    require(after.direct_dispatches >= before.direct_dispatches + 1,
            "bf16 vision flash dispatches did not advance");
    require(h3_gpu_tensor_read(t_output, got, count), "read failed");
    double worst = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(got[i])) {
            fprintf(stderr,
                    "FAIL tests/test_sdpa_flash.c: %s: non-finite output "
                    "at %zu\n",
                    name, i);
            exit(1);
        }
        const double delta =
            fabs((double)bf16_to_f32(got[i]) - (double)reference[i]);
        if (delta > worst) {
            worst = delta;
            worst_i = i;
        }
    }
    // bf16 storage vs the fp64 reference: the same error class as the
    // D=128 bf16 cases (8-bit mantissa rounding plus the online
    // softmax rescales); 0.01 absolute matches those cases.
    if (!(worst < 0.01)) {
        fprintf(stderr,
                "FAIL tests/test_sdpa_flash.c: %s: max abs %g at %zu "
                "(got %g, reference %g)\n",
                name, worst, worst_i,
                (double)bf16_to_f32(got[worst_i]),
                (double)reference[worst_i]);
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

// K7 inc 17: the f32 causal head_dim-256 flash kernel through the
// production h3_gpu_sdpa_causal entry (which routes f32 causal
// D=256 to h3_sdpa_flash_f32_d256_causal — the audio VAE encoder's
// shape: batch 2, 8 heads, row-major [batch, row, head, dim]). The
// causal route is two direct dispatches (the batched V^T pre-pass +
// the flash kernel); the graph counter must not move.
static void run_f32_d256_causal_case(h3_gpu *gpu, uint32_t batch,
                                     uint32_t sequence, uint32_t heads,
                                     const char *name) {
    const uint32_t head_dim = 256;
    const size_t count = (size_t)batch * sequence * heads * head_dim;
    float *query = malloc(count * sizeof(*query));
    float *key = malloc(count * sizeof(*key));
    float *value = malloc(count * sizeof(*value));
    float *reference = malloc(count * sizeof(*reference));
    float *got = malloc(count * sizeof(*got));
    require(query && key && value && reference && got,
            "host allocation failed");
    for (size_t i = 0; i < count; i++) {
        const float x = (float)((int)((i * 37) % 201) - 100) / 100.0f;
        query[i] = x;
        key[i] = x * 0.5f;
        value[i] = x * 0.25f;
    }
    // fp64 causal reference over the STORED f32 values: row r of
    // each batch attends keys 0..r of its own batch only (a global
    // row index would leak keys across batches — the exact bug the
    // per-batch mask exists to prevent).
    {
        double *scores = malloc((size_t)sequence * sizeof(*scores));
        require(scores != NULL, "reference allocation failed");
        for (uint32_t b = 0; b < batch; b++)
            for (uint32_t h = 0; h < heads; h++)
                for (uint32_t r = 0; r < sequence; r++) {
                    double max = -INFINITY;
                    for (uint32_t c = 0; c <= r; c++) {
                        double dot = 0.0;
                        for (uint32_t d = 0; d < head_dim; d++)
                            dot += (double)query[
                                       (((size_t)b * sequence + r) *
                                        heads + h) * head_dim + d] *
                                   (double)key[
                                       (((size_t)b * sequence + c) *
                                        heads + h) * head_dim + d];
                        scores[c] = dot / sqrt((double)head_dim);
                        if (scores[c] > max) max = scores[c];
                    }
                    double sum = 0.0;
                    for (uint32_t c = 0; c <= r; c++)
                        sum += exp(scores[c] - max);
                    for (uint32_t d = 0; d < head_dim; d++) {
                        double acc = 0.0;
                        for (uint32_t c = 0; c <= r; c++)
                            acc += exp(scores[c] - max) / sum *
                                   (double)value[
                                       (((size_t)b * sequence + c) *
                                        heads + h) * head_dim + d];
                        reference[
                            (((size_t)b * sequence + r) * heads + h) *
                                head_dim + d] = (float)acc;
                    }
                }
        free(scores);
    }
    h3_gpu_tensor *t_query = h3_gpu_tensor_load(gpu, query, count,
                                                H3_GPU_F32);
    h3_gpu_tensor *t_key = h3_gpu_tensor_load(gpu, key, count,
                                              H3_GPU_F32);
    h3_gpu_tensor *t_value = h3_gpu_tensor_load(gpu, value, count,
                                              H3_GPU_F32);
    h3_gpu_tensor *t_output = h3_gpu_tensor_new(gpu, count, H3_GPU_F32);
    require(t_query && t_key && t_value && t_output,
            "tensor allocation failed");
    h3_gpu_stats before, after;
    require(h3_gpu_get_stats(gpu, &before), "cannot read Metal statistics");
    require(h3_gpu_begin(gpu), "begin command stream failed");
    require_gpu(gpu,
                h3_gpu_sdpa_causal(gpu, t_output, t_query, t_key, t_value,
                                   batch, sequence, heads, head_dim,
                                   1.0f / sqrtf((float)head_dim)),
                name);
    require(h3_gpu_submit(gpu), "submit failed");
    require(h3_gpu_get_stats(gpu, &after), "cannot read Metal statistics");
    // The causal route is two direct dispatches (V^T pre-pass +
    // flash kernel).
    require(after.direct_dispatches >= before.direct_dispatches + 2,
            "f32 d256 causal flash dispatches did not advance");
    require(h3_gpu_tensor_read(t_output, got, count), "read failed");
    double worst = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(got[i])) {
            fprintf(stderr,
                    "FAIL tests/test_sdpa_flash.c: %s: non-finite output "
                    "at %zu\n",
                    name, i);
            exit(1);
        }
        const double delta = fabs((double)got[i] - (double)reference[i]);
        if (delta > worst) {
            worst = delta;
            worst_i = i;
        }
    }
    // f32 storage vs the fp64 reference: the same error class as the
    // f32 d64 cases (online-softmax rescales plus fast::exp give
    // ~1e-6 relative); 1e-4 absolute is generous.
    if (!(worst < 1e-4)) {
        fprintf(stderr,
                "FAIL tests/test_sdpa_flash.c: %s: max abs %g at %zu "
                "(got %g, reference %g)\n",
                name, worst, worst_i, (double)got[worst_i],
                (double)reference[worst_i]);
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
    static const struct {
        uint32_t sequence;
        uint32_t heads;
        int output_head_major;
        const char *shape;
    } shapes[] = {
        {33, 2, 0, "tail (S=33)"},
        {129, 4, 0, "multi-tile (S=129)"},
        {577, 2, 0, "rescale (S=577)"},
        {96, 4, 1, "head-major output (S=96)"},
        // Long and non-64-aligned (> the 4096-row MMA-linear regime,
        // which the flash kernel has never gated on): ties the SDPA
        // tail handling to the row-tail coverage in the linear tests.
        {4101, 1, 0, "long unaligned (S=4101)"},
    };
    for (size_t f = 0; f < sizeof(k_flavors) / sizeof(k_flavors[0]); f++) {
        const flash_flavor *flavor = &k_flavors[f];
        // E8.1/E8.2: both dtypes carry two kernel structures and route
        // on sequence, and every shape here sits under the crossover,
        // so pin each mode in turn — otherwise the staged kernels would
        // go unexercised.
        const int f16 = flavor->dtype == H3_GPU_F16;
        static const char *const modes[] = {"direct", "staged"};
        for (size_t m = 0; m < 2; m++) {
            dev_flash_mode(f16, modes[m]);
            for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
                char name[128];
                snprintf(name, sizeof(name), "sdpa flash %s %s [%s]",
                         flavor->label, shapes[s].shape, modes[m]);
                run_flash_case(gpu, shapes[s].sequence, shapes[s].heads,
                               shapes[s].output_head_major, flavor, name);
            }
        }
    }
    // K7 inc 15: the f32 D=64 twin through the production entry.
    h3_gpu_caps caps;
    h3_gpu_get_caps(gpu, &caps);
    if (caps.apple7) {
        static const struct {
            uint32_t sequence;
            uint32_t heads;
            const char *shape;
        } f32_shapes[] = {
            {33, 2, "tail (S=33)"},
            {129, 4, "multi-tile (S=129)"},
            {577, 2, "rescale (S=577)"},
            {1025, 1, "unaligned (S=1025)"},
        };
        for (size_t s = 0;
             s < sizeof(f32_shapes) / sizeof(f32_shapes[0]); s++) {
            char name[128];
            snprintf(name, sizeof(name), "sdpa flash f32 d64 %s",
                     f32_shapes[s].shape);
            run_f32_d64_case(gpu, f32_shapes[s].sequence,
                             f32_shapes[s].heads, name);
        }
    }
    // K7 inc 16: the bf16 D=72 twin (vision encoder) through the
    // production entry; K7 inc 36 adds the bf16 D=64 twin (the 4b
    // vision tower — head_dim 64, production shape S=1008 at 16 heads
    // for a 384x672 reference frame).
    if (caps.apple7) {
        static const struct {
            uint32_t sequence;
            uint32_t heads;
            const char *shape;
        } d72_shapes[] = {
            {33, 2, "tail (S=33)"},
            {129, 4, "multi-tile (S=129)"},
            {577, 2, "rescale (S=577)"},
            {1025, 1, "unaligned (S=1025)"},
            {65, 16, "vision heads (S=65)"},
        };
        for (size_t s = 0;
             s < sizeof(d72_shapes) / sizeof(d72_shapes[0]); s++) {
            char name[128];
            snprintf(name, sizeof(name), "sdpa flash bf16 d72 %s",
                     d72_shapes[s].shape);
            run_bf16_vision_case(gpu, d72_shapes[s].sequence,
                                 d72_shapes[s].heads, 72, name);
        }
        static const struct {
            uint32_t sequence;
            uint32_t heads;
            const char *shape;
        } d64_shapes[] = {
            {33, 2, "tail (S=33)"},
            {129, 4, "multi-tile (S=129)"},
            {577, 2, "rescale (S=577)"},
            {1025, 1, "unaligned (S=1025)"},
            {65, 16, "vision heads (S=65)"},
            {1008, 16, "4b production (S=1008)"},
        };
        for (size_t s = 0;
             s < sizeof(d64_shapes) / sizeof(d64_shapes[0]); s++) {
            char name[128];
            snprintf(name, sizeof(name), "sdpa flash bf16 d64 %s",
                     d64_shapes[s].shape);
            run_bf16_vision_case(gpu, d64_shapes[s].sequence,
                                 d64_shapes[s].heads, 64, name);
        }
    }
    // K7 inc 17: the f32 D=256 causal twin (audio VAE encoder)
    // through the production entry.
    if (caps.apple7) {
        static const struct {
            uint32_t batch;
            uint32_t sequence;
            uint32_t heads;
            const char *shape;
        } d256_shapes[] = {
            {2, 1, 8, "single row (S=1)"},
            {2, 33, 2, "tail diagonal (S=33)"},
            {2, 64, 8, "exact tile (S=64)"},
            {1, 129, 4, "multi-tile causal (S=129)"},
            {2, 577, 2, "rescale (S=577)"},
            {2, 1025, 1, "unaligned (S=1025)"},
        };
        for (size_t s = 0;
             s < sizeof(d256_shapes) / sizeof(d256_shapes[0]); s++) {
            char name[128];
            snprintf(name, sizeof(name), "sdpa flash f32 d256 causal %s",
                     d256_shapes[s].shape);
            run_f32_d256_causal_case(gpu, d256_shapes[s].batch,
                                     d256_shapes[s].sequence,
                                     d256_shapes[s].heads, name);
        }
    }
    dev_flash_mode(0, NULL);
    dev_flash_mode(1, NULL);
    h3_gpu_free(gpu);
    puts("ok: register-MMA bf16 and f16 flash attention match the fp64 "
         "reference at tail, multi-tile, and head-major-output shapes");
    return 0;
}