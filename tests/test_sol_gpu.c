/* The Sol-Attn GPU kernels against the CPU reference of h3_sol.c, on a
 * synthetic packed layout in FP32 and BF16 like the DiT's tensors. Mirrors
 * mmh3's sol_attn_matches_the_reference: the routed fraction must match the
 * reference exactly, and the output within the dtype's rounding. */

#include "h3_gpu.h"
#include "h3_host.h"
#include "h3_sol.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HEADS 3
#define HEAD_DIM 128
#define TAU 1.3f

static int tests_run;

#define CHECK(condition)                                                     \
    do {                                                                     \
        tests_run++;                                                         \
        if (!(condition)) {                                                  \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,          \
                    #condition);                                             \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

/* Values that spread the scores, as mmh3's parity test uses. */
static void fill_inputs(float *out, size_t count, unsigned seed) {
    for (size_t index = 0; index < count; index++) {
        size_t token = index / ((size_t)HEADS * HEAD_DIM);
        float wave = (float)((index * 7919u + seed * 104729u) % 1009u) /
                     1009.0f - 0.5f;
        out[index] = wave * 2.5f +
                     sinf((float)token / 37.0f + (float)seed);
    }
}

/* Rounds to the nearest BF16, ties to even, as h3_f32_to_bf16 in the
 * shaders does. */
static float round_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    bits &= 0xFFFF0000u;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

/* The dtypes the DiT feeds Sol with, and the tolerance each one's input
 * rounding allows against the FP64 reference. */
enum { DTYPE_F32, DTYPE_BF16, DTYPE_COUNT };
static const float dtype_tolerance[DTYPE_COUNT] = {2e-3f, 0.05f};

int main(void) {
    char error[256];
    h3_gpu *gpu = h3_gpu_create(NULL, error, sizeof(error));
    if (!gpu) {
        fprintf(stderr, "no Metal: %s\n", error);
        return 1;
    }
    const float scale = 1.0f / sqrtf((float)HEAD_DIM);

    /* Text to video, and the same after a first keyframe, whose rows join
     * the conditioning prefix. */
    for (int with_keyframe = 0; with_keyframe < 2; with_keyframe++) {
        int keyframes[1] = {0};
        h3_layout_spec spec;
        memset(&spec, 0, sizeof(spec));
        spec.text_len = 70;
        spec.latent_t = 5;
        spec.latent_h = 16;
        spec.latent_w = 24;
        spec.audio_t = 40;
        spec.frame_count = 21;
        spec.keyframes = with_keyframe ? keyframes : NULL;
        spec.keyframe_count = with_keyframe ? 1 : 0;
        h3_layout layout;
        CHECK(h3_layout_build(&spec, &layout, error, sizeof(error)));
        size_t tokens = layout.seq_len;
        size_t count = tokens * HEADS * HEAD_DIM;

        h3_sol_plan plan;
        CHECK(h3_sol_plan_build(&layout, &plan, error, sizeof(error)));

        h3_sol_reference_result expected;
        float *query = malloc(count * sizeof(*query));
        float *key = malloc(count * sizeof(*key));
        float *value = malloc(count * sizeof(*value));
        CHECK(query && key && value);
        fill_inputs(query, count, 1);
        fill_inputs(key, count, 2);
        fill_inputs(value, count, 3);

        h3_sol_gpu_pass *pass =
            h3_sol_gpu_pass_create(gpu, &layout, TAU, HEADS, error,
                                   sizeof(error));
        CHECK(pass);

        for (int dtype = 0; dtype < DTYPE_COUNT; dtype++) {
            h3_gpu_dtype tensor_dtype =
                dtype == DTYPE_BF16 ? H3_GPU_BF16 : H3_GPU_F32;
            /* The reference sees the very values the tensors hold. */
            if (dtype == DTYPE_BF16) {
                for (size_t index = 0; index < count; index++) {
                    query[index] = round_bf16(query[index]);
                    key[index] = round_bf16(key[index]);
                    value[index] = round_bf16(value[index]);
                }
            }
            CHECK(h3_sol_reference(query, key, value, tokens, HEADS,
                                   HEAD_DIM, TAU, scale, &plan.sinks,
                                   &expected, error, sizeof(error)));
            CHECK(expected.routed < 1.0);
            CHECK(expected.routed > 0.0);
            void *query_values = query, *key_values = key,
                 *value_values = value;
            uint16_t *query_stored = NULL, *key_stored = NULL,
                   *value_stored = NULL, *actual_stored = NULL;
            float *actual = malloc(count * sizeof(*actual));
            CHECK(actual);
            size_t bytes = count * (dtype == DTYPE_BF16 ? 2 : 4);
            if (dtype == DTYPE_BF16) {
                query_stored = malloc(bytes);
                key_stored = malloc(bytes);
                value_stored = malloc(bytes);
                actual_stored = malloc(bytes);
                CHECK(query_stored && key_stored && value_stored &&
                      actual_stored);
                for (size_t index = 0; index < count; index++) {
                    uint32_t bits;
                    memcpy(&bits, &query[index], sizeof(bits));
                    query_stored[index] = (uint16_t)(bits >> 16);
                    memcpy(&bits, &key[index], sizeof(bits));
                    key_stored[index] = (uint16_t)(bits >> 16);
                    memcpy(&bits, &value[index], sizeof(bits));
                    value_stored[index] = (uint16_t)(bits >> 16);
                }
                query_values = query_stored;
                key_values = key_stored;
                value_values = value_stored;
            }
            h3_gpu_tensor *query_tensor =
                h3_gpu_tensor_load(gpu, query_values, count, tensor_dtype);
            h3_gpu_tensor *key_tensor =
                h3_gpu_tensor_load(gpu, key_values, count, tensor_dtype);
            h3_gpu_tensor *value_tensor =
                h3_gpu_tensor_load(gpu, value_values, count, tensor_dtype);
            h3_gpu_tensor *output =
                h3_gpu_tensor_new(gpu, count, tensor_dtype);
            CHECK(query_tensor && key_tensor && value_tensor && output);

            CHECK(h3_gpu_begin(gpu));
            CHECK(h3_sol_gpu_pass_attend(pass, gpu, output, query_tensor,
                                         key_tensor, value_tensor,
                                         (uint32_t)tokens, HEADS));
            CHECK(h3_gpu_submit(gpu));
            if (dtype == DTYPE_BF16) {
                CHECK(h3_gpu_tensor_read(
                    output, actual_stored, count));
                for (size_t index = 0; index < count; index++) {
                    uint32_t bits = (uint32_t)actual_stored[index] << 16;
                    memcpy(&actual[index], &bits,
                           sizeof(actual[index]));
                }
            } else {
                CHECK(h3_gpu_tensor_read(output, actual, count));
            }
            float worst = 0.0f;
            for (size_t index = 0; index < count; index++) {
                float difference =
                    fabsf(actual[index] - expected.output[index]);
                if (difference > worst) worst = difference;
            }
            if (worst >= dtype_tolerance[dtype]) {
                fprintf(stderr,
                        "keyframes %d, dtype %d: %g from the reference\n",
                        with_keyframe, dtype, (double)worst);
                return 1;
            }
            uint64_t routed = 0, slots = 0;
            CHECK(h3_sol_gpu_pass_read_routed(pass, &routed, &slots));
            CHECK(slots == (uint64_t)HEADS * plan.blocks * plan.blocks);
            double fraction = (double)routed / (double)slots;
            if (fabs(fraction - expected.routed) > 1e-9) {
                fprintf(stderr,
                        "keyframes %d, dtype %d: routed %g against the "
                        "reference's %g\n",
                        with_keyframe, dtype, fraction, expected.routed);
                return 1;
            }
            h3_sol_gpu_pass_reset(pass);
            h3_gpu_tensor_free(query_tensor);
            h3_gpu_tensor_free(key_tensor);
            h3_gpu_tensor_free(value_tensor);
            h3_gpu_tensor_free(output);
            free(query_stored);
            free(key_stored);
            free(value_stored);
            free(actual_stored);
            free(actual);
            h3_sol_reference_result_free(&expected);
        }
        h3_sol_gpu_pass_free(pass);
        h3_sol_plan_free(&plan);
        free(query);
        free(key);
        free(value);
        h3_layout_free(&layout);
    }
    printf("h3_sol_gpu_tests: %d checks passed\n", tests_run);
    return 0;
}