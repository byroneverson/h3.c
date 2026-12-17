/* The Veda GPU kernels against the CPU reference of h3_veda.c, on a
 * synthetic predictor of two blocks of three heads, which share a shape in
 * the first block and not in the second, with FP8 projections of no
 * infinities or NaNs. Mirrors mmh3's veda_matches_the_reference. */

#include "h3_dev.h"
#include "h3_gpu.h"
#include "h3_host.h"
#include "h3_veda.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HEADS 3
#define HEAD_DIM 128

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

static uint8_t projection_bits(size_t index, unsigned seed) {
    uint32_t bits = (uint32_t)index * 2654435761u + seed * 40503u;
    bits >>= 7;
    return (uint8_t)((bits % 0x60u) |
                     ((bits & 0x100u) ? 0x80u : 0u));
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

/* The dtypes the DiT feeds Veda with, and the tolerance each one's output
 * rounding allows against the FP32 reference. The matrix-unit path gathers
 * FP16 copies of the queries, keys and values, so it carries the looser
 * tolerance whatever the input dtype. */
enum { DTYPE_F32, DTYPE_BF16, DTYPE_COUNT };
static const float dtype_tolerance[DTYPE_COUNT] = {1e-4f, 0.05f};
static const float mpp_tolerance = 0.05f;

int main(void) {
    char error[256];
    h3_gpu *gpu = h3_gpu_create(NULL, error, sizeof(error));
    if (!gpu) {
        fprintf(stderr, "no Metal: %s\n", error);
        return 1;
    }

    /* The synthetic predictor. */
    h3_veda_predictor predictor;
    memset(&predictor, 0, sizeof(predictor));
    predictor.layers = 2;
    predictor.heads = HEADS;
    predictor.head_dim = HEAD_DIM;
    predictor.keep_ratio = 0.5;
    h3_veda_plan plan;
    memset(&plan, 0, sizeof(plan));
    plan.name = strdup("test");
    plan.grid[0] = 5;
    plan.grid[1] = 8;
    plan.grid[2] = 12;
    plan.shapes = malloc(2 * sizeof(*plan.shapes));
    plan.shapes[0] = (h3_veda_tile_shape){4, 4, 8};
    plan.shapes[1] = (h3_veda_tile_shape){2, 8, 8};
    plan.shape_count = 2;
    plan.head_shape = calloc(2 * HEADS, sizeof(*plan.head_shape));
    /* The first block shares one shape; the second splits. */
    plan.head_shape[0] = 1;
    plan.head_shape[1] = 1;
    plan.head_shape[2] = 1;
    plan.head_shape[3] = 0;
    plan.head_shape[4] = 1;
    plan.head_shape[5] = 0;
    plan.head_shape_count = 2 * HEADS;
    plan.layers = 2;
    plan.heads = HEADS;
    predictor.plans = &plan;
    predictor.plan_count = 1;
    predictor.projections =
        calloc(2, sizeof(*predictor.projections));
    size_t weight_bytes = (size_t)HEADS * 3 * HEAD_DIM * HEAD_DIM;
    for (unsigned layer = 0; layer < 2; layer++) {
        for (unsigned which = 0; which < 2; which++) {
            unsigned seed = 2 * layer + which;
            h3_veda_projection *projection =
                &predictor.projections[layer][which];
            projection->fp8 = malloc(weight_bytes);
            projection->scales = malloc(HEADS * sizeof(*projection->scales));
            for (size_t index = 0; index < weight_bytes; index++)
                projection->fp8[index] = projection_bits(index, seed);
            for (unsigned head = 0; head < HEADS; head++)
                projection->scales[head] =
                    0.002f + 0.001f * (float)head;
        }
    }

    /* Text to video, and the same after a first keyframe, whose tiles the
     * reference block keeps; in FP32 and BF16 like the DiT's tensors, over
     * both the scalar FP32 attention and, where the device has the matrix
     * units, the FP16 one. */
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

        /* One tiling per plan shape, references tiled as mmh3 does. */
        h3_veda_tiling tilings[2];
        for (int index = 0; index < 2; index++) {
            CHECK(h3_veda_tile(&layout, plan.shapes[index], 1,
                               &tilings[index], error, sizeof(error)));
        }
        const h3_veda_tiling *chosen[2] = {&tilings[0], &tilings[1]};

        h3_veda_gpu_pass *pass = NULL;
        for (int mpp = 0; mpp < 2; mpp++) {
            /* The MPP pin used to be the H3_VEDA_MPP env var; dev
             * flags are process-wide and set via h3_dev_apply. */
            h3_config dev_config = H3_CONFIG_DEFAULT;
            dev_config.dev_veda_mpp = mpp ? "1" : "0";
            h3_dev_apply(&dev_config);
            pass = h3_veda_gpu_pass_create(gpu, &predictor, &layout, 0.5, 0.5,
                                           error, sizeof(error));
            if (!pass) {
                fprintf(stderr, "Veda pass: %s\n", error);
                return 1;
            }
            if (mpp && !h3_veda_gpu_pass_uses_mpp(pass)) {
                /* No matrix units on this device; the FP16 path has
                 * nothing to check here. */
                fprintf(stderr,
                        "no matrix-unit attention on this device; skipping "
                        "the MPP parity run\n");
                h3_veda_gpu_pass_free(pass);
                pass = NULL;
                continue;
            }

            for (int dtype = 0; dtype < DTYPE_COUNT; dtype++) {
                h3_gpu_dtype tensor_dtype =
                    dtype == DTYPE_BF16 ? H3_GPU_BF16 : H3_GPU_F32;
                float *query = malloc(tokens * HEADS * HEAD_DIM * sizeof(*query));
                float *key = malloc(tokens * HEADS * HEAD_DIM * sizeof(*key));
                float *value = malloc(tokens * HEADS * HEAD_DIM * sizeof(*value));
                float *actual =
                    malloc(tokens * HEADS * HEAD_DIM * sizeof(*actual));
                CHECK(query && key && value && actual);
                fill_inputs(query, tokens * HEADS * HEAD_DIM, 1);
                fill_inputs(key, tokens * HEADS * HEAD_DIM, 2);
                fill_inputs(value, tokens * HEADS * HEAD_DIM, 3);
                if (dtype == DTYPE_BF16) {
                    /* The reference sees the very values the tensors hold. */
                    for (size_t index = 0; index < tokens * HEADS * HEAD_DIM;
                         index++) {
                        query[index] = round_bf16(query[index]);
                        key[index] = round_bf16(key[index]);
                        value[index] = round_bf16(value[index]);
                    }
                }
                void *query_values = query, *key_values = key,
                     *value_values = value;
                uint16_t *query_stored = NULL, *key_stored = NULL,
                       *value_stored = NULL, *actual_stored = NULL;
                size_t bytes = tokens * HEADS * HEAD_DIM *
                               (dtype == DTYPE_BF16 ? 2 : 4);
                if (dtype == DTYPE_BF16) {
                    query_stored = malloc(bytes);
                    key_stored = malloc(bytes);
                    value_stored = malloc(bytes);
                    actual_stored = malloc(bytes);
                    CHECK(query_stored && key_stored && value_stored &&
                          actual_stored);
                    for (size_t index = 0; index < tokens * HEADS * HEAD_DIM;
                         index++) {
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
                    h3_gpu_tensor_load(gpu, query_values,
                                       tokens * HEADS * HEAD_DIM, tensor_dtype);
                h3_gpu_tensor *key_tensor =
                    h3_gpu_tensor_load(gpu, key_values,
                                       tokens * HEADS * HEAD_DIM, tensor_dtype);
                h3_gpu_tensor *value_tensor =
                    h3_gpu_tensor_load(gpu, value_values,
                                       tokens * HEADS * HEAD_DIM, tensor_dtype);
                h3_gpu_tensor *output =
                    h3_gpu_tensor_new(gpu, tokens * HEADS * HEAD_DIM,
                                      tensor_dtype);
                CHECK(query_tensor && key_tensor && value_tensor && output);

                for (unsigned layer = 0; layer < 2; layer++) {
                    h3_veda_reference_result expected;
                    CHECK(h3_veda_reference(query, key, value, tokens, HEADS,
                                            HEAD_DIM,
                                            plan.head_shape + layer * HEADS,
                                            chosen, 2,
                                            predictor.projections[layer], 0.5,
                                            0.5, &expected, error,
                                            sizeof(error)));
                    CHECK(h3_gpu_begin(gpu));
                    CHECK(h3_veda_gpu_pass_attend(pass, gpu, output,
                                                  query_tensor, key_tensor,
                                                  value_tensor,
                                                  (uint32_t)tokens, HEADS,
                                                  layer));
                    CHECK(h3_gpu_submit(gpu));
                    if (dtype == DTYPE_BF16) {
                        CHECK(h3_gpu_tensor_read(
                            output, actual_stored, tokens * HEADS * HEAD_DIM));
                        for (size_t index = 0;
                             index < tokens * HEADS * HEAD_DIM; index++) {
                            uint32_t bits = (uint32_t)actual_stored[index] << 16;
                            memcpy(&actual[index], &bits, sizeof(actual[index]));
                        }
                    } else {
                        CHECK(h3_gpu_tensor_read(
                            output, actual, tokens * HEADS * HEAD_DIM));
                    }
                    float worst = 0.0f;
                    for (size_t index = 0;
                         index < tokens * HEADS * HEAD_DIM; index++) {
                        float difference =
                            fabsf(actual[index] - expected.output[index]);
                        if (difference > worst) worst = difference;
                    }
                    const float tolerance =
                        mpp ? mpp_tolerance : dtype_tolerance[dtype];
                    if (worst >= tolerance) {
                        fprintf(stderr,
                                "keyframes %d, dtype %d, mpp %d, block %u: %g "
                                "from the reference\n",
                                with_keyframe, dtype, mpp, layer,
                                (double)worst);
                        return 1;
                    }
                    uint32_t kept = 0;
                    CHECK(h3_veda_gpu_pass_read_kept(pass, &kept));
                    CHECK(kept == expected.kept_total);
                    h3_veda_gpu_pass_reset_kept(pass);
                    tests_run += 2;
                    h3_veda_reference_result_free(&expected);
                }

                h3_gpu_tensor_free(query_tensor);
                h3_gpu_tensor_free(key_tensor);
                h3_gpu_tensor_free(value_tensor);
                h3_gpu_tensor_free(output);
                free(query_stored);
                free(key_stored);
                free(value_stored);
                free(actual_stored);
                free(query);
                free(key);
                free(value);
                free(actual);
            }

            h3_veda_gpu_pass_free(pass);
        }
        h3_dev_apply(&(h3_config)H3_CONFIG_DEFAULT);
        for (int index = 0; index < 2; index++)
            h3_veda_tiling_free(&tilings[index]);
        h3_layout_free(&layout);
    }

    /* The predictor and the layout helpers. */
    for (unsigned layer = 0; layer < 2; layer++) {
        for (unsigned which = 0; which < 2; which++) {
            free(predictor.projections[layer][which].fp8);
            free(predictor.projections[layer][which].scales);
        }
    }
    free(predictor.projections);
    free(plan.name);
    free(plan.shapes);
    free(plan.head_shape);
    h3_gpu_free(gpu);
    printf("h3_veda_gpu_tests: %d checks passed\n", tests_run);
    return 0;
}