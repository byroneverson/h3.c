/* The Sol-Attn host module: the block plan and sinks of a packed layout,
 * the dense-start step schedule, and the CPU reference against plain dense
 * softmax attention when everything routes. Mirrors mmh3's
 * sparse::tests::routes_everything_like_dense_attention. */

#include "h3_host.h"
#include "h3_sol.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

/* Values that spread the scores, as mmh3's sparse tests use. */
static void fill_inputs(float *out, size_t count, unsigned seed,
                        size_t inner) {
    for (size_t index = 0; index < count; index++) {
        size_t token = index / inner;
        float wave = (float)((index * 7919u + seed * 104729u) % 1009u) /
                     1009.0f - 0.5f;
        out[index] = wave * 2.5f + sinf((float)token / 37.0f + (float)seed);
    }
}

static void test_plan(void) {
    char error[256];
    int keyframes[1] = {0};
    h3_layout_spec spec;
    memset(&spec, 0, sizeof(spec));
    spec.text_len = 70;
    spec.latent_t = 5;
    spec.latent_h = 16;
    spec.latent_w = 24;
    spec.audio_t = 40;
    spec.frame_count = 21;
    spec.keyframes = keyframes;
    spec.keyframe_count = 1;
    h3_layout layout;
    CHECK(h3_layout_build(&spec, &layout, error, sizeof(error)));
    h3_sol_plan plan;
    CHECK(h3_sol_plan_build(&layout, &plan, error, sizeof(error)));
    CHECK(plan.tokens == layout.seq_len);
    CHECK(plan.blocks == (plan.tokens + H3_SOL_BLOCK - 1) / H3_SOL_BLOCK);
    CHECK(plan.starts[0] == 0);
    for (size_t block = 0; block < plan.blocks; block++) {
        CHECK(plan.starts[block] == block * H3_SOL_BLOCK);
        size_t rows = plan.tokens - plan.starts[block];
        CHECK(plan.lengths[block] ==
              (rows < H3_SOL_BLOCK ? rows : H3_SOL_BLOCK));
    }
    /* The sinks sit on the conditioning: every block before the video is a
     * sink key block, and the audio rows' blocks run dense queries. */
    size_t video_start = 0;
    size_t audio_start = 0;
    for (size_t index = 0; index < layout.segment_count; index++) {
        if (layout.segments[index].kind == H3_SEG_VIDEO)
            video_start = layout.segments[index].start;
        if (layout.segments[index].kind == H3_SEG_AUDIO)
            audio_start = layout.segments[index].start;
    }
    CHECK(video_start > 0);
    CHECK(plan.sinks.key_start == 0);
    CHECK(plan.sinks.key_stop ==
          (video_start + H3_SOL_BLOCK - 1) / H3_SOL_BLOCK);
    CHECK(plan.sinks.query_start == audio_start / H3_SOL_BLOCK);
    CHECK(plan.sinks.query_stop == plan.sinks.key_stop);
    CHECK(plan.sinks.query_start <= plan.sinks.query_stop);
    h3_sol_plan_free(&plan);
    CHECK(plan.blocks == 0);
    h3_layout_free(&layout);
}

static void test_step_schedule(void) {
    /* mmh3's SparseAttention::default decides it: with 0.2 of 20 steps the
     * first four run dense; with 0.2 of 4 the first runs dense. */
    CHECK(!h3_sol_applies_to_step(3, 20, 0.2f));
    CHECK(h3_sol_applies_to_step(4, 20, 0.2f));
    CHECK(!h3_sol_applies_to_step(0, 4, 0.2f));
    CHECK(h3_sol_applies_to_step(1, 4, 0.2f));
    CHECK(h3_sol_applies_to_step(0, 8, 0.0f));
    CHECK(!h3_sol_applies_to_step(0, 8, 1.0f));
}

static void test_reference_matches_dense(void) {
    char error[256];
    /* With tau zero every block routes, the pooled terms vanish and the
     * result is plain softmax attention over centered keys, which cancels
     * in the softmax: exactly dense attention. */
    const size_t tokens = 70;
    const uint32_t heads = 1;
    const uint32_t dim = 8;
    float *values = malloc(tokens * heads * dim * sizeof(*values));
    CHECK(values);
    for (size_t index = 0; index < tokens * heads * dim; index++)
        /* The cast before the subtraction matters: in unsigned size_t
         * arithmetic (i * 37 % 17) - 8 would wrap. */
        values[index] = ((float)(index * 37 % 17) - 8.0f) / 8.0f;
    h3_sol_sinks sinks = {0, 2, 0, 0};
    h3_sol_reference_result result;
    CHECK(h3_sol_reference(values, values, values, tokens, heads, dim, 0.0f,
                           0.5f, &sinks, &result, error, sizeof(error)));
    CHECK(fabs(result.routed - 1.0) < 1e-12);
    for (size_t token = 0; token < tokens; token += 33) {
        double scores[70];
        double maximum = -INFINITY;
        for (size_t other = 0; other < tokens; other++) {
            double score = 0.0;
            for (uint32_t index = 0; index < dim; index++)
                score += (double)values[token * dim + index] *
                         (double)values[other * dim + index];
            scores[other] = score * 0.5;
            if (scores[other] > maximum) maximum = scores[other];
        }
        double total = 0.0;
        for (size_t other = 0; other < tokens; other++)
            total += exp(scores[other] - maximum);
        for (uint32_t index = 0; index < dim; index++) {
            double expected = 0.0;
            for (size_t other = 0; other < tokens; other++)
                expected += exp(scores[other] - maximum) *
                            (double)values[other * dim + index];
            expected /= total;
            CHECK(fabs((double)result.output[token * dim + index] -
                       expected) < 1e-5);
        }
    }
    h3_sol_reference_result_free(&result);
    free(values);
}

static void test_reference_routes_and_is_stable(void) {
    char error[256];
    /* A longer sequence with the DiT's head dimension: routing drops
     * blocks, the output stays finite, and two runs agree exactly. */
    const size_t tokens = 600;
    const uint32_t heads = 2;
    const uint32_t dim = 128;
    size_t count = tokens * heads * dim;
    float *query = malloc(count * sizeof(*query));
    float *key = malloc(count * sizeof(*key));
    float *value = malloc(count * sizeof(*value));
    CHECK(query && key && value);
    fill_inputs(query, count, 1, (size_t)heads * dim);
    fill_inputs(key, count, 2, (size_t)heads * dim);
    fill_inputs(value, count, 3, (size_t)heads * dim);
    h3_sol_sinks sinks = {0, 3, 1, 3};
    h3_sol_reference_result first, second;
    CHECK(h3_sol_reference(query, key, value, tokens, heads, dim, 1.3f,
                           1.0f / sqrtf(128.0f), &sinks, &first, error,
                           sizeof(error)));
    CHECK(h3_sol_reference(query, key, value, tokens, heads, dim, 1.3f,
                           1.0f / sqrtf(128.0f), &sinks, &second, error,
                           sizeof(error)));
    CHECK(first.routed > 0.0 && first.routed < 1.0);
    CHECK(fabs(first.routed - second.routed) < 1e-12);
    size_t finite = 0;
    for (size_t index = 0; index < count; index++) {
        CHECK(isfinite(first.output[index]));
        CHECK(first.output[index] == second.output[index]);
        if (isfinite(first.output[index])) finite++;
    }
    CHECK(finite == count);
    /* A higher tau routes no more blocks than a lower one, on average. */
    h3_sol_reference_result sparse;
    CHECK(h3_sol_reference(query, key, value, tokens, heads, dim, 3.0f,
                           1.0f / sqrtf(128.0f), &sinks, &sparse, error,
                           sizeof(error)));
    CHECK(sparse.routed <= first.routed + 1e-12);
    h3_sol_reference_result_free(&first);
    h3_sol_reference_result_free(&second);
    h3_sol_reference_result_free(&sparse);
    free(query);
    free(key);
    free(value);
}

int main(void) {
    test_plan();
    test_step_schedule();
    test_reference_matches_dense();
    test_reference_routes_and_is_stable();
    printf("h3_sol_tests: %d checks passed\n", tests_run);
    return 0;
}