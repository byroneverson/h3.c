#include "h3_host.h"
#include "h3_veda.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int tests_run;

#define CHECK(condition) do { \
    tests_run++; \
    if (!(condition)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
        exit(1); \
    } \
} while (0)

static h3_layout build_layout(int text_len, int latent_t, int latent_h,
                              int latent_w, int audio_t,
                              const int *keyframes, size_t keyframe_count,
                              const h3_layout_ref *references,
                              size_t reference_count) {
    h3_layout_spec spec = {
        .text_len = text_len,
        .latent_t = latent_t,
        .latent_h = latent_h,
        .latent_w = latent_w,
        .audio_t = audio_t,
        .frame_count = 5,
        .keyframes = keyframes,
        .keyframe_count = keyframe_count,
        .references = references,
        .reference_count = reference_count,
    };
    h3_layout layout;
    char error[256];
    if (!h3_layout_build(&spec, &layout, error, sizeof(error))) {
        fprintf(stderr, "layout build failed: %s\n", error);
        exit(1);
    }
    return layout;
}

static size_t video_start(const h3_layout *layout) {
    for (size_t index = 0; index < layout->segment_count; index++) {
        if (layout->segments[index].kind == H3_SEG_VIDEO) {
            return layout->segments[index].start;
        }
    }
    return (size_t)-1;
}

static void test_shapes(void) {
    h3_veda_tile_shape shapes[64];
    int count = h3_veda_all_shapes(shapes, sizeof(shapes) / sizeof(*shapes));
    CHECK(count == 36);
    /* Sorted, so the first is the most extreme and the last the roundest. */
    CHECK(shapes[0].t == 1 && shapes[0].h == 1 && shapes[0].w == 128);
    CHECK(shapes[35].t == 128 && shapes[35].h == 1 && shapes[35].w == 1);
    for (int index = 0; index < count; index++) {
        CHECK((size_t)shapes[index].t * shapes[index].h * shapes[index].w ==
              H3_VEDA_TILE);
    }
    const uint32_t wide[3] = {1, 16, 16};
    h3_veda_tile_shape shape = h3_veda_least_padding_shape(wide);
    CHECK(shape.t == 1 && shape.h == 8 && shape.w == 16);
    const uint32_t odd[3] = {2, 12, 21};
    shape = h3_veda_least_padding_shape(odd);
    CHECK(shape.t == 2 && shape.h == 8 && shape.w == 8);
}

static void test_tiling_text_to_video(void) {
    /* 70 text tokens, 2 × 40 audio rows and a video grid of 5 × 3 × 6 patches. */
    h3_layout layout = build_layout(70, 5, 6, 12, 40, NULL, 0, NULL, 0);
    CHECK(layout.seq_len == 70 + 80 + 90);
    size_t video = video_start(&layout);
    CHECK(video == 150);
    h3_veda_tiling tiling;
    char error[256];
    h3_veda_tile_shape shape = {4, 4, 8};
    CHECK(h3_veda_tile(&layout, shape, 1, &tiling, error, sizeof(error)));
    /* Frame boxes of 4 and 1 in one row box and one column box. */
    CHECK(tiling.video_tiles == 2);
    CHECK(tiling.tile_lengths[0] == 72);
    CHECK(tiling.tile_lengths[1] == 18);
    for (size_t index = 0; index < 7; index++) {
        CHECK(tiling.order[index] == video + index);
    }
    CHECK(tiling.order[18] == video + 18);
    /* 150 text and audio rows in global tiles of 128 and 22. */
    CHECK(h3_veda_tiling_global_tiles(&tiling) == 2);
    CHECK(tiling.tile_lengths[2] == 128);
    CHECK(tiling.tile_lengths[3] == 22);
    CHECK(tiling.order[90] == 0);
    char *seen = calloc(layout.seq_len, 1);
    CHECK(seen);
    for (size_t index = 0; index < tiling.tokens; index++) {
        CHECK(tiling.order[index] < layout.seq_len);
        CHECK(!seen[tiling.order[index]]);
        seen[tiling.order[index]] = 1;
    }
    free(seen);
    h3_veda_tiling_free(&tiling);
    h3_layout_free(&layout);
}

static void test_tiling_keyframes_and_references(void) {
    /* h3c keeps keyframes (FL2VA) and references (Ref2VA) mutually
     * exclusive, so each is tested on its own layout. */
    char error[256];
    h3_veda_tile_shape shape = {2, 8, 8};
    int keyframes[1] = {0};
    h3_layout keyframed = build_layout(20, 5, 8, 8, 12, keyframes, 1,
                                       NULL, 0);
    h3_veda_tiling tiling;
    CHECK(h3_veda_tile(&keyframed, shape, 1, &tiling, error, sizeof(error)));
    /* A 1 × 4 × 4 keyframe in one tile, then 5 × 4 × 4 of target in 3. */
    CHECK(tiling.reference_tiles == 1);
    CHECK(tiling.tile_lengths[0] == 16);
    CHECK(tiling.video_tiles == 4);
    CHECK(tiling.reference_tokens == 16);
    CHECK(tiling.target_tokens == 80);
    h3_veda_tiling_free(&tiling);
    CHECK(h3_veda_tile(&keyframed, shape, 0, &tiling, error, sizeof(error)));
    CHECK(tiling.reference_tiles == 0);
    CHECK(tiling.video_tiles == 3);
    h3_veda_tiling_free(&tiling);
    h3_layout_free(&keyframed);

    h3_layout_ref references[1] = {{H3_LAYOUT_REF_IMAGE, 1, 32, 32, 0}};
    h3_layout referenced = build_layout(20, 5, 8, 8, 12, NULL, 0,
                                        references, 1);
    CHECK(h3_veda_tile(&referenced, shape, 1, &tiling, error, sizeof(error)));
    /* A 1 × 16 × 16 picture in two tiles, then 5 × 4 × 4 of target in 3. */
    CHECK(tiling.reference_tiles == 2);
    CHECK(tiling.tile_lengths[0] == 128);
    CHECK(tiling.tile_lengths[1] == 128);
    CHECK(tiling.tile_lengths[2] == 32);
    CHECK(tiling.video_tiles == 5);
    CHECK(tiling.reference_tokens == 256);
    CHECK(tiling.target_tokens == 80);
    h3_veda_tiling_free(&tiling);
    CHECK(h3_veda_tile(&referenced, shape, 0, &tiling, error, sizeof(error)));
    CHECK(tiling.reference_tiles == 0);
    CHECK(tiling.video_tiles == 3);
    h3_veda_tiling_free(&tiling);
    h3_layout_free(&referenced);
}

static void test_budgets(void) {
    /* 10 full tiles at 75% sparsity keep 2.5 tiles a row. */
    h3_layout layout = build_layout(10, 1, 8, 640, 5, NULL, 0, NULL, 0);
    h3_veda_tiling tiling;
    char error[256];
    h3_veda_tile_shape shape = {1, 4, 32};
    CHECK(h3_veda_tile(&layout, shape, 1, &tiling, error, sizeof(error)));
    CHECK(tiling.video_tiles == 10);
    CHECK(tiling.target_tokens == 1280);
    h3_veda_block_list blocks;
    CHECK(h3_veda_column_blocks(&tiling, 0.75, 0.75, &blocks,
                                error, sizeof(error)));
    CHECK(blocks.count == 1);
    CHECK(!blocks.blocks[0].all);
    CHECK(blocks.blocks[0].low == 2);
    CHECK(blocks.blocks[0].high == 3);
    CHECK(fabs(blocks.blocks[0].fraction - 0.5) < 1e-12);
    size_t kept = 0;
    for (size_t row = 0; row < 10; row++) {
        kept += h3_veda_column_block_allowed(&blocks.blocks[0], row);
    }
    CHECK(kept == 25);
    h3_veda_column_blocks_free(&blocks);
    /* Padded tiles do not raise the budget: 1280 tokens over 20 tiles. */
    tiling.video_tiles = 20;
    CHECK(h3_veda_column_blocks(&tiling, 0.75, 0.75, &blocks,
                                error, sizeof(error)));
    CHECK(blocks.blocks[0].low == 1);
    CHECK(blocks.blocks[0].high == 2);
    CHECK(fabs(blocks.blocks[0].fraction - 0.25) < 1e-12);
    h3_veda_column_blocks_free(&blocks);
    CHECK(h3_veda_column_blocks(&tiling, 0.0, 0.0, &blocks,
                                error, sizeof(error)));
    CHECK(blocks.blocks[0].all);
    h3_veda_column_blocks_free(&blocks);
    h3_veda_tiling_free(&tiling);
    h3_layout_free(&layout);
}

static void test_selection_keeps_the_own_tile(void) {
    h3_layout layout = build_layout(10, 1, 8, 256, 5, NULL, 0, NULL, 0);
    h3_veda_tiling tiling;
    char error[256];
    h3_veda_tile_shape shape = {1, 4, 32};
    CHECK(h3_veda_tile(&layout, shape, 1, &tiling, error, sizeof(error)));
    CHECK(tiling.video_tiles == 4);
    h3_veda_block_list blocks = {
        .blocks = (h3_veda_column_block[]){
            {.start = 0, .end = 4, .all = 0, .low = 2, .high = 2,
             .fraction = 0.0}},
        .count = 1,
    };
    /* The own tile wins over a better score, then the best other. */
    const float scores[4] = {0.0f, 5.0f, 1.0f, 9.0f};
    size_t *kept = NULL;
    size_t kept_count = 0;
    CHECK(h3_veda_select_video_tiles(&tiling, scores, 2, &blocks, &kept,
                                     &kept_count, error, sizeof(error)));
    CHECK(kept_count == 2);
    CHECK(kept[0] == 2 && kept[1] == 3);
    free(kept);
    size_t *tiles = NULL;
    size_t tile_count = 0;
    const size_t kept_tiles[2] = {2, 3};
    CHECK(h3_veda_attended_tiles(&tiling, 2, kept_tiles, 2, &tiles,
                                 &tile_count, error, sizeof(error)));
    CHECK(tile_count == 3);
    CHECK(tiles[0] == 2 && tiles[1] == 3 && tiles[2] == 4);
    free(tiles);
    /* A global query tile attends every tile. */
    CHECK(h3_veda_attended_tiles(&tiling, 4, NULL, 0, &tiles, &tile_count,
                                 error, sizeof(error)));
    CHECK(tile_count == 5);
    for (size_t index = 0; index < 5; index++) CHECK(tiles[index] == index);
    free(tiles);
    h3_veda_tiling_free(&tiling);
    h3_layout_free(&layout);
}

static h3_veda_plan make_plan(const char *name, const uint32_t grid[3]) {
    h3_veda_plan plan = {0};
    plan.name = strdup(name);
    plan.grid[0] = grid[0];
    plan.grid[1] = grid[1];
    plan.grid[2] = grid[2];
    plan.shapes = malloc(sizeof(*plan.shapes));
    plan.shape_count = 1;
    plan.shapes[0] = (h3_veda_tile_shape){8, 4, 4};
    plan.head_shape = calloc(1, sizeof(*plan.head_shape));
    plan.head_shape_count = 1;
    return plan;
}

static void free_plan(h3_veda_plan *plan) {
    free(plan->name);
    free(plan->shapes);
    free(plan->head_shape);
    memset(plan, 0, sizeof(*plan));
}

static void test_plan_choice(void) {
    const uint32_t landscape[3] = {37, 24, 42};
    const uint32_t landscape72[3] = {72, 24, 42};
    const uint32_t square[3] = {37, 24, 24};
    h3_veda_plan plans[3] = {
        make_plan("16x9_t37", landscape),
        make_plan("16x9_t72", landscape72),
        make_plan("1x1_t37", square),
    };
    char error[256];
    h3_veda_plan_choice choice;
    CHECK(h3_veda_select_plan(plans, 3, landscape, &choice,
                              error, sizeof(error)));
    CHECK(choice.exact);
    CHECK(!strcmp(choice.plan.name, "16x9_t37"));
    h3_veda_plan_choice_free(&choice);
    const uint32_t small[3] = {19, 12, 21};
    CHECK(h3_veda_select_plan(plans, 3, small, &choice, error, sizeof(error)));
    CHECK(!choice.exact);
    CHECK(!strcmp(choice.plan.name, "16x9_t37"));
    h3_veda_plan_choice_free(&choice);
    /* Portrait takes the transposed landscape plan. */
    const uint32_t portrait[3] = {70, 42, 24};
    CHECK(h3_veda_select_plan(plans, 3, portrait, &choice,
                              error, sizeof(error)));
    CHECK(!strcmp(choice.plan.name, "16x9_t72_T"));
    CHECK(choice.plan.grid[0] == 72 && choice.plan.grid[1] == 42 &&
          choice.plan.grid[2] == 24);
    CHECK(choice.plan.shapes[0].h == 4 && choice.plan.shapes[0].w == 4);
    h3_veda_plan_choice_free(&choice);
    for (size_t index = 0; index < 3; index++) free_plan(&plans[index]);
}

static void test_dense_reference(void) {
    /* Keeping every tile must be dense attention. */
    h3_layout layout = build_layout(10, 2, 8, 16, 5, NULL, 0, NULL, 0);
    size_t tokens = layout.seq_len;
    const uint32_t heads = 2, dim = 4;
    float *values = malloc(tokens * heads * dim * sizeof(*values));
    CHECK(values);
    for (size_t index = 0; index < tokens * heads * dim; index++) {
        values[index] = (float)((int)(index * 37 % 17) - 8) / 8.0f;
    }
    h3_veda_tiling tilings[2];
    char error[256];
    CHECK(h3_veda_tile(&layout, (h3_veda_tile_shape){2, 4, 16}, 1, &tilings[0],
                       error, sizeof(error)));
    CHECK(h3_veda_tile(&layout, (h3_veda_tile_shape){1, 8, 16}, 1, &tilings[1],
                       error, sizeof(error)));
    const h3_veda_tiling *chosen[2] = {&tilings[0], &tilings[1]};
    const uint32_t head_shape[2] = {0, 1};
    h3_veda_projection projection = {0};
    projection.fp8 = malloc((size_t)heads * 3 * dim * dim);
    projection.scales = malloc(heads * sizeof(*projection.scales));
    CHECK(projection.fp8 && projection.scales);
    memset(projection.fp8, 0x38, (size_t)heads * 3 * dim * dim); /* 1.0 */
    for (uint32_t head = 0; head < heads; head++) {
        projection.scales[head] = 0.5f;
    }
    h3_veda_projection projections[2] = {projection, projection};
    h3_veda_reference_result result;
    CHECK(h3_veda_reference(values, values, values, tokens, heads, dim,
                            head_shape, chosen, 2, projections, 0.0, 0.0,
                            &result, error, sizeof(error)));
    double scale = 0.5;
    const size_t spots[3][2] = {{0, 0}, {12, 1}, {tokens - 1, 0}};
    for (size_t spot = 0; spot < 3; spot++) {
        size_t token = spots[spot][0], head = spots[spot][1];
        double scores[512];
        CHECK(tokens <= 512);
        double maximum = -INFINITY;
        for (size_t other = 0; other < tokens; other++) {
            double sum = 0.0;
            for (uint32_t index = 0; index < dim; index++) {
                sum += values[(token * heads + head) * dim + index] *
                       values[(other * heads + head) * dim + index];
            }
            scores[other] = sum * scale;
            if (scores[other] > maximum) maximum = scores[other];
        }
        double total = 0.0;
        for (size_t other = 0; other < tokens; other++) {
            scores[other] = exp(scores[other] - maximum);
            total += scores[other];
        }
        for (uint32_t index = 0; index < dim; index++) {
            double expected = 0.0;
            for (size_t other = 0; other < tokens; other++) {
                expected += scores[other] *
                            values[(other * heads + head) * dim + index];
            }
            double actual = result.output[(token * heads + head) * dim + index];
            CHECK(fabs(actual - expected / total) < 1e-5);
        }
    }
    h3_veda_reference_result_free(&result);
    free(projection.fp8);
    free(projection.scales);
    h3_veda_tiling_free(&tilings[0]);
    h3_veda_tiling_free(&tilings[1]);
    free(values);
    h3_layout_free(&layout);
}

int main(void) {
    test_shapes();
    test_tiling_text_to_video();
    test_tiling_keyframes_and_references();
    test_budgets();
    test_selection_keeps_the_own_tile();
    test_plan_choice();
    test_dense_reference();
    printf("h3_veda_tests: %d checks passed\n", tests_run);
    return 0;
}