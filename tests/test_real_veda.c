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

static void test_fp8_decode(void) {
    CHECK(h3_veda_fp8_e4m3_to_f32(0x00) == 0.0f);
    CHECK(h3_veda_fp8_e4m3_to_f32(0x80) == -0.0f ||
          signbit(h3_veda_fp8_e4m3_to_f32(0x80)));
    /* Smallest subnormal: 2^-9. */
    CHECK(h3_veda_fp8_e4m3_to_f32(0x01) == 0.001953125f);
    CHECK(h3_veda_fp8_e4m3_to_f32(0x81) == -0.001953125f);
    /* Smallest normal: 2^-6. */
    CHECK(h3_veda_fp8_e4m3_to_f32(0x08) == 0.015625f);
    /* 1.0: exponent 7, mantissa 0. */
    CHECK(h3_veda_fp8_e4m3_to_f32(0x38) == 1.0f);
    CHECK(h3_veda_fp8_e4m3_to_f32(0xB8) == -1.0f);
    /* 1.5: exponent 7, mantissa 4. */
    CHECK(h3_veda_fp8_e4m3_to_f32(0x3C) == 1.5f);
    /* Largest finite: 448. */
    CHECK(h3_veda_fp8_e4m3_to_f32(0x7E) == 448.0f);
    /* The two NaN encodings. */
    CHECK(isnan(h3_veda_fp8_e4m3_to_f32(0x7F)));
    CHECK(isnan(h3_veda_fp8_e4m3_to_f32(0xFF)));
}

static void test_tile_shape_parse(void) {
    h3_veda_tile_shape shape;
    CHECK(h3_veda_tile_shape_parse("8x4x4", &shape));
    CHECK(shape.t == 8 && shape.h == 4 && shape.w == 4);
    CHECK(h3_veda_tile_shape_parse("2x8x8", &shape));
    CHECK(shape.t == 2 && shape.h == 8 && shape.w == 8);
    CHECK(!h3_veda_tile_shape_parse("8x4x3", &shape));   /* product 96 */
    CHECK(!h3_veda_tile_shape_parse("8x4x4x2", &shape)); /* trailing */
    CHECK(!h3_veda_tile_shape_parse("0x8x16", &shape));
    CHECK(!h3_veda_tile_shape_parse("", &shape));
    CHECK(!h3_veda_tile_shape_parse("x", &shape));
    CHECK(!h3_veda_tile_shape_parse(NULL, &shape));
}

static void test_predictor(const char *path) {
    char error[512];
    h3_veda_predictor *predictor = NULL;
    CHECK(h3_veda_open(path, &predictor, error, sizeof(error)));
    CHECK(predictor);
    printf("Veda predictor: %s\n", path);
    printf("  layers=%u heads=%u head_dim=%u keep_ratio=%g\n",
           predictor->layers, predictor->heads, predictor->head_dim,
           predictor->keep_ratio);
    CHECK(predictor->layers == 50);
    CHECK(predictor->heads == 56);
    CHECK(predictor->head_dim == 128);
    CHECK(fabs(predictor->keep_ratio - 0.1) < 1e-9);
    CHECK(predictor->plan_count == 12);
    CHECK(predictor->projections != NULL);

    for (size_t index = 0; index < predictor->plan_count; index++) {
        const h3_veda_plan *plan = &predictor->plans[index];
        CHECK(plan->name && plan->layers == predictor->layers);
        CHECK(plan->heads == predictor->heads);
        CHECK(plan->head_shape_count == (size_t)predictor->layers * predictor->heads);
        CHECK(plan->shape_count > 0);
        printf("  plan %-10s grid=%ux%ux%u shapes:", plan->name,
               plan->grid[0], plan->grid[1], plan->grid[2]);
        for (size_t shape = 0; shape < plan->shape_count; shape++) {
            const h3_veda_tile_shape *box = &plan->shapes[shape];
            CHECK(box->t && box->h && box->w);
            CHECK((size_t)box->t * box->h * box->w == H3_VEDA_TILE);
            printf(" %ux%ux%u", box->t, box->h, box->w);
        }
        printf("\n");
        for (size_t head = 0; head < plan->head_shape_count; head++) {
            CHECK(plan->head_shape[head] < plan->shape_count);
        }
    }

    /* Projections: shapes were validated at open; check data sanity. */
    float smallest = 1.0f / 0.0f, largest = 0.0f;
    for (uint32_t layer = 0; layer < predictor->layers; layer++) {
        for (int side = 0; side < 2; side++) {
            const h3_veda_projection *projection = &predictor->projections[layer][side];
            CHECK(projection->fp8 && projection->scales);
            for (uint32_t head = 0; head < predictor->heads; head++) {
                float scale = projection->scales[head];
                CHECK(isfinite(scale) && scale > 0.0f);
                if (scale < smallest) smallest = scale;
                if (scale > largest) largest = scale;
            }
            float weight = h3_veda_projection_weight(
                projection, predictor->head_dim, predictor->heads - 1,
                3 * predictor->head_dim - 1, predictor->head_dim - 1);
            CHECK(isfinite(weight));
        }
    }
    printf("  projection head scales in [%g, %g]\n", smallest, largest);

    /* A missing file fails cleanly. */
    h3_veda_predictor *failed = NULL;
    CHECK(!h3_veda_open("/nonexistent/veda.safetensors", &failed, error, sizeof(error)));
    CHECK(!failed);
    printf("  %d checks passed\n", tests_run);
    h3_veda_free(predictor);
    h3_veda_free(NULL);
}

int main(int argc, char **argv) {
    test_fp8_decode();
    test_tile_shape_parse();
    const char *path = argc > 1
        ? argv[1]
        : "MiniMax-H3/veda/minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors";
    test_predictor(path);
    printf("h3_real_veda_test: %d checks passed\n", tests_run);
    return 0;
}