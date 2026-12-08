/* h3_conditioning tests: the module's GPU-side condition packing must match
 * the host patchify/pack references exactly, concatenate multiple latents in
 * order, round-trip through unpatchify, produce zero tensors for the
 * no-conditioning case, and reject invalid geometry. These re-home the CPU
 * row-conversion coverage deleted from test_h3.c during the refactor. The
 * kernels hard-code 24 video channels and 32-channel/2-stream audio, and the
 * transfers only move bytes without arithmetic, so every comparison below is
 * exact. */
#include "h3_conditioning.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_TENSORS = 64 };

typedef struct {
    h3_conditioning *conditioning;
    h3_gpu_tensor *owned[MAX_TENSORS];
    size_t count;
} test_context;

static void die(const char *message) {
    fprintf(stderr, "FAIL tests/test_conditioning.c: %s\n", message);
    exit(1);
}

static h3_gpu_tensor *own(test_context *test, h3_gpu_tensor *tensor) {
    if (!tensor || test->count == MAX_TENSORS) die("tensor allocation failed");
    test->owned[test->count++] = tensor;
    return tensor;
}

static void gpu_ok(test_context *test, int ok, const char *operation) {
    if (!ok) {
        fprintf(stderr, "FAIL tests/test_conditioning.c: %s: %s\n", operation,
                h3_gpu_error(h3_conditioning_gpu(test->conditioning)));
        exit(1);
    }
}

static void require(int condition, const char *message) {
    if (!condition) die(message);
}

static void expect_exact(h3_gpu_tensor *tensor, const float *expected,
                         size_t count, const char *label) {
    float *got = malloc(count * sizeof(*got));
    if (!got || !h3_gpu_tensor_read(tensor, got, count))
        die("cannot read result");
    if (memcmp(got, expected, count * sizeof(*got)) != 0) die(label);
    free(got);
}

/* Source [C, T, H, W] -> destination [T, tokens, C, 2, 2], tokens in
 * row-major (H/2, W/2) order; mirrors the h3_patchify_f32 kernel. */
static void patchify_reference(float *output, const float *input,
                               uint32_t t, uint32_t h, uint32_t w) {
    uint32_t p_w = w / 2, p_h = h / 2;
    for (uint32_t c = 0; c < H3_VIDEO_CHANNELS; c++)
        for (uint32_t tt = 0; tt < t; tt++)
            for (uint32_t hh = 0; hh < h; hh++)
                for (uint32_t ww = 0; ww < w; ww++) {
                    uint32_t token = (hh / 2) * p_w + ww / 2;
                    size_t source = (size_t)c * t * h * w +
                        (size_t)tt * h * w + hh * w + ww;
                    size_t destination =
                        (size_t)tt * p_h * p_w * H3_VIDEO_TOKEN_SIZE +
                        (size_t)token * H3_VIDEO_TOKEN_SIZE +
                        c * 4 + (hh % 2) * 2 + ww % 2;
                    output[destination] = input[source];
                }
}

/* Source [C, S, T] -> destination [S, T, C]; mirrors h3_pack_audio_f32. */
static void pack_audio_reference(float *output, const float *input,
                                 uint32_t time) {
    for (uint32_t c = 0; c < H3_AUDIO_CHANNELS; c++)
        for (uint32_t s = 0; s < H3_AUDIO_STREAMS; s++)
            for (uint32_t tt = 0; tt < time; tt++) {
                size_t source = (size_t)c * H3_AUDIO_STREAMS * time +
                    (size_t)s * time + tt;
                size_t destination =
                    (size_t)s * H3_AUDIO_CHANNELS * time +
                    (size_t)tt * H3_AUDIO_CHANNELS + c;
                output[destination] = input[source];
            }
}

static h3_video_latent make_video_latent(int t, int h, int w, float offset) {
    h3_video_latent latent;
    memset(&latent, 0, sizeof(latent));
    latent.time = t;
    latent.height = h;
    latent.width = w;
    size_t count = (size_t)H3_VIDEO_CHANNELS * t * h * w;
    latent.values = malloc(count * sizeof(*latent.values));
    if (!latent.values) die("host allocation failed");
    for (size_t index = 0; index < count; index++)
        latent.values[index] = (float)(int)index * 0.03125f + offset;
    return latent;
}

static h3_audio_latent make_audio_latent(int length, float offset) {
    h3_audio_latent latent;
    memset(&latent, 0, sizeof(latent));
    latent.channels = H3_AUDIO_CHANNELS;
    latent.stereo = H3_AUDIO_STREAMS;
    latent.length = length;
    size_t count = (size_t)H3_AUDIO_CHANNELS * H3_AUDIO_STREAMS * length;
    latent.values = malloc(count * sizeof(*latent.values));
    if (!latent.values) die("host allocation failed");
    for (size_t index = 0; index < count; index++)
        latent.values[index] = (float)(int)index * 0.03125f + offset;
    return latent;
}

static void test_video_rows_single(test_context *test) {
    char error[512];
    h3_video_latent latent = make_video_latent(2, 4, 6, 0.0f);
    size_t count = (size_t)H3_VIDEO_CHANNELS * 2 * 4 * 6;
    float *reference = malloc(count * sizeof(*reference));
    if (!reference) die("host allocation failed");
    patchify_reference(reference, latent.values, 2, 4, 6);

    const h3_video_latent *latents[1] = { &latent };
    h3_gpu_tensor *rows = own(test, h3_conditioning_video_rows(
        test->conditioning, latents, 1, error, sizeof(error)));
    require(h3_gpu_tensor_elements(rows) == count,
            "video rows element count differs");
    expect_exact(rows, reference, count,
                 "video rows differ from the host patchify reference");
    free(reference);
    h3_video_latent_free(&latent);
}

static void test_video_rows_concat(test_context *test) {
    char error[512];
    h3_video_latent first = make_video_latent(1, 2, 2, 0.0f);
    h3_video_latent second = make_video_latent(2, 2, 4, 1.5f);
    size_t first_count = (size_t)H3_VIDEO_CHANNELS * 1 * 2 * 2;
    size_t second_count = (size_t)H3_VIDEO_CHANNELS * 2 * 2 * 4;
    size_t count = first_count + second_count;
    float *reference = malloc(count * sizeof(*reference));
    if (!reference) die("host allocation failed");
    patchify_reference(reference, first.values, 1, 2, 2);
    patchify_reference(reference + first_count, second.values, 2, 2, 4);

    const h3_video_latent *latents[2] = { &first, &second };
    h3_gpu_tensor *rows = own(test, h3_conditioning_video_rows(
        test->conditioning, latents, 2, error, sizeof(error)));
    require(h3_gpu_tensor_elements(rows) == count,
            "concatenated video rows element count differs");
    expect_exact(rows, reference, count,
                 "concatenated video rows differ from the host references");
    free(reference);
    h3_video_latent_free(&first);
    h3_video_latent_free(&second);
}

static void test_video_rows_roundtrip(test_context *test) {
    char error[512];
    h3_video_latent latent = make_video_latent(2, 4, 6, 0.0f);
    size_t count = (size_t)H3_VIDEO_CHANNELS * 2 * 4 * 6;
    const h3_video_latent *latents[1] = { &latent };
    h3_gpu_tensor *rows = own(test, h3_conditioning_video_rows(
        test->conditioning, latents, 1, error, sizeof(error)));
    h3_gpu_tensor *restored = own(test, h3_gpu_tensor_new(
        h3_conditioning_gpu(test->conditioning), count, H3_GPU_F32));
    gpu_ok(test, h3_gpu_begin(h3_conditioning_gpu(test->conditioning)),
           "begin video condition roundtrip");
    gpu_ok(test, h3_gpu_unpatchify(h3_conditioning_gpu(test->conditioning),
                                   restored, rows, 0, 2, 4, 6),
           "unpatchify video condition");
    gpu_ok(test, h3_gpu_submit(h3_conditioning_gpu(test->conditioning)),
           "submit video condition roundtrip");
    expect_exact(restored, latent.values, count,
                 "video condition round-trip lost the latent");
    h3_video_latent_free(&latent);
}

static void test_audio_rows_single(test_context *test) {
    char error[512];
    h3_audio_latent latent = make_audio_latent(5, 0.0f);
    size_t count = (size_t)H3_AUDIO_CHANNELS * H3_AUDIO_STREAMS * 5;
    float *reference = malloc(count * sizeof(*reference));
    if (!reference) die("host allocation failed");
    pack_audio_reference(reference, latent.values, 5);

    const h3_audio_latent *latents[1] = { &latent };
    h3_gpu_tensor *rows = own(test, h3_conditioning_audio_rows(
        test->conditioning, latents, 1, error, sizeof(error)));
    require(h3_gpu_tensor_elements(rows) == count,
            "audio rows element count differs");
    expect_exact(rows, reference, count,
                 "audio rows differ from the host pack reference");
    free(reference);
    h3_audio_latent_free(&latent);
}

static void test_audio_rows_concat(test_context *test) {
    char error[512];
    h3_audio_latent first = make_audio_latent(3, 0.0f);
    h3_audio_latent second = make_audio_latent(5, 2.25f);
    size_t first_count = (size_t)H3_AUDIO_CHANNELS * H3_AUDIO_STREAMS * 3;
    size_t second_count = (size_t)H3_AUDIO_CHANNELS * H3_AUDIO_STREAMS * 5;
    size_t count = first_count + second_count;
    float *reference = malloc(count * sizeof(*reference));
    if (!reference) die("host allocation failed");
    pack_audio_reference(reference, first.values, 3);
    pack_audio_reference(reference + first_count, second.values, 5);

    const h3_audio_latent *latents[2] = { &first, &second };
    h3_gpu_tensor *rows = own(test, h3_conditioning_audio_rows(
        test->conditioning, latents, 2, error, sizeof(error)));
    require(h3_gpu_tensor_elements(rows) == count,
            "concatenated audio rows element count differs");
    expect_exact(rows, reference, count,
                 "concatenated audio rows differ from the host references");
    free(reference);
    h3_audio_latent_free(&first);
    h3_audio_latent_free(&second);
}

static void test_zeros(test_context *test) {
    char error[512];
    size_t count = 1000;
    float *expected = calloc(count, sizeof(*expected));
    if (!expected) die("host allocation failed");
    h3_gpu_tensor *tensor = own(test, h3_conditioning_zeros(
        test->conditioning, count, error, sizeof(error)));
    require(h3_gpu_tensor_elements(tensor) == count,
            "zero tensor element count differs");
    expect_exact(tensor, expected, count, "zero tensor is not zero");
    free(expected);
}

static void test_validation(test_context *test) {
    char error[512];
    error[0] = '\0';
    h3_video_latent odd = make_video_latent(1, 2, 3, 0.0f);
    const h3_video_latent *latents[1] = { &odd };
    require(!h3_conditioning_video_rows(test->conditioning, latents, 1,
                                        error, sizeof(error)) && error[0],
            "odd video width must be rejected with an error message");
    h3_video_latent_free(&odd);

    error[0] = '\0';
    require(!h3_conditioning_video_rows(test->conditioning, NULL, 0,
                                        error, sizeof(error)) && error[0],
            "empty video latent list must be rejected with an error message");

    error[0] = '\0';
    h3_audio_latent bad;
    memset(&bad, 0, sizeof(bad));
    bad.channels = 16;
    bad.stereo = 2;
    bad.length = 4;
    bad.values = calloc((size_t)16 * 2 * 4, sizeof(*bad.values));
    if (!bad.values) die("host allocation failed");
    const h3_audio_latent *audio[1] = { &bad };
    require(!h3_conditioning_audio_rows(test->conditioning, audio, 1,
                                        error, sizeof(error)) && error[0],
            "16-channel audio latent must be rejected with an error message");
    free(bad.values);
}

int main(void) {
    test_context test = {0};
    char error[512];
    test.conditioning =
        h3_conditioning_create("h3_shaders.metal", error, sizeof(error));
    if (!test.conditioning) die(error);
    test_video_rows_single(&test);
    test_video_rows_concat(&test);
    test_video_rows_roundtrip(&test);
    test_audio_rows_single(&test);
    test_audio_rows_concat(&test);
    test_zeros(&test);
    test_validation(&test);
    for (size_t index = 0; index < test.count; index++)
        h3_gpu_tensor_free(test.owned[index]);
    h3_conditioning_free(test.conditioning);
    puts("ok: conditioning rows match references, concatenate, and round-trip");
    return 0;
}