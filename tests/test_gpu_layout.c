/* GPU layout and host-transfer round-trip tests: video patchify/unpatchify,
 * audio pack/unpack, spatial interpolation, LUP temporal ops, LoRA
 * merge scaling, and tensor read/write for every supported dtype. These
 * re-home the CPU row-conversion
 * coverage deleted from test_h3.c during the refactor. The kernels hard-code
 * 24 video channels and 32-channel/2-stream audio, and the transfers only
 * move bytes without arithmetic, so every comparison below is exact — except
 * the bilinear interpolation checks, which are tolerance-based because the
 * exact resampling weights are an MPSGraph implementation detail. The LoRA
 * checks use exactly representable values, so matmul and scaling stay exact
 * there too. */
#include "h3_gpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_TENSORS = 256 };

typedef struct {
    h3_gpu *gpu;
    h3_gpu_tensor *owned[MAX_TENSORS];
    size_t count;
} test_context;

static void die(const char *message) {
    fprintf(stderr, "FAIL tests/test_gpu_layout.c: %s\n", message);
    exit(1);
}

static h3_gpu_tensor *own(test_context *test, h3_gpu_tensor *tensor) {
    if (!tensor || test->count == MAX_TENSORS) die("tensor allocation failed");
    test->owned[test->count++] = tensor;
    return tensor;
}

static void gpu_ok(test_context *test, int ok, const char *operation) {
    if (!ok) {
        fprintf(stderr, "FAIL tests/test_gpu_layout.c: %s: %s\n", operation,
                h3_gpu_error(test->gpu));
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

/* Tolerance-based companion for the arithmetic kernels (K7 inc 5b):
 * the custom kernels compute in f32 and round once, the MPSGraph they
 * replaced rounded three times in the storage dtype. */
static void expect_close(h3_gpu_tensor *tensor, const float *expected,
                         size_t count, const char *label) {
    float *got = malloc(count * sizeof(*got));
    if (!got || !h3_gpu_tensor_read(tensor, got, count))
        die("cannot read result");
    for (size_t index = 0; index < count; index++)
        if (fabsf(got[index] - expected[index]) > 1e-5f) die(label);
    free(got);
}

/* K7 inc 6: bf16 bit-pattern helpers for the norm/resize tests —
 * truncation is exact for the exactly-representable values used
 * here. */
static uint16_t f32_to_bf16_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (uint16_t)(bits >> 16);
}

static float bf16_bits_to_f32(uint16_t bits) {
    uint32_t word = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &word, sizeof(value));
    return value;
}

/* K7 inc 7: f16 bit-pattern helpers. _Float16 gives the conversion
 * (round-to-nearest-even); the values used in the LoRA test are exactly
 * representable, so the round trip is lossless. */
static uint16_t f32_to_f16_bits(float value) {
    _Float16 half = (_Float16)value;
    uint16_t bits;
    memcpy(&bits, &half, sizeof(bits));
    return bits;
}

static float f16_bits_to_f32(uint16_t bits) {
    _Float16 half;
    memcpy(&half, &bits, sizeof(half));
    return (float)half;
}

static void expect_uniform(h3_gpu_tensor *tensor, float value, size_t count,
                           const char *label) {
    float *got = malloc(count * sizeof(*got));
    if (!got || !h3_gpu_tensor_read(tensor, got, count))
        die("cannot read result");
    for (size_t index = 0; index < count; index++)
        if (fabsf(got[index] - value) > 1e-6f) die(label);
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

static void test_video_patchify(test_context *test) {
    static const uint32_t shapes[][3] = {{1, 2, 2}, {2, 4, 6}};
    for (size_t shape = 0; shape < sizeof(shapes) / sizeof(*shapes);
         shape++) {
        uint32_t t = shapes[shape][0], h = shapes[shape][1],
                w = shapes[shape][2];
        size_t count = (size_t)H3_VIDEO_CHANNELS * t * h * w;
        float *input = malloc(count * sizeof(*input));
        float *reference = malloc(count * sizeof(*reference));
        if (!input || !reference) die("host allocation failed");
        for (size_t index = 0; index < count; index++)
            input[index] = (float)(int)index * 0.03125f;
        patchify_reference(reference, input, t, h, w);

        h3_gpu_tensor *gpu_input = own(test, h3_gpu_tensor_load(
            test->gpu, input, count, H3_GPU_F32));
        h3_gpu_tensor *output = own(test, h3_gpu_tensor_new(
            test->gpu, count, H3_GPU_F32));
        h3_gpu_tensor *restored = own(test, h3_gpu_tensor_new(
            test->gpu, count, H3_GPU_F32));
        gpu_ok(test, h3_gpu_begin(test->gpu), "begin video patchify");
        gpu_ok(test, h3_gpu_patchify(test->gpu, output, 0, gpu_input,
                                     t, h, w), "patchify");
        gpu_ok(test, h3_gpu_unpatchify(test->gpu, restored, output, 0,
                                       t, h, w), "unpatchify");
        gpu_ok(test, h3_gpu_submit(test->gpu), "submit video patchify");
        expect_exact(output, reference, count,
                     "patchify layout differs from the host reference");
        expect_exact(restored, input, count,
                     "patchify round-trip lost the latent");

        /* Offset writes land inside a larger tensor without touching its
         * prefix; offset reads skip a prefix of a larger tensor. */
        size_t offset = H3_VIDEO_TOKEN_SIZE;
        float *padded = calloc(offset + count, sizeof(*padded));
        if (!padded) die("host allocation failed");
        memcpy(padded + offset, reference, count * sizeof(*reference));
        h3_gpu_tensor *padded_output = own(test, h3_gpu_tensor_new(
            test->gpu, offset + count, H3_GPU_F32));
        h3_gpu_tensor *offset_restored = own(test, h3_gpu_tensor_new(
            test->gpu, count, H3_GPU_F32));
        gpu_ok(test, h3_gpu_begin(test->gpu), "begin offset video patchify");
        gpu_ok(test, h3_gpu_patchify(test->gpu, padded_output, offset,
                                     gpu_input, t, h, w),
               "offset patchify");
        gpu_ok(test, h3_gpu_unpatchify(test->gpu, offset_restored,
                                       padded_output, offset, t, h, w),
               "offset unpatchify");
        gpu_ok(test, h3_gpu_submit(test->gpu), "submit offset video patchify");
        expect_exact(padded_output, padded, offset + count,
                     "offset patchify wrote the wrong region");
        expect_exact(offset_restored, input, count,
                     "offset patchify round-trip lost the latent");
        free(input);
        free(reference);
        free(padded);
    }
}

static void test_audio_pack(test_context *test) {
    static const uint32_t times[] = {1, 3};
    for (size_t index = 0; index < sizeof(times) / sizeof(*times);
         index++) {
        uint32_t time = times[index];
        size_t count =
            (size_t)H3_AUDIO_CHANNELS * H3_AUDIO_STREAMS * time;
        float *input = malloc(count * sizeof(*input));
        float *reference = malloc(count * sizeof(*reference));
        if (!input || !reference) die("host allocation failed");
        for (size_t element = 0; element < count; element++)
            input[element] = (float)(int)element * 0.0625f;
        pack_audio_reference(reference, input, time);

        h3_gpu_tensor *gpu_input = own(test, h3_gpu_tensor_load(
            test->gpu, input, count, H3_GPU_F32));
        h3_gpu_tensor *packed = own(test, h3_gpu_tensor_new(
            test->gpu, count, H3_GPU_F32));
        h3_gpu_tensor *unpacked = own(test, h3_gpu_tensor_new(
            test->gpu, count, H3_GPU_F32));
        gpu_ok(test, h3_gpu_begin(test->gpu), "begin audio pack");
        gpu_ok(test, h3_gpu_pack_audio(test->gpu, packed, 0, gpu_input,
                                       time), "pack audio");
        gpu_ok(test, h3_gpu_unpack_audio(test->gpu, unpacked, packed, 0,
                                         time), "unpack audio");
        gpu_ok(test, h3_gpu_submit(test->gpu), "submit audio pack");
        expect_exact(packed, reference, count,
                     "pack_audio layout differs from the host reference");
        expect_exact(unpacked, input, count,
                     "pack_audio round-trip lost the samples");

        size_t offset = H3_AUDIO_CHANNELS; /* one full time slot */
        float *padded = calloc(offset + count, sizeof(*padded));
        if (!padded) die("host allocation failed");
        memcpy(padded + offset, reference, count * sizeof(*reference));
        h3_gpu_tensor *padded_output = own(test, h3_gpu_tensor_new(
            test->gpu, offset + count, H3_GPU_F32));
        h3_gpu_tensor *offset_unpacked = own(test, h3_gpu_tensor_new(
            test->gpu, count, H3_GPU_F32));
        gpu_ok(test, h3_gpu_begin(test->gpu), "begin offset audio pack");
        gpu_ok(test, h3_gpu_pack_audio(test->gpu, padded_output, offset,
                                       gpu_input, time),
               "offset pack audio");
        gpu_ok(test, h3_gpu_unpack_audio(test->gpu, offset_unpacked,
                                         padded_output, offset, time),
               "offset unpack audio");
        gpu_ok(test, h3_gpu_submit(test->gpu), "submit offset audio pack");
        expect_exact(padded_output, padded, offset + count,
                     "offset pack_audio wrote the wrong region");
        expect_exact(offset_unpacked, input, count,
                     "offset pack_audio round-trip lost the samples");
        free(input);
        free(reference);
        free(padded);
    }
}

/* Element sizes must mirror gpu_dtypes[] in h3_gpu.m; the raw-buffer checks
 * below pin the transfer sizing against this table. */
enum { DTYPE_COUNT = 5 };
static const size_t dtype_item_sizes[DTYPE_COUNT] = {
    4, /* H3_GPU_F32 */
    2, /* H3_GPU_BF16 */
    1, /* H3_GPU_I8 */
    4, /* H3_GPU_U32 */
    2, /* H3_GPU_F16 */
};

static void test_tensor_read_write(test_context *test) {
    enum { ELEMENTS = 16, PAD = 4, MAX_ITEM = 4 };
    uint8_t pattern[ELEMENTS * MAX_ITEM], restored[ELEMENTS * MAX_ITEM];
    uint8_t zeros[(ELEMENTS + PAD) * MAX_ITEM];
    for (size_t dtype = 0; dtype < DTYPE_COUNT; dtype++) {
        const size_t item = dtype_item_sizes[dtype];
        const size_t bytes = ELEMENTS * item;
        for (size_t index = 0; index < bytes; index++)
            pattern[index] = (uint8_t)(index * 13 + dtype * 7);
        h3_gpu_tensor *tensor = own(test, h3_gpu_tensor_new(
            test->gpu, ELEMENTS, (h3_gpu_dtype)dtype));
        gpu_ok(test, h3_gpu_tensor_write(tensor, pattern, ELEMENTS),
               "tensor write");
        /* The raw buffer pins the element sizing: a wrong item size in the
         * transfer would leave a gap or spill against this comparison. */
        require(memcmp(h3_gpu_tensor_buffer(tensor), pattern, bytes) == 0,
                "tensor write used the wrong element size");
        memset(restored, 0xAA, sizeof(restored));
        gpu_ok(test, h3_gpu_tensor_read(tensor, restored, ELEMENTS),
               "tensor read");
        require(memcmp(restored, pattern, bytes) == 0,
                "tensor read used the wrong element size");
        require(!h3_gpu_tensor_read(tensor, restored, ELEMENTS + 1),
                "read past the tensor end must fail");
        require(!h3_gpu_tensor_write(tensor, pattern, ELEMENTS + 1),
                "write past the tensor end must fail");

        /* A range write lands after an untouched prefix; a range read skips
         * it, and a partial range read returns the matching slice. */
        h3_gpu_tensor *padded = own(test, h3_gpu_tensor_new(
            test->gpu, ELEMENTS + PAD, (h3_gpu_dtype)dtype));
        memset(zeros, 0, sizeof(zeros));
        gpu_ok(test, h3_gpu_tensor_write(padded, zeros, ELEMENTS + PAD),
               "zero padded tensor");
        gpu_ok(test, h3_gpu_tensor_write_range(padded, PAD, pattern,
                                               ELEMENTS),
               "range tensor write");
        const uint8_t *raw = h3_gpu_tensor_buffer(padded);
        for (size_t index = 0; index < PAD * item; index++)
            require(raw[index] == 0, "range write touched the prefix");
        require(memcmp(raw + PAD * item, pattern, bytes) == 0,
                "range write landed in the wrong region");
        memset(restored, 0xAA, sizeof(restored));
        gpu_ok(test, h3_gpu_tensor_read_range(padded, PAD, restored,
                                              ELEMENTS),
               "range tensor read");
        require(memcmp(restored, pattern, bytes) == 0,
                "range transfer differs");
        gpu_ok(test, h3_gpu_tensor_read_range(padded, PAD + 2, restored,
                                              ELEMENTS - 4),
               "partial range tensor read");
        require(memcmp(restored, pattern + 2 * item,
                       (ELEMENTS - 4) * item) == 0,
                "partial range read differs");
        require(!h3_gpu_tensor_read_range(padded, ELEMENTS + PAD, restored,
                                          1),
                "range read past the tensor end must fail");
        require(!h3_gpu_tensor_write_range(padded, ELEMENTS + PAD, pattern,
                                           1),
                "range write past the tensor end must fail");
    }

    /* Typed spot check: the void* API accepts the natural host type for a
     * dtype without casts, the way production call sites use it. */
    const float samples[] = {1.0f, -2.0f, 0.25f, 4.5f};
    float readback[4];
    h3_gpu_tensor *typed = own(test, h3_gpu_tensor_new(
        test->gpu, 4, H3_GPU_F32));
    gpu_ok(test, h3_gpu_tensor_write(typed, samples, 4), "typed write");
    gpu_ok(test, h3_gpu_tensor_read(typed, readback, 4), "typed read");
    require(memcmp(samples, readback, sizeof(samples)) == 0,
            "typed f32 round-trip differs");
}

/* Spatial interpolation used by the lup condition migration: identity
 * copies exactly, bilinear resampling of a ramp stays within the source
 * range and remains monotonic along the width, and a uniform latent
 * survives the patchify -> unpatchify -> interpolate -> patchify pipeline
 * as a uniform hi-res latent. */
static void test_interpolate(test_context *test) {
    enum { C = 2, H = 4, W = 6, HO = 8, WO = 12 };
    size_t count = (size_t)C * H * W;
    size_t out_count = (size_t)C * HO * WO;
    float *input = malloc(count * sizeof(*input));
    float *readback = malloc(out_count * sizeof(*readback));
    if (!input || !readback) die("host allocation failed");
    for (size_t index = 0; index < count; index++)
        input[index] = (float)(int)index * 0.03125f;
    float lowest = input[0], highest = input[0];
    for (size_t index = 1; index < count; index++) {
        if (input[index] < lowest) lowest = input[index];
        if (input[index] > highest) highest = input[index];
    }

    h3_gpu_tensor *gpu_input = own(test, h3_gpu_tensor_load(
        test->gpu, input, count, H3_GPU_F32));

    /* Identity geometry copies exactly. */
    h3_gpu_tensor *identity = own(test, h3_gpu_tensor_new(
        test->gpu, count, H3_GPU_F32));
    gpu_ok(test, h3_gpu_begin(test->gpu), "begin interpolate identity");
    gpu_ok(test, h3_gpu_interpolate(test->gpu, identity, gpu_input, C, H, W,
                                    H, W), "interpolate identity");
    gpu_ok(test, h3_gpu_submit(test->gpu), "submit interpolate identity");
    expect_exact(identity, input, count, "identity interpolation differs");

    /* A ramp stays within its value range and remains monotonic along W:
     * bilinear resampling is a convex combination of source pixels. */
    h3_gpu_tensor *upscaled = own(test, h3_gpu_tensor_new(
        test->gpu, out_count, H3_GPU_F32));
    gpu_ok(test, h3_gpu_begin(test->gpu), "begin interpolate ramp");
    gpu_ok(test, h3_gpu_interpolate(test->gpu, upscaled, gpu_input, C, H, W,
                                    HO, WO), "interpolate ramp");
    gpu_ok(test, h3_gpu_submit(test->gpu), "submit interpolate ramp");
    if (!h3_gpu_tensor_read(upscaled, readback, out_count))
        die("cannot read interpolated result");
    for (size_t index = 0; index < out_count; index++)
        require(readback[index] >= lowest && readback[index] <= highest,
                "interpolated value left the source range");
    for (uint32_t c = 0; c < C; c++)
        for (uint32_t hh = 0; hh < HO; hh++)
            for (uint32_t ww = 1; ww < WO; ww++) {
                size_t base = (size_t)c * HO * WO + (size_t)hh * WO;
                require(readback[base + ww] >= readback[base + ww - 1],
                        "interpolated ramp is not monotonic");
            }
    free(readback);

    /* Uniform latents survive the lup anchor migration pipeline: a constant
     * lo-res latent patchifies/unpatchifies exactly and interpolates to a
     * constant hi-res latent. */
    const float constant = 0.375f;
    size_t lo_elements = (size_t)H3_VIDEO_CHANNELS * 1 * H * W;
    size_t hi_elements = (size_t)H3_VIDEO_CHANNELS * 1 * HO * WO;
    float *flat = malloc(lo_elements * sizeof(*flat));
    if (!flat) die("host allocation failed");
    for (size_t index = 0; index < lo_elements; index++) flat[index] = constant;
    h3_gpu_tensor *flat_input = own(test, h3_gpu_tensor_load(
        test->gpu, flat, lo_elements, H3_GPU_F32));
    free(flat);
    h3_gpu_tensor *patched_lo = own(test, h3_gpu_tensor_new(
        test->gpu, lo_elements, H3_GPU_F32));
    h3_gpu_tensor *plain = own(test, h3_gpu_tensor_new(
        test->gpu, lo_elements, H3_GPU_F32));
    h3_gpu_tensor *interp = own(test, h3_gpu_tensor_new(
        test->gpu, hi_elements, H3_GPU_F32));
    h3_gpu_tensor *patched_hi = own(test, h3_gpu_tensor_new(
        test->gpu, hi_elements, H3_GPU_F32));
    gpu_ok(test, h3_gpu_begin(test->gpu), "begin migration pipeline");
    gpu_ok(test, h3_gpu_patchify(test->gpu, patched_lo, 0, flat_input,
                                 1, H, W), "migration patchify");
    gpu_ok(test, h3_gpu_unpatchify(test->gpu, plain, patched_lo, 0,
                                   1, H, W), "migration unpatchify");
    gpu_ok(test, h3_gpu_interpolate(test->gpu, interp, plain,
                                    H3_VIDEO_CHANNELS, H, W, HO, WO),
           "migration interpolate");
    gpu_ok(test, h3_gpu_patchify(test->gpu, patched_hi, 0, interp,
                                 1, HO, WO), "migration patchify hi-res");
    gpu_ok(test, h3_gpu_submit(test->gpu), "submit migration pipeline");
    expect_uniform(plain, constant, lo_elements,
                   "migration round-trip lost the uniform latent");
    expect_uniform(patched_hi, constant, hi_elements,
                   "uniform hi-res latent differs");
}

/* K7 increment 6: the LUP group norm and bilinear resize. The group
 * norm case carries a DC offset (~100): single-pass sumsq/n - mean^2
 * is ill-conditioned in f32 at that magnitude, so this case exists to
 * pin the kernel's two-pass centered stats against a double reference.
 * The bf16 case uses exactly-representable values written as raw bits,
 * checked at bf16 storage resolution. Interpolate is checked against a
 * pinned CPU reference that mirrors the kernel's dst * scale convention
 * (measured against MPSGraph on a ramp during increment 6; the graph
 * A/B leg was dropped in increment 12 when the cross-dtype fallbacks
 * were retired). The tail pins the new contract: cross-dtype
 * interpolate/group_norm are rejected outright. */
static void test_group_norm_interp(test_context *test) {
    /* group norm, f32 with a DC offset: b=1 c=8 groups=2, t*h*w=12,
     * so each group spans 48 elements. */
    enum { GB = 1, GC = 8, GT = 2, GH = 2, GW = 3, GGROUPS = 2 };
    const size_t g_plane = (size_t)GT * GH * GW;
    const size_t g_count = (size_t)GB * GC * g_plane;
    const size_t g_group = (size_t)(GC / GGROUPS) * g_plane;
    float *g_input = malloc(g_count * sizeof(*g_input));
    float *g_weight = malloc((size_t)GC * sizeof(*g_weight));
    float *g_bias = malloc((size_t)GC * sizeof(*g_bias));
    double *g_ref = malloc(g_count * sizeof(*g_ref));
    if (!g_input || !g_weight || !g_bias || !g_ref) die("host allocation failed");
    for (size_t index = 0; index < g_count; index++)
        g_input[index] = (float)(100.0 + (double)index * 0.03125);
    for (size_t index = 0; index < GC; index++) {
        g_weight[index] = (float)(1.0 + (double)(index % 3) * 0.125);
        g_bias[index] = (index % 2) ? 0.25 : -0.125;
    }
    for (size_t bi = 0; bi < GB; bi++)
        for (size_t g = 0; g < GGROUPS; g++) {
            size_t base = bi * GC * g_plane + g * g_group;
            double sum = 0.0;
            for (size_t e = 0; e < g_group; e++) sum += g_input[base + e];
            double mean = sum / (double)g_group;
            double sq = 0.0;
            for (size_t e = 0; e < g_group; e++) {
                double d = g_input[base + e] - mean;
                sq += d * d;
            }
            double inv = 1.0 / sqrt(sq / (double)g_group + 1e-5);
            for (size_t e = 0; e < g_group; e++) {
                size_t channel = (base + e) / g_plane;
                g_ref[base + e] =
                    (g_input[base + e] - mean) * inv * g_weight[channel] +
                    g_bias[channel];
            }
        }
    float *g_ref_f32 = malloc(g_count * sizeof(*g_ref_f32));
    if (!g_ref_f32) die("host allocation failed");
    for (size_t index = 0; index < g_count; index++)
        g_ref_f32[index] = (float)g_ref[index];
    h3_gpu_tensor *g_in = own(test, h3_gpu_tensor_load(
        test->gpu, g_input, g_count, H3_GPU_F32));
    h3_gpu_tensor *g_wn = own(test, h3_gpu_tensor_load(
        test->gpu, g_weight, GC, H3_GPU_F32));
    h3_gpu_tensor *g_bn = own(test, h3_gpu_tensor_load(
        test->gpu, g_bias, GC, H3_GPU_F32));
    h3_gpu_tensor *g_out = own(test, h3_gpu_tensor_new(
        test->gpu, g_count, H3_GPU_F32));
    gpu_ok(test, h3_gpu_begin(test->gpu), "begin group norm");
    gpu_ok(test, h3_gpu_group_norm(test->gpu, g_out, g_in, g_wn, g_bn,
                                   GB, GC, GT, GH, GW, GGROUPS),
           "group norm");
    gpu_ok(test, h3_gpu_submit(test->gpu), "submit group norm");
    expect_close(g_out, g_ref_f32, g_count, "group norm DC offset differs");

    /* group norm, bf16: exactly-representable values, raw-bit round
     * trip; the reference is computed from the rounded inputs and the
     * comparison is at bf16 storage resolution. */
    enum { BC = 4, BT = 1, BH = 2, BW = 2, BGROUPS = 2 };
    const size_t b_plane = (size_t)BT * BH * BW;
    const size_t b_count = (size_t)BC * b_plane;
    const size_t b_group = (size_t)(BC / BGROUPS) * b_plane;
    float *b_input = malloc(b_count * sizeof(*b_input));
    float *b_weight = malloc((size_t)BC * sizeof(*b_weight));
    float *b_bias = malloc((size_t)BC * sizeof(*b_bias));
    uint16_t *b_in_bits = malloc(b_count * sizeof(*b_in_bits));
    uint16_t *b_wn_bits = malloc((size_t)BC * sizeof(*b_wn_bits));
    uint16_t *b_bn_bits = malloc((size_t)BC * sizeof(*b_bn_bits));
    uint16_t *b_out_bits = malloc(b_count * sizeof(*b_out_bits));
    if (!b_input || !b_weight || !b_bias || !b_in_bits || !b_wn_bits ||
        !b_bn_bits || !b_out_bits)
        die("host allocation failed");
    for (size_t index = 0; index < b_count; index++)
        b_input[index] = (float)(int)(index % 7) * 0.25f - 1.5f;
    for (size_t index = 0; index < BC; index++) {
        b_weight[index] = 0.5f + (float)index * 0.25f;
        b_bias[index] = 0.125f * (float)index;
    }
    for (size_t index = 0; index < b_count; index++)
        b_in_bits[index] = f32_to_bf16_bits(b_input[index]);
    for (size_t index = 0; index < BC; index++) {
        b_wn_bits[index] = f32_to_bf16_bits(b_weight[index]);
        b_bn_bits[index] = f32_to_bf16_bits(b_bias[index]);
    }
    h3_gpu_tensor *b_in = own(test, h3_gpu_tensor_new(
        test->gpu, b_count, H3_GPU_BF16));
    h3_gpu_tensor *b_wn = own(test, h3_gpu_tensor_new(
        test->gpu, BC, H3_GPU_BF16));
    h3_gpu_tensor *b_bn = own(test, h3_gpu_tensor_new(
        test->gpu, BC, H3_GPU_BF16));
    h3_gpu_tensor *b_out = own(test, h3_gpu_tensor_new(
        test->gpu, b_count, H3_GPU_BF16));
    gpu_ok(test, h3_gpu_tensor_write(b_in, b_in_bits, b_count),
           "bf16 group norm input write");
    gpu_ok(test, h3_gpu_tensor_write(b_wn, b_wn_bits, BC),
           "bf16 group norm weight write");
    gpu_ok(test, h3_gpu_tensor_write(b_bn, b_bn_bits, BC),
           "bf16 group norm bias write");
    gpu_ok(test, h3_gpu_begin(test->gpu), "begin bf16 group norm");
    gpu_ok(test, h3_gpu_group_norm(test->gpu, b_out, b_in, b_wn, b_bn,
                                   1, BC, BT, BH, BW, BGROUPS),
           "bf16 group norm");
    gpu_ok(test, h3_gpu_submit(test->gpu), "submit bf16 group norm");
    gpu_ok(test, h3_gpu_tensor_read(b_out, b_out_bits, b_count),
           "bf16 group norm read");
    for (size_t g = 0; g < BGROUPS; g++) {
        double sum = 0.0;
        for (size_t e = 0; e < b_group; e++)
            sum += (double)bf16_bits_to_f32(b_in_bits[g * b_group + e]);
        double mean = sum / (double)b_group;
        double sq = 0.0;
        for (size_t e = 0; e < b_group; e++) {
            double d = (double)bf16_bits_to_f32(b_in_bits[g * b_group + e]) -
                       mean;
            sq += d * d;
        }
        double inv = 1.0 / sqrt(sq / (double)b_group + 1e-5);
        for (size_t e = 0; e < b_group; e++) {
            size_t flat = g * b_group + e;
            size_t channel = flat / b_plane;
            double want = ((double)bf16_bits_to_f32(b_in_bits[flat]) - mean) *
                              inv * b_weight[channel] + b_bias[channel];
            float got = bf16_bits_to_f32(b_out_bits[flat]);
            float scale = (float)fabs(want);
            if (fabsf(got - (float)want) > 0.01f * scale + 0.001f)
                die("bf16 group norm values differ");
        }
    }

    /* interpolate: 2 channels, 3x4 -> 6x8 (both scales are exactly
     * 0.5, so the pinned reference and the kernel agree to the last
     * f32 bit on the weights; the last row and column exercise the
     * clamp, since dst * scale overshoots in_size - 1 there). */
    enum { IC = 2, IH = 3, IW = 4, IHO = 6, IWO = 8 };
    const size_t i_count = (size_t)IC * IH * IW;
    const size_t i_out_count = (size_t)IC * IHO * IWO;
    float *i_input = malloc(i_count * sizeof(*i_input));
    float *i_ref = malloc(i_out_count * sizeof(*i_ref));
    if (!i_input || !i_ref) die("host allocation failed");
    for (size_t index = 0; index < i_count; index++)
        i_input[index] = sinf((float)index * 0.7f) * 2.0f + 1.0f;
    const float scale_y = (float)IH / (float)IHO;
    const float scale_x = (float)IW / (float)IWO;
    for (size_t ci = 0; ci < IC; ci++)
        for (size_t y = 0; y < IHO; y++)
            for (size_t x = 0; x < IWO; x++) {
                float fy = (float)y * scale_y;
                if (fy < 0.0f) fy = 0.0f;
                if (fy > (float)IH - 1.0f) fy = (float)IH - 1.0f;
                float fx = (float)x * scale_x;
                if (fx < 0.0f) fx = 0.0f;
                if (fx > (float)IW - 1.0f) fx = (float)IW - 1.0f;
                size_t y0 = (size_t)fy, x0 = (size_t)fx;
                size_t y1 = y0 + 1 < IH ? y0 + 1 : IH - 1;
                size_t x1 = x0 + 1 < IW ? x0 + 1 : IW - 1;
                float wy = fy - (float)y0, wx = fx - (float)x0;
                const float *plane = i_input + ci * IH * IW;
                i_ref[ci * IHO * IWO + y * IWO + x] =
                    plane[y0 * IW + x0] * (1.0f - wy) * (1.0f - wx) +
                    plane[y0 * IW + x1] * (1.0f - wy) * wx +
                    plane[y1 * IW + x0] * wy * (1.0f - wx) +
                    plane[y1 * IW + x1] * wy * wx;
            }
    h3_gpu_tensor *i_in = own(test, h3_gpu_tensor_load(
        test->gpu, i_input, i_count, H3_GPU_F32));
    h3_gpu_tensor *i_out = own(test, h3_gpu_tensor_new(
        test->gpu, i_out_count, H3_GPU_F32));
    gpu_ok(test, h3_gpu_begin(test->gpu), "begin interpolate pinned");
    gpu_ok(test, h3_gpu_interpolate(test->gpu, i_out, i_in, IC, IH, IW,
                                    IHO, IWO), "interpolate pinned");
    gpu_ok(test, h3_gpu_submit(test->gpu), "submit interpolate pinned");
    expect_close(i_out, i_ref, i_out_count, "interpolate values differ");

    /* K7 increment 12: the cross-dtype MPSGraph fallbacks are gone —
     * a f32 input into a bf16 output must be rejected outright (the
     * rejection happens before the command gate, so no window is
     * needed). */
    h3_gpu_tensor *i_bf16 = own(test, h3_gpu_tensor_new(
        test->gpu, i_out_count, H3_GPU_BF16));
    require(!h3_gpu_interpolate(test->gpu, i_bf16, i_in, IC, IH, IW,
                                IHO, IWO),
            "cross-dtype interpolate accepted (K7 inc 12)");
    h3_gpu_tensor *g_bf16 = own(test, h3_gpu_tensor_new(
        test->gpu, g_count, H3_GPU_BF16));
    /* f32 weight/bias pass the operand check, so the rejection below
     * must come from the output-dtype gate. */
    require(!h3_gpu_group_norm(test->gpu, g_bf16, g_in, g_wn, g_bn,
                               GB, GC, GT, GH, GW, GGROUPS),
            "cross-dtype group norm accepted (K7 inc 12)");
    free(g_input); free(g_weight); free(g_bias); free(g_ref); free(g_ref_f32);
    free(b_input); free(b_weight); free(b_bias); free(b_in_bits);
    free(b_wn_bits); free(b_bn_bits); free(b_out_bits);
    free(i_input); free(i_ref);
}

/* K7 increment 5: the LUP temporal ops. Slice and pad are pure data
 * movement on [b, c, t, h, w] contiguous layout, so the f32 checks are
 * exact; the bf16 check writes raw bit patterns and compares raw bytes
 * (a bit copy must not reinterpret them, and the case also proves the
 * bf16 pipeline registers). Scale_embed and blend are elementwise
 * arithmetic and compare against CPU references with a tolerance. */
static void test_temporal_ops(test_context *test) {
    enum { B = 1, C = 3, T = 7, H = 2, W = 5 };
    const size_t hw = (size_t)H * W;
    const size_t count = (size_t)B * C * T * hw;
    float *input = malloc(count * sizeof(*input));
    if (!input) die("host allocation failed");
    for (size_t index = 0; index < count; index++)
        input[index] = (float)(int)index * 0.03125f;
    h3_gpu_tensor *gpu_input = own(test, h3_gpu_tensor_load(
        test->gpu, input, count, H3_GPU_F32));

    /* temporal_slice: frames [2, 5) of a 7-frame clip. */
    enum { START = 2, END = 5, OVERLAP = 2 };
    const size_t t_out = END - START;
    const size_t slice_count = (size_t)B * C * t_out * hw;
    float *slice_ref = malloc(slice_count * sizeof(*slice_ref));
    if (!slice_ref) die("host allocation failed");
    for (size_t planar = 0; planar < (size_t)B * C; planar++)
        for (size_t t = 0; t < t_out; t++)
            for (size_t s = 0; s < hw; s++)
                slice_ref[(planar * t_out + t) * hw + s] =
                    input[(planar * T + t + START) * hw + s];
    h3_gpu_tensor *slice = own(test, h3_gpu_tensor_new(
        test->gpu, slice_count, H3_GPU_F32));
    gpu_ok(test, h3_gpu_begin(test->gpu), "begin temporal slice");
    gpu_ok(test, h3_gpu_temporal_slice(test->gpu, slice, gpu_input,
                                       B, C, T, H, W, START, END),
           "temporal slice");
    gpu_ok(test, h3_gpu_submit(test->gpu), "submit temporal slice");
    expect_exact(slice, slice_ref, slice_count, "temporal slice differs");

    /* temporal_pad: overlap 2 clamps the edge frames on both sides. */
    const size_t t_pad = T + OVERLAP * 2;
    const size_t pad_count = (size_t)B * C * t_pad * hw;
    float *pad_ref = malloc(pad_count * sizeof(*pad_ref));
    if (!pad_ref) die("host allocation failed");
    for (size_t planar = 0; planar < (size_t)B * C; planar++)
        for (size_t t = 0; t < t_pad; t++) {
            int src = (int)t - OVERLAP;
            if (src < 0) src = 0;
            if (src > T - 1) src = T - 1;
            for (size_t s = 0; s < hw; s++)
                pad_ref[(planar * t_pad + t) * hw + s] =
                    input[(planar * T + (size_t)src) * hw + s];
        }
    h3_gpu_tensor *pad = own(test, h3_gpu_tensor_new(
        test->gpu, pad_count, H3_GPU_F32));
    gpu_ok(test, h3_gpu_begin(test->gpu), "begin temporal pad");
    gpu_ok(test, h3_gpu_temporal_pad(test->gpu, pad, gpu_input,
                                     B, C, T, H, W, OVERLAP),
           "temporal pad");
    gpu_ok(test, h3_gpu_submit(test->gpu), "submit temporal pad");
    expect_exact(pad, pad_ref, pad_count, "temporal pad differs");

    /* bf16 slice: raw bit patterns in, the same bits out. */
    enum { BT = 4, BW = 4 };
    uint16_t pattern[BT * BW], got[2 * BW];
    for (size_t index = 0; index < BT * BW; index++)
        pattern[index] = (uint16_t)(index * 13 + 7);
    h3_gpu_tensor *gpu_bf16 = own(test, h3_gpu_tensor_new(
        test->gpu, BT * BW, H3_GPU_BF16));
    gpu_ok(test, h3_gpu_tensor_write(gpu_bf16, pattern, BT * BW),
           "bf16 pattern write");
    h3_gpu_tensor *bf16_slice = own(test, h3_gpu_tensor_new(
        test->gpu, 2 * BW, H3_GPU_BF16));
    gpu_ok(test, h3_gpu_begin(test->gpu), "begin bf16 temporal slice");
    gpu_ok(test, h3_gpu_temporal_slice(test->gpu, bf16_slice, gpu_bf16,
                                       1, 1, BT, 1, BW, 1, 3),
           "bf16 temporal slice");
    gpu_ok(test, h3_gpu_submit(test->gpu), "submit bf16 temporal slice");
    gpu_ok(test, h3_gpu_tensor_read(bf16_slice, got, 2 * BW),
           "bf16 slice read");
    for (size_t index = 0; index < 2 * BW; index++)
        require(got[index] == pattern[index + BW],
                "bf16 temporal slice differs");

    /* scale_embed: out = in * (1 + scale) + shift, scale/shift sliced
     * from a [1, 2c, 1, 1, 1] embed (scale in [0, c), shift in
     * [c, 2c)). Tolerance-based: the kernel computes in f32 and rounds
     * once; the graph rounded three times in bf16. */
    enum { EC = 4, ET = 2, EH = 2, EW = 2 };
    const size_t e_hw = (size_t)EH * EW;
    const size_t e_plane = (size_t)ET * e_hw;
    const size_t e_count = (size_t)B * EC * e_plane;
    float *e_input = malloc(e_count * sizeof(*e_input));
    float *e_embed = malloc((size_t)EC * 2 * sizeof(*e_embed));
    float *e_ref = malloc(e_count * sizeof(*e_ref));
    if (!e_input || !e_embed || !e_ref) die("host allocation failed");
    for (size_t index = 0; index < e_count; index++)
        e_input[index] = (float)(int)index * 0.03125f;
    for (size_t index = 0; index < (size_t)EC * 2; index++)
        e_embed[index] = ((float)(int)index - 3.0f) * 0.0625f;
    for (size_t index = 0; index < e_count; index++) {
        const size_t channel = (index / e_plane) % EC;
        e_ref[index] = e_input[index] * (1.0f + e_embed[channel]) +
                       e_embed[EC + channel];
    }
    h3_gpu_tensor *e_gpu_input = own(test, h3_gpu_tensor_load(
        test->gpu, e_input, e_count, H3_GPU_F32));
    h3_gpu_tensor *e_gpu_embed = own(test, h3_gpu_tensor_load(
        test->gpu, e_embed, (size_t)EC * 2, H3_GPU_F32));
    h3_gpu_tensor *e_output = own(test, h3_gpu_tensor_new(
        test->gpu, e_count, H3_GPU_F32));
    gpu_ok(test, h3_gpu_begin(test->gpu), "begin scale embed");
    gpu_ok(test, h3_gpu_scale_embed(test->gpu, e_output, e_gpu_input,
                                    e_gpu_embed, B, EC, ET, EH, EW),
           "scale embed");
    gpu_ok(test, h3_gpu_submit(test->gpu), "submit scale embed");
    expect_close(e_output, e_ref, e_count, "scale embed differs");

    /* K7 increment 13: the cross-dtype MPSGraph fallbacks for
     * slice/pad/scale_embed are gone — a bf16 output over an f32
     * input must be rejected outright (before the command gate, so no
     * window is needed). */
    h3_gpu_tensor *x_bf16 = own(test, h3_gpu_tensor_new(
        test->gpu, count, H3_GPU_BF16));
    require(!h3_gpu_temporal_slice(test->gpu, x_bf16, gpu_input,
                                   B, C, T, H, W, 2, 5),
            "cross-dtype temporal slice accepted (K7 inc 13)");
    require(!h3_gpu_temporal_pad(test->gpu, x_bf16, gpu_input,
                                 B, C, T, H, W, 2),
            "cross-dtype temporal pad accepted (K7 inc 13)");
    require(!h3_gpu_scale_embed(test->gpu, x_bf16, gpu_input,
                                e_gpu_embed, B, C, T, H, W),
            "cross-dtype scale embed accepted (K7 inc 13)");

    /* temporal_blend: in-place ramp-weighted chunk accumulation. The
     * window [offset, offset + t_chunk) has a head ramp, an
     * unweighted middle, and a tail ramp; frames outside the window
     * pass through unchanged. */
    enum { NC = 2, NT = 6, NH = 1, NW = 4, NCHUNK = 5, NOFFSET = 0,
           NSTART = 1, NEND = 2 };
    const size_t n_hw = (size_t)NH * NW;
    const size_t n_count = (size_t)B * NC * NT * n_hw;
    const size_t n_chunk_elems = (size_t)B * NC * NCHUNK * n_hw;
    float *n_inout = malloc(n_count * sizeof(*n_inout));
    float *n_chunk = malloc(n_chunk_elems * sizeof(*n_chunk));
    float *n_ref = malloc(n_count * sizeof(*n_ref));
    if (!n_inout || !n_chunk || !n_ref) die("host allocation failed");
    for (size_t index = 0; index < n_count; index++)
        n_inout[index] = (float)(int)index * 0.03125f;
    for (size_t index = 0; index < n_chunk_elems; index++)
        n_chunk[index] = (float)(48 - (int)index) * 0.0625f;
    for (size_t planar = 0; planar < (size_t)B * NC; planar++)
        for (size_t t = 0; t < NT; t++) {
            const int j = (int)t - NOFFSET;
            const int in_window = j >= 0 && j < NCHUNK;
            float weight = 1.0f;
            if (in_window) {
                if (NEND > 0 && j >= NCHUNK - NEND) {
                    const float i = (float)(j - (NCHUNK - NEND));
                    weight = 1.0f - (i + 1.0f) / (float)(NEND + 1);
                } else if (NSTART > 0 && j < NSTART) {
                    weight = ((float)j + 1.0f) / (float)(NSTART + 1);
                }
            }
            for (size_t s = 0; s < n_hw; s++) {
                const size_t out_idx = (planar * NT + t) * n_hw + s;
                n_ref[out_idx] = n_inout[out_idx];
                if (in_window)
                    n_ref[out_idx] +=
                        n_chunk[(planar * NCHUNK + j) * n_hw + s] * weight;
            }
        }
    h3_gpu_tensor *n_gpu_inout = own(test, h3_gpu_tensor_load(
        test->gpu, n_inout, n_count, H3_GPU_F32));
    h3_gpu_tensor *n_gpu_chunk = own(test, h3_gpu_tensor_load(
        test->gpu, n_chunk, n_chunk_elems, H3_GPU_F32));
    gpu_ok(test, h3_gpu_begin(test->gpu), "begin temporal blend");
    gpu_ok(test, h3_gpu_temporal_blend(test->gpu, n_gpu_inout, n_gpu_chunk,
                                       B, NC, NT, NH, NW, NCHUNK,
                                       NSTART, NEND, NOFFSET),
           "temporal blend");
    gpu_ok(test, h3_gpu_submit(test->gpu), "submit temporal blend");
    expect_close(n_gpu_inout, n_ref, n_count, "temporal blend differs");

    free(input);
    free(slice_ref);
    free(pad_ref);
    free(e_input);
    free(e_embed);
    free(e_ref);
    free(n_inout);
    free(n_chunk);
    free(n_ref);
}

/* K7 inc 7: bf16/f16 same-dtype LoRA merge through the custom kernel.
 * The inputs are exactly representable in the storage dtype, so the
 * encoded bits are lossless; the reference is computed in f32 from the
 * stored inputs (matching the kernel's widen-and-round-once path) and
 * the result is compared at storage resolution. */
static void lora_merge_half_case(test_context *test, h3_gpu_dtype dtype,
                                 const float *base, const float *lora_b,
                                 const float *lora_a, uint32_t out_dim,
                                 uint32_t rank, uint32_t in_dim, float scale,
                                 const char *label) {
    uint16_t (*encode)(float);
    float (*decode)(uint16_t);
    if (dtype == H3_GPU_BF16) {
        encode = f32_to_bf16_bits;
        decode = bf16_bits_to_f32;
    } else {
        encode = f32_to_f16_bits;
        decode = f16_bits_to_f32;
    }
    size_t out_count = (size_t)out_dim * in_dim;
    size_t b_count = (size_t)out_dim * rank;
    size_t a_count = (size_t)rank * in_dim;
    uint16_t *base_bits = malloc(out_count * sizeof(*base_bits));
    uint16_t *b_bits = malloc(b_count * sizeof(*b_bits));
    uint16_t *a_bits = malloc(a_count * sizeof(*a_bits));
    uint16_t *out_bits = malloc(out_count * sizeof(*out_bits));
    if (!base_bits || !b_bits || !a_bits || !out_bits)
        die("host allocation failed");
    for (size_t i = 0; i < out_count; i++) base_bits[i] = encode(base[i]);
    for (size_t i = 0; i < b_count; i++) b_bits[i] = encode(lora_b[i]);
    for (size_t i = 0; i < a_count; i++) a_bits[i] = encode(lora_a[i]);
    h3_gpu_tensor *t_base = own(test, h3_gpu_tensor_new(test->gpu, out_count,
                                                        dtype));
    h3_gpu_tensor *t_b = own(test, h3_gpu_tensor_new(test->gpu, b_count,
                                                      dtype));
    h3_gpu_tensor *t_a = own(test, h3_gpu_tensor_new(test->gpu, a_count,
                                                      dtype));
    gpu_ok(test, h3_gpu_tensor_write(t_base, base_bits, out_count),
           "lora base write");
    gpu_ok(test, h3_gpu_tensor_write(t_b, b_bits, b_count), "lora b write");
    gpu_ok(test, h3_gpu_tensor_write(t_a, a_bits, a_count), "lora a write");
    gpu_ok(test, h3_gpu_begin(test->gpu), "begin half lora merge");
    gpu_ok(test, h3_gpu_lora(test->gpu, t_base, t_b, t_a, out_dim, rank,
                             in_dim, scale), "half lora merge");
    gpu_ok(test, h3_gpu_submit(test->gpu), "submit half lora merge");
    gpu_ok(test, h3_gpu_tensor_read(t_base, out_bits, out_count),
           "half lora read");
    for (uint32_t i = 0; i < out_dim; i++) {
        for (uint32_t j = 0; j < in_dim; j++) {
            float sum = 0.0f;
            for (uint32_t k = 0; k < rank; k++)
                sum += decode(b_bits[i * rank + k]) *
                       decode(a_bits[k * in_dim + j]);
            float want = decode(base_bits[i * in_dim + j]) + scale * sum;
            float got = decode(out_bits[i * in_dim + j]);
            if (fabsf(got - want) > 0.01f * fabsf(want) + 0.001f) die(label);
        }
    }
    free(base_bits);
    free(b_bits);
    free(a_bits);
    free(out_bits);
}

/* K7 inc 11: cross-dtype LoRA merge — the base is stored in
 * base_dtype, the lora operands in lora_dtype, riding the
 * h3_lora_merge_<base>_from_<lora> kernel. The inputs are exactly
 * representable in both dtypes, so the reference is the f32 merge of
 * the stored (encoded) inputs — the kernel's chain: widen the lora
 * operands to f32, accumulate the dot in f32, scale, add the widened
 * base, round once on store to base_dtype. Compared at base
 * resolution. */
static void lora_merge_cross_case(test_context *test, h3_gpu_dtype base_dtype,
                                  h3_gpu_dtype lora_dtype,
                                  const float *base, const float *lora_b,
                                  const float *lora_a, uint32_t out_dim,
                                  uint32_t rank, uint32_t in_dim, float scale,
                                  const char *label) {
    size_t out_count = (size_t)out_dim * in_dim;
    size_t b_count = (size_t)out_dim * rank;
    size_t a_count = (size_t)rank * in_dim;
    /* Encode each operand into its storage bits and decode back to the
     * f32 round-trip value the reference uses (identity for f32). */
    uint16_t (*encode)(float);
    float (*decode)(uint16_t);
    if (lora_dtype == H3_GPU_BF16) {
        encode = f32_to_bf16_bits;
        decode = bf16_bits_to_f32;
    } else {
        encode = f32_to_f16_bits;
        decode = f16_bits_to_f32;
    }
    const int lora_is_f32 = lora_dtype == H3_GPU_F32;
    uint16_t *b_bits = lora_is_f32 ? NULL
        : malloc(b_count * sizeof(*b_bits));
    uint16_t *a_bits = lora_is_f32 ? NULL
        : malloc(a_count * sizeof(*a_bits));
    float *b_f32 = malloc(b_count * sizeof(*b_f32));
    float *a_f32 = malloc(a_count * sizeof(*a_f32));
    uint16_t *base_bits = malloc(out_count * sizeof(*base_bits));
    float *base_f32 = malloc(out_count * sizeof(*base_f32));
    float *out_f32 = malloc(out_count * sizeof(*out_f32));
    uint16_t *out_bits = malloc(out_count * sizeof(*out_bits));
    if (!b_f32 || !a_f32 || !base_bits || !base_f32 || !out_f32 || !out_bits ||
        (!lora_is_f32 && (!b_bits || !a_bits)))
        die("host allocation failed");
    if (lora_is_f32) {
        memcpy(b_f32, lora_b, b_count * sizeof(*b_f32));
        memcpy(a_f32, lora_a, a_count * sizeof(*a_f32));
    } else {
        for (size_t i = 0; i < b_count; i++) {
            b_bits[i] = encode(lora_b[i]);
            b_f32[i] = decode(b_bits[i]);
        }
        for (size_t i = 0; i < a_count; i++) {
            a_bits[i] = encode(lora_a[i]);
            a_f32[i] = decode(a_bits[i]);
        }
    }
    const int base_is_f32 = base_dtype == H3_GPU_F32;
    if (base_is_f32) {
        memcpy(base_f32, base, out_count * sizeof(*base_f32));
    } else {
        uint16_t (*bencode)(float);
        if (base_dtype == H3_GPU_BF16) {
            bencode = f32_to_bf16_bits;
        } else {
            bencode = f32_to_f16_bits;
        }
        for (size_t i = 0; i < out_count; i++) base_bits[i] = bencode(base[i]);
        for (size_t i = 0; i < out_count; i++)
            base_f32[i] = base_dtype == H3_GPU_BF16
                ? bf16_bits_to_f32(base_bits[i])
                : f16_bits_to_f32(base_bits[i]);
    }
    h3_gpu_tensor *t_base = own(test, h3_gpu_tensor_new(test->gpu, out_count,
                                                        base_dtype));
    h3_gpu_tensor *t_b = own(test, h3_gpu_tensor_new(test->gpu, b_count,
                                                      lora_dtype));
    h3_gpu_tensor *t_a = own(test, h3_gpu_tensor_new(test->gpu, a_count,
                                                      lora_dtype));
    gpu_ok(test, h3_gpu_tensor_write(t_base,
            base_is_f32 ? (const void *)base_f32 : (const void *)base_bits,
            out_count), "cross lora base write");
    gpu_ok(test, h3_gpu_tensor_write(t_b,
            lora_is_f32 ? (const void *)b_f32 : (const void *)b_bits,
            b_count), "cross lora b write");
    gpu_ok(test, h3_gpu_tensor_write(t_a,
            lora_is_f32 ? (const void *)a_f32 : (const void *)a_bits,
            a_count), "cross lora a write");
    gpu_ok(test, h3_gpu_begin(test->gpu), "begin cross lora merge");
    gpu_ok(test, h3_gpu_lora(test->gpu, t_base, t_b, t_a, out_dim, rank,
                             in_dim, scale), "cross lora merge");
    gpu_ok(test, h3_gpu_submit(test->gpu), "submit cross lora merge");
    gpu_ok(test, h3_gpu_tensor_read(t_base,
            base_is_f32 ? (void *)out_f32 : (void *)out_bits, out_count),
           "cross lora read");
    for (uint32_t i = 0; i < out_dim; i++) {
        for (uint32_t j = 0; j < in_dim; j++) {
            float sum = 0.0f;
            for (uint32_t k = 0; k < rank; k++)
                sum += b_f32[i * rank + k] * a_f32[k * in_dim + j];
            float want = base_f32[i * in_dim + j] + scale * sum;
            float got;
            if (base_is_f32) {
                got = out_f32[i * in_dim + j];
            } else if (base_dtype == H3_GPU_BF16) {
                got = bf16_bits_to_f32(out_bits[i * in_dim + j]);
            } else {
                got = f16_bits_to_f32(out_bits[i * in_dim + j]);
            }
            if (fabsf(got - want) > 0.01f * fabsf(want) + 0.001f) die(label);
        }
    }
    free(b_bits);
    free(a_bits);
    free(b_f32);
    free(a_f32);
    free(base_bits);
    free(base_f32);
    free(out_f32);
    free(out_bits);
}

/* LoRA merge: inout += scale * (lora_b @ lora_a). The f32 case uses
 * exactly representable values and binary scales, so it matches the host
 * reference bit-for-bit across all three scales. The bf16/f16 cases ride
 * the same-dtype kernel and are compared at storage resolution. The six
 * cross-dtype cases (K7 inc 11) ride h3_lora_merge_<base>_from_<lora>
 * and are compared at base resolution. A zero scale is a successful
 * no-op, and negative or NaN scales are rejected. No case may take an
 * MPSGraph dispatch path — the linear class is MPS-free since inc 10,
 * and the cross-dtype graph was retired in inc 11. */
static void test_gpu_lora(test_context *test) {
    h3_gpu_stats before, after;
    require(h3_gpu_get_stats(test->gpu, &before),
            "cannot read Metal statistics");
    enum { OUT = 4, RANK = 2, IN = 3 };
    size_t out_count = (size_t)OUT * IN;
    size_t b_count = (size_t)OUT * RANK;
    size_t a_count = (size_t)RANK * IN;
    float base[out_count], lora_b[b_count], lora_a[a_count];
    for (size_t i = 0; i < out_count; i++) base[i] = (float)(int)i * 0.5f - 1.0f;
    for (size_t i = 0; i < b_count; i++) lora_b[i] = (float)(int)(i % 3) - 1.0f;
    for (size_t i = 0; i < a_count; i++) lora_a[i] = (float)(int)(i % 5) * 0.25f;

    /* Each scale gets a fresh copy of the base tensor; the merges run
     * sequentially, and each result is compared against base + its own
     * scaled delta. */
    static const float scales[] = {1.0f, 0.5f, 0.25f};
    h3_gpu_tensor *inouts[3];
    for (size_t s = 0; s < 3; s++) {
        inouts[s] = own(test, h3_gpu_tensor_load(test->gpu, base, out_count,
                                                 H3_GPU_F32));
        h3_gpu_tensor *tensor_b = own(test, h3_gpu_tensor_load(
            test->gpu, lora_b, b_count, H3_GPU_F32));
        h3_gpu_tensor *tensor_a = own(test, h3_gpu_tensor_load(
            test->gpu, lora_a, a_count, H3_GPU_F32));
        gpu_ok(test, h3_gpu_begin(test->gpu), "begin lora merge");
        gpu_ok(test, h3_gpu_lora(test->gpu, inouts[s], tensor_b, tensor_a,
                                 OUT, RANK, IN, scales[s]), "lora merge");
        gpu_ok(test, h3_gpu_submit(test->gpu), "submit lora merge");
    }
    float expected[out_count];
    for (size_t s = 0; s < 3; s++) {
        memcpy(expected, base, sizeof(expected));
        for (size_t i = 0; i < OUT; i++)
            for (size_t j = 0; j < IN; j++) {
                float sum = 0.0f;
                for (size_t k = 0; k < RANK; k++)
                    sum += lora_b[i * RANK + k] * lora_a[k * IN + j];
                expected[i * IN + j] += scales[s] * sum;
            }
        expect_exact(inouts[s], expected, out_count,
                     "scaled lora merge differs from the host reference");
    }

    /* The bf16 and f16 same-dtype paths ride the custom kernel; the
     * values are exactly representable in each storage dtype, so the
     * reference is the f32 merge of the stored inputs. */
    lora_merge_half_case(test, H3_GPU_BF16, base, lora_b, lora_a,
                         OUT, RANK, IN, 0.5f,
                         "bf16 lora merge differs from the host reference");
    lora_merge_half_case(test, H3_GPU_F16, base, lora_b, lora_a,
                         OUT, RANK, IN, 0.5f,
                         "f16 lora merge differs from the host reference");

    /* K7 inc 11: the full cross-dtype matrix, all six combinations.
     * Compared at base resolution (the base dtype rounds the result). */
    lora_merge_cross_case(test, H3_GPU_F32, H3_GPU_BF16, base, lora_b,
                          lora_a, OUT, RANK, IN, 0.5f,
                          "f32 base / bf16 lora merge differs from the host "
                          "reference");
    lora_merge_cross_case(test, H3_GPU_F32, H3_GPU_F16, base, lora_b,
                          lora_a, OUT, RANK, IN, 0.5f,
                          "f32 base / f16 lora merge differs from the host "
                          "reference");
    lora_merge_cross_case(test, H3_GPU_BF16, H3_GPU_F32, base, lora_b,
                          lora_a, OUT, RANK, IN, 0.5f,
                          "bf16 base / f32 lora merge differs from the host "
                          "reference");
    lora_merge_cross_case(test, H3_GPU_BF16, H3_GPU_F16, base, lora_b,
                          lora_a, OUT, RANK, IN, 0.5f,
                          "bf16 base / f16 lora merge differs from the host "
                          "reference");
    lora_merge_cross_case(test, H3_GPU_F16, H3_GPU_F32, base, lora_b,
                          lora_a, OUT, RANK, IN, 0.5f,
                          "f16 base / f32 lora merge differs from the host "
                          "reference");
    lora_merge_cross_case(test, H3_GPU_F16, H3_GPU_BF16, base, lora_b,
                          lora_a, OUT, RANK, IN, 0.5f,
                          "f16 base / bf16 lora merge differs from the host "
                          "reference");

    /* A zero scale is a successful no-op: the tensor is untouched. */
    h3_gpu_tensor *untouched = own(test, h3_gpu_tensor_load(
        test->gpu, base, out_count, H3_GPU_F32));
    h3_gpu_tensor *tensor_b = own(test, h3_gpu_tensor_load(
        test->gpu, lora_b, b_count, H3_GPU_F32));
    h3_gpu_tensor *tensor_a = own(test, h3_gpu_tensor_load(
        test->gpu, lora_a, a_count, H3_GPU_F32));
    gpu_ok(test, h3_gpu_lora(test->gpu, untouched, tensor_b, tensor_a,
                             OUT, RANK, IN, 0.0f), "zero-scale lora no-op");
    expect_exact(untouched, base, out_count,
                 "zero-scale lora modified the tensor");

    /* Negative and NaN scales are rejected. */
    require(!h3_gpu_lora(test->gpu, untouched, tensor_b, tensor_a,
                         OUT, RANK, IN, -0.5f),
            "negative lora scale accepted");
    require(!h3_gpu_lora(test->gpu, untouched, tensor_b, tensor_a,
                         OUT, RANK, IN, NAN),
            "NaN lora scale accepted");

    /* K7 inc 11: no case above may touch an MPSGraph path — the linear
     * class has been MPS-free since inc 10 and the cross-dtype graph
     * was retired here, so the counter must not move. */
    require(h3_gpu_get_stats(test->gpu, &after),
            "cannot read Metal statistics");
    require(after.mps_linear_dispatches == before.mps_linear_dispatches,
            "lora merge took an MPSGraph dispatch path (K7 inc 11)");
}

/* K7 inc 14: causal grouped-query attention on the custom bf16
 * kernel — the only remaining path (the env-gated MPSGraph A/B hatch
 * is gone). The inputs are exactly representable in bf16 and the
 * scale is binary, so the reference mirrors the kernel's chain:
 * scale-and-round Q to bf16 (the MLX-matching order), f32 dots and
 * softmax over the causal prefix, weighted V sum in f32, one rounding
 * on store. Compared at bf16 storage resolution. The tail pins the
 * dtype contract: an f32 operand set must be rejected. */
static void test_gqa_causal(test_context *test) {
    enum { GSEQ = 5, GQH = 4, GKVH = 2, GD = 8 };
    const float scale = 0.5f;
    size_t q_count = (size_t)GSEQ * GQH * GD;
    size_t kv_count = (size_t)GSEQ * GKVH * GD;
    float *q = malloc(q_count * sizeof(*q));
    float *k = malloc(kv_count * sizeof(*k));
    float *v = malloc(kv_count * sizeof(*v));
    uint16_t *q_bits = malloc(q_count * sizeof(*q_bits));
    uint16_t *k_bits = malloc(kv_count * sizeof(*k_bits));
    uint16_t *v_bits = malloc(kv_count * sizeof(*v_bits));
    uint16_t *out_bits = malloc(q_count * sizeof(*out_bits));
    if (!q || !k || !v || !q_bits || !k_bits || !v_bits || !out_bits)
        die("host allocation failed");
    for (size_t i = 0; i < q_count; i++) q[i] = (float)(int)(i % 5) * 0.25f - 0.5f;
    for (size_t i = 0; i < kv_count; i++) {
        k[i] = (float)(int)(i % 3) * 0.5f - 0.5f;
        v[i] = (float)(int)(i % 7) * 0.125f - 0.25f;
    }
    for (size_t i = 0; i < q_count; i++) q_bits[i] = f32_to_bf16_bits(q[i]);
    for (size_t i = 0; i < kv_count; i++) {
        k_bits[i] = f32_to_bf16_bits(k[i]);
        v_bits[i] = f32_to_bf16_bits(v[i]);
    }
    h3_gpu_tensor *t_q = own(test, h3_gpu_tensor_new(test->gpu, q_count,
                                                     H3_GPU_BF16));
    h3_gpu_tensor *t_k = own(test, h3_gpu_tensor_new(test->gpu, kv_count,
                                                     H3_GPU_BF16));
    h3_gpu_tensor *t_v = own(test, h3_gpu_tensor_new(test->gpu, kv_count,
                                                     H3_GPU_BF16));
    h3_gpu_tensor *t_out = own(test, h3_gpu_tensor_new(test->gpu, q_count,
                                                       H3_GPU_BF16));
    gpu_ok(test, h3_gpu_tensor_write(t_q, q_bits, q_count), "gqa q write");
    gpu_ok(test, h3_gpu_tensor_write(t_k, k_bits, kv_count), "gqa k write");
    gpu_ok(test, h3_gpu_tensor_write(t_v, v_bits, kv_count), "gqa v write");
    h3_gpu_stats before, after;
    require(h3_gpu_get_stats(test->gpu, &before),
            "cannot read Metal statistics");
    gpu_ok(test, h3_gpu_begin(test->gpu), "begin gqa causal");
    gpu_ok(test, h3_gpu_gqa_causal(test->gpu, t_out, t_q, t_k, t_v,
                                   GSEQ, GQH, GKVH, GD, scale),
           "gqa causal");
    gpu_ok(test, h3_gpu_submit(test->gpu), "submit gqa causal");
    gpu_ok(test, h3_gpu_tensor_read(t_out, out_bits, q_count), "gqa read");
    for (uint32_t row = 0; row < GSEQ; row++) {
        for (uint32_t head = 0; head < GQH; head++) {
            uint32_t kv_head = head / (GQH / GKVH);
            float scores[GSEQ];
            float maximum = -INFINITY;
            for (uint32_t key_row = 0; key_row <= row; key_row++) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < GD; d++) {
                    /* the kernel scales Q and rounds to bf16 first */
                    float qs = bf16_bits_to_f32(f32_to_bf16_bits(
                        bf16_bits_to_f32(q_bits[(row * GQH + head) * GD + d]) *
                        scale));
                    dot += qs * bf16_bits_to_f32(
                        k_bits[(key_row * GKVH + kv_head) * GD + d]);
                }
                scores[key_row] = dot;
                if (dot > maximum) maximum = dot;
            }
            float sum = 0.0f;
            for (uint32_t key_row = 0; key_row <= row; key_row++) {
                scores[key_row] = expf(scores[key_row] - maximum);
                sum += scores[key_row];
            }
            float inverse = 1.0f / sum;
            for (uint32_t d = 0; d < GD; d++) {
                float acc = 0.0f;
                for (uint32_t key_row = 0; key_row <= row; key_row++) {
                    acc += scores[key_row] * inverse *
                           bf16_bits_to_f32(
                               v_bits[(key_row * GKVH + kv_head) * GD + d]);
                }
                float got = bf16_bits_to_f32(
                    out_bits[(row * GQH + head) * GD + d]);
                if (fabsf(got - acc) > 0.01f * fabsf(acc) + 0.001f)
                    die("gqa causal output differs from the reference");
            }
        }
    }
    /* K7 inc 14: the kernel is the only path — the mps_sdpa counter
     * (which the retired graph incremented) must not move. */
    require(h3_gpu_get_stats(test->gpu, &after),
            "cannot read Metal statistics");
    require(after.mps_sdpa_dispatches == before.mps_sdpa_dispatches,
            "gqa causal took an MPSGraph dispatch path (K7 inc 14)");

    /* f32 operands are rejected (bf16-only contract). */
    h3_gpu_tensor *f_q = own(test, h3_gpu_tensor_new(test->gpu, q_count,
                                                     H3_GPU_F32));
    h3_gpu_tensor *f_k = own(test, h3_gpu_tensor_new(test->gpu, kv_count,
                                                     H3_GPU_F32));
    h3_gpu_tensor *f_v = own(test, h3_gpu_tensor_new(test->gpu, kv_count,
                                                     H3_GPU_F32));
    h3_gpu_tensor *f_out = own(test, h3_gpu_tensor_new(test->gpu, q_count,
                                                       H3_GPU_F32));
    gpu_ok(test, h3_gpu_begin(test->gpu), "begin gqa f32 rejection");
    require(!h3_gpu_gqa_causal(test->gpu, f_out, f_q, f_k, f_v,
                               GSEQ, GQH, GKVH, GD, scale),
            "f32 gqa causal accepted (K7 inc 14)");
    gpu_ok(test, h3_gpu_submit(test->gpu), "submit gqa f32 rejection");
    free(q); free(k); free(v);
    free(q_bits); free(k_bits); free(v_bits); free(out_bits);
}

int main(void) {
    test_context test = {0};
    char error[512];
    test.gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!test.gpu) die(error);
    test_video_patchify(&test);
    test_audio_pack(&test);
    test_tensor_read_write(&test);
    test_interpolate(&test);
    test_group_norm_interp(&test);
    test_temporal_ops(&test);
    test_gpu_lora(&test);
    test_gqa_causal(&test);
    for (size_t index = 0; index < test.count; index++)
        h3_gpu_tensor_free(test.owned[index]);
    h3_gpu_free(test.gpu);
    puts("ok: GPU layout round-trips, interpolation, group norm, temporal ops, LoRA scaling, causal GQA, and host transfers match references");
    return 0;
}