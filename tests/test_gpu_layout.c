/* GPU layout and host-transfer round-trip tests: video patchify/unpatchify,
 * audio pack/unpack, spatial interpolation, LUP temporal slice/pad, LoRA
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

enum { MAX_TENSORS = 64 };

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

/* K7 increment 5: the LUP temporal ops. Slice and pad are pure data
 * movement on [b, c, t, h, w] contiguous layout, so the f32 checks are
 * exact; the bf16 check writes raw bit patterns and compares raw bytes
 * (a bit copy must not reinterpret them, and the case also proves the
 * bf16 pipeline registers). */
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
    free(input);
    free(slice_ref);
    free(pad_ref);
}

/* LoRA merge scaling: inout += scale * (lora_b @ lora_a) for exact binary
 * scales, a zero scale is a no-op, and two scales on the same shape get
 * distinct cached graphs (each result matches its own scale). */
static void test_gpu_lora(test_context *test) {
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
    test_temporal_ops(&test);
    test_gpu_lora(&test);
    for (size_t index = 0; index < test.count; index++)
        h3_gpu_tensor_free(test.owned[index]);
    h3_gpu_free(test.gpu);
    puts("ok: GPU layout round-trips, interpolation, temporal ops, LoRA scaling, and host transfers match references");
    return 0;
}