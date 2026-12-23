#include "h3_audio_vae.h"

#include "h3_dev.h"
#include "h3_gpu.h"
#include "h3_weights.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    LATENT_CHANNELS = 32,
    LATENT_DIM = 2048,
    DECODER_DIM = 1024,
    STEREO = 2,
    STAGES = 7,
    RESBLOCKS = 3,
    RESIDUAL_PAIRS = 3,
    FILTER_SIZE = 12,
    SAMPLE_RATE = 32000,
    HOP_LENGTH = 800
};

static const uint32_t upsample_rates[STAGES] = {5, 5, 2, 2, 2, 2, 2};
static const uint32_t upsample_kernels[STAGES] = {9, 9, 4, 4, 4, 4, 4};
static const uint32_t residual_kernels[RESBLOCKS] = {3, 7, 11};
static const uint32_t residual_dilations[RESIDUAL_PAIRS] = {1, 3, 5};

typedef struct {
    h3_gpu_tensor *weight;
    h3_gpu_tensor *vector;
    h3_gpu_tensor *magnitude;
    h3_gpu_tensor *bias;
    uint32_t input_channels;
    uint32_t output_channels;
    uint32_t kernel;
    uint32_t padding;
    uint32_t dilation;
    uint32_t stride;
    int transpose;
    /* K7 inc 19: transposed convs whose channels fit the gather
     * kernel's vector gates (c_in % 4 == 0, c_out % 8 == 0) on family
     * 7+ run natively (weight packed [k][c_in][c_out] at normalize
     * time). K7 inc 32: the MPSGraph leg is retired — a decline is
     * fatal. */
    int native;
    /* K7 inc 27: stride-1 dense convs (kernel > 1, c_in % 32 == 0;
     * inc 30 adds the c_in == c_out == 16 stride-1 stage-5 residual
     * convs on the tap-pair tile) run natively on the tap-outer MMA
     * tile (weight packed [c_out][k][c_in] at normalize time).
     * Mutually exclusive with `native` (transpose vs not); when set
     * the weight is packed and the call site must use
     * h3_gpu_conv1d_dense_f32 — the graph cannot read the packed
     * layout, so there is no graph fallback. */
    int dense;
    /* K7 inc 31: the encoder's initial 1->64 conv (c_in == 1, k = 7,
     * pad 3, dilation 1, stride 1) runs natively on the tap-major
     * pair-interleave tile (weight packed [k][c_out] at normalize
     * time; measured 1.08-1.31x vs the graph's warm JIT, parity
     * exact). Mutually exclusive with `dense` (c_in == 1 fails the
     * dense gate), so no graph fallback behind the packed weight —
     * the entry's gates match this flag exactly and HOP_LENGTH = 800
     * guarantees the length % 4 == 0 alignment on every production
     * shape. */
    int cin1k7;
} audio_conv;

typedef struct {
    h3_gpu_tensor *alpha;
    h3_gpu_tensor *beta;
} audio_activation;

typedef struct {
    audio_activation activations[RESIDUAL_PAIRS * 2];
    audio_conv convs1[RESIDUAL_PAIRS];
    audio_conv convs2[RESIDUAL_PAIRS];
} audio_resblock;

typedef struct {
    audio_conv upsample;
    audio_resblock blocks[RESBLOCKS];
} audio_stage;

typedef struct {
    h3_gpu *gpu;
    h3_weight_store *weights;
    h3_gpu_tensor *upsample_filter;
    h3_gpu_tensor *downsample_filter;
    h3_gpu_tensor *hidden;
    uint32_t length;
} audio_context;

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int gpu_op(audio_context *audio, int ok, char *error,
                  size_t error_size, const char *operation) {
    if (ok) return 1;
    fail(error, error_size, "%s: %s", operation, h3_gpu_error(audio->gpu));
    return 0;
}

static void free_tensor(h3_gpu_tensor **tensor) {
    h3_gpu_tensor_free(*tensor);
    *tensor = NULL;
}

static void free_conv(audio_conv *conv) {
    free_tensor(&conv->weight);
    free_tensor(&conv->vector);
    free_tensor(&conv->magnitude);
    free_tensor(&conv->bias);
    memset(conv, 0, sizeof(*conv));
}

static void free_activation(audio_activation *activation) {
    free_tensor(&activation->alpha);
    free_tensor(&activation->beta);
}

static void free_resblock(audio_resblock *block) {
    for (int index = 0; index < RESIDUAL_PAIRS * 2; index++)
        free_activation(&block->activations[index]);
    for (int index = 0; index < RESIDUAL_PAIRS; index++) {
        free_conv(&block->convs1[index]);
        free_conv(&block->convs2[index]);
    }
}

static void free_stage(audio_stage *stage) {
    free_conv(&stage->upsample);
    for (int index = 0; index < RESBLOCKS; index++)
        free_resblock(&stage->blocks[index]);
}

static void free_vae(audio_context *audio) {
    if (!audio) return;
    free_tensor(&audio->upsample_filter);
    free_tensor(&audio->downsample_filter);
    free_tensor(&audio->hidden);
    h3_weight_store_free(audio->weights);
    h3_gpu_free(audio->gpu);
    memset(audio, 0, sizeof(*audio));
}

static h3_gpu_tensor *load(audio_context *audio, const char *name, char *error, size_t error_size) {
    return h3_weight_load(audio->weights, audio->gpu, name, error, error_size);
}

static int load_plain_conv(audio_context *audio, audio_conv *conv,
                           const char *prefix, uint32_t input_channels,
                           uint32_t output_channels, uint32_t kernel,
                           uint32_t padding, uint32_t dilation, int has_bias,
                           char *error, size_t error_size) {
    char name[192];
    conv->input_channels = input_channels;
    conv->output_channels = output_channels;
    conv->kernel = kernel;
    conv->padding = padding;
    conv->dilation = dilation;
    conv->stride = 1;
    snprintf(name, sizeof(name), "%s.weight", prefix);
    conv->weight = load(audio, name, error, error_size);
    if (!conv->weight) return 0;
    if (has_bias) {
        snprintf(name, sizeof(name), "%s.bias", prefix);
        conv->bias = load(audio, name, error, error_size);
        if (!conv->bias) return 0;
    }
    return 1;
}

static int load_normalized_conv(audio_context *audio, audio_conv *conv,
                                const char *prefix,
                                uint32_t input_channels,
                                uint32_t output_channels, uint32_t kernel,
                                uint32_t padding, uint32_t dilation,
                                uint32_t stride, int transpose, int has_bias,
                                char *error, size_t error_size) {
    char name[192];
    uint32_t outer = transpose ? input_channels : output_channels;
    uint32_t inner_channels = transpose ? output_channels : input_channels;
    conv->input_channels = input_channels;
    conv->output_channels = output_channels;
    conv->kernel = kernel;
    conv->padding = padding;
    conv->dilation = dilation;
    conv->stride = stride;
    conv->transpose = transpose;
    h3_gpu_caps caps;
    h3_gpu_get_caps(audio->gpu, &caps);
    /* Family-forward (K7 caps cleanup): apple7 is the floor, enforced once
     * at GPU creation — neither flag below carries an apple10 ceiling, so
     * newer families run the same native conv kernels as apple7. */
    conv->native = transpose && caps.apple7 &&
        (input_channels % 4) == 0 && (output_channels % 8) == 0;
    /* K7 inc 27/28: dense convs (kernel > 1 — the k=1 pointwise convs
     * ride h3_gpu_linear) whose c_in is a clean multiple of 32 run
     * natively on the tap-outer MMA tile. Inc 27 was stride-1 only;
     * inc 28 generalizes the tile to any stride (measured 0.98x vs the
     * graph across the 5 downsamples, parity), so the strided
     * downsamples join — dispatched via encoder_downsample ->
     * h3_gpu_conv1d_dense_strided_f32. The stride-1 dispatchers
     * (run_stride1_conv1d / run_conv) still assume stride == 1; the
     * downsamples are the only stride > 1 site and never route through
     * them. K7 inc 30: the decoder stage 5 residual convs
     * (c_in == c_out == 16, stride 1) join on the tap-pair
     * tile — the second disjunct below; its weight packs like any
     * other dense conv and the masked entry's gate matches this one
     * exactly (no graph fallback behind a packed weight). The static
     * gate here matches the dense entry's; the dispatch-only runtime
     * gate (element counts < UINT32_MAX) is far from binding on every
     * production audio shape. K7 inc 34 removed the rows >= 32 floor
     * it used to share the sentence with: the 5-frame still-image
     * clip's decoder input pre conv runs at rows = 16 (STEREO x
     * audio_t = 2 x 8), and every tap tile bounds-checks its M tail,
     * so tiny shapes are exact on the native route.
     * K7 n8 route: the decoder stage-6 residual convs
     * (c_in == c_out == 8, stride 1) join on the quad-tap n8 tile —
     * the third disjunct below; its weight packs zero-padded to
     * align4(kernel) taps (see normalize_conv) and the dense entry's
     * c8 gate matches this one exactly. */
    conv->dense = !transpose && kernel > 1 && caps.apple7 &&
        ((input_channels % 32) == 0 ||
         (input_channels == 16 && output_channels == 16 && stride == 1) ||
         (input_channels == 8 && output_channels == 8 && stride == 1));
    /* K7 inc 31: the encoder_in shape (c_in == 1, k = 7, pad 3, dil 1,
     * stride 1) joins the native side on the cin1k7 tile — the gates
     * match h3_gpu_conv1d_cin1k7_f32 exactly (padding == 3 baked in
     * the kernel; c_out % 4 for the float4 stores). */
    conv->cin1k7 = !transpose && input_channels == 1 && kernel == 7 &&
        padding == 3 && dilation == 1 && stride == 1 && caps.apple7 &&
        (output_channels % 4) == 0;
    snprintf(name, sizeof(name), "%s.weight_v", prefix);
    conv->vector = load(audio, name, error, error_size);
    if (!conv->vector) return 0;
    snprintf(name, sizeof(name), "%s.weight_g", prefix);
    conv->magnitude = load(audio, name, error, error_size);
    if (!conv->magnitude) return 0;
    size_t elements = (size_t)outer * inner_channels * kernel;
    conv->weight = h3_gpu_tensor_new(audio->gpu, elements, H3_GPU_F32);
    if (!conv->weight) {
        fail(error, error_size, "cannot allocate normalized %s weight: %s",
             prefix, h3_gpu_error(audio->gpu));
        return 0;
    }
    if (has_bias) {
        snprintf(name, sizeof(name), "%s.bias", prefix);
        conv->bias = load(audio, name, error, error_size);
        if (!conv->bias) return 0;
    }
    return 1;
}

static int normalize_conv(audio_context *audio, audio_conv *conv,
                          char *error, size_t error_size) {
    uint32_t outer = conv->transpose ? conv->input_channels :
                                       conv->output_channels;
    uint32_t inner_channels = conv->transpose ? conv->output_channels :
                                                conv->input_channels;
    uint64_t inner = (uint64_t)inner_channels * conv->kernel;
    if (inner > UINT32_MAX) {
        fail(error, error_size, "audio_vae norm conv weight too large");
        return 0;
    }
    if (!gpu_op(audio, h3_gpu_weight_norm(
        audio->gpu, conv->weight, conv->vector, conv->magnitude, outer,
        (uint32_t)inner), error, error_size,
        "audio_vae norm conv weight norm"))
        return 0;
    if (conv->transpose && conv->native) {
        /* K7 inc 19: permute the IOK weight into the packed
         * [k][c_in][c_out] layout the gather kernel reads. */
        size_t elements = (size_t)outer * inner;
        h3_gpu_tensor *packed = h3_gpu_tensor_new(
            audio->gpu, elements, H3_GPU_F32);
        if (!packed) {
            fail(error, error_size,
                 "cannot allocate packed audio_vae weight: %s",
                 h3_gpu_error(audio->gpu));
            return 0;
        }
        if (!gpu_op(audio, h3_gpu_conv_transpose1d_pack_f32(
            audio->gpu, packed, conv->weight, conv->input_channels,
            conv->output_channels, conv->kernel), error, error_size,
            "audio_vae pack conv weight")) {
            h3_gpu_tensor_free(packed);
            return 0;
        }
        h3_gpu_tensor_free(conv->weight);
        conv->weight = packed;
    }
    if (conv->dense) {
        /* K7 inc 27: permute the OIK weight [c_out][c_in][k] into the
         * packed [c_out][k][c_in] (ci fastest) GEMM B-operand layout
         * the tap-outer tile reads. Runs once per weight, at load.
         * K7 n8 route: the stage-6 c8 convs (c_in == c_out == 8,
         * stride 1) ride the quad-tap n8 tile, which reads a pack
         * zero-padded to align4(kernel) taps — their ksize_pad is the
         * padded count; every other dense conv packs tight
         * (ksize_pad == kernel, byte-for-byte the old layout). */
        const int c8_pad = conv->input_channels == 8 &&
                           conv->output_channels == 8 && conv->stride == 1;
        const uint32_t ksize_pad =
            c8_pad ? ((conv->kernel + 3) & ~3u) : conv->kernel;
        size_t elements = (size_t)outer * inner_channels * ksize_pad;
        h3_gpu_tensor *packed = h3_gpu_tensor_new(
            audio->gpu, elements, H3_GPU_F32);
        if (!packed) {
            fail(error, error_size,
                 "cannot allocate packed audio_vae weight: %s",
                 h3_gpu_error(audio->gpu));
            return 0;
        }
        if (!gpu_op(audio, h3_gpu_conv1d_pack_gemm_f32(
            audio->gpu, packed, conv->weight, conv->input_channels,
            conv->output_channels, conv->kernel, ksize_pad), error,
            error_size, "audio_vae pack dense conv weight")) {
            h3_gpu_tensor_free(packed);
            return 0;
        }
        h3_gpu_tensor_free(conv->weight);
        conv->weight = packed;
    }
    if (conv->cin1k7) {
        /* K7 inc 31: permute the OIK weight [c_out][1][k] into the
         * tap-major [k][c_out] layout the pair-interleave tile reads.
         * Runs once per weight, at load (448 floats at production). */
        size_t elements = (size_t)outer * inner;
        h3_gpu_tensor *packed = h3_gpu_tensor_new(
            audio->gpu, elements, H3_GPU_F32);
        if (!packed) {
            fail(error, error_size,
                 "cannot allocate packed audio_vae weight: %s",
                 h3_gpu_error(audio->gpu));
            return 0;
        }
        if (!gpu_op(audio, h3_gpu_conv1d_pack_cin1_f32(
            audio->gpu, packed, conv->weight, conv->output_channels,
            conv->kernel), error, error_size,
            "audio_vae pack encoder_in weight")) {
            h3_gpu_tensor_free(packed);
            return 0;
        }
        h3_gpu_tensor_free(conv->weight);
        conv->weight = packed;
    }
    return 1;
}

static void retire_normalization_inputs(audio_conv *conv) {
    free_tensor(&conv->vector);
    free_tensor(&conv->magnitude);
}

/* K7 inc 27: stride-1 conv1d dispatch shared by the non-resblock dense
 * sites (decoder conv_pre, the encoder's dilated residuals and final
 * conv). A dense conv (weight packed [c_out][k][c_in] at normalize
 * time) rides the tap-outer MMA tile. K7 inc 32: the graph leg that
 * took non-dense convs is retired — dense_f32's static gates match the
 * dense flag, so every production shape here is accepted (measured
 * 0.92-0.97x vs the graph across the full production envelope;
 * parity) and a non-dense shape is a hard error. The decoder residual
 * convs route through run_conv instead (they also try the thin kernel
 * for the c_out==1 output conv). */
static int run_stride1_conv1d(audio_context *audio, h3_gpu_tensor *output,
                             const h3_gpu_tensor *input,
                             const audio_conv *conv, uint32_t length,
                             const char *label, char *error,
                             size_t error_size) {
    if (!conv->dense) {
        fail(error, error_size,
             "%s: conv is not dense-eligible for the native tile "
             "(c_in %u, c_out %u, k %u)",
             label, conv->input_channels, conv->output_channels,
             conv->kernel);
        return 0;
    }
    return gpu_op(audio, h3_gpu_conv1d_dense_f32(
        audio->gpu, output, input, conv->weight, conv->bias, STEREO,
        length, conv->input_channels, conv->output_channels,
        conv->kernel, conv->padding, conv->dilation), error, error_size,
        label);
}

static int load_activation(audio_context *audio,
                           audio_activation *activation, const char *prefix,
                           char *error, size_t error_size) {
    char name[224];
    snprintf(name, sizeof(name), "%s.act.alpha", prefix);
    activation->alpha = load(audio, name, error, error_size);
    if (!activation->alpha) return 0;
    snprintf(name, sizeof(name), "%s.act.beta", prefix);
    activation->beta = load(audio, name, error, error_size);
    return activation->beta != NULL;
}

static int load_filters(audio_context *audio, char *error,
                        size_t error_size) {
    audio->upsample_filter = load(audio, "decoder.activation_post.upsample.filter", error, error_size);
    audio->downsample_filter = load(audio, "decoder.activation_post.downsample.lowpass.filter", error, error_size);
    return audio->upsample_filter && audio->downsample_filter;
}

static int parse_float_array(const char *json, const char *key, float *values,
                             size_t count, char *error, size_t error_size) {
    char pattern[64];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *cursor = strstr(json, pattern);
    if (!cursor || !(cursor = strchr(cursor + strlen(pattern), ':')) ||
        !(cursor = strchr(cursor, '['))) {
        fail(error, error_size, "audio_vae config is missing %s", key);
        return 0;
    }
    cursor++;
    for (size_t index = 0; index < count; index++) {
        while (*cursor == ' ' || *cursor == '\n' || *cursor == '\r' ||
               *cursor == '\t') cursor++;
        errno = 0;
        char *end = NULL;
        float value = strtof(cursor, &end);
        if (errno || end == cursor || !isfinite(value)) {
            fail(error, error_size, "audio_vae config has malformed %s", key);
            return 0;
        }
        values[index] = value;
        cursor = end;
        while (*cursor == ' ' || *cursor == '\n' || *cursor == '\r' ||
               *cursor == '\t') cursor++;
        if (index + 1 < count) {
            if (*cursor++ != ',') {
                fail(error, error_size, "audio_vae config has short %s", key);
                return 0;
            }
        } else if (*cursor != ']') {
            fail(error, error_size, "audio_vae config has long %s", key);
            return 0;
        }
    }
    return 1;
}

static int load_latent_normalization(const char *weight_directory,
                                     float *mean, float *deviation,
                                     char *error, size_t error_size) {
    size_t path_size = strlen(weight_directory) + strlen("/config.json") + 1;
    char *path = malloc(path_size);
    if (!path) {
        fail(error, error_size, "out of memory resolving audio_vae config");
        return 0;
    }
    snprintf(path, path_size, "%s/config.json", weight_directory);
    FILE *file = fopen(path, "rb");
    if (!file || fseek(file, 0, SEEK_END)) {
        fail(error, error_size, "cannot open audio_vae config %s: %s", path,
             strerror(errno));
        if (file) fclose(file);
        free(path);
        return 0;
    }
    long end = ftell(file);
    if (end < 1 || end > 1024 * 1024 || fseek(file, 0, SEEK_SET)) {
        fail(error, error_size, "invalid audio_vae config %s", path);
        fclose(file);
        free(path);
        return 0;
    }
    char *json = malloc((size_t)end + 1);
    if (!json || fread(json, 1, (size_t)end, file) != (size_t)end) {
        fail(error, error_size, "cannot read audio_vae config %s", path);
        free(json);
        fclose(file);
        free(path);
        return 0;
    }
    json[end] = '\0';
    fclose(file);
    free(path);
    int ok = parse_float_array(json, "latents_mean", mean, LATENT_CHANNELS,
                               error, error_size) &&
             parse_float_array(json, "latents_std", deviation,
                               LATENT_CHANNELS, error, error_size);
    free(json);
    if (ok) for (int channel = 0; channel < LATENT_CHANNELS; channel++) {
        if (deviation[channel] <= 0.0f) {
            fail(error, error_size,
                 "audio_vae latent std dev is invalid");
            return 0;
        }
    }
    return ok;
}

static int prepare_input(audio_context *audio, h3_gpu_tensor *input,
                         h3_gpu_tensor *mean, h3_gpu_tensor *std,
                         char *error, size_t error_size) {
    int ok = 1;
#define OP(call, label) do {                                                            \
    if (!gpu_op(audio, (call), error, error_size, label)) { ok = 0; goto end; }    \
} while (0)
    h3_gpu_tensor *projected = NULL, *hidden = NULL;
    audio_conv projection = {0}, pre = {0};
    if (!load_plain_conv(audio, &projection, "dec_in_proj",
                         LATENT_CHANNELS, LATENT_DIM, 1, 0, 1, 1,
                         error, error_size) ||
        !load_normalized_conv(audio, &pre, "decoder.conv_pre",
                              LATENT_DIM, DECODER_DIM, 7, 3, 1, 1, 0, 1,
                              error, error_size)) {
        ok = 0;
        goto end;
    }
    projected = h3_gpu_tensor_new(
        audio->gpu, (size_t)STEREO * audio->length * LATENT_DIM, H3_GPU_F32);
    hidden = h3_gpu_tensor_new(
        audio->gpu, (size_t)STEREO * audio->length * DECODER_DIM, H3_GPU_F32);
    if (!projected || !hidden) {
        fail(error, error_size, "cannot allocate audio_vae input activations: %s",
             h3_gpu_error(audio->gpu));
        ok = 0;
        goto end;
    }
    OP(h3_gpu_begin(audio->gpu),
        "audio_vae input begin");
    if (!normalize_conv(audio, &pre, error, error_size)) {
        ok = 0;
        goto end;
    }
    uint32_t audio_count = STEREO * audio->length * LATENT_CHANNELS;
    OP(h3_gpu_unstandardize(audio->gpu, input, input, mean, std,
                            audio_count, LATENT_CHANNELS, 1),
        "audio_vae input unstandardize");
    /* K7 k1pw (2026-12-18, tests/conv1d_k1_bench.c, branch k7.k1pw):
     * the k1 no-pad convs are GEMMs and ride h3_gpu_linear like the
     * video encoder's k1 shortcut (inc 18). Measured on the production
     * shapes with the exact-fit m64n64 tile + the dtype-scoped f32
     * N-floor: dec_in_proj 1.0-1.25x; the encoder residual pointwise
     * (line ~888) s1 1.10-1.34x / s2 1.08-1.10x / s3 1.03x parity /
     * s4 0.86x / s5 0.92x — the s4/s5 loss is byroneverson's accepted
     * residual (the graph's kernel body stays ahead there; the M/N
     * tile sweep found no better shape). The k=1 weight [c_out][c_in]
     * is already the linear layout — no repack. */
    OP(h3_gpu_linear(audio->gpu, projected, input, projection.weight,
                     projection.bias, STEREO * audio->length,
                     LATENT_CHANNELS, LATENT_DIM),
        "audio_vae input proj");
    if (!run_stride1_conv1d(audio, hidden, projected, &pre, audio->length,
                            "audio_vae input pre conv", error, error_size)) {
        ok = 0;
        goto end;
    }
    OP(h3_gpu_submit(audio->gpu),
        "audio_vae input submit");
    audio->hidden = hidden;
    hidden = NULL;
end:
    h3_gpu_tensor_free(projected);
    h3_gpu_tensor_free(hidden);
    free_conv(&projection);
    free_conv(&pre);
#undef OP
    return ok;
}

static int load_stage(audio_context *audio, audio_stage *stage, int index,
                      char *error, size_t error_size) {
    uint32_t input_channels = DECODER_DIM >> index;
    uint32_t output_channels = DECODER_DIM >> (index + 1);
    uint32_t rate = upsample_rates[index];
    uint32_t kernel = upsample_kernels[index];
    uint32_t padding = (kernel - rate) / 2;
    char prefix[192];
    snprintf(prefix, sizeof(prefix), "decoder.ups.%d.0", index);
    if (!load_normalized_conv(audio, &stage->upsample, prefix,
                              input_channels, output_channels, kernel, padding,
                              1, rate, 1, 1, error, error_size)) return 0;

    for (int block_index = 0; block_index < RESBLOCKS; block_index++) {
        int global = index * RESBLOCKS + block_index;
        audio_resblock *block = &stage->blocks[block_index];
        uint32_t residual_kernel = residual_kernels[block_index];
        for (int pair = 0; pair < RESIDUAL_PAIRS; pair++) {
            for (int which = 0; which < 2; which++) {
                int activation = pair * 2 + which;
                snprintf(prefix, sizeof(prefix),
                         "decoder.resblocks.%d.activations.%d", global,
                         activation);
                if (!load_activation(audio, &block->activations[activation],
                                     prefix, error, error_size)) return 0;
            }
            uint32_t dilation = residual_dilations[pair];
            uint32_t dilated_padding =
                dilation * (residual_kernel - 1) / 2;
            snprintf(prefix, sizeof(prefix),
                     "decoder.resblocks.%d.convs1.%d", global, pair);
            if (!load_normalized_conv(
                    audio, &block->convs1[pair], prefix, output_channels,
                    output_channels, residual_kernel, dilated_padding,
                    dilation, 1, 0, 1, error, error_size)) return 0;
            snprintf(prefix, sizeof(prefix),
                     "decoder.resblocks.%d.convs2.%d", global, pair);
            if (!load_normalized_conv(
                    audio, &block->convs2[pair], prefix, output_channels,
                    output_channels, residual_kernel,
                    (residual_kernel - 1) / 2, 1, 1, 0, 1, error,
                    error_size)) return 0;
        }
    }
    return 1;
}

static int normalize_stage(audio_context *audio, audio_stage *stage,
                           char *error, size_t error_size) {
    if (!gpu_op(audio, h3_gpu_begin(audio->gpu), error, error_size,
                "audio_vae norm begin") ||
        !normalize_conv(audio, &stage->upsample, error, error_size)) return 0;
    for (int block = 0; block < RESBLOCKS; block++)
        for (int pair = 0; pair < RESIDUAL_PAIRS; pair++)
            if (!normalize_conv(audio, &stage->blocks[block].convs1[pair],
                                error, error_size) ||
                !normalize_conv(audio, &stage->blocks[block].convs2[pair],
                                error, error_size)) return 0;
    if (!gpu_op(audio, h3_gpu_submit(audio->gpu), error, error_size,
                "audio_vae norm submit")) return 0;
    retire_normalization_inputs(&stage->upsample);
    for (int block = 0; block < RESBLOCKS; block++)
        for (int pair = 0; pair < RESIDUAL_PAIRS; pair++) {
            retire_normalization_inputs(&stage->blocks[block].convs1[pair]);
            retire_normalization_inputs(&stage->blocks[block].convs2[pair]);
        }
    return 1;
}

static int run_activation(audio_context *audio, h3_gpu_tensor *output,
                          const h3_gpu_tensor *input,
                          const audio_activation *activation,
                          uint32_t length, uint32_t channels, char *error,
                          size_t error_size) {
    return gpu_op(audio, h3_gpu_alias_free_snake(
        audio->gpu, output, input, activation->alpha, activation->beta,
        audio->upsample_filter, audio->downsample_filter, STEREO, length,
        channels), error, error_size, "audio_vae alias free snake");
}

static int run_conv(audio_context *audio, h3_gpu_tensor *output,
                    const h3_gpu_tensor *input, const audio_conv *conv,
                    uint32_t length, char *error, size_t error_size) {
    int ok;
    if (conv->transpose) {
        /* K7 inc 32: the graph leg is retired — the gather kernel's
         * gates match the native flag, so a decline is fatal. */
        if (!conv->native) {
            fail(error, error_size,
                 "audio_vae transposed conv declined (c_in %u, c_out %u, "
                 "k %u): the native gather kernel needs c_in %% 4 == 0 "
                 "and c_out %% 8 == 0",
                 conv->input_channels, conv->output_channels, conv->kernel);
            return 0;
        }
        /* K7 inc 19: native gather-form kernel; weight was packed
         * [k][c_in][c_out] at normalize time. */
        ok = h3_gpu_conv_transpose1d_gather_f32(
            audio->gpu, output, input, conv->weight, conv->bias, STEREO,
            length, conv->input_channels, conv->output_channels,
            conv->kernel, conv->stride, conv->padding);
    } else if (conv->dense) {
        /* K7 inc 27: stride-1 dense convs (decoder residual convs,
         * c_in % 32 == 0; inc 30 adds the c_in == c_out == 16
         * stage-5 residual convs on the tap-pair TileN=16 tile)
         * ride the tap-outer MMA tile; the weight was packed
         * [c_out][k][c_in] at normalize time. The graph cannot read
         * the packed layout and dense_f32's static gates match the
         * dense flag, so there is no graph fallback here — every
         * production shape is accepted (measured 0.93x vs the graph,
         * parity; the graph rides the f32 linear ceiling). */
        ok = h3_gpu_conv1d_dense_f32(
            audio->gpu, output, input, conv->weight, conv->bias, STEREO,
            length, conv->input_channels, conv->output_channels,
            conv->kernel, conv->padding, conv->dilation);
    } else {
        /* K7 inc 23: the decoder output conv (8->1) rides the native
         * threadgroup-tile kernel, measured 1.10-1.17x over MPSGraph
         * across warm and cold shader-cache states. K7 inc 29: the
         * stage 6 residual convs (c_in = c_out = 8, kernels {3,7,11},
         * dilations {1,3,5}) join it on the thin entry's small-c tail
         * (measured >= parity on all three geometries, 1.08-1.76x on
         * the graph's worst shape). The stage 5 convs (c = 16) left
         * the graph at inc 30 on the tap-pair MMA tile (they take the
         * dense branch above; the scalar small-c tiles measured
         * 0.37-0.84x there and pinned at inc 29). The encoder's 1->64
         * initial conv does not go through run_conv; at inc 31 it
         * left the graph on the cin1k7 tap-major pair-interleave
         * tile (1.08-1.31x vs the graph's warm JIT, parity exact —
         * the thin c_in==1 kernel it replaces here pinned at inc 23
         * and was re-confirmed at the inc-28 revisit). K7 inc 32:
         * the graph leg is retired — a thin decline is fatal. */
        ok = h3_gpu_conv1d_thin_f32(
            audio->gpu, output, input, conv->weight, conv->bias, STEREO,
            length, conv->input_channels, conv->output_channels,
            conv->kernel, conv->padding, conv->dilation);
        if (!ok) {
            fail(error, error_size,
                 "audio_vae conv residual declined (c_in %u, c_out %u, "
                 "k %u, pad %u, dil %u): %s",
                 conv->input_channels, conv->output_channels, conv->kernel,
                 conv->padding, conv->dilation, h3_gpu_error(audio->gpu));
            return 0;
        }
    }
    return gpu_op(audio, ok, error, error_size,
                  conv->transpose ? "audio_vae conv transposed" :
                                    "audio_vae conv residual");
}

static int run_stage(audio_context *audio, audio_stage *stage, int index,
                     char *error, size_t error_size) {
    uint32_t input_length = audio->length;
    uint32_t channels = DECODER_DIM >> (index + 1);
    uint32_t kernel = upsample_kernels[index];
    uint32_t stride = upsample_rates[index];
    uint32_t padding = (kernel - stride) / 2;
    uint64_t expanded = (uint64_t)(input_length - 1) * stride + kernel -
                        2 * padding;
    if (expanded > UINT32_MAX) {
        fail(error, error_size, "audio_vae run length overflows");
        return 0;
    }
    uint32_t output_length = (uint32_t)expanded;
    uint64_t elements64 = (uint64_t)STEREO * output_length * channels;
    if (elements64 > UINT32_MAX || elements64 > SIZE_MAX) {
        fail(error, error_size, "audio_vae run activation is too large");
        return 0;
    }
    size_t elements = (size_t)elements64;
    h3_gpu_tensor *upsampled = h3_gpu_tensor_new(audio->gpu, elements, H3_GPU_F32);
    h3_gpu_tensor *sum = h3_gpu_tensor_new(audio->gpu, elements, H3_GPU_F32);
    h3_gpu_tensor *work = h3_gpu_tensor_new(audio->gpu, elements, H3_GPU_F32);
    h3_gpu_tensor *activated = h3_gpu_tensor_new(audio->gpu, elements, H3_GPU_F32);
    h3_gpu_tensor *branch = h3_gpu_tensor_new(audio->gpu, elements, H3_GPU_F32);
    int ok = upsampled && sum && work && activated && branch;
    if (!ok) {
        fail(error, error_size, "cannot allocate audio_vae stage activations: %s",
             h3_gpu_error(audio->gpu));
        goto done;
    }
    ok = gpu_op(audio, h3_gpu_begin(audio->gpu), error, error_size,
                "audio_vae run begin") &&
         run_conv(audio, upsampled, audio->hidden, &stage->upsample,
                  input_length, error, error_size);
    for (int block_index = 0; ok && block_index < RESBLOCKS; block_index++) {
        audio_resblock *block = &stage->blocks[block_index];
        h3_gpu_tensor *target = block_index == 0 ? sum : work;
        ok = gpu_op(audio, h3_gpu_copy(audio->gpu, target, 0, upsampled, 0,
                                           elements), error, error_size,
                    "audio_vae run copy residual input");
        for (int pair = 0; ok && pair < RESIDUAL_PAIRS; pair++) {
            ok = run_activation(audio, activated, target,
                                &block->activations[pair * 2], output_length,
                                channels, error, error_size) &&
                 run_conv(audio, branch, activated, &block->convs1[pair],
                          output_length, error, error_size) &&
                 run_activation(audio, activated, branch,
                                &block->activations[pair * 2 + 1],
                                output_length, channels, error, error_size) &&
                 run_conv(audio, branch, activated, &block->convs2[pair],
                          output_length, error, error_size) &&
                 gpu_op(audio, h3_gpu_add_scaled(
                     audio->gpu, target, target, branch, 1.0f, 1.0f,
                     (uint32_t)elements), error, error_size,
                     "audio_vae run residual add");
        }
        if (ok && block_index == 1)
            ok = gpu_op(audio, h3_gpu_add_scaled(
                audio->gpu, sum, sum, work, 1.0f, 1.0f,
                (uint32_t)elements), error, error_size,
                "audio_vae run resblock accumulation");
        if (ok && block_index == 2)
            ok = gpu_op(audio, h3_gpu_add_scaled(
                audio->gpu, sum, sum, work, 1.0f / 3.0f, 1.0f / 3.0f,
                (uint32_t)elements), error, error_size,
                "audio_vae run resblock average");
    }
    if (ok) ok = gpu_op(audio, h3_gpu_submit(audio->gpu), error, error_size,
                        "audio_vae run submit");
    if (ok) {
        free_tensor(&audio->hidden);
        audio->hidden = sum;
        sum = NULL;
        audio->length = output_length;
    }

done:
    h3_gpu_tensor_free(upsampled);
    h3_gpu_tensor_free(sum);
    h3_gpu_tensor_free(work);
    h3_gpu_tensor_free(activated);
    h3_gpu_tensor_free(branch);
    return ok;
}

static int decode_output(audio_context *audio, h3_audio_waveform *output,
                         char *error, size_t error_size) {
    audio_activation activation = {0};
    audio_conv post = {0};
    h3_gpu_tensor *activated = NULL, *waveform = NULL;
    size_t hidden_elements = (size_t)STEREO * audio->length * 8;
    size_t waveform_elements = (size_t)STEREO * audio->length;
    int ok = load_activation(audio, &activation, "decoder.activation_post", error, error_size) &&
             load_normalized_conv(audio, &post, "decoder.conv_post", 8, 1, 7,
                                  3, 1, 1, 0, 0, error, error_size);
    if (!ok) goto done;
    activated = h3_gpu_tensor_new(audio->gpu, hidden_elements, H3_GPU_F32);
    waveform = h3_gpu_tensor_new(audio->gpu, waveform_elements, H3_GPU_F32);
    if (!activated || !waveform || waveform_elements > UINT32_MAX) {
        fail(error, error_size, "cannot allocate audio_vae output: %s",
             h3_gpu_error(audio->gpu));
        ok = 0;
        goto done;
    }
    ok = gpu_op(audio, h3_gpu_begin(audio->gpu), error, error_size,
                "audio_vae output begint") &&
         normalize_conv(audio, &post, error, error_size) &&
         run_activation(audio, activated, audio->hidden, &activation,
                        audio->length, 8, error, error_size) &&
         run_conv(audio, waveform, activated, &post, audio->length,
                  error, error_size) &&
         gpu_op(audio, h3_gpu_clip(audio->gpu, waveform, waveform,
                                   (uint32_t)waveform_elements,
                                   -1.0f, 1.0f), error, error_size,
                "audio_vae output clip") &&
         gpu_op(audio, h3_gpu_submit(audio->gpu), error, error_size,
                "audio_vae output submit");
    if (!ok) goto done;
    output->pcm = malloc(waveform_elements * sizeof(*output->pcm));
    if (!output->pcm || !h3_gpu_tensor_read(
            waveform, output->pcm, waveform_elements)) {
        fail(error, error_size, "cannot read audio_vae waveform");
        free(output->pcm);
        output->pcm = NULL;
        ok = 0;
        goto done;
    }
    output->channels = STEREO;
    output->samples = (int)audio->length;
    output->sample_rate = SAMPLE_RATE;

done:
    h3_gpu_tensor_free(activated);
    h3_gpu_tensor_free(waveform);
    free_activation(&activation);
    free_conv(&post);
    return ok;
}

int h3_audio_vae_decode(const char *weight_directory,
                        const char *shader_source_path,
                        h3_gpu_tensor *audio_latent, int latent_length,
                        h3_audio_vae_progress progress, void *progress_opaque,
                        h3_audio_waveform *output,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (output) memset(output, 0, sizeof(*output));
    if (!weight_directory || !*weight_directory || !shader_source_path ||
        !*shader_source_path || !audio_latent || !output ||
        latent_length < 1 || latent_length > INT32_MAX / HOP_LENGTH) {
        fail(error, error_size, "invalid audio_vae decode arguments");
        return 0;
    }
    audio_context audio = {0};
    audio.length = (uint32_t)latent_length;
    audio.gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (!audio.gpu) return 0;
    h3_gpu_profile_set_label(audio.gpu, "audio vae decoder");
    h3_gpu_tensor_transfer(audio.gpu, audio_latent);
    audio.weights = h3_weight_store_open(weight_directory, error, error_size);
    if (!audio.weights) return 0;
    h3_gpu_tensor *mean = h3_gpu_tensor_new(audio.gpu, LATENT_CHANNELS, H3_GPU_F32);
    h3_gpu_tensor *std = h3_gpu_tensor_new(audio.gpu, LATENT_CHANNELS, H3_GPU_F32);
    if (!load_latent_normalization(weight_directory,
                                   (float *)h3_gpu_tensor_buffer(mean),
                                   (float *)h3_gpu_tensor_buffer(std),
                                   error, error_size)) return 0;
    int ok = load_filters(&audio, error, error_size) &&
             prepare_input(&audio, audio_latent, mean, std,
                           error, error_size);
    free_tensor(&mean);
    free_tensor(&std);
    for (int index = 0; ok && index < STAGES; index++) {
        audio_stage stage = {0};
        ok = load_stage(&audio, &stage, index, error, error_size) &&
             normalize_stage(&audio, &stage, error, error_size) &&
             run_stage(&audio, &stage, index, error, error_size);
        free_stage(&stage);
        if (ok && progress) progress(index + 1, STAGES, progress_opaque);
    }
    if (ok) ok = audio.length == (uint32_t)latent_length * HOP_LENGTH;
    if (!ok && error && error_size && !error[0])
        fail(error, error_size, "audio_vae produced the wrong sample count");
    if (ok) ok = decode_output(&audio, output, error, error_size);
    if (ok && !h3_gpu_get_stats(audio.gpu, &output->gpu_stats)) {
        fail(error, error_size, "cannot read audio_vae gpu statistics");
        ok = 0;
    }
    free_vae(&audio);
    if (!ok) h3_audio_waveform_free(output);
    return ok;
}

void h3_audio_waveform_free(h3_audio_waveform *waveform) {
    if (!waveform) return;
    free(waveform->pcm);
    memset(waveform, 0, sizeof(*waveform));
}

enum {
    ENCODER_STAGES = 5,
    ENCODER_RESIDUALS = 3,
    ENCODER_HEADS = 8,
    ENCODER_DIM = 64
};

static const uint32_t encoder_strides[ENCODER_STAGES] = {2, 4, 4, 5, 5};
static const uint32_t encoder_dilations[ENCODER_RESIDUALS] = {1, 3, 9};

static void encoder_trace(audio_context *audio, const char *label,
                          const h3_gpu_tensor *tensor, size_t elements) {
    (void)audio;
    if (!h3_dev_get()->dev_audio_encoder_trace || !tensor || !elements) return;
    float *values = malloc(elements * sizeof(*values));
    if (!values || !h3_gpu_tensor_read(tensor, values, elements)) {
        free(values);
        return;
    }
    double sum = 0.0, square = 0.0;
    for (size_t index = 0; index < elements; index++) {
        sum += values[index];
        square += (double)values[index] * values[index];
    }
    fprintf(stderr, "audio trace %-12s n=%zu mean=%.9g rms=%.9g first=",
            label, elements, sum / (double)elements,
            sqrt(square / (double)elements));
    for (size_t index = 0; index < (elements < 6 ? elements : 6); index++)
        fprintf(stderr, " % .7g", values[index]);
    fputc('\n', stderr);
    free(values);
}

static int encoder_conv_length(uint32_t length, uint32_t kernel,
                               uint32_t stride, uint32_t padding,
                               uint32_t dilation, uint32_t *result) {
    uint64_t effective = (uint64_t)dilation * (kernel - 1) + 1;
    uint64_t padded = (uint64_t)length + 2 * padding;
    if (!result || !stride || padded < effective) return 0;
    uint64_t output = (padded - effective) / stride + 1;
    if (!output || output > UINT32_MAX) return 0;
    *result = (uint32_t)output;
    return 1;
}

static int encoder_initial(audio_context *audio, const float *pcm, int samples,
                           char *error, size_t error_size) {
    uint32_t padded = (uint32_t)(((uint64_t)(uint32_t)samples +
                                  HOP_LENGTH - 1) / HOP_LENGTH * HOP_LENGTH);
    size_t input_elements = (size_t)STEREO * padded;
    float *input_rows = calloc(input_elements, sizeof(*input_rows));
    if (!input_rows) {
        fail(error, error_size, "out of memory padding reference audio");
        return 0;
    }
    for (int channel = 0; channel < STEREO; channel++)
        memcpy(input_rows + (size_t)channel * padded,
               pcm + (size_t)channel * (size_t)samples,
               (size_t)samples * sizeof(*pcm));
    h3_gpu_tensor *input = h3_gpu_tensor_load(
        audio->gpu, input_rows, input_elements, H3_GPU_F32);
    free(input_rows);
    audio_conv conv = {0};
    h3_gpu_tensor *hidden = h3_gpu_tensor_new(
        audio->gpu, (size_t)STEREO * padded * ENCODER_DIM, H3_GPU_F32);
    int ok = input && hidden && load_normalized_conv(
        audio, &conv, "encoder.block.0", 1, ENCODER_DIM, 7, 3, 1, 1, 0, 1,
        error, error_size);
    if (!ok && error && error_size && !error[0])
        fail(error, error_size, "cannot allocate audio_vae encoder input: %s",
             h3_gpu_error(audio->gpu));
    if (ok && !conv.cin1k7) {
        /* K7 inc 32: the graph leg inc 31 offered for other shapes is
         * retired. The cin1k7 gate covers every production geometry
         * (c_in 1, k 7, pad 3, dil 1, stride 1, c_out % 4 == 0, and
         * padded is a multiple of HOP_LENGTH = 800 so length % 4 == 0
         * always holds). */
        fail(error, error_size,
             "audio_vae encoder input conv is outside the cin1k7 gate "
             "(c_out %u)", conv.output_channels);
        ok = 0;
    }
    if (ok) {
        /* K7 inc 32: also fixes an inc-31 ordering bug — the entry ran
         * above begin/normalize_conv, so it never had an open command
         * buffer or the packed weight. It now runs inside the chain. */
        ok = gpu_op(audio, h3_gpu_begin(audio->gpu), error, error_size,
                    "audio_vae encoder input begin") &&
            normalize_conv(audio, &conv, error, error_size) &&
            gpu_op(audio, h3_gpu_conv1d_cin1k7_f32(
                audio->gpu, hidden, input, conv.weight, conv.bias, STEREO,
                padded, ENCODER_DIM, 3),
                error, error_size, "audio_vae encoder input convolution") &&
            gpu_op(audio, h3_gpu_submit(audio->gpu), error, error_size,
                   "audio_vae encoder input submit");
    }
    if (ok) {
        audio->hidden = hidden;
        audio->length = padded;
        hidden = NULL;
        encoder_trace(audio, "initial", audio->hidden,
                      (size_t)STEREO * padded * ENCODER_DIM);
    }
    h3_gpu_tensor_free(input);
    h3_gpu_tensor_free(hidden);
    free_conv(&conv);
    return ok;
}

static int encoder_residual(audio_context *audio, int stage, int residual,
                            uint32_t channels, char *error,
                            size_t error_size) {
    char name[224];
    h3_gpu_tensor *alpha1 = NULL, *alpha2 = NULL;
    h3_gpu_tensor *activated = NULL, *branch = NULL;
    audio_conv conv1 = {0}, conv2 = {0};
    uint32_t dilation = encoder_dilations[residual];
    snprintf(name, sizeof(name),
             "encoder.block.%d.block.%d.block.0.alpha", stage, residual);
    alpha1 = load(audio, name, error, error_size);
    snprintf(name, sizeof(name),
             "encoder.block.%d.block.%d.block.1", stage, residual);
    int ok = alpha1 && load_normalized_conv(
        audio, &conv1, name, channels, channels, 7, 3 * dilation, dilation,
        1, 0, 1, error, error_size);
    snprintf(name, sizeof(name),
             "encoder.block.%d.block.%d.block.2.alpha", stage, residual);
    if (ok) alpha2 = load(audio, name, error, error_size);
    snprintf(name, sizeof(name),
             "encoder.block.%d.block.%d.block.3", stage, residual);
    if (ok) ok = alpha2 && load_normalized_conv(
        audio, &conv2, name, channels, channels, 1, 0, 1, 1, 0, 1,
        error, error_size);
    size_t elements = (size_t)STEREO * audio->length * channels;
    if (ok) {
        activated = h3_gpu_tensor_new(audio->gpu, elements, H3_GPU_F32);
        branch = h3_gpu_tensor_new(audio->gpu, elements, H3_GPU_F32);
        if (!activated || !branch) {
            fail(error, error_size,
                 "cannot allocate audio_vae encoder residual activations: %s",
                 h3_gpu_error(audio->gpu));
            ok = 0;
        }
    }
    if (ok) ok = gpu_op(audio, h3_gpu_begin(audio->gpu), error, error_size,
                        "audio_vae encoder residual begin") &&
        normalize_conv(audio, &conv1, error, error_size) &&
        normalize_conv(audio, &conv2, error, error_size) &&
        gpu_op(audio, h3_gpu_snake1d(
            audio->gpu, activated, audio->hidden, alpha1, STEREO,
            audio->length, channels), error, error_size,
            "audio_vae encoder residual snake1d") &&
        run_stride1_conv1d(audio, branch, activated, &conv1,
                           audio->length,
                           "audio_vae encoder residual dilated conv",
                           error, error_size) &&
        gpu_op(audio, h3_gpu_snake1d(
            audio->gpu, activated, branch, alpha2, STEREO, audio->length,
            channels), error, error_size, "audio_vae encoder residual snake1d") &&
        /* K7 k1pw: the pointwise (k=1, no-pad) residual conv is a GEMM —
         * rides h3_gpu_linear (s1 1.10-1.34x, s2 1.08-1.10x, s3 parity,
         * s4/s5 0.86/0.92x accepted; the [c_out][c_in] k=1 weight is
         * already the linear layout). */
        gpu_op(audio, h3_gpu_linear(
            audio->gpu, branch, activated, conv2.weight, conv2.bias,
            STEREO * audio->length, channels, channels), error, error_size,
            "audio_vae encoder residual pointwise conv") &&
        gpu_op(audio, h3_gpu_add_scaled(
            audio->gpu, audio->hidden, audio->hidden, branch, 1.0f, 1.0f,
            (uint32_t)elements), error, error_size,
            "audio_vae encoder residual add") &&
        gpu_op(audio, h3_gpu_submit(audio->gpu), error, error_size,
            "audio_vae encoder residual submit ");
    h3_gpu_tensor_free(alpha1);
    h3_gpu_tensor_free(alpha2);
    h3_gpu_tensor_free(activated);
    h3_gpu_tensor_free(branch);
    free_conv(&conv1);
    free_conv(&conv2);
    return ok;
}

static int encoder_downsample(audio_context *audio, int stage,
                              uint32_t channels, char *error,
                              size_t error_size) {
    char name[192];
    h3_gpu_tensor *alpha = NULL, *activated = NULL, *down = NULL;
    audio_conv conv = {0};
    uint32_t stride = encoder_strides[stage - 1];
    uint32_t kernel = stride * 2;
    uint32_t padding = (stride + 1) / 2;
    uint32_t output_length = 0;
    snprintf(name, sizeof(name), "encoder.block.%d.block.3.alpha", stage);
    alpha = load(audio, name, error, error_size);
    snprintf(name, sizeof(name), "encoder.block.%d.block.4", stage);
    int ok = alpha && load_normalized_conv(
        audio, &conv, name, channels, channels * 2, kernel, padding, 1,
        stride, 0, 1, error, error_size) &&
        encoder_conv_length(audio->length, kernel, stride, padding, 1,
                            &output_length);
    size_t input_elements = (size_t)STEREO * audio->length * channels;
    size_t output_elements = (size_t)STEREO * output_length * channels * 2;
    if (ok) {
        activated = h3_gpu_tensor_new(audio->gpu, input_elements, H3_GPU_F32);
        down = h3_gpu_tensor_new(audio->gpu, output_elements, H3_GPU_F32);
        if (!activated || !down) {
            fail(error, error_size,
                 "cannot allocate audio_vae encoder downsample: %s",
                 h3_gpu_error(audio->gpu));
            ok = 0;
        }
    }
    if (ok && !conv.dense) {
        /* K7 inc 32: the graph leg is retired — a non-dense downsample
         * conv is fatal (the dense gate's c_in % 32 holds on every
         * production shape). */
        fail(error, error_size,
             "audio_vae encoder downsample conv is not dense-eligible "
             "(c_in %u, c_out %u, k %u, stride %u)",
             channels, channels * 2, kernel, stride);
        ok = 0;
    }
    if (ok) ok = gpu_op(audio, h3_gpu_begin(audio->gpu), error, error_size,
                        "audio_vae encoder downsample begin") &&
        normalize_conv(audio, &conv, error, error_size) &&
        gpu_op(audio, h3_gpu_snake1d(
            audio->gpu, activated, audio->hidden, alpha, STEREO,
            audio->length, channels), error, error_size,
            "audio_vae encoder downsample snake1d") &&
        /* K7 inc 28: the strided downsamples ride the native strided
         * tap-outer MMA tile (weight packed [c_out][k][c_in] by
         * normalize_conv). K7 inc 32: the graph leg for non-dense
         * convs is retired — the dense tile's static gates match the
         * dense flag (checked above); measured 0.98x aggregate vs the
         * graph (parity, inc-27 precedent). */
        gpu_op(audio, h3_gpu_conv1d_dense_strided_f32(
            audio->gpu, down, activated, conv.weight, conv.bias, STEREO,
            audio->length, channels, channels * 2, kernel, stride,
            padding, 1),
            error, error_size, "audio_vae encoder downsample conv") &&
        gpu_op(audio, h3_gpu_submit(audio->gpu), error, error_size,
               "audio_vae encoder downsample submit");
    if (ok) {
        free_tensor(&audio->hidden);
        audio->hidden = down;
        down = NULL;
        audio->length = output_length;
        char label[32];
        snprintf(label, sizeof(label), "down%d", stage);
        encoder_trace(audio, label, audio->hidden, output_elements);
    }
    h3_gpu_tensor_free(alpha);
    h3_gpu_tensor_free(activated);
    h3_gpu_tensor_free(down);
    free_conv(&conv);
    return ok;
}

static int encoder_final_conv(audio_context *audio, char *error,
                              size_t error_size) {
    h3_gpu_tensor *alpha = load(audio, "encoder.block.6.alpha", error, error_size);
    audio_conv conv = {0};
    h3_gpu_tensor *activated = NULL, *hidden = NULL;
    int ok = alpha && load_normalized_conv(
        audio, &conv, "encoder.block.7", LATENT_DIM, LATENT_DIM, 3, 1, 1,
        1, 0, 1, error, error_size);
    size_t elements = (size_t)STEREO * audio->length * LATENT_DIM;
    if (ok) {
        activated = h3_gpu_tensor_new(audio->gpu, elements, H3_GPU_F32);
        hidden = h3_gpu_tensor_new(audio->gpu, elements, H3_GPU_F32);
        if (!activated || !hidden) {
            fail(error, error_size,
                 "cannot allocate audio_vae encoder final activations: %s",
                 h3_gpu_error(audio->gpu));
            ok = 0;
        }
    }
    if (ok) ok = gpu_op(audio, h3_gpu_begin(audio->gpu), error, error_size,
                        "audio_vae encoder final begin") &&
        normalize_conv(audio, &conv, error, error_size) &&
        gpu_op(audio, h3_gpu_snake1d(
            audio->gpu, activated, audio->hidden, alpha, STEREO,
            audio->length, LATENT_DIM), error, error_size,
            "audio_vae encoder final snake1d") &&
        run_stride1_conv1d(audio, hidden, activated, &conv,
                           audio->length,
                           "audio_vae encoder final convolution",
                           error, error_size) &&
        gpu_op(audio, h3_gpu_submit(audio->gpu), error, error_size,
               "audio_vae encoder final submit");
    if (ok) {
        free_tensor(&audio->hidden);
        audio->hidden = hidden;
        hidden = NULL;
        encoder_trace(audio, "finalconv", audio->hidden, elements);
    }
    h3_gpu_tensor_free(alpha);
    h3_gpu_tensor_free(activated);
    h3_gpu_tensor_free(hidden);
    free_conv(&conv);
    return ok;
}

static int load_norm(audio_context *audio, const char *prefix,
                     h3_gpu_tensor **weight, h3_gpu_tensor **bias,
                     char *error, size_t error_size) {
    char name[160];
    snprintf(name, sizeof(name), "%s.weight", prefix);
    *weight = load(audio, name, error, error_size);
    snprintf(name, sizeof(name), "%s.bias", prefix);
    *bias = load(audio, name, error, error_size);
    return *weight && *bias;
}

static int load_linear(audio_context *audio, const char *prefix,
                       h3_gpu_tensor **weight, h3_gpu_tensor **bias,
                       int has_bias, char *error, size_t error_size) {
    char name[160];
    snprintf(name, sizeof(name), "%s.weight", prefix);
    *weight = load(audio, name, error, error_size);
    if (has_bias) {
        snprintf(name, sizeof(name), "%s.bias", prefix);
        *bias = load(audio, name, error, error_size);
    }
    return *weight && (!has_bias || *bias);
}

static int encoder_projection_branch(audio_context *audio,
                                     h3_gpu_tensor **base,
                                     char *error, size_t error_size) {
    h3_gpu_tensor *norm_w = NULL, *norm_b = NULL;
    h3_gpu_tensor *proj_w = NULL, *proj_b = NULL;
    h3_gpu_tensor *normalized = NULL, *projected = NULL;
    uint32_t rows = STEREO * audio->length;
    int ok = load_norm(audio, "pre_block.norm3", &norm_w, &norm_b, error, error_size) &&
        load_linear(audio, "pre_block.proj", &proj_w, &proj_b, 1, error, error_size);
    if (ok) {
        normalized = h3_gpu_tensor_new(
            audio->gpu, (size_t)rows * LATENT_DIM, H3_GPU_F32);
        projected = h3_gpu_tensor_new(
            audio->gpu, (size_t)rows * LATENT_CHANNELS, H3_GPU_F32);
        if (!normalized || !projected) {
            fail(error, error_size,
                 "cannot allocate audio_vae projection branch: %s",
                 h3_gpu_error(audio->gpu));
            ok = 0;
        }
    }
    if (ok) ok = gpu_op(audio, h3_gpu_begin(audio->gpu), error, error_size,
                        "audio_vae projection begin") &&
        gpu_op(audio, h3_gpu_layer_norm(
            audio->gpu, normalized, audio->hidden, norm_w, norm_b, rows,
            LATENT_DIM, 1e-5f), error, error_size,
            "audio_vae projection layer norm") &&
        gpu_op(audio, h3_gpu_linear(
            audio->gpu, projected, normalized, proj_w, proj_b, rows,
            LATENT_DIM, LATENT_CHANNELS), error, error_size,
            "audio_vae projection linear") &&
        gpu_op(audio, h3_gpu_submit(audio->gpu), error, error_size,
               "audio_vae projection submit");
    if (ok) {
        *base = projected;
        projected = NULL;
        encoder_trace(audio, "base", *base,
                      (size_t)rows * LATENT_CHANNELS);
    }
    h3_gpu_tensor_free(norm_w); h3_gpu_tensor_free(norm_b);
    h3_gpu_tensor_free(proj_w); h3_gpu_tensor_free(proj_b);
    h3_gpu_tensor_free(normalized); h3_gpu_tensor_free(projected);
    return ok;
}

static int encoder_attention_branch(audio_context *audio,
                                    h3_gpu_tensor *base,
                                    char *error, size_t error_size) {
    h3_gpu_tensor *norm_w = NULL, *norm_b = NULL, *qkv_w = NULL;
    h3_gpu_tensor *unused_bias = NULL, *q_bias = NULL, *k_bias = NULL;
    h3_gpu_tensor *v_bias = NULL, *proj_w = NULL, *proj_b = NULL;
    h3_gpu_tensor *normalized = NULL, *qkv = NULL, *query = NULL;
    h3_gpu_tensor *key = NULL, *value = NULL, *attended = NULL;
    h3_gpu_tensor *pooled = NULL, *projected = NULL;
    uint32_t rows = STEREO * audio->length;
    size_t attention_elements = (size_t)rows * LATENT_DIM;
    int ok = load_norm(audio, "pre_block.norm1", &norm_w, &norm_b, error, error_size) &&
        load_linear(audio, "pre_block.attn.qkv", &qkv_w, &unused_bias, 0, error, error_size);
    if (ok) q_bias = load(audio, "pre_block.attn.q_bias", error, error_size);
    if (ok) k_bias = load(audio, "pre_block.attn.zero_k_bias", error, error_size);
    if (ok) v_bias = load(audio, "pre_block.attn.v_bias", error, error_size);
    if (ok) ok = q_bias && k_bias && v_bias &&
        load_linear(audio, "pre_block.attn.proj", &proj_w, &proj_b, 1, error, error_size);
    if (ok) {
        normalized = h3_gpu_tensor_new(audio->gpu, attention_elements, H3_GPU_F32);
        qkv = h3_gpu_tensor_new(audio->gpu, attention_elements * 3, H3_GPU_F32);
        query = h3_gpu_tensor_new(audio->gpu, attention_elements, H3_GPU_F32);
        key = h3_gpu_tensor_new(audio->gpu, attention_elements, H3_GPU_F32);
        value = h3_gpu_tensor_new(audio->gpu, attention_elements, H3_GPU_F32);
        attended = h3_gpu_tensor_new(audio->gpu, attention_elements, H3_GPU_F32);
        pooled = h3_gpu_tensor_new(
            audio->gpu, (size_t)rows * LATENT_CHANNELS, H3_GPU_F32);
        projected = h3_gpu_tensor_new(
            audio->gpu, (size_t)rows * LATENT_CHANNELS, H3_GPU_F32);
        if (!normalized || !qkv || !query || !key || !value || !attended ||
            !pooled || !projected) {
            fail(error, error_size,
                 "cannot allocate audio_vae attention branch: %s",
                 h3_gpu_error(audio->gpu));
            ok = 0;
        }
    }
    if (ok) ok = gpu_op(audio, h3_gpu_begin(audio->gpu), error, error_size,
                        "audio_vae attention begin") &&
        gpu_op(audio, h3_gpu_layer_norm(
            audio->gpu, normalized, audio->hidden, norm_w, norm_b, rows,
            LATENT_DIM, 1e-5f), error, error_size,
            "audio_vae attention layer norm") &&
        gpu_op(audio, h3_gpu_linear(
            audio->gpu, qkv, normalized, qkv_w, NULL, rows, LATENT_DIM,
            LATENT_DIM * 3), error, error_size, "audio_vae attention qkv") &&
        gpu_op(audio, h3_gpu_audio_qkv_split(
            audio->gpu, query, key, value, qkv, q_bias, k_bias, v_bias,
            STEREO, audio->length, ENCODER_HEADS,
            LATENT_DIM / ENCODER_HEADS), error, error_size,
            "audio_vae attention qkv split") &&
        gpu_op(audio, h3_gpu_sdpa_causal(
            audio->gpu, attended, query, key, value, STEREO, audio->length,
            ENCODER_HEADS, LATENT_DIM / ENCODER_HEADS,
            1.0f / sqrtf((float)(LATENT_DIM / ENCODER_HEADS))),
            error, error_size, "audio_vae attention causal") &&
        gpu_op(audio, h3_gpu_audio_attention_pool(
            audio->gpu, pooled, attended, STEREO, audio->length,
            ENCODER_HEADS, LATENT_DIM / ENCODER_HEADS, LATENT_CHANNELS),
            error, error_size, "audio_vae attention pooling") &&
        gpu_op(audio, h3_gpu_linear(
            audio->gpu, projected, pooled, proj_w, proj_b, rows,
            LATENT_CHANNELS, LATENT_CHANNELS), error, error_size,
            "audio_vae attention output") &&
        gpu_op(audio, h3_gpu_add_scaled(
            audio->gpu, base, base, projected, 1.0f, 1.0f,
            rows * LATENT_CHANNELS), error, error_size,
            "audio_vae attention add") &&
        gpu_op(audio, h3_gpu_submit(audio->gpu), error, error_size,
               "audio_vae attention submit");
    if (ok) encoder_trace(audio, "base+attn", base,
                          (size_t)rows * LATENT_CHANNELS);
    h3_gpu_tensor_free(norm_w); h3_gpu_tensor_free(norm_b);
    h3_gpu_tensor_free(qkv_w); h3_gpu_tensor_free(q_bias);
    h3_gpu_tensor_free(k_bias); h3_gpu_tensor_free(v_bias);
    h3_gpu_tensor_free(proj_w); h3_gpu_tensor_free(proj_b);
    h3_gpu_tensor_free(normalized); h3_gpu_tensor_free(qkv);
    h3_gpu_tensor_free(query); h3_gpu_tensor_free(key);
    h3_gpu_tensor_free(value); h3_gpu_tensor_free(attended);
    h3_gpu_tensor_free(pooled); h3_gpu_tensor_free(projected);
    return ok;
}

static int encoder_mlp(audio_context *audio, h3_gpu_tensor *base,
                       char *error, size_t error_size) {
    h3_gpu_tensor *n2w = NULL, *n2b = NULL, *nmw = NULL, *nmb = NULL;
    h3_gpu_tensor *w0 = NULL, *b0 = NULL, *w1 = NULL, *b1 = NULL;
    h3_gpu_tensor *w2 = NULL, *b2 = NULL;
    h3_gpu_tensor *norm2 = NULL, *normm = NULL, *gate = NULL, *linear = NULL;
    h3_gpu_tensor *geglu = NULL, *branch = NULL;
    uint32_t rows = STEREO * audio->length;
    int ok = load_norm(audio, "pre_block.norm2", &n2w, &n2b, error, error_size) &&
        load_norm(audio, "pre_block.mlp.norm", &nmw, &nmb, error, error_size) &&
        load_linear(audio, "pre_block.mlp.w0", &w0, &b0, 1, error, error_size) &&
        load_linear(audio, "pre_block.mlp.w1", &w1, &b1, 1, error, error_size) &&
        load_linear(audio, "pre_block.mlp.w2", &w2, &b2, 1, error, error_size);
    if (ok) {
        norm2 = h3_gpu_tensor_new(
            audio->gpu, (size_t)rows * LATENT_CHANNELS, H3_GPU_F32);
        normm = h3_gpu_tensor_new(
            audio->gpu, (size_t)rows * LATENT_CHANNELS, H3_GPU_F32);
        gate = h3_gpu_tensor_new(
            audio->gpu, (size_t)rows * LATENT_CHANNELS * 2, H3_GPU_F32);
        linear = h3_gpu_tensor_new(
            audio->gpu, (size_t)rows * LATENT_CHANNELS * 2, H3_GPU_F32);
        geglu = h3_gpu_tensor_new(
            audio->gpu, (size_t)rows * LATENT_CHANNELS * 2, H3_GPU_F32);
        branch = h3_gpu_tensor_new(
            audio->gpu, (size_t)rows * LATENT_CHANNELS, H3_GPU_F32);
        if (!norm2 || !normm || !gate || !linear || !geglu || !branch) {
            fail(error, error_size, "cannot allocate audio_vae mlp: %s",
                 h3_gpu_error(audio->gpu));
            ok = 0;
        }
    }
    if (ok) ok = gpu_op(audio, h3_gpu_begin(audio->gpu), error, error_size,
                        "audio_vae mlp begin") &&
        gpu_op(audio, h3_gpu_layer_norm(
            audio->gpu, norm2, base, n2w, n2b, rows, LATENT_CHANNELS, 1e-5f),
            error, error_size, "audio_vae mlp pre layer norm") &&
        gpu_op(audio, h3_gpu_layer_norm(
            audio->gpu, normm, norm2, nmw, nmb, rows, LATENT_CHANNELS, 1e-5f),
            error, error_size, "audio_vae mlp layer norm") &&
        gpu_op(audio, h3_gpu_linear(
            audio->gpu, gate, normm, w0, b0, rows, LATENT_CHANNELS,
            LATENT_CHANNELS * 2), error, error_size, "audio_vae mlp gate") &&
        gpu_op(audio, h3_gpu_linear(
            audio->gpu, linear, normm, w1, b1, rows, LATENT_CHANNELS,
            LATENT_CHANNELS * 2), error, error_size, "audio_vae mlp linear") &&
        gpu_op(audio, h3_gpu_geglu(
            audio->gpu, geglu, gate, linear, rows * LATENT_CHANNELS * 2),
            error, error_size, "audio_vae mlp geglu") &&
        gpu_op(audio, h3_gpu_linear(
            audio->gpu, branch, geglu, w2, b2, rows, LATENT_CHANNELS * 2,
            LATENT_CHANNELS), error, error_size, "audio_vae mlp output") &&
        gpu_op(audio, h3_gpu_add_scaled(
            audio->gpu, base, base, branch, 1.0f, 1.0f,
            rows * LATENT_CHANNELS), error, error_size,
            "audio_vae mlp residual") &&
        gpu_op(audio, h3_gpu_submit(audio->gpu), error, error_size,
               "audio_vae mlp submit");
    if (ok) encoder_trace(audio, "base+mlp", base,
                          (size_t)rows * LATENT_CHANNELS);
    h3_gpu_tensor_free(n2w); h3_gpu_tensor_free(n2b);
    h3_gpu_tensor_free(nmw); h3_gpu_tensor_free(nmb);
    h3_gpu_tensor_free(w0); h3_gpu_tensor_free(b0);
    h3_gpu_tensor_free(w1); h3_gpu_tensor_free(b1);
    h3_gpu_tensor_free(w2); h3_gpu_tensor_free(b2);
    h3_gpu_tensor_free(norm2); h3_gpu_tensor_free(normm);
    h3_gpu_tensor_free(gate); h3_gpu_tensor_free(linear);
    h3_gpu_tensor_free(geglu); h3_gpu_tensor_free(branch);
    return ok;
}

static int encoder_output(audio_context *audio, h3_gpu_tensor *base,
                          const float *mean, const float *deviation,
                          h3_audio_latent *output,
                          char *error, size_t error_size) {
    audio_conv conv = {0};
    size_t elements = (size_t)STEREO * audio->length * LATENT_CHANNELS;
    h3_gpu_tensor *latent = h3_gpu_tensor_new(audio->gpu, elements, H3_GPU_F32);
    int ok = latent && load_plain_conv(
        audio, &conv, "mean_proj", LATENT_CHANNELS, LATENT_CHANNELS, 1, 0, 1,
        1, error, error_size);
    if (!ok && error && error_size && !error[0])
        fail(error, error_size, "cannot allocate audio_vae latent output: %s",
             h3_gpu_error(audio->gpu));
    if (ok) ok = gpu_op(audio, h3_gpu_begin(audio->gpu), error, error_size,
                        "audio_vae output begin") &&
        /* K7 increment 24: the mean projection (32x32, k1) is a GEMM —
         * measured 1.13x over the graph conv (2026-12-18 A/B,
         * tests/conv1d_k1_bench.c); the k=1 weight [c_out][c_in] is
         * already the linear layout. The other k1 sites converted with
         * the k1pw research (dec_in_proj + the encoder residual
         * pointwise; see the k1pw notes there). */
        gpu_op(audio, h3_gpu_linear(
            audio->gpu, latent, base, conv.weight, conv.bias,
            STEREO * audio->length, LATENT_CHANNELS, LATENT_CHANNELS),
            error, error_size, "audio_vae output mean proj") &&
        gpu_op(audio, h3_gpu_submit(audio->gpu), error, error_size,
            "audio_vae output submit");
    float *rows = NULL;
    if (ok) {
        rows = malloc(elements * sizeof(*rows));
        output->values = malloc(elements * sizeof(*output->values));
        if (!rows || !output->values ||
            !h3_gpu_tensor_read(latent, rows, elements)) {
            fail(error, error_size, "cannot read audio_vae encoded latent");
            ok = 0;
        }
    }
    if (ok) {
        for (int channel = 0; channel < LATENT_CHANNELS; channel++)
            for (int stereo = 0; stereo < STEREO; stereo++)
                for (uint32_t time = 0; time < audio->length; time++) {
                    size_t source = ((size_t)stereo * audio->length + time) *
                                    LATENT_CHANNELS + (size_t)channel;
                    size_t destination = ((size_t)channel * STEREO +
                                          (size_t)stereo) * audio->length + time;
                    output->values[destination] =
                        (rows[source] - mean[channel]) / deviation[channel];
                }
        output->channels = LATENT_CHANNELS;
        output->stereo = STEREO;
        output->length = (int)audio->length;
    }
    free(rows);
    h3_gpu_tensor_free(latent);
    free_conv(&conv);
    return ok;
}

int h3_audio_vae_encode(const char *weight_directory,
                        const char *shader_source_path,
                        const float *pcm, int samples,
                        h3_audio_vae_progress progress, void *progress_opaque,
                        h3_audio_latent *output,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (output) memset(output, 0, sizeof(*output));
    if (!weight_directory || !*weight_directory || !shader_source_path ||
        !*shader_source_path || !pcm || !output || samples < 1 ||
        samples > SAMPLE_RATE * 15) {
        fail(error, error_size, "invalid audio_vae encode arguments");
        return 0;
    }
    audio_context audio = {0};
    float mean[LATENT_CHANNELS], deviation[LATENT_CHANNELS];
    if (!load_latent_normalization(weight_directory, mean, deviation,
                                   error, error_size)) return 0;
    audio.gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (!audio.gpu) return 0;
    h3_gpu_profile_set_label(audio.gpu, "audio vae encoder");
    audio.weights = h3_weight_store_open(weight_directory, error, error_size);
    int ok = audio.weights && encoder_initial(&audio, pcm, samples,
                                               error, error_size);
    uint32_t channels = ENCODER_DIM;
    for (int stage = 1; ok && stage <= ENCODER_STAGES; stage++) {
        for (int residual = 0; ok && residual < ENCODER_RESIDUALS; residual++)
            ok = encoder_residual(&audio, stage, residual, channels,
                                  error, error_size);
        if (ok) ok = encoder_downsample(&audio, stage, channels,
                                        error, error_size);
        channels *= 2;
        if (ok && progress) progress(stage, ENCODER_STAGES + 2,
                                     progress_opaque);
    }
    if (ok && (channels != LATENT_DIM ||
               audio.length != (uint32_t)((samples + HOP_LENGTH - 1) /
                                           HOP_LENGTH))) {
        fail(error, error_size, "audio_vae encoder produced invalid geometry");
        ok = 0;
    }
    if (ok) ok = encoder_final_conv(&audio, error, error_size);
    if (ok && progress) progress(ENCODER_STAGES + 1, ENCODER_STAGES + 2,
                                 progress_opaque);
    h3_gpu_tensor *base = NULL;
    if (ok) ok = encoder_projection_branch(&audio, &base,
                                            error, error_size) &&
                 encoder_attention_branch(&audio, base,
                                           error, error_size) &&
                 encoder_mlp(&audio, base, error, error_size) &&
                 encoder_output(&audio, base, mean, deviation, output,
                                error, error_size);
    h3_gpu_tensor_free(base);
    if (ok && !h3_gpu_get_stats(audio.gpu, &output->gpu_stats)) {
        fail(error, error_size, "cannot read audio_vae encoder gpu statistics");
        ok = 0;
    }
    if (ok && progress) progress(ENCODER_STAGES + 2, ENCODER_STAGES + 2,
                                 progress_opaque);
    free_vae(&audio);
    if (!ok) h3_audio_latent_free(output);
    return ok;
}

void h3_audio_latent_free(h3_audio_latent *latent) {
    if (!latent) return;
    free(latent->values);
    memset(latent, 0, sizeof(*latent));
}
