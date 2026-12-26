#include "h3_video_encoder.h"

#include "h3_dev.h"
#include "h3_weights.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    RGB_CHANNELS = 3,
    LATENT_CHANNELS = 24,
    MOMENT_CHANNELS = 48,
    LEVELS = 6,
    BLOCKS = 2,
    GROUPS = 32,
    SPATIAL_RATIO = 16,
    TILE_PIXELS = 256,
    TILE_OVERLAP_MIN = 64,
    /* Multi-tile optimization: a tile must stay long enough to advance by at
     * least one 16px cell after the worst-case 80px seam overlap. */
    TILE_LENGTH_MIN = 96,
    /* Tile area cap: up to 1.5x the 256x256 tile area at short frame counts,
     * shrinking linearly with frames so tile_area * frames never exceeds the
     * 256x256-at-56-frames activation envelope (the default render length). */
    TILE_AREA_SCALE_NUM = 3,
    TILE_AREA_SCALE_DEN = 2,
    TILE_FRAME_ANCHOR = 56
};

static const uint32_t level_channels[LEVELS] = {128, 256, 256, 512, 512, 1024};
static const uint32_t space_strides[LEVELS] = {2, 2, 2, 2, 1, 1};
static const uint32_t time_strides[LEVELS] = {1, 2, 2, 1, 1, 1};

typedef struct {
    h3_gpu_tensor *weight;
    h3_gpu_tensor *bias;
    uint32_t input_channels;
    uint32_t output_channels;
    uint32_t kernel;
    uint32_t stride_t;
    uint32_t stride_h;
    uint32_t stride_w;
    uint32_t depth_front;
    uint32_t height_before;
    uint32_t height_after;
    uint32_t width_before;
    uint32_t width_after;
} encoder_conv;

typedef struct {
    h3_gpu_tensor *weight;
    h3_gpu_tensor *bias;
} encoder_norm;

typedef struct {
    encoder_norm norm1;
    encoder_conv conv1;
    encoder_norm norm2;
    encoder_conv conv2;
    encoder_conv shortcut;
    int has_shortcut;
} encoder_block;

typedef struct {
    encoder_block blocks[BLOCKS];
    encoder_conv downsample;
    int has_downsample;
} encoder_level;

/* K2 inc 2: per-context scratch cache for the encoder's intermediate
 * tensors. Every block/tile used to allocate fresh shared-storage Metal
 * buffers and free them after submit; first GPU touch of a fresh buffer
 * faults/zeroes pages at ~20-25 GB/s (measured) instead of the pad/GN
 * kernels' 200-370 GB/s. Reusing the same buffers across ops and tiles
 * is bit-exact (kernels overwrite their full extent) and cut the
 * synthetic production-shape tile from 236.6 to 191.3 ms at T=1 and
 * 3015.6 to 2546.3 ms at T=22. Exact element-count match keeps the
 * tensor metadata identical to a fresh allocation. */
enum { ENCODER_SCRATCH_MAX = 128 };

typedef struct {
    size_t elements;
    h3_gpu_tensor *tensor;
} encoder_scratch;

typedef struct {
    h3_gpu *gpu;
    h3_weight_store *store;
    /* Package B1/B3/B4: activation/weight dtype for the whole route. The
     * bf16 route (uniform bf16, gate-verified) is the shipped default on
     * every family with the bf16 route; H3_GPU_F32 is the fallback
     * (dev-encoder-bf16 false). Family 7-8 dispatch the f32-widened
     * _bf16_emu kernels; family 9+ dispatch the native _bf16 twins
     * (apple9+ never runs emu ops per docs/bf16-native.md rule 1).
     * Fixed per context — the scratch cache matches element counts
     * only, so every tensor here shares it. */
    h3_gpu_dtype dtype;
    encoder_conv conv_in;
    encoder_level levels[LEVELS];
    encoder_norm norm_out;
    encoder_conv conv_out;
    encoder_conv quant;
    float latent_mean[LATENT_CHANNELS];
    float latent_std[LATENT_CHANNELS];
    encoder_scratch scratch[ENCODER_SCRATCH_MAX];
    int scratch_count;
} encoder_context;

typedef h3_video_tile_axis tile_axis;

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int gpu_op(encoder_context *encoder, int ok, char *error,
                  size_t error_size, const char *operation) {
    if (ok) return 1;
    fail(error, error_size, "%s: %s", operation, h3_gpu_error(encoder->gpu));
    return 0;
}

static void free_tensor(h3_gpu_tensor **tensor) {
    h3_gpu_tensor_free(*tensor);
    *tensor = NULL;
}

static void free_conv(encoder_conv *conv) {
    free_tensor(&conv->weight);
    free_tensor(&conv->bias);
}

static void free_norm(encoder_norm *norm) {
    free_tensor(&norm->weight);
    free_tensor(&norm->bias);
}

static h3_gpu_tensor *scratch_alloc(encoder_context *encoder,
                                    size_t elements) {
    for (int index = 0; index < encoder->scratch_count; index++) {
        if (encoder->scratch[index].elements == elements) {
            h3_gpu_tensor *tensor = encoder->scratch[index].tensor;
            encoder->scratch[index] =
                encoder->scratch[--encoder->scratch_count];
            return tensor;
        }
    }
    return h3_gpu_tensor_new(encoder->gpu, elements, encoder->dtype);
}

static void scratch_release(encoder_context *encoder,
                            h3_gpu_tensor *tensor) {
    if (!tensor) return;
    if (encoder->scratch_count < ENCODER_SCRATCH_MAX) {
        encoder_scratch *slot = &encoder->scratch[encoder->scratch_count++];
        slot->elements = h3_gpu_tensor_elements(tensor);
        slot->tensor = tensor;
        return;
    }
    h3_gpu_tensor_free(tensor);
}

static void release_tensor(encoder_context *encoder,
                           h3_gpu_tensor **tensor) {
    scratch_release(encoder, *tensor);
    *tensor = NULL;
}

static void cleanup(encoder_context *encoder) {
    if (!encoder) return;
    for (int index = 0; index < encoder->scratch_count; index++)
        h3_gpu_tensor_free(encoder->scratch[index].tensor);
    encoder->scratch_count = 0;
    free_conv(&encoder->conv_in);
    for (int level = 0; level < LEVELS; level++) {
        for (int block = 0; block < BLOCKS; block++) {
            encoder_block *item = &encoder->levels[level].blocks[block];
            free_norm(&item->norm1);
            free_conv(&item->conv1);
            free_norm(&item->norm2);
            free_conv(&item->conv2);
            free_conv(&item->shortcut);
        }
        free_conv(&encoder->levels[level].downsample);
    }
    free_norm(&encoder->norm_out);
    free_conv(&encoder->conv_out);
    free_conv(&encoder->quant);
    h3_weight_store_free(encoder->store);
    h3_gpu_free(encoder->gpu);
    memset(encoder, 0, sizeof(*encoder));
}

static h3_gpu_tensor *load(encoder_context *encoder, const char *name,
                               char *error, size_t error_size) {
    return h3_weight_load(encoder->store, encoder->gpu, name, error, error_size);
}

// Package B1 (bf16 reference-VAE encoder): RN-even f32 -> bf16 rounding
// on the host, bit-identical to the MSL h3_f32_to_bf16 (convert.metal)
// the kernels narrow with. bf16 -> f32 widening is the exact <<16.
static unsigned short h3_round_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (unsigned short)(bits >> 16);
}

// Upload a host f32 array as the context dtype. The bf16 route rounds
// RN-even on the host (the conv-weight permute and the pixel normalize
// both produce f32 here); the f32 route is the plain upload.
static h3_gpu_tensor *upload_packed(encoder_context *encoder,
                                    const float *data, size_t count) {
    if (encoder->dtype == H3_GPU_BF16) {
        unsigned short *bf = malloc(count * sizeof(*bf));
        if (!bf) return NULL;
        for (size_t i = 0; i < count; i++) bf[i] = h3_round_bf16(data[i]);
        h3_gpu_tensor *t =
            h3_gpu_tensor_load(encoder->gpu, bf, count, H3_GPU_BF16);
        free(bf);
        return t;
    }
    return h3_gpu_tensor_load(encoder->gpu, data, count, H3_GPU_F32);
}

// Load a non-permuted parameter (norm weight/bias, conv bias) as the
// context dtype. The bf16 route rounds RN-even on the host — the same
// h3_round_bf16 the conv weights use, bit-identical to the MSL
// h3_f32_to_bf16 the kernels narrow with — and uploads bf16 directly:
// no f32 GPU tensor, no per-param cast dispatch/submit (Package B2
// refinement: the ~84 load-time h3_weight_load_as casts were one submit
// + one cast dispatch each; the host path is zero submits). The f32
// route is the plain load. A non-f32 source (none in the all-f32
// checkpoint; defensive) falls back to the GPU cast.
static h3_gpu_tensor *load_param(encoder_context *encoder, const char *name,
                                 char *error, size_t error_size) {
    if (encoder->dtype == H3_GPU_BF16) {
        const h3_st_header *header = NULL;
        const h3_st_tensor *tensor =
            h3_weight_find(encoder->store, name, &header);
        if (!tensor) {
            fail(error, error_size, "required weight is absent: %s", name);
            return NULL;
        }
        if (tensor->dtype == H3_DTYPE_F32) {
            const size_t elements = (size_t)h3_st_tensor_elements(tensor);
            float *data = malloc(elements * sizeof(*data));
            unsigned short *bf = NULL;
            h3_gpu_tensor *t = NULL;
            if (!data) {
                fail(error, error_size, "out of memory loading %s", name);
                return NULL;
            }
            if (!h3_st_read_data(header, tensor, data,
                                 elements * sizeof(*data), error,
                                 error_size)) {
                free(data);
                return NULL;
            }
            bf = malloc(elements * sizeof(*bf));
            if (bf) {
                for (size_t i = 0; i < elements; i++)
                    bf[i] = h3_round_bf16(data[i]);
                t = h3_gpu_tensor_load(encoder->gpu, bf, elements,
                                       H3_GPU_BF16);
            }
            free(data);
            free(bf);
            if (!t) {
                fail(error, error_size, "cannot load %s as bf16", name);
                return NULL;
            }
            return t;
        }
        // Defensive: a non-f32 source keeps the GPU-cast path.
        return h3_weight_load_as(encoder->store, encoder->gpu, name,
                                 H3_GPU_BF16, error, error_size);
    }
    return h3_weight_load(encoder->store, encoder->gpu, name, error,
                          error_size);
}

// K7 inc 18: pack conv weights for the native routes at load time (the
// OIDHW checkpoint weight is read back, permuted on the host, and
// re-uploaded once). Routing mirrors conv_op exactly:
//   k1 (the channel shortcuts + quant, no pad) — GEMM route: the OIDHW
//     k1 weight [c_out][c_in][1][1][1] is already h3_gpu_linear's
//     [output][input] layout, left as-is;
//   c_in <= 4 (conv_in) — thin kernel: [c_out][blk][8 taps][4 ci slots],
//     slot = tap_local*4 + ci, tail taps/ci zero;
//   c_in % 32 == 0 — dense kernel: [c_out][tap][c_in], tap = kt*kh*kw
//     row-major (ci fastest, the GEMM B-operand order).
static int pack_conv_weight(encoder_context *encoder, encoder_conv *conv,
                            char *error, size_t error_size) {
    const uint32_t ci = conv->input_channels, co = conv->output_channels;
    const uint32_t k = conv->kernel;
    const uint32_t kvol = k * k * k;
    const size_t wt_n = (size_t)co * ci * kvol;
    float *w = malloc(wt_n * sizeof(*w));
    if (!w) {
        fail(error, error_size, "out of memory packing visual encoder conv");
        return 0;
    }
    if (!h3_gpu_tensor_read(conv->weight, w, wt_n)) {
        fail(error, error_size, "cannot read visual encoder conv weight");
        free(w);
        return 0;
    }
    h3_gpu_tensor *packed = conv->weight;   // k1: layout already correct
    if (k > 1 && ci <= 4) {
        const uint32_t nblk = (kvol + 7) / 8;
        float *out = malloc((size_t)co * nblk * 32 * sizeof(*out));
        if (out)
            for (uint32_t a = 0; a < co; a++)
                for (uint32_t blk = 0; blk < nblk; blk++)
                    for (uint32_t slot = 0; slot < 32; slot++) {
                        const uint32_t tap = blk * 8 + slot / 4;
                        const uint32_t c = slot % 4;
                        out[((size_t)a * nblk + blk) * 32 + slot] =
                            (tap < kvol && c < ci)
                                ? w[((size_t)a * ci + c) * kvol + tap]
                                : 0.0f;
                    }
        if (out) {
            packed = upload_packed(encoder, out, (size_t)co * nblk * 32);
            free(out);
        }
    } else if (k > 1 && (ci % 32) == 0) {
        float *out = malloc(wt_n * sizeof(*out));
        if (out)
            for (uint32_t a = 0; a < co; a++)
                for (uint32_t c = 0; c < ci; c++)
                    for (uint32_t tap = 0; tap < kvol; tap++)
                        out[((size_t)a * kvol + tap) * ci + c] =
                            w[((size_t)a * ci + c) * kvol + tap];
        if (out) {
            packed = upload_packed(encoder, out, wt_n);
            free(out);
        }
    } else if (k > 1) {
        fail(error, error_size,
             "visual encoder conv input channels (%u) fit no native route",
             ci);
        free(w);
        return 0;
    } else if (encoder->dtype == H3_GPU_BF16) {
        // k1 (k == 1): the OIDHW layout is already h3_gpu_linear's
        // [c_out][c_in], so the f32 route leaves the loaded tensor as-is;
        // the bf16 route rounds it RN-even and re-uploads (w is still
        // live here — freed just below).
        packed = upload_packed(encoder, w, wt_n);
    }
    free(w);
    if (!packed) {
        fail(error, error_size, "cannot pack visual encoder conv weight");
        return 0;
    }
    if (packed != conv->weight) h3_gpu_tensor_free(conv->weight);
    conv->weight = packed;
    return 1;
}

static int load_conv(encoder_context *encoder, encoder_conv *conv,
                     const char *prefix, uint32_t input_channels,
                     uint32_t output_channels, uint32_t kernel,
                     uint32_t stride_t, uint32_t stride_h,
                     uint32_t stride_w, uint32_t depth_front,
                     uint32_t height_before, uint32_t height_after,
                     uint32_t width_before, uint32_t width_after,
                     char *error, size_t error_size) {
    char name[192];
    conv->input_channels = input_channels;
    conv->output_channels = output_channels;
    conv->kernel = kernel;
    conv->stride_t = stride_t;
    conv->stride_h = stride_h;
    conv->stride_w = stride_w;
    conv->depth_front = depth_front;
    conv->height_before = height_before;
    conv->height_after = height_after;
    conv->width_before = width_before;
    conv->width_after = width_after;
    snprintf(name, sizeof(name), "%s.weight", prefix);
    conv->weight = load(encoder, name, error, error_size);
    if (!conv->weight) return 0;
    snprintf(name, sizeof(name), "%s.bias", prefix);
    // The bias is not permuted, so the bf16 route loads it directly as
    // bf16 (the weight stays f32 for pack_conv_weight's host permute).
    conv->bias = load_param(encoder, name, error, error_size);
    if (!conv->bias) return 0;
    return pack_conv_weight(encoder, conv, error, error_size);
}

static int load_norm(encoder_context *encoder, encoder_norm *norm,
                     const char *prefix,
                     char *error, size_t error_size) {
    char name[192];
    snprintf(name, sizeof(name), "%s.weight", prefix);
    norm->weight = load_param(encoder, name, error, error_size);
    if (!norm->weight) return 0;
    snprintf(name, sizeof(name), "%s.bias", prefix);
    norm->bias = load_param(encoder, name, error, error_size);
    return norm->bias != NULL;
}

static int parse_float_array(const char *json, const char *key, float *values,
                             size_t count, char *error, size_t error_size) {
    char pattern[64];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *cursor = strstr(json, pattern);
    if (!cursor || !(cursor = strchr(cursor + strlen(pattern), ':')) ||
        !(cursor = strchr(cursor, '['))) {
        fail(error, error_size, "video VAE config is missing %s", key);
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
            fail(error, error_size, "video VAE config has malformed %s", key);
            return 0;
        }
        values[index] = value;
        cursor = end;
        while (*cursor == ' ' || *cursor == '\n' || *cursor == '\r' ||
               *cursor == '\t') cursor++;
        if (index + 1 < count) {
            if (*cursor++ != ',') {
                fail(error, error_size, "video VAE config has short %s", key);
                return 0;
            }
        } else if (*cursor != ']') {
            fail(error, error_size, "video VAE config has long %s", key);
            return 0;
        }
    }
    return 1;
}

static int load_normalization(encoder_context *encoder,
                              const char *weight_directory,
                              char *error, size_t error_size) {
    size_t path_size = strlen(weight_directory) + strlen("/../config.json") + 1;
    char *path = malloc(path_size);
    if (!path) {
        fail(error, error_size, "out of memory resolving video VAE config");
        return 0;
    }
    snprintf(path, path_size, "%s/../config.json", weight_directory);
    FILE *file = fopen(path, "rb");
    if (!file || fseek(file, 0, SEEK_END)) {
        fail(error, error_size, "cannot open video VAE config %s: %s", path,
             strerror(errno));
        if (file) fclose(file);
        free(path);
        return 0;
    }
    long end = ftell(file);
    if (end < 1 || end > 1024 * 1024 || fseek(file, 0, SEEK_SET)) {
        fail(error, error_size, "invalid video VAE config %s", path);
        fclose(file);
        free(path);
        return 0;
    }
    char *json = malloc((size_t)end + 1);
    if (!json || fread(json, 1, (size_t)end, file) != (size_t)end) {
        fail(error, error_size, "cannot read video VAE config %s", path);
        free(json);
        fclose(file);
        free(path);
        return 0;
    }
    json[end] = '\0';
    fclose(file);
    free(path);
    int ok = parse_float_array(json, "latents_mean", encoder->latent_mean,
                               LATENT_CHANNELS, error, error_size) &&
             parse_float_array(json, "latents_std", encoder->latent_std,
                               LATENT_CHANNELS, error, error_size);
    free(json);
    if (ok) for (int channel = 0; channel < LATENT_CHANNELS; channel++)
        if (encoder->latent_std[channel] <= 0.0f) {
            fail(error, error_size, "video VAE latent deviation is invalid");
            return 0;
        }
    return ok;
}

static int load_weights(encoder_context *encoder, char *error,
                        size_t error_size) {
    if (!load_conv(encoder, &encoder->conv_in, "encoder.conv_in", 3, 128, 3,
                   1, 1, 1, 2, 1, 1, 1, 1, error, error_size)) return 0;
    uint32_t previous = 128;
    for (int level = 0; level < LEVELS; level++) {
        uint32_t channels = level_channels[level];
        for (int block = 0; block < BLOCKS; block++) {
            encoder_block *item = &encoder->levels[level].blocks[block];
            uint32_t input_channels = block ? channels : previous;
            char prefix[192];
            snprintf(prefix, sizeof(prefix), "encoder.down.%d.block.%d", level,
                     block);
            char name[224];
            snprintf(name, sizeof(name), "%s.norm1", prefix);
            if (!load_norm(encoder, &item->norm1, name, error, error_size)) return 0;
            snprintf(name, sizeof(name), "%s.conv1", prefix);
            if (!load_conv(encoder, &item->conv1, name, input_channels,
                           channels, 3, 1, 1, 1, 2, 1, 1, 1, 1,
                           error, error_size)) return 0;
            snprintf(name, sizeof(name), "%s.norm2", prefix);
            if (!load_norm(encoder, &item->norm2, name, error, error_size)) return 0;
            snprintf(name, sizeof(name), "%s.conv2", prefix);
            if (!load_conv(encoder, &item->conv2, name, channels, channels, 3,
                           1, 1, 1, 2, 1, 1, 1, 1,
                           error, error_size)) return 0;
            if (input_channels != channels) {
                snprintf(name, sizeof(name), "%s.nin_shortcut", prefix);
                if (!load_conv(encoder, &item->shortcut, name, input_channels,
                               channels, 1, 1, 1, 1, 0, 0, 0, 0, 0,
                               error, error_size)) return 0;
                item->has_shortcut = 1;
            }
        }
        if (space_strides[level] * time_strides[level] > 1) {
            char name[192];
            snprintf(name, sizeof(name), "encoder.down.%d.downsample.conv", level);
            uint32_t spatial_tail = space_strides[level] == 2 ? 1 : 0;
            if (!load_conv(encoder, &encoder->levels[level].downsample, name,
                           channels, channels, 3, time_strides[level],
                           space_strides[level], space_strides[level], 2, 0,
                           spatial_tail, 0, spatial_tail, error,
                           error_size)) return 0;
            encoder->levels[level].has_downsample = 1;
        }
        previous = channels;
    }
    if (!load_norm(encoder, &encoder->norm_out, "encoder.norm_out", error, error_size) ||
        !load_conv(encoder, &encoder->conv_out, "encoder.conv_out", 1024,
                   MOMENT_CHANNELS, 3, 1, 1, 1, 2, 1, 1, 1, 1,
                   error, error_size) ||
        !load_conv(encoder, &encoder->quant, "quant_conv", MOMENT_CHANNELS,
                   MOMENT_CHANNELS, 1, 1, 1, 1, 0, 0, 0, 0, 0,
                   error, error_size)) return 0;
    return 1;
}

static size_t tensor_elements(uint32_t depth, uint32_t height, uint32_t width,
                              uint32_t channels) {
    return (size_t)depth * height * width * channels;
}

static int conv_op(encoder_context *encoder, h3_gpu_tensor *output,
                   const h3_gpu_tensor *input, const encoder_conv *conv,
                   uint32_t depth, uint32_t height, uint32_t width,
                   h3_gpu_tensor *padded, char *error, size_t error_size) {
    const h3_gpu_tensor *source = input;
    uint32_t source_depth = depth, source_height = height, source_width = width;
    if (padded) {
        if (!gpu_op(encoder, h3_gpu_vae_encoder_pad(
                encoder->gpu, padded, input, 1, depth, height, width,
                conv->input_channels, conv->depth_front, conv->height_before,
                conv->height_after, conv->width_before, conv->width_after),
                error, error_size, "visual encoder causal padding")) return 0;
        source = padded;
        source_depth += conv->depth_front;
        source_height += conv->height_before + conv->height_after;
        source_width += conv->width_before + conv->width_after;
    }
    // K7 inc 18: native routes, selected exactly like pack_conv_weight's
    // load-time layout choice. k1 no-pad convs (the channel shortcuts +
    // quant) are GEMMs — measured 3.58x graph on the biggest shortcut vs
    // 2.45x for the dense conv kernel's kvol=1 path; c_in <= 4 (conv_in)
    // is the thin kernel; c_in % 32 == 0 the dense kernel. The
    // MPSGraph conv3d entries were retired outright in inc 32.
    int ok;
    if (conv->kernel == 1 && !conv->depth_front && !conv->height_before &&
        !conv->height_after && !conv->width_before && !conv->width_after) {
        const uint32_t rows = source_depth * source_height * source_width;
        ok = h3_gpu_linear(encoder->gpu, output, source, conv->weight,
                           conv->bias, rows, conv->input_channels,
                           conv->output_channels);
    } else if (conv->input_channels <= 4) {
        // Package B1: the bf16 route swaps in the _bf16_emu twin (same
        // signature; the compiler checks the assignment).
        int (*conv3d)(h3_gpu *, h3_gpu_tensor *, const h3_gpu_tensor *,
                      const h3_gpu_tensor *, const h3_gpu_tensor *, uint32_t,
                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                      uint32_t, uint32_t, uint32_t, uint32_t) =
            encoder->dtype == H3_GPU_BF16 ? h3_gpu_conv3d_thin_bf16
                                          : h3_gpu_conv3d_thin_f32;
        ok = conv3d(encoder->gpu, output, source, conv->weight, conv->bias, 1,
                    source_depth, source_height, source_width,
                    conv->input_channels, conv->output_channels,
                    conv->kernel, conv->kernel, conv->kernel, conv->stride_t,
                    conv->stride_h, conv->stride_w, 1, 1, 1);
    } else {
        int (*conv3d)(h3_gpu *, h3_gpu_tensor *, const h3_gpu_tensor *,
                      const h3_gpu_tensor *, const h3_gpu_tensor *, uint32_t,
                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                      uint32_t, uint32_t, uint32_t, uint32_t) =
            encoder->dtype == H3_GPU_BF16 ? h3_gpu_conv3d_dense_bf16
                                          : h3_gpu_conv3d_dense_f32;
        ok = conv3d(encoder->gpu, output, source, conv->weight, conv->bias, 1,
                    source_depth, source_height, source_width,
                    conv->input_channels, conv->output_channels,
                    conv->kernel, conv->kernel, conv->kernel, conv->stride_t,
                    conv->stride_h, conv->stride_w, 1, 1, 1);
    }
    return gpu_op(encoder, ok, error, error_size, "visual encoder Conv3d");
}

static h3_gpu_tensor *run_conv(encoder_context *encoder,
                               h3_gpu_tensor *input,
                               const encoder_conv *conv,
                               uint32_t depth, uint32_t height, uint32_t width,
                               uint32_t *output_depth, uint32_t *output_height,
                               uint32_t *output_width, char *error,
                               size_t error_size) {
    uint32_t padded_d = depth + conv->depth_front;
    uint32_t padded_h = height + conv->height_before + conv->height_after;
    uint32_t padded_w = width + conv->width_before + conv->width_after;
    *output_depth = (padded_d - conv->kernel) / conv->stride_t + 1;
    *output_height = (padded_h - conv->kernel) / conv->stride_h + 1;
    *output_width = (padded_w - conv->kernel) / conv->stride_w + 1;
    h3_gpu_tensor *padded = NULL;
    if (conv->depth_front || conv->height_before || conv->height_after ||
        conv->width_before || conv->width_after)
        padded = scratch_alloc(
            encoder, tensor_elements(padded_d, padded_h, padded_w,
                                     conv->input_channels));
    h3_gpu_tensor *output = scratch_alloc(
        encoder, tensor_elements(*output_depth, *output_height,
                                 *output_width, conv->output_channels));
    int ok = output && (!((conv->depth_front || conv->height_before ||
                           conv->height_after || conv->width_before ||
                           conv->width_after)) || padded);
    if (!ok) {
        fail(error, error_size, "cannot allocate visual encoder convolution");
    } else {
        ok = gpu_op(encoder, h3_gpu_begin(encoder->gpu), error, error_size,
                    "begin visual encoder convolution") &&
             conv_op(encoder, output, input, conv, depth, height, width, padded,
                     error, error_size) &&
             gpu_op(encoder, h3_gpu_submit(encoder->gpu), error, error_size,
                    "submit visual encoder convolution");
    }
    scratch_release(encoder, padded);
    if (!ok) {
        scratch_release(encoder, output);
        return NULL;
    }
    return output;
}

static h3_gpu_tensor *run_block(encoder_context *encoder,
                                h3_gpu_tensor *input,
                                const encoder_block *block, uint32_t depth,
                                uint32_t height, uint32_t width,
                                uint32_t input_channels,
                                uint32_t output_channels, char *error,
                                size_t error_size) {
    size_t input_count = tensor_elements(depth, height, width, input_channels);
    size_t output_count = tensor_elements(depth, height, width, output_channels);
    size_t pad1_count = tensor_elements(depth + 2, height + 2, width + 2,
                                        input_channels);
    size_t pad2_count = tensor_elements(depth + 2, height + 2, width + 2,
                                        output_channels);
    h3_gpu_tensor *norm1 = scratch_alloc(encoder, input_count);
    h3_gpu_tensor *pad1 = scratch_alloc(encoder, pad1_count);
    h3_gpu_tensor *hidden = scratch_alloc(encoder, output_count);
    h3_gpu_tensor *norm2 = scratch_alloc(encoder, output_count);
    h3_gpu_tensor *pad2 = scratch_alloc(encoder, pad2_count);
    h3_gpu_tensor *output = scratch_alloc(encoder, output_count);
    /* Requesting output_count three times yields three distinct
     * tensors: the cache pops entries, it never hands one out twice. */
    h3_gpu_tensor *shortcut = block->has_shortcut ?
        scratch_alloc(encoder, output_count) : NULL;
    int ok = norm1 && pad1 && hidden && norm2 && pad2 && output &&
             (!block->has_shortcut || shortcut);
    if (!ok) {
        fail(error, error_size, "cannot allocate visual encoder residual block");
        goto done;
    }
    ok = gpu_op(encoder, h3_gpu_begin(encoder->gpu), error, error_size,
                "begin visual encoder residual block") &&
         gpu_op(encoder, h3_gpu_vae_encoder_group_norm_silu(
             encoder->gpu, norm1, input, block->norm1.weight, block->norm1.bias,
             1, depth, height, width, input_channels, GROUPS, 1e-6f),
             error, error_size, "visual encoder group norm 1") &&
         conv_op(encoder, hidden, norm1, &block->conv1, depth, height, width,
                 pad1, error, error_size) &&
         gpu_op(encoder, h3_gpu_vae_encoder_group_norm_silu(
             encoder->gpu, norm2, hidden, block->norm2.weight, block->norm2.bias,
             1, depth, height, width, output_channels, GROUPS, 1e-6f),
             error, error_size, "visual encoder group norm 2") &&
         conv_op(encoder, output, norm2, &block->conv2, depth, height, width,
                 pad2, error, error_size);
    const h3_gpu_tensor *residual = input;
    if (ok && block->has_shortcut) {
        ok = conv_op(encoder, shortcut, input, &block->shortcut, depth, height,
                     width, NULL, error, error_size);
        residual = shortcut;
    }
    if (ok) ok = gpu_op(encoder, h3_gpu_add_scaled(
        encoder->gpu, output, residual, output, 1.0f, 1.0f,
        (uint32_t)output_count), error, error_size,
        "visual encoder residual add");
    if (ok) ok = gpu_op(encoder, h3_gpu_submit(encoder->gpu), error, error_size,
                        "submit visual encoder residual block");

done:
    scratch_release(encoder, norm1);
    scratch_release(encoder, pad1);
    scratch_release(encoder, hidden);
    scratch_release(encoder, norm2);
    scratch_release(encoder, pad2);
    scratch_release(encoder, shortcut);
    if (!ok) {
        scratch_release(encoder, output);
        return NULL;
    }
    return output;
}

static float *encode_tile(encoder_context *encoder, const float *pixels,
                          int frames, int height, int width,
                          int *latent_time, char *error, size_t error_size) {
    size_t pixel_count = (size_t)frames * height * width * RGB_CHANNELS;
    float *normalized = malloc(pixel_count * sizeof(*normalized));
    if (!normalized) {
        fail(error, error_size, "out of memory normalizing visual anchor");
        return NULL;
    }
    static const float mean[] = {0.485f, 0.456f, 0.406f};
    static const float deviation[] = {0.229f, 0.224f, 0.225f};
    size_t destination = 0;
    for (int time = 0; time < frames; time++)
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                for (int channel = 0; channel < RGB_CHANNELS; channel++) {
                    size_t source = (((size_t)channel * frames + time) * height +
                                     y) * width + x;
                    normalized[destination++] =
                        (pixels[source] - mean[channel]) / deviation[channel];
                }
    h3_gpu_tensor *hidden = scratch_alloc(encoder, pixel_count);
    int wrote = 0;
    if (hidden) {
        if (encoder->dtype == H3_GPU_BF16) {
            // The bf16 route writes bf16 pixels: normalize on the host
            // (f32), round RN-even, upload ushorts (tensor_write is a raw
            // dtype-sized copy).
            unsigned short *px = malloc(pixel_count * sizeof(*px));
            if (px) {
                for (size_t i = 0; i < pixel_count; i++)
                    px[i] = h3_round_bf16(normalized[i]);
                wrote = h3_gpu_tensor_write(hidden, px, pixel_count);
                free(px);
            }
        } else {
            wrote = h3_gpu_tensor_write(hidden, normalized, pixel_count);
        }
    }
    if (!wrote) hidden = NULL;
    free(normalized);
    if (!hidden) {
        fail(error, error_size, "cannot allocate visual encoder pixels");
        return NULL;
    }
    uint32_t depth = (uint32_t)frames, h = (uint32_t)height, w = (uint32_t)width;
    uint32_t next_d, next_h, next_w;
    h3_gpu_tensor *next = run_conv(encoder, hidden, &encoder->conv_in,
                                   depth, h, w, &next_d, &next_h, &next_w,
                                   error, error_size);
    release_tensor(encoder, &hidden);
    hidden = next;
    if (!hidden) return NULL;
    depth = next_d; h = next_h; w = next_w;
    uint32_t previous = 128;
    for (int level = 0; level < LEVELS && hidden; level++) {
        uint32_t channels = level_channels[level];
        for (int block = 0; block < BLOCKS && hidden; block++) {
            uint32_t input_channels = block ? channels : previous;
            next = run_block(encoder, hidden,
                             &encoder->levels[level].blocks[block], depth, h, w,
                             input_channels, channels, error, error_size);
            release_tensor(encoder, &hidden);
            hidden = next;
        }
        if (hidden && encoder->levels[level].has_downsample) {
            next = run_conv(encoder, hidden,
                            &encoder->levels[level].downsample, depth, h, w,
                            &next_d, &next_h, &next_w, error, error_size);
            release_tensor(encoder, &hidden);
            hidden = next;
            depth = next_d; h = next_h; w = next_w;
        }
        previous = channels;
    }
    if (!hidden) return NULL;

    size_t hidden_count = tensor_elements(depth, h, w, 1024);
    size_t padded_count = tensor_elements(depth + 2, h + 2, w + 2, 1024);
    size_t moment_count = tensor_elements(depth, h, w, MOMENT_CHANNELS);
    h3_gpu_tensor *norm = scratch_alloc(encoder, hidden_count);
    h3_gpu_tensor *padded = scratch_alloc(encoder, padded_count);
    h3_gpu_tensor *moments = scratch_alloc(encoder, moment_count);
    h3_gpu_tensor *quant = scratch_alloc(encoder, moment_count);
    int ok = norm && padded && moments && quant;
    if (!ok) {
        fail(error, error_size, "cannot allocate visual encoder output");
    } else {
        ok = gpu_op(encoder, h3_gpu_begin(encoder->gpu), error, error_size,
                    "begin visual encoder output") &&
             gpu_op(encoder, h3_gpu_vae_encoder_group_norm_silu(
                 encoder->gpu, norm, hidden, encoder->norm_out.weight,
                 encoder->norm_out.bias, 1, depth, h, w, 1024, GROUPS, 1e-6f),
                 error, error_size, "visual encoder output norm") &&
             conv_op(encoder, moments, norm, &encoder->conv_out, depth, h, w,
                     padded, error, error_size) &&
             conv_op(encoder, quant, moments, &encoder->quant, depth, h, w,
                     NULL, error, error_size) &&
             gpu_op(encoder, h3_gpu_submit(encoder->gpu), error, error_size,
                    "submit visual encoder output");
    }
    float *raw = ok ? malloc(moment_count * sizeof(*raw)) : NULL;
    size_t latent_count = (size_t)LATENT_CHANNELS * depth * h * w;
    float *latent = ok ? malloc(latent_count * sizeof(*latent)) : NULL;
    if (ok && (!raw || !latent)) {
        fail(error, error_size, "cannot read visual encoder latent");
        ok = 0;
    }
    if (ok) {
        if (encoder->dtype == H3_GPU_BF16) {
            // The bf16 route's moments are bf16: read ushorts, widen to
            // f32 exactly (<<16), then normalize as usual.
            unsigned short *raw_bf = malloc(moment_count * sizeof(*raw_bf));
            if (!raw_bf || !h3_gpu_tensor_read(quant, raw_bf, moment_count)) {
                fail(error, error_size, "cannot read visual encoder latent");
                free(raw_bf);
                ok = 0;
            } else {
                for (size_t i = 0; i < moment_count; i++) {
                    uint32_t bits = (uint32_t)raw_bf[i] << 16;
                    memcpy(&raw[i], &bits, sizeof(bits));
                }
                free(raw_bf);
            }
        } else if (!h3_gpu_tensor_read(quant, raw, moment_count)) {
            fail(error, error_size, "cannot read visual encoder latent");
            ok = 0;
        }
    }
    if (ok) for (uint32_t channel = 0; channel < LATENT_CHANNELS; channel++)
        for (uint32_t time = 0; time < depth; time++)
            for (uint32_t y = 0; y < h; y++)
                for (uint32_t x = 0; x < w; x++) {
                    size_t source = (((size_t)time * h + y) * w + x) *
                                    MOMENT_CHANNELS + channel;
                    size_t target = (((size_t)channel * depth + time) * h + y) *
                                    w + x;
                    latent[target] = (raw[source] - encoder->latent_mean[channel]) /
                                     encoder->latent_std[channel];
                }
    free(raw);
    release_tensor(encoder, &hidden);
    scratch_release(encoder, norm);
    scratch_release(encoder, padded);
    scratch_release(encoder, moments);
    scratch_release(encoder, quant);
    if (!ok) {
        free(latent);
        return NULL;
    }
    *latent_time = (int)depth;
    return latent;
}

void h3_video_tile_axis_free(h3_video_tile_axis *axis) {
    if (!axis) return;
    free(axis->starts);
    free(axis->overlaps);
    memset(axis, 0, sizeof(*axis));
}

static int tile_area_cap(int frames) {
    const int64_t base = (int64_t)TILE_PIXELS * TILE_PIXELS;
    int64_t cap = base * TILE_AREA_SCALE_NUM / TILE_AREA_SCALE_DEN;
    if (frames > 0) {
        int64_t envelope = base * TILE_FRAME_ANCHOR / frames;
        if (envelope < cap) cap = envelope;
    }
    if (cap < base) cap = base;
    return (int)cap;
}

/* Uniform tile length for one axis at a given tile count: the shortest
 * multiple of 16 whose stride coverage with TILE_OVERLAP_MIN seams spans the
 * extent. Returns 0 when the length would fall below TILE_LENGTH_MIN or
 * exceed the extent. */
static int tile_axis_option(int extent, int count, int *length) {
    if (count < 1) return 0;
    if (count == 1) {
        *length = extent;
        return 1;
    }
    int64_t need = (int64_t)extent +
                   (int64_t)TILE_OVERLAP_MIN * (count - 1);
    int64_t unit = (int64_t)count * SPATIAL_RATIO;
    int64_t rounded = ((need + unit - 1) / unit) * SPATIAL_RATIO;
    if (rounded < TILE_LENGTH_MIN || rounded > extent) return 0;
    *length = (int)rounded;
    return 1;
}

static int tile_axis_build(int extent, int count, int length, tile_axis *axis,
                           char *error, size_t error_size) {
    memset(axis, 0, sizeof(*axis));
    if (count < 1 || length < SPATIAL_RATIO ||
        length % SPATIAL_RATIO || length > extent ||
        extent < SPATIAL_RATIO || extent % SPATIAL_RATIO) {
        fail(error, error_size, "invalid visual encoder tile layout");
        return 0;
    }
    axis->count = count;
    axis->length = length;
    axis->starts = calloc((size_t)count, sizeof(*axis->starts));
    if (!axis->starts) {
        fail(error, error_size, "out of memory constructing encoder tiles");
        return 0;
    }
    if (count == 1) {
        if (length != extent) {
            h3_video_tile_axis_free(axis);
            fail(error, error_size, "invalid single visual encoder tile");
            return 0;
        }
        return 1;
    }
    axis->overlaps = malloc((size_t)(count - 1) * sizeof(*axis->overlaps));
    if (!axis->overlaps) {
        h3_video_tile_axis_free(axis);
        fail(error, error_size, "out of memory constructing encoder tiles");
        return 0;
    }
    for (int index = 0; index < count - 1; index++)
        axis->overlaps[index] = TILE_OVERLAP_MIN;
    int remaining = count * length - TILE_OVERLAP_MIN * (count - 1) - extent;
    if (remaining < 0 || remaining % SPATIAL_RATIO) {
        h3_video_tile_axis_free(axis);
        fail(error, error_size, "invalid visual encoder tile coverage");
        return 0;
    }
    for (int unit = 0; unit < remaining / SPATIAL_RATIO; unit++)
        axis->overlaps[unit % (count - 1)] += SPATIAL_RATIO;
    for (int index = 0; index < count - 1; index++) {
        if (axis->overlaps[index] >= length) {
            h3_video_tile_axis_free(axis);
            fail(error, error_size, "visual encoder tile overlap exceeds tile");
            return 0;
        }
    }
    for (int index = 1; index < count; index++)
        axis->starts[index] = axis->starts[index - 1] + length -
                              axis->overlaps[index - 1];
    if (axis->starts[count - 1] + length != extent) {
        h3_video_tile_axis_free(axis);
        fail(error, error_size, "visual encoder tile plan misses extent");
        return 0;
    }
    return 1;
}

int h3_video_encoder_plan_tiles(int frames, int height, int width,
                                h3_video_tile_axis *y_axis,
                                h3_video_tile_axis *x_axis,
                                char *error, size_t error_size) {
    if (!y_axis || !x_axis) {
        fail(error, error_size, "missing visual encoder tile axes");
        return 0;
    }
    memset(y_axis, 0, sizeof(*y_axis));
    memset(x_axis, 0, sizeof(*x_axis));
    if (frames < 1) {
        fail(error, error_size, "invalid visual encoder frame count");
        return 0;
    }
    if (height < SPATIAL_RATIO || height % SPATIAL_RATIO ||
        width < SPATIAL_RATIO || width % SPATIAL_RATIO) {
        fail(error, error_size,
             "visual encoder extent must be a multiple of %d", SPATIAL_RATIO);
        return 0;
    }
    int area_cap = tile_area_cap(frames);
    int best = 0;
    int best_y_count = 0, best_y_length = 0;
    int best_x_count = 0, best_x_length = 0;
    int64_t best_total = 0;
    int64_t best_area = 0;
    int best_tiles = 0;
    for (int y_count = 1; ; y_count++) {
        int y_length;
        if (!tile_axis_option(height, y_count, &y_length)) {
            if (y_count == 1) {
                fail(error, error_size, "cannot plan visual encoder height");
                return 0;
            }
            break;
        }
        for (int x_count = 1; ; x_count++) {
            int x_length;
            if (!tile_axis_option(width, x_count, &x_length)) {
                if (x_count == 1) {
                    fail(error, error_size,
                         "cannot plan visual encoder width");
                    return 0;
                }
                break;
            }
            int64_t tile_area = (int64_t)y_length * x_length;
            if (tile_area > area_cap) continue;
            int tiles = y_count * x_count;
            int64_t total = (int64_t)tiles * tile_area;
            if (!best || total < best_total ||
                (total == best_total &&
                 (tiles < best_tiles ||
                  (tiles == best_tiles && tile_area < best_area)))) {
                best = 1;
                best_y_count = y_count;
                best_y_length = y_length;
                best_x_count = x_count;
                best_x_length = x_length;
                best_total = total;
                best_tiles = tiles;
                best_area = tile_area;
            }
        }
    }
    if (!best) {
        fail(error, error_size, "cannot fit visual encoder tile area cap");
        return 0;
    }
    if (!tile_axis_build(height, best_y_count, best_y_length, y_axis,
                         error, error_size) ||
        !tile_axis_build(width, best_x_count, best_x_length, x_axis,
                         error, error_size)) {
        h3_video_tile_axis_free(y_axis);
        h3_video_tile_axis_free(x_axis);
        return 0;
    }
    return 1;
}

static float *extract_pixel_tile(const float *pixels, int frames,
                                 int full_h, int full_w, int start_y,
                                 int start_x, int tile_h, int tile_w,
                                 char *error, size_t error_size) {
    size_t count = (size_t)RGB_CHANNELS * frames * tile_h * tile_w;
    float *tile = malloc(count * sizeof(*tile));
    if (!tile) {
        fail(error, error_size, "out of memory extracting visual anchor tile");
        return NULL;
    }
    for (int channel = 0; channel < RGB_CHANNELS; channel++)
        for (int time = 0; time < frames; time++)
            for (int y = 0; y < tile_h; y++) {
                size_t source = (((size_t)channel * frames + time) * full_h +
                                  start_y + y) * full_w + start_x;
                size_t destination = (((size_t)channel * frames + time) *
                                       tile_h + y) * tile_w;
                memcpy(tile + destination, pixels + source,
                       (size_t)tile_w * sizeof(*tile));
            }
    return tile;
}

static int stitch_latents(float **tiles, int latent_time,
                          const tile_axis *y_axis, const tile_axis *x_axis,
                          h3_video_latent *output, char *error,
                          size_t error_size) {
    int tile_h = y_axis->length / SPATIAL_RATIO;
    int tile_w = x_axis->length / SPATIAL_RATIO;
    int full_h = (y_axis->starts[y_axis->count - 1] + y_axis->length) /
                 SPATIAL_RATIO;
    int full_w = (x_axis->starts[x_axis->count - 1] + x_axis->length) /
                 SPATIAL_RATIO;
    size_t count = (size_t)LATENT_CHANNELS * latent_time * full_h * full_w;
    float *values = malloc(count * sizeof(*values));
    if (!values) {
        fail(error, error_size, "out of memory stitching visual latents");
        return 0;
    }
    for (int tile_y = 0; tile_y < y_axis->count; tile_y++)
        for (int tile_x = 0; tile_x < x_axis->count; tile_x++) {
            int index = tile_y * x_axis->count + tile_x;
            const float *current = tiles[index];
            const float *above = tile_y ? tiles[index - x_axis->count] : NULL;
            const float *left = tile_x ? tiles[index - 1] : NULL;
            int overlap_y = tile_y ?
                y_axis->overlaps[tile_y - 1] / SPATIAL_RATIO : 0;
            int overlap_x = tile_x ?
                x_axis->overlaps[tile_x - 1] / SPATIAL_RATIO : 0;
            int keep_h = tile_h - (tile_y + 1 < y_axis->count ?
                y_axis->overlaps[tile_y] / SPATIAL_RATIO : 0);
            int keep_w = tile_w - (tile_x + 1 < x_axis->count ?
                x_axis->overlaps[tile_x] / SPATIAL_RATIO : 0);
            int destination_y = y_axis->starts[tile_y] / SPATIAL_RATIO;
            int destination_x = x_axis->starts[tile_x] / SPATIAL_RATIO;
            for (int channel = 0; channel < LATENT_CHANNELS; channel++)
                for (int time = 0; time < latent_time; time++)
                    for (int y = 0; y < keep_h; y++)
                        for (int x = 0; x < keep_w; x++) {
                            size_t local = (((size_t)channel * latent_time + time) *
                                            tile_h + y) * tile_w + x;
                            float value = current[local];
                            if (above && y < overlap_y) {
                                size_t source = (((size_t)channel * latent_time +
                                    time) * tile_h + tile_h - overlap_y + y) *
                                    tile_w + x;
                                float weight = (float)y / (float)overlap_y;
                                value = above[source] * (1.0f - weight) +
                                        value * weight;
                            }
                            if (left && x < overlap_x) {
                                size_t source = (((size_t)channel * latent_time +
                                    time) * tile_h + y) * tile_w +
                                    tile_w - overlap_x + x;
                                float weight = (float)x / (float)overlap_x;
                                value = left[source] * (1.0f - weight) +
                                        value * weight;
                            }
                            size_t destination =
                                (((size_t)channel * latent_time + time) * full_h +
                                  destination_y + y) * full_w +
                                 destination_x + x;
                            values[destination] = value;
                        }
        }
    output->time = latent_time;
    output->height = full_h;
    output->width = full_w;
    output->values = values;
    return 1;
}

int h3_video_vae_encode(const char *weight_directory,
                        const char *shader_source_path,
                        const float *pixels, int frames, int height, int width,
                        h3_video_encoder_progress progress, void *progress_opaque,
                        h3_video_latent *output,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (output) memset(output, 0, sizeof(*output));
    if (!weight_directory || !*weight_directory || !shader_source_path ||
        !*shader_source_path || !pixels || !output || frames < 1 || height < 32 ||
        width < 32 || height % SPATIAL_RATIO || width % SPATIAL_RATIO) {
        fail(error, error_size, "invalid visual encoder arguments");
        return 0;
    }
    tile_axis y_axis, x_axis;
    if (!h3_video_encoder_plan_tiles(frames, height, width, &y_axis,
                                     &x_axis, error, error_size))
        return 0;
    encoder_context encoder = {0};
    encoder.gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (encoder.gpu)
        h3_gpu_profile_set_label(encoder.gpu, "video VAE encoder");
    /* Package B1/B3/B4: the bf16 reference-VAE encoder route is the
     * shipped default on every family that has the bf16 route
     * (dev-encoder-bf16 defaults true; the flag is the f32 escape
     * hatch). Families 7-8 dispatch the f32-widened _bf16_emu kernels;
     * family 9+ dispatches the native _bf16 twins (hardware bfloat MMA
     * / hardware conversions, docs/bf16-native.md rule 1 — apple9+
     * never runs emu ops). Decision sits after GPU creation because
     * caps are queried per instance (the E13 flash pattern). */
    if (encoder.gpu) {
        h3_gpu_caps caps;
        h3_gpu_get_caps(encoder.gpu, &caps);
        encoder.dtype = h3_dev_get()->dev_encoder_bf16 && caps.apple7
                            ? H3_GPU_BF16 : H3_GPU_F32;
    }
    if (encoder.gpu)
        encoder.store = h3_weight_store_open(weight_directory, error, error_size);
    int ok = encoder.gpu && encoder.store &&
         load_normalization(&encoder, weight_directory, error, error_size) &&
         load_weights(&encoder, error, error_size);
    int tile_count = y_axis.count * x_axis.count;
    float **tiles = ok ? calloc((size_t)tile_count, sizeof(*tiles)) : NULL;
    if (ok && !tiles) {
        fail(error, error_size, "out of memory allocating visual encoder tiles");
        ok = 0;
    }
    int latent_time = 0;
    for (int y = 0, completed = 0; ok && y < y_axis.count; y++)
        for (int x = 0; ok && x < x_axis.count; x++, completed++) {
            float *tile = extract_pixel_tile(
                pixels, frames, height, width, y_axis.starts[y], x_axis.starts[x],
                y_axis.length, x_axis.length, error, error_size);
            int current_time = 0;
            if (tile) tiles[completed] = encode_tile(
                &encoder, tile, frames, y_axis.length, x_axis.length,
                &current_time, error, error_size);
            free(tile);
            ok = tiles[completed] != NULL &&
                 (!latent_time || latent_time == current_time);
            if (ok) latent_time = current_time;
            if (ok && progress) progress(completed + 1, tile_count, progress_opaque);
        }
    if (ok) ok = stitch_latents(tiles, latent_time, &y_axis, &x_axis,
                                output, error, error_size) &&
                 h3_gpu_get_stats(encoder.gpu, &output->gpu_stats);
    if (tiles) for (int index = 0; index < tile_count; index++) free(tiles[index]);
    free(tiles);
    cleanup(&encoder);
    h3_video_tile_axis_free(&y_axis);
    h3_video_tile_axis_free(&x_axis);
    if (!ok) h3_video_latent_free(output);
    return ok;
}

void h3_video_latent_free(h3_video_latent *latent) {
    if (!latent) return;
    free(latent->values);
    memset(latent, 0, sizeof(*latent));
}
