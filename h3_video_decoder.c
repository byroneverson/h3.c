#include "h3_video_decoder.h"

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
#include <unistd.h>

enum {
    LATENT_CHANNELS = 24,
    CHUNK_LATENT_TIME = 7,
    FIRST_CHUNK_FRAMES = 22,
    FRAME_OFFSET = 3,
    HIDDEN = 2048,
    LAYERS = 36,
    HEADS = 32,
    HEAD_DIM = 64,
    INNER = HEADS * HEAD_DIM,
    FFN = 8192,
    REGISTERS = 4,
    SUFFIX = 5,
    ROPE_HALF = 24,
    OUTPUT_PATCH = 3 * 4 * 16 * 16,
    SPATIAL_RATIO = 16,
    TILE_PIXELS = 256,
    TILE_OVERLAP_MIN = 64
};

typedef struct {
    int count;
    int length;
    int *starts;
    int *overlaps;
} tile_axis;

typedef struct {
    h3_gpu_tensor *norm1;
    h3_gpu_tensor *qkv_w;
    h3_gpu_tensor *qkv_b;
    h3_gpu_tensor *out_w;
    h3_gpu_tensor *out_b;
    h3_gpu_tensor *scale1;
    h3_gpu_tensor *norm2;
    h3_gpu_tensor *w1;
    h3_gpu_tensor *w1_b;
    h3_gpu_tensor *w2;
    h3_gpu_tensor *w2_b;
    h3_gpu_tensor *scale2;
} vae_block;

typedef struct {
    h3_gpu *gpu;
    h3_weight_store *weights;
    /* Package 4/5: activation/weight dtype for the whole route. The
     * bf16 route (use-bf16-dec, family 7+) is the shipped default —
     * it halves the 9.03 GiB resident weight set and the per-tile
     * weight/activation traffic; f32 is the escape hatch. */
    h3_gpu_dtype dtype;
    vae_block blocks[LAYERS];
    h3_gpu_tensor *post_w;
    h3_gpu_tensor *post_b;
    h3_gpu_tensor *embed_w;
    h3_gpu_tensor *embed_b;
    h3_gpu_tensor *registers;
    h3_gpu_tensor *norm_out_w;
    h3_gpu_tensor *norm_out_b;
    h3_gpu_tensor *proj_w;
    h3_gpu_tensor *proj_b;
    h3_gpu_tensor *latent;
    h3_gpu_tensor *post;
    h3_gpu_tensor *patch_hidden;
    h3_gpu_tensor *hidden;
    h3_gpu_tensor *norm;
    h3_gpu_tensor *qkv;
    h3_gpu_tensor *query;
    h3_gpu_tensor *key;
    h3_gpu_tensor *value;
    h3_gpu_tensor *heads;
    h3_gpu_tensor *branch;
    h3_gpu_tensor *ff1;
    h3_gpu_tensor *activated;
    h3_gpu_tensor *rope_cos;
    h3_gpu_tensor *rope_sin;
    h3_gpu_tensor *projected;
    uint32_t patches;
    uint32_t sequence;
    int latent_h;
    int latent_w;
    int latent_t;
    int output_frames;
} vae_context;

struct h3_video_vae_decoder {
    vae_context vae;
    tile_axis y_axis;
    tile_axis x_axis;
    int latent_h;
    int latent_w;
    h3_gpu_tensor *mean;
    h3_gpu_tensor *std;
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int gpu_op(vae_context *vae, int ok, char *error, size_t error_size,
                  const char *operation) {
    if (ok) return 1;
    fail(error, error_size, "%s: %s", operation, h3_gpu_error(vae->gpu));
    return 0;
}

static void free_tensor(h3_gpu_tensor **tensor) {
    h3_gpu_tensor_free(*tensor);
    *tensor = NULL;
}

/* Package 4: RN-even f32 -> bf16 rounding on the host, bit-identical
 * to the MSL h3_f32_to_bf16 (convert.metal) — the same helper the
 * encoder route has used since B1 (h3_video_encoder.c). bf16 -> f32
 * widening is the exact <<16 (h3_widen_bf16 below). */
static unsigned short h3_round_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (unsigned short)(bits >> 16);
}

static float h3_widen_bf16(unsigned short value) {
    uint32_t bits = (uint32_t)value << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static h3_gpu_tensor *load(vae_context *vae, const char *name,
                           char *error, size_t error_size) {
    /* Package 4: the bf16 route rounds RN-even on the host — the same
     * h3_round_bf16 the encoder route has used since B1, bit-identical
     * to the MSL h3_f32_to_bf16 the kernels narrow with — and uploads
     * bf16 directly (no f32 GPU tensor, no cast dispatch; the decoder
     * has no weight permutes, so every param takes this path). The f32
     * route is the plain load. A non-f32 source (none in the all-f32
     * checkpoint; defensive) falls back to the GPU cast. */
    if (vae->dtype == H3_GPU_BF16) {
        const h3_st_header *header = NULL;
        const h3_st_tensor *tensor =
            h3_weight_find(vae->weights, name, &header);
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
                t = h3_gpu_tensor_load(vae->gpu, bf, elements,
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
        return h3_weight_load_as(vae->weights, vae->gpu, name,
                                 H3_GPU_BF16, error, error_size);
    }
    return h3_weight_load(vae->weights, vae->gpu, name, error, error_size);
}

static void free_block(vae_block *block) {
    free_tensor(&block->norm1); free_tensor(&block->qkv_w);
    free_tensor(&block->qkv_b); free_tensor(&block->out_w);
    free_tensor(&block->out_b); free_tensor(&block->scale1);
    free_tensor(&block->norm2); free_tensor(&block->w1);
    free_tensor(&block->w1_b); free_tensor(&block->w2);
    free_tensor(&block->w2_b); free_tensor(&block->scale2);
}

static void free_vae(vae_context *vae) {
    if (!vae) return;
    for (int index = 0; index < LAYERS; index++) free_block(&vae->blocks[index]);
    free_tensor(&vae->post_w); free_tensor(&vae->post_b);
    free_tensor(&vae->embed_w); free_tensor(&vae->embed_b);
    free_tensor(&vae->registers); free_tensor(&vae->norm_out_w);
    free_tensor(&vae->norm_out_b); free_tensor(&vae->proj_w);
    free_tensor(&vae->proj_b); free_tensor(&vae->latent); free_tensor(&vae->post);
    free_tensor(&vae->patch_hidden); free_tensor(&vae->hidden);
    free_tensor(&vae->norm); free_tensor(&vae->qkv); free_tensor(&vae->query);
    free_tensor(&vae->key); free_tensor(&vae->value); free_tensor(&vae->heads);
    free_tensor(&vae->branch); free_tensor(&vae->ff1);
    free_tensor(&vae->activated); free_tensor(&vae->rope_cos);
    free_tensor(&vae->rope_sin); free_tensor(&vae->projected);
    h3_gpu_free(vae->gpu);
    h3_weight_store_free(vae->weights);
    memset(vae, 0, sizeof(*vae));
}

static int load_block(vae_context *vae, int index, char *error,
                      size_t error_size) {
    vae_block *block = &vae->blocks[index];
    char prefix[96], name[160];
    snprintf(prefix, sizeof(prefix), "decoder.transformer_blocks.%d.", index);
#define LOAD(field, suffix) do {                            \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);   \
    block->field = load(vae, name, error, error_size);      \
    if (!block->field) return 0;                            \
} while (0)
    LOAD(norm1, "norm1.weight");
    LOAD(qkv_w, "attn.to_qkv.weight");
    LOAD(qkv_b, "attn.to_qkv.bias");
    LOAD(out_w, "attn.to_out.weight");
    LOAD(out_b, "attn.to_out.bias");
    LOAD(scale1, "scale1");
    LOAD(norm2, "norm2.weight");
    LOAD(w1, "ff.w1.weight");
    LOAD(w1_b, "ff.w1.bias");
    LOAD(w2, "ff.w2.weight");
    LOAD(w2_b, "ff.w2.bias");
    LOAD(scale2, "scale2");
#undef LOAD
    return 1;
}

static int load_input_weights(vae_context *vae, char *error,
                              size_t error_size) {
    vae->post_w = load(vae, "post_quant_conv.weight", error, error_size);
    vae->post_b = load(vae, "post_quant_conv.bias", error, error_size);
    vae->embed_w = load(vae, "decoder.x_embedder.weight", error, error_size);
    vae->embed_b = load(vae, "decoder.x_embedder.bias", error, error_size);
    vae->registers = load(vae, "decoder.register_tokens", error, error_size);
    return vae->post_w && vae->post_b && vae->embed_w && vae->embed_b &&
           vae->registers;
}

static int load_output_weights(vae_context *vae, char *error,
                               size_t error_size) {
    vae->norm_out_w = load(vae, "decoder.norm_out.weight", error, error_size);
    vae->norm_out_b = load(vae, "decoder.norm_out.bias", error, error_size);
    vae->proj_w = load(vae, "decoder.proj_out.weight", error, error_size);
    vae->proj_b = load(vae, "decoder.proj_out.bias", error, error_size);
    return vae->norm_out_w && vae->norm_out_b && vae->proj_w && vae->proj_b;
}

static int parse_float_array(const char *json, const char *key, float *values,
                             size_t count, char *error, size_t error_size) {
    char pattern[64];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *cursor = strstr(json, pattern);
    if (!cursor || !(cursor = strchr(cursor + strlen(pattern), ':')) ||
        !(cursor = strchr(cursor, '['))) {
        fail(error, error_size, "video_vae config is missing %s", key);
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
            fail(error, error_size, "video_vae config has malformed %s", key);
            return 0;
        }
        values[index] = value;
        cursor = end;
        while (*cursor == ' ' || *cursor == '\n' || *cursor == '\r' ||
               *cursor == '\t') cursor++;
        if (index + 1 < count) {
            if (*cursor++ != ',') {
                fail(error, error_size, "video_vae config has short %s", key);
                return 0;
            }
        } else if (*cursor != ']') {
            fail(error, error_size, "video_vae config has long %s", key);
            return 0;
        }
    }
    return 1;
}

static int load_latent_normalization(const char *weight_directory,
                                     float *mean, float *deviation,
                                     char *error, size_t error_size) {
    size_t path_size = strlen(weight_directory) + strlen("/../config.json") + 1;
    char *path = malloc(path_size);
    if (!path) {
        fail(error, error_size, "out of memory resolving video_vae config");
        return 0;
    }
    snprintf(path, path_size, "%s/../config.json", weight_directory);
    FILE *file = fopen(path, "rb");
    if (!file || fseek(file, 0, SEEK_END)) {
        fail(error, error_size, "cannot open video_vae config %s: %s", path,
             strerror(errno));
        if (file) fclose(file);
        free(path);
        return 0;
    }
    long end = ftell(file);
    if (end < 1 || end > 1024 * 1024 || fseek(file, 0, SEEK_SET)) {
        fail(error, error_size, "invalid video_vae config %s", path);
        fclose(file);
        free(path);
        return 0;
    }
    char *json = malloc((size_t)end + 1);
    if (!json || fread(json, 1, (size_t)end, file) != (size_t)end) {
        fail(error, error_size, "cannot read video_vae config %s", path);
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
            fail(error, error_size, "video_vae latent standard deviation is invalid");
            return 0;
        }
    }
    return ok;
}

/* K7 inc 35: tile_t is the input tile's real temporal extent. The
 * resident chunk geometry is CHUNK_LATENT_TIME; a short tile (a
 * latent_time < CHUNK_LATENT_TIME clip) is edge-padded to the geometry
 * by repeating its last latent frame, and the source stride follows
 * tile_t, not the resident vae->latent_t. For a full chunk
 * tile_t == vae->latent_t == CHUNK_LATENT_TIME and the pad branch is
 * dead, exactly as before. */
static int prepare_input(vae_context *vae, h3_gpu_tensor *input, int tile_t,
                         h3_gpu_tensor *mean, h3_gpu_tensor *std,
                         char *error, size_t error_size) {
    size_t patch_elements = (size_t)vae->patches * LATENT_CHANNELS;
    float *rows = malloc(patch_elements * sizeof(*rows));
    if (!rows) {
        fail(error, error_size, "out of memory padding video latent");
        return 0;
    }
    float *input_buffer = h3_gpu_tensor_buffer(input);
    float *mean_buffer = h3_gpu_tensor_buffer(mean);
    float *std_buffer = h3_gpu_tensor_buffer(std);
    size_t row = 0;
    for (int time = 0; time < CHUNK_LATENT_TIME; time++) {
        int source_t = time < tile_t ? time : tile_t - 1;
        for (int height = 0; height < vae->latent_h; height++)
            for (int width = 0; width < vae->latent_w; width++)
                for (int channel = 0; channel < LATENT_CHANNELS; channel++) {
                    size_t source = (((size_t)channel * (size_t)tile_t +
                        (size_t)source_t) *
                        (size_t)vae->latent_h + (size_t)height) *
                        (size_t)vae->latent_w + (size_t)width;
                    rows[row++] = input_buffer[source] * std_buffer[channel] +
                                  mean_buffer[channel];
                }
    }
    /* Package 4: the normalization math stays f32 on the host (the
     * input tile and the mean/std tables are f32); the bf16 route
     * rounds the normalized rows RN-even at upload — the same
     * h3_round_bf16 the weights use. */
    if (vae->dtype == H3_GPU_BF16) {
        unsigned short *bf = malloc(patch_elements * sizeof(*bf));
        if (!bf) {
            free(rows);
            fail(error, error_size, "out of memory packing video latent");
            return 0;
        }
        for (size_t i = 0; i < patch_elements; i++)
            bf[i] = h3_round_bf16(rows[i]);
        vae->latent = h3_gpu_tensor_load(vae->gpu, bf, patch_elements,
                                         H3_GPU_BF16);
        free(bf);
    } else {
        vae->latent = h3_gpu_tensor_load(vae->gpu, rows, patch_elements,
                                         H3_GPU_F32);
    }
    free(rows);
    return vae->latent != NULL;
}

static int prepare_rope(vae_context *vae, char *error, size_t error_size) {
    size_t count = (size_t)vae->sequence * ROPE_HALF;
    float *cosines = malloc(count * sizeof(*cosines));
    float *sines = malloc(count * sizeof(*sines));
    if (!cosines || !sines) {
        free(cosines); free(sines);
        fail(error, error_size, "out of memory allocating video vae rope");
        return 0;
    }
    uint32_t row = 0;
    for (int t = 0; t < CHUNK_LATENT_TIME; t++)
        for (int h = 0; h < vae->latent_h; h++)
            for (int w = 0; w < vae->latent_w; w++, row++) {
                float axes[] = {
                    2.0f * (((float)t + 0.5f) / (float)CHUNK_LATENT_TIME) - 1.0f,
                    2.0f * (((float)h + 0.5f) / (float)vae->latent_h) - 1.0f,
                    2.0f * (((float)w + 0.5f) / (float)vae->latent_w) - 1.0f
                };
                for (uint32_t axis = 0; axis < 3; axis++)
                    for (uint32_t frequency = 0; frequency < 8; frequency++) {
                        float inverse = 1.0f /
                            powf(100.0f, (float)frequency * 0.125f);
                        float angle = 2.0f * 3.14159265358979323846f *
                                      axes[axis] * inverse;
                        size_t offset = (size_t)row * ROPE_HALF +
                                        axis * 8 + frequency;
                        cosines[offset] = cosf(angle);
                        sines[offset] = sinf(angle);
                    }
            }
    while (row < vae->sequence) {
        for (uint32_t index = 0; index < ROPE_HALF; index++) {
            cosines[(size_t)row * ROPE_HALF + index] = 1.0f;
            sines[(size_t)row * ROPE_HALF + index] = 0.0f;
        }
        row++;
    }
    vae->rope_cos = h3_gpu_tensor_load(vae->gpu, cosines, count, H3_GPU_F32);
    vae->rope_sin = h3_gpu_tensor_load(vae->gpu, sines, count, H3_GPU_F32);
    free(cosines); free(sines);
    if (!vae->rope_cos || !vae->rope_sin) {
        fail(error, error_size, "cannot allocate video vae RoPE: %s",
             h3_gpu_error(vae->gpu));
        return 0;
    }
    return 1;
}

static int allocate_activations(vae_context *vae, char *error,
                                size_t error_size) {
    size_t patches = vae->patches, sequence = vae->sequence;
    /* Package 4: every activation takes the route dtype. */
#define ACT(field, elements) (vae->field = h3_gpu_tensor_new(vae->gpu, (elements), vae->dtype))
    h3_gpu_tensor *all[] = {
        ACT(post, patches * LATENT_CHANNELS),
        ACT(patch_hidden, patches * HIDDEN),
        ACT(hidden, sequence * HIDDEN),
        ACT(norm, sequence * HIDDEN),
        ACT(qkv, sequence * INNER * 3),
        ACT(query, sequence * INNER),
        ACT(key, sequence * INNER),
        ACT(value, sequence * INNER),
        ACT(heads, sequence * INNER),
        ACT(branch, sequence * HIDDEN),
        ACT(ff1, sequence * FFN * 2),
        ACT(activated, sequence * FFN),
        ACT(projected, sequence * OUTPUT_PATCH)
    };
#undef ACT
    for (size_t index = 0; index < sizeof(all) / sizeof(*all); index++)
        if (!all[index]) {
            fail(error, error_size, "cannot allocate video vae activations: %s",
                 h3_gpu_error(vae->gpu));
            return 0;
        }
    return 1;
}

static int run_block(vae_context *vae, int index, char *error,
                     size_t error_size) {
    vae_block *weight = &vae->blocks[index];
    uint32_t rows = vae->sequence;
#define OP(call, label) do {                                                    \
    if (!gpu_op(vae, (call), error, error_size, label)) return 0;               \
} while (0)
    OP(h3_gpu_rms_norm(vae->gpu, vae->norm, vae->hidden, weight->norm1,
        rows, HIDDEN, 1e-5f), "video vae attention norm");
    OP(h3_gpu_linear(vae->gpu, vae->qkv, vae->norm, weight->qkv_w,
        weight->qkv_b, rows, HIDDEN, INNER * 3), "video vae QKV");
    OP(h3_gpu_video_qkv_rope(vae->gpu, vae->query, vae->key, vae->value,
        vae->qkv, vae->rope_cos, vae->rope_sin, rows, HEADS, HEAD_DIM,
        ROPE_HALF, 1e-5f), "video vae QK norm/RoPE");
    OP(h3_gpu_sdpa(vae->gpu, vae->heads, vae->query, vae->key, vae->value,
        rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
       "video vae attention");
    OP(h3_gpu_linear(vae->gpu, vae->branch, vae->heads, weight->out_w,
        weight->out_b, rows, INNER, HIDDEN), "video vae attention output");
    OP(h3_gpu_scale_add(vae->gpu, vae->hidden, vae->hidden, vae->branch,
        weight->scale1, rows, HIDDEN), "video vae attention residual");
    OP(h3_gpu_rms_norm(vae->gpu, vae->norm, vae->hidden, weight->norm2,
        rows, HIDDEN, 1e-5f), "video vae MLP norm");
    OP(h3_gpu_linear(vae->gpu, vae->ff1, vae->norm, weight->w1,
        weight->w1_b, rows, HIDDEN, FFN * 2), "video vae MLP input");
    OP(h3_gpu_swiglu(vae->gpu, vae->activated, vae->ff1, rows, FFN),
       "video vae SwiGLU");
    OP(h3_gpu_linear(vae->gpu, vae->branch, vae->activated, weight->w2,
        weight->w2_b, rows, FFN, HIDDEN), "video vae MLP output");
    OP(h3_gpu_scale_add(vae->gpu, vae->hidden, vae->hidden, vae->branch,
        weight->scale2, rows, HIDDEN), "video vae MLP residual");
#undef OP
    return 1;
}

/*
static int run_decoder(vae_context *vae, h3_video_vae_progress progress,
                       void *progress_opaque, char *error,
                       size_t error_size) {
    h3_gpu_tensor *zero = h3_gpu_tensor_new(vae->gpu, HIDDEN, H3_GPU_F32);
    h3_gpu_zero(vae->gpu, zero, HIDDEN, sizeof(float));
    if (!zero) {
        fail(error, error_size, "cannot allocate video vae suffix token");
        return 0;
    }
#define OP(call, label) do {                                                    \
    if (!gpu_op(vae, (call), error, error_size, label)) {                       \
        h3_gpu_tensor_free(zero); return 0;                                    \
    }                                                                           \
} while (0)
    OP(h3_gpu_begin(vae->gpu), "begin video vae decoder");
    OP(h3_gpu_linear(vae->gpu, vae->post, vae->latent, vae->post_w,
        vae->post_b, vae->patches, LATENT_CHANNELS, LATENT_CHANNELS),
       "video vae post-quant projection");
    OP(h3_gpu_linear(vae->gpu, vae->patch_hidden, vae->post, vae->embed_w,
        vae->embed_b, vae->patches, LATENT_CHANNELS, HIDDEN),
       "video vae latent embedding");
    OP(h3_gpu_copy(vae->gpu, vae->hidden, 0, vae->patch_hidden, 0,
        (size_t)vae->patches * HIDDEN), "pack video vae patches");
    OP(h3_gpu_copy(vae->gpu, vae->hidden,
        (size_t)vae->patches * HIDDEN, vae->registers, 0,
        REGISTERS * HIDDEN), "pack video vae registers");
    OP(h3_gpu_copy(vae->gpu, vae->hidden,
        (size_t)(vae->patches + REGISTERS) * HIDDEN, zero, 0, HIDDEN),
       "pack video vae suffix");
    OP(h3_gpu_submit(vae->gpu), "submit video vae input projection");
    h3_gpu_tensor_free(zero);
    zero = NULL;
    free_tensor(&vae->post_w); free_tensor(&vae->post_b);
    free_tensor(&vae->embed_w); free_tensor(&vae->embed_b);
    free_tensor(&vae->registers);

    for (int index = 0; index < LAYERS; index++) {
        if (!load_block(vae, index, error, error_size)) return 0;
        OP(h3_gpu_begin(vae->gpu), "begin video vae transformer block");
        if (!run_block(vae, index, error, error_size)) return 0;
        OP(h3_gpu_submit(vae->gpu), "submit video vae transformer block");
        free_block(&vae->blocks[index]);
        if (progress) progress(index + 1, LAYERS, progress_opaque);
    }
    if (!load_output_weights(vae, error, error_size)) return 0;
    OP(h3_gpu_begin(vae->gpu), "begin video vae output projection");
    OP(h3_gpu_layer_norm(vae->gpu, vae->norm, vae->hidden,
        vae->norm_out_w, vae->norm_out_b, vae->sequence, HIDDEN, 1e-5f),
       "video vae output LayerNorm");
    OP(h3_gpu_linear(vae->gpu, vae->projected, vae->norm, vae->proj_w,
        vae->proj_b, vae->sequence, HIDDEN, OUTPUT_PATCH),
       "video vae output projection");
    OP(h3_gpu_submit(vae->gpu), "submit video vae decoder");
    free_tensor(&vae->norm_out_w); free_tensor(&vae->norm_out_b);
    free_tensor(&vae->proj_w); free_tensor(&vae->proj_b);
#undef OP
    return 1;
}
*/

static int load_resident_weights(vae_context *vae,
                                 h3_video_vae_progress progress,
                                 void *progress_opaque, char *error,
                                 size_t error_size) {
    if (!load_input_weights(vae, error, error_size)) return 0;
    for (int index = 0; index < LAYERS; index++) {
        if (!load_block(vae, index, error, error_size)) return 0;
        if (progress) progress(index + 1, LAYERS, progress_opaque);
    }
    return load_output_weights(vae, error, error_size);
}

/* Tiled decoding keeps every VAE weight resident for the duration of the phase.
 * This uses about 9 GiB after the DiT has been retired, avoids rereading 9 GiB
 * per spatial tile, and permits one command-buffer chain per tile. */
static int run_resident_tile(vae_context *vae, char *error,
                             size_t error_size) {
    /* Package 4: the suffix token takes the route dtype (zeros are
     * zero in both — bf16 0x0000 is exact). */
    unsigned short zeros_bf[HIDDEN];
    memset(zeros_bf, 0, sizeof(zeros_bf));
    float zeros[HIDDEN];
    memset(zeros, 0, sizeof(zeros));
    h3_gpu_tensor *zero = h3_gpu_tensor_load(
        vae->gpu, vae->dtype == H3_GPU_BF16 ? (void *)zeros_bf : (void *)zeros,
        HIDDEN, vae->dtype);
    if (!zero) {
        fail(error, error_size, "cannot allocate video vae suffix token");
        return 0;
    }
#define OP(call, label) do {                                                    \
    if (!gpu_op(vae, (call), error, error_size, label)) {                       \
        h3_gpu_tensor_free(zero); return 0;                                    \
    }                                                                           \
} while (0)
    OP(h3_gpu_begin(vae->gpu), "begin tiled video vae decoder");
    OP(h3_gpu_linear(vae->gpu, vae->post, vae->latent, vae->post_w,
        vae->post_b, vae->patches, LATENT_CHANNELS, LATENT_CHANNELS),
       "tiled video vae post-quant projection");
    OP(h3_gpu_linear(vae->gpu, vae->patch_hidden, vae->post, vae->embed_w,
        vae->embed_b, vae->patches, LATENT_CHANNELS, HIDDEN),
       "tiled video vae latent embedding");
    OP(h3_gpu_copy(vae->gpu, vae->hidden, 0, vae->patch_hidden, 0,
        (size_t)vae->patches * HIDDEN), "pack tiled video vae patches");
    OP(h3_gpu_copy(vae->gpu, vae->hidden,
        (size_t)vae->patches * HIDDEN, vae->registers, 0,
        REGISTERS * HIDDEN), "pack tiled video vae registers");
    OP(h3_gpu_copy(vae->gpu, vae->hidden,
        (size_t)(vae->patches + REGISTERS) * HIDDEN, zero, 0, HIDDEN),
       "pack tiled video vae suffix");
    for (int index = 0; index < LAYERS; index++)
        if (!run_block(vae, index, error, error_size)) {
            h3_gpu_tensor_free(zero);
            return 0;
        }
    OP(h3_gpu_layer_norm(vae->gpu, vae->norm, vae->hidden,
        vae->norm_out_w, vae->norm_out_b, vae->sequence, HIDDEN, 1e-5f),
       "tiled video vae output LayerNorm");
    OP(h3_gpu_linear(vae->gpu, vae->projected, vae->norm, vae->proj_w,
        vae->proj_b, vae->sequence, HIDDEN, OUTPUT_PATCH),
       "tiled video vae output projection");
    OP(h3_gpu_submit(vae->gpu), "submit tiled video vae decoder");
    h3_gpu_tensor_free(zero);
#undef OP
    return 1;
}

static int unpack_frame_range(vae_context *vae, int first_frame,
                              int frame_count, h3_video_frames *output,
                              char *error, size_t error_size) {
    if (first_frame < 0 || frame_count < 1 ||
        first_frame > vae->output_frames - frame_count) {
        fail(error, error_size, "invalid video vae output frame range");
        return 0;
    }
    size_t projected_count = (size_t)vae->sequence * OUTPUT_PATCH;
    /* Package 4: the bf16 route's projected patches are read as ushorts
     * and widened host-side with the exact <<16 (zero submits — the
     * read is a raw memcpy of the tensor's storage either way). */
    float *rows = malloc(projected_count * sizeof(*rows));
    unsigned short *rows_bf =
        vae->dtype == H3_GPU_BF16
            ? malloc(projected_count * sizeof(*rows_bf)) : NULL;
    int pixel_h = vae->latent_h * 16;
    int pixel_w = vae->latent_w * 16;
    size_t rgb_count = (size_t)frame_count * (size_t)pixel_h *
                       (size_t)pixel_w * 3;
    float *rgb = malloc(rgb_count * sizeof(*rgb));
    if (!rows || !rgb || (vae->dtype == H3_GPU_BF16 && !rows_bf)) {
        free(rows); free(rows_bf); free(rgb);
        fail(error, error_size,
             "out of memory unpacking video vae frames");
        return 0;
    }
    if (vae->dtype == H3_GPU_BF16) {
        if (!h3_gpu_tensor_read(vae->projected, rows_bf, projected_count)) {
            free(rows); free(rows_bf); free(rgb);
            fail(error, error_size, "cannot read video vae output patches");
            return 0;
        }
        for (size_t i = 0; i < projected_count; i++)
            rows[i] = h3_widen_bf16(rows_bf[i]);
        free(rows_bf);
    } else {
        if (!h3_gpu_tensor_read(vae->projected, rows, projected_count)) {
            free(rows); free(rgb);
            fail(error, error_size, "cannot read video vae output patches");
            return 0;
        }
    }
    static const float mean[] = {0.485f, 0.456f, 0.406f};
    static const float deviation[] = {0.229f, 0.224f, 0.225f};
    for (int output_frame = 0; output_frame < frame_count; output_frame++) {
        int frame = first_frame + output_frame;
        int decoded_t = frame + FRAME_OFFSET;
        if (vae->output_frames == FIRST_CHUNK_FRAMES && frame >= 17)
            decoded_t += 3;
        int patch_t = decoded_t / 4;
        int within_t = decoded_t % 4;
        for (int y = 0; y < pixel_h; y++) {
            int patch_y = y / 16, within_y = y % 16;
            for (int x = 0; x < pixel_w; x++) {
                int patch_x = x / 16, within_x = x % 16;
                size_t patch = ((size_t)patch_t * (size_t)vae->latent_h +
                    (size_t)patch_y) * (size_t)vae->latent_w +
                    (size_t)patch_x;
                for (int channel = 0; channel < 3; channel++) {
                    size_t component = ((((size_t)channel * 4 +
                        (size_t)within_t) * 16 + (size_t)within_y) * 16 +
                        (size_t)within_x);
                    float value = rows[patch * OUTPUT_PATCH + component] *
                                  deviation[channel] + mean[channel];
                    if (value < 0.0f) value = 0.0f;
                    if (value > 1.0f) value = 1.0f;
                    size_t destination = (((size_t)output_frame *
                        (size_t)pixel_h +
                        (size_t)y) * (size_t)pixel_w + (size_t)x) * 3 +
                        (size_t)channel;
                    rgb[destination] = value;
                }
            }
        }
    }
    free(rows);
    output->frames = frame_count;
    output->height = pixel_h;
    output->width = pixel_w;
    output->rgb = rgb;
    return h3_gpu_get_stats(vae->gpu, &output->gpu_stats);
}

/*
static int unpack_frames(vae_context *vae, h3_video_frames *output,
                         char *error, size_t error_size) {
    return unpack_frame_range(vae, 0, vae->output_frames, output,
                              error, error_size);
}
*/

static void tile_axis_free(tile_axis *axis) {
    if (!axis) return;
    free(axis->starts);
    free(axis->overlaps);
    memset(axis, 0, sizeof(*axis));
}

static int tile_count_for_extent(int extent, int tile_pixels) {
    if (extent <= tile_pixels) return 1;
    int count = (extent + tile_pixels - 1) / tile_pixels;
    while (tile_pixels * count - TILE_OVERLAP_MIN * (count - 1) < extent)
        count++;
    return count;
}

static int configured_tile_pixels(int pixel_height, int pixel_width) {
    int32_t value = h3_dev_get()->dev_vae_tile_pixels;
    if (value >= TILE_PIXELS && value <= 512 &&
        value % SPATIAL_RATIO == 0)
        return (int)value;
    int best = TILE_PIXELS;
    uint64_t best_score = UINT64_MAX;
    for (int pixels = TILE_PIXELS; pixels <= 320;
         pixels += SPATIAL_RATIO) {
        uint64_t tiles = (uint64_t)tile_count_for_extent(pixel_height, pixels) *
            (uint64_t)tile_count_for_extent(pixel_width, pixels);
        /* The resident VAE is dominated by linears and activation traffic;
         * measured tile cost follows area more closely than cubic sequence
         * growth at these shapes. Attention is still included in each tile. */
        uint64_t score = tiles * (uint64_t)pixels * (uint64_t)pixels;
        if (score < best_score) {
            best = pixels;
            best_score = score;
        }
    }
    return best;
}

static int tile_axis_build(int extent, int tile_pixels, tile_axis *axis,
                           char *error,
                           size_t error_size) {
    memset(axis, 0, sizeof(*axis));
    if (extent < 1 || extent % SPATIAL_RATIO) {
        fail(error, error_size, "video vae tile extent must be a multiple of %d",
             SPATIAL_RATIO);
        return 0;
    }
    if (extent <= tile_pixels) {
        axis->count = 1;
        axis->length = extent;
        axis->starts = calloc(1, sizeof(*axis->starts));
        if (!axis->starts) {
            fail(error, error_size, "out of memory constructing vae tile plan");
            return 0;
        }
        return 1;
    }
    int count = tile_count_for_extent(extent, tile_pixels);
    axis->starts = calloc((size_t)count, sizeof(*axis->starts));
    axis->overlaps = malloc((size_t)(count - 1) * sizeof(*axis->overlaps));
    if (!axis->starts || !axis->overlaps) {
        tile_axis_free(axis);
        fail(error, error_size, "out of memory constructing vae tile plan");
        return 0;
    }
    for (int index = 0; index < count - 1; index++)
        axis->overlaps[index] = TILE_OVERLAP_MIN;
    int remaining = tile_pixels * count - TILE_OVERLAP_MIN * (count - 1) -
                    extent;
    for (int unit = 0; unit < remaining / SPATIAL_RATIO; unit++)
        axis->overlaps[unit % (count - 1)] += SPATIAL_RATIO;
    for (int index = 1; index < count; index++)
        axis->starts[index] = axis->starts[index - 1] + tile_pixels -
                              axis->overlaps[index - 1];
    axis->count = count;
    axis->length = tile_pixels;
    return 1;
}

static h3_gpu_tensor *extract_latent_tile(h3_video_vae_decoder* decoder,
                                  h3_gpu_tensor *latent,
                                  int full_t, int full_h, int full_w,
                                  int start_t, int start_y, int start_x,
                                  int tile_t, int tile_h, int tile_w,
                                  char *error, size_t error_size) {
    size_t count = (size_t)LATENT_CHANNELS * (size_t)tile_t *
                   (size_t)tile_h * (size_t)tile_w;
    h3_gpu_dtype dtype = h3_gpu_tensor_dtype(latent);
    h3_gpu_tensor *tile = h3_gpu_tensor_new(decoder->vae.gpu, count, dtype);
    if (!tile) {
        fail(error, error_size, "out of memory extracting video vae tile");
        return NULL;
    }
    // TODO: Move to gpu
    float *latent_buffer = h3_gpu_tensor_buffer(latent);
    float *tile_buffer = h3_gpu_tensor_buffer(tile);
    for (int channel = 0; channel < LATENT_CHANNELS; channel++)
        for (int time = 0; time < tile_t; time++)
            for (int y = 0; y < tile_h; y++) {
                size_t source = (((size_t)channel * (size_t)full_t +
                    (size_t)(start_t + time)) * (size_t)full_h +
                    (size_t)(start_y + y)) * (size_t)full_w +
                    (size_t)start_x;
                size_t destination = (((size_t)channel * (size_t)tile_t +
                    (size_t)time) * (size_t)tile_h + (size_t)y) *
                    (size_t)tile_w;
                memcpy(tile_buffer + destination, latent_buffer + source,
                       (size_t)tile_w * sizeof(*tile_buffer));
            }
    return tile;
}

static int stitch_tiles(float **tiles, const tile_axis *y_axis,
                        const tile_axis *x_axis, int frame_count,
                        h3_video_frames *output,
                        char *error, size_t error_size) {
    int full_h = y_axis->starts[y_axis->count - 1] + y_axis->length;
    int full_w = x_axis->starts[x_axis->count - 1] + x_axis->length;
    size_t count = (size_t)frame_count * (size_t)full_h *
                   (size_t)full_w * 3;
    float *rgb = malloc(count * sizeof(*rgb));
    if (!rgb) {
        fail(error, error_size, "out of memory stitching video vae tiles");
        return 0;
    }
    for (int tile_y = 0; tile_y < y_axis->count; tile_y++)
        for (int tile_x = 0; tile_x < x_axis->count; tile_x++) {
            int index = tile_y * x_axis->count + tile_x;
            const float *current = tiles[index];
            const float *above = tile_y ? tiles[index - x_axis->count] : NULL;
            const float *left = tile_x ? tiles[index - 1] : NULL;
            int overlap_y = tile_y ? y_axis->overlaps[tile_y - 1] : 0;
            int overlap_x = tile_x ? x_axis->overlaps[tile_x - 1] : 0;
            int keep_h = y_axis->length -
                (tile_y + 1 < y_axis->count ? y_axis->overlaps[tile_y] : 0);
            int keep_w = x_axis->length -
                (tile_x + 1 < x_axis->count ? x_axis->overlaps[tile_x] : 0);
            for (int frame = 0; frame < frame_count; frame++)
                for (int y = 0; y < keep_h; y++)
                    for (int x = 0; x < keep_w; x++)
                        for (int channel = 0; channel < 3; channel++) {
                            size_t local = (((size_t)frame *
                                (size_t)y_axis->length + (size_t)y) *
                                (size_t)x_axis->length + (size_t)x) * 3 +
                                (size_t)channel;
                            float value = current[local];
                            if (above && y < overlap_y) {
                                size_t top = (((size_t)frame *
                                    (size_t)y_axis->length +
                                    (size_t)(y_axis->length - overlap_y + y)) *
                                    (size_t)x_axis->length + (size_t)x) * 3 +
                                    (size_t)channel;
                                float alpha = (float)y / (float)overlap_y;
                                value = above[top] * (1.0f - alpha) +
                                        value * alpha;
                            }
                            if (left && x < overlap_x) {
                                size_t prior = (((size_t)frame *
                                    (size_t)y_axis->length + (size_t)y) *
                                    (size_t)x_axis->length +
                                    (size_t)(x_axis->length - overlap_x + x)) *
                                    3 + (size_t)channel;
                                float alpha = (float)x / (float)overlap_x;
                                value = left[prior] * (1.0f - alpha) +
                                        value * alpha;
                            }
                            size_t destination = (((size_t)frame *
                                (size_t)full_h +
                                (size_t)(y_axis->starts[tile_y] + y)) *
                                (size_t)full_w +
                                (size_t)(x_axis->starts[tile_x] + x)) * 3 +
                                (size_t)channel;
                            rgb[destination] = value;
                        }
        }
    output->frames = frame_count;
    output->height = full_h;
    output->width = full_w;
    output->rgb = rgb;
    return 1;
}

void h3_video_frames_free(h3_video_frames *frames) {
    if (!frames) return;
    free(frames->rgb);
    memset(frames, 0, sizeof(*frames));
}

// Decodes a range of consecutive frames from a chunk, given an offset and count
static int decoder_decode_chunk(h3_video_vae_decoder *decoder,
                                h3_gpu_tensor *video_latent,
                                int latent_time, int chunk,
                                int frame_offset, int frame_count,
                                h3_video_frames *output,
                                char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (error && error_size) error[0] = '\0';
    if (!decoder || !video_latent || !output || latent_time < 1 ||
        chunk < 0 || // chunk > (latent_time - CHUNK_LATENT_TIME) / 5 ||
        frame_offset < -1 || frame_count < 1 ||
        frame_offset + frame_count > FIRST_CHUNK_FRAMES) {
        fail(error, error_size, "invalid resident video vae chunk range arguments");
        return 0;
    }
    /* K7 inc 35: a short chunk (latent_time < CHUNK_LATENT_TIME — in
     * practice only latent_time = 2, the 5-frame still-image clip)
     * carries fewer than the resident 7 latent frames. prepare_input
     * edge-pads the tile to the resident geometry; the decodable
     * frames are those whose patch_t = (frame + FRAME_OFFSET) / 4
     * lands in the real tile, i.e. frame + FRAME_OFFSET <
     * 4 * tile_t, so frame_count = 4 * tile_t - FRAME_OFFSET (tile_t
     * = 2 -> 5 frames on patches 0-1: frame 0 -> patch 0 sub 3,
     * frames 1-4 -> patch 1 subs 0-3). */
    int tile_t = CHUNK_LATENT_TIME < latent_time ? CHUNK_LATENT_TIME : latent_time;
    int short_chunk = latent_time < CHUNK_LATENT_TIME;
    int tile_count = decoder->y_axis.count * decoder->x_axis.count;
    float **tiles = calloc((size_t)tile_count, sizeof(*tiles));
    if (!tiles) {
        fail(error, error_size, "out of memory retaining video vae tiles");
        return 0;
    }
    frame_count = frame_offset >= 0 ? frame_count :
        (short_chunk ? 4 * tile_t - FRAME_OFFSET : FIRST_CHUNK_FRAMES);
    int ok = 1;
    for (int tile_y = 0; tile_y < decoder->y_axis.count && ok; tile_y++)
        for (int tile_x = 0; tile_x < decoder->x_axis.count && ok; tile_x++) {
            h3_gpu_tensor *input = extract_latent_tile(
                decoder, video_latent,
                latent_time, decoder->latent_h, decoder->latent_w,
                chunk * 5,
                decoder->y_axis.starts[tile_y] / SPATIAL_RATIO,
                decoder->x_axis.starts[tile_x] / SPATIAL_RATIO,
                tile_t, decoder->vae.latent_h, decoder->vae.latent_w,
                error, error_size);
            if (!input) {
                ok = 0;
                break;
            }
            free_tensor(&decoder->vae.latent);
            ok = prepare_input(&decoder->vae, input, tile_t,
                               decoder->mean, decoder->std,
                               error, error_size) &&
                 run_resident_tile(&decoder->vae, error, error_size);
            free_tensor(&input);
            if (!ok) break;
            h3_video_frames tile;
            memset(&tile, 0, sizeof(tile));
            /* K7 inc 35: one unpack call — the resolved frame_count is
             * FIRST_CHUNK_FRAMES for a full chunk at offset -1, so the
             * old two-branch form collapses to this. */
            ok = unpack_frame_range(&decoder->vae,
                                    frame_offset >= 0 ? frame_offset : 0,
                                    frame_count, &tile,
                                    error, error_size);
            if (ok) {
                int index = tile_y * decoder->x_axis.count + tile_x;
                tiles[index] = tile.rgb;
            }
        }
    if (ok) ok = stitch_tiles(tiles, &decoder->y_axis, &decoder->x_axis,
                              frame_count, output, error, error_size);
    for (int index = 0; index < tile_count; index++) free(tiles[index]);
    free(tiles);
    if (!ok) h3_video_frames_free(output);
    return ok;
}

h3_video_vae_decoder *h3_video_vae_decoder_load(
                        const char *weight_directory,
                        const char *shader_source_path,
                        int latent_height, int latent_width,
                        h3_video_vae_progress progress, void *progress_opaque,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weight_directory || !shader_source_path || latent_height < 1 ||
        latent_width < 1 || latent_height > INT32_MAX / SPATIAL_RATIO ||
        latent_width > INT32_MAX / SPATIAL_RATIO ||
        (uint64_t)(unsigned)latent_height * (uint64_t)(unsigned)latent_width >
            UINT32_MAX) {
        fail(error, error_size, "invalid resident video vae arguments");
        return NULL;
    }
    h3_video_vae_decoder *decoder = calloc(1, sizeof(*decoder));
    if (!decoder) {
        fail(error, error_size, "out of memory creating resident video vae");
        return NULL;
    }
    vae_context *vae = &decoder->vae;
    vae->gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (!vae->gpu) goto failed;
    h3_gpu_profile_set_label(vae->gpu, "resident video vae decoder");
    /* Package 4: the bf16 resident-decoder route is the shipped
     * default on every family that has the bf16 route (dev-decoder-
     * bf16 defaults true; the flag is the f32 escape hatch) — the
     * B3 pattern. Gate-verified: the T=1 route gate (PSNR 52 dB,
     * percentile bars) plus the real-latent production-geometry spot
     * checks (1344x768 single-chunk and two-chunk blend, PSNR 54-55
     * dB). Families 7-8 dispatch the f32-widened _bf16_emu kernels;
     * family 9+ dispatches the native _bf16 twins (docs/bf16-native.md
     * rule 1 — apple9+ never runs emu ops). The decision sits after
     * GPU creation because caps are queried per instance (the encoder
     * B1 / E13 flash pattern). */
    if (vae->gpu) {
        h3_gpu_caps caps;
        h3_gpu_get_caps(vae->gpu, &caps);
        vae->dtype = h3_dev_get()->use_bf16_dec && caps.apple7
                         ? H3_GPU_BF16 : H3_GPU_F32;
    }
    vae->weights = h3_weight_store_open(weight_directory, error, error_size);
    if (!vae->weights) goto failed;
    decoder->mean = h3_gpu_tensor_new(vae->gpu, LATENT_CHANNELS, H3_GPU_F32);
    decoder->std = h3_gpu_tensor_new(vae->gpu, LATENT_CHANNELS, H3_GPU_F32);
    if (!load_latent_normalization(weight_directory,
                                   (float *)h3_gpu_tensor_buffer(decoder->mean),
                                   (float *)h3_gpu_tensor_buffer(decoder->std),
                                   error, error_size)) goto failed;
    decoder->latent_h = latent_height;
    decoder->latent_w = latent_width;
    int tile_pixels = configured_tile_pixels(latent_height * SPATIAL_RATIO,
                                             latent_width * SPATIAL_RATIO);
    if (!tile_axis_build(latent_height * SPATIAL_RATIO, tile_pixels,
                        &decoder->y_axis, error, error_size) ||
        !tile_axis_build(latent_width * SPATIAL_RATIO, tile_pixels,
                        &decoder->x_axis, error, error_size)) goto failed;
    if (h3_gpu_profile_is_enabled())
        fprintf(stderr, "h3: resident video vae tiles %dx%d at %d pixels\n",
                decoder->x_axis.count, decoder->y_axis.count, tile_pixels);
    vae->latent_h = decoder->y_axis.length / SPATIAL_RATIO;
    vae->latent_w = decoder->x_axis.length / SPATIAL_RATIO;
    vae->latent_t = CHUNK_LATENT_TIME;
    vae->output_frames = FIRST_CHUNK_FRAMES;
    vae->patches = (uint32_t)(CHUNK_LATENT_TIME * vae->latent_h *
                                vae->latent_w);
    vae->sequence = vae->patches + SUFFIX;
    if (!load_resident_weights(vae, progress, progress_opaque, error, error_size) ||
        !prepare_rope(vae, error, error_size) ||
        !allocate_activations(vae, error, error_size)) goto failed;
    return decoder;
failed:
    h3_video_vae_decoder_free(decoder);
    return NULL;
}

// Decode N frames from the middle chunk of the given latent
int h3_video_vae_decoder_preview(h3_video_vae_decoder *decoder,
        h3_gpu_tensor *video_latent, int latent_time,
        int frame_count,
        h3_video_frames *output, int *output_frame_index,
        char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (error && error_size) error[0] = '\0';
    if (!decoder || !video_latent || !output || !output_frame_index ||
        latent_time < CHUNK_LATENT_TIME || (latent_time - 2) % 5 ||
        frame_count < 1) {
        fail(error, error_size, "invalid video vae decode range arguments");
        return 0;
    }
    int chunks = (latent_time - 2) / 5;
    int chunk = chunks / 2;                           // middle chunk
    int local_start = FIRST_CHUNK_FRAMES / 2;         // middle frame as offset
    int output_frames = chunks * 17 + 5;
    int global_start = chunk * 17 + local_start;
    int ok = 1;
    if (global_start + frame_count > output_frames)
        frame_count = output_frames - global_start;   // clamp to video length
    if (local_start + frame_count > FIRST_CHUNK_FRAMES)
        frame_count = FIRST_CHUNK_FRAMES - local_start; // clamp to chunk bounds
    ok = decoder_decode_chunk(decoder, video_latent,
                                latent_time, chunk,
                                local_start, frame_count,
                                output,
                                error, error_size);
    if (ok) *output_frame_index = global_start;
    return ok;
}

int h3_video_vae_decoder_decode(h3_video_vae_decoder *decoder,
                        h3_gpu_tensor *video_latent, int latent_time,
                        h3_video_frames *output,
                        char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (error && error_size) error[0] = '\0';
    if (!decoder || !video_latent || !output || latent_time < 2 ||
        (latent_time - 2) % 5) {
        fail(error, error_size, "invalid resident video vae decode arguments");
        return 0;
    }
    int chunks = (latent_time - 2) / 5;
    int output_frames = chunks * 17 + 5;
    int pixel_h = decoder->latent_h * SPATIAL_RATIO;
    int pixel_w = decoder->latent_w * SPATIAL_RATIO;
    size_t frame_elements = (size_t)pixel_h * (size_t)pixel_w * 3;
    size_t output_elements = (size_t)output_frames * frame_elements;
    float *final_rgb = malloc(output_elements * sizeof(*final_rgb));
    float *temporal_overlap = malloc(5 * frame_elements *
                                     sizeof(*temporal_overlap));
    if (!final_rgb || !temporal_overlap) {
        free(final_rgb);
        free(temporal_overlap);
        fail(error, error_size, "out of memory retaining decoded video frames");
        return 0;
    }
    h3_gpu_tensor_transfer(decoder->vae.gpu, video_latent);
    int ok = 1;
    /* K7 inc 35: latent_time = 2 (the 5-frame still-image clip) is a
     * single short chunk — the decoded frames all go to the output,
     * with no 17/5 split and no temporal-overlap blend. The convention
     * (edge-padded tile, 7-position RoPE, frames 0-4 on patches 0-1)
     * is the one the retired non-resident "two-token diagnostic" path
     * used; see prepare_input. */
    int short_chunk = latent_time < CHUNK_LATENT_TIME;
    chunks = chunks ? chunks : 1;
    for (int chunk = 0; chunk < chunks && ok; chunk++) {
        h3_video_frames decoded;
        memset(&decoded, 0, sizeof(decoded));
        ok = decoder_decode_chunk(decoder, video_latent, latent_time,
                                  chunk, -1, 1, &decoded, error, error_size);
        if (!ok) break;
        if (chunk) for (int frame = 0; frame < 5; frame++) {
            float alpha = (float)frame / 5.0f;
            size_t base = (size_t)frame * frame_elements;
            for (size_t index = 0; index < frame_elements; index++)
                decoded.rgb[base + index] = temporal_overlap[base + index] *
                    (1.0f - alpha) + decoded.rgb[base + index] * alpha;
        }
        if (short_chunk) {
            memcpy(final_rgb, decoded.rgb,
                   (size_t)output_frames * frame_elements *
                       sizeof(*final_rgb));
        } else {
            memcpy(final_rgb + (size_t)chunk * 17 * frame_elements,
                   decoded.rgb, 17 * frame_elements * sizeof(*final_rgb));
            memcpy(temporal_overlap, decoded.rgb + 17 * frame_elements,
                   5 * frame_elements * sizeof(*temporal_overlap));
        }
        h3_video_frames_free(&decoded);
    }
    if (ok && !short_chunk) {
        memcpy(final_rgb + (size_t)chunks * 17 * frame_elements,
               temporal_overlap, 5 * frame_elements * sizeof(*final_rgb));
    }
    if (ok) {
        output->frames = output_frames;
        output->height = pixel_h;
        output->width = pixel_w;
        output->rgb = final_rgb;
        final_rgb = NULL;
        ok = h3_gpu_get_stats(decoder->vae.gpu, &output->gpu_stats);
    }
    free(final_rgb);
    free(temporal_overlap);
    if (!ok) h3_video_frames_free(output);
    return ok;
}

void h3_video_vae_decoder_free(h3_video_vae_decoder *decoder) {
    if (!decoder) return;
    free_vae(&decoder->vae);
    h3_gpu_tensor_free(decoder->mean);
    h3_gpu_tensor_free(decoder->std);
    tile_axis_free(&decoder->y_axis);
    tile_axis_free(&decoder->x_axis);
    free(decoder);
}

/*
static int decode_chunked(const char *weight_directory,
                          const char *shader_source_path,
                          h3_gpu_tensor *video_latent, int latent_time,
                          int latent_height, int latent_width,
                          h3_gpu_tensor *mean, h3_gpu_tensor *std,
                          int tile_pixels,
                          h3_video_vae_progress progress, void *progress_opaque,
                          h3_video_frames *output, char *error,
                          size_t error_size) {
    tile_axis y_axis, x_axis;
    memset(&y_axis, 0, sizeof(y_axis));
    memset(&x_axis, 0, sizeof(x_axis));
    int ok = tile_axis_build(latent_height * SPATIAL_RATIO, tile_pixels,
                             &y_axis,
                             error, error_size) &&
             tile_axis_build(latent_width * SPATIAL_RATIO, tile_pixels,
                             &x_axis,
                             error, error_size);
    if (!ok) {
        tile_axis_free(&y_axis); tile_axis_free(&x_axis);
        return 0;
    }
    if (h3_gpu_profile_is_enabled())
        fprintf(stderr, "h3: video vae tiles %dx%d at %d pixels\n",
                x_axis.count, y_axis.count, tile_pixels);
    vae_context vae;
    memset(&vae, 0, sizeof(vae));
    vae.latent_h = y_axis.length / SPATIAL_RATIO;
    vae.latent_w = x_axis.length / SPATIAL_RATIO;
    vae.latent_t = CHUNK_LATENT_TIME;
    vae.output_frames = FIRST_CHUNK_FRAMES;
    vae.patches = (uint32_t)(CHUNK_LATENT_TIME * vae.latent_h * vae.latent_w);
    vae.sequence = vae.patches + SUFFIX;
    vae.weights = h3_weight_store_open(weight_directory, error, error_size);
    if (vae.weights)
        vae.gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (vae.gpu)
        h3_gpu_profile_set_label(vae.gpu, "video vae decoder");
    ok = vae.weights && vae.gpu &&
         load_resident_weights(&vae, progress, progress_opaque,
                               error, error_size) &&
         prepare_rope(&vae, error, error_size) &&
         allocate_activations(&vae, error, error_size);
    int tile_count = y_axis.count * x_axis.count;
    int chunks = (latent_time - 2) / 5;
    int output_frames = chunks * 17 + 5;
    int pixel_h = latent_height * SPATIAL_RATIO;
    int pixel_w = latent_width * SPATIAL_RATIO;
    size_t frame_elements = (size_t)pixel_h * (size_t)pixel_w * 3;
    size_t output_elements = (size_t)output_frames * frame_elements;
    float *final_rgb = ok ? malloc(output_elements * sizeof(*final_rgb)) : NULL;
    float *temporal_overlap = ok ? malloc(5 * frame_elements *
                                          sizeof(*temporal_overlap)) : NULL;
    if (ok && (!final_rgb || !temporal_overlap)) {
        fail(error, error_size, "out of memory retaining decoded video frames");
        ok = 0;
    }
    for (int chunk = 0; chunk < chunks && ok; chunk++) {
        float **tiles = calloc((size_t)tile_count, sizeof(*tiles));
        if (!tiles) {
            fail(error, error_size, "out of memory retaining video vae tiles");
            ok = 0;
            break;
        }
        for (int tile_y = 0; tile_y < y_axis.count && ok; tile_y++)
            for (int tile_x = 0; tile_x < x_axis.count && ok; tile_x++) {
                float *input = extract_latent_tile(normalized_latent,
                    latent_time, latent_height, latent_width, chunk * 5,
                    y_axis.starts[tile_y] / SPATIAL_RATIO,
                    x_axis.starts[tile_x] / SPATIAL_RATIO,
                    CHUNK_LATENT_TIME, vae.latent_h, vae.latent_w,
                    error, error_size);
                if (!input) {
                    ok = 0;
                    break;
                }
                free_tensor(&vae.latent);
                ok = prepare_input(&vae, input, mean, std,
                                   error, error_size) &&
                     run_resident_tile(&vae, error, error_size);
                free(input);
                if (!ok) break;
                h3_video_frames tile;
                memset(&tile, 0, sizeof(tile));
                ok = unpack_frames(&vae, &tile, error, error_size);
                if (ok) {
                    int index = tile_y * x_axis.count + tile_x;
                    tiles[index] = tile.rgb;
                }
            }
        h3_video_frames decoded;
        memset(&decoded, 0, sizeof(decoded));
        if (ok) ok = stitch_tiles(tiles, &y_axis, &x_axis,
                                  FIRST_CHUNK_FRAMES, &decoded,
                                  error, error_size);
        for (int index = 0; index < tile_count; index++) free(tiles[index]);
        free(tiles);
        if (!ok) {
            h3_video_frames_free(&decoded);
            break;
        }
        if (chunk) for (int frame = 0; frame < 5; frame++) {
            float alpha = (float)frame / 5.0f;
            size_t base = (size_t)frame * frame_elements;
            for (size_t index = 0; index < frame_elements; index++)
                decoded.rgb[base + index] = temporal_overlap[base + index] *
                    (1.0f - alpha) + decoded.rgb[base + index] * alpha;
        }
        memcpy(final_rgb + (size_t)chunk * 17 * frame_elements,
               decoded.rgb, 17 * frame_elements * sizeof(*final_rgb));
        memcpy(temporal_overlap, decoded.rgb + 17 * frame_elements,
               5 * frame_elements * sizeof(*temporal_overlap));
        h3_video_frames_free(&decoded);
    }
    if (ok) {
        memcpy(final_rgb + (size_t)chunks * 17 * frame_elements,
               temporal_overlap, 5 * frame_elements * sizeof(*final_rgb));
        output->frames = output_frames;
        output->height = pixel_h;
        output->width = pixel_w;
        output->rgb = final_rgb;
        final_rgb = NULL;
        ok = h3_gpu_get_stats(vae.gpu, &output->gpu_stats);
    }
    free(final_rgb);
    free(temporal_overlap);
    free_vae(&vae);
    tile_axis_free(&y_axis); tile_axis_free(&x_axis);
    return ok;
}
*/

/*
int h3_video_vae_decode(const char *weight_directory,
                        const char *shader_source_path,
                        h3_gpu_tensor *video_latent, int latent_time,
                        int latent_height, int latent_width,
                        h3_video_vae_progress progress, void *progress_opaque,
                        h3_video_frames *output,
                        char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (error && error_size) error[0] = '\0';
    if (!weight_directory || !shader_source_path || !video_latent ||
        !output || latent_time < 2 ||
        (latent_time != 2 && (latent_time < CHUNK_LATENT_TIME ||
                              (latent_time - 2) % 5)) ||
        latent_height < 1 || latent_width < 1 ||
        (uint64_t)(unsigned)latent_height * (uint64_t)(unsigned)latent_width >
            UINT32_MAX ||
        (uint32_t)(latent_height * latent_width) >
            (UINT32_MAX - SUFFIX) / CHUNK_LATENT_TIME) {
        fail(error, error_size, "invalid first-chunk video vae arguments");
        return 0;
    }
    vae_context vae;
    memset(&vae, 0, sizeof(vae));
    vae.latent_h = latent_height;
    vae.latent_w = latent_width;
    vae.latent_t = latent_time;
    vae.output_frames = latent_time == 2 ? 5 : FIRST_CHUNK_FRAMES;
    vae.patches = (uint32_t)(CHUNK_LATENT_TIME * latent_height * latent_width);
    vae.sequence = vae.patches + SUFFIX;
    vae.gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (!vae.gpu) return 0;
    h3_gpu_profile_set_label(vae.gpu, "video vae decoder");
    h3_gpu_tensor_transfer(vae.gpu, video_latent);
    vae.weights = h3_weight_store_open(weight_directory, error, error_size);
    if (!vae.weights) return 0;
    h3_gpu_tensor *mean = h3_gpu_tensor_new(vae.gpu, LATENT_CHANNELS, H3_GPU_F32);
    h3_gpu_tensor *std = h3_gpu_tensor_new(vae.gpu, LATENT_CHANNELS, H3_GPU_F32);
    if (!load_latent_normalization(weight_directory,
                                   (float *)h3_gpu_tensor_buffer(mean),
                                   (float *)h3_gpu_tensor_buffer(std),
                                   error, error_size)) return 0;
    int tile_pixels = configured_tile_pixels(
        latent_height * SPATIAL_RATIO, latent_width * SPATIAL_RATIO);
    // Allow short video output for debugging
    //if (latent_time == 2 &&
    //    (latent_height > TILE_PIXELS / SPATIAL_RATIO ||
    //     latent_width > TILE_PIXELS / SPATIAL_RATIO)) {
    //    fail(error, error_size,
    //         "the two-token diagnostic vae path supports one spatial tile");
    //    return 0;
    //    }
    if (latent_time > CHUNK_LATENT_TIME ||
        latent_height > tile_pixels / SPATIAL_RATIO ||
        latent_width > tile_pixels / SPATIAL_RATIO) {
        int ok = decode_chunked(weight_directory, shader_source_path,
                                video_latent, latent_time, latent_height,
                                latent_width, mean, std,
                                tile_pixels, progress,
                                progress_opaque, output, error, error_size);
        if (!ok) h3_video_frames_free(output);
        return ok;
    }
    int ok = load_input_weights(&vae, error, error_size) &&
             prepare_input(&vae, video_latent, mean, std, error, error_size) &&
             prepare_rope(&vae, error, error_size) &&
             allocate_activations(&vae, error, error_size) &&
             run_decoder(&vae, progress, progress_opaque, error, error_size) &&
             unpack_frames(&vae, output, error, error_size);
    if (!ok) h3_video_frames_free(output);
    free_vae(&vae);
    return ok;
}
*/
