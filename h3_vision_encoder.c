#include "h3_vision_encoder.h"

#include "h3_dev.h"
#include "h3_host.h"
#include "h3_weights.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    PATCH = 16,
    TEMPORAL_PATCH = 2,
    MERGE = 2,
    PATCH_DIM = 3 * TEMPORAL_PATCH * PATCH * PATCH,
    POSITION_SIDE = 48,
    POSITION_COUNT = POSITION_SIDE * POSITION_SIDE
};

/* K7 inc 36: the vision tower spec is per-encoder. The 4b/8b/32b
 * checkpoints each ship their own tower in <weight_directory>/config.json
 * under "vision_config": depth, hidden, heads, intermediate, merger
 * output width, and the three deepstack taps (4b: 24 layers, hidden
 * 1024, head_dim 64, intermediate 4096, out 2560, taps 5/11/17; 8b and
 * 32b: 27 layers, hidden 1152, head_dim 72, intermediate 4304, out
 * 4096/5120, taps 8/16/24). The merger output width is the encoder's
 * LLM hidden — the text encoder's adapter lifts 4b/8b spans (and the
 * 32b spans, already at 5120) to the DiT width downstream — so it is
 * never a fixed constant here. Every width that used to be an enum
 * constant lives in vision_geometry, cross-checked against the loaded
 * weight shapes at the point of use. */
typedef struct {
    int depth;
    int hidden;
    int heads;
    int head_dim;      /* hidden / heads */
    int rope_half;     /* head_dim / 2 */
    int intermediate;
    int merge_dim;     /* hidden * MERGE * MERGE */
    int output_width;  /* merger fc2 N == encoder LLM hidden */
    int deepstack[H3_VISION_DEEPSTACKS];
} vision_geometry;

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int json_int(const char *json, const char *key, int *value,
                    char *error, size_t error_size) {
    char pattern[64];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *cursor = strstr(json, pattern);
    if (!cursor || !(cursor = strchr(cursor + strlen(pattern), ':'))) {
        fail(error, error_size, "vision config is missing %s", key);
        return 0;
    }
    cursor++;
    errno = 0;
    char *end = NULL;
    long parsed = strtol(cursor, &end, 10);
    if (errno || end == cursor || parsed < INT_MIN || parsed > INT_MAX) {
        fail(error, error_size, "vision config has malformed %s", key);
        return 0;
    }
    *value = (int)parsed;
    return 1;
}

static int json_int_array(const char *json, const char *key, int *values,
                          size_t count, char *error, size_t error_size) {
    char pattern[64];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *cursor = strstr(json, pattern);
    if (!cursor || !(cursor = strchr(cursor + strlen(pattern), ':')) ||
        !(cursor = strchr(cursor, '['))) {
        fail(error, error_size, "vision config is missing %s", key);
        return 0;
    }
    cursor++;
    for (size_t index = 0; index < count; index++) {
        while (*cursor == ' ' || *cursor == '\n' || *cursor == '\r' ||
               *cursor == '\t') cursor++;
        errno = 0;
        char *end = NULL;
        long value = strtol(cursor, &end, 10);
        if (errno || end == cursor || value < INT_MIN || value > INT_MAX) {
            fail(error, error_size, "vision config has malformed %s", key);
            return 0;
        }
        values[index] = (int)value;
        cursor = end;
        while (*cursor == ' ' || *cursor == '\n' || *cursor == '\r' ||
               *cursor == '\t') cursor++;
        if (index + 1 < count) {
            if (*cursor != ',') {
                fail(error, error_size, "vision config has malformed %s", key);
                return 0;
            }
            cursor++;
        }
    }
    return 1;
}

/* The "vision_config" object body, as a malloc'd NUL-terminated slice.
 * Keys are parsed against the slice only — hidden_size/num_heads and
 * friends also live in the text_config object, so a whole-file search
 * would bind the wrong tower. */
static char *json_object_slice(const char *json, const char *key,
                               char *error, size_t error_size) {
    char pattern[64];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *cursor = strstr(json, pattern);
    if (!cursor || !(cursor = strchr(cursor + strlen(pattern), '{'))) {
        fail(error, error_size, "vision config is missing %s", key);
        return NULL;
    }
    int depth = 0;
    int in_string = 0;
    char quote = 0;
    const char *start = cursor;
    const char *end = NULL;
    for (; *cursor; cursor++) {
        if (in_string) {
            if (*cursor == '\\') { cursor++; continue; }
            if (*cursor == quote) in_string = 0;
            continue;
        }
        if (*cursor == '"') { in_string = 1; quote = *cursor; continue; }
        if (*cursor == '{') depth++;
        else if (*cursor == '}') {
            depth--;
            if (!depth) { end = cursor + 1; break; }
        }
    }
    if (!end) {
        fail(error, error_size, "vision config has malformed %s", key);
        return NULL;
    }
    size_t length = (size_t)(end - start);
    char *slice = malloc(length + 1);
    if (!slice) {
        fail(error, error_size, "out of memory reading vision config");
        return NULL;
    }
    memcpy(slice, start, length);
    slice[length] = 0;
    return slice;
}

static int load_vision_geometry(const char *weight_directory,
                                vision_geometry *geom,
                                char *error, size_t error_size) {
    const char *path = h3_path_join(weight_directory, "config.json");
    FILE *file = path ? fopen(path, "rb") : NULL;
    if (!file) {
        fail(error, error_size, "cannot open vision config %s",
             path ? path : weight_directory);
        return 0;
    }
    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    fseek(file, 0, SEEK_SET);
    char *json = size >= 0 ? malloc((size_t)size + 1) : NULL;
    int ok = json && fread(json, 1, (size_t)size, file) == (size_t)size;
    if (ok) {
        json[size] = 0;
        char *slice = json_object_slice(json, "vision_config", error,
                                        error_size);
        ok = slice &&
             json_int(slice, "depth", &geom->depth, error, error_size) &&
             json_int(slice, "hidden_size", &geom->hidden, error,
                      error_size) &&
             json_int(slice, "num_heads", &geom->heads, error, error_size) &&
             json_int(slice, "intermediate_size", &geom->intermediate, error,
                      error_size) &&
             json_int(slice, "out_hidden_size", &geom->output_width, error,
                      error_size) &&
             json_int_array(slice, "deepstack_visual_indexes",
                            geom->deepstack, H3_VISION_DEEPSTACKS, error,
                            error_size);
        free(slice);
    } else {
        fail(error, error_size, "cannot read vision config %s", path);
    }
    fclose(file);
    free(json);
    if (!ok) return 0;
    if (geom->depth < 1 || geom->hidden < 1 || geom->heads < 1 ||
        geom->intermediate < 1 || geom->output_width < 1 ||
        geom->hidden % geom->heads) {
        fail(error, error_size,
             "invalid vision tower config (depth %d, hidden %d, heads %d, "
             "intermediate %d, out %d)",
             geom->depth, geom->hidden, geom->heads, geom->intermediate,
             geom->output_width);
        return 0;
    }
    geom->head_dim = geom->hidden / geom->heads;
    if (geom->head_dim % 2) {
        fail(error, error_size,
             "vision head_dim %d is odd (the RoPE pair split needs even)",
             geom->head_dim);
        return 0;
    }
    geom->rope_half = geom->head_dim / 2;
    geom->merge_dim = geom->hidden * MERGE * MERGE;
    for (int index = 0; index < (int)H3_VISION_DEEPSTACKS; index++)
        if (geom->deepstack[index] < 0 || geom->deepstack[index] >= geom->depth) {
            fail(error, error_size,
                 "vision deepstack tap %d is outside the %d-layer tower",
                 geom->deepstack[index], geom->depth);
            return 0;
        }
    return 1;
}

typedef struct {
    h3_gpu_tensor *norm1_w;
    h3_gpu_tensor *norm1_b;
    h3_gpu_tensor *qkv_w;
    h3_gpu_tensor *qkv_b;
    h3_gpu_tensor *out_w;
    h3_gpu_tensor *out_b;
    h3_gpu_tensor *norm2_w;
    h3_gpu_tensor *norm2_b;
    h3_gpu_tensor *fc1_w;
    h3_gpu_tensor *fc1_b;
    h3_gpu_tensor *fc2_w;
    h3_gpu_tensor *fc2_b;
} vision_block_weights;

static uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float bf16_to_f32(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static void free_tensor(h3_gpu_tensor **tensor) {
    h3_gpu_tensor_free(*tensor);
    *tensor = NULL;
}

static void debug_tensor(const char *label, const h3_gpu_tensor *tensor,
                         size_t elements) {
    if (!h3_dev_get()->dev_debug_vision || !tensor) return;
    uint16_t *values = malloc(elements * sizeof(*values));
    if (!values || !h3_gpu_tensor_read(tensor, values, elements)) {
        free(values);
        fprintf(stderr, "h3 vision debug %-24s unreadable\n", label);
        return;
    }
    size_t nonfinite = 0;
    float minimum = INFINITY, maximum = -INFINITY;
    for (size_t index = 0; index < elements; index++) {
        float value = bf16_to_f32(values[index]);
        if (!isfinite(value)) nonfinite++;
        else {
            if (value < minimum) minimum = value;
            if (value > maximum) maximum = value;
        }
    }
    fprintf(stderr, "h3 vision debug %-24s min %g max %g nonfinite %zu\n",
            label, minimum, maximum, nonfinite);
    free(values);
}

static h3_gpu_tensor *load(const h3_weight_store *weights, h3_gpu *gpu,
                          const char *name,
                          char *error, size_t error_size) {
    return h3_weight_load(weights, gpu, name, error, error_size);
}

static int gpu_op(h3_gpu *gpu, int ok, const char *operation,
                  char *error, size_t error_size) {
    if (ok) return 1;
    fail(error, error_size, "%s: %s", operation, h3_gpu_error(gpu));
    return 0;
}

static int debug_sync(h3_gpu *gpu, const char *label,
                      const h3_gpu_tensor *tensor, size_t elements,
                      char *error, size_t error_size) {
    if (!h3_dev_get()->dev_debug_vision_steps) return 1;
    if (!gpu_op(gpu, h3_gpu_submit(gpu), "submit vision debug step",
                error, error_size)) return 0;
    debug_tensor(label, tensor, elements);
    return gpu_op(gpu, h3_gpu_begin(gpu), "resume vision debug step",
                  error, error_size);
}

static int prepare_patch_rows(const float *pixels, int frames,
                              int height, int width, uint16_t *rows) {
    int grid_h = height / PATCH;
    int grid_w = width / PATCH;
    size_t output = 0;
    for (int block_h = 0; block_h < grid_h / MERGE; block_h++)
        for (int block_w = 0; block_w < grid_w / MERGE; block_w++)
            for (int inner_h = 0; inner_h < MERGE; inner_h++)
                for (int inner_w = 0; inner_w < MERGE; inner_w++)
                    for (int channel = 0; channel < 3; channel++)
                        for (int temporal = 0; temporal < TEMPORAL_PATCH;
                             temporal++)
                            for (int patch_h = 0; patch_h < PATCH; patch_h++)
                                for (int patch_w = 0; patch_w < PATCH; patch_w++) {
                                    int frame = frames == 1 ? 0 : temporal;
                                    int y = (block_h * MERGE + inner_h) * PATCH +
                                            patch_h;
                                    int x = (block_w * MERGE + inner_w) * PATCH +
                                            patch_w;
                                    size_t input = (((size_t)frame * 3u +
                                        (size_t)channel) * (size_t)height +
                                        (size_t)y) * (size_t)width + (size_t)x;
                                    rows[output++] = f32_to_bf16(
                                        pixels[input] * 2.0f - 1.0f);
                                }
    return output == (size_t)grid_h * (size_t)grid_w * PATCH_DIM;
}

static int prepare_position_rows(const uint16_t *table, int hidden,
                                 int grid_h, int grid_w, uint16_t *rows) {
    size_t output_row = 0;
    for (int block_h = 0; block_h < grid_h / MERGE; block_h++) {
        for (int block_w = 0; block_w < grid_w / MERGE; block_w++) {
            for (int inner_h = 0; inner_h < MERGE; inner_h++) {
                for (int inner_w = 0; inner_w < MERGE; inner_w++) {
                    int row = block_h * MERGE + inner_h;
                    int column = block_w * MERGE + inner_w;
                    double hv = (double)row * (POSITION_SIDE - 1) /
                                (double)(grid_h - 1);
                    double wv = (double)column * (POSITION_SIDE - 1) /
                                (double)(grid_w - 1);
                    int h0 = (int)hv;
                    int w0 = (int)wv;
                    int h1 = h0 + 1 < POSITION_SIDE ? h0 + 1 : h0;
                    int w1 = w0 + 1 < POSITION_SIDE ? w0 + 1 : w0;
                    float dh = (float)(hv - h0);
                    float dw = (float)(wv - w0);
                    float coefficients[] = {
                        (1.0f - dh) * (1.0f - dw),
                        (1.0f - dh) * dw,
                        dh * (1.0f - dw),
                        dh * dw
                    };
                    int indices[] = {
                        h0 * POSITION_SIDE + w0,
                        h0 * POSITION_SIDE + w1,
                        h1 * POSITION_SIDE + w0,
                        h1 * POSITION_SIDE + w1
                    };
                    for (int channel = 0; channel < hidden; channel++) {
                        float sum = 0.0f;
                        for (int corner = 0; corner < 4; corner++) {
                            float coefficient = bf16_to_f32(
                                f32_to_bf16(coefficients[corner]));
                            float term = bf16_to_f32(
                                table[(size_t)indices[corner] * hidden +
                                      (size_t)channel]) * coefficient;
                            sum += bf16_to_f32(f32_to_bf16(term));
                        }
                        rows[output_row * hidden + (size_t)channel] =
                            f32_to_bf16(sum);
                    }
                    output_row++;
                }
            }
        }
    }
    return output_row == (size_t)grid_h * (size_t)grid_w;
}

static void prepare_rope(int grid_h, int grid_w, int rope_half,
                         uint16_t *cosines, uint16_t *sines) {
    size_t row = 0;
    for (int block_h = 0; block_h < grid_h / MERGE; block_h++)
        for (int block_w = 0; block_w < grid_w / MERGE; block_w++)
            for (int inner_h = 0; inner_h < MERGE; inner_h++)
                for (int inner_w = 0; inner_w < MERGE; inner_w++) {
                    float positions[] = {(float)(block_h * MERGE + inner_h),
                                         (float)(block_w * MERGE + inner_w)};
                    for (int axis = 0; axis < 2; axis++) {
                        for (int index = 0; index < rope_half / 2;
                             index++) {
                            float inverse = powf(10000.0f,
                                -(float)(index * 2) /
                                (float)rope_half);
                            float angle = positions[axis] * inverse;
                            size_t offset = row * rope_half +
                                (size_t)axis * (rope_half / 2) +
                                (size_t)index;
                            cosines[offset] = f32_to_bf16(cosf(angle));
                            sines[offset] = f32_to_bf16(sinf(angle));
                        }
                    }
                    row++;
                }
}

static void free_block_weights(vision_block_weights *weights) {
#define FREE(field) free_tensor(&weights->field)
    FREE(norm1_w); FREE(norm1_b); FREE(qkv_w); FREE(qkv_b);
    FREE(out_w); FREE(out_b); FREE(norm2_w); FREE(norm2_b);
    FREE(fc1_w); FREE(fc1_b); FREE(fc2_w); FREE(fc2_b);
#undef FREE
}

static int load_block_weights(const h3_weight_store *store, h3_gpu *gpu,
                              int layer, vision_block_weights *weights,
                              char *error, size_t error_size) {
    memset(weights, 0, sizeof(*weights));
    char prefix[96], name[160];
    snprintf(prefix, sizeof(prefix), "model.visual.blocks.%d.", layer);
#define LOAD(field, suffix) do {                                      \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    weights->field = load(store, gpu, name, error, error_size);          \
    if (!weights->field) goto failed;                                          \
} while (0)
    LOAD(norm1_w, "norm1.weight");
    LOAD(norm1_b, "norm1.bias");
    LOAD(qkv_w, "attn.qkv.weight");
    LOAD(qkv_b, "attn.qkv.bias");
    LOAD(out_w, "attn.proj.weight");
    LOAD(out_b, "attn.proj.bias");
    LOAD(norm2_w, "norm2.weight");
    LOAD(norm2_b, "norm2.bias");
    LOAD(fc1_w, "mlp.linear_fc1.weight");
    LOAD(fc1_b, "mlp.linear_fc1.bias");
    LOAD(fc2_w, "mlp.linear_fc2.weight");
    LOAD(fc2_b, "mlp.linear_fc2.bias");
#undef LOAD
    return 1;
failed:
#undef LOAD1
#undef LOAD2
    free_block_weights(weights);
    return 0;
}

static int run_block(h3_gpu *gpu, const vision_block_weights *weights,
                     const vision_geometry *geom,
                     uint32_t rows, h3_gpu_tensor *hidden,
                     h3_gpu_tensor *norm, h3_gpu_tensor *qkv,
                     h3_gpu_tensor *query, h3_gpu_tensor *key,
                     h3_gpu_tensor *value, h3_gpu_tensor *heads,
                     h3_gpu_tensor *branch, h3_gpu_tensor *fc1,
                     h3_gpu_tensor *activated,
                     const h3_gpu_tensor *rope_cos,
                     const h3_gpu_tensor *rope_sin,
                     char *error, size_t error_size) {
    const int width = geom->hidden;
    const int intermediate = geom->intermediate;
#define OP(call, label) do {                                                   \
    if (!gpu_op(gpu, (call), label, error, error_size)) return 0;              \
} while (0)
#define SYNC(label, tensor, elements) do {                                     \
    if (!debug_sync(gpu, label, tensor, elements, error, error_size)) return 0;\
} while (0)
    OP(h3_gpu_begin(gpu), "begin Qwen vision block");
    OP(h3_gpu_layer_norm(gpu, norm, hidden, weights->norm1_w,
        weights->norm1_b, rows, width, 1e-6f),
       "Qwen vision attention norm");
    SYNC("stage attention norm", norm, (size_t)rows * width);
    OP(h3_gpu_linear(gpu, qkv, norm, weights->qkv_w, weights->qkv_b,
        rows, width, width * 3), "Qwen vision QKV");
    SYNC("stage qkv", qkv, (size_t)rows * width * 3);
    OP(h3_gpu_vision_qkv_rope(gpu, query, key, value, qkv,
        rope_cos, rope_sin, rows, geom->heads, geom->head_dim,
        geom->rope_half), "Qwen vision RoPE");
    SYNC("stage query", query, (size_t)rows * width);
    SYNC("stage key", key, (size_t)rows * width);
    SYNC("stage value", value, (size_t)rows * width);
    OP(h3_gpu_sdpa(gpu, heads, query, key, value, rows,
        geom->heads, geom->head_dim,
        1.0f / sqrtf((float)geom->head_dim)), "Qwen vision attention");
    SYNC("stage attention", heads, (size_t)rows * width);
    OP(h3_gpu_linear(gpu, branch, heads, weights->out_w, weights->out_b,
        rows, width, width), "Qwen vision attention output");
    SYNC("stage attention output", branch, (size_t)rows * width);
    OP(h3_gpu_add(gpu, hidden, hidden, branch,
        rows * width), "Qwen vision attention residual");
    SYNC("stage attention residual", hidden, (size_t)rows * width);
    OP(h3_gpu_layer_norm(gpu, norm, hidden, weights->norm2_w,
        weights->norm2_b, rows, width, 1e-6f),
       "Qwen vision MLP norm");
    SYNC("stage mlp norm", norm, (size_t)rows * width);
    OP(h3_gpu_linear(gpu, fc1, norm, weights->fc1_w, weights->fc1_b,
        rows, width, intermediate), "Qwen vision MLP input");
    SYNC("stage mlp input", fc1, (size_t)rows * intermediate);
    OP(h3_gpu_gelu(gpu, activated, fc1,
        rows * intermediate, 1), "Qwen vision GELU");
    SYNC("stage gelu", activated, (size_t)rows * intermediate);
    OP(h3_gpu_linear(gpu, branch, activated, weights->fc2_w,
        weights->fc2_b, rows, intermediate, width),
       "Qwen vision MLP output");
    SYNC("stage mlp output", branch, (size_t)rows * width);
    OP(h3_gpu_add(gpu, hidden, hidden, branch,
        rows * width), "Qwen vision MLP residual");
    OP(h3_gpu_submit(gpu), "submit Qwen vision block");
#undef SYNC
#undef OP
    return 1;
}

static h3_gpu_tensor *run_merger(const h3_weight_store *weights, h3_gpu *gpu,
                                 const h3_gpu_tensor *hidden,
                                 const vision_geometry *geom,
                                 uint32_t patch_rows, int deepstack,
                                 int merger_index,
                                 char *error, size_t error_size) {
    uint32_t rows = patch_rows / (MERGE * MERGE);
    uint32_t norm_width = deepstack ? (uint32_t)geom->merge_dim
                                    : (uint32_t)geom->hidden;
    uint32_t norm_rows = deepstack ? rows : patch_rows;
    char prefix[128], name[192];
    if (deepstack)
        snprintf(prefix, sizeof(prefix),
                 "model.visual.deepstack_merger_list.%d.", merger_index);
    else
        snprintf(prefix, sizeof(prefix), "model.visual.merger.");
#define NAME(suffix) (snprintf(name, sizeof(name), "%s%s", prefix, suffix), name)
    h3_gpu_tensor *norm_w = load(weights, gpu, NAME("norm.weight"), error, error_size);
    h3_gpu_tensor *norm_b = load(weights, gpu, NAME("norm.bias"), error, error_size);
    h3_gpu_tensor *fc1_w = load(weights, gpu, NAME("linear_fc1.weight"), error, error_size);
    h3_gpu_tensor *fc1_b = load(weights, gpu, NAME("linear_fc1.bias"), error, error_size);
    h3_gpu_tensor *fc2_w = load(weights, gpu, NAME("linear_fc2.weight"), error, error_size);
    h3_gpu_tensor *fc2_b = load(weights, gpu, NAME("linear_fc2.bias"), error, error_size);
#undef NAME
    h3_gpu_tensor *norm = h3_gpu_tensor_new(
        gpu, (size_t)patch_rows * geom->hidden, H3_GPU_BF16);
    h3_gpu_tensor *fc1 = h3_gpu_tensor_new(
        gpu, (size_t)rows * geom->merge_dim, H3_GPU_BF16);
    h3_gpu_tensor *activated = h3_gpu_tensor_new(
        gpu, (size_t)rows * geom->merge_dim, H3_GPU_BF16);
    h3_gpu_tensor *output = h3_gpu_tensor_new(
        gpu, (size_t)rows * geom->output_width, H3_GPU_BF16);
    if (!norm_w || !norm_b || !fc1_w || !fc1_b || !fc2_w || !fc2_b ||
        !norm || !fc1 || !activated || !output) {
        if (!error || !*error)
            fail(error, error_size, "cannot allocate Qwen vision merger: %s",
                 h3_gpu_error(gpu));
        free_tensor(&output);
        goto cleanup;
    }
    if (!gpu_op(gpu, h3_gpu_begin(gpu), "begin Qwen vision merger",
                error, error_size) ||
        !gpu_op(gpu, h3_gpu_layer_norm(
            gpu, norm, hidden, norm_w, norm_b, norm_rows, norm_width, 1e-6f),
            "Qwen vision merger norm", error, error_size) ||
        !gpu_op(gpu, h3_gpu_linear(
            gpu, fc1, norm, fc1_w, fc1_b, rows, geom->merge_dim,
            geom->merge_dim),
            "Qwen vision merger input", error, error_size) ||
        !gpu_op(gpu, h3_gpu_gelu(
            gpu, activated, fc1, rows * geom->merge_dim, 0),
            "Qwen vision merger GELU", error, error_size) ||
        !gpu_op(gpu, h3_gpu_linear(
            gpu, output, activated, fc2_w, fc2_b, rows, geom->merge_dim,
            geom->output_width), "Qwen vision merger output",
            error, error_size) ||
        !gpu_op(gpu, h3_gpu_submit(gpu), "submit Qwen vision merger",
                error, error_size)) {
        free_tensor(&output);
    }
cleanup:
    free_tensor(&norm_w); free_tensor(&norm_b);
    free_tensor(&fc1_w); free_tensor(&fc1_b);
    free_tensor(&fc2_w); free_tensor(&fc2_b);
    free_tensor(&norm); free_tensor(&fc1); free_tensor(&activated);
    return output;
}

void h3_vision_output_free(h3_vision_output *output) {
    if (!output) return;
    free(output->merged);
    for (unsigned index = 0; index < H3_VISION_DEEPSTACKS; index++)
        free(output->deepstack[index]);
    memset(output, 0, sizeof(*output));
}

int h3_vision_encode_bf16(const char *weight_directory,
                          const char *shader_source_path,
                          const float *pixels, int frames,
                          int height, int width,
                          h3_vision_progress progress, void *progress_opaque,
                          h3_vision_output *output,
                          char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (error && error_size) error[0] = '\0';
    if (!weight_directory || !shader_source_path || !pixels || !output ||
        (frames != 1 && frames != 2) || height < 32 || width < 32 ||
        height % 32 || width % 32) {
        fail(error, error_size, "invalid Qwen vision encoder arguments");
        return 0;
    }
    size_t grid_h = (size_t)height / PATCH;
    size_t grid_w = (size_t)width / PATCH;
    if (grid_h > UINT32_MAX / grid_w) {
        fail(error, error_size, "Qwen vision patch sequence is too large");
        return 0;
    }
    uint32_t rows = (uint32_t)(grid_h * grid_w);
    uint32_t merged_rows = rows / (MERGE * MERGE);
    h3_weight_store *weights = h3_weight_store_open(
        weight_directory, error, error_size);
    h3_gpu *gpu = weights ? h3_gpu_create(
        shader_source_path, error, error_size) : NULL;
    if (!weights || !gpu) {
        h3_gpu_free(gpu);
        h3_weight_store_free(weights);
        return 0;
    }
    h3_gpu_profile_set_label(gpu, "Qwen vision encoder");
    vision_geometry geom;
    if (!load_vision_geometry(weight_directory, &geom, error, error_size)) {
        h3_gpu_free(gpu);
        h3_weight_store_free(weights);
        return 0;
    }

    size_t patch_elements = (size_t)rows * PATCH_DIM;
    size_t hidden_elements = (size_t)rows * geom.hidden;
    uint16_t *patch_data = malloc(patch_elements * sizeof(*patch_data));
    uint16_t *position_table = malloc(
        (size_t)POSITION_COUNT * geom.hidden * sizeof(*position_table));
    uint16_t *position_data = malloc(hidden_elements * sizeof(*position_data));
    uint16_t *rope_cos_data = malloc(
        (size_t)rows * geom.rope_half * sizeof(*rope_cos_data));
    uint16_t *rope_sin_data = malloc(
        (size_t)rows * geom.rope_half * sizeof(*rope_sin_data));
    h3_gpu_tensor *position_weight = load(weights, gpu, "model.visual.pos_embed.weight", error, error_size);
    if (!patch_data || !position_table || !position_data || !rope_cos_data ||
        !rope_sin_data || !position_weight) {
        if (!error || !*error)
            fail(error, error_size,
                 "cannot allocate Qwen vision patch inputs");
        goto failed;
    }
    if (!h3_gpu_tensor_read(position_weight, position_table,
                            (size_t)POSITION_COUNT * geom.hidden)) {
        fail(error, error_size,
             "cannot read Qwen vision pos_embed (need %zu x %d)",
             (size_t)POSITION_COUNT, geom.hidden);
        goto failed;
    }
    if (!prepare_patch_rows(pixels, frames, height, width, patch_data)) {
        fail(error, error_size, "cannot prepare Qwen vision patch rows");
        goto failed;
    }
    if (!prepare_position_rows(position_table, geom.hidden, (int)grid_h,
                               (int)grid_w, position_data)) {
        fail(error, error_size, "cannot prepare Qwen vision position rows");
        goto failed;
    }
    prepare_rope((int)grid_h, (int)grid_w, geom.rope_half, rope_cos_data,
                 rope_sin_data);
    free(position_table); position_table = NULL;
    free_tensor(&position_weight);

    h3_gpu_tensor *patches = h3_gpu_tensor_load(
        gpu, patch_data, patch_elements, H3_GPU_BF16);
    h3_gpu_tensor *position = h3_gpu_tensor_load(
        gpu, position_data, hidden_elements, H3_GPU_BF16);
    h3_gpu_tensor *rope_cos = h3_gpu_tensor_load(
        gpu, rope_cos_data, (size_t)rows * geom.rope_half, H3_GPU_BF16);
    h3_gpu_tensor *rope_sin = h3_gpu_tensor_load(
        gpu, rope_sin_data, (size_t)rows * geom.rope_half, H3_GPU_BF16);
    free(patch_data); patch_data = NULL;
    free(position_data); position_data = NULL;
    free(rope_cos_data); rope_cos_data = NULL;
    free(rope_sin_data); rope_sin_data = NULL;
    h3_gpu_tensor *patch_w = load(weights, gpu, "model.visual.patch_embed.proj.weight", error, error_size);
    h3_gpu_tensor *patch_b = load(weights, gpu, "model.visual.patch_embed.proj.bias", error, error_size);
    h3_gpu_tensor *hidden = h3_gpu_tensor_new(gpu, hidden_elements, H3_GPU_BF16);
    if (!patches || !position || !rope_cos || !rope_sin || !patch_w ||
        !patch_b || !hidden ||
        !gpu_op(gpu, h3_gpu_begin(gpu), "begin Qwen vision patch embed",
                error, error_size) ||
        !gpu_op(gpu, h3_gpu_linear(
            gpu, hidden, patches, patch_w, patch_b, rows, PATCH_DIM,
            geom.hidden), "Qwen vision patch embed", error, error_size) ||
        !gpu_op(gpu, h3_gpu_add(
            gpu, hidden, hidden, position, rows * geom.hidden),
            "Qwen vision position add", error, error_size) ||
        !gpu_op(gpu, h3_gpu_submit(gpu), "submit Qwen vision patch embed",
                error, error_size)) {
        if ((!error || !*error) && (!patches || !position || !rope_cos ||
                                    !rope_sin || !patch_w || !patch_b || !hidden))
            fail(error, error_size, "cannot allocate Qwen vision tensors: %s",
                 h3_gpu_error(gpu));
        free_tensor(&hidden);
        free_tensor(&patches); free_tensor(&position);
        free_tensor(&rope_cos); free_tensor(&rope_sin);
        free_tensor(&patch_w); free_tensor(&patch_b);
        goto failed;
    }
    free_tensor(&patches); free_tensor(&position);
    free_tensor(&patch_w); free_tensor(&patch_b);
    debug_tensor("patch+position", hidden, hidden_elements);

    h3_gpu_tensor *norm = h3_gpu_tensor_new(gpu, hidden_elements, H3_GPU_BF16);
    h3_gpu_tensor *qkv = h3_gpu_tensor_new(gpu, hidden_elements * 3, H3_GPU_BF16);
    h3_gpu_tensor *query = h3_gpu_tensor_new(gpu, hidden_elements, H3_GPU_BF16);
    h3_gpu_tensor *key = h3_gpu_tensor_new(gpu, hidden_elements, H3_GPU_BF16);
    h3_gpu_tensor *value = h3_gpu_tensor_new(gpu, hidden_elements, H3_GPU_BF16);
    h3_gpu_tensor *heads = h3_gpu_tensor_new(gpu, hidden_elements, H3_GPU_BF16);
    h3_gpu_tensor *branch = h3_gpu_tensor_new(gpu, hidden_elements, H3_GPU_BF16);
    h3_gpu_tensor *fc1 = h3_gpu_tensor_new(
        gpu, (size_t)rows * geom.intermediate, H3_GPU_BF16);
    h3_gpu_tensor *activated = h3_gpu_tensor_new(
        gpu, (size_t)rows * geom.intermediate, H3_GPU_BF16);
    h3_gpu_tensor *deepstack[H3_VISION_DEEPSTACKS] = {NULL, NULL, NULL};
    h3_gpu_tensor *merged = NULL;
    int ok = norm && qkv && query && key && value && heads && branch && fc1 &&
             activated;
    if (!ok) {
        fail(error, error_size, "cannot allocate Qwen vision activations: %s",
             h3_gpu_error(gpu));
        goto tower_cleanup;
    }

    for (int layer = 0; layer < geom.depth && ok; layer++) {
        vision_block_weights block;
        ok = load_block_weights(weights, gpu, layer, &block,
                                error, error_size);
        if (ok) ok = run_block(gpu, &block, &geom, rows, hidden, norm, qkv,
            query, key, value, heads, branch, fc1, activated,
            rope_cos, rope_sin, error, error_size);
        free_block_weights(&block);
        if (!ok) break;
        if (h3_dev_get()->dev_debug_vision) {
            char label[64];
            snprintf(label, sizeof(label), "block %d", layer);
            debug_tensor(label, hidden, hidden_elements);
        }
        if (progress) progress(layer + 1, geom.depth, progress_opaque);
        for (int index = 0; index < (int)H3_VISION_DEEPSTACKS; index++)
            if (geom.deepstack[index] == layer) {
                deepstack[index] = run_merger(weights, gpu, hidden, &geom,
                                              rows, 1, index, error,
                                              error_size);
                ok = deepstack[index] != NULL;
                if (ok) {
                    char label[64];
                    snprintf(label, sizeof(label), "deepstack %d", index);
                    debug_tensor(label, deepstack[index],
                                 (size_t)merged_rows * geom.output_width);
                }
                break;
            }
    }
    merged = ok ? run_merger(
        weights, gpu, hidden, &geom, rows, 0, 0, error, error_size) : NULL;
    if (!merged) ok = 0;
    if (merged) debug_tensor("final merger", merged,
                             (size_t)merged_rows * geom.output_width);
    if (ok) {
        size_t output_elements = (size_t)merged_rows * geom.output_width;
        output->merged = malloc(output_elements * sizeof(*output->merged));
        for (unsigned index = 0; index < H3_VISION_DEEPSTACKS; index++)
            output->deepstack[index] = malloc(
                output_elements * sizeof(*output->deepstack[index]));
        ok = output->merged && output->deepstack[0] && output->deepstack[1] &&
             output->deepstack[2];
        if (ok) ok = h3_gpu_tensor_read(
            merged, output->merged, output_elements);
        for (unsigned index = 0; index < H3_VISION_DEEPSTACKS && ok; index++)
            ok = h3_gpu_tensor_read(
                deepstack[index], output->deepstack[index], output_elements);
        if (ok) ok = h3_gpu_get_stats(gpu, &output->gpu_stats);
        if (!ok && (!error || !*error))
            fail(error, error_size, "cannot read Qwen vision output");
        if (ok) {
            output->grid_h = (int)grid_h;
            output->grid_w = (int)grid_w;
            output->tokens = merged_rows;
        }
    }
tower_cleanup:
    free_tensor(&merged);
    for (unsigned index = 0; index < H3_VISION_DEEPSTACKS; index++)
        free_tensor(&deepstack[index]);
    free_tensor(&hidden); free_tensor(&norm); free_tensor(&qkv);
    free_tensor(&query); free_tensor(&key); free_tensor(&value);
    free_tensor(&heads); free_tensor(&branch); free_tensor(&fc1);
    free_tensor(&activated); free_tensor(&rope_cos); free_tensor(&rope_sin);
    if (!ok) goto failed;
    h3_gpu_free(gpu);
    h3_weight_store_free(weights);
    return 1;

failed:
    free(patch_data); free(position_table); free(position_data);
    free(rope_cos_data); free(rope_sin_data);
    free_tensor(&position_weight);
    h3_vision_output_free(output);
    h3_gpu_free(gpu);
    h3_weight_store_free(weights);
    return 0;
}
