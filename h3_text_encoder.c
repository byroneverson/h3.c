#include "h3_text_encoder.h"

#include "h3.h"
#include "h3_gpu.h"
#include "h3_weights.h"
#include "h3_host.h"

#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TEXT_LAYERS 50
#define MAX_TEXT_DEFERRED_WEIGHTS (1 + (MAX_TEXT_LAYERS * 11))

typedef struct {
    int layers;
    uint32_t vocab;
    int hidden;
    int intermediate;
    int query_heads;
    int kv_heads;
    int head_dim;
    int query_dim;
    int kv_dim;
    size_t rope_half;
    size_t deferred_weights;
} text_enc_arch;

static text_enc_arch TE = {
    .layers = 50,
    .vocab = 151936,
    .hidden = 5120,
    .intermediate = 25600,
    .query_heads = 64,
    .kv_heads = 8,
    .head_dim = 128,
    .query_dim = 64 * 128,
    .kv_dim = 8 * 128,
    .rope_half = 64,
    .deferred_weights = 1 + (50 * 11)
};

typedef struct {
    h3_gpu_tensor *mean_in;
    h3_gpu_tensor *std_in;
    h3_gpu_tensor *weight;
    h3_gpu_tensor *mean_out;
    h3_gpu_tensor *std_out;
    h3_gpu_tensor *sink_out;
    /*
    h3_gpu_tensor *mlp_up_weight;
    h3_gpu_tensor *mlp_up_bias;
    h3_gpu_tensor *mlp_down_weight;
    h3_gpu_tensor *mlp_down_bias;
    */
} text_enc_adapter;

static int TE_SIZE = H3_TEXT_ENC_32B;
//static const char *TE_ADAPTER = NULL;
//static int TE_ADAPTER_INTERMEDIATE = 32768;

static const float TEXT_RMS_EPSILON = 1e-6f;
static const float TEXT_ROPE_THETA = 5000000.0f;

static float round_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    bits &= UINT32_C(0xffff0000);
    memcpy(&value, &bits, sizeof(value));
    return value;
}

typedef struct {
    h3_gpu_tensor *input_norm;
    h3_gpu_tensor *query;
    h3_gpu_tensor *key;
    h3_gpu_tensor *value;
    h3_gpu_tensor *query_norm;
    h3_gpu_tensor *key_norm;
    h3_gpu_tensor *attention_output;
    h3_gpu_tensor *post_norm;
    h3_gpu_tensor *gate;
    h3_gpu_tensor *up;
    h3_gpu_tensor *down;
} text_layer_weights;

typedef struct {
    const h3_weight_store *store;
    h3_gpu *gpu;
    h3_gpu_tensor *deferred[MAX_TEXT_DEFERRED_WEIGHTS];
    size_t deferred_count;
    char *error;
    size_t error_size;
} load_context;

typedef struct {
    const h3_weight_store *store;
    int layer;
    text_layer_weights *weights;
    int lane;
    int lanes;
    int ok;
    char error[512];
} text_layer_prefetch;

typedef struct {
    int occupied;
    int active;
    int layer;
    int lanes;
    load_context ctx;
    text_layer_weights weights;
    text_layer_prefetch prefetch[8];
    pthread_t threads[8];
    int started[8];
} text_prefetch_slot;

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static h3_gpu_tensor *defer(load_context *ctx, h3_gpu_tensor *tensor) {
    if (!tensor) return NULL;
    if (ctx->deferred_count >= TE.deferred_weights) {
        fail(ctx->error, ctx->error_size, "Qwen deferred weight registry overflow");
        h3_gpu_tensor_free(tensor);
        return NULL;
    }
    ctx->deferred[ctx->deferred_count++] = tensor;
    return tensor;
}

static void retire_deferred(load_context *ctx) {
    for (size_t index = 0; index < ctx->deferred_count; index++)
        h3_gpu_tensor_free(ctx->deferred[index]);
    ctx->deferred_count = 0;
}

static h3_gpu_tensor *load(load_context *ctx, const char *name) {
    return defer(ctx, h3_weight_load(ctx->store, ctx->gpu, name, ctx->error, ctx->error_size));
}

static int text_prefetch_threads(void) {
    const char *value = getenv("H3_QWEN_PREFETCH");
    if (!value || !*value) return 8;
    if (!strcmp(value, "0")) return 0;
    char *tail = NULL;
    long threads = strtol(value, &tail, 10);
    if (!tail || *tail || threads < 1) threads = 1;
    if (threads > 8) threads = 8;
    return (int)threads;
}

static int text_prefetch_depth(const h3_gpu *gpu) {
    const char *value = getenv("H3_QWEN_PREFETCH_DEPTH");
    if (!value || !*value) return h3_gpu_has_tensor_ops(gpu) ? 3 : 2;
    char *tail = NULL;
    long depth = strtol(value, &tail, 10);
    if (!tail || *tail || depth < 1) depth = 1;
    if (depth > 6) depth = 6;
    return (int)depth;
}

static inline void text_encode_init(int text_enc_size) {
    TE_SIZE = text_enc_size;
    if (text_enc_size == H3_TEXT_ENC_4B) {
        TE = (text_enc_arch){.layers = 24, .hidden = 2560, .intermediate = 9728, .query_heads = 32, .kv_heads = 8, .head_dim = 128};
    } else if (text_enc_size == H3_TEXT_ENC_8B) {
        TE = (text_enc_arch){.layers = 24, .hidden = 4096, .intermediate = 12288, .query_heads = 32, .kv_heads = 8, .head_dim = 128};
    } else { // H3_TEXT_ENC_32B
        TE = (text_enc_arch){.layers = 50, .hidden = 5120, .intermediate = 25600, .query_heads = 64, .kv_heads = 8, .head_dim = 128};
    }
    TE.vocab = 151936;
    TE.query_dim = TE.query_heads * TE.head_dim;
    TE.kv_dim = TE.kv_heads * TE.head_dim;
    TE.rope_half = TE.head_dim / 2;
    TE.deferred_weights = 1 + TE.layers * 11;
}

static int layer_weights_load(load_context *ctx, int layer, text_layer_weights *weights) {
    char prefix[96];
    int length = snprintf(prefix, sizeof(prefix),
                          "model.language_model.layers.%d.", layer);
    if (length < 0 || (size_t)length >= sizeof(prefix)) {
        fail(ctx->error, ctx->error_size, "cannot format Qwen layer name");
        return 0;
    }
#define LOAD(field, suffix) do {                  \
    char name[192];                                         \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);   \
    weights->field = load(ctx, name);            \
    if (!weights->field) return 0;                          \
} while (0)
    LOAD(input_norm, "input_layernorm.weight");
    LOAD(query, "self_attn.q_proj.weight");
    LOAD(key, "self_attn.k_proj.weight");
    LOAD(value, "self_attn.v_proj.weight");
    LOAD(query_norm, "self_attn.q_norm.weight");
    LOAD(key_norm, "self_attn.k_norm.weight");
    LOAD(attention_output, "self_attn.o_proj.weight");
    LOAD(post_norm, "post_attention_layernorm.weight");
    LOAD(gate, "mlp.gate_proj.weight");
    LOAD(up, "mlp.up_proj.weight");
    LOAD(down, "mlp.down_proj.weight");
#undef LOAD
    return 1;
}

static h3_gpu_tensor *allocate_bf16(load_context *ctx, size_t elements) {
    h3_gpu_tensor *tensor = defer(ctx, h3_gpu_tensor_new(ctx->gpu, elements, H3_GPU_BF16));
    if (!tensor) {
        fail(ctx->error, ctx->error_size, "cannot allocate prefetched Qwen weight: %s", h3_gpu_error(ctx->gpu));
    }
    return tensor;
}

static int layer_weights_allocate(load_context *ctx,
                                  text_layer_weights *weights) {
#define ALLOCATE(field, elements) do {                                         \
    weights->field = allocate_bf16(ctx, (elements));                          \
    if (!weights->field) return 0;                                              \
} while (0)
    ALLOCATE(input_norm, TE.hidden);
    ALLOCATE(query, (size_t)TE.query_dim * TE.hidden);
    ALLOCATE(key, (size_t)TE.kv_dim * TE.hidden);
    ALLOCATE(value, (size_t)TE.kv_dim * TE.hidden);
    ALLOCATE(query_norm, TE.head_dim);
    ALLOCATE(key_norm, TE.head_dim);
    ALLOCATE(attention_output, (size_t)TE.hidden * TE.query_dim);
    ALLOCATE(post_norm, TE.hidden);
    ALLOCATE(gate, (size_t)TE.intermediate * TE.hidden);
    ALLOCATE(up, (size_t)TE.intermediate * TE.hidden);
    ALLOCATE(down, (size_t)TE.hidden * TE.intermediate);
#undef ALLOCATE
    return 1;
}

static int read_weight(const h3_weight_store *store, const char *name,
                       int ndim, const uint64_t *shape,
                       h3_gpu_tensor *destination,
                       char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &header);
    if (!tensor) {
        fail(error, error_size, "required weight is absent: %s", name);
        return 0;
    }
    if (tensor->ndim != ndim) {
        fail(error, error_size,
             "weight %s has dtype/rank %s/%d", name,
             h3_dtype_name(tensor->dtype), tensor->ndim, ndim);
        return 0;
    }
    uint64_t elements = 1;
    for (int dimension = 0; dimension < ndim; dimension++) {
        if (tensor->shape[dimension] != shape[dimension]) {
            fail(error, error_size,
                 "weight %s shape mismatch at dimension %d", name,
                 dimension);
            return 0;
        }
        if (shape[dimension] && elements > UINT64_MAX / shape[dimension]) {
            fail(error, error_size, "weight %s shape overflows", name);
            return 0;
        }
        elements *= shape[dimension];
    }
    if (elements > SIZE_MAX ||
        !h3_gpu_tensor_read_file(destination, header->path,
                                 tensor->file_offset, (size_t)elements,
                                 error, error_size)) {
        if (error && error_size && !error[0])
            fail(error, error_size, "cannot prefetch %s", name);
        return 0;
    }
    return 1;
}

static int layer_weights_read_lane(const h3_weight_store *store, int layer,
                                   text_layer_weights *weights,
                                   int lane, int lanes,
                                   char *error, size_t error_size) {
    char prefix[96];
    int length = snprintf(prefix, sizeof(prefix),
                          "model.language_model.layers.%d.", layer);
    if (length < 0 || (size_t)length >= sizeof(prefix)) {
        fail(error, error_size, "cannot format Qwen layer name");
        return 0;
    }
#define READ_1D(field, suffix, width) do {                          \
    int selected = item++ % lanes == lane;                          \
    char name[192];                                                 \
    uint64_t shape[] = {width};                                     \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);           \
    if (selected && !read_weight(                                   \
                          store, name, 1, shape, weights->field,    \
                          error, error_size)) return 0;             \
} while (0)
#define READ_2D(field, suffix, rows, columns) do {                  \
    int selected = item++ % lanes == lane;                          \
    char name[192];                                                 \
    uint64_t shape[] = {rows, columns};                             \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);           \
    if (selected && !read_weight(                                   \
                          store, name, 2, shape, weights->field,    \
                          error, error_size)) return 0;             \
} while (0)
    int item = 0;
    READ_1D(input_norm, "input_layernorm.weight", TE.hidden);
    READ_2D(query, "self_attn.q_proj.weight", TE.query_dim, TE.hidden);
    READ_2D(key, "self_attn.k_proj.weight", TE.kv_dim, TE.hidden);
    READ_2D(value, "self_attn.v_proj.weight", TE.kv_dim, TE.hidden);
    READ_1D(query_norm, "self_attn.q_norm.weight", TE.head_dim);
    READ_1D(key_norm, "self_attn.k_norm.weight", TE.head_dim);
    READ_2D(attention_output, "self_attn.o_proj.weight", TE.hidden,
            TE.query_dim);
    READ_1D(post_norm, "post_attention_layernorm.weight", TE.hidden);
    READ_2D(gate, "mlp.gate_proj.weight", TE.intermediate, TE.hidden);
    READ_2D(up, "mlp.up_proj.weight", TE.intermediate, TE.hidden);
    READ_2D(down, "mlp.down_proj.weight", TE.hidden, TE.intermediate);
#undef READ_1D
#undef READ_2D
    return 1;
}

static void *layer_prefetch_main(void *opaque) {
    text_layer_prefetch *prefetch = opaque;
    prefetch->ok = layer_weights_read_lane(
        prefetch->store, prefetch->layer, prefetch->weights,
        prefetch->lane, prefetch->lanes,
        prefetch->error, sizeof(prefetch->error));
    return NULL;
}

static void prefetch_slot_retire(text_prefetch_slot *slot) {
    if (!slot || !slot->occupied) return;
    if (slot->active) {
        for (int lane = 0; lane < slot->lanes; lane++) {
            if (slot->started[lane])
                pthread_join(slot->threads[lane], NULL);
        }
    }
    retire_deferred(&slot->ctx);
    memset(slot, 0, sizeof(*slot));
}

static int prefetch_slot_start(text_prefetch_slot *slot,
                               const h3_weight_store *store, h3_gpu *gpu,
                               int layer, int lanes,
                               char *error, size_t error_size) {
    if (!slot || slot->occupied || lanes < 1 || lanes > 8) return 0;
    memset(slot, 0, sizeof(*slot));
    slot->occupied = 1;
    slot->active = 1;
    slot->layer = layer;
    slot->lanes = lanes;
    slot->ctx.store = store;
    slot->ctx.gpu = gpu;
    slot->ctx.error = error;
    slot->ctx.error_size = error_size;
    if (!layer_weights_allocate(&slot->ctx, &slot->weights)) {
        prefetch_slot_retire(slot);
        return 0;
    }
    for (int lane = 0; lane < lanes; lane++) {
        text_layer_prefetch *prefetch = &slot->prefetch[lane];
        prefetch->store = store;
        prefetch->layer = layer;
        prefetch->weights = &slot->weights;
        prefetch->lane = lane;
        prefetch->lanes = lanes;
        if (pthread_create(&slot->threads[lane], NULL,
                           layer_prefetch_main, prefetch) == 0) {
            slot->started[lane] = 1;
        } else {
            prefetch->ok = layer_weights_read_lane(
                store, layer, &slot->weights, lane, lanes,
                prefetch->error, sizeof(prefetch->error));
        }
    }
    return 1;
}

static int prefetch_slot_take(text_prefetch_slot *slot,
                              load_context *ctx,
                              text_layer_weights *weights,
                              char *error, size_t error_size) {
    if (!slot || !slot->occupied || !ctx || !weights) return 0;
    if (slot->active) {
        for (int lane = 0; lane < slot->lanes; lane++) {
            if (slot->started[lane])
                pthread_join(slot->threads[lane], NULL);
        }
        slot->active = 0;
    }
    for (int lane = 0; lane < slot->lanes; lane++) {
        if (!slot->prefetch[lane].ok) {
            fail(error, error_size,
                 "Qwen layer %d prefetch lane %d failed: %s",
                 slot->layer, lane,
                 slot->prefetch[lane].error[0] ?
                     slot->prefetch[lane].error : "unknown error");
            prefetch_slot_retire(slot);
            return 0;
        }
    }
    *ctx = slot->ctx;
    *weights = slot->weights;
    slot->ctx.deferred_count = 0;
    memset(slot, 0, sizeof(*slot));
    return 1;
}

static void prefetch_slots_retire(text_prefetch_slot *slots, int count) {
    for (int index = 0; index < count; index++)
        prefetch_slot_retire(&slots[index]);
}

static int gpu_operation(h3_gpu *gpu, int ok, char *error, size_t error_size,
                         const char *operation, int layer) {
    if (ok) return 1;
    if (layer >= 0) {
        fail(error, error_size, "Qwen layer %d %s failed: %s", layer,
             operation, h3_gpu_error(gpu));
    } else {
        fail(error, error_size, "Qwen %s failed: %s", operation,
             h3_gpu_error(gpu));
    }
    return 0;
}

static int encode_layer(h3_gpu *gpu, const text_layer_weights *weight,
                        uint32_t tokens, h3_gpu_tensor *hidden,
                        h3_gpu_tensor *norm, h3_gpu_tensor *query,
                        h3_gpu_tensor *key, h3_gpu_tensor *value,
                        h3_gpu_tensor *attention_heads,
                        h3_gpu_tensor *attention_output,
                        h3_gpu_tensor *gate, h3_gpu_tensor *up,
                        h3_gpu_tensor *mlp_output,
                        h3_gpu_tensor *rope_cos, h3_gpu_tensor *rope_sin,
                        int layer, char *error, size_t error_size) {
#define OP(call, label) do {                                                    \
    if (!gpu_operation(gpu, (call), error, error_size, label, layer)) return 0; \
} while (0)
    OP(h3_gpu_rms_norm(gpu, norm, hidden, weight->input_norm, tokens,
                            TE.hidden, TEXT_RMS_EPSILON),
       "input RMSNorm");
    OP(h3_gpu_linear(gpu, query, norm, weight->query, NULL, tokens,
                            TE.hidden, TE.query_dim),
        "query projection");
    OP(h3_gpu_linear(gpu, key, norm, weight->key, NULL, tokens,
                            TE.hidden, TE.kv_dim),
        "key projection");
    OP(h3_gpu_linear(gpu, value, norm, weight->value, NULL, tokens,
                            TE.hidden, TE.kv_dim),
        "value projection");
    OP(h3_gpu_head_rms_norm(gpu, query, weight->query_norm, tokens,
                            TE.query_heads, TE.head_dim, TEXT_RMS_EPSILON),
        "query RMSNorm");
    OP(h3_gpu_head_rms_norm(gpu, key, weight->key_norm, tokens,
                            TE.kv_heads, TE.head_dim, TEXT_RMS_EPSILON),
        "key RMSNorm");
    OP(h3_gpu_rope_text(gpu, query, key, rope_cos, rope_sin, tokens,
                            TE.query_heads, TE.kv_heads, TE.head_dim),
       "RoPE");
    OP(h3_gpu_gqa_causal(gpu, attention_heads, query, key, value, tokens,
                            TE.query_heads, TE.kv_heads, TE.head_dim,
                            1.0f / sqrtf((float)TE.head_dim)),
       "causal GQA");
    OP(h3_gpu_linear(gpu, attention_output, attention_heads,
                            weight->attention_output, NULL, tokens,
                            TE.query_dim, TE.hidden),
       "attention output projection");
    OP(h3_gpu_add(gpu, hidden, hidden, attention_output, tokens * TE.hidden),
        "attention residual");
    OP(h3_gpu_rms_norm(gpu, norm, hidden, weight->post_norm, tokens,
                            TE.hidden, TEXT_RMS_EPSILON),
       "post-attention RMSNorm");
    OP(h3_gpu_linear(gpu, gate, norm, weight->gate, NULL, tokens,
                            TE.hidden, TE.intermediate),
        "MLP gate");
    OP(h3_gpu_linear(gpu, up, norm, weight->up, NULL, tokens,
                            TE.hidden, TE.intermediate),
        "MLP up");
    OP(h3_gpu_silu_mul(gpu, gate, gate, up, tokens * TE.intermediate),
        "fused SwiGLU");
    OP(h3_gpu_linear(gpu, mlp_output, gate, weight->down, NULL, tokens,
                            TE.intermediate, TE.hidden),
        "MLP down");
    OP(h3_gpu_add(gpu, hidden, hidden, mlp_output, tokens * TE.hidden),
        "MLP residual");
#undef OP
    return 1;
}

// TODO: Add code to check if W needs to be transposed (dim[0] != H3_TEXT_HIDDEN_SIZE) or (dim[1] == H3_TEXT_HIDDEN_SIZE)
static int adapter_load(h3_gpu *gpu, const char *path, text_enc_adapter* adapter, char *error, size_t error_size) {
    // Adapater is zeroed before load
    memset(adapter, 0, sizeof(*adapter));
    // Check for set adapter dir
    if (!path) return 0;
    // Load adapter weights store
    h3_weight_store *store = h3_weight_store_open(path, error, error_size);
    if (!store) {
        fail(error, error_size, "adapter_load store failed");
        return 0;
    }
    // Load adapter weights
    adapter->mean_in         = h3_weight_load_as(store, gpu, "mean_in", H3_GPU_F32, error, error_size);
    adapter->std_in          = h3_weight_load_as(store, gpu, "std_in", H3_GPU_F32, error, error_size);
    adapter->mean_out        = h3_weight_load_as(store, gpu, "mean_out", H3_GPU_F32, error, error_size);
    adapter->std_out         = h3_weight_load_as(store, gpu, "std_out", H3_GPU_F32, error, error_size);
    adapter->sink_out        = h3_weight_load_as(store, gpu, "sink_out", H3_GPU_F32, error, error_size);
    adapter->weight          = h3_weight_load_as(store, gpu, "W", H3_GPU_F32, error, error_size);
    /*
    adapter->mlp_up_weight   = h3_weight_load_as(store, gpu, "mlp.0.weight", H3_GPU_F32, error, error_size);
    adapter->mlp_up_bias     = h3_weight_load_as(store, gpu, "mlp.0.bias", H3_GPU_F32, error, error_size);
    adapter->mlp_down_weight = h3_weight_load_as(store, gpu, "mlp.2.weight", H3_GPU_F32, error, error_size);
    adapter->mlp_down_bias   = h3_weight_load_as(store, gpu, "mlp.2.bias", H3_GPU_F32, error, error_size);
    */
    // Free weights store
    h3_weight_store_free(store);
    // Check for valid weights
    if (!adapter->mean_in || !adapter->std_in ||
        !adapter->mean_out || !adapter->std_out ||
        !adapter->sink_out || !adapter->weight) {
        //!adapter->mlp_up_weight || !adapter->mlp_up_bias ||
        //!adapter->mlp_down_weight || !adapter->mlp_down_bias ||
        fail(error, error_size, "adapter_load weights failed");
        goto failed;
    }
    const int is_weight_transposed = 1;
    if (is_weight_transposed) {
        // Allocate tensor for un-transpose
        h3_gpu_tensor *weight_T = adapter->weight;
        adapter->weight = h3_gpu_tensor_new(gpu, H3_TEXT_HIDDEN_SIZE * TE.hidden, H3_GPU_F32);
        if (!adapter->weight) {
            adapter->weight = weight_T;
            fail(error, error_size, "adapter_load weight_T failed");
            goto failed;
        }
        // Transpose weight to normal (rows, cols)
#define OP(call, label) do {                                            \
    if (!gpu_operation(gpu, (call), error, error_size, label, -1)) {    \
        fail(error, error_size, "adapter_load transpose failed");       \
        goto failed;                                                    \
    }                                                                   \
} while (0)
        OP(h3_gpu_begin(gpu),
            "adapter weight begin");
        OP(h3_gpu_transpose(gpu, adapter->weight, weight_T, TE.hidden, H3_TEXT_HIDDEN_SIZE),
           "adapter weight transpose");
        OP(h3_gpu_submit(gpu),
            "adapter weight submit");
#undef OP
        // Free original transposed tensor
        h3_gpu_tensor_free(weight_T);
    }
    // Return success
    return 1;
failed:
    h3_gpu_tensor_free(adapter->mean_in);
    h3_gpu_tensor_free(adapter->std_in);
    h3_gpu_tensor_free(adapter->mean_out);
    h3_gpu_tensor_free(adapter->std_out);
    h3_gpu_tensor_free(adapter->sink_out);
    h3_gpu_tensor_free(adapter->weight);
    return 0;
}

static void adapter_free(text_enc_adapter *adapter) {
    h3_gpu_tensor_free(adapter->mean_in);
    h3_gpu_tensor_free(adapter->std_in);
    h3_gpu_tensor_free(adapter->mean_out);
    h3_gpu_tensor_free(adapter->std_out);
    h3_gpu_tensor_free(adapter->sink_out);
    h3_gpu_tensor_free(adapter->weight);
}

static int adapter_forward(h3_gpu *gpu, text_enc_adapter *adapter,
                           h3_gpu_tensor *input_bf16, h3_gpu_tensor *input_f32,
                           h3_gpu_tensor *output_bf16, h3_gpu_tensor *output_f32,
                           uint32_t tokens,
                           char *error, size_t error_size) {
#define OP(call, label) do {                                                 \
    if (!gpu_operation(gpu, (call), error, error_size, label, -1)) return 0; \
} while (0)
    OP(h3_gpu_begin(gpu),
        "adapter begin");
    OP(h3_gpu_cast(gpu, input_f32, input_bf16, tokens * TE.hidden),
        "adapter cast f32");
    OP(h3_gpu_standardize(gpu, input_f32, input_f32, adapter->mean_in,
                          adapter->std_in, tokens * TE.hidden, TE.hidden, 1),
        "adapter standardize");
    OP(h3_gpu_linear(gpu, output_f32, input_f32, adapter->weight, NULL,
                    tokens, TE.hidden, H3_TEXT_HIDDEN_SIZE),
       "adapter linear");
    OP(h3_gpu_unstandardize(gpu, output_f32, output_f32, adapter->mean_out,
                            adapter->std_out, tokens * H3_TEXT_HIDDEN_SIZE,
                            H3_TEXT_HIDDEN_SIZE, 1),
        "adapter unstandardize");
    // Single row vector copy to overwrite sink_out over token index 0
    OP(h3_gpu_copy(gpu, output_f32, 0, adapter->sink_out, 0, H3_TEXT_HIDDEN_SIZE),
        "adapter sink (token 0)");
    OP(h3_gpu_cast(gpu, output_bf16, output_f32, tokens * H3_TEXT_HIDDEN_SIZE),
        "adapter cast bf16");
    OP(h3_gpu_submit(gpu),
        "adapter submit");
#undef OP
    return 1;
}

int h3_text_embedding_copy(h3_text_embedding *destination,
                           const h3_text_embedding *source) {
    memset(destination, 0, sizeof(*destination));
    if (!source || !source->tokens || !source->width || !source->values ||
        source->tokens > SIZE_MAX / source->width) return 0;
    size_t elements = source->tokens * source->width;
    if (elements > SIZE_MAX / sizeof(*destination->values)) return 0;
    destination->values = malloc(elements * sizeof(*destination->values));
    if (source->tags)
        destination->tags = malloc(source->tokens * sizeof(*destination->tags));
    if (!destination->values || (source->tags && !destination->tags)) {
        h3_text_embedding_free(destination);
        return 0;
    }
    memcpy(destination->values, source->values,
           elements * sizeof(*destination->values));
    if (source->tags)
        memcpy(destination->tags, source->tags,
               source->tokens * sizeof(*destination->tags));
    destination->tokens = source->tokens;
    destination->width = source->width;
    destination->gpu_stats = source->gpu_stats;
    return 1;
}

void h3_text_embedding_free(h3_text_embedding *embedding) {
    if (!embedding) return;
    free(embedding->values);
    free(embedding->tags);
    memset(embedding, 0, sizeof(*embedding));
}

static int text_encode_bf16_impl(
                        const char *weight_directory,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        const h3_text_vision_span *spans, size_t span_count,
                        const uint32_t *position_ids, const uint8_t *tags,
                        int layer_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        int text_enc_size,
                        char *error, size_t error_size) {
    // Init text encoder
    text_encode_init(text_enc_size);
    const int adapter_enabled = (TE_SIZE != H3_TEXT_ENC_32B);
    if (layer_count <= 0) layer_count = TE.layers;

    if (output) memset(output, 0, sizeof(*output));
    if (!weight_directory || !shader_source_path || !token_ids || !token_count ||
        !output || token_count > UINT32_MAX ||
        layer_count < 1 || layer_count > TE.layers ||
        token_count > UINT32_MAX / TE.hidden ||
        token_count > UINT32_MAX / TE.intermediate) {
        fail(error, error_size, "invalid Qwen text encoder arguments");
        return 0;
    }
    for (size_t index = 0; index < token_count; index++) {
        if (token_ids[index] >= TE.vocab) {
            fail(error, error_size, "Qwen token ID %u is outside the vocabulary",
                 token_ids[index]);
            return 0;
        }
        if (tags && tags[index] > 2) {
            fail(error, error_size, "Qwen presentation tag is invalid");
            return 0;
        }
    }
    size_t span_cursor = 0;
    for (size_t index = 0; index < span_count; index++) {
        const h3_text_vision_span *span = &spans[index];
        if (!span->tokens || span->start < span_cursor ||
            span->start > token_count || span->tokens > token_count - span->start ||
            !span->embeddings || !span->deepstack[0] || !span->deepstack[1] ||
            !span->deepstack[2]) {
            fail(error, error_size, "invalid Qwen vision presentation span");
            return 0;
        }
        span_cursor = span->start + span->tokens;
    }

    h3_weight_store *store = h3_weight_store_open(weight_directory, error,
                                                   error_size);
    if (!store) return 0;
    h3_gpu *gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (!gpu) {
        h3_weight_store_free(store);
        return 0;
    }
    h3_gpu_profile_set_label(gpu, "Qwen text encoder");
    load_context ctx = {store, gpu, {NULL}, 0, error, error_size};
    uint32_t tokens = (uint32_t)token_count;
    size_t hidden_count = token_count * TE.hidden;
    size_t query_count = token_count * TE.query_dim;
    size_t kv_count = token_count * TE.kv_dim;
    size_t intermediate_count = token_count * TE.intermediate;

    float *cosines = malloc(token_count * TE.rope_half * sizeof(*cosines));
    float *sines = malloc(token_count * TE.rope_half * sizeof(*sines));
    if (!cosines || !sines) {
        fail(error, error_size, "out of memory allocating Qwen RoPE tables");
        free(cosines);
        free(sines);
        h3_gpu_free(gpu);
        h3_weight_store_free(store);
        return 0;
    }
    float inverse_frequency[TE.rope_half];
    for (size_t index = 0; index < TE.rope_half; index++) {
        inverse_frequency[index] = 1.0f /
            powf(TEXT_ROPE_THETA,
                 (float)(index * 2) / (float)TE.head_dim);
    }
    for (size_t position = 0; position < token_count; position++) {
        for (size_t index = 0; index < TE.rope_half; index++) {
            size_t axis = 0;
            if (position_ids && index < 60 && index % 3 == 1) axis = 1;
            else if (position_ids && index < 60 && index % 3 == 2) axis = 2;
            float coordinate = position_ids ?
                (float)position_ids[axis * token_count + position] :
                (float)position;
            float angle = coordinate * inverse_frequency[index];
            float cosine = cosf(angle);
            float sine = sinf(angle);
            /* The explicit Qwen mRoPE path casts its tables to the BF16
             * embedding dtype. Keep F32 storage for the fused Metal kernel,
             * but pin the values to that same operation boundary. */
            cosines[position * TE.rope_half + index] =
                position_ids ? round_bf16(cosine) : cosine;
            sines[position * TE.rope_half + index] =
                position_ids ? round_bf16(sine) : sine;
        }
    }

    h3_gpu_tensor *ids = h3_gpu_tensor_load(gpu, token_ids, token_count, H3_GPU_U32);
    h3_gpu_tensor *rope_cos = h3_gpu_tensor_load(
        gpu, cosines, token_count * TE.rope_half, H3_GPU_F32);
    h3_gpu_tensor *rope_sin = h3_gpu_tensor_load(
        gpu, sines, token_count * TE.rope_half, H3_GPU_F32);
    free(cosines);
    free(sines);
    h3_gpu_tensor *hidden = h3_gpu_tensor_new(gpu, hidden_count, H3_GPU_BF16);
    h3_gpu_tensor *norm = h3_gpu_tensor_new(gpu, hidden_count, H3_GPU_BF16);
    h3_gpu_tensor *query = h3_gpu_tensor_new(gpu, query_count, H3_GPU_BF16);
    h3_gpu_tensor *key = h3_gpu_tensor_new(gpu, kv_count, H3_GPU_BF16);
    h3_gpu_tensor *value = h3_gpu_tensor_new(gpu, kv_count, H3_GPU_BF16);
    h3_gpu_tensor *attention_heads = h3_gpu_tensor_new(gpu, query_count, H3_GPU_BF16);
    h3_gpu_tensor *attention_output = h3_gpu_tensor_new(gpu, hidden_count, H3_GPU_BF16);
    h3_gpu_tensor *gate = h3_gpu_tensor_new(gpu, intermediate_count, H3_GPU_BF16);
    h3_gpu_tensor *up = h3_gpu_tensor_new(gpu, intermediate_count, H3_GPU_BF16);
    h3_gpu_tensor *mlp_output = h3_gpu_tensor_new(gpu, hidden_count, H3_GPU_BF16);
    h3_gpu_tensor *deepstack[3] = {NULL, NULL, NULL};
    if (span_count) {
        uint16_t *values = calloc(hidden_count, sizeof(*values));
        if (!values) {
            fail(error, error_size, "out of memory packing Qwen deepstack rows");
            goto early_cleanup;
        }
        for (size_t layer = 0; layer < 3; layer++) {
            memset(values, 0, hidden_count * sizeof(*values));
            for (size_t index = 0; index < span_count; index++) {
                const h3_text_vision_span *span = &spans[index];
                memcpy(values + span->start * TE.hidden,
                       span->deepstack[layer],
                       span->tokens * TE.hidden * sizeof(*values));
            }
            deepstack[layer] = h3_gpu_tensor_load(gpu, values, hidden_count, H3_GPU_BF16);
        }
        free(values);
    }
    int ok = 1;
    if (!ids || !rope_cos || !rope_sin ||
        !hidden || !norm || !query || !key || !value ||
        !attention_heads || !attention_output ||
        !gate || !up || !mlp_output ||
        (span_count && (!deepstack[0] || !deepstack[1] || !deepstack[2]))) {
        fail(error, error_size, "cannot allocate Qwen activations: %s",
             h3_gpu_error(gpu));
        goto cleanup;
    }
    h3_gpu_tensor *embedding_weight = load(&ctx, "model.language_model.embed_tokens.weight");
    if (!embedding_weight) goto cleanup;
    if (!gpu_operation(gpu, h3_gpu_begin(gpu), error, error_size,
                       "command stream begin", -1) ||
        !gpu_operation(gpu, h3_gpu_embedding(
                                 gpu, hidden, embedding_weight, ids, tokens,
                                 TE.vocab, TE.hidden),
                       error, error_size, "embedding lookup", -1) ||
        !gpu_operation(gpu, h3_gpu_submit(gpu), error, error_size,
                       "embedding stream submit", -1)) {
        goto cleanup;
    }
    retire_deferred(&ctx);
    for (size_t index = 0; index < span_count; index++) {
        const h3_text_vision_span *span = &spans[index];
        if (!h3_gpu_tensor_write_range(
                hidden, span->start * TE.hidden, span->embeddings,
                span->tokens * TE.hidden)) {
            fail(error, error_size, "cannot splice Qwen vision embeddings");
            goto cleanup;
        }
    }

    int prefetch_threads = text_prefetch_threads();
    int prefetch_layers = prefetch_threads > 0 && layer_count > 1;
    int prefetch_depth = prefetch_layers ? text_prefetch_depth(gpu) : 0;
    text_prefetch_slot slots[6];
    memset(slots, 0, sizeof(slots));
    text_layer_weights weights;
    memset(&weights, 0, sizeof(weights));
    if (!layer_weights_load(&ctx, 0, &weights)) goto cleanup;
    int next_prefetch_layer = 1;
    for (int index = 0;
         index < prefetch_depth && next_prefetch_layer < layer_count;
         index++, next_prefetch_layer++) {
        if (!prefetch_slot_start(&slots[index], store, gpu,
                                 next_prefetch_layer, prefetch_threads,
                                 error, error_size)) {
            prefetch_slots_retire(slots, prefetch_depth);
            goto cleanup;
        }
    }
    for (int layer = 0; layer < layer_count; layer++) {
        int layer_ok =
            gpu_operation(gpu, h3_gpu_begin(gpu), error, error_size,
                          "layer stream begin", layer) &&
            encode_layer(gpu, &weights, tokens, hidden, norm, query, key,
                         value, attention_heads, attention_output, gate, up,
                         mlp_output, rope_cos, rope_sin, layer,
                         error, error_size) &&
            (!(layer < 3 && span_count) ||
             gpu_operation(gpu, h3_gpu_add(
                 gpu, hidden, hidden, deepstack[layer],
                 tokens * TE.hidden), error, error_size,
                 "deepstack residual", layer)) &&
            gpu_operation(gpu, h3_gpu_submit(gpu), error, error_size,
                          "layer stream submit", layer);

        retire_deferred(&ctx);
        if (!layer_ok) {
            prefetch_slots_retire(slots, prefetch_depth);
            goto cleanup;
        }
        if (progress) progress(layer + 1, TE.layers, progress_opaque);
        if (layer + 1 >= layer_count) continue;

        memset(&weights, 0, sizeof(weights));
        if (prefetch_layers) {
            text_prefetch_slot *next = NULL;
            for (int index = 0; index < prefetch_depth; index++) {
                if (slots[index].occupied &&
                    slots[index].layer == layer + 1) {
                    next = &slots[index];
                    break;
                }
            }
            if (!next || !prefetch_slot_take(next, &ctx, &weights,
                                              error, error_size)) {
                if (!next)
                    fail(error, error_size,
                         "Qwen layer %d is absent from the prefetch ring",
                         layer + 1);
                prefetch_slots_retire(slots, prefetch_depth);
                goto cleanup;
            }
            if (next_prefetch_layer < layer_count) {
                if (!prefetch_slot_start(
                        next, store, gpu, next_prefetch_layer,
                        prefetch_threads, error, error_size)) {
                    prefetch_slots_retire(slots, prefetch_depth);
                    goto cleanup;
                }
                next_prefetch_layer++;
            }
        } else if (!layer_weights_load(&ctx, layer + 1, &weights)) {
            goto cleanup;
        }
    }

    if (adapter_enabled) {
        text_enc_adapter adapter;
        const char *adapter_path = h3_path_join(weight_directory, "adapter");
        // Load adapter weights
        ok = adapter_load(gpu, adapter_path, &adapter, error, error_size);
        free((void *)adapter_path);
        if (!ok) {
            fail(error, error_size, "text encoder adapter load failed");
            goto cleanup;
        }
        // Allocate adapter activations
        h3_gpu_tensor *input_bf16 = hidden;
        h3_gpu_tensor *input_f32 = h3_gpu_tensor_new(gpu, token_count * TE.hidden, H3_GPU_F32);
        h3_gpu_tensor *output_f32 = h3_gpu_tensor_new(gpu, token_count * H3_TEXT_HIDDEN_SIZE, H3_GPU_F32);
        h3_gpu_tensor *output_bf16 = h3_gpu_tensor_new(gpu, token_count * H3_TEXT_HIDDEN_SIZE, H3_GPU_BF16);
        ok = input_f32 && output_f32 && output_bf16;
        if (!ok) {
            fail(error, error_size, "text encoder adapter allocate failed");
            goto adapter_end;
        }
        // Apply adapter
        ok = adapter_forward(gpu, &adapter,
                             input_bf16, input_f32,
                             output_bf16, output_f32,
                             tokens, error, error_size);
        if (!ok) {
            fail(error, error_size, "text encoder adapter apply failed");
            goto adapter_end;
        }
        // Swap hidden->output_bf16 and output_bf16->input_bf16(hidden)
        hidden = output_bf16; output_bf16 = input_bf16;
    adapter_end:
        adapter_free(&adapter);
        h3_gpu_tensor_free(input_f32);
        h3_gpu_tensor_free(output_f32);
        h3_gpu_tensor_free(output_bf16);
        if (!ok) goto cleanup;
    }

    size_t output_hidden_size = H3_TEXT_HIDDEN_SIZE;
    size_t output_count = token_count * output_hidden_size;
    output->values = malloc(output_count * sizeof(*output->values));
    if (!output->values) {
        fail(error, error_size, "out of memory reading Qwen output");
        goto cleanup;
    }
    if (!h3_gpu_tensor_read(hidden, output->values, output_count) ||
        !h3_gpu_get_stats(gpu, &output->gpu_stats)) {
        h3_text_embedding_free(output);
        fail(error, error_size, "cannot read completed Qwen output");
        goto cleanup;
    }
    output->tokens = token_count;
    output->width = output_hidden_size;
    if (tags) {
        output->tags = malloc(token_count * sizeof(*output->tags));
        if (!output->tags) {
            h3_text_embedding_free(output);
            fail(error, error_size, "out of memory reading Qwen tags");
            goto cleanup;
        }
        memcpy(output->tags, tags, token_count * sizeof(*output->tags));
    }
    ok = 1;
    goto finished;

cleanup:
    ok = 0;
finished:
    retire_deferred(&ctx);
    h3_gpu_tensor_free(ids);
    h3_gpu_tensor_free(rope_cos); h3_gpu_tensor_free(rope_sin);
    h3_gpu_tensor_free(hidden); h3_gpu_tensor_free(norm);
    h3_gpu_tensor_free(query); h3_gpu_tensor_free(key); h3_gpu_tensor_free(value);
    h3_gpu_tensor_free(attention_heads); h3_gpu_tensor_free(attention_output);
    h3_gpu_tensor_free(gate); h3_gpu_tensor_free(up); h3_gpu_tensor_free(mlp_output);
    h3_gpu_tensor_free(deepstack[0]); h3_gpu_tensor_free(deepstack[1]); h3_gpu_tensor_free(deepstack[2]);
    h3_gpu_free(gpu);
    h3_weight_store_free(store);
    return ok;

early_cleanup:
    h3_gpu_tensor_free(ids);
    h3_gpu_tensor_free(rope_cos);
    h3_gpu_tensor_free(rope_sin);
    h3_gpu_tensor_free(hidden);
    h3_gpu_tensor_free(norm);
    h3_gpu_tensor_free(query);
    h3_gpu_tensor_free(key);
    h3_gpu_tensor_free(value);
    h3_gpu_tensor_free(attention_heads);
    h3_gpu_tensor_free(attention_output);
    h3_gpu_tensor_free(gate);
    h3_gpu_tensor_free(up);
    h3_gpu_tensor_free(mlp_output);
    for (size_t index = 0; index < 3; index++)
        h3_gpu_tensor_free(deepstack[index]);
    retire_deferred(&ctx);
    h3_gpu_free(gpu);
    h3_weight_store_free(store);
    return 0;
}

int h3_text_encode_bf16(const char *weight_directory,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        int text_enc_size,
                        char *error, size_t error_size) {
    return text_encode_bf16_impl(
        weight_directory, shader_source_path, token_ids, token_count,
        NULL, 0, NULL, NULL, -1, progress, progress_opaque,
        output, text_enc_size, error, error_size);
}

int h3_text_encode_multimodal_bf16(
                        const char *weight_directory,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        const h3_text_vision_span *spans, size_t span_count,
                        const uint32_t *position_ids, const uint8_t *tags,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        int text_enc_size,
                        char *error, size_t error_size) {
    if (!spans || !span_count || !position_ids || !tags) {
        if (output) memset(output, 0, sizeof(*output));
        fail(error, error_size, "multimodal Qwen presentation is incomplete");
        return 0;
    }
    return text_encode_bf16_impl(
        weight_directory, shader_source_path, token_ids, token_count,
        spans, span_count, position_ids, tags, -1,
        progress, progress_opaque,
        output, text_enc_size, error, error_size);
}

int h3_text_encode_multimodal_layers_bf16(
                        const char *weight_directory,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        const h3_text_vision_span *spans, size_t span_count,
                        const uint32_t *position_ids, const uint8_t *tags,
                        int layer_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        int text_enc_size,
                        char *error, size_t error_size) {
    if (!spans || !span_count || !position_ids || !tags) {
        if (output) memset(output, 0, sizeof(*output));
        fail(error, error_size, "multimodal Qwen presentation is incomplete");
        return 0;
    }
    return text_encode_bf16_impl(
        weight_directory, shader_source_path, token_ids, token_count,
        spans, span_count, position_ids, tags, layer_count,
        progress, progress_opaque, output, text_enc_size, error, error_size);
}
