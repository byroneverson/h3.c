#include "h3_dit.h"

#include "h3_config.h"
#include "h3_dit_schedule.h"
#include "h3_gpu.h"
#include "h3_host.h"
#include "h3_lup.h"
#include "h3_safetensors.h"
#include "h3_sol.h"
#include "h3_text_encoder.h"
#include "h3_weights.h"

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    TEXT_DIM = 5120,
    HIDDEN = 5376,
    HEADS = 56,
    HEAD_DIM = 128,
    INNER = HEADS * HEAD_DIM,
    FFN = 14336,
    VIDEO_CHANNELS = 24,
    VIDEO_PATCH = 96,
    AUDIO_CHANNELS = 32,
    AUDIO_STREAMS = 2,
    ROPE_FREQS = 16,
    ROPE_HALF = 48,
    SLOTS = 6,
    FINAL_SLOTS = 2
};

typedef struct {
    h3_gpu_tensor *qkv_a;
    h3_gpu_tensor *qkv_b;
    h3_gpu_tensor *out_a;
    h3_gpu_tensor *out_b;
    h3_gpu_tensor *fc1_a;
    h3_gpu_tensor *fc1_b;
    h3_gpu_tensor *fc2_a;
    h3_gpu_tensor *fc2_b;
} h3_dit_block_lora;

typedef struct {
    h3_gpu_tensor *norm1;
    h3_gpu_tensor *norm2;
    h3_gpu_tensor *qkv;
    h3_gpu_tensor *qkv_int8;
    h3_gpu_tensor *qkv_scales;
    h3_gpu_tensor *q_norm;
    h3_gpu_tensor *k_norm;
    h3_gpu_tensor *out;
    h3_gpu_tensor *out_int8;
    h3_gpu_tensor *out_scales;
    h3_gpu_tensor *fc1;
    h3_gpu_tensor *fc2;
    h3_gpu_tensor *fc1_int8;
    h3_gpu_tensor *fc1_scales;
    h3_gpu_tensor *fc2_int8;
    h3_gpu_tensor *fc2_scales;
    h3_dit_block_lora lora;
} h3_dit_block;

enum {
    STREAM_QKV = 0,
    STREAM_OUT,
    STREAM_FC1,
    STREAM_FC2,
    STREAM_MATRICES
};

typedef struct {
    const char *path;
    uint64_t file_offset;
    uint64_t rows;
    uint64_t cols;
} h3_dit_stream_weight;

typedef struct {
    unsigned field;
    h3_dit_stream_weight weight;
    h3_dit_stream_weight lora_a[8];
    h3_dit_stream_weight lora_b[8];
} h3_dit_stream_source;

typedef struct {
    h3_dit_stream_source sources[STREAM_MATRICES];
} h3_dit_stream_layer;

struct h3_dit {
    h3_gpu *gpu;
    h3_weight_store *weights;
    h3_weight_store *loras[H3_MAX_LORAS];
    /* Application strengths parallel to loras[] / lup_loras[]; swapped in
     * lockstep with the stores at a lup transition. A zero strength skips
     * that LoRA during every merge. */
    float lora_strengths[H3_MAX_LORAS];
    float lup_lora_strengths[H3_MAX_LORAS];
    h3_dit_schedule *schedule;
    h3_lup *lup;
    int fused_mlp;
    int nax_mlp;
    int int8_mlp;
    int int8_qkv;
    int int8_attention_out;
    int keep_bf16_qkv;
    int keep_bf16_attention_out;
    int use_slower_row_major_attention_output;
    int use_slower_unfused_int8_inputs;
    int use_slower_unfused_qkv_rope;
    int use_slower_scalar_qkv_rms;
    int use_slower_uncached_int8_scales;
    int use_slower_dynamic_fc1_k;
    int use_slower_grouped_quantizer;
    int use_int8_row_fc2;
    int use_f16_dit;
    int ssd_streaming;
    int keep_bf16_mlp;
    int activation_aliases;
    int fused_patch_projection;
    int fused_patch_pack;
    int token_reduction;
    int token_reduction_active;
    unsigned token_reduction_begin;
    unsigned token_reduction_end;
    unsigned token_reduction_early_steps;
    unsigned token_reduction_early_end;
    float token_reduction_scale;
    float spatial_rope_scale;
    int bf16_final;
    unsigned core_reuse;
    unsigned core_forward_count;
    int core_residual_ready;
    unsigned active_block_count;
    uint8_t block_active[H3_DIT_BLOCKS];
    h3_layout *layout;
    /* Owned layouts. lores_layout aliases layout until a lup transition
     * swaps dit->layout to lup_layout (the hi-res geometry the upscaler
     * was loaded with); h3_dit_free dedups by pointer. */
    h3_layout *lores_layout;
    h3_layout *lup_layout;
    h3_text_embedding *lup_text;
    /* Lup LoRA stores, opened at load when lup is configured; swapped into
     * loras[] at the transition only when the set differs from the lo-res
     * one (then the core reloads with the new merge). lup_path is the
     * durable copy a cached DiT reuse re-inits the lup shell from. */
    h3_weight_store *lup_loras[H3_MAX_LORAS];
    char *lup_path;
    int lup_loras_differ;
    int lup_loras_active;
    h3_veda_gpu_pass *veda;
    h3_veda_predictor *predictor;
    h3_sol_gpu_pass *sol;
    float sol_start_fraction;
    /* Sparse state resolved once at load and kept for the DiT's lifetime so
     * refresh_sparse_pass can rebuild a pass for any geometry: the lup
     * transition swaps in the hi-res layout, a cached-DiT restore puts the
     * lo-res one back, and both passes are fully layout-derived. */
    uint32_t sparse_method;             /* config->sparse at load */
    float ved_sparsity, ved_ref_sparsity;
    uint32_t sol_min_tokens;
    float sol_tau;                      /* env override already applied */
    h3_sigma_schedule sigmas;
    /* Canonical serving sigmas captured at load. A lup transition replaces
     * dit->sigmas with the upscaler schedule; restore_lores_state puts the
     * canonical pair (layout + sigmas) back before a cached DiT is reused. */
    h3_sigma_schedule lores_sigmas;
    int needs_restore;
    int latent_t;
    int latent_h;
    int latent_w;
    int audio_t;
    uint32_t text_rows;
    uint32_t video_condition_rows;
    uint32_t audio_condition_rows;
    uint32_t audio_rows;
    uint32_t video_rows;
    uint32_t video_total_rows;
    uint32_t audio_total_rows;
    uint32_t audio_target_start;
    uint32_t video_target_start;
    uint32_t sequence;
    uint32_t reduced_sequence;
    uint32_t reduced_video_rows;
    uint32_t token_baseline_rows;
    h3_gpu_tensor *refined_text;
    h3_gpu_tensor *rope_cos;
    h3_gpu_tensor *rope_sin;
    h3_gpu_tensor *reduced_rope_cos;
    h3_gpu_tensor *reduced_rope_sin;
    h3_gpu_tensor **row_maps;
    h3_gpu_tensor **reduced_row_maps;
    h3_gpu_tensor **final_audio_maps;
    h3_gpu_tensor **final_video_maps;
    h3_gpu_tensor *video_patch_w;
    h3_gpu_tensor *video_patch_b;
    h3_gpu_tensor *audio_patch_w;
    h3_gpu_tensor *audio_patch_b;
    h3_dit_block blocks[H3_DIT_BLOCKS];
    h3_dit_block stream_slots[2];
    h3_dit_stream_layer stream_layers[H3_DIT_BLOCKS];
    unsigned stream_ready_layer;
    unsigned stream_ready_slot;
    uint64_t stream_bytes;
    double stream_read_seconds;
    double stream_wait_seconds;
    h3_gpu_tensor *final_norm;
    h3_gpu_tensor *final_video_w;
    h3_gpu_tensor *final_video_b;
    h3_gpu_tensor *final_audio_w;
    h3_gpu_tensor *final_audio_b;
    h3_gpu_tensor *video_input;
    h3_gpu_tensor *audio_input;
    h3_gpu_tensor *video_projected_f32;
    h3_gpu_tensor *audio_projected_f32;
    h3_gpu_tensor *video_projected;
    h3_gpu_tensor *audio_projected;
    h3_gpu_tensor *video_projection_map;
    h3_gpu_tensor *audio_projection_map;
    h3_gpu_tensor *hidden;
    h3_gpu_tensor *core_input;
    h3_gpu_tensor *core_residual;
    h3_gpu_tensor *mod_attention;
    h3_gpu_tensor *qkv;
    h3_gpu_tensor *query;
    h3_gpu_tensor *key;
    h3_gpu_tensor *value;
    h3_gpu_tensor *attention_heads;
    h3_gpu_tensor *attention_output;
    h3_gpu_tensor *token_pool_pairs;
    h3_gpu_tensor *token_baseline_indices;
    h3_gpu_tensor *token_expand_parents;
    h3_gpu_tensor *token_original;
    int token_original_in_qkv;
    size_t token_original_offset;
    size_t token_baseline_offset;
    h3_gpu_tensor *mod_mlp;
    h3_gpu_tensor *fc1;
    h3_gpu_tensor *activated;
    h3_gpu_tensor *mlp_output;
    h3_gpu_tensor *int8_activation;
    h3_gpu_tensor *int8_activation_scales;
    h3_gpu_tensor *final_audio_input;
    h3_gpu_tensor *final_video_input;
    h3_gpu_tensor *final_audio_inverse;
    h3_gpu_tensor *final_video_inverse;
    h3_gpu_tensor *final_audio_norm;
    h3_gpu_tensor *final_video_norm;
    h3_gpu_tensor *final_audio_f32;
    h3_gpu_tensor *final_video_f32;
    h3_gpu_tensor *audio_output;
    h3_gpu_tensor *video_output;
    h3_gpu_tensor *audio_output_bf16;
    h3_gpu_tensor *video_output_bf16;
    h3_gpu_tensor *previous_audio_velocity;
    h3_gpu_tensor *previous_video_velocity;
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static unsigned command_block_interval(const h3_dit *dit) {
    const char *value = getenv("H3_DIT_COMMAND_BLOCKS");
    if (value && *value) {
        char *end = NULL;
        long parsed = strtol(value, &end, 10);
        return end != value && !*end && parsed >= 0 &&
               parsed <= H3_DIT_BLOCKS ? (unsigned)parsed : 0;
    }
    if (h3_gpu_is_m5(dit->gpu))
        return dit->active_block_count * 3 / 5;
    return dit->active_block_count == H3_DIT_BLOCKS ? 30u : 0u;
}

static int gpu_op(h3_dit *dit, int ok, char *error, size_t error_size,
                  const char *operation) {
    if (ok) return 1;
    fail(error, error_size, "%s: %s", operation, h3_gpu_error(dit->gpu));
    return 0;
}

static inline void report(h3_dit_progress progress, void *opaque, const char *phase,
                   int completed, int total) {
    if (progress) progress(phase, completed, total, opaque);
}

static inline void free_tensor(h3_gpu_tensor **tensor) {
    h3_gpu_tensor_free(*tensor);
    *tensor = NULL;
}

static inline h3_gpu_tensor *load_native(h3_dit *dit, const char *name,
                          char *error, size_t error_size) {
    return h3_weight_load(dit->weights, dit->gpu, name, error, error_size);
}

static inline h3_gpu_tensor *load(h3_dit *dit, const char *name,
                          char *error, size_t error_size) {
    if (dit->use_f16_dit)
        return h3_weight_load_bf16_to_f16(dit->weights, dit->gpu, name, error, error_size);
    return h3_weight_load(dit->weights, dit->gpu, name, error, error_size);
}

static inline h3_gpu_tensor *load_lora(h3_dit *dit, const char *name,
                          char *error, size_t error_size) {
    if (dit->use_f16_dit)
        return h3_weight_load_lora_bf16_to_f16(dit->weights, dit->loras, dit->lora_strengths, dit->gpu, name, error, error_size);
    return h3_weight_load_lora(dit->weights, dit->loras, dit->lora_strengths, dit->gpu, name, error, error_size);
}

static int validate_layout(h3_dit *dit, const h3_text_embedding *text,
                           char *error, size_t error_size) {
    const h3_layout *layout = dit->layout;
    if (!text || !text->values || text->width != TEXT_DIM || !text->tokens ||
        layout->text_len != (int)text->tokens ||
        !layout->segments || layout->segment_count < 3 ||
        layout->segments[0].kind != H3_SEG_TEXT ||
        layout->segments[layout->segment_count - 1].kind != H3_SEG_VIDEO ||
        layout->latent_t < 1 || layout->latent_h < 2 ||
        layout->latent_w < 2 || layout->audio_t < 1 ||
        layout->latent_h % 2 || layout->latent_w % 2 ||
        layout->seq_len > UINT32_MAX || text->tokens > UINT32_MAX ||
        layout->img_cond_rows > UINT32_MAX ||
        layout->audio_cond_rows > UINT32_MAX ||
        layout->audio_target_rows > UINT32_MAX ||
        layout->img_target_rows > UINT32_MAX) {
        fail(error, error_size, "DiT requires a valid contiguous H3 packed layout");
        return 0;
    }
    size_t cursor = 0, text_rows = 0, video_condition = 0;
    size_t audio_condition = 0, video_target = 0, audio_target = 0;
    unsigned target_video_segments = 0, target_audio_segments = 0;
    for (size_t index = 0; index < layout->segment_count; index++) {
        const h3_segment *segment = &layout->segments[index];
        if (segment->start != cursor || segment->stop < segment->start ||
            segment->stop > layout->seq_len) {
            fail(error, error_size, "DiT layout segments are not contiguous");
            return 0;
        }
        size_t rows = segment->stop - segment->start;
        switch (segment->kind) {
        case H3_SEG_TEXT: text_rows += rows; break;
        case H3_SEG_COND:
        case H3_SEG_REF_IMAGE: video_condition += rows; break;
        case H3_SEG_REF_AUDIO: audio_condition += rows; break;
        case H3_SEG_AUDIO:
            audio_target += rows;
            target_audio_segments++;
            dit->audio_target_start = (uint32_t)segment->start;
            break;
        case H3_SEG_VIDEO:
            video_target += rows;
            target_video_segments++;
            dit->video_target_start = (uint32_t)segment->start;
            break;
        default:
            fail(error, error_size, "DiT layout contains an unknown segment");
            return 0;
        }
        cursor = segment->stop;
    }
    if (cursor != layout->seq_len || text_rows != text->tokens ||
        video_condition != layout->img_cond_rows ||
        audio_condition != layout->audio_cond_rows ||
        video_target != layout->img_target_rows ||
        audio_target != layout->audio_target_rows ||
        target_video_segments != 1 || target_audio_segments != 1 ||
        video_condition > UINT32_MAX - video_target ||
        audio_condition > UINT32_MAX - audio_target) {
        fail(error, error_size, "DiT layout row-source counts are inconsistent");
        return 0;
    }
    if (text->tags) {
        for (size_t index = 0; index < text->tokens; index++) {
            if (text->tags[index] >= H3_DIT_MODALITIES) {
                fail(error, error_size, "DiT text presentation has an invalid tag");
                return 0;
            }
        }
    }
    dit->latent_t = layout->latent_t;
    dit->latent_h = layout->latent_h;
    dit->latent_w = layout->latent_w;
    dit->audio_t = layout->audio_t;
    dit->text_rows = (uint32_t)text->tokens;
    dit->video_condition_rows = (uint32_t)video_condition;
    dit->audio_condition_rows = (uint32_t)audio_condition;
    dit->audio_rows = (uint32_t)layout->audio_target_rows;
    dit->video_rows = (uint32_t)layout->img_target_rows;
    dit->video_total_rows = (uint32_t)(video_condition + video_target);
    dit->audio_total_rows = (uint32_t)(audio_condition + audio_target);
    dit->sequence = (uint32_t)layout->seq_len;
    return 1;
}

static int configure_token_reduction(h3_dit *dit, int requested,
                                     char *error, size_t error_size) {
    const char *enabled = getenv("H3_TOKEN_REDUCTION");
    if (!requested &&
        (!enabled || !*enabled || !strcmp(enabled, "0"))) return 1;
    unsigned begin = 4, end = 30;
    const char *range = getenv("H3_TOKEN_REDUCTION_BLOCKS");
    if (range && *range) {
        char *middle = NULL;
        unsigned long parsed_begin = strtoul(range, &middle, 10);
        if (middle == range || *middle != ':') {
            fail(error, error_size,
                 "H3_TOKEN_REDUCTION_BLOCKS must be BEGIN:END");
            return 0;
        }
        char *tail = NULL;
        unsigned long parsed_end = strtoul(middle + 1, &tail, 10);
        if (tail == middle + 1 || *tail || parsed_begin >= parsed_end ||
            parsed_end > H3_DIT_BLOCKS) {
            fail(error, error_size,
                 "token-reduction block range must satisfy 0 <= BEGIN < END <= 50");
            return 0;
        }
        begin = (unsigned)parsed_begin;
        end = (unsigned)parsed_end;
    }
    /* Coarse structure is tolerant of a deeper reduced stack while the first
     * noisy samples form. Restore earlier once fine detail starts resolving. */
    unsigned early_steps = end < 40 ? 10 : 0;
    unsigned early_end = end < 40 ? 40 : end;
    const char *early = getenv("H3_TOKEN_REDUCTION_EARLY");
    if (early && *early) {
        if (!strcmp(early, "0")) {
            early_steps = 0;
            early_end = end;
        } else {
            char *middle = NULL;
            unsigned long parsed_steps = strtoul(early, &middle, 10);
            if (middle == early || *middle != ':') {
                fail(error, error_size,
                     "H3_TOKEN_REDUCTION_EARLY must be STEPS:END");
                return 0;
            }
            char *tail = NULL;
            unsigned long parsed_end = strtoul(middle + 1, &tail, 10);
            if (tail == middle + 1 || *tail || !parsed_steps ||
                parsed_steps > 1000 || parsed_end <= end ||
                parsed_end > H3_DIT_BLOCKS) {
                fail(error, error_size,
                     "early token reduction requires STEPS > 0 and "
                     "base END < END <= 50");
                return 0;
            }
            early_steps = (unsigned)parsed_steps;
            early_end = (unsigned)parsed_end;
        }
    }
    float scale = 1.0f;
    const char *scale_text = getenv("H3_TOKEN_REDUCTION_SCALE");
    if (scale_text && *scale_text) {
        char *tail = NULL;
        scale = strtof(scale_text, &tail);
        if (tail == scale_text || *tail || !isfinite(scale) ||
            scale < 0.0f || scale > 2.0f) {
            fail(error, error_size,
                 "H3_TOKEN_REDUCTION_SCALE must be in [0, 2]");
            return 0;
        }
    }
    uint32_t spatial_height = (uint32_t)dit->latent_h / 2;
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t reduced_width = (spatial_width + 1) / 2;
    uint64_t reduced_video =
        (uint64_t)(uint32_t)dit->latent_t * spatial_height * reduced_width;
    if (!spatial_height || !spatial_width ||
        (uint64_t)(uint32_t)dit->latent_t * spatial_height * spatial_width !=
            dit->video_rows ||
        dit->video_target_start + dit->video_rows != dit->sequence ||
        reduced_video > UINT32_MAX ||
        reduced_video > UINT32_MAX - dit->video_target_start) {
        fail(error, error_size,
             "token reduction requires the target video to end the packed layout");
        return 0;
    }
    dit->token_reduction = 1;
    dit->token_reduction_begin = begin;
    dit->token_reduction_end = end;
    dit->token_reduction_early_steps = early_steps;
    dit->token_reduction_early_end = early_end;
    dit->token_reduction_scale = scale;
    dit->reduced_video_rows = (uint32_t)reduced_video;
    dit->token_baseline_rows = dit->video_rows - dit->reduced_video_rows;
    dit->reduced_sequence = dit->video_target_start +
                            dit->reduced_video_rows;
    return 1;
}

static void token_pool_sources(const h3_dit *dit, uint32_t reduced_row,
                               uint32_t *first, uint32_t *second) {
    if (reduced_row < dit->video_target_start) {
        *first = reduced_row;
        *second = reduced_row;
        return;
    }
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t reduced_width = (spatial_width + 1) / 2;
    uint32_t local = reduced_row - dit->video_target_start;
    uint32_t source = dit->video_target_start +
        (local / reduced_width) * spatial_width +
        (local % reduced_width) * 2;
    *first = source;
    *second = source + ((source - dit->video_target_start) % spatial_width + 1 <
                        spatial_width ? 1u : 0u);
}

static uint32_t token_reduced_parent(const h3_dit *dit, uint32_t full_row) {
    if (full_row < dit->video_target_start) return full_row;
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t reduced_width = (spatial_width + 1) / 2;
    uint32_t local = full_row - dit->video_target_start;
    return dit->video_target_start + (local / spatial_width) * reduced_width +
           (local % spatial_width) / 2;
}

static int load_refiner_block(h3_dit *dit, h3_dit_block *block, const char *prefix,
                      char *error, size_t error_size) {
    char name[160];
#define LOAD_NATIVE(field, suffix) do {                                             \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                           \
    block->field = load_native(dit, name, error, error_size);                       \
    if (!block->field) return 0;                                                    \
} while (0)
#define LOAD(field, suffix) do {                                                    \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                           \
    block->field = load(dit, name, error, error_size);                              \
    if (!block->field) return 0;                                                    \
} while (0)
#define LORA(field, suffix) do {                                                    \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                           \
    block->field = load_lora(dit, name, error, error_size);                         \
    if (!block->field) return 0;                                                    \
} while (0)
    LOAD_NATIVE(norm1, "norm1.weight");
    LOAD_NATIVE(norm2, "norm2.weight");
    LORA(qkv, "attn.qkv_proj.weight");
    LOAD(q_norm, "attn.q_norm.weight");
    LOAD(k_norm, "attn.k_norm.weight");
    LORA(out, "attn.out_proj.weight");
    LORA(fc1, "mlp.fc1.weight");
    LORA(fc2, "mlp.fc2.weight");
#undef LOAD_NATIVE
#undef LOAD
#undef LORA
    return 1;
}

static int load_block(h3_dit *dit, h3_dit_block *block, const char *prefix,
                      char *error, size_t error_size) {
    char name[160];
#define LOAD_NATIVE(field, suffix) do {                                             \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                           \
    block->field = load_native(dit, name, error, error_size);                       \
    if (!block->field) return 0;                                                    \
} while (0)
#define LOAD(field, suffix) do {                                                    \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                           \
    block->field = load(dit, name, error, error_size);                              \
    if (!block->field) return 0;                                                    \
} while (0)
#define LORA(field, suffix) do {                                                    \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                           \
    block->field = load_lora(dit, name, error, error_size);                         \
    if (!block->field) return 0;                                                    \
} while (0)
    LOAD_NATIVE(norm1, "norm1.weight");
    LOAD_NATIVE(norm2, "norm2.weight");
    LORA(qkv, "attn.qkv_proj.weight");
    LOAD(q_norm, "attn.q_norm.weight");
    LOAD(k_norm, "attn.k_norm.weight");
    LORA(out, "attn.out_proj.weight");
    LORA(fc1, "mlp.fc1.weight");
    LORA(fc2, "mlp.fc2.weight");
#undef LOAD_NATIVE
#undef LOAD
#undef LORA
    return 1;
}

static int load_block_norms(h3_dit *dit, h3_dit_block *block,
                            const char *prefix,
                            char *error, size_t error_size) {
    char name[160];
#define LOAD_NATIVE(field, suffix) do {                         \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);       \
    block->field = load_native(dit, name, error, error_size);   \
    if (!block->field) return 0;                                \
} while (0)
#define LOAD(field, suffix) do {                                \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);       \
    block->field = load(dit, name, error, error_size);          \
    if (!block->field) return 0;                                \
} while (0)
    LOAD_NATIVE(norm1, "norm1.weight");
    LOAD_NATIVE(norm2, "norm2.weight");
    LOAD(q_norm, "attn.q_norm.weight");
    LOAD(k_norm, "attn.k_norm.weight");
#undef LOAD_NATIVE
#undef LOAD
    return 1;
}

static void free_block(h3_dit_block *block) {
    free_tensor(&block->norm1);
    free_tensor(&block->norm2);
    free_tensor(&block->qkv);
    free_tensor(&block->qkv_int8);
    free_tensor(&block->qkv_scales);
    free_tensor(&block->q_norm);
    free_tensor(&block->k_norm);
    free_tensor(&block->out);
    free_tensor(&block->out_int8);
    free_tensor(&block->out_scales);
    free_tensor(&block->fc1);
    free_tensor(&block->fc2);
    free_tensor(&block->fc1_int8);
    free_tensor(&block->fc1_scales);
    free_tensor(&block->fc2_int8);
    free_tensor(&block->fc2_scales);
}

static double stream_now(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) return 0.0;
    return (double)value.tv_sec + (double)value.tv_nsec * 1e-9;
}

static int compare_stream_sources(const void *left, const void *right) {
    const h3_dit_stream_source *a = left;
    const h3_dit_stream_source *b = right;
    int path = strcmp(a->weight.path, b->weight.path);
    if (path) return path;
    if (a->weight.file_offset < b->weight.file_offset) return -1;
    return a->weight.file_offset > b->weight.file_offset;
}

static int prepare_stream_source(h3_dit *dit,
                                 h3_dit_stream_source *source,
                                 const char *name, unsigned field,
                                 char *error, size_t error_size) {
    //source->path = NULL;
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(dit->weights, name, &header);
    if (!tensor) {
        fail(error, error_size, "required streaming weight is absent: %s",
             name);
        return 0;
    }
    uint64_t rows = tensor->shape[0];
    uint64_t cols = tensor->shape[1];
    if (!header || tensor->ndim != 2 || rows > SIZE_MAX / cols) {
        fail(error, error_size, "streaming weight has the wrong schema: %s",
             name);
        return 0;
    }
    source->field = field;
    source->weight.path = header->path;
    source->weight.file_offset = tensor->file_offset;
    source->weight.rows = rows;
    source->weight.cols = cols;

    if (!dit->loras[0]) return 1;
    const char *lora_a = h3_extension_replace(name, ".weight", ".lora_A.weight");
    const char *lora_b = h3_extension_replace(name, ".weight", ".lora_B.weight");
    if (!lora_a || !lora_b) goto end;
    const int LORA_MAX = 8;
    for (int i=0; i<LORA_MAX; i++) {
        source->lora_a[i].path = NULL;
        source->lora_b[i].path = NULL;
        const h3_weight_store *lora_store = dit->loras[i];
        if (!lora_store) goto end;
        tensor = h3_weight_find(lora_store, lora_a, &header);
        if (!tensor) goto end;
        source->lora_a[i].path = header->path;
        source->lora_a[i].file_offset = tensor->file_offset;
        source->lora_a[i].rows = tensor->shape[0];
        source->lora_a[i].cols = tensor->shape[1];
        tensor = h3_weight_find(lora_store, lora_a, &header);
        if (!tensor) goto end;
        source->lora_b[i].path = header->path;
        source->lora_b[i].file_offset = tensor->file_offset;
        source->lora_b[i].rows = tensor->shape[0];
        source->lora_b[i].cols = tensor->shape[1];
    }
end:
    free((void *)lora_a);
    free((void *)lora_b);
    return 1;
}

// TODO: Finish implementing lora for streaming
static int prepare_stream_layer(h3_dit *dit, unsigned layer,
                                char *error, size_t error_size) {
    char name[160];
    h3_dit_stream_layer *stream = &dit->stream_layers[layer];
#define SOURCE(index, field, suffix) do {                \
    snprintf(name, sizeof(name), "blocks.%u.%s", layer, suffix);                                \
    if (!prepare_stream_source(dit, &stream->sources[index], name, field, error, error_size))   \
        return 0;                                                                               \
} while (0)
    SOURCE(0, STREAM_QKV, "attn.qkv_proj.weight");
    SOURCE(1, STREAM_OUT, "attn.out_proj.weight");
    SOURCE(2, STREAM_FC1, "mlp.fc1.weight");
    SOURCE(3, STREAM_FC2, "mlp.fc2.weight");
#undef SOURCE
    qsort(stream->sources, STREAM_MATRICES, sizeof(stream->sources[0]),
          compare_stream_sources);
    return 1;
}

static int allocate_stream_slot(h3_dit *dit, h3_dit_block *slot,
                                char *error, size_t error_size) {
    h3_gpu_dtype dtype = dit->use_f16_dit ? H3_GPU_F16 : H3_GPU_BF16;
    slot->qkv = h3_gpu_tensor_new(dit->gpu, (size_t)INNER * 3 * HIDDEN, dtype);
    slot->out = h3_gpu_tensor_new(dit->gpu, (size_t)HIDDEN * INNER, dtype);
    slot->fc1 = h3_gpu_tensor_new(dit->gpu, (size_t)FFN * 2 * HIDDEN, dtype);
    slot->fc2 = h3_gpu_tensor_new(dit->gpu, (size_t)HIDDEN * FFN, dtype);
    if (!slot->qkv || !slot->out || !slot->fc1 || !slot->fc2) {
        fail(error, error_size, "cannot allocate stream layer slot: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    // Allocate enough space to hold the lora with the highest rank
    if (!dit->loras[0]) return 1;
    size_t rank[] = { 1, 1, 1, 1 };
    for (int i = 0; i < H3_MAX_LORAS; i++) {
        h3_weight_store *lora_store = dit->loras[i];
        if (!lora_store) break;
        for (int j = 0; j < STREAM_MATRICES; j++) {
            uint32_t rank_i_j = (uint32_t)dit->stream_layers[0].sources[j].lora_a[i].rows;
            rank[j] = rank[j] > rank_i_j ? rank[j] : rank_i_j;
        }
    }
    slot->lora.qkv_a = h3_gpu_tensor_new(dit->gpu, (size_t)rank[STREAM_QKV] * HIDDEN, dtype);
    slot->lora.qkv_b = h3_gpu_tensor_new(dit->gpu, (size_t)INNER * 3 * rank[STREAM_QKV], dtype);
    slot->lora.out_a = h3_gpu_tensor_new(dit->gpu, (size_t)rank[STREAM_OUT] * INNER, dtype);
    slot->lora.out_b = h3_gpu_tensor_new(dit->gpu, (size_t)HIDDEN * rank[STREAM_OUT], dtype);
    slot->lora.fc1_a = h3_gpu_tensor_new(dit->gpu, (size_t)rank[STREAM_FC1] * HIDDEN, dtype);
    slot->lora.fc1_b = h3_gpu_tensor_new(dit->gpu, (size_t)FFN * 2 * rank[STREAM_FC1], dtype);
    slot->lora.fc2_a = h3_gpu_tensor_new(dit->gpu, (size_t)rank[STREAM_FC2] * FFN, dtype);
    slot->lora.fc2_b = h3_gpu_tensor_new(dit->gpu, (size_t)HIDDEN * rank[STREAM_FC2], dtype);
    if (!slot->lora.qkv_a || !slot->lora.qkv_b || !slot->lora.out_a || !slot->lora.out_b ||
        !slot->lora.fc1_a || !slot->lora.fc1_b || !slot->lora.fc2_a || !slot->lora.fc2_b) {
        fail(error, error_size, "cannot allocate stream layer slot: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

typedef enum {
    STREAM_TYPE_WEIGHT = 0,
    STREAM_TYPE_LORA_A,
    STREAM_TYPE_LORA_B,
} stream_slot_type;

static h3_gpu_tensor *stream_slot_target(h3_dit_block *slot, unsigned field, stream_slot_type type) {
    if (type == STREAM_TYPE_WEIGHT) {
        if (field == STREAM_QKV) return slot->qkv;
        if (field == STREAM_OUT) return slot->out;
        if (field == STREAM_FC1) return slot->fc1;
        if (field == STREAM_FC2) return slot->fc2;
    }
    if (type == STREAM_TYPE_LORA_A) {
        if (field == STREAM_QKV) return slot->lora.qkv_a;
        if (field == STREAM_OUT) return slot->lora.out_a;
        if (field == STREAM_FC1) return slot->lora.fc1_a;
        if (field == STREAM_FC2) return slot->lora.fc2_a;
    }
    if (type == STREAM_TYPE_LORA_B) {
        if (field == STREAM_QKV) return slot->lora.qkv_b;
        if (field == STREAM_OUT) return slot->lora.out_b;
        if (field == STREAM_FC1) return slot->lora.fc1_b;
        if (field == STREAM_FC2) return slot->lora.fc2_b;
    }
    return NULL;
}

typedef struct {
    h3_dit *dit;
    unsigned layer;
    unsigned slot;
    int ok;
    uint64_t bytes;
    double seconds;
    char error[512];
} h3_dit_stream_job;

static int read_stream_layer(h3_dit_stream_job *job) {
    h3_dit_stream_layer *layer = &job->dit->stream_layers[job->layer];
    h3_dit_block *slot = &job->dit->stream_slots[job->slot];
    double started = stream_now();
    job->ok = 1;
    job->bytes = 0;
    job->error[0] = '\0';
    for (unsigned index = 0; index < STREAM_MATRICES; index++) {
        const h3_dit_stream_source *source = &layer->sources[index];
        h3_gpu_tensor *tensor = stream_slot_target(slot, source->field, STREAM_TYPE_WEIGHT);
        size_t elements = (size_t)(source->weight.rows * source->weight.cols);
        if (!tensor ||
            !h3_gpu_tensor_stream_file(tensor, source->weight.path,
                                       source->weight.file_offset, elements,
                                       job->error, sizeof(job->error))) {
            if (!job->error[0]) snprintf(job->error, sizeof(job->error), "invalid stream dest");
            job->ok = 0;
            break;
        }
        h3_dit *dit = job->dit;
        h3_gpu *gpu = dit->gpu;
        int use_f16_dit = dit->use_f16_dit;
        if (dit->loras[0]) {
            const int LORA_MAX = 8;
            for (int i=0; i<LORA_MAX; i++) {
                if (!source->lora_a[i].path || !source->lora_b[i].path) break;
                /* A zero strength skips the LoRA (validated non-negative at
                 * load, so h3_gpu_lora only ever sees scale > 0 here). */
                if (dit->lora_strengths[i] == 0.0f) continue;
                size_t rank = source->lora_a[i].rows;
                size_t elements_lora_a = (size_t)rank * source->weight.cols;
                size_t elements_lora_b = (size_t)source->weight.rows * rank;
                h3_gpu_tensor *lora_a = stream_slot_target(slot, source->field, STREAM_TYPE_LORA_A);
                h3_gpu_tensor *lora_b = stream_slot_target(slot, source->field, STREAM_TYPE_LORA_B);
                if (!h3_gpu_tensor_stream_file(lora_a, source->lora_a[i].path,
                                               source->lora_a[i].file_offset, elements_lora_a,
                                               job->error, sizeof(job->error)) ||
                    !h3_gpu_tensor_stream_file(lora_b, source->lora_b[i].path,
                                               source->lora_b[i].file_offset, elements_lora_b,
                                               job->error, sizeof(job->error))) {
                    if (!job->error[0]) snprintf(job->error, sizeof(job->error), "invalid stream dest (lora)");
                    job->ok = 0;
                    break;
                }
                h3_gpu_begin(gpu);
                if (use_f16_dit) h3_gpu_cast_bf16_to_f16_inplace(gpu, tensor, (uint32_t)elements);
                if (use_f16_dit) h3_gpu_cast_bf16_to_f16_inplace(gpu, lora_a, (uint32_t)elements_lora_a);
                if (use_f16_dit) h3_gpu_cast_bf16_to_f16_inplace(gpu, lora_b, (uint32_t)elements_lora_b);
                h3_gpu_lora(gpu, tensor, lora_b, lora_a, (uint32_t)source->weight.rows, (uint32_t)rank, (uint32_t)source->weight.cols, dit->lora_strengths[i]);
                h3_gpu_submit(gpu);
                size_t lora_elements = elements_lora_a + elements_lora_b;
                job->bytes += (uint64_t)lora_elements * use_f16_dit ? sizeof(float16_t) : sizeof(uint16_t);
            }
            job->bytes += (uint64_t)elements * use_f16_dit ? sizeof(float16_t) : sizeof(uint16_t);
        } else {
            h3_gpu_begin(gpu);
            if (use_f16_dit) h3_gpu_cast_bf16_to_f16_inplace(gpu, tensor, (uint32_t)elements);
            h3_gpu_submit(gpu);
            job->bytes += (uint64_t)elements * use_f16_dit ? sizeof(float16_t) : sizeof(uint16_t);
        }
    }
    job->seconds = stream_now() - started;
    return job->ok;
}

static void *read_stream_layer_thread(void *opaque) {
    read_stream_layer(opaque);
    return NULL;
}

static int quantize_block_mlp(h3_dit *dit, h3_dit_block *block,
                              char *error, size_t error_size) {
    block->fc1_int8 = h3_gpu_tensor_new(dit->gpu, (size_t)FFN * 2 * HIDDEN, H3_GPU_I8);
    block->fc1_scales = h3_gpu_tensor_new(dit->gpu, FFN * 2, H3_GPU_F32);
    block->fc2_int8 = h3_gpu_tensor_new(dit->gpu, (size_t)HIDDEN * FFN, H3_GPU_I8);
    block->fc2_scales = h3_gpu_tensor_new(dit->gpu, HIDDEN, H3_GPU_F32);
    int ok = block->fc1_int8 && block->fc1_scales &&
             block->fc2_int8 && block->fc2_scales &&
             h3_gpu_begin(dit->gpu) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->fc1_int8, block->fc1_scales, block->fc1,
                 FFN * 2, HIDDEN) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->fc2_int8, block->fc2_scales, block->fc2,
                 HIDDEN, FFN) &&
             h3_gpu_submit(dit->gpu);
    if (!ok) {
        fail(error, error_size, "cannot quantize DiT MLP weights: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->keep_bf16_mlp) {
        free_tensor(&block->fc1);
        free_tensor(&block->fc2);
    }
    return 1;
}

static int quantize_block_qkv(h3_dit *dit, h3_dit_block *block,
                              char *error, size_t error_size) {
    block->qkv_int8 = h3_gpu_tensor_new(
        dit->gpu, (size_t)INNER * 3 * HIDDEN, H3_GPU_I8);
    block->qkv_scales = h3_gpu_tensor_new(dit->gpu, INNER * 3, H3_GPU_F32);
    int ok = block->qkv_int8 && block->qkv_scales &&
             h3_gpu_begin(dit->gpu) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->qkv_int8, block->qkv_scales, block->qkv,
                 INNER * 3, HIDDEN) &&
             h3_gpu_submit(dit->gpu);
    if (!ok) {
        fail(error, error_size, "cannot quantize DiT QKV weight: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->keep_bf16_qkv) free_tensor(&block->qkv);
    return 1;
}

static int quantize_block_attention_out(h3_dit *dit, h3_dit_block *block,
                                        char *error, size_t error_size) {
    block->out_int8 = h3_gpu_tensor_new(
        dit->gpu, (size_t)HIDDEN * INNER, H3_GPU_I8);
    block->out_scales = h3_gpu_tensor_new(dit->gpu, HIDDEN, H3_GPU_F32);
    int ok = block->out_int8 && block->out_scales &&
             h3_gpu_begin(dit->gpu) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->out_int8, block->out_scales, block->out,
                 HIDDEN, INNER) &&
             h3_gpu_submit(dit->gpu);
    if (!ok) {
        fail(error, error_size,
             "cannot quantize DiT attention-output weight: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->keep_bf16_attention_out) free_tensor(&block->out);
    return 1;
}

static int run_refiner_block(h3_dit *dit, const h3_dit_block *weight,
                             h3_gpu_tensor *hidden, h3_gpu_tensor *norm,
                             h3_gpu_tensor *qkv, h3_gpu_tensor *query,
                             h3_gpu_tensor *key, h3_gpu_tensor *value,
                             h3_gpu_tensor *branch,
                             char *error, size_t error_size) {
    uint32_t rows = dit->text_rows;
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    OP(h3_gpu_rms_norm(dit->gpu, norm, hidden, weight->norm1, rows, HIDDEN, 1e-5f),
        "refiner attention norm");
    if (dit->use_f16_dit) {
        OP(h3_gpu_cast_bf16_to_f16_inplace(dit->gpu, norm, rows * HIDDEN),
        "refiner cast norm f16");
    }
    OP(h3_gpu_grouped_qkv_linear_rope(dit->gpu, query, key, value, qkv,
                                        norm, weight->qkv, weight->q_norm, weight->k_norm,
                                        weight->q_norm, weight->k_norm,
                                        rows, HIDDEN, HEADS, HEAD_DIM, 0, 1e-5f),
        "refiner QKV/norm/RoPE");
    OP(h3_gpu_sdpa(dit->gpu, qkv, query, key, value,
                   rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
        "refiner attention");
    if (dit->use_f16_dit) {
        OP(h3_gpu_tensor_set_dtype(norm, H3_GPU_BF16),
        "refiner set norm bf16");
        OP(h3_gpu_linear_f16_scale_64(dit->gpu, branch, qkv, weight->out, NULL,
                                      rows, INNER, HIDDEN),
        "refiner attention output (scale 64)");
    } else {
        OP(h3_gpu_linear(dit->gpu, branch, qkv, weight->out, NULL,
                         rows, INNER, HIDDEN),
        "refiner attention output");
    }
    OP(h3_gpu_add(dit->gpu, hidden, hidden, branch, rows * HIDDEN),
        "refiner attention residual");
    OP(h3_gpu_rms_norm(dit->gpu, norm, hidden, weight->norm2, rows,
                                HIDDEN, 1e-5f),
        "refiner MLP norm");
    if (dit->use_f16_dit) {
        OP(h3_gpu_mlp_f16_scale_256(dit->gpu, branch, norm, weight->fc1, weight->fc2,
                                    rows, HIDDEN, FFN, HIDDEN),
        "refiner fused MLP (scale 256)");
    } else {
        OP(h3_gpu_mlp(dit->gpu, branch, norm, weight->fc1, weight->fc2,
                      rows, HIDDEN, FFN, HIDDEN),
        "refiner fused MLP");
    }
    OP(h3_gpu_add(dit->gpu, hidden, hidden, branch, rows * HIDDEN),
        "refiner MLP residual");
#undef OP
    return 1;
}

static int refine_text(h3_dit *dit, const h3_text_embedding *text,
                       char *error, size_t error_size) {
    h3_gpu_tensor *source = h3_gpu_tensor_load(
        dit->gpu, text->values, text->tokens * TEXT_DIM, H3_GPU_BF16);
    h3_gpu_tensor *condition_w = load_native(dit, "condition_proj.weight", error, error_size);
    h3_gpu_tensor *condition_b = load_native(dit, "condition_proj.bias", error, error_size);
    h3_dit_block refiner[2];
    memset(refiner, 0, sizeof(refiner));
    h3_gpu_tensor *final_norm = NULL;
    h3_gpu_tensor *norm = NULL, *branch = NULL, *qkv = NULL;
    h3_gpu_tensor *query = NULL, *key = NULL, *value = NULL;
    int ok = source && condition_w && condition_b &&
        load_refiner_block(dit, &refiner[0], "token_refiner.blocks.0.", error, error_size) &&
        load_refiner_block(dit, &refiner[1], "token_refiner.blocks.1.", error, error_size);
    if (ok) final_norm = load_native(dit, "token_refiner.final_norm.weight", error, error_size);
    size_t rows = dit->text_rows;
    if (ok && final_norm) {
        h3_gpu_dtype dtype = dit->use_f16_dit ? H3_GPU_F16 : H3_GPU_BF16;
        dit->refined_text = h3_gpu_tensor_new(dit->gpu, rows * HIDDEN, H3_GPU_BF16);
        norm = h3_gpu_tensor_new(dit->gpu, rows * HIDDEN, H3_GPU_BF16);
        branch = h3_gpu_tensor_new(dit->gpu, rows * HIDDEN, H3_GPU_BF16);
        qkv = h3_gpu_tensor_new(dit->gpu, rows * INNER * 3, dtype);
        query = h3_gpu_tensor_new(dit->gpu, rows * INNER, dtype);
        key = h3_gpu_tensor_new(dit->gpu, rows * INNER, dtype);
        value = h3_gpu_tensor_new(dit->gpu, rows * INNER, dtype);
        // heads is aliased to qkv
        ok = dit->refined_text && norm && qkv && query && key && value && branch;
    }
    if (!ok) {
        if (!error || !*error)
            fail(error, error_size, "cannot allocate token-refiner tensors: %s",
                 h3_gpu_error(dit->gpu));
        goto cleanup;
    }
    ok = gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                "begin token refinement") &&
         gpu_op(dit, h3_gpu_linear(
             dit->gpu, dit->refined_text, source, condition_w, condition_b,
             dit->text_rows, TEXT_DIM, HIDDEN), error, error_size,
             "condition projection") &&
         run_refiner_block(dit, &refiner[0], dit->refined_text, norm, qkv,
             query, key, value, branch,
             error, error_size) &&
         run_refiner_block(dit, &refiner[1], dit->refined_text, norm, qkv,
             query, key, value, branch,
             error, error_size) &&
         gpu_op(dit, h3_gpu_rms_norm(
             dit->gpu, dit->refined_text, dit->refined_text, final_norm,
             dit->text_rows, HIDDEN, 1e-5f), error, error_size,
             "refiner final norm") &&
         gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                "submit token refinement");
cleanup:
    free_tensor(&source);
    free_tensor(&condition_w);
    free_tensor(&condition_b);
    free_block(&refiner[0]);
    free_block(&refiner[1]);
    free_tensor(&final_norm);
    free_tensor(&norm);
    free_tensor(&qkv);
    free_tensor(&query);
    free_tensor(&key);
    free_tensor(&value);
    free_tensor(&branch);
    return ok;
}

static int prepare_rope(h3_dit *dit, char *error, size_t error_size) {
    h3_gpu_tensor *inverse_tensor = load(dit, "rope.inv_freq", error, error_size);
    float inverse[ROPE_FREQS];
    if (!inverse_tensor ||
        !h3_gpu_tensor_read(inverse_tensor, inverse, ROPE_FREQS)) {
        free_tensor(&inverse_tensor);
        if (!error || !*error) fail(error, error_size, "cannot read RoPE frequencies");
        return 0;
    }
    free_tensor(&inverse_tensor);
    float spatial_scale = dit->spatial_rope_scale;
    size_t count = (size_t)dit->sequence * ROPE_HALF;
    size_t reduced_count = dit->token_reduction ?
        (size_t)dit->reduced_sequence * ROPE_HALF : 0;
    float *cosines = malloc(count * sizeof(*cosines));
    float *sines = malloc(count * sizeof(*sines));
    float *reduced_cosines = reduced_count ?
        malloc(reduced_count * sizeof(*reduced_cosines)) : NULL;
    float *reduced_sines = reduced_count ?
        malloc(reduced_count * sizeof(*reduced_sines)) : NULL;
    if (!cosines || !sines ||
        (reduced_count && (!reduced_cosines || !reduced_sines))) {
        free(cosines);
        free(sines);
        free(reduced_cosines);
        free(reduced_sines);
        fail(error, error_size, "out of memory allocating DiT RoPE tables");
        return 0;
    }
    for (uint32_t row = 0; row < dit->sequence; row++) {
        float axes[] = {(float)dit->layout->positions[row].t,
                        (float)dit->layout->positions[row].h * spatial_scale,
                        (float)dit->layout->positions[row].w * spatial_scale};
        for (uint32_t axis = 0; axis < 3; axis++) {
            for (uint32_t frequency = 0; frequency < ROPE_FREQS; frequency++) {
                size_t index = (size_t)row * ROPE_HALF +
                               axis * ROPE_FREQS + frequency;
                float angle = axes[axis] * inverse[frequency];
                cosines[index] = cosf(angle);
                sines[index] = sinf(angle);
            }
        }
    }
    for (uint32_t row = 0; row < dit->reduced_sequence; row++) {
        uint32_t first, second;
        token_pool_sources(dit, row, &first, &second);
        float axes[] = {
            (float)((dit->layout->positions[first].t +
                     dit->layout->positions[second].t) * 0.5),
            (float)((dit->layout->positions[first].h +
                     dit->layout->positions[second].h) * 0.5) * spatial_scale,
            (float)((dit->layout->positions[first].w +
                     dit->layout->positions[second].w) * 0.5) * spatial_scale
        };
        for (uint32_t axis = 0; axis < 3; axis++) {
            for (uint32_t frequency = 0; frequency < ROPE_FREQS; frequency++) {
                size_t index = (size_t)row * ROPE_HALF +
                               axis * ROPE_FREQS + frequency;
                float angle = axes[axis] * inverse[frequency];
                reduced_cosines[index] = cosf(angle);
                reduced_sines[index] = sinf(angle);
            }
        }
    }
    h3_gpu_tensor *cos_f32 = h3_gpu_tensor_load(dit->gpu, cosines, count, H3_GPU_F32);
    h3_gpu_tensor *sin_f32 = h3_gpu_tensor_load(dit->gpu, sines, count, H3_GPU_F32);
    h3_gpu_tensor *reduced_cos_f32 = reduced_count ?
        h3_gpu_tensor_load(dit->gpu, reduced_cosines, reduced_count, H3_GPU_F32) : NULL;
    h3_gpu_tensor *reduced_sin_f32 = reduced_count ?
        h3_gpu_tensor_load(dit->gpu, reduced_sines, reduced_count, H3_GPU_F32) : NULL;
    free(cosines);
    free(sines);
    free(reduced_cosines);
    free(reduced_sines);
    h3_gpu_dtype dtype = dit->use_f16_dit ? H3_GPU_F16 : H3_GPU_BF16;
    dit->rope_cos = h3_gpu_tensor_new(dit->gpu, count, dtype);
    dit->rope_sin = h3_gpu_tensor_new(dit->gpu, count, dtype);
    if (reduced_count) {
        dit->reduced_rope_cos = h3_gpu_tensor_new(dit->gpu, reduced_count, dtype);
        dit->reduced_rope_sin = h3_gpu_tensor_new(dit->gpu, reduced_count, dtype);
    }
    int ok = cos_f32 && sin_f32 && dit->rope_cos && dit->rope_sin &&
        (!reduced_count || (reduced_cos_f32 && reduced_sin_f32 &&
                            dit->reduced_rope_cos &&
                            dit->reduced_rope_sin));
    if (ok) {
        ok = gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                    "begin RoPE setup") &&
            gpu_op(dit, h3_gpu_cast(
                 dit->gpu, dit->rope_cos, cos_f32, (uint32_t)count),
                 error, error_size, "RoPE cosine cast") &&
            gpu_op(dit, h3_gpu_cast(
                 dit->gpu, dit->rope_sin, sin_f32, (uint32_t)count),
                 error, error_size, "RoPE sine cast");
        if (ok && reduced_count) {
            ok = gpu_op(dit, h3_gpu_cast(
                     dit->gpu, dit->reduced_rope_cos, reduced_cos_f32,
                     (uint32_t)reduced_count), error, error_size,
                     "reduced RoPE cosine cast") &&
                gpu_op(dit, h3_gpu_cast(
                     dit->gpu, dit->reduced_rope_sin, reduced_sin_f32,
                     (uint32_t)reduced_count), error, error_size,
                     "reduced RoPE sine cast");
        }
        if (ok) ok =
             gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                    "submit RoPE setup");
    } else if (!error || !*error) {
        fail(error, error_size, "cannot allocate DiT RoPE buffers: %s",
             h3_gpu_error(dit->gpu));
    }
    free_tensor(&cos_f32);
    free_tensor(&sin_f32);
    free_tensor(&reduced_cos_f32);
    free_tensor(&reduced_sin_f32);
    return ok;
}

static void free_rope(h3_dit *dit) {
    free_tensor(&dit->rope_cos);
    free_tensor(&dit->rope_sin);
    free_tensor(&dit->reduced_rope_cos);
    free_tensor(&dit->reduced_rope_sin);
}

static int prepare_maps(h3_dit *dit, const h3_text_embedding *text,
                        char *error, size_t error_size) {
    int steps = h3_dit_schedule_steps(dit->schedule);
    dit->row_maps = calloc((size_t)steps, sizeof(*dit->row_maps));
    if (dit->token_reduction)
        dit->reduced_row_maps = calloc((size_t)steps,
                                       sizeof(*dit->reduced_row_maps));
    dit->final_audio_maps = calloc((size_t)steps,
                                   sizeof(*dit->final_audio_maps));
    dit->final_video_maps = calloc((size_t)steps,
                                   sizeof(*dit->final_video_maps));
    uint32_t *rows = malloc((size_t)dit->sequence * sizeof(*rows));
    uint32_t *reduced = dit->token_reduction ?
        malloc((size_t)dit->reduced_sequence * sizeof(*reduced)) : NULL;
    uint32_t *audio = malloc((size_t)dit->audio_rows * sizeof(*audio));
    uint32_t *video = malloc((size_t)dit->video_rows * sizeof(*video));
    if (!dit->row_maps || !dit->final_audio_maps || !dit->final_video_maps ||
        (dit->token_reduction && (!dit->reduced_row_maps || !reduced)) ||
        !rows || !audio || !video) {
        fail(error, error_size, "out of memory allocating modulation row maps");
        free(rows); free(reduced); free(audio); free(video);
        return 0;
    }
    for (int step = 0; step < steps; step++) {
        if (!h3_dit_schedule_row_map(dit->schedule, step, dit->layout,
                                     text->tags, text->tokens, rows,
                                     dit->sequence)) {
            fail(error, error_size, "cannot construct modulation row map");
            free(rows); free(reduced); free(audio); free(video);
            return 0;
        }
        if (dit->token_reduction) {
            for (uint32_t row = 0; row < dit->reduced_sequence; row++) {
                uint32_t first, second;
                token_pool_sources(dit, row, &first, &second);
                (void)second;
                reduced[row] = rows[first];
            }
            dit->reduced_row_maps[step] = h3_gpu_tensor_load(
                dit->gpu, reduced, dit->reduced_sequence, H3_GPU_U32);
        }
        uint32_t audio_row = h3_dit_schedule_audio_row(dit->schedule, step);
        uint32_t video_row = h3_dit_schedule_video_row(dit->schedule, step);
        for (uint32_t index = 0; index < dit->audio_rows; index++)
            audio[index] = audio_row;
        for (uint32_t index = 0; index < dit->video_rows; index++)
            video[index] = video_row;
        dit->row_maps[step] = h3_gpu_tensor_load(
            dit->gpu, rows, dit->sequence, H3_GPU_U32);
        dit->final_audio_maps[step] = h3_gpu_tensor_load(
            dit->gpu, audio, dit->audio_rows, H3_GPU_U32);
        dit->final_video_maps[step] = h3_gpu_tensor_load(
            dit->gpu, video, dit->video_rows, H3_GPU_U32);
        if (!dit->row_maps[step] ||
            (dit->token_reduction && !dit->reduced_row_maps[step]) ||
            !dit->final_audio_maps[step] ||
            !dit->final_video_maps[step]) {
            fail(error, error_size, "cannot allocate modulation row maps: %s",
                 h3_gpu_error(dit->gpu));
            free(rows); free(reduced); free(audio); free(video);
            return 0;
        }
    }
    free(rows); free(reduced); free(audio); free(video);
    return 1;
}

static void free_maps(h3_dit *dit) {
    int steps = h3_dit_schedule_steps(dit->schedule);
    if (dit->row_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->row_maps[step]);
    if (dit->reduced_row_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->reduced_row_maps[step]);
    if (dit->final_audio_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->final_audio_maps[step]);
    if (dit->final_video_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->final_video_maps[step]);
    free(dit->row_maps);            dit->row_maps = NULL;
    free(dit->reduced_row_maps);    dit->reduced_row_maps = NULL;
    free(dit->final_audio_maps);    dit->final_audio_maps = NULL;
    free(dit->final_video_maps);    dit->final_video_maps = NULL;
}

static int prepare_projection_maps(h3_dit *dit, char *error,
                                   size_t error_size) {
    unsigned video_segments = 0, audio_segments = 0;
    for (size_t index = 0; index < dit->layout->segment_count; index++) {
        h3_segment_kind kind = dit->layout->segments[index].kind;
        if (kind == H3_SEG_COND || kind == H3_SEG_REF_IMAGE ||
            kind == H3_SEG_VIDEO)
            video_segments++;
        else if (kind != H3_SEG_TEXT)
            audio_segments++;
    }
    uint32_t *video = video_segments > 1 ?
        malloc((size_t)dit->video_total_rows * sizeof(*video)) : NULL;
    uint32_t *audio = audio_segments > 1 ?
        malloc((size_t)dit->audio_total_rows * sizeof(*audio)) : NULL;
    if ((video_segments > 1 && !video) || (audio_segments > 1 && !audio)) {
        free(video); free(audio);
        fail(error, error_size, "out of memory allocating projection maps");
        return 0;
    }
    size_t video_offset = 0, audio_offset = 0;
    for (size_t index = 0; index < dit->layout->segment_count; index++) {
        const h3_segment *segment = &dit->layout->segments[index];
        size_t rows = segment->stop - segment->start;
        if (segment->kind == H3_SEG_COND ||
            segment->kind == H3_SEG_REF_IMAGE ||
            segment->kind == H3_SEG_VIDEO) {
            for (size_t row = 0; video && row < rows; row++)
                video[video_offset + row] = (uint32_t)(segment->start + row);
            video_offset += rows;
        } else if (segment->kind != H3_SEG_TEXT) {
            for (size_t row = 0; audio && row < rows; row++)
                audio[audio_offset + row] = (uint32_t)(segment->start + row);
            audio_offset += rows;
        }
    }
    if (video_offset != dit->video_total_rows ||
        audio_offset != dit->audio_total_rows) {
        free(video); free(audio);
        fail(error, error_size, "projection map rows are inconsistent");
        return 0;
    }
    if (video)
        dit->video_projection_map = h3_gpu_tensor_load(
            dit->gpu, video, dit->video_total_rows, H3_GPU_U32);
    if (audio)
        dit->audio_projection_map = h3_gpu_tensor_load(
            dit->gpu, audio, dit->audio_total_rows, H3_GPU_U32);
    free(video); free(audio);
    if ((video_segments > 1 && !dit->video_projection_map) ||
        (audio_segments > 1 && !dit->audio_projection_map)) {
        fail(error, error_size, "cannot allocate projection map tensors: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static void free_projection_maps(h3_dit *dit) {
    free_tensor(&dit->video_projection_map);
    free_tensor(&dit->audio_projection_map);
}

static int prepare_token_reduction_maps(h3_dit *dit, char *error,
                                        size_t error_size) {
    if (!dit->token_reduction) return 1;
    size_t pair_count = (size_t)dit->reduced_sequence * 2;
    uint32_t *pairs = malloc(pair_count * sizeof(*pairs));
    uint32_t *baseline_indices = malloc(
        (size_t)dit->reduced_sequence * sizeof(*baseline_indices));
    uint32_t *parents = malloc((size_t)dit->sequence * sizeof(*parents));
    if (!pairs || !baseline_indices || !parents) {
        free(pairs);
        free(baseline_indices);
        free(parents);
        fail(error, error_size,
             "out of memory allocating token-reduction maps");
        return 0;
    }
    uint32_t baseline_row = 0;
    for (uint32_t row = 0; row < dit->reduced_sequence; row++) {
        token_pool_sources(dit, row, &pairs[(size_t)row * 2],
                           &pairs[(size_t)row * 2 + 1]);
        baseline_indices[row] =
            row >= dit->video_target_start &&
            pairs[(size_t)row * 2] != pairs[(size_t)row * 2 + 1] ?
                baseline_row++ : UINT32_MAX;
    }
    if (baseline_row != dit->token_baseline_rows) {
        free(pairs);
        free(baseline_indices);
        free(parents);
        fail(error, error_size, "token-reduction baseline map is inconsistent");
        return 0;
    }
    for (uint32_t row = 0; row < dit->sequence; row++)
        parents[row] = token_reduced_parent(dit, row);
    dit->token_pool_pairs = h3_gpu_tensor_load(
        dit->gpu, pairs, pair_count, H3_GPU_U32);
    dit->token_baseline_indices = h3_gpu_tensor_load(
        dit->gpu, baseline_indices, dit->reduced_sequence, H3_GPU_U32);
    dit->token_expand_parents = h3_gpu_tensor_load(
        dit->gpu, parents, dit->sequence, H3_GPU_U32);
    free(pairs);
    free(baseline_indices);
    free(parents);
    if (!dit->token_pool_pairs || !dit->token_baseline_indices ||
        !dit->token_expand_parents) {
        fail(error, error_size,
             "cannot allocate token-reduction map tensors: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static void free_token_reduction_maps(h3_dit *dit) {
    free_tensor(&dit->token_pool_pairs);
    free_tensor(&dit->token_baseline_indices);
    free_tensor(&dit->token_expand_parents);
}

static int prepare_previous_velocities(h3_dit *dit, char *error,
                                      size_t error_size) {
    if (dit->previous_video_velocity && dit->previous_audio_velocity) return 1;
    free_tensor(&dit->previous_video_velocity);
    free_tensor(&dit->previous_audio_velocity);
    dit->previous_video_velocity = h3_gpu_tensor_new(
        dit->gpu, (size_t)dit->video_rows * VIDEO_PATCH, H3_GPU_BF16);
    dit->previous_audio_velocity = h3_gpu_tensor_new(
        dit->gpu, (size_t)dit->audio_rows * AUDIO_CHANNELS, H3_GPU_BF16);
    if (dit->previous_video_velocity && dit->previous_audio_velocity) return 1;
    free_tensor(&dit->previous_video_velocity);
    free_tensor(&dit->previous_audio_velocity);
    fail(error, error_size, "cannot allocate GPU Euler velocity cache: %s",
         h3_gpu_error(dit->gpu));
    return 0;
}

static void free_previous_velocities(h3_dit *dit) {
    free_tensor(&dit->previous_video_velocity);
    free_tensor(&dit->previous_audio_velocity);
}

static void configure_active_blocks(h3_dit *dit, unsigned active) {
    memset(dit->block_active, 1, sizeof(dit->block_active));
    dit->active_block_count = active;
    unsigned skipped = H3_DIT_BLOCKS - active;
    for (unsigned index = 0; index < skipped; index++) {
        unsigned block = ((2 * index + 1) * H3_DIT_BLOCKS) / (2 * skipped);
        if (block == 0) block = 1;
        if (block >= H3_DIT_BLOCKS - 1) block = H3_DIT_BLOCKS - 2;
        dit->block_active[block] = 0;
    }
}

static unsigned first_active_block(const h3_dit *dit) {
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
        if (dit->block_active[block]) return block;
    return H3_DIT_BLOCKS;
}

static unsigned next_active_block(const h3_dit *dit, unsigned current) {
    for (unsigned block = current + 1; block < H3_DIT_BLOCKS; block++)
        if (dit->block_active[block]) return block;
    return H3_DIT_BLOCKS;
}

static void configure_gate_ranked_blocks(h3_dit *dit) {
    const char *policy = getenv("H3_DIT_LAYER_POLICY");
    if ((policy && !strcmp(policy, "uniform")) ||
        dit->active_block_count == H3_DIT_BLOCKS) return;
    typedef struct { unsigned block; double score; } block_score;
    /* The first two and final blocks establish/close the residual stream.
     * Block 1 has a small gate but proved structurally essential in decoded
     * A/B renders, so magnitude ranking must not treat it as disposable. */
    block_score scores[H3_DIT_BLOCKS - 3];
    for (unsigned block = 2; block + 1 < H3_DIT_BLOCKS; block++) {
        double score = h3_dit_schedule_gate_score(dit->schedule, block);
        if (score < 0.0) return;
        scores[block - 2] = (block_score){block, score};
    }
    unsigned count = H3_DIT_BLOCKS - 3;
    for (unsigned left = 0; left < count; left++) {
        unsigned least = left;
        for (unsigned right = left + 1; right < count; right++)
            if (scores[right].score < scores[least].score) least = right;
        block_score temporary = scores[left];
        scores[left] = scores[least];
        scores[least] = temporary;
    }
    memset(dit->block_active, 1, sizeof(dit->block_active));
    unsigned skipped = H3_DIT_BLOCKS - dit->active_block_count;
    for (unsigned index = 0; index < skipped; index++)
        dit->block_active[scores[index].block] = 0;
    if (getenv("H3_PROFILE")) {
        fprintf(stderr, "h3: gate-ranked DiT skips");
        for (unsigned index = 0; index < skipped; index++)
            fprintf(stderr, " %u(%.4g)", scores[index].block,
                    scores[index].score);
        fputc('\n', stderr);
    }
}

static int load_core(h3_dit *dit, h3_dit_progress progress, void *opaque,
                     char *error, size_t error_size) {
    for (unsigned index = 0; index < H3_DIT_BLOCKS; index++) {
        if (!dit->block_active[index]) {
            report(progress, opaque, "load transformer core", (int)index + 1,
                   H3_DIT_BLOCKS);
            continue;
        }
        char prefix[64];
        snprintf(prefix, sizeof(prefix), "blocks.%u.", index);
        if (dit->ssd_streaming) {
            if (!load_block_norms(dit, &dit->blocks[index], prefix,
                                  error, error_size) ||
                !prepare_stream_layer(dit, index, error, error_size))
                return 0;
        } else {
            if (!load_block(dit, &dit->blocks[index], prefix,
                            error, error_size)) return 0;
            if (dit->int8_mlp &&
                !quantize_block_mlp(dit, &dit->blocks[index],
                                    error, error_size)) return 0;
            if (dit->int8_qkv &&
                !quantize_block_qkv(dit, &dit->blocks[index],
                                    error, error_size)) return 0;
            if (dit->int8_attention_out &&
                !quantize_block_attention_out(
                    dit, &dit->blocks[index], error, error_size)) return 0;
        }
        report(progress, opaque, "load transformer core", (int)index + 1,
               H3_DIT_BLOCKS);
    }
    if (dit->ssd_streaming) {
        if (!allocate_stream_slot(dit, &dit->stream_slots[0],
                                  error, error_size) ||
            !allocate_stream_slot(dit, &dit->stream_slots[1],
                                  error, error_size)) return 0;
        unsigned first = first_active_block(dit);
        if (first == H3_DIT_BLOCKS) {
            fail(error, error_size, "SSD stream has no active DiT block");
            return 0;
        }
        h3_dit_stream_job job = {
            .dit = dit, .layer = first, .slot = 0
        };
        if (!read_stream_layer(&job)) {
            fail(error, error_size, "cannot prime DiT SSD stream: %s",
                 job.error);
            return 0;
        }
        dit->stream_ready_layer = first;
        dit->stream_ready_slot = 0;
        dit->stream_bytes += job.bytes;
        dit->stream_read_seconds += job.seconds;
    }
    dit->video_patch_w = load(dit, "video_patch_proj.weight", error, error_size);
    dit->video_patch_b = load(dit, "video_patch_proj.bias", error, error_size);
    dit->audio_patch_w = load(dit, "audio_patch_proj.weight", error, error_size);
    dit->audio_patch_b = load(dit, "audio_patch_proj.bias", error, error_size);
    dit->final_norm = load_native(dit, "final_layer.norm.weight", error, error_size);
    dit->final_video_w = load(dit, "final_layer.video_out.weight", error, error_size);
    dit->final_video_b = load(dit, "final_layer.video_out.bias", error, error_size);
    dit->final_audio_w = load(dit, "final_layer.audio_out.weight", error, error_size);
    dit->final_audio_b = load(dit, "final_layer.audio_out.bias", error, error_size);
    if (dit->bf16_final &&
        dit->final_video_w && dit->final_video_b &&
        dit->final_audio_w && dit->final_audio_b) {
        h3_gpu_tensor *source[4] = {
            dit->final_video_w, dit->final_video_b,
            dit->final_audio_w, dit->final_audio_b
        };
        size_t elements[4] = {
            (size_t)VIDEO_PATCH * HIDDEN, VIDEO_PATCH,
            (size_t)AUDIO_CHANNELS * HIDDEN, AUDIO_CHANNELS
        };
        h3_gpu_tensor *target[4] = {0};
        int ok = 1;
        for (unsigned index = 0; index < 4; index++) {
            target[index] = h3_gpu_tensor_new(dit->gpu, elements[index], H3_GPU_BF16);
            if (!target[index]) ok = 0;
        }
        if (ok) ok = h3_gpu_begin(dit->gpu);
        for (unsigned index = 0; ok && index < 4; index++)
            ok = h3_gpu_cast(dit->gpu, target[index], source[index], (uint32_t)elements[index]);
        if (ok) ok = h3_gpu_submit(dit->gpu);
        if (ok) {
            for (unsigned index = 0; index < 4; index++)
                h3_gpu_tensor_free(source[index]);
            dit->final_video_w = target[0];
            dit->final_video_b = target[1];
            dit->final_audio_w = target[2];
            dit->final_audio_b = target[3];
        } else {
            for (unsigned index = 0; index < 4; index++)
                h3_gpu_tensor_free(target[index]);
            fail(error, error_size, "cannot convert DiT final weights: %s", h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    return dit->video_patch_w && dit->video_patch_b &&
           dit->audio_patch_w && dit->audio_patch_b &&
           dit->final_norm &&
           dit->final_video_w && dit->final_video_b &&
           dit->final_audio_w && dit->final_audio_b;
}

void free_core(h3_dit *dit) {
    free_tensor(&dit->video_patch_w); free_tensor(&dit->video_patch_b);
    free_tensor(&dit->audio_patch_w); free_tensor(&dit->audio_patch_b);
    free_tensor(&dit->final_norm);
    free_tensor(&dit->final_video_w); free_tensor(&dit->final_video_b);
    free_tensor(&dit->final_audio_w); free_tensor(&dit->final_audio_b);
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
        free_block(&dit->blocks[block]);
    free_block(&dit->stream_slots[0]);
    free_block(&dit->stream_slots[1]);
}

static int allocate_activations(h3_dit *dit, char *error, size_t error_size) {
    size_t sequence = dit->sequence;
    size_t audio = dit->audio_rows;
    size_t video = dit->video_rows;
    size_t audio_total = dit->audio_total_rows;
    size_t video_total = dit->video_total_rows;
    dit->activation_aliases = !getenv("H3_DISABLE_DIT_ACTIVATION_ALIAS");
    dit->fused_patch_projection =
        !getenv("H3_DISABLE_FUSED_PATCH_CAST") && !getenv("H3_SCALAR_PATCH");
    dit->fused_patch_pack = dit->fused_patch_projection &&
        !getenv("H3_DISABLE_FUSED_PATCH_PACK");
    h3_gpu_dtype dtype = dit->use_f16_dit ? H3_GPU_F16 : H3_GPU_BF16;
#define DTYPE(field, elements) dit->field = h3_gpu_tensor_new(dit->gpu, (elements), dtype)
#define BF16(field, elements)  dit->field = h3_gpu_tensor_new(dit->gpu, (elements), H3_GPU_BF16)
#define F32(field, elements)   dit->field = h3_gpu_tensor_new(dit->gpu, (elements), H3_GPU_F32)
    F32(video_input, video_total * VIDEO_PATCH);
    F32(audio_input, audio_total * AUDIO_CHANNELS);
    BF16(hidden, sequence * HIDDEN);
    BF16(mod_attention, sequence * HIDDEN);
    DTYPE(qkv, sequence * INNER * 3);
    DTYPE(query, sequence * INNER);
    DTYPE(key, sequence * INNER);
    DTYPE(value, sequence * INNER);
    BF16(attention_output, sequence * HIDDEN);
    F32(final_audio_inverse, audio);
    F32(final_video_inverse, video);
    BF16(audio_output_bf16, audio * AUDIO_CHANNELS);
    BF16(video_output_bf16, video * VIDEO_PATCH);
#undef DTYPE
#undef BF16
#undef F32
    if (!dit->video_input || !dit->audio_input ||
        !dit->hidden || !dit->mod_attention ||
        !dit->qkv || !dit->query ||
        !dit->key || !dit->value ||
        !dit->attention_output ||
        !dit->final_audio_inverse || !dit->final_video_inverse ||
        !dit->audio_output_bf16 || !dit->video_output_bf16 ) {
        fail(error, error_size, "cannot allocate DiT activations: %s",
            h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->fused_patch_pack) {
        dit->video_projected = h3_gpu_tensor_new(
            dit->gpu, video_total * HIDDEN, H3_GPU_BF16);
        dit->audio_projected = h3_gpu_tensor_new(
            dit->gpu, audio_total * HIDDEN, H3_GPU_BF16);
        if (!dit->video_projected || !dit->audio_projected) {
            fail(error, error_size,
                 "cannot allocate packed patch projections: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->fused_patch_projection) {
        dit->video_projected_f32 = h3_gpu_tensor_new(
            dit->gpu, video_total * HIDDEN, H3_GPU_F32);
        dit->audio_projected_f32 = h3_gpu_tensor_new(
            dit->gpu, audio_total * HIDDEN, H3_GPU_F32);
        if (!dit->video_projected_f32 || !dit->audio_projected_f32) {
            fail(error, error_size,
                 "cannot allocate separate patch projections: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->activation_aliases) {
        dit->attention_heads = dit->qkv;
        dit->mod_mlp = dit->mod_attention;
        dit->mlp_output = NULL;
    } else {
        dit->attention_heads = h3_gpu_tensor_new(
            dit->gpu, sequence * INNER, H3_GPU_BF16);
        dit->mod_mlp = h3_gpu_tensor_new(
            dit->gpu, sequence * HIDDEN, H3_GPU_BF16);
        dit->mlp_output = h3_gpu_tensor_new(
            dit->gpu, sequence * HIDDEN, H3_GPU_BF16);
    }
    if (!dit->attention_heads || !dit->mod_mlp ||
        (!dit->activation_aliases && !dit->mlp_output)) {
        fail(error, error_size,
             "cannot allocate DiT activation buffers: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (getenv("H3_DISABLE_FUSED_FINAL_SLICE")) {
        dit->final_audio_input = h3_gpu_tensor_new(
            dit->gpu, audio * HIDDEN, H3_GPU_BF16);
        dit->final_video_input = h3_gpu_tensor_new(
            dit->gpu, video * HIDDEN, H3_GPU_BF16);
        if (!dit->final_audio_input || !dit->final_video_input) {
            fail(error, error_size,
                 "cannot allocate separate final DiT slices: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->bf16_final || getenv("H3_DISABLE_FUSED_FINAL_HEAD") ||
        getenv("H3_DISABLE_FUSED_FINAL_SLICE")) {
        dit->final_audio_norm = h3_gpu_tensor_new(
            dit->gpu, audio * HIDDEN, H3_GPU_BF16);
        dit->final_video_norm = h3_gpu_tensor_new(
            dit->gpu, video * HIDDEN, H3_GPU_BF16);
        if (!dit->final_audio_norm || !dit->final_video_norm) {
            fail(error, error_size,
                 "cannot allocate separate final DiT normalization: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->bf16_final) {
        dit->final_audio_f32 = h3_gpu_tensor_new(
            dit->gpu, audio * HIDDEN, H3_GPU_F32);
        dit->final_video_f32 = h3_gpu_tensor_new(
            dit->gpu, video * HIDDEN, H3_GPU_F32);
        dit->audio_output = h3_gpu_tensor_new(
            dit->gpu, audio * AUDIO_CHANNELS, H3_GPU_F32);
        dit->video_output = h3_gpu_tensor_new(
            dit->gpu, video * VIDEO_PATCH, H3_GPU_F32);
        if (!dit->final_audio_f32 || !dit->final_video_f32 ||
            !dit->audio_output || !dit->video_output) {
            fail(error, error_size,
                 "cannot allocate F32 DiT final activations: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->fused_mlp) {
        dit->fc1 = h3_gpu_tensor_new(dit->gpu, sequence * FFN * 2, H3_GPU_BF16);
    }
    if (!dit->fused_mlp || dit->nax_mlp || dit->int8_mlp) {
        dit->activated = h3_gpu_tensor_new(dit->gpu, sequence * FFN, H3_GPU_BF16);
        if ((!dit->fused_mlp && !dit->fc1) || !dit->activated) {
            fail(error, error_size,
                 "cannot allocate diagnostic DiT MLP tensors: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->int8_mlp || dit->int8_qkv || dit->int8_attention_out) {
        size_t padded_sequence = (sequence + 127) & ~(size_t)127;
        dit->int8_activation = h3_gpu_tensor_new(
            dit->gpu, padded_sequence * FFN, H3_GPU_I8);
        dit->int8_activation_scales = h3_gpu_tensor_new(
            dit->gpu, padded_sequence * (FFN / 1024), H3_GPU_F32);
        if (!dit->int8_activation || !dit->int8_activation_scales) {
            fail(error, error_size,
                 "cannot allocate int8 DiT activation arena: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->token_reduction) {
        size_t full_elements = sequence * HIDDEN;
        size_t qkv_capacity = sequence * INNER * 3;
        size_t qkv_used = (size_t)dit->reduced_sequence * INNER * 3;
        size_t baseline_elements =
            (size_t)dit->token_baseline_rows * HIDDEN;
        size_t attention_capacity = sequence * HIDDEN;
        size_t attention_used =
            (size_t)dit->reduced_sequence * HIDDEN;
        dit->token_original_in_qkv =
            qkv_used <= qkv_capacity &&
            full_elements <= qkv_capacity - qkv_used &&
            qkv_used <= UINT32_MAX &&
            full_elements <= UINT32_MAX - qkv_used;
        if (dit->token_original_in_qkv)
            dit->token_original_offset = qkv_used;
        else
            dit->token_original = h3_gpu_tensor_new(
                dit->gpu, full_elements, H3_GPU_BF16);
        dit->token_baseline_offset = attention_used;
        if (attention_used > attention_capacity ||
            baseline_elements > attention_capacity - attention_used ||
            attention_used > UINT32_MAX ||
            baseline_elements > UINT32_MAX - attention_used ||
            (!dit->token_original_in_qkv && !dit->token_original)) {
            fail(error, error_size,
                 "cannot allocate token-reduction residual state: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->core_reuse > 1) {
        dit->core_input = h3_gpu_tensor_new(
            dit->gpu, sequence * HIDDEN, H3_GPU_BF16);
        dit->core_residual = h3_gpu_tensor_new(
            dit->gpu, sequence * HIDDEN, H3_GPU_BF16);
        if (!dit->core_input || !dit->core_residual) {
            fail(error, error_size,
                 "cannot allocate DiT core residual cache: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    return 1;
}

static void free_activations(h3_dit *dit) {
#define FREE(field) free_tensor(&dit->field)
    if (dit->activation_aliases) {
        dit->attention_heads = NULL;
        dit->mod_mlp = NULL;
    }
    FREE(video_input); FREE(audio_input);
    FREE(video_projected_f32); FREE(audio_projected_f32);
    FREE(video_projected); FREE(audio_projected);
    //FREE(video_projection_map); FREE(audio_projection_map);
    FREE(hidden);
    FREE(core_input); FREE(core_residual);
    FREE(mod_attention); FREE(qkv); FREE(query); FREE(key); FREE(value);
    FREE(attention_heads); FREE(attention_output);
    //FREE(token_pool_pairs); FREE(token_baseline_indices); FREE(token_expand_parents);
    FREE(token_original); FREE(mod_mlp); FREE(fc1);
    FREE(activated); FREE(mlp_output); FREE(int8_activation);
    FREE(int8_activation_scales); FREE(final_audio_input);
    FREE(final_video_input); FREE(final_audio_inverse);
    FREE(final_video_inverse); FREE(final_audio_norm); FREE(final_video_norm);
    FREE(final_audio_f32); FREE(final_video_f32); FREE(audio_output);
    FREE(video_output);
    FREE(audio_output_bf16); FREE(video_output_bf16);
    //FREE(previous_audio_velocity); FREE(previous_video_velocity);
#undef FREE
}

typedef struct {
    h3_dit_progress callback;
    void *opaque;
} schedule_progress;

static void schedule_report(int completed, int total, void *opaque) {
    schedule_progress *state = opaque;
    report(state->callback, state->opaque, "precompute AdaLN", completed, total);
}

typedef struct {
    h3_dit_progress callback;
    void *opaque;
} lup_progress;

static void lup_init_report(int completed, int total, void *opaque) {
    lup_progress *state = opaque;
    report(state->callback, state->opaque, "init latent upscaler", completed, total);
}

static void lup_load_report(int completed, int total, void *opaque) {
    lup_progress *state = opaque;
    report(state->callback, state->opaque, "load latent upscaler", completed, total);
}

static void lup_forward_report(int completed, int total, void *opaque) {
    lup_progress *state = opaque;
    report(state->callback, state->opaque, "latent upscaler", completed, total);
}

static int lup_renoise(h3_dit *dit,
                       h3_gpu_tensor *video_latent, h3_gpu_tensor *audio_latent,
                       h3_sigma_schedule *sigmas, uint64_t seed,
                       char *error, size_t error_size) {
    h3_gpu *gpu = dit->gpu;
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    float video_sigma = sigmas->video[0];
    float audio_sigma = sigmas->audio[0];
    h3_rng rng;
    h3_rng_seed(&rng, seed);
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    OP(h3_gpu_begin(gpu),
        "renoise noise begin");
    OP(h3_gpu_randn(gpu, video_latent, &rng, video_sigma, (uint32_t)video_count),
        "renoise noise video");
    OP(h3_gpu_randn(gpu, audio_latent, &rng, audio_sigma, (uint32_t)audio_count),
        "renoise noise audio");
    OP(h3_gpu_submit(gpu),
        "renoise input submit");
#undef OP
    return 1;
}

/* Save the condition rows (the leading region of video_input/audio_input)
 * into caller-owned scratch tensors before a lup transition frees the
 * activations. The hi-res layout can have different condition row counts —
 * FL2VA keyframe anchors scale with the spatial geometry — so lup_update_dit
 * cannot rebuild them from the lo-res buffers afterwards. */
static int lup_save_condition_rows(h3_dit *dit,
                                   h3_gpu_tensor **saved_video,
                                   h3_gpu_tensor **saved_audio,
                                   char *error, size_t error_size) {
    if (dit->video_condition_rows == 0 && dit->audio_condition_rows == 0)
        return 1;
    if (dit->video_condition_rows) {
        size_t elements = (size_t)dit->video_condition_rows * VIDEO_PATCH;
        *saved_video = h3_gpu_tensor_new(dit->gpu, elements, H3_GPU_F32);
        if (!*saved_video) {
            fail(error, error_size,
                 "out of memory saving video condition rows");
            return 0;
        }
        if (!h3_gpu_begin(dit->gpu)) {
            fail(error, error_size, "cannot begin the condition row save");
            return 0;
        }
        if (!h3_gpu_copy(dit->gpu, *saved_video, 0,
                         dit->video_input, 0, elements) ||
            !h3_gpu_submit(dit->gpu)) {
            fail(error, error_size, "cannot save video condition rows");
            return 0;
        }
    }
    if (dit->audio_condition_rows) {
        size_t elements = (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
        *saved_audio = h3_gpu_tensor_new(dit->gpu, elements, H3_GPU_F32);
        if (!*saved_audio) {
            fail(error, error_size,
                 "out of memory saving audio condition rows");
            return 0;
        }
        if (!h3_gpu_begin(dit->gpu)) {
            fail(error, error_size, "cannot begin the condition row save");
            return 0;
        }
        if (!h3_gpu_copy(dit->gpu, *saved_audio, 0,
                         dit->audio_input, 0, elements) ||
            !h3_gpu_submit(dit->gpu)) {
            fail(error, error_size, "cannot save audio condition rows");
            return 0;
        }
    }
    return 1;
}

/* Migrate the saved condition rows into the fresh hi-res input buffers,
 * after lup_update_dit swapped in the hi-res layout and re-sized the
 * activations:
 *  - H3_SEG_COND (FL2VA keyframe anchors) scale with the spatial geometry:
 *    unpatchify at the lo-res dims (t=1), bilinear-interpolate to the hi-res
 *    dims, re-patchify into the new segment position.
 *  - H3_SEG_REF_IMAGE rows (Ref2VA reference images and reference-video
 *    visuals) carry their own invariant geometry: direct copy to the new
 *    position (row counts match; positions shift when anchors scale).
 *  - The audio condition region (REF_AUDIO) is geometry-invariant: direct
 *    copy of the whole region.
 * Both layouts describe the same segment structure (same spec, different
 * latent dimensions), so segments correspond by index; kinds must match. */
static int lup_migrate_condition_rows(h3_dit *dit,
                                      const h3_gpu_tensor *saved_video,
                                      const h3_gpu_tensor *saved_audio,
                                      char *error, size_t error_size) {
    if (!saved_video && !saved_audio) return 1;
    const h3_layout *lores = dit->lores_layout;
    const h3_layout *hi = dit->layout;
    if (!lores || !hi || hi->segment_count != lores->segment_count) {
        fail(error, error_size,
             "cannot migrate condition rows: layout mismatch");
        return 0;
    }
    int lo_h = lores->latent_h, lo_w = lores->latent_w;
    int hi_h = hi->latent_h, hi_w = hi->latent_w;
    /* Segment start/stop index the full packed sequence (text rows come
     * first); the saved cond tensors are compact copies of the cond region
     * only, so segment offsets within it are start - text_len. */
    h3_gpu_tensor *plain = NULL;   /* unpatchified lo-res anchor */
    h3_gpu_tensor *interp = NULL;  /* interpolated hi-res anchor */
    int ok = 1;
    for (size_t index = 0; index < hi->segment_count && ok; index++) {
        const h3_segment *hs = &hi->segments[index];
        const h3_segment *ls = &lores->segments[index];
        if (hs->kind != ls->kind) {
            fail(error, error_size,
                 "cannot migrate condition rows: segment mismatch");
            ok = 0;
            break;
        }
        size_t rows = hs->stop - hs->start;
        size_t lo_rows = ls->stop - ls->start;
        if (hs->kind == H3_SEG_COND) {
            /* Single-frame anchor: patchified rows are exactly one patch
             * grid, unpatchified VIDEO_CHANNELS * lo_h * lo_w values. */
            size_t plain_elements = (size_t)VIDEO_CHANNELS * lo_h * lo_w;
            size_t interp_elements = (size_t)VIDEO_CHANNELS * hi_h * hi_w;
            if (lo_rows * VIDEO_PATCH != plain_elements ||
                rows * VIDEO_PATCH != interp_elements) {
                fail(error, error_size,
                     "cannot migrate condition rows: anchor row counts do "
                     "not match the latent geometry");
                ok = 0;
                break;
            }
            if (!plain)
                plain = h3_gpu_tensor_new(dit->gpu, plain_elements,
                                          H3_GPU_F32);
            if (!interp)
                interp = h3_gpu_tensor_new(dit->gpu, interp_elements,
                                           H3_GPU_F32);
            if (!plain || !interp) {
                fail(error, error_size,
                     "out of memory migrating condition rows");
                ok = 0;
                break;
            }
            if (!h3_gpu_begin(dit->gpu)) {
                fail(error, error_size,
                     "cannot begin the condition row migration");
                ok = 0;
                break;
            }
            if (!h3_gpu_unpatchify(dit->gpu, plain, saved_video,
                                   (ls->start - lores->text_len) * VIDEO_PATCH,
                                   1, lo_h, lo_w) ||
                !h3_gpu_interpolate(dit->gpu, interp, plain,
                                    VIDEO_CHANNELS, lo_h, lo_w, hi_h, hi_w) ||
                !h3_gpu_patchify(dit->gpu, dit->video_input,
                                 (hs->start - hi->text_len) * VIDEO_PATCH,
                                 interp, 1, hi_h, hi_w) ||
                !h3_gpu_submit(dit->gpu)) {
                fail(error, error_size, "cannot migrate keyframe rows");
                ok = 0;
                break;
            }
        } else if (hs->kind == H3_SEG_REF_IMAGE) {
            if (rows != lo_rows) {
                fail(error, error_size,
                     "cannot migrate condition rows: reference row counts "
                     "changed across the lup transition");
                ok = 0;
                break;
            }
            if (!rows) continue;
            if (!h3_gpu_begin(dit->gpu)) {
                fail(error, error_size,
                     "cannot begin the condition row migration");
                ok = 0;
                break;
            }
            if (!h3_gpu_copy(dit->gpu, dit->video_input,
                             (hs->start - hi->text_len) * VIDEO_PATCH,
                             saved_video,
                             (ls->start - lores->text_len) * VIDEO_PATCH,
                             rows * VIDEO_PATCH) ||
                !h3_gpu_submit(dit->gpu)) {
                fail(error, error_size, "cannot migrate reference rows");
                ok = 0;
                break;
            }
        }
    }
    free_tensor(&plain);
    free_tensor(&interp);
    if (!ok) return 0;
    if (saved_audio) {
        size_t elements =
            (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
        if (!h3_gpu_begin(dit->gpu)) {
            fail(error, error_size,
                 "cannot begin the condition row migration");
            return 0;
        }
        if (!h3_gpu_copy(dit->gpu, dit->audio_input, 0, saved_audio, 0,
                         elements) ||
            !h3_gpu_submit(dit->gpu)) {
            fail(error, error_size, "cannot migrate audio condition rows");
            return 0;
        }
    }
    return 1;
}

/* True when a lup transition must reload the transformer core: the LoRA
 * set is about to be swapped in (the merge changes) or SSD streaming
 * re-primes its stream slots. Otherwise the layout-independent core —
 * already merged with the lo-res set — stays resident across the
 * transition. Computed before the swap flips lup_loras_active. */
static int lup_transition_reloads_core(const h3_dit *dit) {
    return dit->ssd_streaming ||
           (dit->lup_loras_differ && !dit->lup_loras_active);
}

/* (Re)build the sparse attention pass for the CURRENT dit->layout, replacing
 * whatever pass is resident. Both passes are fully layout-derived — Veda
 * tiles the packed video grid, Sol blocks the packed sequence — so the lup
 * transition rebuilds one for the hi-res geometry and restore_lores_state
 * rebuilds it back for lo-res before a cached DiT is reused. Every input is
 * resolved state kept on the DiT: the Veda predictor's weights are
 * layout-independent, and the sparsity/tau/min-tokens parameters were
 * resolved (config + env overrides) once at load. Sol's dense gate is
 * re-evaluated against the current geometry, so a lo-res-dense render may
 * start routing at hi-res, where the sequence is longer. Failure fails the
 * render: a silent dense fallback would change the requested attention. */
static int refresh_sparse_pass(h3_dit *dit, char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    switch (dit->sparse_method) {
    case H3_SPARSE_VEDA: {
        h3_veda_gpu_pass_free(dit->veda);
        dit->veda = NULL;
        if (getenv("H3_DISABLE_VEDA"))
            return 1;
        dit->veda = h3_veda_gpu_pass_create(dit->gpu, dit->predictor,
                                            dit->layout, dit->ved_sparsity,
                                            dit->ved_ref_sparsity, error,
                                            error_size);
        if (!dit->veda)
            return 0;
        uint32_t grid[3];
        h3_veda_gpu_pass_plan_grid(dit->veda, grid);
        fprintf(stderr,
                "h3: Veda tiles the %ux%ux%u video grid with plan %s, %s\n",
                grid[0], grid[1], grid[2],
                h3_veda_gpu_pass_plan_name(dit->veda),
                h3_veda_gpu_pass_plan_exact(dit->veda)
                    ? "which the predictor was trained for"
                    : "the nearest the predictor was trained for");
        fprintf(stderr, "h3: Veda attention runs %s\n",
                h3_veda_gpu_pass_uses_mpp(dit->veda)
                    ? "on the matrix units (FP16)"
                    : "on the scalar FP32 kernel");
        return 1;
    }
    case H3_SPARSE_SOL: {
        h3_sol_gpu_pass_free(dit->sol);
        dit->sol = NULL;
        if (getenv("H3_DISABLE_SOL"))
            return 1;
        /* Below the gate the routing has little to route: short sequences
         * stay dense, as the sol-min-tokens config item decides. */
        if (dit->layout && dit->layout->seq_len < dit->sol_min_tokens) {
            fprintf(stderr,
                    "h3: Sol-Attn stays dense: the %zu token sequence is "
                    "below the %u token sol-min-tokens gate\n",
                    dit->layout ? dit->layout->seq_len : (size_t)0,
                    dit->sol_min_tokens);
            return 1;
        }
        dit->sol = h3_sol_gpu_pass_create(dit->gpu, dit->layout,
                                          dit->sol_tau, HEADS, error,
                                          error_size);
        if (!dit->sol)
            return 0;
        size_t tokens = dit->layout ? dit->layout->seq_len : (size_t)0;
        size_t blocks = (tokens + H3_SOL_BLOCK - 1) / H3_SOL_BLOCK;
        fprintf(stderr,
                "h3: Sol-Attn routes %zu token blocks of %d with tau %.2f, "
                "dense for the first %.0f%% of steps\n",
                blocks, H3_SOL_BLOCK, h3_sol_gpu_pass_tau(dit->sol),
                100.0 * (double)dit->sol_start_fraction);
        return 1;
    }
    default:
        return 1;
    }
}

static int lup_update_dit(h3_dit *dit, h3_lup_context *context,
                          h3_gpu_tensor *video_latent, h3_gpu_tensor *audio_latent,
                          uint64_t seed,
                          h3_dit_progress progress, void *progress_opaque,
                          char *error, size_t error_size) {
    h3_lup_config *config = context->config;
    /* LoRA sets: swap the hi-res lup stores in only when they differ from
     * the lo-res set; the swapped-in core then reloads with the new merge.
     * Identical sets keep the resident core (layout-independent). The swap
     * must precede the AdaLN precompute, which merges dit->loras.
     * reload_core is computed before the swap flips lup_loras_active. */
    int reload_core = lup_transition_reloads_core(dit);
    if (dit->lup_loras_differ && !dit->lup_loras_active) {
        for (int i = 0; i < H3_MAX_LORAS; i++) {
            h3_weight_store *tmp = dit->loras[i];
            dit->loras[i] = dit->lup_loras[i];
            dit->lup_loras[i] = tmp;
            float strength = dit->lora_strengths[i];
            dit->lora_strengths[i] = dit->lup_lora_strengths[i];
            dit->lup_lora_strengths[i] = strength;
        }
        dit->lup_loras_active = 1;
    }
    // Replace layout
    int token_reduction = dit->token_reduction;
    dit->layout = context->layout;
    if (!dit->layout ||
        !validate_layout(dit, context->text, error, error_size) ||
        !configure_token_reduction(dit, token_reduction, error, error_size)) {
        fail(error, error_size, "lup_update_dit replace failed");
        return 0;
    }
    /*
    size_t wanted_video_condition =
        (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t wanted_audio_condition =
        (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if (condition_video_elements != wanted_video_condition ||
        condition_audio_elements != wanted_audio_condition ||
        (wanted_video_condition && !condition_video_rows) ||
        (wanted_audio_condition && !condition_audio_rows)) {
        fail(error, error_size,
             "condition row elements do not match the packed DiT layout");
        return 0;
    }
    */
    // Hi-res pass sigmas
    //h3_sigma_schedule sigmas;
    if (!h3_upscaler_schedule_build(config->steps, config->denoise, config->shift, config->start_offset, &dit->sigmas)) {
        fail(error, error_size, "lup_update_dit h3_serving_schedule_build failed");
        return 0;
    }
    //dit->sigmas = sigmas;
    // Re-precompute schedule
    schedule_progress schedule_state = {progress, progress_opaque};
    dit->schedule = h3_dit_schedule_precompute(
        dit->gpu, dit->weights, dit->loras, dit->lora_strengths, &dit->sigmas, dit->video_condition_rows != 0,
        dit->audio_condition_rows != 0, schedule_report, &schedule_state,
        error, error_size);
    if (dit->schedule) {
        configure_gate_ranked_blocks(dit);
        h3_dit_schedule_prune(dit->schedule, dit->block_active, H3_DIT_BLOCKS);
    }
    // Re-noise latent
    if (!lup_renoise(dit, video_latent, audio_latent, &dit->sigmas, seed, error, error_size)) return 0;
    // Reload tensors
    if (!dit->schedule ||
        !prepare_rope(dit, error, error_size) ||
        !prepare_maps(dit, context->text, error, error_size) ||
        !prepare_projection_maps(dit, error, error_size) ||
        !prepare_token_reduction_maps(dit, error, error_size) ||
        (reload_core &&
         !load_core(dit, progress, progress_opaque, error, error_size)) ||
        !allocate_activations(dit, error, error_size) ||
        !refresh_sparse_pass(dit, error, error_size)) {
        fail(error, error_size, "lup_update_dit prepare failed");
        return 0;
    }
    /*
    if ((wanted_video_condition &&
         !h3_gpu_tensor_write_range(dit->video_input, 0,
             condition_video_rows, wanted_video_condition)) ||
        (wanted_audio_condition &&
         !h3_gpu_tensor_write_range(dit->audio_input, 0,
             condition_audio_rows, wanted_audio_condition))) {
        fail(error, error_size, "cannot write persistent DiT condition rows");
        return 0;
    }
    */
    /* dit->lup_text stays resident: prepare_maps above read it and a
     * cached-DiT re-init re-inits the lup shell with it; h3_dit_free
     * releases it exactly once. */
    /* The DiT now serves the hi-res lup geometry with the upscaler
     * schedule; a cached reuse must restore canonical lo-res state first. */
    dit->needs_restore = 1;
    return 1;
}

static void lup_free_dit(h3_dit *dit, int keep_core) {
    // Free old tensors
    if (!keep_core) free_core(dit);
    free_rope(dit);
    free_maps(dit);
    free_projection_maps(dit);
    free_token_reduction_maps(dit);
    free_previous_velocities(dit);
    free_activations(dit);
    h3_dit_schedule_free(&dit->schedule);
    /* The layout is owned by the DiT and stays resident: lup_update_dit
     * swaps dit->layout to the hi-res lup layout and h3_dit_free releases
     * every layout alias exactly once. */
}

/* Veda sparse attention turns on with the "sparse" config key set to
 * "veda"; the predictor bundle is "veda-predictor" (defaulting to the
 * released bundle under the model directory), with "veda-sparsity" (0.9)
 * and "veda-reference-sparsity" (0) beside it. H3_DISABLE_VEDA turns it
 * off again and H3_VEDA_PREDICTOR / H3_VEDA_SPARSITY /
 * H3_VEDA_REFERENCE_SPARSITY override the config, which the studio Env
 * field can set per render for A/B runs. */
static int prepare_veda(h3_dit *dit, const h3_config *config,
                        char *error, size_t error_size) {
    if (config->sparse != H3_SPARSE_VEDA || getenv("H3_DISABLE_VEDA"))
        return 1;
    if (dit->token_reduction) {
        fail(error, error_size,
             "Veda sparse attention does not go with token reduction");
        return 0;
    }
    char derived[1024];
    const char *path = getenv("H3_VEDA_PREDICTOR");
    if ((!path || !*path) && config->veda_predictor &&
        *config->veda_predictor)
        path = config->veda_predictor;
    if ((!path || !*path) && config->model_dir) {
        snprintf(derived, sizeof(derived), "%s/%s", config->model_dir,
                 H3_VEDA_DEFAULT_PREDICTOR);
        path = derived;
    }
    if (!path || !*path) {
        fail(error, error_size,
             "Veda sparse attention needs a predictor bundle path");
        return 0;
    }
    h3_veda_predictor *predictor = NULL;
    if (!h3_veda_open(path, &predictor, error, error_size)) return 0;
    if (predictor->layers != H3_DIT_BLOCKS || predictor->heads != HEADS ||
        predictor->head_dim != HEAD_DIM) {
        fail(error, error_size,
             "the Veda predictor is %u layers of %u heads of %u, "
             "not %u of %u",
             predictor->layers, predictor->heads, predictor->head_dim,
             (unsigned)H3_DIT_BLOCKS, (unsigned)HEADS);
        h3_veda_free(predictor);
        return 0;
    }
    double sparsity = config->veda_sparsity > 0.0f ?
        config->veda_sparsity : H3_VEDA_DEFAULT_SPARSITY;
    const char *text = getenv("H3_VEDA_SPARSITY");
    if (text && *text) {
        char *end = NULL;
        sparsity = strtod(text, &end);
        if (!end || *end || !(sparsity > 0.0) || sparsity > 0.99) {
            fail(error, error_size, "H3_VEDA_SPARSITY must be in (0, 0.99]");
            h3_veda_free(predictor);
            return 0;
        }
    }
    double reference_sparsity = config->veda_reference_sparsity > 0.0f ?
        (double)config->veda_reference_sparsity : 0.0;
    text = getenv("H3_VEDA_REFERENCE_SPARSITY");
    if (text && *text) {
        char *end = NULL;
        reference_sparsity = strtod(text, &end);
        if (!end || *end || !(reference_sparsity >= 0.0) ||
            reference_sparsity > 0.99) {
            fail(error, error_size,
                 "H3_VEDA_REFERENCE_SPARSITY must be in [0, 0.99]");
            h3_veda_free(predictor);
            return 0;
        }
    }
    /* Params resolved once (config + env overrides); refresh builds the
     * pass for the current layout and re-builds it at every lup transition
     * and lo-res restore. */
    dit->ved_sparsity = (float)sparsity;
    dit->ved_ref_sparsity = (float)reference_sparsity;
    dit->predictor = predictor;
    if (!refresh_sparse_pass(dit, error, error_size)) {
        h3_veda_free(predictor);
        dit->predictor = NULL;
        return 0;
    }
    return 1;
}

static int prepare_sol(h3_dit *dit, const h3_config *config,
                       char *error, size_t error_size) {
    if (config->sparse != H3_SPARSE_SOL || getenv("H3_DISABLE_SOL"))
        return 1;
    if (dit->token_reduction) {
        fail(error, error_size,
             "Sol-Attn sparse attention does not go with token reduction");
        return 0;
    }
    dit->sol_start_fraction = config->sol_start_fraction;
    dit->sol_min_tokens = config->sol_min_tokens;
    float tau = config->sol_tau;
    const char *text = getenv("H3_SOL_TAU");
    if (text && *text) {
        char *end = NULL;
        tau = strtof(text, &end);
        if (!end || *end || !(tau > 0.0f) || !isfinite(tau)) {
            fail(error, error_size, "H3_SOL_TAU must be positive");
            return 0;
        }
    }
    dit->sol_tau = tau;
    /* The dense gate and the pass build live in refresh_sparse_pass so the
     * lup transition re-gates and re-builds against the hi-res layout. */
    return refresh_sparse_pass(dit, error, error_size);
}

/* Transfer a condition row tensor to the DiT's GPU, blit it into the
 * persistent input buffer at offset 0, then free it. The DiT consumes the
 * tensor on every exit path of the entry points below; NULL is a no-op
 * success (no conditioning). The command buffer is always closed, even if
 * the blit fails, so a failed handoff cannot poison later GPU work. */
static int consume_condition_rows(h3_dit *dit, h3_gpu_tensor *input,
                                  h3_gpu_tensor *rows, size_t elements) {
    if (!rows) return 1;
    if (!h3_gpu_begin(dit->gpu)) {
        h3_gpu_tensor_free(rows);
        return 0;
    }
    int ok = h3_gpu_copy(dit->gpu, input, 0, rows, 0, elements);
    if (!h3_gpu_submit(dit->gpu)) ok = 0;
    h3_gpu_tensor_free(rows);
    return ok;
}

/* Free a heap layout the DiT was handed ownership of: h3_layout_free clears
 * the contents, then the struct itself is released. NULL is a no-op. */
static void consume_layout(h3_layout *layout) {
    if (!layout) return;
    h3_layout_free(layout);
    free(layout);
}

h3_dit *h3_dit_load(h3_config *config,
                    const char *weight_directory,
                    const char *shader_source_path,
                    h3_text_embedding *text,
                    h3_layout *layout,
                    const h3_sigma_schedule *sigmas,
                    float spatial_rope_scale,
                    h3_layout *lup_layout,
                    h3_gpu_tensor *condition_video_rows,
                    h3_gpu_tensor *condition_audio_rows,
                    h3_dit_progress progress, void *progress_opaque,
                    char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weight_directory || !shader_source_path || !layout || !sigmas ||
        (config->lup_config.enabled && !lup_layout) ||
        (config->ssd_streaming != 0 && config->ssd_streaming != 1) ||
        !isfinite(spatial_rope_scale) || spatial_rope_scale <= 0.0f ||
        config->layers < H3_DIT_BLOCKS / 2 ||
        config->layers > H3_DIT_BLOCKS || config->core_reuse < 1 ||
        config->core_reuse > 6) {
        h3_gpu_tensor_free(condition_video_rows);
        h3_gpu_tensor_free(condition_audio_rows);
        consume_layout(layout);
        consume_layout(lup_layout);
        fail(error, error_size, "invalid DiT load arguments");
        return NULL;
    }
    h3_dit *dit = calloc(1, sizeof(*dit));
    if (!dit) {
        h3_gpu_tensor_free(condition_video_rows);
        h3_gpu_tensor_free(condition_audio_rows);
        consume_layout(layout);
        consume_layout(lup_layout);
        fail(error, error_size, "out of memory creating DiT model");
        return NULL;
    }
    dit->fused_mlp = getenv("H3_DISABLE_FUSED_MLP") == NULL;
    /* The released final heads are F32, but their inputs are already BF16.
     * Converting these small weights once selects the Iris-derived tiled
     * linear and eliminates two full-width casts plus the scalar F32 kernel.
     * Keep the old path available for close-reference diagnosis. */
    dit->bf16_final = getenv("H3_DIT_F32_FINAL") == NULL;
    dit->core_reuse = config->core_reuse;
    dit->ssd_streaming = config->ssd_streaming;
    dit->spatial_rope_scale = spatial_rope_scale;
    configure_active_blocks(dit, config->layers);
    /* The DiT owns both layouts from here on: h3_dit_free releases them on
     * every exit path, success or failure. */
    dit->layout = layout;
    dit->lores_layout = layout;
    dit->lup_layout = lup_layout;
    if (!dit->layout || !validate_layout(dit, text, error, error_size) ||
        !configure_token_reduction(dit, config->token_reduction, error, error_size))
        goto failed;
    size_t wanted_video_condition =
        (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t wanted_audio_condition =
        (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if ((wanted_video_condition == 0) != (condition_video_rows == NULL) ||
        (wanted_audio_condition == 0) != (condition_audio_rows == NULL) ||
        (condition_video_rows &&
         (h3_gpu_tensor_elements(condition_video_rows) !=
              wanted_video_condition ||
          h3_gpu_tensor_dtype(condition_video_rows) != H3_GPU_F32)) ||
        (condition_audio_rows &&
         (h3_gpu_tensor_elements(condition_audio_rows) !=
              wanted_audio_condition ||
          h3_gpu_tensor_dtype(condition_audio_rows) != H3_GPU_F32))) {
        fail(error, error_size,
             "condition row tensors do not match the packed layout");
        goto failed;
    }
    dit->sigmas = *sigmas;
    dit->lores_sigmas = *sigmas;
    dit->weights = h3_weight_store_open(weight_directory, error, error_size);
    if (!dit->weights) goto failed;
    dit->gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (!dit->gpu) goto failed;
    dit->nax_mlp = dit->fused_mlp && h3_gpu_has_nax_mlp(dit->gpu);
    dit->int8_mlp = !dit->ssd_streaming && dit->fused_mlp &&
                    !config->use_slower_bf16_mlp &&
                    h3_gpu_has_int8_mlp(dit->gpu);
    dit->int8_qkv = !dit->ssd_streaming && !config->use_slower_bf16_qkv &&
                    dit->sequence >= 128 &&
                    h3_gpu_has_int8_mlp(dit->gpu);
    dit->int8_attention_out = !dit->ssd_streaming &&
                              !config->use_slower_bf16_attention_output &&
                              dit->sequence >= 128 &&
                              h3_gpu_has_int8_mlp(dit->gpu);
    dit->use_slower_row_major_attention_output = config->use_slower_row_major_attention_output;
    dit->use_slower_unfused_int8_inputs = config->use_slower_unfused_int8_inputs;
    dit->use_slower_unfused_qkv_rope = config->use_slower_unfused_qkv_rope;
    dit->use_slower_scalar_qkv_rms = config->use_slower_scalar_qkv_rms;
    dit->use_slower_uncached_int8_scales = config->use_slower_uncached_int8_scales;
    dit->use_slower_dynamic_fc1_k = config->use_slower_dynamic_fc1_k;
    dit->keep_bf16_attention_out = dit->int8_attention_out &&
        (getenv("H3_INT8_KEEP_BF16_ATTENTION_OUT") ||
         getenv("H3_BENCH_INT8_ATTENTION_OUT_AB"));
    dit->keep_bf16_qkv = dit->int8_qkv &&
        (getenv("H3_INT8_KEEP_BF16_QKV") ||
         getenv("H3_BENCH_INT8_QKV_AB"));
    /* Before the weights load, so a bad predictor path fails fast. */
    dit->sparse_method = config->sparse;
    if (!prepare_veda(dit, config, error, error_size)) goto failed;
    if (!prepare_sol(dit, config, error, error_size)) goto failed;
    dit->use_slower_grouped_quantizer = config->use_slower_grouped_quantizer;
    dit->use_int8_row_fc2 = dit->int8_mlp && config->use_int8_row_fc2;
    dit->use_f16_dit = config->use_f16_dit;
    if (config->lora_count > 0) {
        for (int i = 0; i < (int)config->lora_count; i++) {
            report(progress, progress_opaque, "load LoRA", i, H3_MAX_LORAS);
            //const char *lora_directory = h3_path_join(weight_directory, loras[i].path);
            dit->loras[i] = h3_weight_store_open(config->loras[i].path, error, error_size); //lora_directory
            //free((void *)lora_directory);
            if (!dit->loras[i]) break;
            dit->lora_strengths[i] = config->loras[i].strength;
            report(progress, progress_opaque, "load LoRA", i + 1, H3_MAX_LORAS);
        }
    } else {
        dit->loras[0] = NULL;
    }
    dit->keep_bf16_mlp = dit->int8_mlp &&
        (getenv("H3_INT8_KEEP_BF16_MLP") ||
         getenv("H3_BENCH_INT8_MLP_AB") ||
         getenv("H3_INT8_MLP_STAGE"));
    h3_gpu_profile_set_label(dit->gpu, "H3 DiT");
    report(progress, progress_opaque, "refine text", 0, 1);
    if (!refine_text(dit, text, error, error_size)) goto failed;
    report(progress, progress_opaque, "refine text", 1, 1);
    schedule_progress schedule_state = {progress, progress_opaque};
    dit->schedule = h3_dit_schedule_precompute(
        dit->gpu, dit->weights, dit->loras, dit->lora_strengths, sigmas, dit->video_condition_rows != 0,
        dit->audio_condition_rows != 0, schedule_report, &schedule_state,
        error, error_size);
    if (dit->schedule) {
        configure_gate_ranked_blocks(dit);
        h3_dit_schedule_prune(dit->schedule, dit->block_active, H3_DIT_BLOCKS);
    }
    if (!dit->schedule ||
        !prepare_rope(dit, error, error_size) ||
        !prepare_maps(dit, text, error, error_size) ||
        !prepare_projection_maps(dit, error, error_size) ||
        !prepare_token_reduction_maps(dit, error, error_size) ||
        !load_core(dit, progress, progress_opaque, error, error_size) ||
        !allocate_activations(dit, error, error_size)) goto failed;

    dit->lup = NULL;
    if (config->lup_config.enabled) {
        /* The DiT owns the lup text copy; the lup context only borrows it.
         * A copy failure used to `return 0`, leaking the dit, both layouts
         * and the condition tensors — it now goes through the failed path.
         * The copy stays resident for the DiT's lifetime: lup_update_dit's
         * prepare_maps reads it and a cached-DiT re-init reuses it. */
        dit->lup_text = malloc(sizeof(h3_text_embedding));
        if (!dit->lup_text ||
            !h3_text_embedding_copy(dit->lup_text, text)) {
            fail(error, error_size, "failed to copy text for latent upscaler");
            goto failed;
        }
        /* Durable path copy: the lup transition frees the lup object, and
         * a cached DiT reuse re-inits the (cheap) shell from this. */
        const char *lup_joined = h3_path_join(weight_directory,
                                              "../latent_upscaler");
        dit->lup_path = lup_joined ? strdup(lup_joined) : NULL;
        if (!dit->lup_path) {
            fail(error, error_size,
                 "out of memory copying the latent upscaler path");
            free((void *)lup_joined);
            goto failed;
        }
        /* The hi-res LoRA set, opened when configured. A failed open
         * degrades exactly like the lo-res loop above (break, NULL slot). */
        for (int i = 0; i < (int)config->lup_lora_count; i++) {
            report(progress, progress_opaque, "load lup LoRA", i,
                   H3_MAX_LORAS);
            dit->lup_loras[i] = h3_weight_store_open(
                config->lup_loras[i].path, error, error_size);
            if (!dit->lup_loras[i]) break;
            dit->lup_lora_strengths[i] = config->lup_loras[i].strength;
            report(progress, progress_opaque, "load lup LoRA", i + 1,
                   H3_MAX_LORAS);
        }
        /* Transition LoRA policy: identical path-and-strength sets mean the
         * resident lo-res merged core survives the lup transition
         * untouched; a differing set (or strength) reloads the core with
         * the swapped-in merge. */
        dit->lup_loras_differ = config->lora_count != config->lup_lora_count;
        if (!dit->lup_loras_differ) {
            for (size_t i = 0; i < config->lora_count; i++) {
                const char *a = config->loras[i].path ?
                    config->loras[i].path : "";
                const char *b = config->lup_loras[i].path ?
                    config->lup_loras[i].path : "";
                if (strcmp(a, b) ||
                    config->loras[i].strength != config->lup_loras[i].strength) {
                    dit->lup_loras_differ = 1;
                    break;
                }
            }
        }
        lup_progress lup_state = {progress, progress_opaque};
        /* h3_lup_init takes ownership of the joined path; the DiT keeps
         * its own copy for re-inits. */
        dit->lup = h3_lup_init(lup_joined,
                               &config->lup_config, lup_layout, dit->lup_text,
                               lup_init_report, &lup_state,
                               error, error_size);
        if (!dit->lup) {
            /* Init failed: nobody took ownership of the joined path. */
            free((void *)lup_joined);
            goto failed;
        }
    }

    int video_handoff = consume_condition_rows(
        dit, dit->video_input, condition_video_rows, wanted_video_condition);
    condition_video_rows = NULL;
    int audio_handoff = consume_condition_rows(
        dit, dit->audio_input, condition_audio_rows, wanted_audio_condition);
    condition_audio_rows = NULL;
    if (!video_handoff || !audio_handoff) {
        fail(error, error_size, "cannot write persistent DiT condition rows");
        goto failed;
    }
    h3_gpu_profile_mark(dit->gpu, "load");
    return dit;
failed:
    /* Condition tensors are consumed on every exit path; the handoff block
     * NULLs them as soon as consume_condition_rows has freed them. */
    h3_gpu_tensor_free(condition_video_rows);
    h3_gpu_tensor_free(condition_audio_rows);
    h3_dit_free(dit);
    return NULL;
}

static int enter_token_reduction(h3_dit *dit, char *error,
                                 size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    if (!gpu_op(dit, h3_gpu_token_pool(
            dit->gpu, dit->attention_output, dit->hidden, 0,
            original, dit->token_original_offset, dit->attention_output,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_pool_pairs, dit->sequence, dit->reduced_sequence,
            dit->token_baseline_rows, HIDDEN),
            error, error_size, "snapshot and pool video tokens")) return 0;
    h3_gpu_tensor *swap = dit->hidden;
    dit->hidden = dit->attention_output;
    dit->attention_output = swap;
    dit->token_reduction_active = 1;
    return 1;
}

static int enter_token_reduction_adaln(h3_dit *dit, unsigned block,
                                       int step, char *error,
                                       size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    h3_dit_block *weight = &dit->blocks[block];
    const h3_gpu_tensor *modulation = h3_dit_schedule_block(
        dit->schedule, block);
    if (!gpu_op(dit, h3_gpu_token_pool_adaln(
            dit->gpu, dit->attention_output, dit->mod_attention,
            dit->hidden, 0, original, dit->token_original_offset,
            dit->attention_output, dit->token_baseline_offset,
            dit->token_baseline_indices, dit->token_pool_pairs,
            weight->norm1, modulation, dit->reduced_row_maps[step],
            dit->sequence, dit->reduced_sequence, dit->token_baseline_rows,
            HIDDEN, SLOTS, 0, 1, 1e-5f), error, error_size,
            "snapshot, pool, and apply attention AdaLN")) return 0;
    h3_gpu_tensor *swap = dit->hidden;
    dit->hidden = dit->attention_output;
    dit->attention_output = swap;
    dit->token_reduction_active = 1;
    return 1;
}

static int leave_token_reduction(h3_dit *dit, char *error,
                                 size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    if (!gpu_op(dit, h3_gpu_token_expand_delta(
            dit->gpu, dit->mod_attention, original,
            dit->token_original_offset, dit->hidden, dit->hidden,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_expand_parents, dit->sequence,
            dit->reduced_sequence, dit->token_baseline_rows, HIDDEN,
            dit->video_target_start,
            dit->token_reduction_scale), error, error_size,
            "restore full video-token grid")) return 0;
    h3_gpu_tensor *swap = dit->hidden;
    dit->hidden = dit->mod_attention;
    dit->mod_attention = swap;
    dit->token_reduction_active = 0;
    return 1;
}

static int leave_token_reduction_adaln(h3_dit *dit, unsigned block,
                                       int step, char *error,
                                       size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    h3_dit_block *weight = &dit->blocks[block];
    const h3_gpu_tensor *modulation = h3_dit_schedule_block(
        dit->schedule, block);
    if (!gpu_op(dit, h3_gpu_token_expand_adaln(
            dit->gpu, dit->attention_output, dit->mod_attention,
            original, dit->token_original_offset, dit->hidden, dit->hidden,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_expand_parents, weight->norm1, modulation,
            dit->row_maps[step], dit->sequence, dit->reduced_sequence,
            dit->token_baseline_rows, HIDDEN, dit->video_target_start,
            dit->token_reduction_scale, SLOTS, 0, 1, 1e-5f),
            error, error_size, "restore tokens and apply attention AdaLN"))
        return 0;
    h3_gpu_tensor *reduced = dit->hidden;
    dit->hidden = dit->attention_output;
    dit->attention_output = reduced;
    dit->token_reduction_active = 0;
    return 1;
}

static int run_block(h3_dit *dit, unsigned index, int step,
                     h3_dit_block *weight,
                     int attention_adaln_ready,
                     int attention_input_quantized,
                     int fuse_next_attention, unsigned next_index,
                     int *next_attention_adaln_ready,
                     int *next_attention_input_quantized,
                     char *error, size_t error_size) {
    const h3_gpu_tensor *modulation = h3_dit_schedule_block(dit->schedule,
                                                            index);
    h3_gpu_tensor *row_map = dit->token_reduction_active ?
        dit->reduced_row_maps[step] : dit->row_maps[step];
    h3_gpu_tensor *rope_cos = dit->token_reduction_active ?
        dit->reduced_rope_cos : dit->rope_cos;
    h3_gpu_tensor *rope_sin = dit->token_reduction_active ?
        dit->reduced_rope_sin : dit->rope_sin;
    uint32_t rows = dit->token_reduction_active ?
        dit->reduced_sequence : dit->sequence;
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    if (!attention_adaln_ready)
        OP(h3_gpu_adaln(dit->gpu, dit->mod_attention, dit->hidden,
            weight->norm1, modulation, row_map, rows, HIDDEN, SLOTS,
            0, 1, 1e-5f), "DiT attention AdaLN");
    if (dit->int8_qkv && !getenv("H3_DISABLE_INT8_QKV")) {
        OP(h3_gpu_grouped_qkv_linear_rope_int8(
            dit->gpu, dit->query, dit->key, dit->value,
            dit->int8_activation, dit->int8_activation_scales,
            dit->mod_attention, weight->qkv_int8, weight->qkv_scales,
            weight->q_norm, weight->k_norm, rope_cos, rope_sin,
            rows, HIDDEN, HEADS, HEAD_DIM, ROPE_HALF, 1e-5f,
            attention_input_quantized,
            dit->use_slower_unfused_qkv_rope,
            dit->use_slower_scalar_qkv_rms,
            dit->use_slower_uncached_int8_scales),
           "DiT int8 QKV projection/norm/RoPE");
    } else {
        if (dit->use_f16_dit) {
            OP(h3_gpu_cast_bf16_to_f16_inplace(dit->gpu, dit->mod_attention, rows * HIDDEN),
                "DiT cast mod_attention f16");
        }
        OP(h3_gpu_grouped_qkv_linear_rope(
            dit->gpu, dit->query, dit->key, dit->value, dit->qkv,
            dit->mod_attention, weight->qkv, weight->q_norm, weight->k_norm,
            rope_cos, rope_sin, rows, HIDDEN, HEADS, HEAD_DIM, ROPE_HALF, 1e-5f),
            "DiT QKV projection/norm/RoPE");
    }
    int int8_attention_output = dit->int8_attention_out &&
        !getenv("H3_DISABLE_INT8_ATTENTION_OUT");
    /* Veda attends from the packed Q/K/V in any of the tensor dtypes and
     * scatters its FP32 result back into the packed head layout; the
     * head-major fast path assumes the fused SDPA's layout, so it stays
     * off with Veda on. Sol-Attn reads and writes the packed order too,
     * and only once its dense-start schedule says so. */
    int veda_attention = dit->veda != NULL && !getenv("H3_DISABLE_VEDA");
    int sol_attention = dit->sol != NULL && !getenv("H3_DISABLE_SOL") &&
        h3_sol_applies_to_step(step, h3_dit_schedule_steps(dit->schedule),
                               dit->sol_start_fraction);
    int head_major_attention_output = int8_attention_output &&
        !veda_attention && !sol_attention &&
        !dit->use_slower_row_major_attention_output &&
        !dit->use_slower_uncached_int8_scales &&
        !getenv("H3_DISABLE_HEAD_MAJOR_ATTENTION_OUTPUT");
    if (veda_attention) {
        OP(h3_veda_gpu_pass_attend(dit->veda, dit->gpu, dit->attention_heads,
                                   dit->query, dit->key, dit->value, rows,
                                   HEADS, index),
           "DiT Veda sparse attention");
    } else if (sol_attention) {
        OP(h3_sol_gpu_pass_attend(dit->sol, dit->gpu, dit->attention_heads,
                                  dit->query, dit->key, dit->value, rows,
                                  HEADS),
           "DiT Sol-Attn sparse attention");
    } else if (head_major_attention_output) {
        OP(h3_gpu_sdpa_head_major_output(
            dit->gpu, dit->attention_heads, dit->query, dit->key, dit->value,
            rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
           "DiT int8 head-major full attention");
    } else {
        OP(h3_gpu_sdpa(
            dit->gpu, dit->attention_heads, dit->query, dit->key, dit->value,
            rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
            "DiT full attention");
    }
    if (int8_attention_output) {
        if (head_major_attention_output)
            OP(h3_gpu_linear_int8_head_major_bf16(
                dit->gpu, dit->attention_output, dit->int8_activation,
                dit->int8_activation_scales, dit->attention_heads,
                weight->out_int8, weight->out_scales, rows, HEADS, HEAD_DIM,
                HIDDEN), "DiT head-major int8 attention output");
        else
            OP(h3_gpu_linear_int8_bf16(
                dit->gpu, dit->attention_output, dit->int8_activation,
                dit->int8_activation_scales, dit->attention_heads,
                weight->out_int8, weight->out_scales, rows, INNER, HIDDEN,
                dit->use_slower_uncached_int8_scales),
               "DiT int8 attention output");
    } else {
        if (dit->use_f16_dit) {
            OP(h3_gpu_tensor_set_dtype(dit->mod_attention, H3_GPU_BF16),
                "DiT set mod_attention bf16");
            OP(h3_gpu_linear_f16_scale_64(dit->gpu, dit->attention_output,
                dit->attention_heads, weight->out, NULL, rows, INNER, HIDDEN),
               "DiT f16 attention output scale 64");
        } else {
            OP(h3_gpu_linear(dit->gpu, dit->attention_output,
                dit->attention_heads, weight->out, NULL, rows, INNER, HIDDEN),
               "DiT bf16 attention output");
        }
    }
    int fused_int8_mlp_input = dit->int8_mlp &&
        !dit->use_slower_unfused_int8_inputs &&
        !getenv("H3_DISABLE_FUSED_INT8_MLP_INPUT") &&
        !getenv("H3_INT8_MLP_STAGE");
    if (fused_int8_mlp_input) {
        uint32_t padded_rows = (rows + 127u) & ~127u;
        OP(h3_gpu_gate_adaln_quantize_int8(
            dit->gpu, dit->hidden, dit->int8_activation,
            dit->int8_activation_scales, dit->hidden,
            dit->attention_output, weight->norm2, modulation, modulation,
            row_map, rows, padded_rows, HIDDEN, SLOTS, 2, 3, 4, 1e-5f),
           "DiT fused attention gate, MLP AdaLN and int8 quantization");
    } else if (!getenv("H3_DISABLE_FUSED_GATE_ADALN")) {
        OP(h3_gpu_gate_adaln_bf16(
            dit->gpu, dit->hidden, dit->mod_mlp, dit->hidden,
            dit->attention_output, weight->norm2, modulation, modulation,
            row_map,
            rows, HIDDEN, SLOTS, 2, 3, 4, 1e-5f),
           "DiT fused attention gate and MLP AdaLN");
    } else {
        OP(h3_gpu_gate(dit->gpu, dit->hidden, dit->hidden,
            dit->attention_output, modulation, row_map, rows, HIDDEN,
            SLOTS, 2), "DiT attention gate");
        OP(h3_gpu_adaln(
            dit->gpu, dit->mod_mlp, dit->hidden, weight->norm2,
            modulation, row_map, rows, HIDDEN, SLOTS, 3, 4, 1e-5f),
           "DiT MLP AdaLN");
    }
    h3_gpu_tensor *mlp_output = dit->activation_aliases ?
        dit->attention_output : dit->mlp_output;
    if (dit->int8_mlp &&
        (!getenv("H3_DISABLE_INT8_MLP") ||
         !weight->fc1 || !weight->fc2)) {
        OP(h3_gpu_mlp_int8_bf16(
            dit->gpu, mlp_output, dit->activated, dit->int8_activation,
            dit->int8_activation_scales, dit->mod_mlp,
            weight->fc1_int8, weight->fc1_scales,
            weight->fc2_int8, weight->fc2_scales,
            weight->fc1, weight->fc2,
            rows, HIDDEN, FFN, HIDDEN,
            dit->use_slower_grouped_quantizer,
            dit->use_slower_dynamic_fc1_k, dit->use_int8_row_fc2,
            fused_int8_mlp_input),
           "DiT int8 fused MLP");
    } else if (dit->nax_mlp && !getenv("H3_DISABLE_NAX_MLP")) {
        OP(h3_gpu_mlp_nax_bf16(dit->gpu, mlp_output, dit->activated,
            dit->mod_mlp, weight->fc1, weight->fc2, rows, HIDDEN, FFN,
            HIDDEN), "DiT NAX fused MLP");
    } else if (dit->fused_mlp) {
        if (dit->use_f16_dit)
            OP(h3_gpu_mlp_f16_scale_256(dit->gpu, mlp_output, dit->mod_mlp,
                weight->fc1, weight->fc2, rows, HIDDEN, FFN, HIDDEN),
            "DiT f16 fused MLP scale 256");
        else
            OP(h3_gpu_mlp(dit->gpu, mlp_output, dit->mod_mlp,
                weight->fc1, weight->fc2, rows, HIDDEN, FFN, HIDDEN),
            "DiT bf16 fused MLP");
    } else {
        OP(h3_gpu_linear(dit->gpu, dit->fc1, dit->mod_mlp, weight->fc1,
            NULL, rows, HIDDEN, FFN * 2), "DiT MLP input");
        OP(h3_gpu_swiglu(dit->gpu, dit->activated, dit->fc1, rows, FFN),
           "DiT SwiGLU");
        OP(h3_gpu_linear(dit->gpu, mlp_output, dit->activated,
            weight->fc2, NULL, rows, FFN, HIDDEN), "DiT MLP output");
    }
    if (fuse_next_attention) {
        h3_dit_block *next_weight = &dit->blocks[next_index];
        const h3_gpu_tensor *next_modulation = h3_dit_schedule_block(
            dit->schedule, next_index);
        int fuse_int8_qkv_input = dit->int8_qkv &&
            !dit->use_slower_unfused_int8_inputs &&
            !getenv("H3_DISABLE_INT8_QKV") &&
            !getenv("H3_DISABLE_FUSED_INT8_QKV_INPUT");
        if (fuse_int8_qkv_input) {
            uint32_t padded_rows = (rows + 127u) & ~127u;
            OP(h3_gpu_gate_adaln_quantize_int8(
                dit->gpu, dit->hidden, dit->int8_activation,
                dit->int8_activation_scales, dit->hidden, mlp_output,
                next_weight->norm1, modulation, next_modulation, row_map,
                rows, padded_rows, HIDDEN, SLOTS, 5, 0, 1, 1e-5f),
               "DiT fused MLP gate, next attention AdaLN and int8 quantization");
            *next_attention_input_quantized = 1;
        } else {
            OP(h3_gpu_gate_adaln_bf16(
                dit->gpu, dit->hidden, dit->mod_attention, dit->hidden,
                mlp_output, next_weight->norm1, modulation,
                next_modulation, row_map, rows, HIDDEN, SLOTS, 5, 0, 1,
                1e-5f), "DiT fused MLP gate and next attention AdaLN");
            *next_attention_input_quantized = 0;
        }
        *next_attention_adaln_ready = 1;
    } else {
        OP(h3_gpu_gate(
            dit->gpu, dit->hidden, dit->hidden, mlp_output,
            modulation, row_map, rows, HIDDEN, SLOTS, 5), "DiT MLP gate");
    }
#undef OP
    return 1;
}

static int encode_forward(h3_dit *dit, int step, int begin, int submit,
                          int disable_command_split, char *error,
                          size_t error_size) {
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    if (begin) OP(h3_gpu_begin(dit->gpu), "begin DiT forward");
    size_t video_offset = 0;
    size_t audio_offset = 0;
    if (dit->fused_patch_pack) {
        if (dit->video_projection_map)
            OP(h3_gpu_patch_linear_map_bf16(
                dit->gpu, dit->hidden, dit->video_input, dit->video_patch_w,
                dit->video_patch_b, dit->video_projection_map, dit->sequence,
                dit->video_total_rows, VIDEO_PATCH, HIDDEN),
               "project mapped video sources");
        if (dit->audio_projection_map)
            OP(h3_gpu_patch_linear_map_bf16(
                dit->gpu, dit->hidden, dit->audio_input, dit->audio_patch_w,
                dit->audio_patch_b, dit->audio_projection_map, dit->sequence,
                dit->audio_total_rows, AUDIO_CHANNELS, HIDDEN),
               "project mapped audio sources");
        for (size_t index = 0; index < dit->layout->segment_count; index++) {
            const h3_segment *segment = &dit->layout->segments[index];
            size_t segment_rows = segment->stop - segment->start;
            size_t destination = segment->start * HIDDEN;
            if (segment->kind == H3_SEG_TEXT) {
                OP(h3_gpu_copy(dit->gpu, dit->hidden, destination,
                    dit->refined_text, 0, segment_rows * HIDDEN),
                   "pack refined text");
            } else if (segment->kind == H3_SEG_COND ||
                       segment->kind == H3_SEG_REF_IMAGE ||
                       segment->kind == H3_SEG_VIDEO) {
                if (!dit->video_projection_map)
                    OP(h3_gpu_patch_linear_offset_bf16(
                        dit->gpu, dit->hidden, destination, dit->video_input,
                        video_offset * VIDEO_PATCH, dit->video_patch_w,
                        dit->video_patch_b, (uint32_t)segment_rows,
                        VIDEO_PATCH, HIDDEN), "project packed video source");
                video_offset += segment_rows;
            } else {
                if (!dit->audio_projection_map)
                    OP(h3_gpu_patch_linear_offset_bf16(
                        dit->gpu, dit->hidden, destination, dit->audio_input,
                        audio_offset * AUDIO_CHANNELS, dit->audio_patch_w,
                        dit->audio_patch_b, (uint32_t)segment_rows,
                        AUDIO_CHANNELS, HIDDEN),
                       "project packed audio source");
                audio_offset += segment_rows;
            }
        }
    } else {
        if (dit->fused_patch_projection) {
            OP(h3_gpu_patch_linear_bf16(
                dit->gpu, dit->video_projected, dit->video_input,
                dit->video_patch_w, dit->video_patch_b,
                dit->video_total_rows, VIDEO_PATCH, HIDDEN),
               "fused video patch projection");
            OP(h3_gpu_patch_linear_bf16(
                dit->gpu, dit->audio_projected, dit->audio_input,
                dit->audio_patch_w, dit->audio_patch_b,
                dit->audio_total_rows, AUDIO_CHANNELS, HIDDEN),
               "fused audio patch projection");
        } else {
            OP(h3_gpu_linear(
                dit->gpu, dit->video_projected_f32, dit->video_input,
                dit->video_patch_w, dit->video_patch_b,
                dit->video_total_rows, VIDEO_PATCH, HIDDEN),
               "video patch projection");
            OP(h3_gpu_linear(
                dit->gpu, dit->audio_projected_f32, dit->audio_input,
                dit->audio_patch_w, dit->audio_patch_b,
                dit->audio_total_rows, AUDIO_CHANNELS, HIDDEN),
               "audio patch projection");
            OP(h3_gpu_cast(
                dit->gpu, dit->video_projected, dit->video_projected_f32,
                dit->video_total_rows * HIDDEN), "video BF16 cast");
            OP(h3_gpu_cast(
                dit->gpu, dit->audio_projected, dit->audio_projected_f32,
                dit->audio_total_rows * HIDDEN), "audio BF16 cast");
        }
        for (size_t index = 0; index < dit->layout->segment_count; index++) {
            const h3_segment *segment = &dit->layout->segments[index];
            size_t segment_rows = segment->stop - segment->start;
            size_t destination = segment->start * HIDDEN;
            if (segment->kind == H3_SEG_TEXT) {
                OP(h3_gpu_copy(dit->gpu, dit->hidden, destination,
                    dit->refined_text, 0, segment_rows * HIDDEN),
                   "pack refined text");
            } else if (segment->kind == H3_SEG_COND ||
                       segment->kind == H3_SEG_REF_IMAGE ||
                       segment->kind == H3_SEG_VIDEO) {
                OP(h3_gpu_copy(
                    dit->gpu, dit->hidden, destination, dit->video_projected,
                    video_offset * HIDDEN, segment_rows * HIDDEN),
                   "pack video source");
                video_offset += segment_rows;
            } else {
                OP(h3_gpu_copy(
                    dit->gpu, dit->hidden, destination, dit->audio_projected,
                    audio_offset * HIDDEN, segment_rows * HIDDEN),
                   "pack audio source");
                audio_offset += segment_rows;
            }
        }
    }
    if (video_offset != dit->video_total_rows ||
        audio_offset != dit->audio_total_rows) {
        fail(error, error_size, "DiT segment packing did not consume row sources");
        return 0;
    }
    int evaluate_core = dit->core_reuse == 1 ||
        !dit->core_residual_ready ||
        dit->core_forward_count % dit->core_reuse == 0 ||
        step == h3_dit_schedule_steps(dit->schedule) - 1;
    int use_token_reduction = evaluate_core && dit->token_reduction &&
        !getenv("H3_DISABLE_TOKEN_REDUCTION");
    unsigned token_reduction_end =
        dit->token_reduction_early_steps &&
        (unsigned)step < dit->token_reduction_early_steps ?
            dit->token_reduction_early_end : dit->token_reduction_end;
    uint32_t hidden_elements = dit->sequence * HIDDEN;
    if (evaluate_core && dit->core_reuse > 1)
        OP(h3_gpu_copy(dit->gpu, dit->core_input, 0, dit->hidden, 0,
                            hidden_elements), "save DiT core input");
    if (evaluate_core) {
        unsigned command_blocks = disable_command_split
            ? 0 : command_block_interval(dit);
        if (dit->ssd_streaming) command_blocks = 0;
        unsigned completed_blocks = 0;
        int carried_attention_adaln = 0;
        int carried_attention_input_quantized = 0;
        for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
            int fused_token_adaln = carried_attention_adaln;
            int fused_attention_input_quantized =
                carried_attention_input_quantized;
            carried_attention_adaln = 0;
            carried_attention_input_quantized = 0;
            if (use_token_reduction &&
                block == dit->token_reduction_begin) {
                fused_token_adaln = dit->block_active[block] &&
                    !getenv("H3_DISABLE_FUSED_TOKEN_POOL_ADALN");
                if (fused_token_adaln) {
                    if (!enter_token_reduction_adaln(
                            dit, block, step, error, error_size)) return 0;
                    fused_attention_input_quantized = 0;
                } else if (!enter_token_reduction(
                               dit, error, error_size)) return 0;
            }
            if (use_token_reduction && block == token_reduction_end) {
                fused_token_adaln = dit->block_active[block] &&
                    !getenv("H3_DISABLE_FUSED_TOKEN_ADALN");
                if (fused_token_adaln) {
                    if (!leave_token_reduction_adaln(
                            dit, block, step, error, error_size)) return 0;
                    fused_attention_input_quantized = 0;
                } else if (!leave_token_reduction(
                               dit, error, error_size)) return 0;
            }
            if (!dit->block_active[block]) continue;
            unsigned next_block = block + 1;
            int next_is_token_boundary = use_token_reduction &&
                (next_block == dit->token_reduction_begin ||
                 next_block == token_reduction_end);
            int fuse_next_attention =
                !getenv("H3_DISABLE_FUSED_CROSS_BLOCK_ADALN") &&
                next_block < H3_DIT_BLOCKS &&
                dit->block_active[next_block] && !next_is_token_boundary;
            h3_dit_block streamed_weight;
            h3_dit_block *weight = &dit->blocks[block];
            h3_dit_stream_job stream_job;
            pthread_t stream_thread;
            int stream_started = 0;
            if (dit->ssd_streaming) {
                if (dit->stream_ready_layer != block ||
                    dit->stream_ready_slot > 1) {
                    fail(error, error_size,
                         "DiT SSD stream expected block %u, has block %u",
                         block, dit->stream_ready_layer);
                    return 0;
                }
                h3_dit_block *slot =
                    &dit->stream_slots[dit->stream_ready_slot];
                streamed_weight = dit->blocks[block];
                streamed_weight.qkv = slot->qkv;
                streamed_weight.out = slot->out;
                streamed_weight.fc1 = slot->fc1;
                streamed_weight.fc2 = slot->fc2;
                weight = &streamed_weight;

                unsigned future = next_active_block(dit, block);
                if (future == H3_DIT_BLOCKS)
                    future = first_active_block(dit);
                stream_job = (h3_dit_stream_job){
                    .dit = dit,
                    .layer = future,
                    .slot = dit->stream_ready_slot ^ 1u
                };
                int thread_error = pthread_create(
                    &stream_thread, NULL, read_stream_layer_thread,
                    &stream_job);
                if (thread_error) {
                    fail(error, error_size,
                         "cannot start DiT SSD prefetch for block %u: %s",
                         future, strerror(thread_error));
                    return 0;
                }
                stream_started = 1;
            }
            int block_ok = run_block(
                dit, block, step, weight, fused_token_adaln,
                fused_attention_input_quantized,
                fuse_next_attention, next_block,
                &carried_attention_adaln,
                &carried_attention_input_quantized,
                error, error_size);
            if (!block_ok) {
                if (stream_started) (void)pthread_join(stream_thread, NULL);
                return 0;
            }
            completed_blocks++;
            if (command_blocks &&
                completed_blocks < dit->active_block_count &&
                completed_blocks % command_blocks == 0)
                OP(h3_gpu_continue(dit->gpu), "continue DiT command chain");
            if (stream_started) {
                int gpu_ok = gpu_op(dit, h3_gpu_submit(dit->gpu),
                                    error, error_size,
                                    "submit streamed DiT block");
                double wait_started = stream_now();
                int join_error = pthread_join(stream_thread, NULL);
                dit->stream_wait_seconds += stream_now() - wait_started;
                if (!gpu_ok) return 0;
                if (join_error) {
                    fail(error, error_size,
                         "cannot join DiT SSD prefetch: %s",
                         strerror(join_error));
                    return 0;
                }
                dit->stream_bytes += stream_job.bytes;
                dit->stream_read_seconds += stream_job.seconds;
                if (!stream_job.ok) {
                    fail(error, error_size,
                         "cannot stream DiT block %u: %s",
                         stream_job.layer, stream_job.error);
                    return 0;
                }
                dit->stream_ready_layer = stream_job.layer;
                dit->stream_ready_slot = stream_job.slot;
                OP(h3_gpu_begin(dit->gpu),
                   "continue after streamed DiT block");
            }
        }
        if (use_token_reduction &&
            token_reduction_end == H3_DIT_BLOCKS &&
            !leave_token_reduction(dit, error, error_size)) return 0;
        if (dit->core_reuse > 1) {
            OP(h3_gpu_sub(dit->gpu, dit->core_residual, dit->hidden,
                          dit->core_input, hidden_elements),
               "cache DiT core residual");
            dit->core_residual_ready = 1;
        }
    } else {
        OP(h3_gpu_add(dit->gpu, dit->hidden, dit->hidden,
                           dit->core_residual, hidden_elements),
           "reuse DiT core residual");
    }
    dit->core_forward_count++;
    const h3_gpu_tensor *final = h3_dit_schedule_final(dit->schedule);
    int fused_final_head = dit->bf16_final &&
        !getenv("H3_DISABLE_FUSED_FINAL_HEAD") &&
        !getenv("H3_DISABLE_FUSED_FINAL_SLICE");
    if (fused_final_head) {
        OP(h3_gpu_adaln_linear_bf16(
            dit->gpu, dit->audio_output_bf16, dit->final_audio_inverse,
            dit->hidden, (size_t)dit->audio_target_start * HIDDEN,
            dit->final_norm, final, dit->final_audio_maps[step],
            dit->final_audio_w, dit->final_audio_b, dit->audio_rows, HIDDEN,
            AUDIO_CHANNELS, FINAL_SLOTS, 0, 1, 1e-5f),
           "fused final audio AdaLN/head");
        OP(h3_gpu_adaln_linear_bf16(
            dit->gpu, dit->video_output_bf16, dit->final_video_inverse,
            dit->hidden, (size_t)dit->video_target_start * HIDDEN,
            dit->final_norm, final, dit->final_video_maps[step],
            dit->final_video_w, dit->final_video_b, dit->video_rows, HIDDEN,
            VIDEO_PATCH, FINAL_SLOTS, 0, 1, 1e-5f),
           "fused final video AdaLN/head");
    } else if (getenv("H3_DISABLE_FUSED_FINAL_SLICE")) {
        OP(h3_gpu_copy(dit->gpu, dit->final_audio_input, 0, dit->hidden,
            (size_t)dit->audio_target_start * HIDDEN,
            (size_t)dit->audio_rows * HIDDEN), "slice final audio");
        OP(h3_gpu_copy(dit->gpu, dit->final_video_input, 0, dit->hidden,
            (size_t)dit->video_target_start * HIDDEN,
            (size_t)dit->video_rows * HIDDEN), "slice final video");
        OP(h3_gpu_adaln(dit->gpu, dit->final_audio_norm,
            dit->final_audio_input, dit->final_norm, final,
            dit->final_audio_maps[step], dit->audio_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "final audio AdaLN");
        OP(h3_gpu_adaln(dit->gpu, dit->final_video_norm,
            dit->final_video_input, dit->final_norm, final,
            dit->final_video_maps[step], dit->video_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "final video AdaLN");
    } else {
        OP(h3_gpu_adaln_offset(
            dit->gpu, dit->final_audio_norm, dit->hidden,
            (size_t)dit->audio_target_start * HIDDEN, dit->final_norm, final,
            dit->final_audio_maps[step], dit->audio_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "fused final audio slice/AdaLN");
        OP(h3_gpu_adaln_offset(
            dit->gpu, dit->final_video_norm, dit->hidden,
            (size_t)dit->video_target_start * HIDDEN, dit->final_norm, final,
            dit->final_video_maps[step], dit->video_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "fused final video slice/AdaLN");
    }
    if (dit->bf16_final && !fused_final_head) {
        OP(h3_gpu_linear(dit->gpu, dit->audio_output_bf16,
            dit->final_audio_norm, dit->final_audio_w, dit->final_audio_b,
            dit->audio_rows, HIDDEN, AUDIO_CHANNELS),
           "BF16 final audio head");
        OP(h3_gpu_linear(dit->gpu, dit->video_output_bf16,
            dit->final_video_norm, dit->final_video_w, dit->final_video_b,
            dit->video_rows, HIDDEN, VIDEO_PATCH),
           "BF16 final video head");
    } else if (!dit->bf16_final) {
        OP(h3_gpu_cast(dit->gpu, dit->final_audio_f32,
            dit->final_audio_norm, dit->audio_rows * HIDDEN),
           "final audio F32 cast");
        OP(h3_gpu_cast(dit->gpu, dit->final_video_f32,
            dit->final_video_norm, dit->video_rows * HIDDEN),
           "final video F32 cast");
        OP(h3_gpu_linear(dit->gpu, dit->audio_output,
            dit->final_audio_f32, dit->final_audio_w, dit->final_audio_b,
            dit->audio_rows, HIDDEN, AUDIO_CHANNELS), "final audio head");
        OP(h3_gpu_linear(dit->gpu, dit->video_output,
            dit->final_video_f32, dit->final_video_w, dit->final_video_b,
            dit->video_rows, HIDDEN, VIDEO_PATCH), "final video head");
        OP(h3_gpu_cast(dit->gpu, dit->audio_output_bf16,
            dit->audio_output, dit->audio_rows * AUDIO_CHANNELS),
           "final audio output cast");
        OP(h3_gpu_cast(dit->gpu, dit->video_output_bf16,
            dit->video_output, dit->video_rows * VIDEO_PATCH),
           "final video output cast");
    }
    if (submit) OP(h3_gpu_submit(dit->gpu), "submit DiT forward");
#undef OP
    return 1;
}

size_t h3_dit_video_elements(const h3_dit *dit) {
    return dit ? (size_t)VIDEO_CHANNELS * (size_t)dit->latent_t *
        (size_t)dit->latent_h * (size_t)dit->latent_w : 0;
}

size_t h3_dit_audio_elements(const h3_dit *dit) {
    return dit ? (size_t)AUDIO_CHANNELS * AUDIO_STREAMS *
        (size_t)dit->audio_t : 0;
}

// TODO: dit cache is currently not compatible with lup, dit will need to be reloaded before/after each hi-res pass
/* Restore canonical lo-res serving state after a lup transition mutated the
 * prepared DiT (hi-res layout, upscaler sigmas, hi-res schedule/rope/maps/
 * activations). Mirrors h3_dit_load's prepare sequence minus weights, GPU,
 * core and text refinement: core weights are layout-independent and stay
 * resident unless the transition swapped the LoRA stores in (swapped back +
 * reloaded here) or SSD streaming demands a re-prime, and refined_text
 * belongs to the same conditioning as the prepared cache key, so it stays
 * valid. The caller must pass this run's live text embedding —
 * prepare_maps rebuilds the modulation row maps from its tags — and a cache
 * hit guarantees its tokens match the load-time text.
 * video_input/audio_input and the final-head buffers are re-sized by
 * allocate_activations for the restored geometry; the caller hands fresh
 * condition rows over afterwards. */
static int restore_lores_state(h3_dit *dit, const h3_text_embedding *text,
                               char *error, size_t error_size) {
    if (!text || !text->values) {
        fail(error, error_size,
             "cannot restore the prepared DiT without its text embedding");
        return 0;
    }
    /* If the lup transition swapped the hi-res LoRA stores in, swap them
     * back and reload the core with the lo-res set — the one case that
     * needs a core reload on restore (SSD streaming re-primes too). The
     * swap must precede the precompute, which merges dit->loras. */
    int reload_core = dit->ssd_streaming;
    if (dit->lup_loras_active) {
        for (int i = 0; i < H3_MAX_LORAS; i++) {
            h3_weight_store *tmp = dit->loras[i];
            dit->loras[i] = dit->lup_loras[i];
            dit->lup_loras[i] = tmp;
            float strength = dit->lora_strengths[i];
            dit->lora_strengths[i] = dit->lup_lora_strengths[i];
            dit->lup_lora_strengths[i] = strength;
        }
        dit->lup_loras_active = 0;
        reload_core = 1;
    } else if (dit->lup_loras_differ) {
        /* An upscale-only abort freed the core before any swap could
         * happen (lup_update_dit never ran), so active is still 0: reload
         * with the untouched lo-res set. A completed differing transition
         * always leaves active set, so this cannot double-load. */
        reload_core = 1;
    }
    /* Free the hi-res derived state. Core stays resident unless the swap
     * above or SSD streaming demands a reload; previous velocities are
     * re-prepared at denoise entry when reuse > 1. */
    free_rope(dit);
    free_maps(dit);
    free_projection_maps(dit);
    free_token_reduction_maps(dit);
    free_previous_velocities(dit);
    free_activations(dit);
    h3_dit_schedule_free(&dit->schedule);
    dit->layout = dit->lores_layout;
    dit->sigmas = dit->lores_sigmas;
    if (!dit->layout ||
        !validate_layout(dit, text, error, error_size) ||
        !configure_token_reduction(dit, dit->token_reduction,
                                   error, error_size)) {
        fail(error, error_size, "cannot restore the prepared DiT layout");
        return 0;
    }
    schedule_progress schedule_state = {NULL, NULL};
    dit->schedule = h3_dit_schedule_precompute(
        dit->gpu, dit->weights, dit->loras, dit->lora_strengths, &dit->sigmas,
        dit->video_condition_rows != 0, dit->audio_condition_rows != 0,
        schedule_report, &schedule_state, error, error_size);
    if (dit->schedule) {
        configure_gate_ranked_blocks(dit);
        h3_dit_schedule_prune(dit->schedule, dit->block_active, H3_DIT_BLOCKS);
    }
    if (reload_core) free_core(dit);
    if (!dit->schedule ||
        !prepare_rope(dit, error, error_size) ||
        !prepare_maps(dit, text, error, error_size) ||
        !prepare_projection_maps(dit, error, error_size) ||
        !prepare_token_reduction_maps(dit, error, error_size) ||
        (reload_core && !load_core(dit, NULL, NULL, error, error_size)) ||
        !allocate_activations(dit, error, error_size) ||
        !refresh_sparse_pass(dit, error, error_size)) {
        fail(error, error_size, "cannot restore the prepared DiT");
        return 0;
    }
    dit->needs_restore = 0;
    return 1;
}

int h3_dit_reset_run(h3_dit *dit,
                     const h3_text_embedding *text,
                     h3_gpu_tensor *condition_video_rows,
                     h3_gpu_tensor *condition_audio_rows,
                     char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit) {
        h3_gpu_tensor_free(condition_video_rows);
        h3_gpu_tensor_free(condition_audio_rows);
        fail(error, error_size, "prepared DiT is absent");
        return 0;
    }
    /* A lup transition left the DiT in hi-res state; restore canonical
     * lo-res serving state before validating fresh condition rows against
     * it (the row counts come from the layout). */
    if (dit->needs_restore &&
        !restore_lores_state(dit, text, error, error_size)) {
        h3_gpu_tensor_free(condition_video_rows);
        h3_gpu_tensor_free(condition_audio_rows);
        return 0;
    }
    size_t wanted_video =
        (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t wanted_audio =
        (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if ((wanted_video == 0) != (condition_video_rows == NULL) ||
        (wanted_audio == 0) != (condition_audio_rows == NULL) ||
        (condition_video_rows &&
         (h3_gpu_tensor_elements(condition_video_rows) != wanted_video ||
          h3_gpu_tensor_dtype(condition_video_rows) != H3_GPU_F32)) ||
        (condition_audio_rows &&
         (h3_gpu_tensor_elements(condition_audio_rows) != wanted_audio ||
          h3_gpu_tensor_dtype(condition_audio_rows) != H3_GPU_F32))) {
        h3_gpu_tensor_free(condition_video_rows);
        h3_gpu_tensor_free(condition_audio_rows);
        fail(error, error_size, "prepared DiT condition rows do not match");
        return 0;
    }
    int video_handoff = consume_condition_rows(
        dit, dit->video_input, condition_video_rows, wanted_video);
    int audio_handoff = consume_condition_rows(
        dit, dit->audio_input, condition_audio_rows, wanted_audio);
    if (!video_handoff || !audio_handoff) {
        fail(error, error_size, "cannot refresh prepared DiT conditions");
        return 0;
    }
    dit->core_forward_count = 0;
    dit->core_residual_ready = 0;
    return 1;
}

int h3_dit_get_gpu_stats(const h3_dit *dit, h3_gpu_stats *stats) {
    return dit && h3_gpu_get_stats(dit->gpu, stats);
}

static inline float extrapolation_ratio(float current_sigma,
                                        float last_sigma,
                                        float previous_sigma,
                                        int have_previous) {
    if (!have_previous) return 0.0f;
    float denominator = last_sigma - previous_sigma;
    float ratio = denominator != 0.0f
        ? (current_sigma - last_sigma) / denominator : 0.0f;
    /* Reuse intervals are deliberately small. This guard prevents malformed
     * custom schedules from turning one cached evaluation into an explosion. */
    if (ratio < -2.0f) ratio = -2.0f;
    if (ratio > 2.0f) ratio = 2.0f;
    return ratio;
}

int h3_dit_reuse_schedule(int steps, int reuse_interval, uint8_t *selected,
                          size_t selected_count) {
    if (steps < 1 || reuse_interval < 1 || reuse_interval > 32 || !selected ||
        selected_count < (size_t)steps) return -1;
    memset(selected, 0, (size_t)steps);
    int count = 0;
    for (int step = 0; step < steps; step++) {
        if (reuse_interval == 1 || step == 0 || step == steps - 1 ||
            step % reuse_interval == 0) {
            selected[step] = 1;
            count++;
        }
    }
    return count;
}

// TODO: Move to config "reuse_steps" array
static int parse_reuse_steps(int steps, uint8_t *selected) {
    const char *text = getenv("H3_REUSE_STEPS");
    if (!text || !*text) return 0;
    memset(selected, 0, (size_t)steps);
    int count = 0;
    int previous = -1;
    while (*text) {
        char *end = NULL;
        long value = strtol(text, &end, 10);
        if (end == text || value < 0 || value >= steps ||
            value <= previous) return -1;
        selected[value] = 1;
        previous = (int)value;
        count++;
        if (!*end) break;
        if (*end != ',') return -1;
        text = end + 1;
        if (!*text) return -1;
    }
    return selected[0] && selected[steps - 1] ? count : -1;
}

static unsigned gpu_sampler_window(void) {
    const char *value = getenv("H3_GPU_SAMPLER_WINDOW");
    if (!value || !*value) return 1;
    char *end = NULL;
    long parsed = strtol(value, &end, 10);
    return end != value && !*end && parsed >= 0 && parsed <= H3_MAX_STEPS
        ? (unsigned)parsed : 1;
}

/* Re-creates the cheap lup shell on a cached DiT reused after a lup
 * transition (the transition frees the lup object). The weights themselves
 * load at the transition. The context points at THIS run's config and the
 * DiT-owned layout/text; a config borrowed from the run that loaded this
 * DiT may be long gone, so re-point it when the shell exists. */
static int lup_ensure_shell(h3_dit *dit, h3_config *config,
                            h3_dit_progress progress, void *progress_opaque,
                            char *error, size_t error_size) {
    if (!config->lup_config.enabled) return 1;
    if (dit->lup) {
        h3_lup_get_context(dit->lup)->config = &config->lup_config;
        return 1;
    }
    if (!dit->lup_path) {
        fail(error, error_size,
             "latent upscaler unavailable: missing upscaler path");
        return 0;
    }
    char *lup_init_path = strdup(dit->lup_path);
    if (!lup_init_path) {
        fail(error, error_size,
             "out of memory copying the latent upscaler path");
        return 0;
    }
    lup_progress lup_state = {progress, progress_opaque};
    /* h3_lup_init only fails on allocation and does not take ownership
     * of the path on failure. */
    dit->lup = h3_lup_init(lup_init_path, &config->lup_config,
                           dit->lup_layout, dit->lup_text,
                           lup_init_report, &lup_state,
                           error, error_size);
    if (!dit->lup) {
        free(lup_init_path);
        return 0;
    }
    return 1;
}

// TODO: Integrate denoise_euler_gpu into h3_dit_denoise_euler. ...
// ... Favor ping-ponging to reduce rampant allocating
int h3_dit_denoise(h3_dit *dit, h3_config *config,
                   h3_gpu_tensor **video_out, h3_gpu_tensor **audio_out,
                   h3_dit_progress progress, void *progress_opaque,
                   h3_dit_preview preview, void *preview_opaque,
                   char *error, size_t error_size) {
    h3_gpu *gpu = dit->gpu;
    int ok = 1;
    if (error && error_size) error[0] = '\0';

    // Check for valid dit denoise parameters
    if (!dit ||
        config->reuse < 1 ||
        config->reuse > 32 ||
        dit->sigmas.steps != h3_dit_schedule_steps(dit->schedule)) {
        fail(error, error_size, "invalid denoise parameters");
        return 0;
    }
    if (!lup_ensure_shell(dit, config, progress, progress_opaque,
                          error, error_size))
        return 0;

#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) { ok = 0; goto end; }   \
} while (0)

    // Verify latents and rows size
    size_t video_latent_count = (size_t)VIDEO_CHANNELS * dit->latent_t * dit->latent_h * dit->latent_w;
    size_t audio_latent_count = (size_t)AUDIO_CHANNELS * AUDIO_STREAMS * dit->audio_t;
    size_t video_count = (size_t)dit->video_rows * VIDEO_PATCH;
    size_t audio_count = (size_t)dit->audio_rows * AUDIO_CHANNELS;
    if (video_latent_count != video_count || audio_latent_count != audio_count) {
        fail(error, error_size, "latents and rows size mismatch");
        return 0;
    }
    // Count and offset of latents within input
    size_t video_offset = (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t audio_offset = (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if (video_count > UINT32_MAX || audio_count > UINT32_MAX ||
        video_offset > UINT32_MAX - video_count || audio_offset > UINT32_MAX - audio_count) {
        fail(error, error_size, "latent size too large or offset out of bounds");
        return 0;
    }

    // Create video/audio tensors
    h3_gpu_tensor *video_latent = h3_gpu_tensor_new(dit->gpu, video_count, H3_GPU_F32);
    h3_gpu_tensor *audio_latent = h3_gpu_tensor_new(dit->gpu, audio_count, H3_GPU_F32);
    h3_gpu_tensor *x0_scratch = preview && config->preview_mode == H3_PREVIEW_ESTIMATE
        ? h3_gpu_tensor_new(dit->gpu, video_count, H3_GPU_F32) : NULL;
    /* Saved lo-res condition rows for the lup transition (P4d). */
    h3_gpu_tensor *saved_video = NULL, *saved_audio = NULL;
    if (!video_latent || !audio_latent ||
        (preview && config->preview_mode == H3_PREVIEW_ESTIMATE && !x0_scratch)) {
        fail(error, error_size, "out of memory allocating latent/row tensors");
        ok = 0;
        goto end;
    }

    // Determine reuse policy
    uint8_t selected[H3_MAX_STEPS] = {0};
    int selected_count = h3_dit_reuse_schedule(
        dit->sigmas.steps, config->reuse, selected, sizeof(selected));
    int custom_count = config->reuse > 1 ?
        parse_reuse_steps(dit->sigmas.steps, selected) : 0;
    if (selected_count < 0 || custom_count < 0) {
        fail(error, error_size,
             "H3_REUSE_STEPS must be increasing and include 0 and %d",
             dit->sigmas.steps - 1);
        return 0;
    }
    if (custom_count > 0) selected_count = custom_count;
    if (config->reuse > 1 && getenv("H3_PROFILE"))
        fprintf(stderr, "h3: %s reuse schedule has %d evaluations\n",
                custom_count > 0 ? "custom" : "selected", selected_count);
    // Only allocate reuse velocity tensors if needed
    if (config->reuse > 1 && !prepare_previous_velocities(dit, error, error_size)) {
        fail(error, error_size, "failed to prepare reuse velocity tensors");
        return 0;
    }

    // TODO: Get rid if this, determine a rational approach if
    unsigned window = gpu_sampler_window();
    int disable_command_split = window == 1 &&
                                getenv("H3_DIT_COMMAND_BLOCKS") == NULL;
    if (getenv("H3_PROFILE"))
        fprintf(stderr, "h3: sampler encode window is %s; internal split "
                "%s\n", window ? "bounded" : "unbounded",
                disable_command_split ? "disabled" : "enabled");

    // Generate noise, patchify video and pack audio, then copy to input
    // TODO: Generate directly into video and audio input via offset and count?
    h3_rng rng;
    h3_rng_seed(&rng, config->seed);
    OP(h3_gpu_begin(gpu),
        "denoise input begin");
    OP(h3_gpu_randn(gpu, video_latent, &rng, 1.0, (uint32_t)video_count),
        "denoise input noise video");
    OP(h3_gpu_randn(gpu, audio_latent, &rng, 1.0, (uint32_t)audio_count),
        "denoise input noise audio");
    OP(h3_gpu_copy(gpu, dit->video_input, video_offset, video_latent, 0, video_count),
        "denoise input copy video");
    //OP(h3_gpu_patchify(gpu, dit->video_input, video_offset, video_latent, dit->latent_t, dit->latent_h, dit->latent_w),
    //    "denoise input patchify");
    OP(h3_gpu_copy(gpu, dit->audio_input, audio_offset, audio_latent, 0, audio_count),
        "denoise input copy audio");
    //OP(h3_gpu_pack_audio(gpu, dit->audio_input, audio_offset, audio_latent, dit->audio_t),
    //    "denoise input pack audio");
    OP(h3_gpu_submit(gpu),
        "denoise input submit");

    int steps = dit->sigmas.steps;
    if (dit->lup) {
        h3_lup_context *context = h3_lup_get_context(dit->lup);
        steps += context->config->steps;
    }
    int last_evaluated = -1;
    int previous_evaluated = -1;
    unsigned pending_evaluations = 0;
    int command_active = 0;
    int upscale_only_done = 0;
    int hiress_skipped = 0;
    for (int step_i = 0, step = 0; step_i < steps && ok; step++, step_i++) {
        report(progress, progress_opaque, "denoise", step_i, steps);

        if (!command_active) {
            OP(h3_gpu_begin(gpu),
                "denoise step begin");
            command_active = 1;
        }

        int evaluate = selected[step];
        if (evaluate) {
            // Reuse: Cache previous velocity
            if (last_evaluated >= 0 && config->reuse > 1) {
                OP(h3_gpu_copy(gpu, dit->previous_video_velocity, 0, dit->video_output_bf16, 0, video_count),
                    "cache previous video velocity");
                OP(h3_gpu_copy(gpu, dit->previous_audio_velocity, 0, dit->audio_output_bf16, 0, audio_count),
                    "cache previous audio velocity");
                previous_evaluated = last_evaluated;
            }

            // Forward
            if (!encode_forward(dit, step, 0, 0, disable_command_split, error, error_size)) {
                ok = 0;
                goto end;
            }
            last_evaluated = step;
            pending_evaluations++;
        }

        float video_ratio = evaluate ? 0.0f : extrapolation_ratio(
            dit->sigmas.video[step], dit->sigmas.video[last_evaluated],
            previous_evaluated >= 0
                ? dit->sigmas.video[previous_evaluated] : 0.0f,
            previous_evaluated >= 0);
        float audio_ratio = evaluate ? 0.0f : extrapolation_ratio(
            dit->sigmas.audio[step], dit->sigmas.audio[last_evaluated],
            previous_evaluated >= 0
                ? dit->sigmas.audio[previous_evaluated] : 0.0f,
            previous_evaluated >= 0);
        const h3_gpu_tensor *previous_video = previous_evaluated >= 0
            ? dit->previous_video_velocity : dit->video_output_bf16;
        const h3_gpu_tensor *previous_audio = previous_evaluated >= 0
            ? dit->previous_audio_velocity : dit->audio_output_bf16;
        OP(h3_gpu_euler(gpu, dit->video_input, video_offset,
                        dit->video_output_bf16, previous_video,
                        (uint32_t)video_count,
                        dit->sigmas.video[step] - dit->sigmas.video[step + 1],
                        video_ratio),
            "denoise step euler video");
        OP(h3_gpu_euler(gpu, dit->audio_input, audio_offset,
                        dit->audio_output_bf16, previous_audio,
                        (uint32_t)audio_count,
                        dit->sigmas.audio[step] - dit->sigmas.audio[step + 1],
                        audio_ratio),
            "denoise step euler audio");
        if (evaluate || preview) {
            int finish = preview || step + 1 == dit->sigmas.steps ||
                         (window && pending_evaluations >= window);
            OP(finish ? h3_gpu_submit(gpu)
                      : h3_gpu_continue(gpu),
                finish ? "denoise submit window"
                       : "denoise continue");
            if (finish) {
                command_active = 0;
                pending_evaluations = 0;
            }
        }
        if (preview && config->preview_mode == H3_PREVIEW_ESTIMATE) {
            /* x0 = x_t + sigma_t * v, reusing the exact velocity composite
             * (last + ratio * (last - previous)) this step's real Euler
             * update just applied — see h3_dit_denoise_euler's doc
             * comment. Computed into a scratch tensor so the real sampling
             * state (dit->video_input) is untouched. */
            OP(h3_gpu_begin(gpu),
                "denoise preview estimate begin");
            OP(h3_gpu_copy(gpu, x0_scratch, 0, dit->video_input, video_offset, video_count),
                "denoise preview estimate copy");
            OP(h3_gpu_euler(gpu, x0_scratch, 0, dit->video_output_bf16,
                            previous_video, (uint32_t)video_count,
                            dit->sigmas.video[step + 1], video_ratio),
                "denoise preview estimate step");
            OP(h3_gpu_submit(gpu),
                "denoise preview estimate submit");
        }
        if (preview) {
            const h3_gpu_tensor *source = config->preview_mode == H3_PREVIEW_ESTIMATE
                ? x0_scratch : dit->video_input;
            size_t source_offset = config->preview_mode == H3_PREVIEW_ESTIMATE
                ? 0 : video_offset;
            OP(h3_gpu_begin(gpu),
                "denoise preview begin");
            OP(h3_gpu_unpatchify(gpu, video_latent, source, source_offset, dit->latent_t, dit->latent_h, dit->latent_w),
                "denoise preview unpatchify");
            OP(h3_gpu_submit(gpu),
                "denoise preview submit");
            if (preview(step + 1, dit->sigmas.steps,
                        video_latent, h3_dit_video_elements(dit),
                        preview_opaque)) {
                fail(error, error_size,
                     "denoising preview stopped at step %d", step + 1);
                ok = 0;
                goto end;
            }
        }

        // Latent upscaler, free after upscaling
        if (dit->lup) {
            h3_lup_context *context = h3_lup_get_context(dit->lup);
            int steps_hires = context->config->steps;
            int steps_lores = steps - steps_hires;
            /* denoise<=0 or no hi-res steps: the upscaled latent is the
             * final output — skip the hi-res pass entirely (upscale-only).
             * Computed here because the lup context dies below. */
            int upscale_only = steps_hires <= 0 ||
                               context->config->denoise <= 0.0f;
            if ((step_i + 1) == steps_lores) {
                // TODO: Figure out all this command splitting, I'm thinking one command per step, one per lup
                if (command_active) {
                    OP(h3_gpu_submit(gpu),
                        "denoise step submit");
                    command_active = 0;
                }
                report(progress, progress_opaque, "denoise", step_i + 1, steps);
                /* Save the condition rows before lup_free_dit releases the
                 * input buffers: FL2VA anchor rows scale with the spatial
                 * geometry and must be migrated into the hi-res buffers
                 * after the layout swap (P4d). Upscale-only runs never
                 * migrate, so skip the copies there. */
                if (!upscale_only) {
                    ok = lup_save_condition_rows(dit, &saved_video,
                                                 &saved_audio,
                                                 error, error_size);
                    if (!ok) goto end;
                }
                // Unpatchify
                OP(h3_gpu_begin(gpu),
                    "denoise lup input begin");
                OP(h3_gpu_unpatchify(gpu, video_latent, dit->video_input, video_offset, dit->latent_t, dit->latent_h, dit->latent_w),
                    "denoise lup input unpatchify");
                OP(h3_gpu_copy(gpu, audio_latent, 0, dit->audio_input, audio_offset, audio_count),
                    "denoise lup input copy audio");
                //OP(h3_gpu_unpack_audio(gpu, audio_latent, dit->audio_input, audio_offset, dit->audio_t),
                //    "denoise lup input unpack audio");
                OP(h3_gpu_submit(gpu),
                    "denoise lup input submit");
                // Free old DiT activations (core stays when the LoRA set
                // is unchanged and streaming is off)
                lup_free_dit(dit, !lup_transition_reloads_core(dit));
                // LUP
                lup_progress lup_state = {progress, progress_opaque};
                // LUP Load
                ok = h3_lup_load(dit->lup, dit->gpu,
                                 lup_load_report, &lup_state,
                                 error, error_size);
                if (!ok) {
                    fail(error, error_size, "latent upscaler load failed");
                    goto free_lup;
                }
                // LUP Forward
                ok = h3_lup_forward(dit->lup, &video_latent,
                                    dit->latent_t, dit->latent_h, dit->latent_w,
                                    lup_forward_report, &lup_state,
                                    error, error_size);
                if (!ok) {
                    fail(error, error_size, "latent upscaler forward failed");
                    goto free_lup;
                }
                // Retain LUP context
                h3_lup_context context_retained = *context;
            free_lup:
                // Free Latent Upscaler
                h3_lup_free(dit->lup);
                dit->lup = NULL;
                if (!ok) break;
                if (upscale_only) {
                    /* lup_free_dit already released the derived state and
                     * the lup object is gone; flag the lazy restore so a
                     * cached reuse rebuilds canonical lo-res state. */
                    dit->needs_restore = 1;
                    upscale_only_done = 1;
                    hiress_skipped = steps_hires;
                    break;
                }
                // Update DiT
                ok = lup_update_dit(dit, &context_retained, video_latent, audio_latent, (uint64_t)config->seed, progress, progress_opaque, error, error_size);
                if (!ok) {
                    fail(error, error_size, "latent upscaler update failed");
                    break;
                }
                /* Migrate the saved condition rows into the fresh hi-res
                 * input buffers, then recompute the row offsets from the
                 * updated condition-row counts (R5). */
                ok = lup_migrate_condition_rows(dit, saved_video, saved_audio,
                                                error, error_size);
                free_tensor(&saved_video);
                free_tensor(&saved_audio);
                if (!ok) break;
                size_t new_video_offset =
                    (size_t)dit->video_condition_rows * VIDEO_PATCH;
                size_t new_video_count =
                    (size_t)dit->video_rows * VIDEO_PATCH;
                size_t new_audio_offset =
                    (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
                if (new_video_offset > UINT32_MAX - new_video_count ||
                    new_audio_offset > UINT32_MAX - audio_count) {
                    fail(error, error_size,
                         "hi-res latent size too large or offset out of bounds");
                    break;
                }
                video_offset = new_video_offset;
                audio_offset = new_audio_offset;
                //printf("\nvideo_offset %d\n", video_offset);
                //printf("\naudio_offset %d\n", audio_offset);
                //fflush(stdout);
                // Patchify
                OP(h3_gpu_begin(gpu),
                    "denoise lup output begin");
                OP(h3_gpu_patchify(gpu, dit->video_input, video_offset, video_latent, dit->latent_t, dit->latent_h, dit->latent_w),
                    "denoise lup output patchify");
                OP(h3_gpu_copy(gpu, dit->audio_input, audio_offset, audio_latent, 0, audio_count),
                    "denoise lup output copy audio");
                //OP(h3_gpu_pack_audio(gpu, dit->audio_input, audio_offset, audio_latent, dit->audio_t),
                //    "denoise lup output pack audio");
                OP(h3_gpu_submit(gpu),
                    "denoise lup output submit");
                // Reset reuse policy
                selected_count = h3_dit_reuse_schedule(
                    dit->sigmas.steps, config->reuse, selected, sizeof(selected));
                custom_count = config->reuse > 1 ?
                    parse_reuse_steps(dit->sigmas.steps, selected) : 0;
                if (selected_count < 0 || custom_count < 0) {
                    fail(error, error_size,
                         "H3_REUSE_STEPS must be increasing and include 0 and %d",
                         dit->sigmas.steps - 1);
                    return 0;
                }
                if (custom_count > 0) selected_count = custom_count;
                if (config->reuse > 1 && getenv("H3_PROFILE"))
                    fprintf(stderr, "h3: %s reuse schedule has %d evaluations\n",
                            custom_count > 0 ? "custom" : "selected", selected_count);
                // Only allocate reuse velocity tensors if needed
                if (config->reuse > 1 && !prepare_previous_velocities(dit, error, error_size)) {
                    fail(error, error_size, "failed to prepare reuse velocity tensors");
                    return 0;
                }
                // Reset local function vars
                video_count = (size_t)dit->video_rows * VIDEO_PATCH;
                free_tensor(&x0_scratch);
                x0_scratch = preview && config->preview_mode == H3_PREVIEW_ESTIMATE
                    ? h3_gpu_tensor_new(dit->gpu, video_count, H3_GPU_F32) : NULL;
                // Reset step for hi-res pass
                step = -1; // Will be 0 after this iter finishes
            }
        }

        report(progress, progress_opaque, "denoise", step_i + 1, steps);
    }
    if (command_active)
        OP(h3_gpu_submit(gpu),
            "denoise step submit");
    int done_steps = steps - hiress_skipped;
    report(progress, progress_opaque, "denoise", done_steps, done_steps);

    /* Upscale-only runs stop right after the lup pass: video_latent already
     * holds the final hi-res tensor and audio_latent the packed audio state
     * copied in at the transition. The output re-sync below would read
     * dit->video_input, which lup_free_dit released. */
    if (!upscale_only_done) {
        // Unpatchify video and unpack audio
        OP(h3_gpu_begin(gpu),
            "denoise output begin");
        OP(h3_gpu_unpatchify(gpu, video_latent, dit->video_input, video_offset, dit->latent_t, dit->latent_h, dit->latent_w),
            "denoise output unpatchify");
        // Leave audio packed for audio vae
        OP(h3_gpu_copy(gpu, audio_latent, 0, dit->audio_input, audio_offset, audio_count),
            "denoise output copy audio");
        //OP(h3_gpu_unpack_audio(gpu, audio_latent, dit->audio_input, audio_offset, dit->audio_t),
        //    "denoise output unpack audio");
        OP(h3_gpu_submit(gpu),
            "denoise output submit");
    }

    // Output latents
    *video_out = video_latent;
    *audio_out = audio_latent;
    goto success;
end:
    if (!ok) {
        printf("end: %s\n", error);
        fflush(stdout);
    }
    free_tensor(&video_latent);
    free_tensor(&audio_latent);
success:
#undef OP
    free_tensor(&x0_scratch);
    free_tensor(&saved_video);
    free_tensor(&saved_audio);
    if (!ok) return 0;

    report(progress, progress_opaque, "denoise", dit->sigmas.steps, dit->sigmas.steps);
    h3_gpu_profile_mark(dit->gpu, "denoise");
    return 1;
}

/*
int h3_dit_denoise_euler(h3_dit *dit, h3_config *config,
                         float **video_out, float **audio_out,
                         h3_dit_progress progress, void *progress_opaque,
                         h3_dit_preview preview, void *preview_opaque,
                         char *error, size_t error_size) {
    h3_gpu *gpu = dit->gpu;
    if (error && error_size) error[0] = '\0';
    if (!dit || config->reuse < 1 ||
        config->reuse > 32 ||
        dit->sigmas.steps != h3_dit_schedule_steps(dit->schedule)) {
        fail(error, error_size, "invalid Euler denoising arguments");
        return 0;
    }
    if (!lup_ensure_shell(dit, config, progress, progress_opaque,
                          error, error_size))
        return 0;
    // Create video/audio float tensors
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    h3_gpu_tensor *video_latent_t = h3_gpu_tensor_new(dit->gpu, video_count, H3_GPU_F32);
    h3_gpu_tensor *audio_latent_t = h3_gpu_tensor_new(dit->gpu, audio_count, H3_GPU_F32);
    if (!video_latent_t || !audio_latent_t) {
        fail(error, error_size, "out of memory allocating latent tensors");
        return 0;
    }
    // Generate noise

    // TODO: Integrate "gpu" route
    // .. Done!

    uint8_t selected[H3_MAX_STEPS] = {0};
    int selected_count = h3_dit_reuse_schedule(
        dit->sigmas.steps, config->reuse, selected, sizeof(selected));
    int custom_count = config->reuse > 1 ?
        parse_reuse_steps(dit->sigmas.steps, selected) : 0;
    if (selected_count < 0 || custom_count < 0) {
        fail(error, error_size,
             "H3_REUSE_STEPS must be increasing and include 0 and %d",
             dit->sigmas.steps - 1);
        return 0;
    }
    if (custom_count > 0) selected_count = custom_count;
    if (config->reuse > 1 && getenv("H3_PROFILE"))
        fprintf(stderr, "h3: %s reuse schedule has %d evaluations\n",
                custom_count > 0 ? "custom" : "selected", selected_count);

    h3_gpu_tensor *video_velocity = h3_gpu_tensor_new(dit->gpu, video_count, H3_GPU_F32);
    h3_gpu_tensor *audio_velocity = h3_gpu_tensor_new(dit->gpu, audio_count, H3_GPU_F32);
    h3_gpu_tensor *last_video = config->reuse > 1
        ? h3_gpu_tensor_new(dit->gpu, video_count, H3_GPU_F32) : NULL;
    h3_gpu_tensor *previous_video = config->reuse > 1
        ? h3_gpu_tensor_new(dit->gpu, video_count, H3_GPU_F32) : NULL;
    h3_gpu_tensor *last_audio = config->reuse > 1
        ? h3_gpu_tensor_new(dit->gpu, audio_count, H3_GPU_F32) : NULL;
    h3_gpu_tensor *previous_audio = config->reuse > 1
        ? h3_gpu_tensor_new(dit->gpu, audio_count, H3_GPU_F32) : NULL;
    if (!video_velocity || !audio_velocity ||
        (config->reuse > 1 &&
         (!last_video || !previous_video || !last_audio || !previous_audio))) {
        fail(error, error_size, "out of memory allocating velocity tensors");
        free_tensor(&video_velocity); free_tensor(&audio_velocity);
        free_tensor(&last_video); free_tensor(&last_audio);
        free_tensor(&previous_video); free_tensor(&previous_audio);
        return 0;
    }

    int steps = dit->sigmas.steps;
    if (dit->lup) {
        h3_lup_context *context = h3_lup_get_context(dit->lup);
        steps += context->config->steps;
    }
    int ok = 1;
    int last_evaluated = -1;
    int previous_evaluated = -1;
    for (int step_i = 0, step = 0; step_i < steps && ok; step++, step_i++) {
        report(progress, progress_opaque, "denoise", step_i, steps);
        int evaluate = selected[step];
        if (evaluate) {
            ok = h3_dit_forward(dit, step, video_latent, audio_latent,
                                video_velocity, audio_velocity,
                                error, error_size);
            if (ok && config->reuse > 1) {
                h3_gpu_begin(gpu);
                if (last_evaluated >= 0) {
                    h3_gpu_copy(gpu, previous_video, 0, last_video, 0, video_count);
                    h3_gpu_copy(gpu, previous_audio, 0, last_audio, 0, audio_count);
                    previous_evaluated = last_evaluated;
                }
                h3_gpu_copy(gpu, last_video, 0, video_velocity, 0, video_count);
                h3_gpu_copy(gpu, last_audio, 0, audio_velocity, 0, video_count);
                last_evaluated = step;
                h3_gpu_submit(gpu);
            }
        } else {
            extrapolate_velocity(
                video_velocity, last_video, previous_video, video_count,
                dit->sigmas.video[step], dit->sigmas.video[last_evaluated],
                previous_evaluated >= 0
                    ? dit->sigmas.video[previous_evaluated] : 0.0f,
                previous_evaluated >= 0);
            extrapolate_velocity(
                audio_velocity, last_audio, previous_audio, audio_count,
                dit->sigmas.audio[step], dit->sigmas.audio[last_evaluated],
                previous_evaluated >= 0
                    ? dit->sigmas.audio[previous_evaluated] : 0.0f,
                previous_evaluated >= 0);
        }
        if (ok) {
            ok = h3_euler_velocity_step(
                     video_latent, video_velocity, video_count,
                     dit->sigmas.video[step], dit->sigmas.video[step + 1]) &&
                 h3_euler_velocity_step(
                     audio_latent, audio_velocity, audio_count,
                     dit->sigmas.audio[step], dit->sigmas.audio[step + 1]);
            if (!ok) fail(error, error_size,
                          "Euler solver rejected step %d", step);
        }
        if (ok && preview) {
            const float *preview_latent = *video_latent;
            float *estimate = NULL;
            if (config->preview_mode == H3_PREVIEW_ESTIMATE) {
                // x0 = x_t + sigma_t * v: the estimated clean sample implied
                // by this step's velocity, rather than the raw noisy sample
                // itself. See h3_dit_denoise_euler_preview's doc comment.
                estimate = malloc(video_count * sizeof(*estimate));
                if (!estimate) {
                    fail(error, error_size,
                         "out of memory computing preview estimate");
                    ok = 0;
                } else {
                    float sigma = dit->sigmas.video[step + 1];
                    for (size_t i = 0; i < video_count; i++)
                        estimate[i] = *video_latent[i] + sigma * video_velocity[i];
                    preview_latent = estimate;
                }
            }
            if (ok && preview(step + 1, dit->sigmas.steps, preview_latent,
                              video_count, preview_opaque)) {
                fail(error, error_size,
                     "denoising preview stopped at step %d", step + 1);
                ok = 0;
            }
            free(estimate);
        }

        // Latent upscaler, free after upscaling
        if (dit->lup) {
            h3_lup_context *context = h3_lup_get_context(dit->lup);
            int steps_hires = context->config->steps;
            int steps_lores = steps - steps_hires;
            if ((step_i + 1) == steps_lores) {
                report(progress, progress_opaque, "denoise", step_i + 1, steps);
                // Free old DiT activations (core stays when the LoRA set
                // is unchanged and streaming is off)
                lup_free_dit(dit, !lup_transition_reloads_core(dit));
                // LUP
                lup_progress lup_state = {progress, progress_opaque};
                // LUP Load
                ok = h3_lup_load(dit->lup, dit->gpu,
                                 lup_load_report, &lup_state, error, error_size);
                if (!ok) {
                    fail(error, error_size, "latent upscaler load failed");
                    goto free_lup;
                }
                // LUP Forward
                ok = h3_lup_forward(dit->lup, &video_latent,
                                    &dit->latent_t, &dit->latent_h, &dit->latent_w,
                                    lup_forward_report, &lup_state, error, error_size);
                if (!ok) {
                    fail(error, error_size, "latent upscaler forward failed");
                    goto free_lup;
                }
                // Retain LUP context
                h3_lup_context context_retained = *context;
            free_lup:
                // Free Latent Upscaler
                h3_lup_free(dit->lup);
                dit->lup = NULL;
                // Break if hi-res pass is disabled
                if (!ok || steps_hires <= 0) break;
                // Update DiT
                ok = lup_update_dit(dit, &context_retained, video_latent, audio_latent, progress, progress_opaque, error, error_size);
                if (!ok) {
                    fail(error, error_size, "latent upscaler update failed");
                    break;
                }
                // Reset reuse policy
                selected_count = h3_dit_reuse_schedule(
                    dit->sigmas.steps, config->reuse, selected, sizeof(selected));
                custom_count = config->reuse > 1 ?
                    parse_reuse_steps(dit->sigmas.steps, selected) : 0;
                if (selected_count < 0 || custom_count < 0) {
                    fail(error, error_size,
                         "H3_REUSE_STEPS must be increasing and include 0 and %d",
                         dit->sigmas.steps - 1);
                    return 0;
                }
                if (custom_count > 0) selected_count = custom_count;
                if (config->reuse > 1 && getenv("H3_PROFILE"))
                    fprintf(stderr, "h3: %s reuse schedule has %d evaluations\n",
                            custom_count > 0 ? "custom" : "selected", selected_count);
                // Reset local function vars
                video_count = h3_dit_video_elements(dit);
                free(video_velocity);
                free(last_video);
                free(previous_video);
                video_velocity = malloc(video_count * sizeof(*video_velocity));
                last_video = config->reuse > 1 ? malloc(video_count * sizeof(*last_video)) : NULL;
                previous_video = config->reuse > 1 ? malloc(video_count * sizeof(*previous_video)) : NULL;
                // Reset step for hi-res pass
                step = -1; // Will be 0 after this iter finishes
            }
        }
    }
    if (ok) report(progress, progress_opaque, "denoise", steps, steps);
    free(video_velocity); free(audio_velocity);
    free(last_video); free(last_audio);
    free(previous_video); free(previous_audio);
    h3_gpu_profile_mark(dit->gpu, "Euler denoise");
    return ok;
}
*/

void h3_dit_free(h3_dit *dit) {
    if (!dit) return;
    free_core(dit);
    free_rope(dit);
    free_maps(dit);
    free_projection_maps(dit);
    free_token_reduction_maps(dit);
    free_previous_velocities(dit);
    free_activations(dit);
    h3_dit_schedule_free(&dit->schedule);
    if (dit->veda && getenv("H3_PROFILE")) {
        uint32_t kept = 0;
        uint64_t possible = 0;
        if (h3_veda_gpu_pass_read_kept_slots(dit->veda, &kept, &possible) &&
            possible)
            fprintf(stderr,
                    "h3: Veda kept %llu of %llu video tile slots (%.1f%%)\n",
                    (unsigned long long)kept, (unsigned long long)possible,
                    100.0 * (double)kept / (double)possible);
    }
    h3_veda_gpu_pass_free(dit->veda);
    h3_veda_free(dit->predictor);
    if (dit->sol && getenv("H3_PROFILE")) {
        uint64_t routed = 0, slots = 0;
        if (h3_sol_gpu_pass_read_routed(dit->sol, &routed, &slots) && slots)
            fprintf(stderr,
                    "h3: Sol routed %llu of %llu (head, query block, key "
                    "block) triples (%.1f%%)\n",
                    (unsigned long long)routed, (unsigned long long)slots,
                    100.0 * (double)routed / (double)slots);
    }
    h3_sol_gpu_pass_free(dit->sol);
    /* Lup lifecycle: the upscaler borrows the owned layout/text pointers,
     * so free it before those copies. Layouts are owned: lores_layout
     * aliases layout until a lup transition swaps dit->layout to
     * lup_layout; dedup by pointer so each layout frees exactly once. */
    h3_lup_free(dit->lup);
    dit->lup = NULL;
    if (dit->lup_text) {
        h3_text_embedding_free(dit->lup_text);
        free(dit->lup_text);
        dit->lup_text = NULL;
    }
    free(dit->lup_path);
    /* The transition swap exchanges pointers between loras[] and
     * lup_loras[]; freeing both arrays releases every store once. */
    for (int index = 0; index < H3_MAX_LORAS; index++) {
        h3_weight_store_free(dit->loras[index]);
        h3_weight_store_free(dit->lup_loras[index]);
    }
    consume_layout(dit->layout);
    if (dit->lores_layout != dit->layout) consume_layout(dit->lores_layout);
    if (dit->lup_layout != dit->layout &&
        dit->lup_layout != dit->lores_layout)
        consume_layout(dit->lup_layout);
    free_tensor(&dit->refined_text);
    if (dit->ssd_streaming && getenv("H3_PROFILE")) {
        double gib = (double)dit->stream_bytes / (1024.0 * 1024.0 * 1024.0);
        fprintf(stderr,
                "h3: stream %.3f GiB read in %.3fs (%.3f GiB/s), "
                "unhidden wait %.3fs\n",
                gib, dit->stream_read_seconds,
                dit->stream_read_seconds > 0.0
                    ? gib / dit->stream_read_seconds : 0.0,
                dit->stream_wait_seconds);
    }
    h3_gpu_free(dit->gpu);
    h3_weight_store_free(dit->weights);
    free(dit);
}
