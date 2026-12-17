/* h3_dev: process-wide development flags (see h3_dev.h).
 *
 * The flag struct mirrors the config's dev_* fields one-for-one; the
 * field table below drives h3_dev_any_set and the cache segment, so a
 * future flag is added in three places (header, config, this table)
 * and never in the read sites' bookkeeping. */
#include "h3_dev.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static h3_dev_flags s_dev;

enum { DEV_BOOL, DEV_INT32, DEV_FLOAT, DEV_STRING };

typedef struct {
    const char *name;   /* cache-segment name (the dev_ field, verbatim) */
    int kind;
    size_t offset;
} dev_field;

#define DEV_FIELD(f) { #f, DEV_BOOL, offsetof(h3_dev_flags, f) }
#define DEV_FIELDI(f) { #f, DEV_INT32, offsetof(h3_dev_flags, f) }
#define DEV_FIELDF(f) { #f, DEV_FLOAT, offsetof(h3_dev_flags, f) }
#define DEV_FIELDS(f) { #f, DEV_STRING, offsetof(h3_dev_flags, f) }

static const dev_field s_fields[] = {
    DEV_FIELD(dev_disable_veda),
    DEV_FIELD(dev_disable_sol),
    DEV_FIELD(dev_dit_f32_final),
    DEV_FIELD(dev_disable_fused_mlp),
    DEV_FIELD(dev_disable_dit_activation_alias),
    DEV_FIELD(dev_disable_fused_patch_cast),
    DEV_FIELD(dev_scalar_patch),
    DEV_FIELD(dev_disable_fused_patch_pack),
    DEV_FIELD(dev_disable_fused_final_slice),
    DEV_FIELD(dev_disable_fused_final_head),
    DEV_FIELD(dev_disable_fused_gate_adaln),
    DEV_FIELD(dev_disable_nax_mlp),
    DEV_FIELD(dev_disable_fused_token_pool_adaln),
    DEV_FIELD(dev_disable_fused_token_adaln),
    DEV_FIELD(dev_disable_fused_cross_block_adaln),
    DEV_FIELD(dev_int8_keep_bf16_attention_out),
    DEV_FIELD(dev_int8_keep_bf16_qkv),
    DEV_FIELD(dev_int8_keep_bf16_mlp),
    DEV_FIELD(dev_bench_int8_attention_out_ab),
    DEV_FIELD(dev_bench_int8_qkv_ab),
    DEV_FIELD(dev_bench_int8_mlp_ab),
    DEV_FIELD(dev_flash_bf16_emulate),
    DEV_FIELD(dev_disable_graph_data_cache),
    DEV_FIELD(dev_debug_gpu_memory),
    DEV_FIELDS(dev_zero_copy_weights),
    DEV_FIELD(dev_disable_mma_linear),
    DEV_FIELD(dev_disable_nax_linear),
    DEV_FIELD(dev_disable_nax_linear_morton4),
    DEV_FIELD(dev_disable_coop_qkv),
    DEV_FIELD(dev_disable_cached_qkv),
    DEV_FIELD(dev_disable_split_nax_qkv),
    DEV_FIELD(dev_disable_head_major_sdpa),
    DEV_FIELD(dev_disable_sdpa_flash),
    DEV_FIELD(dev_disable_nax_morton),
    DEV_FIELD(dev_disable_nax_morton_fc1),
    DEV_FIELD(dev_disable_nax_morton_fc2),
    DEV_FIELD(dev_disable_nax_morton4),
    DEV_FIELD(dev_disable_nax_morton4_fc1),
    DEV_FIELD(dev_disable_nax_morton4_fc2),
    DEV_FIELD(dev_int8_vector_quant),
    DEV_FIELD(dev_disable_int8_local_scales),
    DEV_FIELD(dev_disable_int8_linear_known),
    DEV_FIELD(dev_disable_int8_group_fc2_threadgroup),
    DEV_FIELD(dev_int8_group_fc2_local128),
    DEV_FIELD(dev_int8_fc1_local),
    DEV_FIELD(dev_disable_fc1_full_k),
    DEV_FIELD(dev_disable_exact_simd_gate_adaln),
    DEV_FIELD(dev_disable_vector_gate_adaln),
    DEV_FIELD(dev_disable_qkv_local_scales),
    DEV_FIELD(dev_disable_qkv_full_k),
    DEV_FIELD(dev_disable_vector_qkv_rope),
    DEV_FIELDI(dev_nax_split_rows),
    DEV_FIELD(dev_audio_encoder_trace),
    DEV_FIELD(dev_debug_vision),
    DEV_FIELD(dev_debug_vision_steps),
    DEV_FIELDI(dev_dit_command_blocks),
    DEV_FIELDI(dev_gpu_sampler_window),
    DEV_FIELDI(dev_qwen_prefetch),
    DEV_FIELDI(dev_qwen_prefetch_depth),
    DEV_FIELDI(dev_vae_tile_pixels),
    DEV_FIELDI(dev_conv3d_mma_tile),
    DEV_FIELDF(dev_token_reduction_scale),
    DEV_FIELDF(dev_int8_activation_clip),
    DEV_FIELDS(dev_token_reduction_blocks),
    DEV_FIELDS(dev_token_reduction_early),
    DEV_FIELDS(dev_dit_layer_policy),
    DEV_FIELDS(dev_flash_bf16_mode),
    DEV_FIELDS(dev_flash_f16_mode),
    DEV_FIELDS(dev_int8_mlp_stage),
    DEV_FIELDS(dev_int8_group_quant_128_cache),
    DEV_FIELDS(dev_reuse_mps_command),
    DEV_FIELDS(dev_veda_mpp),
    DEV_FIELDS(dev_ffmpeg),
    DEV_FIELDS(dev_ffprobe),
};

#define DEV_FIELD_COUNT ((int)(sizeof(s_fields) / sizeof(s_fields[0])))

void h3_dev_apply(const h3_config *config) {
    if (!config) return;
    /* Straight struct copy: the config fields mirror the flag fields
     * one-for-one (same names, same types, same defaults). */
    s_dev.dev_disable_veda = config->dev_disable_veda;
    s_dev.dev_disable_sol = config->dev_disable_sol;
    s_dev.dev_dit_f32_final = config->dev_dit_f32_final;
    s_dev.dev_disable_fused_mlp = config->dev_disable_fused_mlp;
    s_dev.dev_disable_dit_activation_alias = config->dev_disable_dit_activation_alias;
    s_dev.dev_disable_fused_patch_cast = config->dev_disable_fused_patch_cast;
    s_dev.dev_scalar_patch = config->dev_scalar_patch;
    s_dev.dev_disable_fused_patch_pack = config->dev_disable_fused_patch_pack;
    s_dev.dev_disable_fused_final_slice = config->dev_disable_fused_final_slice;
    s_dev.dev_disable_fused_final_head = config->dev_disable_fused_final_head;
    s_dev.dev_disable_fused_gate_adaln = config->dev_disable_fused_gate_adaln;
    s_dev.dev_disable_nax_mlp = config->dev_disable_nax_mlp;
    s_dev.dev_disable_fused_token_pool_adaln = config->dev_disable_fused_token_pool_adaln;
    s_dev.dev_disable_fused_token_adaln = config->dev_disable_fused_token_adaln;
    s_dev.dev_disable_fused_cross_block_adaln = config->dev_disable_fused_cross_block_adaln;
    s_dev.dev_int8_keep_bf16_attention_out = config->dev_int8_keep_bf16_attention_out;
    s_dev.dev_int8_keep_bf16_qkv = config->dev_int8_keep_bf16_qkv;
    s_dev.dev_int8_keep_bf16_mlp = config->dev_int8_keep_bf16_mlp;
    s_dev.dev_bench_int8_attention_out_ab = config->dev_bench_int8_attention_out_ab;
    s_dev.dev_bench_int8_qkv_ab = config->dev_bench_int8_qkv_ab;
    s_dev.dev_bench_int8_mlp_ab = config->dev_bench_int8_mlp_ab;
    s_dev.dev_flash_bf16_emulate = config->dev_flash_bf16_emulate;
    s_dev.dev_disable_graph_data_cache = config->dev_disable_graph_data_cache;
    s_dev.dev_debug_gpu_memory = config->dev_debug_gpu_memory;
    s_dev.dev_zero_copy_weights = config->dev_zero_copy_weights;
    s_dev.dev_disable_mma_linear = config->dev_disable_mma_linear;
    s_dev.dev_disable_nax_linear = config->dev_disable_nax_linear;
    s_dev.dev_disable_nax_linear_morton4 = config->dev_disable_nax_linear_morton4;
    s_dev.dev_disable_coop_qkv = config->dev_disable_coop_qkv;
    s_dev.dev_disable_cached_qkv = config->dev_disable_cached_qkv;
    s_dev.dev_disable_split_nax_qkv = config->dev_disable_split_nax_qkv;
    s_dev.dev_disable_head_major_sdpa = config->dev_disable_head_major_sdpa;
    s_dev.dev_disable_sdpa_flash = config->dev_disable_sdpa_flash;
    s_dev.dev_disable_nax_morton = config->dev_disable_nax_morton;
    s_dev.dev_disable_nax_morton_fc1 = config->dev_disable_nax_morton_fc1;
    s_dev.dev_disable_nax_morton_fc2 = config->dev_disable_nax_morton_fc2;
    s_dev.dev_disable_nax_morton4 = config->dev_disable_nax_morton4;
    s_dev.dev_disable_nax_morton4_fc1 = config->dev_disable_nax_morton4_fc1;
    s_dev.dev_disable_nax_morton4_fc2 = config->dev_disable_nax_morton4_fc2;
    s_dev.dev_int8_vector_quant = config->dev_int8_vector_quant;
    s_dev.dev_disable_int8_local_scales = config->dev_disable_int8_local_scales;
    s_dev.dev_disable_int8_linear_known = config->dev_disable_int8_linear_known;
    s_dev.dev_disable_int8_group_fc2_threadgroup = config->dev_disable_int8_group_fc2_threadgroup;
    s_dev.dev_int8_group_fc2_local128 = config->dev_int8_group_fc2_local128;
    s_dev.dev_int8_fc1_local = config->dev_int8_fc1_local;
    s_dev.dev_disable_fc1_full_k = config->dev_disable_fc1_full_k;
    s_dev.dev_disable_exact_simd_gate_adaln = config->dev_disable_exact_simd_gate_adaln;
    s_dev.dev_disable_vector_gate_adaln = config->dev_disable_vector_gate_adaln;
    s_dev.dev_disable_qkv_local_scales = config->dev_disable_qkv_local_scales;
    s_dev.dev_disable_qkv_full_k = config->dev_disable_qkv_full_k;
    s_dev.dev_disable_vector_qkv_rope = config->dev_disable_vector_qkv_rope;
    s_dev.dev_nax_split_rows = config->dev_nax_split_rows;
    s_dev.dev_audio_encoder_trace = config->dev_audio_encoder_trace;
    s_dev.dev_debug_vision = config->dev_debug_vision;
    s_dev.dev_debug_vision_steps = config->dev_debug_vision_steps;
    s_dev.dev_dit_command_blocks = config->dev_dit_command_blocks;
    s_dev.dev_gpu_sampler_window = config->dev_gpu_sampler_window;
    s_dev.dev_qwen_prefetch = config->dev_qwen_prefetch;
    s_dev.dev_qwen_prefetch_depth = config->dev_qwen_prefetch_depth;
    s_dev.dev_vae_tile_pixels = config->dev_vae_tile_pixels;
    s_dev.dev_conv3d_mma_tile = config->dev_conv3d_mma_tile;
    s_dev.dev_token_reduction_scale = config->dev_token_reduction_scale;
    s_dev.dev_int8_activation_clip = config->dev_int8_activation_clip;
    s_dev.dev_token_reduction_blocks = config->dev_token_reduction_blocks;
    s_dev.dev_token_reduction_early = config->dev_token_reduction_early;
    s_dev.dev_dit_layer_policy = config->dev_dit_layer_policy;
    s_dev.dev_flash_bf16_mode = config->dev_flash_bf16_mode;
    s_dev.dev_flash_f16_mode = config->dev_flash_f16_mode;
    s_dev.dev_int8_mlp_stage = config->dev_int8_mlp_stage;
    s_dev.dev_int8_group_quant_128_cache = config->dev_int8_group_quant_128_cache;
    s_dev.dev_reuse_mps_command = config->dev_reuse_mps_command;
    s_dev.dev_veda_mpp = config->dev_veda_mpp;
    s_dev.dev_ffmpeg = config->dev_ffmpeg;
    s_dev.dev_ffprobe = config->dev_ffprobe;
}

const h3_dev_flags *h3_dev_get(void) {
    return &s_dev;
}

static int dev_field_is_set(const dev_field *field) {
    const char *base = (const char *)&s_dev;
    switch (field->kind) {
    case DEV_BOOL:
        return *(const bool *)(base + field->offset) != false;
    case DEV_INT32:
        return *(const int32_t *)(base + field->offset) != -1;
    case DEV_FLOAT:
        return *(const float *)(base + field->offset) != -1.0f;
    case DEV_STRING:
        return *(const char *const *)(base + field->offset) != NULL;
    }
    return 0;
}

int h3_dev_any_set(void) {
    for (int i = 0; i < DEV_FIELD_COUNT; i++)
        if (dev_field_is_set(&s_fields[i])) return 1;
    return 0;
}

char *h3_dev_cache_segment(void) {
    if (!h3_dev_any_set()) return NULL;
    /* Two passes: size the buffer, then fill. The bound is generous -
     * every field's name plus a worst-case value. */
    size_t capacity = 8;
    for (int i = 0; i < DEV_FIELD_COUNT; i++)
        capacity += strlen(s_fields[i].name) + 32;
    char *text = (char *)malloc(capacity);
    if (!text) return NULL;
    size_t length = 0;
    int first = 1;
    const char *base = (const char *)&s_dev;
    for (int i = 0; i < DEV_FIELD_COUNT; i++) {
        const dev_field *field = &s_fields[i];
        if (!dev_field_is_set(field)) continue;
        char value[64];
        switch (field->kind) {
        case DEV_BOOL:
            snprintf(value, sizeof(value), "%d",
                     *(const bool *)(base + field->offset) ? 1 : 0);
            break;
        case DEV_INT32:
            snprintf(value, sizeof(value), "%d",
                     *(const int32_t *)(base + field->offset));
            break;
        case DEV_FLOAT:
            snprintf(value, sizeof(value), "%g",
                     (double)*(const float *)(base + field->offset));
            break;
        case DEV_STRING: {
            const char *string = *(const char *const *)(base + field->offset);
            snprintf(value, sizeof(value), "%s", string ? string : "");
            break;
        }
        }
        length += (size_t)snprintf(text + length, capacity - length,
                                   "%s%s=%s", first ? "|dev=" : ",",
                                   field->name, value);
        first = 0;
    }
    return text;
}