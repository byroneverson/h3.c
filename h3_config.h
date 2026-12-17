#ifndef H3_CONFIG_H
#define H3_CONFIG_H

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#include "h3_host.h"

#ifdef __cplusplus
extern "C" {
#endif

#define H3_VERSION "0.1.0-dev"
#define H3_DEFAULT_WIDTH 864
#define H3_DEFAULT_HEIGHT 480
#define H3_DEFAULT_FRAMES 56
#define H3_DEFAULT_STEPS 20
#define H3_DEFAULT_DIT_LAYERS 50
#define H3_MIN_DIT_LAYERS 35
#define H3_DEFAULT_SEED 42
#define H3_MAX_REFERENCES 12
#define H3_MAX_IMAGE_REFERENCES 9
#define H3_MAX_VIDEO_REFERENCES 3
#define H3_MAX_AUDIO_REFERENCES 3
#define H3_MAX_LORAS 8

// Original Reference Type & Enums
typedef enum {
    H3_REFERENCE_IMAGE = 0,
    H3_REFERENCE_VIDEO,
    H3_REFERENCE_AUDIO,
    H3_REFERENCE_VIDEO_AUDIO
} h3_reference_kind;

typedef enum {
    H3_REFERENCE_IMAGE_MATCH = 0,
    H3_REFERENCE_IMAGE_MAX = 1
} h3_reference_image_size;

typedef struct {
    int kind;                   // H3_REFERENCE_IMAGE, H3_REFERENCE_VIDEO, etc.
    char *path;                 // Primary file path
    char *audio_path;           // Secondary audio path (for video-audio combos)
    int include_embedded_audio; // For video: 1 to include audio, 0 for silent
} h3_reference;

typedef struct {
    char *path;                 // Directory path
    float strength;             // Strength
} h3_lora;

typedef struct {
    bool enabled;
    float scale;
    float denoise;
    float start_offset;
    uint32_t steps;
    uint32_t shift;
} h3_lup_config;

// Preview Modes
enum {
    H3_PREVIEW_RAW = 0,
    H3_PREVIEW_ESTIMATE = 1,
};

// Text Encoder Sizes
enum {
    H3_TEXT_ENC_32B = 0,
    H3_TEXT_ENC_8B,
    H3_TEXT_ENC_4B
};

// Sparse Attention Methods
enum {
    H3_SPARSE_OFF = 0,
    H3_SPARSE_SOL,  // Sol-Attn: training-free, threshold-routed blocks of 64
    H3_SPARSE_VEDA  // Veda: learned predictor over 128-token video tiles
};

// Tensor-ops route selection (the Metal 4 / neural-accelerator
// surface). The mode key selects which tensor-op routes are active;
// the hardware gate is the apple10 capability, so neither key can
// enable tensor ops on their own.
enum {
    H3_TENSOR_OPS_ATTN = 0,      // attention-output tensor ops only
    H3_TENSOR_OPS_QKV_ATTN = 1,  // default: QKV + attention output
    H3_TENSOR_OPS_QKV = 2,       // QKV linear only
    H3_TENSOR_OPS_MLP = 3        // QKV + attention output + fused NAX MLP
};

// Main configuration structure containing all scheduler and runtime parameters
typedef struct {
    // Core Paths & Prompt
    char *model_dir;
    char *output;

    char *prompt;

    // Resolution & Timing
    uint32_t width;
    uint32_t height;
    uint32_t render_width;
    uint32_t render_height;

    uint32_t frames;
    float seconds;

    // Execution & Iteration
    uint32_t steps;
    uint32_t reuse;
    // Optional custom reuse schedule: step indices that must be
    // increasing and include 0 and steps-1 (NULL: the default
    // schedule for "reuse").
    int32_t *reuse_steps;
    size_t reuse_steps_count;
    uint32_t layers;
    uint32_t core_reuse;

    int64_t seed;

    // Reference Media & Directories
    char *first_frame;
    char *last_frame;
    uint32_t reference_image_size;
    h3_reference *references;   // Dynamically allocated array (up to H3_MAX_REFERENCES)
    size_t reference_count;
    char *frames_dir;

    // Preview & Display
    bool show;
    float zoom;
    uint32_t preview_denoise;
    uint32_t preview_frames;
    uint32_t preview_mode;

    // Architecture & Encoders
    uint32_t text_enc_size;
    bool use_f16_dit;

    h3_lora *loras;   // Dynamically allocated array (up to H3_MAX_LORAS)
    size_t lora_count;

    // Latent Upscaler Parameters
    h3_lup_config lup_config;

    // Optional LoRA set applied only to the hi-res (post-upscale) DiT pass.
    // When empty, the hi-res pass reuses the lo-res set above.
    h3_lora *lup_loras;
    size_t lup_lora_count;

    // Optimization & Hardware Flags
    bool token_reduction;
    bool ssd_streaming;
    bool use_int8_row_fc2;
    bool use_reference_rope;

    // Sparse attention: one method at a time, "off", "sol" or "veda"
    uint32_t sparse;
    float sol_tau;                  // Sol: routing threshold in std deviations
    uint32_t sol_min_tokens;        // Sol: shorter sequences stay dense
    float sol_start_fraction;       // Sol: fraction of steps dense before sparse
    char *veda_predictor;          // NULL: <model-dir>/veda/<released bundle>
    float veda_sparsity;           // fraction of video tiles dropped
    float veda_reference_sparsity; // 0: references stay dense-global
    // Tensor ops (Metal 4 / neural accelerators) master switch. True
    // (default) uses the tensor-op routes wherever the hardware allows
    // it (apple10); false opts the whole surface back to the non-
    // tensor-op routes. tensor_ops_mode (H3_TENSOR_OPS_*) selects
    // which routes are active and only acts when use_tensor_ops is
    // true. The int8 use_int8_* keys tune variants inside this
    // surface and stay dark when it is off.
    bool use_tensor_ops;
    uint32_t tensor_ops_mode;
    // int8 (NAX) route tuning. All default true: use the int8 path
    // wherever the hardware allows it (apple10 / tensor ops). None of
    // these can enable int8 on their own — the hardware gate is the
    // tensor-ops capability; a false value opts a route back to bf16
    // or to the slower variant.
    bool use_int8_mlp;
    bool use_int8_qkv;
    bool use_int8_attention_out;
    bool use_int8_fused_inputs;
    bool use_int8_cached_scales;
    bool use_int8_fc1_known_k;
    bool use_int8_128t_quantizer;
    bool use_int8_fused_qkv_rope;
    bool use_int8_vector_qkv_rms;
    bool use_int8_head_major_attention_out;

    // Development flags (the dev-* JSON keys): replacements for the
    // H3_* env-var instruments, all defaulting to the old env-unset
    // behavior. See h3_dev.h — the prefix marks the whole set as
    // non-production.
    bool dev_disable_veda;
    bool dev_disable_sol;
    bool dev_dit_f32_final;
    bool dev_disable_fused_mlp;
    bool dev_disable_dit_activation_alias;
    bool dev_disable_fused_patch_cast;
    bool dev_scalar_patch;
    bool dev_disable_fused_patch_pack;
    bool dev_disable_fused_final_slice;
    bool dev_disable_fused_final_head;
    bool dev_disable_fused_gate_adaln;
    bool dev_disable_nax_mlp;
    bool dev_disable_fused_token_pool_adaln;
    bool dev_disable_fused_token_adaln;
    bool dev_disable_fused_cross_block_adaln;
    bool dev_int8_keep_bf16_attention_out;
    bool dev_int8_keep_bf16_qkv;
    bool dev_int8_keep_bf16_mlp;
    bool dev_bench_int8_attention_out_ab;
    bool dev_bench_int8_qkv_ab;
    bool dev_bench_int8_mlp_ab;
    bool dev_flash_bf16_emulate;
    bool dev_disable_graph_data_cache;
    bool dev_debug_gpu_memory;
    bool dev_disable_mma_linear;
    bool dev_disable_nax_linear;
    bool dev_disable_nax_linear_morton4;
    bool dev_disable_coop_qkv;
    bool dev_disable_cached_qkv;
    bool dev_disable_split_nax_qkv;
    bool dev_disable_head_major_sdpa;
    bool dev_disable_sdpa_flash;
    bool dev_disable_nax_morton;
    bool dev_disable_nax_morton_fc1;
    bool dev_disable_nax_morton_fc2;
    bool dev_disable_nax_morton4;
    bool dev_disable_nax_morton4_fc1;
    bool dev_disable_nax_morton4_fc2;
    bool dev_int8_vector_quant;
    bool dev_disable_int8_local_scales;
    bool dev_disable_int8_linear_known;
    bool dev_disable_int8_group_fc2_threadgroup;
    bool dev_int8_group_fc2_local128;
    bool dev_int8_fc1_local;
    bool dev_disable_fc1_full_k;
    bool dev_disable_exact_simd_gate_adaln;
    bool dev_disable_vector_gate_adaln;
    bool dev_disable_qkv_local_scales;
    bool dev_disable_qkv_full_k;
    bool dev_disable_vector_qkv_rope;
    bool dev_audio_encoder_trace;
    bool dev_debug_vision;
    bool dev_debug_vision_steps;
    int32_t dev_dit_command_blocks;      // -1: unset
    int32_t dev_gpu_sampler_window;      // -1: unset
    int32_t dev_qwen_prefetch;           // -1: unset
    int32_t dev_qwen_prefetch_depth;     // -1: unset
    int32_t dev_vae_tile_pixels;         // -1: unset
    int32_t dev_conv3d_mma_tile;         // -1: unset (read site maps to 0)
    int32_t dev_nax_split_rows;          // -1: unset (>=0 forces the split)
    float dev_token_reduction_scale;     // -1: unset
    float dev_int8_activation_clip;      // -1: unset
    const char *dev_token_reduction_blocks;      // NULL: unset
    const char *dev_token_reduction_early;       // NULL: unset
    const char *dev_dit_layer_policy;            // NULL: unset
    const char *dev_flash_bf16_mode;             // NULL: unset
    const char *dev_flash_f16_mode;              // NULL: unset
    const char *dev_int8_mlp_stage;              // NULL: unset
    const char *dev_int8_group_quant_128_cache;  // NULL: unset
    const char *dev_reuse_mps_command;           // NULL: unset
    const char *dev_veda_mpp;                    // NULL: unset
    const char *dev_zero_copy_weights;           // NULL: unset ("1"/"transformer"/"0")
    const char *dev_ffmpeg;                      // NULL: unset
    const char *dev_ffprobe;                     // NULL: unset

    // Utility
    bool profile;
    bool info;
} h3_config;

// Default configuration macro
#define H3_CONFIG_DEFAULT { \
    .model_dir = NULL, \
    .output = NULL, \
    .prompt = NULL, \
    .width = H3_DEFAULT_WIDTH, \
    .height = H3_DEFAULT_HEIGHT, \
    .render_width = 0, \
    .render_height = 0, \
    .frames = H3_DEFAULT_FRAMES, \
    .seconds = 1.0f, \
    .steps = H3_DEFAULT_STEPS, \
    .reuse = 1, \
    .reuse_steps = NULL, \
    .reuse_steps_count = 0, \
    .layers = H3_DEFAULT_DIT_LAYERS, \
    .core_reuse = 1, \
    .seed = H3_DEFAULT_SEED, \
    .first_frame = NULL, \
    .last_frame = NULL, \
    .reference_image_size = 0, \
    .references = NULL, \
    .reference_count = 0, \
    .frames_dir = NULL, \
    .show = false, \
    .zoom = 1.0f, \
    .preview_denoise = 0, \
    .preview_frames = 0, \
    .preview_mode = H3_PREVIEW_RAW, \
    .text_enc_size = H3_TEXT_ENC_32B, \
    .use_f16_dit = false, \
    .loras = NULL, \
    .lora_count = 0, \
    .lup_config = { false, 1.0f, 0.75f, 0.5f, 3, 6 }, \
    .lup_loras = NULL, \
    .lup_lora_count = 0, \
    .token_reduction = false, \
    .ssd_streaming = false, \
    .use_int8_row_fc2 = false, \
    .use_reference_rope = false, \
    .sparse = H3_SPARSE_OFF, \
    .sol_tau = 1.3f, \
    .sol_min_tokens = 12288, \
    .sol_start_fraction = 0.2f, \
    .veda_predictor = NULL, \
    .veda_sparsity = 0.9f, \
    .veda_reference_sparsity = 0.0f, \
    .use_tensor_ops = true, \
    .tensor_ops_mode = H3_TENSOR_OPS_QKV_ATTN, \
    .use_int8_mlp = true, \
    .use_int8_qkv = true, \
    .use_int8_attention_out = true, \
    .use_int8_fused_inputs = true, \
    .use_int8_cached_scales = true, \
    .use_int8_fc1_known_k = true, \
    .use_int8_128t_quantizer = true, \
    .use_int8_fused_qkv_rope = true, \
    .use_int8_vector_qkv_rms = true, \
    .use_int8_head_major_attention_out = true, \
    .dev_disable_veda = false, \
    .dev_disable_sol = false, \
    .dev_dit_f32_final = false, \
    .dev_disable_fused_mlp = false, \
    .dev_disable_dit_activation_alias = false, \
    .dev_disable_fused_patch_cast = false, \
    .dev_scalar_patch = false, \
    .dev_disable_fused_patch_pack = false, \
    .dev_disable_fused_final_slice = false, \
    .dev_disable_fused_final_head = false, \
    .dev_disable_fused_gate_adaln = false, \
    .dev_disable_nax_mlp = false, \
    .dev_disable_fused_token_pool_adaln = false, \
    .dev_disable_fused_token_adaln = false, \
    .dev_disable_fused_cross_block_adaln = false, \
    .dev_int8_keep_bf16_attention_out = false, \
    .dev_int8_keep_bf16_qkv = false, \
    .dev_int8_keep_bf16_mlp = false, \
    .dev_bench_int8_attention_out_ab = false, \
    .dev_bench_int8_qkv_ab = false, \
    .dev_bench_int8_mlp_ab = false, \
    .dev_flash_bf16_emulate = false, \
    .dev_disable_graph_data_cache = false, \
    .dev_debug_gpu_memory = false, \
    .dev_disable_mma_linear = false, \
    .dev_disable_nax_linear = false, \
    .dev_disable_nax_linear_morton4 = false, \
    .dev_disable_coop_qkv = false, \
    .dev_disable_cached_qkv = false, \
    .dev_disable_split_nax_qkv = false, \
    .dev_disable_head_major_sdpa = false, \
    .dev_disable_sdpa_flash = false, \
    .dev_disable_nax_morton = false, \
    .dev_disable_nax_morton_fc1 = false, \
    .dev_disable_nax_morton_fc2 = false, \
    .dev_disable_nax_morton4 = false, \
    .dev_disable_nax_morton4_fc1 = false, \
    .dev_disable_nax_morton4_fc2 = false, \
    .dev_int8_vector_quant = false, \
    .dev_disable_int8_local_scales = false, \
    .dev_disable_int8_linear_known = false, \
    .dev_disable_int8_group_fc2_threadgroup = false, \
    .dev_int8_group_fc2_local128 = false, \
    .dev_int8_fc1_local = false, \
    .dev_disable_fc1_full_k = false, \
    .dev_disable_exact_simd_gate_adaln = false, \
    .dev_disable_vector_gate_adaln = false, \
    .dev_disable_qkv_local_scales = false, \
    .dev_disable_qkv_full_k = false, \
    .dev_disable_vector_qkv_rope = false, \
    .dev_audio_encoder_trace = false, \
    .dev_debug_vision = false, \
    .dev_debug_vision_steps = false, \
    .dev_dit_command_blocks = -1, \
    .dev_gpu_sampler_window = -1, \
    .dev_qwen_prefetch = -1, \
    .dev_qwen_prefetch_depth = -1, \
    .dev_vae_tile_pixels = -1, \
    .dev_conv3d_mma_tile = -1, \
    .dev_nax_split_rows = -1, \
    .dev_token_reduction_scale = -1.0f, \
    .dev_int8_activation_clip = -1.0f, \
    .dev_token_reduction_blocks = NULL, \
    .dev_token_reduction_early = NULL, \
    .dev_dit_layer_policy = NULL, \
    .dev_flash_bf16_mode = NULL, \
    .dev_flash_f16_mode = NULL, \
    .dev_int8_mlp_stage = NULL, \
    .dev_int8_group_quant_128_cache = NULL, \
    .dev_reuse_mps_command = NULL, \
    .dev_veda_mpp = NULL, \
    .dev_zero_copy_weights = NULL, \
    .dev_ffmpeg = NULL, \
    .dev_ffprobe = NULL, \
    .profile = false, \
    .info = false \
}

h3_config *h3_config_load(const char *filepath);
void h3_config_free(h3_config *config);

#ifdef __cplusplus
}
#endif

#endif /* H3_CONFIG_H */
