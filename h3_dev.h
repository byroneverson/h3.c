/* Development flags: the config-expressible replacement for the H3_*
 * env-var instruments (the env-to-config phase 3 conversion).
 *
 * Every field here mirrors one former H3_* env var, renamed with a
 * dev_ prefix (config JSON keys: dev-*). They are development and A/B
 * measurement instruments, not production controls: all default to the
 * old env-unset behavior, and none is needed to describe an ordinary
 * run. The prefix is deliberate - it marks the whole set as removable
 * once the instruments are no longer used.
 *
 * Mechanism (mirrors the profile and tensor-ops policy flags):
 * h3_dev_apply() copies the config's dev_* fields into a process-wide
 * struct at the start of every render (h3_generate, h3_dit_load,
 * h3_dit_denoise); call sites read h3_dev_get(). String fields are
 * non-owning pointers into the applied config - the config must outlive
 * the render, and every entry point re-applies, so no stale pointer is
 * ever read across renders.
 *
 * Internal constants (H3_DEFAULT_*, H3_DIT_BLOCKS, enums, ...) are not
 * flags and are deliberately not here. */
#ifndef H3_DEV_H
#define H3_DEV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "h3_config.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    /* --- DiT route + kernel-selection gates (bool; false = env unset) --- */
    bool dev_disable_veda;                  /* was H3_DISABLE_VEDA */
    bool dev_disable_sol;                   /* was H3_DISABLE_SOL */
    bool dev_dit_f32_final;                 /* was H3_DIT_F32_FINAL */
    bool dev_disable_fused_mlp;             /* was H3_DISABLE_FUSED_MLP */
    bool dev_disable_dit_activation_alias;  /* was H3_DISABLE_DIT_ACTIVATION_ALIAS */
    bool dev_disable_fused_patch_cast;      /* was H3_DISABLE_FUSED_PATCH_CAST */
    bool dev_scalar_patch;                  /* was H3_SCALAR_PATCH */
    bool dev_disable_fused_patch_pack;      /* was H3_DISABLE_FUSED_PATCH_PACK */
    bool dev_disable_fused_final_slice;     /* was H3_DISABLE_FUSED_FINAL_SLICE */
    bool dev_disable_fused_final_head;      /* was H3_DISABLE_FUSED_FINAL_HEAD */
    bool dev_disable_fused_gate_adaln;      /* was H3_DISABLE_FUSED_GATE_ADALN */
    bool dev_disable_nax_mlp;               /* was H3_DISABLE_NAX_MLP */
    bool dev_disable_fused_token_pool_adaln; /* was H3_DISABLE_FUSED_TOKEN_POOL_ADALN */
    bool dev_disable_fused_token_adaln;     /* was H3_DISABLE_FUSED_TOKEN_ADALN */
    bool dev_disable_fused_cross_block_adaln; /* was H3_DISABLE_FUSED_CROSS_BLOCK_ADALN */
    bool dev_int8_keep_bf16_attention_out;  /* was H3_INT8_KEEP_BF16_ATTENTION_OUT */
    bool dev_int8_keep_bf16_qkv;            /* was H3_INT8_KEEP_BF16_QKV */
    bool dev_int8_keep_bf16_mlp;            /* was H3_INT8_KEEP_BF16_MLP */
    bool dev_bench_int8_attention_out_ab;   /* was H3_BENCH_INT8_ATTENTION_OUT_AB */
    bool dev_bench_int8_qkv_ab;             /* was H3_BENCH_INT8_QKV_AB */
    bool dev_bench_int8_mlp_ab;             /* was H3_BENCH_INT8_MLP_AB */
    bool dev_flash_bf16_emulate;            /* was H3_FLASH_BF16_EMULATE */
    bool dev_encoder_bf16;                  /* Package B1/B3/B4: bf16
                                             * reference-VAE encoder
                                             * route (uniform bf16;
                                             * gate-verified; default on
                                             * every family with the bf16
                                             * route — emu kernels on
                                             * family 7-8, native _bf16
                                             * twins on family 9+; the
                                             * flag is the f32 escape
                                             * hatch) */
    bool dev_decoder_bf16;                  /* Package 4: bf16
                                             * resident video-VAE
                                             * decoder route (uniform
                                             * bf16; gate-verified —
                                             * T=1 gate + the real-
                                             * latent production-
                                             * geometry spot checks;
                                             * default on every family
                                             * with the bf16 route —
                                             * emu kernels on family
                                             * 7-8, native _bf16 twins
                                             * on family 9+; the flag
                                             * is the f32 escape hatch) */

    /* --- GPU-layer gates (bool) --- */
    bool dev_debug_gpu_memory;              /* was H3_DEBUG_GPU_MEMORY */
    bool dev_disable_mma_linear;            /* was H3_DISABLE_MMA_LINEAR */
    bool dev_disable_nax_linear;            /* was H3_DISABLE_NAX_LINEAR */
    bool dev_disable_nax_linear_morton4;    /* was H3_DISABLE_NAX_LINEAR_MORTON4 */
    bool dev_disable_coop_qkv;              /* was H3_DISABLE_COOP_QKV */
    bool dev_disable_cached_qkv;            /* was H3_DISABLE_CACHED_QKV */
    bool dev_disable_fused_qkv_rope;        /* K4b: fused QKV+norm+RoPE tile A/B */
    bool dev_disable_split_nax_qkv;         /* was H3_DISABLE_SPLIT_NAX_QKV */
    bool dev_disable_head_major_sdpa;       /* was H3_DISABLE_HEAD_MAJOR_SDPA */
    bool dev_disable_sdpa_flash;            /* was H3_DISABLE_SDPA_FLASH */
    bool dev_disable_nax_morton;            /* was H3_DISABLE_NAX_MORTON */
    bool dev_disable_nax_morton_fc1;        /* was H3_DISABLE_NAX_MORTON_FC1 */
    bool dev_disable_nax_morton_fc2;        /* was H3_DISABLE_NAX_MORTON_FC2 */
    bool dev_disable_nax_morton4;           /* was H3_DISABLE_NAX_MORTON4 */
    bool dev_disable_nax_morton4_fc1;       /* was H3_DISABLE_NAX_MORTON4_FC1 */
    bool dev_disable_nax_morton4_fc2;       /* was H3_DISABLE_NAX_MORTON4_FC2 */
    bool dev_int8_vector_quant;             /* was H3_INT8_VECTOR_QUANT */
    bool dev_disable_int8_local_scales;     /* was H3_DISABLE_INT8_LOCAL_SCALES */
    bool dev_disable_int8_linear_known;     /* was H3_DISABLE_INT8_LINEAR_KNOWN */
    /* Env H3_INT8_GROUP_FC2_THREADGROUP's presence DISABLED the
     * local-threadgroup path, so the dev flag keeps the truthful
     * "disable" polarity. */
    bool dev_disable_int8_group_fc2_threadgroup; /* was H3_INT8_GROUP_FC2_THREADGROUP */
    bool dev_int8_group_fc2_local128;       /* was H3_INT8_GROUP_FC2_LOCAL128 */
    bool dev_int8_fc1_local;                /* was H3_INT8_FC1_LOCAL */
    bool dev_disable_fc1_full_k;            /* was H3_DISABLE_FC1_FULL_K */
    bool dev_disable_exact_simd_gate_adaln; /* was H3_DISABLE_EXACT_SIMD_GATE_ADALN */
    bool dev_disable_vector_gate_adaln;     /* was H3_DISABLE_VECTOR_GATE_ADALN */
    bool dev_disable_qkv_local_scales;      /* was H3_DISABLE_QKV_LOCAL_SCALES */
    bool dev_disable_qkv_full_k;            /* was H3_DISABLE_QKV_FULL_K */
    bool dev_disable_vector_qkv_rope;       /* was H3_DISABLE_VECTOR_QKV_ROPE */

    /* --- Component gates (bool) --- */
    bool dev_audio_encoder_trace;           /* was H3_AUDIO_ENCODER_TRACE */
    bool dev_debug_vision;                  /* was H3_DEBUG_VISION */
    bool dev_debug_vision_steps;            /* was H3_DEBUG_VISION_STEPS */

    /* --- Numeric tuners (int32_t; -1 = unset = env-unset behavior) --- */
    int32_t dev_gpu_sampler_window;         /* was H3_GPU_SAMPLER_WINDOW (0..1000) */
    int32_t dev_qwen_prefetch;              /* was H3_QWEN_PREFETCH (threads; 0 disables) */
    int32_t dev_qwen_prefetch_depth;        /* was H3_QWEN_PREFETCH_DEPTH (1..6) */
    int32_t dev_vae_tile_pixels;            /* was H3_VAE_TILE_PIXELS */
    int32_t dev_conv3d_mma_tile;         /* was H3_CONV3D_MMA_TILE (-1 unset; read site maps to the old 0 default) */
    /* Any value >= 0 forces the NAX row split (as any H3_NAX_SPLIT_ROWS
     * value did); 128..2048 also pins the split point. */
    int32_t dev_nax_split_rows;          /* was H3_NAX_SPLIT_ROWS (-1 unset) */

    /* --- Float tuners (-1.0 = unset; valid ranges exclude -1) --- */
    float dev_token_reduction_scale;        /* was H3_TOKEN_REDUCTION_SCALE ([0, 2]) */
    float dev_int8_activation_clip;         /* was H3_INT8_ACTIVATION_CLIP ([0.1, 1.0]) */

    /* --- String tuners (NULL = unset; non-owning, owned by the config) --- */
    const char *dev_token_reduction_blocks; /* was H3_TOKEN_REDUCTION_BLOCKS ("BEGIN:END") */
    const char *dev_token_reduction_early;  /* was H3_TOKEN_REDUCTION_EARLY ("0" or "STEPS:END") */
    const char *dev_dit_layer_policy;        /* was H3_DIT_LAYER_POLICY ("uniform") */
    const char *dev_flash_bf16_mode;         /* was H3_FLASH_BF16_MODE */
    const char *dev_flash_f16_mode;          /* was H3_FLASH_F16_MODE */
    const char *dev_int8_mlp_stage;          /* was H3_INT8_MLP_STAGE ("fc1", "fc2", or "bf16") */
    const char *dev_int8_group_quant_128_cache; /* was H3_INT8_GROUP_QUANT_128_CACHE ("0" off, else on) */
    const char *dev_veda_mpp;                /* was H3_VEDA_MPP ("0" off, "1" on) */
    /* Tri-state, as the env was: "1" maps every weight, "transformer"
     * maps transformer weights only, "0" or unset is the default
     * (tensor-ops-class hardware maps transformer weights). */
    const char *dev_zero_copy_weights;       /* was H3_ZERO_COPY_WEIGHTS */
    const char *dev_ffmpeg;                  /* was H3_FFMPEG (binary path) */
    const char *dev_ffprobe;                 /* was H3_FFPROBE (binary path) */
} h3_dev_flags;

/* Copy the config's dev_* fields into the process-wide flag struct.
 * Idempotent; called by every render entry point (h3_generate,
 * h3_dit_load, h3_dit_denoise) so tests and the REPL get the same
 * per-render semantics as the library path. */
void h3_dev_apply(const h3_config *config);

/* The process-wide dev flags. Valid after the first h3_dev_apply;
 * before any apply the struct is all-defaults (env-unset behavior). */
const h3_dev_flags *h3_dev_get(void);

/* Whether any dev flag differs from its default. */
int h3_dev_any_set(void);

/*Malloc'd "|dev=name=value,..." segment listing every non-default
 * flag, or NULL when none is set (the common case: ordinary renders
 * keep their cache keys stable). The prepared-cache key appends it so
 * a dev-flag change cannot collide with a cached prepared output. */
char *h3_dev_cache_segment(void);

#ifdef __cplusplus
}
#endif

#endif /* H3_DEV_H */