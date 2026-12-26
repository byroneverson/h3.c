#include "h3_config.h"
#include "h3_dev.h"
#include "h3_gpu.h"
#include "h3_internal.h"
#include "h3_audio_vae.h"
#include "h3_cache.h"
#include "h3_host.h"
#include "h3_dit.h"
#include "h3_ffmpeg.h"
#include "h3_metal.h"
#include "h3_multimodal.h"
#include "h3_references.h"
#include "h3_safetensors.h"
#include "h3_text_encoder.h"
#include "h3_tokenizer.h"
#include "h3_video_encoder.h"
#include "h3_video_decoder.h"
#include "h3_vision_encoder.h"
#include "h3_lup.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

static char h3_global_error[512];

// TODO: Find if this in the official repo, if not, remove to create random interchangeability
/*
static void h3_augment_span(float *values, size_t count, uint64_t seed) {
    h3_rng rng;
    h3_rng_seed(&rng, seed);
    for (size_t index = 0; index < count; index++)
        values[index] = 0.999f * values[index] +
                        0.001f * h3_rng_normal(&rng);
}

static int h3_augment_conditions(h3_config *config, int ref2va,
                                 int render_width, int render_height,
                                 const h3_layout_ref *references,
                                 float *video, size_t video_elements,
                                 float *audio, size_t audio_elements) {
    size_t video_offset = 0;
    size_t audio_offset = 0;
    if (!ref2va) {
        int latent_w, latent_h;
        h3_latent_canvas(render_width, render_height, &latent_w, &latent_h);
        size_t span = (size_t)h3_video_encoder_latent_t(1) *
                      (size_t)latent_h * (size_t)latent_w / 4 * 96;
        size_t count = (size_t)(config->first_frame != NULL) +
                       (size_t)(config->last_frame != NULL);
        if (count && (span > SIZE_MAX / count || span * count != video_elements))
            return 0;
        for (size_t index = 0; index < count; index++) {
            h3_augment_span(video + video_offset, span, config->seed);
            video_offset += span;
        }
        return video_offset == video_elements && audio_elements == 0;
    }
    for (size_t index = 0; index < config->reference_count; index++) {
        const h3_layout_ref *reference = &references[index];
        if (reference->kind != H3_LAYOUT_REF_AUDIO) {
            size_t span = (size_t)reference->latent_t *
                (size_t)reference->latent_h * (size_t)reference->latent_w /
                4 * 96;
            if (span > video_elements - video_offset) return 0;
            h3_augment_span(video + video_offset, span, config->seed);
            video_offset += span;
        }
        if (reference->audio_t) {
            size_t span = (size_t)reference->audio_t * 2 * 32;
            if (span > audio_elements - audio_offset) return 0;
            h3_augment_span(audio + audio_offset, span, config->seed + 1);
            audio_offset += span;
        }
    }
    return video_offset == video_elements && audio_offset == audio_elements;
}
*/

void h3_set_error(h3_ctx *ctx, const char *format, ...) {
    char *destination = ctx ? ctx->error : h3_global_error;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(destination, 512, format, arguments);
    va_end(arguments);
}

static int h3_is_file(const char *path) {
    struct stat status;
    return stat(path, &status) == 0 && S_ISREG(status.st_mode);
}

static char *h3_path(const char *root, const char *relative) {
    size_t size = strlen(root) + strlen(relative) + 2;
    char *result = malloc(size);
    if (result) snprintf(result, size, "%s/%s", root, relative);
    return result;
}

static int h3_require_file(h3_ctx *ctx, const char *relative) {
    char *path = h3_path(ctx->model_dir, relative);
    if (!path) {
        h3_set_error(ctx, "out of memory resolving model path");
        return 0;
    }
    int exists = h3_is_file(path);
    if (!exists) h3_set_error(ctx, "missing required model file: %s", path);
    free(path);
    return exists;
}

static int h3_inventory(h3_ctx *ctx, const char *relative,
                        h3_component_info *info) {
    char *path = h3_path(ctx->model_dir, relative);
    if (!path) {
        h3_set_error(ctx, "out of memory resolving component path");
        return 0;
    }
    char detail[384];
    int ok = h3_st_inventory_dir(path, info, detail, sizeof(detail));
    if (!ok) h3_set_error(ctx, "%s", detail);
    free(path);
    return ok;
}

h3_ctx *h3_load_dir(const char *model_dir) {
    h3_global_error[0] = '\0';
    if (!model_dir || !*model_dir) {
        h3_set_error(NULL, "model directory is required");
        return NULL;
    }
    h3_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        h3_set_error(NULL, "out of memory creating H3 context");
        return NULL;
    }
    ctx->model_dir = strdup(model_dir);
    if (!ctx->model_dir) {
        h3_set_error(NULL, "out of memory copying model path");
        free(ctx);
        return NULL;
    }
    if (!h3_require_file(ctx, "FL2VA/transformer/config.json") ||
        !h3_require_file(ctx, "FL2VA/tokenizer/tokenizer.json") ||
        !h3_inventory(ctx, "FL2VA/text_encoder", &ctx->model.text_encoder) ||
        !h3_inventory(ctx, "FL2VA/transformer", &ctx->model.fl2va_transformer) ||
        !h3_inventory(ctx, "FL2VA/video_vae/source", &ctx->model.video_vae) ||
        !h3_inventory(ctx, "FL2VA/audio_vae", &ctx->model.audio_vae)) {
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    /* Ref2VA is selected only by ordered-reference requests. Keep prompt-only
     * FL2VA usable while that optional 62 GiB checkpoint is not installed. */
    char *ref_index = h3_path(
        ctx->model_dir, "Ref2VA/transformer/model.safetensors.index.json");
    if (!ref_index) {
        h3_set_error(ctx, "out of memory resolving optional Ref2VA path");
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    int has_ref2va = h3_is_file(ref_index);
    free(ref_index);
    if (has_ref2va && !h3_inventory(
            ctx, "Ref2VA/transformer", &ctx->model.ref2va_transformer)) {
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    char metal_error[256];
    if (!h3_metal_probe(&ctx->device, metal_error, sizeof(metal_error))) {
        h3_set_error(ctx, "%s", metal_error);
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    return ctx;
}

void h3_free(h3_ctx *ctx) {
    if (!ctx) return;
    h3_cache_free(ctx);
    h3_gpu_free(ctx->gpu);
    free(ctx->model_dir);
    free(ctx);
}

/* The context's host-glue GPU, created on first use. Every h3_gpu shares
 * the system default Metal device, so tensors wrapped here can be
 * transferred to any other module's GPU (see h3_gpu_tensor_transfer). */
static h3_gpu *h3_ctx_gpu(h3_ctx *ctx, char *error, size_t error_size) {
    if (!ctx->gpu) {
        ctx->gpu = h3_gpu_create("h3_shaders.metal", error, error_size);
        if (!ctx->gpu) return NULL;
    }
    return ctx->gpu;
}

const char *h3_last_error(const h3_ctx *ctx) {
    return ctx ? ctx->error : h3_global_error;
}

const h3_device_info *h3_device(const h3_ctx *ctx) {
    return ctx ? &ctx->device : NULL;
}

const h3_model_info *h3_model(const h3_ctx *ctx) {
    return ctx ? &ctx->model : NULL;
}

static int h3_valid_config(h3_ctx *ctx,
                           h3_config *config,
                           h3_frame_callback on_frame) {
    if (!config) {
        h3_set_error(ctx, "generation config is required");
        return 0;
    }
    if (config->width < 32 || config->height < 32 ||
        config->width % H3_CANVAS_MULTIPLE ||
        config->height % H3_CANVAS_MULTIPLE) {
        h3_set_error(ctx, "width and height must be multiples of 32 and at least 32");
        return 0;
    }
    if ((int64_t)config->width * config->height > H3_MAX_PIXELS) {
        h3_set_error(ctx, "canvas exceeds the released 768*1344 pixel limit");
        return 0;
    }
    if ((config->render_width == 0) != (config->render_height == 0)) {
        h3_set_error(ctx, "render width and height must be set together");
        return 0;
    }
    if (config->render_width) {
        if (config->render_width < 32 || config->render_height < 32 ||
            config->render_width % H3_CANVAS_MULTIPLE ||
            config->render_height % H3_CANVAS_MULTIPLE ||
            config->render_width > config->width ||
            config->render_height > config->height ||
            (int64_t)config->render_width * config->height !=
                (int64_t)config->render_height * config->width) {
            h3_set_error(ctx,
                "internal render canvas must be same-aspect multiples of 32 "
                "no larger than the output canvas");
            return 0;
        }
    }
    if (config->frames < 5 || h3_align_frame_count(config->frames) > 362) {
        h3_set_error(ctx, "frames must align within the released 5..362 range");
        return 0;
    }
    if (config->steps < 2 || config->steps > H3_MAX_STEPS) {
        h3_set_error(ctx, "denoising steps must be in [2, 1000]");
        return 0;
    }
    if (config->reuse < 1 || config->reuse > 3) {
        h3_set_error(ctx, "denoise reuse must be in [1, 3]");
        return 0;
    }
    if (config->layers < H3_MIN_DIT_LAYERS ||
        config->layers > H3_DEFAULT_DIT_LAYERS) {
        h3_set_error(ctx, "DiT layers must be in [35, 50]");
        return 0;
    }
    if (config->core_reuse < 1 || config->core_reuse > 6) {
        h3_set_error(ctx, "core reuse must be in [1, 6]");
        return 0;
    }
    if (config->token_reduction != 0 && config->token_reduction != 1) {
        h3_set_error(ctx, "token reduction must be zero or one");
        return 0;
    }
    if (config->sparse > H3_SPARSE_VEDA) {
        h3_set_error(ctx, "sparse must be off, sol or veda");
        return 0;
    }
    if (config->tensor_ops_mode > H3_TENSOR_OPS_MLP) {
        h3_set_error(ctx,
            "tensor ops mode must be attn, qkv, qkv-attn or mlp");
        return 0;
    }
    if (config->sparse == H3_SPARSE_SOL) {
        if (!(config->sol_tau > 0.0f)) {
            h3_set_error(ctx, "Sol's routing threshold must be positive");
            return 0;
        }
        if (!(config->sol_start_fraction >= 0.0f) ||
            config->sol_start_fraction >= 1.0f) {
            h3_set_error(ctx, "Sol's dense-start fraction must be in [0, 1)");
            return 0;
        }
        if (config->token_reduction) {
            h3_set_error(ctx,
                "Sol-Attn sparse attention cannot be combined with token "
                "reduction");
            return 0;
        }
    }
    if (config->sparse == H3_SPARSE_VEDA) {
        if (config->token_reduction) {
            h3_set_error(ctx,
                "Veda sparse attention cannot be combined with token "
                "reduction");
            return 0;
        }
        if (!(config->veda_sparsity > 0.0f) ||
            config->veda_sparsity > 0.99f) {
            h3_set_error(ctx, "Veda sparsity must be in (0, 0.99]");
            return 0;
        }
        if (!(config->veda_reference_sparsity >= 0.0f) ||
            config->veda_reference_sparsity > 0.99f) {
            h3_set_error(ctx,
                "Veda reference sparsity must be in [0, 0.99]");
            return 0;
        }
        const char *predictor = config->veda_predictor;
        char *derived = NULL;
        if ((!predictor || !*predictor) && ctx->model_dir) {
            derived = (char *)h3_path_join(ctx->model_dir,
                                           H3_VEDA_DEFAULT_PREDICTOR);
            predictor = derived;
        }
        if (!predictor || !*predictor) {
            h3_set_error(ctx, "Veda sparse attention needs a model directory "
                              "or a veda-predictor path");
            free(derived);
            return 0;
        }
        struct stat predictor_stat;
        if (stat(predictor, &predictor_stat) != 0) {
            h3_set_error(ctx, "the Veda predictor is not installed at %s",
                         predictor);
            free(derived);
            return 0;
        }
        free(derived);
        if (config->steps != 8) {
            fprintf(stderr,
                    "h3: warning: the released Veda predictor was trained "
                    "for 8 steps, rendering with %u\n",
                    config->steps);
        }
    }
    if (config->use_int8_row_fc2 != 0 &&
        config->use_int8_row_fc2 != 1) {
        h3_set_error(ctx, "int8 row FC2 must be zero or one");
        return 0;
    }
    if (config->use_reference_rope != 0 &&
        config->use_reference_rope != 1) {
        h3_set_error(ctx, "reference RoPE must be zero or one");
        return 0;
    }
    if (config->ssd_streaming != 0 && config->ssd_streaming != 1) {
        h3_set_error(ctx, "SSD streaming must be zero or one");
        return 0;
    }
    if (config->ssd_streaming && config->use_int8_row_fc2) {
        h3_set_error(ctx, "SSD streaming uses original BF16 weights and cannot "
                         "be combined with int8 row FC2");
        return 0;
    }
    if (config->use_int8_row_fc2 && !config->use_int8_mlp) {
        h3_set_error(ctx, "int8 row FC2 cannot be combined with the "
                         "BF16 MLP fallback (use-int8-mlp)");
        return 0;
    }
    if (config->use_int8_row_fc2 && !h3_device(ctx)->metal4) {
        h3_set_error(ctx, "int8 row FC2 requires an M5-class Metal 4 GPU");
        return 0;
    }
    if (config->preview_denoise != 0 && config->preview_denoise != 1) {
        h3_set_error(ctx, "denoising preview must be zero or one");
        return 0;
    }
    if (config->preview_denoise && !on_frame) {
        h3_set_error(ctx, "denoising preview requires a frame callback");
        return 0;
    }
    if (config->core_reuse > 1 && config->reuse > 1) {
        h3_set_error(ctx, "core reuse and denoiser reuse cannot be combined");
        return 0;
    }
    if (config->reference_count && !config->references) {
        h3_set_error(ctx, "reference_count is nonzero but references is NULL");
        return 0;
    }
    if (config->reference_count > H3_MAX_REFERENCES) {
        h3_set_error(ctx, "Ref2VA supports at most 12 references");
        return 0;
    }
    if (config->reference_image_size != H3_REFERENCE_IMAGE_MATCH &&
        config->reference_image_size != H3_REFERENCE_IMAGE_MAX) {
        h3_set_error(ctx, "unknown reference image sizing policy");
        return 0;
    }
    if (config->reference_count && (config->first_frame || config->last_frame)) {
        h3_set_error(ctx, "full references cannot be combined with frame anchors");
        return 0;
    }
    size_t images = 0, videos = 0, audios = 0, visual = 0;
    for (size_t index = 0; index < config->reference_count; index++) {
        const h3_reference *reference = &config->references[index];
        if (!reference->path || !*reference->path) {
            h3_set_error(ctx, "reference %zu has no input path", index + 1);
            return 0;
        }
        switch (reference->kind) {
        case H3_REFERENCE_IMAGE:
            images++; visual++;
            break;
        case H3_REFERENCE_VIDEO:
            videos++; visual++;
            if (reference->include_embedded_audio) audios++;
            break;
        case H3_REFERENCE_AUDIO:
            audios++;
            break;
        case H3_REFERENCE_VIDEO_AUDIO:
            videos++; visual++; audios++;
            if (!reference->audio_path || !*reference->audio_path) {
                h3_set_error(ctx,
                    "video+audio reference %zu has no soundtrack path",
                    index + 1);
                return 0;
            }
            break;
        default:
            h3_set_error(ctx, "reference %zu has an unknown type", index + 1);
            return 0;
        }
    }
    if (images > H3_MAX_IMAGE_REFERENCES || videos > H3_MAX_VIDEO_REFERENCES || audios > H3_MAX_AUDIO_REFERENCES) {
        h3_set_error(ctx,
            "Ref2VA limits are 9 image, 3 video, and 3 audio inputs");
        return 0;
    }
    if (config->reference_count && !visual) {
        h3_set_error(ctx, "reference audio requires an image or video reference");
        return 0;
    }
    return 1;
}

typedef struct {
    h3_ctx *ctx;
    h3_frame_callback on_frame;
    h3_progress_callback on_progress;
    void *callback_opaque;
    int cancelled;
} h3_generation_progress;

static void h3_progress_emit(h3_generation_progress *state, const char *phase,
                             int completed, int total) {
    if (!state || state->cancelled || !state->on_progress) return;
    if (state->on_progress(phase, completed, total,
                                   state->callback_opaque)) {
        state->cancelled = 1;
        h3_set_error(state->ctx, "generation cancelled during %s", phase);
    }
}

static void h3_text_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "text encoder", completed, total);
}

static void h3_dit_progress_bridge(const char *phase, int completed, int total,
                                   void *opaque) {
    h3_progress_emit(opaque, phase, completed, total);
}

static void h3_vae_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "video vae load", completed, total);
}

static void h3_preview_vae_progress_bridge(int completed, int total,
                                           void *opaque) {
    h3_progress_emit(opaque, "preview vae load", completed, total);
}

static void h3_audio_vae_progress_bridge(int completed, int total,
                                         void *opaque) {
    h3_progress_emit(opaque, "audio vae", completed, total);
}

static h3_video_vae_decoder *acquire_video_decoder(
        h3_ctx *ctx, const char *key,
        const char *weight_directory,
        int latent_height, int latent_width,
        h3_video_vae_progress progress, void *progress_opaque, int *cached,
        char *error, size_t error_size) {
    *cached = 0;
    if (ctx->cache_enabled && ctx->video_decoder &&
        ctx->video_decoder_key && !strcmp(ctx->video_decoder_key, key)) {
        *cached = 1;
        fprintf(stderr, "h3: video vae cache hit\n");
        return ctx->video_decoder;
    }
    if (ctx->cache_enabled) {
        h3_video_vae_decoder_free(ctx->video_decoder);
        ctx->video_decoder = NULL;
        free(ctx->video_decoder_key);
        ctx->video_decoder_key = NULL;
    }
    h3_video_vae_decoder *decoder = h3_video_vae_decoder_load(
        weight_directory, "h3_shaders.metal", latent_height, latent_width,
        progress, progress_opaque, error, error_size);
    if (!decoder || !ctx->cache_enabled) return decoder;
    char *key_copy = strdup(key);
    if (!key_copy) {
        fprintf(stderr, "h3: warning: could not retain video vae cache key\n");
        return decoder;
    }
    ctx->video_decoder = decoder;
    ctx->video_decoder_key = key_copy;
    *cached = 1;
    fprintf(stderr, "h3: video vae cache miss; decoder retained\n");
    return decoder;
}

/* Reference-intake progress: mirrors the phase names the h3_references
 * module emits and reports the cancellation state back to it. */
static int h3_references_progress_bridge(const char *phase, int completed,
                                         int total, void *opaque) {
    h3_generation_progress *state = opaque;
    h3_progress_emit(state, phase, completed, total);
    return state->cancelled;
}

static uint8_t *h3_rgb_f32_to_u8(const float *rgb, size_t count) {
    uint8_t *output = malloc(count);
    if (!output) return NULL;
    for (size_t index = 0; index < count; index++) {
        float scaled = rgb[index] * 255.0f;
        if (scaled < 0.0f) scaled = 0.0f;
        if (scaled > 255.0f) scaled = 255.0f;
        output[index] = (uint8_t)lrintf(scaled);
    }
    return output;
}

typedef struct {
    h3_generation_progress *progress;
    h3_video_vae_decoder *decoder;
    int latent_t;
    int latent_h;
    int latent_w;
    int output_frames;
    int output_width;
    int output_height;
    int frame_count;
    int failed;
} h3_live_preview;

/* Decodes N frames from the middle chunk and emits each.
 * The VAE compute is the same as the single-frame path — unpacking N frames
 * from the already-decoded output tensor is a CPU-only operation. */
static int deliver_denoise_preview(int completed_steps, int total_steps,
                                   h3_gpu_tensor *video_latent,
                                   size_t video_elements, void *opaque) {
    h3_live_preview *preview = opaque;
    if (!preview || !preview->progress || !preview->decoder || !video_latent) {
        if (preview && preview->progress)
            h3_set_error(preview->progress->ctx,
                         "invalid denoising preview latent");
        if (preview) preview->failed = 1;
        return 1;
    }
    size_t expected = (size_t)24 * (size_t)preview->latent_t *
                      (size_t)preview->latent_h * (size_t)preview->latent_w;
    if (video_elements != expected) {
        h3_set_error(preview->progress->ctx,
                     "invalid denoising preview latent size");
        preview->failed = 1;
        return 1;
    }
    char detail[512];
    h3_video_frames decoded;
    memset(&decoded, 0, sizeof(decoded));
    int frame_index = 0;
    if (!h3_video_vae_decoder_preview(
            preview->decoder, video_latent, preview->latent_t,
            preview->frame_count, &decoded, &frame_index, detail, sizeof(detail))) {
        h3_set_error(preview->progress->ctx,
                     "cannot decode denoising preview: %s", detail);
        preview->failed = 1;
        return 1;
    }
    /* Convert each frame and emit via on_frame callback. */
    size_t frame_size = (size_t)decoded.width * decoded.height * 3;
    int cancelled = 0;
    for (int fi = 0; fi < decoded.frames && !cancelled; fi++) {
        const float *frame_rgb = decoded.rgb + (size_t)fi * frame_size;
        uint8_t *rgb = h3_rgb_f32_to_u8(frame_rgb, (size_t)frame_size);
        if (!rgb) {
            h3_set_error(preview->progress->ctx,
                         "out of memory converting denoising preview");
            preview->failed = 1;
            cancelled = 1;
            break;
        }

        int source_width = preview->latent_w * H3_VAE_SPATIAL_RATIO;
        int source_height = preview->latent_h * H3_VAE_SPATIAL_RATIO;
        if (source_width != preview->output_width ||
            source_height != preview->output_height) {
            uint8_t *resized = NULL;
            if (!h3_resize_rgb24_high_quality(rgb, 1, source_width, source_height,
                    preview->output_width, preview->output_height, &resized)) {
                free(rgb);
                h3_set_error(preview->progress->ctx,
                             "cannot resize denoising preview");
                preview->failed = 1;
                cancelled = 1;
                break;
            }
            free(rgb);
            rgb = resized;
        }

        h3_frame frame = {
            preview->output_width, preview->output_height,
            preview->output_width * 3, rgb,
            frame_index + fi, preview->output_frames,
            completed_steps - 1, total_steps
        };
        cancelled = preview->progress->on_frame(
            &frame, preview->progress->callback_opaque);
        free(rgb);
    }
    h3_video_frames_free(&decoded);
    if (cancelled) {
        h3_set_error(preview->progress->ctx,
                     "generation cancelled during denoising preview %d",
                     completed_steps);
        preview->failed = 1;
        return 1;
    }
    return 0;
}

h3_result *h3_generate(h3_ctx *ctx,
                       h3_config *config,
                       h3_frame_callback on_frame,
                       h3_progress_callback on_progress,
                       void *callback_opaque) {
    if (!ctx) return NULL;
    ctx->error[0] = '\0';
    if (!config || !*config->prompt) {
        h3_set_error(ctx, "prompt must not be empty");
        return NULL;
    }
    if (!h3_valid_config(ctx, config, on_frame)) return NULL;
    /* The dev-* config keys replace the H3_* env instruments; applied
     * per render (idempotent - h3_dit_load and h3_dit_denoise re-apply
     * for direct callers). */
    h3_dev_apply(config);
    /* The config "profile" key is the single source of truth for
     * profiling; it replaced the old H3_PROFILE env var. */
    h3_gpu_profile_set_enabled(config->profile);
    /* Tensor-ops policy from config (replaces the H3_NAX env var):
     * config enum -> h3_gpu runtime mode bits (2 = attn, 3 = qkv-attn,
     * 4 = qkv, 5 = mlp). The apple10 hardware gate applies on top —
     * this can darken the tensor-op surface, never enable it on other
     * hardware. */
    static const unsigned h3_tensor_ops_mode_bits[] = { 2u, 3u, 4u, 5u };
    h3_gpu_set_tensor_ops_policy(config->use_tensor_ops,
        h3_tensor_ops_mode_bits[config->tensor_ops_mode]);
    int render_width = config->render_width ? config->render_width :
                                               config->width;
    int render_height = config->render_height ? config->render_height :
                                                 config->height;
    int final_width = config->width;
    int final_height = config->height;
    // Allow short video output for debugging
    if (h3_align_frame_count(config->frames) < 5) { //22) {
        h3_set_error(ctx,
            "generation requires at least one trained 22-frame decoder chunk");
        return NULL;
    }
    int ref2va = config->reference_count != 0;
    if (ref2va && !ctx->model.ref2va_transformer.files) {
        h3_set_error(ctx, "ordered references require the Ref2VA checkpoint");
        return NULL;
    }
    h3_generation_progress progress = {ctx, on_frame, on_progress, callback_opaque, 0};
    h3_temporal_shape temporal = h3_temporal(config->frames);
    int latent_w, latent_h;
    h3_latent_canvas(render_width, render_height, &latent_w, &latent_h);
    h3_tokenizer *tokenizer = NULL;
    uint32_t *ids = NULL;
    size_t token_count = 0;
    h3_references_result refs = {0};
    int layout_references_owned = 0;
    h3_layout_ref *layout_references = NULL;
    int keyframes[2] = {0, 0};
    size_t keyframe_count = 0;
    float *condition_video_rows = NULL;
    size_t condition_video_elements = 0;
    float *condition_audio_rows = NULL;
    size_t condition_audio_elements = 0;
    h3_text_embedding text;
    memset(&text, 0, sizeof(text));
    h3_layout *layout = NULL;
    h3_layout *lup_layout = NULL;
    /* Hi-res geometry after a lup pass. Captured while lup_layout is still
     * alive: the DiT-load miss path consumes that layout, and the
     * post-denoise decoder key needs the geometry it describes. */
    int lup_latent_h = 0;
    int lup_latent_w = 0;
    h3_dit *dit = NULL;
    h3_video_vae_decoder *video_vae_decoder = NULL;
    h3_live_preview live_preview;
    memset(&live_preview, 0, sizeof(live_preview));
    h3_gpu_tensor *video_latent = NULL;
    h3_gpu_tensor *audio_latent = NULL;
    /* Condition-row tensors for the DiT handoff; see the DiT Load section. */
    h3_gpu_tensor *handoff_video = NULL;
    h3_gpu_tensor *handoff_audio = NULL;
    h3_video_frames frames;
    memset(&frames, 0, sizeof(frames));
    h3_audio_waveform waveform;
    memset(&waveform, 0, sizeof(waveform));
    uint8_t *rgb8 = NULL;
    h3_result *result = NULL;
    char *conditioning_key = NULL;
    char *prepared_key = NULL;
    char *decoder_key = NULL;
    char *final_decoder_key = NULL;
    int conditioning_hit = 0;
    int conditioned = 0;
    int dit_is_cached = 0;
    int decoder_is_cached = 0;
    char *tokenizer_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/tokenizer/tokenizer.json" : "FL2VA/tokenizer/tokenizer.json");
    char *text_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/text_encoder" : "FL2VA/text_encoder");
    if (config->text_enc_size == H3_TEXT_ENC_8B)
        text_path = h3_path(ctx->model_dir, ref2va ?
            "Ref2VA/text_encoder_8b" : "FL2VA/text_encoder_8b");
    else if (config->text_enc_size == H3_TEXT_ENC_4B)
        text_path = h3_path(ctx->model_dir, ref2va ?
            "Ref2VA/text_encoder_4b" : "FL2VA/text_encoder_4b");
    char *dit_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/transformer" : "FL2VA/transformer");
    char *video_vae_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/video_vae/source" : "FL2VA/video_vae/source");
    char *audio_vae_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/audio_vae" : "FL2VA/audio_vae");
    if (!tokenizer_path || !text_path || !dit_path ||
        !video_vae_path || !audio_vae_path) {
        h3_set_error(ctx, "out of memory resolving generation model paths");
        goto cleanup;
    }
    conditioning_key = h3_cache_conditioned_key(
        config, render_width, render_height, ref2va);
    if (!conditioning_key) {
        h3_set_error(ctx, "out of memory constructing conditioning cache key");
        goto cleanup;
    }
    prepared_key = h3_cache_prepared_key(
        conditioning_key, config, render_width, render_height);
    if (!prepared_key) {
        h3_set_error(ctx, "out of memory constructing prepared-model cache key");
        goto cleanup;
    }
    h3_cache_key decoder_cache_key = {0};
    if (!h3_cache_key_append(&decoder_cache_key, "%s|%dx%d|dec-bf16=%d", video_vae_path,
                       latent_h, latent_w, config->use_bf16_dec)) {
        h3_set_error(ctx, "out of memory constructing decoder cache key");
        goto cleanup;
    }
    decoder_key = decoder_cache_key.text;
    // NOTE: no early decoder eviction here. The decoder that ends up resident
    // is keyed by the geometry actually decoded (hi-res after a lup pass), so
    // acquire_video_decoder() performs the only correct mismatch eviction.
    if (ctx->cache_enabled && ctx->dit &&
        (!ctx->dit_key || strcmp(ctx->dit_key, prepared_key))) {
        h3_dit_free(ctx->dit);
        ctx->dit = NULL;
        free(ctx->dit_key);
        ctx->dit_key = NULL;
    }
    conditioning_hit = ctx->cache_enabled && ctx->conditioning_key &&
        !strcmp(ctx->conditioning_key, conditioning_key);
    char detail[512];
    if (conditioning_hit) {
        size_t cached_reference_count = 0;
        if (!h3_cache_conditioned_load(
                ctx, &text, &condition_video_rows, &condition_video_elements,
                &condition_audio_rows, &condition_audio_elements,
                &layout_references, &cached_reference_count, &conditioned) ||
            cached_reference_count != (ref2va ? config->reference_count : 0)) {
            h3_set_error(ctx, "cannot restore cached conditioning");
            goto cleanup;
        }
        /* The conditioning cache hands back its own heap copy of the
         * references; h3_generate owns and frees it on this path. */
        layout_references_owned = 1;
        if (!ref2va) {
            if (config->first_frame) keyframes[keyframe_count++] = 0;
            if (config->last_frame)
                keyframes[keyframe_count++] = temporal.frame_count - 1;
        }
        fprintf(stderr, "h3: conditioning cache hit\n");
    } else {
        h3_progress_emit(&progress, "tokenizer", 0, 1);
        tokenizer = h3_tokenizer_load(tokenizer_path, detail, sizeof(detail));
        if (!tokenizer) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_progress_emit(&progress, "tokenizer", 1, 1);
        if (progress.cancelled) goto cleanup;
        h3_references_params refs_params = {
            .ref2va = ref2va,
            .render_width = render_width,
            .render_height = render_height,
            .frame_count = temporal.frame_count,
            .video_vae_path = video_vae_path,
            .audio_vae_path = audio_vae_path,
            .text_path = text_path,
            .shader_source_path = "h3_shaders.metal",
            .progress = h3_references_progress_bridge,
            .progress_opaque = &progress,
        };
        if (!h3_references_prepare(config, &refs_params, &refs,
                                   detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        /* The conditioning cache stores host floats. Read the packed rows
         * back only when the cache is enabled — otherwise the GPU tensors
         * go straight to the DiT with no host copy at all. */
        if (ctx->cache_enabled) {
            if (refs.video_rows) {
                condition_video_rows = malloc(
                    refs.video_elements * sizeof(*condition_video_rows));
                if (!condition_video_rows ||
                    !h3_gpu_tensor_read(refs.video_rows,
                                        condition_video_rows,
                                        refs.video_elements)) {
                    h3_set_error(ctx, "cannot read back video condition rows");
                    goto cleanup;
                }
                condition_video_elements = refs.video_elements;
            }
            if (refs.audio_rows) {
                condition_audio_rows = malloc(
                    refs.audio_elements * sizeof(*condition_audio_rows));
                if (!condition_audio_rows ||
                    !h3_gpu_tensor_read(refs.audio_rows,
                                        condition_audio_rows,
                                        refs.audio_elements)) {
                    h3_set_error(ctx, "cannot read back audio condition rows");
                    goto cleanup;
                }
                condition_audio_elements = refs.audio_elements;
            }
        }
        layout_references = refs.layout_references;
        keyframe_count = refs.keyframe_count;
        if (keyframe_count)
            memcpy(keyframes, refs.keyframes,
                   keyframe_count * sizeof(keyframes[0]));
        if (refs.visual_count) {
            h3_progress_emit(&progress, "text encoder", 0, 50);
            int text_ok = ref2va ? h3_multimodal_encode_ref2va_bf16(
                    tokenizer, text_path, "h3_shaders.metal", config->prompt,
                    refs.presentations, config->reference_count,
                    h3_text_progress_bridge, &progress, &text,
                    config->text_enc_size,
                    detail, sizeof(detail)) :
                h3_multimodal_encode_fl2va_bf16(
                    tokenizer, text_path, "h3_shaders.metal", config->prompt,
                    refs.vision_outputs, refs.visual_count,
                    h3_text_progress_bridge, &progress, &text,
                    config->text_enc_size,
                    detail, sizeof(detail));
            if (!text_ok) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
        } else {
            if (!h3_tokenizer_encode(tokenizer, config->prompt, 1, &ids,
                                     &token_count, detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            h3_progress_emit(&progress, "text encoder", 0, 50);
            if (!h3_text_encode_bf16(
                    text_path, "h3_shaders.metal", ids, token_count,
                    h3_text_progress_bridge, &progress, &text,
                    config->text_enc_size,
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
        }
        conditioned = refs.visual_count != 0 || refs.audio_elements != 0;
        if (ctx->cache_enabled) {
            if (!h3_cache_conditioned_store(
                    ctx, conditioning_key, &text,
                    condition_video_rows, condition_video_elements,
                    condition_audio_rows, condition_audio_elements,
                    layout_references, ref2va ? config->reference_count : 0,
                    conditioned))
                fprintf(stderr,
                        "h3: warning: could not retain conditioning cache\n");
            else
                fprintf(stderr,
                        "h3: conditioning cache miss; stored exact BF16\n");
        }
    }
    // TODO: Is this part of the original repo?
    // If so, make sure randoms are called in the correct order for seeding
    /*
    if (conditioned && !h3_augment_conditions(
            config, ref2va, render_width, render_height, layout_references,
            condition_video_rows, condition_video_elements,
            condition_audio_rows, condition_audio_elements)) {
        h3_set_error(ctx, "cannot apply seeded condition augmentation");
        goto cleanup;
    }
    */

    // DiT Layout(s)
    if (progress.cancelled) goto cleanup;
    layout = malloc(sizeof(h3_layout));
    if (!layout) goto cleanup;
    h3_layout_spec spec = {(int)text.tokens, temporal.video_t, latent_h,
                           latent_w, temporal.audio_t, temporal.frame_count,
                           keyframes, keyframe_count,
                           layout_references,
                           ref2va ? config->reference_count : 0};
    if (!h3_layout_build(&spec, layout, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_lup_config *lup_config = &config->lup_config;
    if (lup_config->enabled) {
        lup_layout = malloc(sizeof(h3_layout));
        if (!lup_layout) goto cleanup;
        lup_latent_h = h3_lup_scale_latent(latent_h, lup_config->scale);
        lup_latent_w = h3_lup_scale_latent(latent_w, lup_config->scale);
        h3_layout_spec lup_spec = {(int)text.tokens, temporal.video_t, lup_latent_h,
                               lup_latent_w, temporal.audio_t, temporal.frame_count,
                               keyframes, keyframe_count,
                               layout_references,
                               ref2va ? config->reference_count : 0};
        if (!h3_layout_build(&lup_spec, lup_layout, detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        /* Capture the authoritative hi-res geometry from the built layout
         * before the DiT-load miss path consumes it. */
        lup_latent_h = lup_layout->latent_h;
        lup_latent_w = lup_layout->latent_w;
    }
    // DiT Schedule
    h3_sigma_schedule sigmas;
    if (!h3_serving_schedule_build(config->steps, &sigmas)) {
        h3_set_error(ctx, "cannot construct the requested sigma schedule");
        goto cleanup;
    }
    // DiT Load
    float spatial_rope_scale = !config->use_reference_rope &&
        render_width == 256 && render_height == 256 ? 0.5f : 1.0f;
    /* Condition rows reach the DiT as GPU tensors it consumes (transfer to
     * its GPU + blit + free). The refs miss path hands over the packed
     * tensors directly; the conditioning cache hit path zero-copy wraps the
     * cached host floats on the context GPU. Both DiT entry points consume
     * the tensors on every exit path, so the handoff pointers are NULLed
     * immediately after the call; cleanup frees anything left over from a
     * failed wrap. */
    if (conditioning_hit) {
        h3_gpu *rows_gpu = h3_ctx_gpu(ctx, detail, sizeof(detail));
        if (!rows_gpu) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        if (condition_video_elements) {
            handoff_video = h3_gpu_tensor_from_f32_nocopy(
                rows_gpu, condition_video_rows, condition_video_elements);
            if (!handoff_video) {
                h3_set_error(ctx, "cannot wrap cached video condition rows");
                goto cleanup;
            }
        }
        if (condition_audio_elements) {
            handoff_audio = h3_gpu_tensor_from_f32_nocopy(
                rows_gpu, condition_audio_rows, condition_audio_elements);
            if (!handoff_audio) {
                h3_set_error(ctx, "cannot wrap cached audio condition rows");
                goto cleanup;
            }
        }
    } else {
        handoff_video = refs.video_rows;
        handoff_audio = refs.audio_rows;
        refs.video_rows = NULL;
        refs.audio_rows = NULL;
    }
    if (ctx->cache_enabled && ctx->dit && ctx->dit_key &&
        !strcmp(ctx->dit_key, prepared_key)) {
        dit = ctx->dit;
        dit_is_cached = 1;
        int reset_ok = h3_dit_reset_run(
            dit, &text, handoff_video, handoff_audio, detail, sizeof(detail));
        handoff_video = NULL;
        handoff_audio = NULL;
        if (!reset_ok) {
            /* A failed restore leaves the cached DiT unusable; drop it so
             * cleanup frees it and the next run reloads from scratch. */
            if (dit_is_cached) {
                ctx->dit = NULL;
                free(ctx->dit_key);
                ctx->dit_key = NULL;
                dit_is_cached = 0;
            }
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        fprintf(stderr, "h3: prepared dit cache hit\n");
    } else {
        dit = h3_dit_load(config, dit_path, "h3_shaders.metal",
                          &text, layout, &sigmas,
                          spatial_rope_scale,
                          lup_layout,
                          handoff_video, handoff_audio,
                          h3_dit_progress_bridge, &progress,
                          detail, sizeof(detail));
        handoff_video = NULL;
        handoff_audio = NULL;
        /* h3_dit_load consumes both layouts on every exit path (including
         * argument-validation failures), so the locals must not be freed
         * again at cleanup. */
        layout = NULL;
        lup_layout = NULL;
    }
    if (!dit) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (ctx->cache_enabled && !dit_is_cached) {
        char *key_copy = strdup(prepared_key);
        if (!key_copy) {
            fprintf(stderr, "h3: warning: could not retain prepared dit key\n");
        } else {
            ctx->dit = dit;
            ctx->dit_key = key_copy;
            dit_is_cached = 1;
            fprintf(stderr, "h3: prepared dit cache miss; model retained\n");
        }
    }
    h3_text_embedding_free(&text);
    free(condition_video_rows);
    condition_video_rows = NULL;
    free(condition_audio_rows);
    condition_audio_rows = NULL;

    // Preview VAE
    if (config->preview_denoise) {
        if (progress.cancelled) goto cleanup;
        h3_progress_emit(&progress, "preview vae load", 0, 36);
        video_vae_decoder = acquire_video_decoder(
            ctx, decoder_key, video_vae_path, latent_h, latent_w,
            h3_preview_vae_progress_bridge, &progress,
            &decoder_is_cached, detail, sizeof(detail));
        if (video_vae_decoder && ctx->video_decoder == video_vae_decoder)
            h3_progress_emit(&progress, "preview vae load", 36, 36);
        if (!video_vae_decoder) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }

    // DiT Denoise
    if (progress.cancelled) goto cleanup;
    h3_live_preview *live_preview_ptr = NULL;
    h3_dit_preview deliver_preview = NULL;
    if (config->preview_denoise) {
        live_preview.progress = &progress;
        live_preview.decoder = video_vae_decoder;
        live_preview.latent_t = temporal.video_t;
        live_preview.latent_h = latent_h;
        live_preview.latent_w = latent_w;
        live_preview.output_frames = temporal.frame_count;
        live_preview.output_width = final_width;
        live_preview.output_height = final_height;
        live_preview.frame_count = config->preview_frames > 1 ? config->preview_frames : 1;
        live_preview_ptr = &live_preview;
        deliver_preview = &deliver_denoise_preview;
    }
    if (!h3_dit_denoise(dit, config,
                        &video_latent, &audio_latent,
                        h3_dit_progress_bridge, &progress,
                        deliver_preview, &live_preview_ptr,
                        detail, sizeof(detail))) {
        if (dit_is_cached) {
            ctx->dit = NULL;
            free(ctx->dit_key);
            ctx->dit_key = NULL;
            dit_is_cached = 0;
        }
        goto cleanup;
    }
    if (live_preview.failed)
        h3_set_error(ctx, "%s", detail);
    if (lup_config->enabled) {
        /* Captured at lup_layout build time; the layout itself may already
         * be owned by the DiT (miss path) or freed with it. */
        latent_h = lup_latent_h;
        latent_w = lup_latent_w;
        final_height = latent_h * H3_VAE_SPATIAL_RATIO;
        final_width = latent_w * H3_VAE_SPATIAL_RATIO;
    }
    // Key the resident decoder by the latent geometry we will actually decode
    // (hi-res after a lup pass), never by the pre-lup key.
    {
        h3_cache_key final_key = {0};
        if (!h3_cache_key_append(&final_key, "%s|%dx%d", video_vae_path,
                                 latent_h, latent_w)) {
            h3_set_error(ctx, "out of memory constructing decoder cache key");
            goto cleanup;
        }
        final_decoder_key = final_key.text;
    }
    if (!dit_is_cached) h3_dit_free(dit);
    dit = NULL;

    // Audio VAE
    if (progress.cancelled) goto cleanup;
    h3_progress_emit(&progress, "audio vae", 0, 7);
    if (!h3_audio_vae_decode(audio_vae_path, "h3_shaders.metal", audio_latent,
                             temporal.audio_t, h3_audio_vae_progress_bridge,
                             &progress, &waveform, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_gpu_tensor_free(audio_latent);
    audio_latent = NULL;

    // Video VAE
    if (progress.cancelled) goto cleanup;
    if (!video_vae_decoder) {
        h3_progress_emit(&progress, "video vae load", 0, 36);
        video_vae_decoder = acquire_video_decoder(
            ctx, final_decoder_key, video_vae_path, latent_h, latent_w,
            h3_vae_progress_bridge, &progress,
            &decoder_is_cached, detail, sizeof(detail));
        if (video_vae_decoder && ctx->video_decoder == video_vae_decoder)
            h3_progress_emit(&progress, "video vae load", 36, 36);
        if (!video_vae_decoder) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }
    if (!h3_video_vae_decoder_decode(video_vae_decoder, video_latent,
                                     temporal.video_t, &frames,
                                     detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (!decoder_is_cached) {
        h3_video_vae_decoder_free(video_vae_decoder);
        video_vae_decoder = NULL;
    }
    h3_gpu_tensor_free(video_latent);
    video_latent = NULL;

    // Output
    if (progress.cancelled) goto cleanup;
    size_t rgb_count = (size_t)frames.frames * (size_t)frames.height *
                       (size_t)frames.width * 3;
    rgb8 = h3_rgb_f32_to_u8(frames.rgb, rgb_count);
    if (!rgb8) {
        h3_set_error(ctx, "out of memory converting generated rgb frames");
        goto cleanup;
    }
    int output_width = frames.width;
    int output_height = frames.height;
    if (output_width != final_width || output_height != final_height) {
        uint8_t *resized = NULL;
        if (!h3_resize_rgb24_high_quality(
                rgb8, frames.frames, output_width, output_height,
                final_width, final_height, &resized)) {
            h3_set_error(ctx, "cannot resize generated rgb frames");
            goto cleanup;
        }
        free(rgb8);
        rgb8 = resized;
        output_width = final_width;
        output_height = final_height;
    }
    if (on_frame) {
        size_t frame_bytes = (size_t)output_width * (size_t)output_height * 3;
        for (int index = 0; index < frames.frames; index++) {
            h3_frame frame = {output_width, output_height, output_width * 3,
                              rgb8 + (size_t)index * frame_bytes,
                              index, frames.frames, -1, 0};
            if (on_frame(&frame, callback_opaque)) {
                h3_set_error(ctx, "generation cancelled while delivering frame %d",
                             index);
                goto cleanup;
            }
        }
    }
    if (config->output && *config->output) {
        h3_progress_emit(&progress, "ffmpeg", 0, frames.frames);
        if (!h3_ffmpeg_write_av_rgb24_f32(
                config->output, rgb8, frames.frames, output_width,
                output_height, H3_FPS, waveform.pcm, waveform.samples,
                waveform.channels, waveform.sample_rate,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_progress_emit(&progress, "ffmpeg", frames.frames, frames.frames);
    }
    result = calloc(1, sizeof(*result));
    if (!result) {
        h3_set_error(ctx, "out of memory creating generation result");
        goto cleanup;
    }
    result->width = output_width;
    result->height = output_height;
    result->frames = frames.frames;
    result->fps = H3_FPS;
    result->sample_rate = waveform.sample_rate;
    result->seed = config->seed;
cleanup:
//printf("end: %s\n", detail);
//fflush(stdout);
    free(conditioning_key);
    free(prepared_key);
    free(decoder_key);
    free(final_decoder_key);
    free(tokenizer_path); free(text_path); free(dit_path);
    free(video_vae_path); free(audio_vae_path);
    h3_tokenizer_free(tokenizer);
    h3_tokenizer_ids_free(ids);
    /* The DiT consumes handoff tensors on every exit path; anything still
     * held here failed before the handoff (e.g. a failed cache-hit wrap). */
    h3_gpu_tensor_free(handoff_video);
    h3_gpu_tensor_free(handoff_audio);
    h3_references_result_free(&refs);
    if (layout_references_owned) free(layout_references);
    free(condition_video_rows);
    free(condition_audio_rows);
    h3_text_embedding_free(&text);
    /* Layouts are only non-NULL when the DiT came from the prepared cache:
     * the load-miss path hands both to h3_dit_load, which consumes them on
     * every exit path. */
    if (layout) { h3_layout_free(layout); free(layout); }
    if (lup_layout) { h3_layout_free(lup_layout); free(lup_layout); }
    if (!dit_is_cached) h3_dit_free(dit);
    if (!decoder_is_cached) h3_video_vae_decoder_free(video_vae_decoder);
    h3_gpu_tensor_free(video_latent); h3_gpu_tensor_free(audio_latent);
    free(rgb8);
    h3_video_frames_free(&frames);
    h3_audio_waveform_free(&waveform);

    return result;
}

void h3_result_free(h3_result *result) {
    free(result);
}
