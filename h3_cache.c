#include "h3_cache.h"
#include "h3_dev.h"
#include "h3_dit.h"
#include "h3_video_decoder.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

void h3_cache_set_enabled(h3_ctx *ctx, int enabled) {
    if (!ctx) return;
    if (!enabled) h3_cache_free(ctx);
    ctx->cache_enabled = enabled != 0;
}

void h3_cache_free(h3_ctx *ctx) {
    // Free conditioning cache
    if (!ctx) return;
    h3_cache_conditioned_free(ctx);
    // Free dit cache
    h3_dit_free(ctx->dit);
    ctx->dit = NULL;
    free(ctx->dit_key);
    ctx->dit_key = NULL;
    // Free vae decoder cache
    h3_video_vae_decoder_free(ctx->video_decoder);
    ctx->video_decoder = NULL;
    free(ctx->video_decoder_key);
    ctx->video_decoder_key = NULL;
}

void h3_cache_get_info(const h3_ctx *ctx, h3_cache_info *info) {
    if (!info) return;
    memset(info, 0, sizeof(*info));
    if (!ctx) return;
    if (ctx->conditioning_key) {
        info->embedding_entries = 1;
        info->embedding_bytes =
            ctx->conditioning_tokens * ctx->conditioning_width *
                sizeof(*ctx->conditioning_values) +
            ctx->conditioning_tokens * sizeof(*ctx->conditioning_tags) +
            ctx->conditioning_video_elements *
                sizeof(*ctx->conditioning_video_rows) +
            ctx->conditioning_audio_elements *
                sizeof(*ctx->conditioning_audio_rows);
    }
    info->prepared_dit = ctx->dit != NULL;
    info->video_decoder = ctx->video_decoder != NULL;
}

int h3_cache_key_append(h3_cache_key *key, const char *format, ...) {
    va_list arguments;
    va_start(arguments, format);
    va_list copy;
    va_copy(copy, arguments);
    int needed = vsnprintf(NULL, 0, format, copy);
    va_end(copy);
    if (needed < 0) {
        va_end(arguments);
        return 0;
    }
    size_t wanted = key->length + (size_t)needed + 1;
    if (wanted > key->capacity) {
        size_t capacity = key->capacity ? key->capacity : 256;
        while (capacity < wanted) {
            if (capacity > SIZE_MAX / 2) {
                va_end(arguments);
                return 0;
            }
            capacity *= 2;
        }
        char *grown = realloc(key->text, capacity);
        if (!grown) {
            va_end(arguments);
            return 0;
        }
        key->text = grown;
        key->capacity = capacity;
    }
    vsnprintf(key->text + key->length, key->capacity - key->length,
              format, arguments);
    va_end(arguments);
    key->length += (size_t)needed;
    return 1;
}

int h3_cache_key_file(h3_cache_key *key, const char *role, const char *path) {
    if (!path) return h3_cache_key_append(key, "|%s=none", role);
    struct stat status;
    if (stat(path, &status) != 0)
        return h3_cache_key_append(key, "|%s=%zu:%s:missing", role,
                             strlen(path), path);
    return h3_cache_key_append(key, "|%s=%zu:%s:%lld:%lld:%ld", role, strlen(path),
                         path, (long long)status.st_size,
                         (long long)status.st_mtimespec.tv_sec,
                         status.st_mtimespec.tv_nsec);
}

char *h3_cache_conditioned_key(h3_config *config,
                                 int render_width, int render_height,
                                 int ref2va) {
    h3_cache_key key = {0};
    if (!h3_cache_key_append(&key, "mode=%d|prompt=%zu:%s|text-enc=%u", ref2va,
                       strlen(config->prompt), config->prompt,
                       config->text_enc_size)) goto failed;
    if (!ref2va && !config->first_frame && !config->last_frame) return key.text;
    /* enc-bf16 belongs here (not in the text-only prefix): the encoded
     * reference latents fold into the conditioned blob below, so a
     * dtype flip must miss the cache. Text-only renders never touch
     * the video VAE encoder and stay unaffected. */
    if (!h3_cache_key_append(&key, "|render=%dx%d|frames=%d|image-size=%d|enc-bf16=%d",
                       render_width, render_height, config->frames,
                       config->reference_image_size, config->use_bf16_enc) ||
        !h3_cache_key_file(&key, "first", config->first_frame) ||
        !h3_cache_key_file(&key, "last", config->last_frame)) goto failed;
    for (size_t index = 0; index < config->reference_count; index++) {
        const h3_reference *reference = &config->references[index];
        if (!h3_cache_key_append(&key, "|ref=%d:%d", reference->kind,
                           reference->include_embedded_audio) ||
            !h3_cache_key_file(&key, "media", reference->path) ||
            !h3_cache_key_file(&key, "audio", reference->audio_path)) goto failed;
    }
    return key.text;
failed:
    free(key.text);
    return NULL;
}

char *h3_cache_prepared_key(const char *conditioning,
                             h3_config *config,
                             int render_width, int render_height) {
    h3_cache_key key = {0};
    if (!h3_cache_key_append(
            &key,
            "%s|shape=%dx%dx%d|steps=%d|layers=%d|reuse-core=%d|reduce=%d"
            "|row-fc2=%d|reference-rope=%d|ssd-streaming=%d"
            "|sparse=%d|sol-tau=%g|sol-min-tokens=%u|sol-start=%g"
            "|veda-sp=%g|veda-ref-sp=%g|f16=%d"
            "|lup=%d,%g,%g,%u,%u,%g"
            "|tensor-ops=%d,%u"
            "|int8=%d%d%d%d%d%d%d%d%d%d",
            conditioning, render_width, render_height, config->frames,
            config->steps, config->layers, config->core_reuse,
            config->token_reduction, config->use_int8_row_fc2,
            config->use_reference_rope,
            config->ssd_streaming,
            config->sparse, (double)config->sol_tau,
            config->sol_min_tokens, (double)config->sol_start_fraction,
            (double)config->veda_sparsity,
            (double)config->veda_reference_sparsity,
            config->use_f16_dit,
            config->lup_config.enabled, (double)config->lup_config.scale,
            (double)config->lup_config.denoise, config->lup_config.steps,
            config->lup_config.shift, (double)config->lup_config.start_offset,
            config->use_tensor_ops, config->tensor_ops_mode,
            config->use_int8_mlp,
            config->use_int8_qkv,
            config->use_int8_attention_out,
            config->use_int8_fused_inputs,
            config->use_int8_cached_scales,
            config->use_int8_fc1_known_k,
            config->use_int8_128t_quantizer,
            config->use_int8_fused_qkv_rope,
            config->use_int8_vector_qkv_rms,
            config->use_int8_head_major_attention_out)) {
        free(key.text);
        return NULL;
    }
    /* The prepared DiT bakes in the LoRA merge, the dtype, and the lup
     * geometry, so every one of those must key the cache. */
    for (size_t index = 0; index < config->lora_count; index++) {
        const char *path = config->loras[index].path ?
            config->loras[index].path : "";
        if (!h3_cache_key_append(&key, "|lora-%zu=%s:%g", index, path,
                                 (double)config->loras[index].strength))
            goto failed;
    }
    for (size_t index = 0; index < config->lup_lora_count; index++) {
        const char *path = config->lup_loras[index].path ?
            config->lup_loras[index].path : "";
        if (!h3_cache_key_append(&key, "|lup-lora-%zu=%s:%g", index, path,
                                 (double)config->lup_loras[index].strength))
            goto failed;
    }
    /* Dev flags key the prepared cache only when at least one is
     * non-default, so ordinary renders keep their keys stable while a
     * dev-flag change cannot collide with a cached prepared output. */
    char *dev_segment = h3_dev_cache_segment();
    if (dev_segment) {
        int appended = h3_cache_key_append(&key, "%s", dev_segment);
        free(dev_segment);
        if (!appended) goto failed;
    }
    return key.text;
failed:
    free(key.text);
    return NULL;
}

int h3_cache_conditioned_store(
        h3_ctx *ctx, const char *key, const h3_text_embedding *text,
        const float *video, size_t video_elements,
        const float *audio, size_t audio_elements,
        const h3_layout_ref *references, size_t reference_count,
        int conditioned) {
    h3_text_embedding copy;
    if (!h3_text_embedding_copy(&copy, text)) return 0;
    float *video_copy = NULL;
    float *audio_copy = NULL;
    h3_layout_ref *reference_copy = NULL;
    char *key_copy = strdup(key);
    if (video_elements) {
        video_copy = malloc(video_elements * sizeof(*video_copy));
        if (video_copy) memcpy(video_copy, video,
                               video_elements * sizeof(*video_copy));
    }
    if (audio_elements) {
        audio_copy = malloc(audio_elements * sizeof(*audio_copy));
        if (audio_copy) memcpy(audio_copy, audio,
                               audio_elements * sizeof(*audio_copy));
    }
    if (reference_count) {
        reference_copy = malloc(reference_count * sizeof(*reference_copy));
        if (reference_copy) memcpy(reference_copy, references,
                                   reference_count * sizeof(*reference_copy));
    }
    if (!key_copy || (video_elements && !video_copy) ||
        (audio_elements && !audio_copy) ||
        (reference_count && !reference_copy)) {
        free(key_copy); free(video_copy); free(audio_copy); free(reference_copy);
        h3_text_embedding_free(&copy);
        return 0;
    }
    h3_cache_conditioned_free(ctx);
    ctx->conditioning_key = key_copy;
    ctx->conditioning_tokens = copy.tokens;
    ctx->conditioning_width = copy.width;
    ctx->conditioning_values = copy.values;
    ctx->conditioning_tags = copy.tags;
    ctx->conditioning_video_rows = video_copy;
    ctx->conditioning_video_elements = video_elements;
    ctx->conditioning_audio_rows = audio_copy;
    ctx->conditioning_audio_elements = audio_elements;
    ctx->conditioning_references = reference_copy;
    ctx->conditioning_reference_count = reference_count;
    ctx->conditioning_present = conditioned;
    return 1;
}

int h3_cache_conditioned_load(
        const h3_ctx *ctx, h3_text_embedding *text,
        float **video, size_t *video_elements,
        float **audio, size_t *audio_elements,
        h3_layout_ref **references, size_t *reference_count,
        int *conditioned) {
    h3_text_embedding source = {
        ctx->conditioning_tokens, ctx->conditioning_width,
        ctx->conditioning_values, {0}, ctx->conditioning_tags};
    if (!h3_text_embedding_copy(text, &source)) return 0;
    *video = NULL;
    *audio = NULL;
    *references = NULL;
    *video_elements = ctx->conditioning_video_elements;
    *audio_elements = ctx->conditioning_audio_elements;
    *reference_count = ctx->conditioning_reference_count;
    *conditioned = ctx->conditioning_present;
    if (*video_elements) {
        *video = malloc(*video_elements * sizeof(**video));
        if (*video) memcpy(*video, ctx->conditioning_video_rows,
                           *video_elements * sizeof(**video));
    }
    if (*audio_elements) {
        *audio = malloc(*audio_elements * sizeof(**audio));
        if (*audio) memcpy(*audio, ctx->conditioning_audio_rows,
                           *audio_elements * sizeof(**audio));
    }
    if (*reference_count) {
        *references = malloc(*reference_count * sizeof(**references));
        if (*references) memcpy(*references, ctx->conditioning_references,
                                *reference_count * sizeof(**references));
    }
    if ((*video_elements && !*video) || (*audio_elements && !*audio) ||
        (*reference_count && !*references)) {
        h3_text_embedding_free(text);
        free(*video); free(*audio); free(*references);
        *video = NULL; *audio = NULL; *references = NULL;
        return 0;
    }
    return 1;
}

void h3_cache_conditioned_free(h3_ctx *ctx) {
    if (!ctx) return;
    free(ctx->conditioning_key);
    free(ctx->conditioning_values);
    free(ctx->conditioning_tags);
    free(ctx->conditioning_video_rows);
    free(ctx->conditioning_audio_rows);
    free(ctx->conditioning_references);
    ctx->conditioning_key = NULL;
    ctx->conditioning_values = NULL;
    ctx->conditioning_tags = NULL;
    ctx->conditioning_video_rows = NULL;
    ctx->conditioning_audio_rows = NULL;
    ctx->conditioning_references = NULL;
    ctx->conditioning_tokens = 0;
    ctx->conditioning_width = 0;
    ctx->conditioning_video_elements = 0;
    ctx->conditioning_audio_elements = 0;
    ctx->conditioning_reference_count = 0;
    ctx->conditioning_present = 0;
}
