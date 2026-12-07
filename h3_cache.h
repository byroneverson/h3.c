#ifndef H3_CACHE_H
#define H3_CACHE_H

#include "h3_internal.h"
#include "h3_text_encoder.h"

typedef struct {
    char *text;
    size_t length;
    size_t capacity;
} h3_cache_key;

/* Interactive-session reuse. Disabled by default so one-shot callers retain
 * the original phase-by-phase memory lifetime. */
void h3_cache_set_enabled(h3_ctx *ctx, int enabled);

void h3_cache_free(h3_ctx *ctx);

void h3_cache_get_info(const h3_ctx *ctx, h3_cache_info *info);

int h3_cache_key_append(h3_cache_key *key, const char *format, ...);

int h3_cache_key_file(h3_cache_key *key, const char *role, const char *path);

char *h3_cache_conditioned_key(h3_config *config,
                               int render_width, int render_height,
                               int ref2va);

char *h3_cache_prepared_key(const char *conditioning,
                            h3_config *config,
                            int render_width, int render_height);

int h3_cache_conditioned_store(h3_ctx *ctx, const char *key,
                               const h3_text_embedding *text,
                               const float *video, size_t video_elements,
                               const float *audio, size_t audio_elements,
                               const h3_layout_ref *references, size_t reference_count,
                               int conditioned);

int h3_cache_conditioned_load(const h3_ctx *ctx,
                              h3_text_embedding *text,
                              float **video, size_t *video_elements,
                              float **audio, size_t *audio_elements,
                              h3_layout_ref **references, size_t *reference_count,
                              int *conditioned);

void h3_cache_conditioned_free(h3_ctx *ctx);

#endif /* H3_CACHE_H */
