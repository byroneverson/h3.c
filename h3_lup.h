#ifndef H3_LUP_H
#define H3_LUP_H

#include "h3_gpu.h"
#include "h3_host.h"
#include "h3_weights.h"
#include "h3_text_encoder.h"

#include <stddef.h>
#include <stdint.h>

typedef struct h3_lup h3_lup;

typedef struct {
    h3_lup_config *config;
    h3_layout *layout;
    h3_text_embedding *text;
} h3_lup_context;

typedef void (*h3_lup_progress)(int completed_blocks, int total_blocks, void *opaque);

int h3_lup_scale_latent(int latent, float scale);

h3_lup *h3_lup_init(const char *weight_path,
                    h3_lup_config *config, h3_layout *layout, h3_text_embedding *text,
                    h3_lup_progress progress, void *progress_opaque,
                    char *error, size_t error_size);

int h3_lup_load(h3_lup *lup, h3_gpu *gpu,
                h3_lup_progress progress, void *progress_opaque,
                char *error, size_t error_size);

void h3_lup_free(h3_lup *lup);

int h3_lup_forward(h3_lup *lup, h3_gpu_tensor **video_latent,
                    int t, int h, int w,
                    h3_lup_progress progress, void *progress_opaque,
                    char *error, size_t error_size);

h3_lup_context *h3_lup_get_context(h3_lup *lup);

#endif /* H3_LUP_H */
