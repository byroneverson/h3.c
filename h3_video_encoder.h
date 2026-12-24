#ifndef H3_VIDEO_ENCODER_H
#define H3_VIDEO_ENCODER_H

#include "h3_gpu.h"

#include <stddef.h>

typedef struct {
    int time;
    int height;
    int width;
    /* Channel-major normalized F32: [24,time,height,width]. */
    float *values;
    h3_gpu_stats gpu_stats;
} h3_video_latent;

typedef void (*h3_video_encoder_progress)(int completed_tiles,
                                          int total_tiles, void *opaque);

typedef struct {
    int count;
    int length;
    int *starts;
    int *overlaps;
} h3_video_tile_axis;

/* Choose the adaptive uniform per-axis tile layout: every multi-tile seam
 * keeps at least 64 px overlap and the tile area stays under a frame-count
 * dependent cap (larger tiles at short frame counts, memory-neutral at long
 * ones). Exposed for layout tests. */
int h3_video_encoder_plan_tiles(int frames, int height, int width,
                                h3_video_tile_axis *y_axis,
                                h3_video_tile_axis *x_axis,
                                char *error, size_t error_size);
void h3_video_tile_axis_free(h3_video_tile_axis *axis);

/* Encode channel-major RGB [3,T,H,W] pixels in [0,1]. Spatial axes must be
 * multiples of 16. The 256px/64px released tiling is extended by adaptive
 * per-axis tile lengths that keep the 64px minimum overlap. */
int h3_video_vae_encode(const char *weight_directory,
                        const char *shader_source_path,
                        const float *pixels, int frames, int height, int width,
                        h3_video_encoder_progress progress, void *progress_opaque,
                        h3_video_latent *output,
                        char *error, size_t error_size);
void h3_video_latent_free(h3_video_latent *latent);

#endif
