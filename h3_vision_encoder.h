#ifndef H3_VISION_ENCODER_H
#define H3_VISION_ENCODER_H

#include "h3_gpu.h"

#include <stddef.h>
#include <stdint.h>

#define H3_VISION_DEEPSTACKS 3u

typedef struct {
    int grid_h;
    int grid_w;
    size_t tokens;
    uint16_t *merged;
    uint16_t *deepstack[H3_VISION_DEEPSTACKS];
    h3_gpu_stats gpu_stats;
} h3_vision_output;

typedef void (*h3_vision_progress)(int completed_layers, int total_layers,
                                   void *opaque);

/* Encode one image or one two-frame video block. Pixels are F32 [T,3,H,W] in
 * [0,1], T is 1 or 2, and H/W are multiples of 32. The tower spec (depth,
 * hidden, heads, intermediate, merger output width, deepstack taps) is read
 * from the encoder's config.json "vision_config" and cross-checked against
 * the weight shapes. The output owns BF16 Qwen presentation rows and three
 * same-shaped deepstack additions, each row at the encoder's LLM hidden
 * width (vision_config out_hidden_size — 2560 for 4b, 4096 for 8b, 5120 for
 * 32b); the text encoder's adapter lifts these spans to the DiT width
 * downstream. */
int h3_vision_encode_bf16(const char *weight_directory,
                          const char *shader_source_path,
                          const float *pixels, int frames,
                          int height, int width,
                          h3_vision_progress progress, void *progress_opaque,
                          h3_vision_output *output,
                          char *error, size_t error_size);
void h3_vision_output_free(h3_vision_output *output);

#endif
