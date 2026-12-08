#ifndef H3_REFERENCES_H
#define H3_REFERENCES_H

#include "h3.h"
#include "h3_config.h"
#include "h3_conditioning.h"
#include "h3_host.h"
#include "h3_multimodal.h"
#include "h3_vision_encoder.h"

#include <stddef.h>

/* Reference and keyframe intake: the media half of condition preparation.
 * This module owns everything h3_generate used to do inline for ordered
 * references (Ref2VA) and frame anchors (FL2VA):
 *
 *   - ffprobe/canvas resolution and FFmpeg decode of reference images,
 *     reference videos, and reference soundtracks;
 *   - VAE encoding of visual and audio conditions into latents;
 *   - GPU packing of those latents into DiT condition rows via the
 *     h3_conditioning module (video patchified to 96-wide tokens, audio
 *     packed to [2*T, 32] rows);
 *   - Qwen vision encoding of reference images and two-frame video blocks;
 *   - the layout reference / presentation / timestamp / keyframe metadata
 *     the layout builder and multimodal text encoder consume.
 *
 * Tokenization and text/multimodal conditioning deliberately stay in
 * h3_generate: this module stops at handing back vision outputs,
 * presentations, and condition rows. */

typedef struct {
    int ref2va;                      /* ordered-reference (Ref2VA) mode */
    int render_width;                /* output render width in pixels */
    int render_height;               /* output render height in pixels */
    int frame_count;                 /* temporal output frame budget */
    const char *video_vae_path;      /* FL2VA/Ref2VA video_vae/source */
    const char *audio_vae_path;      /* audio VAE directory */
    const char *text_path;           /* text encoder directory (Qwen) */
    const char *shader_source_path;  /* e.g. "h3_shaders.metal" */
    h3_progress_callback progress;   /* optional; return nonzero to cancel */
    void *progress_opaque;
} h3_references_params;

/* Everything prepare produced. The result owns every pointer it holds until
 * h3_references_result_free runs; free order matters (row tensors live on
 * the conditioning GPU, which is released last). Zero the struct before
 * calling prepare; result_free is safe on a zeroed or partially filled
 * result and zeroes the struct afterwards, so it is idempotent. On prepare
 * failure the module frees everything itself and zeroes the result — the
 * caller may still call result_free, but must not read the fields. */
typedef struct {
    h3_conditioning *conditioning;   /* packing GPU; freed last */
    h3_gpu_tensor *video_rows;       /* patchified F32 rows; NULL if none */
    h3_gpu_tensor *audio_rows;       /* packed F32 rows; NULL if none */
    size_t video_elements;           /* video_rows element count */
    size_t audio_elements;           /* audio_rows element count */
    h3_layout_ref *layout_references;/* Ref2VA: reference_count entries */
    size_t layout_reference_count;
    int keyframes[2];                /* FL2VA anchor frame indices */
    size_t keyframe_count;
    h3_reference_presentation *presentations; /* Ref2VA only */
    size_t presentation_count;
    h3_vision_output *vision_outputs;         /* Qwen rows for text encoder */
    size_t vision_output_count;
    size_t visual_count;             /* visual conditions encoded (anchors +
                                        references) */
} h3_references_result;

/* Runs the full intake/encode/pack pipeline. Returns 1 on success (result
 * filled) or 0 with error set (result freed and zeroed). The row tensors
 * belong to the result: hand them to the DiT (h3_dit_load /
 * h3_dit_reset_run consume them — transfer to the DiT GPU, blit, free) or
 * read them back with h3_gpu_tensor_read while a caller still takes host
 * floats (e.g. the conditioning cache). */
int h3_references_prepare(h3_config *config,
                          const h3_references_params *params,
                          h3_references_result *result,
                          char *error, size_t error_size);

void h3_references_result_free(h3_references_result *result);

#endif