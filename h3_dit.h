#ifndef H3_DIT_H
#define H3_DIT_H

#include "h3_config.h"
#include "h3_gpu.h"
#include "h3_host.h"
#include "h3_text_encoder.h"
#include "h3_lup.h"

#include <stddef.h>
#include <stdint.h>

typedef struct h3_dit h3_dit;

typedef void (*h3_dit_progress)(const char *phase, int completed, int total,
                                void *opaque);

typedef int (*h3_dit_preview)(int completed_steps, int total_steps,
                              h3_gpu_tensor *video_latent,
                              size_t video_elements, void *opaque);

/* Load a FL2VA/Ref2VA transformer. Text refinement and AdaLN precomputation
 * happen before the persistent core is loaded. SSD streaming retains only the
 * small block norms and two alternating BF16 matrix slots.
 * Layouts: `layout` (and `lup_layout`, required when lup is enabled) are heap
 *     allocations the DiT CONSUMES on every exit path, success or failure —
 *     including argument-validation errors. It frees their contents and the
 *     structs themselves, so callers must NOT free or reuse them afterwards
 *     (pass NULL lup_layout when the upscaler is off).
 * Text-only: pass NULL for both condition tensors.
 * Conditioning: condition rows are F32 GPU tensors — visual rows are
 *     patchified 96-wide tokens, audio rows are packed [2*T, 32]. Their
 *     element counts must exactly match layout.img_cond_rows/audio_cond_rows.
 *     The DiT CONSUMES both tensors on every exit path: it transfers them to
 *     its own GPU, blits them into video_input/audio_input, then frees them.
 *     Callers must not free or reuse them afterwards (h3_dit_load also frees
 *     them when the load fails). */
h3_dit *h3_dit_load(h3_config *config,
                    const char *weight_directory,
                    const char *shader_source_path,
                    h3_text_embedding *text,
                    h3_layout *layout,
                    const h3_sigma_schedule *sigmas,
                    float spatial_rope_scale,
                    h3_layout *lup_layout,
                    h3_gpu_tensor *condition_video_rows,
                    h3_gpu_tensor *condition_audio_rows,
                    h3_dit_progress progress, void *progress_opaque,
                    char *error, size_t error_size);
void h3_dit_free(h3_dit *dit);

/* Reset mutable sampler state and replace seed-dependent condition rows before
 * reusing an otherwise identical prepared transformer. Same tensor contract
 * as h3_dit_load: both condition tensors are consumed (freed) on every exit
 * path, success or failure. `text` is this run's live text embedding; it is
 * required when a previous lup transition mutated the DiT (the restore
 * rebuilds the modulation row maps from its tags). A cache hit guarantees
 * the text matches the one the DiT was prepared with. */
int h3_dit_reset_run(h3_dit *dit,
                     const h3_text_embedding *text,
                     h3_gpu_tensor *condition_video_rows,
                     h3_gpu_tensor *condition_audio_rows,
                     char *error, size_t error_size);

size_t h3_dit_video_elements(const h3_dit *dit);
size_t h3_dit_audio_elements(const h3_dit *dit);

/* Current serving sampler: independent video/audio shifted Euler grids.
 * This is the single denoise path; all per-step math (noise, Euler update,
 * preview reconstruction) runs on the GPU.
 *
 * Preview variant. The callback runs after every Euler transition with a
 * channel-major F32 video latent. It is deliberately opt-in because it
 * introduces a synchronization point after each step.
 *
 * preview_mode selects what that latent represents: H3_PREVIEW_RAW passes
 * the raw noisy Euler sample x_t (looks like unstructured noise until late
 * in the schedule); H3_PREVIEW_ESTIMATE instead reconstructs the estimated
 * clean sample x0 = x_t + sigma_t * v from the same step's velocity, which
 * trends toward the final image earlier. Either way, the actual sampling
 * trajectory (video_latent/audio_latent on return) is unaffected — this only
 * changes what gets shown to the preview callback.
 *
 * NULL-preview bypass: passing preview == NULL is the zero-overhead path.
 * No x0 scratch tensor is allocated, no per-step synchronization or callback
 * is issued, and the step loop rides the command-window batching end to end.
 * h3.c passes NULL whenever preview_denoise is off. */
int h3_dit_denoise(h3_dit *dit, h3_config *config,
                   h3_gpu_tensor **video_out, h3_gpu_tensor **audio_out,
                   h3_dit_progress progress, void *progress_opaque,
                   h3_dit_preview preview, void *preview_opaque,
                   char *error, size_t error_size);

/* Build the velocity-evaluation mask used by the serving sampler. Returns the
 * evaluation count, or -1 for invalid arguments. Public internally so the
 * quality-tuned aggressive schedule remains pinned by cheap host tests. */
int h3_dit_reuse_schedule(int steps, int reuse_interval, uint8_t *selected,
                          size_t selected_count);

int h3_dit_get_gpu_stats(const h3_dit *dit, h3_gpu_stats *stats);

#endif
