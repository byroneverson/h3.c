#ifndef H3_CONDITIONING_H
#define H3_CONDITIONING_H

#include "h3_gpu.h"
#include "h3_video_encoder.h"
#include "h3_audio_vae.h"

#include <stddef.h>

typedef struct h3_conditioning h3_conditioning;

/* GPU-side condition packing. The module owns a dedicated h3_gpu and turns
 * VAE-encoded condition latents into DiT condition row tensors, replacing the
 * host float* rows h3_generate used to pack:
 *
 *   video rows: patchified F32 [tokens, 96] — one H3_VIDEO_TOKEN_SIZE token
 *               per (time, height/2, width/2) position, channels interleaved
 *               as (c, hh%2, ww%2) inside each token.
 *   audio rows: packed F32 [2*T, 32] — stereo-major, then time, then channel.
 *
 * Returned tensors live on this module's GPU. Handing one to the DiT means
 * transferring it with h3_gpu_tensor_transfer (the same ownership move the VAE
 * decoders perform on denoise latents); the DiT copies the rows into its
 * persistent input buffers and frees the tensor. Callers free tensors they do
 * not hand off with h3_gpu_tensor_free. When there is no conditioning, build
 * zero-filled tensors of the element counts the layout expects instead. */

h3_conditioning *h3_conditioning_create(const char *shader_source_path,
                                        char *error, size_t error_size);
void h3_conditioning_free(h3_conditioning *conditioning);

/* The module's GPU, for composition and statistics. */
h3_gpu *h3_conditioning_gpu(h3_conditioning *conditioning);

/* Patchifies each video latent's channel-major [24,T,H,W] values into the
 * returned F32 row tensor, concatenated in latent order. Requires T >= 1 and
 * H, W even and >= 2. Returns NULL and sets error on failure. */
h3_gpu_tensor *h3_conditioning_video_rows(h3_conditioning *conditioning,
                                          const h3_video_latent *const *latents,
                                          size_t count,
                                          char *error, size_t error_size);

/* Packs each audio latent's channel-major [32,2,T] values into the returned
 * F32 row tensor, concatenated in latent order. Requires channels == 32,
 * stereo == 2, T >= 1. Returns NULL and sets error on failure. */
h3_gpu_tensor *h3_conditioning_audio_rows(h3_conditioning *conditioning,
                                          const h3_audio_latent *const *latents,
                                          size_t count,
                                          char *error, size_t error_size);

/* Zero-filled F32 tensor with `elements` elements; Metal buffers are
 * zero-initialized at allocation. Returns NULL and sets error on failure. */
h3_gpu_tensor *h3_conditioning_zeros(h3_conditioning *conditioning,
                                     size_t elements,
                                     char *error, size_t error_size);

#endif