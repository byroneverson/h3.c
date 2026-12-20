#ifndef H3_GPU_H
#define H3_GPU_H

#include <stddef.h>
#include <stdint.h>

#include "h3_host.h"
#include "h3_metal.h"
#include "h3_veda.h"
#include "h3_sol.h"

#define H3_VIDEO_CHANNELS 24
#define H3_VIDEO_PATCH_SIZE 2
#define H3_VIDEO_TOKEN_SIZE 96 // (24 * 2 * 2)
#define H3_AUDIO_CHANNELS 32
#define H3_AUDIO_STREAMS 2

typedef struct h3_gpu h3_gpu;
typedef struct h3_gpu_tensor h3_gpu_tensor;

typedef enum {
    H3_GPU_F32 = 0,
    H3_GPU_BF16,
    H3_GPU_I8,
    H3_GPU_U32,
    H3_GPU_F16,
} h3_gpu_dtype;

typedef struct {
    uint64_t allocated_bytes;
    uint64_t live_bytes;
    uint64_t peak_live_bytes;
    uint64_t tensor_allocations;
    uint64_t direct_dispatches;
    /* MPSGraph linear-class dispatches. K7 increment 10 removed
     * MPSGraph from every linear function; increment 11 retired the
     * last site (the dormant cross-dtype LoRA merge graph). This
     * counter stays 0 forever — kept for ABI stability. */
    uint64_t mps_linear_dispatches;
    /* h3_gpu_linear dispatches that ran the register-streaming simdgroup
     * MMA linear kernel (Apple7-9 F16 / BF16 / F32) instead of the
     * naive 16x16 kernel. */
    uint64_t mma_linear_dispatches;
    uint64_t mps_conv_dispatches;
    uint64_t mps_sdpa_dispatches;
    uint64_t blit_copies;
    uint64_t submissions;
    double command_encode_seconds;
    double command_wait_seconds;
    /* Root MTLCommandBuffer timestamps; MPSGraph may schedule child buffers,
     * so command_wait_seconds is the complete turnaround measurement. */
    double gpu_seconds;
} h3_gpu_stats;

h3_gpu *h3_gpu_create(const char *shader_source_path,
                      char *error, size_t error_size);
void h3_gpu_free(h3_gpu *gpu);
/* The device's Apple GPU family (1 = Apple1 ... 11 = Apple11 / M6; 0 when
 * unknown), detected once per process through supportsFamily. */
int h3_gpu_family(const h3_gpu *gpu);
/* The family-feature flags queried at creation (h3_gpu_caps in
 * h3_metal.h): apple7/apple8/apple9/apple10. Dispatch reads its
 * family's field directly instead of comparing a family integer.
 * Returns 1, or 0 with *caps zeroed when gpu is NULL. */
int h3_gpu_get_caps(const h3_gpu *gpu, h3_gpu_caps *caps);
/* Process-wide tensor-ops policy, set from the config use-tensor-ops /
 * tensor-ops-mode keys by the orchestration layer (h3_generate);
 * replaces the old H3_NAX env var. Applied per h3_gpu instance at
 * creation: enabled false darkens the whole tensor-op surface (the
 * apple10 hardware gate still applies on top); mode selects the active
 * routes (2 = attn, 3 = qkv-attn, 4 = qkv, 5 = mlp — the runtime mode
 * bits). Defaults match the old H3_NAX default: on, qkv-attn. */
void h3_gpu_set_tensor_ops_policy(int enabled, unsigned mode);
/* Whether the GPU supports the apple10 family (M5 and later): Metal
 * tensor ops, the int8 NAX surface. A hardware-class predicate for
 * tuning defaults; whether tensor ops are actually enabled at runtime
 * also depends on the tensor-ops policy and a successful tensor-ops
 * compile (see h3_gpu_has_int8_mlp). */
int h3_gpu_has_tensor_ops(const h3_gpu *gpu);
int h3_gpu_has_nax_mlp(const h3_gpu *gpu);
int h3_gpu_has_int8_mlp(const h3_gpu *gpu);

h3_gpu_tensor *h3_gpu_tensor_load(h3_gpu *gpu, const void *values, size_t elements, h3_gpu_dtype dtype);
h3_gpu_tensor *h3_gpu_tensor_new(h3_gpu *gpu, size_t elements, h3_gpu_dtype dtype);
h3_gpu_tensor *h3_gpu_tensor_from_f32_nocopy(h3_gpu *gpu, const void *values, size_t elements);
void h3_gpu_tensor_transfer(h3_gpu *gpu, h3_gpu_tensor *tensor);
int h3_gpu_tensor_set_dtype(h3_gpu_tensor *tensor, h3_gpu_dtype dtype);


/* Allocate shared Metal storage and pread payload directly into it. */
h3_gpu_tensor *h3_gpu_tensor_load_file(h3_gpu *gpu, const char *path, uint64_t file_offset,
                                       h3_gpu_dtype dtype, size_t elements);
/* Fill an existing shared buffer from a file. The tensor and its
 * accounting are unchanged, so this may run on an I/O thread while another
 * tensor is in flight on the GPU. */
int h3_gpu_tensor_read_file(h3_gpu_tensor *tensor, const char *path,
                            uint64_t file_offset, size_t elements,
                            char *error, size_t error_size);
/* As above, but ask Darwin to avoid retaining a second copy in the file cache.
 * Intended for large sequential weight streams whose destination is the only
 * useful resident copy. */
int h3_gpu_tensor_stream_file(h3_gpu_tensor *tensor, const char *path,
                              uint64_t file_offset, size_t elements,
                              char *error, size_t error_size);
void h3_gpu_tensor_free(h3_gpu_tensor *tensor);

size_t h3_gpu_tensor_elements(const h3_gpu_tensor *tensor);
h3_gpu_dtype h3_gpu_tensor_dtype(const h3_gpu_tensor *tensor);
void *h3_gpu_tensor_buffer(const h3_gpu_tensor *tensor);

/* Host transfers memcpy against the tensor's shared storage; the tensor's
 * dtype selects the element size, so values must point to a host array of
 * `elements` items of that dtype. No GPU command is involved. */
int h3_gpu_tensor_read(const h3_gpu_tensor *tensor, void *values,
                       size_t elements);
int h3_gpu_tensor_read_range(const h3_gpu_tensor *tensor,
                             size_t source_offset, void *values,
                             size_t elements);
int h3_gpu_tensor_write(h3_gpu_tensor *tensor, const void *values,
                        size_t elements);
int h3_gpu_tensor_write_range(h3_gpu_tensor *tensor,
                              size_t destination_offset,
                              const void *values, size_t elements);

int h3_gpu_begin(h3_gpu *gpu);
/* Commit the current command buffer without waiting, then continue encoding on
 * the same ordered queue. h3_gpu_submit() waits and validates the whole chain. */
int h3_gpu_continue(h3_gpu *gpu);
int h3_gpu_submit(h3_gpu *gpu);
const char *h3_gpu_error(const h3_gpu *gpu);
int h3_gpu_get_stats(const h3_gpu *gpu, h3_gpu_stats *stats);
/* Process-wide profiling switch, set once from the config "profile" key
 * (replaces the old H3_PROFILE env var). When on, GPU phase marks and
 * component diagnostics print wall time alongside command-buffer GPU
 * time and allocation counters. */
void h3_gpu_profile_set_enabled(int enabled);
int h3_gpu_profile_is_enabled(void);
/* Optional benchmark labels. With profiling enabled, marks and context
 * teardown print wall time alongside command-buffer GPU time and
 * allocation counters. */
void h3_gpu_profile_set_label(h3_gpu *gpu, const char *label);
void h3_gpu_profile_mark(h3_gpu *gpu, const char *phase);

int h3_gpu_zero(h3_gpu *gpu, h3_gpu_tensor *inout, size_t elements, size_t item_size);
int h3_gpu_cast(h3_gpu *gpu, h3_gpu_tensor *output,
                const h3_gpu_tensor *input, uint32_t elements);
int h3_gpu_cast_bf16_to_f16_inplace(h3_gpu *opaque, h3_gpu_tensor *inout, uint32_t elements);
int h3_gpu_randn(h3_gpu *gpu, h3_gpu_tensor *inout, size_t offset,
                 h3_rng *rng, float amount, uint32_t elements);
int h3_gpu_copy(h3_gpu *gpu, h3_gpu_tensor *output, size_t output_offset,
                const h3_gpu_tensor *input, size_t input_offset,
                size_t elements);
int h3_gpu_transpose(h3_gpu *gpu, h3_gpu_tensor *output,
                const h3_gpu_tensor *input,
                uint32_t rows, uint32_t cols);
int h3_gpu_add(h3_gpu *gpu, h3_gpu_tensor *output,
                const h3_gpu_tensor *left, const h3_gpu_tensor *right,
                uint32_t elements);
int h3_gpu_silu(h3_gpu *gpu, h3_gpu_tensor *output,
                const h3_gpu_tensor *input, uint32_t elements);
int h3_gpu_rms_norm(h3_gpu *gpu, h3_gpu_tensor *output,
                        const h3_gpu_tensor *input,
                        const h3_gpu_tensor *weight, uint32_t rows,
                        uint32_t width, float epsilon);
int h3_gpu_patchify(h3_gpu *gpu, h3_gpu_tensor *output, size_t offset,
                    const h3_gpu_tensor *input,
                    uint32_t t, uint32_t h, uint32_t w);
int h3_gpu_unpatchify(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input, size_t offset,
                      uint32_t t, uint32_t h, uint32_t w);
int h3_gpu_pack_audio(h3_gpu *gpu, h3_gpu_tensor *output, size_t offset,
                      const h3_gpu_tensor *input,
                      uint32_t time);
int h3_gpu_unpack_audio(h3_gpu *gpu, h3_gpu_tensor *output,
                        const h3_gpu_tensor *input, size_t offset,
                        uint32_t time);
int h3_gpu_linear(h3_gpu *gpu, h3_gpu_tensor *output,
                  const h3_gpu_tensor *input,
                  const h3_gpu_tensor *weight, const h3_gpu_tensor *bias,
                  uint32_t rows, uint32_t input_dim, uint32_t output_dim);
int h3_gpu_qkv_rope(h3_gpu *gpu, h3_gpu_tensor *query,
                    h3_gpu_tensor *key, h3_gpu_tensor *value,
                    const h3_gpu_tensor *qkv,
                    const h3_gpu_tensor *q_norm,
                    const h3_gpu_tensor *k_norm,
                    const h3_gpu_tensor *rope_cos,
                    const h3_gpu_tensor *rope_sin, uint32_t sequence,
                    uint32_t heads, uint32_t head_dim,
                    uint32_t rope_half, float epsilon);
/* H3 checkpoint QKV rows are [head, q/k/v, dimension], unlike the
 * conventional [q/k/v, head, dimension] layout accepted above. */
int h3_gpu_grouped_qkv_rope(h3_gpu *gpu, h3_gpu_tensor *query,
                            h3_gpu_tensor *key, h3_gpu_tensor *value,
                            const h3_gpu_tensor *qkv,
                            const h3_gpu_tensor *q_norm,
                            const h3_gpu_tensor *k_norm,
                            const h3_gpu_tensor *rope_cos,
                            const h3_gpu_tensor *rope_sin,
                            uint32_t sequence, uint32_t heads,
                            uint32_t head_dim, uint32_t rope_half,
                            float epsilon);
/* Project grouped H3 QKV and apply its exact Q/K norm/RoPE boundary. Metal 4
 * may route projections directly into the attention layout; other devices
 * retain the ordinary two calls. */
int h3_gpu_grouped_qkv_linear_rope(h3_gpu *gpu,
                                   h3_gpu_tensor *query, h3_gpu_tensor *key,
                                   h3_gpu_tensor *value, h3_gpu_tensor *qkv,
                                   const h3_gpu_tensor *input, const h3_gpu_tensor *weight,
                                   const h3_gpu_tensor *q_norm, const h3_gpu_tensor *k_norm,
                                   const h3_gpu_tensor *rope_cos, const h3_gpu_tensor *rope_sin,
                                   uint32_t rows, uint32_t input_dim,
                                   uint32_t heads, uint32_t head_dim,
                                   uint32_t rope_half, float epsilon);
/* Portable storage path. Arithmetic accumulates in F32 and rounds at
 * operation boundaries, matching the released checkpoint's compute dtype. */
int h3_gpu_mlp(h3_gpu *gpu, h3_gpu_tensor *output,
               const h3_gpu_tensor *input,
               const h3_gpu_tensor *fc1_weight,
               const h3_gpu_tensor *fc2_weight, uint32_t rows,
               uint32_t input_dim, uint32_t hidden_dim,
               uint32_t output_dim);
int h3_gpu_sdpa(h3_gpu *gpu, h3_gpu_tensor *output,
                const h3_gpu_tensor *query, const h3_gpu_tensor *key,
                const h3_gpu_tensor *value, uint32_t sequence,
                uint32_t heads, uint32_t head_dim, float scale);
int h3_gpu_sdpa_causal(h3_gpu *gpu, h3_gpu_tensor *output,
                       const h3_gpu_tensor *query,
                       const h3_gpu_tensor *key,
                       const h3_gpu_tensor *value, uint32_t batch,
                       uint32_t sequence, uint32_t heads,
                       uint32_t head_dim, float scale);
/* Preserve SDPA's native [head,row,dimension] output for an immediately
 * following layout-aware projection. */
int h3_gpu_sdpa_head_major_output(h3_gpu *gpu, h3_gpu_tensor *output,
                                  const h3_gpu_tensor *query, const h3_gpu_tensor *key,
                                  const h3_gpu_tensor *value, uint32_t sequence,
                                  uint32_t heads, uint32_t head_dim, float scale);
/* Register-MMA flash attention (bf16 or f16, head_dim 128, non-causal)
  * for the DiT full self-attention on family 7+, replacing the
  * MPSGraph SDPA encode with two GPU dispatches (a V^T staging
  * transpose plus the flash kernel). The bf16 dtype has two entries:
  * h3_gpu_sdpa_flash_bf16 runs the native-bf16 kernels (hardware
  * bfloat x bfloat MMA) and is family 9+ only — the first generation
  * with a working bfloat simdgroup MMA — while
  * h3_gpu_sdpa_flash_bf16_emu runs the emulated kernels (exact-fp32
  * widening, fp32 MMAs), the only correct bf16 path below family 9
  * and the H3_FLASH_BF16_EMULATE A/B fallback on 9+. The caller's
  * cascade checks use_f16_dit first, then family 9+, then falls back
  * to emulated; each entry routes direct vs staged on sequence itself.
  * The f16 entry serves the --use-f16-dit path and wins whenever it is
  * enabled.
  * Input layout follows the headMajorSDPAInputs flag set
  * by the fused QKV producers, like h3_gpu_sdpa; output_head_major keeps
  * the native [head,row,dimension] output like
  * h3_gpu_sdpa_head_major_output. Returns 0 without setting an error
  * when the shape, dtype or family falls outside the gate (or
  * H3_DISABLE_SDPA_FLASH is set) so callers can fall back to the
  * MPSGraph path; real failures set an error. */
int h3_gpu_sdpa_flash_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                           const h3_gpu_tensor *query, const h3_gpu_tensor *key,
                           const h3_gpu_tensor *value, uint32_t sequence,
                           uint32_t heads, uint32_t head_dim, float scale,
                           int output_head_major);
int h3_gpu_sdpa_flash_bf16_emu(h3_gpu *gpu, h3_gpu_tensor *output,
                               const h3_gpu_tensor *query,
                               const h3_gpu_tensor *key,
                               const h3_gpu_tensor *value, uint32_t sequence,
                               uint32_t heads, uint32_t head_dim, float scale,
                               int output_head_major);
int h3_gpu_sdpa_flash_f16(h3_gpu *gpu, h3_gpu_tensor *output,
                          const h3_gpu_tensor *query, const h3_gpu_tensor *key,
                          const h3_gpu_tensor *value, uint32_t sequence,
                          uint32_t heads, uint32_t head_dim, float scale,
                          int output_head_major);

int h3_gpu_patch_linear_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                             const h3_gpu_tensor *input,
                             const h3_gpu_tensor *weight,
                             const h3_gpu_tensor *bias, uint32_t rows,
                             uint32_t input_dim, uint32_t output_dim);
int h3_gpu_patch_linear_offset_bf16(
                             h3_gpu *gpu, h3_gpu_tensor *output,
                             size_t output_offset,
                             const h3_gpu_tensor *input, size_t input_offset,
                             const h3_gpu_tensor *weight,
                             const h3_gpu_tensor *bias, uint32_t rows,
                             uint32_t input_dim, uint32_t output_dim);
int h3_gpu_patch_linear_map_bf16(
                             h3_gpu *gpu, h3_gpu_tensor *output,
                             const h3_gpu_tensor *input,
                             const h3_gpu_tensor *weight,
                             const h3_gpu_tensor *bias,
                             const h3_gpu_tensor *row_map,
                             uint32_t output_rows, uint32_t rows,
                             uint32_t input_dim, uint32_t output_dim);

int h3_gpu_adaln(h3_gpu *gpu, h3_gpu_tensor *output,
                 const h3_gpu_tensor *input,
                 const h3_gpu_tensor *norm_weight,
                 const h3_gpu_tensor *modulation,
                 const h3_gpu_tensor *row_map, uint32_t rows,
                 uint32_t width, uint32_t slots, uint32_t shift_slot,
                 uint32_t scale_slot, float epsilon);
int h3_gpu_adaln_offset(h3_gpu *gpu, h3_gpu_tensor *output,
                        const h3_gpu_tensor *input, size_t input_offset,
                        const h3_gpu_tensor *norm_weight,
                        const h3_gpu_tensor *modulation,
                        const h3_gpu_tensor *row_map, uint32_t rows,
                        uint32_t width, uint32_t slots, uint32_t shift_slot,
                        uint32_t scale_slot, float epsilon);
int h3_gpu_gate(h3_gpu *gpu, h3_gpu_tensor *output,
                const h3_gpu_tensor *residual,
                const h3_gpu_tensor *branch,
                const h3_gpu_tensor *modulation,
                const h3_gpu_tensor *row_map, uint32_t rows,
                uint32_t width, uint32_t slots, uint32_t gate_slot);
int h3_gpu_swiglu(h3_gpu *gpu, h3_gpu_tensor *output,
                  const h3_gpu_tensor *fused, uint32_t rows,
                  uint32_t width);
int h3_gpu_scale_add(h3_gpu *gpu, h3_gpu_tensor *output,
                     const h3_gpu_tensor *residual,
                     const h3_gpu_tensor *branch,
                     const h3_gpu_tensor *scale, uint32_t rows,
                     uint32_t width);
int h3_gpu_layer_norm(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t rows,
                      uint32_t width, float epsilon);
int h3_gpu_video_qkv_rope(h3_gpu *gpu, h3_gpu_tensor *query,
                          h3_gpu_tensor *key, h3_gpu_tensor *value,
                          const h3_gpu_tensor *qkv,
                          const h3_gpu_tensor *rope_cos,
                          const h3_gpu_tensor *rope_sin,
                          uint32_t sequence, uint32_t heads,
                          uint32_t head_dim, uint32_t rope_half,
                          float epsilon);

/* H3 AudioVAE uses time-major [batch,length,channels] activations and stores
 * Conv1d/ConvTranspose1d weights in PyTorch OIK/IOK order respectively. */
int h3_gpu_conv1d(h3_gpu *gpu, h3_gpu_tensor *output,
                  const h3_gpu_tensor *input,
                  const h3_gpu_tensor *weight,
                  const h3_gpu_tensor *bias, uint32_t batch,
                  uint32_t length, uint32_t input_channels,
                  uint32_t output_channels, uint32_t kernel,
                  uint32_t padding, uint32_t dilation);
int h3_gpu_conv1d_stride(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t stride, uint32_t padding,
                      uint32_t dilation);
int h3_gpu_conv_transpose1d(
                      h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t stride, uint32_t padding);
// K7 inc 19: native f32 conv_transpose1d. Gather-form direct kernel
// for the audio VAE decoder upsamples. Same contract as
// h3_gpu_conv_transpose1d, except the weight must be packed
// [kernel][input_channels][output_channels] (the PyTorch IOK weight
// permuted once at load by h3_gpu_conv_transpose1d_pack_f32),
// input_channels % 4 == 0 and output_channels % 8 == 0. Families
// outside 7-9 decline.
int h3_gpu_conv_transpose1d_gather_f32(
                      h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t stride, uint32_t padding);

// K7 inc 19: load-time permute of a ConvTranspose1d weight from the
// PyTorch IOK layout [input_channels][output_channels][kernel] into
// the packed [kernel][input_channels][output_channels] layout that
// h3_gpu_conv_transpose1d_gather_f32 reads. f32; runs once per weight.
int h3_gpu_conv_transpose1d_pack_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                                     const h3_gpu_tensor *weight,
                                     uint32_t input_channels,
                                     uint32_t output_channels,
                                     uint32_t kernel);

// K7 inc 23: native f32 conv1d for the audio VAE's extreme-geometry
// tails (stride 1, dilation 1): c_in == 1 (encoder initial 1->64) and
// c_out == 1 (decoder output 8->1). Same contract as h3_gpu_conv1d
// (output length length + 2*padding - (kernel-1), cross-correlation
// taps, bias optional); the weight is the plain PyTorch OIK
// [output_channels][input_channels][kernel] (no repack). Declines
// c_in != 1 with c_out % 4 != 0, c_out != 1 with c_in > 8 or
// kernel > 16, and families outside 7-9, so the caller falls back.
//
// Measurement (tail_probe, production L=320000 shapes): the c_out==1
// leg beats MPSGraph 1.10-1.17x consistently and is routed in
// h3_audio_vae's run_conv. The c_in==1 leg is NOT routed: the graph's
// warm steady state (0.72-0.92 ms after shader-cache warming) beats the
// kernel (0.84-1.09 ms) even though the cold first-run graph (1.2-1.56
// ms) loses to it. Production never rebuilds per generation, so the
// warm state is what ships.
int h3_gpu_conv1d_thin_f32(
                      h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t padding, uint32_t dilation);

// K7 inc 31: native f32 conv1d specialized for encoder_in — c_in = 1,
// kernel = 7, dilation 1, stride 1 (the audio VAE encoder's initial
// 1->64 conv, pad 3 at production). The weight must be packed
// tap-major [kernel][c_out] (the PyTorch OIK weight transposed once at
// load; 448 floats at production) — the packed layout is what buys the
// kernel's float4 weight loads. Gates: output_channels % 4 == 0,
// length % 4 == 0 (16 B batch row-base alignment; production pads to
// HOP_LENGTH = 800), length + 2*padding >= 7, c_out <= 256; anything
// else declines so the caller falls back (h3_gpu_conv1d_thin_f32 keeps
// the other c_in = 1 shapes on the OIK-read cin1 tile).
int h3_gpu_conv1d_cin1k7_f32(
                      h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t output_channels,
                      uint32_t padding);

// K7 inc 31: load-time permute of the encoder_in weight (c_in = 1,
// normalized OIK [c_out][1][k]) into the tap-major [kernel][c_out]
// layout h3_gpu_conv1d_cin1k7_f32 reads. f32; runs once per weight at
// load (448 floats at production).
int h3_gpu_conv1d_pack_cin1_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                                const h3_gpu_tensor *weight,
                                uint32_t output_channels,
                                uint32_t kernel);

// K7 inc 28: native f32 dense conv1d at any stride (kernel > 1) — the
// tap-outer MMA tile (inc-27) generalized to the audio VAE encoder's 5
// strided downsamples. Same contract as h3_gpu_conv1d_dense_f32 except
// the output length is the strided formula
// (length + 2*padding - dilation*(kernel-1) - 1) / stride + 1; the
// weight pack and input_channels % 32 == 0 requirement are unchanged
// (the pack is stride-independent). Families below 7 and rows < 32
// decline so the caller falls back to the graph.
int h3_gpu_conv1d_dense_strided_f32(
                      h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t stride, uint32_t padding,
                      uint32_t dilation);

// K7 inc 27: native f32 dense conv1d (stride 1, kernel > 1) — the
// audio VAE's residual / encoder-dilated surface. Same contract as
// h3_gpu_conv1d (output length length + 2*padding - dilation*(kernel-1),
// cross-correlation taps, bias optional), except the weight must be
// packed [c_out][kernel][c_in] (the PyTorch OIK weight permuted once at
// load by h3_gpu_conv1d_pack_gemm_f32) and input_channels % 32 == 0.
// Since inc 28 this is h3_gpu_conv1d_dense_strided_f32 with stride 1.
// Measured 0.93x aggregate vs MPSGraph across the 19 production shapes
// (6.3-7.0 TF; the graph rides the f32 linear ceiling ~7.1 TF, so this
// is parity — see docs/kernel-rewrite-plan.md §7 incs 25-27).
int h3_gpu_conv1d_dense_f32(
                      h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t padding, uint32_t dilation);

// K7 inc 27: load-time permute of a Conv1d weight from the PyTorch OIK
// layout [c_out][c_in][k] into the GEMM B-operand layout
// [c_out][k][c_in] (ci fastest) that h3_gpu_conv1d_dense_f32 reads.
// f32; runs once per weight.
int h3_gpu_conv1d_pack_gemm_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                                const h3_gpu_tensor *weight,
                                uint32_t input_channels,
                                uint32_t output_channels,
                                uint32_t kernel);

int h3_gpu_weight_norm(h3_gpu *gpu, h3_gpu_tensor *output,
                       const h3_gpu_tensor *vector,
                       const h3_gpu_tensor *magnitude,
                       uint32_t outer, uint32_t inner);
int h3_gpu_add_scaled(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *left,
                      const h3_gpu_tensor *right, float left_scale,
                      float right_scale, uint32_t elements);
int h3_gpu_alias_free_snake(
                          h3_gpu *gpu, h3_gpu_tensor *output,
                          const h3_gpu_tensor *input,
                          const h3_gpu_tensor *alpha_log,
                          const h3_gpu_tensor *beta_log,
                          const h3_gpu_tensor *upsample_filter,
                          const h3_gpu_tensor *downsample_filter,
                          uint32_t batch, uint32_t length,
                          uint32_t channels);
int h3_gpu_snake1d(h3_gpu *gpu, h3_gpu_tensor *output,
                   const h3_gpu_tensor *input,
                   const h3_gpu_tensor *alpha, uint32_t batch,
                   uint32_t length, uint32_t channels);
int h3_gpu_audio_qkv_split(h3_gpu *gpu,
                       h3_gpu_tensor *query, h3_gpu_tensor *key,
                       h3_gpu_tensor *value, const h3_gpu_tensor *qkv,
                       const h3_gpu_tensor *q_bias,
                       const h3_gpu_tensor *k_bias,
                       const h3_gpu_tensor *v_bias, uint32_t batch,
                       uint32_t length, uint32_t heads,
                       uint32_t head_dim);
int h3_gpu_audio_attention_pool(h3_gpu *gpu,
                       h3_gpu_tensor *output,
                       const h3_gpu_tensor *attended, uint32_t batch,
                       uint32_t length, uint32_t heads,
                       uint32_t head_dim, uint32_t output_dim);
int h3_gpu_geglu(h3_gpu *gpu, h3_gpu_tensor *output,
                 const h3_gpu_tensor *gate,
                 const h3_gpu_tensor *linear, uint32_t elements);
int h3_gpu_clip(h3_gpu *gpu, h3_gpu_tensor *output,
                const h3_gpu_tensor *input, uint32_t elements,
                float minimum, float maximum);

/* Visual-VAE encoder tensors use channels-last [B,T,H,W,C] storage. Spatial
 * padding reflects pixels while temporal front padding is zero-filled. */
int h3_gpu_vae_encoder_pad(
                    h3_gpu *gpu, h3_gpu_tensor *output,
                    const h3_gpu_tensor *input, uint32_t batch,
                    uint32_t depth, uint32_t height, uint32_t width,
                    uint32_t channels, uint32_t depth_front,
                    uint32_t height_before, uint32_t height_after,
                    uint32_t width_before, uint32_t width_after);
// K7 inc 18: MPSGraph reference path (NDHWC f32, caller-padded, groups=1,
// OIDHW weight). No production caller routes here anymore — the visual
// encoder uses h3_gpu_conv3d_dense_f32 / h3_gpu_conv3d_thin_f32 /
// h3_gpu_linear. Kept as the probe's A/B baseline reference.
int h3_gpu_conv3d_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t input_channels, uint32_t output_channels,
                      uint32_t kernel_depth, uint32_t kernel_height,
                      uint32_t kernel_width, uint32_t stride_depth,
                      uint32_t stride_height, uint32_t stride_width);
// K7 inc 18: the visual encoder's f32 dense conv3d (simdgroup MMA
// implicit GEMM). NDHWC / caller-padded / groups=1 / stride / dilation
// contract; the weight is [c_out][tap][ci] (tap = kt*kh*kw, ci fastest)
// and c_in % 32 == 0 — the encoder permutes weights once at load.
// Dilation args: 0 means dense (1).
int h3_gpu_conv3d_dense_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t input_channels, uint32_t output_channels,
                      uint32_t kernel_depth, uint32_t kernel_height,
                      uint32_t kernel_width, uint32_t stride_depth,
                      uint32_t stride_height, uint32_t stride_width,
                      uint32_t dilation_depth, uint32_t dilation_height,
                      uint32_t dilation_width);
// K7 inc 18: thin-c_in f32 conv3d (the encoder's conv_in, c_in = 3).
// Same contract as h3_gpu_conv3d_dense_f32 but c_in <= 4 and the weight
// pre-packed [c_out][blk][8 taps][4 ci slots] (slot = tap_local*4 + ci,
// zeros in the tail) — the encoder packs once at load. K pads to
// ceil(kvol/8)*32 slots.
int h3_gpu_conv3d_thin_f32(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t input_channels, uint32_t output_channels,
                      uint32_t kernel_depth, uint32_t kernel_height,
                      uint32_t kernel_width, uint32_t stride_depth,
                      uint32_t stride_height, uint32_t stride_width,
                      uint32_t dilation_depth, uint32_t dilation_height,
                      uint32_t dilation_width);
// K7 inc 18: the LUP dense-conv3d route (routed). Contract mirrors the
// graph's h3_gpu_conv3d (NCDHW bf16, internal pad, bias mandatory,
// stride 1); groups must be 1. Wraps the validated NDHWC dense kernel
// with pad + layout + dtype transposes (weight permute per-call for
// now); c_in is ci-padded to 32 inside (zero tail), so shapes like
// conv_in's c=24 ride the same route.
int h3_gpu_conv3d_sandwich_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t b,
                      uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                      uint32_t c_out, uint32_t groups,
                      uint32_t kt, uint32_t kh, uint32_t kw,
                      uint32_t pt, uint32_t ph, uint32_t pw);
// K7 inc 18: LUP depthwise temporal conv3d (routed). NCDHW bf16,
// groups == c, kernel (kt,1,1), pad (pt,0,0), stride 1, bias mandatory;
// output shape == input shape.
int h3_gpu_conv3d_depthwise_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t b,
                      uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                      uint32_t kt, uint32_t pt);
int h3_gpu_vae_encoder_group_norm_silu(
                      h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t channels, uint32_t groups, float epsilon);

/* Experimental M5 Metal 4 paired FC1/SwiGLU plus direct FC2 path. Available
 * only when the tensor-ops mode is mlp (config tensor-ops-mode). */
int h3_gpu_mlp_nax_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                        h3_gpu_tensor *activated,
                        const h3_gpu_tensor *input,
                        const h3_gpu_tensor *fc1_weight,
                        const h3_gpu_tensor *fc2_weight, uint32_t rows,
                        uint32_t input_dim, uint32_t hidden_dim,
                        uint32_t output_dim);
/* Experimental M5 Metal 4 int8 MLP. Weights use one F32 scale per output
 * channel; activations are quantized dynamically with one F32 scale per row. */
int h3_gpu_quantize_weight_int8(h3_gpu *gpu, h3_gpu_tensor *output,
                                h3_gpu_tensor *scales,
                                const h3_gpu_tensor *input, uint32_t rows,
                                uint32_t columns);
int h3_gpu_linear_int8_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                            h3_gpu_tensor *quantized_input,
                            h3_gpu_tensor *input_scales,
                            const h3_gpu_tensor *input,
                            const h3_gpu_tensor *weight,
                            const h3_gpu_tensor *weight_scales,
                            uint32_t rows, uint32_t input_dim,
                            uint32_t output_dim,
                            int use_int8_cached_scales);
/* Consume SDPA's native [head,row,dimension] BF16 layout without a full
 * BF16 transpose, gathering directly into the projection's row-major int8. */
int h3_gpu_linear_int8_head_major_bf16(
                            h3_gpu *gpu, h3_gpu_tensor *output,
                            h3_gpu_tensor *quantized_input,
                            h3_gpu_tensor *input_scales,
                            const h3_gpu_tensor *input,
                            const h3_gpu_tensor *weight,
                            const h3_gpu_tensor *weight_scales,
                            uint32_t rows, uint32_t heads,
                            uint32_t head_dim, uint32_t output_dim);
int h3_gpu_mlp_int8_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                         h3_gpu_tensor *activated,
                         h3_gpu_tensor *quantized_activation,
                         h3_gpu_tensor *activation_scales,
                         const h3_gpu_tensor *input,
                         const h3_gpu_tensor *fc1_weight,
                         const h3_gpu_tensor *fc1_scales,
                         const h3_gpu_tensor *fc2_weight,
                         const h3_gpu_tensor *fc2_scales,
                         const h3_gpu_tensor *fc1_bf16,
                         const h3_gpu_tensor *fc2_bf16, uint32_t rows,
                         uint32_t input_dim, uint32_t hidden_dim,
                         uint32_t output_dim,
                         int use_int8_128t_quantizer,
                         int use_int8_fc1_known_k,
                         int use_int8_row_fc2,
                         int input_is_quantized);
int h3_gpu_gelu(h3_gpu *gpu, h3_gpu_tensor *output,
                const h3_gpu_tensor *input, uint32_t elements,
                int approximate);
int h3_gpu_vision_qkv_rope(
                     h3_gpu *gpu, h3_gpu_tensor *query,
                     h3_gpu_tensor *key, h3_gpu_tensor *value,
                     const h3_gpu_tensor *qkv,
                     const h3_gpu_tensor *rope_cos,
                     const h3_gpu_tensor *rope_sin, uint32_t sequence,
                     uint32_t heads, uint32_t head_dim,
                     uint32_t rope_half);
int h3_gpu_adaln_linear_bf16(
                      h3_gpu *gpu, h3_gpu_tensor *output,
                      h3_gpu_tensor *inverse,
                      const h3_gpu_tensor *input, size_t input_offset,
                      const h3_gpu_tensor *norm_weight,
                      const h3_gpu_tensor *modulation,
                      const h3_gpu_tensor *row_map,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t rows,
                      uint32_t width, uint32_t output_dim, uint32_t slots,
                      uint32_t shift_slot, uint32_t scale_slot,
                      float epsilon);
int h3_gpu_gate_adaln_bf16(
                     h3_gpu *gpu, h3_gpu_tensor *gated_residual,
                     h3_gpu_tensor *output,
                     const h3_gpu_tensor *residual,
                     const h3_gpu_tensor *branch,
                     const h3_gpu_tensor *norm_weight,
                     const h3_gpu_tensor *gate_modulation,
                     const h3_gpu_tensor *norm_modulation,
                     const h3_gpu_tensor *row_map, uint32_t rows,
                     uint32_t width, uint32_t slots, uint32_t gate_slot,
                     uint32_t shift_slot, uint32_t scale_slot,
                     float epsilon);
int h3_gpu_gate_adaln_quantize_int8(
                     h3_gpu *gpu, h3_gpu_tensor *gated_residual,
                     h3_gpu_tensor *quantized_output,
                     h3_gpu_tensor *quantized_scales,
                     const h3_gpu_tensor *residual,
                     const h3_gpu_tensor *branch,
                     const h3_gpu_tensor *norm_weight,
                     const h3_gpu_tensor *gate_modulation,
                     const h3_gpu_tensor *norm_modulation,
                     const h3_gpu_tensor *row_map, uint32_t rows,
                     uint32_t padded_rows, uint32_t width, uint32_t slots,
                     uint32_t gate_slot, uint32_t shift_slot,
                     uint32_t scale_slot, float epsilon);
int h3_gpu_grouped_qkv_linear_rope_int8(h3_gpu *gpu,
                                        h3_gpu_tensor *query,
                                        h3_gpu_tensor *key,
                                        h3_gpu_tensor *value,
                                        h3_gpu_tensor *quantized_input,
                                        h3_gpu_tensor *input_scales,
                                        const h3_gpu_tensor *input,
                                        const h3_gpu_tensor *weight,
                                        const h3_gpu_tensor *weight_scales,
                                        const h3_gpu_tensor *q_norm,
                                        const h3_gpu_tensor *k_norm,
                                        const h3_gpu_tensor *rope_cos,
                                        const h3_gpu_tensor *rope_sin,
                                        uint32_t rows, uint32_t input_dim,
                                        uint32_t heads, uint32_t head_dim,
                                        uint32_t rope_half, float epsilon,
                                        int input_is_quantized,
                                        int use_int8_fused_qkv_rope,
                                        int use_int8_vector_qkv_rms,
                                        int use_int8_cached_scales);
int h3_gpu_embedding(h3_gpu *gpu, h3_gpu_tensor *output,
                     const h3_gpu_tensor *weight,
                     const h3_gpu_tensor *token_ids, uint32_t tokens,
                     uint32_t vocab_size, uint32_t width);
int h3_gpu_head_rms_norm(h3_gpu *gpu, h3_gpu_tensor *tensor,
                         const h3_gpu_tensor *weight,
                         uint32_t sequence, uint32_t heads,
                         uint32_t head_dim, float epsilon);
int h3_gpu_rope_text(h3_gpu *gpu, h3_gpu_tensor *query,
                     h3_gpu_tensor *key,
                     const h3_gpu_tensor *rope_cos_f32,
                     const h3_gpu_tensor *rope_sin_f32,
                     uint32_t sequence, uint32_t query_heads,
                     uint32_t kv_heads, uint32_t head_dim);
/* Causal grouped-query attention, custom kernel only (K7 inc 14):
 * bf16 only — the env-gated MPSGraph A/B hatch (H3_MPS_GQA) is gone.
 * query/output are [sequence, query_heads, head_dim], key/value are
 * [sequence, kv_heads, head_dim]; query_heads % kv_heads == 0 and
 * head_dim <= 128. */
int h3_gpu_gqa_causal(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *query,
                      const h3_gpu_tensor *key,
                      const h3_gpu_tensor *value,
                      uint32_t sequence, uint32_t query_heads,
                      uint32_t kv_heads, uint32_t head_dim,
                      float scale);
int h3_gpu_sub(h3_gpu *gpu, h3_gpu_tensor *output,
               const h3_gpu_tensor *left, const h3_gpu_tensor *right,
               uint32_t elements);
int h3_gpu_token_pool(h3_gpu *gpu, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      size_t input_offset,
                      h3_gpu_tensor *original,
                      size_t original_offset,
                      h3_gpu_tensor *baseline,
                      size_t baseline_offset,
                      const h3_gpu_tensor *baseline_indices,
                      const h3_gpu_tensor *pairs, uint32_t input_rows,
                      uint32_t rows, uint32_t baseline_rows,
                      uint32_t width);
int h3_gpu_token_pool_adaln(
                           h3_gpu *gpu, h3_gpu_tensor *residual,
                           h3_gpu_tensor *output,
                           const h3_gpu_tensor *input, size_t input_offset,
                           h3_gpu_tensor *original, size_t original_offset,
                           h3_gpu_tensor *baseline, size_t baseline_offset,
                           const h3_gpu_tensor *baseline_indices,
                           const h3_gpu_tensor *pairs,
                           const h3_gpu_tensor *norm_weight,
                           const h3_gpu_tensor *modulation,
                           const h3_gpu_tensor *row_map,
                           uint32_t input_rows, uint32_t rows,
                           uint32_t baseline_rows, uint32_t width,
                           uint32_t slots, uint32_t shift_slot,
                           uint32_t scale_slot, float epsilon);
int h3_gpu_token_expand_delta(
                           h3_gpu *gpu, h3_gpu_tensor *output,
                           const h3_gpu_tensor *original,
                           size_t original_offset,
                           const h3_gpu_tensor *reduced,
                           const h3_gpu_tensor *baseline,
                           size_t baseline_offset,
                           const h3_gpu_tensor *baseline_indices,
                           const h3_gpu_tensor *parents, uint32_t rows,
                           uint32_t reduced_rows, uint32_t baseline_rows,
                           uint32_t width,
                           uint32_t exact_prefix_rows,
                           float update_scale);
int h3_gpu_token_expand_adaln(
                           h3_gpu *gpu, h3_gpu_tensor *residual,
                           h3_gpu_tensor *output,
                           const h3_gpu_tensor *original,
                           size_t original_offset,
                           const h3_gpu_tensor *reduced,
                           const h3_gpu_tensor *baseline,
                           size_t baseline_offset,
                           const h3_gpu_tensor *baseline_indices,
                           const h3_gpu_tensor *parents,
                           const h3_gpu_tensor *norm_weight,
                           const h3_gpu_tensor *modulation,
                           const h3_gpu_tensor *row_map,
                           uint32_t rows, uint32_t reduced_rows,
                           uint32_t baseline_rows, uint32_t width,
                           uint32_t exact_prefix_rows, float update_scale,
                           uint32_t slots, uint32_t shift_slot,
                           uint32_t scale_slot, float epsilon);
/* Apply one Euler step to an F32 sample range from BF16 velocity caches:
 * sample += delta * (last + ratio * (last - previous)). */
int h3_gpu_euler(h3_gpu *gpu, h3_gpu_tensor *sample,
                 size_t sample_offset, const h3_gpu_tensor *last,
                 const h3_gpu_tensor *previous, uint32_t elements,
                 float delta, float ratio);
int h3_gpu_silu_mul(h3_gpu *gpu, h3_gpu_tensor *output,
                    const h3_gpu_tensor *gate,
                    const h3_gpu_tensor *up, uint32_t elements);

int h3_gpu_standardize(h3_gpu *gpu, h3_gpu_tensor *output,
                    const h3_gpu_tensor *input,
                    const h3_gpu_tensor *mean, const h3_gpu_tensor *std,
                    uint32_t elements, uint32_t feature_dim, uint32_t inner_dim);
int h3_gpu_unstandardize(h3_gpu *gpu, h3_gpu_tensor *output,
                    const h3_gpu_tensor *input,
                    const h3_gpu_tensor *mean, const h3_gpu_tensor *std,
                    uint32_t elements, uint32_t feature_dim, uint32_t inner_dim);

int h3_gpu_linear_scale_64_f16(h3_gpu *gpu, h3_gpu_tensor *output,
                    const h3_gpu_tensor *input,
                    const h3_gpu_tensor *weight,
                    const h3_gpu_tensor *bias, uint32_t rows,
                    uint32_t input_dim, uint32_t output_dim);

int h3_gpu_mlp_scale_256_f16(h3_gpu *gpu, h3_gpu_tensor *output, const h3_gpu_tensor *input,
                    const h3_gpu_tensor *fc1_weight, const h3_gpu_tensor *fc2_weight,
                    uint32_t rows, uint32_t input_dim, uint32_t hidden_dim, uint32_t output_dim);

/* inout += scale * (lora_b @ lora_a), computed by the h3_lora_merge_*
 * kernel family: same-dtype merges ride h3_lora_merge_<dtype>, cross-dtype
 * merges (lora operands in a different dtype than the base) ride
 * h3_lora_merge_<inout>_from_<lora>. The dot widens to f32 and the
 * result rounds once on store. The scale is the LoRA application
 * strength (1.0 = full merge), quantized to 1/1024 steps. A zero scale
 * is a no-op that returns 1; a negative or NaN scale fails. */
int h3_gpu_lora(h3_gpu *gpu, h3_gpu_tensor *inout,
                    const h3_gpu_tensor *lora_b, const h3_gpu_tensor *lora_a,
                    uint32_t output_dim, uint32_t rank, uint32_t input_dim,
                    float scale);

/* Bilinear resize, custom kernel only (K7 inc 12): the output must
 * share the input's dtype — the old cross-dtype MPSGraph fallback is
 * gone and a mismatch is rejected. */
int h3_gpu_interpolate(h3_gpu *gpu, h3_gpu_tensor *output, const h3_gpu_tensor *input,
                    uint32_t c, uint32_t h, uint32_t w, uint32_t h_out, uint32_t w_out);

/* Group norm, custom kernel only (K7 inc 12): all operands plus the
 * output must share one dtype — the old cross-dtype MPSGraph fallback
 * is gone and a mismatch is rejected. */
int h3_gpu_group_norm(h3_gpu *gpu, h3_gpu_tensor *output, h3_gpu_tensor *input,
                    const h3_gpu_tensor *weight, const h3_gpu_tensor *bias,
                    uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                    uint32_t groups);

/* K7 inc 18: MPSGraph reference path (NCDHW bf16, internal pad, bias
 * mandatory, stride 1). No production caller routes here anymore — LUP
 * uses h3_gpu_conv3d_sandwich_bf16 / h3_gpu_conv3d_depthwise_bf16.
 * Kept as the probe's A/B baseline reference. */
int h3_gpu_conv3d(h3_gpu *gpu, h3_gpu_tensor *output, const h3_gpu_tensor *input,
                    const h3_gpu_tensor *weight, const h3_gpu_tensor *bias,
                    uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                    uint32_t c_out, uint32_t groups,
                    uint32_t kernel_t, uint32_t kernel_h, uint32_t kernel_w,
                    uint32_t pad_t, uint32_t pad_h, uint32_t pad_w);

/* Modulation out = in * (1 + scale) + shift, custom kernel only
 * (K7 inc 13): output, input, and embed must share one dtype — the
 * old cross-dtype MPSGraph fallback is gone and a mismatch is
 * rejected. */
int h3_gpu_scale_embed(h3_gpu *gpu, h3_gpu_tensor *output, h3_gpu_tensor *input, const h3_gpu_tensor *embed,
                    uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w);

/* Clamp-to-edge temporal pad, custom kernel only (K7 inc 13):
 * same-dtype contract as h3_gpu_scale_embed. */
int h3_gpu_temporal_pad(h3_gpu *gpu, h3_gpu_tensor *output, const h3_gpu_tensor *input,
                    uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                    uint32_t overlap);

/* Temporal gather slice, custom kernel only (K7 inc 13): same-dtype
 * contract as h3_gpu_scale_embed. */
int h3_gpu_temporal_slice(h3_gpu *opaque, h3_gpu_tensor *output, const h3_gpu_tensor *input,
                    uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                    uint32_t start, uint32_t end);

int h3_gpu_temporal_blend(h3_gpu *gpu, h3_gpu_tensor *inout, const h3_gpu_tensor *chunk,
                    uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                    uint32_t t_chunk,
                    uint32_t overlap_start, uint32_t overlap_end,
                    uint32_t offset);

/* ------------------------------------------------------------------ */
/* Veda learned sparse attention                                       */

/* One predictor's Veda attention on one packed layout: the uploaded
 * projections, one table set per tile shape the chosen plan uses, and each
 * layer's head groups. The GPU must outlive the pass. Owned by the
 * caller. */
typedef struct h3_veda_gpu_pass h3_veda_gpu_pass;

h3_veda_gpu_pass *h3_veda_gpu_pass_create(
    h3_gpu *gpu, const h3_veda_predictor *predictor,
    const h3_layout *layout, double sparsity, double reference_sparsity,
    char *error, size_t error_size);
void h3_veda_gpu_pass_free(h3_veda_gpu_pass *pass);

/* Block `layer`'s Veda attention of [rows, heads, 128] query, key and
 * value in the packed order, into [rows, heads * 128] output in the packed
 * order. The head dimension is 128, the predictor's; query, key and value
 * must share one of FP32, FP16 or BF16, and the output may be any of the
 * three (the gather/scatter kernels convert). */
int h3_veda_gpu_pass_attend(h3_veda_gpu_pass *pass, h3_gpu *gpu,
                            h3_gpu_tensor *output,
                            const h3_gpu_tensor *query,
                            const h3_gpu_tensor *key,
                            const h3_gpu_tensor *value, uint32_t rows,
                            uint32_t heads, uint32_t layer);

/* How many video tiles the query tiles of the attends so far kept, in
 * total over their heads; valid once h3_gpu_submit() has waited. Zeroed
 * when the pass is created and by h3_veda_gpu_pass_reset_kept(). */
int h3_veda_gpu_pass_read_kept(h3_veda_gpu_pass *pass, uint32_t *kept);
/* As h3_veda_gpu_pass_read_kept, with the slots the selects of the attends
 * so far could have kept filled: kept / possible is the kept fraction. */
int h3_veda_gpu_pass_read_kept_slots(h3_veda_gpu_pass *pass, uint32_t *kept,
                                     uint64_t *possible);
/* Only with no GPU work in flight, as right after h3_gpu_submit(). */
void h3_veda_gpu_pass_reset_kept(h3_veda_gpu_pass *pass);
/* The plan the pass tiles its layout with, its exact flag, and the grid it
 * was chosen for. The pointers stay valid until h3_veda_gpu_pass_free. */
const char *h3_veda_gpu_pass_plan_name(const h3_veda_gpu_pass *pass);
int h3_veda_gpu_pass_plan_exact(const h3_veda_gpu_pass *pass);
void h3_veda_gpu_pass_plan_grid(const h3_veda_gpu_pass *pass,
                                uint32_t grid[3]);
/* Whether the pass attends on the matrix units (FP16 gathered copies and
 * h3_attention_sparse_128_mpp) rather than the scalar FP32 kernel. */
int h3_veda_gpu_pass_uses_mpp(const h3_veda_gpu_pass *pass);
/* Debug: copy the route counts of the last attend to the host. */
int h3_veda_gpu_pass_debug_counts(h3_veda_gpu_pass *pass, uint32_t *counts,
                                  size_t count);

/* ------------------------------------------------------------------ */
/* Sol-Attn block-sparse attention                                     */

/* One Sol-Attn pass over one packed layout: the uniform blocks of 64 and
 * their sinks, and the scratch every block and layer routes and attends in.
 * The routing recomputes from the queries and keys of each attend, so one
 * pass serves every layer and step. The GPU must outlive the pass. Owned by
 * the caller. */
typedef struct h3_sol_gpu_pass h3_sol_gpu_pass;

h3_sol_gpu_pass *h3_sol_gpu_pass_create(h3_gpu *gpu,
                                        const h3_layout *layout, float tau,
                                        uint32_t heads, char *error,
                                        size_t error_size);
void h3_sol_gpu_pass_free(h3_sol_gpu_pass *pass);

/* The Sol-Attn attention of [rows, heads, 128] query, key and value in the
 * packed order, into [rows, heads * 128] output in the packed order. Query,
 * key and value must share one of FP32, FP16 or BF16, and the output may be
 * any of the three. */
int h3_sol_gpu_pass_attend(h3_sol_gpu_pass *pass, h3_gpu *gpu,
                           h3_gpu_tensor *output,
                           const h3_gpu_tensor *query,
                           const h3_gpu_tensor *key,
                           const h3_gpu_tensor *value, uint32_t rows,
                           uint32_t heads);

/* How many (head, query block, key block) triples the routes of the attends
 * so far marked exact, over the slots those attends had; valid once
 * h3_gpu_submit() has waited. Zeroed when the pass is created and by
 * h3_sol_gpu_pass_reset(). Counted per head on the device, so a whole
 * render's routes cannot overflow the counter. */
int h3_sol_gpu_pass_read_routed(h3_sol_gpu_pass *pass, uint64_t *routed,
                                uint64_t *slots);
/* Only with no GPU work in flight, as right after h3_gpu_submit(). */
void h3_sol_gpu_pass_reset(h3_sol_gpu_pass *pass);
/* The routing threshold the pass routes with. */
float h3_sol_gpu_pass_tau(const h3_sol_gpu_pass *pass);

#endif
