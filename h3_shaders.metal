// Kernel naming convention: the dtype goes last.
//   h3_<op>_<modifiers>_<dtype>          single dtype
//   h3_<op>_<modifiers>_<src>_to_<dst>   two-dtype cast, output last
//                                         (matches h3_cast_f32_to_bf16)
//   h3_<op>_<modifiers>_<dtype>_emu      one dtype's semantics computed
//                                         through f32 (h3_linear_m32n256_
//                                         bf16_emu widens bf16 and runs
//                                         hardware f32 MMAs — Apple7 has
//                                         no bf16 matrix unit; native
//                                         bfloat MMA is family >= 9).
//                                         "emu" marks the semantics,
//                                         not the math: f32 MMA is
//                                         hardware. Native-bf16 kernels
//                                         take plain _bf16. The sdpa
//                                         flash family's older
//                                         emu-as-modifier names
//                                         (h3_sdpa_flash_emu_direct_bf16)
//                                         are grandfathered.
// Modifiers (tiled, nax, r128, morton, rows, groups, scalar, direct,
// staged, exact_simd, impl, ...) sit between the op and the
// dtype. Template type aliases (the `_t` suffix) are internal and
// exempt; host-visible names are what h3_gpu_pipeline looks up.
#include <metal_stdlib>
#ifdef H3_METAL_HAS_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
#ifdef H3_METAL_HAS_TENSOR
using namespace mpp::tensor_ops;
#endif

// ---------------------------------------------------------------------
// Shader library layout: this file is the compile manifest. The kernel
// sources live in shaders/ as focused, named parts; the include order
// below is the declaration order, so a part may use helpers from any
// part above it. #if/#endif regions never span an include boundary, so
// each part is preprocessor-self-contained. The runtime resolves these
// includes relative to the executable's directory, so build/ and
// build/tests/ symlink shaders/ (see the Makefile). Edit the parts,
// not this file -- except to register a new part here, in order.
// ---------------------------------------------------------------------
#include "shaders/convert.metal"
#include "shaders/args.metal"
#include "shaders/mma.metal"
#include "shaders/linear_tile.metal"
#include "shaders/conv3d.metal"
#include "shaders/sdpa.metal"
#include "shaders/quantize.metal"
#include "shaders/nax.metal"
#include "shaders/random.metal"
#include "shaders/cast.metal"
#include "shaders/patch.metal"
#include "shaders/embedding.metal"
#include "shaders/norm.metal"
#include "shaders/activation.metal"
#include "shaders/scale.metal"
#include "shaders/linear.metal"
#include "shaders/rope.metal"
#include "shaders/modulation.metal"
#include "shaders/gqa.metal"
#include "shaders/token.metal"
#include "shaders/euler.metal"
#include "shaders/conv1d.metal"
#include "shaders/audio.metal"
#include "shaders/video_encoder.metal"
#include "shaders/lup.metal"
#include "shaders/lora.metal"
#include "shaders/veda.metal"
#include "shaders/sol.metal"
#include "shaders/tensor_attn.metal"

// K1 research: cache-bust probe edit

// K1 research: prefetch variant cache-bust 2

// K1 research: unroll-2 cache-bust 3
// K7 inc 27: dense conv1d tap-outer kernels landed (cache-bust 4).
// K7 caps: family ceilings removed from the MMA/conv guards (cache-bust 5).
// K7 inc 29: conv1d small-c tiles landed (cache-bust 6); TM=2 position
// blocking rework (cache-bust 7 — same-function body change, stale
// MTLCompilerService entries must not survive). K7 inc 30: busts 13-18
// across the stage-5 iteration (ci-masked tile, tap-pair tile, the
// TileM=512 exploration that hit the 448-thread register-file ceiling);
// the shipped tap-pair m256/m128 bodies are unchanged since bust 18.
// K7 inc 31: cin1k7 encoder_in tile + tap-major pack kernel landed.
// Busts 19-23 were the schedule experiments (tap-major tile, NOFMA
// ablation, position-major, position-pair interleave); 24 is the
// cin1k7 final body. 25: the small-c kernels renamed to their geometry
// (h3_conv1d_c{8,16}_f32) — new kernel names in the library, the
// compiler service serves stale libraries across processes even for
// fresh names, so every distinct body gets a fresh bust value.
// 26: the quad-tap n8 research tile landed (h3_conv1d_tappair_n8_m256,
// new kernel + the trailing ksize_pad field in conv1d_dense_args).
// 27: the n8 route — pack_gemm gained a ksize_pad zero-fill (the c8
// pack is now align4-tap padded), conv->dense grew the c8 disjunct.
// 28: K4a — the fused FC1+SwiGLU tiles landed (h3_linear_swiglu_m32n256
// _bf16 / _bf16_emu, new kernel names + linear_swiglu_args).
// 29: K4a-2 — the fused FC1+SwiGLU f16 scale-256 tile landed
// (h3_linear_swiglu_scale256_m32n256_f16, new kernel name).
// 30: K4b — the fused QKV+norm+RoPE tile landed
// (h3_qkv_rope_fused_m32n256_bf16 / _bf16_emu, new kernel names +
// qkv_rope_fused_args).
// 31: K4b perf diagnosis — temporary, experimental fused-emu bodies
// (job-loop gutted / epilogue removed / signature reduced). NOTE: the
// library cache is keyed by this top-level manifest string and does NOT
// re-hash the included shaders, so every distinct body edited under one
// bust collides — each experiment below actually re-ran the FIRST bust-31
// body. Superseded by 32.
// 32: K4b — restored the original fused emu/native bodies (byte-exact)
// after the diagnosis above; fresh compile of the real epilogue.
// 33: K4b perf diagnosis — fused emu epilogue removed behind a
// never-taken dead-store guard. Invalid: the compiler sank the whole
// K loop into the guard's branch, so the "K-loop-only" run measured
// 5.75 ms (prologue only). Lesson: a gutted experiment must keep the
// gutted computation's result unconditionally live.
// 34: K4b — restored the verified byte-exact fused bodies (bust 32)
// after the diagnosis. A valid K-loop-only probe (unconditional store
// of every accumulator) measured 59.1 gpu ms vs the linear tile's
// 58.5: no K-loop regression — the fused epilogue is the cost.
// 35: K4b geometry redesign — fused emu twin rewritten warp-local:
// FM=1/FN=16, 4 row-groups x 2 col-groups so each simdgroup owns one
// full 128-dim section (simdgroup-local RMS, simdgroup_barrier only,
// lane-parallel chains). Same m32n256 tile; host/gate/memory unchanged.
// Native twin still the old geometry until the emu measurement lands.
// 36: K4b redesign diagnosis — warp-local epilogue gutted (K-loop-only,
// unconditional accumulator store): 125.85 gpu ms vs the old geometry's
// 59.13 (linear 58.45). The epilogue is free; FM=1/FN=16 costs 2.15x
// the K-loop (4x less weight reuse). Redesign rejected by measurement.
// 37: K4b pinned — verified fused bodies restored (byte-identical to
// bust 32). Warp-local sections and efficient MMA reuse are mutually
// exclusive in m32n256, and the fusion ceiling was <=1.3% regardless,
// so dev_disable_fused_qkv_rope now defaults true: production keeps
// the 2-dispatch split; the fused kernel stays reachable by knob.
// 38: K7 inc 36 — the D=64 vision-tower flash kernel landed
// (h3_sdpa_flash_d64_staged8_emu_bf16, the d72 clone minus its tail;
// new kernel name under one manifest string, so the stale-library
// collision above demands the bust).
// 39: GQA causal attention deterministic — missing threadgroup barrier
// between the max-reduction read and the sum-reduction reuse of
// reductions[] (both bf16 native and bf16_emu kernels). Rows with
// key_count >= 33 (query_row >= 32) raced; text-encoder conditioning
// came out different across runs.
// 40: K2 inc 2 — encoder pad kernel re-gridded to one threadgroup per
// output row with contiguous interior copies (kernel body rewrite under
// the same name; bit-exact values, stale library must not survive).
// 41: K2 inc 2 — encoder group-norm kernel hoists the fixed-channel
// spatial indexing out of all three passes (same accumulation order,
// bit-exact; generic fallback retained).
// 42: Package B1 — bf16 reference-VAE encoder route: bf16-emu twins of
// the conv3d dense/thin MMA tiles, the encoder pad + group-norm+silu,
// and the scaled add (new kernel names; the library cache must not
// serve the f32-only set). f32 math, bf16 I/O.
// 43: Package B4 — native bf16 encoder twins for family 9+ (the
// reference-VAE encoder route on apple9+): _bf16 siblings of the conv3d
// dense/thin MMA tiles (hardware bfloat MMA, fp32 accumulate) and of the
// encoder pad + group-norm+silu + scaled add (bfloat I/O, hardware
// conversions, identical f32 math). New kernel names; the library cache
// must not serve the family 7-8 emu-only set.
// 44: Package 4 — bf16 decoder route: bf16-emu + native twins of the
// decoder's per-column scaled residual add (scale_add) and the fused
// video QK-norm/RoPE split (video_qkv_rope; rope tables stay f32). New
// kernel names; the library cache must not serve the f32-only set.
#define H3_K1_THIN_RIPPED 44
