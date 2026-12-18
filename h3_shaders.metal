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
#include "shaders/linear_tiled.metal"
#include "shaders/cast.metal"
#include "shaders/random.metal"
#include "shaders/activation.metal"
#include "shaders/temporal.metal"
#include "shaders/patch.metal"
#include "shaders/linear.metal"
#include "shaders/mma.metal"
#include "shaders/tiles_f16.metal"
#include "shaders/tiles_bf16.metal"
#include "shaders/tiles_bf16_emu.metal"
#include "shaders/conv_sandwich.metal"
#include "shaders/sdpa.metal"
#include "shaders/norm_rope_f32.metal"
#include "shaders/conv_audio_f32.metal"
#include "shaders/nax.metal"
#include "shaders/norm_bf16.metal"
#include "shaders/gelu_bf16.metal"
#include "shaders/rope_adaln_bf16.metal"
#include "shaders/gate_bf16.metal"
#include "shaders/qkv_rope_bf16.metal"
#include "shaders/swiglu_scale_bf16.metal"
#include "shaders/embed_rope_bf16.metal"
#include "shaders/gqa_bf16.metal"
#include "shaders/token_bf16.metal"
#include "shaders/euler_f16.metal"
#include "shaders/veda.metal"
#include "shaders/sol.metal"
#include "shaders/tensor_attn.metal"
