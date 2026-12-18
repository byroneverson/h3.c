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

inline float h3_bf16_to_f32(ushort value) {
    return as_type<float>(uint(value) << 16);
}

inline ushort h3_f32_to_bf16(float value) {
    uint bits = as_type<uint>(value);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return ushort(bits >> 16);
}

inline float4 h3_bf16x4_to_f32(ushort4 value) {
    return as_type<float4>(uint4(value) << 16);
}

inline ushort4 h3_f32x4_to_bf16(float4 value) {
    uint4 bits = as_type<uint4>(value);
    bits += uint4(0x7fffu) + ((bits >> 16) & uint4(1u));
    return ushort4(bits >> 16);
}

inline half h3_bf16_to_f16(ushort value) {
    return half(as_type<float>(uint(value) << 16));
}

inline ushort h3_f16_to_bf16(half value) {
    uint bits = as_type<uint>(float(value));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return ushort(bits >> 16);
}

struct linear_args {
    uint rows;
    uint input_dim;
    uint output_dim;
    uint has_bias;
};

struct int8_quant_args {
    uint rows;
    uint columns;
    float clip;
};

struct int8_head_major_quant_args {
    uint rows;
    uint padded_rows;
    uint heads;
    uint head_dim;
    float clip;
};

struct int8_group_quant_args {
    uint rows;
    uint columns;
    uint group_size;
    uint groups;
};

// K7 inc 18: native conv3d. NDHWC input (caller-padded), weight in
// [c_in][kt][kh][kw][c_out] (co-fastest so the c_out register strip
// coalesces), groups=1, stride sd/sh/sw. c_out must be a multiple of the
// kernel's register strip (8).
struct conv3d_args {
    uint batch;
    uint depth_in, height_in, width_in;
    uint depth_out, height_out, width_out;
    uint c_in, c_out;
    uint kt, kh, kw;
    uint sd, sh, sw;
    uint has_bias;
    uint dd, dh, dw;   // dilation (1 = dense; entry normalizes 0 -> 1)
};

kernel void h3_linear_tiled_f32(device const float *input [[buffer(0)]],
                                device const float *weight [[buffer(1)]],
                                device const float *bias [[buffer(2)]],
                                device float *output [[buffer(3)]],
                                constant linear_args &args [[buffer(4)]],
                                uint2 tid [[thread_position_in_threadgroup]],
                                uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float input_tile[16][16];
    threadgroup float weight_tile[16][16];
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    float sum = args.has_bias && column < args.output_dim ?
        bias[column] : 0.0f;
    uint tile_count = (args.input_dim + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        input_tile[tid.y][tid.x] =
            row < args.rows && input_k < args.input_dim ?
            input[row * args.input_dim + input_k] : 0.0f;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.input_dim ?
            weight[column * args.input_dim + weight_k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++)
            sum = fma(input_tile[tid.y][k], weight_tile[k][tid.x], sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim)
        output[row * args.output_dim + column] = sum;
}

kernel void h3_linear_tiled_f32_to_bf16(
                                device const float *input [[buffer(0)]],
                                device const float *weight [[buffer(1)]],
                                device const float *bias [[buffer(2)]],
                                device ushort *output [[buffer(3)]],
                                constant linear_args &args [[buffer(4)]],
                                uint2 tid [[thread_position_in_threadgroup]],
                                uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float input_tile[16][16];
    threadgroup float weight_tile[16][16];
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    float sum = args.has_bias && column < args.output_dim ?
        bias[column] : 0.0f;
    uint tile_count = (args.input_dim + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        input_tile[tid.y][tid.x] =
            row < args.rows && input_k < args.input_dim ?
            input[row * args.input_dim + input_k] : 0.0f;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.input_dim ?
            weight[column * args.input_dim + weight_k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++)
            sum = fma(input_tile[tid.y][k], weight_tile[k][tid.x], sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim)
        output[row * args.output_dim + column] = h3_f32_to_bf16(sum);
}

kernel void h3_linear_tiled_map_f32_to_bf16(
                                device const float *input [[buffer(0)]],
                                device const float *weight [[buffer(1)]],
                                device const float *bias [[buffer(2)]],
                                device ushort *output [[buffer(3)]],
                                constant linear_args &args [[buffer(4)]],
                                device const uint *row_map [[buffer(5)]],
                                uint2 tid [[thread_position_in_threadgroup]],
                                uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float input_tile[16][16];
    threadgroup float weight_tile[16][16];
    threadgroup uint output_rows[16];
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    if (tid.x == 0)
        output_rows[tid.y] = row < args.rows ? row_map[row] : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = args.has_bias && column < args.output_dim ?
        bias[column] : 0.0f;
    uint tile_count = (args.input_dim + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        input_tile[tid.y][tid.x] =
            row < args.rows && input_k < args.input_dim ?
            input[row * args.input_dim + input_k] : 0.0f;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.input_dim ?
            weight[column * args.input_dim + weight_k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++)
            sum = fma(input_tile[tid.y][k], weight_tile[k][tid.x], sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim)
        output[output_rows[tid.y] * args.output_dim + column] =
            h3_f32_to_bf16(sum);
}

kernel void h3_cast_f32_to_bf16(device const float *input [[buffer(0)]],
                                device ushort *output [[buffer(1)]],
                                constant uint &count [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid < count) output[gid] = h3_f32_to_bf16(input[gid]);
}

kernel void h3_cast_bf16_to_f32(device const ushort *input [[buffer(0)]],
                                device float *output [[buffer(1)]],
                                constant uint &count [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid < count) output[gid] = h3_bf16_to_f32(input[gid]);
}

kernel void h3_cast_f32_to_f16(device const float *input [[buffer(0)]],
                                device half *output [[buffer(1)]],
                                constant uint &count [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid < count) output[gid] = half(input[gid]);
}

kernel void h3_cast_f16_to_f32(device const half *input [[buffer(0)]],
                                device float *output [[buffer(1)]],
                                constant uint &count [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid < count) output[gid] = float(input[gid]);
}

kernel void h3_cast_bf16_to_f16(device const ushort *input [[buffer(0)]],
                                device half *output [[buffer(1)]],
                                constant uint &count [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid < count) output[gid] = h3_bf16_to_f16(input[gid]);
}

kernel void h3_cast_f16_to_bf16(device const half *input [[buffer(0)]],
                                device ushort *output [[buffer(1)]],
                                constant uint &count [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid < count) output[gid] = h3_f16_to_bf16(input[gid]);
}

#define PHILOX_W32_M0 0xD2511F53u
#define PHILOX_W32_M1 0xCD9E8D57u
#define PHILOX_KEY_A0 0x9E3779B9u
#define PHILOX_KEY_A1 0xBB67AE85u

// Correct structural 1-round mix matching Philox spec
static inline void philox_single_round(thread uint4& v, thread uint2& k) {
    uint hi0 = mulhi(v.x, PHILOX_W32_M0);
    uint lo0 = v.x * PHILOX_W32_M0;
    uint hi1 = mulhi(v.z, PHILOX_W32_M1);
    uint lo1 = v.z * PHILOX_W32_M1;
    v.x = hi1 ^ v.y ^ k.x;
    v.y = lo1;
    v.z = hi0 ^ v.w ^ k.y;
    v.w = lo0;
}

// 10-round Philox generator: seed maps to key, coordinate maps to counter
static inline uint4 mps_philox4x32(uint4 counter, uint2 key) {
    for (int i = 0; i < 10; ++i) {
        philox_single_round(counter, key);
        if (i < 9) {
            key.x += PHILOX_KEY_A0;
            key.y += PHILOX_KEY_A1;
        }
    }
    return counter;
}

// Exact PyTorch/cuRAND mapping from 32-bit int to (0, 1] uniform float
static inline float uint_to_uniform_float(uint32_t bits) {
    // 2.3283064e-10f is 1.0 / 2^32. Adding the half-lsb offset prevents 0.0f
    return (float)bits * 2.3283064e-10f + 1.1641532e-10f;
}

// Exact rational approximation math for PyTorch's inverse error function (erfinv)
inline float mps_erfinv(float x) {
    float w, p;
    w = -log((1.0f - x) * (1.0f + x));
    if (w < 5.000000f) {
        w = w - 2.500000f;
        p = 2.81022636e-08f;
        p = 3.43273939e-07f + p * w;
        p = -3.5233877e-06f + p * w;
        p = -4.39150654e-05f + p * w;
        p = 0.00021858087f + p * w;
        p = -0.00125372503f + p * w;
        p = -0.00417768164f + p * w;
        p = 0.246484658f + p * w;
        p = 1.50140941f + p * w;
    } else {
        w = sqrt(w) - 3.000000f;
        p = -0.000200214257f;
        p = 0.000100950558f + p * w;
        p = 0.00134934322f + p * w;
        p = -0.00367342844f + p * w;
        p = 0.00573950773f + p * w;
        p = -0.0076224613f + p * w;
        p = 0.00943887047f + p * w;
        p = 1.00167406f + p * w;
        p = 2.83297682f + p * w;
    }
    return p * x;
}

// Maps a uniform distribution float (0, 1) to standard normal Gaussian distribution via ICDF
inline float uniform_to_normal_icdf(float u) {
    // Transform from (0,1) into the (-1, 1) erfinv input domain space
    return M_SQRT2_F * mps_erfinv(2.0f * u - 1.0f);
}

kernel void h3_randn_f32(device float* inout            [[buffer(0)]],
                         constant uint& count           [[buffer(1)]],
                         constant uint64_t& seed        [[buffer(2)]],
                         constant uint64_t& seed_offset [[buffer(3)]],
                         constant float& amount         [[buffer(4)]],
                         uint gid                       [[thread_position_in_grid]]) {

    // Each thread natively computes 2 values using the twin properties of Box-Muller
    uint target_idx = gid * 4;
    if (target_idx >= count) return;
    // Separate lower and upper 32 bits of global sequential tracking
    ulong total_offset = seed_offset + (ulong)gid;
    uint4 counter;
    counter.x = (uint)(total_offset & 0xFFFFFFFFu);
    counter.y = (uint)(total_offset >> 32);
    counter.z = 0; // Can be assigned a secondary subsequence if necessary
    counter.w = 0;
    uint2 key;
    key.x = (uint)(seed & 0xFFFFFFFFu);
    key.y = (uint)(seed >> 32);
    // Grab 4 pseudorandom unsigned integers
    uint4 rand_bytes = mps_philox4x32(counter, key);
    // Compute and blend 4 consecutive elements into memory layout
    float outputs[4] = {
        uniform_to_normal_icdf(uint_to_uniform_float(rand_bytes.x)),
        uniform_to_normal_icdf(uint_to_uniform_float(rand_bytes.y)),
        uniform_to_normal_icdf(uint_to_uniform_float(rand_bytes.z)),
        uniform_to_normal_icdf(uint_to_uniform_float(rand_bytes.w))
    };
    // Blend
    for (int i = 0; i < 4; i++) {
        if (target_idx + i < count) {
            inout[target_idx + i] = ((1.0f - amount) * inout[target_idx + i]) + (amount * outputs[i]);
        }
    }
}

kernel void h3_silu_f32(device const float *input [[buffer(0)]],
                        device float *output [[buffer(1)]],
                        constant uint &count [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    float value = input[gid];
    output[gid] = value / (1.0f + exp(-value));
}

/* The bf16 pair pattern (docs/bf16-native.md): _bf16 is the native
 * form — real MSL bfloat storage with hardware conversions, compiled
 * for family 9+ — and _bf16_emu is the ushort/f32-widened sibling for
 * families 7-8. Internal math stays f32 where the op is exp/accum
 * style; the casts themselves are the native bfloat conversions. */
kernel void h3_silu_bf16(device const bfloat *input [[buffer(0)]],
                         device bfloat *output [[buffer(1)]],
                         constant uint &count [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    float value = float(input[gid]);
    output[gid] = bfloat(value / (1.0f + exp(-value)));
}

kernel void h3_silu_bf16_emu(device const ushort *input [[buffer(0)]],
                             device ushort *output [[buffer(1)]],
                             constant uint &count [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    float value = h3_bf16_to_f32(input[gid]);
    output[gid] = h3_f32_to_bf16(value / (1.0f + exp(-value)));
}

kernel void h3_silu_f16(device const half *input [[buffer(0)]],
                        device half *output [[buffer(1)]],
                        constant uint &count [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    float value = float(input[gid]);
    output[gid] = half(value / (1.0f + exp(-value)));
}

kernel void h3_add_f32(device const float *left [[buffer(0)]],
                       device const float *right [[buffer(1)]],
                       device float *output [[buffer(2)]],
                       constant uint &count [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    output[gid] = left[gid] + right[gid];
}

/* Native bfloat twin — family 9+ (docs/bf16-native.md). */
kernel void h3_add_bf16(device const bfloat *left [[buffer(0)]],
                        device const bfloat *right [[buffer(1)]],
                        device bfloat *output [[buffer(2)]],
                        constant uint &count [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    output[gid] = bfloat(float(left[gid]) + float(right[gid]));
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_add_bf16_emu(device const ushort *left [[buffer(0)]],
                            device const ushort *right [[buffer(1)]],
                            device ushort *output [[buffer(2)]],
                            constant uint &count [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    output[gid] = h3_f32_to_bf16(h3_bf16_to_f32(left[gid]) + h3_bf16_to_f32(right[gid]));
}

kernel void h3_add_f16(device const half *left [[buffer(0)]],
                       device const half *right [[buffer(1)]],
                       device half *output [[buffer(2)]],
                       constant uint &count [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    output[gid] = half(float(left[gid]) + float(right[gid]));
}

// ------------------------------------------------------------------
// K7 increment 5 (2026-12-12): the LUP temporal ops as custom
// kernels — the first of the remaining simple MPSGraph conversions
// (user direction: convert simple ops before any fusion work). Both
// ops are pure data movement on [b, c, t, h, w] contiguous layout,
// so the kernel body is a bit copy shared by all three dtypes; the
// host entry keeps the MPSGraph path for the cross-dtype cast case,
// which LUP never exercises (every LUP tensor carries the checkpoint
// dtype).
// ------------------------------------------------------------------

struct temporal_slice_args {
    uint t;       // input temporal length
    uint t_out;   // output temporal length (end - start)
    uint hw;      // h * w
    uint start;   // first input frame copied
    uint count;   // output element count
};

#define H3_TEMPORAL_SLICE_KERNEL(NAME, T)                                     \
kernel void NAME(device const T *input [[buffer(0)]],                         \
                 device T *output [[buffer(1)]],                              \
                 constant temporal_slice_args &args [[buffer(2)]],            \
                 uint gid [[thread_position_in_grid]]) {                      \
    if (gid >= args.count) return;                                            \
    /* Decompose the flat output index as [planar, t_out, hw] — the        \
     * planar index spans the (b, c) planes — and read the same (b, c)   \
     * plane at frame t_out + start. */                                       \
    const uint s = gid % args.hw;                                             \
    const uint rest = gid / args.hw;                                          \
    const uint t_idx = rest % args.t_out;                                     \
    const uint planar = rest / args.t_out;                                    \
    output[gid] = input[planar * args.t * args.hw +                           \
                        (t_idx + args.start) * args.hw + s];                  \
}

H3_TEMPORAL_SLICE_KERNEL(h3_temporal_slice_f32, float)
/* Native bfloat instantiation — family 9+ (docs/bf16-native.md,
 * straggler sweep): pure data movement, bfloat storage is a word
 * copy. */
H3_TEMPORAL_SLICE_KERNEL(h3_temporal_slice_bf16, bfloat)
/* bf16-emu sibling — families 7-8. */
H3_TEMPORAL_SLICE_KERNEL(h3_temporal_slice_bf16_emu, ushort)
H3_TEMPORAL_SLICE_KERNEL(h3_temporal_slice_f16, half)

struct temporal_pad_args {
    uint t;        // input temporal length
    uint t_pad;    // output temporal length (t + overlap * 2)
    uint hw;       // h * w
    uint overlap;  // frames clamped on each side
    uint count;    // output element count
};

#define H3_TEMPORAL_PAD_KERNEL(NAME, T)                                       \
kernel void NAME(device const T *input [[buffer(0)]],                          \
                 device T *output [[buffer(1)]],                               \
                 constant temporal_pad_args &args [[buffer(2)]],              \
                 uint gid [[thread_position_in_grid]]) {                       \
    if (gid >= args.count) return;                                             \
    const uint s = gid % args.hw;                                              \
    const uint rest = gid / args.hw;                                           \
    const uint t_idx = rest % args.t_pad;                                      \
    const uint planar = rest / args.t_pad;                                     \
    /* Clamp-to-edge on the temporal axis (the graph's padding mode): the \
     * source frame is t_idx - overlap clamped into [0, t). */                 \
    int src_t = (int)t_idx - (int)args.overlap;                                \
    if (src_t < 0) src_t = 0;                                                  \
    if (src_t > (int)args.t - 1) src_t = (int)args.t - 1;                      \
    output[gid] = input[planar * args.t * args.hw +                            \
                        (uint)src_t * args.hw + s];                            \
}

H3_TEMPORAL_PAD_KERNEL(h3_temporal_pad_f32, float)
/* Native bfloat instantiation — family 9+ (docs/bf16-native.md,
 * straggler sweep): pure data movement, bfloat storage is a word
 * copy. */
H3_TEMPORAL_PAD_KERNEL(h3_temporal_pad_bf16, bfloat)
/* bf16-emu sibling — families 7-8. */
H3_TEMPORAL_PAD_KERNEL(h3_temporal_pad_bf16_emu, ushort)
H3_TEMPORAL_PAD_KERNEL(h3_temporal_pad_f16, half)

// K7 increment 5b: scale_embed (the AdaLN-style modulation
// out = in * (1 + scale) + shift, scale/shift sliced from a
// [1, 2c, 1, 1, 1] embed) and temporal_blend (the ramp-weighted chunk
// accumulation with the graph's linear overlap windows). Both are
// elementwise; the arithmetic widens to f32 and rounds once at the
// store — the graph rounded three times in the storage dtype, so the
// kernel is strictly more accurate (the tests pin the difference).

struct scale_embed_args {
    uint plane_stride;  // t * h * w (elements per (b, c) plane)
    uint c;             // channel count
    uint count;         // element count
};

#define H3_SCALE_EMBED_KERNEL(NAME, T, F32, STORE)                            \
kernel void NAME(device const T *input [[buffer(0)]],                          \
                 device const T *embed [[buffer(1)]],                          \
                 device T *output [[buffer(2)]],                               \
                 constant scale_embed_args &args [[buffer(3)]],                \
                 uint gid [[thread_position_in_grid]]) {                       \
    if (gid >= args.count) return;                                             \
    /* The layout is [b, c, t, h, w], so the channel of a flat index is  \
     * (gid / plane_stride) % c; embed holds scale in [0, c) and shift  \
     * in [c, 2c). */                                                           \
    const uint channel = (gid / args.plane_stride) % args.c;                    \
    const float value = F32(input[gid]);                                        \
    const float scale = F32(embed[channel]);                                    \
    const float shift = F32(embed[args.c + channel]);                           \
    output[gid] = STORE(value * (1.0f + scale) + shift);                        \
}

H3_SCALE_EMBED_KERNEL(h3_scale_embed_f32, float, float, float)
/* Native bfloat instantiation — family 9+ (docs/bf16-native.md,
 * straggler sweep): the type-name functional casts (the f16/f32
 * instantiations already ride this pattern) become hardware bfloat
 * conversions; the f32 math is unchanged, single rounding at the
 * store. */
H3_SCALE_EMBED_KERNEL(h3_scale_embed_bf16, bfloat, float, bfloat)
/* bf16-emu sibling — families 7-8. */
H3_SCALE_EMBED_KERNEL(h3_scale_embed_bf16_emu, ushort, h3_bf16_to_f32,
                      h3_f32_to_bf16)
H3_SCALE_EMBED_KERNEL(h3_scale_embed_f16, half, float, half)

struct temporal_blend_args {
    uint t;              // inout temporal length
    uint t_chunk;        // chunk temporal length
    uint hw;             // h * w
    uint offset;         // window start inside the inout
    uint overlap_start;  // frames ramped at the chunk head
    uint overlap_end;    // frames ramped at the chunk tail
    uint count;          // output element count
};

// The in-out window [offset, offset + t_chunk) accumulates the chunk
// with linear ramp weights on the overlaps: head frame j gets
// (j + 1) / (overlap_start + 1), tail frame j (counted from the chunk
// head) gets 1 - (j + 1) / (overlap_end + 1); the tail ramp overwrites
// the head ramp where the two meet, matching the graph's slice-update
// order. input and output are the same tensor (in-place, like the
// graph), and each thread reads then writes its own element only.
#define H3_TEMPORAL_BLEND_KERNEL(NAME, T, F32, STORE)                          \
kernel void NAME(device const T *input [[buffer(0)]],                          \
                 device const T *chunk [[buffer(1)]],                          \
                 device T *output [[buffer(2)]],                               \
                 constant temporal_blend_args &args [[buffer(3)]],             \
                 uint gid [[thread_position_in_grid]]) {                       \
    if (gid >= args.count) return;                                             \
    const uint s = gid % args.hw;                                              \
    const uint rest = gid / args.hw;                                           \
    const uint t_idx = rest % args.t;                                          \
    const uint planar = rest / args.t;                                         \
    float acc = F32(input[gid]);                                               \
    if (t_idx >= args.offset && t_idx < args.offset + args.t_chunk) {          \
        const uint j = t_idx - args.offset;                                    \
        float weight = 1.0f;                                                   \
        if (args.overlap_end && j >= args.t_chunk - args.overlap_end) {        \
            const float i = (float)(j - (args.t_chunk - args.overlap_end));   \
            weight = 1.0f - (i + 1.0f) / (float)(args.overlap_end + 1);        \
        } else if (args.overlap_start && j < args.overlap_start) {             \
            const float i = (float)j;                                          \
            weight = (i + 1.0f) / (float)(args.overlap_start + 1);             \
        }                                                                      \
        const uint chunk_idx = planar * args.t_chunk * args.hw +               \
                                j * args.hw + s;                               \
        acc += F32(chunk[chunk_idx]) * weight;                                 \
    }                                                                          \
    output[gid] = STORE(acc);                                                  \
}

H3_TEMPORAL_BLEND_KERNEL(h3_temporal_blend_f32, float, float, float)
/* Native bfloat instantiation — family 9+ (docs/bf16-native.md,
 * straggler sweep): hardware bfloat conversions via the type-name
 * functional casts; the ramp-weighted accumulation stays f32 with
 * the same single rounding at the store. */
H3_TEMPORAL_BLEND_KERNEL(h3_temporal_blend_bf16, bfloat, float, bfloat)
/* bf16-emu sibling — families 7-8. */
H3_TEMPORAL_BLEND_KERNEL(h3_temporal_blend_bf16_emu, ushort, h3_bf16_to_f32,
                         h3_f32_to_bf16)
H3_TEMPORAL_BLEND_KERNEL(h3_temporal_blend_f16, half, float, half)

// K7 increment 6: LUP group_norm + interpolate — the last two LUP
// simple/medium MPSGraph ops.
//
// group_norm: one threadgroup per (batch, group). A group is a
// contiguous span of the [b, c, t, h, w] layout (c splitting into
// (groups, c_per_group) is a reinterpretation, no reshape), so each
// threadgroup reduces its own span. The stats are two-pass — mean
// first, then Σ(x - mean)² — because the graph's varianceOfTensor is
// centered, and single-pass sumsq/n - mean² is ill-conditioned in f32
// for inputs with a DC offset (the subtraction's operands carry
// ~1e-3 ulp at magnitude 1e4 regardless of how carefully the sums are
// accumulated). The per-thread sums are Kahan-compensated anyway —
// the kernel is bandwidth-bound, so the extra adds are free — and the
// offset case in the tests pins this choice. eps is the graph's 1e-5.
//
// interpolate: the graph's bilinear resize (centerResult:NO,
// alignCorners:NO), which — measured against MPSGraph on a ramp — maps
// output pixel dst to input coordinate dst * (in / out), clamped to
// the input; there is no half-pixel center despite the usual
// convention. One output element per thread, f32 weights. Identity
// geometry stays bit-exact (scale 1 gives integer coordinates and
// zero weights).

struct group_norm_args {
    uint group_size;    // c_per_group * t * h * w (contiguous per group)
    uint batch_stride;  // c * t * h * w (elements per batch)
    uint plane_stride;  // t * h * w (elements per channel — the
                        // weight/bias index divisor)
    uint groups;        // groups per batch
};

#define H3_GROUP_NORM_KERNEL(NAME, T, F32, STORE)                             \
kernel void NAME(device const T *input [[buffer(0)]],                          \
                 device const T *weight [[buffer(1)]],                         \
                 device const T *bias [[buffer(2)]],                           \
                 device T *output [[buffer(3)]],                               \
                 constant group_norm_args &args [[buffer(4)]],                 \
                 uint3 tg [[threadgroup_position_in_grid]],                    \
                 uint lane [[thread_index_in_threadgroup]]) {                  \
    threadgroup float shared[256];                                             \
    const uint bi = tg.x / args.groups;                                        \
    const uint g = tg.x % args.groups;                                         \
    const uint base = bi * args.batch_stride + g * args.group_size;            \
    /* Pass 1: Kahan sum over the group, strided by the thread count. */       \
    float sum = 0.0f, sum_c = 0.0f;                                            \
    for (uint e = lane; e < args.group_size; e += 256) {                       \
        const float v = F32(input[base + e]);                                  \
        const float y = v - sum_c;                                             \
        const float t = sum + y;                                               \
        sum_c = (t - sum) - y;                                                 \
        sum = t;                                                               \
    }                                                                          \
    shared[lane] = sum;                                                        \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    for (uint s = 128; s > 0; s >>= 1) {                                       \
        if (lane < s) shared[lane] += shared[lane + s];                        \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    }                                                                          \
    const float inv_n = 1.0f / (float)args.group_size;                         \
    const float mean = shared[0] * inv_n;                                      \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    /* Pass 2: centered squared deviations (Kahan again). */                   \
    float sq = 0.0f, sq_c = 0.0f;                                              \
    for (uint e = lane; e < args.group_size; e += 256) {                       \
        const float d = F32(input[base + e]) - mean;                           \
        const float v2 = d * d;                                                \
        const float y2 = v2 - sq_c;                                            \
        const float t2 = sq + y2;                                              \
        sq_c = (t2 - sq) - y2;                                                 \
        sq = t2;                                                               \
    }                                                                          \
    shared[lane] = sq;                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    for (uint s = 128; s > 0; s >>= 1) {                                       \
        if (lane < s) shared[lane] += shared[lane + s];                        \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    }                                                                          \
    float var = shared[0] * inv_n;                                             \
    if (var < 0.0f) var = 0.0f;                                                \
    const float inv_std = 1.0f / sqrt(var + 1e-5f);                            \
    /* Pass 3: normalize; the weight/bias channel of a group element is
     * its offset within the batch divided by the per-channel plane
     * size (the batch offset in `base` must not leak into the index —
     * weight/bias only span the c channels of one batch). */                 \
    for (uint e = lane; e < args.group_size; e += 256) {                        \
        const uint channel =                                                    \
            g * (args.group_size / args.plane_stride) +                         \
            e / args.plane_stride;                                              \
        const float v = F32(input[base + e]);                                   \
        output[base + e] =                                                     \
            STORE((v - mean) * inv_std * F32(weight[channel]) +                 \
                  F32(bias[channel]));                                          \
    }                                                                          \
}

H3_GROUP_NORM_KERNEL(h3_group_norm_f32, float, float, float)
/* Native bfloat instantiation — family 9+ (docs/bf16-native.md,
 * straggler sweep): hardware bfloat conversions via the type-name
 * functional casts; the two-pass Kahan reductions and the normalize
 * math stay f32, single rounding at the store. */
H3_GROUP_NORM_KERNEL(h3_group_norm_bf16, bfloat, float, bfloat)
/* bf16-emu sibling — families 7-8. */
H3_GROUP_NORM_KERNEL(h3_group_norm_bf16_emu, ushort, h3_bf16_to_f32,
                     h3_f32_to_bf16)
H3_GROUP_NORM_KERNEL(h3_group_norm_f16, half, float, half)

struct interpolate_args {
    uint h, w;         // input spatial size
    uint h_out, w_out; // output spatial size
    uint count;        // output element count (c * h_out * w_out)
};

#define H3_INTERPOLATE_KERNEL(NAME, T, F32, STORE)                            \
kernel void NAME(device const T *input [[buffer(0)]],                          \
                 device T *output [[buffer(1)]],                               \
                 constant interpolate_args &args [[buffer(2)]],                \
                 uint gid [[thread_position_in_grid]]) {                       \
    if (gid >= args.count) return;                                             \
    const uint x_out = gid % args.w_out;                                       \
    const uint rest = gid / args.w_out;                                        \
    const uint y_out = rest % args.h_out;                                      \
    const uint ci = rest / args.h_out;                                         \
    const float fy = clamp((float)y_out *                                \
                               ((float)args.h / (float)args.h_out),      \
                           0.0f, (float)args.h - 1.0f);                        \
    const float fx = clamp((float)x_out *                                \
                               ((float)args.w / (float)args.w_out),      \
                           0.0f, (float)args.w - 1.0f);                        \
    const uint y0 = (uint)fy;                                                  \
    const uint x0 = (uint)fx;                                                  \
    const uint y1 = min(y0 + 1, args.h - 1);                                   \
    const uint x1 = min(x0 + 1, args.w - 1);                                   \
    const float wy = fy - (float)y0;                                           \
    const float wx = fx - (float)x0;                                           \
    const uint base = ci * args.h * args.w;                                    \
    const float v00 = F32(input[base + y0 * args.w + x0]);                     \
    const float v01 = F32(input[base + y0 * args.w + x1]);                     \
    const float v10 = F32(input[base + y1 * args.w + x0]);                     \
    const float v11 = F32(input[base + y1 * args.w + x1]);                     \
    output[gid] = STORE(v00 * (1.0f - wy) * (1.0f - wx) +                      \
                        v01 * (1.0f - wy) * wx +                               \
                        v10 * wy * (1.0f - wx) +                               \
                        v11 * wy * wx);                                        \
}

H3_INTERPOLATE_KERNEL(h3_interpolate_f32, float, float, float)
/* Native bfloat instantiation — family 9+ (docs/bf16-native.md,
 * straggler sweep): hardware bfloat conversions via the type-name
 * functional casts; the bilinear weights and the four-tap sum stay
 * f32, single rounding at the store. */
H3_INTERPOLATE_KERNEL(h3_interpolate_bf16, bfloat, float, bfloat)
/* bf16-emu sibling — families 7-8. */
H3_INTERPOLATE_KERNEL(h3_interpolate_bf16_emu, ushort, h3_bf16_to_f32,
                      h3_f32_to_bf16)
H3_INTERPOLATE_KERNEL(h3_interpolate_f16, half, float, half)

// K7 increment 7: the LoRA weight merge — inout += scale * (lora_b @
// lora_a), in place. lora_b is [output_dim, rank], lora_a is [rank,
// input_dim], inout is the [output_dim, input_dim] base weight being
// merged into. One thread per output element: the rank-long dot product
// widens to f32, scales, and adds to the base in f32, rounding once on
// store (the graph rounded the matmul result to the storage dtype before
// scaling, so the kernel is strictly more accurate). K7 increment 7
// shipped the three same-dtype kernels; increment 10 removed MPSGraph
// from every linear function but kept the dormant cross-dtype graph,
// and increment 11 retired that graph too — the six cross-dtype
// kernels below (h3_lora_merge_<inout>_from_<lora>) load each operand
// in its own dtype and widen to f32, the same chain as the same-dtype
// kernels. The lora_a reads are coalesced across n and the lora_b row
// is a broadcast within a warp.
struct lora_merge_args {
    uint rank;       // K
    uint input_dim;  // N
    uint count;      // output_dim * input_dim
    float scale;     // the graph's quantized multiplier (scale_milli/1024)
};

#define H3_LORA_MERGE_KERNEL(NAME, TB, FB, TA, FA, TI, FI, STORE)             \
kernel void NAME(device const TB *lora_b [[buffer(0)]],                        \
                 device const TA *lora_a [[buffer(1)]],                        \
                 device TI *inout [[buffer(2)]],                               \
                 constant lora_merge_args &args [[buffer(3)]],                 \
                 uint gid [[thread_position_in_grid]]) {                      \
    if (gid >= args.count) return;                                            \
    const uint m = gid / args.input_dim;                                      \
    const uint n = gid % args.input_dim;                                      \
    const uint b_base = m * args.rank;                                        \
    float acc = 0.0f;                                                         \
    for (uint k = 0; k < args.rank; k++)                                      \
        acc += FB(lora_b[b_base + k]) *                                       \
               FA(lora_a[k * args.input_dim + n]);                            \
    inout[gid] = STORE(FI(inout[gid]) + acc * args.scale);                    \
}

H3_LORA_MERGE_KERNEL(h3_lora_merge_f32, float, float, float, float, float,
                     float, float)
/* Native bfloat instantiation — family 9+ (docs/bf16-native.md,
 * straggler sweep): hardware bfloat conversions via the type-name
 * functional casts; the rank-long dot product and the base update
 * stay f32, single rounding at the store. The cross-dtype variants
 * below keep their dtype-pair names (cast/conversion category). */
H3_LORA_MERGE_KERNEL(h3_lora_merge_bf16, bfloat, float, bfloat, float,
                     bfloat, float, bfloat)
/* bf16-emu sibling — families 7-8. */
H3_LORA_MERGE_KERNEL(h3_lora_merge_bf16_emu, ushort, h3_bf16_to_f32, ushort,
                     h3_bf16_to_f32, ushort, h3_bf16_to_f32, h3_f32_to_bf16)
H3_LORA_MERGE_KERNEL(h3_lora_merge_f16, half, float, half, float, half,
                     float, half)

/* K7 increment 11: the cross-dtype merges — lora_b/lora_a in their own
 * dtype, the base and result in the inout dtype. No caller exercises
 * these (every caller loads base + lora with the same dtype fn); they
 * exist so the retired MPSGraph's full dtype matrix has a custom-kernel
 * replacement. */
H3_LORA_MERGE_KERNEL(h3_lora_merge_f32_from_bf16, ushort, h3_bf16_to_f32,
                     ushort, h3_bf16_to_f32, float, float, float)
H3_LORA_MERGE_KERNEL(h3_lora_merge_f32_from_f16, half, float, half, float,
                     float, float, float)
H3_LORA_MERGE_KERNEL(h3_lora_merge_bf16_from_f32, float, float, float, float,
                     ushort, h3_bf16_to_f32, h3_f32_to_bf16)
H3_LORA_MERGE_KERNEL(h3_lora_merge_bf16_from_f16, half, float, half, float,
                     ushort, h3_bf16_to_f32, h3_f32_to_bf16)
H3_LORA_MERGE_KERNEL(h3_lora_merge_f16_from_f32, float, float, float, float,
                     half, float, half)
H3_LORA_MERGE_KERNEL(h3_lora_merge_f16_from_bf16, ushort, h3_bf16_to_f32,
                     ushort, h3_bf16_to_f32, half, float, half)

struct patchify_params {
    uint p_w;    // w / 2
    uint f2_hw;  // h * p_w
    uint f2_thw; // t * f2_hw
    uint f4_nc;  // p_hw * (token_size / 4)
};

kernel void h3_patchify_f32(device const float2* input [[buffer(0)]],
                            device float4* output [[buffer(1)]],
                            constant patchify_params& params [[buffer(2)]],
                            uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.p_w) return;
    // Extract t and c from the merged z grid layer
    const uint H3_VIDEO_CHANNELS = 24;
    uint t = gid.z / H3_VIDEO_CHANNELS;
    uint c = gid.z - (t * H3_VIDEO_CHANNELS);
    // Source: [C, T, H, W] (Coalesced sequential reads)
    // Input with float two steps through input with shape [2, 1] unlike p_w and p_h which expect [2, 2]
    uint input_offset = c * params.f2_thw
                      + t * params.f2_hw
                      + (gid.y << 1) * params.p_w
                      + gid.x;
    float4 patch_pixels;
    patch_pixels.xy = input[input_offset];              // Read row dy=0 (dx=0, dx=1)
    patch_pixels.zw = input[input_offset + params.p_w]; // Read row dy=1 (dx=0, dx=1)
    // Compute destination: [T, tokens, features] ([T, tokens, C, dy, dx])
    const uint H3_VIDEO_TOKEN_SIZE_F4 = 24; // (96 / 4)
    uint n = gid.y * params.p_w + gid.x; // Token index
    uint output_offset = t * params.f4_nc
                       + n * H3_VIDEO_TOKEN_SIZE_F4
                       + c;
    // Map input to output
    output[output_offset] = patch_pixels;
}

kernel void h3_unpatchify_f32(device const float4* input [[buffer(0)]],
                              device float2* output [[buffer(1)]],
                              constant patchify_params& params [[buffer(2)]],
                              uint3 pid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint H3_VIDEO_TOKEN_SIZE_F4 = 24; // (96 / 4)
    uint p_x = pid.x; // / H3_VIDEO_TOKEN_SIZE_F4;
    uint p_y = pid.y;
    uint t = pid.z;
    uint c = tid;
    uint n = p_y * params.p_w + p_x; // Token index
    // Source: [T, Tokens, Features] ([T, tokens, C, dy, dx])
    uint input_offset  = t * (params.f4_nc)
                       + n * H3_VIDEO_TOKEN_SIZE_F4
                       + tid;
    float4 patch_pixels = input[input_offset];
    // Compute destination: [C, T, H, W]
    // output_offset = c * (T * H * W) + t * (H * W) + target_y * W + target_x
    uint output_offset = c * params.f2_thw
                       + t * params.f2_hw
                       + (p_y << 1) * params.p_w
                       + p_x;
    // Map input to output
    output[output_offset] = patch_pixels.xy;              // Write row dy=0 (dx=0, dx=1)
    output[output_offset + params.p_w] = patch_pixels.zw; // Write row dy=1 (dx=0, dx=1)
}

kernel void h3_pack_audio_f32(device const float* input [[buffer(0)]],
                              device float* output [[buffer(1)]],
                              constant uint& t [[buffer(2)]],
                              uint3 gid [[thread_position_in_grid]]) {
    const uint H3_AUDIO_CHANNELS = 32;
    const uint H3_AUDIO_STREAMS = 2;
    if (gid.x >= t) return;
    // [Channel, Stream, Time]
    uint input_offset = (gid.z * t * H3_AUDIO_STREAMS)
                      + (gid.y * t)
                      + gid.x;
    // [Stream, Time, Channel]
    uint output_offset = (gid.y * H3_AUDIO_CHANNELS * t)
                       + (gid.x * H3_AUDIO_CHANNELS)
                       + gid.z;
    // Map input to output
    output[output_offset] = input[input_offset];
}

kernel void h3_unpack_audio_f32(device const float* input [[buffer(0)]],
                                device float* output [[buffer(1)]],
                                constant uint& t [[buffer(2)]],
                                uint3 gid [[thread_position_in_grid]]) {
    const uint H3_AUDIO_CHANNELS = 32;
    const uint H3_AUDIO_STREAMS = 2;
    // [Stream, Time, Channel]
    uint input_offset = gid.z * t * H3_AUDIO_CHANNELS
                      + gid.y * H3_AUDIO_CHANNELS
                      + gid.x;
    // [Channel, Stream, Time]
    uint output_offset = gid.x * t * H3_AUDIO_STREAMS
                       + gid.z * t
                       + gid.y;
    // Map input to output
    output[output_offset] = input[input_offset];
}

/*
kernel void h3_linear_f32(device const float *input [[buffer(0)]],
                          device const float *weight [[buffer(1)]],
                          device const float *bias [[buffer(2)]],
                          device float *output [[buffer(3)]],
                          constant linear_args &args [[buffer(4)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.output_dim) return;
    float sum = args.has_bias ? bias[column] : 0.0f;
    device const float *x = input + row * args.input_dim;
    device const float *w = weight + column * args.input_dim;
    for (uint k = 0; k < args.input_dim; k++) sum = fma(x[k], w[k], sum);
    output[row * args.output_dim + column] = sum;
}
*/

kernel void h3_linear_f32(device const float *input [[buffer(0)]],
                          device const float *weight [[buffer(1)]],
                          device const float *bias [[buffer(2)]],
                          device float *output [[buffer(3)]],
                          constant linear_args &args [[buffer(4)]],
                          uint2 tid [[thread_position_in_threadgroup]],
                          uint2 group [[threadgroup_position_in_grid]]) {
    /* Adapted from Iris's short-sequence Qwen path. Each 16x16 weight/input
     * tile is loaded once per threadgroup instead of once per output scalar. */
    threadgroup float input_tile[16][16];
    threadgroup float weight_tile[16][16];
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    float sum = args.has_bias && column < args.output_dim ?
        bias[column] : 0.0f;
    uint tile_count = (args.input_dim + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        input_tile[tid.y][tid.x] =
            row < args.rows && input_k < args.input_dim ?
            input[row * args.input_dim + input_k] : 0.0f;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.input_dim ?
            weight[column * args.input_dim + weight_k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++) {
            sum = fma(input_tile[tid.y][k], weight_tile[k][tid.x], sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim) {
        output[row * args.output_dim + column] = sum;
    }
}

/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 5):
 * bfloat I/O with hardware conversions; the 16x16 tiles stay f32 and
 * the fma order is unchanged (this is the naive universal floor —
 * the MMA tiles are the fast path). */
kernel void h3_linear_bf16(device const bfloat *input [[buffer(0)]],
                           device const bfloat *weight [[buffer(1)]],
                           device const bfloat *bias [[buffer(2)]],
                           device bfloat *output [[buffer(3)]],
                           constant linear_args &args [[buffer(4)]],
                           uint2 tid [[thread_position_in_threadgroup]],
                           uint2 group [[threadgroup_position_in_grid]]) {
    /* Adapted from Iris's short-sequence Qwen path. Each 16x16 weight/input
     * tile is loaded once per threadgroup instead of once per output scalar. */
    threadgroup float input_tile[16][16];
    threadgroup float weight_tile[16][16];
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    float sum = args.has_bias && column < args.output_dim ?
        float(bias[column]) : 0.0f;
    uint tile_count = (args.input_dim + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        input_tile[tid.y][tid.x] =
            row < args.rows && input_k < args.input_dim ?
            float(input[row * args.input_dim + input_k]) : 0.0f;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.input_dim ?
            float(weight[column * args.input_dim + weight_k]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++) {
            sum = fma(input_tile[tid.y][k], weight_tile[k][tid.x], sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim) {
        output[row * args.output_dim + column] = bfloat(sum);
    }
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_linear_bf16_emu(device const ushort *input [[buffer(0)]],
                           device const ushort *weight [[buffer(1)]],
                           device const ushort *bias [[buffer(2)]],
                           device ushort *output [[buffer(3)]],
                           constant linear_args &args [[buffer(4)]],
                           uint2 tid [[thread_position_in_threadgroup]],
                           uint2 group [[threadgroup_position_in_grid]]) {
    /* Adapted from Iris's short-sequence Qwen path. Each 16x16 weight/input
     * tile is loaded once per threadgroup instead of once per output scalar. */
    threadgroup float input_tile[16][16];
    threadgroup float weight_tile[16][16];
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    float sum = args.has_bias && column < args.output_dim ?
        h3_bf16_to_f32(bias[column]) : 0.0f;
    uint tile_count = (args.input_dim + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        input_tile[tid.y][tid.x] =
            row < args.rows && input_k < args.input_dim ?
            h3_bf16_to_f32(input[row * args.input_dim + input_k]) : 0.0f;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.input_dim ?
            h3_bf16_to_f32(weight[column * args.input_dim + weight_k]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++) {
            sum = fma(input_tile[tid.y][k], weight_tile[k][tid.x], sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim) {
        output[row * args.output_dim + column] = h3_f32_to_bf16(sum);
    }
}

kernel void h3_linear_f16(device const half *input [[buffer(0)]],
                          device const half *weight [[buffer(1)]],
                          device const half *bias [[buffer(2)]],
                          device half *output [[buffer(3)]],
                          constant linear_args &args [[buffer(4)]],
                          uint2 tid [[thread_position_in_threadgroup]],
                          uint2 group [[threadgroup_position_in_grid]]) {
    /* Adapted from Iris's short-sequence Qwen path. Each 16x16 weight/input
     * tile is loaded once per threadgroup instead of once per output scalar. */
    threadgroup float input_tile[16][16];
    threadgroup float weight_tile[16][16];
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    float sum = args.has_bias && column < args.output_dim ?
        float(bias[column]) : 0.0f;
    uint tile_count = (args.input_dim + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        input_tile[tid.y][tid.x] =
            row < args.rows && input_k < args.input_dim ?
            float(input[row * args.input_dim + input_k]) : 0.0f;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.input_dim ?
            float(weight[column * args.input_dim + weight_k]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++) {
            sum = fma(input_tile[tid.y][k], weight_tile[k][tid.x], sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim) {
        output[row * args.output_dim + column] = half(sum);
    }
}

// =====================================================================
// Register-streaming simdgroup MMA dense linear, f16 and bf16 data.
// No threadgroup memory: per K block of 32 inputs every lane issues
// wide, simdgroup-contiguous loads (one 8-byte uint2 per activation
// row, one 16-byte uint4 per weight row, addresses from the MMA lane
// map) and feeds 4*FM*FN MMAs from them — 4x operand reuse. C^T
// formulation (A = weights, B = input^T), fp32 accumulation, fused
// bias, row-guarded store.
//
// f16 kernels (family 7-9): half x half MMAs. On M1 Max this runs
// +41-43% over MPSGraph on the deep-K FC2 shape, ahead on every
// production shape including the f16 cliff shape, and deterministically
// (no kernel-selection cliff or slow pick); -2.3 to -2.6% behind
// MPSGraph on QKV/FC1.
//
// bf16 kernels (family 7-9): bf16 operands widen to fp32 by bit shift
// (exact), fp32 MMAs. Same structure and shape gates as the f16 pair.
//
// Host gate (h3_gpu_linear): universal over rows and N since K7
// increment 8. K must still be a multiple of 32 (the register-stream
// K-block layout); K % 32 != 0 shapes keep the older fall-through.
// Row tails ride the align64 pad-scratch contract
// (h3_gpu_mma_padded_elements): the largest row any tile reads is
// fn_max + 8*(FM-1) + 1 = TileM - 1 past its base, inside the padded
// input. N tails clamp the weight-row pointers to the last valid row
// — what they feed reaches only outputs the store guard drops — and
// the store guard covers both args.rows and N.
// =====================================================================
#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 7

// simdgroup_matrix lane -> element mapping: a lane's thread_elements()
// are M[fm][fn] and M[fm][fn + 1].
struct h3_mma_lane {
    ushort fm;
    ushort fn;
};

inline h3_mma_lane h3_mma_lane_map(uint lane) {
    const uint qid = lane >> 2;
    h3_mma_lane l;
    l.fm = ushort((qid & 4) | ((lane >> 1) & 3));
    l.fn = ushort(((qid & 2) << 1) | ((lane & 1) << 1));
    return l;
}

template <typename T>
inline thread vec<T, 2> &h3_sg_te(thread simdgroup_matrix<T, 8, 8> &m) {
    return reinterpret_cast<thread vec<T, 2> &>(m.thread_elements());
}

// One 8x8x8 MMA into a plain-register accumulator: c += a x b. The
// simdgroup_matrix objects exist only inside this call, so the
// persistent accumulator (float2) stays in registers.
template <typename T>
inline void h3_mma_acc(thread float2 &c, vec<T, 2> a, vec<T, 2> b) {
    simdgroup_matrix<T, 8, 8> A, B;
    simdgroup_matrix<float, 8, 8> C, D;
    h3_sg_te(A) = a;
    h3_sg_te(B) = b;
    h3_sg_te(C) = c;
    simdgroup_multiply_accumulate(D, A, B, C);
    c = h3_sg_te(D);
}

#endif /* H3_GPU_FAMILY >= 7 (shared MMA helpers) */

#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 7 && H3_GPU_FAMILY <= 9

// Element e (0..1) of a 32-bit word holding two packed halves.
inline half h3_pick_f16(uint32_t word, uint e) {
    return as_type<half>((uint16_t)((e & 1) ? (word >> 16) : (word & 0xffff)));
}

// Element e (0..7) of eight packed halves in a uint4.
inline half h3_pick4_f16(uint4 v, uint e) {
    const uint32_t word = e < 2 ? v.x : (e < 4 ? v.y : (e < 6 ? v.z : v.w));
    return h3_pick_f16(word, e);
}

// Element e (0..3) of four packed halves in a uint2.
inline half h3_pick2_f16(uint2 v, uint e) {
    const uint32_t word = e < 2 ? v.x : v.y;
    return h3_pick_f16(word, e);
}

template <ushort TileM, ushort TileN>
inline void h3_linear_tile(device const half *input,
                             device const half *weight,
                             device const half *bias,
                             device half *output,
                             constant linear_args &args,
                             uint2 tg, uint sg, uint lane) {
    const uint K = args.input_dim;
    const uint N = args.output_dim;
    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = tg.y * TileN + (sg % SGN) * FN * 8 + fm;
    device const half *x = input + (ulong)row0 * K + 4 * fm;
    // N tail: weight rows at or past N clamp to the last valid row;
    // what they feed only reaches outputs the store guard drops
    // (n >= N), so the K loop needs no per-load mask. Hoisted out of
    // the loop (loop-invariant); for N % TileN == 0 the clamp never
    // fires and the addresses are identical to the unclamped form.
    device const half *wip[FN];
#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint wrow = col0 + 8 * i;
        wip[i] = weight + (ulong)(wrow < N ? wrow : N - 1) * K + 4 * fn;
    }

    float2 acc[FN][FM];
#pragma unroll
    for (uint i = 0; i < FN; ++i)
#pragma unroll
        for (uint j = 0; j < FM; ++j)
            acc[i][j] = float2(0.0f);

    for (uint k = 0; k < K; k += 32) {
        uint2 xv[FM][2];
        uint4 wv[FN];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                xv[j][e] = *reinterpret_cast<device const uint2 *>(
                    x + (ulong)(8 * j + e) * K + k);
#pragma unroll
        for (uint i = 0; i < FN; ++i)
            wv[i] = *reinterpret_cast<device const uint4 *>(wip[i] + k);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            vec<half, 2> b[FM];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
                b[j] = vec<half, 2>(h3_pick2_f16(xv[j][0], s),
                                    h3_pick2_f16(xv[j][1], s));
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                const vec<half, 2> a(h3_pick4_f16(wv[i], s),
                                     h3_pick4_f16(wv[i], s + 4));
#pragma unroll
                for (uint j = 0; j < FM; ++j)
                    h3_mma_acc<half>(acc[i][j], a, b[j]);
            }
        }
    }

#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint n = col0 + 8 * i;
        if (n >= N) continue;  // N tail: whole fragments past N drop
        const float b = args.has_bias ? float(bias[n]) : 0.0f;
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= args.rows) continue;
                const ulong o = (ulong)row * N + n;
                output[o] = half(acc[i][j][e] + b);
            }
    }
}

#define H3_LINEAR_TILE_KERNEL(name, tile_m, tile_n)                                             \
    kernel void name(device const half *input [[buffer(0)]],                                    \
                     device const half *weight [[buffer(1)]],                                   \
                     device const half *bias [[buffer(2)]],                                     \
                     device half *output [[buffer(3)]],                                         \
                     constant linear_args &args [[buffer(4)]],                                  \
                     uint2 tg [[threadgroup_position_in_grid]],                                 \
                     uint sg [[simdgroup_index_in_threadgroup]],                                \
                     uint lane [[thread_index_in_simdgroup]]) {                                 \
        h3_linear_tile<tile_m, tile_n>(input, weight, bias, output, args, tg, sg, lane);        \
    }

H3_LINEAR_TILE_KERNEL(h3_linear_m32n256_f16, 32, 256)
H3_LINEAR_TILE_KERNEL(h3_linear_m64n128_f16, 64, 128)

#endif /* H3_GPU_FAMILY 7..9 (f16 tiles; K2 widened the cap 8 -> 9) */

#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY == 9

// Native bf16 twin of the f16 register-streaming tile above
// (docs/bf16-native.md, gap G1): a clone of h3_linear_tile with the
// operands as real bfloat — hardware bfloat x bfloat MMAs with fp32
// accumulation (h3_mma_acc<bfloat>, the same form the E12/E13 native
// flash kernels use). Apple7/8 have no bf16 matrix unit (native
// bfloat MMA corrupts there), so family 9 is the only generation
// that compiles AND dispatches this; families 7-8 keep the f32-widened
// _bf16_emu tiles, and apple10 rides the int8 NAX surface (the tile
// gate declines there). Untestable on the M1 Max by construction —
// the f16 clone is the concept; apple9+ performance parity is the
// expectation, not a measurement.

inline bfloat h3_pick_bf16(uint32_t word, uint e) {
    return as_type<bfloat>(ushort((e & 1) ? (word >> 16) : (word & 0xffff)));
}

inline bfloat h3_pick4_bf16(uint4 v, uint e) {
    const uint32_t word = e < 2 ? v.x : (e < 4 ? v.y : (e < 6 ? v.z : v.w));
    return h3_pick_bf16(word, e);
}

inline bfloat h3_pick2_bf16(uint2 v, uint e) {
    const uint32_t word = e < 2 ? v.x : v.y;
    return h3_pick_bf16(word, e);
}

template <ushort TileM, ushort TileN>
inline void h3_linear_tile_bf16(device const bfloat *input,
                                       device const bfloat *weight,
                                       device const bfloat *bias,
                                       device bfloat *output,
                                       constant linear_args &args,
                                       uint2 tg, uint sg, uint lane) {
    const uint K = args.input_dim;
    const uint N = args.output_dim;
    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = tg.y * TileN + (sg % SGN) * FN * 8 + fm;
    device const bfloat *x = input + (ulong)row0 * K + 4 * fm;
    // N tail: weight rows at or past N clamp to the last valid row;
    // what they feed only reaches outputs the store guard drops
    // (n >= N), so the K loop needs no per-load mask. Identical to
    // the f16 tile — the pointer arithmetic is dtype-agnostic (2-byte
    // elements, 4-byte packed loads).
    device const bfloat *wip[FN];
#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint wrow = col0 + 8 * i;
        wip[i] = weight + (ulong)(wrow < N ? wrow : N - 1) * K + 4 * fn;
    }

    float2 acc[FN][FM];
#pragma unroll
    for (uint i = 0; i < FN; ++i)
#pragma unroll
        for (uint j = 0; j < FM; ++j)
            acc[i][j] = float2(0.0f);

    for (uint k = 0; k < K; k += 32) {
        uint2 xv[FM][2];
        uint4 wv[FN];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                xv[j][e] = *reinterpret_cast<device const uint2 *>(
                    x + (ulong)(8 * j + e) * K + k);
#pragma unroll
        for (uint i = 0; i < FN; ++i)
            wv[i] = *reinterpret_cast<device const uint4 *>(wip[i] + k);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            vec<bfloat, 2> b[FM];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
                b[j] = vec<bfloat, 2>(h3_pick2_bf16(xv[j][0], s),
                                      h3_pick2_bf16(xv[j][1], s));
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                const vec<bfloat, 2> a(h3_pick4_bf16(wv[i], s),
                                       h3_pick4_bf16(wv[i], s + 4));
#pragma unroll
                for (uint j = 0; j < FM; ++j)
                    h3_mma_acc<bfloat>(acc[i][j], a, b[j]);
            }
        }
    }

#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint n = col0 + 8 * i;
        if (n >= N) continue;  // N tail: whole fragments past N drop
        const float b = args.has_bias ? float(bias[n]) : 0.0f;
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= args.rows) continue;
                const ulong o = (ulong)row * N + n;
                output[o] = bfloat(acc[i][j][e] + b);
            }
    }
}

#define H3_LINEAR_TILE_KERNEL_BF16(name, tile_m, tile_n)                                        \
    kernel void name(device const bfloat *input [[buffer(0)]],                                  \
                     device const bfloat *weight [[buffer(1)]],                                 \
                     device const bfloat *bias [[buffer(2)]],                                   \
                     device bfloat *output [[buffer(3)]],                                       \
                     constant linear_args &args [[buffer(4)]],                                  \
                     uint2 tg [[threadgroup_position_in_grid]],                                 \
                     uint sg [[simdgroup_index_in_threadgroup]],                                \
                     uint lane [[thread_index_in_simdgroup]]) {                                 \
        h3_linear_tile_bf16<tile_m, tile_n>(input, weight, bias, output, args, tg, sg, lane);   \
    }

H3_LINEAR_TILE_KERNEL_BF16(h3_linear_m32n256_bf16, 32, 256)
H3_LINEAR_TILE_KERNEL_BF16(h3_linear_m64n128_bf16, 64, 128)

#endif /* H3_GPU_FAMILY == 9 (native bf16 tiles; apple10 rides NAX) */

#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 7 && H3_GPU_FAMILY <= 9

// Element e (0..1) of a 32-bit word holding two packed bf16 values,
// widened to fp32 (exact: bf16 is the top half of an fp32 word). One
// integer op per element and no conversion instruction: the low half
// shifts into the top, the high half is already there — bit-identical
// to zero-extending the ushort and shifting.
inline float h3_pick_bf16_emu(uint32_t word, uint e) {
    return as_type<float>((e & 1) ? (word & 0xffff0000u) : (word << 16));
}

// Element e (0..7) of eight packed bf16 values in a uint4.
inline float h3_pick4_bf16_emu(uint4 v, uint e) {
    const uint32_t word = e < 2 ? v.x : (e < 4 ? v.y : (e < 6 ? v.z : v.w));
    return h3_pick_bf16_emu(word, e);
}

// Element e (0..3) of four packed bf16 values in a uint2.
inline float h3_pick2_bf16_emu(uint2 v, uint e) {
    const uint32_t word = e < 2 ? v.x : v.y;
    return h3_pick_bf16_emu(word, e);
}

// bf16 twin of h3_linear_tile above: identical loads (2-byte elements),
// K blocks, and operand reuse; operands widen to fp32 and the MMAs are
// hardware fp32 — the bf16-emu route (Apple7 has no bf16 matrix unit;
// native bfloat MMA corrupts below family 9), hence the _bf16_emu
// kernel names. The widen is a bit shift, and the products (8-bit
// mantissas) and the accumulation are exact in fp32 — the cleanest
// numerics of the two dtypes.
template <ushort TileM, ushort TileN>
inline void h3_linear_tile_bf16_emu(device const ushort *input,
                                 device const ushort *weight,
                                 device const ushort *bias,
                                 device ushort *output,
                                 constant linear_args &args,
                                 uint2 tg, uint sg, uint lane) {
    const uint K = args.input_dim;
    const uint N = args.output_dim;
    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = tg.y * TileN + (sg % SGN) * FN * 8 + fm;
    device const ushort *x = input + (ulong)row0 * K + 4 * fm;
    // N tail: weight rows at or past N clamp to the last valid row;
    // what they feed only reaches outputs the store guard drops
    // (n >= N), so the K loop needs no per-load mask. Hoisted out of
    // the loop (loop-invariant); for N % TileN == 0 the clamp never
    // fires and the addresses are identical to the unclamped form.
    device const ushort *wip[FN];
#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint wrow = col0 + 8 * i;
        wip[i] = weight + (ulong)(wrow < N ? wrow : N - 1) * K + 4 * fn;
    }

    float2 acc[FN][FM];
#pragma unroll
    for (uint i = 0; i < FN; ++i)
#pragma unroll
        for (uint j = 0; j < FM; ++j)
            acc[i][j] = float2(0.0f);

    for (uint k = 0; k < K; k += 32) {
        uint2 xv[FM][2];
        uint4 wv[FN];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                xv[j][e] = *reinterpret_cast<device const uint2 *>(
                    x + (ulong)(8 * j + e) * K + k);
#pragma unroll
        for (uint i = 0; i < FN; ++i)
            wv[i] = *reinterpret_cast<device const uint4 *>(wip[i] + k);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            vec<float, 2> b[FM];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
                b[j] = vec<float, 2>(h3_pick2_bf16_emu(xv[j][0], s),
                                     h3_pick2_bf16_emu(xv[j][1], s));
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                const vec<float, 2> a(h3_pick4_bf16_emu(wv[i], s),
                                      h3_pick4_bf16_emu(wv[i], s + 4));
#pragma unroll
                for (uint j = 0; j < FM; ++j)
                    h3_mma_acc<float>(acc[i][j], a, b[j]);
            }
        }
    }

#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint n = col0 + 8 * i;
        if (n >= N) continue;  // N tail: whole fragments past N drop
        const float b = args.has_bias ? h3_bf16_to_f32(bias[n]) : 0.0f;
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= args.rows) continue;
                const ulong o = (ulong)row * N + n;
                output[o] = h3_f32_to_bf16(acc[i][j][e] + b);
            }
    }
}

#define H3_LINEAR_TILE_KERNEL_BF16_EMU(name, tile_m, tile_n)                                    \
    kernel void name(device const ushort *input [[buffer(0)]],                                  \
                     device const ushort *weight [[buffer(1)]],                                 \
                     device const ushort *bias [[buffer(2)]],                                   \
                     device ushort *output [[buffer(3)]],                                       \
                     constant linear_args &args [[buffer(4)]],                                  \
                     uint2 tg [[threadgroup_position_in_grid]],                                 \
                     uint sg [[simdgroup_index_in_threadgroup]],                                \
                     uint lane [[thread_index_in_simdgroup]]) {                                 \
        h3_linear_tile_bf16_emu<tile_m, tile_n>(input, weight, bias, output, args,              \
                                                tg, sg, lane);                                  \
    }

H3_LINEAR_TILE_KERNEL_BF16_EMU(h3_linear_m32n256_bf16_emu, 32, 256)
H3_LINEAR_TILE_KERNEL_BF16_EMU(h3_linear_m64n128_bf16_emu, 64, 128)

#endif /* H3_GPU_FAMILY 7..9 (bf16 tiles) */

#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 7 && H3_GPU_FAMILY <= 9

// f32 twin of h3_linear_tile_bf16_emu: identical lane map, K blocks, and
// operand reuse. Elements are 4 bytes, so each packed load doubles:
// the former uint2/uint4 become float4 pairs (same element counts per
// lane — 8 input and 8 weight elements per K block). There is no widen
// step (the operands are already fp32) and the MMAs are the same
// h3_mma_acc<float> the bf16 path uses, so the MMA pipe does identical
// work; the cost is doubled operand registers (32+32 vs 16+16 per lane
// per K block) — whether the fp32 MMA pipe or the extra registers bind
// first is the measured question (K7 increment 9).
template <ushort TileM, ushort TileN>
inline void h3_linear_tile_f32(device const float *input,
                               device const float *weight,
                               device const float *bias,
                               device float *output,
                               constant linear_args &args,
                               uint2 tg, uint sg, uint lane) {
    const uint K = args.input_dim;
    const uint N = args.output_dim;
    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = tg.y * TileN + (sg % SGN) * FN * 8 + fm;
    device const float *x = input + (ulong)row0 * K + 4 * fm;
    // N tail: weight rows at or past N clamp to the last valid row;
    // what they feed only reaches outputs the store guard drops
    // (n >= N), so the K loop needs no per-load mask. Hoisted out of
    // the loop (loop-invariant); for N % TileN == 0 the clamp never
    // fires and the addresses are identical to the unclamped form.
    device const float *wip[FN];
#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint wrow = col0 + 8 * i;
        wip[i] = weight + (ulong)(wrow < N ? wrow : N - 1) * K + 4 * fn;
    }

    float2 acc[FN][FM];
#pragma unroll
    for (uint i = 0; i < FN; ++i)
#pragma unroll
        for (uint j = 0; j < FM; ++j)
            acc[i][j] = float2(0.0f);

    for (uint k = 0; k < K; k += 32) {
        float4 xv[FM][2];
        float4 wv[FN][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                xv[j][e] = *reinterpret_cast<device const float4 *>(
                    x + (ulong)(8 * j + e) * K + k);
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            wv[i][0] = *reinterpret_cast<device const float4 *>(wip[i] + k);
            wv[i][1] =
                *reinterpret_cast<device const float4 *>(wip[i] + k + 4);
        }
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            vec<float, 2> b[FM];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
                b[j] = vec<float, 2>(xv[j][0][s], xv[j][1][s]);
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                const vec<float, 2> a(wv[i][0][s], wv[i][1][s]);
#pragma unroll
                for (uint j = 0; j < FM; ++j)
                    h3_mma_acc<float>(acc[i][j], a, b[j]);
            }
        }
    }

#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint n = col0 + 8 * i;
        if (n >= N) continue;  // N tail: whole fragments past N drop
        const float b = args.has_bias ? bias[n] : 0.0f;
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= args.rows) continue;
                const ulong o = (ulong)row * N + n;
                output[o] = acc[i][j][e] + b;
            }
    }
}

#define H3_LINEAR_TILE_KERNEL_F32(name, tile_m, tile_n)                                        \
    kernel void name(device const float *input [[buffer(0)]],                                   \
                     device const float *weight [[buffer(1)]],                                  \
                     device const float *bias [[buffer(2)]],                                    \
                     device float *output [[buffer(3)]],                                        \
                     constant linear_args &args [[buffer(4)]],                                  \
                     uint2 tg [[threadgroup_position_in_grid]],                                 \
                     uint sg [[simdgroup_index_in_threadgroup]],                                \
                     uint lane [[thread_index_in_simdgroup]]) {                                 \
        h3_linear_tile_f32<tile_m, tile_n>(input, weight, bias, output, args, tg, sg, lane);    \
    }

H3_LINEAR_TILE_KERNEL_F32(h3_linear_m32n256_f32, 32, 256)
H3_LINEAR_TILE_KERNEL_F32(h3_linear_m64n128_f32, 64, 128)

// K7 inc 18: MMA implicit-GEMM f32 dense conv3d (the visual encoder's
// dominant surface). Same register-stream fragment algebra as
// h3_linear_tile_f32 (lane map, 32-wide K blocks, float4 fragment
// loads, N-tail weight clamp, store guard), but the A operand is the
// conv im2col gather. The GEMM view is M = flattened output positions,
// N = c_out, K = tap-outer / ci-inner, so each tap's ci run is
// contiguous in NDHWC and the A load computes the row's input base for
// the tap (the gather) and reads a contiguous ci float4. The weight is
// [c_out][tap][ci] (ci fastest) so the B operand streams like the GEMM.
// Requires c_in % 32 == 0 (clean 32-ci blocks per tap); c_out and M
// tails clamp (weight row -> N-1, gather row -> M-1) and the store
// guard drops the out-of-range results, so no row-pad scratch is needed.
inline uint h3_conv3d_gather_base(uint m, uint D_in, uint H_in, uint W_in,
                                  uint c_in, uint M, uint D_out, uint H_out,
                                  uint W_out, uint sd, uint sh, uint sw,
                                  uint kd, uint kh_t, uint kw_t,
                                  uint dd, uint dh, uint dw) {
    if (m >= M) m = M - 1;  // M tail: clamp to a valid position
    const uint hw_out = H_out * W_out;
    const uint w_out = m % W_out;
    const uint h_out = (m / W_out) % H_out;
    const uint d_out = (m / hw_out) % D_out;
    const uint b = m / (hw_out * D_out);
    const uint di = d_out * sd + kd * dd;
    const uint hi = h_out * sh + kh_t * dh;
    const uint wi = w_out * sw + kw_t * dw;
    return (((b * D_in + di) * H_in + hi) * W_in + wi) * c_in;
}

template <ushort TileM, ushort TileN>
inline void h3_conv3d_tile_f32(device const float *input,
                               device const float *weight,
                               device const float *bias,
                               device float *output,
                               constant conv3d_args &args,
                               uint2 tg, uint sg, uint lane) {
    const uint M = args.batch * args.depth_out * args.height_out *
                   args.width_out;
    const uint N = args.c_out;
    const uint c_in = args.c_in;
    const uint kvol = args.kt * args.kh * args.kw;
    const uint khkw = args.kh * args.kw;

    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = tg.y * TileN + (sg % SGN) * FN * 8 + fm;

    float2 acc[FN][FM];
#pragma unroll
    for (uint i = 0; i < FN; ++i)
#pragma unroll
        for (uint j = 0; j < FM; ++j)
            acc[i][j] = float2(0.0f);

    for (uint tap = 0; tap < kvol; ++tap) {
        const uint kd = tap / khkw;
        const uint kh_t = (tap / args.kw) % args.kh;
        const uint kw_t = tap % args.kw;
        // Per-row gather bases for this tap (the im2col row addresses).
        uint basel[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                basel[j][e] = h3_conv3d_gather_base(
                    row0 + 8 * j + e, args.depth_in, args.height_in,
                    args.width_in, c_in, M, args.depth_out, args.height_out,
                    args.width_out, args.sd, args.sh, args.sw, kd, kh_t,
                    kw_t, args.dd, args.dh, args.dw);
        // B operand rows for this tap: weight[c_out][tap][ci], ci fastest.
        device const float *wtap[FN];
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            const uint wrow = col0 + 8 * i;
            wtap[i] = weight +
                      (ulong)(wrow < N ? wrow : N - 1) * (kvol * c_in) +
                      tap * c_in + 4 * fn;
        }
        for (uint ci0 = 0; ci0 < c_in; ci0 += 32) {
            float4 xv[FM][2];
            float4 wv[FN][2];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
#pragma unroll
                for (uint e = 0; e < 2; ++e)
                    xv[j][e] = *reinterpret_cast<device const float4 *>(
                        input + basel[j][e] + ci0 + 4 * fm);
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                wv[i][0] = *reinterpret_cast<device const float4 *>(
                    wtap[i] + ci0);
                wv[i][1] = *reinterpret_cast<device const float4 *>(
                    wtap[i] + ci0 + 4);
            }
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                vec<float, 2> b[FM];
#pragma unroll
                for (uint j = 0; j < FM; ++j)
                    b[j] = vec<float, 2>(xv[j][0][s], xv[j][1][s]);
#pragma unroll
                for (uint i = 0; i < FN; ++i) {
                    const vec<float, 2> a(wv[i][0][s], wv[i][1][s]);
#pragma unroll
                    for (uint j = 0; j < FM; ++j)
                        h3_mma_acc<float>(acc[i][j], a, b[j]);
                }
            }
        }
    }

#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint n = col0 + 8 * i;
        if (n >= N) continue;  // N tail: whole fragments past N drop
        const float b = args.has_bias ? bias[n] : 0.0f;
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= M) continue;  // M tail
                const ulong o = (ulong)row * N + n;
                output[o] = acc[i][j][e] + b;
            }
    }
}

#define H3_CONV3D_TILE_KERNEL_F32(name, tile_m, tile_n)                                  \
    kernel void name(device const float *input [[buffer(0)]],                            \
                     device const float *weight [[buffer(1)]],                           \
                     device const float *bias [[buffer(2)]],                             \
                     device float *output [[buffer(3)]],                                 \
                     constant conv3d_args &args [[buffer(4)]],                           \
                     uint2 tg [[threadgroup_position_in_grid]],                          \
                     uint sg [[simdgroup_index_in_threadgroup]],                         \
                     uint lane [[thread_index_in_simdgroup]]) {                          \
        h3_conv3d_tile_f32<tile_m, tile_n>(input, weight, bias, output, args, tg, sg,    \
                                           lane);                                        \
    }

H3_CONV3D_TILE_KERNEL_F32(h3_conv3d_m32n256_f32, 32, 256)
H3_CONV3D_TILE_KERNEL_F32(h3_conv3d_m64n128_f32, 64, 128)
// K7 inc 18: narrow-N tile for tiny c_out (LUP conv_out, 512->24): the
// n128 tile wastes >=75% of the MMA work at c_out=24 (measured 1.19 TF
// ~= 6.11 x 24/128 — pure waste bound); n32 cuts it to 1.33x. Dispatch
// picks it only when c_out <= 32 (grid_y stays 1; wider c_out would
// multiply input re-reads by the extra y-tiles).
H3_CONV3D_TILE_KERNEL_F32(h3_conv3d_m256n32_f32, 256, 32)

// K7 inc 18: thin-c_in variant of the MMA dense conv3d — for the small
// channel-count surfaces the 32-ci-block gate declines (the visual
// encoder's conv_in, c_in=3; the graph runs it at 0.53 TF, ~30x off the
// bandwidth floor). The K axis is repacked: each tap's ci run (<= 4
// channels) occupies 4 slots of a 32-slot block and 8 taps share a
// block, so the lane map is untouched — lane fm's four K slots
// (4fm..4fm+3) are exactly one tap's ci run, and the fragment algebra
// (which only ever sees slot indices) carries over unchanged. The A
// load reads the tap's real channels as guarded scalars and zeroes the
// unused slots (safe for any c_in <= 4 without padded input scratch:
// the 4th slot would otherwise read the next position's channel 0, or
// past the buffer end on the last row). The weight arrives pre-packed
// [c_out][blk][8 taps][4 slots] (zeros in the tail) — the B load is
// byte-identical to the dense kernel's with tap -> blk and a 32-slot
// row stride. K pads to ceil(kvol/8)*32 (k3^3: 128 slots for 81 real
// = 1.58x waste). c_in <= 4; c_out and M tails clamp exactly as the
// dense kernel. experimental: measured against the graph before any
// caller is routed here.
template <ushort TileM, ushort TileN>
inline void h3_conv3d_tile_thin_f32(device const float *input,
                                device const float *weight,
                                device const float *bias,
                                device float *output,
                                constant conv3d_args &args,
                                uint2 tg, uint sg, uint lane) {
    const uint M = args.batch * args.depth_out * args.height_out *
                   args.width_out;
    const uint N = args.c_out;
    const uint c_in = args.c_in;
    const uint kvol = args.kt * args.kh * args.kw;
    const uint khkw = args.kh * args.kw;
    const uint nblk = (kvol + 7) / 8;   // 32-slot blocks, 8 taps each

    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = tg.y * TileN + (sg % SGN) * FN * 8 + fm;

    float2 acc[FN][FM];
#pragma unroll
    for (uint i = 0; i < FN; ++i)
#pragma unroll
        for (uint j = 0; j < FM; ++j)
            acc[i][j] = float2(0.0f);

    for (uint blk = 0; blk < nblk; ++blk) {
        // This lane's tap within the block; tail taps clamp to the last
        // real tap (their packed weight slots are zero, so the gathered
        // value is dropped either way).
        uint tap = blk * 8 + fm;
        if (tap >= kvol) tap = kvol - 1;
        const uint kd = tap / khkw;
        const uint kh_t = (tap / args.kw) % args.kh;
        const uint kw_t = tap % args.kw;
        // Per-row gather bases for this (row, lane-tap) — the same
        // count as the dense kernel's per-tap bases, one tap per lane.
        uint basel[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                basel[j][e] = h3_conv3d_gather_base(
                    row0 + 8 * j + e, args.depth_in, args.height_in,
                    args.width_in, c_in, M, args.depth_out, args.height_out,
                    args.width_out, args.sd, args.sh, args.sw, kd, kh_t,
                    kw_t, args.dd, args.dh, args.dw);
        // B operand rows for this block: packed weight [c_out][blk][32].
        device const float *wtap[FN];
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            const uint wrow = col0 + 8 * i;
            wtap[i] = weight +
                      (ulong)(wrow < N ? wrow : N - 1) * (nblk * 32) +
                      blk * 32 + 4 * fn;
        }
        // A operand: the tap's real channels as scalars, unused slots
        // zero (c_in <= 4). basel + s (s < c_in) is always in bounds —
        // the gather position is valid by the geometry gate.
        float4 xv[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint base = basel[j][e];
                float4 v;
                v.x = input[base];
                v.y = 1 < c_in ? input[base + 1] : 0.0f;
                v.z = 2 < c_in ? input[base + 2] : 0.0f;
                v.w = 3 < c_in ? input[base + 3] : 0.0f;
                xv[j][e] = v;
            }
        float4 wv[FN][2];
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            wv[i][0] = *reinterpret_cast<device const float4 *>(
                wtap[i]);
            wv[i][1] = *reinterpret_cast<device const float4 *>(
                wtap[i] + 4);
        }
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            vec<float, 2> b[FM];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
                b[j] = vec<float, 2>(xv[j][0][s], xv[j][1][s]);
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                const vec<float, 2> a(wv[i][0][s], wv[i][1][s]);
#pragma unroll
                for (uint j = 0; j < FM; ++j)
                    h3_mma_acc<float>(acc[i][j], a, b[j]);
            }
        }
    }

#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint n = col0 + 8 * i;
        if (n >= N) continue;  // N tail: whole fragments past N drop
        const float b = args.has_bias ? bias[n] : 0.0f;
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= M) continue;  // M tail
                const ulong o = (ulong)row * N + n;
                output[o] = acc[i][j][e] + b;
            }
    }
}

#define H3_CONV3D_THIN_KERNEL_F32(name, tile_m, tile_n)                           \
    kernel void name(device const float *input [[buffer(0)]],                      \
                     device const float *weight [[buffer(1)]],                     \
                     device const float *bias [[buffer(2)]],                       \
                     device float *output [[buffer(3)]],                           \
                     constant conv3d_args &args [[buffer(4)]],                     \
                     uint2 tg [[threadgroup_position_in_grid]],                    \
                     uint sg [[simdgroup_index_in_threadgroup]],                   \
                     uint lane [[thread_index_in_simdgroup]]) {                    \
        h3_conv3d_tile_thin_f32<tile_m, tile_n>(input, weight, bias, output, args, \
                                            tg, sg, lane);                         \
    }

// conv_in's c_out=128 fills the n128 tile exactly.
H3_CONV3D_THIN_KERNEL_F32(h3_conv3d_thin_m64n128_f32, 64, 128)

// =====================================================================
// K7 inc 18: the LUP dense-conv3d sandwich. The validated NDHWC MMA
// kernel stays untouched; these three kernels wrap it for the LUP's
// NCDHW bf16 surface (measured 2026-12-15: the NCDHW direct route loses
// 1.7-6x to this sandwich because the strided ci reduction decays with
// plane size — see conv3d-results.txt).
//
//   h3_sandwich_in_bf16_to_f32   NCDHW bf16 -> padded NDHWC f32
//                                (transpose + widen + zero pad ring)
//   h3_sandwich_out_f32_to_bf16  NDHWC f32 -> NCDHW bf16 (+ bias in f32
//                                before the narrow, matching the graph's
//                                add-then-cast order)
//   h3_sandwich_wperm_bf16_to_f32
//                                OIDHW bf16 -> [c_out][tap][ci] f32
//
// All element access is scalar (alignment-safe for any dims); the
// threadgroup tiles are mapped so both the global and threadgroup sides
// are bank/line friendly. First-cut simplicity: the transposes are ~1-5%
// of the conv they wrap; vectorize only if the probe shows overhead.
// =====================================================================

struct sandwich_in_args {
    uint batch, c;
    uint depth_in, height_in, width_in;   // unpadded input dims
    uint pt, ph, pw;
    uint depth_out, height_out, width_out;  // padded output dims
    uint cp;   // padded input channels (multiple of 32, >= c); the
               // output NDHWC rows stride by cp and channels >= c
               // read as zero (the ci-pad-to-32 route for mma's gate)
};

// NCDHW bf16 [b][c][D][H][W] -> NDHWC f32 [b][D+2pt][H+2ph][W+2pw][c].
// One threadgroup per (b, d', h', w-tile, c-tile) of the PADDED output;
// ring tiles (d' or h' on the pad ring) zero-fill and skip the reads.
// Read side: thread (c, w-run of 4) — NCDHW w-contiguous. Write side:
// thread (w', c-run of 4) — NDHWC c-contiguous; the c4-fastest warp
// mapping keeps each store instruction inside 4 full lines.
kernel void h3_sandwich_in_bf16_to_f32(
    device const ushort *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant sandwich_in_args &args [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tile[32][33];
    const uint D = args.depth_in, H = args.height_in, W = args.width_in;
    const uint Do = args.depth_out, Ho = args.height_out, Wo = args.width_out;
    const uint b = tg.z / (Do * Ho);
    const uint rem = tg.z % (Do * Ho);
    const uint d = rem / Ho;
    const uint h = rem % Ho;
    const uint c0 = tg.y * 32;
    const uint w0 = tg.x * 32;
    const uint c = c0 + (tid >> 3);       // read side: c = tid/8
    const uint tw8 = tid & 7;             //        w-run = tid%8
    // Ring rows: zero-fill the tile's output region and skip the reads.
    // One 16B float4 store per thread — args.cp is a multiple of 32 by
    // the entry construction, so the dst offset is always 16B-aligned.
    if (d < args.pt || d >= D + args.pt || h < args.ph || h >= H + args.ph) {
        const uint wv = tid >> 3;         // write side mapping: w' = tid/8
        const uint c4 = tid & 7;          //          c-run = tid%8
        const uint gw = w0 + wv;
        if (gw < Wo) {
            device float *dst =
                output + (((size_t)b * Do + d) * Ho + h) * Wo * args.cp +
                (size_t)gw * args.cp + c0 + 4 * c4;
            float4 z = 0.0f;
            *(device float4 *)dst = z;
        }
        return;
    }
    const uint di = d - args.pt, hi = h - args.ph;
    // Read side: fill the tile. Element (k, tw8) maps to padded column
    // 8k+tw8 (strided assignment): each load instruction then touches 8
    // CONSECUTIVE ushorts per c-plane — full sector use via L1 — where
    // the contiguous-run mapping (4*tw8+k) made every instruction touch
    // 8 scattered 2B loads (4x read amplification; the scalar transposes
    // measured ~40 GB/s effective, 10x off peak). Scalar loads stay
    // alignment-safe for any W and the per-element ring check is
    // unchanged; the 3-way threadgroup bank conflict the mapping
    // introduces is negligible in absolute terms.
    {
        const size_t plane = (size_t)D * H * W;
        device const ushort *src =
            input + ((size_t)b * args.c + c) * plane +
            ((size_t)di * H + hi) * W;
#pragma unroll
        for (uint k = 0; k < 4; k++) {
            const uint wv = w0 + 8 * k + tw8;     // padded w'
            float v = 0.0f;
            // c tail (ci-pad route): channels >= args.c read as zero —
            // the pointer arithmetic above stays in-range-of-nothing but
            // is never dereferenced for those lanes.
            if (c < args.c && wv >= args.pw && wv < W + args.pw)
                v = h3_bf16_to_f32(src[wv - args.pw]);
            tile[c - c0][8 * k + tw8] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Write side: thread (w', c-run of 4); one 16B float4 store per
    // thread (16B-aligned by the cp construction) — the scalar 4B-at-
    // 16B-stride stores ran at 12.5% sector efficiency (~8x write
    // amplification, the dominant transpose cost).
    const uint wv = tid >> 3;             // w' = tid/8 (0..31)
    const uint c4 = tid & 7;              // c-run = tid%8
    const uint gw = w0 + wv;
    if (gw < Wo) {
        device float *dst =
            output + (((size_t)b * Do + d) * Ho + h) * Wo * args.cp +
            (size_t)gw * args.cp + c0 + 4 * c4;
        float4 v;
        v.x = tile[4 * c4 + 0][wv];
        v.y = tile[4 * c4 + 1][wv];
        v.z = tile[4 * c4 + 2][wv];
        v.w = tile[4 * c4 + 3][wv];
        *(device float4 *)dst = v;
    }
}

struct sandwich_out_args {
    uint batch, c;
    uint depth, height, width;            // conv output dims (both layouts)
};

// NDHWC f32 [b][D][H][W][c] + bf16 bias -> NCDHW bf16 [b][c][D][H][W].
// Read side: thread (w', c-run of 4) — NDHWC c-contiguous. Write side:
// thread (c, w-run of 4) — NCDHW w-contiguous; bias widens to f32 and
// adds before the narrow.
kernel void h3_sandwich_out_f32_to_bf16(
    device const float *input [[buffer(0)]],
    device const ushort *bias [[buffer(1)]],
    device ushort *output [[buffer(2)]],
    constant sandwich_out_args &args [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tile[32][33];
    const uint D = args.depth, H = args.height, W = args.width;
    const uint b = tg.z / (D * H);
    const uint rem = tg.z % (D * H);
    const uint d = rem / H;
    const uint h = rem % H;
    const uint c0 = tg.y * 32;
    const uint w0 = tg.x * 32;
    // Read side: thread (w' = tid/8, c-run of 4 = tid%8). One 16B
    // float4 load when the whole run is in range and args.c % 4 == 0
    // (row stride a multiple of 4 floats -> 16B-aligned); scalar
    // guarded fallback for c tails (conv_out c_out=24) — the 4B-at-
    // 16B-stride scalar loads ran at 25% sector efficiency.
    {
        const uint wv = tid >> 3;
        const uint c4 = tid & 7;
        const uint gw = w0 + wv;
        const size_t row =
            (((size_t)b * D + d) * H + h) * W + gw;
        device const float *src = input + row * args.c + c0 + 4 * c4;
        if (gw < W && (args.c % 4) == 0 && c0 + 4 * c4 + 3 < args.c) {
            const float4 v = *(device const float4 *)src;
            tile[wv][4 * c4 + 0] = v.x;
            tile[wv][4 * c4 + 1] = v.y;
            tile[wv][4 * c4 + 2] = v.z;
            tile[wv][4 * c4 + 3] = v.w;
        } else {
#pragma unroll
            for (uint e = 0; e < 4; e++) {
                const uint cw = c0 + 4 * c4 + e;
                float v = 0.0f;
                if (gw < W && cw < args.c) v = src[e];
                tile[wv][4 * c4 + e] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Write side: thread (c = tid/8, w-run of 4 = tid%8). One 8B
    // ushort4 store when W and H*W are multiples of 4 (dst offset then
    // 8B-aligned; true for every LUP shape) — the scalar 2B stores ran
    // at 25% sector efficiency. Bias widens to f32 and adds before the
    // narrow, matching the graph's add-then-cast order.
    {
        const uint c = c0 + (tid >> 3);
        const uint tw8 = tid & 7;
        const uint gw = w0 + 4 * tw8;
        if (c < args.c) {
            const float bv = h3_bf16_to_f32(bias[c]);
            device ushort *dst =
                output + (((size_t)b * args.c + c) * D + d) * (size_t)H * W +
                (size_t)h * W + gw;
            if ((W % 4 == 0) && ((H * W) % 4 == 0) && gw < W) {
                ushort4 v;
                v.x = h3_f32_to_bf16(tile[4 * tw8 + 0][c - c0] + bv);
                v.y = h3_f32_to_bf16(tile[4 * tw8 + 1][c - c0] + bv);
                v.z = h3_f32_to_bf16(tile[4 * tw8 + 2][c - c0] + bv);
                v.w = h3_f32_to_bf16(tile[4 * tw8 + 3][c - c0] + bv);
                *(device ushort4 *)dst = v;
            } else {
#pragma unroll
                for (uint k = 0; k < 4; k++) {
                    if (gw + k < W)
                        dst[k] = h3_f32_to_bf16(
                            tile[4 * tw8 + k][c - c0] + bv);
                }
            }
        }
    }
}

struct sandwich_wperm_args { uint c_out, c_in, kvol; uint cp; };

// OIDHW bf16 [co][ci][kt][kh][kw] -> f32 [co][tap][ci] (tap = kt*kh*kw
// flattened, ci fastest — the MMA kernel's B-operand order). Tile
// transpose over (ci, tap) per output channel: the source is
// tap-contiguous, the destination ci-contiguous, so a 32x32
// threadgroup tile with the strided-read / float4-write mappings (the
// same recipe as h3_sandwich_in) keeps both sides coalesced. The old
// one-thread-per-element version ran at ~14 GB/s on k3^3 weights —
// 6% sector efficiency on the kvol-strided reads, ~16x amplification
// (~3 ms at 512x27x512: the dominant res_emb sandwich overhead).
// Grid: x = tap tile, y = ci tile (cp multiple of 32 by construction),
// z = co. Destination rows stride by cp (ci-pad route): channels
// >= c_in write zero (read guard below), matching the padded input.
// Production should permute once at LUP weight load; per-call is the
// conservative probe measurement.
kernel void h3_sandwich_wperm_bf16_to_f32(
    device const ushort *weight [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant sandwich_wperm_args &args [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tile[32][33];
    const uint co = tg.z;
    const uint ci0 = tg.y * 32;
    const uint tap0 = tg.x * 32;
    // Read side: source [co][ci][tap], tap contiguous. Thread (ci,
    // strided tap-run): element (k, run) -> tap tap0+8k+run, so each
    // load instruction touches 8 consecutive ushorts per ci plane.
    {
        const uint ci = ci0 + (tid >> 3);
        const uint run = tid & 7;
#pragma unroll
        for (uint k = 0; k < 4; k++) {
            const uint tap = tap0 + 8 * k + run;
            float v = 0.0f;
            if (ci < args.c_in && tap < args.kvol)
                v = h3_bf16_to_f32(
                    weight[((size_t)co * args.c_in + ci) * args.kvol + tap]);
            tile[ci - ci0][8 * k + run] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Write side: destination [co][tap][ci], ci contiguous. Thread
    // (tap, ci-run of 4): one 16B float4 store (cp multiple of 32
    // -> aligned); threads 0-7 cover 128B contiguous per tap.
    {
        const uint tap = tap0 + (tid >> 3);
        const uint c4 = tid & 7;
        if (tap < args.kvol) {
            device float *dst =
                output + ((size_t)co * args.kvol + tap) * args.cp +
                ci0 + 4 * c4;
            float4 v;
            v.x = tile[4 * c4 + 0][tap - tap0];
            v.y = tile[4 * c4 + 1][tap - tap0];
            v.z = tile[4 * c4 + 2][tap - tap0];
            v.w = tile[4 * c4 + 3][tap - tap0];
            *(device float4 *)dst = v;
        }
    }
}

// =====================================================================
// K7 inc 18: LUP depthwise temporal conv3d (dwconv) — groups == c,
// kernel (kt,1,1), pad (pt,0,0), stride 1, NCDHW bf16, bias mandatory.
// The graph runs this at 0.01 TF (10.8 ms hi-res): group-handling
// overhead, not math — the op moves ~28 MB and is bandwidth-bound, so a
// direct per-output-thread kernel with the kt-tap reduction unrolled
// should land near bandwidth. Scalar access (alignment-safe for any W);
// consecutive gids map along w so every tap read coalesces; the weight
// row and bias broadcast within the warp. f32 accumulation, bias in f32,
// one narrow at the end (better than the graph's bf16 bias-add path).
// =====================================================================
struct dwconv_args {
    uint batch, c, t, h, w;
    uint kt, pt;
};

/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 5):
 * bfloat I/O with hardware conversions; the accumulator stays f32
 * with the same add order, single rounding at the store. */
kernel void h3_conv3d_depthwise_bf16(
    device const bfloat *input [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device const bfloat *bias [[buffer(2)]],
    device bfloat *output [[buffer(3)]],
    constant dwconv_args &args [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const uint W = args.w, H = args.h, T = args.t, C = args.c;
    const uint total = args.batch * C * T * H * W;
    if (gid >= total) return;
    uint r = gid;
    const uint w = r % W; r /= W;
    const uint h = r % H; r /= H;
    const uint t = r % T; r /= T;
    const uint g = r % C;
    const uint b = r / C;
    const uint HW = H * W;
    const size_t plane_base = ((size_t)b * C + g) * T * HW;
    const size_t row = h * W + w;
    // Weight OIDHW [C][1][kt][1][1] -> weight[g*kt + k].
    device const bfloat *wt = weight + (size_t)g * args.kt;
    float acc = float(bias[g]);
    for (uint k = 0; k < args.kt; k++) {
        const int ti = (int)t + (int)k - (int)args.pt;
        if (ti < 0 || ti >= (int)T) continue;  // temporal pad ring
        acc += float(input[plane_base + (size_t)ti * HW + row]) *
               float(wt[k]);
    }
    output[plane_base + (size_t)t * HW + row] = bfloat(acc);
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_conv3d_depthwise_bf16_emu(
    device const ushort *input [[buffer(0)]],
    device const ushort *weight [[buffer(1)]],
    device const ushort *bias [[buffer(2)]],
    device ushort *output [[buffer(3)]],
    constant dwconv_args &args [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const uint W = args.w, H = args.h, T = args.t, C = args.c;
    const uint total = args.batch * C * T * H * W;
    if (gid >= total) return;
    uint r = gid;
    const uint w = r % W; r /= W;
    const uint h = r % H; r /= H;
    const uint t = r % T; r /= T;
    const uint g = r % C;
    const uint b = r / C;
    const uint HW = H * W;
    const size_t plane_base = ((size_t)b * C + g) * T * HW;
    const size_t row = h * W + w;
    // Weight OIDHW [C][1][kt][1][1] -> weight[g*kt + k].
    device const ushort *wt = weight + (size_t)g * args.kt;
    float acc = h3_bf16_to_f32(bias[g]);
    for (uint k = 0; k < args.kt; k++) {
        const int ti = (int)t + (int)k - (int)args.pt;
        if (ti < 0 || ti >= (int)T) continue;  // temporal pad ring
        acc += h3_bf16_to_f32(
                   input[plane_base + (size_t)ti * HW + row]) *
               h3_bf16_to_f32(wt[k]);
    }
    output[plane_base + (size_t)t * HW + row] = h3_f32_to_bf16(acc);
}

#endif /* H3_GPU_FAMILY 7..9 (f32 tiles; K7 increment 9 measurement) */

#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 7

// =====================================================================
// K7 increment 4: register-MMA flash attention for the DiT full
// (non-causal) SDPA, bf16, family 7+ — adapted from splash-m1's
// Apple7/8 register-matrix paged attention (paged_attention_sgf.h).
//
// The fragment algebra is the one h3_linear_tile_bf16_emu already runs on
// these families: operands widen to exact fp32 by bit shift, the MMAs
// are fp32, and the online softmax lives in registers. The S^T = K Q^T
// scores land in exactly the fragment layout PV = V^T P^T takes as its
// B operand, so no threadgroup memory or barrier sits between the two
// matmuls; each simdgroup owns eight query rows (fused with the next
// row) and runs the whole online softmax for them.
//
// Differences from splash: contiguous strides instead of a paged KV
// cache; no causal mask or window (the DiT attends over the full packed
// sequence — only the sequence tail is masked, and key loads clamp to
// the last real row so masked garbage never faults); V arrives
// pre-transposed as [head, dim, token] from h3_sdpa_vt_u16 (splash's
// cache stores V transposed; h3c's QKV are [token, dim]); the score
// scale is a runtime argument; probabilities stay fp32 (splash rounds
// them to bf16 only to match its MPP tile); and the finished rows are
// normalized and stored as bf16 instead of fp32 partials plus
// statistics (one pass per row block, no combine kernel).
//
// One threadgroup: 256 threads, eight simdgroups, 64 query rows (eight
// each); key tiles of 32. Grid: {ceil(sequence / 64), heads}. The 64-row
// tile mirrors splash's dense_attention and halves the K/V restreaming
// traffic of the 32-row version (each threadgroup streams the head's
// whole K and V^T once, so threads-per-row is the traffic lever). The
// only threadgroup memory is the per-lane Q^T staging (eight simdgroups
// x 32 lanes x head_dim/8 packed pairs = 16 KiB at head_dim 128); each
// lane reads back only its own words, so no barrier is needed.
// =====================================================================

struct sdpa_flash_args {
    uint sequence;
    uint q_row_stride;   // elements between query rows within a head
    uint q_head_stride;  // elements between heads
    uint k_row_stride;
    uint k_head_stride;
    uint vt_dim_stride;  // elements between V^T dim rows (sequence rounded up to 32)
    uint o_row_stride;
    uint o_head_stride;
    float scale;         // applied to scores (1/sqrt(head_dim))
    // K7 increment 17: head count — the batched kernels decode their
    // V^T slab as (batch * heads + head); batch-1 kernels ignore it.
    uint heads;
};

struct sdpa_vt_args {
    uint sequence;
    uint v_row_stride;   // elements between V rows within a head
    uint v_head_stride;  // elements between heads
    uint vt_dim_stride;  // elements between V^T dim rows (sequence rounded up to 32)
    uint heads;          // K7 increment 17: grid z runs heads * batch;
                         // slab index tg.z = batch * heads + head
};

// Token of key-tile position (fm, s) — splash's page_token: the 32
// tokens a simdgroup's four score tiles cover.
inline uint h3_attn_page_token(uint fm, uint s) {
    return 8 * (fm >> 1) + 4 * (s >> 1) + (s & 1) + 2 * (fm & 1);
}

// Offset inside a 64-dimension block of a key row at QK step t —
// splash's block_dimension: the dimension the lane's B operand must
// carry for the A (key) and B (query^T) operands to agree on k.
inline uint h3_attn_block_dimension(uint fm, uint t) {
    return 16 * (fm >> 1) + 4 * (t >> 1) + (t & 1) + 2 * (fm & 1);
}

// One word holding two bf16 values, widened to exact fp32 (low, high).
inline float2 h3_pair_bf16_emu(uint word) {
    return float2(as_type<float>(word << 16),
                  as_type<float>(word & 0xFFFF0000u));
}

// The low (high = false) or high bf16 of two words, widened to fp32.
inline float2 h3_halves_bf16_emu(uint a, uint b, bool high) {
    return high ? float2(as_type<float>(a & 0xFFFF0000u),
                         as_type<float>(b & 0xFFFF0000u))
                : float2(as_type<float>(a << 16),
                         as_type<float>(b << 16));
}

kernel void h3_sdpa_flash_emu_direct_bf16(device const ushort *query [[buffer(0)]],
                               device const ushort *key [[buffer(1)]],
                               device const ushort *vt [[buffer(2)]],
                               device ushort *output [[buffer(3)]],
                               constant sdpa_flash_args &args [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128; // head_dim (host gate)
    constexpr uint N = 32;  // key tile
    // Per-lane Q^T staging words: 8 simdgroups x 32 lanes x D/8 steps
    // (16 KiB at head_dim 128; the Apple7 32 KiB threadgroup budget).
    threadgroup uint qstage[8 * 32 * (D / 8)];

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // This lane's fused query rows are row and row + 1, the columns of
    // its fragments (as splash's tile). Padded rows (row >= S) read the
    // last real row; their outputs are never stored.
    const uint row = tg.x * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    device const ushort *vt_base =
        vt + ulong(head) * (D * args.vt_dim_stride);
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments for all D/8 QK steps, bf16 (row, row+1) pairs,
    // staged step-major in this lane's own threadgroup words to keep
    // them out of registers.
    uint *queries = qstage + sg * (32 * (D / 8));
    {
        device const ushort *q0 = q_base + qrow0 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow1 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                queries[(b * 8 + t) * 32 + lane] =
                    uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles: dimension 8 d + fm of rows (row, row + 1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    float2 row_max(-INFINITY), row_sum(0.0f);

    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // S^T tile s: tokens token_start + page_token(fm, s) x rows
        // (row, row+1), each tile summing its (b, t) steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one key token,
                // consumed two per QK step. The token clamps to the last
                // real row; a masked key's values never reach the
                // softmax.
                const uint token =
                    min(token_start + h3_attn_page_token(fm, s), S - 1);
                device const ushort *keys =
                    k_base + ulong(token) * args.k_row_stride + 64 * b +
                    8 * fn;
                const uint4 low =
                    *reinterpret_cast<device const uint4 *>(keys);
                const uint4 high =
                    *reinterpret_cast<device const uint4 *>(keys + 8);
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    h3_mma_acc(scores[s],
                               h3_halves_bf16_emu(wa, wb, t & 1),
                               h3_pair_bf16_emu(queries[(b * 8 + t) * 32 +
                                                    lane]));
                }
            }

        // Online softmax: scale, then mask the sequence tail; masked
        // tokens never contribute, whatever the buffers hold.
        bool seen[4];
        float2 local_max(-INFINITY);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(seen[s] ? score.x : -INFINITY,
                               seen[s] ? score.y : -INFINITY);
            local_max = max(local_max, scores[s]);
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of these
        // rows live on those lanes.
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 4));
        local_max = max(local_max, simd_shuffle_xor(local_max, 16));
        const float2 next_max = max(row_max, local_max);
        float2 weights[4];
        float2 local_sum(0.0f);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. Probabilities stay fp32.
            float2 p(seen[s] ? fast::exp(scores[s].x - next_max.x) : 0.0f,
                     seen[s] ? fast::exp(scores[s].y - next_max.y) : 0.0f);
            weights[s] = p;
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 4);
        local_sum += simd_shuffle_xor(local_sum, 16);
        const float2 rescale(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f : fast::exp(row_max.x - next_max.x),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f : fast::exp(row_max.y - next_max.y));
        row_sum = row_sum * rescale + local_sum;
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T (dimensions 8 d + fm, tokens) x P^T; V^T is
        // [head, dim, token] with dim stride vt_dim_stride, so this
        // lane's eight value tokens are one contiguous run. The steps
        // are spelled out (splash: a nested loop leaves the step index
        // dynamic, which costs up to 20% in bf16).
        device const ushort *value_row =
            vt_base + ulong(fm) * args.vt_dim_stride + token_start +
            4 * fn;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint4 words = *reinterpret_cast<device const uint4 *>(
                value_row + ulong(d * 8) * args.vt_dim_stride);
            h3_mma_acc(output_acc[d],
                       h3_halves_bf16_emu(words.x, words.y, false),
                       weights[0]);
            h3_mma_acc(output_acc[d],
                       h3_halves_bf16_emu(words.x, words.y, true), weights[1]);
            h3_mma_acc(output_acc[d],
                       h3_halves_bf16_emu(words.z, words.w, false),
                       weights[2]);
            h3_mma_acc(output_acc[d],
                       h3_halves_bf16_emu(words.z, words.w, true), weights[3]);
        }
    }

    // Normalize the finished rows and store bf16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].x * inv0);
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].y * inv1);
    }
}


// The f16 twin of h3_sdpa_flash_emu_direct_bf16 — the --use-f16-dit path. E5
// variant (2026-12-10, gemini spec): staged-K/V tile structure instead
// of device-direct K/V + the V^T pre-pass. One threadgroup: 128
// threads, four simdgroups, 64 query rows (sixteen each — two 8-row
// blocks per simdgroup); key tiles of 32. Grid: {ceil(sequence / 64),
// heads}. K and V tiles are staged cooperatively into threadgroup
// memory (K token-major with +8 half padding; E5.1 stages V dim-major,
// the transpose folded into the load: 2 x 32 x 136 x 2 = 17.4 KiB —
// one threadgroup per TCC at the 32 KiB budget), so each
// tile is read from device memory once per threadgroup instead of
// once per simdgroup; Q^T fragments live in per-lane registers; the
// softmax runs in the log2 domain (exp2, scale pre-multiplied by
// log2(e) on the host). The fragment algebra is E1's lane map, but E6
// keeps operands packed f16 and runs hardware half x half MMAs with
// fp32 accumulation (simdgroup_multiply_accumulate — the same
// instantiation the shipping f16 dense-linear GEMM uses); P is cast
// to half for PV, the online softmax, row sums and O accumulation
// stay fp32, and finished rows normalize and store as fp16. Parity
// with E1/E5.1 is relaxed to tolerance (MMA-internal ordering and the
// P cast). NOTE: never exceed 12 simdgroups per threadgroup for this
// kernel family — at thirteen the Apple7 driver silently drops the
// dispatch (measured 2026-12-10); this variant uses four.

// E6: one word holding two f16 values, as the packed half pair a
// lane's MMA operand consumes (same bit positions as the widening
// form the E5 family used).
inline vec<half, 2> h3_pair_f16(uint word) {
    return vec<half, 2>(as_type<half>(ushort(word)),
                        as_type<half>(ushort(word >> 16)));
}

// The low (high = false) or high f16 of two words, kept packed.
inline vec<half, 2> h3_halves_f16(uint a, uint b, bool high) {
    return high ? vec<half, 2>(as_type<half>(ushort(a >> 16)),
                               as_type<half>(ushort(b >> 16)))
                : vec<half, 2>(as_type<half>(ushort(a)),
                               as_type<half>(ushort(b)));
}

// E6.3: one shuffle carries both rows of a packed half pair, halving
// the reduction instruction count (the pair is 2*8 bits, one word).
inline vec<half, 2> h3_shfl_xor_f16x2(vec<half, 2> v, ushort delta) {
    return as_type<vec<half, 2>>(
        simd_shuffle_xor(as_type<uint>(v), uint(delta)));
}

// fp32 -> fp16 rounded, returned as its raw 16-bit word (the flash
// buffers are dtype-neutral u16 storage).
inline ushort h3_f32_to_f16(float value) {
    return ushort(as_type<uint16_t>(half(value)));
}

// E8.1 (2026-12-10): the f16 twin of h3_sdpa_flash_emu_direct_bf16 — the same
// device-direct structure (Q^T staged per lane in threadgroup memory,
// K read straight from device, V from the u16 V^T pre-pass, eight
// simdgroups = 256 threads, one row pair per lane) but with E6's
// hardware half x half MMA and f16 output. The bf16 twin runs the
// bf16-emu route (h3_bf16_* widen to float and h3_mma_acc<float> is
// hardware f32 MMA — Apple7 has no bf16 matrix unit) yet still beats
// the 128-thread staged f16 kernel below
// ~12k: eight warps and no K/V staging barrier in the tile chain are
// worth more than the staged kernel's shared K/V traffic until the
// sequence is long enough for that traffic to dominate. This variant
// keeps the structure and the MMA, so it should dominate both at short
// and mid lengths; the host routes by sequence. Threadgroup memory is
// 16 KiB (8 x 32 x D/8 words), i.e. the same budget; never exceed 12
// simdgroups for this family (the Apple7 driver silently drops the
// dispatch at thirteen, measured 2026-12-10).
kernel void h3_sdpa_flash_direct_f16(device const ushort *query [[buffer(0)]],
                               device const ushort *key [[buffer(1)]],
                               device const ushort *vt [[buffer(2)]],
                               device ushort *output [[buffer(3)]],
                               constant sdpa_flash_args &args [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128; // head_dim (host gate)
    constexpr uint N = 32;  // key tile
    // Per-lane Q^T staging words: 8 simdgroups x 32 lanes x D/8 steps
    // (16 KiB at head_dim 128; the Apple7 32 KiB threadgroup budget).
    threadgroup uint qstage[8 * 32 * (D / 8)];

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // This lane's fused query rows are row and row + 1, the columns of
    // its fragments (as splash's tile). Padded rows (row >= S) read the
    // last real row; their outputs are never stored.
    const uint row = tg.x * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    device const ushort *vt_base =
        vt + ulong(head) * (D * args.vt_dim_stride);
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments for all D/8 QK steps, bf16 (row, row+1) pairs,
    // staged step-major in this lane's own threadgroup words to keep
    // them out of registers.
    uint *queries = qstage + sg * (32 * (D / 8));
    {
        device const ushort *q0 = q_base + qrow0 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow1 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                queries[(b * 8 + t) * 32 + lane] =
                    uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles: dimension 8 d + fm of rows (row, row + 1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    float2 row_max(-INFINITY), row_sum(0.0f);

    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // S^T tile s: tokens token_start + page_token(fm, s) x rows
        // (row, row+1), each tile summing its (b, t) steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one key token,
                // consumed two per QK step. The token clamps to the last
                // real row; a masked key's values never reach the
                // softmax.
                const uint token =
                    min(token_start + h3_attn_page_token(fm, s), S - 1);
                device const ushort *keys =
                    k_base + ulong(token) * args.k_row_stride + 64 * b +
                    8 * fn;
                const uint4 low =
                    *reinterpret_cast<device const uint4 *>(keys);
                const uint4 high =
                    *reinterpret_cast<device const uint4 *>(keys + 8);
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    h3_mma_acc<half>(scores[s],
                               h3_halves_f16(wa, wb, t & 1),
                               h3_pair_f16(queries[(b * 8 + t) * 32 +
                                                    lane]));
                }
            }

        // Online softmax: scale, then mask the sequence tail; masked
        // tokens never contribute, whatever the buffers hold.
        bool seen[4];
        float2 local_max(-INFINITY);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(seen[s] ? score.x : -INFINITY,
                               seen[s] ? score.y : -INFINITY);
            local_max = max(local_max, scores[s]);
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of these
        // rows live on those lanes.
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 4));
        local_max = max(local_max, simd_shuffle_xor(local_max, 16));
        const float2 next_max = max(row_max, local_max);
        vec<half, 2> weights[4];
        float2 local_sum(0.0f);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. The row sum accumulates the uncast
            // fp32 probability (the bf16 twin's choice); PV consumes
            // the packed half pair, so E6's hardware half x half MMA
            // is what runs here.
            const float2 p(
                seen[s] ? fast::exp(scores[s].x - next_max.x) : 0.0f,
                seen[s] ? fast::exp(scores[s].y - next_max.y) : 0.0f);
            weights[s] = vec<half, 2>(half(p.x), half(p.y));
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 4);
        local_sum += simd_shuffle_xor(local_sum, 16);
        const float2 rescale(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f : fast::exp(row_max.x - next_max.x),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f : fast::exp(row_max.y - next_max.y));
        row_sum = row_sum * rescale + local_sum;
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T (dimensions 8 d + fm, tokens) x P^T; V^T is
        // [head, dim, token] with dim stride vt_dim_stride, so this
        // lane's eight value tokens are one contiguous run. The steps
        // are spelled out (splash: a nested loop leaves the step index
        // dynamic, which costs up to 20% in bf16).
        device const ushort *value_row =
            vt_base + ulong(fm) * args.vt_dim_stride + token_start +
            4 * fn;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint4 words = *reinterpret_cast<device const uint4 *>(
                value_row + ulong(d * 8) * args.vt_dim_stride);
            h3_mma_acc<half>(output_acc[d],
                       h3_halves_f16(words.x, words.y, false),
                       weights[0]);
            h3_mma_acc<half>(output_acc[d],
                       h3_halves_f16(words.x, words.y, true), weights[1]);
            h3_mma_acc<half>(output_acc[d],
                       h3_halves_f16(words.z, words.w, false),
                       weights[2]);
            h3_mma_acc<half>(output_acc[d],
                       h3_halves_f16(words.z, words.w, true), weights[3]);
        }
    }

    // Normalize the finished rows and store bf16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                h3_f32_to_f16(output_acc[d].x * inv0);
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                h3_f32_to_f16(output_acc[d].y * inv1);
    }
}

// E12 (2026-12-11): the native-bf16 twin — same device-direct
// structure as h3_sdpa_flash_direct_f16 (Q^T staged per lane in
// threadgroup memory, K read straight from device, V from the u16 V^T
// pre-pass, eight simdgroups = 256 threads, one row pair per lane),
// but the operands stay packed bfloat and the MMAs are hardware
// bfloat x bfloat with fp32 accumulation (h3_mma_acc<bfloat>, the same
// instantiation pattern the f16 kernel runs with h3_mma_acc<half>).
// P is cast to bfloat for PV (as f16 casts P to half); the online
// softmax, row sums and O accumulation stay fp32; finished rows
// normalize and store bf16. Natural-exp softmax with the plain scale
// (host contract for the non-staged path, same as the emulated bf16
// direct kernel).
//
// FAMILY GATE >= 9, HARD. On Apple7 (family 7) the native bfloat
// simdgroup path compiles and runs without a Metal error but silently
// corrupts: simdgroup_matrix<bfloat,8,8> + simdgroup_multiply_accumulate
// with all-ones A,B returns 28.125 instead of 8.0, and A=2,B=3 returns
// 34.0 instead of 48.0 (2026-12-11 probe; f32 and f16 controls with
// identical filling are exact). Family 9 is the first generation with
// a working native bfloat MMA, and this kernel cannot be verified on
// the Apple7 dev machine — it ships compile-verified/theoretical per
// the family-detection routing decision. Families 7-8 keep the
// emulated bf16 direct kernel (h3_sdpa_flash_emu_direct_bf16: operands widen to
// exact fp32, fp32 MMAs); the host picks by gpuFamily.
// Threadgroup memory is 16 KiB (8 x 32 x D/8 words); never exceed 12
// simdgroups for this family (the Apple7 driver silently drops the
// dispatch at thirteen, measured 2026-12-10).

#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 9

// One word holding two bf16 values, as the packed bfloat pair a lane's
// MMA operand consumes (same bit positions as the widening form the
// emulated bf16 kernel uses).
inline vec<bfloat, 2> h3_pair_bf16(uint word) {
    return vec<bfloat, 2>(as_type<bfloat>(ushort(word)),
                          as_type<bfloat>(ushort(word >> 16)));
}

// The low (high = false) or high bf16 of two words, kept packed.
inline vec<bfloat, 2> h3_halves_bf16(uint a, uint b, bool high) {
    return high ? vec<bfloat, 2>(as_type<bfloat>(ushort(a >> 16)),
                                 as_type<bfloat>(ushort(b >> 16)))
                : vec<bfloat, 2>(as_type<bfloat>(ushort(a)),
                                 as_type<bfloat>(ushort(b)));
}

kernel void h3_sdpa_flash_direct_bf16(device const ushort *query [[buffer(0)]],
                               device const ushort *key [[buffer(1)]],
                               device const ushort *vt [[buffer(2)]],
                               device ushort *output [[buffer(3)]],
                               constant sdpa_flash_args &args [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128; // head_dim (host gate)
    constexpr uint N = 32;  // key tile
    // Per-lane Q^T staging words: 8 simdgroups x 32 lanes x D/8 steps
    // (16 KiB at head_dim 128; the Apple7 32 KiB threadgroup budget).
    threadgroup uint qstage[8 * 32 * (D / 8)];

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // This lane's fused query rows are row and row + 1, the columns of
    // its fragments (as splash's tile). Padded rows (row >= S) read the
    // last real row; their outputs are never stored.
    const uint row = tg.x * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    device const ushort *vt_base =
        vt + ulong(head) * (D * args.vt_dim_stride);
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments for all D/8 QK steps, bf16 (row, row+1) pairs,
    // staged step-major in this lane's own threadgroup words to keep
    // them out of registers.
    uint *queries = qstage + sg * (32 * (D / 8));
    {
        device const ushort *q0 = q_base + qrow0 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow1 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                queries[(b * 8 + t) * 32 + lane] =
                    uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles: dimension 8 d + fm of rows (row, row + 1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    float2 row_max(-INFINITY), row_sum(0.0f);

    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // S^T tile s: tokens token_start + page_token(fm, s) x rows
        // (row, row+1), each tile summing its (b, t) steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one key token,
                // consumed two per QK step. The token clamps to the last
                // real row; a masked key's values never reach the
                // softmax.
                const uint token =
                    min(token_start + h3_attn_page_token(fm, s), S - 1);
                device const ushort *keys =
                    k_base + ulong(token) * args.k_row_stride + 64 * b +
                    8 * fn;
                const uint4 low =
                    *reinterpret_cast<device const uint4 *>(keys);
                const uint4 high =
                    *reinterpret_cast<device const uint4 *>(keys + 8);
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    h3_mma_acc<bfloat>(scores[s],
                               h3_halves_bf16(wa, wb, t & 1),
                               h3_pair_bf16(queries[(b * 8 + t) * 32 +
                                                    lane]));
                }
            }

        // Online softmax: scale, then mask the sequence tail; masked
        // tokens never contribute, whatever the buffers hold.
        bool seen[4];
        float2 local_max(-INFINITY);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(seen[s] ? score.x : -INFINITY,
                               seen[s] ? score.y : -INFINITY);
            local_max = max(local_max, scores[s]);
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of these
        // rows live on those lanes.
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 4));
        local_max = max(local_max, simd_shuffle_xor(local_max, 16));
        const float2 next_max = max(row_max, local_max);
        vec<bfloat, 2> weights[4];
        float2 local_sum(0.0f);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. The row sum accumulates the uncast
            // fp32 probability; PV consumes the packed bfloat pair, so
            // the hardware bfloat x bfloat MMA is what runs here.
            const float2 p(
                seen[s] ? fast::exp(scores[s].x - next_max.x) : 0.0f,
                seen[s] ? fast::exp(scores[s].y - next_max.y) : 0.0f);
            weights[s] = vec<bfloat, 2>(bfloat(p.x), bfloat(p.y));
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 4);
        local_sum += simd_shuffle_xor(local_sum, 16);
        const float2 rescale(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f : fast::exp(row_max.x - next_max.x),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f : fast::exp(row_max.y - next_max.y));
        row_sum = row_sum * rescale + local_sum;
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T (dimensions 8 d + fm, tokens) x P^T; V^T is
        // [head, dim, token] with dim stride vt_dim_stride, so this
        // lane's eight value tokens are one contiguous run. The steps
        // are spelled out (splash: a nested loop leaves the step index
        // dynamic, which costs up to 20% in bf16).
        device const ushort *value_row =
            vt_base + ulong(fm) * args.vt_dim_stride + token_start +
            4 * fn;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint4 words = *reinterpret_cast<device const uint4 *>(
                value_row + ulong(d * 8) * args.vt_dim_stride);
            h3_mma_acc<bfloat>(output_acc[d],
                       h3_halves_bf16(words.x, words.y, false),
                       weights[0]);
            h3_mma_acc<bfloat>(output_acc[d],
                       h3_halves_bf16(words.x, words.y, true), weights[1]);
            h3_mma_acc<bfloat>(output_acc[d],
                       h3_halves_bf16(words.z, words.w, false),
                       weights[2]);
            h3_mma_acc<bfloat>(output_acc[d],
                       h3_halves_bf16(words.z, words.w, true), weights[3]);
        }
    }

    // Normalize the finished rows and store bf16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].x * inv0);
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].y * inv1);
    }
}

// E13: one shuffle carries both rows of a packed bfloat pair, the same
// trick h3_shfl_xor_f16x2 runs for half (the pair is 2*16 bits, one
// word) — the staged kernel's E6.3-style packed reductions.
inline vec<bfloat, 2> h3_shfl_xor_bf16x2(vec<bfloat, 2> v, ushort delta) {
    return as_type<vec<bfloat, 2>>(
        simd_shuffle_xor(as_type<uint>(v), uint(delta)));
}

// E13: component-wise max — MSL's max() has no vec<bfloat,2> overload
// (half2 has one, which is why the f16 twin's packed reductions get
// it for free), and no bfloat-scalar overload either, so the
// components widen to float first (bfloat -> float is exact).
inline vec<bfloat, 2> h3_max_bf16x2(vec<bfloat, 2> a, vec<bfloat, 2> b) {
    return vec<bfloat, 2>(bfloat(max(float(a.x), float(b.x))),
                          bfloat(max(float(a.y), float(b.y))));
}

// E13 (2026-12-11): the native-bf16 twin of the staged f16 kernel —
// the same structure (128 threads, four simdgroups, 64 query rows as
// two 8-row blocks per lane, K token-major +8 pad and V dim-major
// staged per 32-key tile, two barriers per tile, log2-domain softmax
// with the host's log2e pre-multiplied scale), but the operands stay
// packed bfloat and the MMAs are hardware bfloat x bfloat with fp32
// accumulation (h3_mma_acc<bfloat>, the same instantiation pattern the
// f16 kernel runs with h3_mma_acc<half>). P is cast to bfloat for PV
// (E6: the packed probability also feeds the packed row sum, so the
// denominator uses exactly the values the MMA summed); row sums are
// fp32 across tiles. This is the kernel that lifts bf16's staged
// ceiling off the emulated ~4.56 floor: with native MMA the staged
// structure should reach f16-class rates, which is what moves the
// direct->staged crossover toward f16's (unmeasured here — the
// H3_FLASH_BF16_DIRECT_MAX constant awaits the M3/M4+ A/B).
//
// Same family gate as the native direct kernel, for the same reason:
// the native bfloat simdgroup path silently corrupts on Apple7
// (2026-12-11 probe); families 7-8 run the emulated twin
// (h3_sdpa_flash_emu_staged_bf16). Never exceed 12 simdgroups per
// threadgroup for this kernel family (the Apple7 driver silently drops
// the dispatch at thirteen, measured 2026-12-10); this variant uses
// four.
kernel void h3_sdpa_flash_staged_bf16(device const ushort *query [[buffer(0)]],
                              device const ushort *key [[buffer(1)]],
                              device const ushort *value [[buffer(2)]],
                              device ushort *output [[buffer(3)]],
                              constant sdpa_flash_args &args [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128;   // head_dim (host gate)
    constexpr uint N = 32;    // key tile
    constexpr uint KS = 136;  // staged row stride in bf16 values: 128 + 8 pad
    // Staged K tile, token-major with bank-spread rows (17 uint4 per
    // row keeps the padding odd); V is staged dim-major below (E5.1).
    // Each tile is read from device memory once per threadgroup
    // instead of once per simdgroup.
    threadgroup uint4 tg_K[N * KS / 8];
    // E5.1: V staged dim-major (the transpose folded into the
    // cooperative load, E4-style): 136 dim rows x 32 tokens, 64-byte
    // rows keep every lane's eight-token PV read one aligned uint4.
    threadgroup uint4 tg_VT[(D + 8) * N / 8];
    threadgroup ushort *tg_VTs =
        reinterpret_cast<threadgroup ushort *>(tg_VT);

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // Two 8-row blocks per simdgroup: rows base + fn (+1) and
    // base + 8 + fn (+1). Padded rows clamp to the last real row;
    // their outputs are never stored.
    const uint base = tg.x * 64 + sg * 16;
    const uint row0 = base + fn;
    const uint row1 = base + 8 + fn;
    const uint qrow00 = min(row0, S - 1), qrow01 = min(row0 + 1, S - 1);
    const uint qrow10 = min(row1, S - 1), qrow11 = min(row1 + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    // V has the same [row, head, dim] layout as K (raw value buffer;
    // this variant stages it directly, so there is no V^T pre-pass).
    device const ushort *v_base = value + ulong(head) * args.k_head_stride;
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments in registers: [row block][64-dim block][QK step],
    // bf16 (row, row+1) pairs — no threadgroup staging.
    uint qreg[2][D / 64][8];
    {
        device const ushort *q0 = q_base + qrow00 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow01 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[0][b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }
    {
        device const ushort *q0 = q_base + qrow10 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow11 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[1][b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles per row block: dimension 8 d + fm of rows (row, row+1).
    float2 output_acc[2][D / 8];
#pragma unroll
    for (uint blk = 0; blk < 2; ++blk)
#pragma unroll
        for (uint d = 0; d < D / 8; ++d)
            output_acc[blk][d] = float2(0.0f);
    // E6.3/E13: the running maximum rides in a packed bfloat pair with
    // the per-tile maximum (a common shift of the max cancels in the
    // normalized softmax, so the packing costs nothing but the
    // rounding); row_sum stays fp32 — it accumulates over every tile.
    vec<bfloat, 2> row_max[2];
    float2 row_sum[2];
    row_max[0] = vec<bfloat, 2>(bfloat(-INFINITY), bfloat(-INFINITY));
    row_max[1] = vec<bfloat, 2>(bfloat(-INFINITY), bfloat(-INFINITY));
    row_sum[0] = float2(0.0f);
    row_sum[1] = float2(0.0f);

    const uint tid = sg * 32 + lane;
    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Cooperative staged load: 32 x 128 bf16 values = 512 uint4,
        // four per thread, K then V. Tail tokens clamp to the last
        // real row (finite; the softmax masks them, and 0 x finite
        // never poisons the PV products).
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint li = tid + 128 * j;
            const uint st = li >> 4;     // staged token 0..31
            const uint chunk = li & 15;  // uint4 column 0..15
            const uint src = min(token_start + st, S - 1);
            const uint4 kw =
                *reinterpret_cast<device const uint4 *>(
                    k_base + ulong(src) * args.k_row_stride + chunk * 8);
            const uint4 vw =
                *reinterpret_cast<device const uint4 *>(
                    v_base + ulong(src) * args.k_row_stride + chunk * 8);
            tg_K[st * 17 + chunk] = kw;
            // Fold the V transpose into staging (E4-style): scatter
            // this token row's eight value halves to their dim-major
            // slots.
            const uint d0 = chunk * 8;
            tg_VTs[(d0 + 0) * N + st] = ushort(vw.x);
            tg_VTs[(d0 + 1) * N + st] = ushort(vw.x >> 16);
            tg_VTs[(d0 + 2) * N + st] = ushort(vw.y);
            tg_VTs[(d0 + 3) * N + st] = ushort(vw.y >> 16);
            tg_VTs[(d0 + 4) * N + st] = ushort(vw.z);
            tg_VTs[(d0 + 5) * N + st] = ushort(vw.z >> 16);
            tg_VTs[(d0 + 6) * N + st] = ushort(vw.w);
            tg_VTs[(d0 + 7) * N + st] = ushort(vw.w >> 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T tiles s: one staged K read per (b, s), shared by both row
        // blocks; each tile sums its (b, t) steps in order.
        float2 scores[2][4];
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk)
#pragma unroll
            for (uint s = 0; s < 4; ++s)
                scores[blk][s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one staged key
                // token, consumed two per QK step.
                const uint token = h3_attn_page_token(fm, s);
                const uint kx = token * 17 + 8 * b + fn;
                const uint4 low = tg_K[kx];
                const uint4 high = tg_K[kx + 1];
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    const vec<bfloat, 2> ka = h3_halves_bf16(wa, wb, t & 1);
                    h3_mma_acc<bfloat>(scores[0][s], ka,
                                     h3_pair_bf16(qreg[0][b][t]));
                    h3_mma_acc<bfloat>(scores[1][s], ka,
                                     h3_pair_bf16(qreg[1][b][t]));
                }
            }

        // Online softmax in the log2 domain: args.scale arrives
        // pre-multiplied by log2(e) (host), so exp2 is the native SFU
        // path. Mask the sequence tail; masked tokens never
        // contribute, whatever the staged buffers hold.
        bool seen[4];
        // E6.3/E13: per-tile max and sum also live packed (see row_max).
        vec<bfloat, 2> local_max[2], local_sum[2];
        vec<bfloat, 2> next_max[2];
        float2 rescale[2];
        // E6/E13: probabilities cast to packed bfloat for the PV MMA
        // (the fp32 row sum across tiles still accumulates the packed
        // values, E6.3's choice: the denominator uses exactly the
        // values the MMA summed).
        vec<bfloat, 2> wh[2][4];
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            local_max[blk] =
                vec<bfloat, 2>(bfloat(-INFINITY), bfloat(-INFINITY));
            local_sum[blk] = vec<bfloat, 2>(bfloat(0.0f), bfloat(0.0f));
        }
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
#pragma unroll
            for (uint blk = 0; blk < 2; ++blk) {
                const float2 score =
                    scores[blk][s] * float2(args.scale, args.scale);
                scores[blk][s] = float2(seen[s] ? score.x : -INFINITY,
                                        seen[s] ? score.y : -INFINITY);
                local_max[blk] =
                    h3_max_bf16x2(local_max[blk],
                                  vec<bfloat, 2>(bfloat(scores[blk][s].x),
                                                 bfloat(scores[blk][s].y)));
            }
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of these
        // rows live on those lanes. E6.3: one packed shuffle per step.
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            local_max[blk] =
                h3_max_bf16x2(local_max[blk],
                              h3_shfl_xor_bf16x2(local_max[blk], 2));
            local_max[blk] =
                h3_max_bf16x2(local_max[blk],
                              h3_shfl_xor_bf16x2(local_max[blk], 4));
            local_max[blk] =
                h3_max_bf16x2(local_max[blk],
                              h3_shfl_xor_bf16x2(local_max[blk], 16));
            next_max[blk] = h3_max_bf16x2(row_max[blk], local_max[blk]);
        }
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. E6/E13: the packed-bfloat probability
            // feeds the PV MMA and the packed row sum alike.
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                const vec<bfloat, 2> p(
                    seen[s] ? bfloat(exp2(scores[blk][s].x -
                                        float(next_max[blk].x)))
                            : bfloat(0.0f),
                    seen[s] ? bfloat(exp2(scores[blk][s].y -
                                        float(next_max[blk].y)))
                            : bfloat(0.0f));
                wh[blk][s] = p;
                local_sum[blk] += p;
            }
            local_sum[blk] += h3_shfl_xor_bf16x2(local_sum[blk], 2);
            local_sum[blk] += h3_shfl_xor_bf16x2(local_sum[blk], 4);
            local_sum[blk] += h3_shfl_xor_bf16x2(local_sum[blk], 16);
            rescale[blk] = float2(
                next_max[blk].x == -INFINITY ||
                    next_max[blk].x == row_max[blk].x
                    ? 1.0f
                    : exp2(float(row_max[blk].x - next_max[blk].x)),
                next_max[blk].y == -INFINITY ||
                    next_max[blk].y == row_max[blk].y
                    ? 1.0f
                    : exp2(float(row_max[blk].y - next_max[blk].y)));
            row_sum[blk] = row_sum[blk] * rescale[blk] +
                           float2(float(local_sum[blk].x),
                                  float(local_sum[blk].y));
            row_max[blk] = next_max[blk];
            if (simd_any(rescale[blk].x != 1.0f || rescale[blk].y != 1.0f)) {
#pragma unroll
                for (uint d = 0; d < D / 8; ++d)
                    output_acc[blk][d] *= rescale[blk];
            }
        }

        // O^T tile d += V^T x P^T for both row blocks. tg_VT is
        // dim-major (E5.1), so this lane's eight value tokens (4 fn ..
        // 4 fn + 7) at dimension 8 d + fm are one aligned uint4 read,
        // unpacked in registers into the same four MMA-step pairs
        // (splash: a nested loop leaves the step index dynamic, which
        // costs up to 20% in bf16). E6/E13: operands stay packed
        // bfloat (hardware bfloat x bfloat MMA, fp32 accumulate); P is
        // the wh[] cast from the softmax block.
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            const uint t0 = 4 * fn;
            const uint4 v = tg_VT[(dim * N + t0) / 8];
            const vec<bfloat, 2> va(as_type<bfloat>(ushort(v.x)),
                                    as_type<bfloat>(ushort(v.y)));
            const vec<bfloat, 2> vb(as_type<bfloat>(ushort(v.x >> 16)),
                                    as_type<bfloat>(ushort(v.y >> 16)));
            const vec<bfloat, 2> vc(as_type<bfloat>(ushort(v.z)),
                                    as_type<bfloat>(ushort(v.w)));
            const vec<bfloat, 2> vd(as_type<bfloat>(ushort(v.z >> 16)),
                                    as_type<bfloat>(ushort(v.w >> 16)));
            h3_mma_acc<bfloat>(output_acc[0][d], va, wh[0][0]);
            h3_mma_acc<bfloat>(output_acc[0][d], vb, wh[0][1]);
            h3_mma_acc<bfloat>(output_acc[0][d], vc, wh[0][2]);
            h3_mma_acc<bfloat>(output_acc[0][d], vd, wh[0][3]);
            h3_mma_acc<bfloat>(output_acc[1][d], va, wh[1][0]);
            h3_mma_acc<bfloat>(output_acc[1][d], vb, wh[1][1]);
            h3_mma_acc<bfloat>(output_acc[1][d], vc, wh[1][2]);
            h3_mma_acc<bfloat>(output_acc[1][d], vd, wh[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize the finished rows and store bf16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
#pragma unroll
    for (uint blk = 0; blk < 2; ++blk) {
        const float2 rsum = row_sum[blk];
        const float inv0 = rsum.x > 0.0f ? 1.0f / rsum.x : 0.0f;
        const float inv1 = rsum.y > 0.0f ? 1.0f / rsum.y : 0.0f;
        const uint r0 = base + blk * 8 + fn;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            if (r0 < S)
                o_base[ulong(r0) * args.o_row_stride + dim] =
                    h3_f32_to_bf16(output_acc[blk][d].x * inv0);
            if (r0 + 1 < S)
                o_base[ulong(r0 + 1) * args.o_row_stride + dim] =
                    h3_f32_to_bf16(output_acc[blk][d].y * inv1);
        }
    }
}

#endif /* H3_GPU_FAMILY >= 9 (native bf16 flash) */

kernel void h3_sdpa_flash_f16(device const ushort *query [[buffer(0)]],
                              device const ushort *key [[buffer(1)]],
                              device const ushort *value [[buffer(2)]],
                              device ushort *output [[buffer(3)]],
                              constant sdpa_flash_args &args [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128;   // head_dim (host gate)
    constexpr uint N = 32;    // key tile
    constexpr uint KS = 136;  // staged row stride in halves: 128 + 8 pad
    // Staged K tile, token-major with bank-spread rows (17 uint4 per
    // row keeps the padding odd); V is staged dim-major below (E5.1).
    // Each tile is read from device memory once per threadgroup
    // instead of once per simdgroup.
    threadgroup uint4 tg_K[N * KS / 8];
    // E5.1: V staged dim-major (the transpose folded into the
    // cooperative load, E4-style): 136 dim rows x 32 tokens, 64-byte
    // rows keep every lane's eight-token PV read one aligned uint4.
    threadgroup uint4 tg_VT[(D + 8) * N / 8];
    threadgroup ushort *tg_VTs =
        reinterpret_cast<threadgroup ushort *>(tg_VT);

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // Two 8-row blocks per simdgroup: rows base + fn (+1) and
    // base + 8 + fn (+1). Padded rows clamp to the last real row;
    // their outputs are never stored.
    const uint base = tg.x * 64 + sg * 16;
    const uint row0 = base + fn;
    const uint row1 = base + 8 + fn;
    const uint qrow00 = min(row0, S - 1), qrow01 = min(row0 + 1, S - 1);
    const uint qrow10 = min(row1, S - 1), qrow11 = min(row1 + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    // V has the same [row, head, dim] layout as K (raw value buffer;
    // this variant stages it directly, so there is no V^T pre-pass).
    device const ushort *v_base = value + ulong(head) * args.k_head_stride;
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments in registers: [row block][64-dim block][QK step],
    // f16 (row, row+1) pairs — no threadgroup staging.
    uint qreg[2][D / 64][8];
    {
        device const ushort *q0 = q_base + qrow00 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow01 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[0][b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }
    {
        device const ushort *q0 = q_base + qrow10 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow11 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[1][b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles per row block: dimension 8 d + fm of rows (row, row+1).
    float2 output_acc[2][D / 8];
#pragma unroll
    for (uint blk = 0; blk < 2; ++blk)
#pragma unroll
        for (uint d = 0; d < D / 8; ++d)
            output_acc[blk][d] = float2(0.0f);
    // E6.3: the running maximum rides in a packed half pair with the
    // per-tile maximum (a common shift of the max cancels in the
    // normalized softmax, so half costs nothing but the rounding);
    // row_sum stays fp32 — it accumulates over every tile.
    vec<half, 2> row_max[2];
    float2 row_sum[2];
    row_max[0] = vec<half, 2>(-INFINITY);
    row_max[1] = vec<half, 2>(-INFINITY);
    row_sum[0] = float2(0.0f);
    row_sum[1] = float2(0.0f);

    const uint tid = sg * 32 + lane;
    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Cooperative staged load: 32 x 128 halves = 512 uint4, four
        // per thread, K then V. Tail tokens clamp to the last real row
        // (finite; the softmax masks them, and 0 x finite never
        // poisons the PV products).
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint li = tid + 128 * j;
            const uint st = li >> 4;     // staged token 0..31
            const uint chunk = li & 15;  // uint4 column 0..15
            const uint src = min(token_start + st, S - 1);
            const uint4 kw =
                *reinterpret_cast<device const uint4 *>(
                    k_base + ulong(src) * args.k_row_stride + chunk * 8);
            const uint4 vw =
                *reinterpret_cast<device const uint4 *>(
                    v_base + ulong(src) * args.k_row_stride + chunk * 8);
            tg_K[st * 17 + chunk] = kw;
            // Fold the V transpose into staging (E4-style): scatter
            // this token row's eight value halves to their dim-major
            // slots.
            const uint d0 = chunk * 8;
            tg_VTs[(d0 + 0) * N + st] = ushort(vw.x);
            tg_VTs[(d0 + 1) * N + st] = ushort(vw.x >> 16);
            tg_VTs[(d0 + 2) * N + st] = ushort(vw.y);
            tg_VTs[(d0 + 3) * N + st] = ushort(vw.y >> 16);
            tg_VTs[(d0 + 4) * N + st] = ushort(vw.z);
            tg_VTs[(d0 + 5) * N + st] = ushort(vw.z >> 16);
            tg_VTs[(d0 + 6) * N + st] = ushort(vw.w);
            tg_VTs[(d0 + 7) * N + st] = ushort(vw.w >> 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T tiles s: one staged K read per (b, s), shared by both row
        // blocks; each tile sums its (b, t) steps in order.
        float2 scores[2][4];
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk)
#pragma unroll
            for (uint s = 0; s < 4; ++s)
                scores[blk][s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one staged key
                // token, consumed two per QK step.
                const uint token = h3_attn_page_token(fm, s);
                const uint kx = token * 17 + 8 * b + fn;
                const uint4 low = tg_K[kx];
                const uint4 high = tg_K[kx + 1];
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    const vec<half, 2> ka = h3_halves_f16(wa, wb, t & 1);
                    h3_mma_acc<half>(scores[0][s], ka,
                                     h3_pair_f16(qreg[0][b][t]));
                    h3_mma_acc<half>(scores[1][s], ka,
                                     h3_pair_f16(qreg[1][b][t]));
                }
            }

        // Online softmax in the log2 domain: args.scale arrives
        // pre-multiplied by log2(e) (host), so exp2 is the native SFU
        // path. Mask the sequence tail; masked tokens never
        // contribute, whatever the staged buffers hold.
        bool seen[4];
        // E6.3: per-tile max and sum also live packed (see row_max).
        vec<half, 2> local_max[2], local_sum[2];
        vec<half, 2> next_max[2];
        float2 rescale[2];
        // E6: probabilities cast to packed half for the PV MMA (the
        // fp32 row sum below still accumulates the uncast values).
        vec<half, 2> wh[2][4];
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            local_max[blk] = vec<half, 2>(-INFINITY);
            local_sum[blk] = vec<half, 2>(0.0f);
        }
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
#pragma unroll
            for (uint blk = 0; blk < 2; ++blk) {
                const float2 score =
                    scores[blk][s] * float2(args.scale, args.scale);
                scores[blk][s] = float2(seen[s] ? score.x : -INFINITY,
                                        seen[s] ? score.y : -INFINITY);
                local_max[blk] = max(local_max[blk],
                                     vec<half, 2>(half(scores[blk][s].x),
                                                  half(scores[blk][s].y)));
            }
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of these
        // rows live on those lanes. E6.3: one packed shuffle per step.
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            local_max[blk] = max(local_max[blk],
                                 h3_shfl_xor_f16x2(local_max[blk], 2));
            local_max[blk] = max(local_max[blk],
                                 h3_shfl_xor_f16x2(local_max[blk], 4));
            local_max[blk] = max(local_max[blk],
                                 h3_shfl_xor_f16x2(local_max[blk], 16));
            next_max[blk] = max(row_max[blk], local_max[blk]);
        }
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. E6: the packed-half probability feeds
            // the PV MMA; E6.3 also feeds it to the packed row sum, so
            // the denominator uses exactly the values the MMA summed.
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                const vec<half, 2> p(
                    seen[s] ? half(exp2(scores[blk][s].x -
                                        float(next_max[blk].x)))
                            : half(0.0f),
                    seen[s] ? half(exp2(scores[blk][s].y -
                                        float(next_max[blk].y)))
                            : half(0.0f));
                wh[blk][s] = p;
                local_sum[blk] += p;
            }
            local_sum[blk] += h3_shfl_xor_f16x2(local_sum[blk], 2);
            local_sum[blk] += h3_shfl_xor_f16x2(local_sum[blk], 4);
            local_sum[blk] += h3_shfl_xor_f16x2(local_sum[blk], 16);
            rescale[blk] = float2(
                next_max[blk].x == -INFINITY ||
                    next_max[blk].x == row_max[blk].x
                    ? 1.0f
                    : exp2(float(row_max[blk].x - next_max[blk].x)),
                next_max[blk].y == -INFINITY ||
                    next_max[blk].y == row_max[blk].y
                    ? 1.0f
                    : exp2(float(row_max[blk].y - next_max[blk].y)));
            row_sum[blk] = row_sum[blk] * rescale[blk] +
                           float2(float(local_sum[blk].x),
                                  float(local_sum[blk].y));
            row_max[blk] = next_max[blk];
            if (simd_any(rescale[blk].x != 1.0f || rescale[blk].y != 1.0f)) {
#pragma unroll
                for (uint d = 0; d < D / 8; ++d)
                    output_acc[blk][d] *= rescale[blk];
            }
        }

        // O^T tile d += V^T x P^T for both row blocks. tg_VT is
        // dim-major (E5.1), so this lane's eight value tokens (4 fn ..
        // 4 fn + 7) at dimension 8 d + fm are one aligned uint4 read,
        // unpacked in registers into the same four MMA-step pairs
        // (splash: a nested loop leaves the step index dynamic, which
        // costs up to 20% in bf16). E6: operands stay packed half
        // (hardware half x half MMA, fp32 accumulate); P is the
        // wh[] cast from the softmax block.
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            const uint t0 = 4 * fn;
            const uint4 v = tg_VT[(dim * N + t0) / 8];
            const vec<half, 2> va(as_type<half>(ushort(v.x)),
                                  as_type<half>(ushort(v.y)));
            const vec<half, 2> vb(as_type<half>(ushort(v.x >> 16)),
                                  as_type<half>(ushort(v.y >> 16)));
            const vec<half, 2> vc(as_type<half>(ushort(v.z)),
                                  as_type<half>(ushort(v.w)));
            const vec<half, 2> vd(as_type<half>(ushort(v.z >> 16)),
                                  as_type<half>(ushort(v.w >> 16)));
            h3_mma_acc<half>(output_acc[0][d], va, wh[0][0]);
            h3_mma_acc<half>(output_acc[0][d], vb, wh[0][1]);
            h3_mma_acc<half>(output_acc[0][d], vc, wh[0][2]);
            h3_mma_acc<half>(output_acc[0][d], vd, wh[0][3]);
            h3_mma_acc<half>(output_acc[1][d], va, wh[1][0]);
            h3_mma_acc<half>(output_acc[1][d], vb, wh[1][1]);
            h3_mma_acc<half>(output_acc[1][d], vc, wh[1][2]);
            h3_mma_acc<half>(output_acc[1][d], vd, wh[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize the finished rows and store fp16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
#pragma unroll
    for (uint blk = 0; blk < 2; ++blk) {
        const float2 rsum = row_sum[blk];
        const float inv0 = rsum.x > 0.0f ? 1.0f / rsum.x : 0.0f;
        const float inv1 = rsum.y > 0.0f ? 1.0f / rsum.y : 0.0f;
        const uint r0 = base + blk * 8 + fn;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            if (r0 < S)
                o_base[ulong(r0) * args.o_row_stride + dim] =
                    h3_f32_to_f16(output_acc[blk][d].x * inv0);
            if (r0 + 1 < S)
                o_base[ulong(r0 + 1) * args.o_row_stride + dim] =
                    h3_f32_to_f16(output_acc[blk][d].y * inv1);
        }
    }
}


// E8.2 (2026-12-11): the staged bf16 twin — the staged f16 kernel's
// structure (128 threads, four simdgroups, 64 query rows as two 8-row
// blocks per lane, K/V staged per 32-key tile in 17,408 B, two
// barriers per tile) carrying the fp32-MMA math (the bf16-emu route)
// of the device-direct bf16 kernel. bf16 has no matrix unit on Apple7,
// so there is nothing
// to gain from packed operands: h3_pair_bf16_emu/h3_halves_bf16_emu widen
// by shifting the exponent into place, and the softmax runs fp32 with
// exp2 (the host pre-multiplies the scale by log2(e) on the staged-V
// path). This exists because the direct structure re-reads K/V once
// per simdgroup: at 57,600 it reads 4.83 TF against this structure's
// traffic, which is why f16 routes above 16,384 as well. Same gate,
// same host dispatch, same V^T pre-pass.

kernel void h3_sdpa_flash_emu_staged_bf16(device const ushort *query [[buffer(0)]],
                              device const ushort *key [[buffer(1)]],
                              device const ushort *value [[buffer(2)]],
                              device ushort *output [[buffer(3)]],
                              constant sdpa_flash_args &args [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128;   // head_dim (host gate)
    constexpr uint N = 32;    // key tile
    constexpr uint KS = 136;  // staged row stride in halves: 128 + 8 pad
    // Staged K tile, token-major with bank-spread rows (17 uint4 per
    // row keeps the padding odd); V is staged dim-major below (E5.1).
    // Each tile is read from device memory once per threadgroup
    // instead of once per simdgroup.
    threadgroup uint4 tg_K[N * KS / 8];
    // E5.1: V staged dim-major (the transpose folded into the
    // cooperative load, E4-style): 136 dim rows x 32 tokens, 64-byte
    // rows keep every lane's eight-token PV read one aligned uint4.
    threadgroup uint4 tg_VT[(D + 8) * N / 8];
    threadgroup ushort *tg_VTs =
        reinterpret_cast<threadgroup ushort *>(tg_VT);

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // Two 8-row blocks per simdgroup: rows base + fn (+1) and
    // base + 8 + fn (+1). Padded rows clamp to the last real row;
    // their outputs are never stored.
    const uint base = tg.x * 64 + sg * 16;
    const uint row0 = base + fn;
    const uint row1 = base + 8 + fn;
    const uint qrow00 = min(row0, S - 1), qrow01 = min(row0 + 1, S - 1);
    const uint qrow10 = min(row1, S - 1), qrow11 = min(row1 + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    // V has the same [row, head, dim] layout as K (raw value buffer;
    // this variant stages it directly, so there is no V^T pre-pass).
    device const ushort *v_base = value + ulong(head) * args.k_head_stride;
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments in registers: [row block][64-dim block][QK step],
    // f16 (row, row+1) pairs — no threadgroup staging.
    uint qreg[2][D / 64][8];
    {
        device const ushort *q0 = q_base + qrow00 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow01 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[0][b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }
    {
        device const ushort *q0 = q_base + qrow10 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow11 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[1][b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles per row block: dimension 8 d + fm of rows (row, row+1).
    float2 output_acc[2][D / 8];
#pragma unroll
    for (uint blk = 0; blk < 2; ++blk)
#pragma unroll
        for (uint d = 0; d < D / 8; ++d)
            output_acc[blk][d] = float2(0.0f);
    // E6.3: the running maximum rides in a packed half pair with the
    // per-tile maximum (a common shift of the max cancels in the
    // normalized softmax, so half costs nothing but the rounding);
    // row_sum stays fp32 — it accumulates over every tile.
    float2 row_max[2];
    float2 row_sum[2];
    row_max[0] = float2(-INFINITY);
    row_max[1] = float2(-INFINITY);
    row_sum[0] = float2(0.0f);
    row_sum[1] = float2(0.0f);

    const uint tid = sg * 32 + lane;
    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Cooperative staged load: 32 x 128 halves = 512 uint4, four
        // per thread, K then V. Tail tokens clamp to the last real row
        // (finite; the softmax masks them, and 0 x finite never
        // poisons the PV products).
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint li = tid + 128 * j;
            const uint st = li >> 4;     // staged token 0..31
            const uint chunk = li & 15;  // uint4 column 0..15
            const uint src = min(token_start + st, S - 1);
            const uint4 kw =
                *reinterpret_cast<device const uint4 *>(
                    k_base + ulong(src) * args.k_row_stride + chunk * 8);
            const uint4 vw =
                *reinterpret_cast<device const uint4 *>(
                    v_base + ulong(src) * args.k_row_stride + chunk * 8);
            tg_K[st * 17 + chunk] = kw;
            // Fold the V transpose into staging (E4-style): scatter
            // this token row's eight value halves to their dim-major
            // slots.
            const uint d0 = chunk * 8;
            tg_VTs[(d0 + 0) * N + st] = ushort(vw.x);
            tg_VTs[(d0 + 1) * N + st] = ushort(vw.x >> 16);
            tg_VTs[(d0 + 2) * N + st] = ushort(vw.y);
            tg_VTs[(d0 + 3) * N + st] = ushort(vw.y >> 16);
            tg_VTs[(d0 + 4) * N + st] = ushort(vw.z);
            tg_VTs[(d0 + 5) * N + st] = ushort(vw.z >> 16);
            tg_VTs[(d0 + 6) * N + st] = ushort(vw.w);
            tg_VTs[(d0 + 7) * N + st] = ushort(vw.w >> 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T tiles s: one staged K read per (b, s), shared by both row
        // blocks; each tile sums its (b, t) steps in order.
        float2 scores[2][4];
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk)
#pragma unroll
            for (uint s = 0; s < 4; ++s)
                scores[blk][s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one staged key
                // token, consumed two per QK step.
                const uint token = h3_attn_page_token(fm, s);
                const uint kx = token * 17 + 8 * b + fn;
                const uint4 low = tg_K[kx];
                const uint4 high = tg_K[kx + 1];
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    const float2 ka = h3_halves_bf16_emu(wa, wb, t & 1);
                    h3_mma_acc(scores[0][s], ka,
                                     h3_pair_bf16_emu(qreg[0][b][t]));
                    h3_mma_acc(scores[1][s], ka,
                                     h3_pair_bf16_emu(qreg[1][b][t]));
                }
            }

        // Online softmax in the log2 domain: args.scale arrives
        // pre-multiplied by log2(e) (host), so exp2 is the native SFU
        // path. Mask the sequence tail; masked tokens never
        // contribute, whatever the staged buffers hold.
        bool seen[4];
        // bf16 has no matrix unit on Apple7, so this kernel is fp32 MMA
        // end to end — the bf16-emu route (h3_bf16_* widen by shifting
        // the exponent into place). The packed-half reductions E6.3
        // added exist to halve
        // the shuffle count feeding half x half MMA; there is no packed
        // operand here, so the softmax is plain fp32 — the same choice
        // the device-direct bf16 kernel makes, which keeps the two bf16
        // structures agreeing to the storage ulp.
        float2 local_max[2], local_sum[2];
        float2 next_max[2];
        float2 rescale[2];
        // Probabilities stay fp32 for both the denominator and the PV
        // MMA (the direct kernel's choice; bf16 P would lose mantissa).
        float2 wh[2][4];
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            local_max[blk] = float2(-INFINITY);
            local_sum[blk] = float2(0.0f);
        }
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
#pragma unroll
            for (uint blk = 0; blk < 2; ++blk) {
                const float2 score =
                    scores[blk][s] * float2(args.scale, args.scale);
                scores[blk][s] = float2(seen[s] ? score.x : -INFINITY,
                                        seen[s] ? score.y : -INFINITY);
                local_max[blk] = max(local_max[blk], scores[blk][s]);
            }
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of these
        // rows live on those lanes.
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            local_max[blk] = max(local_max[blk],
                                 simd_shuffle_xor(local_max[blk], 2));
            local_max[blk] = max(local_max[blk],
                                 simd_shuffle_xor(local_max[blk], 4));
            local_max[blk] = max(local_max[blk],
                                 simd_shuffle_xor(local_max[blk], 16));
            next_max[blk] = max(row_max[blk], local_max[blk]);
        }
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. args.scale arrives pre-multiplied by
            // log2(e) on the host (staged-V path), so exp2 is native.
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                const float2 p(
                    seen[s] ? exp2(scores[blk][s].x - next_max[blk].x)
                            : 0.0f,
                    seen[s] ? exp2(scores[blk][s].y - next_max[blk].y)
                            : 0.0f);
                wh[blk][s] = p;
                local_sum[blk] += p;
            }
            local_sum[blk] += simd_shuffle_xor(local_sum[blk], 2);
            local_sum[blk] += simd_shuffle_xor(local_sum[blk], 4);
            local_sum[blk] += simd_shuffle_xor(local_sum[blk], 16);
            rescale[blk] = float2(
                next_max[blk].x == -INFINITY ||
                        next_max[blk].x == row_max[blk].x
                    ? 1.0f : exp2(row_max[blk].x - next_max[blk].x),
                next_max[blk].y == -INFINITY ||
                        next_max[blk].y == row_max[blk].y
                    ? 1.0f : exp2(row_max[blk].y - next_max[blk].y));
            row_sum[blk] = row_sum[blk] * rescale[blk] + local_sum[blk];
            row_max[blk] = next_max[blk];
        }
        if (simd_any(rescale[0].x != 1.0f || rescale[0].y != 1.0f ||
                     rescale[1].x != 1.0f || rescale[1].y != 1.0f)) {
#pragma unroll
            for (uint blk = 0; blk < 2; ++blk)
#pragma unroll
                for (uint d = 0; d < D / 8; ++d)
                    output_acc[blk][d] *= rescale[blk];
        }

        // O^T tile d += V^T x P^T for both row blocks. tg_VT is
        // dim-major (E5.1), so this lane's eight value tokens (4 fn ..
        // 4 fn + 7) at dimension 8 d + fm are one aligned uint4 read,
        // unpacked in registers into the same four MMA-step pairs
        // (splash: a nested loop leaves the step index dynamic, which
        // costs up to 20% in bf16). E6: operands stay packed half
        // (hardware half x half MMA, fp32 accumulate); P is the
        // wh[] cast from the softmax block.
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            const uint t0 = 4 * fn;
            const uint4 v = tg_VT[(dim * N + t0) / 8];
            const float2 va = h3_halves_bf16_emu(v.x, v.y, false);
            const float2 vb = h3_halves_bf16_emu(v.x, v.y, true);
            const float2 vc = h3_halves_bf16_emu(v.z, v.w, false);
            const float2 vd = h3_halves_bf16_emu(v.z, v.w, true);
            h3_mma_acc(output_acc[0][d], va, wh[0][0]);
            h3_mma_acc(output_acc[0][d], vb, wh[0][1]);
            h3_mma_acc(output_acc[0][d], vc, wh[0][2]);
            h3_mma_acc(output_acc[0][d], vd, wh[0][3]);
            h3_mma_acc(output_acc[1][d], va, wh[1][0]);
            h3_mma_acc(output_acc[1][d], vb, wh[1][1]);
            h3_mma_acc(output_acc[1][d], vc, wh[1][2]);
            h3_mma_acc(output_acc[1][d], vd, wh[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize the finished rows and store bf16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
#pragma unroll
    for (uint blk = 0; blk < 2; ++blk) {
        const float2 rsum = row_sum[blk];
        const float inv0 = rsum.x > 0.0f ? 1.0f / rsum.x : 0.0f;
        const float inv1 = rsum.y > 0.0f ? 1.0f / rsum.y : 0.0f;
        const uint r0 = base + blk * 8 + fn;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            if (r0 < S)
                o_base[ulong(r0) * args.o_row_stride + dim] =
                    h3_f32_to_bf16(output_acc[blk][d].x * inv0);
            if (r0 + 1 < S)
                o_base[ulong(r0 + 1) * args.o_row_stride + dim] =
                    h3_f32_to_bf16(output_acc[blk][d].y * inv1);
        }
    }
}

// =====================================================================
// K7 increment 15b: the eight-simdgroup staged structure at D=128 —
// inc 15's finding (the f32 D=64 port needed eight warps AND staged
// operands; four-sg staged ran the MMAs at ~6.7 cycles each, the
// device-direct port latency-serialized its value loads) applied to
// the emulated bf16 route. The emu direct kernel already runs eight
// simdgroups but reads K/V straight from device memory: it holds
// 6.7 TF at short sequences yet declines monotonically with S (2.78
// at 131,072 — E11.1), because every threadgroup restreams the whole
// head's K/V. The four-sg staged kernel holds ~4.5 flat but cannot
// hide the MMA issue latency at four warps. This kernel takes the
// staged tile (K token-major, V dim-major with the transpose folded
// into the cooperative load — each tile read once per threadgroup)
// and runs it at eight simdgroups / 256 threads / one row pair per
// lane, the combination neither existing structure has.
//
// The fragment algebra is h3_sdpa_flash_emu_staged_bf16's, line for
// line minus the row-block dimension: bf16 operands widen to exact
// fp32 by bit shift, fp32 MMAs, fp32 online softmax in the exp2
// domain (the staged host contract pre-multiplies the scale by
// log2(e)), probabilities stay fp32 for both the denominator and
// the PV MMA. The cooperative load moves the token index to the low
// bits (st = li & 31) so the V scatter's consecutive lanes hit
// consecutive banks — the four-sg kernel's mapping (token in the
// high bits) puts all sixteen chunk lanes of a scatter step on one
// bank pair. Threadgroup memory is 17.4 KiB, the same budget; never
// exceed 12 simdgroups for this family (the Apple7 driver silently
// drops the dispatch at thirteen, measured 2026-12-10) — this uses
// eight. Grid: {ceil(sequence / 64), heads}, 256 threads.
// =====================================================================

kernel void h3_sdpa_flash_staged8_emu_bf16(device const ushort *query [[buffer(0)]],
                               device const ushort *key [[buffer(1)]],
                               device const ushort *value [[buffer(2)]],
                               device ushort *output [[buffer(3)]],
                               constant sdpa_flash_args &args [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128;   // head_dim (host gate)
    constexpr uint N = 32;    // key tile
    constexpr uint KS = 136;  // staged row stride in halves: 128 + 8 pad
    // Staged K tile, token-major with bank-spread rows (17 uint4 per
    // row keeps the padding odd); V staged dim-major below (E5.1).
    // Each tile is read from device memory once per threadgroup
    // instead of once per simdgroup.
    threadgroup uint4 tg_K[N * KS / 8];
    threadgroup uint4 tg_VT[(D + 8) * N / 8];
    threadgroup ushort *tg_VTs =
        reinterpret_cast<threadgroup ushort *>(tg_VT);

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // This lane's fused query rows are row and row + 1, the columns
    // of its fragments (as the direct family's tile). Padded rows
    // clamp to the last real row; their outputs are never stored.
    const uint row = tg.x * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    // V has the same [row, head, dim] layout as K (raw value buffer;
    // this variant stages it directly, so there is no V^T pre-pass).
    device const ushort *v_base = value + ulong(head) * args.k_head_stride;
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments in registers: [64-dim block][QK step], bf16
    // (row, row+1) pairs — no threadgroup staging.
    uint qreg[D / 64][8];
    {
        device const ushort *q0 = q_base + qrow0 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow1 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles: dimension 8 d + fm of rows (row, row+1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    float2 row_max(-INFINITY), row_sum(0.0f);

    const uint tid = sg * 32 + lane;
    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Cooperative staged load: 32 x 128 halves = 512 uint4 each
        // for K and V, two per thread apiece. The token index rides
        // the low bits (st = li & 31) so the V scatter's consecutive
        // lanes hit consecutive banks. Tail tokens clamp to the last
        // real row (finite; the softmax masks them, and 0 x finite
        // never poisons the PV products).
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint li = tid + 256 * j;   // 0..511
            const uint st = li & 31;         // staged token 0..31
            const uint chunk = li >> 5;      // uint4 column 0..15
            const uint src = min(token_start + st, S - 1);
            const uint4 kw =
                *reinterpret_cast<device const uint4 *>(
                    k_base + ulong(src) * args.k_row_stride + chunk * 8);
            tg_K[st * (KS / 8) + chunk] = kw;
        }
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint li = tid + 256 * j;
            const uint st = li & 31;
            const uint chunk = li >> 5;
            const uint src = min(token_start + st, S - 1);
            const uint4 vw =
                *reinterpret_cast<device const uint4 *>(
                    v_base + ulong(src) * args.k_row_stride + chunk * 8);
            // Fold the V transpose into staging (E4-style): scatter
            // this token row's eight value halves to their dim-major
            // slots.
            const uint d0 = chunk * 8;
            tg_VTs[(d0 + 0) * N + st] = ushort(vw.x);
            tg_VTs[(d0 + 1) * N + st] = ushort(vw.x >> 16);
            tg_VTs[(d0 + 2) * N + st] = ushort(vw.y);
            tg_VTs[(d0 + 3) * N + st] = ushort(vw.y >> 16);
            tg_VTs[(d0 + 4) * N + st] = ushort(vw.z);
            tg_VTs[(d0 + 5) * N + st] = ushort(vw.z >> 16);
            tg_VTs[(d0 + 6) * N + st] = ushort(vw.w);
            tg_VTs[(d0 + 7) * N + st] = ushort(vw.w >> 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T tiles s: one staged K read per (b, s); each tile sums
        // its (b, t) steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one staged key
                // token, consumed two per QK step.
                const uint token = h3_attn_page_token(fm, s);
                const uint kx = token * (KS / 8) + 8 * b + fn;
                const uint4 low = tg_K[kx];
                const uint4 high = tg_K[kx + 1];
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    const float2 ka = h3_halves_bf16_emu(wa, wb, t & 1);
                    h3_mma_acc(scores[s], ka,
                                     h3_pair_bf16_emu(qreg[b][t]));
                }
            }

        // Online softmax in the log2 domain: args.scale arrives
        // pre-multiplied by log2(e) (staged host contract), so exp2
        // is the native SFU path. Mask the sequence tail; masked
        // tokens never contribute, whatever the staged buffers hold.
        // fp32 end to end, as the emu route's other structures do.
        bool seen[4];
        float2 local_max(-INFINITY), local_sum(0.0f);
        // Probabilities stay fp32 for both the denominator and the
        // PV MMA (the direct kernel's choice; bf16 P would lose
        // mantissa).
        float2 wh[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(seen[s] ? score.x : -INFINITY,
                               seen[s] ? score.y : -INFINITY);
            local_max = max(local_max, scores[s]);
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of
        // these rows live on those lanes.
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 4));
        local_max = max(local_max, simd_shuffle_xor(local_max, 16));
        const float2 next_max = max(row_max, local_max);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn].
            float2 p(seen[s] ? exp2(scores[s].x - next_max.x) : 0.0f,
                     seen[s] ? exp2(scores[s].y - next_max.y) : 0.0f);
            wh[s] = p;
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 4);
        local_sum += simd_shuffle_xor(local_sum, 16);
        const float2 rescale(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f : exp2(row_max.x - next_max.x),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f : exp2(row_max.y - next_max.y));
        row_sum = row_sum * rescale + local_sum;
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T x P^T. tg_VT is dim-major (E5.1), so this
        // lane's eight value tokens (4 fn .. 4 fn + 7) at dimension
        // 8 d + fm are one aligned uint4 read, unpacked in registers
        // into the same four MMA-step pairs the staged family uses.
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            const uint t0 = 4 * fn;
            const uint4 v = tg_VT[(dim * N + t0) / 8];
            const float2 va = h3_halves_bf16_emu(v.x, v.y, false);
            const float2 vb = h3_halves_bf16_emu(v.x, v.y, true);
            const float2 vc = h3_halves_bf16_emu(v.z, v.w, false);
            const float2 vd = h3_halves_bf16_emu(v.z, v.w, true);
            h3_mma_acc(output_acc[d], va, wh[0]);
            h3_mma_acc(output_acc[d], vb, wh[1]);
            h3_mma_acc(output_acc[d], vc, wh[2]);
            h3_mma_acc(output_acc[d], vd, wh[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize the finished rows and store bf16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].x * inv0);
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].y * inv1);
    }
}

// =====================================================================
// K7 increment 16: the emulated eight-sg staged structure at D=72 —
// the Qwen vision encoder's attention (bf16, 16 heads, non-causal,
// batch 1, head_dim 72 = 64 + 8). 72 is not a multiple of the
// family's 64-dimension QK block, so this instantiation zero-pads to
// the D=128 block shape: the staged K row keeps the 136-half stride
// (the b=1 MMA reads its columns 8..15) and the columns for dims
// 72..127 are zero-filled at staging time, so the second QK block
// computes the real tail (dims 64..71 — the fn=0 lanes' low uint4,
// block-local dims 0..7) plus structural zeros; the guarded Q load
// reads zero for dims >= 72 instead of past the 72-half device row.
// The PV side needs no padding: 72 = 9 x 8 dimension tiles, and the
// dim-major V staging loads only the nine real uint4 chunks per
// token. Numerics are h3_sdpa_flash_staged8_emu_bf16's line for line
// (bf16 widens to exact fp32 by bit shift, fp32 MMAs, fp32 online
// softmax in the exp2 domain, fp32 probabilities for the denominator
// and the PV MMA alike). The b=1 block's QK steps t >= 4 read
// structurally zero operands (block-local dims 8..13 are past the
// 8-dim tail) — skipping them is a measured follow-up, not part of
// this instantiation. Threadgroup memory ~13.7 KiB (K 8.5 + V^T 5.0);
// never exceed 12 simdgroups for this family (the Apple7 driver
// silently drops the dispatch at thirteen, measured 2026-12-10) —
// this uses eight. Grid: {ceil(sequence / 64), heads}, 256 threads.
// =====================================================================

kernel void h3_sdpa_flash_d72_staged8_emu_bf16(device const ushort *query [[buffer(0)]],
                               device const ushort *key [[buffer(1)]],
                               device const ushort *value [[buffer(2)]],
                               device ushort *output [[buffer(3)]],
                               constant sdpa_flash_args &args [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 72;    // head_dim (host gate)
    constexpr uint N = 32;    // key tile
    constexpr uint KS = 136;  // staged row stride in halves: 72 real + zero
                              // pad to 128, + 8 bank pad
    // Staged K tile, token-major with bank-spread rows (17 uint4 per
    // row keeps the padding odd); V staged dim-major below (E5.1).
    // Each tile is read from device memory once per threadgroup
    // instead of once per simdgroup.
    threadgroup uint4 tg_K[N * KS / 8];
    threadgroup uint4 tg_VT[(D + 8) * N / 8];
    threadgroup ushort *tg_VTs =
        reinterpret_cast<threadgroup ushort *>(tg_VT);

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // This lane's fused query rows are row and row + 1, the columns
    // of its fragments (as the direct family's tile). Padded rows
    // clamp to the last real row; their outputs are never stored.
    const uint row = tg.x * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    // V has the same [row, head, dim] layout as K (raw value buffer;
    // this variant stages it directly, so there is no V^T pre-pass).
    device const ushort *v_base = value + ulong(head) * args.k_head_stride;
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments in registers: [64-dim block][QK step], bf16
    // (row, row+1) pairs — no threadgroup staging.
    uint qreg[(D + 63) / 64][8];
    {
        device const ushort *q0 = q_base + qrow0 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow1 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < (D + 63) / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                // D=72: the tail block's dims >= 72 are structural
                // zeros on the K side; the device row ends at 72, so
                // the load is guarded — zero, never out of bounds.
                // (A D=128 instantiation needs no guard: d < 128.)
                ushort qa = 0, qb = 0;
                if (d < D) {
                    qa = q0[d];
                    qb = q1[d];
                }
                qreg[b][t] = uint(qa) | (uint(qb) << 16);
            }
    }

    // O^T tiles: dimension 8 d + fm of rows (row, row+1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    float2 row_max(-INFINITY), row_sum(0.0f);

    const uint tid = sg * 32 + lane;
    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Cooperative staged load: two uint4 per thread apiece for K
        // and V. D=72: chunks 0..8 carry the 72 real halves (K's
        // chunks 9..15 are zero-filled; V's are skipped — the PV loop
        // never reads past dim 72). The token index rides the low
        // bits (st = li & 31) so the V scatter's consecutive lanes hit
        // consecutive banks. Tail tokens clamp to the last real row
        // (finite; the softmax masks them, and 0 x finite never
        // poisons the PV products).
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint li = tid + 256 * j;   // 0..511
            const uint st = li & 31;         // staged token 0..31
            const uint chunk = li >> 5;      // uint4 column 0..15
            const uint src = min(token_start + st, S - 1);
            // D=72: chunks >= D/8 (dims >= 72) are zero-filled — the
            // b=1 QK block reads them as structural zeros. The guard
            // keeps the load inside the 72-half device row.
            uint4 kw;
            if (chunk < D / 8)
                kw = *reinterpret_cast<device const uint4 *>(
                    k_base + ulong(src) * args.k_row_stride + chunk * 8);
            else
                kw = uint4(0);
            tg_K[st * (KS / 8) + chunk] = kw;
        }
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint li = tid + 256 * j;
            const uint st = li & 31;
            const uint chunk = li >> 5;
            const uint src = min(token_start + st, S - 1);
            // D=72: chunks >= D/8 (dims >= 72) are never staged — the
            // PV loop reads only dims < D, and the guard keeps the
            // load inside the 72-half device row.
            if (chunk < D / 8) {
                const uint4 vw =
                    *reinterpret_cast<device const uint4 *>(
                        v_base + ulong(src) * args.k_row_stride +
                        chunk * 8);
                // Fold the V transpose into staging (E4-style):
                // scatter this token row's eight value halves to
                // their dim-major slots.
                const uint d0 = chunk * 8;
                tg_VTs[(d0 + 0) * N + st] = ushort(vw.x);
                tg_VTs[(d0 + 1) * N + st] = ushort(vw.x >> 16);
                tg_VTs[(d0 + 2) * N + st] = ushort(vw.y);
                tg_VTs[(d0 + 3) * N + st] = ushort(vw.y >> 16);
                tg_VTs[(d0 + 4) * N + st] = ushort(vw.z);
                tg_VTs[(d0 + 5) * N + st] = ushort(vw.z >> 16);
                tg_VTs[(d0 + 6) * N + st] = ushort(vw.w);
                tg_VTs[(d0 + 7) * N + st] = ushort(vw.w >> 16);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T tiles s: one staged K read per (b, s); each tile sums
        // its (b, t) steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < (D + 63) / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one staged key
                // token, consumed two per QK step.
                const uint token = h3_attn_page_token(fm, s);
                const uint kx = token * (KS / 8) + 8 * b + fn;
                const uint4 low = tg_K[kx];
                const uint4 high = tg_K[kx + 1];
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    // D=72: the tail block's steps t >= 4 read
                    // structural zero operands (block-local dims
                    // 8..13 are past the 8-dim tail — zero-filled
                    // K columns and guarded Q load), so they are
                    // skipped; the b loop's compile-time bound lets
                    // this fold per block.
                    if (b != 0 && t >= 4) continue;
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    const float2 ka = h3_halves_bf16_emu(wa, wb, t & 1);
                    h3_mma_acc(scores[s], ka,
                                     h3_pair_bf16_emu(qreg[b][t]));
                }
            }

        // Online softmax in the log2 domain: args.scale arrives
        // pre-multiplied by log2(e) (staged host contract), so exp2
        // is the native SFU path. Mask the sequence tail; masked
        // tokens never contribute, whatever the staged buffers hold.
        // fp32 end to end, as the emu route's other structures do.
        bool seen[4];
        float2 local_max(-INFINITY), local_sum(0.0f);
        // Probabilities stay fp32 for both the denominator and the
        // PV MMA (the direct kernel's choice; bf16 P would lose
        // mantissa).
        float2 wh[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(seen[s] ? score.x : -INFINITY,
                               seen[s] ? score.y : -INFINITY);
            local_max = max(local_max, scores[s]);
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of
        // these rows live on those lanes.
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 4));
        local_max = max(local_max, simd_shuffle_xor(local_max, 16));
        const float2 next_max = max(row_max, local_max);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn].
            float2 p(seen[s] ? exp2(scores[s].x - next_max.x) : 0.0f,
                     seen[s] ? exp2(scores[s].y - next_max.y) : 0.0f);
            wh[s] = p;
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 4);
        local_sum += simd_shuffle_xor(local_sum, 16);
        const float2 rescale(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f : exp2(row_max.x - next_max.x),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f : exp2(row_max.y - next_max.y));
        row_sum = row_sum * rescale + local_sum;
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T x P^T. tg_VT is dim-major (E5.1), so this
        // lane's eight value tokens (4 fn .. 4 fn + 7) at dimension
        // 8 d + fm are one aligned uint4 read, unpacked in registers
        // into the same four MMA-step pairs the staged family uses.
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            const uint t0 = 4 * fn;
            const uint4 v = tg_VT[(dim * N + t0) / 8];
            const float2 va = h3_halves_bf16_emu(v.x, v.y, false);
            const float2 vb = h3_halves_bf16_emu(v.x, v.y, true);
            const float2 vc = h3_halves_bf16_emu(v.z, v.w, false);
            const float2 vd = h3_halves_bf16_emu(v.z, v.w, true);
            h3_mma_acc(output_acc[d], va, wh[0]);
            h3_mma_acc(output_acc[d], vb, wh[1]);
            h3_mma_acc(output_acc[d], vc, wh[2]);
            h3_mma_acc(output_acc[d], vd, wh[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize the finished rows and store bf16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].x * inv0);
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].y * inv1);
    }
}
// =====================================================================
// K7 increment 15b, f16 twin: the eight-simdgroup staged structure
// with the f16 route's numerics — packed half operands (hardware
// half x half MMA, fp32 accumulate), the running maximum and the
// per-tile max/sum riding packed (E6.3: a common shift of the max
// cancels in the normalized softmax), probabilities cast to packed
// half for both the PV MMA and the denominator, one packed shuffle
// per reduction step. Structure is h3_sdpa_flash_staged8_emu_bf16's
// line for line minus the widening: one row pair per lane at eight
// simdgroups / 256 threads, K token-major staged, V dim-major with
// the transpose folded into the conflict-free cooperative load.
// Measured against h3_sdpa_flash_f16 (4-sg staged) and the direct
// kernel under H3_FLASH_F16_MODE=staged8. Same family limits: never
// exceed 12 simdgroups (the Apple7 driver silently drops the
// dispatch at thirteen); grid {ceil(sequence / 64), heads}, 256.
// =====================================================================

kernel void h3_sdpa_flash_staged8_f16(device const ushort *query [[buffer(0)]],
                               device const ushort *key [[buffer(1)]],
                               device const ushort *value [[buffer(2)]],
                               device ushort *output [[buffer(3)]],
                               constant sdpa_flash_args &args [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128;   // head_dim (host gate)
    constexpr uint N = 32;    // key tile
    constexpr uint KS = 136;  // staged row stride in halves: 128 + 8 pad
    // Staged K tile, token-major with bank-spread rows (17 uint4 per
    // row keeps the padding odd); V staged dim-major below (E5.1).
    threadgroup uint4 tg_K[N * KS / 8];
    threadgroup uint4 tg_VT[(D + 8) * N / 8];
    threadgroup ushort *tg_VTs =
        reinterpret_cast<threadgroup ushort *>(tg_VT);

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // This lane's fused query rows are row and row + 1. Padded rows
    // clamp to the last real row; their outputs are never stored.
    const uint row = tg.x * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    // V has the same [row, head, dim] layout as K (raw value buffer;
    // this variant stages it directly, so there is no V^T pre-pass).
    device const ushort *v_base = value + ulong(head) * args.k_head_stride;
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments in registers: [64-dim block][QK step], f16
    // (row, row+1) pairs — no threadgroup staging.
    uint qreg[D / 64][8];
    {
        device const ushort *q0 = q_base + qrow0 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow1 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles: dimension 8 d + fm of rows (row, row+1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    // E6.3: the running maximum rides packed; row_sum stays fp32 —
    // it accumulates over every tile.
    vec<half, 2> row_max(-INFINITY);
    float2 row_sum(0.0f);

    const uint tid = sg * 32 + lane;
    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Cooperative staged load: 32 x 128 halves = 512 uint4 each
        // for K and V, two per thread apiece. The token index rides
        // the low bits (st = li & 31) so the V scatter's consecutive
        // lanes hit consecutive banks. Tail tokens clamp to the last
        // real row (finite; the softmax masks them, and 0 x finite
        // never poisons the PV products).
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint li = tid + 256 * j;   // 0..511
            const uint st = li & 31;         // staged token 0..31
            const uint chunk = li >> 5;      // uint4 column 0..15
            const uint src = min(token_start + st, S - 1);
            const uint4 kw =
                *reinterpret_cast<device const uint4 *>(
                    k_base + ulong(src) * args.k_row_stride + chunk * 8);
            tg_K[st * (KS / 8) + chunk] = kw;
        }
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint li = tid + 256 * j;
            const uint st = li & 31;
            const uint chunk = li >> 5;
            const uint src = min(token_start + st, S - 1);
            const uint4 vw =
                *reinterpret_cast<device const uint4 *>(
                    v_base + ulong(src) * args.k_row_stride + chunk * 8);
            // Fold the V transpose into staging (E4-style): scatter
            // this token row's eight value halves to their dim-major
            // slots.
            const uint d0 = chunk * 8;
            tg_VTs[(d0 + 0) * N + st] = ushort(vw.x);
            tg_VTs[(d0 + 1) * N + st] = ushort(vw.x >> 16);
            tg_VTs[(d0 + 2) * N + st] = ushort(vw.y);
            tg_VTs[(d0 + 3) * N + st] = ushort(vw.y >> 16);
            tg_VTs[(d0 + 4) * N + st] = ushort(vw.z);
            tg_VTs[(d0 + 5) * N + st] = ushort(vw.z >> 16);
            tg_VTs[(d0 + 6) * N + st] = ushort(vw.w);
            tg_VTs[(d0 + 7) * N + st] = ushort(vw.w >> 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T tiles s: one staged K read per (b, s); each tile sums
        // its (b, t) steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one staged key
                // token, consumed two per QK step.
                const uint token = h3_attn_page_token(fm, s);
                const uint kx = token * (KS / 8) + 8 * b + fn;
                const uint4 low = tg_K[kx];
                const uint4 high = tg_K[kx + 1];
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    const vec<half, 2> ka = h3_halves_f16(wa, wb, t & 1);
                    h3_mma_acc<half>(scores[s], ka,
                                     h3_pair_f16(qreg[b][t]));
                }
            }

        // Online softmax in the log2 domain: args.scale arrives
        // pre-multiplied by log2(e) (staged host contract), so exp2
        // is the native SFU path. Mask the sequence tail; masked
        // tokens never contribute, whatever the staged buffers hold.
        bool seen[4];
        // E6.3: per-tile max and sum live packed (see row_max).
        vec<half, 2> local_max(-INFINITY), local_sum(0.0f);
        vec<half, 2> next_max;
        float2 rescale;
        // E6: probabilities cast to packed half for the PV MMA (the
        // fp32 row sum below still accumulates the uncast values).
        vec<half, 2> wh[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(seen[s] ? score.x : -INFINITY,
                               seen[s] ? score.y : -INFINITY);
            local_max = max(local_max,
                            vec<half, 2>(half(scores[s].x),
                                         half(scores[s].y)));
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of
        // these rows live on those lanes. E6.3: one packed shuffle
        // per step.
        local_max = max(local_max, h3_shfl_xor_f16x2(local_max, 2));
        local_max = max(local_max, h3_shfl_xor_f16x2(local_max, 4));
        local_max = max(local_max, h3_shfl_xor_f16x2(local_max, 16));
        next_max = max(row_max, local_max);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. E6: the packed-half probability
            // feeds the PV MMA; E6.3 also feeds it to the packed row
            // sum, so the denominator uses exactly the values the MMA
            // summed.
            vec<half, 2> p(
                seen[s] ? half(exp2(scores[s].x -
                                   float(next_max.x)))
                        : half(0.0f),
                seen[s] ? half(exp2(scores[s].y -
                                   float(next_max.y)))
                        : half(0.0f));
            wh[s] = p;
            local_sum += p;
        }
        local_sum += h3_shfl_xor_f16x2(local_sum, 2);
        local_sum += h3_shfl_xor_f16x2(local_sum, 4);
        local_sum += h3_shfl_xor_f16x2(local_sum, 16);
        rescale = float2(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f
                : exp2(float(row_max.x - next_max.x)),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f
                : exp2(float(row_max.y - next_max.y)));
        row_sum = row_sum * rescale +
                   float2(float(local_sum.x), float(local_sum.y));
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T x P^T. tg_VT is dim-major (E5.1), so this
        // lane's eight value tokens (4 fn .. 4 fn + 7) at dimension
        // 8 d + fm are one aligned uint4 read, unpacked in registers
        // into the same four MMA-step pairs the staged family uses.
        // E6: operands stay packed half (hardware half x half MMA,
        // fp32 accumulate); P is the wh[] cast from the softmax.
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            const uint t0 = 4 * fn;
            const uint4 v = tg_VT[(dim * N + t0) / 8];
            const vec<half, 2> va(as_type<half>(ushort(v.x)),
                                  as_type<half>(ushort(v.y)));
            const vec<half, 2> vb(as_type<half>(ushort(v.x >> 16)),
                                  as_type<half>(ushort(v.y >> 16)));
            const vec<half, 2> vc(as_type<half>(ushort(v.z)),
                                  as_type<half>(ushort(v.w)));
            const vec<half, 2> vd(as_type<half>(ushort(v.z >> 16)),
                                  as_type<half>(ushort(v.w >> 16)));
            h3_mma_acc<half>(output_acc[d], va, wh[0]);
            h3_mma_acc<half>(output_acc[d], vb, wh[1]);
            h3_mma_acc<half>(output_acc[d], vc, wh[2]);
            h3_mma_acc<half>(output_acc[d], vd, wh[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize the finished rows and store fp16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                h3_f32_to_f16(output_acc[d].x * inv0);
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                h3_f32_to_f16(output_acc[d].y * inv1);
    }
}

// V [head, row, dim] -> V^T [head, dim, token], tokens padded (zeroed)
// to a multiple of 32 so the flash kernel's contiguous value runs never
// read past the buffer or see uninitialized bytes (a NaN in V^T would
// poison the masked PV products). One 32 x 32 tile per threadgroup
// through a padded staging buffer: coalesced uint4 global loads,
// conflict-free scalar staging writes, coalesced uint4 global stores.
// Dtype-neutral: moves raw 16-bit words, shared by the bf16 and f16
// flash paths (renamed from h3_sdpa_vt_bf16 when the f16 twin landed).
kernel void h3_sdpa_vt_u16(device const ushort *value [[buffer(0)]],
                            device ushort *vt [[buffer(1)]],
                            constant sdpa_vt_args &args [[buffer(2)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint D = 128; // head_dim (host gate)
    constexpr uint T = 32;  // tokens and dims per tile
    threadgroup ushort stage[T * (T + 1)]; // padded: conflict-free writes
    const uint token0 = tg.x * T;
    const uint dim0 = tg.y * T;
    const uint head = tg.z;

    // Phase 1: load a 32 x 32 (token, dim) tile, stage token-major.
    {
        const uint token_row = tid >> 2;   // 0..31
        const uint dim_chunk = tid & 3;    // eight dims each
        const uint token = token0 + token_row;
        threadgroup ushort *dst =
            stage + token_row * (T + 1) + 8 * dim_chunk;
        if (token < args.sequence) {
            device const ushort *src =
                value + ulong(head) * args.v_head_stride +
                ulong(token) * args.v_row_stride + dim0 + 8 * dim_chunk;
            const uint4 words =
                *reinterpret_cast<device const uint4 *>(src);
            dst[0] = ushort(words.x);
            dst[1] = ushort(words.x >> 16);
            dst[2] = ushort(words.y);
            dst[3] = ushort(words.y >> 16);
            dst[4] = ushort(words.z);
            dst[5] = ushort(words.z >> 16);
            dst[6] = ushort(words.w);
            dst[7] = ushort(words.w >> 16);
        } else {
            for (uint i = 0; i < 8; ++i) dst[i] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: store 32 dims x eight contiguous tokens as uint4 rows.
    {
        const uint dim = tid >> 2;         // 0..31
        const uint token_chunk = tid & 3;  // eight tokens each
        const uint token = token0 + 8 * token_chunk;
        device ushort *dst =
            vt + ulong(head) * (D * args.vt_dim_stride) +
            ulong(dim0 + dim) * args.vt_dim_stride + token;
        ushort vals[8];
        for (uint i = 0; i < 8; ++i)
            vals[i] = stage[(8 * token_chunk + i) * (T + 1) + dim];
        *reinterpret_cast<device uint4 *>(dst) =
            uint4(uint(vals[0]) | (uint(vals[1]) << 16),
                  uint(vals[2]) | (uint(vals[3]) << 16),
                  uint(vals[4]) | (uint(vals[5]) << 16),
                  uint(vals[6]) | (uint(vals[7]) << 16));
    }
}

// K7 increment 17: the f32 twin of h3_sdpa_vt_u16, batched — the V^T
// pre-pass for the audio VAE encoder's causal D=256 flash kernel
// (h3_sdpa_flash_d256_causal_direct_f32). Same 32 x 32 tile
// transpose with the padding zeros past the sequence; the differences
// are the width (float in, float out — two float4 stores per thread
// in phase 2) and the layout: grid z runs heads * batch and the
// scratch slab index is tg.z itself, so the slab order is
// [batch][head][dim][token] — the flash kernel reads
// (batch * heads + head) * head_dim * vt_dim_stride. The batch-1
// vt_u16 keeps its own [head][dim][token] layout (identical at
// batch 1) and ignores the new heads field.
kernel void h3_sdpa_vt_f32(device const float *value [[buffer(0)]],
                            device float *vt [[buffer(1)]],
                            constant sdpa_vt_args &args [[buffer(2)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint D = 256; // head_dim (host gate)
    constexpr uint T = 32;  // tokens and dims per tile
    threadgroup float stage[T * (T + 1)]; // padded: conflict-free writes
    const uint token0 = tg.x * T;
    const uint dim0 = tg.y * T;
    const uint head = tg.z % args.heads;
    const uint batch = tg.z / args.heads;

    // Phase 1: load a 32 x 32 (token, dim) tile, stage token-major.
    {
        const uint token_row = tid >> 2;   // 0..31
        const uint dim_chunk = tid & 3;    // eight dims each
        const uint token = token0 + token_row;
        float *dst = stage + token_row * (T + 1) + 8 * dim_chunk;
        if (token < args.sequence) {
            device const float *src =
                value + ulong(batch) * (ulong(args.sequence) *
                                        args.v_row_stride) +
                ulong(head) * args.v_head_stride +
                ulong(token) * args.v_row_stride + dim0 + 8 * dim_chunk;
            const float4 w0 =
                *reinterpret_cast<device const float4 *>(src);
            const float4 w1 =
                *reinterpret_cast<device const float4 *>(src + 4);
            dst[0] = w0.x; dst[1] = w0.y; dst[2] = w0.z; dst[3] = w0.w;
            dst[4] = w1.x; dst[5] = w1.y; dst[6] = w1.z; dst[7] = w1.w;
        } else {
            for (uint i = 0; i < 8; ++i) dst[i] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: store 32 dims x eight contiguous tokens as float4 rows.
    {
        const uint dim = tid >> 2;         // 0..31
        const uint token_chunk = tid & 3;  // eight tokens each
        const uint token = token0 + 8 * token_chunk;
        float *dst =
            vt + ulong(tg.z) * (D * args.vt_dim_stride) +
            ulong(dim0 + dim) * args.vt_dim_stride + token;
        float vals[8];
        for (uint i = 0; i < 8; ++i)
            vals[i] = stage[(8 * token_chunk + i) * (T + 1) + dim];
        *reinterpret_cast<device float4 *>(dst) =
            float4(vals[0], vals[1], vals[2], vals[3]);
        *reinterpret_cast<device float4 *>(dst + 4) =
            float4(vals[4], vals[5], vals[6], vals[7]);
    }
}

// =====================================================================
// K7 increment 15: f32 twin of the staged flash family, instantiated
// at head_dim 64 for the video VAE decoder's attention (f32,
// non-causal, batch 1 — the flash family's D=128 gate never covered
// it). Structure: the E5 staged tile (K token-major with 17-float4
// rows, V dim-major with the transpose folded into the cooperative
// load — each tile is read from device memory once per threadgroup
// instead of once per simdgroup) at the direct family's eight
// simdgroups / 256 threads / one row pair per lane. The measurement
// that shaped it (2026-12-14, video-VAE shapes vs the MPSGraph):
// the device-direct f32 port latency-serialized its V^T loads
// (~2.8 us per core tile, PV 64% of kernel time); the four-simdgroup
// staged port fixed the loads but ran the MMAs at ~6.7 cycles each
// (four warps cannot hide the MMA issue latency); eight warps with
// staged operands is the combination that lands near the graph.
// The fragment algebra is the emu direct kernel's: fp32 MMAs, the
// S^T/P^T fragment handoff, fp32 online softmax in the exp2 domain
// (the staged host contract pre-multiplies the scale by log2(e));
// per-lane element mappings are identical — QK step t consumes key
// elements of one 64-dimension block at 8*(t>>2) + 4*((t>>1)&1) +
// (t&1) and +2, spelled as float4 component picks (ws[t>>1], x/z or
// y/w) so nothing spills; PV consumes the staged V^T tokens
// 4*(i>>1) + (i&1) and +2 of the lane's eight-token run. Threadgroup
// memory is 17.5 KiB (8.5 K staged K + 9 K staged V^T). Grid:
// {ceil(sequence / 64), heads}, 256 threads.
// =====================================================================

kernel void h3_sdpa_flash_staged_f32(device const float *query [[buffer(0)]],
                           device const float *key [[buffer(1)]],
                           device const float *value [[buffer(2)]],
                           device float *output [[buffer(3)]],
                           constant sdpa_flash_args &args [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 64;   // head_dim (host gate)
    constexpr uint N = 32;   // key tile
    constexpr uint KS = 68;  // staged K row stride in floats: 64 + 4 pad
    // Staged K tile, token-major with bank-spread rows (17 float4 per
    // row keeps the padding odd); V staged dim-major below (E5.1).
    threadgroup float4 tg_K[N * KS / 4];
    // V staged dim-major (the transpose folded into the cooperative
    // load, E4-style): 64 dim rows x 32 tokens, 36-float rows keep
    // every lane's eight-token PV read two aligned float4.
    threadgroup float4 tg_VT[D * (N + 4) / 4];
    threadgroup float *tg_VTs = reinterpret_cast<threadgroup float *>(tg_VT);

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // This lane's fused query rows are row and row + 1, the columns
    // of its fragments (as the direct family's tile). Padded rows
    // clamp to the last real row; their outputs are never stored.
    const uint row = tg.x * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const float *q_base = query + ulong(head) * args.q_head_stride;
    device const float *k_base = key + ulong(head) * args.k_head_stride;
    // V has the same [row, head, dim] layout as K (raw value buffer;
    // this variant stages it directly, so there is no V^T pre-pass).
    device const float *v_base = value + ulong(head) * args.k_head_stride;
    device float *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments in registers: (row, row+1) float2 pairs per QK
    // step — no threadgroup staging.
    float2 qreg[8];
    {
        device const float *q0 = q_base + qrow0 * args.q_row_stride;
        device const float *q1 = q_base + qrow1 * args.q_row_stride;
#pragma unroll
        for (uint t = 0; t < 8; ++t) {
            const uint d = h3_attn_block_dimension(fm, t);
            qreg[t] = float2(q0[d], q1[d]);
        }
    }

    // O^T tiles: dimension 8 d + fm of rows (row, row + 1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    float2 row_max(-INFINITY), row_sum(0.0f);

    const uint tid = sg * 32 + lane;
    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Cooperative staged load: 32 x 64 floats = 512 float4 each
        // for K and V, two per thread apiece. The token index rides
        // the low bits (st = li & 31) so the V scatter's consecutive
        // lanes hit consecutive banks. Tail tokens clamp to the last
        // real row (finite; the softmax masks them, and 0 x finite
        // never poisons the PV products).
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint li = tid + 256 * j;   // 0..511
            const uint st = li & 31;         // staged token 0..31
            const uint chunk = li >> 5;      // float4 column 0..15
            const uint src = min(token_start + st, S - 1);
            const float4 kw =
                *reinterpret_cast<device const float4 *>(
                    k_base + ulong(src) * args.k_row_stride + chunk * 4);
            const float4 vw =
                *reinterpret_cast<device const float4 *>(
                    v_base + ulong(src) * args.k_row_stride + chunk * 4);
            tg_K[st * (KS / 4) + chunk] = kw;
            // Fold the V transpose into staging (E4-style): scatter
            // this token row's four value floats to their dim-major
            // slots.
            const uint d0 = chunk * 4;
            tg_VTs[(d0 + 0) * (N + 4) + st] = vw.x;
            tg_VTs[(d0 + 1) * (N + 4) + st] = vw.y;
            tg_VTs[(d0 + 2) * (N + 4) + st] = vw.z;
            tg_VTs[(d0 + 3) * (N + 4) + st] = vw.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T tiles s: one staged K read per s; each tile sums its t
        // steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // This lane's sixteen key elements of the one 64-dimension
            // block: dimensions 8 fn .. 8 fn + 15 of one staged key
            // token, consumed two per QK step as float4 component
            // picks (the no-array style) so nothing spills.
            const uint token = h3_attn_page_token(fm, s);
            const uint kx = token * (KS / 4) + 2 * fn;
            const float4 ws[4] = {tg_K[kx], tg_K[kx + 1],
                                  tg_K[kx + 2], tg_K[kx + 3]};
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const float4 w = ws[t >> 1];
                h3_mma_acc(scores[s],
                           (t & 1) ? float2(w.y, w.w) : float2(w.x, w.z),
                           qreg[t]);
            }
        }

        // Online softmax in the log2 domain: args.scale arrives
        // pre-multiplied by log2(e) (staged host contract), so exp2
        // is the native SFU path. Mask the sequence tail; masked
        // tokens never contribute, whatever the staged buffers hold.
        bool seen[4];
        float2 local_max(-INFINITY);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(seen[s] ? score.x : -INFINITY,
                               seen[s] ? score.y : -INFINITY);
            local_max = max(local_max, scores[s]);
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of
        // these rows live on those lanes.
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 4));
        local_max = max(local_max, simd_shuffle_xor(local_max, 16));
        const float2 next_max = max(row_max, local_max);
        float2 weights[4];
        float2 local_sum(0.0f);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. Probabilities stay fp32.
            float2 p(seen[s] ? exp2(scores[s].x - next_max.x) : 0.0f,
                     seen[s] ? exp2(scores[s].y - next_max.y) : 0.0f);
            weights[s] = p;
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 4);
        local_sum += simd_shuffle_xor(local_sum, 16);
        const float2 rescale(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f : exp2(row_max.x - next_max.x),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f : exp2(row_max.y - next_max.y));
        row_sum = row_sum * rescale + local_sum;
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T x P^T. tg_VT is dim-major (E5.1), so this
        // lane's eight value tokens (4 fn .. 4 fn + 7) at dimension
        // 8 d + fm are two aligned float4 reads, consumed as the same
        // four MMA-step pairs the direct kernel uses.
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            const uint t0 = 4 * fn;
            const float4 lo =
                *reinterpret_cast<threadgroup const float4 *>(
                    tg_VT + (dim * (N + 4) + t0) / 4);
            const float4 hi =
                *reinterpret_cast<threadgroup const float4 *>(
                    tg_VT + (dim * (N + 4) + t0) / 4 + 1);
            h3_mma_acc(output_acc[d], float2(lo.x, lo.z), weights[0]);
            h3_mma_acc(output_acc[d], float2(lo.y, lo.w), weights[1]);
            h3_mma_acc(output_acc[d], float2(hi.x, hi.z), weights[2]);
            h3_mma_acc(output_acc[d], float2(hi.y, hi.w), weights[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize the finished rows and store f32. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                output_acc[d].x * inv0;
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                output_acc[d].y * inv1;
    }
}

// =====================================================================
// K7 increment 17: the device-direct causal f32 kernel at head_dim
// 256 — the audio VAE encoder's attention (f32, 8 heads, causal,
// batch 2, head_dim 256 = LATENT_DIM / ENCODER_HEADS), the last SDPA
// graph surface. Staged K is infeasible at this D: a 32-token x 256
// dim f32 K tile is 32 KiB — the entire Apple7 threadgroup budget —
// and the emu-direct qstage trick (Q fragments in per-lane
// threadgroup words) would need the same 32 KiB at D=256 f32 (eight
// simdgroups x 32 lanes x 32 steps x 4 B). So: device-direct (K read
// straight from device in the QK loop, V^T from the batched f32
// pre-pass scratch), Q fragments in registers (qreg[4][8] float2 —
// the spill risk the measurement grades; the fallbacks are a
// per-block reload inside the tile loop and an inline per-step
// load), and the causal mask per batch: the row index is lane-local
// once the bases carry the batch offset, so keys never leak across
// batches (a global row index would).
//
// The fragment algebra is h3_sdpa_flash_emu_direct_bf16's at f32
// width: fp32 MMAs, the S^T/P^T fragment handoff, fp32 online
// softmax with fast::exp on the raw scale (the direct host contract —
// the exp2/log2e domain belongs to the staged variants), per-lane
// element mappings identical — QK step t consumes key elements of
// one 64-dimension block at 8 fn .. 8 fn + 15, spelled as float4
// component picks (ws[t>>1], x/z or y/w) so nothing spills; PV
// consumes the V^T tokens 4 fn .. 4 fn + 7 of the lane's dimension
// row 8 d + fm, two aligned float4 per step.
//
// Causal tile skip: a tile whose first token is past the lane's
// second row (token_start > row + 1) is fully masked — every score
// -INF, p = 0, zero contribution — and row_max stays finite from
// tile 0 (token 0 is visible to every real row), so the break is
// exactly equivalent. There are no barriers in the tile chain
// (device-direct), so lanes break independently.
//
// Batch rides grid z (tg.z): the Q/K/V/O bases carry tg.z *
// sequence * row_stride, and the V^T scratch is
// [batch][head][dim][vt_stride] (h3_sdpa_vt_f32). Threadgroup memory:
// none. Grid: {ceil(sequence / 64), heads, batch}, 256 threads —
// eight simdgroups, within the Apple7 twelve-simdgroup cap (the
// driver silently drops the dispatch at thirteen, 2026-12-10).
// =====================================================================

kernel void h3_sdpa_flash_d256_causal_direct_f32(device const float *query [[buffer(0)]],
                           device const float *key [[buffer(1)]],
                           device const float *vt [[buffer(2)]],
                           device float *output [[buffer(3)]],
                           constant sdpa_flash_args &args [[buffer(4)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 256; // head_dim (host gate)
    constexpr uint N = 32;  // key tile

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    const uint batch = tg.z;
    // This lane's fused query rows are row and row + 1, the columns
    // of its fragments (as the direct family's tile). Padded rows
    // (row >= S) clamp to the last real row; their outputs are never
    // stored. Row blocks dispatch in REVERSE tg.x order: the causal
    // tile skip makes the last row block the heaviest (it walks
    // every tile while the first walks one), and threadgroups
    // dispatch in linear order — handing the heavy blocks the low
    // linear ids starts them first, so the grid's tail is light
    // work instead of the heaviest threadgroup landing last.
    const uint row_block = (S + 63) / 64 - 1 - tg.x;
    const uint row = row_block * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const float *q_base =
        query + ulong(batch) * (ulong(S) * args.q_row_stride) +
        ulong(head) * args.q_head_stride;
    device const float *k_base =
        key + ulong(batch) * (ulong(S) * args.k_row_stride) +
        ulong(head) * args.k_head_stride;
    device const float *vt_base =
        vt + (ulong(batch) * args.heads + head) * (D * args.vt_dim_stride);
    device float *o_base =
        output + ulong(batch) * (ulong(S) * args.o_row_stride) +
        ulong(head) * args.o_head_stride;

    // Q row bases for the per-block fragment reload (the
    // register-pressure fallback: a qreg[4][8] float2 array live
    // across the whole tile loop is ~64 registers on top of the
    // output_acc[32] — the inc-15 lesson says the compiler stops
    // hoisting the PV float4 loads somewhere near ~120 live
    // registers. A per-block window of eight float2 keeps ~16
    // live; the Q rows stay hot in cache across the reloads. If
    // the compiler hoists the reloads anyway, this costs nothing.)
    device const float *q0 = q_base + qrow0 * args.q_row_stride;
    device const float *q1 = q_base + qrow1 * args.q_row_stride;

    // O^T tiles: dimension 8 d + fm of rows (row, row + 1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    float2 row_max(-INFINITY), row_sum(0.0f);

    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Causal tile skip (see the header): fully-masked tiles are
        // provably zero-contribution; row_max is finite from tile 0.
        if (token_start > row + 1) break;

        // S^T tile s: tokens token_start + page_token(fm, s) x rows
        // (row, row+1), each tile summing its (b, t) steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b) {
            // This block's Q^T fragments: (row, row+1) float2 pairs
            // per QK step, reloaded per tile (see the q0/q1 comment).
            float2 qreg[8];
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[t] = float2(q0[d], q1[d]);
            }
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one
                // 64-dimension block: dimensions 8 fn .. 8 fn + 15 of
                // one key token, consumed two per QK step. The token
                // clamps to the last real row; a masked key's values
                // never reach the softmax.
                const uint token =
                    min(token_start + h3_attn_page_token(fm, s), S - 1);
                device const float *keys =
                    k_base + ulong(token) * args.k_row_stride + 64 * b +
                    8 * fn;
                const float4 ws[4] = {
                    *reinterpret_cast<device const float4 *>(keys),
                    *reinterpret_cast<device const float4 *>(keys + 4),
                    *reinterpret_cast<device const float4 *>(keys + 8),
                    *reinterpret_cast<device const float4 *>(keys + 12)};
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const float4 w = ws[t >> 1];
                    h3_mma_acc(scores[s],
                               (t & 1) ? float2(w.y, w.w)
                                       : float2(w.x, w.z),
                               qreg[t]);
                }
            }
        }

        // Online softmax: scale, then mask the sequence tail AND the
        // causal future. The row index is lane-local (the bases carry
        // the batch offset), so the mask cannot leak keys across
        // batches; padded rows (row >= S) see the whole sequence,
        // which is finite and never stored.
        bool seen_x[4], seen_y[4];
        float2 local_max(-INFINITY);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            const bool sx = token < S && token <= row;
            const bool sy = token < S && token <= row + 1;
            seen_x[s] = sx;
            seen_y[s] = sy;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(sx ? score.x : -INFINITY,
                               sy ? score.y : -INFINITY);
            local_max = max(local_max, scores[s]);
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of
        // these rows live on those lanes.
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 4));
        local_max = max(local_max, simd_shuffle_xor(local_max, 16));
        const float2 next_max = max(row_max, local_max);
        float2 weights[4];
        float2 local_sum(0.0f);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. Probabilities stay fp32.
            float2 p(seen_x[s] ? fast::exp(scores[s].x - next_max.x)
                               : 0.0f,
                     seen_y[s] ? fast::exp(scores[s].y - next_max.y)
                               : 0.0f);
            weights[s] = p;
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 4);
        local_sum += simd_shuffle_xor(local_sum, 16);
        const float2 rescale(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f : fast::exp(row_max.x - next_max.x),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f : fast::exp(row_max.y - next_max.y));
        row_sum = row_sum * rescale + local_sum;
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T (dimensions 8 d + fm, tokens) x P^T; V^T
        // is [batch, head, dim, token] with dim stride
        // vt_dim_stride, so this lane's eight value tokens are one
        // contiguous run (tokens 4 fn .. 4 fn + 7; the pre-pass
        // zero-pads past the sequence, and a masked token's weight
        // is 0, so 0 x finite never poisons the products). The steps
        // are spelled out (splash: a nested loop leaves the step
        // index dynamic, which costs up to 20% in bf16).
        device const float *value_row =
            vt_base + ulong(fm) * args.vt_dim_stride + token_start +
            4 * fn;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            device const float *row_p =
                value_row + ulong(d * 8) * args.vt_dim_stride;
            const float4 lo =
                *reinterpret_cast<device const float4 *>(row_p);
            const float4 hi =
                *reinterpret_cast<device const float4 *>(row_p + 4);
            h3_mma_acc(output_acc[d], float2(lo.x, lo.z), weights[0]);
            h3_mma_acc(output_acc[d], float2(lo.y, lo.w), weights[1]);
            h3_mma_acc(output_acc[d], float2(hi.x, hi.z), weights[2]);
            h3_mma_acc(output_acc[d], float2(hi.y, hi.w), weights[3]);
        }
    }

    // Normalize the finished rows and store f32. A valid row always
    // sees at least one key (token 0 under the causal mask), so
    // row_sum is positive; the guard only covers the padded rows,
    // which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                output_acc[d].x * inv0;
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                output_acc[d].y * inv1;
    }
}

#endif /* H3_GPU_FAMILY >= 7 (SDPA flash) */

kernel void h3_transpose_f32(device const float *input [[buffer(0)]],
                             device float *output [[buffer(1)]],
                             constant uint &rows [[buffer(2)]],
                             constant uint &cols [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= rows || col >= cols) return;
    output[col * rows + row] = input[row * cols + col];
}

struct norm_args {
    uint rows;
    uint width;
    float epsilon;
};

struct qkv_args {
    uint sequence;
    uint heads;
    uint head_dim;
    uint rope_half;
    uint grouped;
    float epsilon;
};

kernel void h3_rms_norm_f32(device const float *input [[buffer(0)]],
                            device const float *weight [[buffer(1)]],
                            device float *output [[buffer(2)]],
                            constant norm_args &args [[buffer(3)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint3 thread_position [[thread_position_in_threadgroup]],
                            uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const float *x = input + row * args.width;
    float local_sum = 0.0f;
    for (uint k = tid; k < args.width; k += threads)
        local_sum = fma(x[k], x[k], local_sum);
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    for (uint column = tid; column < args.width; column += threads)
        output[row * args.width + column] = x[column] * inverse * weight[column];
}

struct scale_add_args { uint rows; uint width; };

kernel void h3_scale_add_f32(device const float *residual [[buffer(0)]],
                             device const float *branch [[buffer(1)]],
                             device const float *scale [[buffer(2)]],
                             device float *output [[buffer(3)]],
                             constant scale_add_args &args [[buffer(4)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint index = row * args.width + column;
    output[index] = residual[index] + branch[index] * scale[column];
}

kernel void h3_layer_norm_f32(device const float *input [[buffer(0)]],
                              device const float *weight [[buffer(1)]],
                              device const float *bias [[buffer(2)]],
                              device float *output [[buffer(3)]],
                              constant norm_args &args [[buffer(4)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint3 thread_position [[thread_position_in_threadgroup]],
                              uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const float *x = input + row * args.width;
    float local = 0.0f;
    for (uint k = tid; k < args.width; k += threads) local += x[k];
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = reductions[0] / float(args.width);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    local = 0.0f;
    for (uint k = tid; k < args.width; k += threads) {
        float centered = x[k] - mean;
        local = fma(centered, centered, local);
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    for (uint column = tid; column < args.width; column += threads)
        output[row * args.width + column] =
            (x[column] - mean) * inverse * weight[column] + bias[column];
}

kernel void h3_video_qkv_rope_f32(
                            device const float *qkv [[buffer(0)]],
                            device const float *rope_cos [[buffer(1)]],
                            device const float *rope_sin [[buffer(2)]],
                            device float *query [[buffer(3)]],
                            device float *key [[buffer(4)]],
                            device float *value [[buffer(5)]],
                            constant qkv_args &args [[buffer(6)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint dimension = gid.x;
    uint head = gid.y;
    uint row = gid.z;
    if (dimension >= args.head_dim || head >= args.heads || row >= args.sequence) return;
    uint base = (row * args.heads + head) * args.head_dim * 3;
    float q_sum = 0.0f, k_sum = 0.0f;
    for (uint d = 0; d < args.head_dim; d++) {
        float q = qkv[base + d];
        float k = qkv[base + args.head_dim + d];
        q_sum = fma(q, q, q_sum);
        k_sum = fma(k, k, k_sum);
    }
    float qi = rsqrt(q_sum / float(args.head_dim) + args.epsilon);
    float ki = rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    float q0 = qkv[base + dimension] * qi;
    float k0 = qkv[base + args.head_dim + dimension] * ki;
    if (dimension < args.rope_half) {
        uint pair = dimension + args.rope_half;
        float q1 = qkv[base + pair] * qi;
        float k1 = qkv[base + args.head_dim + pair] * ki;
        float c = rope_cos[row * args.rope_half + dimension];
        float s = rope_sin[row * args.rope_half + dimension];
        q0 = q0 * c - q1 * s;
        k0 = k0 * c - k1 * s;
    } else if (dimension < args.rope_half * 2) {
        uint pair = dimension - args.rope_half;
        float q1 = qkv[base + pair] * qi;
        float k1 = qkv[base + args.head_dim + pair] * ki;
        float c = rope_cos[row * args.rope_half + pair];
        float s = rope_sin[row * args.rope_half + pair];
        q0 = q0 * c + q1 * s;
        k0 = k0 * c + k1 * s;
    }
    uint output_index = (row * args.heads + head) * args.head_dim + dimension;
    query[output_index] = q0;
    key[output_index] = k0;
    value[output_index] = qkv[base + args.head_dim * 2 + dimension];
}

struct adaln_args {
    uint rows;
    uint width;
    uint slots;
    uint shift_slot;
    uint scale_slot;
    float epsilon;
};

kernel void h3_adaln_f32(device const float *input [[buffer(0)]],
                         device const float *weight [[buffer(1)]],
                         device const float *modulation [[buffer(2)]],
                         device const uint *row_map [[buffer(3)]],
                         device float *output [[buffer(4)]],
                         constant adaln_args &args [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    device const float *x = input + row * args.width;
    float sum = 0.0f;
    for (uint k = 0; k < args.width; k++) sum = fma(x[k], x[k], sum);
    float normalized = x[column] * rsqrt(sum / float(args.width) + args.epsilon) * weight[column];
    uint modulation_row = row_map[row];
    uint base = modulation_row * args.slots * args.width;
    float shift = modulation[base + args.shift_slot * args.width + column];
    float scale = modulation[base + args.scale_slot * args.width + column];
    output[row * args.width + column] = normalized * (1.0f + scale) + shift;
}

struct gate_args {
    uint rows;
    uint width;
    uint slots;
    uint gate_slot;
};

kernel void h3_gate_f32(device const float *residual [[buffer(0)]],
                        device const float *branch [[buffer(1)]],
                        device const float *modulation [[buffer(2)]],
                        device const uint *row_map [[buffer(3)]],
                        device float *output [[buffer(4)]],
                        constant gate_args &args [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint base = row_map[row] * args.slots * args.width;
    float gate = modulation[base + args.gate_slot * args.width + column];
    uint index = row * args.width + column;
    output[index] = residual[index] + branch[index] * gate;
}

kernel void h3_qkv_rope_f32(device const float *qkv [[buffer(0)]],
                            device const float *q_weight [[buffer(1)]],
                            device const float *k_weight [[buffer(2)]],
                            device const float *rope_cos [[buffer(3)]],
                            device const float *rope_sin [[buffer(4)]],
                            device float *query [[buffer(5)]],
                            device float *key [[buffer(6)]],
                            device float *value [[buffer(7)]],
                            constant qkv_args &args [[buffer(8)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint dimension = gid.x;
    uint head = gid.y;
    uint row = gid.z;
    if (dimension >= args.head_dim || head >= args.heads || row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = q_base + inner;
    uint v_base = q_base + inner * 2;
    if (args.grouped) {
        q_base = row_base + head * args.head_dim * 3;
        k_base = q_base + args.head_dim;
        v_base = k_base + args.head_dim;
    }
    float q_sum = 0.0f;
    float k_sum = 0.0f;
    for (uint d = 0; d < args.head_dim; d++) {
        float q = qkv[q_base + d];
        float k = qkv[k_base + d];
        q_sum = fma(q, q, q_sum);
        k_sum = fma(k, k, k_sum);
    }
    float q_inverse = rsqrt(q_sum / float(args.head_dim) + args.epsilon);
    float k_inverse = rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    float q0 = qkv[q_base + dimension] * q_inverse * q_weight[dimension];
    float k0 = qkv[k_base + dimension] * k_inverse * k_weight[dimension];
    if (dimension < args.rope_half) {
        uint pair = dimension + args.rope_half;
        float q1 = qkv[q_base + pair] * q_inverse * q_weight[pair];
        float k1 = qkv[k_base + pair] * k_inverse * k_weight[pair];
        float c = rope_cos[row * args.rope_half + dimension];
        float s = rope_sin[row * args.rope_half + dimension];
        q0 = q0 * c - q1 * s;
        k0 = k0 * c - k1 * s;
    } else if (dimension < args.rope_half * 2) {
        uint pair = dimension - args.rope_half;
        float q1 = qkv[q_base + pair] * q_inverse * q_weight[pair];
        float k1 = qkv[k_base + pair] * k_inverse * k_weight[pair];
        float c = rope_cos[row * args.rope_half + pair];
        float s = rope_sin[row * args.rope_half + pair];
        q0 = q0 * c + q1 * s;
        k0 = k0 * c + k1 * s;
    }
    uint output_index = (row * args.heads + head) * args.head_dim + dimension;
    query[output_index] = q0;
    key[output_index] = k0;
    value[output_index] = qkv[v_base + dimension];
}

struct swiglu_args {
    uint rows;
    uint width;
};

kernel void h3_swiglu_f32(device const float *fused [[buffer(0)]],
                          device float *output [[buffer(1)]],
                          constant swiglu_args &args [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint base = row * args.width * 2;
    float gate = fused[base + column];
    float up = fused[base + args.width + column];
    output[row * args.width + column] = gate / (1.0f + exp(-gate)) * up;
}

struct vae_encoder_pad_args {
    uint batch;
    uint depth;
    uint height;
    uint width;
    uint channels;
    uint depth_front;
    uint height_before;
    uint height_after;
    uint width_before;
    uint width_after;
};

static int h3_reflect_coordinate(int coordinate, int length) {
    if (coordinate < 0) return -coordinate;
    if (coordinate >= length) return 2 * length - coordinate - 2;
    return coordinate;
}

kernel void h3_vae_encoder_pad_f32(
                            device const float *input [[buffer(0)]],
                            device float *output [[buffer(1)]],
                            constant vae_encoder_pad_args &args [[buffer(2)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint channel = gid.x;
    uint out_x = gid.y;
    uint out_height = args.height + args.height_before + args.height_after;
    uint out_width = args.width + args.width_before + args.width_after;
    uint out_depth = args.depth + args.depth_front;
    uint plane = gid.z;
    if (channel >= args.channels || out_x >= out_width ||
        plane >= args.batch * out_depth * out_height) return;
    uint out_y = plane % out_height;
    uint temporal_plane = plane / out_height;
    uint out_t = temporal_plane % out_depth;
    uint batch = temporal_plane / out_depth;
    size_t destination = ((((size_t)batch * out_depth + out_t) * out_height +
                           out_y) * out_width + out_x) * args.channels +
                         channel;
    if (out_t < args.depth_front) {
        output[destination] = 0.0f;
        return;
    }
    int source_y = h3_reflect_coordinate(
        int(out_y) - int(args.height_before), int(args.height));
    int source_x = h3_reflect_coordinate(
        int(out_x) - int(args.width_before), int(args.width));
    uint source_t = out_t - args.depth_front;
    size_t source = ((((size_t)batch * args.depth + source_t) * args.height +
                      uint(source_y)) * args.width + uint(source_x)) *
                    args.channels + channel;
    output[destination] = input[source];
}

struct vae_encoder_norm_args {
    uint batch;
    uint depth;
    uint height;
    uint width;
    uint channels;
    uint groups;
    float epsilon;
};

kernel void h3_vae_encoder_group_norm_silu_f32(
                            device const float *input [[buffer(0)]],
                            device const float *weight [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device float *output [[buffer(3)]],
                            constant vae_encoder_norm_args &args [[buffer(4)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint3 thread_position [[thread_position_in_threadgroup]],
                            uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint rows = args.batch * args.depth * args.groups;
    if (row >= rows) return;
    uint channels_per_group = args.channels / args.groups;
    uint group_index = row % args.groups;
    uint temporal_plane = row / args.groups;
    uint elements = args.height * args.width * channels_per_group;
    threadgroup float reductions[256];
    float local = 0.0f;
    for (uint index = tid; index < elements; index += threadgroup_size.x) {
        uint spatial = index / channels_per_group;
        uint channel = group_index * channels_per_group +
                       index % channels_per_group;
        size_t source = ((size_t)temporal_plane * args.height * args.width +
                         spatial) * args.channels + channel;
        local += input[source];
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = reductions[0] / float(elements);
    local = 0.0f;
    for (uint index = tid; index < elements; index += threadgroup_size.x) {
        uint spatial = index / channels_per_group;
        uint channel = group_index * channels_per_group +
                       index % channels_per_group;
        size_t source = ((size_t)temporal_plane * args.height * args.width +
                         spatial) * args.channels + channel;
        float centered = input[source] - mean;
        local = fma(centered, centered, local);
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(elements) + args.epsilon);
    for (uint index = tid; index < elements; index += threadgroup_size.x) {
        uint spatial = index / channels_per_group;
        uint channel = group_index * channels_per_group +
                       index % channels_per_group;
        size_t destination =
            ((size_t)temporal_plane * args.height * args.width + spatial) *
            args.channels + channel;
        float value = (input[destination] - mean) * inverse * weight[channel] +
                      bias[channel];
        output[destination] = value / (1.0f + exp(-value));
    }
}

struct weight_norm_args {
    uint outer;
    uint inner;
};

kernel void h3_weight_norm_f32(device const float *vector [[buffer(0)]],
                               device const float *magnitude [[buffer(1)]],
                               device float *output [[buffer(2)]],
                               constant weight_norm_args &args [[buffer(3)]],
                               uint row [[thread_position_in_grid]]) {
    if (row >= args.outer) return;
    uint base = row * args.inner;
    float square_sum = 0.0f;
    for (uint index = 0; index < args.inner; index++) {
        float value = vector[base + index];
        square_sum = fma(value, value, square_sum);
    }
    float scale = magnitude[row] * rsqrt(square_sum);
    for (uint index = 0; index < args.inner; index++)
        output[base + index] = vector[base + index] * scale;
}

struct add_scaled_args {
    uint elements;
    float left_scale;
    float right_scale;
};

kernel void h3_add_scaled_f32(device const float *left [[buffer(0)]],
                              device const float *right [[buffer(1)]],
                              device float *output [[buffer(2)]],
                              constant add_scaled_args &args [[buffer(3)]],
                              uint index [[thread_position_in_grid]]) {
    if (index < args.elements)
        output[index] = left[index] * args.left_scale +
                        right[index] * args.right_scale;
}

struct conv_transpose1d_args {
    uint batch;
    uint length;
    uint out_length;
    uint c_in;
    uint c_out;
    uint ksize;
    uint stride;
    uint padding;
    uint has_bias;
    uint total;
    uint m_chunks;
    uint n_strips;
};

/* K7 inc 19: native f32 conv_transpose1d (the audio VAE decoder's
 * upsamples). Gather form: output l receives tap t when
 * (l + P - t) % S == 0 and l_in = (l + P - t) / S is in range, so each
 * output reads at most ceil(K/S) taps — no scatter, no intermediate.
 * Outputs decompose into S residue classes mod S: class r owns
 * l = r + m*S, its taps are t0 + j*S with t0 = (r + P) % S, and they
 * map to consecutive input positions l_in = m + q_r - j
 * (q_r = (r + P - t0) / S). One thread owns NC consecutive m values of
 * one class x a TN-wide strip of output channels: every packed weight
 * row [t][i][o] loads contiguously (coalesced across the warp) and is
 * reused NC times, and each input row loads as float4 along i. The
 * weight must be packed [kernel][c_in][c_out] — the caller permutes
 * the PyTorch IOK weight once at load. Gates: c_in % 4 == 0 and
 * c_out % 8 == 0 (every production shape passes; the entry declines
 * otherwise). Classes whose first tap is past the kernel end have no
 * taps and emit bias only. */
kernel void h3_conv_transpose1d_gather_f32(
    device const float *input [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant conv_transpose1d_args &args [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const uint NC = 4;
    const uint TN = 8;
    if (gid >= args.total) return;
    const uint strip = gid % args.n_strips;
    uint rest = gid / args.n_strips;
    const uint chunk = rest % args.m_chunks;
    rest /= args.m_chunks;
    const uint cls = rest % args.stride;
    const uint b = rest / args.stride;
    const uint o0 = strip * TN;
    const uint m0 = chunk * NC;
    const uint t0 = (cls + args.padding) % args.stride;
    const uint q = (cls + args.padding - t0) / args.stride;
    const uint taps = t0 < args.ksize
        ? (args.ksize - 1 - t0) / args.stride + 1 : 0;
    const uint i4n = args.c_in / 4;

    float acc[NC][TN];
    #pragma unroll
    for (uint c = 0; c < NC; c++)
        #pragma unroll
        for (uint n = 0; n < TN; n++)
            acc[c][n] = args.has_bias ? bias[o0 + n] : 0.0f;

    device const float4 *in4 =
        reinterpret_cast<device const float4 *>(input) +
        (size_t)b * args.length * args.c_in / 4;
    const uint w_tstride = args.c_in * args.c_out;
    for (uint j = 0; j < taps; j++) {
        device const float4 *wj =
            reinterpret_cast<device const float4 *>(
                weight + (size_t)(t0 + j * args.stride) * w_tstride);
        for (uint i4 = 0; i4 < i4n; i4++) {
            float4 xv[NC];
            #pragma unroll
            for (uint c = 0; c < NC; c++) {
                const int li = (int)m0 + (int)c + (int)q - (int)j;
                if (li >= 0 && li < (int)args.length)
                    xv[c] = in4[(size_t)li * (args.c_in / 4) + i4];
                else
                    xv[c] = float4(0.0f);
            }
            #pragma unroll
            for (uint d = 0; d < 4; d++) {
                const uint wv = ((size_t)(i4 * 4 + d) * args.c_out +
                                 o0) / 4;
                float4 w0 = wj[wv];
                float4 w1 = wj[wv + 1];
                #pragma unroll
                for (uint c = 0; c < NC; c++) {
                    float x;
                    if (d == 0) x = xv[c].x;
                    else if (d == 1) x = xv[c].y;
                    else if (d == 2) x = xv[c].z;
                    else x = xv[c].w;
                    acc[c][0] = fma(x, w0.x, acc[c][0]);
                    acc[c][1] = fma(x, w0.y, acc[c][1]);
                    acc[c][2] = fma(x, w0.z, acc[c][2]);
                    acc[c][3] = fma(x, w0.w, acc[c][3]);
                    acc[c][4] = fma(x, w1.x, acc[c][4]);
                    acc[c][5] = fma(x, w1.y, acc[c][5]);
                    acc[c][6] = fma(x, w1.z, acc[c][6]);
                    acc[c][7] = fma(x, w1.w, acc[c][7]);
                }
            }
        }
    }

    device float4 *out4 =
        reinterpret_cast<device float4 *>(output) +
        (size_t)b * args.out_length * args.c_out / 4;
    const uint row4 = args.c_out / 4;
    #pragma unroll
    for (uint c = 0; c < NC; c++) {
        const uint l = cls + (m0 + c) * args.stride;
        if (l >= args.out_length) continue;
        device float4 *dst = out4 + (size_t)l * row4 + o0 / 4;
        dst[0] = float4(acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
        dst[1] = float4(acc[c][4], acc[c][5], acc[c][6], acc[c][7]);
    }
}

struct conv_transpose1d_pack_args {
    uint c_in;
    uint c_out;
    uint ksize;
    uint total;
};

/* K7 inc 19: load-time permute of a ConvTranspose1d weight from the
 * PyTorch IOK layout [c_in][c_out][k] into the packed
 * [k][c_in][c_out] layout the gather kernel reads. Scalar, one thread
 * per output element — this runs once per weight at load. */
kernel void h3_conv_transpose1d_pack_f32(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant conv_transpose1d_pack_args &args [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= args.total) return;
    const uint o = gid % args.c_out;
    uint rest = gid / args.c_out;
    const uint i = rest % args.c_in;
    const uint t = rest / args.c_in;
    output[gid] = input[((size_t)i * args.c_out + o) * args.ksize + t];
}

struct conv1d_direct_args {
    uint batch;
    uint length;
    uint out_length;
    uint c_in;
    uint c_out;
    uint ksize;
    uint padding;
    uint dilation;
    uint has_bias;
    uint total;
};

/* K7 inc 23: native f32 conv1d specializations for the audio VAE's
 * extreme-geometry tails — the shapes the dense/direct kernels decline
 * and where MPSGraph's implicit GEMM leaves most of its 32x32 tile
 * empty (measured 135.9 GB/s on ENC-in and 40.3 GB/s on DEC-post vs a
 * ~400 GB/s ceiling). Both read the PyTorch OIK weight
 * [c_out][c_in][k] directly — the weights are tiny, no repack — and run
 * stride 1 on families 7-9.
 *
 * h3_conv1d_cin1_f32 — c_in == 1 (encoder initial conv 1->64 k7).
 * Output-write bound: every output reads one tap window of the single
 * input channel. One thread owns NC=4 consecutive positions x V=4
 * output channels (a float4 store); the tap gather is branchless
 * (clamped index x 0/1 mask, the inc-20 lesson) and the weight scalars
 * are L2-resident and reused across the NC positions.
 * Gates: c_in == 1, dilation == 1, c_out % 4 == 0.
 *
 * h3_conv1d_cout1_f32 — c_out == 1 (decoder output conv 8->1 k7).
 * Input-read bound reduction: each output sums k*c_in inputs over a
 * sliding window. A threadgroup stages a TILE=256-position input tile
 * (halo included) in threadgroup memory with a +1 column stride (bank
 * conflict free) and a branchless clamped load, then one thread per
 * position reduces the window; the weights broadcast from L2 and the
 * writes are contiguous (c_out=1). A no-threadgroup direct-read variant
 * was measured and lost badly (20.3 GB/s vs 53.7 — the stride-8 gathers
 * do not coalesce and L2 does not absorb them), so the tile stays.
 * Gates: c_out == 1, c_in <= 8, k <= 16, dilation == 1. */
kernel void h3_conv1d_cin1_f32(
    device const float *input [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant conv1d_direct_args &args [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const uint NC = 4;
    const uint V = 4;
    const uint o_blocks = args.c_out / V;
    const uint l_chunks = (args.out_length + NC - 1) / NC;
    if (gid >= args.total) return;
    const uint oblk = gid % o_blocks;
    const uint rest = gid / o_blocks;
    const uint l0 = (rest % l_chunks) * NC;
    const uint b = rest / l_chunks;
    const uint o0 = oblk * V;
    const int len = (int)args.length;

    float acc[NC][V];
    #pragma unroll
    for (uint n = 0; n < NC; n++)
        #pragma unroll
        for (uint j = 0; j < V; j++)
            acc[n][j] = args.has_bias ? bias[o0 + j] : 0.0f;

    device const float *in_b = input + (size_t)b * args.length;
    for (uint t = 0; t < args.ksize; t++) {
        float wv[V];
        #pragma unroll
        for (uint j = 0; j < V; j++)
            wv[j] = weight[(size_t)(o0 + j) * args.ksize + t];
        #pragma unroll
        for (uint n = 0; n < NC; n++) {
            const int li = (int)l0 + (int)n - (int)args.padding +
                           (int)t * (int)args.dilation;
            const int safe = min(max(li, 0), len - 1);
            const float x =
                in_b[safe] * (float)((li >= 0) & (li < len));
            #pragma unroll
            for (uint j = 0; j < V; j++)
                acc[n][j] = fma(x, wv[j], acc[n][j]);
        }
    }

    device float4 *out4 = reinterpret_cast<device float4 *>(output);
    const uint row4 = args.c_out / 4;
    #pragma unroll
    for (uint n = 0; n < NC; n++) {
        const uint l = l0 + n;
        if (l >= args.out_length) break;
        out4[((size_t)b * args.out_length + l) * row4 + oblk] =
            float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
    }
}

kernel void h3_conv1d_cout1_f32(
    device const float *input [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant conv1d_direct_args &args [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    const uint TILE = 256;
    const uint STRIDE = 9;  // c_in <= 8 gated; +1 pad column
    const uint TP = TILE + args.ksize - 1;  // tile positions, dilation 1
    threadgroup float tile[272 * 9];
    const uint b = tgid.y;
    const uint l0 = tgid.x * TILE;

    // Cooperative coalesced tile load: tile[m][i] = input[b][l0-padding+m][i].
    // Branchless (clamped index x 0/1 mask): the ternary-around-load form
    // compiles to a branch per element (the inc-20 lesson).
    for (uint idx = tid; idx < TP * args.c_in; idx += 256) {
        const uint m = idx / args.c_in;
        const uint i = idx % args.c_in;
        const int li = (int)l0 - (int)args.padding + (int)m;
        const int safe = min(max(li, 0), (int)args.length - 1);
        tile[m * STRIDE + i] =
            input[(size_t)b * args.length * args.c_in +
                  (size_t)safe * args.c_in + i] *
            (float)((li >= 0) & (li < (int)args.length));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint l = l0 + tid;
    if (l < args.out_length) {
        float acc = args.has_bias ? bias[0] : 0.0f;
        for (uint t = 0; t < args.ksize; t++) {
            const uint m = tid + t;
            for (uint i = 0; i < args.c_in; i++)
                acc = fma(tile[m * STRIDE + i],
                          weight[(size_t)i * args.ksize + t], acc);
        }
        output[(size_t)b * args.out_length + l] = acc;
    }
}

struct audio_activation_args {
    uint batch;
    uint length;
    uint channels;
};

/* BigVGAN's fixed 2x upsample -> SnakeBeta -> 2x low-pass downsample is
 * fused at the original rate. This avoids materializing the doubled waveform
 * for each of the decoder's 127 alias-free activations. */
kernel void h3_alias_free_snake_f32(
        device const float *input [[buffer(0)]],
        device const float *alpha_log [[buffer(1)]],
        device const float *beta_log [[buffer(2)]],
        device const float *upsample_filter [[buffer(3)]],
        device const float *downsample_filter [[buffer(4)]],
        device float *output [[buffer(5)]],
        constant audio_activation_args &args [[buffer(6)]],
        uint3 gid [[thread_position_in_grid]]) {
    uint channel = gid.x;
    uint time = gid.y;
    uint batch = gid.z;
    if (channel >= args.channels || time >= args.length ||
        batch >= args.batch) return;
    float alpha = exp(alpha_log[channel]);
    float beta = exp(beta_log[channel]);
    float result = 0.0f;
    for (int down_k = 0; down_k < 12; down_k++) {
        int up_time = int(time * 2) + down_k - 5;
        up_time = clamp(up_time, 0, int(args.length * 2) - 1);
        int raw_time = up_time + 15;
        float upsampled = 0.0f;
        for (int up_k = 0; up_k < 12; up_k++) {
            int numerator = raw_time - up_k;
            if (numerator < 0 || (numerator & 1)) continue;
            int padded_time = numerator / 2;
            int source_time = clamp(padded_time - 5, 0,
                                    int(args.length) - 1);
            uint source = (batch * args.length + uint(source_time)) *
                          args.channels + channel;
            upsampled = fma(input[source], 2.0f * upsample_filter[up_k],
                            upsampled);
        }
        float sine = sin(alpha * upsampled);
        float activated = upsampled + sine * sine / (beta + 1e-9f);
        result = fma(activated, downsample_filter[down_k], result);
    }
    uint destination = (batch * args.length + time) * args.channels + channel;
    output[destination] = result;
}

kernel void h3_snake1d_f32(device const float *input [[buffer(0)]],
                           device const float *alpha [[buffer(1)]],
                           device float *output [[buffer(2)]],
                           constant audio_activation_args &args [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    uint count = args.batch * args.length * args.channels;
    if (gid >= count) return;
    float a = alpha[gid % args.channels];
    float x = input[gid];
    float wave = sin(a * x);
    output[gid] = x + wave * wave / (a + 1e-9f);
}

struct audio_qkv_args {
    uint batch;
    uint length;
    uint heads;
    uint head_dim;
};

kernel void h3_audio_qkv_split_f32(
                           device const float *qkv [[buffer(0)]],
                           device const float *q_bias [[buffer(1)]],
                           device const float *k_bias [[buffer(2)]],
                           device const float *v_bias [[buffer(3)]],
                           device float *query [[buffer(4)]],
                           device float *key [[buffer(5)]],
                           device float *value [[buffer(6)]],
                           constant audio_qkv_args &args [[buffer(7)]],
                           uint gid [[thread_position_in_grid]]) {
    uint width = args.heads * args.head_dim;
    uint count = args.batch * args.length * width;
    if (gid >= count) return;
    uint column = gid % width;
    uint row = gid / width;
    uint base = row * width * 3;
    query[gid] = qkv[base + column] + q_bias[column];
    key[gid] = qkv[base + width + column] + k_bias[column];
    value[gid] = qkv[base + width * 2 + column] + v_bias[column];
}

struct audio_pool_args {
    uint batch;
    uint length;
    uint heads;
    uint head_dim;
    uint output_dim;
};

kernel void h3_audio_attention_pool_f32(
                           device const float *attended [[buffer(0)]],
                           device float *output [[buffer(1)]],
                           constant audio_pool_args &args [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    uint count = args.batch * args.length * args.output_dim;
    if (gid >= count) return;
    uint column = gid % args.output_dim;
    uint row = gid / args.output_dim;
    uint pool = args.head_dim / args.output_dim;
    float sum = 0.0f;
    for (uint head = 0; head < args.heads; head++) {
        uint base = (row * args.heads + head) * args.head_dim + column * pool;
        for (uint item = 0; item < pool; item++) sum += attended[base + item];
    }
    output[gid] = sum / float(args.heads * pool);
}

kernel void h3_geglu_f32(device const float *gate [[buffer(0)]],
                          device const float *linear [[buffer(1)]],
                          device float *output [[buffer(2)]],
                          constant uint &count [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    float x = gate[gid];
    float cube = x * x * x;
    float gelu = 0.5f * x *
        (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * cube)));
    output[gid] = gelu * linear[gid];
}

struct clip_args {
    uint elements;
    float minimum;
    float maximum;
};

kernel void h3_clip_f32(device const float *input [[buffer(0)]],
                        device float *output [[buffer(1)]],
                        constant clip_args &args [[buffer(2)]],
                        uint index [[thread_position_in_grid]]) {
    if (index < args.elements)
        output[index] = clamp(input[index], args.minimum, args.maximum);
}

/* Draw Things/ccv-style dynamic symmetric row reduction. This helper is also
 * used by portable fused epilogues, so keep it outside the Metal 4 guard. */
inline float h3_reduce_max_f32(float value, threadgroup float *scratch,
                                ushort simdgroup, ushort lane) {
    value = max(value, simd_shuffle_xor(value, 16));
    value = max(value, simd_shuffle_xor(value, 8));
    value = max(value, simd_shuffle_xor(value, 4));
    value = max(value, simd_shuffle_xor(value, 2));
    value = max(value, simd_shuffle_xor(value, 1));
    if (lane == 0) scratch[simdgroup] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) {
        value = lane < 8 ? scratch[lane] : 0.0f;
        value = max(value, simd_shuffle_xor(value, 16));
        value = max(value, simd_shuffle_xor(value, 8));
        value = max(value, simd_shuffle_xor(value, 4));
        value = max(value, simd_shuffle_xor(value, 2));
        value = max(value, simd_shuffle_xor(value, 1));
        if (lane == 0) scratch[0] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

#ifdef H3_METAL_HAS_TENSOR
/* Draw Things' Metal 4 matmul schedules neighboring row/column tiles in
 * Morton order. The decoder is adapted from ccv's BSD-3-Clause NAMatMul;
 * see THIRD_PARTY_NOTICES.md. Keep it local so the ordinary Metal path stays
 * buildable on pre-Metal-4 systems. */
inline uint h3_compact_morton_even_bits(uint value) {
    value &= 0x55555555u;
    value = (value | (value >> 1)) & 0x33333333u;
    value = (value | (value >> 2)) & 0x0f0f0f0fu;
    value = (value | (value >> 4)) & 0x00ff00ffu;
    value = (value | (value >> 8)) & 0x0000ffffu;
    return value;
}

inline uint h3_lower_bits_mask(uint bits) {
    return bits ? (1u << bits) - 1u : 0u;
}

inline uint2 h3_morton_decode_rectangular(uint code, uint x_bits,
                                          uint y_bits) {
    uint paired_bits = min(x_bits, y_bits);
    uint paired_code = code & h3_lower_bits_mask(paired_bits * 2);
    uint2 tile = uint2(h3_compact_morton_even_bits(paired_code),
                       h3_compact_morton_even_bits(paired_code >> 1));
    uint tail = code >> (paired_bits * 2);
    if (x_bits > paired_bits) {
        uint extra = x_bits - paired_bits;
        tile.x |= (tail & h3_lower_bits_mask(extra)) << paired_bits;
        tail >>= extra;
    }
    if (y_bits > paired_bits) tile.y |= tail << paired_bits;
    return tile;
}

/* Compact four-column Morton blocks. Full 4x4 row blocks use a true Morton
 * code; the final 1-3 row strip is packed without launching empty groups. */
inline uint2 h3_morton_decode_compact4(uint code, uint row_tiles) {
    uint groups_per_column_block = row_tiles * 4;
    uint column_block = code / groups_per_column_block;
    uint local = code - column_block * groups_per_column_block;
    uint full_rows = row_tiles & ~3u;
    uint full_groups = full_rows * 4;
    if (local < full_groups) {
        uint row_block = local >> 4;
        uint2 tile = uint2(h3_compact_morton_even_bits(local & 15u),
                           h3_compact_morton_even_bits((local & 15u) >> 1));
        return uint2(row_block * 4 + tile.x,
                     column_block * 4 + tile.y);
    }
    uint tail_rows = row_tiles - full_rows;
    uint tail = local - full_groups;
    return uint2(full_rows + tail % tail_rows,
                 column_block * 4 + tail / tail_rows);
}

/* Exact compact Morton walk for a final 1-3 column strip as well. */
inline uint2 h3_morton_decode_compact(uint code, uint row_tiles,
                                      uint column_tiles) {
    uint full_columns = column_tiles & ~3u;
    uint full_groups = row_tiles * full_columns;
    if (code < full_groups)
        return h3_morton_decode_compact4(code, row_tiles);
    uint tail_columns = column_tiles - full_columns;
    uint tail = code - full_groups;
    return uint2(tail / tail_columns,
                 full_columns + tail % tail_columns);
}

/*
 * M5 Metal 4/TensorOps path for the large H3 matrices.  This follows the
 * retained direct-RHS design in ds4.c: the contiguous dimension comes first
 * in Metal tensor extents, checkpoint weights are transposed logically rather
 * than copied, and TensorOps handles the final partial row tile.  Native
 * bfloat inputs avoid both a format conversion and a duplicate weight arena.
 */
kernel void h3_linear_nax_r128_bf16(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *output [[buffer(3)]],
                           constant linear_args &args [[buffer(4)]],
                           uint2 group [[threadgroup_position_in_grid]]) {
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight,
        dextents<int32_t, 2>((int)args.input_dim, (int)args.output_dim));
    auto y = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        output,
        dextents<int32_t, 2>((int)args.output_dim, (int)args.rows));
    auto mx = x.slice(0, (int)group.x * 128);
    auto mw = w.slice(0, (int)group.y * 64);
    auto my = y.slice((int)group.y * 64, (int)group.x * 128);
    matmul2d<matmul2d_descriptor(128, 64, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    mm.run(mx, mw, my);
}

kernel void h3_linear_nax_r128_morton_bf16(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *output [[buffer(3)]],
                           constant linear_args &args [[buffer(4)]],
                           uint code [[threadgroup_position_in_grid]]) {
    uint row_tiles = (args.rows + 127) / 128;
    uint column_tiles = (args.output_dim + 63) / 64;
    uint row_bits = row_tiles <= 1 ? 0 : 32 - clz(row_tiles - 1);
    uint column_bits = column_tiles <= 1 ? 0 : 32 - clz(column_tiles - 1);
    uint2 group = h3_morton_decode_rectangular(
        code, row_bits, column_bits);
    if (group.x >= row_tiles || group.y >= column_tiles) return;
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight,
        dextents<int32_t, 2>((int)args.input_dim, (int)args.output_dim));
    auto y = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        output,
        dextents<int32_t, 2>((int)args.output_dim, (int)args.rows));
    auto mx = x.slice(0, (int)group.x * 128);
    auto mw = w.slice(0, (int)group.y * 64);
    auto my = y.slice((int)group.y * 64, (int)group.x * 128);
    matmul2d<matmul2d_descriptor(128, 64, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    mm.run(mx, mw, my);
}

kernel void h3_linear_nax_r128_morton4_bf16(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *output [[buffer(3)]],
                           constant linear_args &args [[buffer(4)]],
                           uint code [[threadgroup_position_in_grid]]) {
    uint row_tiles = (args.rows + 127) / 128;
    uint2 group = h3_morton_decode_compact4(code, row_tiles);
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight,
        dextents<int32_t, 2>((int)args.input_dim, (int)args.output_dim));
    auto y = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        output,
        dextents<int32_t, 2>((int)args.output_dim, (int)args.rows));
    auto mx = x.slice(0, (int)group.x * 128);
    auto mw = w.slice(0, (int)group.y * 64);
    auto my = y.slice((int)group.y * 64, (int)group.x * 128);
    matmul2d<matmul2d_descriptor(128, 64, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    mm.run(mx, mw, my);
}

struct h3_qkv_project_rope_args {
    uint rows;
    uint input_dim;
    uint heads;
    uint head_dim;
    uint rope_half;
    uint head_major;
    float epsilon;
};

/* Preserve the successful direct 128x64 TensorOps matmul, but route each
 * grouped checkpoint tile directly to its Q, K, or V destination. The six
 * 64-column tiles of every head align exactly with Q0/Q1/K0/K1/V0/V1. */
kernel void h3_qkv_project_split_nax_r128_morton4_bf16(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *query [[buffer(2)]],
                           device bfloat *key [[buffer(3)]],
                           device bfloat *value [[buffer(4)]],
                           constant h3_qkv_project_rope_args &args
                               [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]]) {
    constexpr int ROW_TILE = 128;
    constexpr int COLUMN_TILE = 64;
    constexpr int HEAD_DIM = 128;
    constexpr int TILES_PER_HEAD = 6;
    uint row_tiles = (args.rows + ROW_TILE - 1) / ROW_TILE;
    uint2 group = h3_morton_decode_compact4(code, row_tiles);
    uint head = group.y / TILES_PER_HEAD;
    uint head_tile = group.y - head * TILES_PER_HEAD;
    uint stream = head_tile >> 1;
    uint tile_half = head_tile & 1;
    device bfloat *destination = stream == 0 ? query :
        stream == 1 ? key : value;
    if (args.head_major) destination += head * args.rows * HEAD_DIM;
    int output_width = args.head_major ? HEAD_DIM :
        (int)args.heads * HEAD_DIM;
    int output_column = (args.head_major ? 0 : (int)head * HEAD_DIM) +
        (int)tile_half * COLUMN_TILE;
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>(
            (int)args.input_dim, (int)args.heads * HEAD_DIM * 3));
    auto y = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        destination, dextents<int32_t, 2>(output_width, (int)args.rows));
    auto mx = x.slice(0, (int)group.x * ROW_TILE);
    auto mw = w.slice(0, (int)group.y * COLUMN_TILE);
    auto my = y.slice(output_column, (int)group.x * ROW_TILE);
    matmul2d<matmul2d_descriptor(ROW_TILE, COLUMN_TILE, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    mm.run(mx, mw, my);
}

/* Q and K already have the requested attention layout. Cache both 128-wide
 * heads, retain the oracle's lane-zero scalar RMS order, and overwrite them
 * with the rounded normalized/RoPE result. V needs no second pass. */
kernel void h3_qk_rope_nax_inplace_bf16(
                           device bfloat *query [[buffer(0)]],
                           device bfloat *key [[buffer(1)]],
                           device bfloat *q_weight [[buffer(2)]],
                           device bfloat *k_weight [[buffer(3)]],
                           device bfloat *rope_cos [[buffer(4)]],
                           device bfloat *rope_sin [[buffer(5)]],
                           constant h3_qkv_project_rope_args &args
                               [[buffer(6)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HEAD_DIM = 128;
    constexpr uint HEADS_PER_GROUP = 4;
    uint head = group.x * HEADS_PER_GROUP + simdgroup;
    uint row = group.y;
    if (head >= args.heads || row >= args.rows) return;
    uint base = args.head_major ?
        (head * args.rows + row) * HEAD_DIM :
        (row * args.heads + head) * HEAD_DIM;
    threadgroup bfloat q_values[HEADS_PER_GROUP * HEAD_DIM];
    threadgroup bfloat k_values[HEADS_PER_GROUP * HEAD_DIM];
    uint cache_base = simdgroup * HEAD_DIM;
    for (uint dimension = lane; dimension < HEAD_DIM; dimension += 32) {
        q_values[cache_base + dimension] = query[base + dimension];
        k_values[cache_base + dimension] = key[base + dimension];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float q_inverse[HEADS_PER_GROUP];
    threadgroup float k_inverse[HEADS_PER_GROUP];
    if (lane == 0) {
        float q_sum = 0.0f;
        float k_sum = 0.0f;
        for (uint dimension = 0; dimension < HEAD_DIM; dimension++) {
            float q_element = (float)q_values[cache_base + dimension];
            float k_element = (float)k_values[cache_base + dimension];
            q_sum = fma(q_element, q_element, q_sum);
            k_sum = fma(k_element, k_element, k_sum);
        }
        q_inverse[simdgroup] =
            rsqrt(q_sum / float(args.head_dim) + args.epsilon);
        k_inverse[simdgroup] =
            rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dimension = lane; dimension < HEAD_DIM; dimension += 32) {
        float q0 = (float)q_values[cache_base + dimension] *
                   q_inverse[simdgroup] * (float)q_weight[dimension];
        float k0 = (float)k_values[cache_base + dimension] *
                   k_inverse[simdgroup] * (float)k_weight[dimension];
        if (dimension < args.rope_half) {
            uint pair = dimension + args.rope_half;
            float q1 = (float)q_values[cache_base + pair] *
                       q_inverse[simdgroup] * (float)q_weight[pair];
            float k1 = (float)k_values[cache_base + pair] *
                       k_inverse[simdgroup] * (float)k_weight[pair];
            float c = (float)rope_cos[row * args.rope_half + dimension];
            float s = (float)rope_sin[row * args.rope_half + dimension];
            q0 = q0 * c - q1 * s;
            k0 = k0 * c - k1 * s;
        } else if (dimension < args.rope_half * 2) {
            uint pair = dimension - args.rope_half;
            float q1 = (float)q_values[cache_base + pair] *
                       q_inverse[simdgroup] * (float)q_weight[pair];
            float k1 = (float)k_values[cache_base + pair] *
                       k_inverse[simdgroup] * (float)k_weight[pair];
            float c = (float)rope_cos[row * args.rope_half + pair];
            float s = (float)rope_sin[row * args.rope_half + pair];
            q0 = q0 * c + q1 * s;
            k0 = k0 * c + k1 * s;
        }
        query[base + dimension] = (bfloat)q0;
        key[base + dimension] = (bfloat)k0;
    }
}

/* Pair the two FC1 halves while the TensorOps accumulators are still local.
 * Only the post-SwiGLU [rows, hidden_dim] tensor reaches device memory. */
kernel void h3_fc1_swiglu_nax_r128_bf16(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *output [[buffer(2)]],
                           constant linear_args &args [[buffer(3)]],
                           threadgroup bfloat *tiles [[threadgroup(0)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int ROW_TILE = 128;
    constexpr int COLUMN_TILE = 64;
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight,
        dextents<int32_t, 2>((int)args.input_dim,
                             (int)args.output_dim * 2));
    auto mx = x.slice(0, (int)group.x * ROW_TILE);
    auto mw_gate = w.slice(0, (int)group.y * COLUMN_TILE);
    auto mw_up = w.slice(0, (int)args.output_dim +
                            (int)group.y * COLUMN_TILE);
    threadgroup bfloat *gate_tile = tiles;
    threadgroup bfloat *up_tile = tiles + ROW_TILE * COLUMN_TILE;
    auto tg_gate = tensor(gate_tile,
        dextents<int32_t, 2>(COLUMN_TILE, ROW_TILE));
    auto tg_up = tensor(up_tile,
        dextents<int32_t, 2>(COLUMN_TILE, ROW_TILE));
    matmul2d<matmul2d_descriptor(ROW_TILE, COLUMN_TILE, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    {
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(x), decltype(w), bfloat>();
        mm.run(mx, mw_gate, accum);
        accum.store(tg_gate);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(x), decltype(w), bfloat>();
        mm.run(mx, mw_up, accum);
        accum.store(tg_up);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row_base = group.x * ROW_TILE;
    uint column_base = group.y * COLUMN_TILE;
    for (uint index = tid; index < ROW_TILE * COLUMN_TILE; index += 128) {
        uint row = row_base + index / COLUMN_TILE;
        uint column = column_base + index % COLUMN_TILE;
        if (row < args.rows && column < args.output_dim) {
            float gate = (float)gate_tile[index];
            float up = (float)up_tile[index];
            float activated = gate / (1.0f + exp(-gate)) * up;
            output[row * args.output_dim + column] = (bfloat)activated;
        }
    }
}

kernel void h3_fc1_swiglu_nax_r128_morton_bf16(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *output [[buffer(2)]],
                           constant linear_args &args [[buffer(3)]],
                           threadgroup bfloat *tiles [[threadgroup(0)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int ROW_TILE = 128;
    constexpr int COLUMN_TILE = 64;
    uint row_tiles = (args.rows + ROW_TILE - 1) / ROW_TILE;
    uint column_tiles = (args.output_dim + COLUMN_TILE - 1) / COLUMN_TILE;
    uint row_bits = row_tiles <= 1 ? 0 : 32 - clz(row_tiles - 1);
    uint column_bits = column_tiles <= 1 ? 0 : 32 - clz(column_tiles - 1);
    uint2 group = h3_morton_decode_rectangular(
        code, row_bits, column_bits);
    if (group.x >= row_tiles || group.y >= column_tiles) return;
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight,
        dextents<int32_t, 2>((int)args.input_dim,
                             (int)args.output_dim * 2));
    auto mx = x.slice(0, (int)group.x * ROW_TILE);
    auto mw_gate = w.slice(0, (int)group.y * COLUMN_TILE);
    auto mw_up = w.slice(0, (int)args.output_dim +
                            (int)group.y * COLUMN_TILE);
    threadgroup bfloat *gate_tile = tiles;
    threadgroup bfloat *up_tile = tiles + ROW_TILE * COLUMN_TILE;
    auto tg_gate = tensor(gate_tile,
        dextents<int32_t, 2>(COLUMN_TILE, ROW_TILE));
    auto tg_up = tensor(up_tile,
        dextents<int32_t, 2>(COLUMN_TILE, ROW_TILE));
    matmul2d<matmul2d_descriptor(ROW_TILE, COLUMN_TILE, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    {
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(x), decltype(w), bfloat>();
        mm.run(mx, mw_gate, accum);
        accum.store(tg_gate);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(x), decltype(w), bfloat>();
        mm.run(mx, mw_up, accum);
        accum.store(tg_up);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row_base = group.x * ROW_TILE;
    uint column_base = group.y * COLUMN_TILE;
    for (uint index = tid; index < ROW_TILE * COLUMN_TILE; index += 128) {
        uint row = row_base + index / COLUMN_TILE;
        uint column = column_base + index % COLUMN_TILE;
        if (row < args.rows && column < args.output_dim) {
            float gate = (float)gate_tile[index];
            float up = (float)up_tile[index];
            float activated = gate / (1.0f + exp(-gate)) * up;
            output[row * args.output_dim + column] = (bfloat)activated;
        }
    }
}

kernel void h3_fc1_swiglu_nax_r128_morton4_bf16(
                           device bfloat *input [[buffer(0)]],
                           device bfloat *weight [[buffer(1)]],
                           device bfloat *output [[buffer(2)]],
                           constant linear_args &args [[buffer(3)]],
                           threadgroup bfloat *tiles [[threadgroup(0)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int ROW_TILE = 128;
    constexpr int COLUMN_TILE = 64;
    uint row_tiles = (args.rows + ROW_TILE - 1) / ROW_TILE;
    uint2 group = h3_morton_decode_compact4(code, row_tiles);
    auto x = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim, (int)args.rows));
    auto w = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        weight,
        dextents<int32_t, 2>((int)args.input_dim,
                             (int)args.output_dim * 2));
    auto mx = x.slice(0, (int)group.x * ROW_TILE);
    auto mw_gate = w.slice(0, (int)group.y * COLUMN_TILE);
    auto mw_up = w.slice(0, (int)args.output_dim +
                            (int)group.y * COLUMN_TILE);
    threadgroup bfloat *gate_tile = tiles;
    threadgroup bfloat *up_tile = tiles + ROW_TILE * COLUMN_TILE;
    auto tg_gate = tensor(gate_tile,
        dextents<int32_t, 2>(COLUMN_TILE, ROW_TILE));
    auto tg_up = tensor(up_tile,
        dextents<int32_t, 2>(COLUMN_TILE, ROW_TILE));
    matmul2d<matmul2d_descriptor(ROW_TILE, COLUMN_TILE, dynamic_extent,
                                false, true, false),
              execution_simdgroups<4>> mm;
    {
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(x), decltype(w), bfloat>();
        mm.run(mx, mw_gate, accum);
        accum.store(tg_gate);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(x), decltype(w), bfloat>();
        mm.run(mx, mw_up, accum);
        accum.store(tg_up);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row_base = group.x * ROW_TILE;
    uint column_base = group.y * COLUMN_TILE;
    for (uint index = tid; index < ROW_TILE * COLUMN_TILE; index += 128) {
        uint row = row_base + index / COLUMN_TILE;
        uint column = column_base + index % COLUMN_TILE;
        if (row < args.rows && column < args.output_dim) {
            float gate = (float)gate_tile[index];
            float up = (float)up_tile[index];
            float activated = gate / (1.0f + exp(-gate)) * up;
            output[row * args.output_dim + column] = (bfloat)activated;
        }
    }
}

/* Draw Things/ccv-style dynamic symmetric row quantization. Weight rows are
 * checkpoint output channels; activation rows include zero-padded M tails so
 * the int8 matmuls can keep a fully static 128x128x128 descriptor. */
kernel void h3_quantize_rows_bf16_to_int8(
                           device const bfloat *input [[buffer(0)]],
                           device int8_t *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_quant_args &args [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    uint base = row * args.columns;
    if (row >= args.rows) {
        if ((args.columns & 3u) == 0) {
            device char4 *output4 =
                reinterpret_cast<device char4 *>(output);
            uint vector_base = row * (args.columns / 4);
            for (uint column = tid; column < args.columns / 4;
                 column += 256)
                output4[vector_base + column] = char4(0);
        } else {
            for (uint column = tid; column < args.columns; column += 256)
                output[base + column] = 0;
        }
        if (tid == 0) scales[row] = 1.0f;
        return;
    }
    threadgroup float scratch[8];
    float local_max = 0.0f;
    if ((args.columns & 3u) == 0) {
        device const bfloat4 *input4 =
            reinterpret_cast<device const bfloat4 *>(input);
        uint vectors_per_row = args.columns / 4;
        uint vector_base = row * vectors_per_row;
        for (uint column = tid; column < vectors_per_row; column += 256) {
            float4 value = float4(input4[vector_base + column]);
            local_max = max(local_max,
                max(max(fabs(value.x), fabs(value.y)),
                    max(fabs(value.z), fabs(value.w))));
        }
    } else {
        for (uint column = tid; column < args.columns; column += 256)
            local_max = max(local_max, fabs((float)input[base + column]));
    }
    float max_abs = h3_reduce_max_f32(
        local_max, scratch, simdgroup, lane);
    float clipped_max = max_abs * args.clip;
    float scale = clipped_max > 0.0f ? clipped_max / 127.0f : 1.0f / 127.0f;
    float inverse = clipped_max > 0.0f ? 127.0f / clipped_max : 127.0f;
    if (tid == 0) scales[row] = scale;
    if ((args.columns & 3u) == 0) {
        device const bfloat4 *input4 =
            reinterpret_cast<device const bfloat4 *>(input);
        device char4 *output4 =
            reinterpret_cast<device char4 *>(output);
        uint vectors_per_row = args.columns / 4;
        uint vector_base = row * vectors_per_row;
        for (uint column = tid; column < vectors_per_row; column += 256) {
            int4 quantized = int4(rint(
                float4(input4[vector_base + column]) * inverse));
            output4[vector_base + column] =
                char4(clamp(quantized, int4(-127), int4(127)));
        }
    } else {
        for (uint column = tid; column < args.columns; column += 256) {
            int quantized = (int)rint((float)input[base + column] * inverse);
            output[base + column] =
                (int8_t)clamp(quantized, -127, 127);
        }
    }
}

/* Retained only for crossed kernel measurements against the vec4 path. */
kernel void h3_quantize_rows_scalar_bf16_to_int8(
                           device const bfloat *input [[buffer(0)]],
                           device int8_t *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_quant_args &args [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    uint base = row * args.columns;
    if (row >= args.rows) {
        for (uint column = tid; column < args.columns; column += 256)
            output[base + column] = 0;
        if (tid == 0) scales[row] = 1.0f;
        return;
    }
    threadgroup float scratch[8];
    float local_max = 0.0f;
    for (uint column = tid; column < args.columns; column += 256)
        local_max = max(local_max, fabs((float)input[base + column]));
    float max_abs = h3_reduce_max_f32(
        local_max, scratch, simdgroup, lane);
    float clipped_max = max_abs * args.clip;
    float scale = clipped_max > 0.0f ? clipped_max / 127.0f : 1.0f / 127.0f;
    float inverse = clipped_max > 0.0f ? 127.0f / clipped_max : 127.0f;
    if (tid == 0) scales[row] = scale;
    for (uint column = tid; column < args.columns; column += 256) {
        int quantized = (int)rint((float)input[base + column] * inverse);
        output[base + column] = (int8_t)clamp(quantized, -127, 127);
    }
}

/* Convert SDPA's head-major source directly to the row-major int8 layout used
 * by the projection. The gather replaces the removed BF16 transpose while
 * preserving fully coalesced int8 stores and the proven projection kernel. */
kernel void h3_quantize_head_major_to_rows_cached_bf16_to_int8(
                           device const bfloat4 *input [[buffer(0)]],
                           device char4 *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_head_major_quant_args &args
                               [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    constexpr uint THREADS = 256;
    constexpr uint VECTORS = 7;
    constexpr uint VECTORS_PER_HEAD = 32;
    constexpr uint VECTORS_PER_ROW = 56 * VECTORS_PER_HEAD;
    if (row >= args.rows) {
        for (uint slot = 0; slot < VECTORS; slot++) {
            uint linear = tid + slot * THREADS;
            output[row * VECTORS_PER_ROW + linear] = char4(0);
        }
        if (tid == 0) scales[row] = 1.0f;
        return;
    }
    thread bfloat4 values[VECTORS];
    threadgroup float scratch[8];
    float local_max = 0.0f;
    #pragma clang loop unroll(full)
    for (uint slot = 0; slot < VECTORS; slot++) {
        uint linear = tid + slot * THREADS;
        uint head = linear >> 5;
        uint vector = linear & (VECTORS_PER_HEAD - 1);
        bfloat4 value = input[
            (head * args.rows + row) * VECTORS_PER_HEAD + vector];
        values[slot] = value;
        float4 f = float4(value);
        local_max = max(local_max,
            max(max(fabs(f.x), fabs(f.y)), max(fabs(f.z), fabs(f.w))));
    }
    float max_abs = h3_reduce_max_f32(
        local_max, scratch, simdgroup, lane);
    float clipped_max = max_abs * args.clip;
    float scale = clipped_max > 0.0f ? clipped_max / 127.0f : 1.0f / 127.0f;
    float inverse = clipped_max > 0.0f ? 127.0f / clipped_max : 127.0f;
    if (tid == 0) scales[row] = scale;
    #pragma clang loop unroll(full)
    for (uint slot = 0; slot < VECTORS; slot++) {
        uint linear = tid + slot * THREADS;
        int4 quantized = int4(rint(float4(values[slot]) * inverse));
        output[row * VECTORS_PER_ROW + linear] =
            char4(clamp(quantized, int4(-127), int4(127)));
    }
}

kernel void h3_quantize_groups_bf16_to_int8(
                           device const bfloat *input [[buffer(0)]],
                           device int8_t *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_group_quant_args &args [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    uint vectors_per_row = args.columns / 4;
    uint vectors_per_group = args.group_size / 4;
    uint vector_base = row * vectors_per_row;
    device const bfloat4 *input4 =
        reinterpret_cast<device const bfloat4 *>(input);
    device char4 *output4 = reinterpret_cast<device char4 *>(output);
    if (row >= args.rows) {
        for (uint column = tid; column < vectors_per_row; column += 256)
            output4[vector_base + column] = char4(0);
        for (uint group = tid; group < args.groups; group += 256)
            scales[row * args.groups + group] = 1.0f;
        return;
    }
    threadgroup float scratch[8];
    for (uint group = 0; group < args.groups; group++) {
        uint start = vector_base + group * vectors_per_group;
        float local_max = 0.0f;
        for (uint local = tid; local < vectors_per_group; local += 256) {
            float4 value = float4(input4[start + local]);
            local_max = max(local_max,
                max(max(fabs(value.x), fabs(value.y)),
                    max(fabs(value.z), fabs(value.w))));
        }
        float max_abs = h3_reduce_max_f32(
            local_max, scratch, simdgroup, lane);
        float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
        float inverse = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
        if (tid == 0) scales[row * args.groups + group] = scale;
        for (uint local = tid; local < vectors_per_group; local += 256) {
            int4 quantized = int4(rint(float4(input4[start + local]) *
                                       inverse));
            output4[start + local] =
                char4(clamp(quantized, int4(-127), int4(127)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Retained only for crossed kernel measurements against the vec4 path. */
kernel void h3_quantize_groups_scalar_bf16_to_int8(
                           device const bfloat *input [[buffer(0)]],
                           device int8_t *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_group_quant_args &args [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    uint row_base = row * args.columns;
    if (row >= args.rows) {
        for (uint column = tid; column < args.columns; column += 256)
            output[row_base + column] = 0;
        for (uint group = tid; group < args.groups; group += 256)
            scales[row * args.groups + group] = 1.0f;
        return;
    }
    threadgroup float scratch[8];
    for (uint group = 0; group < args.groups; group++) {
        uint start = group * args.group_size;
        float local_max = 0.0f;
        for (uint local = tid; local < args.group_size; local += 256)
            local_max = max(local_max,
                fabs((float)input[row_base + start + local]));
        float max_abs = h3_reduce_max_f32(
            local_max, scratch, simdgroup, lane);
        float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
        float inverse = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
        if (tid == 0) scales[row * args.groups + group] = scale;
        for (uint local = tid; local < args.group_size; local += 256) {
            int quantized = (int)rint(
                (float)input[row_base + start + local] * inverse);
            output[row_base + start + local] =
                (int8_t)clamp(quantized, -127, 127);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline float h3_reduce_max4_f32(float value, threadgroup float *scratch,
                                 ushort simdgroup, ushort lane) {
    value = max(value, simd_shuffle_xor(value, 16));
    value = max(value, simd_shuffle_xor(value, 8));
    value = max(value, simd_shuffle_xor(value, 4));
    value = max(value, simd_shuffle_xor(value, 2));
    value = max(value, simd_shuffle_xor(value, 1));
    if (lane == 0) scratch[simdgroup] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) {
        value = lane < 4 ? scratch[lane] : 0.0f;
        value = max(value, simd_shuffle_xor(value, 16));
        value = max(value, simd_shuffle_xor(value, 8));
        value = max(value, simd_shuffle_xor(value, 4));
        value = max(value, simd_shuffle_xor(value, 2));
        value = max(value, simd_shuffle_xor(value, 1));
        if (lane == 0) scratch[0] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

/* Exact 128-thread form of the selected scalar grouped quantizer. */
kernel void h3_quantize_groups_scalar128_bf16_to_int8(
                           device const bfloat *input [[buffer(0)]],
                           device int8_t *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_group_quant_args &args [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    constexpr uint THREADS = 128;
    uint row_base = row * args.columns;
    if (row >= args.rows) {
        for (uint column = tid; column < args.columns; column += THREADS)
            output[row_base + column] = 0;
        for (uint group = tid; group < args.groups; group += THREADS)
            scales[row * args.groups + group] = 1.0f;
        return;
    }
    threadgroup float scratch[4];
    for (uint group = 0; group < args.groups; group++) {
        uint start = group * args.group_size;
        float local_max = 0.0f;
        for (uint local = tid; local < args.group_size; local += THREADS)
            local_max = max(local_max,
                fabs((float)input[row_base + start + local]));
        float max_abs = h3_reduce_max4_f32(
            local_max, scratch, simdgroup, lane);
        float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
        float inverse = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
        if (tid == 0) scales[row * args.groups + group] = scale;
        for (uint local = tid; local < args.group_size; local += THREADS) {
            int quantized = (int)rint(
                (float)input[row_base + start + local] * inverse);
            output[row_base + start + local] =
                (int8_t)clamp(quantized, -127, 127);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* The selected 1,024-wide grouped quantizer assigns exactly eight values to
 * each of 128 threads. Keep them private across max reduction and emission so
 * the quantization pass does not reread the BF16 activation row. */
kernel void h3_quantize_groups_scalar128_cached_bf16_to_int8(
                           device const bfloat *input [[buffer(0)]],
                           device int8_t *output [[buffer(1)]],
                           device float *scales [[buffer(2)]],
                           constant int8_group_quant_args &args [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]],
                           ushort simdgroup
                               [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    constexpr uint THREADS = 128;
    constexpr uint VALUES = 8;
    uint row_base = row * args.columns;
    if (row >= args.rows) {
        for (uint column = tid; column < args.columns; column += THREADS)
            output[row_base + column] = 0;
        for (uint group = tid; group < args.groups; group += THREADS)
            scales[row * args.groups + group] = 1.0f;
        return;
    }
    threadgroup float scratch[4];
    for (uint group = 0; group < args.groups; group++) {
        uint start = group * args.group_size;
        thread bfloat values[VALUES];
        float local_max = 0.0f;
        #pragma clang loop unroll(full)
        for (uint slot = 0; slot < VALUES; slot++) {
            uint local = tid + slot * THREADS;
            bfloat value = input[row_base + start + local];
            values[slot] = value;
            local_max = max(local_max, fabs((float)value));
        }
        float max_abs = h3_reduce_max4_f32(
            local_max, scratch, simdgroup, lane);
        float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
        float inverse = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
        if (tid == 0) scales[row * args.groups + group] = scale;
        #pragma clang loop unroll(full)
        for (uint slot = 0; slot < VALUES; slot++) {
            uint local = tid + slot * THREADS;
            int quantized = (int)rint((float)values[slot] * inverse);
            output[row_base + start + local] =
                (int8_t)clamp(quantized, -127, 127);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Int8 H3 QKV projection. Checkpoint columns are grouped as
 * [head, q/k/v, dimension], so each 128-column TensorOps tile writes one
 * complete stream/head directly in head-major SDPA layout. */
kernel void h3_qkv_project_split_nax_r128_morton4_int8(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *query [[buffer(4)]],
                           device bfloat *key [[buffer(5)]],
                           device bfloat *value [[buffer(6)]],
                           constant h3_qkv_project_rope_args &args
                               [[buffer(7)]],
                           uint code [[threadgroup_position_in_grid]]) {
    constexpr uint TILE = 128;
    constexpr uint STREAMS = 3;
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint column_tiles = args.heads * STREAMS;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * TILE;
    uint checkpoint_column = group.y * TILE;
    uint head = group.y / STREAMS;
    uint stream = group.y - head * STREAMS;
    device bfloat *destination = stream == 0 ? query :
        stream == 1 ? key : value;
    destination += head * args.rows * TILE;
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>(
            (int)args.input_dim, (int)args.heads * (int)TILE * 3));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    auto first_a = x.slice<TILE, TILE>(0, (int)row_start);
    auto first_b = w.slice<TILE, TILE>(0, (int)checkpoint_column);
    auto accum = mm.template get_destination_cooperative_tensor<
        decltype(first_a), decltype(first_b), int32_t>();
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++)
        if (accum.is_valid_element(element)) accum[element] = 0;
    for (uint k = 0; k < args.input_dim; k += TILE) {
        auto a = x.slice<TILE, TILE>((int)k, (int)row_start);
        auto b = w.slice<TILE, TILE>((int)k, (int)checkpoint_column);
        mm.run(a, b, accum);
    }
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++) {
        if (!accum.is_valid_element(element)) continue;
        auto index = accum.get_multidimensional_index(element);
        uint row = row_start + (uint)index[1];
        uint column = (uint)index[0];
        if (row < args.rows)
            destination[row * TILE + column] =
                (bfloat)((float)accum[element] * input_scales[row] *
                         weight_scales[checkpoint_column + column]);
    }
}

/* Keep each projected Q/K 128x128 tile resident in its owning threadgroup.
 * After the TensorOps epilogue has rounded to BF16, one thread computes each
 * row's exact scalar RMS order; all threads then normalize and apply RoPE in
 * disjoint dimension pairs. The temporary device tile is the final head-major
 * output itself, so this adds only 512 bytes of threadgroup storage and removes
 * the separate per-row/per-four-head Q/K kernel dispatch. */
template<uint K_TILE>
kernel void h3_qkv_project_split_rope_nax_r128_morton4_impl_int8(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *query [[buffer(4)]],
                           device bfloat *key [[buffer(5)]],
                           device bfloat *value [[buffer(6)]],
                           device const bfloat *q_weight [[buffer(7)]],
                           device const bfloat *k_weight [[buffer(8)]],
                           device const bfloat *rope_cos [[buffer(9)]],
                           device const bfloat *rope_sin [[buffer(10)]],
                           constant h3_qkv_project_rope_args &args
                               [[buffer(11)]],
                           uint code [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TILE = 128;
    constexpr uint STREAMS = 3;
    constexpr uint ROPE_PAIRS = 48;
    constexpr uint NORMALIZED_UNITS = ROPE_PAIRS +
        (TILE - ROPE_PAIRS * 2);
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint column_tiles = args.heads * STREAMS;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * TILE;
    uint checkpoint_column = group.y * TILE;
    uint head = group.y / STREAMS;
    uint stream = group.y - head * STREAMS;
    device bfloat *destination = stream == 0 ? query :
        stream == 1 ? key : value;
    destination += head * args.rows * TILE;
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>(
            (int)args.input_dim, (int)args.heads * (int)TILE * 3));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, K_TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    auto first_a = x.slice<TILE, K_TILE>(0, (int)row_start);
    auto first_b = w.slice<K_TILE, TILE>(0, (int)checkpoint_column);
    auto accum = mm.template get_destination_cooperative_tensor<
        decltype(first_a), decltype(first_b), int32_t>();
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++)
        if (accum.is_valid_element(element)) accum[element] = 0;
    for (uint k = 0; k < args.input_dim; k += K_TILE) {
        auto a = x.slice<TILE, K_TILE>((int)k, (int)row_start);
        auto b = w.slice<K_TILE, TILE>((int)k, (int)checkpoint_column);
        mm.run(a, b, accum);
    }
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++) {
        if (!accum.is_valid_element(element)) continue;
        auto index = accum.get_multidimensional_index(element);
        uint row = row_start + (uint)index[1];
        uint column = (uint)index[0];
        if (row < args.rows)
            destination[row * TILE + column] =
                (bfloat)((float)accum[element] * input_scales[row] *
                         weight_scales[checkpoint_column + column]);
    }
    if (stream < 2) {
        threadgroup float inverse[TILE];
        threadgroup_barrier(mem_flags::mem_device);
        uint row = row_start + tid;
        if (tid < TILE && row < args.rows) {
            float sum = 0.0f;
            if (args.head_major & 2u) {
                device const bfloat4 *destination4 =
                    reinterpret_cast<device const bfloat4 *>(destination);
                uint vector_base = row * (TILE / 4);
                for (uint vector = 0; vector < TILE / 4; vector++) {
                    float4 elements = float4(destination4[vector_base + vector]);
                    sum = fma(elements.x, elements.x, sum);
                    sum = fma(elements.y, elements.y, sum);
                    sum = fma(elements.z, elements.z, sum);
                    sum = fma(elements.w, elements.w, sum);
                }
            } else {
                for (uint dimension = 0; dimension < TILE; dimension++) {
                    float element =
                        (float)destination[row * TILE + dimension];
                    sum = fma(element, element, sum);
                }
            }
            inverse[tid] = rsqrt(sum / float(TILE) + args.epsilon);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const bfloat *norm_weight = stream == 0 ? q_weight : k_weight;
        if (args.head_major & 4u) {
            constexpr uint PACKED_UNITS = NORMALIZED_UNITS / 4;
            device ushort4 *destination4 =
                reinterpret_cast<device ushort4 *>(destination);
            device const ushort4 *norm_weight4 =
                reinterpret_cast<device const ushort4 *>(norm_weight);
            device const ushort4 *rope_cos4 =
                reinterpret_cast<device const ushort4 *>(rope_cos);
            device const ushort4 *rope_sin4 =
                reinterpret_cast<device const ushort4 *>(rope_sin);
            for (uint unit = tid; unit < TILE * PACKED_UNITS; unit += 256) {
                uint local_row = unit / PACKED_UNITS;
                uint part = unit - local_row * PACKED_UNITS;
                uint global_row = row_start + local_row;
                if (global_row >= args.rows) continue;
                uint base4 = global_row * (TILE / 4);
                float inv = inverse[local_row];
                if (part < ROPE_PAIRS / 4) {
                    uint upper = part + ROPE_PAIRS / 4;
                    ushort4 lower_bits = destination4[base4 + part];
                    ushort4 upper_bits = destination4[base4 + upper];
                    ushort4 lower_norm = norm_weight4[part];
                    ushort4 upper_norm = norm_weight4[upper];
                    float4 lower_value = h3_bf16x4_to_f32(lower_bits) * inv *
                        h3_bf16x4_to_f32(lower_norm);
                    float4 upper_value = h3_bf16x4_to_f32(upper_bits) * inv *
                        h3_bf16x4_to_f32(upper_norm);
                    uint rope_base = global_row * (args.rope_half / 4);
                    ushort4 cosine_bits = rope_cos4[rope_base + part];
                    ushort4 sine_bits = rope_sin4[rope_base + part];
                    float4 cosine = h3_bf16x4_to_f32(cosine_bits);
                    float4 sine = h3_bf16x4_to_f32(sine_bits);
                    float4 lower_output = lower_value * cosine -
                        upper_value * sine;
                    float4 upper_output = upper_value * cosine +
                        lower_value * sine;
                    destination4[base4 + part] =
                        h3_f32x4_to_bf16(lower_output);
                    destination4[base4 + upper] =
                        h3_f32x4_to_bf16(upper_output);
                } else {
                    uint dimension = part + ROPE_PAIRS / 4;
                    ushort4 value_bits = destination4[base4 + dimension];
                    ushort4 norm_bits = norm_weight4[dimension];
                    destination4[base4 + dimension] = h3_f32x4_to_bf16(
                        h3_bf16x4_to_f32(value_bits) * inv *
                        h3_bf16x4_to_f32(norm_bits));
                }
            }
        } else for (uint unit = tid; unit < TILE * NORMALIZED_UNITS;
                    unit += 256) {
            uint local_row = unit / NORMALIZED_UNITS;
            uint part = unit - local_row * NORMALIZED_UNITS;
            uint global_row = row_start + local_row;
            if (global_row >= args.rows) continue;
            uint base = global_row * TILE;
            float inv = inverse[local_row];
            if (part < ROPE_PAIRS) {
                uint upper = part + ROPE_PAIRS;
                float lower_value = (float)destination[base + part] * inv *
                                    (float)norm_weight[part];
                float upper_value = (float)destination[base + upper] * inv *
                                    (float)norm_weight[upper];
                float c = (float)rope_cos[
                    global_row * args.rope_half + part];
                float s = (float)rope_sin[
                    global_row * args.rope_half + part];
                destination[base + part] =
                    (bfloat)(lower_value * c - upper_value * s);
                destination[base + upper] =
                    (bfloat)(upper_value * c + lower_value * s);
            } else {
                uint dimension = part + ROPE_PAIRS;
                destination[base + dimension] = (bfloat)(
                    (float)destination[base + dimension] * inv *
                    (float)norm_weight[dimension]);
            }
        }
    }
}

typedef decltype(h3_qkv_project_split_rope_nax_r128_morton4_impl_int8<128>)
    h3_qkv_project_split_rope_nax_r128_morton4_int8_t;
template [[host_name("h3_qkv_project_split_rope_nax_r128_morton4_int8")]]
kernel h3_qkv_project_split_rope_nax_r128_morton4_int8_t
    h3_qkv_project_split_rope_nax_r128_morton4_impl_int8<128>;
template [[host_name("h3_qkv_project_split_rope_nax_r128_k5376_morton4_int8")]]
kernel h3_qkv_project_split_rope_nax_r128_morton4_int8_t
    h3_qkv_project_split_rope_nax_r128_morton4_impl_int8<5376>;

/* QKV variant that caches the row and checkpoint-column scale vectors. After
 * every cooperative fragment has consumed the scales, the first half is
 * recycled for inverse RMS and the second half for Q/K normalization weights. */
template<uint K_TILE>
kernel void h3_qkv_project_split_rope_local_scales_nax_r128_morton4_impl_int8(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *query [[buffer(4)]],
                           device bfloat *key [[buffer(5)]],
                           device bfloat *value [[buffer(6)]],
                           device const bfloat *q_weight [[buffer(7)]],
                           device const bfloat *k_weight [[buffer(8)]],
                           device const bfloat *rope_cos [[buffer(9)]],
                           device const bfloat *rope_sin [[buffer(10)]],
                           constant h3_qkv_project_rope_args &args
                               [[buffer(11)]],
                           uint code [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TILE = 128;
    constexpr uint STREAMS = 3;
    constexpr uint ROPE_PAIRS = 48;
    constexpr uint NORMALIZED_UNITS = ROPE_PAIRS +
        (TILE - ROPE_PAIRS * 2);
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint column_tiles = args.heads * STREAMS;
    uint2 group = h3_morton_decode_compact(code, row_tiles, column_tiles);
    uint row_start = group.x * TILE;
    uint checkpoint_column = group.y * TILE;
    uint head = group.y / STREAMS;
    uint stream = group.y - head * STREAMS;
    device bfloat *destination = stream == 0 ? query :
        stream == 1 ? key : value;
    destination += head * args.rows * TILE;
    threadgroup float scratch[TILE * 2];
    if (tid < TILE) {
        scratch[tid] = input_scales[row_start + tid];
        scratch[TILE + tid] = weight_scales[checkpoint_column + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>(
            (int)args.input_dim, (int)args.heads * (int)TILE * 3));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, K_TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    auto first_a = x.slice<TILE, K_TILE>(0, (int)row_start);
    auto first_b = w.slice<K_TILE, TILE>(0, (int)checkpoint_column);
    auto accum = mm.template get_destination_cooperative_tensor<
        decltype(first_a), decltype(first_b), int32_t>();
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++)
        if (accum.is_valid_element(element)) accum[element] = 0;
    for (uint k = 0; k < args.input_dim; k += K_TILE) {
        auto a = x.slice<TILE, K_TILE>((int)k, (int)row_start);
        auto b = w.slice<K_TILE, TILE>((int)k, (int)checkpoint_column);
        mm.run(a, b, accum);
    }
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++) {
        if (!accum.is_valid_element(element)) continue;
        auto index = accum.get_multidimensional_index(element);
        uint row = row_start + (uint)index[1];
        uint column = (uint)index[0];
        if (row < args.rows)
            destination[row * TILE + column] =
                (bfloat)((float)accum[element] * scratch[(uint)index[1]] *
                         scratch[TILE + column]);
    }
    if (stream < 2) {
        device const bfloat *norm_weight = stream == 0 ? q_weight : k_weight;
        threadgroup_barrier(mem_flags::mem_device |
                            mem_flags::mem_threadgroup);
        uint row = row_start + tid;
        if (tid < TILE) {
            scratch[TILE + tid] = (float)norm_weight[tid];
            if (row < args.rows) {
                float sum = 0.0f;
                if (args.head_major & 2u) {
                    device const bfloat4 *destination4 =
                        reinterpret_cast<device const bfloat4 *>(destination);
                    uint vector_base = row * (TILE / 4);
                    for (uint vector = 0; vector < TILE / 4; vector++) {
                        float4 elements =
                            float4(destination4[vector_base + vector]);
                        sum = fma(elements.x, elements.x, sum);
                        sum = fma(elements.y, elements.y, sum);
                        sum = fma(elements.z, elements.z, sum);
                        sum = fma(elements.w, elements.w, sum);
                    }
                } else {
                    for (uint dimension = 0; dimension < TILE; dimension++) {
                        float element =
                            (float)destination[row * TILE + dimension];
                        sum = fma(element, element, sum);
                    }
                }
                scratch[tid] = rsqrt(sum / float(TILE) + args.epsilon);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (args.head_major & 4u) {
            constexpr uint PACKED_UNITS = NORMALIZED_UNITS / 4;
            device ushort4 *destination4 =
                reinterpret_cast<device ushort4 *>(destination);
            device const ushort4 *rope_cos4 =
                reinterpret_cast<device const ushort4 *>(rope_cos);
            device const ushort4 *rope_sin4 =
                reinterpret_cast<device const ushort4 *>(rope_sin);
            threadgroup float4 *norm_weight4 =
                reinterpret_cast<threadgroup float4 *>(scratch + TILE);
            for (uint unit = tid; unit < TILE * PACKED_UNITS; unit += 256) {
                uint local_row = unit / PACKED_UNITS;
                uint part = unit - local_row * PACKED_UNITS;
                uint global_row = row_start + local_row;
                if (global_row >= args.rows) continue;
                uint base4 = global_row * (TILE / 4);
                float inv = scratch[local_row];
                if (part < ROPE_PAIRS / 4) {
                    uint upper = part + ROPE_PAIRS / 4;
                    ushort4 lower_bits = destination4[base4 + part];
                    ushort4 upper_bits = destination4[base4 + upper];
                    float4 lower_value = h3_bf16x4_to_f32(lower_bits) * inv *
                        norm_weight4[part];
                    float4 upper_value = h3_bf16x4_to_f32(upper_bits) * inv *
                        norm_weight4[upper];
                    uint rope_base = global_row * (args.rope_half / 4);
                    ushort4 cosine_bits = rope_cos4[rope_base + part];
                    ushort4 sine_bits = rope_sin4[rope_base + part];
                    float4 cosine = h3_bf16x4_to_f32(cosine_bits);
                    float4 sine = h3_bf16x4_to_f32(sine_bits);
                    float4 lower_output = lower_value * cosine -
                        upper_value * sine;
                    float4 upper_output = upper_value * cosine +
                        lower_value * sine;
                    destination4[base4 + part] =
                        h3_f32x4_to_bf16(lower_output);
                    destination4[base4 + upper] =
                        h3_f32x4_to_bf16(upper_output);
                } else {
                    uint dimension = part + ROPE_PAIRS / 4;
                    ushort4 value_bits = destination4[base4 + dimension];
                    destination4[base4 + dimension] = h3_f32x4_to_bf16(
                        h3_bf16x4_to_f32(value_bits) * inv *
                        norm_weight4[dimension]);
                }
            }
        } else for (uint unit = tid; unit < TILE * NORMALIZED_UNITS;
                    unit += 256) {
            uint local_row = unit / NORMALIZED_UNITS;
            uint part = unit - local_row * NORMALIZED_UNITS;
            uint global_row = row_start + local_row;
            if (global_row >= args.rows) continue;
            uint base = global_row * TILE;
            float inv = scratch[local_row];
            if (part < ROPE_PAIRS) {
                uint upper = part + ROPE_PAIRS;
                float lower_value = (float)destination[base + part] * inv *
                                    scratch[TILE + part];
                float upper_value = (float)destination[base + upper] * inv *
                                    scratch[TILE + upper];
                float c = (float)rope_cos[
                    global_row * args.rope_half + part];
                float s = (float)rope_sin[
                    global_row * args.rope_half + part];
                destination[base + part] =
                    (bfloat)(lower_value * c - upper_value * s);
                destination[base + upper] =
                    (bfloat)(upper_value * c + lower_value * s);
            } else {
                uint dimension = part + ROPE_PAIRS;
                destination[base + dimension] = (bfloat)(
                    (float)destination[base + dimension] * inv *
                    scratch[TILE + dimension]);
            }
        }
    }
}

typedef decltype(
    h3_qkv_project_split_rope_local_scales_nax_r128_morton4_impl_int8<128>)
    h3_qkv_project_split_rope_local_scales_nax_r128_morton4_int8_t;
template [[host_name(
    "h3_qkv_project_split_rope_local_scales_nax_r128_morton4_int8")]]
kernel h3_qkv_project_split_rope_local_scales_nax_r128_morton4_int8_t
    h3_qkv_project_split_rope_local_scales_nax_r128_morton4_impl_int8<128>;
template [[host_name(
    "h3_qkv_project_split_rope_local_scales_nax_r128_k5376_morton4_int8")]]
kernel h3_qkv_project_split_rope_local_scales_nax_r128_morton4_int8_t
    h3_qkv_project_split_rope_local_scales_nax_r128_morton4_impl_int8<5376>;

/* INPUT_DIM=5376 lets Metal schedule H3's fixed FC1 K loop without unrolling
 * its 42 TensorOps slices; zero retains the generic runtime-bound fallback. */
template<uint INPUT_DIM, uint K_TILE>
kernel void h3_fc1_swiglu_nax_r128_impl_int8(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]]) {
    constexpr uint TILE = 128;
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint column_tiles = args.output_dim / TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * TILE;
    uint column_start = group.y * TILE;
    uint input_dim = INPUT_DIM ? INPUT_DIM : args.input_dim;
    constexpr bool FULL_PRODUCT = INPUT_DIM != 0 && K_TILE == INPUT_DIM;
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)input_dim,
                                     (int)args.output_dim * 2));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, K_TILE, false, true, true,
        FULL_PRODUCT ? matmul2d_descriptor::mode::multiply :
                       matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    threadgroup bfloat gate_tile[TILE * TILE];
    {
        auto first_a = x.slice<TILE, K_TILE>(0, (int)row_start);
        auto first_b = w.slice<K_TILE, TILE>(0, (int)column_start);
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(first_a), decltype(first_b), int32_t>();
        if constexpr (!FULL_PRODUCT) {
            #pragma clang loop unroll(full)
            for (ushort element = 0; element < accum.get_capacity(); element++)
                if (accum.is_valid_element(element)) accum[element] = 0;
        }
        if (INPUT_DIM) {
            for (uint k = 0; k < INPUT_DIM; k += K_TILE) {
                auto a = x.slice<TILE, K_TILE>((int)k, (int)row_start);
                auto b = w.slice<K_TILE, TILE>((int)k, (int)column_start);
                mm.run(a, b, accum);
            }
        } else {
            for (uint k = 0; k < input_dim; k += K_TILE) {
                auto a = x.slice<TILE, K_TILE>((int)k, (int)row_start);
                auto b = w.slice<K_TILE, TILE>((int)k, (int)column_start);
                mm.run(a, b, accum);
            }
        }
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++) {
            if (!accum.is_valid_element(element)) continue;
            auto index = accum.get_multidimensional_index(element);
            uint row = row_start + (uint)index[1];
            uint column = column_start + (uint)index[0];
            float value = (float)accum[element] * input_scales[row] *
                          weight_scales[column];
            gate_tile[(uint)index[1] * TILE + (uint)index[0]] =
                (bfloat)value;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto first_a = x.slice<TILE, K_TILE>(0, (int)row_start);
        auto first_b = w.slice<K_TILE, TILE>(
            0, (int)args.output_dim + (int)column_start);
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(first_a), decltype(first_b), int32_t>();
        if constexpr (!FULL_PRODUCT) {
            #pragma clang loop unroll(full)
            for (ushort element = 0; element < accum.get_capacity(); element++)
                if (accum.is_valid_element(element)) accum[element] = 0;
        }
        if (INPUT_DIM) {
            for (uint k = 0; k < INPUT_DIM; k += K_TILE) {
                auto a = x.slice<TILE, K_TILE>((int)k, (int)row_start);
                auto b = w.slice<K_TILE, TILE>(
                    (int)k, (int)args.output_dim + (int)column_start);
                mm.run(a, b, accum);
            }
        } else {
            for (uint k = 0; k < input_dim; k += K_TILE) {
                auto a = x.slice<TILE, K_TILE>((int)k, (int)row_start);
                auto b = w.slice<K_TILE, TILE>(
                    (int)k, (int)args.output_dim + (int)column_start);
                mm.run(a, b, accum);
            }
        }
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++) {
            if (!accum.is_valid_element(element)) continue;
            auto index = accum.get_multidimensional_index(element);
            uint local = (uint)index[1] * TILE + (uint)index[0];
            uint row = row_start + (uint)index[1];
            uint column = column_start + (uint)index[0];
            if (row >= args.rows) continue;
            float gate = (float)gate_tile[local];
            float up = (float)accum[element] * input_scales[row] *
                       weight_scales[args.output_dim + column];
            output[row * args.output_dim + column] =
                (bfloat)(gate / (1.0f + exp(-gate)) * up);
        }
    }
}

typedef decltype(h3_fc1_swiglu_nax_r128_impl_int8<0, 128>)
    h3_fc1_swiglu_int8_nax_r128_t;
template [[host_name("h3_fc1_swiglu_nax_r128_int8")]]
kernel h3_fc1_swiglu_int8_nax_r128_t
    h3_fc1_swiglu_nax_r128_impl_int8<0, 128>;
template [[host_name("h3_fc1_swiglu_nax_r128_k5376_int8")]]
kernel h3_fc1_swiglu_int8_nax_r128_t
    h3_fc1_swiglu_nax_r128_impl_int8<5376, 128>;
template [[host_name("h3_fc1_swiglu_nax_r128_full_k5376_int8")]]
kernel h3_fc1_swiglu_int8_nax_r128_t
    h3_fc1_swiglu_nax_r128_impl_int8<5376, 5376>;

/* Gate and up use the same cooperative-fragment mapping. Preserve the gate's
 * existing BF16 rounding point in thread-private storage, then consume it
 * after the up projection without a 32 KiB threadgroup tile or barrier. */
kernel void h3_fc1_swiglu_local_nax_r128_int8(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]]) {
    constexpr uint TILE = 128;
    constexpr uint FRAGMENT_CAPACITY = 64;
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint column_tiles = args.output_dim / TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * TILE;
    uint column_start = group.y * TILE;
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)args.input_dim,
                                     (int)args.output_dim * 2));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    thread bfloat gate_values[FRAGMENT_CAPACITY];
    {
        auto first_a = x.slice<TILE, TILE>(0, (int)row_start);
        auto first_b = w.slice<TILE, TILE>(0, (int)column_start);
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(first_a), decltype(first_b), int32_t>();
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++)
            if (accum.is_valid_element(element)) accum[element] = 0;
        for (uint k = 0; k < args.input_dim; k += TILE) {
            auto a = x.slice<TILE, TILE>((int)k, (int)row_start);
            auto b = w.slice<TILE, TILE>((int)k, (int)column_start);
            mm.run(a, b, accum);
        }
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++) {
            if (!accum.is_valid_element(element)) continue;
            auto index = accum.get_multidimensional_index(element);
            uint row = row_start + (uint)index[1];
            uint column = column_start + (uint)index[0];
            float value = (float)accum[element] * input_scales[row] *
                          weight_scales[column];
            gate_values[element] = (bfloat)value;
        }
    }
    {
        auto first_a = x.slice<TILE, TILE>(0, (int)row_start);
        auto first_b = w.slice<TILE, TILE>(
            0, (int)args.output_dim + (int)column_start);
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(first_a), decltype(first_b), int32_t>();
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++)
            if (accum.is_valid_element(element)) accum[element] = 0;
        for (uint k = 0; k < args.input_dim; k += TILE) {
            auto a = x.slice<TILE, TILE>((int)k, (int)row_start);
            auto b = w.slice<TILE, TILE>(
                (int)k, (int)args.output_dim + (int)column_start);
            mm.run(a, b, accum);
        }
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++) {
            if (!accum.is_valid_element(element)) continue;
            auto index = accum.get_multidimensional_index(element);
            uint row = row_start + (uint)index[1];
            uint column = column_start + (uint)index[0];
            if (row >= args.rows) continue;
            float gate = (float)gate_values[element];
            float up = (float)accum[element] * input_scales[row] *
                       weight_scales[args.output_dim + column];
            output[row * args.output_dim + column] =
                (bfloat)(gate / (1.0f + exp(-gate)) * up);
        }
    }
}

kernel void h3_linear_nax_r128_int8(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]]) {
    constexpr uint TILE = 128;
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint column_tiles = args.output_dim / TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * TILE;
    uint column_start = group.y * TILE;
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)args.input_dim,
                                     (int)args.output_dim));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    auto first_a = x.slice<TILE, TILE>(0, (int)row_start);
    auto first_b = w.slice<TILE, TILE>(0, (int)column_start);
    auto accum = mm.template get_destination_cooperative_tensor<
        decltype(first_a), decltype(first_b), int32_t>();
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++)
        if (accum.is_valid_element(element)) accum[element] = 0;
    for (uint k = 0; k < args.input_dim; k += TILE) {
        auto a = x.slice<TILE, TILE>((int)k, (int)row_start);
        auto b = w.slice<TILE, TILE>((int)k, (int)column_start);
        mm.run(a, b, accum);
    }
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++) {
        if (!accum.is_valid_element(element)) continue;
        auto index = accum.get_multidimensional_index(element);
        uint row = row_start + (uint)index[1];
        uint column = column_start + (uint)index[0];
        if (row < args.rows)
            output[row * args.output_dim + column] =
                (bfloat)((float)accum[element] * input_scales[row] *
                         weight_scales[column]);
    }
}

/* One-scale FC2 path. A static full-K product lets NAX own the
 * complete 14336-wide reduction; scale loads overlap that long operation. */
kernel void h3_linear_nax_r128_full_k14336_int8(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint TILE = 128;
    constexpr uint INPUT_DIM = 14336;
    constexpr uint OUTPUT_DIM = 5376;
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, OUTPUT_DIM / TILE);
    uint row_start = group.x * TILE;
    uint column_start = group.y * TILE;
    threadgroup float local_input_scales[TILE];
    threadgroup float local_weight_scales[TILE];
    if (tid < TILE) {
        local_input_scales[tid] = input_scales[row_start + tid];
        local_weight_scales[tid] = weight_scales[column_start + tid];
    }
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)INPUT_DIM,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)INPUT_DIM,
                                     (int)OUTPUT_DIM));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, INPUT_DIM, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    auto a = x.slice<TILE, INPUT_DIM>(0, (int)row_start);
    auto b = w.slice<INPUT_DIM, TILE>(0, (int)column_start);
    auto accum = mm.template get_destination_cooperative_tensor<
        decltype(a), decltype(b), int32_t>();
    mm.run(a, b, accum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++) {
        if (!accum.is_valid_element(element)) continue;
        auto index = accum.get_multidimensional_index(element);
        uint row = row_start + (uint)index[1];
        uint column = column_start + (uint)index[0];
        if (row < args.rows)
            output[row * OUTPUT_DIM + column] =
                (bfloat)((float)accum[element] *
                    local_input_scales[(uint)index[1]] *
                    local_weight_scales[(uint)index[0]]);
    }
}

kernel void h3_linear_nax_r128x256_full_k14336_int8(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint ROW_TILE = 128;
    constexpr uint COLUMN_TILE = 256;
    constexpr uint INPUT_DIM = 14336;
    constexpr uint OUTPUT_DIM = 5376;
    uint padded_rows = (args.rows + ROW_TILE - 1) & ~(ROW_TILE - 1);
    uint row_tiles = padded_rows / ROW_TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, OUTPUT_DIM / COLUMN_TILE);
    uint row_start = group.x * ROW_TILE;
    uint column_start = group.y * COLUMN_TILE;
    threadgroup float local_input_scales[ROW_TILE];
    threadgroup float local_weight_scales[COLUMN_TILE];
    if (tid < COLUMN_TILE) {
        if (tid < ROW_TILE)
            local_input_scales[tid] = input_scales[row_start + tid];
        local_weight_scales[tid] = weight_scales[column_start + tid];
    }
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)INPUT_DIM,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)INPUT_DIM,
                                     (int)OUTPUT_DIM));
    constexpr auto descriptor = matmul2d_descriptor(
        ROW_TILE, COLUMN_TILE, INPUT_DIM, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<16>> mm;
    auto a = x.slice<ROW_TILE, INPUT_DIM>(0, (int)row_start);
    auto b = w.slice<INPUT_DIM, COLUMN_TILE>(0, (int)column_start);
    auto accum = mm.template get_destination_cooperative_tensor<
        decltype(a), decltype(b), int32_t>();
    mm.run(a, b, accum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++) {
        if (!accum.is_valid_element(element)) continue;
        auto index = accum.get_multidimensional_index(element);
        uint row = row_start + (uint)index[1];
        uint column = column_start + (uint)index[0];
        if (row < args.rows)
            output[row * OUTPUT_DIM + column] =
                (bfloat)((float)accum[element] *
                    local_input_scales[(uint)index[1]] *
                    local_weight_scales[(uint)index[0]]);
    }
}

/* Cache the two 128-value dequantization vectors once per projection tile.
 * The cooperative output fragment otherwise rereads them for every element. */
template<uint INPUT_DIM, uint OUTPUT_DIM>
kernel void h3_linear_local_scales_nax_r128_impl_int8(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint TILE = 128;
    uint padded_rows = (args.rows + TILE - 1) & ~(TILE - 1);
    uint row_tiles = padded_rows / TILE;
    uint output_dim = OUTPUT_DIM ? OUTPUT_DIM : args.output_dim;
    uint column_tiles = output_dim / TILE;
    uint2 group = h3_morton_decode_compact(code, row_tiles, column_tiles);
    uint row_start = group.x * TILE;
    uint column_start = group.y * TILE;
    uint input_dim = INPUT_DIM ? INPUT_DIM : args.input_dim;
    threadgroup float local_input_scales[TILE];
    threadgroup float local_weight_scales[TILE];
    if (tid < TILE) {
        local_input_scales[tid] = input_scales[row_start + tid];
        local_weight_scales[tid] = weight_scales[column_start + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)input_dim,
                                     (int)output_dim));
    constexpr auto descriptor = matmul2d_descriptor(
        TILE, TILE, TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto first_descriptor = matmul2d_descriptor(
        TILE, TILE, TILE, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    matmul2d<first_descriptor, execution_simdgroups<8>> first_mm;
    auto first_a = x.slice<TILE, TILE>(0, (int)row_start);
    auto first_b = w.slice<TILE, TILE>(0, (int)column_start);
    auto accum = mm.template get_destination_cooperative_tensor<
        decltype(first_a), decltype(first_b), int32_t>();
    first_mm.run(first_a, first_b, accum);
    if (INPUT_DIM) {
        for (uint k = TILE; k < INPUT_DIM; k += TILE) {
            auto a = x.slice<TILE, TILE>((int)k, (int)row_start);
            auto b = w.slice<TILE, TILE>((int)k, (int)column_start);
            mm.run(a, b, accum);
        }
    } else {
        for (uint k = TILE; k < input_dim; k += TILE) {
            auto a = x.slice<TILE, TILE>((int)k, (int)row_start);
            auto b = w.slice<TILE, TILE>((int)k, (int)column_start);
            mm.run(a, b, accum);
        }
    }
    #pragma clang loop unroll(full)
    for (ushort element = 0; element < accum.get_capacity(); element++) {
        if (!accum.is_valid_element(element)) continue;
        auto index = accum.get_multidimensional_index(element);
        uint row = row_start + (uint)index[1];
        uint column = column_start + (uint)index[0];
        if (row < args.rows)
            output[row * output_dim + column] =
                (bfloat)((float)accum[element] *
                         local_input_scales[(uint)index[1]] *
                         local_weight_scales[(uint)index[0]]);
    }
}

typedef decltype(h3_linear_local_scales_nax_r128_impl_int8<0, 0>)
    h3_linear_local_scales_nax_r128_int8_t;
template [[host_name("h3_linear_local_scales_nax_r128_int8")]]
kernel h3_linear_local_scales_nax_r128_int8_t
    h3_linear_local_scales_nax_r128_impl_int8<0, 0>;
template [[host_name("h3_linear_local_scales_nax_r128_k7168_int8")]]
kernel h3_linear_local_scales_nax_r128_int8_t
    h3_linear_local_scales_nax_r128_impl_int8<7168, 5376>;

/* FC2 is more sensitive to a single scale spanning all 14336 activated
 * channels.  Retain one activation scale per 1024-wide K group, accumulate
 * each group's exact int32 product separately, then apply its scale before
 * adding it to the FP32 tile.  The 128x64 tile keeps that FP32 tile within
 * the M5 threadgroup-memory limit. */
kernel void h3_linear_grouped_nax_r128x64_int8(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint ROW_TILE = 128;
    constexpr uint COLUMN_TILE = 64;
    constexpr uint K_TILE = 128;
    constexpr uint SCALE_GROUP = 1024;
    constexpr uint K_TILES_PER_GROUP = SCALE_GROUP / K_TILE;
    uint padded_rows = (args.rows + ROW_TILE - 1) & ~(ROW_TILE - 1);
    uint row_tiles = padded_rows / ROW_TILE;
    uint column_tiles = args.output_dim / COLUMN_TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * ROW_TILE;
    uint column_start = group.y * COLUMN_TILE;
    uint scale_groups = args.input_dim / SCALE_GROUP;
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)args.input_dim,
                                     (int)args.output_dim));
    constexpr auto descriptor = matmul2d_descriptor(
        ROW_TILE, COLUMN_TILE, K_TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<4>> mm;
    threadgroup float totals[ROW_TILE * COLUMN_TILE];
    for (uint scale_group = 0; scale_group < scale_groups; scale_group++) {
        uint k_start = scale_group * SCALE_GROUP;
        auto first_a = x.slice<ROW_TILE, K_TILE>(
            (int)k_start, (int)row_start);
        auto first_b = w.slice<K_TILE, COLUMN_TILE>(
            (int)k_start, (int)column_start);
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(first_a), decltype(first_b), int32_t>();
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++)
            if (accum.is_valid_element(element)) accum[element] = 0;
        #pragma clang loop unroll(full)
        for (uint k_tile = 0; k_tile < K_TILES_PER_GROUP; k_tile++) {
            uint k = k_start + k_tile * K_TILE;
            auto a = x.slice<ROW_TILE, K_TILE>((int)k, (int)row_start);
            auto b = w.slice<K_TILE, COLUMN_TILE>(
                (int)k, (int)column_start);
            mm.run(a, b, accum);
        }
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++) {
            if (!accum.is_valid_element(element)) continue;
            auto index = accum.get_multidimensional_index(element);
            uint local = (uint)index[1] * COLUMN_TILE +
                         (uint)index[0];
            uint row = row_start + (uint)index[1];
            uint column = column_start + (uint)index[0];
            float value = (float)accum[element] *
                input_scales[row * scale_groups + scale_group] *
                weight_scales[column];
            if (scale_group == 0) totals[local] = value;
            else totals[local] += value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint local = tid; local < ROW_TILE * COLUMN_TILE; local += 128) {
        uint row = row_start + local / COLUMN_TILE;
        uint column = column_start + local % COLUMN_TILE;
        if (row < args.rows)
            output[row * args.output_dim + column] = (bfloat)totals[local];
    }
}

/* Same scaled K-group arithmetic as the threadgroup-tile version, but the
 * cooperative tensor assigns the same fragment element to the same thread
 * for every K slice. Keep those 64 FP32 totals private and issue two
 * 512-wide scale-group products before draining either fragment. */
kernel void h3_linear_grouped_local_nax_r128x64_int8(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint ROW_TILE = 128;
    constexpr uint COLUMN_TILE = 64;
    constexpr uint K_TILE = 512;
    constexpr uint SCALE_GROUP = 1024;
    constexpr uint K_TILES_PER_GROUP = SCALE_GROUP / K_TILE;
    constexpr uint SCALE_GROUPS = 14;
    constexpr uint FRAGMENT_CAPACITY = 64;
    uint padded_rows = (args.rows + ROW_TILE - 1) & ~(ROW_TILE - 1);
    uint row_tiles = padded_rows / ROW_TILE;
    uint column_tiles = args.output_dim / COLUMN_TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * ROW_TILE;
    uint column_start = group.y * COLUMN_TILE;
    uint scale_groups = args.input_dim / SCALE_GROUP;
    threadgroup float local_input_scales[ROW_TILE * SCALE_GROUPS];
    threadgroup float local_weight_scales[COLUMN_TILE];
    for (uint local = tid; local < ROW_TILE * SCALE_GROUPS; local += 256) {
        uint row = row_start + local / SCALE_GROUPS;
        uint scale_group = local % SCALE_GROUPS;
        local_input_scales[local] =
            input_scales[row * SCALE_GROUPS + scale_group];
    }
    if (tid < COLUMN_TILE)
        local_weight_scales[tid] = weight_scales[column_start + tid];
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)args.input_dim,
                                     (int)args.output_dim));
    constexpr auto descriptor = matmul2d_descriptor(
        ROW_TILE, COLUMN_TILE, K_TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto first_descriptor = matmul2d_descriptor(
        ROW_TILE, COLUMN_TILE, K_TILE, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    matmul2d<first_descriptor, execution_simdgroups<8>> first_mm;
    thread float totals[FRAGMENT_CAPACITY];
    for (uint scale_group = 0; scale_group < scale_groups;
         scale_group += 2) {
        uint first_k = scale_group * SCALE_GROUP;
        uint second_k = first_k + SCALE_GROUP;
        auto first_a = x.slice<ROW_TILE, K_TILE>(
            (int)first_k, (int)row_start);
        auto first_b = w.slice<K_TILE, COLUMN_TILE>(
            (int)first_k, (int)column_start);
        auto first_accum = mm.template get_destination_cooperative_tensor<
            decltype(first_a), decltype(first_b), int32_t>();
        first_mm.run(first_a, first_b, first_accum);
        #pragma clang loop unroll(full)
        for (uint k_tile = 1; k_tile < K_TILES_PER_GROUP; k_tile++) {
            uint k = first_k + k_tile * K_TILE;
            auto a = x.slice<ROW_TILE, K_TILE>((int)k, (int)row_start);
            auto b = w.slice<K_TILE, COLUMN_TILE>(
                (int)k, (int)column_start);
            mm.run(a, b, first_accum);
        }
        auto second_a = x.slice<ROW_TILE, K_TILE>(
            (int)second_k, (int)row_start);
        auto second_b = w.slice<K_TILE, COLUMN_TILE>(
            (int)second_k, (int)column_start);
        auto second_accum = mm.template get_destination_cooperative_tensor<
            decltype(second_a), decltype(second_b), int32_t>();
        first_mm.run(second_a, second_b, second_accum);
        #pragma clang loop unroll(full)
        for (uint k_tile = 1; k_tile < K_TILES_PER_GROUP; k_tile++) {
            uint k = second_k + k_tile * K_TILE;
            auto a = x.slice<ROW_TILE, K_TILE>((int)k, (int)row_start);
            auto b = w.slice<K_TILE, COLUMN_TILE>(
                (int)k, (int)column_start);
            mm.run(a, b, second_accum);
        }
        if (scale_group == 0)
            threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < first_accum.get_capacity();
             element++) {
            if (!first_accum.is_valid_element(element)) continue;
            auto index = first_accum.get_multidimensional_index(element);
            float value = (float)first_accum[element] *
                local_input_scales[(uint)index[1] * SCALE_GROUPS +
                                   scale_group] *
                local_weight_scales[(uint)index[0]];
            if (scale_group == 0) totals[element] = value;
            else totals[element] += value;
        }
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < second_accum.get_capacity();
             element++) {
            if (!second_accum.is_valid_element(element)) continue;
            auto index = second_accum.get_multidimensional_index(element);
            uint row = row_start + (uint)index[1];
            uint column = column_start + (uint)index[0];
            float value = (float)second_accum[element] *
                local_input_scales[(uint)index[1] * SCALE_GROUPS +
                                   scale_group + 1] *
                local_weight_scales[(uint)index[0]];
            totals[element] += value;
            if (scale_group + 2 == scale_groups && row < args.rows)
                output[row * args.output_dim + column] =
                    (bfloat)totals[element];
        }
    }
}

/* Wider-output form: the doubled tile uses eight SIMD groups, so each thread
 * still owns 64 output elements while the grid launches half as many FC2
 * workgroups. */
kernel void h3_linear_grouped_local_nax_r128x128_int8(
                           device int8_t *input [[buffer(0)]],
                           device int8_t *weight [[buffer(1)]],
                           device const float *input_scales [[buffer(2)]],
                           device const float *weight_scales [[buffer(3)]],
                           device bfloat *output [[buffer(4)]],
                           constant linear_args &args [[buffer(5)]],
                           uint code [[threadgroup_position_in_grid]]) {
    constexpr uint ROW_TILE = 128;
    constexpr uint COLUMN_TILE = 128;
    constexpr uint K_TILE = 128;
    constexpr uint SCALE_GROUP = 1024;
    constexpr uint K_TILES_PER_GROUP = SCALE_GROUP / K_TILE;
    constexpr uint FRAGMENT_CAPACITY = 64;
    uint padded_rows = (args.rows + ROW_TILE - 1) & ~(ROW_TILE - 1);
    uint row_tiles = padded_rows / ROW_TILE;
    uint column_tiles = args.output_dim / COLUMN_TILE;
    uint2 group = h3_morton_decode_compact(
        code, row_tiles, column_tiles);
    uint row_start = group.x * ROW_TILE;
    uint column_start = group.y * COLUMN_TILE;
    uint scale_groups = args.input_dim / SCALE_GROUP;
    auto x = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>((int)args.input_dim,
                                    (int)padded_rows));
    auto w = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weight, dextents<int32_t, 2>((int)args.input_dim,
                                     (int)args.output_dim));
    constexpr auto descriptor = matmul2d_descriptor(
        ROW_TILE, COLUMN_TILE, K_TILE, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<8>> mm;
    thread float totals[FRAGMENT_CAPACITY];
    for (uint scale_group = 0; scale_group < scale_groups; scale_group++) {
        uint k_start = scale_group * SCALE_GROUP;
        auto first_a = x.slice<ROW_TILE, K_TILE>(
            (int)k_start, (int)row_start);
        auto first_b = w.slice<K_TILE, COLUMN_TILE>(
            (int)k_start, (int)column_start);
        auto accum = mm.template get_destination_cooperative_tensor<
            decltype(first_a), decltype(first_b), int32_t>();
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++)
            if (accum.is_valid_element(element)) accum[element] = 0;
        #pragma clang loop unroll(full)
        for (uint k_tile = 0; k_tile < K_TILES_PER_GROUP; k_tile++) {
            uint k = k_start + k_tile * K_TILE;
            auto a = x.slice<ROW_TILE, K_TILE>((int)k, (int)row_start);
            auto b = w.slice<K_TILE, COLUMN_TILE>(
                (int)k, (int)column_start);
            mm.run(a, b, accum);
        }
        #pragma clang loop unroll(full)
        for (ushort element = 0; element < accum.get_capacity(); element++) {
            if (!accum.is_valid_element(element)) continue;
            auto index = accum.get_multidimensional_index(element);
            uint row = row_start + (uint)index[1];
            uint column = column_start + (uint)index[0];
            float value = (float)accum[element] *
                input_scales[row * scale_groups + scale_group] *
                weight_scales[column];
            if (scale_group == 0) totals[element] = value;
            else totals[element] += value;
            if (scale_group + 1 == scale_groups && row < args.rows)
                output[row * args.output_dim + column] =
                    (bfloat)totals[element];
        }
    }
}
#endif

/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 2):
 * bfloat I/O with hardware conversions; the row reduction stays f32
 * (the accumulation genuinely must be) and the tree/rsqrt are
 * unchanged. */
kernel void h3_rms_norm_bf16(device const bfloat *input [[buffer(0)]],
                             device const bfloat *weight [[buffer(1)]],
                             device bfloat *output [[buffer(2)]],
                             constant norm_args &args [[buffer(3)]],
                             uint3 group [[threadgroup_position_in_grid]],
                             uint3 thread_position [[thread_position_in_threadgroup]],
                             uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const bfloat *x = input + row * args.width;
    float local_sum = 0.0f;
    for (uint k = tid; k < args.width; k += threads) {
        float value = float(x[k]);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = float(x[column]) * inverse;
        output[row * args.width + column] =
            bfloat(normalized * float(weight[column]));
    }
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_rms_norm_bf16_emu(device const ushort *input [[buffer(0)]],
                                 device const ushort *weight [[buffer(1)]],
                                 device ushort *output [[buffer(2)]],
                                 constant norm_args &args [[buffer(3)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint3 thread_position [[thread_position_in_threadgroup]],
                                 uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const ushort *x = input + row * args.width;
    float local_sum = 0.0f;
    for (uint k = tid; k < args.width; k += threads) {
        float value = h3_bf16_to_f32(x[k]);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = h3_bf16_to_f32(x[column]) * inverse;
        output[row * args.width + column] =
            h3_f32_to_bf16(normalized * h3_bf16_to_f32(weight[column]));
    }
}

/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 2):
 * bfloat I/O with hardware conversions; both row reductions (mean,
 * variance) stay f32. */
kernel void h3_layer_norm_bf16(device const bfloat *input [[buffer(0)]],
                               device const bfloat *weight [[buffer(1)]],
                               device const bfloat *bias [[buffer(2)]],
                               device bfloat *output [[buffer(3)]],
                               constant norm_args &args [[buffer(4)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint3 thread_position [[thread_position_in_threadgroup]],
                               uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const bfloat *x = input + row * args.width;
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads)
        local_sum += float(x[column]);
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = reductions[0] / float(args.width);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float local_square = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        float centered = float(x[column]) - mean;
        local_square = fma(centered, centered, local_square);
    }
    reductions[tid] = local_square;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = (float(x[column]) - mean) * inverse;
        float value = fma(normalized, float(weight[column]),
                          float(bias[column]));
        output[row * args.width + column] = bfloat(value);
    }
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_layer_norm_bf16_emu(device const ushort *input [[buffer(0)]],
                                   device const ushort *weight [[buffer(1)]],
                                   device const ushort *bias [[buffer(2)]],
                                   device ushort *output [[buffer(3)]],
                                   constant norm_args &args [[buffer(4)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint3 thread_position [[thread_position_in_threadgroup]],
                                   uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const ushort *x = input + row * args.width;
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads)
        local_sum += h3_bf16_to_f32(x[column]);
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = reductions[0] / float(args.width);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float local_square = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        float centered = h3_bf16_to_f32(x[column]) - mean;
        local_square = fma(centered, centered, local_square);
    }
    reductions[tid] = local_square;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = (h3_bf16_to_f32(x[column]) - mean) * inverse;
        float value = fma(normalized, h3_bf16_to_f32(weight[column]),
                          h3_bf16_to_f32(bias[column]));
        output[row * args.width + column] = h3_f32_to_bf16(value);
    }
}

struct gelu_bf16_args {
    uint elements;
    uint approximate;
};

inline float h3_erf_approx(float value) {
    float sign = value < 0.0f ? -1.0f : 1.0f;
    float x = abs(value);
    float t = 1.0f / (1.0f + 0.3275911f * x);
    float polynomial = (((((1.061405429f * t - 1.453152027f) * t) +
                           1.421413741f) * t - 0.284496736f) * t +
                           0.254829592f) * t;
    return sign * (1.0f - polynomial * exp(-x * x));
}

/* Native bfloat twin — family 9+ (docs/bf16-native.md); the gelu math
 * stays f32 (tanh/erf), only the casts go through real bfloat. */
kernel void h3_gelu_bf16(device const bfloat *input [[buffer(0)]],
                         device bfloat *output [[buffer(1)]],
                         constant gelu_bf16_args &args [[buffer(2)]],
                         uint index [[thread_position_in_grid]]) {
    if (index >= args.elements) return;
    float value = float(input[index]);
    float activated;
    if (args.approximate) {
        float inner = 0.7978845608028654f *
            (value + 0.044715f * value * value * value);
        /* Apple GPU tanh may return NaN for large finite arguments under the
         * runtime compiler's fast-math mode. Saturation is already exact at
         * BF16 precision outside this range. */
        activated = inner <= -10.0f ? 0.0f :
                    inner >= 10.0f ? value :
                    0.5f * value * (1.0f + tanh(inner));
    } else {
        activated = value <= -10.0f ? 0.0f :
                    value >= 10.0f ? value :
                    0.5f * value *
                    (1.0f + h3_erf_approx(value * 0.7071067811865475f));
    }
    output[index] = bfloat(activated);
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_gelu_bf16_emu(device const ushort *input [[buffer(0)]],
                             device ushort *output [[buffer(1)]],
                             constant gelu_bf16_args &args [[buffer(2)]],
                             uint index [[thread_position_in_grid]]) {
    if (index >= args.elements) return;
    float value = h3_bf16_to_f32(input[index]);
    float activated;
    if (args.approximate) {
        float inner = 0.7978845608028654f *
            (value + 0.044715f * value * value * value);
        /* Apple GPU tanh may return NaN for large finite arguments under the
         * runtime compiler's fast-math mode. Saturation is already exact at
         * BF16 precision outside this range. */
        activated = inner <= -10.0f ? 0.0f :
                    inner >= 10.0f ? value :
                    0.5f * value * (1.0f + tanh(inner));
    } else {
        activated = value <= -10.0f ? 0.0f :
                    value >= 10.0f ? value :
                    0.5f * value *
                    (1.0f + h3_erf_approx(value * 0.7071067811865475f));
    }
    output[index] = h3_f32_to_bf16(activated);
}

/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 4):
 * bfloat I/O with hardware conversions; the RoPE math stays f32 and
 * the value copy is word-identical. */
kernel void h3_vision_qkv_rope_bf16(
                            device const bfloat *qkv [[buffer(0)]],
                            device const bfloat *rope_cos [[buffer(1)]],
                            device const bfloat *rope_sin [[buffer(2)]],
                            device bfloat *query [[buffer(3)]],
                            device bfloat *key [[buffer(4)]],
                            device bfloat *value [[buffer(5)]],
                            constant qkv_args &args [[buffer(6)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint dimension = gid.x;
    uint head = gid.y;
    uint row = gid.z;
    if (dimension >= args.head_dim || head >= args.heads ||
        row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = row_base + inner + head * args.head_dim;
    uint v_base = row_base + inner * 2 + head * args.head_dim;
    uint half_dim = args.rope_half;
    uint rope_index = row * half_dim + dimension % half_dim;
    float c = float(rope_cos[rope_index]);
    float s = float(rope_sin[rope_index]);
    uint pair = dimension < half_dim ? dimension + half_dim :
                dimension - half_dim;
    float q0 = float(qkv[q_base + dimension]);
    float k0 = float(qkv[k_base + dimension]);
    float q1 = float(qkv[q_base + pair]);
    float k1 = float(qkv[k_base + pair]);
    float qr = dimension < half_dim ? q0 * c - q1 * s : q0 * c + q1 * s;
    float kr = dimension < half_dim ? k0 * c - k1 * s : k0 * c + k1 * s;
    uint output_index = (row * args.heads + head) * args.head_dim + dimension;
    query[output_index] = bfloat(qr);
    key[output_index] = bfloat(kr);
    value[output_index] = qkv[v_base + dimension];
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_vision_qkv_rope_bf16_emu(
                            device const ushort *qkv [[buffer(0)]],
                            device const ushort *rope_cos [[buffer(1)]],
                            device const ushort *rope_sin [[buffer(2)]],
                            device ushort *query [[buffer(3)]],
                            device ushort *key [[buffer(4)]],
                            device ushort *value [[buffer(5)]],
                            constant qkv_args &args [[buffer(6)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint dimension = gid.x;
    uint head = gid.y;
    uint row = gid.z;
    if (dimension >= args.head_dim || head >= args.heads ||
        row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = row_base + inner + head * args.head_dim;
    uint v_base = row_base + inner * 2 + head * args.head_dim;
    uint half_dim = args.rope_half;
    uint rope_index = row * half_dim + dimension % half_dim;
    float c = h3_bf16_to_f32(rope_cos[rope_index]);
    float s = h3_bf16_to_f32(rope_sin[rope_index]);
    uint pair = dimension < half_dim ? dimension + half_dim :
                dimension - half_dim;
    float q0 = h3_bf16_to_f32(qkv[q_base + dimension]);
    float k0 = h3_bf16_to_f32(qkv[k_base + dimension]);
    float q1 = h3_bf16_to_f32(qkv[q_base + pair]);
    float k1 = h3_bf16_to_f32(qkv[k_base + pair]);
    float qr = dimension < half_dim ? q0 * c - q1 * s : q0 * c + q1 * s;
    float kr = dimension < half_dim ? k0 * c - k1 * s : k0 * c + k1 * s;
    uint output_index = (row * args.heads + head) * args.head_dim + dimension;
    query[output_index] = h3_f32_to_bf16(qr);
    key[output_index] = h3_f32_to_bf16(kr);
    value[output_index] = qkv[v_base + dimension];
}

/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 3):
 * bfloat I/O with hardware conversions; the row reduction and the
 * modulation math stay f32 (the accumulation genuinely must). */
kernel void h3_adaln_bf16(device const bfloat *input [[buffer(0)]],
                          device const bfloat *weight [[buffer(1)]],
                          device const bfloat *modulation [[buffer(2)]],
                          device const uint *row_map [[buffer(3)]],
                          device bfloat *output [[buffer(4)]],
                          constant adaln_args &args [[buffer(5)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint3 thread_position [[thread_position_in_threadgroup]],
                          uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const bfloat *x = input + row * args.width;
    float local_sum = 0.0f;
    for (uint k = tid; k < args.width; k += threads) {
        float value = float(x[k]);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    uint base = row_map[row] * args.slots * args.width;
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = float(x[column]) * inverse *
            float(weight[column]);
        float shift = float(
            modulation[base + args.shift_slot * args.width + column]);
        float scale = float(
            modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            bfloat(normalized * (1.0f + scale) + shift);
    }
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_adaln_bf16_emu(device const ushort *input [[buffer(0)]],
                          device const ushort *weight [[buffer(1)]],
                          device const ushort *modulation [[buffer(2)]],
                          device const uint *row_map [[buffer(3)]],
                          device ushort *output [[buffer(4)]],
                          constant adaln_args &args [[buffer(5)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint3 thread_position [[thread_position_in_threadgroup]],
                          uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const ushort *x = input + row * args.width;
    float local_sum = 0.0f;
    for (uint k = tid; k < args.width; k += threads) {
        float value = h3_bf16_to_f32(x[k]);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    uint base = row_map[row] * args.slots * args.width;
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = h3_bf16_to_f32(x[column]) * inverse *
            h3_bf16_to_f32(weight[column]);
        float shift = h3_bf16_to_f32(
            modulation[base + args.shift_slot * args.width + column]);
        float scale = h3_bf16_to_f32(
            modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            h3_f32_to_bf16(normalized * (1.0f + scale) + shift);
    }
}

/* Preserve the standalone AdaLN reduction tree while emitting only the one
 * F32 inverse RMS scalar needed by the fused final projection. */
/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 2):
 * bfloat input with hardware conversions; the output inverse RMS stays
 * f32 by contract (the fused final projection consumes it). */
kernel void h3_rms_inverse_bf16(
                          device const bfloat *input [[buffer(0)]],
                          device float *inverse [[buffer(1)]],
                          constant norm_args &args [[buffer(2)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint3 thread_position
                              [[thread_position_in_threadgroup]],
                          uint3 threadgroup_size
                              [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const bfloat *x = input + row * args.width;
    float local_sum = 0.0f;
    for (uint k = tid; k < args.width; k += threads) {
        float value = float(x[k]);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0)
        inverse[row] = rsqrt(reductions[0] / float(args.width) +
                             args.epsilon);
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_rms_inverse_bf16_emu(
                          device const ushort *input [[buffer(0)]],
                          device float *inverse [[buffer(1)]],
                          constant norm_args &args [[buffer(2)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint3 thread_position
                              [[thread_position_in_threadgroup]],
                          uint3 threadgroup_size
                              [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    device const ushort *x = input + row * args.width;
    float local_sum = 0.0f;
    for (uint k = tid; k < args.width; k += threads) {
        float value = h3_bf16_to_f32(x[k]);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0)
        inverse[row] = rsqrt(reductions[0] / float(args.width) +
                             args.epsilon);
}

struct h3_adaln_linear_args {
    uint rows;
    uint width;
    uint output_dim;
    uint slots;
    uint shift_slot;
    uint scale_slot;
    uint has_bias;
};

/* Apply final AdaLN while loading the existing 16x16 linear tiles. The
 * normalized value is rounded to BF16 before the dot product, retaining the
 * exact arithmetic boundary and accumulation order of AdaLN + linear. */
/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 3):
 * bfloat I/O with hardware conversions; the normalized value still
 * rounds to bfloat before the dot product — the same arithmetic
 * boundary, the same f32 accumulation order. */
kernel void h3_adaln_linear_bf16(
                          device const bfloat *input [[buffer(0)]],
                          device const float *inverse [[buffer(1)]],
                          device const bfloat *norm_weight [[buffer(2)]],
                          device const bfloat *modulation [[buffer(3)]],
                          device const uint *row_map [[buffer(4)]],
                          device const bfloat *weight [[buffer(5)]],
                          device const bfloat *bias [[buffer(6)]],
                          device bfloat *output [[buffer(7)]],
                          constant h3_adaln_linear_args &args [[buffer(8)]],
                          uint2 tid [[thread_position_in_threadgroup]],
                          uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup bfloat input_tile[16][16];
    threadgroup float weight_tile[16][16];
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    float sum = args.has_bias && column < args.output_dim ?
        float(bias[column]) : 0.0f;
    uint base = row < args.rows ?
        row_map[row] * args.slots * args.width : 0;
    uint tile_count = (args.width + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        bfloat normalized = 0;
        if (row < args.rows && input_k < args.width) {
            float value = float(input[row * args.width + input_k]);
            float shift = float(
                modulation[base + args.shift_slot * args.width + input_k]);
            float scale = float(
                modulation[base + args.scale_slot * args.width + input_k]);
            float normed = value * inverse[row] *
                float(norm_weight[input_k]);
            normalized = bfloat(normed * (1.0f + scale) + shift);
        }
        input_tile[tid.y][tid.x] = normalized;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.width ?
            float(weight[column * args.width + weight_k]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++)
            sum = fma(float(input_tile[tid.y][k]),
                      weight_tile[k][tid.x], sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim)
        output[row * args.output_dim + column] = bfloat(sum);
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_adaln_linear_bf16_emu(
                          device const ushort *input [[buffer(0)]],
                          device const float *inverse [[buffer(1)]],
                          device const ushort *norm_weight [[buffer(2)]],
                          device const ushort *modulation [[buffer(3)]],
                          device const uint *row_map [[buffer(4)]],
                          device const ushort *weight [[buffer(5)]],
                          device const ushort *bias [[buffer(6)]],
                          device ushort *output [[buffer(7)]],
                          constant h3_adaln_linear_args &args [[buffer(8)]],
                          uint2 tid [[thread_position_in_threadgroup]],
                          uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup ushort input_tile[16][16];
    threadgroup float weight_tile[16][16];
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    float sum = args.has_bias && column < args.output_dim ?
        h3_bf16_to_f32(bias[column]) : 0.0f;
    uint base = row < args.rows ?
        row_map[row] * args.slots * args.width : 0;
    uint tile_count = (args.width + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        ushort normalized = 0;
        if (row < args.rows && input_k < args.width) {
            float value = h3_bf16_to_f32(
                input[row * args.width + input_k]);
            float shift = h3_bf16_to_f32(
                modulation[base + args.shift_slot * args.width + input_k]);
            float scale = h3_bf16_to_f32(
                modulation[base + args.scale_slot * args.width + input_k]);
            float normed = value * inverse[row] *
                h3_bf16_to_f32(norm_weight[input_k]);
            normalized = h3_f32_to_bf16(normed * (1.0f + scale) + shift);
        }
        input_tile[tid.y][tid.x] = normalized;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.width ?
            h3_bf16_to_f32(weight[column * args.width + weight_k]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++)
            sum = fma(h3_bf16_to_f32(input_tile[tid.y][k]),
                      weight_tile[k][tid.x], sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim)
        output[row * args.output_dim + column] = h3_f32_to_bf16(sum);
}

/* Native bfloat twin — family 9+ (docs/bf16-native.md). */
kernel void h3_gate_bf16(device const bfloat *residual [[buffer(0)]],
                         device const bfloat *branch [[buffer(1)]],
                         device const bfloat *modulation [[buffer(2)]],
                         device const uint *row_map [[buffer(3)]],
                         device bfloat *output [[buffer(4)]],
                         constant gate_args &args [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint base = row_map[row] * args.slots * args.width;
    float gate = float(modulation[base + args.gate_slot * args.width + column]);
    uint index = row * args.width + column;
    float value = float(residual[index]) +
                  float(branch[index]) * gate;
    output[index] = bfloat(value);
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_gate_bf16_emu(device const ushort *residual [[buffer(0)]],
                             device const ushort *branch [[buffer(1)]],
                             device const ushort *modulation [[buffer(2)]],
                             device const uint *row_map [[buffer(3)]],
                             device ushort *output [[buffer(4)]],
                             constant gate_args &args [[buffer(5)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint base = row_map[row] * args.slots * args.width;
    float gate = h3_bf16_to_f32(modulation[base + args.gate_slot * args.width + column]);
    uint index = row * args.width + column;
    float value = h3_bf16_to_f32(residual[index]) +
                  h3_bf16_to_f32(branch[index]) * gate;
    output[index] = h3_f32_to_bf16(value);
}

struct h3_gate_adaln_args {
    uint rows;
    uint width;
    uint slots;
    uint gate_slot;
    uint shift_slot;
    uint scale_slot;
    float epsilon;
};

/* Preserve the gate's BF16 rounding boundary while retaining that rounded row
 * in threadgroup memory for the immediately following AdaLN. */
/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 3):
 * bfloat I/O with hardware conversions; the gated value still rounds
 * to bfloat before its RMS — the same arithmetic boundary. */
kernel void h3_gate_adaln_bf16(
                          device const bfloat *residual [[buffer(0)]],
                          device const bfloat *branch [[buffer(1)]],
                          device const bfloat *gate_modulation [[buffer(2)]],
                          device const uint *row_map [[buffer(3)]],
                          device const bfloat *weight [[buffer(4)]],
                          device const bfloat *norm_modulation [[buffer(5)]],
                          device bfloat *gated_residual [[buffer(6)]],
                          device bfloat *output [[buffer(7)]],
                          constant h3_gate_adaln_args &args [[buffer(8)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint3 thread_position
                              [[thread_position_in_threadgroup]],
                          uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    threadgroup bfloat gated_values[5376];
    uint base = row_map[row] * args.slots * args.width;
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        uint index = row * args.width + column;
        float gate = float(
            gate_modulation[base + args.gate_slot * args.width + column]);
        bfloat gated = bfloat(float(residual[index]) +
            float(branch[index]) * gate);
        gated_residual[index] = gated;
        gated_values[column] = gated;
        float value = float(gated);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = float(gated_values[column]) * inverse *
            float(weight[column]);
        float shift = float(
            norm_modulation[base + args.shift_slot * args.width + column]);
        float scale = float(
            norm_modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            bfloat(normalized * (1.0f + scale) + shift);
    }
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_gate_adaln_bf16_emu(
                         device const ushort *residual [[buffer(0)]],
                         device const ushort *branch [[buffer(1)]],
                         device const ushort *gate_modulation [[buffer(2)]],
                         device const uint *row_map [[buffer(3)]],
                         device const ushort *weight [[buffer(4)]],
                         device const ushort *norm_modulation [[buffer(5)]],
                         device ushort *gated_residual [[buffer(6)]],
                         device ushort *output [[buffer(7)]],
                         constant h3_gate_adaln_args &args [[buffer(8)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint3 thread_position
                             [[thread_position_in_threadgroup]],
                         uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    threadgroup ushort gated_values[5376];
    uint base = row_map[row] * args.slots * args.width;
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        uint index = row * args.width + column;
        float gate = h3_bf16_to_f32(
            gate_modulation[base + args.gate_slot * args.width + column]);
        ushort gated = h3_f32_to_bf16(
            h3_bf16_to_f32(residual[index]) +
            h3_bf16_to_f32(branch[index]) * gate);
        gated_residual[index] = gated;
        gated_values[column] = gated;
        float value = h3_bf16_to_f32(gated);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = h3_bf16_to_f32(gated_values[column]) * inverse *
            h3_bf16_to_f32(weight[column]);
        float shift = h3_bf16_to_f32(
            norm_modulation[base + args.shift_slot * args.width + column]);
        float scale = h3_bf16_to_f32(
            norm_modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            h3_f32_to_bf16(normalized * (1.0f + scale) + shift);
    }
}

/* Preserve the exact 256-way reduction tree, but perform its final five
 * stages with SIMD shuffles after the cross-SIMD stages have completed. */
/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 3):
 * bfloat I/O with hardware conversions; the gated value still rounds
 * to bfloat before its RMS — the same arithmetic boundary. The
 * shuffle-tree reduction stages are f32 and dtype-agnostic. */
kernel void h3_gate_adaln_exact_simd_bf16(
                          device const bfloat *residual [[buffer(0)]],
                          device const bfloat *branch [[buffer(1)]],
                          device const bfloat *gate_modulation [[buffer(2)]],
                          device const uint *row_map [[buffer(3)]],
                          device const bfloat *weight [[buffer(4)]],
                          device const bfloat *norm_modulation [[buffer(5)]],
                          device bfloat *gated_residual [[buffer(6)]],
                          device bfloat *output [[buffer(7)]],
                          constant h3_gate_adaln_args &args [[buffer(8)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint3 thread_position
                              [[thread_position_in_threadgroup]],
                          uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    threadgroup bfloat gated_values[5376];
    uint base = row_map[row] * args.slots * args.width;
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        uint index = row * args.width + column;
        float gate = float(
            gate_modulation[base + args.gate_slot * args.width + column]);
        bfloat gated = bfloat(float(residual[index]) +
            float(branch[index]) * gate);
        gated_residual[index] = gated;
        gated_values[column] = gated;
        float value = float(gated);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride >= 32; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32) {
        float sum = reductions[tid];
        for (uint stride = 16; stride; stride >>= 1) {
            float partner = simd_shuffle_down(sum, stride);
            if (tid < stride) sum += partner;
        }
        if (tid == 0)
            reductions[0] = rsqrt(sum / float(args.width) + args.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inverse = reductions[0];
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = float(gated_values[column]) * inverse *
            float(weight[column]);
        float shift = float(
            norm_modulation[base + args.shift_slot * args.width + column]);
        float scale = float(
            norm_modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            bfloat(normalized * (1.0f + scale) + shift);
    }
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_gate_adaln_exact_simd_bf16_emu(
                         device const ushort *residual [[buffer(0)]],
                         device const ushort *branch [[buffer(1)]],
                         device const ushort *gate_modulation [[buffer(2)]],
                         device const uint *row_map [[buffer(3)]],
                         device const ushort *weight [[buffer(4)]],
                         device const ushort *norm_modulation [[buffer(5)]],
                         device ushort *gated_residual [[buffer(6)]],
                         device ushort *output [[buffer(7)]],
                         constant h3_gate_adaln_args &args [[buffer(8)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint3 thread_position
                             [[thread_position_in_threadgroup]],
                         uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    threadgroup ushort gated_values[5376];
    uint base = row_map[row] * args.slots * args.width;
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        uint index = row * args.width + column;
        float gate = h3_bf16_to_f32(
            gate_modulation[base + args.gate_slot * args.width + column]);
        ushort gated = h3_f32_to_bf16(
            h3_bf16_to_f32(residual[index]) +
            h3_bf16_to_f32(branch[index]) * gate);
        gated_residual[index] = gated;
        gated_values[column] = gated;
        float value = h3_bf16_to_f32(gated);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride >= 32; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32) {
        float sum = reductions[tid];
        for (uint stride = 16; stride; stride >>= 1) {
            float partner = simd_shuffle_down(sum, stride);
            if (tid < stride) sum += partner;
        }
        if (tid == 0)
            reductions[0] = rsqrt(sum / float(args.width) + args.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inverse = reductions[0];
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = h3_bf16_to_f32(gated_values[column]) * inverse *
            h3_bf16_to_f32(weight[column]);
        float shift = h3_bf16_to_f32(
            norm_modulation[base + args.shift_slot * args.width + column]);
        float scale = h3_bf16_to_f32(
            norm_modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            h3_f32_to_bf16(normalized * (1.0f + scale) + shift);
    }
}

/* M5 int8 projections consume AdaLN through a dynamic per-row quantizer. Fold
 * that quantizer into the preceding gated-residual/AdaLN pass. The rounded
 * gated row is overwritten in-place by the rounded AdaLN row once its RMS is
 * known, so exact standalone-quantizer bytes need only one 10.5 KiB row in
 * threadgroup memory and never round-trip through device BF16 memory. */
kernel void h3_gate_adaln_quantize_scalar_int8(
                         device const ushort *residual [[buffer(0)]],
                         device const ushort *branch [[buffer(1)]],
                         device const ushort *gate_modulation [[buffer(2)]],
                         device const uint *row_map [[buffer(3)]],
                         device const ushort *weight [[buffer(4)]],
                         device const ushort *norm_modulation [[buffer(5)]],
                         device ushort *gated_residual [[buffer(6)]],
                         device int8_t *quantized [[buffer(7)]],
                         device float *quantized_scales [[buffer(8)]],
                         constant h3_gate_adaln_args &args [[buffer(9)]],
                         uint tid [[thread_index_in_threadgroup]],
                         ushort simdgroup [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]],
                         uint row [[threadgroup_position_in_grid]]) {
    if (row >= args.rows) {
        uint quantized_base = row * args.width;
        for (uint column = tid; column < args.width; column += 256)
            quantized[quantized_base + column] = 0;
        if (tid == 0) quantized_scales[row] = 1.0f;
        return;
    }
    threadgroup float reductions[256];
    threadgroup ushort gated_values[5376];
    threadgroup float max_scratch[8];
    uint base = row_map[row] * args.slots * args.width;
    uint row_base = row * args.width;
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += 256) {
        uint index = row_base + column;
        float gate = h3_bf16_to_f32(
            gate_modulation[base + args.gate_slot * args.width + column]);
        ushort gated = h3_f32_to_bf16(
            h3_bf16_to_f32(residual[index]) +
            h3_bf16_to_f32(branch[index]) * gate);
        gated_residual[index] = gated;
        gated_values[column] = gated;
        float value = h3_bf16_to_f32(gated);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride >= 32; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32) {
        float sum = reductions[tid];
        for (uint stride = 16; stride; stride >>= 1) {
            float partner = simd_shuffle_down(sum, stride);
            if (tid < stride) sum += partner;
        }
        if (tid == 0)
            reductions[0] = rsqrt(sum / float(args.width) + args.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inverse = reductions[0];
    float local_max = 0.0f;
    for (uint column = tid; column < args.width; column += 256) {
        float normalized = h3_bf16_to_f32(gated_values[column]) * inverse *
            h3_bf16_to_f32(weight[column]);
        float shift = h3_bf16_to_f32(
            norm_modulation[base + args.shift_slot * args.width + column]);
        float scale = h3_bf16_to_f32(
            norm_modulation[base + args.scale_slot * args.width + column]);
        ushort value = h3_f32_to_bf16(
            normalized * (1.0f + scale) + shift);
        gated_values[column] = value;
        local_max = max(local_max, fabs(h3_bf16_to_f32(value)));
    }
    float max_abs = h3_reduce_max_f32(
        local_max, max_scratch, simdgroup, lane);
    float output_scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
    float quantize_scale = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
    if (tid == 0) quantized_scales[row] = output_scale;
    for (uint column = tid; column < args.width; column += 256) {
        int value = (int)rint(
            h3_bf16_to_f32(gated_values[column]) * quantize_scale);
        quantized[row_base + column] = (int8_t)clamp(value, -127, 127);
    }
}

/* The full H3 width is a multiple of four. Load every row stream as four
 * adjacent BF16 values so each pass issues a quarter as many memory
 * instructions while retaining the same BF16 rounding boundaries. */
kernel void h3_gate_adaln_quantize_int8(
                         device const ushort *residual [[buffer(0)]],
                         device const ushort *branch [[buffer(1)]],
                         device const ushort *gate_modulation [[buffer(2)]],
                         device const uint *row_map [[buffer(3)]],
                         device const ushort *weight [[buffer(4)]],
                         device const ushort *norm_modulation [[buffer(5)]],
                         device ushort *gated_residual [[buffer(6)]],
                         device int8_t *quantized [[buffer(7)]],
                         device float *quantized_scales [[buffer(8)]],
                         constant h3_gate_adaln_args &args [[buffer(9)]],
                         uint tid [[thread_index_in_threadgroup]],
                         ushort simdgroup [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]],
                         uint row [[threadgroup_position_in_grid]]) {
    constexpr uint VECTOR_WIDTH = 5376 / 4;
    if (row >= args.rows) {
        device char4 *quantized4 =
            reinterpret_cast<device char4 *>(quantized);
        uint quantized_base = row * VECTOR_WIDTH;
        for (uint vector = tid; vector < VECTOR_WIDTH; vector += 256)
            quantized4[quantized_base + vector] = char4(0);
        if (tid == 0) quantized_scales[row] = 1.0f;
        return;
    }
    threadgroup float reductions[256];
    threadgroup ushort4 gated_values[VECTOR_WIDTH];
    threadgroup float max_scratch[8];
    uint base = row_map[row] * args.slots * args.width;
    uint vector_base = row * VECTOR_WIDTH;
    uint modulation_base = base / 4;
    device const ushort4 *residual4 =
        reinterpret_cast<device const ushort4 *>(residual);
    device const ushort4 *branch4 =
        reinterpret_cast<device const ushort4 *>(branch);
    device const ushort4 *gate4 =
        reinterpret_cast<device const ushort4 *>(gate_modulation);
    device ushort4 *gated_residual4 =
        reinterpret_cast<device ushort4 *>(gated_residual);
    for (uint vector = tid; vector < VECTOR_WIDTH; vector += 256) {
        ushort4 residual_bits = residual4[vector_base + vector];
        ushort4 branch_bits = branch4[vector_base + vector];
        ushort4 gate_bits = gate4[modulation_base +
            args.gate_slot * VECTOR_WIDTH + vector];
        float4 gated_float = h3_bf16x4_to_f32(residual_bits) +
            h3_bf16x4_to_f32(branch_bits) * h3_bf16x4_to_f32(gate_bits);
        ushort4 gated = h3_f32x4_to_bf16(gated_float);
        gated_residual4[vector_base + vector] = gated;
        gated_values[vector] = gated;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup ushort *gated_scalars =
        reinterpret_cast<threadgroup ushort *>(gated_values);
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += 256) {
        float value = h3_bf16_to_f32(gated_scalars[column]);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride >= 32; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32) {
        float sum = reductions[tid];
        for (uint stride = 16; stride; stride >>= 1) {
            float partner = simd_shuffle_down(sum, stride);
            if (tid < stride) sum += partner;
        }
        if (tid == 0)
            reductions[0] = rsqrt(sum / float(args.width) + args.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const ushort4 *weight4 =
        reinterpret_cast<device const ushort4 *>(weight);
    device const ushort4 *norm_modulation4 =
        reinterpret_cast<device const ushort4 *>(norm_modulation);
    float inverse = reductions[0];
    float local_max = 0.0f;
    for (uint vector = tid; vector < VECTOR_WIDTH; vector += 256) {
        ushort4 gated = gated_values[vector];
        ushort4 norm_bits = weight4[vector];
        ushort4 shift_bits = norm_modulation4[modulation_base +
            args.shift_slot * VECTOR_WIDTH + vector];
        ushort4 scale_bits = norm_modulation4[modulation_base +
            args.scale_slot * VECTOR_WIDTH + vector];
        float4 normalized = h3_bf16x4_to_f32(gated) * inverse *
            h3_bf16x4_to_f32(norm_bits);
        float4 value_float = normalized *
            (float4(1.0f) + h3_bf16x4_to_f32(scale_bits)) +
            h3_bf16x4_to_f32(shift_bits);
        ushort4 value = h3_f32x4_to_bf16(value_float);
        gated_values[vector] = value;
        float4 rounded = h3_bf16x4_to_f32(value);
        local_max = max(local_max,
            max(max(fabs(rounded.x), fabs(rounded.y)),
                max(fabs(rounded.z), fabs(rounded.w))));
    }
    float max_abs = h3_reduce_max_f32(
        local_max, max_scratch, simdgroup, lane);
    float output_scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f / 127.0f;
    float quantize_scale = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
    if (tid == 0) quantized_scales[row] = output_scale;
    device char4 *quantized4 = reinterpret_cast<device char4 *>(quantized);
    for (uint vector = tid; vector < VECTOR_WIDTH; vector += 256) {
        ushort4 bits = gated_values[vector];
        int4 value = int4(rint(
            h3_bf16x4_to_f32(bits) * quantize_scale));
        quantized4[vector_base + vector] =
            char4(clamp(value, int4(-127), int4(127)));
    }
}

/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 4):
 * bfloat I/O with hardware conversions; the per-head norm and the
 * RoPE math stay f32 in the same order, the value copy is
 * word-identical. */
kernel void h3_qkv_rope_bf16(device const bfloat *qkv [[buffer(0)]],
                             device const bfloat *q_weight [[buffer(1)]],
                             device const bfloat *k_weight [[buffer(2)]],
                             device const bfloat *rope_cos [[buffer(3)]],
                             device const bfloat *rope_sin [[buffer(4)]],
                             device bfloat *query [[buffer(5)]],
                             device bfloat *key [[buffer(6)]],
                             device bfloat *value [[buffer(7)]],
                             constant qkv_args &args [[buffer(8)]],
                             uint3 gid [[thread_position_in_grid]]) {
    uint dimension = gid.x;
    uint head = gid.y;
    uint row = gid.z;
    if (dimension >= args.head_dim || head >= args.heads || row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = q_base + inner;
    uint v_base = q_base + inner * 2;
    if (args.grouped) {
        q_base = row_base + head * args.head_dim * 3;
        k_base = q_base + args.head_dim;
        v_base = k_base + args.head_dim;
    }
    float q_sum = 0.0f;
    float k_sum = 0.0f;
    for (uint d = 0; d < args.head_dim; d++) {
        float q = float(qkv[q_base + d]);
        float k = float(qkv[k_base + d]);
        q_sum = fma(q, q, q_sum);
        k_sum = fma(k, k, k_sum);
    }
    float q_inverse = rsqrt(q_sum / float(args.head_dim) + args.epsilon);
    float k_inverse = rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    float q0 = float(qkv[q_base + dimension]) * q_inverse *
               float(q_weight[dimension]);
    float k0 = float(qkv[k_base + dimension]) * k_inverse *
               float(k_weight[dimension]);
    if (dimension < args.rope_half) {
        uint pair = dimension + args.rope_half;
        float q1 = float(qkv[q_base + pair]) * q_inverse *
                   float(q_weight[pair]);
        float k1 = float(qkv[k_base + pair]) * k_inverse *
                   float(k_weight[pair]);
        float c = float(rope_cos[row * args.rope_half + dimension]);
        float s = float(rope_sin[row * args.rope_half + dimension]);
        q0 = q0 * c - q1 * s;
        k0 = k0 * c - k1 * s;
    } else if (dimension < args.rope_half * 2) {
        uint pair = dimension - args.rope_half;
        float q1 = float(qkv[q_base + pair]) * q_inverse *
                   float(q_weight[pair]);
        float k1 = float(qkv[k_base + pair]) * k_inverse *
                   float(k_weight[pair]);
        float c = float(rope_cos[row * args.rope_half + pair]);
        float s = float(rope_sin[row * args.rope_half + pair]);
        q0 = q0 * c + q1 * s;
        k0 = k0 * c + k1 * s;
    }
    uint output_index = (row * args.heads + head) * args.head_dim + dimension;
    query[output_index] = bfloat(q0);
    key[output_index] = bfloat(k0);
    value[output_index] = qkv[v_base + dimension];
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_qkv_rope_bf16_emu(device const ushort *qkv [[buffer(0)]],
                             device const ushort *q_weight [[buffer(1)]],
                             device const ushort *k_weight [[buffer(2)]],
                             device const ushort *rope_cos [[buffer(3)]],
                             device const ushort *rope_sin [[buffer(4)]],
                             device ushort *query [[buffer(5)]],
                             device ushort *key [[buffer(6)]],
                             device ushort *value [[buffer(7)]],
                             constant qkv_args &args [[buffer(8)]],
                             uint3 gid [[thread_position_in_grid]]) {
    uint dimension = gid.x;
    uint head = gid.y;
    uint row = gid.z;
    if (dimension >= args.head_dim || head >= args.heads || row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = q_base + inner;
    uint v_base = q_base + inner * 2;
    if (args.grouped) {
        q_base = row_base + head * args.head_dim * 3;
        k_base = q_base + args.head_dim;
        v_base = k_base + args.head_dim;
    }
    float q_sum = 0.0f;
    float k_sum = 0.0f;
    for (uint d = 0; d < args.head_dim; d++) {
        float q = h3_bf16_to_f32(qkv[q_base + d]);
        float k = h3_bf16_to_f32(qkv[k_base + d]);
        q_sum = fma(q, q, q_sum);
        k_sum = fma(k, k, k_sum);
    }
    float q_inverse = rsqrt(q_sum / float(args.head_dim) + args.epsilon);
    float k_inverse = rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    float q0 = h3_bf16_to_f32(qkv[q_base + dimension]) * q_inverse *
               h3_bf16_to_f32(q_weight[dimension]);
    float k0 = h3_bf16_to_f32(qkv[k_base + dimension]) * k_inverse *
               h3_bf16_to_f32(k_weight[dimension]);
    if (dimension < args.rope_half) {
        uint pair = dimension + args.rope_half;
        float q1 = h3_bf16_to_f32(qkv[q_base + pair]) * q_inverse *
                   h3_bf16_to_f32(q_weight[pair]);
        float k1 = h3_bf16_to_f32(qkv[k_base + pair]) * k_inverse *
                   h3_bf16_to_f32(k_weight[pair]);
        float c = h3_bf16_to_f32(rope_cos[row * args.rope_half + dimension]);
        float s = h3_bf16_to_f32(rope_sin[row * args.rope_half + dimension]);
        q0 = q0 * c - q1 * s;
        k0 = k0 * c - k1 * s;
    } else if (dimension < args.rope_half * 2) {
        uint pair = dimension - args.rope_half;
        float q1 = h3_bf16_to_f32(qkv[q_base + pair]) * q_inverse *
                   h3_bf16_to_f32(q_weight[pair]);
        float k1 = h3_bf16_to_f32(qkv[k_base + pair]) * k_inverse *
                   h3_bf16_to_f32(k_weight[pair]);
        float c = h3_bf16_to_f32(rope_cos[row * args.rope_half + pair]);
        float s = h3_bf16_to_f32(rope_sin[row * args.rope_half + pair]);
        q0 = q0 * c + q1 * s;
        k0 = k0 * c + k1 * s;
    }
    uint output_index = (row * args.heads + head) * args.head_dim + dimension;
    query[output_index] = h3_f32_to_bf16(q0);
    key[output_index] = h3_f32_to_bf16(k0);
    value[output_index] = qkv[v_base + dimension];
}

/* One SIMD group owns one (row, head), so a 128-thread threadgroup processes
 * four heads.  Lane zero forms its head's norm once in the oracle's original
 * scalar order.  Each lane then owns four dimensions; the +/-64 RoPE partner
 * stays in that same lane.  This removes duplicate reductions while keeping
 * every floating-point expression and rounding boundary unchanged. */
/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 4):
 * bfloat I/O with hardware conversions; the lane-zero norm and the
 * RoPE math stay f32 in the oracle's scalar order, the value copy is
 * word-identical. */
kernel void h3_qkv_rope_coop_uncached_bf16(
                             device const bfloat *qkv [[buffer(0)]],
                             device const bfloat *q_weight [[buffer(1)]],
                             device const bfloat *k_weight [[buffer(2)]],
                             device const bfloat *rope_cos [[buffer(3)]],
                             device const bfloat *rope_sin [[buffer(4)]],
                             device bfloat *query [[buffer(5)]],
                             device bfloat *key [[buffer(6)]],
                             device bfloat *value [[buffer(7)]],
                             constant qkv_args &args [[buffer(8)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr uint WIDTH = 128;
    constexpr uint HEADS_PER_GROUP = 4;
    uint head = group.x * HEADS_PER_GROUP + simdgroup;
    uint row = group.y;
    if (head >= args.heads || row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = q_base + inner;
    uint v_base = q_base + inner * 2;
    if (args.grouped) {
        q_base = row_base + head * args.head_dim * 3;
        k_base = q_base + args.head_dim;
        v_base = k_base + args.head_dim;
    }

    threadgroup float q_inverse[HEADS_PER_GROUP];
    threadgroup float k_inverse[HEADS_PER_GROUP];
    if (lane == 0) {
        float q_sum = 0.0f;
        float k_sum = 0.0f;
        for (uint d = 0; d < WIDTH; d++) {
            float q_element = float(qkv[q_base + d]);
            float k_element = float(qkv[k_base + d]);
            q_sum = fma(q_element, q_element, q_sum);
            k_sum = fma(k_element, k_element, k_sum);
        }
        q_inverse[simdgroup] =
            rsqrt(q_sum / float(args.head_dim) + args.epsilon);
        k_inverse[simdgroup] =
            rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dimension = lane; dimension < WIDTH; dimension += 32) {
        float q0 = float(qkv[q_base + dimension]) *
                   q_inverse[simdgroup] *
                   float(q_weight[dimension]);
        float k0 = float(qkv[k_base + dimension]) *
                   k_inverse[simdgroup] *
                   float(k_weight[dimension]);
        if (dimension < args.rope_half) {
            uint pair = dimension + args.rope_half;
            float q1 = float(qkv[q_base + pair]) *
                       q_inverse[simdgroup] *
                       float(q_weight[pair]);
            float k1 = float(qkv[k_base + pair]) *
                       k_inverse[simdgroup] *
                       float(k_weight[pair]);
            float c = float(
                rope_cos[row * args.rope_half + dimension]);
            float s = float(
                rope_sin[row * args.rope_half + dimension]);
            q0 = q0 * c - q1 * s;
            k0 = k0 * c - k1 * s;
        } else if (dimension < args.rope_half * 2) {
            uint pair = dimension - args.rope_half;
            float q1 = float(qkv[q_base + pair]) *
                       q_inverse[simdgroup] *
                       float(q_weight[pair]);
            float k1 = float(qkv[k_base + pair]) *
                       k_inverse[simdgroup] *
                       float(k_weight[pair]);
            float c = float(
                rope_cos[row * args.rope_half + pair]);
            float s = float(
                rope_sin[row * args.rope_half + pair]);
            q0 = q0 * c + q1 * s;
            k0 = k0 * c + k1 * s;
        }
        uint output_index =
            (row * args.heads + head) * args.head_dim + dimension;
        query[output_index] = bfloat(q0);
        key[output_index] = bfloat(k0);
        value[output_index] = qkv[v_base + dimension];
    }
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_qkv_rope_coop_uncached_bf16_emu(
                             device const ushort *qkv [[buffer(0)]],
                             device const ushort *q_weight [[buffer(1)]],
                             device const ushort *k_weight [[buffer(2)]],
                             device const ushort *rope_cos [[buffer(3)]],
                             device const ushort *rope_sin [[buffer(4)]],
                             device ushort *query [[buffer(5)]],
                             device ushort *key [[buffer(6)]],
                             device ushort *value [[buffer(7)]],
                             constant qkv_args &args [[buffer(8)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr uint WIDTH = 128;
    constexpr uint HEADS_PER_GROUP = 4;
    uint head = group.x * HEADS_PER_GROUP + simdgroup;
    uint row = group.y;
    if (head >= args.heads || row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = q_base + inner;
    uint v_base = q_base + inner * 2;
    if (args.grouped) {
        q_base = row_base + head * args.head_dim * 3;
        k_base = q_base + args.head_dim;
        v_base = k_base + args.head_dim;
    }

    threadgroup float q_inverse[HEADS_PER_GROUP];
    threadgroup float k_inverse[HEADS_PER_GROUP];
    if (lane == 0) {
        float q_sum = 0.0f;
        float k_sum = 0.0f;
        for (uint d = 0; d < WIDTH; d++) {
            float q_element = h3_bf16_to_f32(qkv[q_base + d]);
            float k_element = h3_bf16_to_f32(qkv[k_base + d]);
            q_sum = fma(q_element, q_element, q_sum);
            k_sum = fma(k_element, k_element, k_sum);
        }
        q_inverse[simdgroup] =
            rsqrt(q_sum / float(args.head_dim) + args.epsilon);
        k_inverse[simdgroup] =
            rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dimension = lane; dimension < WIDTH; dimension += 32) {
        float q0 = h3_bf16_to_f32(qkv[q_base + dimension]) *
                   q_inverse[simdgroup] *
                   h3_bf16_to_f32(q_weight[dimension]);
        float k0 = h3_bf16_to_f32(qkv[k_base + dimension]) *
                   k_inverse[simdgroup] *
                   h3_bf16_to_f32(k_weight[dimension]);
        if (dimension < args.rope_half) {
            uint pair = dimension + args.rope_half;
            float q1 = h3_bf16_to_f32(qkv[q_base + pair]) *
                       q_inverse[simdgroup] *
                       h3_bf16_to_f32(q_weight[pair]);
            float k1 = h3_bf16_to_f32(qkv[k_base + pair]) *
                       k_inverse[simdgroup] *
                       h3_bf16_to_f32(k_weight[pair]);
            float c = h3_bf16_to_f32(
                rope_cos[row * args.rope_half + dimension]);
            float s = h3_bf16_to_f32(
                rope_sin[row * args.rope_half + dimension]);
            q0 = q0 * c - q1 * s;
            k0 = k0 * c - k1 * s;
        } else if (dimension < args.rope_half * 2) {
            uint pair = dimension - args.rope_half;
            float q1 = h3_bf16_to_f32(qkv[q_base + pair]) *
                       q_inverse[simdgroup] *
                       h3_bf16_to_f32(q_weight[pair]);
            float k1 = h3_bf16_to_f32(qkv[k_base + pair]) *
                       k_inverse[simdgroup] *
                       h3_bf16_to_f32(k_weight[pair]);
            float c = h3_bf16_to_f32(
                rope_cos[row * args.rope_half + pair]);
            float s = h3_bf16_to_f32(
                rope_sin[row * args.rope_half + pair]);
            q0 = q0 * c + q1 * s;
            k0 = k0 * c + k1 * s;
        }
        uint output_index =
            (row * args.heads + head) * args.head_dim + dimension;
        query[output_index] = h3_f32_to_bf16(q0);
        key[output_index] = h3_f32_to_bf16(k0);
        value[output_index] = qkv[v_base + dimension];
    }
}

/* Exact cooperative kernel with a per-threadgroup Q/K cache. Coalesced lanes
 * load every projected value once; lane zero retains the oracle's scalar RMS
 * order, and the RoPE epilogue reuses the cached values. Each SIMD group owns
 * disjoint storage, so only SIMD-local barriers are required. */
/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 4):
 * bfloat I/O with hardware conversions; the threadgroup cache becomes
 * bfloat storage (the fill is a word copy — bit-identical), the
 * lane-zero norm and the RoPE math stay f32, the value copy is
 * word-identical. */
kernel void h3_qkv_rope_coop_bf16(
                             device const bfloat *qkv [[buffer(0)]],
                             device const bfloat *q_weight [[buffer(1)]],
                             device const bfloat *k_weight [[buffer(2)]],
                             device const bfloat *rope_cos [[buffer(3)]],
                             device const bfloat *rope_sin [[buffer(4)]],
                             device bfloat *query [[buffer(5)]],
                             device bfloat *key [[buffer(6)]],
                             device bfloat *value [[buffer(7)]],
                             constant qkv_args &args [[buffer(8)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr uint WIDTH = 128;
    constexpr uint HEADS_PER_GROUP = 4;
    uint head = group.x * HEADS_PER_GROUP + simdgroup;
    uint row = group.y;
    if (head >= args.heads || row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = q_base + inner;
    uint v_base = q_base + inner * 2;
    if (args.grouped) {
        q_base = row_base + head * args.head_dim * 3;
        k_base = q_base + args.head_dim;
        v_base = k_base + args.head_dim;
    }

    threadgroup bfloat q_values[HEADS_PER_GROUP * WIDTH];
    threadgroup bfloat k_values[HEADS_PER_GROUP * WIDTH];
    uint cache_base = simdgroup * WIDTH;
    for (uint dimension = lane; dimension < WIDTH; dimension += 32) {
        q_values[cache_base + dimension] = qkv[q_base + dimension];
        k_values[cache_base + dimension] = qkv[k_base + dimension];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float q_inverse[HEADS_PER_GROUP];
    threadgroup float k_inverse[HEADS_PER_GROUP];
    if (lane == 0) {
        float q_sum = 0.0f;
        float k_sum = 0.0f;
        for (uint dimension = 0; dimension < WIDTH; dimension++) {
            float q_element =
                float(q_values[cache_base + dimension]);
            float k_element =
                float(k_values[cache_base + dimension]);
            q_sum = fma(q_element, q_element, q_sum);
            k_sum = fma(k_element, k_element, k_sum);
        }
        q_inverse[simdgroup] =
            rsqrt(q_sum / float(args.head_dim) + args.epsilon);
        k_inverse[simdgroup] =
            rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dimension = lane; dimension < WIDTH; dimension += 32) {
        float q0 = float(q_values[cache_base + dimension]) *
                   q_inverse[simdgroup] *
                   float(q_weight[dimension]);
        float k0 = float(k_values[cache_base + dimension]) *
                   k_inverse[simdgroup] *
                   float(k_weight[dimension]);
        if (dimension < args.rope_half) {
            uint pair = dimension + args.rope_half;
            float q1 = float(q_values[cache_base + pair]) *
                       q_inverse[simdgroup] *
                       float(q_weight[pair]);
            float k1 = float(k_values[cache_base + pair]) *
                       k_inverse[simdgroup] *
                       float(k_weight[pair]);
            float c = float(
                rope_cos[row * args.rope_half + dimension]);
            float s = float(
                rope_sin[row * args.rope_half + dimension]);
            q0 = q0 * c - q1 * s;
            k0 = k0 * c - k1 * s;
        } else if (dimension < args.rope_half * 2) {
            uint pair = dimension - args.rope_half;
            float q1 = float(q_values[cache_base + pair]) *
                       q_inverse[simdgroup] *
                       float(q_weight[pair]);
            float k1 = float(k_values[cache_base + pair]) *
                       k_inverse[simdgroup] *
                       float(k_weight[pair]);
            float c = float(
                rope_cos[row * args.rope_half + pair]);
            float s = float(
                rope_sin[row * args.rope_half + pair]);
            q0 = q0 * c + q1 * s;
            k0 = k0 * c + k1 * s;
        }
        uint output_index =
            (row * args.heads + head) * args.head_dim + dimension;
        query[output_index] = bfloat(q0);
        key[output_index] = bfloat(k0);
        value[output_index] = qkv[v_base + dimension];
    }
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_qkv_rope_coop_bf16_emu(
                             device const ushort *qkv [[buffer(0)]],
                             device const ushort *q_weight [[buffer(1)]],
                             device const ushort *k_weight [[buffer(2)]],
                             device const ushort *rope_cos [[buffer(3)]],
                             device const ushort *rope_sin [[buffer(4)]],
                             device ushort *query [[buffer(5)]],
                             device ushort *key [[buffer(6)]],
                             device ushort *value [[buffer(7)]],
                             constant qkv_args &args [[buffer(8)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr uint WIDTH = 128;
    constexpr uint HEADS_PER_GROUP = 4;
    uint head = group.x * HEADS_PER_GROUP + simdgroup;
    uint row = group.y;
    if (head >= args.heads || row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = q_base + inner;
    uint v_base = q_base + inner * 2;
    if (args.grouped) {
        q_base = row_base + head * args.head_dim * 3;
        k_base = q_base + args.head_dim;
        v_base = k_base + args.head_dim;
    }

    threadgroup ushort q_values[HEADS_PER_GROUP * WIDTH];
    threadgroup ushort k_values[HEADS_PER_GROUP * WIDTH];
    uint cache_base = simdgroup * WIDTH;
    for (uint dimension = lane; dimension < WIDTH; dimension += 32) {
        q_values[cache_base + dimension] = qkv[q_base + dimension];
        k_values[cache_base + dimension] = qkv[k_base + dimension];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float q_inverse[HEADS_PER_GROUP];
    threadgroup float k_inverse[HEADS_PER_GROUP];
    if (lane == 0) {
        float q_sum = 0.0f;
        float k_sum = 0.0f;
        for (uint dimension = 0; dimension < WIDTH; dimension++) {
            float q_element =
                h3_bf16_to_f32(q_values[cache_base + dimension]);
            float k_element =
                h3_bf16_to_f32(k_values[cache_base + dimension]);
            q_sum = fma(q_element, q_element, q_sum);
            k_sum = fma(k_element, k_element, k_sum);
        }
        q_inverse[simdgroup] =
            rsqrt(q_sum / float(args.head_dim) + args.epsilon);
        k_inverse[simdgroup] =
            rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dimension = lane; dimension < WIDTH; dimension += 32) {
        float q0 = h3_bf16_to_f32(q_values[cache_base + dimension]) *
                   q_inverse[simdgroup] *
                   h3_bf16_to_f32(q_weight[dimension]);
        float k0 = h3_bf16_to_f32(k_values[cache_base + dimension]) *
                   k_inverse[simdgroup] *
                   h3_bf16_to_f32(k_weight[dimension]);
        if (dimension < args.rope_half) {
            uint pair = dimension + args.rope_half;
            float q1 = h3_bf16_to_f32(q_values[cache_base + pair]) *
                       q_inverse[simdgroup] *
                       h3_bf16_to_f32(q_weight[pair]);
            float k1 = h3_bf16_to_f32(k_values[cache_base + pair]) *
                       k_inverse[simdgroup] *
                       h3_bf16_to_f32(k_weight[pair]);
            float c = h3_bf16_to_f32(
                rope_cos[row * args.rope_half + dimension]);
            float s = h3_bf16_to_f32(
                rope_sin[row * args.rope_half + dimension]);
            q0 = q0 * c - q1 * s;
            k0 = k0 * c - k1 * s;
        } else if (dimension < args.rope_half * 2) {
            uint pair = dimension - args.rope_half;
            float q1 = h3_bf16_to_f32(q_values[cache_base + pair]) *
                       q_inverse[simdgroup] *
                       h3_bf16_to_f32(q_weight[pair]);
            float k1 = h3_bf16_to_f32(k_values[cache_base + pair]) *
                       k_inverse[simdgroup] *
                       h3_bf16_to_f32(k_weight[pair]);
            float c = h3_bf16_to_f32(
                rope_cos[row * args.rope_half + pair]);
            float s = h3_bf16_to_f32(
                rope_sin[row * args.rope_half + pair]);
            q0 = q0 * c + q1 * s;
            k0 = k0 * c + k1 * s;
        }
        uint output_index =
            (row * args.heads + head) * args.head_dim + dimension;
        query[output_index] = h3_f32_to_bf16(q0);
        key[output_index] = h3_f32_to_bf16(k0);
        value[output_index] = qkv[v_base + dimension];
    }
}

/* Native bfloat twin — family 9+ (docs/bf16-native.md). */
kernel void h3_swiglu_bf16(device const bfloat *fused [[buffer(0)]],
                           device bfloat *output [[buffer(1)]],
                           constant swiglu_args &args [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint base = row * args.width * 2;
    float gate = float(fused[base + column]);
    float up = float(fused[base + args.width + column]);
    output[row * args.width + column] =
        bfloat(gate / (1.0f + exp(-gate)) * up);
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_swiglu_bf16_emu(device const ushort *fused [[buffer(0)]],
                               device ushort *output [[buffer(1)]],
                               constant swiglu_args &args [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint base = row * args.width * 2;
    float gate = h3_bf16_to_f32(fused[base + column]);
    float up = h3_bf16_to_f32(fused[base + args.width + column]);
    output[row * args.width + column] =
        h3_f32_to_bf16(gate / (1.0f + exp(-gate)) * up);
}

struct swiglu_scale_args {
    uint rows;
    uint width;
    float scale;
};

// SwiGLU for the un-fused f16 MLP: silu(gate) * up * scale, computed in
// fp32 and stored f16. The production f16 graph divides the activation
// by 256 before FC2 as an f16 range guard; scale carries that divisor
// (1/256) so the split path rounds at the same boundaries as the graph.
kernel void h3_swiglu_scaled_f16(device const half *fused [[buffer(0)]],
                                 device half *output [[buffer(1)]],
                                 constant swiglu_scale_args &args [[buffer(2)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint base = row * args.width * 2;
    float gate = float(fused[base + column]);
    float up = float(fused[base + args.width + column]);
    output[row * args.width + column] =
        half(gate / (1.0f + exp(-gate)) * up * args.scale);
}

struct scale_args {
    uint count;
    float scale;
};

// Plain f16 scale for the un-fused scale-64 linear input: the graph
// divides the input by 64 as an f16 range guard. Division by a power of
// two is exact in f16, so the f32-compute-then-round result matches the
// graph's f16 division.
kernel void h3_scale_f16(device const half *input [[buffer(0)]],
                         device half *output [[buffer(1)]],
                         constant scale_args &args [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < args.count) output[gid] = half(float(input[gid]) * args.scale);
}

// Scaled cast f16 -> bf16 for the un-fused f16 MLP output: the graph
// multiplies the FC2 result by 256 in fp32 before the bf16 cast.
kernel void h3_scale_cast_f16_to_bf16(device const half *input [[buffer(0)]],
                                   device ushort *output [[buffer(1)]],
                                   constant scale_args &args [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid < args.count)
        output[gid] = h3_f32_to_bf16(float(input[gid]) * args.scale);
}

struct scale_bias_cast_args {
    uint rows;
    uint width;
    float scale;
    uint has_bias;
};

// Epilogue for the un-fused scale-64 linear: out = bf16(in * scale +
// bias). The graph multiplies the f16 matmul result by 64 in fp32, adds
// the f16 bias widened to fp32, then casts to bf16; this mirrors that
// order exactly. Bias stays out of the matmul itself for the same
// reason.
kernel void h3_scale_bias_cast_f16_to_bf16(device const half *input [[buffer(0)]],
                                        device const half *bias [[buffer(1)]],
                                        device ushort *output [[buffer(2)]],
                                        constant scale_bias_cast_args &args [[buffer(3)]],
                                        uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    float value = float(input[row * args.width + column]) * args.scale;
    if (args.has_bias) value += float(bias[column]);
    output[row * args.width + column] = h3_f32_to_bf16(value);
}

struct embedding_args {
    uint tokens;
    uint vocab_size;
    uint width;
};

/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 3):
 * pure gather — the copy paths are word-identical; only the buffer
 * types change (bfloat storage, no conversion). */
kernel void h3_embedding_bf16(device const bfloat *weight [[buffer(0)]],
                              device const uint *token_ids [[buffer(1)]],
                              device bfloat *output [[buffer(2)]],
                              constant embedding_args &args [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint token = gid.y;
    if (token >= args.tokens || column >= args.width) return;
    uint identifier = token_ids[token];
    output[token * args.width + column] = identifier < args.vocab_size ?
        weight[identifier * args.width + column] : bfloat(0);
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_embedding_bf16_emu(device const ushort *weight [[buffer(0)]],
                              device const uint *token_ids [[buffer(1)]],
                              device ushort *output [[buffer(2)]],
                              constant embedding_args &args [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint token = gid.y;
    if (token >= args.tokens || column >= args.width) return;
    uint identifier = token_ids[token];
    output[token * args.width + column] = identifier < args.vocab_size ?
        weight[identifier * args.width + column] : ushort(0);
}

struct gqa_args {
    uint sequence;
    uint query_heads;
    uint kv_heads;
    uint head_dim;
    float scale;
};

struct head_norm_args {
    uint sequence;
    uint heads;
    uint head_dim;
    float epsilon;
};

/* Adapted from Iris's Qwen3 BF16 per-head norm: a single thread owns a
 * complete head, making in-place normalization race-free. */
/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 2):
 * in-place bfloat normalization with hardware conversions; the
 * per-head reduction stays f32. Same single-thread-per-head structure
 * (race-free in-place by construction). */
kernel void h3_head_rms_norm_bf16(
        device bfloat *tensor [[buffer(0)]],
        device const bfloat *weight [[buffer(1)]],
        constant head_norm_args &args [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.x;
    uint head = gid.y;
    if (row >= args.sequence || head >= args.heads) return;
    uint base = (row * args.heads + head) * args.head_dim;
    float sum = 0.0f;
    for (uint d = 0; d < args.head_dim; d++) {
        float value = float(tensor[base + d]);
        sum = fma(value, value, sum);
    }
    float inverse = rsqrt(sum / float(args.head_dim) + args.epsilon);
    for (uint d = 0; d < args.head_dim; d++) {
        float value = float(tensor[base + d]);
        tensor[base + d] = bfloat(
            value * inverse * float(weight[d]));
    }
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_head_rms_norm_bf16_emu(
        device ushort *tensor [[buffer(0)]],
        device const ushort *weight [[buffer(1)]],
        constant head_norm_args &args [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.x;
    uint head = gid.y;
    if (row >= args.sequence || head >= args.heads) return;
    uint base = (row * args.heads + head) * args.head_dim;
    float sum = 0.0f;
    for (uint d = 0; d < args.head_dim; d++) {
        float value = h3_bf16_to_f32(tensor[base + d]);
        sum = fma(value, value, sum);
    }
    float inverse = rsqrt(sum / float(args.head_dim) + args.epsilon);
    for (uint d = 0; d < args.head_dim; d++) {
        float value = h3_bf16_to_f32(tensor[base + d]);
        tensor[base + d] = h3_f32_to_bf16(
            value * inverse * h3_bf16_to_f32(weight[d]));
    }
}

struct text_rope_inplace_args {
    uint sequence;
    uint query_heads;
    uint kv_heads;
    uint head_dim;
};

/* Iris-style text RoPE. F32 tables avoid compounding table quantization while
 * Q/K remain BF16 at the operation boundary. */
/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 4):
 * in-place Q/K rotation with bfloat I/O and hardware conversions;
 * the f32 cos/sin tables and the rotation math are unchanged. */
kernel void h3_rope_text_bf16(
        device bfloat *query [[buffer(0)]],
        device bfloat *key [[buffer(1)]],
        device const float *rope_cos [[buffer(2)]],
        device const float *rope_sin [[buffer(3)]],
        constant text_rope_inplace_args &args [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.x;
    uint head = gid.y;
    if (row >= args.sequence) return;
    uint half_dim = args.head_dim / 2;
    if (head < args.query_heads) {
        uint base = (row * args.query_heads + head) * args.head_dim;
        for (uint d = 0; d < half_dim; d++) {
            float first = float(query[base + d]);
            float second = float(query[base + half_dim + d]);
            float c = rope_cos[row * half_dim + d];
            float s = rope_sin[row * half_dim + d];
            query[base + d] = bfloat(first * c - second * s);
            query[base + half_dim + d] = bfloat(second * c + first * s);
        }
    }
    if (head < args.kv_heads) {
        uint base = (row * args.kv_heads + head) * args.head_dim;
        for (uint d = 0; d < half_dim; d++) {
            float first = float(key[base + d]);
            float second = float(key[base + half_dim + d]);
            float c = rope_cos[row * half_dim + d];
            float s = rope_sin[row * half_dim + d];
            key[base + d] = bfloat(first * c - second * s);
            key[base + half_dim + d] = bfloat(second * c + first * s);
        }
    }
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_rope_text_bf16_emu(
        device ushort *query [[buffer(0)]],
        device ushort *key [[buffer(1)]],
        device const float *rope_cos [[buffer(2)]],
        device const float *rope_sin [[buffer(3)]],
        constant text_rope_inplace_args &args [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.x;
    uint head = gid.y;
    if (row >= args.sequence) return;
    uint half_dim = args.head_dim / 2;
    if (head < args.query_heads) {
        uint base = (row * args.query_heads + head) * args.head_dim;
        for (uint d = 0; d < half_dim; d++) {
            float first = h3_bf16_to_f32(query[base + d]);
            float second = h3_bf16_to_f32(query[base + half_dim + d]);
            float c = rope_cos[row * half_dim + d];
            float s = rope_sin[row * half_dim + d];
            query[base + d] = h3_f32_to_bf16(first * c - second * s);
            query[base + half_dim + d] = h3_f32_to_bf16(second * c + first * s);
        }
    }
    if (head < args.kv_heads) {
        uint base = (row * args.kv_heads + head) * args.head_dim;
        for (uint d = 0; d < half_dim; d++) {
            float first = h3_bf16_to_f32(key[base + d]);
            float second = h3_bf16_to_f32(key[base + half_dim + d]);
            float c = rope_cos[row * half_dim + d];
            float s = rope_sin[row * half_dim + d];
            key[base + d] = h3_f32_to_bf16(first * c - second * s);
            key[base + half_dim + d] = h3_f32_to_bf16(second * c + first * s);
        }
    }
}

/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 5):
 * bfloat I/O with hardware conversions; the scaled-Q bfloat rounding
 * boundary (MLX's fused-SDPA order) is kept exactly — the scaled Q
 * still rounds to bfloat before widening — and every f32 computation
 * (dot products, max/sum trees, exp, the weighted value sum) is
 * unchanged. */
kernel void h3_gqa_causal_bf16(
        device const bfloat *query [[buffer(0)]],
        device const bfloat *key [[buffer(1)]],
        device const bfloat *value [[buffer(2)]],
        device bfloat *output [[buffer(3)]],
        constant gqa_args &args [[buffer(4)]],
        threadgroup float *scores [[threadgroup(0)]],
        uint3 group [[threadgroup_position_in_grid]],
        uint3 thread_position [[thread_position_in_threadgroup]],
        uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    uint query_row = group.x;
    uint query_head = group.y;
    if (query_row >= args.sequence || query_head >= args.query_heads) return;
    uint kv_head = query_head / (args.query_heads / args.kv_heads);
    uint q_base = (query_row * args.query_heads + query_head) * args.head_dim;
    uint key_count = query_row + 1;
    threadgroup float reductions[128];
    threadgroup float shared_query[128];

    for (uint d = tid; d < args.head_dim; d += threads) {
        /* MLX's fused SDPA applies the scale to Q before the tiled QK
         * contraction. Matching that order matters at sharp late-layer
         * attention boundaries. */
        shared_query[d] = float(bfloat(
            float(query[q_base + d]) * args.scale));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max = -INFINITY;
    for (uint key_row = tid; key_row < key_count; key_row += threads) {
        uint k_base = (key_row * args.kv_heads + kv_head) * args.head_dim;
        float dot = 0.0f;
        for (uint d = 0; d < args.head_dim; d++) {
            dot = fma(shared_query[d], float(key[k_base + d]), dot);
        }
        float score = dot;
        scores[key_row] = score;
        local_max = max(local_max, score);
    }
    reductions[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] = max(reductions[tid], reductions[tid + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float maximum = reductions[0];
    float local_sum = 0.0f;
    for (uint key_row = tid; key_row < key_count; key_row += threads) {
        float probability = exp(scores[key_row] - maximum);
        scores[key_row] = probability;
        local_sum += probability;
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse_sum = 1.0f / reductions[0];
    for (uint d = tid; d < args.head_dim; d += threads) {
        float sum = 0.0f;
        for (uint key_row = 0; key_row < key_count; key_row++) {
            uint v_index = (key_row * args.kv_heads + kv_head) * args.head_dim + d;
            sum = fma(scores[key_row] * inverse_sum,
                      float(value[v_index]), sum);
        }
        output[q_base + d] = bfloat(sum);
    }
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_gqa_causal_bf16_emu(
        device const ushort *query [[buffer(0)]],
        device const ushort *key [[buffer(1)]],
        device const ushort *value [[buffer(2)]],
        device ushort *output [[buffer(3)]],
        constant gqa_args &args [[buffer(4)]],
        threadgroup float *scores [[threadgroup(0)]],
        uint3 group [[threadgroup_position_in_grid]],
        uint3 thread_position [[thread_position_in_threadgroup]],
        uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    uint query_row = group.x;
    uint query_head = group.y;
    if (query_row >= args.sequence || query_head >= args.query_heads) return;
    uint kv_head = query_head / (args.query_heads / args.kv_heads);
    uint q_base = (query_row * args.query_heads + query_head) * args.head_dim;
    uint key_count = query_row + 1;
    threadgroup float reductions[128];
    threadgroup float shared_query[128];

    for (uint d = tid; d < args.head_dim; d += threads) {
        /* MLX's fused SDPA applies the scale to Q before the tiled QK
         * contraction. Matching that order matters at sharp late-layer
         * attention boundaries. */
        shared_query[d] = h3_bf16_to_f32(h3_f32_to_bf16(
            h3_bf16_to_f32(query[q_base + d]) * args.scale));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max = -INFINITY;
    for (uint key_row = tid; key_row < key_count; key_row += threads) {
        uint k_base = (key_row * args.kv_heads + kv_head) * args.head_dim;
        float dot = 0.0f;
        for (uint d = 0; d < args.head_dim; d++) {
            dot = fma(shared_query[d], h3_bf16_to_f32(key[k_base + d]), dot);
        }
        float score = dot;
        scores[key_row] = score;
        local_max = max(local_max, score);
    }
    reductions[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] = max(reductions[tid], reductions[tid + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float maximum = reductions[0];
    float local_sum = 0.0f;
    for (uint key_row = tid; key_row < key_count; key_row += threads) {
        float probability = exp(scores[key_row] - maximum);
        scores[key_row] = probability;
        local_sum += probability;
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse_sum = 1.0f / reductions[0];
    for (uint d = tid; d < args.head_dim; d += threads) {
        float sum = 0.0f;
        for (uint key_row = 0; key_row < key_count; key_row++) {
            uint v_index = (key_row * args.kv_heads + kv_head) * args.head_dim + d;
            sum = fma(scores[key_row] * inverse_sum,
                      h3_bf16_to_f32(value[v_index]), sum);
        }
        output[q_base + d] = h3_f32_to_bf16(sum);
    }
}

/* Native bfloat twin — family 9+ (docs/bf16-native.md). */
kernel void h3_sub_bf16(device const bfloat *left [[buffer(0)]],
                        device const bfloat *right [[buffer(1)]],
                        device bfloat *output [[buffer(2)]],
                        constant uint &count [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    output[gid] = bfloat(float(left[gid]) - float(right[gid]));
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_sub_bf16_emu(device const ushort *left [[buffer(0)]],
                            device const ushort *right [[buffer(1)]],
                            device ushort *output [[buffer(2)]],
                            constant uint &count [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    output[gid] = h3_f32_to_bf16(h3_bf16_to_f32(left[gid]) -
                                  h3_bf16_to_f32(right[gid]));
}

struct h3_token_pool_args {
    uint input_offset;
    uint original_offset;
    uint baseline_offset;
    uint rows;
    uint width;
};

/* The pair table is [output row, {first, second}]. Singleton rows repeat their
 * source index so non-video prefixes remain bit exact. */
/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 3):
 * bfloat I/O; the copy paths are word-identical, the pair average is
 * f32 with the same single rounding at the store. */
kernel void h3_token_pool_bf16(
                          device const bfloat *input [[buffer(0)]],
                          device const uint2 *pairs [[buffer(1)]],
                          device bfloat *output [[buffer(2)]],
                          device bfloat *baseline [[buffer(3)]],
                          device const uint *baseline_indices [[buffer(4)]],
                          device bfloat *original [[buffer(5)]],
                          constant h3_token_pool_args &args [[buffer(6)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint2 pair = pairs[row];
    bfloat first = input[args.input_offset + pair.x * args.width + column];
    original[args.original_offset + pair.x * args.width + column] = first;
    bfloat pooled = first;
    if (pair.x != pair.y) {
        bfloat second = input[
            args.input_offset + pair.y * args.width + column];
        original[args.original_offset + pair.y * args.width + column] = second;
        float average = (float(first) +
                         float(second)) * 0.5f;
        pooled = bfloat(average);
    }
    output[row * args.width + column] = pooled;
    uint baseline_index = baseline_indices[row];
    if (baseline_index != 0xffffffffu)
        baseline[args.baseline_offset + baseline_index * args.width + column] =
            pooled;
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_token_pool_bf16_emu(
                         device const ushort *input [[buffer(0)]],
                         device const uint2 *pairs [[buffer(1)]],
                         device ushort *output [[buffer(2)]],
                         device ushort *baseline [[buffer(3)]],
                         device const uint *baseline_indices [[buffer(4)]],
                         device ushort *original [[buffer(5)]],
                         constant h3_token_pool_args &args [[buffer(6)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint2 pair = pairs[row];
    ushort first = input[args.input_offset + pair.x * args.width + column];
    original[args.original_offset + pair.x * args.width + column] = first;
    ushort pooled = first;
    if (pair.x != pair.y) {
        ushort second = input[
            args.input_offset + pair.y * args.width + column];
        original[args.original_offset + pair.y * args.width + column] = second;
        float average = (h3_bf16_to_f32(first) +
                         h3_bf16_to_f32(second)) * 0.5f;
        pooled = h3_f32_to_bf16(average);
    }
    output[row * args.width + column] = pooled;
    uint baseline_index = baseline_indices[row];
    if (baseline_index != 0xffffffffu)
        baseline[args.baseline_offset + baseline_index * args.width + column] =
            pooled;
}

struct h3_token_pool_adaln_args {
    uint input_offset;
    uint original_offset;
    uint baseline_offset;
    uint rows;
    uint width;
    uint slots;
    uint shift_slot;
    uint scale_slot;
    float epsilon;
};

/* Pool and snapshot the full token grid while immediately producing the first
 * reduced block's attention AdaLN. Keeping the pooled BF16 row in threadgroup
 * memory avoids rereading the residual from global memory. */
/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 3):
 * bfloat I/O with hardware conversions; pooling, the row reduction,
 * and the AdaLN math keep their f32 forms and rounding boundaries. */
kernel void h3_token_pool_adaln_bf16(
                          device const bfloat *input [[buffer(0)]],
                          device const uint2 *pairs [[buffer(1)]],
                          device bfloat *residual [[buffer(2)]],
                          device bfloat *baseline [[buffer(3)]],
                          device const uint *baseline_indices [[buffer(4)]],
                          device bfloat *original [[buffer(5)]],
                          device const bfloat *weight [[buffer(6)]],
                          device const bfloat *modulation [[buffer(7)]],
                          device const uint *row_map [[buffer(8)]],
                          device bfloat *output [[buffer(9)]],
                          constant h3_token_pool_adaln_args &args
                              [[buffer(10)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint3 thread_position
                              [[thread_position_in_threadgroup]],
                          uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    threadgroup bfloat pooled_values[5376];
    uint2 pair = pairs[row];
    uint baseline_index = baseline_indices[row];
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        uint first_index = args.input_offset +
            pair.x * args.width + column;
        bfloat first = input[first_index];
        original[args.original_offset + pair.x * args.width + column] = first;
        bfloat pooled = first;
        if (pair.x != pair.y) {
            bfloat second = input[args.input_offset +
                pair.y * args.width + column];
            original[args.original_offset +
                     pair.y * args.width + column] = second;
            pooled = bfloat((float(first) +
                             float(second)) * 0.5f);
        }
        uint destination = row * args.width + column;
        residual[destination] = pooled;
        pooled_values[column] = pooled;
        if (baseline_index != 0xffffffffu)
            baseline[args.baseline_offset +
                     baseline_index * args.width + column] = pooled;
        float value = float(pooled);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    uint base = row_map[row] * args.slots * args.width;
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = float(pooled_values[column]) * inverse *
            float(weight[column]);
        float shift = float(
            modulation[base + args.shift_slot * args.width + column]);
        float scale = float(
            modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            bfloat(normalized * (1.0f + scale) + shift);
    }
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_token_pool_adaln_bf16_emu(
                         device const ushort *input [[buffer(0)]],
                         device const uint2 *pairs [[buffer(1)]],
                         device ushort *residual [[buffer(2)]],
                         device ushort *baseline [[buffer(3)]],
                         device const uint *baseline_indices [[buffer(4)]],
                         device ushort *original [[buffer(5)]],
                         device const ushort *weight [[buffer(6)]],
                         device const ushort *modulation [[buffer(7)]],
                         device const uint *row_map [[buffer(8)]],
                         device ushort *output [[buffer(9)]],
                         constant h3_token_pool_adaln_args &args
                             [[buffer(10)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint3 thread_position
                             [[thread_position_in_threadgroup]],
                         uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    threadgroup ushort pooled_values[5376];
    uint2 pair = pairs[row];
    uint baseline_index = baseline_indices[row];
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        uint first_index = args.input_offset +
            pair.x * args.width + column;
        ushort first = input[first_index];
        original[args.original_offset + pair.x * args.width + column] = first;
        ushort pooled = first;
        if (pair.x != pair.y) {
            ushort second = input[args.input_offset +
                pair.y * args.width + column];
            original[args.original_offset +
                     pair.y * args.width + column] = second;
            pooled = h3_f32_to_bf16((h3_bf16_to_f32(first) +
                                     h3_bf16_to_f32(second)) * 0.5f);
        }
        uint destination = row * args.width + column;
        residual[destination] = pooled;
        pooled_values[column] = pooled;
        if (baseline_index != 0xffffffffu)
            baseline[args.baseline_offset +
                     baseline_index * args.width + column] = pooled;
        float value = h3_bf16_to_f32(pooled);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    uint base = row_map[row] * args.slots * args.width;
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = h3_bf16_to_f32(pooled_values[column]) * inverse *
            h3_bf16_to_f32(weight[column]);
        float shift = h3_bf16_to_f32(
            modulation[base + args.shift_slot * args.width + column]);
        float scale = h3_bf16_to_f32(
            modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            h3_f32_to_bf16(normalized * (1.0f + scale) + shift);
    }
}

struct h3_token_expand_args {
    uint original_offset;
    uint baseline_offset;
    uint rows;
    uint width;
    uint exact_prefix_rows;
    float update_scale;
};

/* Restore the full grid while retaining the original within-pair detail. The
 * reduced stack contributes only its update relative to the pooled baseline. */
/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 3):
 * bfloat I/O with hardware conversions; the delta math stays f32 with
 * the same single rounding at the store. */
kernel void h3_token_expand_delta_bf16(
                          device const bfloat *original [[buffer(0)]],
                          device const bfloat *reduced [[buffer(1)]],
                          device const bfloat *baseline [[buffer(2)]],
                          device const uint *baseline_indices [[buffer(3)]],
                          device const uint *parents [[buffer(4)]],
                          device bfloat *output [[buffer(5)]],
                          constant h3_token_expand_args &args [[buffer(6)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint parent = parents[row];
    uint destination = row * args.width + column;
    uint reduced_index = parent * args.width + column;
    if (row < args.exact_prefix_rows) {
        output[destination] = reduced[reduced_index];
    } else {
        uint baseline_row = baseline_indices[parent];
        if (baseline_row == 0xffffffffu) {
            output[destination] = reduced[reduced_index];
            return;
        }
        uint baseline_index = args.baseline_offset +
            baseline_row * args.width + column;
        float update = float(reduced[reduced_index]) -
                       float(baseline[baseline_index]);
        output[destination] = bfloat(
            float(original[args.original_offset + destination]) +
            args.update_scale * update);
    }
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_token_expand_delta_bf16_emu(
                         device const ushort *original [[buffer(0)]],
                         device const ushort *reduced [[buffer(1)]],
                         device const ushort *baseline [[buffer(2)]],
                         device const uint *baseline_indices [[buffer(3)]],
                         device const uint *parents [[buffer(4)]],
                         device ushort *output [[buffer(5)]],
                         constant h3_token_expand_args &args [[buffer(6)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint parent = parents[row];
    uint destination = row * args.width + column;
    uint reduced_index = parent * args.width + column;
    if (row < args.exact_prefix_rows) {
        output[destination] = reduced[reduced_index];
    } else {
        uint baseline_row = baseline_indices[parent];
        if (baseline_row == 0xffffffffu) {
            output[destination] = reduced[reduced_index];
            return;
        }
        uint baseline_index = args.baseline_offset +
            baseline_row * args.width + column;
        float update = h3_bf16_to_f32(reduced[reduced_index]) -
                       h3_bf16_to_f32(baseline[baseline_index]);
        output[destination] = h3_f32_to_bf16(
            h3_bf16_to_f32(original[args.original_offset + destination]) +
            args.update_scale * update);
    }
}

struct h3_token_expand_adaln_args {
    uint original_offset;
    uint baseline_offset;
    uint rows;
    uint width;
    uint exact_prefix_rows;
    uint slots;
    uint shift_slot;
    uint scale_slot;
    float update_scale;
    float epsilon;
};

/* H3's hidden width is 5376. Keep the restored BF16 row in 10.5 KiB of
 * threadgroup memory across the reduction instead of writing and then
 * rereading the residual globally. The host caps width at 5376. */
/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 3):
 * bfloat I/O with hardware conversions; the restored-row delta, the
 * row reduction, and the AdaLN math keep their f32 forms and rounding
 * boundaries. */
kernel void h3_token_expand_adaln_bf16(
                          device const bfloat *original [[buffer(0)]],
                          device const bfloat *reduced [[buffer(1)]],
                          device const bfloat *baseline [[buffer(2)]],
                          device const uint *baseline_indices [[buffer(3)]],
                          device const uint *parents [[buffer(4)]],
                          device bfloat *residual [[buffer(5)]],
                          device const bfloat *weight [[buffer(6)]],
                          device const bfloat *modulation [[buffer(7)]],
                          device const uint *row_map [[buffer(8)]],
                          device bfloat *output [[buffer(9)]],
                          constant h3_token_expand_adaln_args &args
                              [[buffer(10)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint3 thread_position
                              [[thread_position_in_threadgroup]],
                          uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    threadgroup bfloat restored_values[5376];
    uint parent = parents[row];
    uint baseline_row = baseline_indices[parent];
    bool direct = row < args.exact_prefix_rows ||
                  baseline_row == 0xffffffffu;
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        uint destination = row * args.width + column;
        uint reduced_index = parent * args.width + column;
        bfloat restored = reduced[reduced_index];
        if (!direct) {
            uint baseline_index = args.baseline_offset +
                baseline_row * args.width + column;
            float update = float(restored) -
                           float(baseline[baseline_index]);
            restored = bfloat(
                float(original[args.original_offset + destination]) +
                args.update_scale * update);
        }
        restored_values[column] = restored;
        residual[destination] = restored;
        float value = float(restored);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    uint base = row_map[row] * args.slots * args.width;
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = float(restored_values[column]) * inverse *
            float(weight[column]);
        float shift = float(
            modulation[base + args.shift_slot * args.width + column]);
        float scale = float(
            modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            bfloat(normalized * (1.0f + scale) + shift);
    }
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_token_expand_adaln_bf16_emu(
                         device const ushort *original [[buffer(0)]],
                         device const ushort *reduced [[buffer(1)]],
                         device const ushort *baseline [[buffer(2)]],
                         device const uint *baseline_indices [[buffer(3)]],
                         device const uint *parents [[buffer(4)]],
                         device ushort *residual [[buffer(5)]],
                         device const ushort *weight [[buffer(6)]],
                         device const ushort *modulation [[buffer(7)]],
                         device const uint *row_map [[buffer(8)]],
                         device ushort *output [[buffer(9)]],
                         constant h3_token_expand_adaln_args &args
                             [[buffer(10)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint3 thread_position
                             [[thread_position_in_threadgroup]],
                         uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint threads = threadgroup_size.x;
    if (row >= args.rows) return;
    threadgroup float reductions[256];
    threadgroup ushort restored_values[5376];
    uint parent = parents[row];
    uint baseline_row = baseline_indices[parent];
    bool direct = row < args.exact_prefix_rows ||
                  baseline_row == 0xffffffffu;
    float local_sum = 0.0f;
    for (uint column = tid; column < args.width; column += threads) {
        uint destination = row * args.width + column;
        uint reduced_index = parent * args.width + column;
        ushort restored = reduced[reduced_index];
        if (!direct) {
            uint baseline_index = args.baseline_offset +
                baseline_row * args.width + column;
            float update = h3_bf16_to_f32(restored) -
                           h3_bf16_to_f32(baseline[baseline_index]);
            restored = h3_f32_to_bf16(
                h3_bf16_to_f32(
                    original[args.original_offset + destination]) +
                args.update_scale * update);
        }
        restored_values[column] = restored;
        residual[destination] = restored;
        float value = h3_bf16_to_f32(restored);
        local_sum = fma(value, value, local_sum);
    }
    reductions[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(args.width) + args.epsilon);
    uint base = row_map[row] * args.slots * args.width;
    for (uint column = tid; column < args.width; column += threads) {
        float normalized = h3_bf16_to_f32(restored_values[column]) * inverse *
            h3_bf16_to_f32(weight[column]);
        float shift = h3_bf16_to_f32(
            modulation[base + args.shift_slot * args.width + column]);
        float scale = h3_bf16_to_f32(
            modulation[base + args.scale_slot * args.width + column]);
        output[row * args.width + column] =
            h3_f32_to_bf16(normalized * (1.0f + scale) + shift);
    }
}

struct h3_euler_args {
    uint sample_offset;
    uint elements;
    float delta;
    float ratio;
};

/* Native bfloat twin — family 9+ (docs/bf16-native.md). The sample
 * accumulator is f32 in both forms; only the velocity I/O goes
 * through real bfloat. */
kernel void h3_euler_bf16(device float *sample [[buffer(0)]],
                           device const bfloat *last [[buffer(1)]],
                           device const bfloat *previous [[buffer(2)]],
                           constant h3_euler_args &args [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= args.elements) return;
    float last_value = float(last[gid]);
    float velocity = fma(args.ratio,
                         last_value - float(previous[gid]),
                         last_value);
    uint sample_index = args.sample_offset + gid;
    sample[sample_index] = fma(args.delta, velocity, sample[sample_index]);
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_euler_bf16_emu(device float *sample [[buffer(0)]],
                              device const ushort *last [[buffer(1)]],
                              device const ushort *previous [[buffer(2)]],
                              constant h3_euler_args &args [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= args.elements) return;
    float last_value = h3_bf16_to_f32(last[gid]);
    float velocity = fma(args.ratio,
                         last_value - h3_bf16_to_f32(previous[gid]),
                         last_value);
    uint sample_index = args.sample_offset + gid;
    sample[sample_index] = fma(args.delta, velocity, sample[sample_index]);
}

/* Native bfloat twin — family 9+ (docs/bf16-native.md). */
kernel void h3_silu_mul_bf16(device const bfloat *gate [[buffer(0)]],
                              device const bfloat *up [[buffer(1)]],
                              device bfloat *output [[buffer(2)]],
                              constant uint &count [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    float value = float(gate[gid]);
    float other = float(up[gid]);
    output[gid] = bfloat(value / (1.0f + exp(-value)) * other);
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_silu_mul_bf16_emu(device const ushort *gate [[buffer(0)]],
                                 device const ushort *up [[buffer(1)]],
                                 device ushort *output [[buffer(2)]],
                                 constant uint &count [[buffer(3)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    float value = h3_bf16_to_f32(gate[gid]);
    float other = h3_bf16_to_f32(up[gid]);
    output[gid] = h3_f32_to_bf16(value / (1.0f + exp(-value)) * other);
}

kernel void h3_standardize_f32(
            device const float *input [[buffer(0)]],
            device const float *mean  [[buffer(1)]],
            device const float *std   [[buffer(2)]],
            device float *output      [[buffer(3)]],
            constant uint &count       [[buffer(4)]],
            constant uint &feature_dim [[buffer(5)]],
            constant uint &inner_dim   [[buffer(6)]],
            uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    uint f = (gid / inner_dim) % feature_dim;
    float val = input[gid];
    float m   = mean[f];
    float s   = std[f];
    float out = (val - m) / s; // (s + 1e-8f);
    output[gid] = out;
}

kernel void h3_unstandardize_f32(
            device const float *input [[buffer(0)]],
            device const float *mean  [[buffer(1)]],
            device const float *std   [[buffer(2)]],
            device float *output      [[buffer(3)]],
            constant uint &count       [[buffer(4)]],
            constant uint &feature_dim [[buffer(5)]],
            constant uint &inner_dim   [[buffer(6)]],
            uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    uint f = (gid / inner_dim) % feature_dim;
    float val = input[gid];
    float m   = mean[f];
    float s   = std[f];
    float out = (val * s) + m;
    output[gid] = out;
}

kernel void h3_linear_f16_input_bf16(device const ushort *input [[buffer(0)]],
                          device const half *weight [[buffer(1)]],
                          device const half *bias [[buffer(2)]],
                          device half *output [[buffer(3)]],
                          constant linear_args &args [[buffer(4)]],
                          uint2 tid [[thread_position_in_threadgroup]],
                          uint2 group [[threadgroup_position_in_grid]]) {
    /* Adapted from Iris's short-sequence Qwen path. Each 16x16 weight/input
     * tile is loaded once per threadgroup instead of once per output scalar. */
    threadgroup ushort input_tile[16][17]; // 17 instead of 16 to relieve shared memory bank conflict...
    threadgroup half weight_tile[16][16]; //... during the fma loop (introduce a memory staggering)
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    float sum = args.has_bias && column < args.output_dim ? bias[column] : 0.0f;
    uint tile_count = (args.input_dim + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        input_tile[tid.y][tid.x] =
            row < args.rows && input_k < args.input_dim ? input[row * args.input_dim + input_k] : 0.0f;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.input_dim ? weight[column * args.input_dim + weight_k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++)
            sum = fma(h3_bf16_to_f32(input_tile[tid.y][k]), float(weight_tile[k][tid.x]), sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim)
        output[row * args.output_dim + column] = half(sum);
}

kernel void h3_linear_scale_64_f16(device const half *input [[buffer(0)]],
                          device const half *weight [[buffer(1)]],
                          device const half *bias [[buffer(2)]],
                          device ushort *output [[buffer(3)]],
                          constant linear_args &args [[buffer(4)]],
                          uint2 tid [[thread_position_in_threadgroup]],
                          uint2 group [[threadgroup_position_in_grid]]) {
    /* Adapted from Iris's short-sequence Qwen path. Each 16x16 weight/input
     * tile is loaded once per threadgroup instead of once per output scalar. */
    threadgroup half input_tile[16][17]; // 17 instead of 16 to relieve shared memory bank conflict...
    threadgroup half weight_tile[16][16]; //... during the fma loop (introduce a memory staggering)
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    float sum = 0.0f;
    uint tile_count = (args.input_dim + 15) / 16;
    for (uint tile = 0; tile < tile_count; tile++) {
        uint input_k = tile * 16 + tid.x;
        input_tile[tid.y][tid.x] =
            row < args.rows && input_k < args.input_dim ? (input[row * args.input_dim + input_k] / 64.0) : 0.0f;
        uint weight_k = tile * 16 + tid.y;
        weight_tile[tid.y][tid.x] =
            column < args.output_dim && weight_k < args.input_dim ? weight[column * args.input_dim + weight_k] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k++)
            sum = fma(float(input_tile[tid.y][k]), float(weight_tile[k][tid.x]), sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < args.rows && column < args.output_dim) {
        // Bias is added after the x64 unscale, in fp32, matching the
        // MPSGraph path and the split path (the graph adds it after the
        // multiplication); adding it before would scale it by 64.
        float value = sum * 64.0;
        if (args.has_bias) value += float(bias[column]);
        output[row * args.output_dim + column] = h3_f32_to_bf16(value);
    }
}

kernel void h3_qkv_rope_coop_uncached_f16(
                             device const half *qkv [[buffer(0)]],
                             device const half *q_weight [[buffer(1)]],
                             device const half *k_weight [[buffer(2)]],
                             device const half *rope_cos [[buffer(3)]],
                             device const half *rope_sin [[buffer(4)]],
                             device half *query [[buffer(5)]],
                             device half *key [[buffer(6)]],
                             device half *value [[buffer(7)]],
                             constant qkv_args &args [[buffer(8)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr uint WIDTH = 128;
    constexpr uint HEADS_PER_GROUP = 4;
    uint head = group.x * HEADS_PER_GROUP + simdgroup;
    uint row = group.y;
    if (head >= args.heads || row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = q_base + inner;
    uint v_base = q_base + inner * 2;
    if (args.grouped) {
        q_base = row_base + head * args.head_dim * 3;
        k_base = q_base + args.head_dim;
        v_base = k_base + args.head_dim;
    }

    threadgroup float q_inverse[HEADS_PER_GROUP];
    threadgroup float k_inverse[HEADS_PER_GROUP];
    if (lane == 0) {
        float q_sum = 0.0f;
        float k_sum = 0.0f;
        for (uint d = 0; d < WIDTH; d++) {
            float q_element = float(qkv[q_base + d]);
            float k_element = float(qkv[k_base + d]);
            q_sum = fma(q_element, q_element, q_sum);
            k_sum = fma(k_element, k_element, k_sum);
        }
        q_inverse[simdgroup] =
            rsqrt(q_sum / float(args.head_dim) + args.epsilon);
        k_inverse[simdgroup] =
            rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint dimension = lane; dimension < WIDTH; dimension += 32) {
        float q0 = float(qkv[q_base + dimension]) *
                   q_inverse[simdgroup] *
                   float(q_weight[dimension]);
        float k0 = float(qkv[k_base + dimension]) *
                   k_inverse[simdgroup] *
                   float(k_weight[dimension]);
        if (dimension < args.rope_half) {
            uint pair = dimension + args.rope_half;
            float q1 = float(qkv[q_base + pair]) *
                       q_inverse[simdgroup] *
                       float(q_weight[pair]);
            float k1 = float(qkv[k_base + pair]) *
                       k_inverse[simdgroup] *
                       float(k_weight[pair]);
            float c = float(
                rope_cos[row * args.rope_half + dimension]);
            float s = float(
                rope_sin[row * args.rope_half + dimension]);
            q0 = q0 * c - q1 * s;
            k0 = k0 * c - k1 * s;
        } else if (dimension < args.rope_half * 2) {
            uint pair = dimension - args.rope_half;
            float q1 = float(qkv[q_base + pair]) *
                       q_inverse[simdgroup] *
                       float(q_weight[pair]);
            float k1 = float(qkv[k_base + pair]) *
                       k_inverse[simdgroup] *
                       float(k_weight[pair]);
            float c = float(
                rope_cos[row * args.rope_half + pair]);
            float s = float(
                rope_sin[row * args.rope_half + pair]);
            q0 = q0 * c + q1 * s;
            k0 = k0 * c + k1 * s;
        }
        uint output_index =
            (row * args.heads + head) * args.head_dim + dimension;
        query[output_index] = half(q0);
        key[output_index] = half(k0);
        value[output_index] = qkv[v_base + dimension];
    }
}

kernel void h3_qkv_rope_coop_f16(
                             device const half *qkv [[buffer(0)]],
                             device const half *q_weight [[buffer(1)]],
                             device const half *k_weight [[buffer(2)]],
                             device const half *rope_cos [[buffer(3)]],
                             device const half *rope_sin [[buffer(4)]],
                             device half *query [[buffer(5)]],
                             device half *key [[buffer(6)]],
                             device half *value [[buffer(7)]],
                             constant qkv_args &args [[buffer(8)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr uint WIDTH = 128;
    constexpr uint VEC_WIDTH = WIDTH / 4; // 32 vector elements
    constexpr uint HEADS_PER_GROUP = 4;
    uint head = group.x * HEADS_PER_GROUP + simdgroup;
    uint row = group.y;
    if (head >= args.heads || row >= args.sequence) return;
    // Convert base pointers to vector widths to optimize memory pipelines
    device const half4 *qkv4 = (device const half4 *)qkv;
    device const half4 *q_w4  = (device const half4 *)q_weight;
    device const half4 *k_w4  = (device const half4 *)k_weight;
    uint inner = args.heads * args.head_dim;
    uint vec_inner = inner / 4;
    uint vec_head_dim = args.head_dim / 4;
    uint vec_row_base = row * vec_inner * 3;
    uint vec_q_base = vec_row_base + head * vec_head_dim;
    uint vec_k_base = vec_q_base + vec_inner;
    uint vec_v_base = vec_q_base + vec_inner * 2;
    if (args.grouped) {
        vec_q_base = vec_row_base + head * vec_head_dim * 3;
        vec_k_base = vec_q_base + vec_head_dim;
        vec_v_base = vec_k_base + vec_head_dim;
    }
    // Allocate threadgroup cache as float4 to avoid type casting inside loops
    threadgroup float4 q_cache[HEADS_PER_GROUP * VEC_WIDTH];
    threadgroup float4 k_cache[HEADS_PER_GROUP * VEC_WIDTH];
    uint cache_base = simdgroup * VEC_WIDTH;
    // Fast 128-bit Coalesced Load: Each lane loads exactly 1 float4 (4 elements)
    // Since VEC_WIDTH = 32 and SIMD size = 32, this is a clean, single-cycle map!
    q_cache[cache_base + lane] = float4(qkv4[vec_q_base + lane]);
    k_cache[cache_base + lane] = float4(qkv4[vec_k_base + lane]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // Compute parallel partial sums using all threads via hardware lanes
    float4 q_f4 = q_cache[cache_base + lane];
    float4 k_f4 = k_cache[cache_base + lane];
    float local_q_sum = dot(q_f4, q_f4);
    float local_k_sum = dot(k_f4, k_f4);
    // Low-latency reduction: loops are completely gone.
    float total_q_sum = simd_sum(local_q_sum);
    float total_k_sum = simd_sum(local_k_sum);
    // Scale factors are now shared uniformly across all SIMD threads without a stall
    float q_inverse = rsqrt(total_q_sum / float(args.head_dim) + args.epsilon);
    float k_inverse = rsqrt(total_k_sum / float(args.head_dim) + args.epsilon);
    // Load RMSNorm vector weights
    float4 q0 = q_f4 * q_inverse * float4(q_w4[lane]);
    float4 k0 = k_f4 * k_inverse * float4(k_w4[lane]);
    // Overwrite the cache with fully scaled/normalized values
    q_cache[cache_base + lane] = q0;
    k_cache[cache_base + lane] = k0;
    simdgroup_barrier(mem_flags::mem_threadgroup); // Synchronize pre-scaled cache
    // Optimized Vectorized RoPE
    uint vec_rope_half = args.rope_half / 4;
    if (lane < vec_rope_half) {
        uint vec_pair = lane + vec_rope_half;
        float4 q1 = q_cache[cache_base + vec_pair]; // * q_inverse * float4(q_w4[vec_pair]);
        float4 k1 = k_cache[cache_base + vec_pair]; // * k_inverse * float4(k_w4[vec_pair]);
        device const half4   *cos_ptr = (device const half4 *)rope_cos;
        device const half4   *sin_ptr = (device const half4 *)rope_sin;
        uint rope_offset = row * vec_rope_half + lane;
        float4 c = float4(cos_ptr[rope_offset]);
        float4 s = float4(sin_ptr[rope_offset]);
        q0 = q0 * c - q1 * s;
        k0 = k0 * c - k1 * s;
    } else if (lane < vec_rope_half * 2) {
        uint vec_pair = lane - vec_rope_half;
        float4 q1 = q_cache[cache_base + vec_pair]; // * q_inverse * float4(q_w4[vec_pair]);
        float4 k1 = k_cache[cache_base + vec_pair]; // * k_inverse * float4(k_w4[vec_pair]);
        device const half4 *cos_ptr = (device const half4 *)rope_cos;
        device const half4 *sin_ptr = (device const half4 *)rope_sin;
        uint rope_offset = row * vec_rope_half + vec_pair;
        float4 c = float4(cos_ptr[rope_offset]);
        float4 s = float4(sin_ptr[rope_offset]);
        q0 = q0 * c + q1 * s;
        k0 = k0 * c + k1 * s;
    }
    // Output Vector Coalescing
    device half4 *query4 = (device half4 *)query;
    device half4 *key4   = (device half4 *)key;
    device half4 *value4 = (device half4 *)value;
    uint vec_output_index = (row * args.heads + head) * vec_head_dim + lane;
    query4[vec_output_index] = half4(q0);
    key4[vec_output_index]   = half4(k0);
    value4[vec_output_index] = qkv4[vec_v_base + lane];
}


kernel void h3_qkv_rope_f16(device const half *qkv [[buffer(0)]],
                             device const half *q_weight [[buffer(1)]],
                             device const half *k_weight [[buffer(2)]],
                             device const half *rope_cos [[buffer(3)]],
                             device const half *rope_sin [[buffer(4)]],
                             device half *query [[buffer(5)]],
                             device half *key [[buffer(6)]],
                             device half *value [[buffer(7)]],
                             constant qkv_args &args [[buffer(8)]],
                             uint3 gid [[thread_position_in_grid]]) {
    uint dimension = gid.x;
    uint head = gid.y;
    uint row = gid.z;
    if (dimension >= args.head_dim || head >= args.heads || row >= args.sequence) return;
    uint inner = args.heads * args.head_dim;
    uint row_base = row * inner * 3;
    uint q_base = row_base + head * args.head_dim;
    uint k_base = q_base + inner;
    uint v_base = q_base + inner * 2;
    if (args.grouped) {
        q_base = row_base + head * args.head_dim * 3;
        k_base = q_base + args.head_dim;
        v_base = k_base + args.head_dim;
    }
    float q_sum = 0.0f;
    float k_sum = 0.0f;
    for (uint d = 0; d < args.head_dim; d++) {
        float q = float(qkv[q_base + d]);
        float k = float(qkv[k_base + d]);
        q_sum = fma(q, q, q_sum);
        k_sum = fma(k, k, k_sum);
    }
    float q_inverse = rsqrt(q_sum / float(args.head_dim) + args.epsilon);
    float k_inverse = rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    float q0 = float(qkv[q_base + dimension]) * q_inverse *
               float(q_weight[dimension]);
    float k0 = float(qkv[k_base + dimension]) * k_inverse *
               float(k_weight[dimension]);
    if (dimension < args.rope_half) {
        uint pair = dimension + args.rope_half;
        float q1 = float(qkv[q_base + pair]) * q_inverse *
                   float(q_weight[pair]);
        float k1 = float(qkv[k_base + pair]) * k_inverse *
                   float(k_weight[pair]);
        float c = float(rope_cos[row * args.rope_half + dimension]);
        float s = float(rope_sin[row * args.rope_half + dimension]);
        q0 = q0 * c - q1 * s;
        k0 = k0 * c - k1 * s;
    } else if (dimension < args.rope_half * 2) {
        uint pair = dimension - args.rope_half;
        float q1 = float(qkv[q_base + pair]) * q_inverse *
                   float(q_weight[pair]);
        float k1 = float(qkv[k_base + pair]) * k_inverse *
                   float(k_weight[pair]);
        float c = float(rope_cos[row * args.rope_half + pair]);
        float s = float(rope_sin[row * args.rope_half + pair]);
        q0 = q0 * c + q1 * s;
        k0 = k0 * c + k1 * s;
    }
    uint output_index = (row * args.heads + head) * args.head_dim + dimension;
    query[output_index] = half(q0);
    key[output_index] = half(k0);
    value[output_index] = qkv[v_base + dimension];
}

/* ------------------------------------------------------------------ */
/* Veda learned sparse attention (ported from mmh3's ops.metal; see
 * h3_veda.h and docs/veda-sparse-attention.md). Each group of a layer's
 * heads that shares a tile shape attends over a copy of their rows in the
 * shape's tile order, every tile of 128 consecutive and cut into two tiles
 * of at most 64 for the attention:
 *
 * 1. h3_veda_gather: a group's rows in tile order; h3_veda_scatter its
 *    output back in the packed order after the attention.
 * 2. h3_veda_pool: per head and video tile, the mean, maximum and minimum
 *    of the queries and of the keys.
 * 3. h3_veda_project: the predictor's view of a tile, pooled . P + mean,
 *    with P the FP8 projection of the layer and head times its scale,
 *    rounded to BF16 as the predictor runs it.
 * 4. h3_veda_select: per head and query tile of 128, the scores against
 *    every video tile and the tiles of 64 it attends as routes for
 *    h3_attention_sparse_128, the same for the two halves of the tile.
 */

constant constexpr uint H3_SPARSE_HEAD = 128;
constant constexpr uint H3_SPARSE_MAX_TILES = 4096;
constant constexpr uint H3_VEDA_POOLED = 3 * H3_SPARSE_HEAD;
/* Video tiles one threadgroup of h3_veda_project projects, sharing P. */
constant constexpr uint H3_VEDA_PROJECT_TILES = 8;

/* A value of an FP32, FP16 or BF16 tensor by element index. */
inline float h3_veda_load_value(device const uchar *x, uint i, uint type) {
    if (type == 0)
        return ((device const float *)x)[i];
    if (type == 1)
        return float(((device const half *)x)[i]);
    return h3_bf16_to_f32(((device const ushort *)x)[i]);
}

/* One element of an FP32 or FP16 tensor by element index; the gather's
 * output type, 0 FP32 or 1 FP16 for the matrix-unit attention's copies. */
inline void h3_veda_store_value(device uchar *x, uint i, uint type,
                                float value) {
    if (type == 1)
        ((device half *)x)[i] = half(value);
    else
        ((device float *)x)[i] = value;
}

/* The sum or the maximum over a threadgroup of eight SIMD groups. */
template <bool MAXIMUM>
float h3_veda_group_reduce(float value, threadgroup float *scratch, uint simd,
                           uint lane) {
    value = MAXIMUM ? simd_max(value) : simd_sum(value);
    if (lane == 0)
        scratch[simd] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float result = scratch[0];
    for (uint i = 1; i < 8; ++i)
        result = MAXIMUM ? max(result, scratch[i]) : result + scratch[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

/* scores[t] = (query . pooled[t]) * scale for every tile, a SIMD group a
 * tile at a time. */
inline void h3_veda_pooled_scores(threadgroup const float *query,
                                  device const float *pooled, uint tiles,
                                  float scale, threadgroup float *scores,
                                  uint simd, uint lane) {
    for (uint t = simd; t < tiles; t += 8) {
        device const float *row = pooled + t * H3_SPARSE_HEAD;
        float partial = 0;
        for (uint c = 0; c < H3_SPARSE_HEAD; c += 32)
            partial += query[lane + c] * row[lane + c];
        const float score = simd_sum(partial) * scale;
        if (lane == 0)
            scores[t] = score;
    }
}

/* A float's bits as an unsigned integer of the same order. */
inline uint h3_veda_ordered_bits(float value) {
    const uint bits = as_type<uint>(value);
    return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
}

inline float h3_veda_fp8_e4m3(uchar bits) {
    const int exponent = (bits >> 3) & 0xF;
    const float mantissa = float(bits & 7) * 0.125f;
    const float value = exponent == 0 ? mantissa * 0.015625f
                                      : ldexp(1.0f + mantissa, exponent - 7);
    return (bits & 0x80) ? -value : value;
}

/* Rounds to nearest BF16, ties to even. */
inline float h3_veda_round_bf16(float value) {
    const uint bits = as_type<uint>(value);
    return as_type<float>((bits + 0x7FFFu + ((bits >> 16) & 1)) &
                          0xFFFF0000u);
}

/* Rows of tile `tile` of 64 in Veda's tiles of 128. */
inline uint h3_veda_rows(device const uint *lengths, uint tile) {
    const uint length = lengths[tile / 2];
    return tile % 2 == 0 ? min(length, 64u)
                         : (length > 64 ? length - 64 : 0);
}

/* Words of a (row, head) of the input, from row p[4] + order[row] and head
 * group[member], into row p[5] + row and member `member` of the output.
 * p: rows, heads, members, words, input row offset, output row offset. */
/* One element of a (row, head) of the input by element index, from row
 * p[3] + order[row] and head group[member], as FP32 into row p[4] + row
 * and member `member` of the output. p: rows, heads, members, input row
 * offset, output row offset, input type (0 FP32, 1 FP16, 2 BF16), output
 * type (0 FP32, 1 FP16). */
kernel void h3_veda_gather(device const uchar *x [[buffer(0)]],
                           device uchar *y [[buffer(1)]],
                           device const uint *order [[buffer(2)]],
                           device const uint *group [[buffer(3)]],
                           constant uint *p [[buffer(4)]],
                           uint i [[thread_position_in_grid]]) {
    const uint rows = p[0], heads = p[1], members = p[2];
    if (i >= rows * members * H3_SPARSE_HEAD)
        return;
    const uint word = i % H3_SPARSE_HEAD,
               member = i / H3_SPARSE_HEAD % members,
               row = i / (H3_SPARSE_HEAD * members);
    h3_veda_store_value(
        y, ((p[4] + row) * members + member) * H3_SPARSE_HEAD + word, p[6],
        h3_veda_load_value(
            x, ((p[3] + order[row]) * heads + group[member]) *
                   H3_SPARSE_HEAD + word,
            p[5]));
}

/* The inverse of h3_veda_gather for the attention's FP32 output of heads
 * of 128, into an FP32, FP16 or BF16 output. p: rows, heads, members,
 * output type (0 FP32, 1 FP16, 2 BF16). */
kernel void h3_veda_scatter(device const float *x [[buffer(0)]],
                            device uchar *y [[buffer(1)]],
                            device const uint *order [[buffer(2)]],
                            device const uint *group [[buffer(3)]],
                            constant uint *p [[buffer(4)]],
                            uint i [[thread_position_in_grid]]) {
    const uint rows = p[0], heads = p[1], members = p[2];
    if (i >= rows * members * H3_SPARSE_HEAD)
        return;
    const uint d = i % H3_SPARSE_HEAD,
               member = i / H3_SPARSE_HEAD % members;
    const uint row = i / (H3_SPARSE_HEAD * members);
    const uint at =
        (order[row] * heads + group[member]) * H3_SPARSE_HEAD + d;
    const float value = x[i];
    if (p[3] == 0)
        ((device float *)y)[at] = value;
    else if (p[3] == 1)
        ((device half *)y)[at] = half(value);
    else
        ((device ushort *)y)[at] = h3_f32_to_bf16(value);
}

/* Two heads a threadgroup, a thread a dimension. An empty tile pools to
 * zeros. p: video tiles, members, whether the inputs are FP16. */
kernel void h3_veda_pool(device const uchar *q [[buffer(0)]],
                         device const uchar *k [[buffer(1)]],
                         device const uint *starts [[buffer(2)]],
                         device const uint *lengths [[buffer(3)]],
                         device float *pooled_q [[buffer(4)]],
                         device float *pooled_k [[buffer(5)]],
                         constant uint *p [[buffer(6)]],
                         uint g [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    const uint tiles = p[0], heads = p[1];
    const uint tile = g % tiles, head = g / tiles * 2 + tid / H3_SPARSE_HEAD;
    const uint d = tid % H3_SPARSE_HEAD;
    if (head >= heads)
        return;
    const uint start = starts[tile], rows = lengths[tile];
    float query_sum = 0, query_max = -INFINITY, query_min = INFINITY;
    float key_sum = 0, key_max = -INFINITY, key_min = INFINITY;
    for (uint r = 0; r < rows; ++r) {
        const uint i = ((start + r) * heads + head) * H3_SPARSE_HEAD + d;
        const float query = h3_veda_load_value(q, i, p[2]),
                    key = h3_veda_load_value(k, i, p[2]);
        query_sum += query;
        query_max = max(query_max, query);
        query_min = min(query_min, query);
        key_sum += key;
        key_max = max(key_max, key);
        key_min = min(key_min, key);
    }
    const uint o = (head * tiles + tile) * H3_VEDA_POOLED + d;
    const bool empty = rows == 0;
    pooled_q[o] = empty ? 0 : query_sum / rows;
    pooled_q[o + H3_SPARSE_HEAD] = empty ? 0 : query_max;
    pooled_q[o + 2 * H3_SPARSE_HEAD] = empty ? 0 : query_min;
    pooled_k[o] = empty ? 0 : key_sum / rows;
    pooled_k[o + H3_SPARSE_HEAD] = empty ? 0 : key_max;
    pooled_k[o + 2 * H3_SPARSE_HEAD] = empty ? 0 : key_min;
}

/* A threadgroup H3_VEDA_PROJECT_TILES tiles of one head, a thread a
 * dimension of half of them. `weights` holds every layer's P,
 * [layers, heads, 384, 128], and `scales` their [layers, heads].
 * p: video tiles, members, layer, heads. */
kernel void h3_veda_project(device const float *pooled [[buffer(0)]],
                            device const uchar *weights [[buffer(1)]],
                            device const float *scales [[buffer(2)]],
                            device const uint *group [[buffer(3)]],
                            device float *out [[buffer(4)]],
                            constant uint *p [[buffer(5)]],
                            uint g [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint HALF = H3_VEDA_PROJECT_TILES / 2;
    threadgroup float tiles[H3_VEDA_PROJECT_TILES * H3_VEDA_POOLED];
    const uint count = p[0],
               blocks = (count + H3_VEDA_PROJECT_TILES - 1) /
                        H3_VEDA_PROJECT_TILES;
    const uint member = g / blocks, first = g % blocks * H3_VEDA_PROJECT_TILES;
    const uint head = p[2] * p[3] + group[member];
    for (uint i = tid; i < H3_VEDA_PROJECT_TILES * H3_VEDA_POOLED;
         i += 256) {
        const uint tile = first + i / H3_VEDA_POOLED;
        tiles[i] = tile < count
                       ? pooled[(member * count + tile) * H3_VEDA_POOLED +
                                i % H3_VEDA_POOLED]
                       : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d = tid % H3_SPARSE_HEAD, half_index = tid / H3_SPARSE_HEAD;
    threadgroup const float *mine =
        tiles + half_index * HALF * H3_VEDA_POOLED;
    device const uchar *column =
        weights + head * H3_VEDA_POOLED * H3_SPARSE_HEAD + d;
    const float scale = scales[head];
    float sums[HALF] = {};
    for (uint row = 0; row < H3_VEDA_POOLED; ++row) {
        const float weight = h3_veda_round_bf16(
            h3_veda_fp8_e4m3(column[row * H3_SPARSE_HEAD]) * scale);
        for (uint t = 0; t < HALF; ++t)
            sums[t] += mine[t * H3_VEDA_POOLED + row] * weight;
    }
    for (uint t = 0; t < HALF; ++t) {
        const uint tile = first + half_index * HALF + t;
        if (tile < count)
            out[(member * count + tile) * H3_SPARSE_HEAD + d] =
                sums[t] + mine[t * H3_VEDA_POOLED + d];
    }
}

/* A threadgroup a query tile of 128 of one head. A video query tile keeps,
 * of each column block, the allowed number of tiles of the highest scores,
 * its own tile first and ties going to the lower tile, and never an empty
 * tile; then every global tile. A global query tile keeps all.
 * `allowed` holds each video query tile's count for the reference block and
 * the generated block, and `kept` gathers how many video tiles the query
 * tiles kept.
 * p: tiles, video tiles, reference tiles, scale (bits). */
kernel void h3_veda_select(
    device const float *queries [[buffer(0)]],
    device const float *keys [[buffer(1)]],
    device const uint *lengths [[buffer(2)]],
    device const uint *allowed [[buffer(3)]],
    device ushort *routes [[buffer(4)]], device uint *counts [[buffer(5)]],
    device atomic_uint *kept [[buffer(6)]], constant uint *p [[buffer(7)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[H3_SPARSE_MAX_TILES];
    threadgroup bool chosen[H3_SPARSE_MAX_TILES];
    threadgroup float pooled[H3_SPARSE_HEAD], scratch[8];
    const uint tiles = p[0], video = p[1], reference = p[2];
    const float scale = as_type<float>(p[3]);
    const uint query = g % tiles, head = g / tiles, small = 2 * tiles;
    const uint row = head * small + 2 * query;
    const bool global = query >= video;

    if (!global) {
        if (tid < H3_SPARSE_HEAD)
            pooled[tid] = queries[(head * video + query) * H3_SPARSE_HEAD +
                                  tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        h3_veda_pooled_scores(pooled,
                              keys + head * video * H3_SPARSE_HEAD, video,
                              scale, scores, simd, lane);
        for (uint t = tid; t < video; t += 256)
            chosen[t] = false;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint block = reference == 0 ? 1 : 0; block < 2; ++block) {
            const uint start = block == 0 ? 0 : reference,
                       end = block == 0 ? reference : video;
            /* The kept-th largest candidate score, a bit at a time from the
             * top. */
            float candidates = 0;
            for (uint t = start + tid; t < end; t += 256)
                candidates += t == query || lengths[t] > 0;
            const uint total =
                uint(h3_veda_group_reduce<false>(candidates, scratch, simd,
                                                 lane));
            const uint count = min(allowed[query * 2 + block], total);
            uint threshold = 0, ties = count;
            for (int bit = 31; bit >= 0 && count > 0; --bit) {
                const uint high = bit == 31 ? 0u : ~0u << (bit + 1);
                float ones = 0;
                for (uint t = start + tid; t < end; t += 256) {
                    if (t != query && lengths[t] == 0)
                        continue;
                    const uint bits = h3_veda_ordered_bits(
                        t == query ? INFINITY : scores[t]);
                    ones += (bits & high) == threshold &&
                            ((bits >> bit) & 1u);
                }
                const uint above =
                    uint(h3_veda_group_reduce<false>(ones, scratch, simd,
                                                     lane));
                if (above >= ties)
                    threshold |= 1u << bit;
                else
                    ties -= above;
            }
            if (simd == 0 && count > 0) {
                uint seen = 0;
                for (uint first = start; first < end; first += 32) {
                    const uint t = first + lane;
                    const bool candidate =
                        t < end && (t == query || lengths[t] > 0);
                    const uint bits = candidate
                                          ? h3_veda_ordered_bits(
                                                t == query ? INFINITY
                                                           : scores[t])
                                          : 0;
                    const uint tie = candidate && bits == threshold;
                    const uint rank = seen + simd_prefix_exclusive_sum(tie);
                    seen += simd_sum(tie);
                    if (candidate &&
                        (bits > threshold || (tie && rank < ties)))
                        chosen[t] = true;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (simd == 0) {
        device ushort *route = routes + row * small, *twin = route + small;
        uint count = 0, video_count = 0;
        for (uint first = 0; first < small; first += 32) {
            const uint t = first + lane, tile = t / 2;
            const bool live = t < small && h3_veda_rows(lengths, t) > 0;
            const uint flag =
                live && (global || tile >= video || chosen[tile]);
            const uint before = simd_prefix_exclusive_sum(flag);
            if (flag) {
                route[count + before] = ushort(t);
                twin[count + before] = ushort(t);
            }
            count += simd_sum(flag);
            if (!global)
                video_count += simd_sum(
                    uint(t < small && t % 2 == 0 && tile < video &&
                         chosen[tile]));
        }
        if (lane == 0) {
            counts[row] = count;
            counts[row + 1] = count;
            if (!global)
                atomic_fetch_add_explicit(kept, video_count,
                                          memory_order_relaxed);
        }
    }
}

/* The attention of the tiles of 64 in FP32: eight queries of one tile
 * share each key tile, a SIMD group a query. p: tiles, heads, the scale in
 * log2 units (bits). */
kernel void h3_attention_sparse_128(
    device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]], device float *o [[buffer(3)]],
    device const uint *starts [[buffer(4)]],
    device const uint *lengths [[buffer(5)]],
    device const ushort *routes [[buffer(6)]],
    device const uint *counts [[buffer(7)]], constant uint *p [[buffer(8)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint TILE = 16, D = H3_SPARSE_HEAD, PARTS = D / 32;
    threadgroup float keys[TILE * D], values[TILE * D];
    const uint tiles = p[0], heads = p[1];
    const float scale_log2 = as_type<float>(p[2]);
    const uint head = g / (tiles * 8), tile = g / 8 % tiles,
               row = head * tiles + tile;
    const uint r = g % 8 * 8 + simd, token = starts[tile] + r;
    const bool live = r < lengths[tile];

    float query[PARTS], acc[PARTS];
    for (uint c = 0; c < PARTS; ++c) {
        query[c] = live ? q[(token * heads + head) * D + lane + c * 32] : 0;
        acc[c] = 0;
    }

    float maximum = -INFINITY, total = 0;
    device const ushort *route = routes + row * tiles;
    for (uint entry = 0; entry < counts[row]; ++entry) {
        const uint first = starts[route[entry]], rows = lengths[route[entry]];
        for (uint base = 0; base < rows; base += TILE) {
            const uint length = min(TILE, rows - base);
            for (uint i = tid; i < length * D; i += 256) {
                const uint at =
                    ((first + base + i / D) * heads + head) * D + i % D;
                keys[i] = k[at];
                values[i] = v[at];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (live) {
                for (uint t = 0; t < length; ++t) {
                    float dot = 0;
                    for (uint c = 0; c < PARTS; ++c)
                        dot += query[c] * keys[t * D + lane + c * 32];
                    const float score = simd_sum(dot) * scale_log2;
                    const float next = max(maximum, score),
                              correction = exp2(maximum - next);
                    const float probability = exp2(score - next);
                    for (uint c = 0; c < PARTS; ++c)
                        acc[c] = acc[c] * correction +
                                 probability * values[t * D + lane + c * 32];
                    total = total * correction + probability;
                    maximum = next;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (!live)
        return;

    for (uint c = 0; c < PARTS; ++c) {
        const uint d = lane + c * 32, i = (token * heads + head) * D + d;
        o[i] = acc[c] / total;
    }
}

/*
 * Sol-Attn (arXiv 2607.24027, port of mmh3's sparse kernels; see
 * h3_sol.h): the packed sequence is cut into uniform blocks of 64
 * consecutive tokens, so the routing runs on the packed order itself — no
 * gather and no head groups, unlike Veda:
 *
 * 1. h3_sol_pool: per head and block, the mean query, the mean key and the
 *    summed value.
 * 2. h3_sol_center_keys: per head, the mean and variance of the block
 *    keys, which centers the pooled keys in place.
 * 3. h3_sol_route: per head and query block, the pooled scores against
 *    every block, the blocks it attends token by token, and its tail row:
 *    128 weighted values plus the tail's maximum and sum.
 * 4. h3_sol_attention: attention over the routed blocks merged with the
 *    tail, reading and writing the tensors' own dtype.
 */
constant constexpr uint H3_SOL_TAIL = H3_SPARSE_HEAD + 2;

/* One element of an FP32, FP16 or BF16 tensor by element index. */
inline void h3_sol_store_value(device uchar *x, uint i, uint type,
                               float value) {
    if (type == 1)
        ((device half *)x)[i] = half(value);
    else if (type == 2)
        ((device ushort *)x)[i] = h3_f32_to_bf16(value);
    else
        ((device float *)x)[i] = value;
}

/* Two heads a threadgroup, a thread a dimension. p: tiles, heads, the
 * input type (0 FP32, 1 FP16, 2 BF16). */
kernel void h3_sol_pool(device const uchar *q [[buffer(0)]],
                        device const uchar *k [[buffer(1)]],
                        device const uchar *v [[buffer(2)]],
                        device const uint *starts [[buffer(3)]],
                        device const uint *lengths [[buffer(4)]],
                        device float *pooled_q [[buffer(5)]],
                        device float *pooled_k [[buffer(6)]],
                        device float *pooled_v [[buffer(7)]],
                        constant uint *p [[buffer(8)]],
                        uint g [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint tiles = p[0], heads = p[1];
    const uint tile = g % tiles, head = g / tiles * 2 + tid / H3_SPARSE_HEAD;
    const uint d = tid % H3_SPARSE_HEAD;
    if (head >= heads)
        return;
    const uint start = starts[tile], rows = lengths[tile];
    float queries = 0, keys = 0, values = 0;
    for (uint r = 0; r < rows; ++r) {
        const uint i = ((start + r) * heads + head) * H3_SPARSE_HEAD + d;
        queries += h3_veda_load_value(q, i, p[2]);
        keys += h3_veda_load_value(k, i, p[2]);
        values += h3_veda_load_value(v, i, p[2]);
    }
    const uint o = (head * tiles + tile) * H3_SPARSE_HEAD + d;
    pooled_q[o] = queries / rows;
    pooled_k[o] = keys / rows;
    pooled_v[o] = values;
}

kernel void h3_sol_center_keys(device float *pooled_k [[buffer(0)]],
                               device float *key_mean [[buffer(1)]],
                               device float *key_variance [[buffer(2)]],
                               constant uint *p [[buffer(3)]],
                               uint g [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint tiles = p[0], heads = p[1];
    const uint head = g * 2 + tid / H3_SPARSE_HEAD, d = tid % H3_SPARSE_HEAD;
    if (head >= heads)
        return;
    device float *keys = pooled_k + head * tiles * H3_SPARSE_HEAD + d;
    float sum = 0;
    for (uint t = 0; t < tiles; ++t)
        sum += keys[t * H3_SPARSE_HEAD];
    const float mean = sum / tiles;
    float squares = 0;
    for (uint t = 0; t < tiles; ++t) {
        const float centered = keys[t * H3_SPARSE_HEAD] - mean;
        keys[t * H3_SPARSE_HEAD] = centered;
        squares += centered * centered;
    }
    key_mean[head * H3_SPARSE_HEAD + d] = mean;
    key_variance[head * H3_SPARSE_HEAD + d] = squares / tiles;
}

/* Σ weights[t] · values[t] for this thread's dimension, the two halves of
 * the threadgroup taking every other block. The first half answers. */
inline float h3_sol_weighted_values(threadgroup const float *weights,
                                    device const float *values, uint tiles,
                                    threadgroup float *halves, uint tid) {
    const uint d = tid % H3_SPARSE_HEAD;
    float sum = 0;
    for (uint t = tid / H3_SPARSE_HEAD; t < tiles; t += 2)
        sum += weights[t] * values[t * H3_SPARSE_HEAD + d];
    if (tid >= H3_SPARSE_HEAD)
        halves[d] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum + halves[d];
}

/* A threadgroup a query block of one head. The scores are in log2 units.
 * p: tiles, heads, tau and the scale in log2 units (bits), then the sinks'
 * key and query block ranges. */
kernel void h3_sol_route(
    device const float *pooled_q [[buffer(0)]],
    device const float *pooled_k [[buffer(1)]],
    device const float *pooled_v [[buffer(2)]],
    device const float *key_variance [[buffer(3)]],
    device const uint *lengths [[buffer(4)]], device ushort *routes [[buffer(5)]],
    device uint *counts [[buffer(6)]], device float *tails [[buffer(7)]],
    device atomic_uint *routed [[buffer(8)]], constant uint *p [[buffer(9)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[H3_SPARSE_MAX_TILES];
    threadgroup bool exact[H3_SPARSE_MAX_TILES];
    threadgroup float centroid[H3_SPARSE_HEAD], halves[H3_SPARSE_HEAD],
        scratch[8];
    const uint tiles = p[0];
    const float tau = as_type<float>(p[2]),
                log2_scale = as_type<float>(p[3]);
    const uint query = g % tiles, head = g / tiles, row = g;
    const bool dense_query = query >= p[6] && query < p[7];

    float spread = 0;
    if (tid < H3_SPARSE_HEAD) {
        const float c = pooled_q[row * H3_SPARSE_HEAD + tid];
        centroid[tid] = c;
        spread = c * c * key_variance[head * H3_SPARSE_HEAD + tid];
    }
    spread = h3_veda_group_reduce<false>(spread, scratch, simd, lane);
    const float threshold = tau * sqrt(spread * log2_scale * log2_scale +
                                       1e-6f);
    h3_veda_pooled_scores(centroid,
                          pooled_k + head * tiles * H3_SPARSE_HEAD, tiles,
                          log2_scale, scores, simd, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maximum = -FLT_MAX;
    for (uint t = tid; t < tiles; t += 256) {
        const bool flag = dense_query || scores[t] > threshold ||
                          max(query, t) - min(query, t) <= 1 ||
                          (t >= p[4] && t < p[5]);
        exact[t] = flag;
        if (!flag)
            maximum = max(maximum, scores[t]);
    }
    maximum = h3_veda_group_reduce<true>(maximum, scratch, simd, lane);
    float sum = 0;
    for (uint t = tid; t < tiles; t += 256) {
        const float weight = exact[t] ? 0.0f : exp2(scores[t] - maximum);
        scores[t] = weight;
        sum += weight * lengths[t];
    }
    sum = h3_veda_group_reduce<false>(sum, scratch, simd, lane);

    const float tail = h3_sol_weighted_values(
        scores, pooled_v + head * tiles * H3_SPARSE_HEAD, tiles, halves, tid);
    device float *out = tails + row * H3_SOL_TAIL;
    if (tid < H3_SPARSE_HEAD)
        out[tid] = tail;
    if (tid == 0) {
        out[H3_SPARSE_HEAD] = maximum;
        out[H3_SPARSE_HEAD + 1] = sum;
    }

    if (simd == 0) {
        device ushort *route = routes + row * tiles;
        uint count = 0;
        for (uint first = 0; first < tiles; first += 32) {
            const uint t = first + lane;
            const uint flag = t < tiles && exact[t];
            const uint before = simd_prefix_exclusive_sum(flag);
            if (flag)
                route[count + before] = ushort(t);
            count += simd_sum(flag);
        }
        if (lane == 0) {
            counts[row] = count;
            /* One counter per head: a head's routes over a whole render
             * stay far below 2^32 even at the largest geometries. */
            atomic_fetch_add_explicit(routed + head, count,
                                      memory_order_relaxed);
        }
    }
}

/* The Sol-Attn attention in FP32 arithmetic over the tensors' own dtype:
 * eight queries of one block share each key block, a SIMD group a query,
 * as h3_attention_sparse_128 does, with the scores against the centered
 * keys and the merge with the query block's pooled tail. p: tiles, heads,
 * the scale in log2 units (bits), the input type (0 FP32, 1 FP16,
 * 2 BF16), the output type. */
kernel void h3_sol_attention(
    device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
    device const uchar *v [[buffer(2)]], device uchar *o [[buffer(3)]],
    device const uint *starts [[buffer(4)]],
    device const uint *lengths [[buffer(5)]],
    device const ushort *routes [[buffer(6)]],
    device const uint *counts [[buffer(7)]],
    device const float *tails [[buffer(8)]],
    device const float *key_mean [[buffer(9)]], constant uint *p [[buffer(10)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint TILE = 16, D = H3_SPARSE_HEAD, PARTS = D / 32;
    threadgroup float keys[TILE * D], values[TILE * D];
    const uint tiles = p[0], heads = p[1];
    const float scale_log2 = as_type<float>(p[2]);
    const uint head = g / (tiles * 8), tile = g / 8 % tiles,
               row = head * tiles + tile;
    const uint r = g % 8 * 8 + simd, token = starts[tile] + r;
    const bool live = r < lengths[tile];

    float query[PARTS], acc[PARTS], offset = 0;
    for (uint c = 0; c < PARTS; ++c) {
        query[c] = live
                       ? h3_veda_load_value(
                             q, (token * heads + head) * D + lane + c * 32,
                             p[3])
                       : 0;
        acc[c] = 0;
        offset += query[c] * key_mean[head * D + lane + c * 32];
    }
    offset = simd_sum(offset) * scale_log2;

    float maximum = -INFINITY, total = 0;
    device const ushort *route = routes + row * tiles;
    for (uint entry = 0; entry < counts[row]; ++entry) {
        const uint first = starts[route[entry]], rows = lengths[route[entry]];
        for (uint base = 0; base < rows; base += TILE) {
            const uint length = min(TILE, rows - base);
            for (uint i = tid; i < length * D; i += 256) {
                const uint at =
                    ((first + base + i / D) * heads + head) * D + i % D;
                keys[i] = h3_veda_load_value(k, at, p[3]);
                values[i] = h3_veda_load_value(v, at, p[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (live) {
                for (uint t = 0; t < length; ++t) {
                    float dot = 0;
                    for (uint c = 0; c < PARTS; ++c)
                        dot += query[c] * keys[t * D + lane + c * 32];
                    const float score =
                        simd_sum(dot) * scale_log2 - offset;
                    const float next = max(maximum, score),
                              correction = exp2(maximum - next);
                    const float probability = exp2(score - next);
                    for (uint c = 0; c < PARTS; ++c)
                        acc[c] = acc[c] * correction +
                                 probability * values[t * D + lane + c * 32];
                    total = total * correction + probability;
                    maximum = next;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (!live)
        return;

    device const float *tail = tails + row * H3_SOL_TAIL;
    for (uint c = 0; c < PARTS; ++c) {
        const uint d = lane + c * 32, i = (token * heads + head) * D + d;
        const float merged = max(maximum, tail[H3_SPARSE_HEAD]);
        const float routed = exp2(maximum - merged),
                  pooled = exp2(tail[H3_SPARSE_HEAD] - merged);
        h3_sol_store_value(
            o, i, p[4],
            (acc[c] * routed + tail[d] * pooled) /
                (total * routed + tail[H3_SPARSE_HEAD + 1] * pooled));
    }
}

#ifdef H3_METAL_HAS_TENSOR
/*
 * h3_attention_sparse_128 on the matrix units, after mmh3's
 * mpp_sparse_attention_128 (arXiv 2605.30325 port): each SIMD group owns
 * 16 query rows of a query tile of at most 64 and keeps their scores,
 * softmax and output in its registers as 16 x 16 fragments of the matrix
 * units' cooperative tensors, so no threadgroup memory or barrier is needed
 * beyond the mem_none lockstep below. A threadgroup of four SIMD groups
 * takes one (head, query tile). Products take FP16 queries, keys and values
 * with FP32 accumulation; the scores stay FP32 into the product with the
 * values. The scores are in log2 units.
 *
 * h3c enables TensorOps only on M5 GPUs with the Neural Accelerators, so
 * the fragment layout is the plain one (mmh3's FRAGMENT_PAIRS = 0): a lane
 * holds rows r and r + 8 and columns c to c + 3 of a fragment, and the lanes
 * that hold a row differ in bits 0 and 3. The Veda path has no Sol-Attn
 * tails, no key centering and no gate, which drops mmh3's offset, seen and
 * tail machinery; every key a route holds takes part.
 *
 * q, k and v are the gathered FP16 copies, [token, head, 128] per head
 * group; o is the FP32 attended output in the same order. p: tiles (the
 * 64-row halves), heads (the group's members), the scale in log2 units.
 */
constant constexpr uint H3_VEDA_FRAGMENT = 16,
                      H3_VEDA_ATTENTION_KEYS = 32;

using h3_veda_fragment_half = vec<half, 8>;
using h3_veda_fragment_float = vec<float, 8>;

/* The column c and first row r of a lane's elements in a fragment. */
inline short2 h3_veda_fragment_coord(ushort lane) {
    const short row = (short)(((lane & 16) >> 2) | ((lane >> 1) & 3));
    return short2{(short)((lane & 1) * 4 + ((lane >> 3) & 1) * 8), row};
}

/* A fragment of `src`, rows `stride` apart: with CHECK, only its first
 * `rows` rows and `depth` columns are read and the rest are zero; a whole
 * block skips the checks, which slow the attention down markedly. A lane's
 * columns are offsets from one address, so the consecutive ones are read
 * together. */
template <bool CHECK, typename U, typename T>
vec<U, 8> h3_veda_load_block(device const T *src, int stride, int rows,
                             int depth, short2 at) {
    vec<U, 8> out;
#pragma unroll
    for (short i = 0; i < 2; ++i) {
        const int r = at.y + i * 8;
#pragma unroll
        for (short j = 0; j < 4; ++j) {
            const bool inside = !CHECK || (r < rows && at.x + j < depth);
            out[i * 4 + j] =
                inside ? U(src[r * stride + at.x + j]) : U(0);
        }
    }
    return out;
}

/* h3_veda_load_block of all of a fragment's columns. */
template <bool CHECK, typename T = half>
vec<T, 8> h3_veda_load_fragment(device const T *src, int stride, int rows,
                                short2 at) {
    return h3_veda_load_block<CHECK, T, T>(src, stride, rows,
                                           (int)H3_VEDA_FRAGMENT, at);
}

/* Which fragment of a 16 x 32 tensor, and which of its elements, is the
 * tensor's element i. */
constexpr short h3_veda_fragment_of(short i) { return i >> 3; }
constexpr short h3_veda_element_of(short i) { return i & 7; }

/* c (16 x 32, two fragments) += a (16 x 16) . b (16 x 32, two fragments),
 * with b transposed when TRANSPOSE: then its fragments are its rows 0 to 15
 * and 16 to 31 as stored. The references carry no address-space qualifier:
 * this toolchain will not deduce one against a struct member, and inside a
 * kernel it is the thread space either way. */
template <bool TRANSPOSE, typename A, typename B = half, typename C = float>
inline void h3_veda_multiply_fragments(vec<C, 8> &c0, vec<C, 8> &c1,
                                       vec<A, 8> const &a,
                                       vec<B, 8> const &b0,
                                       vec<B, 8> const &b1) {
    constexpr auto desc = matmul2d_descriptor(
        (int)H3_VEDA_FRAGMENT, (int)(2 * H3_VEDA_FRAGMENT),
        (int)H3_VEDA_FRAGMENT, false, TRANSPOSE, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<A, B, C>();
    auto right = op.template get_right_input_cooperative_tensor<A, B, C>();
    auto out = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(left)>,
        remove_addrspace_t<decltype(right)>, C>();
#pragma unroll
    for (short i = 0; i < 8; ++i)
        left[i] = a[i];
#pragma unroll
    for (short i = 0; i < 16; ++i) {
        const short e = h3_veda_element_of(i);
        right[i] = h3_veda_fragment_of(i) ? b1[e] : b0[e];
        out[i] = h3_veda_fragment_of(i) ? c1[e] : c0[e];
    }
    op.run(left, right, out);
#pragma unroll
    for (short i = 0; i < 16; ++i) {
        if (h3_veda_fragment_of(i))
            c1[h3_veda_element_of(i)] = out[i];
        else
            c0[h3_veda_element_of(i)] = out[i];
    }
}

/* The running softmax of a SIMD group's 16 query rows over the keys seen
 * so far: its output before the division, and each of the lane's two rows'
 * reference and total. */
struct h3_veda_attention_state {
    h3_veda_fragment_float out[H3_SPARSE_HEAD / H3_VEDA_FRAGMENT];
    float reference[2], total[2];

    h3_veda_attention_state() {
        reference[0] = -INFINITY;
        reference[1] = -INFINITY;
        total[0] = 0;
        total[1] = 0;
#pragma unroll
        for (uint f = 0; f < H3_SPARSE_HEAD / H3_VEDA_FRAGMENT; ++f)
            out[f] = 0;
    }

    /* Takes in a block of up to H3_VEDA_ATTENTION_KEYS keys, which
     * `queries` and `keys` score against the group's rows, `rows` of them
     * real. `values` point at the block's first, rows `stride` apart, and
     * `length` of them are real. */
    template <bool CHECK>
    void attend(device const half *queries, int stride,
                device const half *keys, int rows,
                device const half *values, int length, float scale_log2,
                short2 at) {
        constexpr uint PARTS = H3_SPARSE_HEAD / H3_VEDA_FRAGMENT;
        /* The SIMD groups take each block together, so that its keys and
         * values are read into the cache once for all four. */
        threadgroup_barrier(mem_flags::mem_none);
        h3_veda_fragment_float s[2] = {0, 0};
#pragma unroll
        for (uint part = 0; part < PARTS; ++part) {
            const h3_veda_fragment_half a = h3_veda_load_fragment<CHECK>(
                queries + part * H3_VEDA_FRAGMENT, stride, rows, at);
            const h3_veda_fragment_half b0 = h3_veda_load_fragment<CHECK>(
                keys + part * H3_VEDA_FRAGMENT, stride, length, at);
            const h3_veda_fragment_half b1 = h3_veda_load_fragment<CHECK>(
                keys + H3_VEDA_FRAGMENT * stride +
                    part * H3_VEDA_FRAGMENT,
                stride, length - (int)H3_VEDA_FRAGMENT, at);
            h3_veda_multiply_fragments<true>(s[0], s[1], a, b0, b1);
        }

        float maximum[2];
#pragma unroll
        for (uint i = 0; i < 2; ++i) {
            maximum[i] = reference[i];
#pragma unroll
            for (uint f = 0; f < 2; ++f) {
#pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const int key =
                        (int)(f * H3_VEDA_FRAGMENT + at.x + j);
                    const float x =
                        key < length ? s[f][i * 4 + j] * scale_log2
                                     : -INFINITY;
                    s[f][i * 4 + j] = x;
                    maximum[i] = max(maximum[i], x);
                }
            }
            maximum[i] = max(maximum[i], simd_shuffle_xor(maximum[i], 1));
            maximum[i] = max(maximum[i], simd_shuffle_xor(maximum[i], 8));
        }
#pragma unroll
        for (uint i = 0; i < 2; ++i) {
            /* A row with no key seen yet takes nothing from this block. */
            const float shift =
                maximum[i] == -INFINITY ? 0.0f : maximum[i];
            const float correction =
                reference[i] == -INFINITY ? 0.0f
                                          : exp2(reference[i] - shift);
            float sum = 0;
#pragma unroll
            for (uint f = 0; f < 2; ++f) {
#pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const float x = exp2(s[f][i * 4 + j] - shift);
                    s[f][i * 4 + j] = x;
                    sum += x;
                }
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);
            total[i] = total[i] * correction + sum;
            reference[i] = maximum[i];
#pragma unroll
            for (uint f = 0; f < PARTS; ++f)
#pragma unroll
                for (uint j = 0; j < 4; ++j)
                    out[f][i * 4 + j] *= correction;
        }

#pragma unroll
        for (uint part = 0; part < PARTS; part += 2) {
#pragma unroll
            for (uint half_block = 0; half_block < 2; ++half_block) {
                device const half *rows_of =
                    values + half_block * H3_VEDA_FRAGMENT * stride;
                const int left =
                    length - (int)(half_block * H3_VEDA_FRAGMENT);
                const h3_veda_fragment_half b0 = h3_veda_load_fragment<CHECK>(
                    rows_of + part * H3_VEDA_FRAGMENT, stride, left, at);
                const h3_veda_fragment_half b1 = h3_veda_load_fragment<CHECK>(
                    rows_of + (part + 1) * H3_VEDA_FRAGMENT, stride, left,
                    at);
                h3_veda_multiply_fragments<false>(out[part], out[part + 1],
                                                  s[half_block], b0, b1);
            }
        }
    }
};

[[kernel]] void h3_attention_sparse_128_mpp(
    device const half *q [[buffer(0)]], device const half *k [[buffer(1)]],
    device const half *v [[buffer(2)]], device float *o [[buffer(3)]],
    device const uint *starts [[buffer(4)]],
    device const uint *lengths [[buffer(5)]],
    device const ushort *routes [[buffer(6)]],
    device const uint *counts [[buffer(7)]], constant uint *p [[buffer(8)]],
    uint g [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint tiles = p[0], heads = p[1];
    const float scale_log2 = as_type<float>(p[2]);
    const uint tile = g % tiles, head = g / tiles;
    const int first = (int)starts[tile] + (int)simd * (int)H3_VEDA_FRAGMENT;
    const int mine = (int)lengths[tile] -
                     (int)simd * (int)H3_VEDA_FRAGMENT;
    const short2 at = h3_veda_fragment_coord((ushort)lane);
    const int stride = (int)heads * H3_SPARSE_HEAD;
    device const half *queries =
        q + ((uint)first * heads + head) * H3_SPARSE_HEAD;

    h3_veda_attention_state state;
    device const ushort *route = routes + (size_t)g * tiles;
    for (uint entry = 0; entry < counts[g]; ++entry) {
        const uint base = starts[route[entry]],
                   rows = lengths[route[entry]];
        for (uint block = 0; block < rows;
             block += H3_VEDA_ATTENTION_KEYS) {
            device const half *keys =
                k + ((base + block) * heads + head) * H3_SPARSE_HEAD;
            device const half *values =
                v + ((base + block) * heads + head) * H3_SPARSE_HEAD;
            const int length =
                (int)min((uint)H3_VEDA_ATTENTION_KEYS, rows - block);
            if (length == (int)H3_VEDA_ATTENTION_KEYS &&
                mine >= (int)H3_VEDA_FRAGMENT)
                state.attend<false>(queries, stride, keys, mine, values,
                                    length, scale_log2, at);
            else
                state.attend<true>(queries, stride, keys, mine, values,
                                   length, scale_log2, at);
        }
    }

#pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const int r = at.y + (int)i * 8;
        if (r >= mine)
            continue;
#pragma unroll
        for (uint f = 0; f < H3_SPARSE_HEAD / H3_VEDA_FRAGMENT; ++f)
#pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint d = f * H3_VEDA_FRAGMENT + at.x + j;
                o[((uint)first + r) * heads * H3_SPARSE_HEAD +
                  head * H3_SPARSE_HEAD + d] =
                    state.out[f][i * 4 + j] / state.total[i];
            }
    }
}
#endif
