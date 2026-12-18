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

