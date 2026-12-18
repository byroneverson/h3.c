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

//
// interpolate: the graph's bilinear resize (centerResult:NO,
// alignCorners:NO), which — measured against MPSGraph on a ramp — maps
// output pixel dst to input coordinate dst * (in / out), clamped to
// the input; there is no half-pixel center despite the usual
// convention. One output element per thread, f32 weights. Identity
// geometry stays bit-exact (scale 1 gives integer coordinates and
// zero weights).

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

