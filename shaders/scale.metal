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

// Package B1 (bf16 reference-VAE encoder): bf16-emu twin of the scaled
// add. bf16 I/O widened to f32 by the exact bit shift; the scale-multiply
// and add stay f32 (the scales are f32 args); the store narrows RN-even.
kernel void h3_add_scaled_bf16_emu(device const ushort *left [[buffer(0)]],
                                   device const ushort *right [[buffer(1)]],
                                   device ushort *output [[buffer(2)]],
                                   constant add_scaled_args &args [[buffer(3)]],
                                   uint index [[thread_position_in_grid]]) {
    if (index < args.elements)
        output[index] = h3_f32_to_bf16(
            h3_bf16_to_f32(left[index]) * args.left_scale +
            h3_bf16_to_f32(right[index]) * args.right_scale);
}

// Package B4 (native bf16 encoder, family 9+): bfloat twin of the scaled
// add. bfloat I/O with hardware conversions; the scale-multiply and add
// stay f32 (the scales are f32 args) — only the conversion idiom changes
// (docs/bf16-native.md rule 1). Not source-gated; the apple9
// registration gate keeps family 7-8 on the emu twin. Bit-exact vs the
// emu twin by construction (hardware bfloat conversions are
// bit-compatible with the ushort RNE helpers for finite values).
kernel void h3_add_scaled_bf16(device const bfloat *left [[buffer(0)]],
                               device const bfloat *right [[buffer(1)]],
                               device bfloat *output [[buffer(2)]],
                               constant add_scaled_args &args [[buffer(3)]],
                               uint index [[thread_position_in_grid]]) {
    if (index < args.elements)
        output[index] = bfloat(
            float(left[index]) * args.left_scale +
            float(right[index]) * args.right_scale);
}

/* Package 4 (bf16 decoder route): bf16-emu twin of h3_scale_add_f32 —
 * output = residual + branch * scale[column], the per-column scaled
 * residual add the video-VAE decoder runs twice per transformer block
 * (distinct from add_scaled, which takes two scalar scales). ushort I/O
 * widened to f32 by the exact bit shift; the scale-multiply and add stay
 * f32; the store narrows RN-even. */
kernel void h3_scale_add_bf16_emu(device const ushort *residual [[buffer(0)]],
                                  device const ushort *branch [[buffer(1)]],
                                  device const ushort *scale [[buffer(2)]],
                                  device ushort *output [[buffer(3)]],
                                  constant scale_add_args &args [[buffer(4)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint index = row * args.width + column;
    output[index] = h3_f32_to_bf16(
        h3_bf16_to_f32(residual[index]) +
        h3_bf16_to_f32(branch[index]) * h3_bf16_to_f32(scale[column]));
}

/* Package 4 (bf16 decoder route, family 9+): native bfloat twin of the
 * scaled residual add — bfloat I/O with hardware conversions; the
 * scale-multiply and add stay f32. Not source-gated; the apple9
 * registration gate keeps family 7-8 on the emu twin. Bit-exact vs the
 * emu twin by construction (hardware bfloat conversions are
 * bit-compatible with the ushort RNE helpers for finite values). */
kernel void h3_scale_add_bf16(device const bfloat *residual [[buffer(0)]],
                              device const bfloat *branch [[buffer(1)]],
                              device const bfloat *scale [[buffer(2)]],
                              device bfloat *output [[buffer(3)]],
                              constant scale_add_args &args [[buffer(4)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint row = gid.y;
    if (row >= args.rows || column >= args.width) return;
    uint index = row * args.width + column;
    output[index] = bfloat(
        float(residual[index]) +
        float(branch[index]) * float(scale[column]));
}

