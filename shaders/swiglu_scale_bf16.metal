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

