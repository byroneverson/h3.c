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

