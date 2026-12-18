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

