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

