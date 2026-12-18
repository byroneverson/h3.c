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

