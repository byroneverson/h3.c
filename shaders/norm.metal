struct norm_args {
    uint rows;
    uint width;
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

