struct qkv_args {
    uint sequence;
    uint heads;
    uint head_dim;
    uint rope_half;
    uint grouped;
    float epsilon;
};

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

/* Package 4 (bf16 decoder route): bf16-emu twin of h3_video_qkv_rope_f32
 * — the fused per-head QK RMS-norm + RoPE rotate-half + qkv split the
 * video-VAE decoder runs once per transformer block. The rope tables stay
 * f32 (the rope_text convention: tables keep full precision; Q/K are
 * bfloat at the boundary). ushort qkv I/O widened to f32 by the exact
 * bit shift; the norm (fma accumulation, rsqrt) and the RoPE math stay
 * f32 in the same order as the f32 kernel; the stores narrow RN-even;
 * the value copy is a word-identical passthrough. */
kernel void h3_video_qkv_rope_bf16_emu(
                            device const ushort *qkv [[buffer(0)]],
                            device const float *rope_cos [[buffer(1)]],
                            device const float *rope_sin [[buffer(2)]],
                            device ushort *query [[buffer(3)]],
                            device ushort *key [[buffer(4)]],
                            device ushort *value [[buffer(5)]],
                            constant qkv_args &args [[buffer(6)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint dimension = gid.x;
    uint head = gid.y;
    uint row = gid.z;
    if (dimension >= args.head_dim || head >= args.heads || row >= args.sequence) return;
    uint base = (row * args.heads + head) * args.head_dim * 3;
    float q_sum = 0.0f, k_sum = 0.0f;
    for (uint d = 0; d < args.head_dim; d++) {
        float q = h3_bf16_to_f32(qkv[base + d]);
        float k = h3_bf16_to_f32(qkv[base + args.head_dim + d]);
        q_sum = fma(q, q, q_sum);
        k_sum = fma(k, k, k_sum);
    }
    float qi = rsqrt(q_sum / float(args.head_dim) + args.epsilon);
    float ki = rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    float q0 = h3_bf16_to_f32(qkv[base + dimension]) * qi;
    float k0 = h3_bf16_to_f32(qkv[base + args.head_dim + dimension]) * ki;
    if (dimension < args.rope_half) {
        uint pair = dimension + args.rope_half;
        float q1 = h3_bf16_to_f32(qkv[base + pair]) * qi;
        float k1 = h3_bf16_to_f32(qkv[base + args.head_dim + pair]) * ki;
        float c = rope_cos[row * args.rope_half + dimension];
        float s = rope_sin[row * args.rope_half + dimension];
        q0 = q0 * c - q1 * s;
        k0 = k0 * c - k1 * s;
    } else if (dimension < args.rope_half * 2) {
        uint pair = dimension - args.rope_half;
        float q1 = h3_bf16_to_f32(qkv[base + pair]) * qi;
        float k1 = h3_bf16_to_f32(qkv[base + args.head_dim + pair]) * ki;
        float c = rope_cos[row * args.rope_half + pair];
        float s = rope_sin[row * args.rope_half + pair];
        q0 = q0 * c + q1 * s;
        k0 = k0 * c + k1 * s;
    }
    uint output_index = (row * args.heads + head) * args.head_dim + dimension;
    query[output_index] = h3_f32_to_bf16(q0);
    key[output_index] = h3_f32_to_bf16(k0);
    value[output_index] = qkv[base + args.head_dim * 2 + dimension];
}

/* Package 4 (bf16 decoder route, family 9+): native bfloat twin —
 * bfloat I/O with hardware conversions; the norm and RoPE math stay f32
 * in the same order, the value copy is word-identical. Not source-gated;
 * the apple9 registration gate keeps family 7-8 on the emu twin.
 * Bit-exact vs the emu twin by construction (hardware bfloat
 * conversions are bit-compatible with the ushort RNE helpers for finite
 * values). */
kernel void h3_video_qkv_rope_bf16(
                            device const bfloat *qkv [[buffer(0)]],
                            device const float *rope_cos [[buffer(1)]],
                            device const float *rope_sin [[buffer(2)]],
                            device bfloat *query [[buffer(3)]],
                            device bfloat *key [[buffer(4)]],
                            device bfloat *value [[buffer(5)]],
                            constant qkv_args &args [[buffer(6)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint dimension = gid.x;
    uint head = gid.y;
    uint row = gid.z;
    if (dimension >= args.head_dim || head >= args.heads || row >= args.sequence) return;
    uint base = (row * args.heads + head) * args.head_dim * 3;
    float q_sum = 0.0f, k_sum = 0.0f;
    for (uint d = 0; d < args.head_dim; d++) {
        float q = float(qkv[base + d]);
        float k = float(qkv[base + args.head_dim + d]);
        q_sum = fma(q, q, q_sum);
        k_sum = fma(k, k, k_sum);
    }
    float qi = rsqrt(q_sum / float(args.head_dim) + args.epsilon);
    float ki = rsqrt(k_sum / float(args.head_dim) + args.epsilon);
    float q0 = float(qkv[base + dimension]) * qi;
    float k0 = float(qkv[base + args.head_dim + dimension]) * ki;
    if (dimension < args.rope_half) {
        uint pair = dimension + args.rope_half;
        float q1 = float(qkv[base + pair]) * qi;
        float k1 = float(qkv[base + args.head_dim + pair]) * ki;
        float c = rope_cos[row * args.rope_half + dimension];
        float s = rope_sin[row * args.rope_half + dimension];
        q0 = q0 * c - q1 * s;
        k0 = k0 * c - k1 * s;
    } else if (dimension < args.rope_half * 2) {
        uint pair = dimension - args.rope_half;
        float q1 = float(qkv[base + pair]) * qi;
        float k1 = float(qkv[base + args.head_dim + pair]) * ki;
        float c = rope_cos[row * args.rope_half + pair];
        float s = rope_sin[row * args.rope_half + pair];
        q0 = q0 * c + q1 * s;
        k0 = k0 * c + k1 * s;
    }
    uint output_index = (row * args.heads + head) * args.head_dim + dimension;
    query[output_index] = bfloat(q0);
    key[output_index] = bfloat(k0);
    value[output_index] = qkv[base + args.head_dim * 2 + dimension];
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

