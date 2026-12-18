/*
 * Sol-Attn (arXiv 2607.24027, port of mmh3's sparse kernels; see
 * h3_sol.h): the packed sequence is cut into uniform blocks of 64
 * consecutive tokens, so the routing runs on the packed order itself — no
 * gather and no head groups, unlike Veda:
 *
 * 1. h3_sol_pool: per head and block, the mean query, the mean key and the
 *    summed value.
 * 2. h3_sol_center_keys: per head, the mean and variance of the block
 *    keys, which centers the pooled keys in place.
 * 3. h3_sol_route: per head and query block, the pooled scores against
 *    every block, the blocks it attends token by token, and its tail row:
 *    128 weighted values plus the tail's maximum and sum.
 * 4. h3_sol_attention: attention over the routed blocks merged with the
 *    tail, reading and writing the tensors' own dtype.
 */
constant constexpr uint H3_SOL_TAIL = H3_SPARSE_HEAD + 2;

/* One element of an FP32, FP16 or BF16 tensor by element index. */
inline void h3_sol_store_value(device uchar *x, uint i, uint type,
                               float value) {
    if (type == 1)
        ((device half *)x)[i] = half(value);
    else if (type == 2)
        ((device ushort *)x)[i] = h3_f32_to_bf16(value);
    else
        ((device float *)x)[i] = value;
}

/* Two heads a threadgroup, a thread a dimension. p: tiles, heads, the
 * input type (0 FP32, 1 FP16, 2 BF16). */
kernel void h3_sol_pool(device const uchar *q [[buffer(0)]],
                        device const uchar *k [[buffer(1)]],
                        device const uchar *v [[buffer(2)]],
                        device const uint *starts [[buffer(3)]],
                        device const uint *lengths [[buffer(4)]],
                        device float *pooled_q [[buffer(5)]],
                        device float *pooled_k [[buffer(6)]],
                        device float *pooled_v [[buffer(7)]],
                        constant uint *p [[buffer(8)]],
                        uint g [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint tiles = p[0], heads = p[1];
    const uint tile = g % tiles, head = g / tiles * 2 + tid / H3_SPARSE_HEAD;
    const uint d = tid % H3_SPARSE_HEAD;
    if (head >= heads)
        return;
    const uint start = starts[tile], rows = lengths[tile];
    float queries = 0, keys = 0, values = 0;
    for (uint r = 0; r < rows; ++r) {
        const uint i = ((start + r) * heads + head) * H3_SPARSE_HEAD + d;
        queries += h3_veda_load_value(q, i, p[2]);
        keys += h3_veda_load_value(k, i, p[2]);
        values += h3_veda_load_value(v, i, p[2]);
    }
    const uint o = (head * tiles + tile) * H3_SPARSE_HEAD + d;
    pooled_q[o] = queries / rows;
    pooled_k[o] = keys / rows;
    pooled_v[o] = values;
}

kernel void h3_sol_center_keys(device float *pooled_k [[buffer(0)]],
                               device float *key_mean [[buffer(1)]],
                               device float *key_variance [[buffer(2)]],
                               constant uint *p [[buffer(3)]],
                               uint g [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint tiles = p[0], heads = p[1];
    const uint head = g * 2 + tid / H3_SPARSE_HEAD, d = tid % H3_SPARSE_HEAD;
    if (head >= heads)
        return;
    device float *keys = pooled_k + head * tiles * H3_SPARSE_HEAD + d;
    float sum = 0;
    for (uint t = 0; t < tiles; ++t)
        sum += keys[t * H3_SPARSE_HEAD];
    const float mean = sum / tiles;
    float squares = 0;
    for (uint t = 0; t < tiles; ++t) {
        const float centered = keys[t * H3_SPARSE_HEAD] - mean;
        keys[t * H3_SPARSE_HEAD] = centered;
        squares += centered * centered;
    }
    key_mean[head * H3_SPARSE_HEAD + d] = mean;
    key_variance[head * H3_SPARSE_HEAD + d] = squares / tiles;
}

/* Σ weights[t] · values[t] for this thread's dimension, the two halves of
 * the threadgroup taking every other block. The first half answers. */
inline float h3_sol_weighted_values(threadgroup const float *weights,
                                    device const float *values, uint tiles,
                                    threadgroup float *halves, uint tid) {
    const uint d = tid % H3_SPARSE_HEAD;
    float sum = 0;
    for (uint t = tid / H3_SPARSE_HEAD; t < tiles; t += 2)
        sum += weights[t] * values[t * H3_SPARSE_HEAD + d];
    if (tid >= H3_SPARSE_HEAD)
        halves[d] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum + halves[d];
}

/* A threadgroup a query block of one head. The scores are in log2 units.
 * p: tiles, heads, tau and the scale in log2 units (bits), then the sinks'
 * key and query block ranges. */
kernel void h3_sol_route(
    device const float *pooled_q [[buffer(0)]],
    device const float *pooled_k [[buffer(1)]],
    device const float *pooled_v [[buffer(2)]],
    device const float *key_variance [[buffer(3)]],
    device const uint *lengths [[buffer(4)]], device ushort *routes [[buffer(5)]],
    device uint *counts [[buffer(6)]], device float *tails [[buffer(7)]],
    device atomic_uint *routed [[buffer(8)]], constant uint *p [[buffer(9)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[H3_SPARSE_MAX_TILES];
    threadgroup bool exact[H3_SPARSE_MAX_TILES];
    threadgroup float centroid[H3_SPARSE_HEAD], halves[H3_SPARSE_HEAD],
        scratch[8];
    const uint tiles = p[0];
    const float tau = as_type<float>(p[2]),
                log2_scale = as_type<float>(p[3]);
    const uint query = g % tiles, head = g / tiles, row = g;
    const bool dense_query = query >= p[6] && query < p[7];

    float spread = 0;
    if (tid < H3_SPARSE_HEAD) {
        const float c = pooled_q[row * H3_SPARSE_HEAD + tid];
        centroid[tid] = c;
        spread = c * c * key_variance[head * H3_SPARSE_HEAD + tid];
    }
    spread = h3_veda_group_reduce<false>(spread, scratch, simd, lane);
    const float threshold = tau * sqrt(spread * log2_scale * log2_scale +
                                       1e-6f);
    h3_veda_pooled_scores(centroid,
                          pooled_k + head * tiles * H3_SPARSE_HEAD, tiles,
                          log2_scale, scores, simd, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maximum = -FLT_MAX;
    for (uint t = tid; t < tiles; t += 256) {
        const bool flag = dense_query || scores[t] > threshold ||
                          max(query, t) - min(query, t) <= 1 ||
                          (t >= p[4] && t < p[5]);
        exact[t] = flag;
        if (!flag)
            maximum = max(maximum, scores[t]);
    }
    maximum = h3_veda_group_reduce<true>(maximum, scratch, simd, lane);
    float sum = 0;
    for (uint t = tid; t < tiles; t += 256) {
        const float weight = exact[t] ? 0.0f : exp2(scores[t] - maximum);
        scores[t] = weight;
        sum += weight * lengths[t];
    }
    sum = h3_veda_group_reduce<false>(sum, scratch, simd, lane);

    const float tail = h3_sol_weighted_values(
        scores, pooled_v + head * tiles * H3_SPARSE_HEAD, tiles, halves, tid);
    device float *out = tails + row * H3_SOL_TAIL;
    if (tid < H3_SPARSE_HEAD)
        out[tid] = tail;
    if (tid == 0) {
        out[H3_SPARSE_HEAD] = maximum;
        out[H3_SPARSE_HEAD + 1] = sum;
    }

    if (simd == 0) {
        device ushort *route = routes + row * tiles;
        uint count = 0;
        for (uint first = 0; first < tiles; first += 32) {
            const uint t = first + lane;
            const uint flag = t < tiles && exact[t];
            const uint before = simd_prefix_exclusive_sum(flag);
            if (flag)
                route[count + before] = ushort(t);
            count += simd_sum(flag);
        }
        if (lane == 0) {
            counts[row] = count;
            /* One counter per head: a head's routes over a whole render
             * stay far below 2^32 even at the largest geometries. */
            atomic_fetch_add_explicit(routed + head, count,
                                      memory_order_relaxed);
        }
    }
}

/* The Sol-Attn attention in FP32 arithmetic over the tensors' own dtype:
 * eight queries of one block share each key block, a SIMD group a query,
 * as h3_attention_sparse_128 does, with the scores against the centered
 * keys and the merge with the query block's pooled tail. p: tiles, heads,
 * the scale in log2 units (bits), the input type (0 FP32, 1 FP16,
 * 2 BF16), the output type. */
kernel void h3_sol_attention(
    device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
    device const uchar *v [[buffer(2)]], device uchar *o [[buffer(3)]],
    device const uint *starts [[buffer(4)]],
    device const uint *lengths [[buffer(5)]],
    device const ushort *routes [[buffer(6)]],
    device const uint *counts [[buffer(7)]],
    device const float *tails [[buffer(8)]],
    device const float *key_mean [[buffer(9)]], constant uint *p [[buffer(10)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint TILE = 16, D = H3_SPARSE_HEAD, PARTS = D / 32;
    threadgroup float keys[TILE * D], values[TILE * D];
    const uint tiles = p[0], heads = p[1];
    const float scale_log2 = as_type<float>(p[2]);
    const uint head = g / (tiles * 8), tile = g / 8 % tiles,
               row = head * tiles + tile;
    const uint r = g % 8 * 8 + simd, token = starts[tile] + r;
    const bool live = r < lengths[tile];

    float query[PARTS], acc[PARTS], offset = 0;
    for (uint c = 0; c < PARTS; ++c) {
        query[c] = live
                       ? h3_veda_load_value(
                             q, (token * heads + head) * D + lane + c * 32,
                             p[3])
                       : 0;
        acc[c] = 0;
        offset += query[c] * key_mean[head * D + lane + c * 32];
    }
    offset = simd_sum(offset) * scale_log2;

    float maximum = -INFINITY, total = 0;
    device const ushort *route = routes + row * tiles;
    for (uint entry = 0; entry < counts[row]; ++entry) {
        const uint first = starts[route[entry]], rows = lengths[route[entry]];
        for (uint base = 0; base < rows; base += TILE) {
            const uint length = min(TILE, rows - base);
            for (uint i = tid; i < length * D; i += 256) {
                const uint at =
                    ((first + base + i / D) * heads + head) * D + i % D;
                keys[i] = h3_veda_load_value(k, at, p[3]);
                values[i] = h3_veda_load_value(v, at, p[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (live) {
                for (uint t = 0; t < length; ++t) {
                    float dot = 0;
                    for (uint c = 0; c < PARTS; ++c)
                        dot += query[c] * keys[t * D + lane + c * 32];
                    const float score =
                        simd_sum(dot) * scale_log2 - offset;
                    const float next = max(maximum, score),
                              correction = exp2(maximum - next);
                    const float probability = exp2(score - next);
                    for (uint c = 0; c < PARTS; ++c)
                        acc[c] = acc[c] * correction +
                                 probability * values[t * D + lane + c * 32];
                    total = total * correction + probability;
                    maximum = next;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (!live)
        return;

    device const float *tail = tails + row * H3_SOL_TAIL;
    for (uint c = 0; c < PARTS; ++c) {
        const uint d = lane + c * 32, i = (token * heads + head) * D + d;
        const float merged = max(maximum, tail[H3_SPARSE_HEAD]);
        const float routed = exp2(maximum - merged),
                  pooled = exp2(tail[H3_SPARSE_HEAD] - merged);
        h3_sol_store_value(
            o, i, p[4],
            (acc[c] * routed + tail[d] * pooled) /
                (total * routed + tail[H3_SPARSE_HEAD + 1] * pooled));
    }
}

