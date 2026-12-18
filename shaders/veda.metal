/* ------------------------------------------------------------------ */
/* Veda learned sparse attention (ported from mmh3's ops.metal; see
 * h3_veda.h and docs/veda-sparse-attention.md). Each group of a layer's
 * heads that shares a tile shape attends over a copy of their rows in the
 * shape's tile order, every tile of 128 consecutive and cut into two tiles
 * of at most 64 for the attention:
 *
 * 1. h3_veda_gather: a group's rows in tile order; h3_veda_scatter its
 *    output back in the packed order after the attention.
 * 2. h3_veda_pool: per head and video tile, the mean, maximum and minimum
 *    of the queries and of the keys.
 * 3. h3_veda_project: the predictor's view of a tile, pooled . P + mean,
 *    with P the FP8 projection of the layer and head times its scale,
 *    rounded to BF16 as the predictor runs it.
 * 4. h3_veda_select: per head and query tile of 128, the scores against
 *    every video tile and the tiles of 64 it attends as routes for
 *    h3_attention_sparse_128, the same for the two halves of the tile.
 */

constant constexpr uint H3_SPARSE_HEAD = 128;
constant constexpr uint H3_SPARSE_MAX_TILES = 4096;
constant constexpr uint H3_VEDA_POOLED = 3 * H3_SPARSE_HEAD;
/* Video tiles one threadgroup of h3_veda_project projects, sharing P. */
constant constexpr uint H3_VEDA_PROJECT_TILES = 8;

/* A value of an FP32, FP16 or BF16 tensor by element index. */
inline float h3_veda_load_value(device const uchar *x, uint i, uint type) {
    if (type == 0)
        return ((device const float *)x)[i];
    if (type == 1)
        return float(((device const half *)x)[i]);
    return h3_bf16_to_f32(((device const ushort *)x)[i]);
}

/* One element of an FP32 or FP16 tensor by element index; the gather's
 * output type, 0 FP32 or 1 FP16 for the matrix-unit attention's copies. */
inline void h3_veda_store_value(device uchar *x, uint i, uint type,
                                float value) {
    if (type == 1)
        ((device half *)x)[i] = half(value);
    else
        ((device float *)x)[i] = value;
}

/* The sum or the maximum over a threadgroup of eight SIMD groups. */
template <bool MAXIMUM>
float h3_veda_group_reduce(float value, threadgroup float *scratch, uint simd,
                           uint lane) {
    value = MAXIMUM ? simd_max(value) : simd_sum(value);
    if (lane == 0)
        scratch[simd] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float result = scratch[0];
    for (uint i = 1; i < 8; ++i)
        result = MAXIMUM ? max(result, scratch[i]) : result + scratch[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

/* scores[t] = (query . pooled[t]) * scale for every tile, a SIMD group a
 * tile at a time. */
inline void h3_veda_pooled_scores(threadgroup const float *query,
                                  device const float *pooled, uint tiles,
                                  float scale, threadgroup float *scores,
                                  uint simd, uint lane) {
    for (uint t = simd; t < tiles; t += 8) {
        device const float *row = pooled + t * H3_SPARSE_HEAD;
        float partial = 0;
        for (uint c = 0; c < H3_SPARSE_HEAD; c += 32)
            partial += query[lane + c] * row[lane + c];
        const float score = simd_sum(partial) * scale;
        if (lane == 0)
            scores[t] = score;
    }
}

/* A float's bits as an unsigned integer of the same order. */
inline uint h3_veda_ordered_bits(float value) {
    const uint bits = as_type<uint>(value);
    return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
}

inline float h3_veda_fp8_e4m3(uchar bits) {
    const int exponent = (bits >> 3) & 0xF;
    const float mantissa = float(bits & 7) * 0.125f;
    const float value = exponent == 0 ? mantissa * 0.015625f
                                      : ldexp(1.0f + mantissa, exponent - 7);
    return (bits & 0x80) ? -value : value;
}

/* Rounds to nearest BF16, ties to even. */
inline float h3_veda_round_bf16(float value) {
    const uint bits = as_type<uint>(value);
    return as_type<float>((bits + 0x7FFFu + ((bits >> 16) & 1)) &
                          0xFFFF0000u);
}

/* Rows of tile `tile` of 64 in Veda's tiles of 128. */
inline uint h3_veda_rows(device const uint *lengths, uint tile) {
    const uint length = lengths[tile / 2];
    return tile % 2 == 0 ? min(length, 64u)
                         : (length > 64 ? length - 64 : 0);
}

/* Words of a (row, head) of the input, from row p[4] + order[row] and head
 * group[member], into row p[5] + row and member `member` of the output.
 * p: rows, heads, members, words, input row offset, output row offset. */
/* One element of a (row, head) of the input by element index, from row
 * p[3] + order[row] and head group[member], as FP32 into row p[4] + row
 * and member `member` of the output. p: rows, heads, members, input row
 * offset, output row offset, input type (0 FP32, 1 FP16, 2 BF16), output
 * type (0 FP32, 1 FP16). */
kernel void h3_veda_gather(device const uchar *x [[buffer(0)]],
                           device uchar *y [[buffer(1)]],
                           device const uint *order [[buffer(2)]],
                           device const uint *group [[buffer(3)]],
                           constant uint *p [[buffer(4)]],
                           uint i [[thread_position_in_grid]]) {
    const uint rows = p[0], heads = p[1], members = p[2];
    if (i >= rows * members * H3_SPARSE_HEAD)
        return;
    const uint word = i % H3_SPARSE_HEAD,
               member = i / H3_SPARSE_HEAD % members,
               row = i / (H3_SPARSE_HEAD * members);
    h3_veda_store_value(
        y, ((p[4] + row) * members + member) * H3_SPARSE_HEAD + word, p[6],
        h3_veda_load_value(
            x, ((p[3] + order[row]) * heads + group[member]) *
                   H3_SPARSE_HEAD + word,
            p[5]));
}

/* The inverse of h3_veda_gather for the attention's FP32 output of heads
 * of 128, into an FP32, FP16 or BF16 output. p: rows, heads, members,
 * output type (0 FP32, 1 FP16, 2 BF16). */
kernel void h3_veda_scatter(device const float *x [[buffer(0)]],
                            device uchar *y [[buffer(1)]],
                            device const uint *order [[buffer(2)]],
                            device const uint *group [[buffer(3)]],
                            constant uint *p [[buffer(4)]],
                            uint i [[thread_position_in_grid]]) {
    const uint rows = p[0], heads = p[1], members = p[2];
    if (i >= rows * members * H3_SPARSE_HEAD)
        return;
    const uint d = i % H3_SPARSE_HEAD,
               member = i / H3_SPARSE_HEAD % members;
    const uint row = i / (H3_SPARSE_HEAD * members);
    const uint at =
        (order[row] * heads + group[member]) * H3_SPARSE_HEAD + d;
    const float value = x[i];
    if (p[3] == 0)
        ((device float *)y)[at] = value;
    else if (p[3] == 1)
        ((device half *)y)[at] = half(value);
    else
        ((device ushort *)y)[at] = h3_f32_to_bf16(value);
}

/* Two heads a threadgroup, a thread a dimension. An empty tile pools to
 * zeros. p: video tiles, members, whether the inputs are FP16. */
kernel void h3_veda_pool(device const uchar *q [[buffer(0)]],
                         device const uchar *k [[buffer(1)]],
                         device const uint *starts [[buffer(2)]],
                         device const uint *lengths [[buffer(3)]],
                         device float *pooled_q [[buffer(4)]],
                         device float *pooled_k [[buffer(5)]],
                         constant uint *p [[buffer(6)]],
                         uint g [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    const uint tiles = p[0], heads = p[1];
    const uint tile = g % tiles, head = g / tiles * 2 + tid / H3_SPARSE_HEAD;
    const uint d = tid % H3_SPARSE_HEAD;
    if (head >= heads)
        return;
    const uint start = starts[tile], rows = lengths[tile];
    float query_sum = 0, query_max = -INFINITY, query_min = INFINITY;
    float key_sum = 0, key_max = -INFINITY, key_min = INFINITY;
    for (uint r = 0; r < rows; ++r) {
        const uint i = ((start + r) * heads + head) * H3_SPARSE_HEAD + d;
        const float query = h3_veda_load_value(q, i, p[2]),
                    key = h3_veda_load_value(k, i, p[2]);
        query_sum += query;
        query_max = max(query_max, query);
        query_min = min(query_min, query);
        key_sum += key;
        key_max = max(key_max, key);
        key_min = min(key_min, key);
    }
    const uint o = (head * tiles + tile) * H3_VEDA_POOLED + d;
    const bool empty = rows == 0;
    pooled_q[o] = empty ? 0 : query_sum / rows;
    pooled_q[o + H3_SPARSE_HEAD] = empty ? 0 : query_max;
    pooled_q[o + 2 * H3_SPARSE_HEAD] = empty ? 0 : query_min;
    pooled_k[o] = empty ? 0 : key_sum / rows;
    pooled_k[o + H3_SPARSE_HEAD] = empty ? 0 : key_max;
    pooled_k[o + 2 * H3_SPARSE_HEAD] = empty ? 0 : key_min;
}

/* A threadgroup H3_VEDA_PROJECT_TILES tiles of one head, a thread a
 * dimension of half of them. `weights` holds every layer's P,
 * [layers, heads, 384, 128], and `scales` their [layers, heads].
 * p: video tiles, members, layer, heads. */
kernel void h3_veda_project(device const float *pooled [[buffer(0)]],
                            device const uchar *weights [[buffer(1)]],
                            device const float *scales [[buffer(2)]],
                            device const uint *group [[buffer(3)]],
                            device float *out [[buffer(4)]],
                            constant uint *p [[buffer(5)]],
                            uint g [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint HALF = H3_VEDA_PROJECT_TILES / 2;
    threadgroup float tiles[H3_VEDA_PROJECT_TILES * H3_VEDA_POOLED];
    const uint count = p[0],
               blocks = (count + H3_VEDA_PROJECT_TILES - 1) /
                        H3_VEDA_PROJECT_TILES;
    const uint member = g / blocks, first = g % blocks * H3_VEDA_PROJECT_TILES;
    const uint head = p[2] * p[3] + group[member];
    for (uint i = tid; i < H3_VEDA_PROJECT_TILES * H3_VEDA_POOLED;
         i += 256) {
        const uint tile = first + i / H3_VEDA_POOLED;
        tiles[i] = tile < count
                       ? pooled[(member * count + tile) * H3_VEDA_POOLED +
                                i % H3_VEDA_POOLED]
                       : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d = tid % H3_SPARSE_HEAD, half_index = tid / H3_SPARSE_HEAD;
    threadgroup const float *mine =
        tiles + half_index * HALF * H3_VEDA_POOLED;
    device const uchar *column =
        weights + head * H3_VEDA_POOLED * H3_SPARSE_HEAD + d;
    const float scale = scales[head];
    float sums[HALF] = {};
    for (uint row = 0; row < H3_VEDA_POOLED; ++row) {
        const float weight = h3_veda_round_bf16(
            h3_veda_fp8_e4m3(column[row * H3_SPARSE_HEAD]) * scale);
        for (uint t = 0; t < HALF; ++t)
            sums[t] += mine[t * H3_VEDA_POOLED + row] * weight;
    }
    for (uint t = 0; t < HALF; ++t) {
        const uint tile = first + half_index * HALF + t;
        if (tile < count)
            out[(member * count + tile) * H3_SPARSE_HEAD + d] =
                sums[t] + mine[t * H3_VEDA_POOLED + d];
    }
}

/* A threadgroup a query tile of 128 of one head. A video query tile keeps,
 * of each column block, the allowed number of tiles of the highest scores,
 * its own tile first and ties going to the lower tile, and never an empty
 * tile; then every global tile. A global query tile keeps all.
 * `allowed` holds each video query tile's count for the reference block and
 * the generated block, and `kept` gathers how many video tiles the query
 * tiles kept.
 * p: tiles, video tiles, reference tiles, scale (bits). */
kernel void h3_veda_select(
    device const float *queries [[buffer(0)]],
    device const float *keys [[buffer(1)]],
    device const uint *lengths [[buffer(2)]],
    device const uint *allowed [[buffer(3)]],
    device ushort *routes [[buffer(4)]], device uint *counts [[buffer(5)]],
    device atomic_uint *kept [[buffer(6)]], constant uint *p [[buffer(7)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[H3_SPARSE_MAX_TILES];
    threadgroup bool chosen[H3_SPARSE_MAX_TILES];
    threadgroup float pooled[H3_SPARSE_HEAD], scratch[8];
    const uint tiles = p[0], video = p[1], reference = p[2];
    const float scale = as_type<float>(p[3]);
    const uint query = g % tiles, head = g / tiles, small = 2 * tiles;
    const uint row = head * small + 2 * query;
    const bool global = query >= video;

    if (!global) {
        if (tid < H3_SPARSE_HEAD)
            pooled[tid] = queries[(head * video + query) * H3_SPARSE_HEAD +
                                  tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        h3_veda_pooled_scores(pooled,
                              keys + head * video * H3_SPARSE_HEAD, video,
                              scale, scores, simd, lane);
        for (uint t = tid; t < video; t += 256)
            chosen[t] = false;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint block = reference == 0 ? 1 : 0; block < 2; ++block) {
            const uint start = block == 0 ? 0 : reference,
                       end = block == 0 ? reference : video;
            /* The kept-th largest candidate score, a bit at a time from the
             * top. */
            float candidates = 0;
            for (uint t = start + tid; t < end; t += 256)
                candidates += t == query || lengths[t] > 0;
            const uint total =
                uint(h3_veda_group_reduce<false>(candidates, scratch, simd,
                                                 lane));
            const uint count = min(allowed[query * 2 + block], total);
            uint threshold = 0, ties = count;
            for (int bit = 31; bit >= 0 && count > 0; --bit) {
                const uint high = bit == 31 ? 0u : ~0u << (bit + 1);
                float ones = 0;
                for (uint t = start + tid; t < end; t += 256) {
                    if (t != query && lengths[t] == 0)
                        continue;
                    const uint bits = h3_veda_ordered_bits(
                        t == query ? INFINITY : scores[t]);
                    ones += (bits & high) == threshold &&
                            ((bits >> bit) & 1u);
                }
                const uint above =
                    uint(h3_veda_group_reduce<false>(ones, scratch, simd,
                                                     lane));
                if (above >= ties)
                    threshold |= 1u << bit;
                else
                    ties -= above;
            }
            if (simd == 0 && count > 0) {
                uint seen = 0;
                for (uint first = start; first < end; first += 32) {
                    const uint t = first + lane;
                    const bool candidate =
                        t < end && (t == query || lengths[t] > 0);
                    const uint bits = candidate
                                          ? h3_veda_ordered_bits(
                                                t == query ? INFINITY
                                                           : scores[t])
                                          : 0;
                    const uint tie = candidate && bits == threshold;
                    const uint rank = seen + simd_prefix_exclusive_sum(tie);
                    seen += simd_sum(tie);
                    if (candidate &&
                        (bits > threshold || (tie && rank < ties)))
                        chosen[t] = true;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (simd == 0) {
        device ushort *route = routes + row * small, *twin = route + small;
        uint count = 0, video_count = 0;
        for (uint first = 0; first < small; first += 32) {
            const uint t = first + lane, tile = t / 2;
            const bool live = t < small && h3_veda_rows(lengths, t) > 0;
            const uint flag =
                live && (global || tile >= video || chosen[tile]);
            const uint before = simd_prefix_exclusive_sum(flag);
            if (flag) {
                route[count + before] = ushort(t);
                twin[count + before] = ushort(t);
            }
            count += simd_sum(flag);
            if (!global)
                video_count += simd_sum(
                    uint(t < small && t % 2 == 0 && tile < video &&
                         chosen[tile]));
        }
        if (lane == 0) {
            counts[row] = count;
            counts[row + 1] = count;
            if (!global)
                atomic_fetch_add_explicit(kept, video_count,
                                          memory_order_relaxed);
        }
    }
}

/* The attention of the tiles of 64 in FP32: eight queries of one tile
 * share each key tile, a SIMD group a query. p: tiles, heads, the scale in
 * log2 units (bits). */
kernel void h3_attention_sparse_128(
    device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]], device float *o [[buffer(3)]],
    device const uint *starts [[buffer(4)]],
    device const uint *lengths [[buffer(5)]],
    device const ushort *routes [[buffer(6)]],
    device const uint *counts [[buffer(7)]], constant uint *p [[buffer(8)]],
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

    float query[PARTS], acc[PARTS];
    for (uint c = 0; c < PARTS; ++c) {
        query[c] = live ? q[(token * heads + head) * D + lane + c * 32] : 0;
        acc[c] = 0;
    }

    float maximum = -INFINITY, total = 0;
    device const ushort *route = routes + row * tiles;
    for (uint entry = 0; entry < counts[row]; ++entry) {
        const uint first = starts[route[entry]], rows = lengths[route[entry]];
        for (uint base = 0; base < rows; base += TILE) {
            const uint length = min(TILE, rows - base);
            for (uint i = tid; i < length * D; i += 256) {
                const uint at =
                    ((first + base + i / D) * heads + head) * D + i % D;
                keys[i] = k[at];
                values[i] = v[at];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (live) {
                for (uint t = 0; t < length; ++t) {
                    float dot = 0;
                    for (uint c = 0; c < PARTS; ++c)
                        dot += query[c] * keys[t * D + lane + c * 32];
                    const float score = simd_sum(dot) * scale_log2;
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

    for (uint c = 0; c < PARTS; ++c) {
        const uint d = lane + c * 32, i = (token * heads + head) * D + d;
        o[i] = acc[c] / total;
    }
}

