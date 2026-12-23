#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 7

// =====================================================================
// K7 increment 4: register-MMA flash attention for the DiT full
// (non-causal) SDPA, bf16, family 7+ — adapted from splash-m1's
// Apple7/8 register-matrix paged attention (paged_attention_sgf.h).
//
// The fragment algebra is the one h3_linear_tile_bf16_emu already runs on
// these families: operands widen to exact fp32 by bit shift, the MMAs
// are fp32, and the online softmax lives in registers. The S^T = K Q^T
// scores land in exactly the fragment layout PV = V^T P^T takes as its
// B operand, so no threadgroup memory or barrier sits between the two
// matmuls; each simdgroup owns eight query rows (fused with the next
// row) and runs the whole online softmax for them.
//
// Differences from splash: contiguous strides instead of a paged KV
// cache; no causal mask or window (the DiT attends over the full packed
// sequence — only the sequence tail is masked, and key loads clamp to
// the last real row so masked garbage never faults); V arrives
// pre-transposed as [head, dim, token] from h3_sdpa_vt_u16 (splash's
// cache stores V transposed; h3c's QKV are [token, dim]); the score
// scale is a runtime argument; probabilities stay fp32 (splash rounds
// them to bf16 only to match its MPP tile); and the finished rows are
// normalized and stored as bf16 instead of fp32 partials plus
// statistics (one pass per row block, no combine kernel).
//
// One threadgroup: 256 threads, eight simdgroups, 64 query rows (eight
// each); key tiles of 32. Grid: {ceil(sequence / 64), heads}. The 64-row
// tile mirrors splash's dense_attention and halves the K/V restreaming
// traffic of the 32-row version (each threadgroup streams the head's
// whole K and V^T once, so threads-per-row is the traffic lever). The
// only threadgroup memory is the per-lane Q^T staging (eight simdgroups
// x 32 lanes x head_dim/8 packed pairs = 16 KiB at head_dim 128); each
// lane reads back only its own words, so no barrier is needed.
// =====================================================================

struct sdpa_flash_args {
    uint sequence;
    uint q_row_stride;   // elements between query rows within a head
    uint q_head_stride;  // elements between heads
    uint k_row_stride;
    uint k_head_stride;
    uint vt_dim_stride;  // elements between V^T dim rows (sequence rounded up to 32)
    uint o_row_stride;
    uint o_head_stride;
    float scale;         // applied to scores (1/sqrt(head_dim))
    // K7 increment 17: head count — the batched kernels decode their
    // V^T slab as (batch * heads + head); batch-1 kernels ignore it.
    uint heads;
};

struct sdpa_vt_args {
    uint sequence;
    uint v_row_stride;   // elements between V rows within a head
    uint v_head_stride;  // elements between heads
    uint vt_dim_stride;  // elements between V^T dim rows (sequence rounded up to 32)
    uint heads;          // K7 increment 17: grid z runs heads * batch;
                         // slab index tg.z = batch * heads + head
};

// Token of key-tile position (fm, s) — splash's page_token: the 32
// tokens a simdgroup's four score tiles cover.
inline uint h3_attn_page_token(uint fm, uint s) {
    return 8 * (fm >> 1) + 4 * (s >> 1) + (s & 1) + 2 * (fm & 1);
}

// Offset inside a 64-dimension block of a key row at QK step t —
// splash's block_dimension: the dimension the lane's B operand must
// carry for the A (key) and B (query^T) operands to agree on k.
inline uint h3_attn_block_dimension(uint fm, uint t) {
    return 16 * (fm >> 1) + 4 * (t >> 1) + (t & 1) + 2 * (fm & 1);
}

// One word holding two bf16 values, widened to exact fp32 (low, high).
inline float2 h3_pair_bf16_emu(uint word) {
    return float2(as_type<float>(word << 16),
                  as_type<float>(word & 0xFFFF0000u));
}

// The low (high = false) or high bf16 of two words, widened to fp32.
inline float2 h3_halves_bf16_emu(uint a, uint b, bool high) {
    return high ? float2(as_type<float>(a & 0xFFFF0000u),
                         as_type<float>(b & 0xFFFF0000u))
                : float2(as_type<float>(a << 16),
                         as_type<float>(b << 16));
}

kernel void h3_sdpa_flash_emu_direct_bf16(device const ushort *query [[buffer(0)]],
                               device const ushort *key [[buffer(1)]],
                               device const ushort *vt [[buffer(2)]],
                               device ushort *output [[buffer(3)]],
                               constant sdpa_flash_args &args [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128; // head_dim (host gate)
    constexpr uint N = 32;  // key tile
    // Per-lane Q^T staging words: 8 simdgroups x 32 lanes x D/8 steps
    // (16 KiB at head_dim 128; the Apple7 32 KiB threadgroup budget).
    threadgroup uint qstage[8 * 32 * (D / 8)];

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // This lane's fused query rows are row and row + 1, the columns of
    // its fragments (as splash's tile). Padded rows (row >= S) read the
    // last real row; their outputs are never stored.
    const uint row = tg.x * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    device const ushort *vt_base =
        vt + ulong(head) * (D * args.vt_dim_stride);
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments for all D/8 QK steps, bf16 (row, row+1) pairs,
    // staged step-major in this lane's own threadgroup words to keep
    // them out of registers.
    uint *queries = qstage + sg * (32 * (D / 8));
    {
        device const ushort *q0 = q_base + qrow0 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow1 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                queries[(b * 8 + t) * 32 + lane] =
                    uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles: dimension 8 d + fm of rows (row, row + 1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    float2 row_max(-INFINITY), row_sum(0.0f);

    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // S^T tile s: tokens token_start + page_token(fm, s) x rows
        // (row, row+1), each tile summing its (b, t) steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one key token,
                // consumed two per QK step. The token clamps to the last
                // real row; a masked key's values never reach the
                // softmax.
                const uint token =
                    min(token_start + h3_attn_page_token(fm, s), S - 1);
                device const ushort *keys =
                    k_base + ulong(token) * args.k_row_stride + 64 * b +
                    8 * fn;
                const uint4 low =
                    *reinterpret_cast<device const uint4 *>(keys);
                const uint4 high =
                    *reinterpret_cast<device const uint4 *>(keys + 8);
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    h3_mma_acc(scores[s],
                               h3_halves_bf16_emu(wa, wb, t & 1),
                               h3_pair_bf16_emu(queries[(b * 8 + t) * 32 +
                                                    lane]));
                }
            }

        // Online softmax: scale, then mask the sequence tail; masked
        // tokens never contribute, whatever the buffers hold.
        bool seen[4];
        float2 local_max(-INFINITY);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(seen[s] ? score.x : -INFINITY,
                               seen[s] ? score.y : -INFINITY);
            local_max = max(local_max, scores[s]);
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of these
        // rows live on those lanes.
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 4));
        local_max = max(local_max, simd_shuffle_xor(local_max, 16));
        const float2 next_max = max(row_max, local_max);
        float2 weights[4];
        float2 local_sum(0.0f);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. Probabilities stay fp32.
            float2 p(seen[s] ? fast::exp(scores[s].x - next_max.x) : 0.0f,
                     seen[s] ? fast::exp(scores[s].y - next_max.y) : 0.0f);
            weights[s] = p;
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 4);
        local_sum += simd_shuffle_xor(local_sum, 16);
        const float2 rescale(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f : fast::exp(row_max.x - next_max.x),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f : fast::exp(row_max.y - next_max.y));
        row_sum = row_sum * rescale + local_sum;
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T (dimensions 8 d + fm, tokens) x P^T; V^T is
        // [head, dim, token] with dim stride vt_dim_stride, so this
        // lane's eight value tokens are one contiguous run. The steps
        // are spelled out (splash: a nested loop leaves the step index
        // dynamic, which costs up to 20% in bf16).
        device const ushort *value_row =
            vt_base + ulong(fm) * args.vt_dim_stride + token_start +
            4 * fn;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint4 words = *reinterpret_cast<device const uint4 *>(
                value_row + ulong(d * 8) * args.vt_dim_stride);
            h3_mma_acc(output_acc[d],
                       h3_halves_bf16_emu(words.x, words.y, false),
                       weights[0]);
            h3_mma_acc(output_acc[d],
                       h3_halves_bf16_emu(words.x, words.y, true), weights[1]);
            h3_mma_acc(output_acc[d],
                       h3_halves_bf16_emu(words.z, words.w, false),
                       weights[2]);
            h3_mma_acc(output_acc[d],
                       h3_halves_bf16_emu(words.z, words.w, true), weights[3]);
        }
    }

    // Normalize the finished rows and store bf16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].x * inv0);
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].y * inv1);
    }
}


// The f16 twin of h3_sdpa_flash_emu_direct_bf16 — the --use-f16-dit path. E5
// variant (2026-12-10, gemini spec): staged-K/V tile structure instead
// of device-direct K/V + the V^T pre-pass. One threadgroup: 128
// threads, four simdgroups, 64 query rows (sixteen each — two 8-row
// blocks per simdgroup); key tiles of 32. Grid: {ceil(sequence / 64),
// heads}. K and V tiles are staged cooperatively into threadgroup
// memory (K token-major with +8 half padding; E5.1 stages V dim-major,
// the transpose folded into the load: 2 x 32 x 136 x 2 = 17.4 KiB —
// one threadgroup per TCC at the 32 KiB budget), so each
// tile is read from device memory once per threadgroup instead of
// once per simdgroup; Q^T fragments live in per-lane registers; the
// softmax runs in the log2 domain (exp2, scale pre-multiplied by
// log2(e) on the host). The fragment algebra is E1's lane map, but E6
// keeps operands packed f16 and runs hardware half x half MMAs with
// fp32 accumulation (simdgroup_multiply_accumulate — the same
// instantiation the shipping f16 dense-linear GEMM uses); P is cast
// to half for PV, the online softmax, row sums and O accumulation
// stay fp32, and finished rows normalize and store as fp16. Parity
// with E1/E5.1 is relaxed to tolerance (MMA-internal ordering and the
// P cast). NOTE: never exceed 12 simdgroups per threadgroup for this
// kernel family — at thirteen the Apple7 driver silently drops the
// dispatch (measured 2026-12-10); this variant uses four.

// E6: one word holding two f16 values, as the packed half pair a
// lane's MMA operand consumes (same bit positions as the widening
// form the E5 family used).
inline vec<half, 2> h3_pair_f16(uint word) {
    return vec<half, 2>(as_type<half>(ushort(word)),
                        as_type<half>(ushort(word >> 16)));
}

// The low (high = false) or high f16 of two words, kept packed.
inline vec<half, 2> h3_halves_f16(uint a, uint b, bool high) {
    return high ? vec<half, 2>(as_type<half>(ushort(a >> 16)),
                               as_type<half>(ushort(b >> 16)))
                : vec<half, 2>(as_type<half>(ushort(a)),
                               as_type<half>(ushort(b)));
}

// E6.3: one shuffle carries both rows of a packed half pair, halving
// the reduction instruction count (the pair is 2*8 bits, one word).
inline vec<half, 2> h3_shfl_xor_f16x2(vec<half, 2> v, ushort delta) {
    return as_type<vec<half, 2>>(
        simd_shuffle_xor(as_type<uint>(v), uint(delta)));
}

// fp32 -> fp16 rounded, returned as its raw 16-bit word (the flash
// buffers are dtype-neutral u16 storage).
inline ushort h3_f32_to_f16(float value) {
    return ushort(as_type<uint16_t>(half(value)));
}

// E8.1 (2026-12-10): the f16 twin of h3_sdpa_flash_emu_direct_bf16 — the same
// device-direct structure (Q^T staged per lane in threadgroup memory,
// K read straight from device, V from the u16 V^T pre-pass, eight
// simdgroups = 256 threads, one row pair per lane) but with E6's
// hardware half x half MMA and f16 output. The bf16 twin runs the
// bf16-emu route (h3_bf16_* widen to float and h3_mma_acc<float> is
// hardware f32 MMA — Apple7 has no bf16 matrix unit) yet still beats
// the 128-thread staged f16 kernel below
// ~12k: eight warps and no K/V staging barrier in the tile chain are
// worth more than the staged kernel's shared K/V traffic until the
// sequence is long enough for that traffic to dominate. This variant
// keeps the structure and the MMA, so it should dominate both at short
// and mid lengths; the host routes by sequence. Threadgroup memory is
// 16 KiB (8 x 32 x D/8 words), i.e. the same budget; never exceed 12
// simdgroups for this family (the Apple7 driver silently drops the
// dispatch at thirteen, measured 2026-12-10).
kernel void h3_sdpa_flash_direct_f16(device const ushort *query [[buffer(0)]],
                               device const ushort *key [[buffer(1)]],
                               device const ushort *vt [[buffer(2)]],
                               device ushort *output [[buffer(3)]],
                               constant sdpa_flash_args &args [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128; // head_dim (host gate)
    constexpr uint N = 32;  // key tile
    // Per-lane Q^T staging words: 8 simdgroups x 32 lanes x D/8 steps
    // (16 KiB at head_dim 128; the Apple7 32 KiB threadgroup budget).
    threadgroup uint qstage[8 * 32 * (D / 8)];

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // This lane's fused query rows are row and row + 1, the columns of
    // its fragments (as splash's tile). Padded rows (row >= S) read the
    // last real row; their outputs are never stored.
    const uint row = tg.x * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    device const ushort *vt_base =
        vt + ulong(head) * (D * args.vt_dim_stride);
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments for all D/8 QK steps, bf16 (row, row+1) pairs,
    // staged step-major in this lane's own threadgroup words to keep
    // them out of registers.
    uint *queries = qstage + sg * (32 * (D / 8));
    {
        device const ushort *q0 = q_base + qrow0 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow1 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                queries[(b * 8 + t) * 32 + lane] =
                    uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles: dimension 8 d + fm of rows (row, row + 1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    float2 row_max(-INFINITY), row_sum(0.0f);

    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // S^T tile s: tokens token_start + page_token(fm, s) x rows
        // (row, row+1), each tile summing its (b, t) steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one key token,
                // consumed two per QK step. The token clamps to the last
                // real row; a masked key's values never reach the
                // softmax.
                const uint token =
                    min(token_start + h3_attn_page_token(fm, s), S - 1);
                device const ushort *keys =
                    k_base + ulong(token) * args.k_row_stride + 64 * b +
                    8 * fn;
                const uint4 low =
                    *reinterpret_cast<device const uint4 *>(keys);
                const uint4 high =
                    *reinterpret_cast<device const uint4 *>(keys + 8);
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    h3_mma_acc<half>(scores[s],
                               h3_halves_f16(wa, wb, t & 1),
                               h3_pair_f16(queries[(b * 8 + t) * 32 +
                                                    lane]));
                }
            }

        // Online softmax: scale, then mask the sequence tail; masked
        // tokens never contribute, whatever the buffers hold.
        bool seen[4];
        float2 local_max(-INFINITY);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(seen[s] ? score.x : -INFINITY,
                               seen[s] ? score.y : -INFINITY);
            local_max = max(local_max, scores[s]);
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of these
        // rows live on those lanes.
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 4));
        local_max = max(local_max, simd_shuffle_xor(local_max, 16));
        const float2 next_max = max(row_max, local_max);
        vec<half, 2> weights[4];
        float2 local_sum(0.0f);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. The row sum accumulates the uncast
            // fp32 probability (the bf16 twin's choice); PV consumes
            // the packed half pair, so E6's hardware half x half MMA
            // is what runs here.
            const float2 p(
                seen[s] ? fast::exp(scores[s].x - next_max.x) : 0.0f,
                seen[s] ? fast::exp(scores[s].y - next_max.y) : 0.0f);
            weights[s] = vec<half, 2>(half(p.x), half(p.y));
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 4);
        local_sum += simd_shuffle_xor(local_sum, 16);
        const float2 rescale(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f : fast::exp(row_max.x - next_max.x),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f : fast::exp(row_max.y - next_max.y));
        row_sum = row_sum * rescale + local_sum;
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T (dimensions 8 d + fm, tokens) x P^T; V^T is
        // [head, dim, token] with dim stride vt_dim_stride, so this
        // lane's eight value tokens are one contiguous run. The steps
        // are spelled out (splash: a nested loop leaves the step index
        // dynamic, which costs up to 20% in bf16).
        device const ushort *value_row =
            vt_base + ulong(fm) * args.vt_dim_stride + token_start +
            4 * fn;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint4 words = *reinterpret_cast<device const uint4 *>(
                value_row + ulong(d * 8) * args.vt_dim_stride);
            h3_mma_acc<half>(output_acc[d],
                       h3_halves_f16(words.x, words.y, false),
                       weights[0]);
            h3_mma_acc<half>(output_acc[d],
                       h3_halves_f16(words.x, words.y, true), weights[1]);
            h3_mma_acc<half>(output_acc[d],
                       h3_halves_f16(words.z, words.w, false),
                       weights[2]);
            h3_mma_acc<half>(output_acc[d],
                       h3_halves_f16(words.z, words.w, true), weights[3]);
        }
    }

    // Normalize the finished rows and store bf16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                h3_f32_to_f16(output_acc[d].x * inv0);
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                h3_f32_to_f16(output_acc[d].y * inv1);
    }
}

// E12 (2026-12-11): the native-bf16 twin — same device-direct
// structure as h3_sdpa_flash_direct_f16 (Q^T staged per lane in
// threadgroup memory, K read straight from device, V from the u16 V^T
// pre-pass, eight simdgroups = 256 threads, one row pair per lane),
// but the operands stay packed bfloat and the MMAs are hardware
// bfloat x bfloat with fp32 accumulation (h3_mma_acc<bfloat>, the same
// instantiation pattern the f16 kernel runs with h3_mma_acc<half>).
// P is cast to bfloat for PV (as f16 casts P to half); the online
// softmax, row sums and O accumulation stay fp32; finished rows
// normalize and store bf16. Natural-exp softmax with the plain scale
// (host contract for the non-staged path, same as the emulated bf16
// direct kernel).
//
// FAMILY GATE >= 9, HARD. On Apple7 (family 7) the native bfloat
// simdgroup path compiles and runs without a Metal error but silently
// corrupts: simdgroup_matrix<bfloat,8,8> + simdgroup_multiply_accumulate
// with all-ones A,B returns 28.125 instead of 8.0, and A=2,B=3 returns
// 34.0 instead of 48.0 (2026-12-11 probe; f32 and f16 controls with
// identical filling are exact). Family 9 is the first generation with
// a working native bfloat MMA, and this kernel cannot be verified on
// the Apple7 dev machine — it ships compile-verified/theoretical per
// the family-detection routing decision. Families 7-8 keep the
// emulated bf16 direct kernel (h3_sdpa_flash_emu_direct_bf16: operands widen to
// exact fp32, fp32 MMAs); the host picks by gpuFamily.
// Threadgroup memory is 16 KiB (8 x 32 x D/8 words); never exceed 12
// simdgroups for this family (the Apple7 driver silently drops the
// dispatch at thirteen, measured 2026-12-10).

#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 9

// One word holding two bf16 values, as the packed bfloat pair a lane's
// MMA operand consumes (same bit positions as the widening form the
// emulated bf16 kernel uses).
inline vec<bfloat, 2> h3_pair_bf16(uint word) {
    return vec<bfloat, 2>(as_type<bfloat>(ushort(word)),
                          as_type<bfloat>(ushort(word >> 16)));
}

// The low (high = false) or high bf16 of two words, kept packed.
inline vec<bfloat, 2> h3_halves_bf16(uint a, uint b, bool high) {
    return high ? vec<bfloat, 2>(as_type<bfloat>(ushort(a >> 16)),
                                 as_type<bfloat>(ushort(b >> 16)))
                : vec<bfloat, 2>(as_type<bfloat>(ushort(a)),
                                 as_type<bfloat>(ushort(b)));
}

kernel void h3_sdpa_flash_direct_bf16(device const ushort *query [[buffer(0)]],
                               device const ushort *key [[buffer(1)]],
                               device const ushort *vt [[buffer(2)]],
                               device ushort *output [[buffer(3)]],
                               constant sdpa_flash_args &args [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128; // head_dim (host gate)
    constexpr uint N = 32;  // key tile
    // Per-lane Q^T staging words: 8 simdgroups x 32 lanes x D/8 steps
    // (16 KiB at head_dim 128; the Apple7 32 KiB threadgroup budget).
    threadgroup uint qstage[8 * 32 * (D / 8)];

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // This lane's fused query rows are row and row + 1, the columns of
    // its fragments (as splash's tile). Padded rows (row >= S) read the
    // last real row; their outputs are never stored.
    const uint row = tg.x * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    device const ushort *vt_base =
        vt + ulong(head) * (D * args.vt_dim_stride);
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments for all D/8 QK steps, bf16 (row, row+1) pairs,
    // staged step-major in this lane's own threadgroup words to keep
    // them out of registers.
    uint *queries = qstage + sg * (32 * (D / 8));
    {
        device const ushort *q0 = q_base + qrow0 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow1 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                queries[(b * 8 + t) * 32 + lane] =
                    uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles: dimension 8 d + fm of rows (row, row + 1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    float2 row_max(-INFINITY), row_sum(0.0f);

    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // S^T tile s: tokens token_start + page_token(fm, s) x rows
        // (row, row+1), each tile summing its (b, t) steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one key token,
                // consumed two per QK step. The token clamps to the last
                // real row; a masked key's values never reach the
                // softmax.
                const uint token =
                    min(token_start + h3_attn_page_token(fm, s), S - 1);
                device const ushort *keys =
                    k_base + ulong(token) * args.k_row_stride + 64 * b +
                    8 * fn;
                const uint4 low =
                    *reinterpret_cast<device const uint4 *>(keys);
                const uint4 high =
                    *reinterpret_cast<device const uint4 *>(keys + 8);
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    h3_mma_acc<bfloat>(scores[s],
                               h3_halves_bf16(wa, wb, t & 1),
                               h3_pair_bf16(queries[(b * 8 + t) * 32 +
                                                    lane]));
                }
            }

        // Online softmax: scale, then mask the sequence tail; masked
        // tokens never contribute, whatever the buffers hold.
        bool seen[4];
        float2 local_max(-INFINITY);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(seen[s] ? score.x : -INFINITY,
                               seen[s] ? score.y : -INFINITY);
            local_max = max(local_max, scores[s]);
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of these
        // rows live on those lanes.
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 4));
        local_max = max(local_max, simd_shuffle_xor(local_max, 16));
        const float2 next_max = max(row_max, local_max);
        vec<bfloat, 2> weights[4];
        float2 local_sum(0.0f);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. The row sum accumulates the uncast
            // fp32 probability; PV consumes the packed bfloat pair, so
            // the hardware bfloat x bfloat MMA is what runs here.
            const float2 p(
                seen[s] ? fast::exp(scores[s].x - next_max.x) : 0.0f,
                seen[s] ? fast::exp(scores[s].y - next_max.y) : 0.0f);
            weights[s] = vec<bfloat, 2>(bfloat(p.x), bfloat(p.y));
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 4);
        local_sum += simd_shuffle_xor(local_sum, 16);
        const float2 rescale(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f : fast::exp(row_max.x - next_max.x),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f : fast::exp(row_max.y - next_max.y));
        row_sum = row_sum * rescale + local_sum;
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T (dimensions 8 d + fm, tokens) x P^T; V^T is
        // [head, dim, token] with dim stride vt_dim_stride, so this
        // lane's eight value tokens are one contiguous run. The steps
        // are spelled out (splash: a nested loop leaves the step index
        // dynamic, which costs up to 20% in bf16).
        device const ushort *value_row =
            vt_base + ulong(fm) * args.vt_dim_stride + token_start +
            4 * fn;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint4 words = *reinterpret_cast<device const uint4 *>(
                value_row + ulong(d * 8) * args.vt_dim_stride);
            h3_mma_acc<bfloat>(output_acc[d],
                       h3_halves_bf16(words.x, words.y, false),
                       weights[0]);
            h3_mma_acc<bfloat>(output_acc[d],
                       h3_halves_bf16(words.x, words.y, true), weights[1]);
            h3_mma_acc<bfloat>(output_acc[d],
                       h3_halves_bf16(words.z, words.w, false),
                       weights[2]);
            h3_mma_acc<bfloat>(output_acc[d],
                       h3_halves_bf16(words.z, words.w, true), weights[3]);
        }
    }

    // Normalize the finished rows and store bf16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].x * inv0);
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].y * inv1);
    }
}

// E13: one shuffle carries both rows of a packed bfloat pair, the same
// trick h3_shfl_xor_f16x2 runs for half (the pair is 2*16 bits, one
// word) — the staged kernel's E6.3-style packed reductions.
inline vec<bfloat, 2> h3_shfl_xor_bf16x2(vec<bfloat, 2> v, ushort delta) {
    return as_type<vec<bfloat, 2>>(
        simd_shuffle_xor(as_type<uint>(v), uint(delta)));
}

// E13: component-wise max — MSL's max() has no vec<bfloat,2> overload
// (half2 has one, which is why the f16 twin's packed reductions get
// it for free), and no bfloat-scalar overload either, so the
// components widen to float first (bfloat -> float is exact).
inline vec<bfloat, 2> h3_max_bf16x2(vec<bfloat, 2> a, vec<bfloat, 2> b) {
    return vec<bfloat, 2>(bfloat(max(float(a.x), float(b.x))),
                          bfloat(max(float(a.y), float(b.y))));
}

// E13 (2026-12-11): the native-bf16 twin of the staged f16 kernel —
// the same structure (128 threads, four simdgroups, 64 query rows as
// two 8-row blocks per lane, K token-major +8 pad and V dim-major
// staged per 32-key tile, two barriers per tile, log2-domain softmax
// with the host's log2e pre-multiplied scale), but the operands stay
// packed bfloat and the MMAs are hardware bfloat x bfloat with fp32
// accumulation (h3_mma_acc<bfloat>, the same instantiation pattern the
// f16 kernel runs with h3_mma_acc<half>). P is cast to bfloat for PV
// (E6: the packed probability also feeds the packed row sum, so the
// denominator uses exactly the values the MMA summed); row sums are
// fp32 across tiles. This is the kernel that lifts bf16's staged
// ceiling off the emulated ~4.56 floor: with native MMA the staged
// structure should reach f16-class rates, which is what moves the
// direct->staged crossover toward f16's (unmeasured here — the
// H3_FLASH_BF16_DIRECT_MAX constant awaits the M3/M4+ A/B).
//
// Same family gate as the native direct kernel, for the same reason:
// the native bfloat simdgroup path silently corrupts on Apple7
// (2026-12-11 probe); families 7-8 run the emulated twin
// (h3_sdpa_flash_emu_staged_bf16). Never exceed 12 simdgroups per
// threadgroup for this kernel family (the Apple7 driver silently drops
// the dispatch at thirteen, measured 2026-12-10); this variant uses
// four.
kernel void h3_sdpa_flash_staged_bf16(device const ushort *query [[buffer(0)]],
                              device const ushort *key [[buffer(1)]],
                              device const ushort *value [[buffer(2)]],
                              device ushort *output [[buffer(3)]],
                              constant sdpa_flash_args &args [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128;   // head_dim (host gate)
    constexpr uint N = 32;    // key tile
    constexpr uint KS = 136;  // staged row stride in bf16 values: 128 + 8 pad
    // Staged K tile, token-major with bank-spread rows (17 uint4 per
    // row keeps the padding odd); V is staged dim-major below (E5.1).
    // Each tile is read from device memory once per threadgroup
    // instead of once per simdgroup.
    threadgroup uint4 tg_K[N * KS / 8];
    // E5.1: V staged dim-major (the transpose folded into the
    // cooperative load, E4-style): 136 dim rows x 32 tokens, 64-byte
    // rows keep every lane's eight-token PV read one aligned uint4.
    threadgroup uint4 tg_VT[(D + 8) * N / 8];
    threadgroup ushort *tg_VTs =
        reinterpret_cast<threadgroup ushort *>(tg_VT);

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // Two 8-row blocks per simdgroup: rows base + fn (+1) and
    // base + 8 + fn (+1). Padded rows clamp to the last real row;
    // their outputs are never stored.
    const uint base = tg.x * 64 + sg * 16;
    const uint row0 = base + fn;
    const uint row1 = base + 8 + fn;
    const uint qrow00 = min(row0, S - 1), qrow01 = min(row0 + 1, S - 1);
    const uint qrow10 = min(row1, S - 1), qrow11 = min(row1 + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    // V has the same [row, head, dim] layout as K (raw value buffer;
    // this variant stages it directly, so there is no V^T pre-pass).
    device const ushort *v_base = value + ulong(head) * args.k_head_stride;
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments in registers: [row block][64-dim block][QK step],
    // bf16 (row, row+1) pairs — no threadgroup staging.
    uint qreg[2][D / 64][8];
    {
        device const ushort *q0 = q_base + qrow00 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow01 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[0][b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }
    {
        device const ushort *q0 = q_base + qrow10 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow11 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[1][b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles per row block: dimension 8 d + fm of rows (row, row+1).
    float2 output_acc[2][D / 8];
#pragma unroll
    for (uint blk = 0; blk < 2; ++blk)
#pragma unroll
        for (uint d = 0; d < D / 8; ++d)
            output_acc[blk][d] = float2(0.0f);
    // E6.3/E13: the running maximum rides in a packed bfloat pair with
    // the per-tile maximum (a common shift of the max cancels in the
    // normalized softmax, so the packing costs nothing but the
    // rounding); row_sum stays fp32 — it accumulates over every tile.
    vec<bfloat, 2> row_max[2];
    float2 row_sum[2];
    row_max[0] = vec<bfloat, 2>(bfloat(-INFINITY), bfloat(-INFINITY));
    row_max[1] = vec<bfloat, 2>(bfloat(-INFINITY), bfloat(-INFINITY));
    row_sum[0] = float2(0.0f);
    row_sum[1] = float2(0.0f);

    const uint tid = sg * 32 + lane;
    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Cooperative staged load: 32 x 128 bf16 values = 512 uint4,
        // four per thread, K then V. Tail tokens clamp to the last
        // real row (finite; the softmax masks them, and 0 x finite
        // never poisons the PV products).
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint li = tid + 128 * j;
            const uint st = li >> 4;     // staged token 0..31
            const uint chunk = li & 15;  // uint4 column 0..15
            const uint src = min(token_start + st, S - 1);
            const uint4 kw =
                *reinterpret_cast<device const uint4 *>(
                    k_base + ulong(src) * args.k_row_stride + chunk * 8);
            const uint4 vw =
                *reinterpret_cast<device const uint4 *>(
                    v_base + ulong(src) * args.k_row_stride + chunk * 8);
            tg_K[st * 17 + chunk] = kw;
            // Fold the V transpose into staging (E4-style): scatter
            // this token row's eight value halves to their dim-major
            // slots.
            const uint d0 = chunk * 8;
            tg_VTs[(d0 + 0) * N + st] = ushort(vw.x);
            tg_VTs[(d0 + 1) * N + st] = ushort(vw.x >> 16);
            tg_VTs[(d0 + 2) * N + st] = ushort(vw.y);
            tg_VTs[(d0 + 3) * N + st] = ushort(vw.y >> 16);
            tg_VTs[(d0 + 4) * N + st] = ushort(vw.z);
            tg_VTs[(d0 + 5) * N + st] = ushort(vw.z >> 16);
            tg_VTs[(d0 + 6) * N + st] = ushort(vw.w);
            tg_VTs[(d0 + 7) * N + st] = ushort(vw.w >> 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T tiles s: one staged K read per (b, s), shared by both row
        // blocks; each tile sums its (b, t) steps in order.
        float2 scores[2][4];
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk)
#pragma unroll
            for (uint s = 0; s < 4; ++s)
                scores[blk][s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one staged key
                // token, consumed two per QK step.
                const uint token = h3_attn_page_token(fm, s);
                const uint kx = token * 17 + 8 * b + fn;
                const uint4 low = tg_K[kx];
                const uint4 high = tg_K[kx + 1];
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    const vec<bfloat, 2> ka = h3_halves_bf16(wa, wb, t & 1);
                    h3_mma_acc<bfloat>(scores[0][s], ka,
                                     h3_pair_bf16(qreg[0][b][t]));
                    h3_mma_acc<bfloat>(scores[1][s], ka,
                                     h3_pair_bf16(qreg[1][b][t]));
                }
            }

        // Online softmax in the log2 domain: args.scale arrives
        // pre-multiplied by log2(e) (host), so exp2 is the native SFU
        // path. Mask the sequence tail; masked tokens never
        // contribute, whatever the staged buffers hold.
        bool seen[4];
        // E6.3/E13: per-tile max and sum also live packed (see row_max).
        vec<bfloat, 2> local_max[2], local_sum[2];
        vec<bfloat, 2> next_max[2];
        float2 rescale[2];
        // E6/E13: probabilities cast to packed bfloat for the PV MMA
        // (the fp32 row sum across tiles still accumulates the packed
        // values, E6.3's choice: the denominator uses exactly the
        // values the MMA summed).
        vec<bfloat, 2> wh[2][4];
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            local_max[blk] =
                vec<bfloat, 2>(bfloat(-INFINITY), bfloat(-INFINITY));
            local_sum[blk] = vec<bfloat, 2>(bfloat(0.0f), bfloat(0.0f));
        }
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
#pragma unroll
            for (uint blk = 0; blk < 2; ++blk) {
                const float2 score =
                    scores[blk][s] * float2(args.scale, args.scale);
                scores[blk][s] = float2(seen[s] ? score.x : -INFINITY,
                                        seen[s] ? score.y : -INFINITY);
                local_max[blk] =
                    h3_max_bf16x2(local_max[blk],
                                  vec<bfloat, 2>(bfloat(scores[blk][s].x),
                                                 bfloat(scores[blk][s].y)));
            }
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of these
        // rows live on those lanes. E6.3: one packed shuffle per step.
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            local_max[blk] =
                h3_max_bf16x2(local_max[blk],
                              h3_shfl_xor_bf16x2(local_max[blk], 2));
            local_max[blk] =
                h3_max_bf16x2(local_max[blk],
                              h3_shfl_xor_bf16x2(local_max[blk], 4));
            local_max[blk] =
                h3_max_bf16x2(local_max[blk],
                              h3_shfl_xor_bf16x2(local_max[blk], 16));
            next_max[blk] = h3_max_bf16x2(row_max[blk], local_max[blk]);
        }
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. E6/E13: the packed-bfloat probability
            // feeds the PV MMA and the packed row sum alike.
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                const vec<bfloat, 2> p(
                    seen[s] ? bfloat(exp2(scores[blk][s].x -
                                        float(next_max[blk].x)))
                            : bfloat(0.0f),
                    seen[s] ? bfloat(exp2(scores[blk][s].y -
                                        float(next_max[blk].y)))
                            : bfloat(0.0f));
                wh[blk][s] = p;
                local_sum[blk] += p;
            }
            local_sum[blk] += h3_shfl_xor_bf16x2(local_sum[blk], 2);
            local_sum[blk] += h3_shfl_xor_bf16x2(local_sum[blk], 4);
            local_sum[blk] += h3_shfl_xor_bf16x2(local_sum[blk], 16);
            rescale[blk] = float2(
                next_max[blk].x == -INFINITY ||
                    next_max[blk].x == row_max[blk].x
                    ? 1.0f
                    : exp2(float(row_max[blk].x - next_max[blk].x)),
                next_max[blk].y == -INFINITY ||
                    next_max[blk].y == row_max[blk].y
                    ? 1.0f
                    : exp2(float(row_max[blk].y - next_max[blk].y)));
            row_sum[blk] = row_sum[blk] * rescale[blk] +
                           float2(float(local_sum[blk].x),
                                  float(local_sum[blk].y));
            row_max[blk] = next_max[blk];
            if (simd_any(rescale[blk].x != 1.0f || rescale[blk].y != 1.0f)) {
#pragma unroll
                for (uint d = 0; d < D / 8; ++d)
                    output_acc[blk][d] *= rescale[blk];
            }
        }

        // O^T tile d += V^T x P^T for both row blocks. tg_VT is
        // dim-major (E5.1), so this lane's eight value tokens (4 fn ..
        // 4 fn + 7) at dimension 8 d + fm are one aligned uint4 read,
        // unpacked in registers into the same four MMA-step pairs
        // (splash: a nested loop leaves the step index dynamic, which
        // costs up to 20% in bf16). E6/E13: operands stay packed
        // bfloat (hardware bfloat x bfloat MMA, fp32 accumulate); P is
        // the wh[] cast from the softmax block.
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            const uint t0 = 4 * fn;
            const uint4 v = tg_VT[(dim * N + t0) / 8];
            const vec<bfloat, 2> va(as_type<bfloat>(ushort(v.x)),
                                    as_type<bfloat>(ushort(v.y)));
            const vec<bfloat, 2> vb(as_type<bfloat>(ushort(v.x >> 16)),
                                    as_type<bfloat>(ushort(v.y >> 16)));
            const vec<bfloat, 2> vc(as_type<bfloat>(ushort(v.z)),
                                    as_type<bfloat>(ushort(v.w)));
            const vec<bfloat, 2> vd(as_type<bfloat>(ushort(v.z >> 16)),
                                    as_type<bfloat>(ushort(v.w >> 16)));
            h3_mma_acc<bfloat>(output_acc[0][d], va, wh[0][0]);
            h3_mma_acc<bfloat>(output_acc[0][d], vb, wh[0][1]);
            h3_mma_acc<bfloat>(output_acc[0][d], vc, wh[0][2]);
            h3_mma_acc<bfloat>(output_acc[0][d], vd, wh[0][3]);
            h3_mma_acc<bfloat>(output_acc[1][d], va, wh[1][0]);
            h3_mma_acc<bfloat>(output_acc[1][d], vb, wh[1][1]);
            h3_mma_acc<bfloat>(output_acc[1][d], vc, wh[1][2]);
            h3_mma_acc<bfloat>(output_acc[1][d], vd, wh[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize the finished rows and store bf16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
#pragma unroll
    for (uint blk = 0; blk < 2; ++blk) {
        const float2 rsum = row_sum[blk];
        const float inv0 = rsum.x > 0.0f ? 1.0f / rsum.x : 0.0f;
        const float inv1 = rsum.y > 0.0f ? 1.0f / rsum.y : 0.0f;
        const uint r0 = base + blk * 8 + fn;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            if (r0 < S)
                o_base[ulong(r0) * args.o_row_stride + dim] =
                    h3_f32_to_bf16(output_acc[blk][d].x * inv0);
            if (r0 + 1 < S)
                o_base[ulong(r0 + 1) * args.o_row_stride + dim] =
                    h3_f32_to_bf16(output_acc[blk][d].y * inv1);
        }
    }
}

#endif /* H3_GPU_FAMILY >= 9 (native bf16 flash) */

kernel void h3_sdpa_flash_f16(device const ushort *query [[buffer(0)]],
                              device const ushort *key [[buffer(1)]],
                              device const ushort *value [[buffer(2)]],
                              device ushort *output [[buffer(3)]],
                              constant sdpa_flash_args &args [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128;   // head_dim (host gate)
    constexpr uint N = 32;    // key tile
    constexpr uint KS = 136;  // staged row stride in halves: 128 + 8 pad
    // Staged K tile, token-major with bank-spread rows (17 uint4 per
    // row keeps the padding odd); V is staged dim-major below (E5.1).
    // Each tile is read from device memory once per threadgroup
    // instead of once per simdgroup.
    threadgroup uint4 tg_K[N * KS / 8];
    // E5.1: V staged dim-major (the transpose folded into the
    // cooperative load, E4-style): 136 dim rows x 32 tokens, 64-byte
    // rows keep every lane's eight-token PV read one aligned uint4.
    threadgroup uint4 tg_VT[(D + 8) * N / 8];
    threadgroup ushort *tg_VTs =
        reinterpret_cast<threadgroup ushort *>(tg_VT);

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // Two 8-row blocks per simdgroup: rows base + fn (+1) and
    // base + 8 + fn (+1). Padded rows clamp to the last real row;
    // their outputs are never stored.
    const uint base = tg.x * 64 + sg * 16;
    const uint row0 = base + fn;
    const uint row1 = base + 8 + fn;
    const uint qrow00 = min(row0, S - 1), qrow01 = min(row0 + 1, S - 1);
    const uint qrow10 = min(row1, S - 1), qrow11 = min(row1 + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    // V has the same [row, head, dim] layout as K (raw value buffer;
    // this variant stages it directly, so there is no V^T pre-pass).
    device const ushort *v_base = value + ulong(head) * args.k_head_stride;
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments in registers: [row block][64-dim block][QK step],
    // f16 (row, row+1) pairs — no threadgroup staging.
    uint qreg[2][D / 64][8];
    {
        device const ushort *q0 = q_base + qrow00 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow01 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[0][b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }
    {
        device const ushort *q0 = q_base + qrow10 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow11 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[1][b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles per row block: dimension 8 d + fm of rows (row, row+1).
    float2 output_acc[2][D / 8];
#pragma unroll
    for (uint blk = 0; blk < 2; ++blk)
#pragma unroll
        for (uint d = 0; d < D / 8; ++d)
            output_acc[blk][d] = float2(0.0f);
    // E6.3: the running maximum rides in a packed half pair with the
    // per-tile maximum (a common shift of the max cancels in the
    // normalized softmax, so half costs nothing but the rounding);
    // row_sum stays fp32 — it accumulates over every tile.
    vec<half, 2> row_max[2];
    float2 row_sum[2];
    row_max[0] = vec<half, 2>(-INFINITY);
    row_max[1] = vec<half, 2>(-INFINITY);
    row_sum[0] = float2(0.0f);
    row_sum[1] = float2(0.0f);

    const uint tid = sg * 32 + lane;
    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Cooperative staged load: 32 x 128 halves = 512 uint4, four
        // per thread, K then V. Tail tokens clamp to the last real row
        // (finite; the softmax masks them, and 0 x finite never
        // poisons the PV products).
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint li = tid + 128 * j;
            const uint st = li >> 4;     // staged token 0..31
            const uint chunk = li & 15;  // uint4 column 0..15
            const uint src = min(token_start + st, S - 1);
            const uint4 kw =
                *reinterpret_cast<device const uint4 *>(
                    k_base + ulong(src) * args.k_row_stride + chunk * 8);
            const uint4 vw =
                *reinterpret_cast<device const uint4 *>(
                    v_base + ulong(src) * args.k_row_stride + chunk * 8);
            tg_K[st * 17 + chunk] = kw;
            // Fold the V transpose into staging (E4-style): scatter
            // this token row's eight value halves to their dim-major
            // slots.
            const uint d0 = chunk * 8;
            tg_VTs[(d0 + 0) * N + st] = ushort(vw.x);
            tg_VTs[(d0 + 1) * N + st] = ushort(vw.x >> 16);
            tg_VTs[(d0 + 2) * N + st] = ushort(vw.y);
            tg_VTs[(d0 + 3) * N + st] = ushort(vw.y >> 16);
            tg_VTs[(d0 + 4) * N + st] = ushort(vw.z);
            tg_VTs[(d0 + 5) * N + st] = ushort(vw.z >> 16);
            tg_VTs[(d0 + 6) * N + st] = ushort(vw.w);
            tg_VTs[(d0 + 7) * N + st] = ushort(vw.w >> 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T tiles s: one staged K read per (b, s), shared by both row
        // blocks; each tile sums its (b, t) steps in order.
        float2 scores[2][4];
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk)
#pragma unroll
            for (uint s = 0; s < 4; ++s)
                scores[blk][s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one staged key
                // token, consumed two per QK step.
                const uint token = h3_attn_page_token(fm, s);
                const uint kx = token * 17 + 8 * b + fn;
                const uint4 low = tg_K[kx];
                const uint4 high = tg_K[kx + 1];
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    const vec<half, 2> ka = h3_halves_f16(wa, wb, t & 1);
                    h3_mma_acc<half>(scores[0][s], ka,
                                     h3_pair_f16(qreg[0][b][t]));
                    h3_mma_acc<half>(scores[1][s], ka,
                                     h3_pair_f16(qreg[1][b][t]));
                }
            }

        // Online softmax in the log2 domain: args.scale arrives
        // pre-multiplied by log2(e) (host), so exp2 is the native SFU
        // path. Mask the sequence tail; masked tokens never
        // contribute, whatever the staged buffers hold.
        bool seen[4];
        // E6.3: per-tile max and sum also live packed (see row_max).
        vec<half, 2> local_max[2], local_sum[2];
        vec<half, 2> next_max[2];
        float2 rescale[2];
        // E6: probabilities cast to packed half for the PV MMA (the
        // fp32 row sum below still accumulates the uncast values).
        vec<half, 2> wh[2][4];
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            local_max[blk] = vec<half, 2>(-INFINITY);
            local_sum[blk] = vec<half, 2>(0.0f);
        }
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
#pragma unroll
            for (uint blk = 0; blk < 2; ++blk) {
                const float2 score =
                    scores[blk][s] * float2(args.scale, args.scale);
                scores[blk][s] = float2(seen[s] ? score.x : -INFINITY,
                                        seen[s] ? score.y : -INFINITY);
                local_max[blk] = max(local_max[blk],
                                     vec<half, 2>(half(scores[blk][s].x),
                                                  half(scores[blk][s].y)));
            }
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of these
        // rows live on those lanes. E6.3: one packed shuffle per step.
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            local_max[blk] = max(local_max[blk],
                                 h3_shfl_xor_f16x2(local_max[blk], 2));
            local_max[blk] = max(local_max[blk],
                                 h3_shfl_xor_f16x2(local_max[blk], 4));
            local_max[blk] = max(local_max[blk],
                                 h3_shfl_xor_f16x2(local_max[blk], 16));
            next_max[blk] = max(row_max[blk], local_max[blk]);
        }
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. E6: the packed-half probability feeds
            // the PV MMA; E6.3 also feeds it to the packed row sum, so
            // the denominator uses exactly the values the MMA summed.
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                const vec<half, 2> p(
                    seen[s] ? half(exp2(scores[blk][s].x -
                                        float(next_max[blk].x)))
                            : half(0.0f),
                    seen[s] ? half(exp2(scores[blk][s].y -
                                        float(next_max[blk].y)))
                            : half(0.0f));
                wh[blk][s] = p;
                local_sum[blk] += p;
            }
            local_sum[blk] += h3_shfl_xor_f16x2(local_sum[blk], 2);
            local_sum[blk] += h3_shfl_xor_f16x2(local_sum[blk], 4);
            local_sum[blk] += h3_shfl_xor_f16x2(local_sum[blk], 16);
            rescale[blk] = float2(
                next_max[blk].x == -INFINITY ||
                    next_max[blk].x == row_max[blk].x
                    ? 1.0f
                    : exp2(float(row_max[blk].x - next_max[blk].x)),
                next_max[blk].y == -INFINITY ||
                    next_max[blk].y == row_max[blk].y
                    ? 1.0f
                    : exp2(float(row_max[blk].y - next_max[blk].y)));
            row_sum[blk] = row_sum[blk] * rescale[blk] +
                           float2(float(local_sum[blk].x),
                                  float(local_sum[blk].y));
            row_max[blk] = next_max[blk];
            if (simd_any(rescale[blk].x != 1.0f || rescale[blk].y != 1.0f)) {
#pragma unroll
                for (uint d = 0; d < D / 8; ++d)
                    output_acc[blk][d] *= rescale[blk];
            }
        }

        // O^T tile d += V^T x P^T for both row blocks. tg_VT is
        // dim-major (E5.1), so this lane's eight value tokens (4 fn ..
        // 4 fn + 7) at dimension 8 d + fm are one aligned uint4 read,
        // unpacked in registers into the same four MMA-step pairs
        // (splash: a nested loop leaves the step index dynamic, which
        // costs up to 20% in bf16). E6: operands stay packed half
        // (hardware half x half MMA, fp32 accumulate); P is the
        // wh[] cast from the softmax block.
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            const uint t0 = 4 * fn;
            const uint4 v = tg_VT[(dim * N + t0) / 8];
            const vec<half, 2> va(as_type<half>(ushort(v.x)),
                                  as_type<half>(ushort(v.y)));
            const vec<half, 2> vb(as_type<half>(ushort(v.x >> 16)),
                                  as_type<half>(ushort(v.y >> 16)));
            const vec<half, 2> vc(as_type<half>(ushort(v.z)),
                                  as_type<half>(ushort(v.w)));
            const vec<half, 2> vd(as_type<half>(ushort(v.z >> 16)),
                                  as_type<half>(ushort(v.w >> 16)));
            h3_mma_acc<half>(output_acc[0][d], va, wh[0][0]);
            h3_mma_acc<half>(output_acc[0][d], vb, wh[0][1]);
            h3_mma_acc<half>(output_acc[0][d], vc, wh[0][2]);
            h3_mma_acc<half>(output_acc[0][d], vd, wh[0][3]);
            h3_mma_acc<half>(output_acc[1][d], va, wh[1][0]);
            h3_mma_acc<half>(output_acc[1][d], vb, wh[1][1]);
            h3_mma_acc<half>(output_acc[1][d], vc, wh[1][2]);
            h3_mma_acc<half>(output_acc[1][d], vd, wh[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize the finished rows and store fp16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
#pragma unroll
    for (uint blk = 0; blk < 2; ++blk) {
        const float2 rsum = row_sum[blk];
        const float inv0 = rsum.x > 0.0f ? 1.0f / rsum.x : 0.0f;
        const float inv1 = rsum.y > 0.0f ? 1.0f / rsum.y : 0.0f;
        const uint r0 = base + blk * 8 + fn;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            if (r0 < S)
                o_base[ulong(r0) * args.o_row_stride + dim] =
                    h3_f32_to_f16(output_acc[blk][d].x * inv0);
            if (r0 + 1 < S)
                o_base[ulong(r0 + 1) * args.o_row_stride + dim] =
                    h3_f32_to_f16(output_acc[blk][d].y * inv1);
        }
    }
}


// E8.2 (2026-12-11): the staged bf16 twin — the staged f16 kernel's
// structure (128 threads, four simdgroups, 64 query rows as two 8-row
// blocks per lane, K/V staged per 32-key tile in 17,408 B, two
// barriers per tile) carrying the fp32-MMA math (the bf16-emu route)
// of the device-direct bf16 kernel. bf16 has no matrix unit on Apple7,
// so there is nothing
// to gain from packed operands: h3_pair_bf16_emu/h3_halves_bf16_emu widen
// by shifting the exponent into place, and the softmax runs fp32 with
// exp2 (the host pre-multiplies the scale by log2(e) on the staged-V
// path). This exists because the direct structure re-reads K/V once
// per simdgroup: at 57,600 it reads 4.83 TF against this structure's
// traffic, which is why f16 routes above 16,384 as well. Same gate,
// same host dispatch, same V^T pre-pass.

kernel void h3_sdpa_flash_emu_staged_bf16(device const ushort *query [[buffer(0)]],
                              device const ushort *key [[buffer(1)]],
                              device const ushort *value [[buffer(2)]],
                              device ushort *output [[buffer(3)]],
                              constant sdpa_flash_args &args [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128;   // head_dim (host gate)
    constexpr uint N = 32;    // key tile
    constexpr uint KS = 136;  // staged row stride in halves: 128 + 8 pad
    // Staged K tile, token-major with bank-spread rows (17 uint4 per
    // row keeps the padding odd); V is staged dim-major below (E5.1).
    // Each tile is read from device memory once per threadgroup
    // instead of once per simdgroup.
    threadgroup uint4 tg_K[N * KS / 8];
    // E5.1: V staged dim-major (the transpose folded into the
    // cooperative load, E4-style): 136 dim rows x 32 tokens, 64-byte
    // rows keep every lane's eight-token PV read one aligned uint4.
    threadgroup uint4 tg_VT[(D + 8) * N / 8];
    threadgroup ushort *tg_VTs =
        reinterpret_cast<threadgroup ushort *>(tg_VT);

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // Two 8-row blocks per simdgroup: rows base + fn (+1) and
    // base + 8 + fn (+1). Padded rows clamp to the last real row;
    // their outputs are never stored.
    const uint base = tg.x * 64 + sg * 16;
    const uint row0 = base + fn;
    const uint row1 = base + 8 + fn;
    const uint qrow00 = min(row0, S - 1), qrow01 = min(row0 + 1, S - 1);
    const uint qrow10 = min(row1, S - 1), qrow11 = min(row1 + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    // V has the same [row, head, dim] layout as K (raw value buffer;
    // this variant stages it directly, so there is no V^T pre-pass).
    device const ushort *v_base = value + ulong(head) * args.k_head_stride;
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments in registers: [row block][64-dim block][QK step],
    // f16 (row, row+1) pairs — no threadgroup staging.
    uint qreg[2][D / 64][8];
    {
        device const ushort *q0 = q_base + qrow00 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow01 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[0][b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }
    {
        device const ushort *q0 = q_base + qrow10 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow11 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[1][b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles per row block: dimension 8 d + fm of rows (row, row+1).
    float2 output_acc[2][D / 8];
#pragma unroll
    for (uint blk = 0; blk < 2; ++blk)
#pragma unroll
        for (uint d = 0; d < D / 8; ++d)
            output_acc[blk][d] = float2(0.0f);
    // E6.3: the running maximum rides in a packed half pair with the
    // per-tile maximum (a common shift of the max cancels in the
    // normalized softmax, so half costs nothing but the rounding);
    // row_sum stays fp32 — it accumulates over every tile.
    float2 row_max[2];
    float2 row_sum[2];
    row_max[0] = float2(-INFINITY);
    row_max[1] = float2(-INFINITY);
    row_sum[0] = float2(0.0f);
    row_sum[1] = float2(0.0f);

    const uint tid = sg * 32 + lane;
    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Cooperative staged load: 32 x 128 halves = 512 uint4, four
        // per thread, K then V. Tail tokens clamp to the last real row
        // (finite; the softmax masks them, and 0 x finite never
        // poisons the PV products).
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint li = tid + 128 * j;
            const uint st = li >> 4;     // staged token 0..31
            const uint chunk = li & 15;  // uint4 column 0..15
            const uint src = min(token_start + st, S - 1);
            const uint4 kw =
                *reinterpret_cast<device const uint4 *>(
                    k_base + ulong(src) * args.k_row_stride + chunk * 8);
            const uint4 vw =
                *reinterpret_cast<device const uint4 *>(
                    v_base + ulong(src) * args.k_row_stride + chunk * 8);
            tg_K[st * 17 + chunk] = kw;
            // Fold the V transpose into staging (E4-style): scatter
            // this token row's eight value halves to their dim-major
            // slots.
            const uint d0 = chunk * 8;
            tg_VTs[(d0 + 0) * N + st] = ushort(vw.x);
            tg_VTs[(d0 + 1) * N + st] = ushort(vw.x >> 16);
            tg_VTs[(d0 + 2) * N + st] = ushort(vw.y);
            tg_VTs[(d0 + 3) * N + st] = ushort(vw.y >> 16);
            tg_VTs[(d0 + 4) * N + st] = ushort(vw.z);
            tg_VTs[(d0 + 5) * N + st] = ushort(vw.z >> 16);
            tg_VTs[(d0 + 6) * N + st] = ushort(vw.w);
            tg_VTs[(d0 + 7) * N + st] = ushort(vw.w >> 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T tiles s: one staged K read per (b, s), shared by both row
        // blocks; each tile sums its (b, t) steps in order.
        float2 scores[2][4];
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk)
#pragma unroll
            for (uint s = 0; s < 4; ++s)
                scores[blk][s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one staged key
                // token, consumed two per QK step.
                const uint token = h3_attn_page_token(fm, s);
                const uint kx = token * 17 + 8 * b + fn;
                const uint4 low = tg_K[kx];
                const uint4 high = tg_K[kx + 1];
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    const float2 ka = h3_halves_bf16_emu(wa, wb, t & 1);
                    h3_mma_acc(scores[0][s], ka,
                                     h3_pair_bf16_emu(qreg[0][b][t]));
                    h3_mma_acc(scores[1][s], ka,
                                     h3_pair_bf16_emu(qreg[1][b][t]));
                }
            }

        // Online softmax in the log2 domain: args.scale arrives
        // pre-multiplied by log2(e) (host), so exp2 is the native SFU
        // path. Mask the sequence tail; masked tokens never
        // contribute, whatever the staged buffers hold.
        bool seen[4];
        // bf16 has no matrix unit on Apple7, so this kernel is fp32 MMA
        // end to end — the bf16-emu route (h3_bf16_* widen by shifting
        // the exponent into place). The packed-half reductions E6.3
        // added exist to halve
        // the shuffle count feeding half x half MMA; there is no packed
        // operand here, so the softmax is plain fp32 — the same choice
        // the device-direct bf16 kernel makes, which keeps the two bf16
        // structures agreeing to the storage ulp.
        float2 local_max[2], local_sum[2];
        float2 next_max[2];
        float2 rescale[2];
        // Probabilities stay fp32 for both the denominator and the PV
        // MMA (the direct kernel's choice; bf16 P would lose mantissa).
        float2 wh[2][4];
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            local_max[blk] = float2(-INFINITY);
            local_sum[blk] = float2(0.0f);
        }
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
#pragma unroll
            for (uint blk = 0; blk < 2; ++blk) {
                const float2 score =
                    scores[blk][s] * float2(args.scale, args.scale);
                scores[blk][s] = float2(seen[s] ? score.x : -INFINITY,
                                        seen[s] ? score.y : -INFINITY);
                local_max[blk] = max(local_max[blk], scores[blk][s]);
            }
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of these
        // rows live on those lanes.
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            local_max[blk] = max(local_max[blk],
                                 simd_shuffle_xor(local_max[blk], 2));
            local_max[blk] = max(local_max[blk],
                                 simd_shuffle_xor(local_max[blk], 4));
            local_max[blk] = max(local_max[blk],
                                 simd_shuffle_xor(local_max[blk], 16));
            next_max[blk] = max(row_max[blk], local_max[blk]);
        }
#pragma unroll
        for (uint blk = 0; blk < 2; ++blk) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. args.scale arrives pre-multiplied by
            // log2(e) on the host (staged-V path), so exp2 is native.
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                const float2 p(
                    seen[s] ? exp2(scores[blk][s].x - next_max[blk].x)
                            : 0.0f,
                    seen[s] ? exp2(scores[blk][s].y - next_max[blk].y)
                            : 0.0f);
                wh[blk][s] = p;
                local_sum[blk] += p;
            }
            local_sum[blk] += simd_shuffle_xor(local_sum[blk], 2);
            local_sum[blk] += simd_shuffle_xor(local_sum[blk], 4);
            local_sum[blk] += simd_shuffle_xor(local_sum[blk], 16);
            rescale[blk] = float2(
                next_max[blk].x == -INFINITY ||
                        next_max[blk].x == row_max[blk].x
                    ? 1.0f : exp2(row_max[blk].x - next_max[blk].x),
                next_max[blk].y == -INFINITY ||
                        next_max[blk].y == row_max[blk].y
                    ? 1.0f : exp2(row_max[blk].y - next_max[blk].y));
            row_sum[blk] = row_sum[blk] * rescale[blk] + local_sum[blk];
            row_max[blk] = next_max[blk];
        }
        if (simd_any(rescale[0].x != 1.0f || rescale[0].y != 1.0f ||
                     rescale[1].x != 1.0f || rescale[1].y != 1.0f)) {
#pragma unroll
            for (uint blk = 0; blk < 2; ++blk)
#pragma unroll
                for (uint d = 0; d < D / 8; ++d)
                    output_acc[blk][d] *= rescale[blk];
        }

        // O^T tile d += V^T x P^T for both row blocks. tg_VT is
        // dim-major (E5.1), so this lane's eight value tokens (4 fn ..
        // 4 fn + 7) at dimension 8 d + fm are one aligned uint4 read,
        // unpacked in registers into the same four MMA-step pairs
        // (splash: a nested loop leaves the step index dynamic, which
        // costs up to 20% in bf16). E6: operands stay packed half
        // (hardware half x half MMA, fp32 accumulate); P is the
        // wh[] cast from the softmax block.
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            const uint t0 = 4 * fn;
            const uint4 v = tg_VT[(dim * N + t0) / 8];
            const float2 va = h3_halves_bf16_emu(v.x, v.y, false);
            const float2 vb = h3_halves_bf16_emu(v.x, v.y, true);
            const float2 vc = h3_halves_bf16_emu(v.z, v.w, false);
            const float2 vd = h3_halves_bf16_emu(v.z, v.w, true);
            h3_mma_acc(output_acc[0][d], va, wh[0][0]);
            h3_mma_acc(output_acc[0][d], vb, wh[0][1]);
            h3_mma_acc(output_acc[0][d], vc, wh[0][2]);
            h3_mma_acc(output_acc[0][d], vd, wh[0][3]);
            h3_mma_acc(output_acc[1][d], va, wh[1][0]);
            h3_mma_acc(output_acc[1][d], vb, wh[1][1]);
            h3_mma_acc(output_acc[1][d], vc, wh[1][2]);
            h3_mma_acc(output_acc[1][d], vd, wh[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize the finished rows and store bf16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
#pragma unroll
    for (uint blk = 0; blk < 2; ++blk) {
        const float2 rsum = row_sum[blk];
        const float inv0 = rsum.x > 0.0f ? 1.0f / rsum.x : 0.0f;
        const float inv1 = rsum.y > 0.0f ? 1.0f / rsum.y : 0.0f;
        const uint r0 = base + blk * 8 + fn;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            if (r0 < S)
                o_base[ulong(r0) * args.o_row_stride + dim] =
                    h3_f32_to_bf16(output_acc[blk][d].x * inv0);
            if (r0 + 1 < S)
                o_base[ulong(r0 + 1) * args.o_row_stride + dim] =
                    h3_f32_to_bf16(output_acc[blk][d].y * inv1);
        }
    }
}

// =====================================================================
// K7 increment 15b: the eight-simdgroup staged structure at D=128 —
// inc 15's finding (the f32 D=64 port needed eight warps AND staged
// operands; four-sg staged ran the MMAs at ~6.7 cycles each, the
// device-direct port latency-serialized its value loads) applied to
// the emulated bf16 route. The emu direct kernel already runs eight
// simdgroups but reads K/V straight from device memory: it holds
// 6.7 TF at short sequences yet declines monotonically with S (2.78
// at 131,072 — E11.1), because every threadgroup restreams the whole
// head's K/V. The four-sg staged kernel holds ~4.5 flat but cannot
// hide the MMA issue latency at four warps. This kernel takes the
// staged tile (K token-major, V dim-major with the transpose folded
// into the cooperative load — each tile read once per threadgroup)
// and runs it at eight simdgroups / 256 threads / one row pair per
// lane, the combination neither existing structure has.
//
// The fragment algebra is h3_sdpa_flash_emu_staged_bf16's, line for
// line minus the row-block dimension: bf16 operands widen to exact
// fp32 by bit shift, fp32 MMAs, fp32 online softmax in the exp2
// domain (the staged host contract pre-multiplies the scale by
// log2(e)), probabilities stay fp32 for both the denominator and
// the PV MMA. The cooperative load moves the token index to the low
// bits (st = li & 31) so the V scatter's consecutive lanes hit
// consecutive banks — the four-sg kernel's mapping (token in the
// high bits) puts all sixteen chunk lanes of a scatter step on one
// bank pair. Threadgroup memory is 17.4 KiB, the same budget; never
// exceed 12 simdgroups for this family (the Apple7 driver silently
// drops the dispatch at thirteen, measured 2026-12-10) — this uses
// eight. Grid: {ceil(sequence / 64), heads}, 256 threads.
// =====================================================================

kernel void h3_sdpa_flash_staged8_emu_bf16(device const ushort *query [[buffer(0)]],
                               device const ushort *key [[buffer(1)]],
                               device const ushort *value [[buffer(2)]],
                               device ushort *output [[buffer(3)]],
                               constant sdpa_flash_args &args [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128;   // head_dim (host gate)
    constexpr uint N = 32;    // key tile
    constexpr uint KS = 136;  // staged row stride in halves: 128 + 8 pad
    // Staged K tile, token-major with bank-spread rows (17 uint4 per
    // row keeps the padding odd); V staged dim-major below (E5.1).
    // Each tile is read from device memory once per threadgroup
    // instead of once per simdgroup.
    threadgroup uint4 tg_K[N * KS / 8];
    threadgroup uint4 tg_VT[(D + 8) * N / 8];
    threadgroup ushort *tg_VTs =
        reinterpret_cast<threadgroup ushort *>(tg_VT);

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // This lane's fused query rows are row and row + 1, the columns
    // of its fragments (as the direct family's tile). Padded rows
    // clamp to the last real row; their outputs are never stored.
    const uint row = tg.x * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    // V has the same [row, head, dim] layout as K (raw value buffer;
    // this variant stages it directly, so there is no V^T pre-pass).
    device const ushort *v_base = value + ulong(head) * args.k_head_stride;
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments in registers: [64-dim block][QK step], bf16
    // (row, row+1) pairs — no threadgroup staging.
    uint qreg[D / 64][8];
    {
        device const ushort *q0 = q_base + qrow0 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow1 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles: dimension 8 d + fm of rows (row, row+1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    float2 row_max(-INFINITY), row_sum(0.0f);

    const uint tid = sg * 32 + lane;
    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Cooperative staged load: 32 x 128 halves = 512 uint4 each
        // for K and V, two per thread apiece. The token index rides
        // the low bits (st = li & 31) so the V scatter's consecutive
        // lanes hit consecutive banks. Tail tokens clamp to the last
        // real row (finite; the softmax masks them, and 0 x finite
        // never poisons the PV products).
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint li = tid + 256 * j;   // 0..511
            const uint st = li & 31;         // staged token 0..31
            const uint chunk = li >> 5;      // uint4 column 0..15
            const uint src = min(token_start + st, S - 1);
            const uint4 kw =
                *reinterpret_cast<device const uint4 *>(
                    k_base + ulong(src) * args.k_row_stride + chunk * 8);
            tg_K[st * (KS / 8) + chunk] = kw;
        }
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint li = tid + 256 * j;
            const uint st = li & 31;
            const uint chunk = li >> 5;
            const uint src = min(token_start + st, S - 1);
            const uint4 vw =
                *reinterpret_cast<device const uint4 *>(
                    v_base + ulong(src) * args.k_row_stride + chunk * 8);
            // Fold the V transpose into staging (E4-style): scatter
            // this token row's eight value halves to their dim-major
            // slots.
            const uint d0 = chunk * 8;
            tg_VTs[(d0 + 0) * N + st] = ushort(vw.x);
            tg_VTs[(d0 + 1) * N + st] = ushort(vw.x >> 16);
            tg_VTs[(d0 + 2) * N + st] = ushort(vw.y);
            tg_VTs[(d0 + 3) * N + st] = ushort(vw.y >> 16);
            tg_VTs[(d0 + 4) * N + st] = ushort(vw.z);
            tg_VTs[(d0 + 5) * N + st] = ushort(vw.z >> 16);
            tg_VTs[(d0 + 6) * N + st] = ushort(vw.w);
            tg_VTs[(d0 + 7) * N + st] = ushort(vw.w >> 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T tiles s: one staged K read per (b, s); each tile sums
        // its (b, t) steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one staged key
                // token, consumed two per QK step.
                const uint token = h3_attn_page_token(fm, s);
                const uint kx = token * (KS / 8) + 8 * b + fn;
                const uint4 low = tg_K[kx];
                const uint4 high = tg_K[kx + 1];
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    const float2 ka = h3_halves_bf16_emu(wa, wb, t & 1);
                    h3_mma_acc(scores[s], ka,
                                     h3_pair_bf16_emu(qreg[b][t]));
                }
            }

        // Online softmax in the log2 domain: args.scale arrives
        // pre-multiplied by log2(e) (staged host contract), so exp2
        // is the native SFU path. Mask the sequence tail; masked
        // tokens never contribute, whatever the staged buffers hold.
        // fp32 end to end, as the emu route's other structures do.
        bool seen[4];
        float2 local_max(-INFINITY), local_sum(0.0f);
        // Probabilities stay fp32 for both the denominator and the
        // PV MMA (the direct kernel's choice; bf16 P would lose
        // mantissa).
        float2 wh[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(seen[s] ? score.x : -INFINITY,
                               seen[s] ? score.y : -INFINITY);
            local_max = max(local_max, scores[s]);
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of
        // these rows live on those lanes.
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 4));
        local_max = max(local_max, simd_shuffle_xor(local_max, 16));
        const float2 next_max = max(row_max, local_max);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn].
            float2 p(seen[s] ? exp2(scores[s].x - next_max.x) : 0.0f,
                     seen[s] ? exp2(scores[s].y - next_max.y) : 0.0f);
            wh[s] = p;
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 4);
        local_sum += simd_shuffle_xor(local_sum, 16);
        const float2 rescale(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f : exp2(row_max.x - next_max.x),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f : exp2(row_max.y - next_max.y));
        row_sum = row_sum * rescale + local_sum;
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T x P^T. tg_VT is dim-major (E5.1), so this
        // lane's eight value tokens (4 fn .. 4 fn + 7) at dimension
        // 8 d + fm are one aligned uint4 read, unpacked in registers
        // into the same four MMA-step pairs the staged family uses.
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            const uint t0 = 4 * fn;
            const uint4 v = tg_VT[(dim * N + t0) / 8];
            const float2 va = h3_halves_bf16_emu(v.x, v.y, false);
            const float2 vb = h3_halves_bf16_emu(v.x, v.y, true);
            const float2 vc = h3_halves_bf16_emu(v.z, v.w, false);
            const float2 vd = h3_halves_bf16_emu(v.z, v.w, true);
            h3_mma_acc(output_acc[d], va, wh[0]);
            h3_mma_acc(output_acc[d], vb, wh[1]);
            h3_mma_acc(output_acc[d], vc, wh[2]);
            h3_mma_acc(output_acc[d], vd, wh[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize the finished rows and store bf16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].x * inv0);
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].y * inv1);
    }
}

// =====================================================================
// K7 increment 16: the emulated eight-sg staged structure at D=72 —
// the Qwen vision encoder's attention (bf16, 16 heads, non-causal,
// batch 1, head_dim 72 = 64 + 8). 72 is not a multiple of the
// family's 64-dimension QK block, so this instantiation zero-pads to
// the D=128 block shape: the staged K row keeps the 136-half stride
// (the b=1 MMA reads its columns 8..15) and the columns for dims
// 72..127 are zero-filled at staging time, so the second QK block
// computes the real tail (dims 64..71 — the fn=0 lanes' low uint4,
// block-local dims 0..7) plus structural zeros; the guarded Q load
// reads zero for dims >= 72 instead of past the 72-half device row.
// The PV side needs no padding: 72 = 9 x 8 dimension tiles, and the
// dim-major V staging loads only the nine real uint4 chunks per
// token. Numerics are h3_sdpa_flash_staged8_emu_bf16's line for line
// (bf16 widens to exact fp32 by bit shift, fp32 MMAs, fp32 online
// softmax in the exp2 domain, fp32 probabilities for the denominator
// and the PV MMA alike). The b=1 block's QK steps t >= 4 read
// structurally zero operands (block-local dims 8..13 are past the
// 8-dim tail) — skipping them is a measured follow-up, not part of
// this instantiation. Threadgroup memory ~13.7 KiB (K 8.5 + V^T 5.0);
// never exceed 12 simdgroups for this family (the Apple7 driver
// silently drops the dispatch at thirteen, measured 2026-12-10) —
// this uses eight. Grid: {ceil(sequence / 64), heads}, 256 threads.
// =====================================================================

kernel void h3_sdpa_flash_d72_staged8_emu_bf16(device const ushort *query [[buffer(0)]],
                               device const ushort *key [[buffer(1)]],
                               device const ushort *value [[buffer(2)]],
                               device ushort *output [[buffer(3)]],
                               constant sdpa_flash_args &args [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 72;    // head_dim (host gate)
    constexpr uint N = 32;    // key tile
    constexpr uint KS = 136;  // staged row stride in halves: 72 real + zero
                              // pad to 128, + 8 bank pad
    // Staged K tile, token-major with bank-spread rows (17 uint4 per
    // row keeps the padding odd); V staged dim-major below (E5.1).
    // Each tile is read from device memory once per threadgroup
    // instead of once per simdgroup.
    threadgroup uint4 tg_K[N * KS / 8];
    threadgroup uint4 tg_VT[(D + 8) * N / 8];
    threadgroup ushort *tg_VTs =
        reinterpret_cast<threadgroup ushort *>(tg_VT);

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // This lane's fused query rows are row and row + 1, the columns
    // of its fragments (as the direct family's tile). Padded rows
    // clamp to the last real row; their outputs are never stored.
    const uint row = tg.x * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    // V has the same [row, head, dim] layout as K (raw value buffer;
    // this variant stages it directly, so there is no V^T pre-pass).
    device const ushort *v_base = value + ulong(head) * args.k_head_stride;
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments in registers: [64-dim block][QK step], bf16
    // (row, row+1) pairs — no threadgroup staging.
    uint qreg[(D + 63) / 64][8];
    {
        device const ushort *q0 = q_base + qrow0 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow1 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < (D + 63) / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                // D=72: the tail block's dims >= 72 are structural
                // zeros on the K side; the device row ends at 72, so
                // the load is guarded — zero, never out of bounds.
                // (A D=128 instantiation needs no guard: d < 128.)
                ushort qa = 0, qb = 0;
                if (d < D) {
                    qa = q0[d];
                    qb = q1[d];
                }
                qreg[b][t] = uint(qa) | (uint(qb) << 16);
            }
    }

    // O^T tiles: dimension 8 d + fm of rows (row, row+1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    float2 row_max(-INFINITY), row_sum(0.0f);

    const uint tid = sg * 32 + lane;
    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Cooperative staged load: two uint4 per thread apiece for K
        // and V. D=72: chunks 0..8 carry the 72 real halves (K's
        // chunks 9..15 are zero-filled; V's are skipped — the PV loop
        // never reads past dim 72). The token index rides the low
        // bits (st = li & 31) so the V scatter's consecutive lanes hit
        // consecutive banks. Tail tokens clamp to the last real row
        // (finite; the softmax masks them, and 0 x finite never
        // poisons the PV products).
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint li = tid + 256 * j;   // 0..511
            const uint st = li & 31;         // staged token 0..31
            const uint chunk = li >> 5;      // uint4 column 0..15
            const uint src = min(token_start + st, S - 1);
            // D=72: chunks >= D/8 (dims >= 72) are zero-filled — the
            // b=1 QK block reads them as structural zeros. The guard
            // keeps the load inside the 72-half device row.
            uint4 kw;
            if (chunk < D / 8)
                kw = *reinterpret_cast<device const uint4 *>(
                    k_base + ulong(src) * args.k_row_stride + chunk * 8);
            else
                kw = uint4(0);
            tg_K[st * (KS / 8) + chunk] = kw;
        }
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint li = tid + 256 * j;
            const uint st = li & 31;
            const uint chunk = li >> 5;
            const uint src = min(token_start + st, S - 1);
            // D=72: chunks >= D/8 (dims >= 72) are never staged — the
            // PV loop reads only dims < D, and the guard keeps the
            // load inside the 72-half device row.
            if (chunk < D / 8) {
                const uint4 vw =
                    *reinterpret_cast<device const uint4 *>(
                        v_base + ulong(src) * args.k_row_stride +
                        chunk * 8);
                // Fold the V transpose into staging (E4-style):
                // scatter this token row's eight value halves to
                // their dim-major slots.
                const uint d0 = chunk * 8;
                tg_VTs[(d0 + 0) * N + st] = ushort(vw.x);
                tg_VTs[(d0 + 1) * N + st] = ushort(vw.x >> 16);
                tg_VTs[(d0 + 2) * N + st] = ushort(vw.y);
                tg_VTs[(d0 + 3) * N + st] = ushort(vw.y >> 16);
                tg_VTs[(d0 + 4) * N + st] = ushort(vw.z);
                tg_VTs[(d0 + 5) * N + st] = ushort(vw.z >> 16);
                tg_VTs[(d0 + 6) * N + st] = ushort(vw.w);
                tg_VTs[(d0 + 7) * N + st] = ushort(vw.w >> 16);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T tiles s: one staged K read per (b, s); each tile sums
        // its (b, t) steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < (D + 63) / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one staged key
                // token, consumed two per QK step.
                const uint token = h3_attn_page_token(fm, s);
                const uint kx = token * (KS / 8) + 8 * b + fn;
                const uint4 low = tg_K[kx];
                const uint4 high = tg_K[kx + 1];
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    // D=72: the tail block's steps t >= 4 read
                    // structural zero operands (block-local dims
                    // 8..13 are past the 8-dim tail — zero-filled
                    // K columns and guarded Q load), so they are
                    // skipped; the b loop's compile-time bound lets
                    // this fold per block.
                    if (b != 0 && t >= 4) continue;
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    const float2 ka = h3_halves_bf16_emu(wa, wb, t & 1);
                    h3_mma_acc(scores[s], ka,
                                     h3_pair_bf16_emu(qreg[b][t]));
                }
            }

        // Online softmax in the log2 domain: args.scale arrives
        // pre-multiplied by log2(e) (staged host contract), so exp2
        // is the native SFU path. Mask the sequence tail; masked
        // tokens never contribute, whatever the staged buffers hold.
        // fp32 end to end, as the emu route's other structures do.
        bool seen[4];
        float2 local_max(-INFINITY), local_sum(0.0f);
        // Probabilities stay fp32 for both the denominator and the
        // PV MMA (the direct kernel's choice; bf16 P would lose
        // mantissa).
        float2 wh[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(seen[s] ? score.x : -INFINITY,
                               seen[s] ? score.y : -INFINITY);
            local_max = max(local_max, scores[s]);
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of
        // these rows live on those lanes.
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 4));
        local_max = max(local_max, simd_shuffle_xor(local_max, 16));
        const float2 next_max = max(row_max, local_max);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn].
            float2 p(seen[s] ? exp2(scores[s].x - next_max.x) : 0.0f,
                     seen[s] ? exp2(scores[s].y - next_max.y) : 0.0f);
            wh[s] = p;
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 4);
        local_sum += simd_shuffle_xor(local_sum, 16);
        const float2 rescale(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f : exp2(row_max.x - next_max.x),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f : exp2(row_max.y - next_max.y));
        row_sum = row_sum * rescale + local_sum;
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T x P^T. tg_VT is dim-major (E5.1), so this
        // lane's eight value tokens (4 fn .. 4 fn + 7) at dimension
        // 8 d + fm are one aligned uint4 read, unpacked in registers
        // into the same four MMA-step pairs the staged family uses.
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            const uint t0 = 4 * fn;
            const uint4 v = tg_VT[(dim * N + t0) / 8];
            const float2 va = h3_halves_bf16_emu(v.x, v.y, false);
            const float2 vb = h3_halves_bf16_emu(v.x, v.y, true);
            const float2 vc = h3_halves_bf16_emu(v.z, v.w, false);
            const float2 vd = h3_halves_bf16_emu(v.z, v.w, true);
            h3_mma_acc(output_acc[d], va, wh[0]);
            h3_mma_acc(output_acc[d], vb, wh[1]);
            h3_mma_acc(output_acc[d], vc, wh[2]);
            h3_mma_acc(output_acc[d], vd, wh[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize the finished rows and store bf16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].x * inv0);
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].y * inv1);
    }
}
// =====================================================================
// K7 inc 36: the D=64 (4b Qwen vision encoder) twin of the D=72
// emulated staged kernel. 64 is exactly one QK block, so the clone
// is the d72 body minus its tail: no zero-padded staged chunks, no
// guarded Q load, no tail-step skip — the Q-side form is the D=128
// kernel's unguarded one. Staged row stride KS = 72 halves (64 real
// + 8 bank pad): nine uint4 per row keeps the padding odd, the same
// bank discipline as the 128/136 and 72/136 strides. The pad uint4
// is never written nor read — the QK reads at most chunks fn and
// fn + 1 with fn <= 6 — and one staging pass covers the eight real
// chunks exactly (256 threads, one uint4 each per token tile).
// Same family limits as the d72 entry: family 7+ (families 7-8 are
// the only bf16 vision route; family 9+ runs the emu until the
// native D-twin A/B says otherwise), never exceed 12 simdgroups;
// grid {ceil(sequence / 64), heads}, 256 threads.
// =====================================================================

kernel void h3_sdpa_flash_d64_staged8_emu_bf16(device const ushort *query [[buffer(0)]],
                               device const ushort *key [[buffer(1)]],
                               device const ushort *value [[buffer(2)]],
                               device ushort *output [[buffer(3)]],
                               constant sdpa_flash_args &args [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 64;    // head_dim (host gate)
    constexpr uint N = 32;    // key tile
    constexpr uint KS = 72;   // staged row stride in halves: 64 real
                              // + 8 bank pad (nine uint4, odd)
    // Staged K tile, token-major with bank-spread rows (nine uint4 per
    // row keeps the padding odd); V staged dim-major below (E5.1).
    // Each tile is read from device memory once per threadgroup
    // instead of once per simdgroup.
    threadgroup uint4 tg_K[N * KS / 8];
    threadgroup uint4 tg_VT[(D + 8) * N / 8];
    threadgroup ushort *tg_VTs =
        reinterpret_cast<threadgroup ushort *>(tg_VT);

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // This lane's fused query rows are row and row + 1, the columns
    // of its fragments (as the direct family's tile). Padded rows
    // clamp to the last real row; their outputs are never stored.
    const uint row = tg.x * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    // V has the same [row, head, dim] layout as K (raw value buffer;
    // this variant stages it directly, so there is no V^T pre-pass).
    device const ushort *v_base = value + ulong(head) * args.k_head_stride;
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments in registers: one 64-dim block; every step's
    // dimension is < 64, so the load is unguarded (the D=128
    // kernel's form) — no tail, no zeros.
    uint qreg[1][8];
    {
        device const ushort *q0 = q_base + qrow0 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow1 * args.q_row_stride;
#pragma unroll
        for (uint t = 0; t < 8; ++t) {
            const uint d = h3_attn_block_dimension(fm, t);
            qreg[0][t] = uint(q0[d]) | (uint(q1[d]) << 16);
        }
    }

    // O^T tiles: dimension 8 d + fm of rows (row, row + 1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    float2 row_max(-INFINITY), row_sum(0.0f);

    const uint tid = sg * 32 + lane;
    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Cooperative staged load: one uint4 per thread apiece for K
        // and V — 256 threads cover the 32 x 8 real chunks exactly.
        // The token index rides the low bits (st = tid & 31) so the
        // V scatter's consecutive lanes hit consecutive banks. Tail
        // tokens clamp to the last real row (finite; the softmax
        // masks them, and 0 x finite never poisons the PV products).
        {
            const uint st = tid & 31;         // staged token 0..31
            const uint chunk = tid >> 5;      // uint4 column 0..7
            const uint src = min(token_start + st, S - 1);
            tg_K[st * (KS / 8) + chunk] =
                *reinterpret_cast<device const uint4 *>(
                    k_base + ulong(src) * args.k_row_stride + chunk * 8);
        }
        {
            const uint st = tid & 31;
            const uint chunk = tid >> 5;
            const uint src = min(token_start + st, S - 1);
            const uint4 vw =
                *reinterpret_cast<device const uint4 *>(
                    v_base + ulong(src) * args.k_row_stride +
                    chunk * 8);
            // Fold the V transpose into staging (E4-style):
            // scatter this token row's eight value halves to
            // their dim-major slots.
            const uint d0 = chunk * 8;
            tg_VTs[(d0 + 0) * N + st] = ushort(vw.x);
            tg_VTs[(d0 + 1) * N + st] = ushort(vw.x >> 16);
            tg_VTs[(d0 + 2) * N + st] = ushort(vw.y);
            tg_VTs[(d0 + 3) * N + st] = ushort(vw.y >> 16);
            tg_VTs[(d0 + 4) * N + st] = ushort(vw.z);
            tg_VTs[(d0 + 5) * N + st] = ushort(vw.z >> 16);
            tg_VTs[(d0 + 6) * N + st] = ushort(vw.w);
            tg_VTs[(d0 + 7) * N + st] = ushort(vw.w >> 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T tiles s: one staged K read per (b, s); each tile sums
        // its (b, t) steps in order. One block — no tail skip.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < (D + 63) / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one staged key
                // token, consumed two per QK step. All eight real
                // chunks carry data — no zero-filled tail exists at
                // D=64.
                const uint token = h3_attn_page_token(fm, s);
                const uint kx = token * (KS / 8) + 8 * b + fn;
                const uint4 low = tg_K[kx];
                const uint4 high = tg_K[kx + 1];
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    const float2 ka = h3_halves_bf16_emu(wa, wb, t & 1);
                    h3_mma_acc(scores[s], ka,
                                     h3_pair_bf16_emu(qreg[b][t]));
                }
            }

        // Online softmax in the log2 domain: args.scale arrives
        // pre-multiplied by log2(e) (staged host contract), so exp2
        // is the native SFU path. Mask the sequence tail; masked
        // tokens never contribute, whatever the staged buffers hold.
        // fp32 end to end, as the emu route's other structures do.
        bool seen[4];
        float2 local_max(-INFINITY), local_sum(0.0f);
        // Probabilities stay fp32 for both the denominator and the
        // PV MMA (the direct kernel's choice; bf16 P would lose
        // mantissa).
        float2 wh[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(seen[s] ? score.x : -INFINITY,
                               seen[s] ? score.y : -INFINITY);
            local_max = max(local_max, scores[s]);
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of
        // these rows live on those lanes.
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 4));
        local_max = max(local_max, simd_shuffle_xor(local_max, 16));
        const float2 next_max = max(row_max, local_max);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn].
            float2 p(seen[s] ? exp2(scores[s].x - next_max.x) : 0.0f,
                     seen[s] ? exp2(scores[s].y - next_max.y) : 0.0f);
            wh[s] = p;
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 4);
        local_sum += simd_shuffle_xor(local_sum, 16);
        const float2 rescale(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f : exp2(row_max.x - next_max.x),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f : exp2(row_max.y - next_max.y));
        row_sum = row_sum * rescale + local_sum;
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T x P^T. tg_VT is dim-major (E5.1), so this
        // lane's eight value tokens (4 fn .. 4 fn + 7) at dimension
        // 8 d + fm are one aligned uint4 read, unpacked in registers
        // into the same four MMA-step pairs the staged family uses.
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            const uint t0 = 4 * fn;
            const uint4 v = tg_VT[(dim * N + t0) / 8];
            const float2 va = h3_halves_bf16_emu(v.x, v.y, false);
            const float2 vb = h3_halves_bf16_emu(v.x, v.y, true);
            const float2 vc = h3_halves_bf16_emu(v.z, v.w, false);
            const float2 vd = h3_halves_bf16_emu(v.z, v.w, true);
            h3_mma_acc(output_acc[d], va, wh[0]);
            h3_mma_acc(output_acc[d], vb, wh[1]);
            h3_mma_acc(output_acc[d], vc, wh[2]);
            h3_mma_acc(output_acc[d], vd, wh[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize the finished rows and store bf16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].x * inv0);
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                h3_f32_to_bf16(output_acc[d].y * inv1);
    }
}
// =====================================================================
// K7 increment 15b, f16 twin: the eight-simdgroup staged structure
// with the f16 route's numerics — packed half operands (hardware
// half x half MMA, fp32 accumulate), the running maximum and the
// per-tile max/sum riding packed (E6.3: a common shift of the max
// cancels in the normalized softmax), probabilities cast to packed
// half for both the PV MMA and the denominator, one packed shuffle
// per reduction step. Structure is h3_sdpa_flash_staged8_emu_bf16's
// line for line minus the widening: one row pair per lane at eight
// simdgroups / 256 threads, K token-major staged, V dim-major with
// the transpose folded into the conflict-free cooperative load.
// Measured against h3_sdpa_flash_f16 (4-sg staged) and the direct
// kernel under H3_FLASH_F16_MODE=staged8. Same family limits: never
// exceed 12 simdgroups (the Apple7 driver silently drops the
// dispatch at thirteen); grid {ceil(sequence / 64), heads}, 256.
// =====================================================================

kernel void h3_sdpa_flash_staged8_f16(device const ushort *query [[buffer(0)]],
                               device const ushort *key [[buffer(1)]],
                               device const ushort *value [[buffer(2)]],
                               device ushort *output [[buffer(3)]],
                               constant sdpa_flash_args &args [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128;   // head_dim (host gate)
    constexpr uint N = 32;    // key tile
    constexpr uint KS = 136;  // staged row stride in halves: 128 + 8 pad
    // Staged K tile, token-major with bank-spread rows (17 uint4 per
    // row keeps the padding odd); V staged dim-major below (E5.1).
    threadgroup uint4 tg_K[N * KS / 8];
    threadgroup uint4 tg_VT[(D + 8) * N / 8];
    threadgroup ushort *tg_VTs =
        reinterpret_cast<threadgroup ushort *>(tg_VT);

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // This lane's fused query rows are row and row + 1. Padded rows
    // clamp to the last real row; their outputs are never stored.
    const uint row = tg.x * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const ushort *q_base = query + ulong(head) * args.q_head_stride;
    device const ushort *k_base = key + ulong(head) * args.k_head_stride;
    // V has the same [row, head, dim] layout as K (raw value buffer;
    // this variant stages it directly, so there is no V^T pre-pass).
    device const ushort *v_base = value + ulong(head) * args.k_head_stride;
    device ushort *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments in registers: [64-dim block][QK step], f16
    // (row, row+1) pairs — no threadgroup staging.
    uint qreg[D / 64][8];
    {
        device const ushort *q0 = q_base + qrow0 * args.q_row_stride;
        device const ushort *q1 = q_base + qrow1 * args.q_row_stride;
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[b][t] = uint(q0[d]) | (uint(q1[d]) << 16);
            }
    }

    // O^T tiles: dimension 8 d + fm of rows (row, row+1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    // E6.3: the running maximum rides packed; row_sum stays fp32 —
    // it accumulates over every tile.
    vec<half, 2> row_max(-INFINITY);
    float2 row_sum(0.0f);

    const uint tid = sg * 32 + lane;
    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Cooperative staged load: 32 x 128 halves = 512 uint4 each
        // for K and V, two per thread apiece. The token index rides
        // the low bits (st = li & 31) so the V scatter's consecutive
        // lanes hit consecutive banks. Tail tokens clamp to the last
        // real row (finite; the softmax masks them, and 0 x finite
        // never poisons the PV products).
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint li = tid + 256 * j;   // 0..511
            const uint st = li & 31;         // staged token 0..31
            const uint chunk = li >> 5;      // uint4 column 0..15
            const uint src = min(token_start + st, S - 1);
            const uint4 kw =
                *reinterpret_cast<device const uint4 *>(
                    k_base + ulong(src) * args.k_row_stride + chunk * 8);
            tg_K[st * (KS / 8) + chunk] = kw;
        }
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint li = tid + 256 * j;
            const uint st = li & 31;
            const uint chunk = li >> 5;
            const uint src = min(token_start + st, S - 1);
            const uint4 vw =
                *reinterpret_cast<device const uint4 *>(
                    v_base + ulong(src) * args.k_row_stride + chunk * 8);
            // Fold the V transpose into staging (E4-style): scatter
            // this token row's eight value halves to their dim-major
            // slots.
            const uint d0 = chunk * 8;
            tg_VTs[(d0 + 0) * N + st] = ushort(vw.x);
            tg_VTs[(d0 + 1) * N + st] = ushort(vw.x >> 16);
            tg_VTs[(d0 + 2) * N + st] = ushort(vw.y);
            tg_VTs[(d0 + 3) * N + st] = ushort(vw.y >> 16);
            tg_VTs[(d0 + 4) * N + st] = ushort(vw.z);
            tg_VTs[(d0 + 5) * N + st] = ushort(vw.z >> 16);
            tg_VTs[(d0 + 6) * N + st] = ushort(vw.w);
            tg_VTs[(d0 + 7) * N + st] = ushort(vw.w >> 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T tiles s: one staged K read per (b, s); each tile sums
        // its (b, t) steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b)
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one 64-dimension
                // block: dimensions 8 fn .. 8 fn + 15 of one staged key
                // token, consumed two per QK step.
                const uint token = h3_attn_page_token(fm, s);
                const uint kx = token * (KS / 8) + 8 * b + fn;
                const uint4 low = tg_K[kx];
                const uint4 high = tg_K[kx + 1];
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const uint4 words = t < 4 ? low : high;
                    const uint j = 2 * ((t >> 1) & 1);
                    const uint wa = j == 0 ? words.x : words.z;
                    const uint wb = j == 0 ? words.y : words.w;
                    const vec<half, 2> ka = h3_halves_f16(wa, wb, t & 1);
                    h3_mma_acc<half>(scores[s], ka,
                                     h3_pair_f16(qreg[b][t]));
                }
            }

        // Online softmax in the log2 domain: args.scale arrives
        // pre-multiplied by log2(e) (staged host contract), so exp2
        // is the native SFU path. Mask the sequence tail; masked
        // tokens never contribute, whatever the staged buffers hold.
        bool seen[4];
        // E6.3: per-tile max and sum live packed (see row_max).
        vec<half, 2> local_max(-INFINITY), local_sum(0.0f);
        vec<half, 2> next_max;
        float2 rescale;
        // E6: probabilities cast to packed half for the PV MMA (the
        // fp32 row sum below still accumulates the uncast values).
        vec<half, 2> wh[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(seen[s] ? score.x : -INFINITY,
                               seen[s] ? score.y : -INFINITY);
            local_max = max(local_max,
                            vec<half, 2>(half(scores[s].x),
                                         half(scores[s].y)));
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of
        // these rows live on those lanes. E6.3: one packed shuffle
        // per step.
        local_max = max(local_max, h3_shfl_xor_f16x2(local_max, 2));
        local_max = max(local_max, h3_shfl_xor_f16x2(local_max, 4));
        local_max = max(local_max, h3_shfl_xor_f16x2(local_max, 16));
        next_max = max(row_max, local_max);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. E6: the packed-half probability
            // feeds the PV MMA; E6.3 also feeds it to the packed row
            // sum, so the denominator uses exactly the values the MMA
            // summed.
            vec<half, 2> p(
                seen[s] ? half(exp2(scores[s].x -
                                   float(next_max.x)))
                        : half(0.0f),
                seen[s] ? half(exp2(scores[s].y -
                                   float(next_max.y)))
                        : half(0.0f));
            wh[s] = p;
            local_sum += p;
        }
        local_sum += h3_shfl_xor_f16x2(local_sum, 2);
        local_sum += h3_shfl_xor_f16x2(local_sum, 4);
        local_sum += h3_shfl_xor_f16x2(local_sum, 16);
        rescale = float2(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f
                : exp2(float(row_max.x - next_max.x)),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f
                : exp2(float(row_max.y - next_max.y)));
        row_sum = row_sum * rescale +
                   float2(float(local_sum.x), float(local_sum.y));
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T x P^T. tg_VT is dim-major (E5.1), so this
        // lane's eight value tokens (4 fn .. 4 fn + 7) at dimension
        // 8 d + fm are one aligned uint4 read, unpacked in registers
        // into the same four MMA-step pairs the staged family uses.
        // E6: operands stay packed half (hardware half x half MMA,
        // fp32 accumulate); P is the wh[] cast from the softmax.
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            const uint t0 = 4 * fn;
            const uint4 v = tg_VT[(dim * N + t0) / 8];
            const vec<half, 2> va(as_type<half>(ushort(v.x)),
                                  as_type<half>(ushort(v.y)));
            const vec<half, 2> vb(as_type<half>(ushort(v.x >> 16)),
                                  as_type<half>(ushort(v.y >> 16)));
            const vec<half, 2> vc(as_type<half>(ushort(v.z)),
                                  as_type<half>(ushort(v.w)));
            const vec<half, 2> vd(as_type<half>(ushort(v.z >> 16)),
                                  as_type<half>(ushort(v.w >> 16)));
            h3_mma_acc<half>(output_acc[d], va, wh[0]);
            h3_mma_acc<half>(output_acc[d], vb, wh[1]);
            h3_mma_acc<half>(output_acc[d], vc, wh[2]);
            h3_mma_acc<half>(output_acc[d], vd, wh[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize the finished rows and store fp16. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                h3_f32_to_f16(output_acc[d].x * inv0);
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                h3_f32_to_f16(output_acc[d].y * inv1);
    }
}

// V [head, row, dim] -> V^T [head, dim, token], tokens padded (zeroed)
// to a multiple of 32 so the flash kernel's contiguous value runs never
// read past the buffer or see uninitialized bytes (a NaN in V^T would
// poison the masked PV products). One 32 x 32 tile per threadgroup
// through a padded staging buffer: coalesced uint4 global loads,
// conflict-free scalar staging writes, coalesced uint4 global stores.
// Dtype-neutral: moves raw 16-bit words, shared by the bf16 and f16
// flash paths (renamed from h3_sdpa_vt_bf16 when the f16 twin landed).
kernel void h3_sdpa_vt_u16(device const ushort *value [[buffer(0)]],
                            device ushort *vt [[buffer(1)]],
                            constant sdpa_vt_args &args [[buffer(2)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint D = 128; // head_dim (host gate)
    constexpr uint T = 32;  // tokens and dims per tile
    threadgroup ushort stage[T * (T + 1)]; // padded: conflict-free writes
    const uint token0 = tg.x * T;
    const uint dim0 = tg.y * T;
    const uint head = tg.z;

    // Phase 1: load a 32 x 32 (token, dim) tile, stage token-major.
    {
        const uint token_row = tid >> 2;   // 0..31
        const uint dim_chunk = tid & 3;    // eight dims each
        const uint token = token0 + token_row;
        threadgroup ushort *dst =
            stage + token_row * (T + 1) + 8 * dim_chunk;
        if (token < args.sequence) {
            device const ushort *src =
                value + ulong(head) * args.v_head_stride +
                ulong(token) * args.v_row_stride + dim0 + 8 * dim_chunk;
            const uint4 words =
                *reinterpret_cast<device const uint4 *>(src);
            dst[0] = ushort(words.x);
            dst[1] = ushort(words.x >> 16);
            dst[2] = ushort(words.y);
            dst[3] = ushort(words.y >> 16);
            dst[4] = ushort(words.z);
            dst[5] = ushort(words.z >> 16);
            dst[6] = ushort(words.w);
            dst[7] = ushort(words.w >> 16);
        } else {
            for (uint i = 0; i < 8; ++i) dst[i] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: store 32 dims x eight contiguous tokens as uint4 rows.
    {
        const uint dim = tid >> 2;         // 0..31
        const uint token_chunk = tid & 3;  // eight tokens each
        const uint token = token0 + 8 * token_chunk;
        device ushort *dst =
            vt + ulong(head) * (D * args.vt_dim_stride) +
            ulong(dim0 + dim) * args.vt_dim_stride + token;
        ushort vals[8];
        for (uint i = 0; i < 8; ++i)
            vals[i] = stage[(8 * token_chunk + i) * (T + 1) + dim];
        *reinterpret_cast<device uint4 *>(dst) =
            uint4(uint(vals[0]) | (uint(vals[1]) << 16),
                  uint(vals[2]) | (uint(vals[3]) << 16),
                  uint(vals[4]) | (uint(vals[5]) << 16),
                  uint(vals[6]) | (uint(vals[7]) << 16));
    }
}

// K7 increment 17: the f32 twin of h3_sdpa_vt_u16, batched — the V^T
// pre-pass for the audio VAE encoder's causal D=256 flash kernel
// (h3_sdpa_flash_d256_causal_direct_f32). Same 32 x 32 tile
// transpose with the padding zeros past the sequence; the differences
// are the width (float in, float out — two float4 stores per thread
// in phase 2) and the layout: grid z runs heads * batch and the
// scratch slab index is tg.z itself, so the slab order is
// [batch][head][dim][token] — the flash kernel reads
// (batch * heads + head) * head_dim * vt_dim_stride. The batch-1
// vt_u16 keeps its own [head][dim][token] layout (identical at
// batch 1) and ignores the new heads field.
kernel void h3_sdpa_vt_f32(device const float *value [[buffer(0)]],
                            device float *vt [[buffer(1)]],
                            constant sdpa_vt_args &args [[buffer(2)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint D = 256; // head_dim (host gate)
    constexpr uint T = 32;  // tokens and dims per tile
    threadgroup float stage[T * (T + 1)]; // padded: conflict-free writes
    const uint token0 = tg.x * T;
    const uint dim0 = tg.y * T;
    const uint head = tg.z % args.heads;
    const uint batch = tg.z / args.heads;

    // Phase 1: load a 32 x 32 (token, dim) tile, stage token-major.
    {
        const uint token_row = tid >> 2;   // 0..31
        const uint dim_chunk = tid & 3;    // eight dims each
        const uint token = token0 + token_row;
        float *dst = stage + token_row * (T + 1) + 8 * dim_chunk;
        if (token < args.sequence) {
            device const float *src =
                value + ulong(batch) * (ulong(args.sequence) *
                                        args.v_row_stride) +
                ulong(head) * args.v_head_stride +
                ulong(token) * args.v_row_stride + dim0 + 8 * dim_chunk;
            const float4 w0 =
                *reinterpret_cast<device const float4 *>(src);
            const float4 w1 =
                *reinterpret_cast<device const float4 *>(src + 4);
            dst[0] = w0.x; dst[1] = w0.y; dst[2] = w0.z; dst[3] = w0.w;
            dst[4] = w1.x; dst[5] = w1.y; dst[6] = w1.z; dst[7] = w1.w;
        } else {
            for (uint i = 0; i < 8; ++i) dst[i] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: store 32 dims x eight contiguous tokens as float4 rows.
    {
        const uint dim = tid >> 2;         // 0..31
        const uint token_chunk = tid & 3;  // eight tokens each
        const uint token = token0 + 8 * token_chunk;
        float *dst =
            vt + ulong(tg.z) * (D * args.vt_dim_stride) +
            ulong(dim0 + dim) * args.vt_dim_stride + token;
        float vals[8];
        for (uint i = 0; i < 8; ++i)
            vals[i] = stage[(8 * token_chunk + i) * (T + 1) + dim];
        *reinterpret_cast<device float4 *>(dst) =
            float4(vals[0], vals[1], vals[2], vals[3]);
        *reinterpret_cast<device float4 *>(dst + 4) =
            float4(vals[4], vals[5], vals[6], vals[7]);
    }
}

// =====================================================================
// K7 increment 15: f32 twin of the staged flash family, instantiated
// at head_dim 64 for the video VAE decoder's attention (f32,
// non-causal, batch 1 — the flash family's D=128 gate never covered
// it). Structure: the E5 staged tile (K token-major with 17-float4
// rows, V dim-major with the transpose folded into the cooperative
// load — each tile is read from device memory once per threadgroup
// instead of once per simdgroup) at the direct family's eight
// simdgroups / 256 threads / one row pair per lane. The measurement
// that shaped it (2026-12-14, video-VAE shapes vs the MPSGraph):
// the device-direct f32 port latency-serialized its V^T loads
// (~2.8 us per core tile, PV 64% of kernel time); the four-simdgroup
// staged port fixed the loads but ran the MMAs at ~6.7 cycles each
// (four warps cannot hide the MMA issue latency); eight warps with
// staged operands is the combination that lands near the graph.
// The fragment algebra is the emu direct kernel's: fp32 MMAs, the
// S^T/P^T fragment handoff, fp32 online softmax in the exp2 domain
// (the staged host contract pre-multiplies the scale by log2(e));
// per-lane element mappings are identical — QK step t consumes key
// elements of one 64-dimension block at 8*(t>>2) + 4*((t>>1)&1) +
// (t&1) and +2, spelled as float4 component picks (ws[t>>1], x/z or
// y/w) so nothing spills; PV consumes the staged V^T tokens
// 4*(i>>1) + (i&1) and +2 of the lane's eight-token run. Threadgroup
// memory is 17.5 KiB (8.5 K staged K + 9 K staged V^T). Grid:
// {ceil(sequence / 64), heads}, 256 threads.
// =====================================================================

kernel void h3_sdpa_flash_staged_f32(device const float *query [[buffer(0)]],
                           device const float *key [[buffer(1)]],
                           device const float *value [[buffer(2)]],
                           device float *output [[buffer(3)]],
                           constant sdpa_flash_args &args [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 64;   // head_dim (host gate)
    constexpr uint N = 32;   // key tile
    constexpr uint KS = 68;  // staged K row stride in floats: 64 + 4 pad
    // Staged K tile, token-major with bank-spread rows (17 float4 per
    // row keeps the padding odd); V staged dim-major below (E5.1).
    threadgroup float4 tg_K[N * KS / 4];
    // V staged dim-major (the transpose folded into the cooperative
    // load, E4-style): 64 dim rows x 32 tokens, 36-float rows keep
    // every lane's eight-token PV read two aligned float4.
    threadgroup float4 tg_VT[D * (N + 4) / 4];
    threadgroup float *tg_VTs = reinterpret_cast<threadgroup float *>(tg_VT);

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    // This lane's fused query rows are row and row + 1, the columns
    // of its fragments (as the direct family's tile). Padded rows
    // clamp to the last real row; their outputs are never stored.
    const uint row = tg.x * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const float *q_base = query + ulong(head) * args.q_head_stride;
    device const float *k_base = key + ulong(head) * args.k_head_stride;
    // V has the same [row, head, dim] layout as K (raw value buffer;
    // this variant stages it directly, so there is no V^T pre-pass).
    device const float *v_base = value + ulong(head) * args.k_head_stride;
    device float *o_base = output + ulong(head) * args.o_head_stride;

    // Q^T fragments in registers: (row, row+1) float2 pairs per QK
    // step — no threadgroup staging.
    float2 qreg[8];
    {
        device const float *q0 = q_base + qrow0 * args.q_row_stride;
        device const float *q1 = q_base + qrow1 * args.q_row_stride;
#pragma unroll
        for (uint t = 0; t < 8; ++t) {
            const uint d = h3_attn_block_dimension(fm, t);
            qreg[t] = float2(q0[d], q1[d]);
        }
    }

    // O^T tiles: dimension 8 d + fm of rows (row, row + 1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    float2 row_max(-INFINITY), row_sum(0.0f);

    const uint tid = sg * 32 + lane;
    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Cooperative staged load: 32 x 64 floats = 512 float4 each
        // for K and V, two per thread apiece. The token index rides
        // the low bits (st = li & 31) so the V scatter's consecutive
        // lanes hit consecutive banks. Tail tokens clamp to the last
        // real row (finite; the softmax masks them, and 0 x finite
        // never poisons the PV products).
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const uint li = tid + 256 * j;   // 0..511
            const uint st = li & 31;         // staged token 0..31
            const uint chunk = li >> 5;      // float4 column 0..15
            const uint src = min(token_start + st, S - 1);
            const float4 kw =
                *reinterpret_cast<device const float4 *>(
                    k_base + ulong(src) * args.k_row_stride + chunk * 4);
            const float4 vw =
                *reinterpret_cast<device const float4 *>(
                    v_base + ulong(src) * args.k_row_stride + chunk * 4);
            tg_K[st * (KS / 4) + chunk] = kw;
            // Fold the V transpose into staging (E4-style): scatter
            // this token row's four value floats to their dim-major
            // slots.
            const uint d0 = chunk * 4;
            tg_VTs[(d0 + 0) * (N + 4) + st] = vw.x;
            tg_VTs[(d0 + 1) * (N + 4) + st] = vw.y;
            tg_VTs[(d0 + 2) * (N + 4) + st] = vw.z;
            tg_VTs[(d0 + 3) * (N + 4) + st] = vw.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S^T tiles s: one staged K read per s; each tile sums its t
        // steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // This lane's sixteen key elements of the one 64-dimension
            // block: dimensions 8 fn .. 8 fn + 15 of one staged key
            // token, consumed two per QK step as float4 component
            // picks (the no-array style) so nothing spills.
            const uint token = h3_attn_page_token(fm, s);
            const uint kx = token * (KS / 4) + 2 * fn;
            const float4 ws[4] = {tg_K[kx], tg_K[kx + 1],
                                  tg_K[kx + 2], tg_K[kx + 3]};
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const float4 w = ws[t >> 1];
                h3_mma_acc(scores[s],
                           (t & 1) ? float2(w.y, w.w) : float2(w.x, w.z),
                           qreg[t]);
            }
        }

        // Online softmax in the log2 domain: args.scale arrives
        // pre-multiplied by log2(e) (staged host contract), so exp2
        // is the native SFU path. Mask the sequence tail; masked
        // tokens never contribute, whatever the staged buffers hold.
        bool seen[4];
        float2 local_max(-INFINITY);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            seen[s] = token < S;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(seen[s] ? score.x : -INFINITY,
                               seen[s] ? score.y : -INFINITY);
            local_max = max(local_max, scores[s]);
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of
        // these rows live on those lanes.
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 4));
        local_max = max(local_max, simd_shuffle_xor(local_max, 16));
        const float2 next_max = max(row_max, local_max);
        float2 weights[4];
        float2 local_sum(0.0f);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. Probabilities stay fp32.
            float2 p(seen[s] ? exp2(scores[s].x - next_max.x) : 0.0f,
                     seen[s] ? exp2(scores[s].y - next_max.y) : 0.0f);
            weights[s] = p;
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 4);
        local_sum += simd_shuffle_xor(local_sum, 16);
        const float2 rescale(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f : exp2(row_max.x - next_max.x),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f : exp2(row_max.y - next_max.y));
        row_sum = row_sum * rescale + local_sum;
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T x P^T. tg_VT is dim-major (E5.1), so this
        // lane's eight value tokens (4 fn .. 4 fn + 7) at dimension
        // 8 d + fm are two aligned float4 reads, consumed as the same
        // four MMA-step pairs the direct kernel uses.
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            const uint dim = 8 * d + fm;
            const uint t0 = 4 * fn;
            const float4 lo =
                *reinterpret_cast<threadgroup const float4 *>(
                    tg_VT + (dim * (N + 4) + t0) / 4);
            const float4 hi =
                *reinterpret_cast<threadgroup const float4 *>(
                    tg_VT + (dim * (N + 4) + t0) / 4 + 1);
            h3_mma_acc(output_acc[d], float2(lo.x, lo.z), weights[0]);
            h3_mma_acc(output_acc[d], float2(lo.y, lo.w), weights[1]);
            h3_mma_acc(output_acc[d], float2(hi.x, hi.z), weights[2]);
            h3_mma_acc(output_acc[d], float2(hi.y, hi.w), weights[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize the finished rows and store f32. A valid row always
    // sees at least one key, so row_sum is positive; the guard only
    // covers the padded rows, which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                output_acc[d].x * inv0;
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                output_acc[d].y * inv1;
    }
}

// =====================================================================
// K7 increment 17: the device-direct causal f32 kernel at head_dim
// 256 — the audio VAE encoder's attention (f32, 8 heads, causal,
// batch 2, head_dim 256 = LATENT_DIM / ENCODER_HEADS), the last SDPA
// graph surface. Staged K is infeasible at this D: a 32-token x 256
// dim f32 K tile is 32 KiB — the entire Apple7 threadgroup budget —
// and the emu-direct qstage trick (Q fragments in per-lane
// threadgroup words) would need the same 32 KiB at D=256 f32 (eight
// simdgroups x 32 lanes x 32 steps x 4 B). So: device-direct (K read
// straight from device in the QK loop, V^T from the batched f32
// pre-pass scratch), Q fragments in registers (qreg[4][8] float2 —
// the spill risk the measurement grades; the fallbacks are a
// per-block reload inside the tile loop and an inline per-step
// load), and the causal mask per batch: the row index is lane-local
// once the bases carry the batch offset, so keys never leak across
// batches (a global row index would).
//
// The fragment algebra is h3_sdpa_flash_emu_direct_bf16's at f32
// width: fp32 MMAs, the S^T/P^T fragment handoff, fp32 online
// softmax with fast::exp on the raw scale (the direct host contract —
// the exp2/log2e domain belongs to the staged variants), per-lane
// element mappings identical — QK step t consumes key elements of
// one 64-dimension block at 8 fn .. 8 fn + 15, spelled as float4
// component picks (ws[t>>1], x/z or y/w) so nothing spills; PV
// consumes the V^T tokens 4 fn .. 4 fn + 7 of the lane's dimension
// row 8 d + fm, two aligned float4 per step.
//
// Causal tile skip: a tile whose first token is past the lane's
// second row (token_start > row + 1) is fully masked — every score
// -INF, p = 0, zero contribution — and row_max stays finite from
// tile 0 (token 0 is visible to every real row), so the break is
// exactly equivalent. There are no barriers in the tile chain
// (device-direct), so lanes break independently.
//
// Batch rides grid z (tg.z): the Q/K/V/O bases carry tg.z *
// sequence * row_stride, and the V^T scratch is
// [batch][head][dim][vt_stride] (h3_sdpa_vt_f32). Threadgroup memory:
// none. Grid: {ceil(sequence / 64), heads, batch}, 256 threads —
// eight simdgroups, within the Apple7 twelve-simdgroup cap (the
// driver silently drops the dispatch at thirteen, 2026-12-10).
// =====================================================================

kernel void h3_sdpa_flash_d256_causal_direct_f32(device const float *query [[buffer(0)]],
                           device const float *key [[buffer(1)]],
                           device const float *vt [[buffer(2)]],
                           device float *output [[buffer(3)]],
                           constant sdpa_flash_args &args [[buffer(4)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 256; // head_dim (host gate)
    constexpr uint N = 32;  // key tile

    const uint S = args.sequence;
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint head = tg.y;
    const uint batch = tg.z;
    // This lane's fused query rows are row and row + 1, the columns
    // of its fragments (as the direct family's tile). Padded rows
    // (row >= S) clamp to the last real row; their outputs are never
    // stored. Row blocks dispatch in REVERSE tg.x order: the causal
    // tile skip makes the last row block the heaviest (it walks
    // every tile while the first walks one), and threadgroups
    // dispatch in linear order — handing the heavy blocks the low
    // linear ids starts them first, so the grid's tail is light
    // work instead of the heaviest threadgroup landing last.
    const uint row_block = (S + 63) / 64 - 1 - tg.x;
    const uint row = row_block * 64 + sg * 8 + fn;
    const uint qrow0 = min(row, S - 1);
    const uint qrow1 = min(row + 1, S - 1);

    device const float *q_base =
        query + ulong(batch) * (ulong(S) * args.q_row_stride) +
        ulong(head) * args.q_head_stride;
    device const float *k_base =
        key + ulong(batch) * (ulong(S) * args.k_row_stride) +
        ulong(head) * args.k_head_stride;
    device const float *vt_base =
        vt + (ulong(batch) * args.heads + head) * (D * args.vt_dim_stride);
    device float *o_base =
        output + ulong(batch) * (ulong(S) * args.o_row_stride) +
        ulong(head) * args.o_head_stride;

    // Q row bases for the per-block fragment reload (the
    // register-pressure fallback: a qreg[4][8] float2 array live
    // across the whole tile loop is ~64 registers on top of the
    // output_acc[32] — the inc-15 lesson says the compiler stops
    // hoisting the PV float4 loads somewhere near ~120 live
    // registers. A per-block window of eight float2 keeps ~16
    // live; the Q rows stay hot in cache across the reloads. If
    // the compiler hoists the reloads anyway, this costs nothing.)
    device const float *q0 = q_base + qrow0 * args.q_row_stride;
    device const float *q1 = q_base + qrow1 * args.q_row_stride;

    // O^T tiles: dimension 8 d + fm of rows (row, row + 1).
    float2 output_acc[D / 8];
#pragma unroll
    for (uint d = 0; d < D / 8; ++d)
        output_acc[d] = float2(0.0f);
    float2 row_max(-INFINITY), row_sum(0.0f);

    const uint tiles = (S + N - 1) / N;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint token_start = tile * N;
        // Causal tile skip (see the header): fully-masked tiles are
        // provably zero-contribution; row_max is finite from tile 0.
        if (token_start > row + 1) break;

        // S^T tile s: tokens token_start + page_token(fm, s) x rows
        // (row, row+1), each tile summing its (b, t) steps in order.
        float2 scores[4];
#pragma unroll
        for (uint s = 0; s < 4; ++s)
            scores[s] = float2(0.0f);
#pragma unroll
        for (uint b = 0; b < D / 64; ++b) {
            // This block's Q^T fragments: (row, row+1) float2 pairs
            // per QK step, reloaded per tile (see the q0/q1 comment).
            float2 qreg[8];
#pragma unroll
            for (uint t = 0; t < 8; ++t) {
                const uint d = 64 * b + h3_attn_block_dimension(fm, t);
                qreg[t] = float2(q0[d], q1[d]);
            }
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // This lane's sixteen key elements of one
                // 64-dimension block: dimensions 8 fn .. 8 fn + 15 of
                // one key token, consumed two per QK step. The token
                // clamps to the last real row; a masked key's values
                // never reach the softmax.
                const uint token =
                    min(token_start + h3_attn_page_token(fm, s), S - 1);
                device const float *keys =
                    k_base + ulong(token) * args.k_row_stride + 64 * b +
                    8 * fn;
                const float4 ws[4] = {
                    *reinterpret_cast<device const float4 *>(keys),
                    *reinterpret_cast<device const float4 *>(keys + 4),
                    *reinterpret_cast<device const float4 *>(keys + 8),
                    *reinterpret_cast<device const float4 *>(keys + 12)};
#pragma unroll
                for (uint t = 0; t < 8; ++t) {
                    const float4 w = ws[t >> 1];
                    h3_mma_acc(scores[s],
                               (t & 1) ? float2(w.y, w.w)
                                       : float2(w.x, w.z),
                               qreg[t]);
                }
            }
        }

        // Online softmax: scale, then mask the sequence tail AND the
        // causal future. The row index is lane-local (the bases carry
        // the batch offset), so the mask cannot leak keys across
        // batches; padded rows (row >= S) see the whole sequence,
        // which is finite and never stored.
        bool seen_x[4], seen_y[4];
        float2 local_max(-INFINITY);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            const uint token = token_start + h3_attn_page_token(fm, s);
            const bool sx = token < S && token <= row;
            const bool sy = token < S && token <= row + 1;
            seen_x[s] = sx;
            seen_y[s] = sy;
            float2 score = scores[s] * float2(args.scale, args.scale);
            scores[s] = float2(sx ? score.x : -INFINITY,
                               sy ? score.y : -INFINITY);
            local_max = max(local_max, scores[s]);
        }
        // Lane bits 1, 2 and 4 select fm: the other 28 tokens of
        // these rows live on those lanes.
        local_max = max(local_max, simd_shuffle_xor(local_max, 2));
        local_max = max(local_max, simd_shuffle_xor(local_max, 4));
        local_max = max(local_max, simd_shuffle_xor(local_max, 16));
        const float2 next_max = max(row_max, local_max);
        float2 weights[4];
        float2 local_sum(0.0f);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            // P^T tile s is the score tile's own fragment:
            // B[k = fm][n = fn]. Probabilities stay fp32.
            float2 p(seen_x[s] ? fast::exp(scores[s].x - next_max.x)
                               : 0.0f,
                     seen_y[s] ? fast::exp(scores[s].y - next_max.y)
                               : 0.0f);
            weights[s] = p;
            local_sum += p;
        }
        local_sum += simd_shuffle_xor(local_sum, 2);
        local_sum += simd_shuffle_xor(local_sum, 4);
        local_sum += simd_shuffle_xor(local_sum, 16);
        const float2 rescale(
            next_max.x == -INFINITY || next_max.x == row_max.x
                ? 1.0f : fast::exp(row_max.x - next_max.x),
            next_max.y == -INFINITY || next_max.y == row_max.y
                ? 1.0f : fast::exp(row_max.y - next_max.y));
        row_sum = row_sum * rescale + local_sum;
        row_max = next_max;
        if (simd_any(rescale.x != 1.0f || rescale.y != 1.0f)) {
#pragma unroll
            for (uint d = 0; d < D / 8; ++d)
                output_acc[d] *= rescale;
        }

        // O^T tile d += V^T (dimensions 8 d + fm, tokens) x P^T; V^T
        // is [batch, head, dim, token] with dim stride
        // vt_dim_stride, so this lane's eight value tokens are one
        // contiguous run (tokens 4 fn .. 4 fn + 7; the pre-pass
        // zero-pads past the sequence, and a masked token's weight
        // is 0, so 0 x finite never poisons the products). The steps
        // are spelled out (splash: a nested loop leaves the step
        // index dynamic, which costs up to 20% in bf16).
        device const float *value_row =
            vt_base + ulong(fm) * args.vt_dim_stride + token_start +
            4 * fn;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
            device const float *row_p =
                value_row + ulong(d * 8) * args.vt_dim_stride;
            const float4 lo =
                *reinterpret_cast<device const float4 *>(row_p);
            const float4 hi =
                *reinterpret_cast<device const float4 *>(row_p + 4);
            h3_mma_acc(output_acc[d], float2(lo.x, lo.z), weights[0]);
            h3_mma_acc(output_acc[d], float2(lo.y, lo.w), weights[1]);
            h3_mma_acc(output_acc[d], float2(hi.x, hi.z), weights[2]);
            h3_mma_acc(output_acc[d], float2(hi.y, hi.w), weights[3]);
        }
    }

    // Normalize the finished rows and store f32. A valid row always
    // sees at least one key (token 0 under the causal mask), so
    // row_sum is positive; the guard only covers the padded rows,
    // which are never stored anyway.
    const float inv0 = row_sum.x > 0.0f ? 1.0f / row_sum.x : 0.0f;
    const float inv1 = row_sum.y > 0.0f ? 1.0f / row_sum.y : 0.0f;
#pragma unroll
    for (uint d = 0; d < D / 8; ++d) {
        const uint dim = 8 * d + fm;
        if (row < S)
            o_base[ulong(row) * args.o_row_stride + dim] =
                output_acc[d].x * inv0;
        if (row + 1 < S)
            o_base[ulong(row + 1) * args.o_row_stride + dim] =
                output_acc[d].y * inv1;
    }
}

#endif /* H3_GPU_FAMILY >= 7 (SDPA flash) */

