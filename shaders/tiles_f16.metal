#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 7 && H3_GPU_FAMILY <= 9

// Element e (0..1) of a 32-bit word holding two packed halves.
inline half h3_pick_f16(uint32_t word, uint e) {
    return as_type<half>((uint16_t)((e & 1) ? (word >> 16) : (word & 0xffff)));
}

// Element e (0..7) of eight packed halves in a uint4.
inline half h3_pick4_f16(uint4 v, uint e) {
    const uint32_t word = e < 2 ? v.x : (e < 4 ? v.y : (e < 6 ? v.z : v.w));
    return h3_pick_f16(word, e);
}

// Element e (0..3) of four packed halves in a uint2.
inline half h3_pick2_f16(uint2 v, uint e) {
    const uint32_t word = e < 2 ? v.x : v.y;
    return h3_pick_f16(word, e);
}

template <ushort TileM, ushort TileN>
inline void h3_linear_tile(device const half *input,
                             device const half *weight,
                             device const half *bias,
                             device half *output,
                             constant linear_args &args,
                             uint2 tg, uint sg, uint lane) {
    const uint K = args.input_dim;
    const uint N = args.output_dim;
    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = tg.y * TileN + (sg % SGN) * FN * 8 + fm;
    device const half *x = input + (ulong)row0 * K + 4 * fm;
    // N tail: weight rows at or past N clamp to the last valid row;
    // what they feed only reaches outputs the store guard drops
    // (n >= N), so the K loop needs no per-load mask. Hoisted out of
    // the loop (loop-invariant); for N % TileN == 0 the clamp never
    // fires and the addresses are identical to the unclamped form.
    device const half *wip[FN];
#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint wrow = col0 + 8 * i;
        wip[i] = weight + (ulong)(wrow < N ? wrow : N - 1) * K + 4 * fn;
    }

    float2 acc[FN][FM];
#pragma unroll
    for (uint i = 0; i < FN; ++i)
#pragma unroll
        for (uint j = 0; j < FM; ++j)
            acc[i][j] = float2(0.0f);

    for (uint k = 0; k < K; k += 32) {
        uint2 xv[FM][2];
        uint4 wv[FN];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                xv[j][e] = *reinterpret_cast<device const uint2 *>(
                    x + (ulong)(8 * j + e) * K + k);
#pragma unroll
        for (uint i = 0; i < FN; ++i)
            wv[i] = *reinterpret_cast<device const uint4 *>(wip[i] + k);
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            vec<half, 2> b[FM];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
                b[j] = vec<half, 2>(h3_pick2_f16(xv[j][0], s),
                                    h3_pick2_f16(xv[j][1], s));
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                const vec<half, 2> a(h3_pick4_f16(wv[i], s),
                                     h3_pick4_f16(wv[i], s + 4));
#pragma unroll
                for (uint j = 0; j < FM; ++j)
                    h3_mma_acc<half>(acc[i][j], a, b[j]);
            }
        }
    }

#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint n = col0 + 8 * i;
        if (n >= N) continue;  // N tail: whole fragments past N drop
        const float b = args.has_bias ? float(bias[n]) : 0.0f;
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= args.rows) continue;
                const ulong o = (ulong)row * N + n;
                output[o] = half(acc[i][j][e] + b);
            }
    }
}

#define H3_LINEAR_TILE_KERNEL(name, tile_m, tile_n)                                             \
    kernel void name(device const half *input [[buffer(0)]],                                    \
                     device const half *weight [[buffer(1)]],                                   \
                     device const half *bias [[buffer(2)]],                                     \
                     device half *output [[buffer(3)]],                                         \
                     constant linear_args &args [[buffer(4)]],                                  \
                     uint2 tg [[threadgroup_position_in_grid]],                                 \
                     uint sg [[simdgroup_index_in_threadgroup]],                                \
                     uint lane [[thread_index_in_simdgroup]]) {                                 \
        h3_linear_tile<tile_m, tile_n>(input, weight, bias, output, args, tg, sg, lane);        \
    }

H3_LINEAR_TILE_KERNEL(h3_linear_m32n256_f16, 32, 256)
H3_LINEAR_TILE_KERNEL(h3_linear_m64n128_f16, 64, 128)

#endif /* H3_GPU_FAMILY 7..9 (f16 tiles; K2 widened the cap 8 -> 9) */

