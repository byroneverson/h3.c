#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY == 9

// Native bf16 twin of the f16 register-streaming tile above
// (docs/bf16-native.md, gap G1): a clone of h3_linear_tile with the
// operands as real bfloat — hardware bfloat x bfloat MMAs with fp32
// accumulation (h3_mma_acc<bfloat>, the same form the E12/E13 native
// flash kernels use). Apple7/8 have no bf16 matrix unit (native
// bfloat MMA corrupts there), so family 9 is the only generation
// that compiles AND dispatches this; families 7-8 keep the f32-widened
// _bf16_emu tiles, and apple10 rides the int8 NAX surface (the tile
// gate declines there). Untestable on the M1 Max by construction —
// the f16 clone is the concept; apple9+ performance parity is the
// expectation, not a measurement.

inline bfloat h3_pick_bf16(uint32_t word, uint e) {
    return as_type<bfloat>(ushort((e & 1) ? (word >> 16) : (word & 0xffff)));
}

inline bfloat h3_pick4_bf16(uint4 v, uint e) {
    const uint32_t word = e < 2 ? v.x : (e < 4 ? v.y : (e < 6 ? v.z : v.w));
    return h3_pick_bf16(word, e);
}

inline bfloat h3_pick2_bf16(uint2 v, uint e) {
    const uint32_t word = e < 2 ? v.x : v.y;
    return h3_pick_bf16(word, e);
}

template <ushort TileM, ushort TileN>
inline void h3_linear_tile_bf16(device const bfloat *input,
                                       device const bfloat *weight,
                                       device const bfloat *bias,
                                       device bfloat *output,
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
    device const bfloat *x = input + (ulong)row0 * K + 4 * fm;
    // N tail: weight rows at or past N clamp to the last valid row;
    // what they feed only reaches outputs the store guard drops
    // (n >= N), so the K loop needs no per-load mask. Identical to
    // the f16 tile — the pointer arithmetic is dtype-agnostic (2-byte
    // elements, 4-byte packed loads).
    device const bfloat *wip[FN];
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
            vec<bfloat, 2> b[FM];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
                b[j] = vec<bfloat, 2>(h3_pick2_bf16(xv[j][0], s),
                                      h3_pick2_bf16(xv[j][1], s));
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                const vec<bfloat, 2> a(h3_pick4_bf16(wv[i], s),
                                       h3_pick4_bf16(wv[i], s + 4));
#pragma unroll
                for (uint j = 0; j < FM; ++j)
                    h3_mma_acc<bfloat>(acc[i][j], a, b[j]);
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
                output[o] = bfloat(acc[i][j][e] + b);
            }
    }
}

#define H3_LINEAR_TILE_KERNEL_BF16(name, tile_m, tile_n)                                        \
    kernel void name(device const bfloat *input [[buffer(0)]],                                  \
                     device const bfloat *weight [[buffer(1)]],                                 \
                     device const bfloat *bias [[buffer(2)]],                                   \
                     device bfloat *output [[buffer(3)]],                                       \
                     constant linear_args &args [[buffer(4)]],                                  \
                     uint2 tg [[threadgroup_position_in_grid]],                                 \
                     uint sg [[simdgroup_index_in_threadgroup]],                                \
                     uint lane [[thread_index_in_simdgroup]]) {                                 \
        h3_linear_tile_bf16<tile_m, tile_n>(input, weight, bias, output, args, tg, sg, lane);   \
    }

H3_LINEAR_TILE_KERNEL_BF16(h3_linear_m32n256_bf16, 32, 256)
H3_LINEAR_TILE_KERNEL_BF16(h3_linear_m64n128_bf16, 64, 128)

#endif /* H3_GPU_FAMILY == 9 (native bf16 tiles; apple10 rides NAX) */

