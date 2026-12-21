/* Tiled linear (GEMM) kernels — one family-guarded region per dtype
 * variant. The guards differ by hardware capability, so the regions stay
 * distinct inside this one file: the f16 tiles cover families 7+ (the
 * register-MMA floor); the native bf16 tiles are family 9+ (the first
 * generation with a working bfloat matrix unit); the bf16-emulated tiles
 * back the families without one. Families are forward-compatible — no
 * region carries an upper ceiling; apple9/apple10 run the f16 and native
 * bf16 regions. The int8 NAX surface (apple10) is an opt-in overlay on
 * top, not a replacement. */

#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 7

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

// K4a-2: FC1+SwiGLU fused epilogue, f16 scale-256 twin (the f16 DiT
// route's MLP — h3_gpu_mlp_scale_256_f16). Same weight-row remap and
// fused structure as the bf16 twins below: one SwiGLU output column
// per weight-row pair (fragment i=0 reads gate row o, i=1 the up row
// FFN+o, i=2/3 the o+8 pair, o = ob + 8*(i/2)), both halves of a pair
// in the same lane, the weight keeping its original [2*FFN][K] layout
// (pure pointer remap, no repack). The epilogue is byte-exact with
// the un-fused path: the split's FC1 stores its fp32 accumulator as
// half (RNE) and h3_swiglu_scaled_f16 reads it back (float()), takes
// the silu product, multiplies by 1/256 in fp32, and stores half
// again — so the fused epilogue does the same f32->f16->f32 round-trip
// in-register before the scaled silu product. The 1/256 is baked in
// (the entry is scale-256-only by contract). f16 MMAs are the family
// 7+ register floor — unlike the bf16 twins there is no emu variant.
template <ushort TileM, ushort TileN>
inline void h3_linear_swiglu_scale256_tile_f16(device const half *input,
                                 device const half *weight,
                                 device half *output,
                                 constant linear_swiglu_args &args,
                                 uint2 tg, uint sg, uint lane) {
    const uint K = args.input_dim;
    const uint FFN = args.output_dim;
    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    // Output columns: TileN weight columns per threadgroup = TileN/2
    // SwiGLU outputs; each N-simdgroup covers FN*8/2 = 16 of them.
    const uint ob = tg.y * (TileN / 2) + (sg % SGN) * (FN * 8 / 2) + fm;
    device const half *x = input + (ulong)row0 * K + 4 * fm;
    // N tail: a past-FFN output clamps its weight rows to the last
    // valid pair; the epilogue's store guard drops those outputs, so
    // the K loop needs no per-load mask (the linear tile's N-tail
    // trick, per half).
    device const half *wip[FN];
#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint o = ob + (i >> 1) * 8;
        const uint oc = o < FFN ? o : FFN - 1;
        const uint wrow = (i & 1) ? (FFN + oc) : oc;
        wip[i] = weight + (ulong)wrow * K + 4 * fn;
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
    for (uint p = 0; p < FN / 2; ++p) {
        const uint o = ob + p * 8;
        if (o >= FFN) continue;  // N tail: whole output fragments drop
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= args.rows) continue;
                const float gate = float(half(acc[2 * p][j][e]));
                const float up = float(half(acc[2 * p + 1][j][e]));
                output[(ulong)row * FFN + o] =
                    half(gate / (1.0f + exp(-gate)) * up * (1.0f / 256.0f));
            }
    }
}

#define H3_LINEAR_SWIGLU_SCALE256_TILE_KERNEL_F16(name, tile_m, tile_n)                          \
    kernel void name(device const half *input [[buffer(0)]],                                    \
                     device const half *weight [[buffer(1)]],                                    \
                     device half *output [[buffer(2)]],                                          \
                     constant linear_swiglu_args &args [[buffer(3)]],                            \
                     uint2 tg [[threadgroup_position_in_grid]],                                   \
                     uint sg [[simdgroup_index_in_threadgroup]],                                 \
                     uint lane [[thread_index_in_simdgroup]]) {                                   \
        h3_linear_swiglu_scale256_tile_f16<tile_m, tile_n>(input, weight, output, args,          \
                                                           tg, sg, lane);                        \
    }

H3_LINEAR_SWIGLU_SCALE256_TILE_KERNEL_F16(h3_linear_swiglu_scale256_m32n256_f16, 32, 256)

#endif /* H3_GPU_FAMILY >= 7 (f16 tiles) */

#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 9

// Native bf16 twin of the f16 register-streaming tile above
// (docs/bf16-native.md, gap G1): a clone of h3_linear_tile with the
// operands as real bfloat — hardware bfloat x bfloat MMAs with fp32
// accumulation (h3_mma_acc<bfloat>, the same form the E12/E13 native
// flash kernels use). Apple7/8 have no bf16 matrix unit (native
// bfloat MMA corrupts there), so this is family 9+; families 7-8 keep
// the f32-widened _bf16_emu tiles. apple10 runs these too — the int8
// NAX surface is an opt-in overlay (tensor-ops policy), not a
// replacement, so with NAX darkened apple10 still has a native bf16
// linear route instead of falling to the naive floor. Untestable on the
// M1 Max by construction —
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

// K4a: FC1+SwiGLU fused epilogue (native bf16 twin). The tile computes
// one SwiGLU output column per weight-row pair: the N axis covers
// TileN/2 output columns (each = one gate row + one up row of the
// original [2*FFN][K] fc1 weight), and the lane's four column
// fragments are remapped so both halves of a pair land in the same
// lane — fragment i=0 reads gate row o, i=1 reads up row FFN+o, i=2
// reads gate row o+8, i=3 reads up row o+8, where o = ob + 8*(i/2).
// The weight tensor keeps its original layout (pure pointer remap, no
// load-time repack). The epilogue is byte-exact with the un-fused
// path: the split stores FC1's output as bfloat and h3_swiglu_bf16
// reads it back (float()), so the fused epilogue rounds the fp32
// accumulator to bfloat in-register before the silu product — same
// value, same rounding, same exp.
template <ushort TileM, ushort TileN>
inline void h3_linear_swiglu_tile_bf16(device const bfloat *input,
                                 device const bfloat *weight,
                                 device bfloat *output,
                                 constant linear_swiglu_args &args,
                                 uint2 tg, uint sg, uint lane) {
    const uint K = args.input_dim;
    const uint FFN = args.output_dim;
    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    // Output columns: TileN weight columns per threadgroup = TileN/2
    // SwiGLU outputs; each N-simdgroup covers FN*8/2 = 16 of them.
    const uint ob = tg.y * (TileN / 2) + (sg % SGN) * (FN * 8 / 2) + fm;
    device const bfloat *x = input + (ulong)row0 * K + 4 * fm;
    // N tail: a past-FFN output clamps its weight rows to the last
    // valid pair; the epilogue's store guard drops those outputs, so
    // the K loop needs no per-load mask (the linear tile's N-tail
    // trick, per half).
    device const bfloat *wip[FN];
#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint o = ob + (i >> 1) * 8;
        const uint oc = o < FFN ? o : FFN - 1;
        const uint wrow = (i & 1) ? (FFN + oc) : oc;
        wip[i] = weight + (ulong)wrow * K + 4 * fn;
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
    for (uint p = 0; p < FN / 2; ++p) {
        const uint o = ob + p * 8;
        if (o >= FFN) continue;  // N tail: whole output fragments drop
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= args.rows) continue;
                const float gate = float(bfloat(acc[2 * p][j][e]));
                const float up = float(bfloat(acc[2 * p + 1][j][e]));
                output[(ulong)row * FFN + o] =
                    bfloat(gate / (1.0f + exp(-gate)) * up);
            }
    }
}

#define H3_LINEAR_SWIGLU_TILE_KERNEL_BF16(name, tile_m, tile_n)                                 \
    kernel void name(device const bfloat *input [[buffer(0)]],                                 \
                     device const bfloat *weight [[buffer(1)]],                                 \
                     device bfloat *output [[buffer(2)]],                                       \
                     constant linear_swiglu_args &args [[buffer(3)]],                           \
                     uint2 tg [[threadgroup_position_in_grid]],                                 \
                     uint sg [[simdgroup_index_in_threadgroup]],                                \
                     uint lane [[thread_index_in_simdgroup]]) {                                 \
        h3_linear_swiglu_tile_bf16<tile_m, tile_n>(input, weight, output, args,                 \
                                                   tg, sg, lane);                               \
    }

H3_LINEAR_SWIGLU_TILE_KERNEL_BF16(h3_linear_swiglu_m32n256_bf16, 32, 256)

#endif /* H3_GPU_FAMILY >= 9 (native bf16 tiles) */

#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 7 && H3_GPU_FAMILY <= 9

// Element e (0..1) of a 32-bit word holding two packed bf16 values,
// widened to fp32 (exact: bf16 is the top half of an fp32 word). One
// integer op per element and no conversion instruction: the low half
// shifts into the top, the high half is already there — bit-identical
// to zero-extending the ushort and shifting.
inline float h3_pick_bf16_emu(uint32_t word, uint e) {
    return as_type<float>((e & 1) ? (word & 0xffff0000u) : (word << 16));
}

// Element e (0..7) of eight packed bf16 values in a uint4.
inline float h3_pick4_bf16_emu(uint4 v, uint e) {
    const uint32_t word = e < 2 ? v.x : (e < 4 ? v.y : (e < 6 ? v.z : v.w));
    return h3_pick_bf16_emu(word, e);
}

// Element e (0..3) of four packed bf16 values in a uint2.
inline float h3_pick2_bf16_emu(uint2 v, uint e) {
    const uint32_t word = e < 2 ? v.x : v.y;
    return h3_pick_bf16_emu(word, e);
}

// bf16 twin of h3_linear_tile above: identical loads (2-byte elements),
// K blocks, and operand reuse; operands widen to fp32 and the MMAs are
// hardware fp32 — the bf16-emu route (Apple7 has no bf16 matrix unit;
// native bfloat MMA corrupts below family 9), hence the _bf16_emu
// kernel names. The widen is a bit shift, and the products (8-bit
// mantissas) and the accumulation are exact in fp32 — the cleanest
// numerics of the two dtypes.
template <ushort TileM, ushort TileN>
inline void h3_linear_tile_bf16_emu(device const ushort *input,
                                 device const ushort *weight,
                                 device const ushort *bias,
                                 device ushort *output,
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
    device const ushort *x = input + (ulong)row0 * K + 4 * fm;
    // N tail: weight rows at or past N clamp to the last valid row;
    // what they feed only reaches outputs the store guard drops
    // (n >= N), so the K loop needs no per-load mask. Hoisted out of
    // the loop (loop-invariant); for N % TileN == 0 the clamp never
    // fires and the addresses are identical to the unclamped form.
    device const ushort *wip[FN];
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
            vec<float, 2> b[FM];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
                b[j] = vec<float, 2>(h3_pick2_bf16_emu(xv[j][0], s),
                                     h3_pick2_bf16_emu(xv[j][1], s));
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                const vec<float, 2> a(h3_pick4_bf16_emu(wv[i], s),
                                      h3_pick4_bf16_emu(wv[i], s + 4));
#pragma unroll
                for (uint j = 0; j < FM; ++j)
                    h3_mma_acc<float>(acc[i][j], a, b[j]);
            }
        }
    }

#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint n = col0 + 8 * i;
        if (n >= N) continue;  // N tail: whole fragments past N drop
        const float b = args.has_bias ? h3_bf16_to_f32(bias[n]) : 0.0f;
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= args.rows) continue;
                const ulong o = (ulong)row * N + n;
                output[o] = h3_f32_to_bf16(acc[i][j][e] + b);
            }
    }
}

#define H3_LINEAR_TILE_KERNEL_BF16_EMU(name, tile_m, tile_n)                                    \
    kernel void name(device const ushort *input [[buffer(0)]],                                  \
                     device const ushort *weight [[buffer(1)]],                                 \
                     device const ushort *bias [[buffer(2)]],                                   \
                     device ushort *output [[buffer(3)]],                                       \
                     constant linear_args &args [[buffer(4)]],                                  \
                     uint2 tg [[threadgroup_position_in_grid]],                                 \
                     uint sg [[simdgroup_index_in_threadgroup]],                                \
                     uint lane [[thread_index_in_simdgroup]]) {                                 \
        h3_linear_tile_bf16_emu<tile_m, tile_n>(input, weight, bias, output, args,              \
                                                tg, sg, lane);                                  \
    }

H3_LINEAR_TILE_KERNEL_BF16_EMU(h3_linear_m32n256_bf16_emu, 32, 256)
H3_LINEAR_TILE_KERNEL_BF16_EMU(h3_linear_m64n128_bf16_emu, 64, 128)

// K4a: FC1+SwiGLU fused epilogue (bf16-emu twin — the family 7-8
// route; operands widen to fp32, hardware fp32 MMAs). Same weight-row
// remap and byte-exact epilogue contract as the native twin above:
// the split stores FC1's output with h3_f32_to_bf16 and the swiglu
// emu kernel reads it back with h3_bf16_to_f32, so the fused
// epilogue rounds the fp32 accumulator to bf16 in-register before
// the silu product — same value, same rounding, same exp.
template <ushort TileM, ushort TileN>
inline void h3_linear_swiglu_tile_bf16_emu(device const ushort *input,
                                 device const ushort *weight,
                                 device ushort *output,
                                 constant linear_swiglu_args &args,
                                 uint2 tg, uint sg, uint lane) {
    const uint K = args.input_dim;
    const uint FFN = args.output_dim;
    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    // Output columns: TileN weight columns per threadgroup = TileN/2
    // SwiGLU outputs; each N-simdgroup covers FN*8/2 = 16 of them.
    const uint ob = tg.y * (TileN / 2) + (sg % SGN) * (FN * 8 / 2) + fm;
    device const ushort *x = input + (ulong)row0 * K + 4 * fm;
    // N tail: a past-FFN output clamps its weight rows to the last
    // valid pair; the epilogue's store guard drops those outputs, so
    // the K loop needs no per-load mask (the linear tile's N-tail
    // trick, per half).
    device const ushort *wip[FN];
#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint o = ob + (i >> 1) * 8;
        const uint oc = o < FFN ? o : FFN - 1;
        const uint wrow = (i & 1) ? (FFN + oc) : oc;
        wip[i] = weight + (ulong)wrow * K + 4 * fn;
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
            vec<float, 2> b[FM];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
                b[j] = vec<float, 2>(h3_pick2_bf16_emu(xv[j][0], s),
                                     h3_pick2_bf16_emu(xv[j][1], s));
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                const vec<float, 2> a(h3_pick4_bf16_emu(wv[i], s),
                                      h3_pick4_bf16_emu(wv[i], s + 4));
#pragma unroll
                for (uint j = 0; j < FM; ++j)
                    h3_mma_acc<float>(acc[i][j], a, b[j]);
            }
        }
    }

#pragma unroll
    for (uint p = 0; p < FN / 2; ++p) {
        const uint o = ob + p * 8;
        if (o >= FFN) continue;  // N tail: whole output fragments drop
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= args.rows) continue;
                const float gate =
                    h3_bf16_to_f32(h3_f32_to_bf16(acc[2 * p][j][e]));
                const float up =
                    h3_bf16_to_f32(h3_f32_to_bf16(acc[2 * p + 1][j][e]));
                output[(ulong)row * FFN + o] =
                    h3_f32_to_bf16(gate / (1.0f + exp(-gate)) * up);
            }
    }
}

#define H3_LINEAR_SWIGLU_TILE_KERNEL_BF16_EMU(name, tile_m, tile_n)                             \
    kernel void name(device const ushort *input [[buffer(0)]],                                 \
                     device const ushort *weight [[buffer(1)]],                                 \
                     device ushort *output [[buffer(2)]],                                       \
                     constant linear_swiglu_args &args [[buffer(3)]],                           \
                     uint2 tg [[threadgroup_position_in_grid]],                                 \
                     uint sg [[simdgroup_index_in_threadgroup]],                                \
                     uint lane [[thread_index_in_simdgroup]]) {                                 \
        h3_linear_swiglu_tile_bf16_emu<tile_m, tile_n>(input, weight, output, args,             \
                                                       tg, sg, lane);                           \
    }

H3_LINEAR_SWIGLU_TILE_KERNEL_BF16_EMU(h3_linear_swiglu_m32n256_bf16_emu, 32, 256)

#endif /* H3_GPU_FAMILY 7..9 (bf16 tiles) */

