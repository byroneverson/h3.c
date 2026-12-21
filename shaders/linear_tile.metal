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

// K4b: fused QKV projection + per-head RMSNorm + RoPE + scatter
// (native bf16 twin). The m32n256 tile computes one 32-row x 256-col
// slab of the grouped [rows][heads*3*head_dim] projection; the
// epilogue replaces both kernels of the split path after it (the
// plain linear store and the cooperative h3_qkv_rope kernel) with one
// dispatch, and the split's qkv intermediate is never written at all
// (it is write-only before SDPA overwrites it).
//
// Geometry: the grouped layout is 384-column head slots
// [q 128 | k 128 | v 128] per head, so column n lands in section
// S = n/128 (head S/3, type S%3: 0=q, 1=k, 2=v). A 256-col tile
// covers exactly two whole sections (sections are 128-aligned, tiles
// 256-aligned), and each simdgroup's 32-col band lies wholly inside
// one section (section_local = sg >> 2).
//
// Epilogue: v sections store straight from registers (the split's coop
// kernel copies them raw); q/k sections stage the RNE-rounded
// bfloat(acc) to threadgroup memory — the exact value the split's
// linear tile would have stored and the coop kernel read back — then
// the coop kernel's body runs per (section, row) job: lane 0 computes
// the RMS sum serially in dimension order (the coop kernel's fma chain
// is the byte-exactness contract; a tree reduction is NOT acceptable),
// rsqrt, norm+RoPE per lane over dims lane+32t, scatter to
// (row*heads+head)*head_dim+d. Jobs are dealt jid = sg + round*8 over
// <= 64 (2 sections x 32 rows); the inverse lives in a 64-float smem
// array written by the job's own simdgroup (simdgroup_barrier, the
// coop pattern). Tail rows (row >= rows) stage nothing and run no job
// — the split's store guards and the coop kernel's row guard produce
// no output there either.
template <ushort TileM, ushort TileN>
inline void h3_qkv_rope_fused_tile_bf16(device const bfloat *input,
                                 device const bfloat *weight,
                                 device const bfloat *q_weight,
                                 device const bfloat *k_weight,
                                 device const bfloat *rope_cos,
                                 device const bfloat *rope_sin,
                                 device bfloat *query,
                                 device bfloat *key,
                                 device bfloat *value,
                                 constant qkv_rope_fused_args &args,
                                 threadgroup bfloat *stage,
                                 threadgroup float *inv,
                                 uint2 tg, uint sg, uint lane) {
    static_assert(TileM == 32 && TileN == 256,
                  "the fused epilogue is the m32n256 shape only");
    constexpr uint WIDTH = 128;  // head_dim gate == 128 (host)
    const uint K = args.input_dim;
    const uint N = args.heads * args.head_dim * 3;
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
    // production N (3*inner) is % 256 == 0 (the gate), so the clamp
    // never fires — kept identical to the linear tile for the record.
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

    // --- Epilogue: stage q/k, scatter v, run the coop body ---
    // (stage/inv are the kernel's threadgroup arrays, passed in —
    // MSL forbids threadgroup memory in non-kernel functions, the
    // conv1d tile pattern.)
    const uint sec_local = sg >> 2;            // 32-col band -> section
    const uint sec_type = (tg.y * 2 + sec_local) % 3;  // 0=q 1=k 2=v
    const uint dim_base = (sg & 3) * 32 + fm;  // + 8*i within section
    const uint head = (tg.y * 2 + sec_local) / 3;
#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint dim = dim_base + 8 * i;
#pragma unroll
        for (uint j = 0; j < FM; ++j) {
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= args.rows) continue;  // row tail: no stores
                if (sec_type == 2) {
                    // v: the coop kernel copies the linear tile's
                    // stored bfloat(raw acc) — store it directly.
                    value[(ulong)(row * args.heads + head) * WIDTH + dim] =
                        bfloat(acc[i][j][e]);
                } else {
                    // q/k: stage the RNE-rounded value the split would
                    // have written (the coop kernel's sum input).
                    stage[(sec_local * TileM + row - tg.x * TileM) *
                              WIDTH + dim] = bfloat(acc[i][j][e]);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One job per (q/k section, row): lane 0's serial sum chain is the
    // coop kernel's byte-exact contract; the remaining lanes cover
    // dims lane+32t exactly as the coop epilogue does.
    const uint tile_rows = min(args.rows - tg.x * TileM, (uint)TileM);
    for (uint jid = sg; jid < 2 * TileM; jid += SGN) {
        const uint sec = jid / TileM;
        const uint rl = jid % TileM;
        const uint stype = (tg.y * 2 + sec) % 3;
        if (stype == 2 || rl >= tile_rows) continue;
        const uint row = tg.x * TileM + rl;
        const uint jhead = (tg.y * 2 + sec) / 3;
        const uint stage_base = (sec * TileM + rl) * WIDTH;
        device const bfloat *w = stype == 0 ? q_weight : k_weight;
        device bfloat *out = stype == 0 ? query : key;
        if (lane == 0) {
            float sum = 0.0f;
            for (uint dimension = 0; dimension < WIDTH; dimension++) {
                float element = float(stage[stage_base + dimension]);
                sum = fma(element, element, sum);
            }
            inv[jid] = rsqrt(sum / float(args.head_dim) + args.epsilon);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint dimension = lane; dimension < WIDTH; dimension += 32) {
            float x0 = float(stage[stage_base + dimension]) * inv[jid] *
                       float(w[dimension]);
            if (dimension < args.rope_half) {
                uint pair = dimension + args.rope_half;
                float x1 = float(stage[stage_base + pair]) * inv[jid] *
                           float(w[pair]);
                float c = float(rope_cos[row * args.rope_half + dimension]);
                float s = float(rope_sin[row * args.rope_half + dimension]);
                x0 = x0 * c - x1 * s;
            } else if (dimension < args.rope_half * 2) {
                uint pair = dimension - args.rope_half;
                float x1 = float(stage[stage_base + pair]) * inv[jid] *
                           float(w[pair]);
                float c = float(rope_cos[row * args.rope_half + pair]);
                float s = float(rope_sin[row * args.rope_half + pair]);
                x0 = x0 * c + x1 * s;
            }
            uint output_index =
                (row * args.heads + jhead) * args.head_dim + dimension;
            out[output_index] = bfloat(x0);
        }
    }
}

// The kernel's threadgroup arrays: 16 KB stage (2 sections x tile_m
// rows x 128 bf16) + 256 B inversions. MSL forbids threadgroup memory
// in non-kernel functions (the conv1d tile pattern), so they live
// here and the tile takes pointers.
#define H3_QKV_ROPE_FUSED_TILE_KERNEL_BF16(name, tile_m, tile_n)                               \
    kernel void name(device const bfloat *input [[buffer(0)]],                                  \
                     device const bfloat *weight [[buffer(1)]],                                 \
                     device const bfloat *q_weight [[buffer(2)]],                               \
                     device const bfloat *k_weight [[buffer(3)]],                               \
                     device const bfloat *rope_cos [[buffer(4)]],                               \
                     device const bfloat *rope_sin [[buffer(5)]],                               \
                     device bfloat *query [[buffer(6)]],                                        \
                     device bfloat *key [[buffer(7)]],                                          \
                     device bfloat *value [[buffer(8)]],                                        \
                     constant qkv_rope_fused_args &args [[buffer(9)]],                          \
                     uint2 tg [[threadgroup_position_in_grid]],                                 \
                     uint sg [[simdgroup_index_in_threadgroup]],                                \
                     uint lane [[thread_index_in_simdgroup]]) {                                 \
        threadgroup bfloat stage[2 * tile_m * 128];              \
        threadgroup float inv[2 * tile_m];                               \
        h3_qkv_rope_fused_tile_bf16<tile_m, tile_n>(input, weight, q_weight, k_weight,         \
                                                    rope_cos, rope_sin, query, key, value,     \
                                                    args, stage, inv, tg, sg, lane);           \
    }

H3_QKV_ROPE_FUSED_TILE_KERNEL_BF16(h3_qkv_rope_fused_m32n256_bf16, 32, 256)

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

// K4b: fused QKV+norm+RoPE tile (bf16-emu twin — the family 7-8
// route; operands widen to fp32, hardware fp32 MMAs). Same geometry,
// staging, and byte-exact epilogue contract as the native twin above:
// the split stores the linear tile's output with h3_f32_to_bf16 and
// the coop emu kernel reads it back with h3_bf16_to_f32, so the fused
// epilogue stages h3_f32_to_bf16(acc) — same value, same rounding,
// same serial sum chain, same rsqrt, same expressions.
template <ushort TileM, ushort TileN>
inline void h3_qkv_rope_fused_tile_bf16_emu(device const ushort *input,
                                 device const ushort *weight,
                                 device const ushort *q_weight,
                                 device const ushort *k_weight,
                                 device const ushort *rope_cos,
                                 device const ushort *rope_sin,
                                 device ushort *query,
                                 device ushort *key,
                                 device ushort *value,
                                 constant qkv_rope_fused_args &args,
                                 threadgroup ushort *stage,
                                 threadgroup float *inv,
                                 uint2 tg, uint sg, uint lane) {
    static_assert(TileM == 32 && TileN == 256,
                  "the fused epilogue is the m32n256 shape only");
    constexpr uint WIDTH = 128;  // head_dim gate == 128 (host)
    const uint K = args.input_dim;
    const uint N = args.heads * args.head_dim * 3;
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
    // production N (3*inner) is % 256 == 0 (the gate), so the clamp
    // never fires — kept identical to the linear tile for the record.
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
    // --- Epilogue: stage q/k, scatter v, run the coop body ---
    // (stage/inv are the kernel's threadgroup arrays, passed in —
    // MSL forbids threadgroup memory in non-kernel functions, the
    // conv1d tile pattern.)
    const uint sec_local = sg >> 2;            // 32-col band -> section
    const uint sec_type = (tg.y * 2 + sec_local) % 3;  // 0=q 1=k 2=v
    const uint dim_base = (sg & 3) * 32 + fm;  // + 8*i within section
    const uint head = (tg.y * 2 + sec_local) / 3;
#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint dim = dim_base + 8 * i;
#pragma unroll
        for (uint j = 0; j < FM; ++j) {
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= args.rows) continue;  // row tail: no stores
                if (sec_type == 2) {
                    // v: the coop kernel copies the linear tile's
                    // stored bf16(raw acc) — store it directly.
                    value[(ulong)(row * args.heads + head) * WIDTH + dim] =
                        h3_f32_to_bf16(acc[i][j][e]);
                } else {
                    // q/k: stage the RNE-rounded value the split would
                    // have written (the coop kernel's sum input).
                    stage[(sec_local * TileM + row - tg.x * TileM) *
                              WIDTH + dim] = h3_f32_to_bf16(acc[i][j][e]);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One job per (q/k section, row): lane 0's serial sum chain is the
    // coop kernel's byte-exact contract; the remaining lanes cover
    // dims lane+32t exactly as the coop epilogue does.
    const uint tile_rows = min(args.rows - tg.x * TileM, (uint)TileM);
    for (uint jid = sg; jid < 2 * TileM; jid += SGN) {
        const uint sec = jid / TileM;
        const uint rl = jid % TileM;
        const uint stype = (tg.y * 2 + sec) % 3;
        if (stype == 2 || rl >= tile_rows) continue;
        const uint row = tg.x * TileM + rl;
        const uint jhead = (tg.y * 2 + sec) / 3;
        const uint stage_base = (sec * TileM + rl) * WIDTH;
        device const ushort *w = stype == 0 ? q_weight : k_weight;
        device ushort *out = stype == 0 ? query : key;
        if (lane == 0) {
            float sum = 0.0f;
            for (uint dimension = 0; dimension < WIDTH; dimension++) {
                float element =
                    h3_bf16_to_f32(stage[stage_base + dimension]);
                sum = fma(element, element, sum);
            }
            inv[jid] = rsqrt(sum / float(args.head_dim) + args.epsilon);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint dimension = lane; dimension < WIDTH; dimension += 32) {
            float x0 = h3_bf16_to_f32(stage[stage_base + dimension]) *
                           inv[jid] *
                       h3_bf16_to_f32(w[dimension]);
            if (dimension < args.rope_half) {
                uint pair = dimension + args.rope_half;
                float x1 =
                    h3_bf16_to_f32(stage[stage_base + pair]) * inv[jid] *
                    h3_bf16_to_f32(w[pair]);
                float c = h3_bf16_to_f32(
                    rope_cos[row * args.rope_half + dimension]);
                float s = h3_bf16_to_f32(
                    rope_sin[row * args.rope_half + dimension]);
                x0 = x0 * c - x1 * s;
            } else if (dimension < args.rope_half * 2) {
                uint pair = dimension - args.rope_half;
                float x1 =
                    h3_bf16_to_f32(stage[stage_base + pair]) * inv[jid] *
                    h3_bf16_to_f32(w[pair]);
                float c = h3_bf16_to_f32(
                    rope_cos[row * args.rope_half + pair]);
                float s = h3_bf16_to_f32(
                    rope_sin[row * args.rope_half + pair]);
                x0 = x0 * c + x1 * s;
            }
            uint output_index =
                (row * args.heads + jhead) * args.head_dim + dimension;
            out[output_index] = h3_f32_to_bf16(x0);
        }
    }
}

// The kernel's threadgroup arrays: 16 KB stage (2 sections x tile_m
// rows x 128 bf16) + 256 B inversions — the emu twin's budget, same
// shape as the native macro above.
#define H3_QKV_ROPE_FUSED_TILE_KERNEL_BF16_EMU(name, tile_m, tile_n)                           \
    kernel void name(device const ushort *input [[buffer(0)]],                                  \
                     device const ushort *weight [[buffer(1)]],                                 \
                     device const ushort *q_weight [[buffer(2)]],                               \
                     device const ushort *k_weight [[buffer(3)]],                               \
                     device const ushort *rope_cos [[buffer(4)]],                               \
                     device const ushort *rope_sin [[buffer(5)]],                               \
                     device ushort *query [[buffer(6)]],                                        \
                     device ushort *key [[buffer(7)]],                                          \
                     device ushort *value [[buffer(8)]],                                        \
                     constant qkv_rope_fused_args &args [[buffer(9)]],                          \
                     uint2 tg [[threadgroup_position_in_grid]],                                 \
                     uint sg [[simdgroup_index_in_threadgroup]],                                \
                     uint lane [[thread_index_in_simdgroup]]) {                                 \
        threadgroup ushort stage[2 * tile_m * 128];              \
        threadgroup float inv[2 * tile_m];                               \
        h3_qkv_rope_fused_tile_bf16_emu<tile_m, tile_n>(input, weight, q_weight, k_weight,     \
                                                    rope_cos, rope_sin, query, key, value,     \
                                                    args, stage, inv, tg, sg, lane);           \
    }

H3_QKV_ROPE_FUSED_TILE_KERNEL_BF16_EMU(h3_qkv_rope_fused_m32n256_bf16_emu, 32, 256)

#endif /* H3_GPU_FAMILY 7..9 (bf16 tiles) */

