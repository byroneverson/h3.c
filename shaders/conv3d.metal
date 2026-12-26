#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 7

// f32 twin of h3_linear_tile_bf16_emu: identical lane map, K blocks, and
// operand reuse. Elements are 4 bytes, so each packed load doubles:
// the former uint2/uint4 become float4 pairs (same element counts per
// lane — 8 input and 8 weight elements per K block). There is no widen
// step (the operands are already fp32) and the MMAs are the same
// h3_mma_acc<float> the bf16 path uses, so the MMA pipe does identical
// work; the cost is doubled operand registers (32+32 vs 16+16 per lane
// per K block) — whether the fp32 MMA pipe or the extra registers bind
// first is the measured question (K7 increment 9).
//
// K1 research: FM_/FN_ (fragments per lane along M/N) are template
// parameters now; the production instantiations pass 4/4 exactly as the
// former hardcoded constants, and the _thin variants pass 4/2 — half
// the per-lane accumulators and weight registers, twice the threadgroups
// for the same tile area (the short-K shapes measured worse with any
// fattened per-thread state, so the occupancy direction is the open one).
template <ushort TileM, ushort TileN, ushort FM_, ushort FN_>
inline void h3_linear_tile_f32(device const float *input,
                               device const float *weight,
                               device const float *bias,
                               device float *output,
                               constant linear_args &args,
                               uint2 tg, uint sg, uint lane) {
    const uint K = args.input_dim;
    const uint N = args.output_dim;
    constexpr uint FM = FM_;
    constexpr uint FN = FN_;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = tg.y * TileN + (sg % SGN) * FN * 8 + fm;
    device const float *x = input + (ulong)row0 * K + 4 * fm;
    // N tail: weight rows at or past N clamp to the last valid row;
    // what they feed only reaches outputs the store guard drops
    // (n >= N), so the K loop needs no per-load mask. Hoisted out of
    // the loop (loop-invariant); for N % TileN == 0 the clamp never
    // fires and the addresses are identical to the unclamped form.
    device const float *wip[FN];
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
        float4 xv[FM][2];
        float4 wv[FN][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                xv[j][e] = *reinterpret_cast<device const float4 *>(
                    x + (ulong)(8 * j + e) * K + k);
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            wv[i][0] = *reinterpret_cast<device const float4 *>(wip[i] + k);
            wv[i][1] =
                *reinterpret_cast<device const float4 *>(wip[i] + k + 4);
        }
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            vec<float, 2> b[FM];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
                b[j] = vec<float, 2>(xv[j][0][s], xv[j][1][s]);
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                const vec<float, 2> a(wv[i][0][s], wv[i][1][s]);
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
        const float b = args.has_bias ? bias[n] : 0.0f;
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= args.rows) continue;
                const ulong o = (ulong)row * N + n;
                output[o] = acc[i][j][e] + b;
            }
    }
}

#define H3_LINEAR_TILE_KERNEL_F32(name, tile_m, tile_n, frag_m, frag_n)                        \
    kernel void name(device const float *input [[buffer(0)]],                                   \
                     device const float *weight [[buffer(1)]],                                  \
                     device const float *bias [[buffer(2)]],                                    \
                     device float *output [[buffer(3)]],                                        \
                     constant linear_args &args [[buffer(4)]],                                  \
                     uint2 tg [[threadgroup_position_in_grid]],                                 \
                     uint sg [[simdgroup_index_in_threadgroup]],                                \
                     uint lane [[thread_index_in_simdgroup]]) {                                 \
        h3_linear_tile_f32<tile_m, tile_n, frag_m, frag_n>(                                     \
            input, weight, bias, output, args, tg, sg, lane);                                   \
    }

H3_LINEAR_TILE_KERNEL_F32(h3_linear_m32n256_f32, 32, 256, 4, 4)
H3_LINEAR_TILE_KERNEL_F32(h3_linear_m64n128_f32, 64, 128, 4, 4)
// K1 research: exact-fit N=64 tile (audio VAE encoder residual
// pointwise K=N=64, rows 640k). The n128 tile wastes half its MMA
// work there (10.5 GFLOP computed for 5.24 useful); this variant does
// the same lane map / K-block algebra at TileN=64 (SGN=2, 4 simdgroups,
// 128 threads) so every computed output is stored.
H3_LINEAR_TILE_KERNEL_F32(h3_linear_m64n64_f32, 64, 64, 4, 4)

// K7 inc 18: MMA implicit-GEMM f32 dense conv3d (the visual encoder's
// dominant surface). Same register-stream fragment algebra as
// h3_linear_tile_f32 (lane map, 32-wide K blocks, float4 fragment
// loads, N-tail weight clamp, store guard), but the A operand is the
// conv im2col gather. The GEMM view is M = flattened output positions,
// N = c_out, K = tap-outer / ci-inner, so each tap's ci run is
// contiguous in NDHWC and the A load computes the row's input base for
// the tap (the gather) and reads a contiguous ci float4. The weight is
// [c_out][tap][ci] (ci fastest) so the B operand streams like the GEMM.
// Requires c_in % 32 == 0 (clean 32-ci blocks per tap); c_out and M
// tails clamp (weight row -> N-1, gather row -> M-1) and the store
// guard drops the out-of-range results, so no row-pad scratch is needed.
inline uint h3_conv3d_gather_base(uint m, uint D_in, uint H_in, uint W_in,
                                  uint c_in, uint M, uint D_out, uint H_out,
                                  uint W_out, uint sd, uint sh, uint sw,
                                  uint kd, uint kh_t, uint kw_t,
                                  uint dd, uint dh, uint dw) {
    if (m >= M) m = M - 1;  // M tail: clamp to a valid position
    const uint hw_out = H_out * W_out;
    const uint w_out = m % W_out;
    const uint h_out = (m / W_out) % H_out;
    const uint d_out = (m / hw_out) % D_out;
    const uint b = m / (hw_out * D_out);
    const uint di = d_out * sd + kd * dd;
    const uint hi = h_out * sh + kh_t * dh;
    const uint wi = w_out * sw + kw_t * dw;
    return (((b * D_in + di) * H_in + hi) * W_in + wi) * c_in;
}

template <ushort TileM, ushort TileN>
inline void h3_conv3d_tile_f32(device const float *input,
                               device const float *weight,
                               device const float *bias,
                               device float *output,
                               constant conv3d_args &args,
                               uint2 tg, uint sg, uint lane) {
    const uint M = args.batch * args.depth_out * args.height_out *
                   args.width_out;
    const uint N = args.c_out;
    const uint c_in = args.c_in;
    const uint kvol = args.kt * args.kh * args.kw;
    const uint khkw = args.kh * args.kw;

    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = tg.y * TileN + (sg % SGN) * FN * 8 + fm;

    float2 acc[FN][FM];
#pragma unroll
    for (uint i = 0; i < FN; ++i)
#pragma unroll
        for (uint j = 0; j < FM; ++j)
            acc[i][j] = float2(0.0f);

    for (uint tap = 0; tap < kvol; ++tap) {
        const uint kd = tap / khkw;
        const uint kh_t = (tap / args.kw) % args.kh;
        const uint kw_t = tap % args.kw;
        // Per-row gather bases for this tap (the im2col row addresses).
        uint basel[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                basel[j][e] = h3_conv3d_gather_base(
                    row0 + 8 * j + e, args.depth_in, args.height_in,
                    args.width_in, c_in, M, args.depth_out, args.height_out,
                    args.width_out, args.sd, args.sh, args.sw, kd, kh_t,
                    kw_t, args.dd, args.dh, args.dw);
        // B operand rows for this tap: weight[c_out][tap][ci], ci fastest.
        device const float *wtap[FN];
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            const uint wrow = col0 + 8 * i;
            wtap[i] = weight +
                      (ulong)(wrow < N ? wrow : N - 1) * (kvol * c_in) +
                      tap * c_in + 4 * fn;
        }
        for (uint ci0 = 0; ci0 < c_in; ci0 += 32) {
            float4 xv[FM][2];
            float4 wv[FN][2];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
#pragma unroll
                for (uint e = 0; e < 2; ++e)
                    xv[j][e] = *reinterpret_cast<device const float4 *>(
                        input + basel[j][e] + ci0 + 4 * fm);
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                wv[i][0] = *reinterpret_cast<device const float4 *>(
                    wtap[i] + ci0);
                wv[i][1] = *reinterpret_cast<device const float4 *>(
                    wtap[i] + ci0 + 4);
            }
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                vec<float, 2> b[FM];
#pragma unroll
                for (uint j = 0; j < FM; ++j)
                    b[j] = vec<float, 2>(xv[j][0][s], xv[j][1][s]);
#pragma unroll
                for (uint i = 0; i < FN; ++i) {
                    const vec<float, 2> a(wv[i][0][s], wv[i][1][s]);
#pragma unroll
                    for (uint j = 0; j < FM; ++j)
                        h3_mma_acc<float>(acc[i][j], a, b[j]);
                }
            }
        }
    }

#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint n = col0 + 8 * i;
        if (n >= N) continue;  // N tail: whole fragments past N drop
        const float b = args.has_bias ? bias[n] : 0.0f;
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= M) continue;  // M tail
                const ulong o = (ulong)row * N + n;
                output[o] = acc[i][j][e] + b;
            }
    }
}

#define H3_CONV3D_TILE_KERNEL_F32(name, tile_m, tile_n)                                  \
    kernel void name(device const float *input [[buffer(0)]],                            \
                     device const float *weight [[buffer(1)]],                           \
                     device const float *bias [[buffer(2)]],                             \
                     device float *output [[buffer(3)]],                                 \
                     constant conv3d_args &args [[buffer(4)]],                           \
                     uint2 tg [[threadgroup_position_in_grid]],                          \
                     uint sg [[simdgroup_index_in_threadgroup]],                         \
                     uint lane [[thread_index_in_simdgroup]]) {                          \
        h3_conv3d_tile_f32<tile_m, tile_n>(input, weight, bias, output, args, tg, sg,    \
                                           lane);                                        \
    }

H3_CONV3D_TILE_KERNEL_F32(h3_conv3d_m32n256_f32, 32, 256)
H3_CONV3D_TILE_KERNEL_F32(h3_conv3d_m64n128_f32, 64, 128)
// K7 inc 18: narrow-N tile for tiny c_out (LUP conv_out, 512->24): the
// n128 tile wastes >=75% of the MMA work at c_out=24 (measured 1.19 TF
// ~= 6.11 x 24/128 — pure waste bound); n32 cuts it to 1.33x. Dispatch
// picks it only when c_out <= 32 (grid_y stays 1; wider c_out would
// multiply input re-reads by the extra y-tiles).
H3_CONV3D_TILE_KERNEL_F32(h3_conv3d_m256n32_f32, 256, 32)

// Package B1 (bf16 reference-VAE encoder): bf16-emu twin of the dense
// MMA conv3d. Identical tap/ci loops, lane map, hardware f32 MMAs, and
// accumulation order as h3_conv3d_tile_f32 — only the load/store types
// change: bf16 (ushort) I/O widened to f32 by the exact bit shift and
// narrowed RN-even on store. Apple7 has no bf16 matrix unit, hence the
// _bf16_emu names (registered for family 7-8 only). The 4-channel loads
// ride ushort4 (8-byte aligned: the ci offset is always a multiple of 4,
// the same alignment the f32 float4 load already requires).
template <ushort TileM, ushort TileN>
inline void h3_conv3d_tile_bf16_emu(device const ushort *input,
                                    device const ushort *weight,
                                    device const ushort *bias,
                                    device ushort *output,
                                    constant conv3d_args &args,
                                    uint2 tg, uint sg, uint lane) {
    const uint M = args.batch * args.depth_out * args.height_out *
                   args.width_out;
    const uint N = args.c_out;
    const uint c_in = args.c_in;
    const uint kvol = args.kt * args.kh * args.kw;
    const uint khkw = args.kh * args.kw;

    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = tg.y * TileN + (sg % SGN) * FN * 8 + fm;

    float2 acc[FN][FM];
#pragma unroll
    for (uint i = 0; i < FN; ++i)
#pragma unroll
        for (uint j = 0; j < FM; ++j)
            acc[i][j] = float2(0.0f);

    for (uint tap = 0; tap < kvol; ++tap) {
        const uint kd = tap / khkw;
        const uint kh_t = (tap / args.kw) % args.kh;
        const uint kw_t = tap % args.kw;
        // Per-row gather bases for this tap (the im2col row addresses).
        uint basel[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                basel[j][e] = h3_conv3d_gather_base(
                    row0 + 8 * j + e, args.depth_in, args.height_in,
                    args.width_in, c_in, M, args.depth_out, args.height_out,
                    args.width_out, args.sd, args.sh, args.sw, kd, kh_t,
                    kw_t, args.dd, args.dh, args.dw);
        // B operand rows for this tap: weight[c_out][tap][ci], ci fastest.
        device const ushort *wtap[FN];
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            const uint wrow = col0 + 8 * i;
            wtap[i] = weight +
                      (ulong)(wrow < N ? wrow : N - 1) * (kvol * c_in) +
                      tap * c_in + 4 * fn;
        }
        for (uint ci0 = 0; ci0 < c_in; ci0 += 32) {
            float4 xv[FM][2];
            float4 wv[FN][2];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
#pragma unroll
                for (uint e = 0; e < 2; ++e)
                    xv[j][e] = h3_bf16x4_to_f32(
                        *reinterpret_cast<device const ushort4 *>(
                            input + basel[j][e] + ci0 + 4 * fm));
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                wv[i][0] = h3_bf16x4_to_f32(*reinterpret_cast<
                            device const ushort4 *>(wtap[i] + ci0));
                wv[i][1] = h3_bf16x4_to_f32(*reinterpret_cast<
                            device const ushort4 *>(wtap[i] + ci0 + 4));
            }
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                vec<float, 2> b[FM];
#pragma unroll
                for (uint j = 0; j < FM; ++j)
                    b[j] = vec<float, 2>(xv[j][0][s], xv[j][1][s]);
#pragma unroll
                for (uint i = 0; i < FN; ++i) {
                    const vec<float, 2> a(wv[i][0][s], wv[i][1][s]);
#pragma unroll
                    for (uint j = 0; j < FM; ++j)
                        h3_mma_acc<float>(acc[i][j], a, b[j]);
                }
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
                if (row >= M) continue;  // M tail
                const ulong o = (ulong)row * N + n;
                output[o] = h3_f32_to_bf16(acc[i][j][e] + b);
            }
    }
}

#define H3_CONV3D_TILE_KERNEL_BF16_EMU(name, tile_m, tile_n)                       \
    kernel void name(device const ushort *input [[buffer(0)]],                     \
                     device const ushort *weight [[buffer(1)]],                    \
                     device const ushort *bias [[buffer(2)]],                      \
                     device ushort *output [[buffer(3)]],                          \
                     constant conv3d_args &args [[buffer(4)]],                     \
                     uint2 tg [[threadgroup_position_in_grid]],                    \
                     uint sg [[simdgroup_index_in_threadgroup]],                   \
                     uint lane [[thread_index_in_simdgroup]]) {                    \
        h3_conv3d_tile_bf16_emu<tile_m, tile_n>(input, weight, bias, output, args, \
                                            tg, sg, lane);                         \
    }

H3_CONV3D_TILE_KERNEL_BF16_EMU(h3_conv3d_m32n256_bf16_emu, 32, 256)
H3_CONV3D_TILE_KERNEL_BF16_EMU(h3_conv3d_m64n128_bf16_emu, 64, 128)
H3_CONV3D_TILE_KERNEL_BF16_EMU(h3_conv3d_m256n32_bf16_emu, 256, 32)

#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 9
// Package B4 (native bf16 encoder, family 9+): native bfloat twin of the
// dense MMA conv3d. Identical tap/ci loops, lane map, and accumulation
// order as h3_conv3d_tile_bf16_emu — but the operands are real bfloat:
// hardware bfloat x bfloat MMAs with fp32 accumulation
// (h3_mma_acc<bfloat>, the same form the E12/E13 native flash and the G1
// native linear tiles use). Apple7/8 have no bf16 matrix unit (native
// bfloat MMA corrupts there), so this is family 9+; families 7-8 keep
// the f32-widened _bf16_emu tiles (docs/bf16-native.md rule 1 + G1).
// The 4-channel loads ride bfloat4 (8-byte aligned: the ci offset is
// always a multiple of 4 — the same alignment the emu's ushort4 load and
// the f32 float4 load already require). Untestable on the M1 Max by
// construction: the family-9 metal compile is the verification, and
// bit-exactness vs the emu/f32 tile follows from bf16 x bf16 products
// being exact in f32 and accumulated in f32 in the identical order (the
// G1/E12/E13 premise; the B1 parity already proved emu == f32 bit-exact).
template <ushort TileM, ushort TileN>
inline void h3_conv3d_tile_bf16(device const bfloat *input,
                                device const bfloat *weight,
                                device const bfloat *bias,
                                device bfloat *output,
                                constant conv3d_args &args,
                                uint2 tg, uint sg, uint lane) {
    const uint M = args.batch * args.depth_out * args.height_out *
                   args.width_out;
    const uint N = args.c_out;
    const uint c_in = args.c_in;
    const uint kvol = args.kt * args.kh * args.kw;
    const uint khkw = args.kh * args.kw;

    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = tg.y * TileN + (sg % SGN) * FN * 8 + fm;

    float2 acc[FN][FM];
#pragma unroll
    for (uint i = 0; i < FN; ++i)
#pragma unroll
        for (uint j = 0; j < FM; ++j)
            acc[i][j] = float2(0.0f);

    for (uint tap = 0; tap < kvol; ++tap) {
        const uint kd = tap / khkw;
        const uint kh_t = (tap / args.kw) % args.kh;
        const uint kw_t = tap % args.kw;
        // Per-row gather bases for this tap (the im2col row addresses).
        uint basel[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                basel[j][e] = h3_conv3d_gather_base(
                    row0 + 8 * j + e, args.depth_in, args.height_in,
                    args.width_in, c_in, M, args.depth_out, args.height_out,
                    args.width_out, args.sd, args.sh, args.sw, kd, kh_t,
                    kw_t, args.dd, args.dh, args.dw);
        // B operand rows for this tap: weight[c_out][tap][ci], ci fastest.
        device const bfloat *wtap[FN];
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            const uint wrow = col0 + 8 * i;
            wtap[i] = weight +
                      (ulong)(wrow < N ? wrow : N - 1) * (kvol * c_in) +
                      tap * c_in + 4 * fn;
        }
        for (uint ci0 = 0; ci0 < c_in; ci0 += 32) {
            bfloat4 xv[FM][2];
            bfloat4 wv[FN][2];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
#pragma unroll
                for (uint e = 0; e < 2; ++e)
                    xv[j][e] = *reinterpret_cast<device const bfloat4 *>(
                        input + basel[j][e] + ci0 + 4 * fm);
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                wv[i][0] = *reinterpret_cast<device const bfloat4 *>(
                    wtap[i] + ci0);
                wv[i][1] = *reinterpret_cast<device const bfloat4 *>(
                    wtap[i] + ci0 + 4);
            }
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                vec<bfloat, 2> b[FM];
#pragma unroll
                for (uint j = 0; j < FM; ++j)
                    b[j] = vec<bfloat, 2>(xv[j][0][s], xv[j][1][s]);
#pragma unroll
                for (uint i = 0; i < FN; ++i) {
                    const vec<bfloat, 2> a(wv[i][0][s], wv[i][1][s]);
#pragma unroll
                    for (uint j = 0; j < FM; ++j)
                        h3_mma_acc<bfloat>(acc[i][j], a, b[j]);
                }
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
                if (row >= M) continue;  // M tail
                const ulong o = (ulong)row * N + n;
                output[o] = bfloat(acc[i][j][e] + b);
            }
    }
}

#define H3_CONV3D_TILE_KERNEL_BF16(name, tile_m, tile_n)                          \
    kernel void name(device const bfloat *input [[buffer(0)]],                     \
                     device const bfloat *weight [[buffer(1)]],                    \
                     device const bfloat *bias [[buffer(2)]],                      \
                     device bfloat *output [[buffer(3)]],                          \
                     constant conv3d_args &args [[buffer(4)]],                     \
                     uint2 tg [[threadgroup_position_in_grid]],                    \
                     uint sg [[simdgroup_index_in_threadgroup]],                   \
                     uint lane [[thread_index_in_simdgroup]]) {                    \
        h3_conv3d_tile_bf16<tile_m, tile_n>(input, weight, bias, output, args,     \
                                            tg, sg, lane);                         \
    }

H3_CONV3D_TILE_KERNEL_BF16(h3_conv3d_m32n256_bf16, 32, 256)
H3_CONV3D_TILE_KERNEL_BF16(h3_conv3d_m64n128_bf16, 64, 128)
H3_CONV3D_TILE_KERNEL_BF16(h3_conv3d_m256n32_bf16, 256, 32)
#endif /* H3_GPU_FAMILY >= 9 (native bf16 dense tiles) */

// K7 inc 18: thin-c_in variant of the MMA dense conv3d — for the small
// channel-count surfaces the 32-ci-block gate declines (the visual
// encoder's conv_in, c_in=3; the graph runs it at 0.53 TF, ~30x off the
// bandwidth floor). The K axis is repacked: each tap's ci run (<= 4
// channels) occupies 4 slots of a 32-slot block and 8 taps share a
// block, so the lane map is untouched — lane fm's four K slots
// (4fm..4fm+3) are exactly one tap's ci run, and the fragment algebra
// (which only ever sees slot indices) carries over unchanged. The A
// load reads the tap's real channels as guarded scalars and zeroes the
// unused slots (safe for any c_in <= 4 without padded input scratch:
// the 4th slot would otherwise read the next position's channel 0, or
// past the buffer end on the last row). The weight arrives pre-packed
// [c_out][blk][8 taps][4 slots] (zeros in the tail) — the B load is
// byte-identical to the dense kernel's with tap -> blk and a 32-slot
// row stride. K pads to ceil(kvol/8)*32 (k3^3: 128 slots for 81 real
// = 1.58x waste). c_in <= 4; c_out and M tails clamp exactly as the
// dense kernel. experimental: measured against the graph before any
// caller is routed here.
template <ushort TileM, ushort TileN>
inline void h3_conv3d_tile_thin_f32(device const float *input,
                                device const float *weight,
                                device const float *bias,
                                device float *output,
                                constant conv3d_args &args,
                                uint2 tg, uint sg, uint lane) {
    const uint M = args.batch * args.depth_out * args.height_out *
                   args.width_out;
    const uint N = args.c_out;
    const uint c_in = args.c_in;
    const uint kvol = args.kt * args.kh * args.kw;
    const uint khkw = args.kh * args.kw;
    const uint nblk = (kvol + 7) / 8;   // 32-slot blocks, 8 taps each

    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = tg.y * TileN + (sg % SGN) * FN * 8 + fm;

    float2 acc[FN][FM];
#pragma unroll
    for (uint i = 0; i < FN; ++i)
#pragma unroll
        for (uint j = 0; j < FM; ++j)
            acc[i][j] = float2(0.0f);

    for (uint blk = 0; blk < nblk; ++blk) {
        // This lane's tap within the block; tail taps clamp to the last
        // real tap (their packed weight slots are zero, so the gathered
        // value is dropped either way).
        uint tap = blk * 8 + fm;
        if (tap >= kvol) tap = kvol - 1;
        const uint kd = tap / khkw;
        const uint kh_t = (tap / args.kw) % args.kh;
        const uint kw_t = tap % args.kw;
        // Per-row gather bases for this (row, lane-tap) — the same
        // count as the dense kernel's per-tap bases, one tap per lane.
        uint basel[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                basel[j][e] = h3_conv3d_gather_base(
                    row0 + 8 * j + e, args.depth_in, args.height_in,
                    args.width_in, c_in, M, args.depth_out, args.height_out,
                    args.width_out, args.sd, args.sh, args.sw, kd, kh_t,
                    kw_t, args.dd, args.dh, args.dw);
        // B operand rows for this block: packed weight [c_out][blk][32].
        device const float *wtap[FN];
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            const uint wrow = col0 + 8 * i;
            wtap[i] = weight +
                      (ulong)(wrow < N ? wrow : N - 1) * (nblk * 32) +
                      blk * 32 + 4 * fn;
        }
        // A operand: the tap's real channels as scalars, unused slots
        // zero (c_in <= 4). basel + s (s < c_in) is always in bounds —
        // the gather position is valid by the geometry gate.
        float4 xv[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint base = basel[j][e];
                float4 v;
                v.x = input[base];
                v.y = 1 < c_in ? input[base + 1] : 0.0f;
                v.z = 2 < c_in ? input[base + 2] : 0.0f;
                v.w = 3 < c_in ? input[base + 3] : 0.0f;
                xv[j][e] = v;
            }
        float4 wv[FN][2];
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            wv[i][0] = *reinterpret_cast<device const float4 *>(
                wtap[i]);
            wv[i][1] = *reinterpret_cast<device const float4 *>(
                wtap[i] + 4);
        }
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            vec<float, 2> b[FM];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
                b[j] = vec<float, 2>(xv[j][0][s], xv[j][1][s]);
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                const vec<float, 2> a(wv[i][0][s], wv[i][1][s]);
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
        const float b = args.has_bias ? bias[n] : 0.0f;
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint row = row0 + 8 * j + e;
                if (row >= M) continue;  // M tail
                const ulong o = (ulong)row * N + n;
                output[o] = acc[i][j][e] + b;
            }
    }
}

#define H3_CONV3D_THIN_KERNEL_F32(name, tile_m, tile_n)                           \
    kernel void name(device const float *input [[buffer(0)]],                      \
                     device const float *weight [[buffer(1)]],                     \
                     device const float *bias [[buffer(2)]],                       \
                     device float *output [[buffer(3)]],                           \
                     constant conv3d_args &args [[buffer(4)]],                     \
                     uint2 tg [[threadgroup_position_in_grid]],                    \
                     uint sg [[simdgroup_index_in_threadgroup]],                   \
                     uint lane [[thread_index_in_simdgroup]]) {                    \
        h3_conv3d_tile_thin_f32<tile_m, tile_n>(input, weight, bias, output, args, \
                                            tg, sg, lane);                         \
    }

// conv_in's c_out=128 fills the n128 tile exactly.
H3_CONV3D_THIN_KERNEL_F32(h3_conv3d_thin_m64n128_f32, 64, 128)

// Package B1 (bf16 reference-VAE encoder): bf16-emu twin of the thin
// conv3d. Identical block/tap loops, guarded scalar A load, lane map,
// hardware f32 MMAs, and accumulation order as h3_conv3d_tile_thin_f32 —
// only the load/store types change (bf16 I/O widened by the exact bit
// shift, narrowed RN-even on store). The A load stays scalar (c_in <= 4,
// guarded per channel); the B load rides ushort4 (8-byte aligned: the
// packed-weight offset is a multiple of 4, the same alignment the f32
// float4 load already requires).
template <ushort TileM, ushort TileN>
inline void h3_conv3d_tile_thin_bf16_emu(device const ushort *input,
                                         device const ushort *weight,
                                         device const ushort *bias,
                                         device ushort *output,
                                         constant conv3d_args &args,
                                         uint2 tg, uint sg, uint lane) {
    const uint M = args.batch * args.depth_out * args.height_out *
                   args.width_out;
    const uint N = args.c_out;
    const uint c_in = args.c_in;
    const uint kvol = args.kt * args.kh * args.kw;
    const uint khkw = args.kh * args.kw;
    const uint nblk = (kvol + 7) / 8;   // 32-slot blocks, 8 taps each

    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = tg.y * TileN + (sg % SGN) * FN * 8 + fm;

    float2 acc[FN][FM];
#pragma unroll
    for (uint i = 0; i < FN; ++i)
#pragma unroll
        for (uint j = 0; j < FM; ++j)
            acc[i][j] = float2(0.0f);

    for (uint blk = 0; blk < nblk; ++blk) {
        // This lane's tap within the block; tail taps clamp to the last
        // real tap (their packed weight slots are zero, so the gathered
        // value is dropped either way).
        uint tap = blk * 8 + fm;
        if (tap >= kvol) tap = kvol - 1;
        const uint kd = tap / khkw;
        const uint kh_t = (tap / args.kw) % args.kh;
        const uint kw_t = tap % args.kw;
        // Per-row gather bases for this (row, lane-tap) — the same
        // count as the dense kernel's per-tap bases, one tap per lane.
        uint basel[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                basel[j][e] = h3_conv3d_gather_base(
                    row0 + 8 * j + e, args.depth_in, args.height_in,
                    args.width_in, c_in, M, args.depth_out, args.height_out,
                    args.width_out, args.sd, args.sh, args.sw, kd, kh_t,
                    kw_t, args.dd, args.dh, args.dw);
        // B operand rows for this block: packed weight [c_out][blk][32].
        device const ushort *wtap[FN];
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            const uint wrow = col0 + 8 * i;
            wtap[i] = weight +
                      (ulong)(wrow < N ? wrow : N - 1) * (nblk * 32) +
                      blk * 32 + 4 * fn;
        }
        // A operand: the tap's real channels as scalars, unused slots
        // zero (c_in <= 4). basel + s (s < c_in) is always in bounds —
        // the gather position is valid by the geometry gate.
        float4 xv[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint base = basel[j][e];
                float4 v;
                v.x = h3_bf16_to_f32(input[base]);
                v.y = 1 < c_in ? h3_bf16_to_f32(input[base + 1]) : 0.0f;
                v.z = 2 < c_in ? h3_bf16_to_f32(input[base + 2]) : 0.0f;
                v.w = 3 < c_in ? h3_bf16_to_f32(input[base + 3]) : 0.0f;
                xv[j][e] = v;
            }
        float4 wv[FN][2];
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            wv[i][0] = h3_bf16x4_to_f32(*reinterpret_cast<
                        device const ushort4 *>(wtap[i]));
            wv[i][1] = h3_bf16x4_to_f32(*reinterpret_cast<
                        device const ushort4 *>(wtap[i] + 4));
        }
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            vec<float, 2> b[FM];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
                b[j] = vec<float, 2>(xv[j][0][s], xv[j][1][s]);
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                const vec<float, 2> a(wv[i][0][s], wv[i][1][s]);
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
                if (row >= M) continue;  // M tail
                const ulong o = (ulong)row * N + n;
                output[o] = h3_f32_to_bf16(acc[i][j][e] + b);
            }
    }
}

#define H3_CONV3D_THIN_KERNEL_BF16_EMU(name, tile_m, tile_n)                       \
    kernel void name(device const ushort *input [[buffer(0)]],                     \
                     device const ushort *weight [[buffer(1)]],                    \
                     device const ushort *bias [[buffer(2)]],                      \
                     device ushort *output [[buffer(3)]],                          \
                     constant conv3d_args &args [[buffer(4)]],                     \
                     uint2 tg [[threadgroup_position_in_grid]],                    \
                     uint sg [[simdgroup_index_in_threadgroup]],                   \
                     uint lane [[thread_index_in_simdgroup]]) {                    \
        h3_conv3d_tile_thin_bf16_emu<tile_m, tile_n>(input, weight, bias,          \
                                            output, args, tg, sg, lane);           \
    }

// conv_in's c_out=128 fills the n128 tile exactly.
H3_CONV3D_THIN_KERNEL_BF16_EMU(h3_conv3d_thin_m64n128_bf16_emu, 64, 128)

#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 9
// Package B4 (native bf16 encoder, family 9+): native bfloat twin of the
// thin MMA conv3d. Identical block/tap loops, guarded scalar A load,
// lane map, and accumulation order as h3_conv3d_tile_thin_bf16_emu —
// but the operands are real bfloat: hardware bfloat x bfloat MMAs with
// fp32 accumulation (h3_mma_acc<bfloat>, the same form the E12/E13
// native flash and the G1 native linear tiles use). Apple7/8 have no
// bf16 matrix unit (native bfloat MMA corrupts there), so this is
// family 9+; families 7-8 keep the f32-widened _bf16_emu tile
// (docs/bf16-native.md rule 1 + G1). The A load stays scalar and
// guarded (c_in <= 4): the unused channel slots zero-fill with bfloat
// zero. The B load rides bfloat4 (8-byte aligned: the packed-weight
// offset is a multiple of 4, the same alignment the emu's ushort4 load
// already requires). Untestable on the M1 Max by construction: the
// family-9 metal compile is the verification, and bit-exactness vs the
// emu tile follows from bf16 x bf16 products being exact in f32 and
// accumulated in f32 in the identical order (the G1/E12/E13 premise;
// the B1 parity already proved emu == f32 bit-exact).
template <ushort TileM, ushort TileN>
inline void h3_conv3d_tile_thin_bf16(device const bfloat *input,
                                     device const bfloat *weight,
                                     device const bfloat *bias,
                                     device bfloat *output,
                                     constant conv3d_args &args,
                                     uint2 tg, uint sg, uint lane) {
    const uint M = args.batch * args.depth_out * args.height_out *
                   args.width_out;
    const uint N = args.c_out;
    const uint c_in = args.c_in;
    const uint kvol = args.kt * args.kh * args.kw;
    const uint khkw = args.kh * args.kw;
    const uint nblk = (kvol + 7) / 8;   // 32-slot blocks, 8 taps each

    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 4;
    constexpr uint SGN = TileN / (FN * 8);
    static_assert(TileM % (FM * 8) == 0 && TileN % (FN * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = tg.y * TileN + (sg % SGN) * FN * 8 + fm;

    float2 acc[FN][FM];
#pragma unroll
    for (uint i = 0; i < FN; ++i)
#pragma unroll
        for (uint j = 0; j < FM; ++j)
            acc[i][j] = float2(0.0f);

    for (uint blk = 0; blk < nblk; ++blk) {
        // This lane's tap within the block; tail taps clamp to the last
        // real tap (their packed weight slots are zero, so the gathered
        // value is dropped either way).
        uint tap = blk * 8 + fm;
        if (tap >= kvol) tap = kvol - 1;
        const uint kd = tap / khkw;
        const uint kh_t = (tap / args.kw) % args.kh;
        const uint kw_t = tap % args.kw;
        // Per-row gather bases for this (row, lane-tap) — the same
        // count as the dense kernel's per-tap bases, one tap per lane.
        uint basel[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                basel[j][e] = h3_conv3d_gather_base(
                    row0 + 8 * j + e, args.depth_in, args.height_in,
                    args.width_in, c_in, M, args.depth_out, args.height_out,
                    args.width_out, args.sd, args.sh, args.sw, kd, kh_t,
                    kw_t, args.dd, args.dh, args.dw);
        // B operand rows for this block: packed weight [c_out][blk][32].
        device const bfloat *wtap[FN];
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            const uint wrow = col0 + 8 * i;
            wtap[i] = weight +
                      (ulong)(wrow < N ? wrow : N - 1) * (nblk * 32) +
                      blk * 32 + 4 * fn;
        }
        // A operand: the tap's real channels as scalars, unused slots
        // zero (c_in <= 4). basel + s (s < c_in) is always in bounds —
        // the gather position is valid by the geometry gate.
        bfloat4 xv[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint base = basel[j][e];
                bfloat4 v;
                v.x = input[base];
                v.y = 1 < c_in ? input[base + 1] : bfloat(0);
                v.z = 2 < c_in ? input[base + 2] : bfloat(0);
                v.w = 3 < c_in ? input[base + 3] : bfloat(0);
                xv[j][e] = v;
            }
        bfloat4 wv[FN][2];
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            wv[i][0] = *reinterpret_cast<device const bfloat4 *>(wtap[i]);
            wv[i][1] = *reinterpret_cast<device const bfloat4 *>(wtap[i] + 4);
        }
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
            vec<bfloat, 2> b[FM];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
                b[j] = vec<bfloat, 2>(xv[j][0][s], xv[j][1][s]);
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                const vec<bfloat, 2> a(wv[i][0][s], wv[i][1][s]);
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
                if (row >= M) continue;  // M tail
                const ulong o = (ulong)row * N + n;
                output[o] = bfloat(acc[i][j][e] + b);
            }
    }
}

#define H3_CONV3D_THIN_KERNEL_BF16(name, tile_m, tile_n)                          \
    kernel void name(device const bfloat *input [[buffer(0)]],                     \
                     device const bfloat *weight [[buffer(1)]],                    \
                     device const bfloat *bias [[buffer(2)]],                      \
                     device bfloat *output [[buffer(3)]],                          \
                     constant conv3d_args &args [[buffer(4)]],                     \
                     uint2 tg [[threadgroup_position_in_grid]],                    \
                     uint sg [[simdgroup_index_in_threadgroup]],                   \
                     uint lane [[thread_index_in_simdgroup]]) {                    \
        h3_conv3d_tile_thin_bf16<tile_m, tile_n>(input, weight, bias,              \
                                            output, args, tg, sg, lane);           \
    }

// conv_in's c_out=128 fills the n128 tile exactly.
H3_CONV3D_THIN_KERNEL_BF16(h3_conv3d_thin_m64n128_bf16, 64, 128)
#endif /* H3_GPU_FAMILY >= 9 (native bf16 thin tiles) */

// =====================================================================
// K7 inc 18: the LUP dense-conv3d sandwich. The validated NDHWC MMA
// kernel stays untouched; these three kernels wrap it for the LUP's
// NCDHW bf16 surface (measured 2026-12-15: the NCDHW direct route loses
// 1.7-6x to this sandwich because the strided ci reduction decays with
// plane size — see conv3d-results.txt).
//
//   h3_sandwich_in_bf16_to_f32   NCDHW bf16 -> padded NDHWC f32
//                                (transpose + widen + zero pad ring)
//   h3_sandwich_out_f32_to_bf16  NDHWC f32 -> NCDHW bf16 (+ bias in f32
//                                before the narrow, matching the graph's
//                                add-then-cast order)
//   h3_sandwich_wperm_bf16_to_f32
//                                OIDHW bf16 -> [c_out][tap][ci] f32
//
// All element access is scalar (alignment-safe for any dims); the
// threadgroup tiles are mapped so both the global and threadgroup sides
// are bank/line friendly. First-cut simplicity: the transposes are ~1-5%
// of the conv they wrap; vectorize only if the probe shows overhead.
// =====================================================================

struct sandwich_in_args {
    uint batch, c;
    uint depth_in, height_in, width_in;   // unpadded input dims
    uint pt, ph, pw;
    uint depth_out, height_out, width_out;  // padded output dims
    uint cp;   // padded input channels (multiple of 32, >= c); the
               // output NDHWC rows stride by cp and channels >= c
               // read as zero (the ci-pad-to-32 route for mma's gate)
};

// NCDHW bf16 [b][c][D][H][W] -> NDHWC f32 [b][D+2pt][H+2ph][W+2pw][c].
// One threadgroup per (b, d', h', w-tile, c-tile) of the PADDED output;
// ring tiles (d' or h' on the pad ring) zero-fill and skip the reads.
// Read side: thread (c, w-run of 4) — NCDHW w-contiguous. Write side:
// thread (w', c-run of 4) — NDHWC c-contiguous; the c4-fastest warp
// mapping keeps each store instruction inside 4 full lines.
kernel void h3_sandwich_in_bf16_to_f32(
    device const ushort *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant sandwich_in_args &args [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tile[32][33];
    const uint D = args.depth_in, H = args.height_in, W = args.width_in;
    const uint Do = args.depth_out, Ho = args.height_out, Wo = args.width_out;
    const uint b = tg.z / (Do * Ho);
    const uint rem = tg.z % (Do * Ho);
    const uint d = rem / Ho;
    const uint h = rem % Ho;
    const uint c0 = tg.y * 32;
    const uint w0 = tg.x * 32;
    const uint c = c0 + (tid >> 3);       // read side: c = tid/8
    const uint tw8 = tid & 7;             //        w-run = tid%8
    // Ring rows: zero-fill the tile's output region and skip the reads.
    // One 16B float4 store per thread — args.cp is a multiple of 32 by
    // the entry construction, so the dst offset is always 16B-aligned.
    if (d < args.pt || d >= D + args.pt || h < args.ph || h >= H + args.ph) {
        const uint wv = tid >> 3;         // write side mapping: w' = tid/8
        const uint c4 = tid & 7;          //          c-run = tid%8
        const uint gw = w0 + wv;
        if (gw < Wo) {
            device float *dst =
                output + (((size_t)b * Do + d) * Ho + h) * Wo * args.cp +
                (size_t)gw * args.cp + c0 + 4 * c4;
            float4 z = 0.0f;
            *(device float4 *)dst = z;
        }
        return;
    }
    const uint di = d - args.pt, hi = h - args.ph;
    // Read side: fill the tile. Element (k, tw8) maps to padded column
    // 8k+tw8 (strided assignment): each load instruction then touches 8
    // CONSECUTIVE ushorts per c-plane — full sector use via L1 — where
    // the contiguous-run mapping (4*tw8+k) made every instruction touch
    // 8 scattered 2B loads (4x read amplification; the scalar transposes
    // measured ~40 GB/s effective, 10x off peak). Scalar loads stay
    // alignment-safe for any W and the per-element ring check is
    // unchanged; the 3-way threadgroup bank conflict the mapping
    // introduces is negligible in absolute terms.
    {
        const size_t plane = (size_t)D * H * W;
        device const ushort *src =
            input + ((size_t)b * args.c + c) * plane +
            ((size_t)di * H + hi) * W;
#pragma unroll
        for (uint k = 0; k < 4; k++) {
            const uint wv = w0 + 8 * k + tw8;     // padded w'
            float v = 0.0f;
            // c tail (ci-pad route): channels >= args.c read as zero —
            // the pointer arithmetic above stays in-range-of-nothing but
            // is never dereferenced for those lanes.
            if (c < args.c && wv >= args.pw && wv < W + args.pw)
                v = h3_bf16_to_f32(src[wv - args.pw]);
            tile[c - c0][8 * k + tw8] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Write side: thread (w', c-run of 4); one 16B float4 store per
    // thread (16B-aligned by the cp construction) — the scalar 4B-at-
    // 16B-stride stores ran at 12.5% sector efficiency (~8x write
    // amplification, the dominant transpose cost).
    const uint wv = tid >> 3;             // w' = tid/8 (0..31)
    const uint c4 = tid & 7;              // c-run = tid%8
    const uint gw = w0 + wv;
    if (gw < Wo) {
        device float *dst =
            output + (((size_t)b * Do + d) * Ho + h) * Wo * args.cp +
            (size_t)gw * args.cp + c0 + 4 * c4;
        float4 v;
        v.x = tile[4 * c4 + 0][wv];
        v.y = tile[4 * c4 + 1][wv];
        v.z = tile[4 * c4 + 2][wv];
        v.w = tile[4 * c4 + 3][wv];
        *(device float4 *)dst = v;
    }
}

struct sandwich_out_args {
    uint batch, c;
    uint depth, height, width;            // conv output dims (both layouts)
};

// NDHWC f32 [b][D][H][W][c] + bf16 bias -> NCDHW bf16 [b][c][D][H][W].
// Read side: thread (w', c-run of 4) — NDHWC c-contiguous. Write side:
// thread (c, w-run of 4) — NCDHW w-contiguous; bias widens to f32 and
// adds before the narrow.
kernel void h3_sandwich_out_f32_to_bf16(
    device const float *input [[buffer(0)]],
    device const ushort *bias [[buffer(1)]],
    device ushort *output [[buffer(2)]],
    constant sandwich_out_args &args [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tile[32][33];
    const uint D = args.depth, H = args.height, W = args.width;
    const uint b = tg.z / (D * H);
    const uint rem = tg.z % (D * H);
    const uint d = rem / H;
    const uint h = rem % H;
    const uint c0 = tg.y * 32;
    const uint w0 = tg.x * 32;
    // Read side: thread (w' = tid/8, c-run of 4 = tid%8). One 16B
    // float4 load when the whole run is in range and args.c % 4 == 0
    // (row stride a multiple of 4 floats -> 16B-aligned); scalar
    // guarded fallback for c tails (conv_out c_out=24) — the 4B-at-
    // 16B-stride scalar loads ran at 25% sector efficiency.
    {
        const uint wv = tid >> 3;
        const uint c4 = tid & 7;
        const uint gw = w0 + wv;
        const size_t row =
            (((size_t)b * D + d) * H + h) * W + gw;
        device const float *src = input + row * args.c + c0 + 4 * c4;
        if (gw < W && (args.c % 4) == 0 && c0 + 4 * c4 + 3 < args.c) {
            const float4 v = *(device const float4 *)src;
            tile[wv][4 * c4 + 0] = v.x;
            tile[wv][4 * c4 + 1] = v.y;
            tile[wv][4 * c4 + 2] = v.z;
            tile[wv][4 * c4 + 3] = v.w;
        } else {
#pragma unroll
            for (uint e = 0; e < 4; e++) {
                const uint cw = c0 + 4 * c4 + e;
                float v = 0.0f;
                if (gw < W && cw < args.c) v = src[e];
                tile[wv][4 * c4 + e] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Write side: thread (c = tid/8, w-run of 4 = tid%8). One 8B
    // ushort4 store when W and H*W are multiples of 4 (dst offset then
    // 8B-aligned; true for every LUP shape) — the scalar 2B stores ran
    // at 25% sector efficiency. Bias widens to f32 and adds before the
    // narrow, matching the graph's add-then-cast order.
    {
        const uint c = c0 + (tid >> 3);
        const uint tw8 = tid & 7;
        const uint gw = w0 + 4 * tw8;
        if (c < args.c) {
            const float bv = h3_bf16_to_f32(bias[c]);
            device ushort *dst =
                output + (((size_t)b * args.c + c) * D + d) * (size_t)H * W +
                (size_t)h * W + gw;
            if ((W % 4 == 0) && ((H * W) % 4 == 0) && gw < W) {
                ushort4 v;
                v.x = h3_f32_to_bf16(tile[4 * tw8 + 0][c - c0] + bv);
                v.y = h3_f32_to_bf16(tile[4 * tw8 + 1][c - c0] + bv);
                v.z = h3_f32_to_bf16(tile[4 * tw8 + 2][c - c0] + bv);
                v.w = h3_f32_to_bf16(tile[4 * tw8 + 3][c - c0] + bv);
                *(device ushort4 *)dst = v;
            } else {
#pragma unroll
                for (uint k = 0; k < 4; k++) {
                    if (gw + k < W)
                        dst[k] = h3_f32_to_bf16(
                            tile[4 * tw8 + k][c - c0] + bv);
                }
            }
        }
    }
}

struct sandwich_wperm_args { uint c_out, c_in, kvol; uint cp; };

// OIDHW bf16 [co][ci][kt][kh][kw] -> f32 [co][tap][ci] (tap = kt*kh*kw
// flattened, ci fastest — the MMA kernel's B-operand order). Tile
// transpose over (ci, tap) per output channel: the source is
// tap-contiguous, the destination ci-contiguous, so a 32x32
// threadgroup tile with the strided-read / float4-write mappings (the
// same recipe as h3_sandwich_in) keeps both sides coalesced. The old
// one-thread-per-element version ran at ~14 GB/s on k3^3 weights —
// 6% sector efficiency on the kvol-strided reads, ~16x amplification
// (~3 ms at 512x27x512: the dominant res_emb sandwich overhead).
// Grid: x = tap tile, y = ci tile (cp multiple of 32 by construction),
// z = co. Destination rows stride by cp (ci-pad route): channels
// >= c_in write zero (read guard below), matching the padded input.
// Production should permute once at LUP weight load; per-call is the
// conservative probe measurement.
kernel void h3_sandwich_wperm_bf16_to_f32(
    device const ushort *weight [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant sandwich_wperm_args &args [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tile[32][33];
    const uint co = tg.z;
    const uint ci0 = tg.y * 32;
    const uint tap0 = tg.x * 32;
    // Read side: source [co][ci][tap], tap contiguous. Thread (ci,
    // strided tap-run): element (k, run) -> tap tap0+8k+run, so each
    // load instruction touches 8 consecutive ushorts per ci plane.
    {
        const uint ci = ci0 + (tid >> 3);
        const uint run = tid & 7;
#pragma unroll
        for (uint k = 0; k < 4; k++) {
            const uint tap = tap0 + 8 * k + run;
            float v = 0.0f;
            if (ci < args.c_in && tap < args.kvol)
                v = h3_bf16_to_f32(
                    weight[((size_t)co * args.c_in + ci) * args.kvol + tap]);
            tile[ci - ci0][8 * k + run] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Write side: destination [co][tap][ci], ci contiguous. Thread
    // (tap, ci-run of 4): one 16B float4 store (cp multiple of 32
    // -> aligned); threads 0-7 cover 128B contiguous per tap.
    {
        const uint tap = tap0 + (tid >> 3);
        const uint c4 = tid & 7;
        if (tap < args.kvol) {
            device float *dst =
                output + ((size_t)co * args.kvol + tap) * args.cp +
                ci0 + 4 * c4;
            float4 v;
            v.x = tile[4 * c4 + 0][tap - tap0];
            v.y = tile[4 * c4 + 1][tap - tap0];
            v.z = tile[4 * c4 + 2][tap - tap0];
            v.w = tile[4 * c4 + 3][tap - tap0];
            *(device float4 *)dst = v;
        }
    }
}

// =====================================================================
// K7 inc 18: LUP depthwise temporal conv3d (dwconv) — groups == c,
// kernel (kt,1,1), pad (pt,0,0), stride 1, NCDHW bf16, bias mandatory.
// The graph runs this at 0.01 TF (10.8 ms hi-res): group-handling
// overhead, not math — the op moves ~28 MB and is bandwidth-bound, so a
// direct per-output-thread kernel with the kt-tap reduction unrolled
// should land near bandwidth. Scalar access (alignment-safe for any W);
// consecutive gids map along w so every tap read coalesces; the weight
// row and bias broadcast within the warp. f32 accumulation, bias in f32,
// one narrow at the end (better than the graph's bf16 bias-add path).
// =====================================================================
struct dwconv_args {
    uint batch, c, t, h, w;
    uint kt, pt;
};

/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 5):
 * bfloat I/O with hardware conversions; the accumulator stays f32
 * with the same add order, single rounding at the store. */
kernel void h3_conv3d_depthwise_bf16(
    device const bfloat *input [[buffer(0)]],
    device const bfloat *weight [[buffer(1)]],
    device const bfloat *bias [[buffer(2)]],
    device bfloat *output [[buffer(3)]],
    constant dwconv_args &args [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const uint W = args.w, H = args.h, T = args.t, C = args.c;
    const uint total = args.batch * C * T * H * W;
    if (gid >= total) return;
    uint r = gid;
    const uint w = r % W; r /= W;
    const uint h = r % H; r /= H;
    const uint t = r % T; r /= T;
    const uint g = r % C;
    const uint b = r / C;
    const uint HW = H * W;
    const size_t plane_base = ((size_t)b * C + g) * T * HW;
    const size_t row = h * W + w;
    // Weight OIDHW [C][1][kt][1][1] -> weight[g*kt + k].
    device const bfloat *wt = weight + (size_t)g * args.kt;
    float acc = float(bias[g]);
    for (uint k = 0; k < args.kt; k++) {
        const int ti = (int)t + (int)k - (int)args.pt;
        if (ti < 0 || ti >= (int)T) continue;  // temporal pad ring
        acc += float(input[plane_base + (size_t)ti * HW + row]) *
               float(wt[k]);
    }
    output[plane_base + (size_t)t * HW + row] = bfloat(acc);
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_conv3d_depthwise_bf16_emu(
    device const ushort *input [[buffer(0)]],
    device const ushort *weight [[buffer(1)]],
    device const ushort *bias [[buffer(2)]],
    device ushort *output [[buffer(3)]],
    constant dwconv_args &args [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const uint W = args.w, H = args.h, T = args.t, C = args.c;
    const uint total = args.batch * C * T * H * W;
    if (gid >= total) return;
    uint r = gid;
    const uint w = r % W; r /= W;
    const uint h = r % H; r /= H;
    const uint t = r % T; r /= T;
    const uint g = r % C;
    const uint b = r / C;
    const uint HW = H * W;
    const size_t plane_base = ((size_t)b * C + g) * T * HW;
    const size_t row = h * W + w;
    // Weight OIDHW [C][1][kt][1][1] -> weight[g*kt + k].
    device const ushort *wt = weight + (size_t)g * args.kt;
    float acc = h3_bf16_to_f32(bias[g]);
    for (uint k = 0; k < args.kt; k++) {
        const int ti = (int)t + (int)k - (int)args.pt;
        if (ti < 0 || ti >= (int)T) continue;  // temporal pad ring
        acc += h3_bf16_to_f32(
                   input[plane_base + (size_t)ti * HW + row]) *
               h3_bf16_to_f32(wt[k]);
    }
    output[plane_base + (size_t)t * HW + row] = h3_f32_to_bf16(acc);
}

#endif /* H3_GPU_FAMILY >= 7 (f32 tiles; K7 increment 9 measurement) */

