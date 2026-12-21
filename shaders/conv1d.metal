struct conv_transpose1d_args {
    uint batch;
    uint length;
    uint out_length;
    uint c_in;
    uint c_out;
    uint ksize;
    uint stride;
    uint padding;
    uint has_bias;
    uint total;
    uint m_chunks;
    uint n_strips;
};

/* K7 inc 19: native f32 conv_transpose1d (the audio VAE decoder's
 * upsamples). Gather form: output l receives tap t when
 * (l + P - t) % S == 0 and l_in = (l + P - t) / S is in range, so each
 * output reads at most ceil(K/S) taps — no scatter, no intermediate.
 * Outputs decompose into S residue classes mod S: class r owns
 * l = r + m*S, its taps are t0 + j*S with t0 = (r + P) % S, and they
 * map to consecutive input positions l_in = m + q_r - j
 * (q_r = (r + P - t0) / S). One thread owns NC consecutive m values of
 * one class x a TN-wide strip of output channels: every packed weight
 * row [t][i][o] loads contiguously (coalesced across the warp) and is
 * reused NC times, and each input row loads as float4 along i. The
 * weight must be packed [kernel][c_in][c_out] — the caller permutes
 * the PyTorch IOK weight once at load. Gates: c_in % 4 == 0 and
 * c_out % 8 == 0 (every production shape passes; the entry declines
 * otherwise). Classes whose first tap is past the kernel end have no
 * taps and emit bias only. */
kernel void h3_conv_transpose1d_gather_f32(
    device const float *input [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant conv_transpose1d_args &args [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const uint NC = 4;
    const uint TN = 8;
    if (gid >= args.total) return;
    const uint strip = gid % args.n_strips;
    uint rest = gid / args.n_strips;
    const uint chunk = rest % args.m_chunks;
    rest /= args.m_chunks;
    const uint cls = rest % args.stride;
    const uint b = rest / args.stride;
    const uint o0 = strip * TN;
    const uint m0 = chunk * NC;
    const uint t0 = (cls + args.padding) % args.stride;
    const uint q = (cls + args.padding - t0) / args.stride;
    const uint taps = t0 < args.ksize
        ? (args.ksize - 1 - t0) / args.stride + 1 : 0;
    const uint i4n = args.c_in / 4;

    float acc[NC][TN];
    #pragma unroll
    for (uint c = 0; c < NC; c++)
        #pragma unroll
        for (uint n = 0; n < TN; n++)
            acc[c][n] = args.has_bias ? bias[o0 + n] : 0.0f;

    device const float4 *in4 =
        reinterpret_cast<device const float4 *>(input) +
        (size_t)b * args.length * args.c_in / 4;
    const uint w_tstride = args.c_in * args.c_out;
    for (uint j = 0; j < taps; j++) {
        device const float4 *wj =
            reinterpret_cast<device const float4 *>(
                weight + (size_t)(t0 + j * args.stride) * w_tstride);
        for (uint i4 = 0; i4 < i4n; i4++) {
            float4 xv[NC];
            #pragma unroll
            for (uint c = 0; c < NC; c++) {
                const int li = (int)m0 + (int)c + (int)q - (int)j;
                if (li >= 0 && li < (int)args.length)
                    xv[c] = in4[(size_t)li * (args.c_in / 4) + i4];
                else
                    xv[c] = float4(0.0f);
            }
            #pragma unroll
            for (uint d = 0; d < 4; d++) {
                const uint wv = ((size_t)(i4 * 4 + d) * args.c_out +
                                 o0) / 4;
                float4 w0 = wj[wv];
                float4 w1 = wj[wv + 1];
                #pragma unroll
                for (uint c = 0; c < NC; c++) {
                    float x;
                    if (d == 0) x = xv[c].x;
                    else if (d == 1) x = xv[c].y;
                    else if (d == 2) x = xv[c].z;
                    else x = xv[c].w;
                    acc[c][0] = fma(x, w0.x, acc[c][0]);
                    acc[c][1] = fma(x, w0.y, acc[c][1]);
                    acc[c][2] = fma(x, w0.z, acc[c][2]);
                    acc[c][3] = fma(x, w0.w, acc[c][3]);
                    acc[c][4] = fma(x, w1.x, acc[c][4]);
                    acc[c][5] = fma(x, w1.y, acc[c][5]);
                    acc[c][6] = fma(x, w1.z, acc[c][6]);
                    acc[c][7] = fma(x, w1.w, acc[c][7]);
                }
            }
        }
    }

    device float4 *out4 =
        reinterpret_cast<device float4 *>(output) +
        (size_t)b * args.out_length * args.c_out / 4;
    const uint row4 = args.c_out / 4;
    #pragma unroll
    for (uint c = 0; c < NC; c++) {
        const uint l = cls + (m0 + c) * args.stride;
        if (l >= args.out_length) continue;
        device float4 *dst = out4 + (size_t)l * row4 + o0 / 4;
        dst[0] = float4(acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
        dst[1] = float4(acc[c][4], acc[c][5], acc[c][6], acc[c][7]);
    }
}

struct conv_transpose1d_pack_args {
    uint c_in;
    uint c_out;
    uint ksize;
    uint total;
};

/* K7 inc 19: load-time permute of a ConvTranspose1d weight from the
 * PyTorch IOK layout [c_in][c_out][k] into the packed
 * [k][c_in][c_out] layout the gather kernel reads. Scalar, one thread
 * per output element — this runs once per weight at load. */
kernel void h3_conv_transpose1d_pack_f32(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant conv_transpose1d_pack_args &args [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= args.total) return;
    const uint o = gid % args.c_out;
    uint rest = gid / args.c_out;
    const uint i = rest % args.c_in;
    const uint t = rest / args.c_in;
    output[gid] = input[((size_t)i * args.c_out + o) * args.ksize + t];
}

struct conv1d_direct_args {
    uint batch;
    uint length;
    uint out_length;
    uint c_in;
    uint c_out;
    uint ksize;
    uint padding;
    uint dilation;
    uint has_bias;
    uint total;
};

/* K7 inc 23: native f32 conv1d specializations for the audio VAE's
 * extreme-geometry tails — the shapes the dense/direct kernels decline
 * and where MPSGraph's implicit GEMM leaves most of its 32x32 tile
 * empty (measured 135.9 GB/s on ENC-in and 40.3 GB/s on DEC-post vs a
 * ~400 GB/s ceiling). Both read the PyTorch OIK weight
 * [c_out][c_in][k] directly — the weights are tiny, no repack — and run
 * stride 1 on families 7+.
 *
 * h3_conv1d_cin1_f32 — c_in == 1 (encoder initial conv 1->64 k7).
 * Output-write bound: every output reads one tap window of the single
 * input channel. One thread owns NC=4 consecutive positions x V=4
 * output channels (a float4 store); the tap gather is branchless
 * (clamped index x 0/1 mask, the inc-20 lesson) and the weight scalars
 * are L2-resident and reused across the NC positions.
 * Gates: c_in == 1, dilation == 1, c_out % 4 == 0.
 *
 * h3_conv1d_cout1_f32 — c_out == 1 (decoder output conv 8->1 k7).
 * Input-read bound reduction: each output sums k*c_in inputs over a
 * sliding window. A threadgroup stages a TILE=256-position input tile
 * (halo included) in threadgroup memory with a +1 column stride (bank
 * conflict free) and a branchless clamped load, then one thread per
 * position reduces the window; the weights broadcast from L2 and the
 * writes are contiguous (c_out=1). A no-threadgroup direct-read variant
 * was measured and lost badly (20.3 GB/s vs 53.7 — the stride-8 gathers
 * do not coalesce and L2 does not absorb them), so the tile stays.
 * Gates: c_out == 1, c_in <= 8, k <= 16, dilation == 1. */
kernel void h3_conv1d_cin1_f32(
    device const float *input [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant conv1d_direct_args &args [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const uint NC = 4;
    const uint V = 4;
    const uint o_blocks = args.c_out / V;
    const uint l_chunks = (args.out_length + NC - 1) / NC;
    if (gid >= args.total) return;
    const uint oblk = gid % o_blocks;
    const uint rest = gid / o_blocks;
    const uint l0 = (rest % l_chunks) * NC;
    const uint b = rest / l_chunks;
    const uint o0 = oblk * V;
    const int len = (int)args.length;

    float acc[NC][V];
    #pragma unroll
    for (uint n = 0; n < NC; n++)
        #pragma unroll
        for (uint j = 0; j < V; j++)
            acc[n][j] = args.has_bias ? bias[o0 + j] : 0.0f;

    device const float *in_b = input + (size_t)b * args.length;
    for (uint t = 0; t < args.ksize; t++) {
        float wv[V];
        #pragma unroll
        for (uint j = 0; j < V; j++)
            wv[j] = weight[(size_t)(o0 + j) * args.ksize + t];
        #pragma unroll
        for (uint n = 0; n < NC; n++) {
            const int li = (int)l0 + (int)n - (int)args.padding +
                           (int)t * (int)args.dilation;
            const int safe = min(max(li, 0), len - 1);
            const float x =
                in_b[safe] * (float)((li >= 0) & (li < len));
            #pragma unroll
            for (uint j = 0; j < V; j++)
                acc[n][j] = fma(x, wv[j], acc[n][j]);
        }
    }

    device float4 *out4 = reinterpret_cast<device float4 *>(output);
    const uint row4 = args.c_out / 4;
    #pragma unroll
    for (uint n = 0; n < NC; n++) {
        const uint l = l0 + n;
        if (l >= args.out_length) break;
        out4[((size_t)b * args.out_length + l) * row4 + oblk] =
            float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
    }
}

kernel void h3_conv1d_cout1_f32(
    device const float *input [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant conv1d_direct_args &args [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    const uint TILE = 256;
    const uint STRIDE = 9;  // c_in <= 8 gated; +1 pad column
    const uint TP = TILE + args.ksize - 1;  // tile positions, dilation 1
    threadgroup float tile[272 * 9];
    const uint b = tgid.y;
    const uint l0 = tgid.x * TILE;

    // Cooperative coalesced tile load: tile[m][i] = input[b][l0-padding+m][i].
    // Branchless (clamped index x 0/1 mask): the ternary-around-load form
    // compiles to a branch per element (the inc-20 lesson).
    for (uint idx = tid; idx < TP * args.c_in; idx += 256) {
        const uint m = idx / args.c_in;
        const uint i = idx % args.c_in;
        const int li = (int)l0 - (int)args.padding + (int)m;
        const int safe = min(max(li, 0), (int)args.length - 1);
        tile[m * STRIDE + i] =
            input[(size_t)b * args.length * args.c_in +
                  (size_t)safe * args.c_in + i] *
            (float)((li >= 0) & (li < (int)args.length));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint l = l0 + tid;
    if (l < args.out_length) {
        float acc = args.has_bias ? bias[0] : 0.0f;
        for (uint t = 0; t < args.ksize; t++) {
            const uint m = tid + t;
            for (uint i = 0; i < args.c_in; i++)
                acc = fma(tile[m * STRIDE + i],
                          weight[(size_t)i * args.ksize + t], acc);
        }
        output[(size_t)b * args.out_length + l] = acc;
    }
}

/* K7 inc 31: the encoder_in specialization — c_in = 1, k = 7,
 * dilation 1, stride 1 (the audio VAE encoder's initial 1->64 conv,
 * the last pinned conv1d surface). The inc-23 cin1 tile above reads
 * 28 OIK weight scalars (stride 7 within each 4-channel row) + 28
 * clamped scalar input loads per 16 outputs and decomposes its 1D gid
 * with two divisions — issue-bound at ~12.5 instructions/output
 * (measured 0.78-0.82x vs the graph's warm JIT in the interleaved A/B,
 * tests/conv1d_encin_il.c; the graph rides 232 GB/s against a ~400
 * GB/s store floor, ~166 MB/render). This tile attacks the instruction
 * count on three fronts:
 *
 * 1. The weight is packed tap-major [k][c_out] at load (448 floats at
 *    production): the 7 taps become 7 aligned float4 loads instead of
 *    28 stride-7 scalars, amortized over NC positions.
 * 2. NC = 8 consecutive positions x V = 4 channels per thread: the
 *    14-value window in[l0-3 .. l0+10] loads as 4 aligned float4s on
 *    the interior fast path (no clamp/mask at all); the tap gather
 *    becomes constant-indexed register reads ww[(n+t+1)/4][(n+t+1)%4]
 *    under the full unroll. The first/last position tile per batch
 *    takes the scalar clamped+masked path (2 of ~40000 tiles).
 * 3. A 3D grid (threadgroups over 16-position tiles x batch, threads
 *    (c_out/4, 16, 1)): no div/mod prologue, and consecutive lanes
 *    walk o-blocks so the float4 stores stay 256 B coalesced.
 *
 * ~224 FMAs + 12 vector loads + 8 stores per 32 outputs (~7.9
 * instructions/output vs ~12.5). Gates (entry): c_in == 1, k = 7,
 * dilation 1, stride 1, padding == 3 (the kernel bakes the pad-3
 * window offset — m = n+t+1 over the l0-4-aligned base; args.padding
 * is not read), c_out % 4 == 0, length % 4 == 0 (16 B batch row-base
 * alignment; production pads to HOP_LENGTH = 800). The OIK cin1 tile
 * above keeps the other c_in = 1 shapes. Family-agnostic like the
 * rest of the thin family; dispatched on families 7+. */
kernel void h3_conv1d_cin1k7_f32(
    device const float *input [[buffer(0)]],
    device const float *weight [[buffer(1)]],  // tap-major [7][c_out]
    device const float *bias [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant conv1d_direct_args &args [[buffer(4)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint NC = 8;
    const uint o0 = tid.x * 4;
    const uint l0 = (tgid.x * 16 + tid.y) * NC;
    const int len = (int)args.length;

    // The 7 tap weights + bias as float4 (tap-major rows are
    // c_out-strided; o0 is 4-aligned so the loads are aligned).
    float4 wv[7];
    #pragma unroll
    for (uint t = 0; t < 7; t++)
        wv[t] = *reinterpret_cast<device const float4 *>(
            weight + (size_t)t * args.c_out + o0);
    float4 bf = float4(0.0f);
    if (args.has_bias)
        bf = *reinterpret_cast<device const float4 *>(bias + o0);

    // Input window: ww[m/4][m%4] = in[l0-4+m], m in [0,16); the conv
    // needs m = n+t+1 in [1,14] (n in [0,8), t in [0,7)). Interior
    // fast path: 4 aligned float4 loads, nothing masked. Otherwise
    // (first/last tile, or a tile past the output end) the scalar
    // clamped+masked load — branchless, the inc-20 lesson.
    float4 ww[4];
    device const float *in_b = input + (size_t)tgid.z * args.length;
    if (l0 >= 4 && (int)l0 + 12 <= len) {
        ww[0] = *reinterpret_cast<device const float4 *>(in_b + l0 - 4);
        ww[1] = *reinterpret_cast<device const float4 *>(in_b + l0);
        ww[2] = *reinterpret_cast<device const float4 *>(in_b + l0 + 4);
        ww[3] = *reinterpret_cast<device const float4 *>(in_b + l0 + 8);
    } else {
        #pragma unroll
        for (uint m = 0; m < 16; m++) {
            const int li = (int)l0 - 4 + (int)m;
            const int safe = min(max(li, 0), len - 1);
            const float x = in_b[safe] * (float)((li >= 0) & (li < len));
            ww[m / 4][m % 4] = x;
        }
    }

    // Position-pair interleave (the inc-31 schedule experiment, v2):
    // the tap-major form ends every warp with a synchronized 8-store
    // burst (230 GB/s pipelined with the FMAs present; 401 ablated;
    // the graph's kernel overlaps at 373); the position-major form
    // smooths the stores but leaves only 4 FMA dependency chains per
    // position (7 sequential FMAs each) — issue stalls. Pairs give 8
    // chains and spread the stores as 2-element bursts across the
    // FMA stream. Same math, same instruction count.
    device float4 *out4 = reinterpret_cast<device float4 *>(output);
    const uint row4 = args.c_out / 4;
    device float4 *ob = out4 + (size_t)tgid.z * args.out_length * row4;
    #pragma unroll
    for (uint np = 0; np < NC; np += 2) {
        float4 a0 = bf, a1 = bf;
        #pragma unroll
        for (uint t = 0; t < 7; t++)
            #pragma unroll
            for (uint j = 0; j < 4; j++) {
                a0[j] = fma(ww[(np + t + 1) / 4][(np + t + 1) % 4],
                            wv[t][j], a0[j]);
                a1[j] = fma(ww[(np + t + 2) / 4][(np + t + 2) % 4],
                            wv[t][j], a1[j]);
            }
        const uint li = l0 + np;
        if (li < args.out_length)  // M tail (past the output end)
            ob[(size_t)li * row4 + tid.x] = a0;
        if (li + 1 < args.out_length)
            ob[(size_t)(li + 1) * row4 + tid.x] = a1;
    }
}

/* K7 inc 31: load-time permute of the encoder_in weight (c_in = 1)
 * from the normalized OIK layout [c_out][1][k] into the tap-major
 * [k][c_out] layout h3_conv1d_cin1k7_f32 reads (the float4 weight
 * loads run along c_out). Scalar, one thread per output element —
 * this runs once per weight at load (448 floats at production). */
kernel void h3_conv1d_pack_cin1_f32(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant conv_transpose1d_pack_args &args [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= args.total) return;
    const uint n = gid % args.c_out;
    const uint t = gid / args.c_out;
    output[gid] = input[(size_t)n * args.ksize + t];
}

/* K7 inc 29: native f32 conv1d for the audio VAE decoder's high-stage
 * residual convs — stage 5/6 (square c_in = c_out in {8, 16}, kernels
 * {3,7,11}, dilations {1,3,5}, stride 1). These were the last MPSGraph
 * conv1d surface with real headroom: the graph's 32x32 implicit-GEMM
 * tile leaves >= 50% of itself empty at c_out 16/8 and ran 0.31-1.76 TF
 * / 35-54 GB/s across the six production shapes (tests/conv1d_pins_ab.c)
 * vs a ~400 GB/s ceiling. The dense tap-outer MMA tile cannot take
 * them: its ci loop steps in 32-channel blocks with per-lane float4
 * gathers that read across row boundaries at c_in 16/8, and a masked
 * 32-block would waste half the MMA work on top of the N-tile waste.
 *
 * Structure: the cout1 threadgroup tile above generalized to the square
 * small-c shapes — a threadgroup stages a TILE-position input window
 * (dilated halo included) with a +1 column stride (even c_in -> odd
 * stride, bank-conflict free). Each thread owns TM=2 output positions x
 * all c_out channels (TM*Cout accumulators, template-unrolled into
 * registers): the weight scalars are the instruction bottleneck at
 * c_in=16 (k*c_in*c_out broadcast loads per position), so TM blocks
 * amortize every weight load across TM positions. The tap loop walks
 * the window from threadgroup memory and the OIK weight scalars
 * broadcast from L2 (<= 11 KB, no repack). The cooperative tile load
 * stays branchless (clamped index x 0/1 mask, the inc-20 lesson); the
 * static tile is sized for the entry's (k-1)*dilation <= 64 halo bound.
 * Gates (entry): stride 1, c_in == c_out == 8 (routed at inc 29),
 * (k-1)*dilation <= 64; the 16-channel instantiation stays in the
 * library unrouted — stage 5 left the graph at inc 30: the scalar
 * tiles measured 0.37-0.84x there and plateaued at graph parity (the
 * graph's MMA executes 512 FMAs per instruction); the tap-pair
 * MMA tile below took stage 5 over at inc 30. The kernel
 * itself is family-agnostic like the rest of the thin family. */
template <ushort Cin, ushort Cout>
inline void h3_conv1d_c_tile_f32(device const float *input,
                                      device const float *weight,
                                      device const float *bias,
                                      device float *output,
                                      constant conv1d_direct_args &args,
                                      threadgroup float *tile,
                                      uint tid, uint2 tgid) {
    const uint TM = 2;
    const uint T = 128;             // threads per threadgroup
    const uint TILE = T * TM;       // positions per threadgroup (256)
    const uint STRIDE = Cin + 1;    // even c_in -> odd stride: conflict free
    const uint TP = TILE + args.dilation * (args.ksize - 1);
    const uint b = tgid.y;
    const uint l0 = tgid.x * TILE;
    const int len = (int)args.length;

    // Cooperative coalesced tile load: tile[m][i] = input[b][l0-padding+m][i].
    // Branchless (clamped index x 0/1 mask): the ternary-around-load form
    // compiles to a branch per element (the inc-20 lesson).
    for (uint idx = tid; idx < TP * Cin; idx += T) {
        const uint m = idx / Cin;
        const uint i = idx % Cin;
        const int li = (int)l0 - (int)args.padding + (int)m;
        const int safe = min(max(li, 0), len - 1);
        tile[m * STRIDE + i] =
            input[(size_t)b * args.length * Cin +
                  (size_t)safe * Cin + i] *
            (float)((li >= 0) & (li < len));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Strided position assignment (l = l0 + tid + j*T) keeps the warp's
    // tile reads lane-consecutive (bank-conflict free at any STRIDE).
    float acc[TM][Cout];
#pragma unroll
    for (uint j = 0; j < TM; j++)
#pragma unroll
        for (uint n = 0; n < Cout; n++)
            acc[j][n] = args.has_bias ? bias[n] : 0.0f;

    // Tap-outer / ci-inner / position-inner / n-innermost: one shared
    // memory x load per (tap, ci, position) feeds Cout FMAs against the
    // broadcast OIK weight scalars (weight[n][ci][t] =
    // weight[(n*c_in + ci)*k + t]; the n-step is a compile-time
    // immediate offset). Each weight load feeds TM positions.
    const uint k = args.ksize;
    const uint wrow = Cin * k;
    for (uint t = 0; t < k; t++) {
        const uint td = t * args.dilation;
#pragma unroll
        for (uint i = 0; i < Cin; i++) {
            float x[TM];
#pragma unroll
            for (uint j = 0; j < TM; j++)
                x[j] = tile[(tid + j * T + td) * STRIDE + i];
            const device const float *w = weight + i * k + t;
#pragma unroll
            for (uint n = 0; n < Cout; n++) {
                const float wv = w[n * wrow];
#pragma unroll
                for (uint j = 0; j < TM; j++)
                    acc[j][n] = fma(x[j], wv, acc[j][n]);
            }
        }
    }

#pragma unroll
    for (uint j = 0; j < TM; j++) {
        const uint l = l0 + tid + j * T;
        if (l >= args.out_length) continue;  // tail tile: past the end
        device float4 *out4 = reinterpret_cast<device float4 *>(
            output + ((size_t)b * args.out_length + l) * args.c_out);
#pragma unroll
        for (uint n4 = 0; n4 < Cout / 4; n4++)
            out4[n4] = float4(acc[j][4 * n4], acc[j][4 * n4 + 1],
                              acc[j][4 * n4 + 2], acc[j][4 * n4 + 3]);
    }
}

#define H3_CONV1D_C_KERNEL_F32(name, cin, cout)                                     \
    kernel void name(device const float *input [[buffer(0)]],                             \
                     device const float *weight [[buffer(1)]],                            \
                     device const float *bias [[buffer(2)]],                              \
                     device float *output [[buffer(3)]],                                  \
                     constant conv1d_direct_args &args [[buffer(4)]],                     \
                     uint tid [[thread_index_in_threadgroup]],                            \
                     uint2 tgid [[threadgroup_position_in_grid]]) {                       \
        threadgroup float tile[(256 + 64) * ((cin) + 1)];                                 \
        h3_conv1d_c_tile_f32<cin, cout>(input, weight, bias, output, args,          \
                                             tile, tid, tgid);                           \
    }

// Square shapes only (the decoder residual convs are square by
// construction); the entry declines cross shapes to the graph.
H3_CONV1D_C_KERNEL_F32(h3_conv1d_c8_f32, 8, 8)
H3_CONV1D_C_KERNEL_F32(h3_conv1d_c16_f32, 16, 16)

// K7 inc 27: native f32 dense conv1d (the audio VAE's residual /
// encoder-dilated surface; stride 1, kernel > 1, c_in % 32 == 0). The
// input is time-major [batch][length][c_in] with NO caller padding:
// the symmetric zero padding lives in the gather, so each row carries
// a validity flag for the tap and out-of-range rows contribute zeros
// (the base clamps to row 0 so even a mis-predicated load stays in
// bounds). The weight is [c_out][tap][ci] (ci fastest — the GEMM
// B-operand order, h3_conv1d_pack_gemm_f32) so the B operand streams
// like the GEMM.
//
// Structure: tap-outer / ci-inner nest. The tap loop is outermost and
// the ci loop innermost, so the gather base and mask are computed once
// per tap in the outer loop and are loop-invariant inside the inner
// ci loop — which then pipelines across iterations exactly like the
// f32 linear tile. (The earlier flat-K nest carried the gather base
// across the inner loop as a loop-carried dependency that blocked that
// pipelining; making the base cheap to recompute recovered only ~1/6
// of the gap, while a loop-invariant base reached the linear ceiling.
// See docs/kernel-rewrite-plan.md §7 incs 25-26.) Accumulation order
// is tap-major / ci-minor, matching the f32 linear tile's fp32 MMA
// chain. Requires c_in % 32 == 0 (clean 32-ci blocks per tap); c_out
// and M tails clamp (weight row -> N-1, gather row -> M-1) and the
// store guard drops the out-of-range results. Families below 7
// decline at the entry.
#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 7
struct conv1d_dense_args {
    uint batch;
    uint length;
    uint out_length;
    uint c_in;
    uint c_out;
    uint ksize;
    uint stride;
    uint padding;
    uint dilation;
    uint has_bias;
    // K7 n8 research: padded tap count (align4 of ksize) for the
    // quad-tap n8 tile's zero-padded weight pack; every other dense
    // kernel reads ksize only and ignores this field (appended last —
    // no existing field offset moves).
    uint ksize_pad;
};

// Consume one 32-ci fragment block into the accumulator: 4 s steps
// of FN*FM 8x8x8 MMAs (same lane algebra as the linear tiles).
template <uint FNv, uint FMv>
inline void h3_conv1d_mma_block(thread float2 (&acc)[FNv][FMv],
                                thread const float4 (&xv)[FMv][2],
                                thread const float4 (&wv)[FNv][2]) {
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
        vec<float, 2> b[FMv];
#pragma unroll
        for (uint j = 0; j < FMv; ++j)
            b[j] = vec<float, 2>(xv[j][0][s], xv[j][1][s]);
#pragma unroll
        for (uint i = 0; i < FNv; ++i) {
            const vec<float, 2> a(wv[i][0][s], wv[i][1][s]);
#pragma unroll
            for (uint j = 0; j < FMv; ++j)
                h3_mma_acc<float>(acc[i][j], a, b[j]);
        }
    }
}

template <ushort TileM, ushort TileN, bool MaskCi>
inline void h3_conv1d_tile_tapouter_f32(device const float *input,
                                        device const float *weight,
                                        device const float *bias,
                                        device float *output,
                                        constant conv1d_dense_args &args,
                                        uint2 tg, uint sg, uint lane) {
    const uint M = args.batch * args.out_length;
    const uint N = args.c_out;
    const uint c_in = args.c_in;
    const uint kvol = args.ksize;

    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    // FN = 4 for TileN >= 32; the inc-30 masked TileN = 16 tile runs
    // FN = 2 (one simdgroup per 16-column N). Each 8x8 MMA fragment's
    // thread-element mapping is hardware-fixed and independent of FN,
    // so the store's row0(fn)/col0(fm) indexing still tiles
    // TileM x TileN exactly once (the per-lane fn strata cover the
    // rows, the fm strata the columns, for any FN).
    constexpr uint FN = TileN >= 32 ? 4 : 2;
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

    // Tap-invariant per-row decomposition: which output position and
    // batch each of the row's M entries maps to.
    uint pos[FM][2];
    uint row_base[FM][2];
    int pos_pad[FM][2];
#pragma unroll
    for (uint j = 0; j < FM; ++j)
#pragma unroll
        for (uint e = 0; e < 2; ++e) {
            uint m = row0 + 8 * j + e;
            if (m >= M) m = M - 1;
            pos[j][e] = m % args.out_length;
            row_base[j][e] = (m / args.out_length) * args.length * c_in;
            // Input position of this output row at tap 0: stride scales
            // the output position to the input axis (stride 1 is the
            // identity). Tap-invariant — the tap loop below only adds
            // t*dilation, so the hot loop is stride-agnostic.
            pos_pad[j][e] = (int)pos[j][e] * (int)args.stride -
                            (int)args.padding;
        }

    // Tap-invariant weight row bases ([c_out][tap][ci] pack). N tail:
    // weight rows at or past N clamp to the last valid row; what they
    // feed only reaches outputs the store guard drops (n >= N). The
    // per-lane ci offset (4*fn, or the inc-30 clamped ci_w) is added
    // in the ci loop below, not baked in here.
    device const float *wbase[FN];
#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint wrow = col0 + 8 * i;
        wbase[i] = weight + (wrow < N ? wrow : N - 1) * (kvol * c_in);
    }

    for (uint t = 0; t < kvol; ++t) {
        const int tap_dil = (int)t * (int)args.dilation;
        // Per-tap base + mask: loop-invariant for the inner loop.
        uint basel[FM][2];
        float rowok[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const int li = pos_pad[j][e] + tap_dil;
                const bool ok = li >= 0 && li < (int)args.length;
                rowok[j][e] = ok ? 1.0f : 0.0f;
                basel[j][e] =
                    row_base[j][e] + (ok ? (uint)li * c_in : 0u);
            }
        const uint wtap = t * c_in;
        for (uint ci0 = 0; ci0 < c_in; ci0 += 32) {
            /* MaskCi (K7 inc 30): the 32-ci MMA block may straddle
             * c_in (the stage-5 c_in = 16 residual convs ride a
             * masked TileN=16 instantiation). The input lane's ci
             * span is clamped so the float4 load stays in the row
             * and whole spans at or past c_in are zeroed; the
             * weight lane's span is clamped to the last in-row
             * float4 pair. Exactness: the MMA pairs weight ci
             * (4*fn + s) with input ci (4*fm + s) per k slot, so a
             * zeroed input lane kills exactly the k slots at or
             * past c_in — and the clamped weight lanes (whole
             * spans >= c_in, which requires c_in % 8 == 0; the
             * entry admits c_in = 16 only) feed only those dead
             * slots. MaskCi = false constant-folds every clamp and
             * mask away (the shipped c_in % 32 == 0 instantiations
             * are bit-identical code). */
            const uint ci_in = MaskCi ? min(ci0 + 4 * fm, c_in - 4)
                                      : ci0 + 4 * fm;
            const float cimask =
                MaskCi ? float(ci0 + 4 * fm < c_in) : 1.0f;
            const uint ci_w = MaskCi ? min(ci0 + 4 * fn, c_in - 8)
                                     : ci0 + 4 * fn;
            float4 xv[FM][2];
            float4 wv[FN][2];
#pragma unroll
            for (uint j = 0; j < FM; ++j)
#pragma unroll
                for (uint e = 0; e < 2; ++e)
                    xv[j][e] =
                        *reinterpret_cast<device const float4 *>(
                            input + basel[j][e] + ci_in) *
                        rowok[j][e] * cimask;
#pragma unroll
            for (uint i = 0; i < FN; ++i) {
                wv[i][0] = *reinterpret_cast<device const float4 *>(
                    wbase[i] + wtap + ci_w);
                wv[i][1] = *reinterpret_cast<device const float4 *>(
                    wbase[i] + wtap + ci_w + 4);
            }
            h3_conv1d_mma_block<FN, FM>(acc, xv, wv);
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

#define H3_CONV1D_TAPOUTER_KERNEL_F32(name, tile_m, tile_n, mask)                      \
    kernel void name(device const float *input [[buffer(0)]],                          \
                     device const float *weight [[buffer(1)]],                         \
                     device const float *bias [[buffer(2)]],                           \
                     device float *output [[buffer(3)]],                               \
                     constant conv1d_dense_args &args [[buffer(4)]],                   \
                     uint2 tg [[threadgroup_position_in_grid]],                        \
                     uint sg [[simdgroup_index_in_threadgroup]],                       \
                     uint lane [[thread_index_in_simdgroup]]) {                        \
        h3_conv1d_tile_tapouter_f32<tile_m, tile_n, mask>(input, weight, bias, output, \
                                                          args, tg, sg, lane);         \
    }

// m128n64 for c_out >= 64 (fills N exactly at 64, fewer B re-stream
// passes above); m256n32 for c_out <= 32 (the n64 tile would waste
// >=75% of the MMA work there). The inc-30 masked m256n16 (MaskCi
// zeroes the block's ci >= 16 half — ~2x ci waste against the ~8.59
// TF pipe) is the stage-5 c16 surface's first attempt; it measured
// 0.73-0.89x vs the graph's warm JIT (interleaved A/B) and stays in
// the library unrouted — the tap-pair kernel below took the route.
// All land on 256 threads (8 simdgroups): the n16 tile runs FN = 2
// (one simdgroup per 16-column N).
H3_CONV1D_TAPOUTER_KERNEL_F32(h3_conv1d_tapouter_m128n64_f32, 128, 64, false)
H3_CONV1D_TAPOUTER_KERNEL_F32(h3_conv1d_tapouter_m256n32_f32, 256, 32, false)
H3_CONV1D_TAPOUTER_KERNEL_F32(h3_conv1d_tapouter_m256n16_masked_f32, 128, 16, true)

/* K7 inc 30: tap-pair masked tile — the stage-5 c_in = c_out = 16
 * residual convs (kernels {3,7,11}, stride 1). Two levers on the
 * ci-masked tile above, both aimed at its measured loss (0.73-0.89x
 * vs the graph's warm JIT in the interleaved A/B,
 * tests/conv1d_c16mma_il.c: the block's 32-ci MMA wastes its ci >= 16
 * half, and the row decomposition pays an emulated div/mod per lane;
 * native time fit fixed-0.31ms + 0.05ms/tap):
 *
 * 1. Tap pairs: at c_in = 16 the packed weight rows are contiguous
 *    across taps ([c_out][tap][ci] — tap t's ci q sits at t*16+q,
 *    tap t+1's ci q-16 at t*16+q), so one 32-k-slot MMA block packs
 *    two taps: k-slot k = fm carries ci = 4*fm+s at s-step s, so
 *    k-slots 0-3 are the pair's first tap (ci = 4k+s) and k-slots
 *    4-7 its second (ci = 4(k-4)+s). The weight side loads unmasked
 *    at wtap = t*16 + 4*fn — the fn strata {0,2,4,6} cover all 32
 *    linear slots (fn 0/2 the first tap, fn 4/6 the second), in range
 *    for the last pair because t+1 <= kvol-1. The input side splits
 *    lanes at fm 4: fm < 4 gathers the first tap at ci 4*(fm&3)+s,
 *    fm >= 4 the second — the lane's effective tap folds into the
 *    per-block base (tap_dil + (fm >= 4)*dilation), so the base loop
 *    stays one li per row exactly like the single-tap form. Block
 *    count halves and the ci waste vanishes; only the odd-k tail
 *    block (kernels {3,7,11} are all odd) keeps the masked
 *    single-tap form above (input lanes at or past c_in zeroed,
 *    weight lanes clamped in-row).
 * 2. 3D grid: grid.y = batch, so the row base is tg.y*length*c_in
 *    with no div/mod; the M tail clamps + drops within the batch.
 *
 * N = 16 fills exactly (FN = 2, SGN = 1). The gate admits c_in =
 * c_out = 16 stride 1 only — it matches the load-time dense flag, so
 * this kernel is the entire masked surface; the single-tap masked
 * instantiation above stays in the library unrouted (the measured
 * waypoint). */
template <ushort TileM>
inline void h3_conv1d_tile_tappair_f32(device const float *input,
                                        device const float *weight,
                                        device const float *bias,
                                        device float *output,
                                        constant conv1d_dense_args &args,
                                        uint3 tg, uint sg, uint lane) {
    const uint N = args.c_out;
    const uint c_in = args.c_in;
    const uint kvol = args.ksize;
    const uint out_length = args.out_length;

    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 2;
    constexpr uint SGN = 1;
    static_assert(TileM % (FM * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = (sg % SGN) * FN * 8 + fm;

    float2 acc[FN][FM];
#pragma unroll
    for (uint i = 0; i < FN; ++i)
#pragma unroll
        for (uint j = 0; j < FM; ++j)
            acc[i][j] = float2(0.0f);

    // 3D grid: tg.y is the batch — the row base is tg.y*length*c_in,
    // no div/mod. The M tail clamps within the batch (loads stay in
    // the row; the store guard drops p >= out_length).
    const uint row_base = tg.y * args.length * c_in;
    int pos_pad[FM][2];
#pragma unroll
    for (uint j = 0; j < FM; ++j)
#pragma unroll
        for (uint e = 0; e < 2; ++e) {
            uint p = row0 + 8 * j + e;
            if (p >= out_length) p = out_length - 1;
            pos_pad[j][e] = (int)p * (int)args.stride - (int)args.padding;
        }

    // Tap-invariant weight row bases ([c_out][tap][ci] pack). The N
    // tail clamps to the last valid row (c_out = 16 fills the tile
    // exactly — the guard is defensive).
    device const float *wbase[FN];
#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint wrow = col0 + 8 * i;
        wbase[i] = weight + (wrow < N ? wrow : N - 1) * (kvol * c_in);
    }

    // The lane's tap-pair split: k-slot k = fm carries ci = 4*fm+s,
    // so fm < 4 reads the pair's first tap and fm >= 4 its second,
    // both at ci 4*(fm&3)+s within the tap.
    const uint lane_ci = 4 * (fm & 3);
    const int lane_tap_dil = (fm >= 4) ? (int)args.dilation : 0;

    for (uint t = 0; t + 1 < kvol; t += 2) {
        const int tap_dil = (int)t * (int)args.dilation + lane_tap_dil;
        uint basel[FM][2];
        float rowok[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const int li = pos_pad[j][e] + tap_dil;
                const bool ok = li >= 0 && li < (int)args.length;
                rowok[j][e] = ok ? 1.0f : 0.0f;
                basel[j][e] = row_base + (ok ? (uint)li * c_in : 0u);
            }
        // The pair's 32 linear weight slots at wtap = t*c_in —
        // unmasked and in range: the block reads [wtap, wtap+32) and
        // t+1 <= kvol-1 keeps it inside the row.
        const uint wtap = t * c_in;
        float4 xv[FM][2];
        float4 wv[FN][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                xv[j][e] =
                    *reinterpret_cast<device const float4 *>(
                        input + basel[j][e] + lane_ci) *
                    rowok[j][e];
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            wv[i][0] = *reinterpret_cast<device const float4 *>(
                wbase[i] + wtap + 4 * fn);
            wv[i][1] = *reinterpret_cast<device const float4 *>(
                wbase[i] + wtap + 4 * fn + 4);
        }
        h3_conv1d_mma_block<FN, FM>(acc, xv, wv);
    }

    // Odd-k tail (kernels {3,7,11} all odd): the last tap alone on
    // the masked single-tap block — the input lanes at or past c_in
    // zero out (their k-slots), the weight lanes clamp in-row and
    // feed only those dead slots.
    if (kvol & 1) {
        const uint t = kvol - 1;
        const int tap_dil = (int)t * (int)args.dilation;
        uint basel[FM][2];
        float rowok[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const int li = pos_pad[j][e] + tap_dil;
                const bool ok = li >= 0 && li < (int)args.length;
                rowok[j][e] = ok ? 1.0f : 0.0f;
                basel[j][e] = row_base + (ok ? (uint)li * c_in : 0u);
            }
        const uint wtap = t * c_in;
        const uint ci_in = min(4 * fm, c_in - 4);
        const float cimask = float(4 * fm < c_in);
        const uint ci_w = min(4 * fn, c_in - 8);
        float4 xv[FM][2];
        float4 wv[FN][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                xv[j][e] =
                    *reinterpret_cast<device const float4 *>(
                        input + basel[j][e] + ci_in) *
                    rowok[j][e] * cimask;
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            wv[i][0] = *reinterpret_cast<device const float4 *>(
                wbase[i] + wtap + ci_w);
            wv[i][1] = *reinterpret_cast<device const float4 *>(
                wbase[i] + wtap + ci_w + 4);
        }
        h3_conv1d_mma_block<FN, FM>(acc, xv, wv);
    }

#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint n = col0 + 8 * i;
        if (n >= N) continue;  // N tail (defensive at c_out = 16)
        const float b = args.has_bias ? bias[n] : 0.0f;
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint p = row0 + 8 * j + e;
                if (p >= out_length) continue;  // M tail
                const ulong o = ((ulong)tg.y * out_length + p) * N + n;
                output[o] = acc[i][j][e] + b;
            }
    }
}

// K7 n8 research: quad-tap twin of the tap-pair tile above, for the
// stage-6 c_in = c_out = 8 residual surface (kernels {3,7,11},
// dilations {1,3,5}, stride 1). The tap-pair won stage 5 (c=16) at
// inc 30 on MMA density over the scalar small-c tile; this is the
// same architecture at n = 8. The window is 4 taps x 8 ci = 32 slots
// — the same 32-slot window the c16 pair block consumes — so the
// verified lane algebra is unchanged: per s step the MMA's k axis c
// maps to window slot 4c+s; the A operand (weight, offset 4*fn,
// elements s / s+4) carries slots 4fn+s and 4(fn+1)+s; the B operand
// (input) must land lane fm on slot 4fm+s. With the window laid out
// [tap][ci] (8 ci per tap), slot 4fm+s decomposes to tap offset
// fm>>1 and ci 4*(fm&1)+s — the two constants below are the entire
// mapping change from the c16 pair tile (lane_ci 4*(fm&3), tap bit
// fm>=4). The weight pack must be zero-padded to align4(kernel) taps
// (ksize_pad): kernels {3,7,11} are 3 mod 4, and a quad loop over
// the padded tap count needs no tail — the padding taps carry zero
// weights and their range-guarded input reads contribute nothing.
// c_out = 8 fills the single FN = 1 column band exactly; the N-tail
// guard stays defensive.
template <ushort TileM>
inline void h3_conv1d_tile_tappair_n8_f32(device const float *input,
                                        device const float *weight,
                                        device const float *bias,
                                        device float *output,
                                        constant conv1d_dense_args &args,
                                        uint3 tg, uint sg, uint lane) {
    const uint N = args.c_out;
    const uint c_in = args.c_in;
    const uint kvol = args.ksize_pad;  // padded tap count (% 4 == 0)
    const uint out_length = args.out_length;

    constexpr uint FM = TileM < 32 ? TileM / 8 : 4;
    constexpr uint FN = 1;
    constexpr uint SGN = 1;
    static_assert(TileM % (FM * 8) == 0);
    const h3_mma_lane l = h3_mma_lane_map(lane);
    const uint fm = l.fm;
    const uint fn = l.fn;
    const uint row0 = tg.x * TileM + (sg / SGN) * FM * 8 + fn;
    const uint col0 = (sg % SGN) * FN * 8 + fm;

    float2 acc[FN][FM];
#pragma unroll
    for (uint i = 0; i < FN; ++i)
#pragma unroll
        for (uint j = 0; j < FM; ++j)
            acc[i][j] = float2(0.0f);

    // 3D grid: tg.y is the batch — the row base is tg.y*length*c_in,
    // no div/mod. The M tail clamps within the batch (loads stay in
    // the row; the store guard drops p >= out_length).
    const uint row_base = tg.y * args.length * c_in;
    int pos_pad[FM][2];
#pragma unroll
    for (uint j = 0; j < FM; ++j)
#pragma unroll
        for (uint e = 0; e < 2; ++e) {
            uint p = row0 + 8 * j + e;
            if (p >= out_length) p = out_length - 1;
            pos_pad[j][e] = (int)p * (int)args.stride - (int)args.padding;
        }

    // Tap-invariant weight row bases ([c_out][tap][ci] pack, zero-
    // padded to ksize_pad taps). The N tail clamps to the last valid
    // row (c_out = 8 fills the tile exactly — the guard is defensive).
    device const float *wbase[FN];
#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint wrow = col0 + 8 * i;
        wbase[i] = weight + (wrow < N ? wrow : N - 1) * (kvol * c_in);
    }

    // The lane's quad-tap split: window slot = 4*fm+s decomposes to
    // tap offset fm>>1 and ci 4*(fm&1)+s within the 8-ci tap.
    const uint lane_ci = 4 * (fm & 1);
    const int lane_tap_dil = (int)(fm >> 1) * (int)args.dilation;

    for (uint t = 0; t < kvol; t += 4) {
        const int tap_dil = (int)t * (int)args.dilation + lane_tap_dil;
        uint basel[FM][2];
        float rowok[FM][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const int li = pos_pad[j][e] + tap_dil;
                const bool ok = li >= 0 && li < (int)args.length;
                rowok[j][e] = ok ? 1.0f : 0.0f;
                basel[j][e] = row_base + (ok ? (uint)li * c_in : 0u);
            }
        // The quad's 32 linear weight slots at wtap = t*c_in — unmasked
        // and in range: the block reads [wtap, wtap+32) and the pack is
        // zero-padded to ksize_pad taps, so the last quad's window ends
        // exactly at the row end.
        const uint wtap = t * c_in;
        float4 xv[FM][2];
        float4 wv[FN][2];
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e)
                xv[j][e] =
                    *reinterpret_cast<device const float4 *>(
                        input + basel[j][e] + lane_ci) *
                    rowok[j][e];
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
            wv[i][0] = *reinterpret_cast<device const float4 *>(
                wbase[i] + wtap + 4 * fn);
            wv[i][1] = *reinterpret_cast<device const float4 *>(
                wbase[i] + wtap + 4 * fn + 4);
        }
        h3_conv1d_mma_block<FN, FM>(acc, xv, wv);
    }

    // No odd-k tail: the host pads the weight pack to align4(kernel)
    // taps (ksize_pad), so kvol % 4 == 0 and the quad loop covers
    // every tap; padding taps carry zero weights.

#pragma unroll
    for (uint i = 0; i < FN; ++i) {
        const uint n = col0 + 8 * i;
        if (n >= N) continue;  // N tail (defensive at c_out = 8)
        const float b = args.has_bias ? bias[n] : 0.0f;
#pragma unroll
        for (uint j = 0; j < FM; ++j)
#pragma unroll
            for (uint e = 0; e < 2; ++e) {
                const uint p = row0 + 8 * j + e;
                if (p >= out_length) continue;  // M tail
                const ulong o = ((ulong)tg.y * out_length + p) * N + n;
                output[o] = acc[i][j][e] + b;
            }
    }
}

#define H3_CONV1D_TAPPAIR_KERNEL_F32(name, tile_m)                                       \
    kernel void name(device const float *input [[buffer(0)]],                            \
                     device const float *weight [[buffer(1)]],                           \
                     device const float *bias [[buffer(2)]],                             \
                     device float *output [[buffer(3)]],                                 \
                     constant conv1d_dense_args &args [[buffer(4)]],                     \
                     uint3 tg [[threadgroup_position_in_grid]],                          \
                     uint sg [[simdgroup_index_in_threadgroup]],                         \
                     uint lane [[thread_index_in_simdgroup]]) {                          \
        h3_conv1d_tile_tappair_f32<tile_m>(input, weight, bias, output,                  \
                                           args, tg, sg, lane);                          \
    }

// Both TileM land on the same thread math as the masked tile (FN = 2,
// SGN = 1): m256 -> 256 threads (8 simdgroups), m128 -> 128 (4).
// TileM cannot grow past 448 threads (14 simdgroups): the register file
// bound on the kernel's register usage (a TileM=512 instantiation
// measured maxTotalThreadsPerThreadgroup = 448 on family 7 — the
// driver silently drops the over-cap dispatch, which the host entry now
// rejects up front).
H3_CONV1D_TAPPAIR_KERNEL_F32(h3_conv1d_tappair_m256n16_f32, 256)
H3_CONV1D_TAPPAIR_KERNEL_F32(h3_conv1d_tappair_m128n16_f32, 128)

#define H3_CONV1D_TAPPAIR_N8_KERNEL_F32(name, tile_m)                                     \
    kernel void name(device const float *input [[buffer(0)]],                            \
                     device const float *weight [[buffer(1)]],                           \
                     device const float *bias [[buffer(2)]],                             \
                     device float *output [[buffer(3)]],                                 \
                     constant conv1d_dense_args &args [[buffer(4)]],                     \
                     uint3 tg [[threadgroup_position_in_grid]],                          \
                     uint sg [[simdgroup_index_in_threadgroup]],                         \
                     uint lane [[thread_index_in_simdgroup]]) {                          \
        h3_conv1d_tile_tappair_n8_f32<tile_m>(input, weight, bias, output,               \
                                           args, tg, sg, lane);                          \
    }

H3_CONV1D_TAPPAIR_N8_KERNEL_F32(h3_conv1d_tappair_n8_m256_f32, 256)
#endif /* H3_GPU_FAMILY >= 7 (conv1d dense MMA) */

struct conv1d_pack_gemm_args {
    uint c_in;
    uint ksize;
    // K7 n8 route: padded tap count (align4 of ksize) for the c8 n8
    // tile's zero-padded pack. Every other dense conv packs with
    // ksize_pad == ksize, so the zero-fill branch below never fires
    // and the output is byte-for-byte the old tight [c_out][k][c_in].
    uint ksize_pad;
    uint total;
};

/* K7 inc 27: load-time permute of a Conv1d weight from the PyTorch
 * OIK layout [c_out][c_in][k] into the GEMM B-operand layout
 * [c_out][k][c_in] (ci fastest) that h3_gpu_conv1d_dense_f32 reads.
 * K7 n8 route: when ksize_pad > ksize the pack is zero-padded to
 * align4(kernel) taps ([c_out][ksize_pad][c_in]) for the quad-tap n8
 * tile; the real taps read the OIK source, the pad taps zero-fill.
 * Scalar, one thread per element, load time only. */
kernel void h3_conv1d_pack_gemm_f32(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant conv1d_pack_gemm_args &args [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= args.total) return;
    const uint o = gid / (args.ksize_pad * args.c_in);
    const uint rest = gid % (args.ksize_pad * args.c_in);
    const uint t = rest / args.c_in;
    const uint i = rest % args.c_in;
    output[gid] = (t < args.ksize)
        ? input[((size_t)o * args.c_in + i) * args.ksize + t]
        : 0.0f;
}

