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
 * stride 1 on families 7-9.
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

