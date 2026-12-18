struct vae_encoder_pad_args {
    uint batch;
    uint depth;
    uint height;
    uint width;
    uint channels;
    uint depth_front;
    uint height_before;
    uint height_after;
    uint width_before;
    uint width_after;
};

static int h3_reflect_coordinate(int coordinate, int length) {
    if (coordinate < 0) return -coordinate;
    if (coordinate >= length) return 2 * length - coordinate - 2;
    return coordinate;
}

kernel void h3_vae_encoder_pad_f32(
                            device const float *input [[buffer(0)]],
                            device float *output [[buffer(1)]],
                            constant vae_encoder_pad_args &args [[buffer(2)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint channel = gid.x;
    uint out_x = gid.y;
    uint out_height = args.height + args.height_before + args.height_after;
    uint out_width = args.width + args.width_before + args.width_after;
    uint out_depth = args.depth + args.depth_front;
    uint plane = gid.z;
    if (channel >= args.channels || out_x >= out_width ||
        plane >= args.batch * out_depth * out_height) return;
    uint out_y = plane % out_height;
    uint temporal_plane = plane / out_height;
    uint out_t = temporal_plane % out_depth;
    uint batch = temporal_plane / out_depth;
    size_t destination = ((((size_t)batch * out_depth + out_t) * out_height +
                           out_y) * out_width + out_x) * args.channels +
                         channel;
    if (out_t < args.depth_front) {
        output[destination] = 0.0f;
        return;
    }
    int source_y = h3_reflect_coordinate(
        int(out_y) - int(args.height_before), int(args.height));
    int source_x = h3_reflect_coordinate(
        int(out_x) - int(args.width_before), int(args.width));
    uint source_t = out_t - args.depth_front;
    size_t source = ((((size_t)batch * args.depth + source_t) * args.height +
                      uint(source_y)) * args.width + uint(source_x)) *
                    args.channels + channel;
    output[destination] = input[source];
}

struct vae_encoder_norm_args {
    uint batch;
    uint depth;
    uint height;
    uint width;
    uint channels;
    uint groups;
    float epsilon;
};

kernel void h3_vae_encoder_group_norm_silu_f32(
                            device const float *input [[buffer(0)]],
                            device const float *weight [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device float *output [[buffer(3)]],
                            constant vae_encoder_norm_args &args [[buffer(4)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint3 thread_position [[thread_position_in_threadgroup]],
                            uint3 threadgroup_size [[threads_per_threadgroup]]) {
    uint row = group.x;
    uint tid = thread_position.x;
    uint rows = args.batch * args.depth * args.groups;
    if (row >= rows) return;
    uint channels_per_group = args.channels / args.groups;
    uint group_index = row % args.groups;
    uint temporal_plane = row / args.groups;
    uint elements = args.height * args.width * channels_per_group;
    threadgroup float reductions[256];
    float local = 0.0f;
    for (uint index = tid; index < elements; index += threadgroup_size.x) {
        uint spatial = index / channels_per_group;
        uint channel = group_index * channels_per_group +
                       index % channels_per_group;
        size_t source = ((size_t)temporal_plane * args.height * args.width +
                         spatial) * args.channels + channel;
        local += input[source];
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = reductions[0] / float(elements);
    local = 0.0f;
    for (uint index = tid; index < elements; index += threadgroup_size.x) {
        uint spatial = index / channels_per_group;
        uint channel = group_index * channels_per_group +
                       index % channels_per_group;
        size_t source = ((size_t)temporal_plane * args.height * args.width +
                         spatial) * args.channels + channel;
        float centered = input[source] - mean;
        local = fma(centered, centered, local);
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(elements) + args.epsilon);
    for (uint index = tid; index < elements; index += threadgroup_size.x) {
        uint spatial = index / channels_per_group;
        uint channel = group_index * channels_per_group +
                       index % channels_per_group;
        size_t destination =
            ((size_t)temporal_plane * args.height * args.width + spatial) *
            args.channels + channel;
        float value = (input[destination] - mean) * inverse * weight[channel] +
                      bias[channel];
        output[destination] = value / (1.0f + exp(-value));
    }
}

struct weight_norm_args {
    uint outer;
    uint inner;
};

kernel void h3_weight_norm_f32(device const float *vector [[buffer(0)]],
                               device const float *magnitude [[buffer(1)]],
                               device float *output [[buffer(2)]],
                               constant weight_norm_args &args [[buffer(3)]],
                               uint row [[thread_position_in_grid]]) {
    if (row >= args.outer) return;
    uint base = row * args.inner;
    float square_sum = 0.0f;
    for (uint index = 0; index < args.inner; index++) {
        float value = vector[base + index];
        square_sum = fma(value, value, square_sum);
    }
    float scale = magnitude[row] * rsqrt(square_sum);
    for (uint index = 0; index < args.inner; index++)
        output[base + index] = vector[base + index] * scale;
}

struct add_scaled_args {
    uint elements;
    float left_scale;
    float right_scale;
};

kernel void h3_add_scaled_f32(device const float *left [[buffer(0)]],
                              device const float *right [[buffer(1)]],
                              device float *output [[buffer(2)]],
                              constant add_scaled_args &args [[buffer(3)]],
                              uint index [[thread_position_in_grid]]) {
    if (index < args.elements)
        output[index] = left[index] * args.left_scale +
                        right[index] * args.right_scale;
}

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

struct audio_activation_args {
    uint batch;
    uint length;
    uint channels;
};

/* BigVGAN's fixed 2x upsample -> SnakeBeta -> 2x low-pass downsample is
 * fused at the original rate. This avoids materializing the doubled waveform
 * for each of the decoder's 127 alias-free activations. */
kernel void h3_alias_free_snake_f32(
        device const float *input [[buffer(0)]],
        device const float *alpha_log [[buffer(1)]],
        device const float *beta_log [[buffer(2)]],
        device const float *upsample_filter [[buffer(3)]],
        device const float *downsample_filter [[buffer(4)]],
        device float *output [[buffer(5)]],
        constant audio_activation_args &args [[buffer(6)]],
        uint3 gid [[thread_position_in_grid]]) {
    uint channel = gid.x;
    uint time = gid.y;
    uint batch = gid.z;
    if (channel >= args.channels || time >= args.length ||
        batch >= args.batch) return;
    float alpha = exp(alpha_log[channel]);
    float beta = exp(beta_log[channel]);
    float result = 0.0f;
    for (int down_k = 0; down_k < 12; down_k++) {
        int up_time = int(time * 2) + down_k - 5;
        up_time = clamp(up_time, 0, int(args.length * 2) - 1);
        int raw_time = up_time + 15;
        float upsampled = 0.0f;
        for (int up_k = 0; up_k < 12; up_k++) {
            int numerator = raw_time - up_k;
            if (numerator < 0 || (numerator & 1)) continue;
            int padded_time = numerator / 2;
            int source_time = clamp(padded_time - 5, 0,
                                    int(args.length) - 1);
            uint source = (batch * args.length + uint(source_time)) *
                          args.channels + channel;
            upsampled = fma(input[source], 2.0f * upsample_filter[up_k],
                            upsampled);
        }
        float sine = sin(alpha * upsampled);
        float activated = upsampled + sine * sine / (beta + 1e-9f);
        result = fma(activated, downsample_filter[down_k], result);
    }
    uint destination = (batch * args.length + time) * args.channels + channel;
    output[destination] = result;
}

kernel void h3_snake1d_f32(device const float *input [[buffer(0)]],
                           device const float *alpha [[buffer(1)]],
                           device float *output [[buffer(2)]],
                           constant audio_activation_args &args [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    uint count = args.batch * args.length * args.channels;
    if (gid >= count) return;
    float a = alpha[gid % args.channels];
    float x = input[gid];
    float wave = sin(a * x);
    output[gid] = x + wave * wave / (a + 1e-9f);
}

struct audio_qkv_args {
    uint batch;
    uint length;
    uint heads;
    uint head_dim;
};

kernel void h3_audio_qkv_split_f32(
                           device const float *qkv [[buffer(0)]],
                           device const float *q_bias [[buffer(1)]],
                           device const float *k_bias [[buffer(2)]],
                           device const float *v_bias [[buffer(3)]],
                           device float *query [[buffer(4)]],
                           device float *key [[buffer(5)]],
                           device float *value [[buffer(6)]],
                           constant audio_qkv_args &args [[buffer(7)]],
                           uint gid [[thread_position_in_grid]]) {
    uint width = args.heads * args.head_dim;
    uint count = args.batch * args.length * width;
    if (gid >= count) return;
    uint column = gid % width;
    uint row = gid / width;
    uint base = row * width * 3;
    query[gid] = qkv[base + column] + q_bias[column];
    key[gid] = qkv[base + width + column] + k_bias[column];
    value[gid] = qkv[base + width * 2 + column] + v_bias[column];
}

struct audio_pool_args {
    uint batch;
    uint length;
    uint heads;
    uint head_dim;
    uint output_dim;
};

kernel void h3_audio_attention_pool_f32(
                           device const float *attended [[buffer(0)]],
                           device float *output [[buffer(1)]],
                           constant audio_pool_args &args [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    uint count = args.batch * args.length * args.output_dim;
    if (gid >= count) return;
    uint column = gid % args.output_dim;
    uint row = gid / args.output_dim;
    uint pool = args.head_dim / args.output_dim;
    float sum = 0.0f;
    for (uint head = 0; head < args.heads; head++) {
        uint base = (row * args.heads + head) * args.head_dim + column * pool;
        for (uint item = 0; item < pool; item++) sum += attended[base + item];
    }
    output[gid] = sum / float(args.heads * pool);
}

kernel void h3_geglu_f32(device const float *gate [[buffer(0)]],
                          device const float *linear [[buffer(1)]],
                          device float *output [[buffer(2)]],
                          constant uint &count [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    float x = gate[gid];
    float cube = x * x * x;
    float gelu = 0.5f * x *
        (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * cube)));
    output[gid] = gelu * linear[gid];
}

struct clip_args {
    uint elements;
    float minimum;
    float maximum;
};

kernel void h3_clip_f32(device const float *input [[buffer(0)]],
                        device float *output [[buffer(1)]],
                        constant clip_args &args [[buffer(2)]],
                        uint index [[thread_position_in_grid]]) {
    if (index < args.elements)
        output[index] = clamp(input[index], args.minimum, args.maximum);
}

/* Draw Things/ccv-style dynamic symmetric row reduction. This helper is also
 * used by portable fused epilogues, so keep it outside the Metal 4 guard. */
inline float h3_reduce_max_f32(float value, threadgroup float *scratch,
                                ushort simdgroup, ushort lane) {
    value = max(value, simd_shuffle_xor(value, 16));
    value = max(value, simd_shuffle_xor(value, 8));
    value = max(value, simd_shuffle_xor(value, 4));
    value = max(value, simd_shuffle_xor(value, 2));
    value = max(value, simd_shuffle_xor(value, 1));
    if (lane == 0) scratch[simdgroup] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) {
        value = lane < 8 ? scratch[lane] : 0.0f;
        value = max(value, simd_shuffle_xor(value, 16));
        value = max(value, simd_shuffle_xor(value, 8));
        value = max(value, simd_shuffle_xor(value, 4));
        value = max(value, simd_shuffle_xor(value, 2));
        value = max(value, simd_shuffle_xor(value, 1));
        if (lane == 0) scratch[0] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

