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
    /* K2 inc 2: one 256-thread threadgroup per output row; gid.x is the
     * flat (row, lane) space, so consecutive lanes copy consecutive
     * output floats (the old (channels, width, plane) 8x4 grid paid a
     * 32B-sector gather per 16B chunk and millions of tiny groups).
     * Interior columns are a plain contiguous row copy; only the left
     * and right reflection borders decode out_x/channel per element. */
    uint lane = gid.x & 255u;
    uint row = gid.x >> 8;
    uint channels = args.channels;
    uint out_width = args.width + args.width_before + args.width_after;
    uint out_height = args.height + args.height_before + args.height_after;
    uint out_depth = args.depth + args.depth_front;
    uint rows = args.batch * out_depth * out_height;
    if (row >= rows) return;
    uint row_elements = out_width * channels;
    size_t out_base = (size_t)row * row_elements;
    uint out_y = row % out_height;
    uint temporal = row / out_height;
    uint out_t = temporal % out_depth;
    if (out_t < args.depth_front) {
        for (uint element = lane; element < row_elements; element += 256u)
            output[out_base + element] = 0.0f;
        return;
    }
    uint batch = temporal / out_depth;
    uint source_t = out_t - args.depth_front;
    int source_y = h3_reflect_coordinate(
        int(out_y) - int(args.height_before), int(args.height));
    size_t source_plane = ((size_t)batch * args.depth + source_t) *
                          args.height + uint(source_y);
    size_t source_row = source_plane * args.width * channels;
    uint width_before = args.width_before;
    uint interior_begin = width_before * channels;
    uint interior_end = interior_begin + args.width * channels;
    for (uint element = lane; element < row_elements; element += 256u) {
        float value;
        if (element >= interior_begin && element < interior_end) {
            value = input[source_row + (element - interior_begin)];
        } else {
            uint out_x = element / channels;
            uint channel = element - out_x * channels;
            int source_x = h3_reflect_coordinate(
                int(out_x) - int(width_before), int(args.width));
            value = input[source_row + (size_t)source_x * channels + channel];
        }
        output[out_base + element] = value;
    }
}

// Package B1 (bf16 reference-VAE encoder): bf16-emu twin of the pad.
// Pad is a pure copy (no arithmetic), so this is a bitwise ushort copy —
// the bf16 values the producer kernels wrote pass through untouched (the
// depth-front ring zero-fills with bf16 zero). Identical grid, reflection
// decode, and row loop as h3_vae_encoder_pad_f32.
kernel void h3_vae_encoder_pad_bf16_emu(
                            device const ushort *input [[buffer(0)]],
                            device ushort *output [[buffer(1)]],
                            constant vae_encoder_pad_args &args [[buffer(2)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint lane = gid.x & 255u;
    uint row = gid.x >> 8;
    uint channels = args.channels;
    uint out_width = args.width + args.width_before + args.width_after;
    uint out_height = args.height + args.height_before + args.height_after;
    uint out_depth = args.depth + args.depth_front;
    uint rows = args.batch * out_depth * out_height;
    if (row >= rows) return;
    uint row_elements = out_width * channels;
    size_t out_base = (size_t)row * row_elements;
    uint out_y = row % out_height;
    uint temporal = row / out_height;
    uint out_t = temporal % out_depth;
    if (out_t < args.depth_front) {
        for (uint element = lane; element < row_elements; element += 256u)
            output[out_base + element] = ushort(0);
        return;
    }
    uint batch = temporal / out_depth;
    uint source_t = out_t - args.depth_front;
    int source_y = h3_reflect_coordinate(
        int(out_y) - int(args.height_before), int(args.height));
    size_t source_plane = ((size_t)batch * args.depth + source_t) *
                          args.height + uint(source_y);
    size_t source_row = source_plane * args.width * channels;
    uint width_before = args.width_before;
    uint interior_begin = width_before * channels;
    uint interior_end = interior_begin + args.width * channels;
    for (uint element = lane; element < row_elements; element += 256u) {
        ushort value;
        if (element >= interior_begin && element < interior_end) {
            value = input[source_row + (element - interior_begin)];
        } else {
            uint out_x = element / channels;
            uint channel = element - out_x * channels;
            int source_x = h3_reflect_coordinate(
                int(out_x) - int(width_before), int(args.width));
            value = input[source_row + (size_t)source_x * channels + channel];
        }
        output[out_base + element] = value;
    }
}

// Package B4 (native bf16 encoder, family 9+): bfloat twin of the pad.
// Pad is a bitwise copy — bfloat I/O, no arithmetic — so this is the
// emu kernel with the storage type swapped (ushort -> bfloat); the grid,
// reflection decode, and row loop are identical. The depth-front ring
// zero-fills with bfloat zero. docs/bf16-native.md rule 1: apple9+ never
// runs the emu op, so family 9+ dispatches this native name (the suffix
// helper resolves bf16 -> "bf16" on apple9+). Not source-gated: scalar
// bfloat compiles and executes on every family (norm.metal precedent);
// the apple9 registration gate keeps family 7-8 on the emu twin.
kernel void h3_vae_encoder_pad_bf16(
                            device const bfloat *input [[buffer(0)]],
                            device bfloat *output [[buffer(1)]],
                            constant vae_encoder_pad_args &args [[buffer(2)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint lane = gid.x & 255u;
    uint row = gid.x >> 8;
    uint channels = args.channels;
    uint out_width = args.width + args.width_before + args.width_after;
    uint out_height = args.height + args.height_before + args.height_after;
    uint out_depth = args.depth + args.depth_front;
    uint rows = args.batch * out_depth * out_height;
    if (row >= rows) return;
    uint row_elements = out_width * channels;
    size_t out_base = (size_t)row * row_elements;
    uint out_y = row % out_height;
    uint temporal = row / out_height;
    uint out_t = temporal % out_depth;
    if (out_t < args.depth_front) {
        for (uint element = lane; element < row_elements; element += 256u)
            output[out_base + element] = bfloat(0);
        return;
    }
    uint batch = temporal / out_depth;
    uint source_t = out_t - args.depth_front;
    int source_y = h3_reflect_coordinate(
        int(out_y) - int(args.height_before), int(args.height));
    size_t source_plane = ((size_t)batch * args.depth + source_t) *
                          args.height + uint(source_y);
    size_t source_row = source_plane * args.width * channels;
    uint width_before = args.width_before;
    uint interior_begin = width_before * channels;
    uint interior_end = interior_begin + args.width * channels;
    for (uint element = lane; element < row_elements; element += 256u) {
        bfloat value;
        if (element >= interior_begin && element < interior_end) {
            value = input[source_row + (element - interior_begin)];
        } else {
            uint out_x = element / channels;
            uint channel = element - out_x * channels;
            int source_x = h3_reflect_coordinate(
                int(out_x) - int(width_before), int(args.width));
            value = input[source_row + (size_t)source_x * channels + channel];
        }
        output[out_base + element] = value;
    }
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
    /* K2 inc 2: the 256-thread stride is a multiple of channels_per_group
     * for every encoder shape (4/8/16/32), so a thread visits one fixed
     * channel and strides over spatial positions. Hoisting the old
     * per-element integer div/mod out of all three passes keeps the exact
     * per-thread accumulation order and silu math (bit-exact output);
     * the generic fallback keeps the old indexing for other shapes. */
    uint row = group.x;
    uint tid = thread_position.x;
    uint rows = args.batch * args.depth * args.groups;
    if (row >= rows) return;
    uint channels_per_group = args.channels / args.groups;
    uint group_index = row % args.groups;
    uint temporal_plane = row / args.groups;
    uint spatial_count = args.height * args.width;
    uint elements = spatial_count * channels_per_group;
    threadgroup float reductions[256];
    float local = 0.0f;
    uint fast_channel = 0;
    uint fast_spatial = 0;
    uint fast_step = 0;
    size_t fast_source = 0;
    size_t fast_stride = 0;
    float fast_weight = 0.0f;
    float fast_bias = 0.0f;
    bool fast = (threadgroup_size.x % channels_per_group) == 0;
    if (fast) {
        uint local_channel = tid % channels_per_group;
        fast_channel = group_index * channels_per_group + local_channel;
        fast_spatial = tid / channels_per_group;
        fast_step = threadgroup_size.x / channels_per_group;
        size_t plane_base = (size_t)temporal_plane * spatial_count *
                            args.channels + fast_channel;
        fast_stride = (size_t)fast_step * args.channels;
        fast_source = plane_base + (size_t)fast_spatial * args.channels;
        fast_weight = weight[fast_channel];
        fast_bias = bias[fast_channel];
        for (uint spatial = fast_spatial; spatial < spatial_count;
             spatial += fast_step) {
            local += input[fast_source];
            fast_source += fast_stride;
        }
    } else {
        for (uint index = tid; index < elements; index += threadgroup_size.x) {
            uint spatial = index / channels_per_group;
            uint channel = group_index * channels_per_group +
                           index % channels_per_group;
            size_t source = ((size_t)temporal_plane * args.height * args.width +
                             spatial) * args.channels + channel;
            local += input[source];
        }
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = reductions[0] / float(elements);
    local = 0.0f;
    if (fast) {
        size_t source = (size_t)temporal_plane * spatial_count * args.channels +
                        (size_t)fast_spatial * args.channels + fast_channel;
        for (uint spatial = fast_spatial; spatial < spatial_count;
             spatial += fast_step) {
            float centered = input[source] - mean;
            local = fma(centered, centered, local);
            source += fast_stride;
        }
    } else {
        for (uint index = tid; index < elements; index += threadgroup_size.x) {
            uint spatial = index / channels_per_group;
            uint channel = group_index * channels_per_group +
                           index % channels_per_group;
            size_t source = ((size_t)temporal_plane * args.height * args.width +
                             spatial) * args.channels + channel;
            float centered = input[source] - mean;
            local = fma(centered, centered, local);
        }
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(elements) + args.epsilon);
    if (fast) {
        size_t source = (size_t)temporal_plane * spatial_count * args.channels +
                        (size_t)fast_spatial * args.channels + fast_channel;
        for (uint spatial = fast_spatial; spatial < spatial_count;
             spatial += fast_step) {
            float value = (input[source] - mean) * inverse * fast_weight +
                          fast_bias;
            output[source] = value / (1.0f + exp(-value));
            source += fast_stride;
        }
    } else {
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
}

// Package B1 (bf16 reference-VAE encoder): bf16-emu twin of the encoder
// group-norm+silu. bf16 I/O widened to f32 by the exact bit shift; the
// two reduction passes (mean, variance via fma), the rsqrt, the affine,
// and the silu all stay f32 in the identical per-thread accumulation
// order; the store narrows RN-even. The threadgroup reduction buffer and
// every scalar stay f32 — only the tensor I/O dtype changes.
kernel void h3_vae_encoder_group_norm_silu_bf16_emu(
                            device const ushort *input [[buffer(0)]],
                            device const ushort *weight [[buffer(1)]],
                            device const ushort *bias [[buffer(2)]],
                            device ushort *output [[buffer(3)]],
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
    uint spatial_count = args.height * args.width;
    uint elements = spatial_count * channels_per_group;
    threadgroup float reductions[256];
    float local = 0.0f;
    uint fast_channel = 0;
    uint fast_spatial = 0;
    uint fast_step = 0;
    size_t fast_source = 0;
    size_t fast_stride = 0;
    float fast_weight = 0.0f;
    float fast_bias = 0.0f;
    bool fast = (threadgroup_size.x % channels_per_group) == 0;
    if (fast) {
        uint local_channel = tid % channels_per_group;
        fast_channel = group_index * channels_per_group + local_channel;
        fast_spatial = tid / channels_per_group;
        fast_step = threadgroup_size.x / channels_per_group;
        size_t plane_base = (size_t)temporal_plane * spatial_count *
                            args.channels + fast_channel;
        fast_stride = (size_t)fast_step * args.channels;
        fast_source = plane_base + (size_t)fast_spatial * args.channels;
        fast_weight = h3_bf16_to_f32(weight[fast_channel]);
        fast_bias = h3_bf16_to_f32(bias[fast_channel]);
        for (uint spatial = fast_spatial; spatial < spatial_count;
             spatial += fast_step) {
            local += h3_bf16_to_f32(input[fast_source]);
            fast_source += fast_stride;
        }
    } else {
        for (uint index = tid; index < elements; index += threadgroup_size.x) {
            uint spatial = index / channels_per_group;
            uint channel = group_index * channels_per_group +
                           index % channels_per_group;
            size_t source = ((size_t)temporal_plane * args.height * args.width +
                             spatial) * args.channels + channel;
            local += h3_bf16_to_f32(input[source]);
        }
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = reductions[0] / float(elements);
    local = 0.0f;
    if (fast) {
        size_t source = (size_t)temporal_plane * spatial_count * args.channels +
                        (size_t)fast_spatial * args.channels + fast_channel;
        for (uint spatial = fast_spatial; spatial < spatial_count;
             spatial += fast_step) {
            float centered = h3_bf16_to_f32(input[source]) - mean;
            local = fma(centered, centered, local);
            source += fast_stride;
        }
    } else {
        for (uint index = tid; index < elements; index += threadgroup_size.x) {
            uint spatial = index / channels_per_group;
            uint channel = group_index * channels_per_group +
                           index % channels_per_group;
            size_t source = ((size_t)temporal_plane * args.height * args.width +
                             spatial) * args.channels + channel;
            float centered = h3_bf16_to_f32(input[source]) - mean;
            local = fma(centered, centered, local);
        }
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(elements) + args.epsilon);
    if (fast) {
        size_t source = (size_t)temporal_plane * spatial_count * args.channels +
                        (size_t)fast_spatial * args.channels + fast_channel;
        for (uint spatial = fast_spatial; spatial < spatial_count;
             spatial += fast_step) {
            float value = (h3_bf16_to_f32(input[source]) - mean) * inverse *
                              fast_weight + fast_bias;
            output[source] = h3_f32_to_bf16(value / (1.0f + exp(-value)));
            source += fast_stride;
        }
    } else {
        for (uint index = tid; index < elements; index += threadgroup_size.x) {
            uint spatial = index / channels_per_group;
            uint channel = group_index * channels_per_group +
                           index % channels_per_group;
            size_t destination =
                ((size_t)temporal_plane * args.height * args.width + spatial) *
                args.channels + channel;
            float value = (h3_bf16_to_f32(input[destination]) - mean) * inverse *
                              h3_bf16_to_f32(weight[channel]) +
                          h3_bf16_to_f32(bias[channel]);
            output[destination] =
                h3_f32_to_bf16(value / (1.0f + exp(-value)));
        }
    }
}

// Package B4 (native bf16 encoder, family 9+): bfloat twin of the
// group-norm+silu. bfloat I/O with hardware conversions (float(bfloat) /
// bfloat(f32)); the two reduction passes (mean, variance via fma), the
// rsqrt, the affine, and the silu all stay f32 in the identical
// per-thread accumulation order — only the tensor I/O conversion idiom
// changes (docs/bf16-native.md rule 1: apple9+ never runs the emu op).
// The threadgroup reduction buffer and every scalar stay f32. Not
// source-gated (scalar bfloat compiles + executes on every family, the
// norm.metal precedent); the apple9 registration gate keeps family 7-8
// on the emu twin. Bit-exact vs the emu twin by construction — the
// hardware bfloat conversions are bit-compatible with the ushort RNE
// helpers for finite values (bf16-native increment-1 probe).
kernel void h3_vae_encoder_group_norm_silu_bf16(
                            device const bfloat *input [[buffer(0)]],
                            device const bfloat *weight [[buffer(1)]],
                            device const bfloat *bias [[buffer(2)]],
                            device bfloat *output [[buffer(3)]],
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
    uint spatial_count = args.height * args.width;
    uint elements = spatial_count * channels_per_group;
    threadgroup float reductions[256];
    float local = 0.0f;
    uint fast_channel = 0;
    uint fast_spatial = 0;
    uint fast_step = 0;
    size_t fast_source = 0;
    size_t fast_stride = 0;
    float fast_weight = 0.0f;
    float fast_bias = 0.0f;
    bool fast = (threadgroup_size.x % channels_per_group) == 0;
    if (fast) {
        uint local_channel = tid % channels_per_group;
        fast_channel = group_index * channels_per_group + local_channel;
        fast_spatial = tid / channels_per_group;
        fast_step = threadgroup_size.x / channels_per_group;
        size_t plane_base = (size_t)temporal_plane * spatial_count *
                            args.channels + fast_channel;
        fast_stride = (size_t)fast_step * args.channels;
        fast_source = plane_base + (size_t)fast_spatial * args.channels;
        fast_weight = float(weight[fast_channel]);
        fast_bias = float(bias[fast_channel]);
        for (uint spatial = fast_spatial; spatial < spatial_count;
             spatial += fast_step) {
            local += float(input[fast_source]);
            fast_source += fast_stride;
        }
    } else {
        for (uint index = tid; index < elements; index += threadgroup_size.x) {
            uint spatial = index / channels_per_group;
            uint channel = group_index * channels_per_group +
                           index % channels_per_group;
            size_t source = ((size_t)temporal_plane * args.height * args.width +
                             spatial) * args.channels + channel;
            local += float(input[source]);
        }
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = reductions[0] / float(elements);
    local = 0.0f;
    if (fast) {
        size_t source = (size_t)temporal_plane * spatial_count * args.channels +
                        (size_t)fast_spatial * args.channels + fast_channel;
        for (uint spatial = fast_spatial; spatial < spatial_count;
             spatial += fast_step) {
            float centered = float(input[source]) - mean;
            local = fma(centered, centered, local);
            source += fast_stride;
        }
    } else {
        for (uint index = tid; index < elements; index += threadgroup_size.x) {
            uint spatial = index / channels_per_group;
            uint channel = group_index * channels_per_group +
                           index % channels_per_group;
            size_t source = ((size_t)temporal_plane * args.height * args.width +
                             spatial) * args.channels + channel;
            float centered = float(input[source]) - mean;
            local = fma(centered, centered, local);
        }
    }
    reductions[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threadgroup_size.x / 2; stride; stride >>= 1) {
        if (tid < stride) reductions[tid] += reductions[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse = rsqrt(reductions[0] / float(elements) + args.epsilon);
    if (fast) {
        size_t source = (size_t)temporal_plane * spatial_count * args.channels +
                        (size_t)fast_spatial * args.channels + fast_channel;
        for (uint spatial = fast_spatial; spatial < spatial_count;
             spatial += fast_step) {
            float value = (float(input[source]) - mean) * inverse *
                              fast_weight + fast_bias;
            output[source] = bfloat(value / (1.0f + exp(-value)));
            source += fast_stride;
        }
    } else {
        for (uint index = tid; index < elements; index += threadgroup_size.x) {
            uint spatial = index / channels_per_group;
            uint channel = group_index * channels_per_group +
                           index % channels_per_group;
            size_t destination =
                ((size_t)temporal_plane * args.height * args.width + spatial) *
                args.channels + channel;
            float value = (float(input[destination]) - mean) * inverse *
                              float(weight[channel]) +
                          float(bias[channel]);
            output[destination] =
                bfloat(value / (1.0f + exp(-value)));
        }
    }
}
