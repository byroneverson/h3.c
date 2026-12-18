struct patchify_params {
    uint p_w;    // w / 2
    uint f2_hw;  // h * p_w
    uint f2_thw; // t * f2_hw
    uint f4_nc;  // p_hw * (token_size / 4)
};

kernel void h3_patchify_f32(device const float2* input [[buffer(0)]],
                            device float4* output [[buffer(1)]],
                            constant patchify_params& params [[buffer(2)]],
                            uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.p_w) return;
    // Extract t and c from the merged z grid layer
    const uint H3_VIDEO_CHANNELS = 24;
    uint t = gid.z / H3_VIDEO_CHANNELS;
    uint c = gid.z - (t * H3_VIDEO_CHANNELS);
    // Source: [C, T, H, W] (Coalesced sequential reads)
    // Input with float two steps through input with shape [2, 1] unlike p_w and p_h which expect [2, 2]
    uint input_offset = c * params.f2_thw
                      + t * params.f2_hw
                      + (gid.y << 1) * params.p_w
                      + gid.x;
    float4 patch_pixels;
    patch_pixels.xy = input[input_offset];              // Read row dy=0 (dx=0, dx=1)
    patch_pixels.zw = input[input_offset + params.p_w]; // Read row dy=1 (dx=0, dx=1)
    // Compute destination: [T, tokens, features] ([T, tokens, C, dy, dx])
    const uint H3_VIDEO_TOKEN_SIZE_F4 = 24; // (96 / 4)
    uint n = gid.y * params.p_w + gid.x; // Token index
    uint output_offset = t * params.f4_nc
                       + n * H3_VIDEO_TOKEN_SIZE_F4
                       + c;
    // Map input to output
    output[output_offset] = patch_pixels;
}

kernel void h3_unpatchify_f32(device const float4* input [[buffer(0)]],
                              device float2* output [[buffer(1)]],
                              constant patchify_params& params [[buffer(2)]],
                              uint3 pid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint H3_VIDEO_TOKEN_SIZE_F4 = 24; // (96 / 4)
    uint p_x = pid.x; // / H3_VIDEO_TOKEN_SIZE_F4;
    uint p_y = pid.y;
    uint t = pid.z;
    uint c = tid;
    uint n = p_y * params.p_w + p_x; // Token index
    // Source: [T, Tokens, Features] ([T, tokens, C, dy, dx])
    uint input_offset  = t * (params.f4_nc)
                       + n * H3_VIDEO_TOKEN_SIZE_F4
                       + tid;
    float4 patch_pixels = input[input_offset];
    // Compute destination: [C, T, H, W]
    // output_offset = c * (T * H * W) + t * (H * W) + target_y * W + target_x
    uint output_offset = c * params.f2_thw
                       + t * params.f2_hw
                       + (p_y << 1) * params.p_w
                       + p_x;
    // Map input to output
    output[output_offset] = patch_pixels.xy;              // Write row dy=0 (dx=0, dx=1)
    output[output_offset + params.p_w] = patch_pixels.zw; // Write row dy=1 (dx=0, dx=1)
}

kernel void h3_pack_audio_f32(device const float* input [[buffer(0)]],
                              device float* output [[buffer(1)]],
                              constant uint& t [[buffer(2)]],
                              uint3 gid [[thread_position_in_grid]]) {
    const uint H3_AUDIO_CHANNELS = 32;
    const uint H3_AUDIO_STREAMS = 2;
    if (gid.x >= t) return;
    // [Channel, Stream, Time]
    uint input_offset = (gid.z * t * H3_AUDIO_STREAMS)
                      + (gid.y * t)
                      + gid.x;
    // [Stream, Time, Channel]
    uint output_offset = (gid.y * H3_AUDIO_CHANNELS * t)
                       + (gid.x * H3_AUDIO_CHANNELS)
                       + gid.z;
    // Map input to output
    output[output_offset] = input[input_offset];
}

kernel void h3_unpack_audio_f32(device const float* input [[buffer(0)]],
                                device float* output [[buffer(1)]],
                                constant uint& t [[buffer(2)]],
                                uint3 gid [[thread_position_in_grid]]) {
    const uint H3_AUDIO_CHANNELS = 32;
    const uint H3_AUDIO_STREAMS = 2;
    // [Stream, Time, Channel]
    uint input_offset = gid.z * t * H3_AUDIO_CHANNELS
                      + gid.y * H3_AUDIO_CHANNELS
                      + gid.x;
    // [Channel, Stream, Time]
    uint output_offset = gid.x * t * H3_AUDIO_STREAMS
                       + gid.z * t
                       + gid.y;
    // Map input to output
    output[output_offset] = input[input_offset];
}


kernel void h3_transpose_f32(device const float *input [[buffer(0)]],
                             device float *output [[buffer(1)]],
                             constant uint &rows [[buffer(2)]],
                             constant uint &cols [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= rows || col >= cols) return;
    output[col * rows + row] = input[row * cols + col];
}

