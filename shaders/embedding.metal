struct embedding_args {
    uint tokens;
    uint vocab_size;
    uint width;
};

/* Native bfloat twin — family 9+ (docs/bf16-native.md, increment 3):
 * pure gather — the copy paths are word-identical; only the buffer
 * types change (bfloat storage, no conversion). */
kernel void h3_embedding_bf16(device const bfloat *weight [[buffer(0)]],
                              device const uint *token_ids [[buffer(1)]],
                              device bfloat *output [[buffer(2)]],
                              constant embedding_args &args [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint token = gid.y;
    if (token >= args.tokens || column >= args.width) return;
    uint identifier = token_ids[token];
    output[token * args.width + column] = identifier < args.vocab_size ?
        weight[identifier * args.width + column] : bfloat(0);
}

/* bf16-emu sibling — families 7-8. */
kernel void h3_embedding_bf16_emu(device const ushort *weight [[buffer(0)]],
                              device const uint *token_ids [[buffer(1)]],
                              device ushort *output [[buffer(2)]],
                              constant embedding_args &args [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint column = gid.x;
    uint token = gid.y;
    if (token >= args.tokens || column >= args.width) return;
    uint identifier = token_ids[token];
    output[token * args.width + column] = identifier < args.vocab_size ?
        weight[identifier * args.width + column] : ushort(0);
}

