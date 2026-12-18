// K7 increment 7: the LoRA weight merge — inout += scale * (lora_b @
// lora_a), in place. lora_b is [output_dim, rank], lora_a is [rank,
// input_dim], inout is the [output_dim, input_dim] base weight being
// merged into. One thread per output element: the rank-long dot product
// widens to f32, scales, and adds to the base in f32, rounding once on
// store (the graph rounded the matmul result to the storage dtype before
// scaling, so the kernel is strictly more accurate). K7 increment 7
// shipped the three same-dtype kernels; increment 10 removed MPSGraph
// from every linear function but kept the dormant cross-dtype graph,
// and increment 11 retired that graph too — the six cross-dtype
// kernels below (h3_lora_merge_<inout>_from_<lora>) load each operand
// in its own dtype and widen to f32, the same chain as the same-dtype
// kernels. The lora_a reads are coalesced across n and the lora_b row
// is a broadcast within a warp.
struct lora_merge_args {
    uint rank;       // K
    uint input_dim;  // N
    uint count;      // output_dim * input_dim
    float scale;     // the graph's quantized multiplier (scale_milli/1024)
};

#define H3_LORA_MERGE_KERNEL(NAME, TB, FB, TA, FA, TI, FI, STORE)             \
kernel void NAME(device const TB *lora_b [[buffer(0)]],                        \
                 device const TA *lora_a [[buffer(1)]],                        \
                 device TI *inout [[buffer(2)]],                               \
                 constant lora_merge_args &args [[buffer(3)]],                 \
                 uint gid [[thread_position_in_grid]]) {                      \
    if (gid >= args.count) return;                                            \
    const uint m = gid / args.input_dim;                                      \
    const uint n = gid % args.input_dim;                                      \
    const uint b_base = m * args.rank;                                        \
    float acc = 0.0f;                                                         \
    for (uint k = 0; k < args.rank; k++)                                      \
        acc += FB(lora_b[b_base + k]) *                                       \
               FA(lora_a[k * args.input_dim + n]);                            \
    inout[gid] = STORE(FI(inout[gid]) + acc * args.scale);                    \
}

H3_LORA_MERGE_KERNEL(h3_lora_merge_f32, float, float, float, float, float,
                     float, float)
/* Native bfloat instantiation — family 9+ (docs/bf16-native.md,
 * straggler sweep): hardware bfloat conversions via the type-name
 * functional casts; the rank-long dot product and the base update
 * stay f32, single rounding at the store. The cross-dtype variants
 * below keep their dtype-pair names (cast/conversion category). */
H3_LORA_MERGE_KERNEL(h3_lora_merge_bf16, bfloat, float, bfloat, float,
                     bfloat, float, bfloat)
/* bf16-emu sibling — families 7-8. */
H3_LORA_MERGE_KERNEL(h3_lora_merge_bf16_emu, ushort, h3_bf16_to_f32, ushort,
                     h3_bf16_to_f32, ushort, h3_bf16_to_f32, h3_f32_to_bf16)
H3_LORA_MERGE_KERNEL(h3_lora_merge_f16, half, float, half, float, half,
                     float, half)

/* K7 increment 11: the cross-dtype merges — lora_b/lora_a in their own
 * dtype, the base and result in the inout dtype. No caller exercises
 * these (every caller loads base + lora with the same dtype fn); they
 * exist so the retired MPSGraph's full dtype matrix has a custom-kernel
 * replacement. */
H3_LORA_MERGE_KERNEL(h3_lora_merge_f32_from_bf16, ushort, h3_bf16_to_f32,
                     ushort, h3_bf16_to_f32, float, float, float)
H3_LORA_MERGE_KERNEL(h3_lora_merge_f32_from_f16, half, float, half, float,
                     float, float, float)
H3_LORA_MERGE_KERNEL(h3_lora_merge_bf16_from_f32, float, float, float, float,
                     ushort, h3_bf16_to_f32, h3_f32_to_bf16)
H3_LORA_MERGE_KERNEL(h3_lora_merge_bf16_from_f16, half, float, half, float,
                     ushort, h3_bf16_to_f32, h3_f32_to_bf16)
H3_LORA_MERGE_KERNEL(h3_lora_merge_f16_from_f32, float, float, float, float,
                     half, float, half)
H3_LORA_MERGE_KERNEL(h3_lora_merge_f16_from_bf16, ushort, h3_bf16_to_f32,
                     ushort, h3_bf16_to_f32, half, float, half)

