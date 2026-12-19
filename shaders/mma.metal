// =====================================================================
// Register-streaming simdgroup MMA dense linear, f16 and bf16 data.
// No threadgroup memory: per K block of 32 inputs every lane issues
// wide, simdgroup-contiguous loads (one 8-byte uint2 per activation
// row, one 16-byte uint4 per weight row, addresses from the MMA lane
// map) and feeds 4*FM*FN MMAs from them — 4x operand reuse. C^T
// formulation (A = weights, B = input^T), fp32 accumulation, fused
// bias, row-guarded store.
//
// f16 kernels (family 7+): half x half MMAs. On M1 Max this runs
// +41-43% over MPSGraph on the deep-K FC2 shape, ahead on every
// production shape including the f16 cliff shape, and deterministically
// (no kernel-selection cliff or slow pick); -2.3 to -2.6% behind
// MPSGraph on QKV/FC1.
//
// bf16-emu kernels (family 7-9): bf16 operands widen to fp32 by bit
// shift (exact), fp32 MMAs — the f32-widened route for families without
// a bf16 matrix unit. Same structure as the f16 pair; its family cap at
// 9 is where the native bf16 tiles (linear_tile.metal, family 9+) take
// over.
//
// Host gate (h3_gpu_linear): universal over rows and N since K7
// increment 8. K must still be a multiple of 32 (the register-stream
// K-block layout); K % 32 != 0 shapes keep the older fall-through.
// Row tails ride the align64 pad-scratch contract
// (h3_gpu_mma_padded_elements): the largest row any tile reads is
// fn_max + 8*(FM-1) + 1 = TileM - 1 past its base, inside the padded
// input. N tails clamp the weight-row pointers to the last valid row
// — what they feed reaches only outputs the store guard drops — and
// the store guard covers both args.rows and N.
// =====================================================================
#if defined(H3_GPU_FAMILY) && H3_GPU_FAMILY >= 7

// simdgroup_matrix lane -> element mapping: a lane's thread_elements()
// are M[fm][fn] and M[fm][fn + 1].
struct h3_mma_lane {
    ushort fm;
    ushort fn;
};

inline h3_mma_lane h3_mma_lane_map(uint lane) {
    const uint qid = lane >> 2;
    h3_mma_lane l;
    l.fm = ushort((qid & 4) | ((lane >> 1) & 3));
    l.fn = ushort(((qid & 2) << 1) | ((lane & 1) << 1));
    return l;
}

template <typename T>
inline thread vec<T, 2> &h3_sg_te(thread simdgroup_matrix<T, 8, 8> &m) {
    return reinterpret_cast<thread vec<T, 2> &>(m.thread_elements());
}

// One 8x8x8 MMA into a plain-register accumulator: c += a x b. The
// simdgroup_matrix objects exist only inside this call, so the
// persistent accumulator (float2) stays in registers.
template <typename T>
inline void h3_mma_acc(thread float2 &c, vec<T, 2> a, vec<T, 2> b) {
    simdgroup_matrix<T, 8, 8> A, B;
    simdgroup_matrix<float, 8, 8> C, D;
    h3_sg_te(A) = a;
    h3_sg_te(B) = b;
    h3_sg_te(C) = c;
    simdgroup_multiply_accumulate(D, A, B, C);
    c = h3_sg_te(D);
}

#endif /* H3_GPU_FAMILY >= 7 (shared MMA helpers) */

