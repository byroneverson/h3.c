#ifdef H3_METAL_HAS_TENSOR
/*
 * h3_attention_sparse_128 on the matrix units, after mmh3's
 * mpp_sparse_attention_128 (arXiv 2605.30325 port): each SIMD group owns
 * 16 query rows of a query tile of at most 64 and keeps their scores,
 * softmax and output in its registers as 16 x 16 fragments of the matrix
 * units' cooperative tensors, so no threadgroup memory or barrier is needed
 * beyond the mem_none lockstep below. A threadgroup of four SIMD groups
 * takes one (head, query tile). Products take FP16 queries, keys and values
 * with FP32 accumulation; the scores stay FP32 into the product with the
 * values. The scores are in log2 units.
 *
 * h3c enables TensorOps only on M5 GPUs with the Neural Accelerators, so
 * the fragment layout is the plain one (mmh3's FRAGMENT_PAIRS = 0): a lane
 * holds rows r and r + 8 and columns c to c + 3 of a fragment, and the lanes
 * that hold a row differ in bits 0 and 3. The Veda path has no Sol-Attn
 * tails, no key centering and no gate, which drops mmh3's offset, seen and
 * tail machinery; every key a route holds takes part.
 *
 * q, k and v are the gathered FP16 copies, [token, head, 128] per head
 * group; o is the FP32 attended output in the same order. p: tiles (the
 * 64-row halves), heads (the group's members), the scale in log2 units.
 */
constant constexpr uint H3_VEDA_FRAGMENT = 16,
                      H3_VEDA_ATTENTION_KEYS = 32;

using h3_veda_fragment_half = vec<half, 8>;
using h3_veda_fragment_float = vec<float, 8>;

/* The column c and first row r of a lane's elements in a fragment. */
inline short2 h3_veda_fragment_coord(ushort lane) {
    const short row = (short)(((lane & 16) >> 2) | ((lane >> 1) & 3));
    return short2{(short)((lane & 1) * 4 + ((lane >> 3) & 1) * 8), row};
}

/* A fragment of `src`, rows `stride` apart: with CHECK, only its first
 * `rows` rows and `depth` columns are read and the rest are zero; a whole
 * block skips the checks, which slow the attention down markedly. A lane's
 * columns are offsets from one address, so the consecutive ones are read
 * together. */
template <bool CHECK, typename U, typename T>
vec<U, 8> h3_veda_load_block(device const T *src, int stride, int rows,
                             int depth, short2 at) {
    vec<U, 8> out;
#pragma unroll
    for (short i = 0; i < 2; ++i) {
        const int r = at.y + i * 8;
#pragma unroll
        for (short j = 0; j < 4; ++j) {
            const bool inside = !CHECK || (r < rows && at.x + j < depth);
            out[i * 4 + j] =
                inside ? U(src[r * stride + at.x + j]) : U(0);
        }
    }
    return out;
}

/* h3_veda_load_block of all of a fragment's columns. */
template <bool CHECK, typename T = half>
vec<T, 8> h3_veda_load_fragment(device const T *src, int stride, int rows,
                                short2 at) {
    return h3_veda_load_block<CHECK, T, T>(src, stride, rows,
                                           (int)H3_VEDA_FRAGMENT, at);
}

/* Which fragment of a 16 x 32 tensor, and which of its elements, is the
 * tensor's element i. */
constexpr short h3_veda_fragment_of(short i) { return i >> 3; }
constexpr short h3_veda_element_of(short i) { return i & 7; }

/* c (16 x 32, two fragments) += a (16 x 16) . b (16 x 32, two fragments),
 * with b transposed when TRANSPOSE: then its fragments are its rows 0 to 15
 * and 16 to 31 as stored. The references carry no address-space qualifier:
 * this toolchain will not deduce one against a struct member, and inside a
 * kernel it is the thread space either way. */
template <bool TRANSPOSE, typename A, typename B = half, typename C = float>
inline void h3_veda_multiply_fragments(vec<C, 8> &c0, vec<C, 8> &c1,
                                       vec<A, 8> const &a,
                                       vec<B, 8> const &b0,
                                       vec<B, 8> const &b1) {
    constexpr auto desc = matmul2d_descriptor(
        (int)H3_VEDA_FRAGMENT, (int)(2 * H3_VEDA_FRAGMENT),
        (int)H3_VEDA_FRAGMENT, false, TRANSPOSE, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<A, B, C>();
    auto right = op.template get_right_input_cooperative_tensor<A, B, C>();
    auto out = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(left)>,
        remove_addrspace_t<decltype(right)>, C>();
#pragma unroll
    for (short i = 0; i < 8; ++i)
        left[i] = a[i];
#pragma unroll
    for (short i = 0; i < 16; ++i) {
        const short e = h3_veda_element_of(i);
        right[i] = h3_veda_fragment_of(i) ? b1[e] : b0[e];
        out[i] = h3_veda_fragment_of(i) ? c1[e] : c0[e];
    }
    op.run(left, right, out);
#pragma unroll
    for (short i = 0; i < 16; ++i) {
        if (h3_veda_fragment_of(i))
            c1[h3_veda_element_of(i)] = out[i];
        else
            c0[h3_veda_element_of(i)] = out[i];
    }
}

/* The running softmax of a SIMD group's 16 query rows over the keys seen
 * so far: its output before the division, and each of the lane's two rows'
 * reference and total. */
struct h3_veda_attention_state {
    h3_veda_fragment_float out[H3_SPARSE_HEAD / H3_VEDA_FRAGMENT];
    float reference[2], total[2];

    h3_veda_attention_state() {
        reference[0] = -INFINITY;
        reference[1] = -INFINITY;
        total[0] = 0;
        total[1] = 0;
#pragma unroll
        for (uint f = 0; f < H3_SPARSE_HEAD / H3_VEDA_FRAGMENT; ++f)
            out[f] = 0;
    }

    /* Takes in a block of up to H3_VEDA_ATTENTION_KEYS keys, which
     * `queries` and `keys` score against the group's rows, `rows` of them
     * real. `values` point at the block's first, rows `stride` apart, and
     * `length` of them are real. */
    template <bool CHECK>
    void attend(device const half *queries, int stride,
                device const half *keys, int rows,
                device const half *values, int length, float scale_log2,
                short2 at) {
        constexpr uint PARTS = H3_SPARSE_HEAD / H3_VEDA_FRAGMENT;
        /* The SIMD groups take each block together, so that its keys and
         * values are read into the cache once for all four. */
        threadgroup_barrier(mem_flags::mem_none);
        h3_veda_fragment_float s[2] = {0, 0};
#pragma unroll
        for (uint part = 0; part < PARTS; ++part) {
            const h3_veda_fragment_half a = h3_veda_load_fragment<CHECK>(
                queries + part * H3_VEDA_FRAGMENT, stride, rows, at);
            const h3_veda_fragment_half b0 = h3_veda_load_fragment<CHECK>(
                keys + part * H3_VEDA_FRAGMENT, stride, length, at);
            const h3_veda_fragment_half b1 = h3_veda_load_fragment<CHECK>(
                keys + H3_VEDA_FRAGMENT * stride +
                    part * H3_VEDA_FRAGMENT,
                stride, length - (int)H3_VEDA_FRAGMENT, at);
            h3_veda_multiply_fragments<true>(s[0], s[1], a, b0, b1);
        }

        float maximum[2];
#pragma unroll
        for (uint i = 0; i < 2; ++i) {
            maximum[i] = reference[i];
#pragma unroll
            for (uint f = 0; f < 2; ++f) {
#pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const int key =
                        (int)(f * H3_VEDA_FRAGMENT + at.x + j);
                    const float x =
                        key < length ? s[f][i * 4 + j] * scale_log2
                                     : -INFINITY;
                    s[f][i * 4 + j] = x;
                    maximum[i] = max(maximum[i], x);
                }
            }
            maximum[i] = max(maximum[i], simd_shuffle_xor(maximum[i], 1));
            maximum[i] = max(maximum[i], simd_shuffle_xor(maximum[i], 8));
        }
#pragma unroll
        for (uint i = 0; i < 2; ++i) {
            /* A row with no key seen yet takes nothing from this block. */
            const float shift =
                maximum[i] == -INFINITY ? 0.0f : maximum[i];
            const float correction =
                reference[i] == -INFINITY ? 0.0f
                                          : exp2(reference[i] - shift);
            float sum = 0;
#pragma unroll
            for (uint f = 0; f < 2; ++f) {
#pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const float x = exp2(s[f][i * 4 + j] - shift);
                    s[f][i * 4 + j] = x;
                    sum += x;
                }
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);
            total[i] = total[i] * correction + sum;
            reference[i] = maximum[i];
#pragma unroll
            for (uint f = 0; f < PARTS; ++f)
#pragma unroll
                for (uint j = 0; j < 4; ++j)
                    out[f][i * 4 + j] *= correction;
        }

#pragma unroll
        for (uint part = 0; part < PARTS; part += 2) {
#pragma unroll
            for (uint half_block = 0; half_block < 2; ++half_block) {
                device const half *rows_of =
                    values + half_block * H3_VEDA_FRAGMENT * stride;
                const int left =
                    length - (int)(half_block * H3_VEDA_FRAGMENT);
                const h3_veda_fragment_half b0 = h3_veda_load_fragment<CHECK>(
                    rows_of + part * H3_VEDA_FRAGMENT, stride, left, at);
                const h3_veda_fragment_half b1 = h3_veda_load_fragment<CHECK>(
                    rows_of + (part + 1) * H3_VEDA_FRAGMENT, stride, left,
                    at);
                h3_veda_multiply_fragments<false>(out[part], out[part + 1],
                                                  s[half_block], b0, b1);
            }
        }
    }
};

[[kernel]] void h3_attention_sparse_128_mpp(
    device const half *q [[buffer(0)]], device const half *k [[buffer(1)]],
    device const half *v [[buffer(2)]], device float *o [[buffer(3)]],
    device const uint *starts [[buffer(4)]],
    device const uint *lengths [[buffer(5)]],
    device const ushort *routes [[buffer(6)]],
    device const uint *counts [[buffer(7)]], constant uint *p [[buffer(8)]],
    uint g [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint tiles = p[0], heads = p[1];
    const float scale_log2 = as_type<float>(p[2]);
    const uint tile = g % tiles, head = g / tiles;
    const int first = (int)starts[tile] + (int)simd * (int)H3_VEDA_FRAGMENT;
    const int mine = (int)lengths[tile] -
                     (int)simd * (int)H3_VEDA_FRAGMENT;
    const short2 at = h3_veda_fragment_coord((ushort)lane);
    const int stride = (int)heads * H3_SPARSE_HEAD;
    device const half *queries =
        q + ((uint)first * heads + head) * H3_SPARSE_HEAD;

    h3_veda_attention_state state;
    device const ushort *route = routes + (size_t)g * tiles;
    for (uint entry = 0; entry < counts[g]; ++entry) {
        const uint base = starts[route[entry]],
                   rows = lengths[route[entry]];
        for (uint block = 0; block < rows;
             block += H3_VEDA_ATTENTION_KEYS) {
            device const half *keys =
                k + ((base + block) * heads + head) * H3_SPARSE_HEAD;
            device const half *values =
                v + ((base + block) * heads + head) * H3_SPARSE_HEAD;
            const int length =
                (int)min((uint)H3_VEDA_ATTENTION_KEYS, rows - block);
            if (length == (int)H3_VEDA_ATTENTION_KEYS &&
                mine >= (int)H3_VEDA_FRAGMENT)
                state.attend<false>(queries, stride, keys, mine, values,
                                    length, scale_log2, at);
            else
                state.attend<true>(queries, stride, keys, mine, values,
                                   length, scale_log2, at);
        }
    }

#pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const int r = at.y + (int)i * 8;
        if (r >= mine)
            continue;
#pragma unroll
        for (uint f = 0; f < H3_SPARSE_HEAD / H3_VEDA_FRAGMENT; ++f)
#pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint d = f * H3_VEDA_FRAGMENT + at.x + j;
                o[((uint)first + r) * heads * H3_SPARSE_HEAD +
                  head * H3_SPARSE_HEAD + d] =
                    state.out[f][i * 4 + j] / state.total[i];
            }
    }
}
#endif
