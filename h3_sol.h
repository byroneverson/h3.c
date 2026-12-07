#ifndef H3_SOL_H
#define H3_SOL_H

/* Sol-Attn, a training-free block-sparse attention for video diffusion
 * (arXiv 2607.24027), ported from mmh3's dit/sparse.rs: the packed sequence
 * is cut into uniform blocks of H3_SOL_BLOCK tokens; each query block attends
 * a routed subset of key blocks token by token, and every other key block
 * contributes one pooled term (its mean key scored against the query block's
 * mean query, weighted by its length and carrying its summed values), so the
 * softmax still covers the whole sequence. A key block is routed when its
 * pooled score clears tau standard deviations of the query block's pooled
 * score distribution; the diagonal blocks, the conditioning prefix and the
 * dense query rows are always routed. Unlike Veda there is no predictor:
 * routing is computed from the queries and keys themselves, per block. */

#include <stddef.h>
#include <stdint.h>

#include "h3_host.h"

#ifdef __cplusplus
extern "C" {
#endif

#define H3_SOL_BLOCK 64
/* The most blocks a routing kernel scores in threadgroup memory. */
#define H3_SOL_MAX_TILES 4096

/* Block ranges that are always exact, from the layout's segments: every
 * query attends the blocks of the conditioning prefix (everything before the
 * video segment) token by token, and the query blocks holding audio rows run
 * dense. Mirrors mmh3's SparseSinks::for_layout. */
typedef struct {
    size_t key_start;   /* [key_start, key_stop) key blocks: always routed */
    size_t key_stop;
    size_t query_start; /* [query_start, query_stop) query blocks: dense */
    size_t query_stop;
} h3_sol_sinks;

/* The packed sequence cut into blocks of H3_SOL_BLOCK, with its sinks.
 * Owned by the caller. */
typedef struct {
    size_t *starts;   /* [blocks] */
    size_t *lengths;  /* [blocks]: at most H3_SOL_BLOCK */
    size_t tokens;
    size_t blocks;
    h3_sol_sinks sinks;
} h3_sol_plan;

int h3_sol_plan_build(const h3_layout *layout, h3_sol_plan *out,
                      char *error, size_t error_size);
void h3_sol_plan_free(h3_sol_plan *plan);

/* Whether step `step` of `steps` runs sparse: the first
 * ceil-free cutoff is start_fraction * steps, as mmh3's SparseAttention
 * applies_to_step decides it in float. */
int h3_sol_applies_to_step(int step, int steps, float start_fraction);

/* ------------------------------------------------------------------ */
/* CPU reference                                                       */

/* Sol-Attn over [tokens, heads, dim] query, key and value in packed order,
 * computed densely in double: per head the blocks pool their mean queries,
 * centered mean keys and summed values, each query block routes the key
 * blocks whose pooled score clears tau standard deviations of its pooled
 * score spread (plus the sinks and its neighboring blocks), and attends the
 * routed blocks token by token with one pooled tail term per dropped block.
 * Returns the output and the fraction of (head, query block, key block)
 * triples routed exactly. Owned by the caller. */
typedef struct {
    float *output; /* [tokens * heads * dim] */
    double routed;
} h3_sol_reference_result;

int h3_sol_reference(const float *query, const float *key,
                     const float *value, size_t tokens, uint32_t heads,
                     uint32_t dim, float tau, float scale,
                     const h3_sol_sinks *sinks,
                     h3_sol_reference_result *out, char *error,
                     size_t error_size);
void h3_sol_reference_result_free(h3_sol_reference_result *result);

#ifdef __cplusplus
}
#endif

#endif /* H3_SOL_H */