#include "h3_sol.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int h3_sol_plan_build(const h3_layout *layout, h3_sol_plan *out,
                      char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!layout || !out) {
        if (error && error_size)
            snprintf(error, error_size, "no layout to cut into blocks");
        return 0;
    }
    const h3_segment *video = NULL;
    size_t audio_start = 0;
    int have_audio = 0;
    for (size_t index = 0; index < layout->segment_count; index++) {
        const h3_segment *segment = &layout->segments[index];
        if (segment->kind == H3_SEG_VIDEO) video = segment;
        if ((segment->kind == H3_SEG_AUDIO ||
             segment->kind == H3_SEG_REF_AUDIO) &&
            !have_audio) {
            audio_start = segment->start;
            have_audio = 1;
        }
    }
    if (!video || video->start == 0) {
        if (error && error_size)
            snprintf(error, error_size,
                     "the packed layout has no video segment to route "
                     "Sol-Attn over");
        return 0;
    }
    size_t tokens = layout->seq_len;
    size_t blocks = (tokens + H3_SOL_BLOCK - 1) / H3_SOL_BLOCK;
    if (blocks == 0 || blocks > H3_SOL_MAX_TILES) {
        if (error && error_size)
            snprintf(error, error_size,
                     "Sol-Attn takes up to %d blocks of %d tokens, the %zu "
                     "token sequence needs %zu",
                     H3_SOL_MAX_TILES, H3_SOL_BLOCK, tokens, blocks);
        return 0;
    }
    out->starts = malloc(blocks * sizeof(*out->starts));
    out->lengths = malloc(blocks * sizeof(*out->lengths));
    if (!out->starts || !out->lengths) {
        free(out->starts);
        free(out->lengths);
        out->starts = NULL;
        out->lengths = NULL;
        if (error && error_size) snprintf(error, error_size, "out of memory");
        return 0;
    }
    for (size_t block = 0; block < blocks; block++) {
        out->starts[block] = block * H3_SOL_BLOCK;
        size_t length = tokens - block * H3_SOL_BLOCK;
        out->lengths[block] = length < H3_SOL_BLOCK ? length : H3_SOL_BLOCK;
    }
    out->tokens = tokens;
    out->blocks = blocks;
    /* The conditioning prefix is every block the video start touches; the
     * dense query rows run from the block holding the first audio rows to
     * its end, as mmh3 places them on the layout's audio segment. */
    out->sinks.key_start = 0;
    out->sinks.key_stop = (video->start + H3_SOL_BLOCK - 1) / H3_SOL_BLOCK;
    out->sinks.query_start =
        have_audio ? audio_start / H3_SOL_BLOCK : out->sinks.key_stop;
    out->sinks.query_stop = out->sinks.key_stop;
    return 1;
}

void h3_sol_plan_free(h3_sol_plan *plan) {
    if (!plan) return;
    free(plan->starts);
    free(plan->lengths);
    memset(plan, 0, sizeof(*plan));
}

int h3_sol_applies_to_step(int step, int steps, float start_fraction) {
    return (float)step >= start_fraction * (float)steps;
}

/* ------------------------------------------------------------------ */
/* CPU reference                                                       */

/* The rows of block `block` of a `tokens`-long sequence. */
static size_t sol_block_rows(size_t tokens, size_t block) {
    size_t rows = tokens - block * H3_SOL_BLOCK;
    return rows < H3_SOL_BLOCK ? rows : H3_SOL_BLOCK;
}

int h3_sol_reference(const float *query, const float *key,
                     const float *value, size_t tokens, uint32_t heads,
                     uint32_t dim, float tau, float scale,
                     const h3_sol_sinks *sinks,
                     h3_sol_reference_result *out, char *error,
                     size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!query || !key || !value || !out || !sinks || tokens == 0 ||
        heads == 0 || dim == 0 || !(tau >= 0.0f) || !(scale > 0.0f)) {
        if (error && error_size)
            snprintf(error, error_size, "invalid Sol-Attn reference inputs");
        return 0;
    }
    size_t blocks = (tokens + H3_SOL_BLOCK - 1) / H3_SOL_BLOCK;
    memset(out, 0, sizeof(*out));
    out->output = calloc(tokens * heads * dim, sizeof(*out->output));
    double *centroids = calloc(blocks * dim, sizeof(*centroids));
    double *block_keys = calloc(blocks * dim, sizeof(*block_keys));
    double *value_sums = calloc(blocks * dim, sizeof(*value_sums));
    double *key_mean = calloc(dim, sizeof(*key_mean));
    double *key_variance = calloc(dim, sizeof(*key_variance));
    double *pooled = calloc(blocks, sizeof(*pooled));
    char *exact = calloc(blocks, sizeof(*exact));
    double *row = calloc(dim, sizeof(*row));
    double *numerator = calloc(dim, sizeof(*numerator));
    if (!out->output || !centroids || !block_keys || !value_sums ||
        !key_mean || !key_variance || !pooled || !exact || !row ||
        !numerator) {
        free(centroids);
        free(block_keys);
        free(value_sums);
        free(key_mean);
        free(key_variance);
        free(pooled);
        free(exact);
        free(row);
        free(numerator);
        h3_sol_reference_result_free(out);
        if (error && error_size) snprintf(error, error_size, "out of memory");
        return 0;
    }
    const double log2_scale = (double)scale * 1.4426950408889634;
    for (uint32_t head = 0; head < heads; head++) {
        /* Block means of the queries and keys and block sums of the values,
         * then the keys centered per head with their variance. */
        for (size_t block = 0; block < blocks; block++) {
            size_t start = block * H3_SOL_BLOCK;
            size_t rows = sol_block_rows(tokens, block);
            double divisor = (double)rows;
            for (uint32_t index = 0; index < dim; index++) {
                double query_sum = 0.0, key_sum = 0.0, value_sum = 0.0;
                for (size_t r = 0; r < rows; r++) {
                    size_t at = ((start + r) * heads + head) * dim + index;
                    query_sum += (double)query[at];
                    key_sum += (double)key[at];
                    value_sum += (double)value[at];
                }
                centroids[block * dim + index] = query_sum / divisor;
                block_keys[block * dim + index] = key_sum / divisor;
                value_sums[block * dim + index] = value_sum;
            }
        }
        for (uint32_t index = 0; index < dim; index++) {
            double mean = 0.0;
            for (size_t block = 0; block < blocks; block++)
                mean += block_keys[block * dim + index];
            mean /= (double)blocks;
            key_mean[index] = mean;
            double squares = 0.0;
            for (size_t block = 0; block < blocks; block++) {
                double centered = block_keys[block * dim + index] - mean;
                block_keys[block * dim + index] = centered;
                squares += centered * centered;
            }
            key_variance[index] = squares / (double)blocks;
        }
        for (size_t query_block = 0; query_block < blocks; query_block++) {
            const double *centroid = centroids + query_block * dim;
            double spread = 0.0;
            for (uint32_t index = 0; index < dim; index++)
                spread += centroid[index] * centroid[index] *
                          key_variance[index];
            double threshold =
                (double)tau * sqrt(spread * log2_scale * log2_scale + 1e-6);
            size_t routed = 0;
            for (size_t key_block = 0; key_block < blocks; key_block++) {
                double score = 0.0;
                for (uint32_t index = 0; index < dim; index++)
                    score += centroid[index] *
                             block_keys[key_block * dim + index];
                score *= log2_scale;
                pooled[key_block] = score;
                size_t gap = query_block > key_block ? query_block - key_block
                                                     : key_block - query_block;
                int flag = score > threshold || gap <= 1 ||
                           (key_block >= sinks->key_start &&
                            key_block < sinks->key_stop) ||
                           (query_block >= sinks->query_start &&
                            query_block < sinks->query_stop);
                exact[key_block] = flag ? 1 : 0;
                routed += flag ? 1 : 0;
            }
            out->routed += (double)routed;
            size_t query_rows = sol_block_rows(tokens, query_block);
            for (size_t r = 0; r < query_rows; r++) {
                size_t token = query_block * H3_SOL_BLOCK + r;
                for (uint32_t index = 0; index < dim; index++)
                    row[index] =
                        (double)query[(token * heads + head) * dim + index];
                /* The maximum over the query's terms: the token scores of
                 * the routed blocks and the pooled scores of the dropped
                 * ones. Computed twice, identically, so the fold below sees
                 * the very scores the maximum came from. */
                double maximum = -INFINITY;
                for (size_t key_block = 0; key_block < blocks; key_block++) {
                    if (!exact[key_block]) {
                        if (pooled[key_block] > maximum)
                            maximum = pooled[key_block];
                        continue;
                    }
                    size_t rows = sol_block_rows(tokens, key_block);
                    for (size_t other = 0; other < rows; other++) {
                        size_t at =
                            ((key_block * H3_SOL_BLOCK + other) * heads +
                             head) *
                            dim;
                        double score = 0.0;
                        for (uint32_t index = 0; index < dim; index++)
                            score += row[index] *
                                     ((double)key[at + index] -
                                      key_mean[index]);
                        score *= log2_scale;
                        if (score > maximum) maximum = score;
                    }
                }
                for (uint32_t index = 0; index < dim; index++)
                    numerator[index] = 0.0;
                double denominator = 0.0;
                for (size_t key_block = 0; key_block < blocks; key_block++) {
                    if (!exact[key_block]) {
                        double probability =
                            exp2(pooled[key_block] - maximum);
                        denominator +=
                            probability * (double)sol_block_rows(tokens,
                                                                 key_block);
                        for (uint32_t index = 0; index < dim; index++)
                            numerator[index] +=
                                probability *
                                value_sums[key_block * dim + index];
                        continue;
                    }
                    size_t rows = sol_block_rows(tokens, key_block);
                    for (size_t other = 0; other < rows; other++) {
                        size_t at =
                            ((key_block * H3_SOL_BLOCK + other) * heads +
                             head) *
                            dim;
                        double score = 0.0;
                        for (uint32_t index = 0; index < dim; index++)
                            score += row[index] *
                                     ((double)key[at + index] -
                                      key_mean[index]);
                        score *= log2_scale;
                        double probability = exp2(score - maximum);
                        denominator += probability;
                        for (uint32_t index = 0; index < dim; index++)
                            numerator[index] += probability *
                                                (double)value[at + index];
                    }
                }
                for (uint32_t index = 0; index < dim; index++)
                    out->output[(token * heads + head) * dim + index] =
                        (float)(numerator[index] / denominator);
            }
        }
    }
    out->routed /= (double)heads * (double)blocks * (double)blocks;
    free(centroids);
    free(block_keys);
    free(value_sums);
    free(key_mean);
    free(key_variance);
    free(pooled);
    free(exact);
    free(row);
    free(numerator);
    return 1;
}

void h3_sol_reference_result_free(h3_sol_reference_result *result) {
    if (!result) return;
    free(result->output);
    memset(result, 0, sizeof(*result));
}