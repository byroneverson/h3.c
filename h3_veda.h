#ifndef H3_VEDA_H
#define H3_VEDA_H

/* Veda learned sparse attention for MiniMax-H3 (arXiv 2605.30325): the
 * distilled predictor bundle, its tile plans, and FP8 E4M3 projection
 * decoding. The bundle format ("miowtion-veda-predictor-v1") is the one the
 * released Veda-Sparse predictors ship; mmh3's dit/veda.rs is the reference
 * for these rules. */

#include <stddef.h>
#include <stdint.h>

#include "h3_host.h"

#ifdef __cplusplus
extern "C" {
#endif

#define H3_VEDA_TILE 128
#define H3_VEDA_BUNDLE_FORMAT "miowtion-veda-predictor-v1"
/* The released T2VA preview predictor; trained for 8-step Turbo LoRA. */
#define H3_VEDA_DEFAULT_PREDICTOR \
    "veda/minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors"
/* The fraction of video tiles the released predictor was trained to drop. */
#define H3_VEDA_DEFAULT_SPARSITY 0.9

/* A box of H3_VEDA_TILE tokens: (frames, patch rows, patch columns). */
typedef struct {
    uint16_t t;
    uint16_t h;
    uint16_t w;
} h3_veda_tile_shape;

/* Per-(layer, head) tile shapes for one target token grid. `head_shape`
 * holds layers * heads indices into `shapes`. */
typedef struct {
    char *name;
    uint32_t grid[3];
    h3_veda_tile_shape *shapes;
    size_t shape_count;
    uint32_t *head_shape;
    size_t head_shape_count;
    uint32_t layers;
    uint32_t heads;
} h3_veda_plan;

/* One layer's query or key projection: [heads, 3 * dim, dim] FP8 E4M3
 * values with one FP32 scale per head. */
typedef struct {
    uint8_t *fp8;
    float *scales;
} h3_veda_projection;

typedef struct {
    uint32_t layers;
    uint32_t heads;
    uint32_t head_dim;
    double keep_ratio;
    h3_veda_plan *plans;
    size_t plan_count;
    /* [layers][0] = query, [layers][1] = key projection. */
    h3_veda_projection (*projections)[2];
} h3_veda_predictor;

int h3_veda_open(const char *path, h3_veda_predictor **out,
                 char *error, size_t error_size);
void h3_veda_free(h3_veda_predictor *predictor);

/* Parses a tile shape written as "8x4x4"; succeeds only when the extents
 * are positive and their product is H3_VEDA_TILE. */
int h3_veda_tile_shape_parse(const char *text, h3_veda_tile_shape *shape);

/* The value of an FP8 E4M3 (fn) byte, which has no infinities. */
float h3_veda_fp8_e4m3_to_f32(uint8_t bits);

/* A projection weight as the predictor computes with it: the FP8 value
 * times its head's scale, rounded to BF16 like the predictor's math. */
float h3_veda_projection_weight(const h3_veda_projection *projection,
                                uint32_t dim, uint32_t head,
                                uint32_t row, uint32_t column);

/* ------------------------------------------------------------------ */
/* Tile plans and shapes                                               */

/* All power-of-two (t, h, w) shapes of H3_VEDA_TILE tokens, in the
 * predictor's sorted order. */
int h3_veda_all_shapes(h3_veda_tile_shape *out, size_t capacity);

/* The shape with the least padding on `grid` (Miowtion's rule for tiled
 * conditions); ties go to the most cubic, then the lexicographic first. */
h3_veda_tile_shape h3_veda_least_padding_shape(const uint32_t grid[3]);

/* Number of tiles the shape cuts `grid` into, counting boxes past its
 * edges. */
size_t h3_veda_shape_tiles(h3_veda_tile_shape shape, const uint32_t grid[3]);

/* A plan chosen for a target grid: the nearest aspect ratio, then the
 * nearest number of frames, then the least padding, among the predictor's
 * plans and their transposes. `exact` says whether the plan was searched on
 * exactly this grid; any other plan still tiles it, outside what the
 * predictor was trained on. The chosen plan is owned by the caller. */
typedef struct {
    h3_veda_plan plan;
    int exact;
} h3_veda_plan_choice;

int h3_veda_select_plan(const h3_veda_plan *plans, size_t plan_count,
                        const uint32_t grid[3], h3_veda_plan_choice *out,
                        char *error, size_t error_size);
void h3_veda_plan_choice_free(h3_veda_plan_choice *choice);

/* ------------------------------------------------------------------ */
/* Tiling of a packed sequence                                         */

/* The packed sequence cut into Veda's tiles for one tile shape: the video
 * spans (references when `tile_references`, then the target), then every
 * other row in sequence order in tiles of H3_VEDA_TILE. Owned by the
 * caller. */
typedef struct {
    size_t *order;        /* [tokens]: packed row of each tile position */
    size_t *tile_starts;  /* [tiles] */
    size_t *tile_lengths; /* [tiles]: at most H3_VEDA_TILE, possibly none */
    size_t tokens;
    size_t tiles;
    size_t video_tiles;    /* references then target */
    size_t reference_tiles;
    size_t reference_tokens;
    size_t target_tokens;
} h3_veda_tiling;

int h3_veda_tile(const h3_layout *layout, h3_veda_tile_shape shape,
                 int tile_references, h3_veda_tiling *out,
                 char *error, size_t error_size);
void h3_veda_tiling_free(h3_veda_tiling *tiling);
size_t h3_veda_tiling_tiles(const h3_veda_tiling *tiling);
size_t h3_veda_tiling_global_tiles(const h3_veda_tiling *tiling);

/* The (frames, patch rows, patch columns) grid of the packed layout's
 * video segment, or 0 when it is not one. */
int h3_veda_target_grid(const h3_layout *layout, uint32_t out[3]);

/* ------------------------------------------------------------------ */
/* Selection                                                           */

/* How many key tiles of a column block one video query tile keeps: `all`,
 * or `low`, plus one more for the query tiles the Bresenham pattern of
 * `fraction` picks. */
typedef struct {
    size_t start;
    size_t end;
    int all;
    size_t low;
    size_t high;
    double fraction;
} h3_veda_column_block;

typedef struct {
    h3_veda_column_block *blocks;
    size_t count;
} h3_veda_block_list;

/* The video key-tile column blocks of a tiling: the references when they
 * are tiled, then the target. */
int h3_veda_column_blocks(const h3_veda_tiling *tiling, double sparsity,
                          double reference_sparsity,
                          h3_veda_block_list *out,
                          char *error, size_t error_size);
void h3_veda_column_blocks_free(h3_veda_block_list *blocks);

/* Tiles video query tile `row` keeps in this block, at most; empty tiles
 * are never kept. */
size_t h3_veda_column_block_allowed(const h3_veda_column_block *block,
                                    size_t row);

/* The video key tiles video query tile `row` keeps from its `scores`
 * (one score per video tile), ascending; own tile always kept, ties go to
 * the lower tile. `kept` is owned by the caller. */
int h3_veda_select_video_tiles(const h3_veda_tiling *tiling,
                               const float *scores, size_t row,
                               const h3_veda_block_list *blocks,
                               size_t **kept, size_t *kept_count,
                               char *error, size_t error_size);

/* Every non-empty tile query tile `query` attends token by token,
 * ascending: the kept video tiles plus every global tile (and every tile,
 * for global query tiles). Owned by the caller. */
int h3_veda_attended_tiles(const h3_veda_tiling *tiling, size_t query,
                           const size_t *kept, size_t kept_count,
                           size_t **tiles, size_t *tile_count,
                           char *error, size_t error_size);

/* ------------------------------------------------------------------ */
/* CPU reference attention                                             */

/* Veda over [tokens, heads, dim] query, key and value in packed order for
 * one layer, computed in double except for the tile scores: the predictor
 * pools and projects per head, selects tiles, and attends token by token
 * over the kept tiles exactly. `head_shape` maps each head to an index
 * into `tilings` (one tiling per plan shape the layer uses). `projections`
 * are the layer's query and key projections. Returns the output and how
 * many video tiles the query tiles kept. Owned by the caller. */
typedef struct {
    float *output;   /* [tokens * heads * dim] */
    size_t kept_total;
} h3_veda_reference_result;

int h3_veda_reference(const float *query, const float *key,
                      const float *value, size_t tokens, uint32_t heads,
                      uint32_t dim, const uint32_t *head_shape,
                      const h3_veda_tiling *const *tilings,
                      size_t tilings_count,
                      const h3_veda_projection projections[2],
                      double sparsity, double reference_sparsity,
                      h3_veda_reference_result *out,
                      char *error, size_t error_size);
void h3_veda_reference_result_free(h3_veda_reference_result *result);

/* ------------------------------------------------------------------ */
/* GPU tables                                                          */

/* The GPU's view of one tiling, all words of one kind: the tile order,
 * the tiles of 128 and of 64 (the halves the attention runs on), and
 * each video query tile's kept counts for the reference block and the
 * generated block. Owned by the caller; feeds h3_gpu_veda_shape_upload.
 * The routes of a query tile are ushorts, so at most 32767 tiles of 64. */
typedef struct {
    uint32_t *order;         /* [tokens] */
    uint32_t *starts;        /* [tiles] */
    uint32_t *lengths;       /* [tiles] */
    uint32_t *small_starts;  /* [2 * tiles] */
    uint32_t *small_lengths; /* [2 * tiles] */
    uint32_t *allowed;       /* [2 * video_tiles] */
    size_t tokens;
    size_t tiles;
    size_t video_tiles;
    size_t reference_tiles;
} h3_veda_gpu_tables;

int h3_veda_gpu_tables_build(const h3_veda_tiling *tiling, double sparsity,
                             double reference_sparsity,
                             h3_veda_gpu_tables *out,
                             char *error, size_t error_size);
void h3_veda_gpu_tables_free(h3_veda_gpu_tables *tables);

#ifdef __cplusplus
}
#endif

#endif /* H3_VEDA_H */