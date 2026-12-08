#ifndef H3_WEIGHTS_H
#define H3_WEIGHTS_H

#include "h3_gpu.h"
#include "h3_safetensors.h"

#include <stddef.h>
#include <stdint.h>

#define H3_MAX_DIMS 8

typedef struct h3_weight_store h3_weight_store;

/* Open a weight store from a component directory of safetensors shards or a
 * single .safetensors file, without reading tensor payloads. */
h3_weight_store *h3_weight_store_open(const char *directory,
                                      char *error, size_t error_size);
void h3_weight_store_free(h3_weight_store *store);
size_t h3_weight_store_shards(const h3_weight_store *store);

const h3_st_tensor *h3_weight_find(const h3_weight_store *store,
                                   const char *name,
                                   const h3_st_header **header);

h3_gpu_dtype h3_weight_find_dtype(const h3_weight_store *store,
                             const char *name,
                             char *error, size_t error_size);

int h3_weight_find_shape(const h3_weight_store *store,
                                const char *name,
                                uint32_t *shape,
                                char *error, size_t error_size);

/* Validate an exact BF16 shape, allocate a shared Metal buffer, and read the
 * payload directly into that buffer with no intermediate host allocation. */
 h3_gpu_tensor *h3_weight_load(const h3_weight_store *store, h3_gpu *gpu,
                                    const char *name,
                                    char *error, size_t error_size);

h3_gpu_tensor *h3_weight_load_as(const h3_weight_store *store, h3_gpu *gpu,
                                   const char *name, h3_gpu_dtype dtype,
                                   char *error, size_t error_size);

h3_gpu_tensor *h3_weight_load_bf16_to_f16(const h3_weight_store *store, h3_gpu *gpu,
                                            const char *name,
                                            char *error, size_t error_size);

/* Load a base weight and merge every LoRA in loras[] into it. strengths is
 * a H3_MAX_LORAS-parallel array of application strengths (NULL = all 1.0);
 * a zero (or negative/NaN) strength skips that LoRA entirely — its tensors
 * are never loaded. */
h3_gpu_tensor *h3_weight_load_lora(const h3_weight_store *store, h3_weight_store **loras,
                                   const float *strengths,
                                   h3_gpu *gpu, const char *name,
                                   char *error, size_t error_size);

h3_gpu_tensor *h3_weight_load_lora_bf16_to_f16(const h3_weight_store *store, h3_weight_store **loras,
                                   const float *strengths,
                                   h3_gpu *gpu, const char *name,
                                   char *error, size_t error_size);

#endif
