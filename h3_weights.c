#include "h3_weights.h"
#include "h3_gpu.h"
#include "h3_host.h"

#include <dirent.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

struct h3_weight_store {
    h3_st_header *headers;
    size_t count;
};

static int dtype_to_gpu[] = {
    -1,
    -1,
    H3_GPU_I8,
    -1,
    -1,
    -1,
    H3_GPU_F16,
    H3_GPU_BF16,
    -1,
    H3_GPU_U32,
    H3_GPU_F32,
    -1,
    -1,
    -1,
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int safetensors_name(const char *name) {
    static const char suffix[] = ".safetensors";
    size_t length = strlen(name);
    return length > sizeof(suffix) - 1 &&
           strcmp(name + length - (sizeof(suffix) - 1), suffix) == 0;
}

static int compare_paths(const void *left, const void *right) {
    const char *const *a = left;
    const char *const *b = right;
    return strcmp(*a, *b);
}

static void free_paths(char **paths, size_t count) {
    if (!paths) return;
    for (size_t index = 0; index < count; index++) free(paths[index]);
    free(paths);
}

/* Build a store from a list of safetensors shard paths. Takes ownership of
 * the paths array (freed on every exit path). */
static h3_weight_store *h3_store_from_paths(char **paths, size_t count,
                                            char *error, size_t error_size) {
    qsort(paths, count, sizeof(*paths), compare_paths);
    h3_weight_store *store = calloc(1, sizeof(*store));
    if (!store) {
        fail(error, error_size, "out of memory creating weight store");
        free_paths(paths, count);
        return NULL;
    }
    store->headers = calloc(count, sizeof(*store->headers));
    if (!store->headers) {
        fail(error, error_size, "out of memory allocating weight headers");
        free(store);
        free_paths(paths, count);
        return NULL;
    }
    store->count = count;
    for (size_t index = 0; index < count; index++) {
        char detail[384];
        if (!h3_st_read_header(paths[index], &store->headers[index], detail,
                               sizeof(detail))) {
            fail(error, error_size, "%s", detail);
            free_paths(paths, count);
            h3_weight_store_free(store);
            return NULL;
        }
    }
    free_paths(paths, count);
    return store;
}

/* Open a weight store: either a directory of safetensors shards or a single
 * .safetensors file (the shape most released LoRAs ship in). */
h3_weight_store *h3_weight_store_open(const char *directory,
                                      char *error, size_t error_size) {
    if (!directory || !*directory) {
        fail(error, error_size, "weight directory is required");
        return NULL;
    }
    struct stat status;
    if (stat(directory, &status) == 0 && S_ISREG(status.st_mode) &&
        safetensors_name(directory)) {
        /* h3_store_from_paths frees the array itself, so it must be heap
         * allocated even for the single-shard case. */
        char **paths = malloc(sizeof(*paths));
        if (!paths) {
            fail(error, error_size, "out of memory allocating the shard list");
            return NULL;
        }
        paths[0] = strdup(directory);
        if (!paths[0]) {
            fail(error, error_size, "out of memory copying the shard path");
            free(paths);
            return NULL;
        }
        return h3_store_from_paths(paths, 1, error, error_size);
    }
    DIR *stream = opendir(directory);
    if (!stream) {
        fail(error, error_size, "cannot open weight directory: %s", directory);
        return NULL;
    }
    char **paths = NULL;
    size_t count = 0;
    size_t capacity = 0;
    struct dirent *entry;
    while ((entry = readdir(stream)) != NULL) {
        if (!safetensors_name(entry->d_name)) continue;
        if (count == capacity) {
            size_t next = capacity ? capacity * 2 : 8;
            char **grown = realloc(paths, next * sizeof(*grown));
            if (!grown) {
                fail(error, error_size, "out of memory listing weight shards");
                closedir(stream);
                free_paths(paths, count);
                return NULL;
            }
            paths = grown;
            capacity = next;
        }
        size_t length = strlen(directory) + strlen(entry->d_name) + 2;
        paths[count] = malloc(length);
        if (!paths[count]) {
            fail(error, error_size, "out of memory resolving a weight shard");
            closedir(stream);
            free_paths(paths, count);
            return NULL;
        }
        snprintf(paths[count], length, "%s/%s", directory, entry->d_name);
        count++;
    }
    closedir(stream);
    if (!count) {
        fail(error, error_size, "no safetensors shards in %s", directory);
        free(paths);
        return NULL;
    }
    return h3_store_from_paths(paths, count, error, error_size);
}

void h3_weight_store_free(h3_weight_store *store) {
    if (!store) return;
    for (size_t index = 0; index < store->count; index++) {
        h3_st_free_header(&store->headers[index]);
    }
    free(store->headers);
    free(store);
}

size_t h3_weight_store_shards(const h3_weight_store *store) {
    return store ? store->count : 0;
}

const h3_st_tensor *h3_weight_find(const h3_weight_store *store,
                                   const char *name,
                                   const h3_st_header **header) {
    if (header) *header = NULL;
    if (!store || !name) return NULL;
    for (size_t index = 0; index < store->count; index++) {
        const h3_st_tensor *tensor = h3_st_find(&store->headers[index], name);
        if (tensor) {
            if (header) *header = &store->headers[index];
            return tensor;
        }
    }
    return NULL;
}

h3_gpu_dtype h3_weight_find_dtype(const h3_weight_store *store,
                             const char *name,
                             char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *st_tensor = h3_weight_find(store, name, &header);
    if (!st_tensor) {
        fail(error, error_size, "required weight is absent: %s", name);
        return -1;
    }
    return dtype_to_gpu[st_tensor->dtype];
}

int h3_weight_find_shape(const h3_weight_store *store,
                                const char *name,
                                uint32_t *shape,
                                char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *st_tensor = h3_weight_find(store, name, &header);
    if (!st_tensor) {
        fail(error, error_size, "required weight is absent: %s", name);
        return 0;
    }
    for (int i = 0; i < H3_MAX_DIMS; i++) shape[i] = (uint32_t)st_tensor->shape[i];
    return 1;
}

h3_gpu_tensor *h3_weight_load(const h3_weight_store *store, h3_gpu *gpu,
                                  const char *name,
                                  char *error, size_t error_size) {
    const int max_dims = 8;
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &header);
    if (!tensor) {
        fail(error, error_size, "required weight is absent: %s", name);
        return NULL;
    }
    uint64_t elements = 1;
    for (int dim = 0; dim < max_dims; dim++) {
        if (tensor->shape[dim] == 0) break;
        elements *= tensor->shape[dim];
    }
    if (elements > SIZE_MAX) {
        fail(error, error_size, "weight %s is too large", name);
        return NULL;
    }
    int dtype_gpu = dtype_to_gpu[tensor->dtype];
    if (dtype_gpu < 0) {
        fail(error, error_size, "cannot load %s: dtype not implemented", name);
        return NULL;
    }
    h3_gpu_tensor *result = h3_gpu_tensor_load_file(gpu, header->path, tensor->file_offset, dtype_gpu, (size_t)elements);
    if (!result) {
        fail(error, error_size, "cannot load %s: %s", name, h3_gpu_error(gpu));
    }
    return result;
}

h3_gpu_tensor *h3_weight_load_as(const h3_weight_store *store, h3_gpu *gpu,
                                   const char *name, h3_gpu_dtype dtype,
                                   char *error, size_t error_size) {
    h3_gpu_tensor *tensor = h3_weight_load(store, gpu, name, error, error_size);
    if (!tensor) return NULL;
    size_t elements = h3_gpu_tensor_elements(tensor);
    h3_gpu_tensor *tensor_new = h3_gpu_tensor_new(gpu, elements, dtype);
    h3_gpu_begin(gpu);
    if (!h3_gpu_cast(gpu, tensor_new, tensor, (uint32_t)elements)) {
        h3_gpu_tensor_free(tensor);
        h3_gpu_tensor_free(tensor_new);
        return NULL;
    }
    h3_gpu_submit(gpu);
    h3_gpu_tensor_free(tensor);
    return tensor_new;
}

h3_gpu_tensor *h3_weight_load_bf16_to_f16(const h3_weight_store *store, h3_gpu *gpu,
                                   const char *name,
                                   char *error, size_t error_size) {
    h3_gpu_tensor *tensor = h3_weight_load(store, gpu, name, error, error_size);
    if (!tensor) return NULL;
    // Only cast bf16 to f16
    if (h3_gpu_tensor_dtype(tensor) != H3_GPU_BF16) return tensor;
    size_t elements = h3_gpu_tensor_elements(tensor);
    h3_gpu_begin(gpu);
    if (!h3_gpu_cast_bf16_to_f16_inplace(gpu, tensor, (uint32_t)elements)) {
        h3_gpu_tensor_free(tensor);
        return NULL;
    }
    h3_gpu_submit(gpu);
    return tensor;
}

h3_gpu_tensor *h3_weight_load_lora(const h3_weight_store *store, h3_weight_store **loras,
                                   const float *strengths,
                                   h3_gpu *gpu, const char *name,
                                   char *error, size_t error_size) {
    if (strengths) {
        for (int i = 0; i < H3_MAX_LORAS; i++) {
            float strength = strengths[i];
            if (!(strength > 0.0f) && strength != 0.0f) {
                fail(error, error_size,
                     "LoRA %d has an invalid strength: %g", i, (double)strength);
                return NULL;
            }
        }
    }
    h3_gpu_tensor *tensor = h3_weight_load(store, gpu, name, error, error_size);
    if (!tensor) {
        return NULL;
    }
    const char *lora_a = h3_extension_replace(name, ".weight", ".lora_A.weight");
    const char *lora_b = h3_extension_replace(name, ".weight", ".lora_B.weight");
    for (int i = 0; i < H3_MAX_LORAS; i++) {
        const h3_weight_store *lora_store = loras[i];
        if (!lora_store || !lora_a || !lora_b) goto end;
        /* A zero strength skips the LoRA without touching its store. */
        if (strengths && strengths[i] == 0.0f) continue;
        float strength = strengths ? strengths[i] : 1.0f;
        h3_gpu_tensor *tensor_a = h3_weight_load(lora_store, gpu, lora_a, error, error_size);
        if (!tensor_a) {
            goto end;
        }
        h3_gpu_tensor *tensor_b = h3_weight_load(lora_store, gpu, lora_b, error, error_size);
        if (!tensor_b) {
            h3_gpu_tensor_free(tensor_a);
            goto end;
        }
        uint32_t shape[8];
        if (!h3_weight_find_shape(lora_store, lora_a, shape, error, error_size)) return tensor;
        uint32_t rank = shape[0];
        if (!h3_weight_find_shape(store, name, shape, error, error_size)) return tensor;
        uint32_t output_dim = shape[0];
        uint32_t input_dim = shape[1];
        h3_gpu_begin(gpu);
        if (!h3_gpu_lora(gpu, tensor, tensor_b, tensor_a, output_dim, rank, input_dim, strength)) {
            h3_gpu_tensor_free(tensor_a);
            h3_gpu_tensor_free(tensor_b);
            goto end;
        }
        h3_gpu_submit(gpu);
        h3_gpu_tensor_free(tensor_a);
        h3_gpu_tensor_free(tensor_b);
    }
end:
    free((void *)lora_a);
    free((void *)lora_b);
    return tensor;
}

h3_gpu_tensor *h3_weight_load_lora_bf16_to_f16(const h3_weight_store *store, h3_weight_store **loras,
                                   const float *strengths,
                                   h3_gpu *gpu, const char *name,
                                   char *error, size_t error_size) {
    if (strengths) {
        for (int i = 0; i < H3_MAX_LORAS; i++) {
            float strength = strengths[i];
            if (!(strength > 0.0f) && strength != 0.0f) {
                fail(error, error_size,
                     "LoRA %d has an invalid strength: %g", i, (double)strength);
                return NULL;
            }
        }
    }
    h3_gpu_tensor *tensor = h3_weight_load_bf16_to_f16(store, gpu, name, error, error_size);
    if (!tensor) {
        return NULL;
    }
    const char *lora_a = h3_extension_replace(name, ".weight", ".lora_A.weight");
    const char *lora_b = h3_extension_replace(name, ".weight", ".lora_B.weight");
    for (int i = 0; i < H3_MAX_LORAS; i++) {
        const h3_weight_store *lora_store = loras[i];
        if (!lora_store || !lora_a || !lora_b) goto end;
        /* A zero strength skips the LoRA without touching its store. */
        if (strengths && strengths[i] == 0.0f) continue;
        float strength = strengths ? strengths[i] : 1.0f;
        h3_gpu_tensor *tensor_a = h3_weight_load_bf16_to_f16(lora_store, gpu, lora_a, error, error_size);
        if (!tensor_a) {
            goto end;
        }
        h3_gpu_tensor *tensor_b = h3_weight_load_bf16_to_f16(lora_store, gpu, lora_b, error, error_size);
        if (!tensor_b) {
            h3_gpu_tensor_free(tensor_a);
            goto end;
        }
        uint32_t shape[8];
        if (!h3_weight_find_shape(lora_store, lora_a, shape, error, error_size)) return tensor;
        uint32_t rank = shape[0];
        if (!h3_weight_find_shape(store, name, shape, error, error_size)) return tensor;
        uint32_t output_dim = shape[0];
        uint32_t input_dim = shape[1];
        h3_gpu_begin(gpu);
        if (!h3_gpu_lora(gpu, tensor, tensor_b, tensor_a, output_dim, rank, input_dim, strength)) {
            h3_gpu_tensor_free(tensor_a);
            h3_gpu_tensor_free(tensor_b);
            goto end;
        }
        h3_gpu_submit(gpu);
        h3_gpu_tensor_free(tensor_a);
        h3_gpu_tensor_free(tensor_b);
    }
end:
    free((void *)lora_a);
    free((void *)lora_b);
    return tensor;
}
