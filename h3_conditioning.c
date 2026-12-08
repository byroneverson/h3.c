#include "h3_conditioning.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

struct h3_conditioning {
    h3_gpu *gpu;
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int gpu_ok(h3_conditioning *conditioning, int ok,
                  char *error, size_t error_size, const char *operation) {
    if (ok) return 1;
    fail(error, error_size, "%s: %s", operation,
         h3_gpu_error(conditioning->gpu));
    return 0;
}

h3_conditioning *h3_conditioning_create(const char *shader_source_path,
                                        char *error, size_t error_size) {
    h3_conditioning *conditioning = calloc(1, sizeof(*conditioning));
    if (!conditioning) {
        fail(error, error_size, "out of memory allocating conditioning module");
        return NULL;
    }
    conditioning->gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (!conditioning->gpu) {
        free(conditioning);
        return NULL;
    }
    return conditioning;
}

void h3_conditioning_free(h3_conditioning *conditioning) {
    if (!conditioning) return;
    h3_gpu_free(conditioning->gpu);
    free(conditioning);
}

h3_gpu *h3_conditioning_gpu(h3_conditioning *conditioning) {
    return conditioning ? conditioning->gpu : NULL;
}

h3_gpu_tensor *h3_conditioning_zeros(h3_conditioning *conditioning,
                                     size_t elements,
                                     char *error, size_t error_size) {
    if (!conditioning) {
        fail(error, error_size, "conditioning module is not initialized");
        return NULL;
    }
    h3_gpu_tensor *tensor =
        h3_gpu_tensor_new(conditioning->gpu, elements, H3_GPU_F32);
    if (!tensor)
        fail(error, error_size, "cannot allocate zero condition tensor: %s",
             h3_gpu_error(conditioning->gpu));
    return tensor;
}

h3_gpu_tensor *h3_conditioning_video_rows(h3_conditioning *conditioning,
                                          const h3_video_latent *const *latents,
                                          size_t count,
                                          char *error, size_t error_size) {
    if (!conditioning) {
        fail(error, error_size, "conditioning module is not initialized");
        return NULL;
    }
    if (!latents || !count) {
        fail(error, error_size,
             "video conditioning requires at least one latent; use "
             "h3_conditioning_zeros when there is no conditioning");
        return NULL;
    }
    size_t total = 0;
    for (size_t index = 0; index < count; index++) {
        const h3_video_latent *latent = latents[index];
        if (!latent || !latent->values || latent->time < 1 ||
            latent->height < 2 || latent->width < 2 ||
            (latent->height % 2) || (latent->width % 2)) {
            fail(error, error_size,
                 "video conditioning latent %zu has invalid geometry", index);
            return NULL;
        }
        size_t elements = (size_t)H3_VIDEO_CHANNELS * latent->time *
                          latent->height * latent->width;
        if (elements > SIZE_MAX - total ||
            total > SIZE_MAX / sizeof(float) - elements) {
            fail(error, error_size, "video conditioning rows overflow");
            return NULL;
        }
        total += elements;
    }
    h3_gpu_tensor *output =
        h3_gpu_tensor_new(conditioning->gpu, total, H3_GPU_F32);
    if (!output) {
        fail(error, error_size, "cannot allocate video condition rows: %s",
             h3_gpu_error(conditioning->gpu));
        return NULL;
    }
    h3_gpu_tensor **inputs = calloc(count, sizeof(*inputs));
    if (!inputs) {
        h3_gpu_tensor_free(output);
        fail(error, error_size, "out of memory wrapping video latents");
        return NULL;
    }
    int ok = 1;
    for (size_t index = 0; index < count && ok; index++) {
        const h3_video_latent *latent = latents[index];
        size_t elements = (size_t)H3_VIDEO_CHANNELS * latent->time *
                          latent->height * latent->width;
        inputs[index] = h3_gpu_tensor_from_f32_nocopy(
            conditioning->gpu, latent->values, elements);
        if (!inputs[index]) {
            ok = 0;
            fail(error, error_size, "cannot wrap video latent %zu: %s", index,
                 h3_gpu_error(conditioning->gpu));
        }
    }
    if (ok) {
        ok = gpu_ok(conditioning, h3_gpu_begin(conditioning->gpu), error,
                    error_size, "begin video condition patchify");
        size_t offset = 0;
        for (size_t index = 0; index < count && ok; index++) {
            const h3_video_latent *latent = latents[index];
            size_t elements = (size_t)H3_VIDEO_CHANNELS * latent->time *
                              latent->height * latent->width;
            ok = gpu_ok(conditioning,
                        h3_gpu_patchify(conditioning->gpu, output, offset,
                                        inputs[index], (uint32_t)latent->time,
                                        (uint32_t)latent->height,
                                        (uint32_t)latent->width),
                        error, error_size, "patchify video condition");
            offset += elements;
        }
        if (ok)
            ok = gpu_ok(conditioning, h3_gpu_submit(conditioning->gpu), error,
                        error_size, "submit video condition patchify");
    }
    for (size_t index = 0; index < count; index++)
        h3_gpu_tensor_free(inputs[index]);
    free(inputs);
    if (!ok) {
        h3_gpu_tensor_free(output);
        return NULL;
    }
    return output;
}

h3_gpu_tensor *h3_conditioning_audio_rows(h3_conditioning *conditioning,
                                          const h3_audio_latent *const *latents,
                                          size_t count,
                                          char *error, size_t error_size) {
    if (!conditioning) {
        fail(error, error_size, "conditioning module is not initialized");
        return NULL;
    }
    if (!latents || !count) {
        fail(error, error_size,
             "audio conditioning requires at least one latent; use "
             "h3_conditioning_zeros when there is no conditioning");
        return NULL;
    }
    size_t total = 0;
    for (size_t index = 0; index < count; index++) {
        const h3_audio_latent *latent = latents[index];
        if (!latent || !latent->values ||
            latent->channels != H3_AUDIO_CHANNELS ||
            latent->stereo != H3_AUDIO_STREAMS || latent->length < 1) {
            fail(error, error_size,
                 "audio conditioning latent %zu has invalid geometry", index);
            return NULL;
        }
        size_t elements = (size_t)H3_AUDIO_CHANNELS * H3_AUDIO_STREAMS *
                          latent->length;
        if (elements > SIZE_MAX - total ||
            total > SIZE_MAX / sizeof(float) - elements) {
            fail(error, error_size, "audio conditioning rows overflow");
            return NULL;
        }
        total += elements;
    }
    h3_gpu_tensor *output =
        h3_gpu_tensor_new(conditioning->gpu, total, H3_GPU_F32);
    if (!output) {
        fail(error, error_size, "cannot allocate audio condition rows: %s",
             h3_gpu_error(conditioning->gpu));
        return NULL;
    }
    h3_gpu_tensor **inputs = calloc(count, sizeof(*inputs));
    if (!inputs) {
        h3_gpu_tensor_free(output);
        fail(error, error_size, "out of memory wrapping audio latents");
        return NULL;
    }
    int ok = 1;
    for (size_t index = 0; index < count && ok; index++) {
        const h3_audio_latent *latent = latents[index];
        size_t elements = (size_t)H3_AUDIO_CHANNELS * H3_AUDIO_STREAMS *
                          latent->length;
        inputs[index] = h3_gpu_tensor_from_f32_nocopy(
            conditioning->gpu, latent->values, elements);
        if (!inputs[index]) {
            ok = 0;
            fail(error, error_size, "cannot wrap audio latent %zu: %s", index,
                 h3_gpu_error(conditioning->gpu));
        }
    }
    if (ok) {
        ok = gpu_ok(conditioning, h3_gpu_begin(conditioning->gpu), error,
                    error_size, "begin audio condition pack");
        size_t offset = 0;
        for (size_t index = 0; index < count && ok; index++) {
            const h3_audio_latent *latent = latents[index];
            size_t elements = (size_t)H3_AUDIO_CHANNELS * H3_AUDIO_STREAMS *
                              latent->length;
            ok = gpu_ok(conditioning,
                        h3_gpu_pack_audio(conditioning->gpu, output, offset,
                                          inputs[index],
                                          (uint32_t)latent->length),
                        error, error_size, "pack audio condition");
            offset += elements;
        }
        if (ok)
            ok = gpu_ok(conditioning, h3_gpu_submit(conditioning->gpu), error,
                        error_size, "submit audio condition pack");
    }
    for (size_t index = 0; index < count; index++)
        h3_gpu_tensor_free(inputs[index]);
    free(inputs);
    if (!ok) {
        h3_gpu_tensor_free(output);
        return NULL;
    }
    return output;
}