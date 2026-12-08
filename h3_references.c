#include "h3_references.h"
#include "h3_ffmpeg.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

/* Qwen consumes reference video as time-major two-frame blocks, while the
 * visual VAE and media boundary retain channel-major [3,T,H,W]. */
static float *h3_extract_vision_pair(const float *pixels, int frames,
                                     int height, int width,
                                     int first, int second) {
    if (!pixels || frames < 1 || height < 1 || width < 1 || first < 0 ||
        second < 0 || first >= frames || second >= frames) return NULL;
    size_t area = (size_t)height * (size_t)width;
    if (area > SIZE_MAX / 6 || 6 * area > SIZE_MAX / sizeof(float)) return NULL;
    float *pair = malloc(6 * area * sizeof(*pair));
    if (!pair) return NULL;
    const int times[2] = {first, second};
    for (int time = 0; time < 2; time++)
        for (int channel = 0; channel < 3; channel++) {
            size_t source = ((size_t)channel * (size_t)frames +
                             (size_t)times[time]) * area;
            size_t destination = ((size_t)time * 3 +
                                  (size_t)channel) * area;
            memcpy(pair + destination, pixels + source,
                   area * sizeof(*pair));
        }
    return pair;
}

typedef struct {
    h3_progress_callback callback;
    void *opaque;
    int cancelled;
    const char *phase;
} h3_references_progress;

static void refs_emit(h3_references_progress *state, const char *phase,
                      int completed, int total) {
    if (!state || state->cancelled || !state->callback) return;
    state->phase = phase;
    if (state->callback(phase, completed, total, state->opaque))
        state->cancelled = 1;
}

/* Encoder progress bridges: the phase names match the ones h3_generate
 * emitted before this module existed, so UI progress is unchanged. */
static void refs_video_encoder_progress(int completed, int total,
                                        void *opaque) {
    refs_emit(opaque, "video vae encoder", completed, total);
}

static void refs_audio_encoder_progress(int completed, int total,
                                        void *opaque) {
    refs_emit(opaque, "audio vae encoder", completed, total);
}

static void refs_vision_progress(int completed, int total, void *opaque) {
    refs_emit(opaque, "Qwen vision", completed, total);
}

void h3_references_result_free(h3_references_result *result) {
    if (!result) return;
    h3_gpu_tensor_free(result->video_rows);
    h3_gpu_tensor_free(result->audio_rows);
    for (size_t index = 0; index < result->vision_output_count; index++)
        if (result->vision_outputs)
            h3_vision_output_free(&result->vision_outputs[index]);
    free(result->vision_outputs);
    for (size_t index = 0; index < result->presentation_count; index++)
        if (result->presentations)
            free((void *)result->presentations[index].timestamps);
    free(result->presentations);
    free(result->layout_references);
    /* Row tensors live on the conditioning GPU: free them before it. */
    h3_conditioning_free(result->conditioning);
    memset(result, 0, sizeof(*result));
}

int h3_references_prepare(h3_config *config,
                          const h3_references_params *params,
                          h3_references_result *result,
                          char *error, size_t error_size) {
    if (!config || !params || !result) {
        fail(error, error_size,
             "references prepare requires config, params, and a result");
        return 0;
    }
    memset(result, 0, sizeof(*result));
    const int ref2va = params->ref2va;
    h3_references_progress progress = {params->progress,
                                       params->progress_opaque, 0, NULL};
    /* The conditioning GPU is created lazily, only when there is actually
     * something to pack, so a text-only generation never pays for a Metal
     * library compile. result->conditioning stays NULL until then;
     * h3_references_result_free tolerates that. */

    size_t visual_capacity = ref2va ? config->reference_count :
        (size_t)(config->first_frame != NULL) +
        (size_t)(config->last_frame != NULL);
    size_t visual_count = 0;
    size_t vision_output_count = 0;
    float **condition_pixels = NULL;
    int *condition_widths = NULL;
    int *condition_heights = NULL;
    int *condition_frames = NULL;
    size_t *visual_reference_indices = NULL;
    size_t *reference_visual_indices = NULL;
    h3_video_latent *video_latents = NULL;
    const h3_video_latent **video_pointers = NULL;
    size_t video_latent_count = 0;
    size_t video_encoded = 0;
    h3_audio_latent *audio_latents = NULL;
    const h3_audio_latent **audio_pointers = NULL;
    size_t audio_latent_count = 0;
    size_t audio_encoded = 0;
    int ok = 0;

    if (visual_capacity) {
        condition_pixels = calloc(visual_capacity, sizeof(*condition_pixels));
        condition_widths = calloc(visual_capacity, sizeof(*condition_widths));
        condition_heights = calloc(visual_capacity, sizeof(*condition_heights));
        condition_frames = calloc(visual_capacity, sizeof(*condition_frames));
        visual_reference_indices = calloc(visual_capacity,
                                          sizeof(*visual_reference_indices));
        reference_visual_indices = malloc(
            (config->reference_count ? config->reference_count : 1) *
            sizeof(*reference_visual_indices));
        if (reference_visual_indices)
            for (size_t index = 0; index < config->reference_count; index++)
                reference_visual_indices[index] = SIZE_MAX;
        if (ref2va) {
            result->layout_references =
                calloc(visual_capacity, sizeof(*result->layout_references));
            result->presentations =
                calloc(config->reference_count, sizeof(*result->presentations));
            result->presentation_count = config->reference_count;
            result->layout_reference_count = config->reference_count;
        }
        if (!condition_pixels || !condition_widths || !condition_heights ||
            !condition_frames || !visual_reference_indices ||
            !reference_visual_indices ||
            (ref2va && (!result->layout_references || !result->presentations))) {
            fail(error, error_size, "out of memory preparing visual references");
            goto cleanup;
        }
    }

    if (ref2va) {
        for (size_t index = 0; index < config->reference_count; index++) {
            const h3_reference *reference = &config->references[index];
            if (reference->kind == H3_REFERENCE_AUDIO) {
                result->presentations[index].kind = H3_PRESENTATION_AUDIO;
                result->layout_references[index] =
                    (h3_layout_ref){H3_LAYOUT_REF_AUDIO, 0, 0, 0, 0};
                continue;
            }
            int source_width, source_height, media_width, media_height;
            if (!h3_ffprobe_visual_size(reference->path, &source_width,
                                        &source_height, error, error_size))
                goto cleanup;
            if (reference->kind == H3_REFERENCE_IMAGE) {
                if (!h3_reference_image_canvas(source_width, source_height,
                                               params->render_width,
                                               params->render_height,
                                               config->reference_image_size ==
                                               H3_REFERENCE_IMAGE_MAX ? 2048 : 0,
                                               &media_width, &media_height)) {
                    fail(error, error_size,
                         "cannot resolve reference image %zu canvas",
                         index + 1);
                    goto cleanup;
                }
                if (!h3_ffmpeg_read_image_f32(reference->path, media_width,
                                              media_height,
                                              H3_IMAGE_FIT_STRETCH,
                                              &condition_pixels[visual_count],
                                              error, error_size))
                    goto cleanup;
                condition_frames[visual_count] = 1;
                result->presentations[index].kind = H3_PRESENTATION_IMAGE;
                result->presentations[index].vision_count = 1;
                vision_output_count++;
            } else {
                if (!h3_reference_video_canvas(source_width, source_height,
                                               &media_width, &media_height)) {
                    fail(error, error_size,
                         "cannot resolve reference video %zu canvas",
                         index + 1);
                    goto cleanup;
                }
                if (!h3_ffmpeg_read_video_f32(reference->path, media_width,
                                              media_height,
                                              params->frame_count,
                                              &condition_pixels[visual_count],
                                              &condition_frames[visual_count],
                                              error, error_size))
                    goto cleanup;
                size_t samples = ((size_t)condition_frames[visual_count] + 11) / 12;
                size_t blocks = (samples + 1) / 2;
                if (vision_output_count > SIZE_MAX - blocks) {
                    fail(error, error_size,
                         "reference video vision count overflows");
                    goto cleanup;
                }
                double *timestamps = malloc(blocks * sizeof(*timestamps));
                if (!timestamps) {
                    fail(error, error_size,
                         "out of memory allocating reference video timestamps");
                    goto cleanup;
                }
                for (size_t block = 0; block < blocks; block++) {
                    size_t first = 2 * block;
                    size_t second = first + 1 < samples ? first + 1 : first;
                    timestamps[block] = ((double)first + (double)second) / 4.0;
                }
                result->presentations[index].kind = H3_PRESENTATION_VIDEO;
                result->presentations[index].vision_count = blocks;
                result->presentations[index].timestamps = timestamps;
                vision_output_count += blocks;
            }
            condition_widths[visual_count] = media_width;
            condition_heights[visual_count] = media_height;
            visual_reference_indices[visual_count] = index;
            reference_visual_indices[index] = visual_count;
            int ref_latent_w, ref_latent_h;
            h3_latent_canvas(media_width, media_height, &ref_latent_w,
                             &ref_latent_h);
            result->layout_references[index] = (h3_layout_ref){
                reference->kind == H3_REFERENCE_IMAGE ?
                    H3_LAYOUT_REF_IMAGE : H3_LAYOUT_REF_VIDEO,
                h3_video_encoder_latent_t(condition_frames[visual_count]),
                ref_latent_h, ref_latent_w, 0};
            visual_count++;
        }

        audio_latents = calloc(config->reference_count, sizeof(*audio_latents));
        audio_pointers = calloc(config->reference_count,
                                sizeof(*audio_pointers));
        if (!audio_latents || !audio_pointers) {
            fail(error, error_size, "out of memory preparing audio conditions");
            goto cleanup;
        }
        size_t total_audio_samples = 0;
        for (size_t index = 0; index < config->reference_count; index++) {
            const h3_reference *reference = &config->references[index];
            const char *audio_path = NULL;
            int truncate = 0;
            int max_samples = 32000 * 15;
            if (reference->kind == H3_REFERENCE_AUDIO) {
                audio_path = reference->path;
            } else if (reference->kind == H3_REFERENCE_VIDEO_AUDIO) {
                audio_path = reference->audio_path;
                truncate = 1;
            } else if (reference->kind == H3_REFERENCE_VIDEO &&
                       reference->include_embedded_audio) {
                audio_path = reference->path;
                truncate = 1;
            }
            if (!audio_path) continue;
            if (truncate) {
                size_t visual = reference_visual_indices[index];
                if (visual == SIZE_MAX) {
                    fail(error, error_size,
                         "video soundtrack %zu has no decoded video",
                         index + 1);
                    goto cleanup;
                }
                max_samples = (int)llround(
                    (double)condition_frames[visual] * 32000.0 / H3_FPS);
                if (max_samples < 64000) {
                    fail(error, error_size,
                         "video soundtrack %zu requires at least 2 seconds; "
                         "request at least 56 output frames", index + 1);
                    goto cleanup;
                }
            }
            float *pcm = NULL;
            int samples = 0;
            if (!h3_ffmpeg_read_audio_f32(audio_path, max_samples, truncate,
                                          &pcm, &samples, error, error_size)) {
                free(pcm);
                goto cleanup;
            }
            if ((size_t)samples > (size_t)32000 * 15 - total_audio_samples) {
                free(pcm);
                fail(error, error_size,
                     "ordered reference audio exceeds 15 seconds in total");
                goto cleanup;
            }
            if (!h3_audio_vae_encode(params->audio_vae_path,
                                     params->shader_source_path, pcm, samples,
                                     refs_audio_encoder_progress, &progress,
                                     &audio_latents[audio_latent_count],
                                     error, error_size)) {
                free(pcm);
                goto cleanup;
            }
            free(pcm);
            audio_encoded = audio_latent_count + 1;
            if (audio_latents[audio_latent_count].channels != 32 ||
                audio_latents[audio_latent_count].stereo != 2 ||
                audio_latents[audio_latent_count].length < 1) {
                fail(error, error_size,
                     "reference audio encoder produced invalid geometry");
                goto cleanup;
            }
            total_audio_samples += (size_t)samples;
            result->layout_references[index].audio_t =
                audio_latents[audio_latent_count].length;
            result->presentations[index].has_audio = 1;
            audio_pointers[audio_latent_count] = &audio_latents[audio_latent_count];
            audio_latent_count++;
            if (progress.cancelled) {
                fail(error, error_size, "generation cancelled during %s",
                     progress.phase ? progress.phase : "audio conditioning");
                goto cleanup;
            }
        }
    } else {
        if (config->first_frame) {
            result->keyframes[result->keyframe_count++] = 0;
            if (!h3_ffmpeg_read_image_f32(config->first_frame,
                                          params->render_width,
                                          params->render_height,
                                          H3_IMAGE_FIT_STRETCH,
                                          &condition_pixels[visual_count],
                                          error, error_size))
                goto cleanup;
            condition_widths[visual_count] = params->render_width;
            condition_heights[visual_count] = params->render_height;
            condition_frames[visual_count] = 1;
            visual_count++;
        }
        if (config->last_frame) {
            result->keyframes[result->keyframe_count++] =
                params->frame_count - 1;
            if (!h3_ffmpeg_read_image_f32(config->last_frame,
                                          params->render_width,
                                          params->render_height,
                                          H3_IMAGE_FIT_COVER,
                                          &condition_pixels[visual_count],
                                          error, error_size))
                goto cleanup;
            condition_widths[visual_count] = params->render_width;
            condition_heights[visual_count] = params->render_height;
            condition_frames[visual_count] = 1;
            visual_count++;
        }
        vision_output_count = visual_count;
    }

    if (vision_output_count) {
        result->vision_outputs =
            calloc(vision_output_count, sizeof(*result->vision_outputs));
        result->vision_output_count = vision_output_count;
        if (!result->vision_outputs) {
            fail(error, error_size,
                 "out of memory allocating Qwen vision outputs");
            goto cleanup;
        }
    }

    if (visual_count) {
        video_latents = calloc(visual_count, sizeof(*video_latents));
        video_pointers = malloc(visual_count * sizeof(*video_pointers));
        if (!video_latents || !video_pointers) {
            fail(error, error_size,
                 "out of memory encoding visual conditions");
            goto cleanup;
        }
        for (size_t image = 0; image < visual_count; image++) {
            int image_latent_w, image_latent_h;
            h3_latent_canvas(condition_widths[image], condition_heights[image],
                             &image_latent_w, &image_latent_h);
            int image_latent_t =
                h3_video_encoder_latent_t(condition_frames[image]);
            if (!h3_video_vae_encode(params->video_vae_path,
                                     params->shader_source_path,
                                     condition_pixels[image],
                                     condition_frames[image],
                                     condition_heights[image],
                                     condition_widths[image],
                                     refs_video_encoder_progress, &progress,
                                     &video_latents[image], error,
                                     error_size))
                goto cleanup;
            video_encoded = image + 1;
            if (video_latents[image].time != image_latent_t ||
                video_latents[image].height != image_latent_h ||
                video_latents[image].width != image_latent_w) {
                fail(error, error_size,
                     "visual condition vae produced unexpected latent geometry");
                goto cleanup;
            }
            video_pointers[image] = &video_latents[image];
            video_latent_count = image + 1;
            if (progress.cancelled) {
                fail(error, error_size, "generation cancelled during %s",
                     progress.phase ? progress.phase : "video condition encode");
                goto cleanup;
            }
        }
        if (!result->conditioning) {
            result->conditioning = h3_conditioning_create(
                params->shader_source_path, error, error_size);
            if (!result->conditioning) goto cleanup;
        }
        result->video_rows = h3_conditioning_video_rows(
            result->conditioning, video_pointers, video_latent_count,
            error, error_size);
        if (!result->video_rows) goto cleanup;
        result->video_elements = h3_gpu_tensor_elements(result->video_rows);

        size_t vision_cursor = 0;
        for (size_t image = 0; image < visual_count; image++) {
            size_t reference_index = visual_reference_indices[image];
            if (!ref2va ||
                config->references[reference_index].kind == H3_REFERENCE_IMAGE) {
                if (!h3_vision_encode_bf16(params->text_path,
                                           params->shader_source_path,
                                           condition_pixels[image], 1,
                                           condition_heights[image],
                                           condition_widths[image],
                                           refs_vision_progress, &progress,
                                           &result->vision_outputs[vision_cursor],
                                           error, error_size))
                    goto cleanup;
                if (ref2va)
                    result->presentations[reference_index].vision =
                        &result->vision_outputs[vision_cursor];
                vision_cursor++;
            } else {
                size_t blocks =
                    result->presentations[reference_index].vision_count;
                result->presentations[reference_index].vision =
                    &result->vision_outputs[vision_cursor];
                size_t samples = ((size_t)condition_frames[image] + 11) / 12;
                for (size_t block = 0; block < blocks; block++) {
                    size_t first_sample = 2 * block;
                    size_t second_sample =
                        first_sample + 1 < samples ? first_sample + 1 : first_sample;
                    int first = (int)(first_sample * 12);
                    int second = (int)(second_sample * 12);
                    float *pair = h3_extract_vision_pair(
                        condition_pixels[image], condition_frames[image],
                        condition_heights[image], condition_widths[image],
                        first, second);
                    if (!pair) {
                        fail(error, error_size,
                             "out of memory extracting Qwen video pair");
                        goto cleanup;
                    }
                    int vision_ok = h3_vision_encode_bf16(
                        params->text_path, params->shader_source_path, pair, 2,
                        condition_heights[image], condition_widths[image],
                        refs_vision_progress, &progress,
                        &result->vision_outputs[vision_cursor], error,
                        error_size);
                    free(pair);
                    if (!vision_ok) goto cleanup;
                    vision_cursor++;
                    if (progress.cancelled) {
                        fail(error, error_size, "generation cancelled during %s",
                             progress.phase ? progress.phase : "Qwen vision");
                        goto cleanup;
                    }
                }
            }
            free(condition_pixels[image]);
            condition_pixels[image] = NULL;
            if (progress.cancelled) {
                fail(error, error_size, "generation cancelled during %s",
                     progress.phase ? progress.phase : "Qwen vision");
                goto cleanup;
            }
        }
        if (vision_cursor != vision_output_count) {
            fail(error, error_size, "qwen reference vision count mismatch");
            goto cleanup;
        }
    }

    if (audio_latent_count) {
        if (!result->conditioning) {
            result->conditioning = h3_conditioning_create(
                params->shader_source_path, error, error_size);
            if (!result->conditioning) goto cleanup;
        }
        result->audio_rows = h3_conditioning_audio_rows(
            result->conditioning, audio_pointers, audio_latent_count,
            error, error_size);
        if (!result->audio_rows) goto cleanup;
        result->audio_elements = h3_gpu_tensor_elements(result->audio_rows);
    }

    result->visual_count = visual_count;
    ok = 1;

cleanup:
    for (size_t image = 0; image < visual_capacity; image++)
        if (condition_pixels) free(condition_pixels[image]);
    for (size_t index = 0; index < video_encoded; index++)
        if (video_latents) h3_video_latent_free(&video_latents[index]);
    for (size_t index = 0; index < audio_encoded; index++)
        if (audio_latents) h3_audio_latent_free(&audio_latents[index]);
    free(condition_pixels);
    free(condition_widths);
    free(condition_heights);
    free(condition_frames);
    free(visual_reference_indices);
    free(reference_visual_indices);
    free(video_latents);
    free(video_pointers);
    free(audio_latents);
    free(audio_pointers);
    if (!ok) {
        h3_references_result_free(result);
        return 0;
    }
    return 1;
}