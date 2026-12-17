/* Veda sparse attention against dense attention on the real DiT weights:
 * the same render pipeline (h3_dit_load + h3_dit_denoise) twice on one
 * model, toggling H3_DISABLE_VEDA between the runs, and the PSNR of the
 * latents as the gate (>= 23 dB, the level Spark/mmh3 report Veda holds at
 * 90% sparsity; H3_VEDA_DIT_MIN_PSNR overrides). The predictor path goes
 * in through the config veda_predictor field, which the DiT load reads to
 * build the Veda pass; a
 * small text-only geometry keeps the run cheap once the weights are
 * resident.
 *
 * Usage (from h3c/): ./h3_veda_dit_test [model-root] [predictor]
 */

#include "h3_config.h"
#include "h3_dit.h"
#include "h3_host.h"
#include "h3_veda.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    TEXT_ROWS = 6,
    TEXT_WIDTH = 5120,
    LATENT_T = 5,
    LATENT_H = 16,
    LATENT_W = 24,
    AUDIO_T = 40,
    FRAME_COUNT = 21,
    STEPS = 2,
    VIDEO_ELEMENTS = 24 * LATENT_T * LATENT_H * LATENT_W,
    AUDIO_ELEMENTS = 32 * 2 * AUDIO_T
};

static void die(const char *message) {
    fprintf(stderr, "h3_veda_dit_test: %s\n", message);
    exit(1);
}

static double latent_psnr(const float *reference, const float *actual,
                          size_t count) {
    double squared = 0.0, peak = 0.0;
    for (size_t index = 0; index < count; index++) {
        double difference = (double)reference[index] - actual[index];
        squared += difference * difference;
        double magnitude = fabs((double)reference[index]);
        if (magnitude > peak) peak = magnitude;
    }
    double mean = squared / (double)count;
    if (mean == 0.0) return INFINITY;
    return 10.0 * log10(peak * peak / mean);
}

/* Deterministic BF16 text embeddings; both runs read the very same ones. */
static uint16_t *text_values(void) {
    uint16_t *values = malloc((size_t)TEXT_ROWS * TEXT_WIDTH * sizeof(*values));
    if (!values) die("out of memory allocating text embeddings");
    for (size_t index = 0; index < (size_t)TEXT_ROWS * TEXT_WIDTH; index++) {
        float wave = (float)((index * 7919u) % 1009u) / 1009.0f - 0.5f;
        float value = wave * 0.5f;
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        values[index] = (uint16_t)(bits >> 16);
    }
    return values;
}

int main(int argc, char **argv) {
    const char *model_root = argc > 1 ? argv[1] : "MiniMax-H3";
    char predictor[1024];
    if (argc > 2) {
        snprintf(predictor, sizeof(predictor), "%s", argv[2]);
    } else {
        snprintf(predictor, sizeof(predictor), "%s/%s", model_root,
                 H3_VEDA_DEFAULT_PREDICTOR);
    }
    char weights[1024];
    snprintf(weights, sizeof(weights), "%s/FL2VA/transformer", model_root);
    h3_text_embedding text = {
        .tokens = TEXT_ROWS,
        .width = TEXT_WIDTH,
        .values = text_values()
    };
    h3_layout_spec spec;
    memset(&spec, 0, sizeof(spec));
    spec.text_len = TEXT_ROWS;
    spec.latent_t = LATENT_T;
    spec.latent_h = LATENT_H;
    spec.latent_w = LATENT_W;
    spec.audio_t = AUDIO_T;
    spec.frame_count = FRAME_COUNT;
    h3_layout *layout = calloc(1, sizeof(*layout));
    h3_sigma_schedule sigmas;
    char error[512];
    if (!layout) die("out of memory");
    if (!h3_layout_build(&spec, layout, error, sizeof(error))) die(error);
    if (!h3_serving_schedule_build(STEPS, &sigmas))
        die("cannot build the serving schedule");

    h3_config config = H3_CONFIG_DEFAULT;
    config.layers = H3_DEFAULT_DIT_LAYERS;
    config.steps = STEPS;
    config.reuse = 1;
    config.core_reuse = 1;
    config.token_reduction = false;
    config.sparse = H3_SPARSE_VEDA;
    config.veda_predictor = predictor; /* non-owning; lives in main */
    config.preview_mode = H3_PREVIEW_RAW;

    h3_dit *dit = h3_dit_load(&config, weights, "h3_shaders.metal", &text,
                              layout, &sigmas, 1.0f, NULL, NULL, NULL,
                              NULL, NULL, error, sizeof(error));
    if (!dit) die(error);

    /* Dense reference, then Veda, on the same model and seed. */
    h3_gpu_tensor *video_out = NULL, *audio_out = NULL;
    float *video_dense = malloc(VIDEO_ELEMENTS * sizeof(*video_dense));
    float *audio_dense = malloc(AUDIO_ELEMENTS * sizeof(*audio_dense));
    float *video_veda = malloc(VIDEO_ELEMENTS * sizeof(*video_veda));
    float *audio_veda = malloc(AUDIO_ELEMENTS * sizeof(*audio_veda));
    if (!video_dense || !audio_dense || !video_veda || !audio_veda)
        die("out of memory allocating latents");

    config.dev_disable_veda = true;
    if (!h3_dit_denoise(dit, &config, &video_out, &audio_out, NULL, NULL,
                        NULL, NULL, error, sizeof(error)))
        die(error);
    if (h3_gpu_tensor_read(video_out, video_dense, VIDEO_ELEMENTS) ||
        h3_gpu_tensor_read(audio_out, audio_dense, AUDIO_ELEMENTS))
        die("cannot read the dense latents");
    h3_gpu_tensor_free(video_out);
    h3_gpu_tensor_free(audio_out);
    config.dev_disable_veda = false;

    if (!h3_dit_reset_run(dit, &text, NULL, NULL, error, sizeof(error)))
        die(error);
    if (!h3_dit_denoise(dit, &config, &video_out, &audio_out, NULL, NULL,
                        NULL, NULL, error, sizeof(error)))
        die(error);
    if (h3_gpu_tensor_read(video_out, video_veda, VIDEO_ELEMENTS) ||
        h3_gpu_tensor_read(audio_out, audio_veda, AUDIO_ELEMENTS))
        die("cannot read the Veda latents");

    double video_psnr =
        latent_psnr(video_dense, video_veda, VIDEO_ELEMENTS);
    double audio_psnr =
        latent_psnr(audio_dense, audio_veda, AUDIO_ELEMENTS);
    double minimum = getenv("H3_VEDA_DIT_MIN_PSNR") ?
        atof(getenv("H3_VEDA_DIT_MIN_PSNR")) : 23.0;
    printf("h3_veda_dit_test: PSNR video %.2f dB, audio %.2f dB "
           "(gate %.2f dB)\n", video_psnr, audio_psnr, minimum);

    h3_gpu_tensor_free(video_out);
    h3_gpu_tensor_free(audio_out);
    free(video_dense);
    free(audio_dense);
    free(video_veda);
    free(audio_veda);
    free(text.values);
    /* h3_dit_load consumed the heap layout; h3_dit_free releases it. */
    h3_dit_free(dit);
    if (!(video_psnr >= minimum && audio_psnr >= minimum)) {
        fprintf(stderr, "h3_veda_dit_test: below the %.2f dB gate\n",
                minimum);
        return 1;
    }
    printf("h3_veda_dit_test: passed\n");
    return 0;
}