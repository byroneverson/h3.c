/* h3_references smoke test: the no-conditioning path (no references, no
 * frame anchors) must succeed, leave the lazily-created conditioning GPU
 * untouched (NULL), and produce an empty result that frees idempotently.
 * The full media pipeline needs released weights and FFmpeg fixtures, which
 * the fast suite skips; this guards the trivial path and the ownership /
 * free-ordering logic in h3_references_result_free. */
#include "h3_references.h"

#include <stdio.h>
#include <string.h>

int main(void) {
    char error[512];
    error[0] = '\0';
    h3_config config;
    memset(&config, 0, sizeof(config));
    config.reference_count = 0;
    config.first_frame = NULL;
    config.last_frame = NULL;

    h3_references_params params;
    memset(&params, 0, sizeof(params));
    params.ref2va = 0;
    params.shader_source_path = "h3_shaders.metal";

    h3_references_result result;
    memset(&result, 0, sizeof(result));
    if (!h3_references_prepare(&config, &params, &result, error,
                               sizeof(error))) {
        fprintf(stderr, "FAIL tests/test_references.c: prepare: %s\n", error);
        return 1;
    }
    if (result.video_rows || result.audio_rows || result.conditioning ||
        result.video_elements || result.audio_elements ||
        result.visual_count || result.keyframe_count) {
        fprintf(stderr,
                "FAIL tests/test_references.c: expected an empty result for "
                "the no-conditioning path\n");
        return 1;
    }
    h3_references_result_free(&result);
    h3_references_result_free(&result); /* idempotent */
    puts("ok: references no-conditioning path and result_free");
    return 0;
}