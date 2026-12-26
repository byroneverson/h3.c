#include "h3_cli.h"

#include "h3_ffmpeg.h"
#include "h3_host.h"
#include "h3_terminal.h"
#include "h3_cache.h"
#include "linenoise.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

extern char **environ;

#define H3_CLI_PATH 4096

typedef struct {
    h3_ctx *ctx;
    const char *model_dir;
    h3_config *config;
    h3_reference references[12];
    char *first_frame;
    char *last_frame;
    char output_dir[H3_CLI_PATH];
    char last_output[H3_CLI_PATH];
    char *last_prompt;
    unsigned output_count;
    int random_seed;
    int show;
    int open_output;
    h3_terminal_protocol terminal;
    char phase[64];
    int progress_active;
    int completed;
    int total;
    int display_failed;
} h3_cli_state;

static char *skip_spaces(char *text) {
    while (*text && isspace((unsigned char)*text)) text++;
    return text;
}

static void trim_trailing(char *text) {
    size_t length = strlen(text);
    while (length && isspace((unsigned char)text[length - 1]))
        text[--length] = '\0';
}

static int parse_u32(const char *text, uint32_t minimum, uint32_t maximum, uint32_t *value) {
    char *end = NULL;
    errno = 0;
    unsigned long parsed = strtoul(text, &end, 10);
    while (end && isspace((unsigned char)*end)) end++;
    if (errno || end == text || !end || *end || parsed < minimum ||
        parsed > maximum) return 0;
    *value = (uint32_t)parsed;
    return 1;
}

static int parse_u64(const char *text, uint64_t *value) {
    char *end = NULL;
    errno = 0;
    unsigned long long parsed = strtoull(text, &end, 10);
    while (end && isspace((unsigned char)*end)) end++;
    if (errno || end == text || !end || *end) return 0;
    *value = (uint64_t)parsed;
    return 1;
}

static int parse_size(const char *text, int *width, int *height) {
    char *middle = NULL;
    char *end = NULL;
    errno = 0;
    long w = strtol(text, &middle, 10);
    if (errno || middle == text || (*middle != 'x' && *middle != 'X')) return 0;
    errno = 0;
    long h = strtol(middle + 1, &end, 10);
    while (end && isspace((unsigned char)*end)) end++;
    if (errno || end == middle + 1 || !end || *end || w < 1 || h < 1 ||
        w > INT32_MAX || h > INT32_MAX) return 0;
    *width = (int)w;
    *height = (int)h;
    return 1;
}

static int set_directory(char destination[H3_CLI_PATH], const char *path) {
    if (!path || !*path || strlen(path) >= H3_CLI_PATH) return 0;
    if (mkdir(path, 0755) != 0 && errno != EEXIST) return 0;
    struct stat status;
    if (stat(path, &status) != 0 || !S_ISDIR(status.st_mode)) return 0;
    snprintf(destination, H3_CLI_PATH, "%s", path);
    return 1;
}

static uint64_t random_seed(void) {
    uint64_t value;
    arc4random_buf(&value, sizeof(value));
    return value;
}

static int cli_progress(const char *phase, int completed, int total,
                        void *opaque) {
    h3_cli_state *state = opaque;
    if (!strcmp(state->phase, phase) && state->completed == completed &&
        state->total == total) return 0;
    if (strcmp(state->phase, phase)) {
        if (state->progress_active) fputc('\n', stderr);
        snprintf(state->phase, sizeof(state->phase), "%s", phase);
    }
    state->completed = completed;
    state->total = total;
    state->progress_active = completed < total;
    fprintf(stderr, "\r%-25s %4d/%-4d", phase, completed, total);
    if (!state->progress_active) fputc('\n', stderr);
    fflush(stderr);
    return 0;
}

static int cli_frame(const h3_frame *frame, void *opaque) {
    h3_cli_state *state = opaque;
    if (!state->show || state->display_failed ||
        state->terminal == H3_TERM_NONE) return 0;
    if (state->progress_active) {
        fputc('\n', stderr);
        state->progress_active = 0;
    }
    if (frame->denoise_step >= 0)
        fprintf(stderr, "h3: preview %d/%d, frame %d/%d\n",
                frame->denoise_step + 1, frame->denoise_steps,
                frame->frame_index + 1, frame->frame_count);
    char error[256];
    if (!h3_terminal_display_rgb24(state->terminal, frame->rgb,
                                   frame->width, frame->height, frame->stride,
                                   error, sizeof(error))) {
        fprintf(stderr, "h3: display disabled: %s\n", error);
        state->display_failed = 1;
    }
    return 0;
}

static void print_help(void) {
    puts("Commands:");
    puts("  !help                    Show this help");
    puts("  !status                  Show current settings");
    puts("  !seed [N|random]         Set or show the seed");
    puts("  !size [WxH]              Set or show output size");
    puts("  !render-size [WxH|native]  Set internal render size");
    puts("  !frames [N]              Set or show requested frames");
    puts("  !seconds [N]             Set duration at 24 fps");
    puts("  !steps [N]               Set or show denoising steps");
    puts("  !reuse [N]               Set or show denoiser reuse");
    puts("  !layers [N]              Set or show active DiT blocks");
    puts("  !core-reuse [N]          Set or show core reuse");
    puts("  !token-reduction [on|off]  Toggle token reduction");
    puts("  !sparse [off|sol|veda] Set or show the sparse attention method");
    puts("  !veda-sparsity [N]      Set or show the Veda tile-drop fraction");
    puts("  !sol-tau [N]            Set or show Sol's routing threshold");
    puts("  !sol-min-tokens [N]     Set or show Sol's minimum token count");
    puts("  !sol-start-fraction [N]  Set or show Sol's dense-start fraction");
    puts("  !ssd-streaming [on|off]   Toggle original-BF16 SSD streaming");
    puts("  !use-int8-row-fc2 [on|off]  Toggle faster one-scale FC2");
    puts("  !reference-rope [on|off]  Toggle released spatial RoPE");
    puts("  !first [PATH|free]       Set, show, or free first frame");
    puts("  !last [PATH|free]        Set, show, or free last frame");
    puts("  !ref-image PATH          Append an ordered Ref2VA image");
    puts("  !ref-video PATH [silent] Append an ordered Ref2VA video reference");
    puts("  !ref-video-audio V A     Append a video reference with replacement audio");
    puts("  !ref-audio PATH          Append an ordered Ref2VA audio reference");
    puts("  !refs [free]             List or free ordered references");
    puts("  !ref-remove N            Remove ordered reference N");
    puts("  !text-enc [32b|8b|4b]    Set or show the text encoder size");
    puts("  !f16-dit [on|off]        Toggle F16 DiT");
    puts("  !use-bf16-enc [on|off]   Toggle BF16 video VAE encoder");
    puts("  !use-bf16-dec [on|off]   Toggle BF16 video VAE decoder");
    puts("  !lora [free|list]        List or free the LoRA set");
    puts("  !lora-add PATH [STR]     Append a LoRA (shard dir or .safetensors file; strength, default 1)");
    puts("  !lora-remove N           Remove LoRA N");
    puts("  !lup [on|off]            Toggle the latent upscaler");
    puts("  !lup-scale N             Set or show the lup latent scale");
    puts("  !lup-denoise N           Set or show the lup denoise fraction");
    puts("  !lup-steps N             Set or show the lup hi-res steps");
    puts("  !lup-shift N             Set or show the lup sigma shift");
    puts("  !lup-start-offset N      Set or show the lup schedule start offset");
    puts("  !lup-lora [free|list]    List or free the lup LoRA set");
    puts("  !lup-lora-add PATH [STR] Append a lup LoRA (shard dir or file)");
    puts("  !lup-lora-remove N       Remove lup LoRA N");
    puts("  !show [on|off]           Toggle denoising previews");
    puts("  !zoom N                  Set terminal image zoom");
    puts("  !preview-mode [raw|estimate]  Preview: raw sample or estimated clean sample");
    puts("  !open [on|off]           Toggle opening completed videos");
    puts("  !output [DIR]            Set or show the output directory");
    puts("  !save [PATH]             Copy the last generated video");
    puts("  !again                   Repeat the last prompt");
    puts("  !cache                   Show reusable-session cache state");
    puts("  !cache free              Free reusable-session caches");
    puts("  !quit                    Exit");
    puts("\nType a prompt on a line by itself to generate a video.");
}

static const char *sparse_method_name(uint32_t method) {
    switch (method) {
        case H3_SPARSE_SOL:
            return "sol";
        case H3_SPARSE_VEDA:
            return "veda";
        default:
            return "off";
    }
}

static const char *text_enc_name(uint32_t size);

static void print_status(const h3_cli_state *state) {
    int aligned = h3_align_frame_count(state->config->frames);
    printf("Size: %dx%d", state->config->width, state->config->height);
    if (state->config->render_width)
        printf(" (render %dx%d)", state->config->render_width,
               state->config->render_height);
    printf("\nFrames: %d requested, %d generated (%.3g seconds)\n",
           state->config->frames, aligned, (double)aligned / H3_FPS);
    printf("Steps: %d | reuse: %d | layers: %d | core reuse: %d | "
           "tokens: %s | weights: %s | FC2: %s\n",
           state->config->steps, state->config->reuse,
           state->config->layers, state->config->core_reuse,
           state->config->token_reduction ? "reduced" : "full",
           state->config->ssd_streaming ? "SSD BF16" : "resident",
           state->config->ssd_streaming ? "BF16" :
           state->config->use_int8_row_fc2 ? "int8 row" : "int8 grouped");
    printf("Spatial RoPE: %s\n", state->config->use_reference_rope ?
           "released reference" : "native 256 adapted");
    printf("Sparse attention: %s\n",
           sparse_method_name(state->config->sparse));
    if (state->config->sparse == H3_SPARSE_VEDA)
        printf("  sparsity: %g | reference sparsity: %g\n",
               (double)state->config->veda_sparsity,
               (double)state->config->veda_reference_sparsity);
    else if (state->config->sparse == H3_SPARSE_SOL)
        printf("  tau: %g | min tokens: %u | dense start: %g\n",
               (double)state->config->sol_tau,
               state->config->sol_min_tokens,
               (double)state->config->sol_start_fraction);
    printf("Text encoder: %s | f16 DiT: %s\n",
           text_enc_name(state->config->text_enc_size),
           state->config->use_f16_dit ? "on" : "off");
    printf("Encoder bf16: %s | decoder bf16: %s\n",
           state->config->use_bf16_enc ? "on" : "off",
           state->config->use_bf16_dec ? "on" : "off");
    if (state->config->lup_config.enabled)
        printf("Latent upscaler: on | scale %g | denoise %g | steps %u | "
               "shift %u | start offset %g\n",
               (double)state->config->lup_config.scale,
               (double)state->config->lup_config.denoise,
               state->config->lup_config.steps,
               state->config->lup_config.shift,
               (double)state->config->lup_config.start_offset);
    else
        puts("Latent upscaler: off");
    printf("LoRAs: %zu | lup LoRAs: %zu%s\n",
           state->config->lora_count, state->config->lup_lora_count,
           state->config->lora_count || state->config->lup_lora_count ?
           " (use !lora / !lup-lora to list)" : "");
    if (state->random_seed) puts("Seed: random");
    else printf("Seed: %" PRIu64 "\n", state->config->seed);
    printf("First: %s\n", state->first_frame ? state->first_frame : "none");
    printf("Last: %s\n", state->last_frame ? state->last_frame : "none");
    printf("References: %zu%s\n", state->config->reference_count,
           state->config->reference_count ? " (use !refs to list)" : "");
    printf("Show: %s | open: %s | output: %s\n",
           state->show ? "on" : "off", state->open_output ? "on" : "off",
           state->output_dir);
}

static int parse_toggle(char *argument, int current, int *value) {
    argument = skip_spaces(argument);
    if (!*argument) {
        *value = !current;
        return 1;
    }
    if (!strcasecmp(argument, "on") || !strcmp(argument, "1")) {
        *value = 1;
        return 1;
    }
    if (!strcasecmp(argument, "off") || !strcmp(argument, "0")) {
        *value = 0;
        return 1;
    }
    return 0;
}

static int validate_anchor(const char *path) {
    int width, height;
    char error[512];
    if (h3_ffprobe_visual_size(path, &width, &height, error, sizeof(error)))
        return 1;
    fprintf(stderr, "h3: %s\n", error);
    return 0;
}

static const char *reference_kind_name(h3_reference_kind kind) {
    switch (kind) {
    case H3_REFERENCE_IMAGE: return "image";
    case H3_REFERENCE_VIDEO: return "video";
    case H3_REFERENCE_AUDIO: return "audio";
    case H3_REFERENCE_VIDEO_AUDIO: return "video+audio";
    default: return "unknown";
    }
}

static void free_reference(h3_reference *reference) {
    if (!reference) return;
    free((char *)reference->path);
    free((char *)reference->audio_path);
    memset(reference, 0, sizeof(*reference));
}

static int copy_reference(h3_reference *destination,
                          const h3_reference *source) {
    memset(destination, 0, sizeof(*destination));
    *destination = *source;
    destination->path = source->path ? strdup(source->path) : NULL;
    destination->audio_path = source->audio_path ?
        strdup(source->audio_path) : NULL;
    if ((source->path && !destination->path) ||
        (source->audio_path && !destination->audio_path)) {
        free_reference(destination);
        return 0;
    }
    return 1;
}

static void free_references(h3_cli_state *state) {
    for (size_t index = 0; index < state->config->reference_count; index++)
        free_reference(&state->references[index]);
    state->config->reference_count = 0;
    h3_cache_free(state->ctx);
}

static void list_references(const h3_cli_state *state) {
    if (!state->config->reference_count) {
        puts("References: none");
        return;
    }
    size_t picture = 0, video = 0, audio = 0;
    puts("Ordered references:");
    for (size_t index = 0; index < state->config->reference_count; index++) {
        const h3_reference *reference = &state->references[index];
        size_t ordinal = 0;
        const char *label = NULL;
        if (reference->kind == H3_REFERENCE_IMAGE) {
            ordinal = ++picture;
            label = "Picture";
        } else if (reference->kind == H3_REFERENCE_AUDIO) {
            ordinal = ++audio;
            label = "Audio";
        } else {
            ordinal = ++video;
            label = "Video";
            if (reference->kind == H3_REFERENCE_VIDEO_AUDIO ||
                reference->include_embedded_audio) audio++;
        }
        printf("  %zu. %-11s <%s %zu> %s\n", index + 1,
               reference_kind_name(reference->kind), label, ordinal,
               reference->path);
    }
}

/* Counts ordered references the way h3_valid_config does: a video with an
 * embedded soundtrack, or a video+audio pair, also consumes an audio slot.
 * The ordinals mirror list_references' Picture/Video/Audio labels. */
static void count_references(const h3_cli_state *state,
                             size_t *pictures, size_t *videos, size_t *audios) {
    *pictures = *videos = *audios = 0;
    for (size_t index = 0; index < state->config->reference_count; index++) {
        const h3_reference *reference = &state->references[index];
        switch (reference->kind) {
        case H3_REFERENCE_IMAGE:
            (*pictures)++;
            break;
        case H3_REFERENCE_VIDEO:
            (*videos)++;
            if (reference->include_embedded_audio) (*audios)++;
            break;
        case H3_REFERENCE_AUDIO:
            (*audios)++;
            break;
        case H3_REFERENCE_VIDEO_AUDIO:
            (*videos)++;
            (*audios)++;
            break;
        default:
            break;
        }
    }
}

static int reference_is_audio_input(h3_reference_kind kind,
                                    int include_embedded_audio) {
    return kind == H3_REFERENCE_AUDIO || kind == H3_REFERENCE_VIDEO_AUDIO ||
        (kind == H3_REFERENCE_VIDEO && include_embedded_audio);
}

/* Shared add path for !ref-image / !ref-video / !ref-video-audio /
 * !ref-audio. Takes ownership of the strdup'd paths on success and frees
 * them on any failure. */
static void add_reference(h3_cli_state *state, const char *command,
                          h3_reference_kind kind, char *path, char *audio_path,
                          int include_embedded_audio) {
    if (state->first_frame || state->last_frame) {
        fprintf(stderr, "h3: Ref2VA references cannot be combined with frame anchors\n");
        goto fail;
    }
    if (!h3_model(state->ctx)->ref2va_transformer.files) {
        fprintf(stderr, "h3: !%s requires the Ref2VA checkpoint\n", command);
        goto fail;
    }
    size_t pictures, videos, audios;
    count_references(state, &pictures, &videos, &audios);
    if (kind == H3_REFERENCE_IMAGE && pictures >= H3_MAX_IMAGE_REFERENCES) {
        fprintf(stderr, "h3: Ref2VA supports at most %d image references\n",
                H3_MAX_IMAGE_REFERENCES);
        goto fail;
    }
    if ((kind == H3_REFERENCE_VIDEO || kind == H3_REFERENCE_VIDEO_AUDIO) &&
        videos >= H3_MAX_VIDEO_REFERENCES) {
        fprintf(stderr, "h3: Ref2VA supports at most %d video references\n",
                H3_MAX_VIDEO_REFERENCES);
        goto fail;
    }
    if (reference_is_audio_input(kind, include_embedded_audio) &&
        audios >= H3_MAX_AUDIO_REFERENCES) {
        fprintf(stderr, "h3: Ref2VA supports at most %d audio references\n",
                H3_MAX_AUDIO_REFERENCES);
        goto fail;
    }
    if (state->config->reference_count >= H3_MAX_REFERENCES) {
        fprintf(stderr, "h3: Ref2VA supports at most %d ordered references\n",
                H3_MAX_REFERENCES);
        goto fail;
    }
    char *video_path = strdup(path);
    char *sound_path = audio_path ? strdup(audio_path) : NULL;
    if (!video_path || (audio_path && !sound_path)) {
        fprintf(stderr, "h3: out of memory copying reference path\n");
        free(video_path);
        free(sound_path);
        return;
    }
    size_t index = state->config->reference_count++;
    state->references[index] =
        (h3_reference){kind, video_path, sound_path, include_embedded_audio};
    h3_cache_free(state->ctx);
    if (kind == H3_REFERENCE_IMAGE)
        printf("Added reference %zu as <Picture %zu>: %s\n",
               index + 1, pictures + 1, video_path);
    else if (kind == H3_REFERENCE_AUDIO)
        printf("Added reference %zu as <Audio %zu>: %s\n",
               index + 1, audios + 1, video_path);
    else if (kind == H3_REFERENCE_VIDEO_AUDIO)
        printf("Added reference %zu as <Video %zu>: %s (soundtrack: %s)\n",
               index + 1, videos + 1, video_path, sound_path);
    else
        printf("Added reference %zu as <Video %zu>: %s%s\n",
               index + 1, videos + 1, video_path,
               include_embedded_audio ? "" : " (silent)");
    return;
fail:
    free(path);
    free(audio_path);
}

static void add_reference_image(h3_cli_state *state, char *argument) {
    argument = skip_spaces(argument);
    if (!*argument) {
        fprintf(stderr, "Usage: !ref-image PATH\n");
        return;
    }
    if (!validate_anchor(argument)) return;
    add_reference(state, "ref-image", H3_REFERENCE_IMAGE, strdup(argument),
                  NULL, 0);
}

/* "PATH [silent]": a trailing token is only the silent flag when it is
 * literally "silent"; anything else stays part of the path (paths may
 * contain spaces). */
static void add_reference_video(h3_cli_state *state, char *argument) {
    argument = skip_spaces(argument);
    if (!*argument) {
        fprintf(stderr, "Usage: !ref-video PATH [silent]\n");
        return;
    }
    int silent = 0;
    char *space = strrchr(argument, ' ');
    if (space) {
        *space = '\0';
        if (!strcasecmp(skip_spaces(space + 1), "silent") && *argument) {
            silent = 1;
        } else {
            *space = ' ';
        }
    }
    if (!validate_anchor(argument)) return;
    add_reference(state, "ref-video", H3_REFERENCE_VIDEO, strdup(argument),
                  NULL, silent ? 0 : 1);
}

static void add_reference_video_audio(h3_cli_state *state, char *argument) {
    argument = skip_spaces(argument);
    char *space = strrchr(argument, ' ');
    if (!space) {
        fprintf(stderr, "Usage: !ref-video-audio VIDEO AUDIO\n");
        return;
    }
    *space = '\0';
    char *audio = skip_spaces(space + 1);
    if (!*argument || !*audio) {
        fprintf(stderr, "Usage: !ref-video-audio VIDEO AUDIO\n");
        return;
    }
    if (!validate_anchor(argument)) return;
    add_reference(state, "ref-video-audio", H3_REFERENCE_VIDEO_AUDIO,
                  strdup(argument), strdup(audio), 0);
}

static void add_reference_audio(h3_cli_state *state, char *argument) {
    argument = skip_spaces(argument);
    if (!*argument) {
        fprintf(stderr, "Usage: !ref-audio PATH\n");
        return;
    }
    add_reference(state, "ref-audio", H3_REFERENCE_AUDIO, strdup(argument),
                  NULL, 0);
}

static void remove_reference(h3_cli_state *state, char *argument) {
    uint32_t number;
    if (!parse_u32(skip_spaces(argument), 1, 12, &number) ||
        (size_t)number > state->config->reference_count) {
        fprintf(stderr, "Usage: !ref-remove N (see !refs)\n");
        return;
    }
    size_t index = (size_t)number - 1;
    free_reference(&state->references[index]);
    for (size_t next = index + 1; next < state->config->reference_count; next++)
        state->references[next - 1] = state->references[next];
    state->config->reference_count--;
    memset(&state->references[state->config->reference_count], 0,
           sizeof(state->references[0]));
    h3_cache_free(state->ctx);
    printf("Removed reference %d.\n", number);
    list_references(state);
}

/* ---- LoRA sets (config->loras / config->lup_loras) ---------------------
 * The prepared cache key covers every LoRA path and strength, so these
 * setters only mutate the config — no manual cache invalidation. */

static const char *text_enc_name(uint32_t size) {
    switch (size) {
    case H3_TEXT_ENC_8B: return "8b adapter";
    case H3_TEXT_ENC_4B: return "4b adapter";
    default: return "32b";
    }
}

static int parse_float(const char *text, double *value) {
    char *end = NULL;
    errno = 0;
    double parsed = strtod(text, &end);
    while (end && isspace((unsigned char)*end)) end++;
    if (errno || end == text || !end || *end || !isfinite(parsed)) return 0;
    *value = parsed;
    return 1;
}

static int set_float(char *argument, const char *name, double minimum,
                     double maximum, float *slot) {
    argument = skip_spaces(argument);
    if (!*argument) {
        printf("%s: %g\n", name, (double)*slot);
        return 1;
    }
    double value;
    if (!parse_float(argument, &value) || value < minimum || value > maximum) {
        fprintf(stderr, "h3: %s must be in [%g, %g]\n", name, minimum,
                maximum);
        return 0;
    }
    *slot = (float)value;
    printf("%s: %g\n", name, (double)*slot);
    return 1;
}

static void free_lora_set(h3_lora *loras, size_t *count) {
    if (!loras) return;
    for (size_t index = 0; index < *count; index++)
        free(loras[index].path);
    *count = 0;
}

static void list_lora_set(const char *name, const h3_lora *loras,
                          size_t count) {
    if (!count) {
        printf("%s: none\n", name);
        return;
    }
    printf("%s:\n", name);
    for (size_t index = 0; index < count; index++)
        printf("  %zu. %s (strength %g)\n", index + 1,
               loras[index].path ? loras[index].path : "(missing)",
               (double)loras[index].strength);
}

static int validate_lora_path(const char *path) {
    struct stat status;
    if (stat(path, &status) != 0) {
        fprintf(stderr, "h3: LoRA path not found: %s\n", path);
        return 0;
    }
    /* h3_weight_store_open accepts a directory of safetensors shards or a
     * single .safetensors file. */
    size_t length = strlen(path);
    static const char suffix[] = ".safetensors";
    int is_shard = length > sizeof(suffix) - 1 &&
        strcmp(path + length - (sizeof(suffix) - 1), suffix) == 0;
    if (!S_ISDIR(status.st_mode) && !(S_ISREG(status.st_mode) && is_shard)) {
        fprintf(stderr, "h3: LoRA path must be a directory of safetensors "
                        "shards or a .safetensors file: %s\n", path);
        return 0;
    }
    return 1;
}

static void free_loras(h3_cli_state *state, int lup) {
    free_lora_set(lup ? state->config->lup_loras : state->config->loras,
                  lup ? &state->config->lup_lora_count
                      : &state->config->lora_count);
    printf("%s: none\n", lup ? "Lup loras" : "Loras");
}

static void list_loras(h3_cli_state *state, int lup) {
    list_lora_set(lup ? "Lup loras" : "Loras",
                  lup ? state->config->lup_loras : state->config->loras,
                  lup ? state->config->lup_lora_count
                      : state->config->lora_count);
}

/* !lora-add / !lup-lora-add: "PATH [STRENGTH]", strength defaults to 1. */
static void add_lora(h3_cli_state *state, int lup, char *argument) {
    const char *command = lup ? "!lup-lora-add" : "!lora-add";
    h3_lora *loras = lup ? state->config->lup_loras : state->config->loras;
    size_t *count = lup ? &state->config->lup_lora_count
                        : &state->config->lora_count;
    argument = skip_spaces(argument);
    if (!*argument) {
        fprintf(stderr, "Usage: %s PATH [STRENGTH]\n", command);
        return;
    }
    if (*count >= H3_MAX_LORAS) {
        fprintf(stderr, "h3: at most %d LoRAs per set\n", H3_MAX_LORAS);
        return;
    }
    float strength = 1.0f;
    char *space = argument;
    while (*space && !isspace((unsigned char)*space)) space++;
    if (*space) {
        *space = '\0';
        space = skip_spaces(space + 1);
        double value;
        if (!parse_float(space, &value) || value < 0.0 || value > 10.0) {
            fprintf(stderr, "h3: LoRA strength must be in [0, 10]\n");
            return;
        }
        strength = (float)value;
    }
    if (!validate_lora_path(argument)) return;
    char *path = strdup(argument);
    if (!path) {
        fprintf(stderr, "h3: out of memory copying LoRA path\n");
        return;
    }
    /* Grow to the full cap so later adds never reallocate. */
    h3_lora *grown = realloc(loras, H3_MAX_LORAS * sizeof(*grown));
    if (!grown) {
        free(path);
        fprintf(stderr, "h3: out of memory growing the LoRA set\n");
        return;
    }
    if (lup) state->config->lup_loras = grown;
    else state->config->loras = grown;
    grown[*count] = (h3_lora){path, strength};
    (*count)++;
    printf("Added %s %zu: %s (strength %g)\n",
           lup ? "lup LoRA" : "LoRA", *count, path, (double)strength);
}

static void remove_lora(h3_cli_state *state, int lup, char *argument) {
    const char *command = lup ? "!lup-lora-remove" : "!lora-remove";
    h3_lora *loras = lup ? state->config->lup_loras : state->config->loras;
    size_t *count = lup ? &state->config->lup_lora_count
                        : &state->config->lora_count;
    uint32_t number;
    if (!parse_u32(skip_spaces(argument), 1, H3_MAX_LORAS, &number) ||
        (size_t)number > *count) {
        fprintf(stderr, "Usage: %s N (see the list)\n", command);
        return;
    }
    size_t index = (size_t)number - 1;
    free(loras[index].path);
    for (size_t next = index + 1; next < *count; next++)
        loras[next - 1] = loras[next];
    (*count)--;
    memset(&loras[*count], 0, sizeof(loras[0]));
    printf("Removed %s %d.\n", lup ? "lup LoRA" : "LoRA", number);
    list_loras(state, lup);
}

static void set_anchor(h3_cli_state *state, int first, char *argument) {
    argument = skip_spaces(argument);
    char **slot = first ? &state->first_frame : &state->last_frame;
    const char *name = first ? "First" : "Last";
    if (!*argument) {
        printf("%s: %s\n", name, *slot ? *slot : "none");
        return;
    }
    if (!strcasecmp(argument, "free")) {
        free(*slot);
        *slot = NULL;
        h3_cache_free(state->ctx);
        printf("%s: none\n", name);
        return;
    }
    if (state->config->reference_count) {
        fprintf(stderr, "h3: frame anchors cannot be combined with Ref2VA references\n");
        return;
    }
    if (!validate_anchor(argument)) return;
    char *copy = strdup(argument);
    if (!copy) {
        fprintf(stderr, "h3: out of memory copying anchor path\n");
        return;
    }
    free(*slot);
    *slot = copy;
    h3_cache_free(state->ctx);
    printf("%s: %s\n", name, *slot);
}

static int copy_file(const char *source, const char *destination) {
    FILE *input = fopen(source, "rb");
    if (!input) return 0;
    FILE *output = fopen(destination, "wb");
    if (!output) {
        fclose(input);
        return 0;
    }
    unsigned char buffer[1024 * 1024];
    int ok = 1;
    size_t count;
    while ((count = fread(buffer, 1, sizeof(buffer), input)) != 0) {
        if (fwrite(buffer, 1, count, output) != count) {
            ok = 0;
            break;
        }
    }
    if (ferror(input)) ok = 0;
    if (fclose(input) != 0) ok = 0;
    if (fclose(output) != 0) ok = 0;
    return ok;
}

static void open_video(const char *path) {
    pid_t process;
    char *arguments[] = {"open", (char *)path, NULL};
    int status = posix_spawnp(&process, "open", NULL, NULL, arguments, environ);
    if (status != 0)
        fprintf(stderr, "h3: cannot open %s: %s\n", path, strerror(status));
}

static int generate(h3_cli_state *state, const char *prompt,
                    h3_frame_callback on_frame,
                    h3_progress_callback on_progress,
                    void *callback_opaque) {
    char output[H3_CLI_PATH];
    unsigned number = ++state->output_count;
    int length = snprintf(output, sizeof(output), "%s/video-%04u.mp4",
                          state->output_dir, number);
    if (length < 0 || (size_t)length >= sizeof(output)) {
        fprintf(stderr, "h3: output path is too long\n");
        return 0;
    }
    h3_config *config = state->config;
    config->seed = state->random_seed ? random_seed() : state->config->seed;
    config->first_frame = state->first_frame;
    config->last_frame = state->last_frame;
    config->output = output;
    config->preview_denoise = state->show && state->terminal != H3_TERM_NONE;
    on_frame = config->preview_denoise ? cli_frame : NULL;
    on_progress = cli_progress;
    callback_opaque = state;
    state->phase[0] = '\0';
    state->progress_active = 0;
    state->display_failed = 0;
    printf("Seed: %" PRIu64 "\n", config->seed);
    fflush(stdout);
    /* The prompt is per render (typed at h3>, or replayed by !again).
     * h3_generate reads config->prompt; keep it assigned only for the
     * call so a config loaded without a prompt (the REPL launch config)
     * never carries a stale or NULL pointer into the render. */
    char *previous_prompt = config->prompt;
    config->prompt = (char *)prompt;
    struct timespec begin, end;
    clock_gettime(CLOCK_MONOTONIC, &begin);
    h3_result *result = h3_generate(state->ctx, config, on_frame, on_progress, callback_opaque);
    clock_gettime(CLOCK_MONOTONIC, &end);
    config->prompt = previous_prompt;
    if (!result) {
        if (state->progress_active) fputc('\n', stderr);
        fprintf(stderr, "h3: %s\n", h3_last_error(state->ctx));
        return 0;
    }
    h3_result_free(result);
    double elapsed = (double)(end.tv_sec - begin.tv_sec) +
        (double)(end.tv_nsec - begin.tv_nsec) / 1e9;
    snprintf(state->last_output, sizeof(state->last_output), "%s", output);
    free(state->last_prompt);
    state->last_prompt = strdup(prompt);
    printf("Done -> %s [%.2fs]\n", output, elapsed);
    if (state->open_output) open_video(output);
    return 1;
}

static int set_u32(char *argument, const char *name, uint32_t minimum,
                       uint32_t maximum, uint32_t *slot) {
    argument = skip_spaces(argument);
    if (!*argument) {
        printf("%s: %d\n", name, *slot);
        return 1;
    }
    uint32_t value;
    if (!parse_u32(argument, minimum, maximum, &value)) {
        fprintf(stderr, "h3: invalid %s\n", name);
        return 0;
    }
    *slot = value;
    printf("%s: %d\n", name, *slot);
    return 1;
}

static int process_command(h3_cli_state *state, char *line, int *repeat) {
    char *command = skip_spaces(line + 1);
    char *argument = command;
    while (*argument && !isspace((unsigned char)*argument)) argument++;
    if (*argument) *argument++ = '\0';
    argument = skip_spaces(argument);

    if (!strcasecmp(command, "help")) print_help();
    else if (!strcasecmp(command, "status")) print_status(state);
    else if (!strcasecmp(command, "quit") || !strcasecmp(command, "exit"))
        return 1;
    else if (!strcasecmp(command, "again")) {
        if (!state->last_prompt) fprintf(stderr, "h3: no previous prompt\n");
        else *repeat = 1;
    } else if (!strcasecmp(command, "seed")) {
        if (!*argument) {
            if (state->random_seed) puts("Seed: random");
            else printf("Seed: %" PRIu64 "\n", state->config->seed);
        } else if (!strcasecmp(argument, "random") || !strcmp(argument, "-1")) {
            state->random_seed = 1;
            puts("Seed: random");
        } else {
            uint64_t value;
            if (!parse_u64(argument, &value))
                fprintf(stderr, "h3: invalid seed\n");
            else {
                state->config->seed = value;
                state->random_seed = 0;
                printf("Seed: %" PRIu64 "\n", value);
            }
        }
    } else if (!strcasecmp(command, "size")) {
        if (!*argument) printf("Size: %dx%d\n", state->config->width,
                               state->config->height);
        else {
            int width, height;
            if (!parse_size(argument, &width, &height))
                fprintf(stderr, "h3: size must be WxH\n");
            else {
                state->config->width = width;
                state->config->height = height;
                printf("Size: %dx%d\n", width, height);
            }
        }
    } else if (!strcasecmp(command, "render-size")) {
        if (!*argument) {
            if (state->config->render_width)
                printf("Render size: %dx%d\n", state->config->render_width,
                       state->config->render_height);
            else puts("Render size: native");
        } else if (!strcasecmp(argument, "native")) {
            state->config->render_width = state->config->render_height = 0;
            puts("Render size: native");
        } else {
            int width, height;
            if (!parse_size(argument, &width, &height))
                fprintf(stderr, "h3: render size must be WxH or native\n");
            else {
                state->config->render_width = width;
                state->config->render_height = height;
                printf("Render size: %dx%d\n", width, height);
            }
        }
    } else if (!strcasecmp(command, "frames")) {
        set_u32(argument, "Frames", 1, UINT32_MAX, &state->config->frames);
    } else if (!strcasecmp(command, "seconds")) {
        if (!*argument) {
            printf("Seconds: %.3g (%d aligned frames)\n",
                   (double)h3_align_frame_count(state->config->frames) / H3_FPS,
                   h3_align_frame_count(state->config->frames));
        } else {
            char *end = NULL;
            errno = 0;
            double seconds = strtod(argument, &end);
            while (end && isspace((unsigned char)*end)) end++;
            double frames = seconds * H3_FPS;
            if (errno || end == argument || !end || *end ||
                !isfinite(seconds) || seconds <= 0 ||
                frames > INT32_MAX) {
                fprintf(stderr, "h3: invalid duration\n");
            } else {
                state->config->frames = (int)llround(frames);
                printf("Seconds: %.3g (%d aligned frames)\n", seconds,
                       h3_align_frame_count(state->config->frames));
            }
        }
    } else if (!strcasecmp(command, "steps")) {
        set_u32(argument, "Steps", 1, H3_MAX_STEPS, &state->config->steps);
    } else if (!strcasecmp(command, "reuse")) {
        set_u32(argument, "Reuse", 1, 32, &state->config->reuse);
    } else if (!strcasecmp(command, "layers")) {
        set_u32(argument, "Layers", H3_MIN_DIT_LAYERS,
                    H3_DEFAULT_DIT_LAYERS, &state->config->layers);
    } else if (!strcasecmp(command, "core-reuse")) {
        set_u32(argument, "Core reuse", 1, 6, &state->config->core_reuse);
    } else if (!strcasecmp(command, "token-reduction")) {
        int value;
        if (!parse_toggle(argument, state->config->token_reduction, &value))
            fprintf(stderr, "h3: use on or off\n");
        else {
            state->config->token_reduction = value;
            printf("Token reduction: %s\n", value ? "on" : "off");
        }
    } else if (!strcasecmp(command, "sparse")) {
        if (!argument || !*argument) {
            printf("Sparse attention: %s\n", sparse_method_name(
                state->config->sparse));
        } else if (!strcasecmp(argument, "off")) {
            state->config->sparse = H3_SPARSE_OFF;
            printf("Sparse attention: off\n");
        } else if (!strcasecmp(argument, "sol")) {
            state->config->sparse = H3_SPARSE_SOL;
            printf("Sparse attention: sol\n");
        } else if (!strcasecmp(argument, "veda")) {
            state->config->sparse = H3_SPARSE_VEDA;
            printf("Sparse attention: veda\n");
        } else {
            fprintf(stderr, "h3: use off, sol or veda\n");
        }
    } else if (!strcasecmp(command, "veda-sparsity")) {
        if (!argument || !*argument) {
            printf("Veda sparsity: %g\n",
                   (double)state->config->veda_sparsity);
        } else {
            char *end = NULL;
            double value = strtod(argument, &end);
            if (!end || *end || !(value > 0.0) || value > 0.99)
                fprintf(stderr, "h3: Veda sparsity must be in (0, 0.99]\n");
            else {
                state->config->veda_sparsity = (float)value;
                printf("Veda sparsity: %g\n", value);
            }
        }
    } else if (!strcasecmp(command, "sol-tau")) {
        if (!argument || !*argument) {
            printf("Sol tau: %g\n", (double)state->config->sol_tau);
        } else {
            char *end = NULL;
            double value = strtod(argument, &end);
            if (!end || *end || !(value > 0.0))
                fprintf(stderr, "h3: Sol's tau must be positive\n");
            else {
                state->config->sol_tau = (float)value;
                printf("Sol tau: %g\n", value);
            }
        }
    } else if (!strcasecmp(command, "sol-min-tokens")) {
        if (!argument || !*argument) {
            printf("Sol min tokens: %u\n", state->config->sol_min_tokens);
        } else {
            char *end = NULL;
            unsigned long value = strtoul(argument, &end, 10);
            if (!end || *end || value > 0xFFFFFFFFu)
                fprintf(stderr, "h3: Sol min tokens must be a count\n");
            else {
                state->config->sol_min_tokens = (uint32_t)value;
                printf("Sol min tokens: %lu\n", value);
            }
        }
    } else if (!strcasecmp(command, "sol-start-fraction")) {
        if (!argument || !*argument) {
            printf("Sol start fraction: %g\n",
                   (double)state->config->sol_start_fraction);
        } else {
            char *end = NULL;
            double value = strtod(argument, &end);
            if (!end || *end || !(value >= 0.0) || value >= 1.0)
                fprintf(stderr,
                        "h3: Sol's dense-start fraction must be in [0, 1)\n");
            else {
                state->config->sol_start_fraction = (float)value;
                printf("Sol start fraction: %g\n", value);
            }
        }
    } else if (!strcasecmp(command, "ssd-streaming")) {
        int value;
        if (!parse_toggle(argument, state->config->ssd_streaming, &value))
            fprintf(stderr, "h3: use on or off\n");
        else if (value && state->config->use_int8_row_fc2)
            fprintf(stderr,
                    "h3: disable !int8-row-fc2 before SSD streaming\n");
        else {
            state->config->ssd_streaming = value;
            printf("SSD streaming: %s\n", value ? "on" : "off");
        }
    } else if (!strcasecmp(command, "use-int8-row-fc2")) {
        int value;
        if (!parse_toggle(argument, state->config->use_int8_row_fc2, &value))
            fprintf(stderr, "h3: use on or off\n");
        else if (value && state->config->ssd_streaming)
            fprintf(stderr,
                    "h3: disable !ssd-streaming before int8 row FC2\n");
        else {
            state->config->use_int8_row_fc2 = value;
            printf("FC2 int8 row scaling: %s\n", value ? "on" : "off");
        }
    } else if (!strcasecmp(command, "reference-rope")) {
        int value;
        if (!parse_toggle(argument, state->config->use_reference_rope, &value))
            fprintf(stderr, "h3: use on or off\n");
        else {
            state->config->use_reference_rope = value;
            printf("Reference spatial RoPE: %s\n", value ? "on" : "off");
        }
    } else if (!strcasecmp(command, "first")) set_anchor(state, 1, argument);
    else if (!strcasecmp(command, "last")) set_anchor(state, 0, argument);
    else if (!strcasecmp(command, "ref-image"))
        add_reference_image(state, argument);
    else if (!strcasecmp(command, "ref-video"))
        add_reference_video(state, argument);
    else if (!strcasecmp(command, "ref-video-audio"))
        add_reference_video_audio(state, argument);
    else if (!strcasecmp(command, "ref-audio"))
        add_reference_audio(state, argument);
    else if (!strcasecmp(command, "refs")) {
        if (!*argument) list_references(state);
        else if (!strcasecmp(argument, "free")) {
            free_references(state);
            puts("References: none");
        } else fprintf(stderr, "h3: use !refs or !refs free\n");
    } else if (!strcasecmp(command, "ref-remove"))
        remove_reference(state, argument);
    else if (!strcasecmp(command, "text-enc")) {
        if (!*argument)
            printf("Text encoder: %s\n",
                   text_enc_name(state->config->text_enc_size));
        else if (!strcasecmp(argument, "32b")) {
            state->config->text_enc_size = H3_TEXT_ENC_32B;
            puts("Text encoder: 32b");
        } else if (!strcasecmp(argument, "8b")) {
            state->config->text_enc_size = H3_TEXT_ENC_8B;
            puts("Text encoder: 8b adapter");
        } else if (!strcasecmp(argument, "4b")) {
            state->config->text_enc_size = H3_TEXT_ENC_4B;
            puts("Text encoder: 4b adapter");
        } else
            fprintf(stderr, "h3: use 32b, 8b or 4b\n");
    } else if (!strcasecmp(command, "f16-dit")) {
        int value;
        if (!parse_toggle(argument, state->config->use_f16_dit, &value))
            fprintf(stderr, "h3: use on or off\n");
        else {
            state->config->use_f16_dit = value;
            printf("F16 DiT: %s\n", value ? "on" : "off");
        }
    } else if (!strcasecmp(command, "use-bf16-enc")) {
        int value;
        if (!parse_toggle(argument, state->config->use_bf16_enc, &value))
            fprintf(stderr, "h3: use on or off\n");
        else {
            state->config->use_bf16_enc = value;
            printf("Encoder bf16: %s\n", value ? "on" : "off");
        }
    } else if (!strcasecmp(command, "use-bf16-dec")) {
        int value;
        if (!parse_toggle(argument, state->config->use_bf16_dec, &value))
            fprintf(stderr, "h3: use on or off\n");
        else {
            state->config->use_bf16_dec = value;
            printf("Decoder bf16: %s\n", value ? "on" : "off");
        }
    } else if (!strcasecmp(command, "lora")) {
        if (!*argument || !strcasecmp(argument, "list")) list_loras(state, 0);
        else if (!strcasecmp(argument, "free")) free_loras(state, 0);
        else fprintf(stderr, "h3: use !lora, !lora list or !lora free\n");
    } else if (!strcasecmp(command, "lora-add"))
        add_lora(state, 0, argument);
    else if (!strcasecmp(command, "lora-remove"))
        remove_lora(state, 0, argument);
    else if (!strcasecmp(command, "lup")) {
        int value;
        if (!parse_toggle(argument, state->config->lup_config.enabled, &value))
            fprintf(stderr, "h3: use on or off\n");
        else {
            state->config->lup_config.enabled = value;
            printf("Latent upscaler: %s\n", value ? "on" : "off");
        }
    } else if (!strcasecmp(command, "lup-scale"))
        set_float(argument, "lup scale", 1.0, 4.0,
                  &state->config->lup_config.scale);
    else if (!strcasecmp(command, "lup-denoise")) {
        if (!*argument)
            printf("lup denoise: %g\n",
                   (double)state->config->lup_config.denoise);
        else {
            double value;
            if (parse_float(argument, &value) && value > 0.0 && value <= 1.0) {
                state->config->lup_config.denoise = (float)value;
                printf("lup denoise: %g\n", value);
            } else
                fprintf(stderr, "h3: lup denoise must be in (0, 1]\n");
        }
    } else if (!strcasecmp(command, "lup-steps"))
        set_u32(argument, "lup steps", 2, H3_MAX_STEPS,
                &state->config->lup_config.steps);
    else if (!strcasecmp(command, "lup-shift"))
        set_u32(argument, "lup shift", 1, 64,
                &state->config->lup_config.shift);
    else if (!strcasecmp(command, "lup-start-offset")) {
        if (!*argument)
            printf("lup start offset: %g\n",
                   (double)state->config->lup_config.start_offset);
        else {
            double value;
            if (parse_float(argument, &value) && value >= 0.0 && value < 1.0) {
                state->config->lup_config.start_offset = (float)value;
                printf("lup start offset: %g\n", value);
            } else
                fprintf(stderr,
                        "h3: lup start offset must be in [0, 1)\n");
        }
    } else if (!strcasecmp(command, "lup-lora")) {
        if (!*argument || !strcasecmp(argument, "list")) list_loras(state, 1);
        else if (!strcasecmp(argument, "free")) free_loras(state, 1);
        else fprintf(stderr, "h3: use !lup-lora, !lup-lora list or "
                             "!lup-lora free\n");
    } else if (!strcasecmp(command, "lup-lora-add"))
        add_lora(state, 1, argument);
    else if (!strcasecmp(command, "lup-lora-remove"))
        remove_lora(state, 1, argument);
    else if (!strcasecmp(command, "show")) {
        int value;
        if (!parse_toggle(argument, state->show, &value))
            fprintf(stderr, "h3: use on or off\n");
        else if (value && state->terminal == H3_TERM_NONE)
            fprintf(stderr, "h3: no supported graphical terminal detected\n");
        else {
            state->show = value;
            printf("Show: %s\n", value ? "on" : "off");
        }
    } else if (!strcasecmp(command, "zoom")) {
        uint32_t value;
        if (!parse_u32(argument, 1, UINT32_MAX, &value) ||
            !h3_terminal_set_zoom(value)) fprintf(stderr, "h3: invalid zoom\n");
        else printf("Zoom: %dx\n", value);
    } else if (!strcasecmp(command, "preview-mode")) {
        if (!*argument)
            printf("Preview mode: %s\n", state->config->preview_mode ==
                   H3_PREVIEW_ESTIMATE ? "estimate" : "raw");
        else if (!strcasecmp(argument, "raw")) {
            state->config->preview_mode = H3_PREVIEW_RAW;
            puts("Preview mode: raw");
        } else if (!strcasecmp(argument, "estimate")) {
            state->config->preview_mode = H3_PREVIEW_ESTIMATE;
            puts("Preview mode: estimate");
        } else fprintf(stderr, "h3: use raw or estimate\n");
    } else if (!strcasecmp(command, "open")) {
        int value;
        if (!parse_toggle(argument, state->open_output, &value))
            fprintf(stderr, "h3: use on or off\n");
        else {
            state->open_output = value;
            printf("Open: %s\n", value ? "on" : "off");
        }
    } else if (!strcasecmp(command, "output")) {
        if (!*argument) printf("Output: %s\n", state->output_dir);
        else if (!set_directory(state->output_dir, argument))
            fprintf(stderr, "h3: cannot use output directory %s: %s\n",
                    argument, strerror(errno));
        else printf("Output: %s\n", state->output_dir);
    } else if (!strcasecmp(command, "save")) {
        if (!state->last_output[0]) fprintf(stderr, "h3: no video to save\n");
        else {
            char destination[H3_CLI_PATH];
            if (*argument) snprintf(destination, sizeof(destination), "%s", argument);
            else snprintf(destination, sizeof(destination), "h3-%ld.mp4", (long)time(NULL));
            if (!copy_file(state->last_output, destination))
                fprintf(stderr, "h3: cannot save %s: %s\n", destination,
                        strerror(errno));
            else printf("Saved: %s\n", destination);
        }
    } else if (!strcasecmp(command, "cache")) {
        if (!strcasecmp(argument, "free")) {
            h3_cache_free(state->ctx);
            puts("Cache freed.");
        } else if (*argument) {
            fprintf(stderr, "h3: use !cache or !cache free\n");
        } else {
            h3_cache_info info;
            h3_cache_get_info(state->ctx, &info);
            printf("Cache: embeddings %zu (%.1f MiB), DiT %s, video VAE %s\n",
                   info.embedding_entries,
                   (double)info.embedding_bytes / (1024.0 * 1024.0),
                   info.prepared_dit ? "resident" : "empty",
                   info.video_decoder ? "resident" : "empty");
        }
    } else {
        fprintf(stderr, "h3: unknown command; type !help\n");
    }
    return 0;
}

int h3_cli_run(h3_ctx *ctx, h3_config *initial, int show) {
    h3_cli_state state;
    memset(&state, 0, sizeof(state));
    state.ctx = ctx;
    h3_cache_set_enabled(ctx, 1);
    state.model_dir = initial->model_dir;
    state.config = initial;
    h3_reference *initial_references = initial->references;
    size_t initial_reference_count = initial->reference_count;
    state.config->references = state.references;
    state.config->reference_count = 0;
    state.config->output = NULL;
    state.config->first_frame = NULL;
    state.config->last_frame = NULL;
    h3_frame_callback on_frame = NULL;
    h3_progress_callback on_progress = NULL;
    void *callback_opaque = NULL;
    state.random_seed = (initial->seed < 0);
    state.terminal = h3_terminal_detect();
    state.show = show && state.terminal != H3_TERM_NONE;
    if (initial->first_frame) state.first_frame = strdup(initial->first_frame);
    if (initial->last_frame) state.last_frame = strdup(initial->last_frame);
    if ((initial->first_frame && !state.first_frame) ||
        (initial->last_frame && !state.last_frame) ||
        initial_reference_count > 12 ||
        (initial_reference_count && !initial_references)) {
        fprintf(stderr, "h3: cannot copy initial interactive inputs\n");
        free(state.first_frame);
        free(state.last_frame);
        return 1;
    }
    for (size_t index = 0; index < initial_reference_count; index++) {
        if (!copy_reference(&state.references[index],
                            &initial_references[index])) {
            fprintf(stderr, "h3: cannot copy initial reference %zu\n",
                    index + 1);
            free_references(&state);
            free(state.first_frame);
            free(state.last_frame);
            return 1;
        }
        state.config->reference_count++;
    }
    snprintf(state.output_dir, sizeof(state.output_dir), "/tmp/h3-XXXXXX");
    if (!mkdtemp(state.output_dir)) {
        fprintf(stderr, "h3: cannot create session directory: %s\n",
                strerror(errno));
        free(state.first_frame);
        free(state.last_frame);
        free_references(&state);
        return 1;
    }

    char history[H3_CLI_PATH] = {0};
    const char *user_home = getenv("HOME");
    if (user_home && strlen(user_home) + sizeof("/.h3_history") < sizeof(history)) {
        snprintf(history, sizeof(history), "%s/.h3_history", user_home);
        linenoiseHistoryLoad(history);
    }
    linenoiseHistorySetMaxLen(500);
    linenoiseSetMultiLine(1);

    printf("H3 Interactive Mode\nModel: %s\nOutputs: %s\n", initial->model_dir,
           state.output_dir);
    if (show && state.terminal == H3_TERM_NONE)
        puts("Display unavailable in this terminal.");
    puts("Type a prompt to generate video; !help lists commands.");
    print_status(&state);

    char *line;
    while ((line = linenoise("h3> ")) != NULL) {
        trim_trailing(line);
        char *input = skip_spaces(line);
        if (*input) {
            linenoiseHistoryAdd(input);
            int repeat = 0;
            int quit = *input == '!' ? process_command(&state, input, &repeat) : 0;
            if (quit) {
                free(line);
                break;
            }
            if (repeat) {
                char *prompt = strdup(state.last_prompt);
                if (!prompt) fprintf(stderr, "h3: out of memory copying prompt\n");
                else {
                    generate(&state, prompt, on_frame, on_progress, callback_opaque);
                    free(prompt);
                }
            }
            else if (*input != '!') generate(&state, input, on_frame, on_progress, callback_opaque);
        }
        free(line);
    }
    if (*history) linenoiseHistorySave(history);
    free(state.first_frame);
    free(state.last_frame);
    free(state.last_prompt);
    free_lora_set(state.config->loras, &state.config->lora_count);
    free_lora_set(state.config->lup_loras, &state.config->lup_lora_count);
    free_references(&state);
    puts("Goodbye.");
    return 0;
}
