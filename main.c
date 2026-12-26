#include "h3.h"
#include "h3_cli.h"
#include "h3_config.h"
#include "h3_terminal.h"

#include <ctype.h>
#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

static void usage(const char *program) {
    fprintf(stderr,
        "Usage: %s --config CONFIG_FILE\n"
        "       %s --help\n\n"
        "Description:\n"
        "  MiniMax-H3 inference harness driven by a JSON configuration file.\n\n"
        "Supported JSON Configuration Keys:\n"
        "  • Paths:\n"
        "      \"model-dir\"          MiniMax-H3 local directory (required: string)\n"
        "      \"output\"             Output MP4 path (string)\n"
        "  • Prompt:\n"
        "      \"prompt\"             Raw H3 prompt (required: string)\n"
        "  • Resolution:\n"
        "      \"width\"              Output width (default: 864)\n"
        "      \"height\"             Output height (default: 480)\n"
        "      \"render-width\"       Lower internal model width (optional)\n"
        "      \"render-height\"      Lower internal model height (optional)\n"
        "  • Timing:\n"
        "      \"frames\"             Requested frames (default: 56)\n"
        "      \"seconds\"            Requested duration at 24 fps (instead of frames)\n"
        "  • Iteration:\n"
        "      \"steps\"              Denoising passes (default: 20)\n"
        "      \"reuse\"              Denoiser reuse: 1 close, 2 fast, 3 aggressive\n"
        "      \"reuse-steps\"        Custom reuse schedule: increasing step\n"
        "                            indices incl. 0 and the last step\n"
        "      \"layers\"             DiT blocks: 50 exact, 45 fast, 40 aggressive\n"
        "      \"core-reuse\"         Core refresh: 1 exact, 4 fast, 6 aggressive\n"
        "  • Seed:\n"
        "      \"seed\"               Random seed (default: 42)\n"
        "  • References:\n"
        "      \"first-frame\"        First-frame conditioning image path\n"
        "      \"last-frame\"         Last-frame conditioning image path\n"
        "      \"ref-image-size\"     Image sizing: \"match\" (default) or \"max\"\n"
        "      \"references\"         Array of conditioning reference objects (max 12):\n"
        "                             - {\"type\": \"image\", \"path\": \"...\"}\n"
        "                             - {\"type\": \"video\", \"path\": \"...\", \"audio\": true/false}\n"
        "                             - {\"type\": \"video-audio\", \"path\": \"...\", \"audio-path\": \"...\"}\n"
        "                             - {\"type\": \"audio\", \"path\": \"...\"}\n"
        "      \"frames-dir\"         Write generated frames as PPM files path\n"
        "  • Preview:\n"
        "      \"show\"               Display a frame after every denoising step (M5) (bool)\n"
        "      \"zoom\"               Terminal image zoom (default: 1.0)\n"
        "      \"preview-frames\"     Decode N frames from middle chunk per step\n"
        "      \"preview-mode\"       Preview reconstruction: \"raw\" or \"estimate\"\n"
        "  • Text Encoder Adapter:\n"
        "      \"text-enc-size\"      Text encoder size: \"32b\" (default), \"8b\", or \"4b\"\n"
        "  • Float16 Support (M1):\n"
        "      \"use-f16-dit\"        Use f16 for dit blocks (bool)\n"
        "  • BFloat16 VAE (default on; f32 is the escape hatch):\n"
        "      \"use-bf16-enc\"       bf16 video VAE encoder route (bool)\n"
        "      \"use-bf16-dec\"       bf16 video VAE decoder route (bool)\n"
        "  • Loras:\n"
        "      \"loras\"              LoRA objects {\"path\": \"...\", \"strength\": 1.0}, max 8\n"
        "  • Latent Upscaler:\n"
        "      \"lup-enabled\"        Enable latent upscaler (bool)\n"
        "      \"lup-scale\"          Latent upscaler scale (default: 1.0)\n"
        "      \"lup-denoise\"        Latent upscaler schedule denoise (default: 0.75)\n"
        "      \"lup-steps\"          Latent upscaler hi-res steps (default: 3)\n"
        "      \"lup-shift\"          Latent upscaler video sigma shift (default: 6.0)\n"
        "      \"lup-start-offset\"   Latent upscaler explicit Step-0 index offset (default: 0.5)\n"
        "  • Memory Optimization:\n"
        "      \"token-reduction\"    Reduce token count (default: false)\n"
        "      \"ssd-streaming\"      Stream DiT layers from disk (default: false)\n",
        program, program);
    /* The key list outgrew one ISO C99 string literal; the tail prints
     * separately so no literal crosses the limit. */
    fprintf(stderr,
        "  • Sparse Attention:\n"
        "      \"sparse\"             Block-sparse attention: \"off\", \"sol\" or\n"
        "                            \"veda\" (default: \"off\")\n"
        "      \"sol-tau\"            Sol: routing threshold in std deviations\n"
        "                            (default: 1.3)\n"
        "      \"sol-min-tokens\"     Sol: shorter sequences stay dense\n"
        "                            (default: 12288)\n"
        "      \"sol-start-fraction\"  Sol: fraction of steps dense before\n"
        "                            sparse (default: 0.2)\n"
        "      \"veda-predictor\"     Veda predictor bundle path (default: the\n"
        "                            released bundle under <model-dir>/veda/)\n"
        "      \"veda-sparsity\"      Fraction of video tiles dropped (default: 0.9)\n"
        "      \"veda-reference-sparsity\"  Reference budget; 0 keeps references\n"
        "                            dense-global (default: 0)\n"
        "  • Tensor ops (M5 Metal 4) (default on; hardware-gated — these\n"
        "                            keys can only darken the tensor-op\n"
        "                            surface, never enable it elsewhere)\n"
        "      \"use-tensor-ops\"    Master switch for the tensor-op routes\n"
        "                            (false: all non-tensor-op paths)\n"
        "      \"tensor-ops-mode\"  Active routes: \"attn\", \"qkv\", \"qkv-attn\"\n"
        "                            (default) or \"mlp\"\n"
        "  • int8 (M5) & Fallback Paths (int8 routes default on where the\n"
        "                            hardware allows; set false to fall\n"
        "                            back)\n"
        "      \"use-int8-row-fc2\"   Faster one-scale int8 FC2 (M5)\n"
        "      \"use-reference-rope\" Disable native 256 RoPE adaptation\n"
        "      \"use-int8-mlp\"  int8 MLP (false: BF16/MPS MLP)\n"
        "      \"use-int8-qkv\"  int8 QKV projection (false: BF16 QKV)\n"
        "      \"use-int8-attention-out\"  int8 attention output\n"
        "      \"use-int8-fused-inputs\"  Fuse int8 input quantizers\n"
        "                            (false: keep standalone quantizers)\n"
        "      \"use-int8-cached-scales\"  Cache projection scales\n"
        "                            (false: reread them)\n"
        "      \"use-int8-fc1-known-k\"  Known-K FC1 specialization\n"
        "                            (false: runtime-bound K loop)\n"
        "      \"use-int8-128t-quantizer\"  128-thread group quantizer\n"
        "                            (false: force 256-thread)\n"
        "      \"use-int8-fused-qkv-rope\"  Fuse RoPE into int8 QKV\n"
        "                            (false: keep separate Q/K norm/RoPE)\n"
        "      \"use-int8-vector-qkv-rms\"  Vectorized Q/K RMS loads\n"
        "                            (false: scalar loads)\n"
        "      \"use-int8-head-major-attention-out\"  Head-major SDPA output\n"
        "                            (false: restore SDPA transpose)\n"
        "  • Utility:\n"
        "      \"profile\"            Print per-phase Metal timing and allocation data (bool)\n"
        "      \"info\"               Inspect model/device without mapping weights (bool)\n\n"
        "  -c, --config CONFIG_FILE Configuration file path\n"
        "  -h, --help               Show this help\n");
}

static double gib(uint64_t bytes) {
    return (double)bytes / (1024.0 * 1024.0 * 1024.0);
}

static void print_component(const char *label, const h3_component_info *item) {
    printf("  %-18s %2zu files  %4zu tensors  %7.3f GiB\n",
           label, item->files, item->tensors, gib(item->tensor_bytes));
}

static void print_info(const h3_ctx *ctx) {
    const h3_device_info *device = h3_device(ctx);
    const h3_model_info *model = h3_model(ctx);
    printf("h3-metal %s\n", H3_VERSION);
    printf("Device: %s (%s)\n", device->name, device->architecture);
    printf("  physical memory       %.1f GiB\n", gib(device->physical_memory));
    printf("  recommended GPU set   %.1f GiB\n", gib(device->recommended_working_set));
    printf("  max Metal buffer      %.1f GiB\n", gib(device->max_buffer_length));
    printf("  Apple GPU family      %d\n", device->apple_gpu_family);
    printf("  Metal 4               %s\n", device->metal4 ? "yes" : "no");
    printf("  unified memory        %s\n", device->unified_memory ? "yes" : "no");
    printf("Native checkpoint inventory (header-only):\n");
    print_component("Qwen3-VL encoder", &model->text_encoder);
    print_component("FL2VA DiT", &model->fl2va_transformer);
    print_component("Ref2VA DiT", &model->ref2va_transformer);
    print_component("video VAE", &model->video_vae);
    print_component("audio VAE", &model->audio_vae);
}

typedef struct {
    char phase[64];
    int active;
    int completed;
    int total;
    h3_terminal_protocol terminal;
    int display_failed;
    const char *frames_dir;
    int frame_write_failed;
} cli_state;

static int cli_progress(const char *phase, int completed, int total,
                        void *opaque) {
    cli_state *state = opaque;
    if (!strcmp(state->phase, phase) && state->completed == completed &&
        state->total == total) return 0;
    if (strcmp(state->phase, phase)) {
        if (state->active) fputc('\n', stderr);
        snprintf(state->phase, sizeof(state->phase), "%s", phase);
    }
    state->completed = completed;
    state->total = total;
    state->active = completed < total;
    fprintf(stderr, "\r%-25s %4d/%-4d", phase, completed, total);
    if (!state->active) fputc('\n', stderr);
    fflush(stderr);
    return 0;
}

static int cli_frame(const h3_frame *frame, void *opaque) {
    cli_state *state = opaque;
    int preview = frame->denoise_step >= 0;
    if (!preview && state->frames_dir && !state->frame_write_failed) {
        char path[1024];
        int length = snprintf(path, sizeof(path), "%s/frame-%04d.ppm",
                              state->frames_dir, frame->frame_index);
        FILE *output = length > 0 && (size_t)length < sizeof(path) ?
            fopen(path, "wb") : NULL;
        if (!output ||
            fprintf(output, "P6\n%d %d\n255\n", frame->width,
                    frame->height) < 0) {
            fprintf(stderr, "h3: cannot write frame %d to %s\n",
                    frame->frame_index, state->frames_dir);
            if (output) fclose(output);
            state->frame_write_failed = 1;
        } else {
            size_t row_bytes = (size_t)frame->width * 3;
            for (int row = 0; row < frame->height; row++) {
                if (fwrite(frame->rgb + (size_t)row * frame->stride, 1,
                           row_bytes, output) != row_bytes) {
                    state->frame_write_failed = 1;
                    break;
                }
            }
            if (fclose(output) != 0) state->frame_write_failed = 1;
            if (state->frame_write_failed)
                fprintf(stderr, "h3: incomplete frame %d in %s\n",
                        frame->frame_index, state->frames_dir);
        }
    }
    if (state->frame_write_failed) return 1;
    if (state->display_failed || state->terminal == H3_TERM_NONE) return 0;
    if (state->active) {
        fputc('\n', stderr);
        state->active = 0;
    }
    if (preview)
        fprintf(stderr,
                "h3: denoise preview %d/%d, video frame %d/%d via %s\n",
                frame->denoise_step + 1, frame->denoise_steps,
                frame->frame_index + 1, frame->frame_count,
                h3_terminal_protocol_name(state->terminal));
    else
        fprintf(stderr, "h3: frame %d/%d via %s\n", frame->frame_index + 1,
                frame->frame_count,
                h3_terminal_protocol_name(state->terminal));
    char error[256];
    if (!h3_terminal_display_rgb24(state->terminal, frame->rgb,
                                   frame->width, frame->height, frame->stride,
                                   error, sizeof(error))) {
        fprintf(stderr, "h3: terminal display disabled: %s\n", error);
        state->display_failed = 1;
    }
    return 0;
}

static const struct option options[] = {
    {"config", required_argument, NULL, 'c'},
    {"help", no_argument, NULL, 'h'},
    {NULL, 0, NULL, 0}
};

int main(int argc, char **argv) {
    char *output_default = "outputs/h3.mp4";
    h3_frame_callback on_frame;
    h3_progress_callback on_progress;
    void *callback_opaque;
    cli_state cli = {{0}, 0, -1, -1, H3_TERM_NONE, 0, NULL, 0};

    char *config_path = NULL;
    int option;
    while ((option = getopt_long(argc, argv, "c:h", options, NULL)) != -1) {
        switch (option) {
            case 'c':
                config_path = optarg;
                break;
            case 'h':
                usage(argv[0]);
                return 0;
            default:
                usage(argv[0]);
                return 2;
        }
    }

    h3_config *config = h3_config_load(config_path);
    if (!config || !config->model_dir) {
        usage(argv[0]);
        return 2;
    }
    if (config->steps >= 2 && config->steps <= 7 && config->reuse > 1) {
        fprintf(stderr, "h3: warning: reuse with only %d denoising steps leaves very "
                        "few fresh model evaluations\n", config->steps);
    }
    if (config->frames_dir && mkdir(config->frames_dir, 0755) != 0 &&
        errno != EEXIST) {
        fprintf(stderr, "h3: cannot create frames directory %s: %s\n",
                config->frames_dir, strerror(errno));
        return 1;
    }
    h3_ctx *ctx = h3_load_dir(config->model_dir);
    if (!ctx) {
        fprintf(stderr, "h3: %s\n", h3_last_error(NULL));
        return 1;
    }
    if (config->info) print_info(ctx);
    if (config->prompt) {
        if (!config->output) config->output = output_default;
        on_progress = cli_progress;
        callback_opaque = &cli;
        if (config->frames_dir) on_frame = cli_frame;
        if (config->show) {
            cli.terminal = h3_terminal_detect();
            if (cli.terminal == H3_TERM_NONE) {
                fprintf(stderr, "h3: warning: show needs Kitty, Ghostty, "
                        "iTerm2, WezTerm, or Konsole\n");
            } else {
                fprintf(stderr, "h3: graphical output uses %s\n",
                        h3_terminal_protocol_name(cli.terminal));
                on_frame = cli_frame;
                config->preview_denoise = 1;
            }
        }
        h3_result *result = h3_generate(ctx, config, on_frame, on_progress, callback_opaque);
        if (!result) {
            if (cli.active) fputc('\n', stderr);
            fprintf(stderr, "h3: %s\n", h3_last_error(ctx));
            h3_free(ctx);
            return 1;
        }
        h3_result_free(result);
        if (config->output && *config->output) fprintf(stderr, "h3: wrote %s\n", config->output);
        if (cli.frames_dir)
            fprintf(stderr, "h3: wrote frames to %s\n", cli.frames_dir);
    } else if (!config->info) {
        int cli_status = h3_cli_run(ctx, config, config->show);
        h3_free(ctx);
        return cli_status;
    }
    h3_free(ctx);
    return 0;
}
