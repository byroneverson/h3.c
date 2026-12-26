# h3.c (Fork)

> **Notice:** This is an expanded fork of [`antirez/h3.c`](https://github.com/antirez/h3.c) featuring optimized performance, flexible text encoders, and enhanced generation pipelines.

## Configuring the h3 binary

The binary is driven by a single JSON configuration file:

```sh
./build/h3 --config config.json      # or: ./build/h3 -c config.json
```

Only `"model-dir"` and `"prompt"` are required (`"output"` defaults to
`outputs/h3.mp4`); every other key is optional and falls back to a built-in
default. Unknown keys produce a warning. A config without `"prompt"` starts an
interactive session instead of a one-shot generation. `./build/h3 --help` prints the
full key reference. Minimal example:

```json
{
  "model-dir": "./MiniMax-H3",
  "prompt": "A red fox walks through fresh snow in a pine forest.",
  "output": "outputs/fox.mp4",
  "width": 512,
  "height": 512,
  "frames": 22,
  "steps": 20
}
```

Development and A/B measurement instruments are exposed as `"dev-*"` keys
(for example `"dev-disable-veda": true` or `"dev-gpu-sampler-window": 0`);
they replace the old `H3_*` environment variables. All default to the old
env-unset behavior and none is needed to describe an ordinary run — the
prefix marks the whole set as development-only. The prepared-DiT cache key
includes any set `"dev-*"` values, so flipping one can never collide with a
cached output.

## Key Features & Modifications

* **F16 DiT Support**: Native FP16 precision support for the Diffusion Transformer (DiT) utilizing exact-math overflow protection. Originally created to enable fast execution on NVIDIA GPUs (such as Volta/V100) that lack native BF16 tensor core support. Adapted for use with the Apple M1 due to lack of native bf16 support.
  *(Based on [Amduraznak/minimax-h3-fp16-fix](https://github.com/Amduraznak/minimax-h3-fp16-fix))*

  Usage:
  ```json
  { "use-f16-dit": true }
  ```

* **LoRA Support**: Built-in functionality for loading and applying Low-Rank Adaptation weights dynamically during inference, specifically targeted to support LoRAs from larryvrh. Only tested with `minimax_h3_turbo_v4_step600.safetensors`.
  *(Based on [larryvrh/MiniMax-H3-Turbo-Lora](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora))*

  Usage — up to 8 LoRAs, each with an optional `strength` (default 1.0).
  A `path` is either a single `.safetensors` file or a directory of
  safetensors shards. `strength` scales the LoRA's contribution to every
  merged weight; `0` skips the LoRA entirely:
  ```json
  {
    "loras": [
      { "path": "./MiniMax-H3/FL2VA/transformer/minimax_h3_turbo_v4_step600.safetensors", "strength": 1.0 }
    ]
  }
  ```

* **Text Encoder Adapter**: Allows the use of smaller Qwen3-VL variants (such as Qwen3-VL-4B and Qwen3-VL-8B) instead of the default text encoder, which used Qwen3-VL-32B.
  *(Based on [NicoLab28/ClipProj-MiniMax-H3](https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3))*

  Usage:
  - Select the encoder size with `"text-enc-size"`: `"32b"` (default), `"8b"`, or `"4b"`. The model is loaded from `FL2VA/text_encoder_8b` (or `Ref2VA/text_encoder_8b`, likewise `_4b`) relative to `"model-dir"`.
  - The adapter safetensors are loaded from a fixed `adapter` subfolder inside that directory, e.g. `./MiniMax-H3/FL2VA/text_encoder_4b/adapter/`. No path key is needed.
  - The ClipProj "-mlp" variant is currently unsupported; tested with "mmh3-4b-ClipProj-v3.1.safetensors" and "mmh3-8b-ClipProj-v3.1.safetensors" only.

  ```json
  { "text-enc-size": "4b" }
  ```

* **Latent Upscaler**: Integrated latent upscaling capabilities (`h3_lup`) that bypass costly full VAE encode/decode cycles to accelerate high-resolution video frame generation.
  *(Based on [LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler))*

  Usage:
  ```json
  {
    "lup-enabled": true,
    "lup-scale": 1.0,
    "lup-denoise": 0.75,
    "lup-steps": 3,
    "lup-shift": 6.0,
    "lup-start-offset": 0.5
  }
  ```
  (values shown are the defaults)

  `"lup-loras"` optionally configures a separate hi-res LoRA set (same
  shape as `"loras"`) applied after the upscale transition. When it is
  identical to `"loras"` (paths and strengths), the resident merged
  transformer core survives the transition; otherwise the core reloads
  with the hi-res merge.

* **Denoising Previews**: Watch generation evolve in a graphical terminal (Kitty/Ghostty/iTerm2/WezTerm/Konsole).
  - `"show": true` displays a frame after every denoising step (adds preview decode time and temporary model residency).
  - `"preview-mode"`: `"raw"` (default) shows the literal noisy sample; `"estimate"` reconstructs the estimated clean sample (x0), so a recognizable subject appears within the first couple of steps. Final output is unaffected by this choice.
  - `"preview-frames": N` decodes N consecutive frames from the middle temporal chunk per step (default 1, the middle frame only).
  - `"zoom"` scales terminal display for HiDPI screens.

  ```json
  { "show": true, "preview-mode": "estimate", "preview-frames": 1, "zoom": 2.0 }
  ```

---

# h3-metal

Native MiniMax-H3 inference for Apple Silicon. The project is being built as a
sequence of working vertical slices: deterministic host/model metadata first,
then portable Metal block parity, prompt encoding, prompt-to-video/audio, and
first/last-frame conditioning and then ordered references.

Prompt-to-video/audio, first/last-frame conditioning, and ordered Ref2VA
image/video/audio references work end to end. The current work is incremental
H3-specific Metal performance and memory optimization on M3 Max and M5 Max.

## Tutorial

This fork drives the binary with a single JSON configuration file. All
examples below assume the Hugging Face snapshot is in `./MiniMax-H3` and that
FFmpeg and FFprobe are available on `PATH`. Each example shows a **delta**:
only the config keys that matter for that example, merged into the base
config. Everything else uses built-in defaults; `./build/h3 --help` is the complete
key reference and unknown keys produce a warning.

Base config used by the examples:

```json
{
  "model-dir": "./MiniMax-H3",
  "prompt": "A red fox walks through fresh snow in a pine forest. Medium tracking shot, natural winter light, realistic fur, soft footsteps and wind.",
  "output": "outputs/h3.mp4",
  "width": 512,
  "height": 512,
  "frames": 22
}
```

Run any example with:

```sh
./build/h3 --config fox.json
```

### From flags to config keys

If you are migrating from the old flag-based CLI, the mapping is:

| Old flag | Config key |
|---|---|
| `-d PATH` | `"model-dir"` |
| `-p TEXT` | `"prompt"` |
| `-o PATH` | `"output"` |
| `--width/--height N` | `"width"` / `"height"` |
| `--render-width/--render-height N` | `"render-width"` / `"render-height"` |
| `--frames N` / `--seconds N` | `"frames"` / `"seconds"` |
| `--steps/--reuse/--layers/--core-reuse N` | same-named keys |
| `--seed N` | `"seed"` |
| `--first-frame/--last-frame PATH` | `"first-frame"` / `"last-frame"` |
| `--ref-image PATH` | append `{"type": "image", "path": "..."}` to `"references"` |
| `--ref-video PATH` | append `{"type": "video", "path": "...", "audio": true}` |
| `--ref-silent-video PATH` | append `{"type": "video", "path": "...", "audio": false}` |
| `--ref-video-audio V A` | append `{"type": "video-audio", "path": "V", "audio-path": "A"}` |
| `--ref-audio PATH` | append `{"type": "audio", "path": "..."}` |
| `--ref-image-size S` | `"ref-image-size"` |
| `--frames-dir DIR` | `"frames-dir"` |
| `--show` / `--zoom N` | `"show": true` / `"zoom"` |
| `--preview-frames N` / `--preview-mode M` | `"preview-frames"` / `"preview-mode"` |
| `--use-text-encoder S` | `"text-enc-size": "32b"/"8b"/"4b"` |
| `--use-f16-dit` | `"use-f16-dit": true` |
| `--token-reduction`, `--ssd-streaming`, `--use-int8-row-fc2`, `--use-reference-rope` | same-named boolean keys |
| `--lup-enabled/--lup-scale/--lup-steps` | `"lup-enabled"` / `"lup-scale"` / `"lup-steps"` (plus `"lup-denoise"`, `"lup-shift"`, `"lup-start-offset"`) |
| `--profile` / `--info` | `"profile": true` / `"info": true` |

### 1. Build and inspect the model

```sh
make -j8
mkdir -p outputs
cat > info.json <<'EOF'
{ "model-dir": "./MiniMax-H3", "info": true }
EOF
./build/h3 --config info.json
```

All build outputs land under `build/`: the `h3` executable and `libh3.a` sit
directly in it, object files in `build/obj/` (test objects in
`build/obj/tests/`), and the test and bench executables in `build/tests/`.

`"info": true` checks the model layout and prints the selected Metal device
without mapping all weights or generating media.

Without `"prompt"`, the same binary starts an Iris-style interactive session:

```json
{ "model-dir": "./MiniMax-H3", "width": 512, "height": 512, "steps": 6 }
```

Type a prompt to generate a numbered video. The session keeps the exact BF16
prompt conditioning, prepared DiT, and video decoder in memory, so repeating a
prompt with another seed avoids loading and encoding them again. Useful commands
are `!status`, `!seed random`, `!seconds 2`, `!show`, `!save output.mp4`, and
`!cache`. Use `!help` for the full, short list.

First/last-frame conditioning is persistent in the session:

```text
h3> !first opening.png
h3> !last ending.png
h3> The camera moves slowly around the subject.
```

Use `!first free` or `!last free` to remove an anchor. Generated videos are
written to the session directory printed at startup.

For a general Ref2VA conditioning image, use `!ref-image PATH` instead. Images
are appended in order and exposed to the model as `<Picture 1>`, `<Picture 2>`,
and so on; filenames have no meaning to the model.

```text
h3> !ref-image person.png
h3> Make the person shown in Picture 1 wave to the camera.
```

Video and audio references work the same way:

```text
h3> !ref-video clip.mp4
h3> !ref-video quiet.mp4 silent
h3> !ref-video-audio clip.mp4 replacement.wav
h3> !ref-audio music.wav
```

`!ref-video` appends a video reference and uses its embedded soundtrack by
default; the trailing `silent` token ignores it. `!ref-video-audio` pairs a
video with a replacement soundtrack. `!ref-audio` appends a standalone audio
reference, which must accompany an image or video reference. All four
commands follow the same ordering, count limits, and anchor exclusion as
`!ref-image`.

`!refs` lists the current order, `!ref-remove N` removes one entry, and
`!refs free` removes them all. Ref2VA references cannot be mixed with
`!first`/`!last` anchors.

### 2. Make a first fast video

Start with the validated balanced preset. It generates 22 frames at 24 fps
(about 0.92 seconds), displays the evolving middle-video frame after every
denoising transition in a supported graphical terminal, and prints phase
timings. Delta on top of the base config:

```json
{
  "steps": 20,
  "reuse": 2,
  "layers": 45,
  "show": true,
  "profile": true
}
```

This is deliberately not the most aggressive configuration:

- `"steps": 20` performs the default 20 denoising passes.
- `"reuse": 2` computes 11 fresh denoiser velocities instead of all 20 and
  extrapolates the skipped transitions. `"reuse-steps"` takes an array of
  step indices to evaluate instead of the default schedule; the indices must
  increase and include `0` and the last step (it acts only when `"reuse"` is
  greater than 1).
- `"layers": 45` runs 45 of the 50 transformer blocks, reducing both time and
  unified-memory use.
- `"show": true` is optional. It supports Kitty/Ghostty and
  iTerm2/WezTerm/Konsole graphical protocols. It keeps a preview decoder
  resident, displays one representative middle-video frame after every Euler
  transition, and then displays all final frames. `"zoom"` controls display
  dimensions (default 1.0; use 2 for macOS Retina terminals). This adds
  preview decode time and temporary model residency; runs without `"show"`
  are unchanged.
- `"profile": true` is optional and does not select a different generation path.

The first process invocation also pays model loading and filesystem-cache
costs. Compare performance using repeated runs, and alternate variants when
the machines are warming up because this workload is sensitive to thermal
throttling.

For a very short iteration, request four denoising passes directly:

```json
{
  "steps": 4,
  "layers": 50,
  "reuse": 1,
  "show": true,
  "profile": true
}
```

`"steps": N` always means exactly N denoising passes. Four through seven passes
use the same schedule that won the low-budget comparison; increasing from 4
to 7 progressively improves detail and motion. Keep `"reuse": 1` at such small
budgets so every requested pass runs the model. `"show": true` displays one preview
after each pass.

Several tail-heavy schedules were evaluated because most visible cleanup
happens late in a long run. They preserved too few early composition updates
and produced woven texture, weak motion, or clipped colors. The retained mode
uses the released linear base grid with one terminal point. On the 512-square,
22-frame fox test, the selected four-pass result had 0.556 full-video SSIM
against a 29-pass reference; an independent surfer test measured 0.547. The
four-pass denoise took about 3.5 seconds on M5 Max, versus 26.4 seconds for the
reference.

For a low-memory run, add SSD streaming to the delta:

```json
{ "steps": 20, "layers": 50, "reuse": 1, "ssd-streaming": true, "profile": true }
```

This uses the original BF16 checkpoint without conversion or quantization. It
keeps two DiT blocks in memory and reads the next block from SSD while the GPU
runs the current one. On M5 Max, tracked DiT storage fell from about 36.5 GiB to
2.0 GiB at 512 square and 2.1 GiB at 864x480. A warm 50-block forward measured
1.35 versus 2.49 seconds at 512 square (84% slower), and 2.14 versus 2.68
seconds at 864x480 (26% slower). These are comparisons against the same
full-residency BF16 path, and the results were byte-identical in both checks.

The 2.0--2.1 GiB figure is the DiT's tracked tensor storage, not total system
RAM. Prompt encoding and the two VAEs run in separate phases rather than adding
their full peaks to it; the OS, media buffers, and output resolution still need
headroom. `"show": true` keeps a preview decoder resident and adds temporary
model residency (the pre-refactor figure was roughly 10 GiB; re-measure on
current code), so omit it for the lowest-memory run.

SSD streaming is an explicit memory/speed tradeoff and is not the default. It
cannot be combined with `"use-int8-row-fc2": true`. In an interactive session, use
`!ssd-streaming on`.

### 3. Move toward reference quality

Change one control at a time when evaluating quality. First restore all layers,
then all denoiser evaluations, and finally raise the default 20-pass schedule
to the slower 50-pass reference:

```json
{ "steps": 50, "layers": 50, "reuse": 1, "profile": true }
```

The defaults are `"steps": 20`, `"layers": 50`, `"reuse": 1`; keep `"steps": 50`
explicit for this close path. It performs 50 complete 50-block denoiser
forwards and is much more expensive than the default, but is the right oracle
when a fast mode changes the subject, anatomy, motion, or composition.
Numerical pixel identity with MLX is not expected because the random-number and
execution engines differ; the depicted content and motion should agree.

### 4. Choose a speed/quality preset

These controls are independent unless noted otherwise:

| Control | Slow reference | Default | Aggressive | Main impact |
|---|---:|---:|---:|---|
| Denoising passes | `"steps": 50` | `"steps": 20` | `"steps": 4..7` | The number always names actual denoising passes. |
| Whole denoiser reuse | `"reuse": 1` | `"reuse": 2` | `"reuse": 3` | At 20 steps: 20, 11, or 8 fresh DiT evaluations. |
| Active DiT blocks | `"layers": 50` | `"layers": 45` | `"layers": 40` | Fewer blocks reduce compute and resident transformer weights. |
| Core residual reuse | `"core-reuse": 1` | `"core-reuse": 4` | `"core-reuse": 6` | Refreshes patch/head work every step but runs the expensive core less often. |
| Token reduction | off | optional | `"token-reduction": true` | Pairs horizontal video tokens inside middle blocks; faster but may change composition. |
| Sparse attention | off | optional | `"sparse": "veda"` or `"sol"` | Block-sparse attention; Veda learns which 128-token video tiles to keep (275 MB predictor), Sol-Attn routes 64-token blocks by pooled-score threshold with no predictor. See below. |
| Internal canvas | `"render-width"/"render-height"` | output size | e.g. 320×320 inside a 512 output | Runs DiT/VAE smaller, then upscales with vImage. |

On M5, `"use-int8-row-fc2": true` uses one activation scale per FC2 row and a single
full-width TensorOps product. It is optional because it is less numerically
conservative than grouped int8. It reduced complete denoiser forwards by about
2.6% in reciprocal tests. Matched four-step fox and surfer videos kept the same
subjects, setting, and motion (full-video SSIM 0.919 and 0.828). In the
interactive session, use `!int8-row-fc2 on`.

`"reuse"` and `"core-reuse"` are mutually exclusive. Layer thinning can be
combined with either one.

To make the first command faster while keeping its output resolution, add
token reduction:

```json
{ "layers": 45, "reuse": 2, "token-reduction": true }
```

At the validated 512 square shape, token reduction cut the `45 layers + reuse
2` denoise profile from 16.69 to 12.60 seconds on the IT M5 Max. Independent
fox and surfer renders stayed coherent, but composition can diverge more from
the close path.

### Sparse attention

`"sparse"` selects the block-sparse attention method; at most one runs at a
time (`"off"`, `"sol"`, or `"veda"`; default `"off"`).

**Veda** replaces dense attention in every DiT block with learned
block-sparse attention: a distilled predictor scores 128-token video tiles
and each query tile attends only its top-scoring ones (plus all text/audio
tiles). Human eval at the default 90% sparsity rated it tied with full
attention, and renders get much faster on long clips.

The predictor bundle is not part of the checkpoint; download it once (275 MB)
into the model directory:

```sh
# from https://huggingface.co/Veda-Sparse/Minimax-H3-T2VA-Veda-8NFE-600Step-Preview
curl -L -o MiniMax-H3/veda/minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors \
  https://huggingface.co/Veda-Sparse/Minimax-H3-T2VA-Veda-8NFE-600Step-Preview/resolve/main/minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors
```

```json
{
  "sparse": "veda",
  "veda-sparsity": 0.9,
  "veda-reference-sparsity": 0
}
```

`"veda-predictor"` points at another bundle when the default location is not
used. The released predictor was trained for 8-step Turbo LoRA renders; other
step counts warn but run. It cannot be combined with `"token-reduction"`;
the latent upscaler is supported — the Veda pass is rebuilt for the hi-res
layout at the lup transition (using the nearest tile plan the predictor was
trained for, which the render logs). The `dev-disable-veda` config key
turns it off (handy for A/B renders; the config keys above still
describe the render). In the interactive session,
use `!sparse veda` and `!veda-sparsity 0.9`.

**Sol-Attn** (`"sparse": "sol"`) is the training-free method (arXiv 2607.24027):
the packed sequence is cut into 64-token blocks, each query block routes the
key blocks whose pooled score clears `sol-tau` standard deviations of its
pooled-score spread (plus the diagonal blocks, the conditioning prefix, and
the audio rows' blocks, which always route), and every dropped block still
contributes one pooled term, so the softmax covers the whole sequence. No
predictor download. Its knobs are `"sol-tau"` (routing threshold in standard
deviations, default 1.3), `"sol-min-tokens"` (shorter sequences stay dense,
default 12288), and `"sol-start-fraction"` (fraction of steps dense before
sparse, default 0.2); the interactive session takes `!sol-tau`,
`!sol-min-tokens`, and `!sol-start-fraction`. Like Veda it cannot be combined
with `"token-reduction"`; the latent upscaler is supported — the Sol pass is
rebuilt for the hi-res layout at the lup transition, and the dense gate is
re-evaluated against the longer hi-res sequence (a lo-res-dense render may
start routing at hi-res). The `dev-disable-sol` config key turns it
off (handy for A/B renders). The config `"profile"` key reports the
routed fraction. Note that typical h3c renders stay under the default
`"sol-min-tokens"` (a 512-square 21-frame clip is about 1,700 tokens; a
768×1344 121-frame clip is about 32,000), so lower it to see Sol take effect
on short clips.

For an aggressive preview, render internally at 320 square and upscale to the
requested 512 square output:

```json
{
  "render-width": 320,
  "render-height": 320,
  "layers": 40,
  "reuse": 3
}
```

This combination produced a clean, recognizable 22-frame fox in validation,
but loses fine detail and can change framing. Do **not** combine `"layers": 40`
with `"reuse": 3` **and** `"token-reduction": true`: that tested combination produced color
ringing, outlines, and ghosted limbs.

As an alternative to whole-velocity reuse, this keeps the timestep-dependent
patch and output heads fresh at every transition:

```json
{ "layers": 45, "core-reuse": 4 }
```

Use `"core-reuse": 6` only as an aggressive preview. Values above 6 are not
exposed because validation lost subject fidelity.

### 5. Pick resolution and duration

Width and height must each be multiples of 32, at least 32, and their product
must not exceed `768 * 1344` pixels. Those are mechanical limits, not a promise
that every tiny canvas has good model quality. H3-Base is a 768p model.

| Canvas | Current guidance |
|---|---|
| `512x512` | Safest development size; repeatedly validated with multiple prompts. |
| `768x768` | Validated close-quality square output; substantially more expensive. |
| `1344x768`, `768x1344` | Released 768p-class landscape/portrait limit. |
| `1024x768`, `768x1024` | Valid 4:3 and 3:4 768p-class canvases. |
| `384x384` internal to `512x512` | Validated fast-quality scaling point. |
| `320x320` internal to `512x512` | Validated aggressive scaling point. |
| `256x256` | Native fast-preview canvas with automatic low-resolution RoPE adaptation. |

For a fast native 256-square preview:

```json
{ "width": 256, "height": 256, "frames": 22, "steps": 20, "layers": 50, "reuse": 1 }
```

At 256 square, H3 has only an `8x8` effective spatial-token grid, so it has less
room for fine detail and complex composition. H3 automatically halves spatial
RoPE coordinates at exactly 256 square. This removed repeating lattice
artifacts in long fox renders and stayed coherent on an independent portrait,
without adding tokens or runtime. Set `"use-reference-rope": true` to restore the
released/MLX coordinates for parity checks. Keep token reduction off at this
size. Native 128 square remains unsupported: its `4x4` token grid did not
recover a recognizable subject even with adjusted RoPE.

`"render-width"` and `"render-height"` must be set together, must have the same
aspect ratio as the output, and cannot exceed the output dimensions. The model
and VAE use the internal size; terminal frames and the encoded video retain the
requested output size.

H3 emits 24 fps and aligns frame requests upward to `5 + 17*n`:

Use `"seconds": N` for a duration-oriented request, or `"frames": N` for direct
frame control; the two options are mutually exclusive. Fractional seconds are
accepted. Seconds are converted at 24 fps and then rounded upward to the next
legal H3 temporal shape, so `"seconds": 10` produces 243 frames (10.125 seconds).

| Frames | Approximate video duration |
|---:|---:|
| 22 | 0.917 seconds |
| 39 | 1.625 seconds |
| 56 | 2.333 seconds |
| 107 | 4.458 seconds |
| 243 | 10.125 seconds |
| 362 | 15.083 seconds |

Short clips are useful for development. The released workflow is intended for
roughly 4–15 second videos. A request such as `"frames": 23` is rounded up to 39
frames rather than producing an arbitrary temporal shape.

### 6. Improve the prompt

A short prompt works, but the released system expects a Context-IR-like
description. State the subject, action, setting, camera, lighting/style, and
desired sound. For example:

```text
Scene: a single red fox in a snow-covered pine forest at dawn.
Action: the fox walks steadily left to right and looks toward the camera once.
Camera: medium-height lateral tracking shot, 50 mm lens, stable framing.
Look: photorealistic fur, cold blue ambient light, warm sunrise rim light.
Audio: soft footsteps in snow, light wind through pine branches, no music.
```

Keep identity and object counts explicit when they matter. `"seed": N` controls
the native random stream; the default is 42. Compare options with the same
prompt, seed, resolution, frame count, and step count.

### 7. Preview frames and diagnose performance

- `"show": true` displays a representative frame after every denoising
  transition, followed by all frames from the completed video. Like Iris, it
  advertises display dimensions via `"zoom"` (default 1.0; use 2 for Retina
  terminals); `"zoom"` changes that factor without resizing the generated video
  or the encoded terminal image.
- `"frames-dir": "DIR"` writes final callback frames as PPM files. Intermediate
  `"show"` previews are not written there.
- `"output": ""` disables MP4 encoding; combine it with `"frames-dir"` when
  FFmpeg is unavailable.
- `"profile": true` reports phase wall time, Metal encoding/wait time, peak live
  tensor storage, cumulative allocation, and dispatch counts.

For example:

```json
{
  "prompt": "A hummingbird hovering over red flowers.",
  "layers": 45,
  "reuse": 2,
  "frames-dir": "outputs/hummingbird-frames",
  "output": ""
}
```

### 8. Add image, video, and audio references

First/last-frame anchors select the FL2VA path:

```json
{
  "prompt": "The fox keeps walking through the snow.",
  "layers": 45,
  "reuse": 2,
  "first-frame": "fox.png",
  "last-frame": "fox-later.png"
}
```

Ordered references select the distinct Ref2VA checkpoint. Append objects to the
`"references"` array using the type matching the media semantics; command-line
order (array order) is preserved:

One image reference:

```json
{
  "prompt": "Use the animal and setting in the reference.",
  "references": [{ "type": "image", "path": "fox.png" }]
}
```

Continue a clip but ignore its soundtrack:

```json
{
  "prompt": "Continue the motion in this clip.",
  "references": [{ "type": "video", "path": "fox.mp4", "audio": false }]
}
```

Preserve the clip's embedded audio:

```json
{
  "prompt": "Continue this audiovisual scene.",
  "frames": 56,
  "references": [{ "type": "video", "path": "fox-with-audio.mp4", "audio": true }]
}
```

Replace a video's soundtrack explicitly:

```json
{
  "prompt": "Continue the scene with the supplied music.",
  "frames": 56,
  "references": [{ "type": "video-audio", "path": "silent-fox.mp4", "audio-path": "replacement.wav" }]
}
```

An ordered image plus standalone audio reference:

```json
{
  "prompt": "Use the animal and music from the references.",
  "frames": 56,
  "references": [
    { "type": "image", "path": "fox.png" },
    { "type": "audio", "path": "music.wav" }
  ]
}
```

References may be repeated and their array order is preserved.
Standalone audio must accompany an image or video reference. Audio references
must be 2–15 seconds; at most three audio inputs are accepted and their total
decoded duration is capped at 15 seconds.

## Tests and runtime requirements

```sh
make test
make parity
```

`make test` runs the deterministic host suite and, when the ignored MLX fixture
is installed under `misc/fixtures/`, compiles the Metal source at runtime and
checks a complete toy H3 block against named MLX outputs. Runtime compilation is
intentional: it follows Iris and does not require Xcode's optional offline Metal
toolchain. The test covers both an F32 diagnosis path and the production BF16
storage path; wide BF16 matrix products and SDPA use cached MPSGraph graphs, with
direct Metal correctness fallbacks. `make parity` runs only those Metal/MLX
checks.

FFmpeg and FFprobe must be available on `PATH` for media inputs and MP4 output
(the `dev-ffmpeg` and `dev-ffprobe` config keys may select explicit executables). Generated RGB24 and
32 kHz stereo F32 PCM are fed through concurrent pipes; no intermediate
uncompressed media file is created.

## Implementation and performance notes

The remainder documents the implementation behind the tutorial presets and the
environment variables retained for exact A/B diagnosis.

### Sampler and DiT controls

The default sampler uses the released shifted video/audio schedule. `"steps"`
always names the number of denoising passes, with terminal zero added after the
last pass. Whole-denoiser reuse evaluates the first and last pass plus every
requested interval, then extrapolates skipped video and audio velocities on
their independent schedules. With very small step counts, keep `"reuse": 1`.

For the low-budget path, the released linear base grid won against
actual-video-sigma linear spacing,
quadratic and cubic warps, exact 30-point tail subsets, mild power warps,
zero-order held full-grid velocities, linear velocity extrapolation, and RES.
The more tail-heavy candidates often sharpened the subject but damaged motion
or left a repetitive woven background; sparse RES and long extrapolation
intervals failed much more visibly.

Layer thinning ranks the checkpoint's actual AdaLN gates while protecting
structurally important first and final blocks. Unused weights and schedule
tensors are not retained, so `"layers": 45` and `"layers": 40` reduce both
transformer time and unified-memory use. Core reuse holds the previous full
transformer residual while refreshing the patch projection and timestep-aware
head; it remains mutually exclusive with whole-velocity reuse.

### Exact DiT fusions

Every active DiT block fuses its attention residual gate with the following MLP
AdaLN. The rounded BF16 residual is still written exactly, but the same row is
kept in threadgroup memory for normalization, eliminating one dispatch and one
global reread. Away from token-reduction boundaries, the MLP residual gate also
produces the next block's attention AdaLN and carries that normalized state
across the loop. The `dev-disable-fused-gate-adaln` and
`dev-disable-fused-cross-block-adaln` config keys restore the two-kernel oracles.
The final audio/video AdaLN kernels bind directly to offsets in the residual
stream, avoiding two slice blits and 18.8 MiB of scratch at 512x512 (29.4 MiB
at the 864-class benchmark shape).
The `dev-disable-fused-final-slice` config key restores the copy-plus-AdaLN oracle at load.
The BF16 final heads then apply AdaLN while loading their 16x16 projection
tiles, preserving the standalone rounding and accumulation order while
removing another equally sized normalized activation. The two optimizations
together save 37.5/58.9 MiB. The `dev-disable-fused-final-head` config key restores the
offset-AdaLN-plus-linear oracle at load.

### Token-reduction internals

`"token-reduction": true` is an independent aggressive DiT mode. After block 3 it
pairs adjacent horizontal target-video tokens while leaving text, audio,
conditions, and reference tokens exact. The complete full-resolution state is
kept as a bypass. During the first ten noisy evaluations it restores before
block 40; subsequent detail-forming evaluations restore before block 30. Each
token returns as its original value plus the update learned by its pair, so
within-pair detail is not discarded.
The pooling kernel writes only true-pair baselines into a dense tail of the
already allocated attention scratch buffer; odd-width singleton tokens need no
baseline. The full bypass uses the oversized QKV tail when it fits, with a
guarded dedicated fallback only for reference-heavy layouts. Common text-only
canvases therefore add no activation arena at any token-grid width. Pooling
also snapshots both source tokens while their BF16 values are already in
registers, avoiding a separate full-hidden blit and redundant source read. The
same entry kernel keeps each pooled row in threadgroup memory and emits the
first reduced block's attention AdaLN, eliminating another global residual read.
At the restore boundary, the first full-resolution attention AdaLN is fused
into expansion: a 10.5 KiB threadgroup row avoids a global residual reread while
still writing the exact bypass needed by the following residual branch.
On a thermal-balanced 512x512x22, 19-forward IT M5 Max A/B this reduced denoise
time from 39.13 to 28.06 seconds (28.3%). Final video/audio latent relative L2
was 5.56%/15.14%. First/middle/last fox frames retained one clean muzzle,
coherent legs, and sharp fur; an independent surfer remained consistent with
one rider and board through the wave spray. It changes composition and is
therefore opt-in rather than the close-reference default.
The `dev-token-reduction-blocks` config key can override the later `4:30`
interval; `dev-token-reduction-early` (`"STEPS:END"`) overrides the early
schedule and `"0"` disables it. The `dev-disable-fused-token-pool-adaln` and
`dev-disable-fused-token-adaln` config keys independently restore the two-kernel entry and
exit boundaries for diagnosis.
Token reduction composes cleanly with the validated `"layers": 45, "reuse": 2`
settings: on the same 512 benchmark it reduced that profile from 16.69 to
12.60 seconds (24.5% marginal), and independent fox and surfer renders stayed
coherent. Do not combine it with both `"layers": 40` and `"reuse": 3`; that
6.47-second experiment produced chromatic ringing and ghosted limbs despite
acceptable latent norms.

### Internal canvas and video VAE

`"render-width"` and `"render-height"` run the model and VAE on a lower
same-aspect internal canvas, then high-quality vImage-scale RGB frames to the
requested output size before callbacks, terminal display, and encoding. This is an
explicit quality/speed tradeoff: a measured 384-to-512 prompt render reduced
M5 DiT time by 33% and video-VAE time by 18% while retaining a clean,
recognizable photorealistic result. Both values must be multiples of 32; the
exact output canvas remains the default.
For square 512 output, 384 is the fast-quality point and 320 is the validated
aggressive point. The latter produced a coherent walking fox and repeated at
8.02 seconds of DiT versus about 15.82 seconds natively. Native 256 uses the
same-cost spatial-RoPE adaptation described above; it remains a fast composition
preview rather than a substitute for a 512- or 768-class final render.
The video VAE automatically chooses a 256-320 pixel spatial tile from the
requested canvas geometry, minimizing repeated overlap work while keeping peak
storage bounded. The `dev-vae-tile-pixels: 256` config key restores the original conservative
tile plan for close-reference diagnosis.
The reference VAE encoder runs bf16 by default: uniform bf16 activations and
weights with f32 math inside every kernel — f32-widened emu kernels on family
7-8 (M1/M2; exact widen, f32 MMA/accumulation in the identical order, RN-even
narrow on store), native bfloat kernels on family 9+ (hardware bfloat MMA with
f32 accumulation, hardware conversions). This halves encoder peak memory and
encodes ~13% faster (measured on M1 Max) while leaving the decoded output
pixel-transparent against the f32 route (measured 57.6 dB, far below the VAE's
own ~33 dB reconstruction loss). The `dev-encoder-bf16: false` config key
restores the f32 route. The family 9+ native kernels are compile-verified and
their scalar twins are bit-exact against the emu twins on M1 Max; real-hardware
measurement is pending.

### Sparse-attention internals

`"sparse": "veda"` swaps each block's dense SDPA for Veda learned
block-sparse attention (arXiv 2605.30325), ported from mmh3. The packed
sequence's video
spans are cut into 128-token 3D boxes by a per-(layer, head) tile shape from
the bundle's plans; a distilled FP8 predictor pools each tile's queries and
keys, projects them, scores the tiles, and each video query tile keeps its
highest-scoring tiles (its own first, ties to the lower tile) within a
Bresenham-spread budget, plus every text/audio tile. Attention is exact over
the kept tiles. Text, audio and reference rows stay global; with
`"veda-reference-sparsity": 0` references attend densely like the others.

The GPU pass (gather → pool → project → select → sparse attend → scatter, per
layer and head group) runs in FP32 from BF16/FP16 tensors; the head-major int8
attention-output fast path stays off while Veda is on. On M5 GPUs the attend
step runs on the matrix units (`h3_attention_sparse_128_mpp`, after mmh3's
`mpp_sparse_attention_128`): the gather writes FP16 copies and each SIMD group
holds 16 query rows' scores, softmax and output in cooperative-tensor
fragments. The `dev-veda-mpp: "0"` config key forces the scalar FP32 kernel for A/B runs; the
load announces which path runs. The load also announces the chosen plan and
whether it was trained for the exact video grid. Tests:
`h3_veda_tests` (host tiling/selection/reference), `h3_veda_gpu_tests`
(Metal-vs-CPU parity, FP32 and BF16, both attend paths where the device has
the matrix units), `h3_real_veda_test` (the released bundle), and
`h3_veda_dit_test` (real-weights dense-vs-Veda PSNR gate).

The Sol-Attn pass (pool → center keys → route → attention, per attend) runs
directly on the packed order — no gather and no head groups, unlike Veda —
and its kernels read and write the tensors' own FP32/FP16/BF16 dtype.
Routing is per-head tau-σ over pooled scores in the log2 domain, with the
diagonal ±1 blocks, the conditioning-prefix key blocks, and the audio rows'
query blocks always exact; dropped blocks merge through their pooled tail
(summed values, maximum, and length-weighted sum). The head-major int8
attention-output fast path stays off while Sol is on. Tests:
`h3_sol_tests` (host plan, sinks, step schedule, and the f64 CPU reference
against dense attention at tau 0), `h3_sol_gpu_tests` (Metal-vs-CPU parity,
FP32 and BF16, exact routed-fraction match), and `h3_sol_dit_test`
(real-weights dense-vs-Sol PSNR gate, skipped without the weights).

### Weight residency and streamed prompt encoding

On M5-class GPUs, persistent transformer weights are mapped directly from their
safetensor shards instead of copied into anonymous shared buffers. This keeps
the 37 GiB model file-backed/reclaimable and slightly improves total transformer
time; M3 uses the faster copied-buffer path. The `dev-zero-copy-weights: "0"` config key disables
the M5 selection for diagnostics.
The streamed Qwen text encoder preallocates a small ring of future layer
buffers and fills them on eight I/O workers while Metal executes the current
layer. The default ring depth is two layers on M3/older hardware and three on
M5, where the target machine has 128 GiB. The `dev-qwen-prefetch: 0` config key restores the
single-layer synchronous reference path; values 1-8 select the worker count,
and `dev-qwen-prefetch-depth` (`1` through `6`) overrides the ring depth.

`"ssd-streaming": true` is a separate, more aggressive residency mode for the DiT.
Only its small per-block normalization weights remain resident. Two complete
BF16 matrix slots alternate while a background reader fills the next slot in
checkpoint-offset order; the current Metal command buffer runs concurrently.
Darwin uncached reads avoid retaining a second copy in the filesystem cache.
The first active block is prefetched again during the final block, so a cached
interactive DiT is ready for its next denoiser evaluation. Measurements reached
about 13--14.6 GiB/s from the internal SSD. The config `"profile"` key reports
total bytes, read throughput, and the part of the read wait that was not
hidden by GPU work.

### Metal 4 and TensorOps paths

M5 GPUs automatically use native BF16 Metal 4/TensorOps for the DiT QKV and
attention-output projections at sequence lengths up to 2,048. The compact
Morton schedule routes Q/K/V directly into head-major attention inputs, avoids
three MPSGraph input transposes, and is byte-identical to the portable path. It
improves a complete 512x512 50-block forward by about 2% across repeated IT/US
M5 Max runs. For 2,049-3,072 rows, including 864x480, two row-offset Morton
dispatches preserve the efficient tile geometry and improve the complete
forward by about 2% in balanced runs. Still larger sequences stay on MPSGraph.
The config `"use-tensor-ops": false` disables TensorOps for exact A/B
diagnosis; the hardware gate (M5 class) applies on top, so these keys can only
darken the tensor-op surface. The selection is guarded at runtime and falls
back to the unchanged portable library if compilation is unavailable.

The `"tensor-ops-mode"` key selects the active routes: `"attn"` (attention
output only), `"qkv"` (QKV only), `"qkv-attn"` (default), or `"mlp"`.
`"mlp"` selects a more specialized Metal 4 path: paired FC1 gate/up
TensorOps tiles apply SwiGLU in threadgroup memory and write only the
14,336-wide activated intermediate, then FC2 also stays on TensorOps.
The `dev-disable-nax-mlp` config key keeps the MPSGraph MLP in a context with this mode for
same-process A/B testing. The path is deliberately opt-in because scheduling
depends on the OS GPU stack: the primary macOS 26.5.2 M5 Max gained 1.3-2.0%
in isolated real-weight MLP runs but lost about 1-3% in a complete 50-block forward,
while an otherwise identical macOS 26.5 M5 Max gained 1.4% in a same-context
forward A/B. The resulting 50-block velocities were close (1.9% video and 2.4%
audio relative L2), but not byte-identical.

### Specialized projection kernels

The narrow DiT audio/video output heads convert their small released F32
weights to BF16 once and use the Iris-derived 16x16 tiled linear directly on
BF16 activations. At the production 320-render geometry, isolated paired-head
measurements are 2.30x faster on M3 Max and 1.83x faster on M5 Max, with
relative L2 `8.64e-4`; the absolute M5 saving is about 0.6 ms per evaluated
step. Full fox and surfer sequences remained clean and measured 29.9/38.4 dB
against the F32-head renders. The `dev-dit-f32-final` config key restores the close-reference
head and its extra activation buffers.
The F32 `96->5376` video and `32->5376` audio patch projections use a dedicated
16x16 cooperative tile, retaining F32 weights, inputs and accumulation while
rounding the tile result directly to BF16.
Paired production-shape measurements are 1.77x faster on M3 and 1.62-1.78x
on M5; the complete generated RGB stream is byte-identical to the scalar path.
Fusing the final cast improves the 2835-row tile itself from 2.499 to 1.734 ms
on M3 and 1.555 to 1.186 ms on M5, and removes 38.27/59.66 MiB of F32 scratch
at 512/864-class geometry. The `dev-disable-fused-patch-cast` config key restores the tiled
F32 output plus standalone cast; `dev-scalar-patch` selects the scalar
diagnostic path.
The same tile binds its output directly into the packed hidden stream, removing
the BF16 media staging buffers and their blits. This saves another 19.13/29.83
MiB and improves the 2835-row boundary from 1.847 to 1.730 ms on M3 and 1.282
to 1.184 ms on M5. Contiguous T2VA uses byte offsets; FL2VA/Ref2VA use compact
destination-row maps so each modality remains one large dispatch. A complete
six-segment Ref2VA M5 ABBA remained byte-identical and improved 5.067 to 5.033
seconds per measured forward pair. The `dev-disable-fused-patch-pack` config key restores the
staging buffers and packing blits.

### Scheduling and activation memory

The DiT runs one Metal command buffer per evaluated step, submitted (drained)
at the step end; the lup boundary drains by buffer lifecycle before the swap
(2026-12-23, A2 package, byroneverson). An earlier scheme split the core into
ordered command buffers mid-step so GPU execution of the first part overlapped
CPU encoding of the second — thermal-balanced ABBA measurements selected a
60%-depth split on M5 (30/50, 27/45, and 24/40, roughly 0.5-1.8% wins) and the
validated 30/50 case on M3 (1.2% faster; 24/40 regressed there). It is removed:
its MPSGraph back-pressure rationale died with the graph retirement, and host
encoding is 0.006% of the denoise wall on M1 Max, so the overlap had nothing
left to win. The `dev-dit-command-blocks` key is gone with it.
DiT activation buffers also follow their actual intra-block lifetimes: the QKV
projection arena is reused first for attention heads and then for the normalized
MLP input, while the current attention-output arena becomes the MLP output after
its branch has been consumed. This removes 61.25 MiB at 512-class geometry and
99.63 MiB at 864-class geometry without changing dispatches or arithmetic.
The `dev-disable-dit-activation-alias` config key restores separate diagnostic buffers.
MPSGraph is fully retired: every DiT, VAE, and attention dispatch is now a
native Metal compute kernel. The graph-data-cache and MPS-command-reuse dev
keys that tuned the retired graph path are gone with it. Each native kernel
was converted from its graph route increment by increment with output parity
established per conversion (see the kernel rewrite record in the development
notes).
On M5, the serving Euler sampler keeps its patch-packed F32 latents and cached
BF16 velocities in Metal buffers. Each selected denoiser refresh is completed
before the next is encoded, avoiding MPSGraph back-pressure while removing all
intermediate latent/velocity readbacks and repacking. Two warm eight-run A/B
sequences measured small 0.1% and 0.3% gains with byte-identical final latents;
the path also saves roughly 16 bytes of transient host state per video-latent
element (about 136 MB at the 768p shape). M3 and older GPUs retain the CPU
sampler by default. The `dev-gpu-sampler-window` config key is the single
cadence diagnostic: 1 (default) submits every evaluated step, 0 enables the
slower unbounded encode-ahead, N > 1 drains every N evaluations.

### Checkpoint layout and media pipeline

The released checkpoint stores DiT QKV rows interleaved per attention head.
Native Metal consumes that layout directly in the fused QK-normalization/RoPE
kernel, avoiding a checkpoint transpose and extra RAM. The earlier identity
interpretation was the cause of the noisy diagnostic outputs.

The public generation path decodes the joint audio latent with a streamed native
BigVGAN/AudioVAE and writes synchronized H.264 plus 32 kHz stereo AAC. The native
waveform agrees with the corrected MLX oracle to relative L2 `6.94e-5`.
`"first-frame"`, `"last-frame"`, and their combination use the released visual
VAE encoder, Qwen3-VL vision tower and three-deepstack multimodal presentation,
0.999 condition augmentation, and fixed condition rows in the native DiT. The
first image is stretched to the target canvas; the last image is aspect-cover
scaled and center cropped, matching the reference implementation. An image
entry in `"references"` selects the distinct Ref2VA transformer, preserves
ordered `<Picture N>` presentation, and uses the released down-only
aspect-preserving reference canvas. A silent-video reference additionally
performs bounded 24 fps decoding, the visual VAE's causal `ceil(T/4)`
compression, two-frame Qwen sampling, and timestamped
`<Video N>` presentation. A video reference preserves an embedded soundtrack,
a video-audio reference supplies an explicit replacement, and
an audio entry appends an ordered standalone clip. Reference audio is decoded as
32 kHz stereo F32, encoded by the native AudioVAE posterior-mean path, mixed as
0.999 clean latent plus 0.001 seeded noise, pinned to the audio condition
timestep 1.0, and packed as width-32 rows on the same rotary timeline as visual
references. Audio inputs are 2-15 seconds, at most three are
accepted, their total decoded duration is capped at 15 seconds, and a standalone
audio reference must be combined with an image or video reference.

The native audio encoder matches the corrected MLX oracle at relative L2
`3.59e-6` on a real two-second stereo fixture. The correction is important: the
original MLX reshape interleaved left/right samples, whereas the official
PyTorch/SGLang path folds intact stereo channels into the batch dimension. On
the 128 GB M5 Max, clean end-to-end image+audio and embedded-video+audio renders
completed in 74.58 and 76.99 seconds respectively, each with about a 40.1 GB
peak physical footprint and zero swaps.

### Profiling and diagnostic paths

`"profile": true` reports each Metal-backed phase separately: wall time, CPU-side
command encoding, complete commit-to-fence wait, root-command GPU timestamps,
peak live tensor storage, cumulative allocation, and dispatch counts. The wait
measurement is the complete command turnaround; the root GPU timestamp alone
can omit child buffers scheduled internally by MPSGraph and is labeled
accordingly.

The DiT fast path evaluates each BF16 `fc1 -> SwiGLU -> fc2` block as one cached
graph, avoiding separate graph boundaries and persistent intermediate tensors.
Set the `dev-disable-fused-mlp` config key to retain the close-reference operation boundaries
for numerical diagnosis.

On supported M5 Metal 4 TensorOps hardware, the native int8 MLP engine is the
default. It dynamically quantizes activations, uses per-output-channel weight
scales, and gives the sensitive FC2 input one scale per 1,024 channels.
The selected FC2 kernel keeps scaled partial products in private cooperative
fragments instead of repeatedly spilling a 32 KiB threadgroup tile. A fixed
50-layer, 19-transition 512x512 render measured 36.30 seconds with BF16 MPS and
25.80 seconds with int8 on M5 Max. Beginning, middle, and final decoded frames
retained the same subject, composition, and motion; small edge and fur details
can differ. The current diagnostic implementation retains both BF16 and int8
MLP weights only when an A/B diagnostic requests them. Normal int8 loading
releases each block's BF16 FC1/FC2 buffers after their submitted quantization
finishes, reducing measured peak tensor storage to 25.9 GiB from the BF16
path's 36.4 GiB. Runtime weight quantization still adds startup time.

The fastest M5 path also quantizes each DiT QKV projection and writes its
Q/K/V tiles directly in head-major attention layout before the existing Q/K
normalization and RoPE kernel. In a fixed 50-layer, 19-transition 512x512
render this reduced denoising again, from 25.80 to 19.32 seconds. Sampled
beginning, middle, and final frames remained a coherent detailed fox walking
through snow; quantized attention can change framing and fine detail. Set
`"use-int8-qkv": false` for the close-reference BF16 projection. Normal int8
loading releases the redundant BF16 QKV weights after quantization.

The following attention-output projection is int8 as well on the default M5
path. Crossed same-model tests improve a complete forward by another 4.5-5.5%
at 512 and 864. A decoded fox render remained clean and closely matched the
int8-QKV-only composition; its thermally hot denoise measured 19.18 seconds.
Set `"use-int8-attention-out": false` to retain that projection in BF16.

On that int8 path, SDPA now leaves its result in native
`[head,row,dimension]` order. A specialized 256-thread kernel gathers and
quantizes each H3 row directly into the projection's row-major int8 buffer,
eliminating the intervening full-width BF16 transpose without changing any
output byte. Thermally controlled crossed runs improve complete 512 and 864
forwards by roughly 0.2-1.2%. Set
`"use-int8-head-major-attention-out": false` to restore the explicit BF16
row-major SDPA output and ordinary quantizer.

The M5 path also folds QKV and MLP activation quantization into the preceding
gated AdaLN kernel. This removes 99 standalone quantizer dispatches per
50-layer forward while preserving the previous output bytes, improving crossed
512/864 measurements by about 0.3-0.6%. Set
`"use-int8-fused-inputs": false` to restore the standalone quantizers.

The fused gated-AdaLN path loads its full 5,376-wide H3 rows as BF16x4 vectors
and writes int8x4. It stages the rounded values locally before computing the
original per-thread RMS sequence, so the reduction tree and every output byte
remain unchanged. Crossed measurements save roughly another 0.1-0.5%. The
existing `"use-int8-fused-inputs": false` option retains the portable scalar
and standalone-quantizer fallback.

Q/K RMS normalization and RoPE are performed inside the int8 QKV projection
tile as well. The fused epilogue is byte-identical and improves complete
forwards by 2.1-3.2% at 512 and 1.0-1.8% at 864 in crossed M5 measurements.
Set `"use-int8-fused-qkv-rope": false` to restore the separate Q/K kernel.

That epilogue processes four adjacent Q/K dimensions per work item with
BF16x4 loads and stores. The per-element arithmetic and BF16 rounding order are
unchanged, while crossed cool-state measurements improve complete forwards by
about 0.4-1.0% at both 512 and 864. The same
`"use-int8-fused-qkv-rope": false` option restores the scalar standalone path.

At up to 2,048 rows, the exact RMS loop uses BF16x4 loads followed by four
explicit ordered FMAs. This preserves every output bit and improves 512-class
forwards by another 0.5-0.6%; larger shapes retain scalar loads because the two
forms tie there. Set `"use-int8-vector-qkv-rms": false` to force scalar loads.

The int8 attention-output projection caches its 128 row and column scales in
1 KiB of threadgroup memory instead of rereading them for every cooperative
fragment element. Above 2,048 rows the fused QKV kernel uses the same idea and
then recycles that storage for inverse RMS values; smaller QKV shapes retain
direct loads because the two forms tie there. Both are byte-identical and
improve complete forwards by about 0.2-0.7% where selected. Set
`"use-int8-cached-scales": false` to restore direct device-scale loads.

For sequences of at most 2,048 rows, the H3 attention-output projection also
compiles its 7,168-by-5,376 shape into the TensorOps kernel. The result remains
byte-identical while saving about 0.2-0.8% in crossed complete 512-forward
measurements. Larger sequences retain the dynamic-shape kernel because the
specialization regresses there. `"use-int8-cached-scales": false` restores
the general dynamic, direct-scale-load implementation.

FC1 also uses an H3-specialized, compile-time 5,376-wide TensorOps loop. It is
byte-identical to the generic loop and saves about 0.1-0.4% in crossed complete
forwards. Set `"use-int8-fc1-known-k": false` to restore the runtime-bound loop.

```json
{
  "prompt": "A red fox walks through fresh snow.",
  "width": 512,
  "height": 512,
  "frames": 22,
  "steps": 20,
  "layers": 50,
  "reuse": 1,
  "profile": true
}
```

Set `"use-int8-mlp": false` to force the portable close-reference MPS/BF16 MLP
path for numerical comparison. Older Metal hardware selects that path
automatically when the required native TensorOps kernels are unavailable.
For FC2 activation quantization, sequences of at most 2,048 rows use an exact
128-thread reduction. Each thread retains its eight BF16 input values while
computing the group maximum, avoiding a second device-memory read when it emits
the int8 values; crossed M5 measurements improved complete 512 forwards by
about 0.2-0.8% without changing any output byte. Larger sequences retain the
measured 256-thread kernel. `"use-int8-128t-quantizer": false` forces the latter
at every size for A/B comparison.

The native baseline targets the original `FL2VA/` and `Ref2VA/` checkpoint
trees. Model phases are loaded and released separately so the 33B transformer,
Qwen encoder, and decoders never have to coexist in unified memory.
