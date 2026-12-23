CC := clang
AR := ar
CFLAGS := -std=c11 -O3 -MMD -MP -Wall -Wextra -Wpedantic -Wshadow \
	-Wconversion -Wno-sign-conversion -D_DARWIN_C_SOURCE
OBJCFLAGS := $(CFLAGS) -fobjc-arc
FRAMEWORKS := -framework Foundation -framework Metal \
	-framework Accelerate
LDLIBS := $(FRAMEWORKS) -licucore -lm

# Build layout: build/ holds only the h3 executable and libh3.a; the
# library and CLI objects live in build/obj, the test objects in
# build/obj/tests, and the test and bench executables in build/tests.
BUILD := build
OBJDIR := $(BUILD)/obj
TOBJDIR := $(OBJDIR)/tests
TESTDIR := $(BUILD)/tests

LIB_C := h3.c h3_cache.c h3_conditioning.c h3_references.c h3_host.c h3_safetensors.c h3_weights.c h3_text_encoder.c \
	h3_dit_schedule.c h3_dit.c h3_lup.c h3_veda.c h3_sol.c h3_dev.c

LIB_C += h3_video_decoder.c h3_video_encoder.c h3_audio_vae.c h3_ffmpeg.c \
	h3_terminal.c h3_vision_encoder.c h3_multimodal.c
LIB_M := h3_metal.m h3_gpu.m h3_tokenizer.m h3_config.m
LIB_OBJ := $(patsubst %.c,$(OBJDIR)/%.o,$(LIB_C)) \
           $(patsubst %.m,$(OBJDIR)/%.o,$(LIB_M))
CLI_OBJ := $(OBJDIR)/main.o $(OBJDIR)/h3_cli.o $(OBJDIR)/linenoise.o

.PHONY: all test parity real-parity clean shader_links

all: $(BUILD)/h3 $(BUILD)/libh3.a shader_links

$(BUILD)/h3: $(CLI_OBJ) $(LIB_OBJ) | $(BUILD)
	$(CC) -o $@ $^ $(LDLIBS)

$(BUILD)/libh3.a: $(LIB_OBJ) | $(BUILD)
	$(AR) rcs $@ $^

$(TESTDIR)/h3_tests: $(TOBJDIR)/test_h3.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_metal_tests: $(TOBJDIR)/test_metal.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_mma_linear_tests: $(TOBJDIR)/test_mma_linear.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_sdpa_flash_tests: $(TOBJDIR)/test_sdpa_flash.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

# Kernel-level tile test: standalone Metal, no libh3 linkage.
$(TESTDIR)/h3_linear_tile_tests: $(TOBJDIR)/test_linear_tile.o | $(TESTDIR)
	$(CC) -o $@ $^ -framework Foundation -framework Metal

$(TESTDIR)/h3_bf16_tests: $(TOBJDIR)/test_bf16.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_tokenizer_tests: $(TOBJDIR)/test_tokenizer.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_text_tests: $(TOBJDIR)/test_text_metal.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_audio_gpu_tests: $(TOBJDIR)/test_audio_gpu.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_gpu_layout_tests: $(TOBJDIR)/test_gpu_layout.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_conditioning_tests: $(TOBJDIR)/test_conditioning.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_references_tests: $(TOBJDIR)/test_references.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_real_audio_vae_test: $(TOBJDIR)/test_real_audio_vae.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_real_audio_encoder_test: $(TOBJDIR)/test_real_audio_encoder.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_av_mux_test: $(TOBJDIR)/test_av_mux.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_real_video_encoder_test: $(TOBJDIR)/test_real_video_encoder.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_real_qwen_vision_test: $(TOBJDIR)/test_real_qwen_vision.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_real_multimodal_text_test: $(TOBJDIR)/test_real_multimodal_text.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_real_ref_video_text_test: $(TOBJDIR)/test_real_ref_video_text.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_real_prompt_test: $(TOBJDIR)/test_real_prompt.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_real_dit_block_test: $(TOBJDIR)/test_real_dit_block.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_real_dit_schedule_test: $(TOBJDIR)/test_real_dit_schedule.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_real_veda_test: $(TOBJDIR)/test_real_veda.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_veda_dit_test: $(TOBJDIR)/test_veda_dit.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_sol_dit_test: $(TOBJDIR)/test_sol_dit.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_veda_tests: $(TOBJDIR)/test_veda.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_sol_tests: $(TOBJDIR)/test_sol.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_sol_gpu_tests: $(TOBJDIR)/test_sol_gpu.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_veda_gpu_tests: $(TOBJDIR)/test_veda_gpu.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_real_video_vae_test: $(TOBJDIR)/test_real_video_vae.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

$(TESTDIR)/h3_semantic_vae_test: $(TOBJDIR)/test_semantic_vae.o $(LIB_OBJ) | $(TESTDIR)
	$(CC) -o $@ $^ $(LDLIBS)

test: shader_links $(TESTDIR)/h3_veda_tests $(TESTDIR)/h3_veda_gpu_tests $(TESTDIR)/h3_sol_tests $(TESTDIR)/h3_sol_gpu_tests $(TESTDIR)/h3_tests $(TESTDIR)/h3_metal_tests $(TESTDIR)/h3_mma_linear_tests $(TESTDIR)/h3_sdpa_flash_tests $(TESTDIR)/h3_linear_tile_tests $(TESTDIR)/h3_bf16_tests $(TESTDIR)/h3_tokenizer_tests $(TESTDIR)/h3_text_tests \
	$(TESTDIR)/h3_audio_gpu_tests $(TESTDIR)/h3_gpu_layout_tests $(TESTDIR)/h3_conditioning_tests $(TESTDIR)/h3_references_tests $(TESTDIR)/h3_real_audio_vae_test \
	$(TESTDIR)/h3_real_audio_encoder_test $(TESTDIR)/h3_av_mux_test \
	$(TESTDIR)/h3_real_video_encoder_test $(TESTDIR)/h3_real_qwen_vision_test \
	$(TESTDIR)/h3_real_multimodal_text_test $(TESTDIR)/h3_real_ref_video_text_test $(TESTDIR)/h3_real_veda_test \
	$(TESTDIR)/h3_veda_dit_test $(TESTDIR)/h3_sol_dit_test

	./$(TESTDIR)/h3_veda_tests
	./$(TESTDIR)/h3_veda_gpu_tests
	./$(TESTDIR)/h3_sol_tests
	./$(TESTDIR)/h3_sol_gpu_tests
	./$(TESTDIR)/h3_tests
	./$(TESTDIR)/h3_mma_linear_tests
	./$(TESTDIR)/h3_sdpa_flash_tests
	./$(TESTDIR)/h3_linear_tile_tests
	@if test -f misc/fixtures/h3_dit.safetensors && \
	         test -f misc/fixtures/h3_dit_bf16.safetensors; then \
		./$(TESTDIR)/h3_metal_tests misc/fixtures/h3_dit.safetensors; \
		./$(TESTDIR)/h3_bf16_tests misc/fixtures/h3_dit_bf16.safetensors; \
	else \
		echo "skip: MLX toy-block fixtures are not installed"; \
	fi
	@if test -f MiniMax-H3/FL2VA/tokenizer/tokenizer.json; then \
		./$(TESTDIR)/h3_tokenizer_tests MiniMax-H3/FL2VA/tokenizer/tokenizer.json; \
	else \
		echo "skip: released tokenizer is not installed"; \
	fi
	@if test -f misc/fixtures/h3_text_bf16.safetensors; then \
		./$(TESTDIR)/h3_text_tests misc/fixtures/h3_text_bf16.safetensors; \
	else \
		echo "skip: MLX Qwen fixture is not installed"; \
	fi
	./$(TESTDIR)/h3_audio_gpu_tests
	./$(TESTDIR)/h3_gpu_layout_tests
	./$(TESTDIR)/h3_conditioning_tests
	./$(TESTDIR)/h3_references_tests
	@if test -f MiniMax-H3/FL2VA/audio_vae/model.safetensors && \
	         test -f misc/fixtures/h3_real_audio_vae_37.safetensors; then \
		./$(TESTDIR)/h3_real_audio_vae_test; \
	else \
		echo "skip: released AudioVAE weights/fixture are not installed"; \
	fi
	@if test -f MiniMax-H3/FL2VA/audio_vae/model.safetensors && \
	         test -f misc/fixtures/h3_real_audio_encoder_64000.safetensors; then \
		./$(TESTDIR)/h3_real_audio_encoder_test; \
	else \
		echo "skip: released audio encoder weights/fixture are not installed"; \
	fi
	@if command -v ffmpeg >/dev/null 2>&1; then \
		./$(TESTDIR)/h3_av_mux_test; \
	else \
		echo "skip: FFmpeg is not installed"; \
	fi
	@if test -f MiniMax-H3/FL2VA/video_vae/source/model.safetensors && \
	         test -f misc/fixtures/h3_real_video_encoder_256.safetensors; then \
		./$(TESTDIR)/h3_real_video_encoder_test; \
	else \
		echo "skip: released visual encoder weights/fixture are not installed"; \
	fi
	@if test -f MiniMax-H3/Ref2VA/video_vae/source/model.safetensors && \
	         test -f misc/fixtures/h3_real_video_encoder_video_22x64.safetensors; then \
		./$(TESTDIR)/h3_real_video_encoder_test MiniMax-H3 \
			misc/fixtures/h3_real_video_encoder_video_22x64.safetensors; \
	else \
		echo "skip: released reference-video encoder fixture is not installed"; \
	fi
	@if test -f MiniMax-H3/FL2VA/text_encoder/model-00014-of-00014.safetensors && \
	         test -f misc/fixtures/h3_real_qwen_vision_64.safetensors; then \
		./$(TESTDIR)/h3_real_qwen_vision_test; \
	else \
		echo "skip: released Qwen vision weights/fixture are not installed"; \
	fi
	@if test -f MiniMax-H3/Ref2VA/text_encoder/model-00014-of-00014.safetensors && \
	         test -f misc/fixtures/h3_real_qwen_vision_video2x64.safetensors; then \
		./$(TESTDIR)/h3_real_qwen_vision_test MiniMax-H3 \
			misc/fixtures/h3_real_qwen_vision_video2x64.safetensors; \
	else \
		echo "skip: released Qwen video-pair fixture is not installed"; \
	fi
	@if test -f MiniMax-H3/FL2VA/text_encoder/model-00001-of-00014.safetensors && \
	         test -f misc/fixtures/h3_real_multimodal_text_64.safetensors; then \
		./$(TESTDIR)/h3_real_multimodal_text_test; \
	else \
		echo "skip: released multimodal Qwen weights/fixture are not installed"; \
	fi
	@if test -f MiniMax-H3/Ref2VA/text_encoder/model-00001-of-00014.safetensors && \
	         test -f misc/fixtures/h3_real_ref_video_text_64.safetensors; then \
		./$(TESTDIR)/h3_real_ref_video_text_test; \
	else \
		echo "skip: Ref2VA video presentation fixture is not installed"; \
	fi
	@if test -f MiniMax-H3/veda/minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors; then \
		./$(TESTDIR)/h3_real_veda_test; \
	else \
		echo "skip: Veda predictor is not installed"; \
	fi
	@if test -f MiniMax-H3/veda/minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors && \
	         test -f MiniMax-H3/FL2VA/transformer/config.json; then \
		./$(TESTDIR)/h3_veda_dit_test; \
	else \
		echo "skip: Veda predictor or DiT weights are not installed"; \
	fi
	@if test -f MiniMax-H3/FL2VA/transformer/config.json; then \
		./$(TESTDIR)/h3_sol_dit_test; \
	else \
		echo "skip: DiT weights are not installed"; \
	fi

parity: shader_links $(TESTDIR)/h3_metal_tests $(TESTDIR)/h3_bf16_tests $(TESTDIR)/h3_text_tests
	./$(TESTDIR)/h3_metal_tests misc/fixtures/h3_dit.safetensors
	./$(TESTDIR)/h3_bf16_tests misc/fixtures/h3_dit_bf16.safetensors
	./$(TESTDIR)/h3_text_tests misc/fixtures/h3_text_bf16.safetensors

real-parity: shader_links $(TESTDIR)/h3_real_prompt_test $(TESTDIR)/h3_real_dit_block_test
	./$(TESTDIR)/h3_real_prompt_test MiniMax-H3 misc/fixtures/h3_real_prompt_bf16.safetensors
	./$(TESTDIR)/h3_real_dit_block_test MiniMax-H3 misc/fixtures/h3_real_dit_block0_bf16.safetensors

$(BUILD) $(OBJDIR) $(TOBJDIR) $(TESTDIR):
	mkdir -p $@

# The Metal runtime resolves #include "shaders/..." relative to the
# executable's directory (not the CWD, not the manifest's own directory --
# the source is a string), and it requires a REAL directory of REAL files:
# it does not follow symlinks at any level (dir symlinks and file symlinks,
# relative or absolute, all fail -- verified on this toolchain). The metal
# CLI instead anchors includes on the including file, so family compiles
# need no farm. h3_shaders.metal is a manifest of #include
# "shaders/<part>.metal" lines, so shaders/ must exist as a real dir of
# real files beside every executable that loads it: build/ (the h3 CLI)
# and build/tests/ (the test executables). We copy (never symlink) on every
# run -- cheap for 31 small files, and it dodges the stale-copy trap.
# The manifest itself must sit beside the executables too: h3 resolves its
# default source path ("h3_shaders.metal") against the CWD, and the studio
# spawns h3 with the binary's directory as CWD -- without a copy there,
# every studio render died with "cannot compile h3_shaders.metal: no such
# file" while root-CWD runs kept working.
shader_links:
	@rm -rf $(BUILD)/shaders $(TESTDIR)/shaders
	@mkdir -p $(BUILD)/shaders $(TESTDIR)/shaders
	@cp shaders/*.metal $(BUILD)/shaders/
	@cp shaders/*.metal $(TESTDIR)/shaders/
	@cp h3_shaders.metal $(BUILD)/
	@cp h3_shaders.metal $(TESTDIR)/

# The tests/ object rule must come first: its target pattern would
# otherwise also match the library rule with a tests/... stem.
$(TOBJDIR)/%.o: tests/%.c | $(TOBJDIR)
	$(CC) $(CFLAGS) -I. -c $< -o $@

$(TOBJDIR)/%.o: tests/%.m | $(TOBJDIR)
	$(CC) $(OBJCFLAGS) -I. -c $< -o $@

$(OBJDIR)/%.o: %.c | $(OBJDIR)
	$(CC) $(CFLAGS) -I. -c $< -o $@

$(OBJDIR)/%.o: %.m | $(OBJDIR)
	$(CC) $(OBJCFLAGS) -I. -c $< -o $@

# Vendored from Iris. Keep the main project strict without rewriting this small
# terminal editor for conversion diagnostics unrelated to H3.
$(OBJDIR)/linenoise.o: CFLAGS += -Wno-conversion -Wno-variadic-macro-arguments-omitted

-include $(wildcard $(OBJDIR)/*.d $(TOBJDIR)/*.d)

clean:
	rm -rf $(BUILD)
