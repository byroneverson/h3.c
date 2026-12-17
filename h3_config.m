#import <Foundation/Foundation.h>

#include "h3_config.h"

// Helper macro to safely extract strings and duplicate them for C
static char *h3_dup_string(NSDictionary *dict, NSString *key, BOOL *hasError) {
    id val = dict[key];
    if (!val || [val isEqual:[NSNull null]]) return NULL;
    if (![val isKindOfClass:[NSString class]]) {
        fprintf(stderr, "Config Error: Key '%s' must be a string.\n", [key UTF8String]);
        *hasError = YES;
        return NULL;
    }
    return strdup([val UTF8String]);
}

// Helper for numeric/boolean extractions with type verification
static BOOL h3_validate_type(id val, Class expectedClass, NSString *key) {
    if (!val || [val isEqual:[NSNull null]]) return YES;
    if (![val isKindOfClass:expectedClass]) {
        fprintf(stderr, "Config Error: Key '%s' has an invalid data type.\n", [key UTF8String]);
        return NO;
    }
    return YES;
}

h3_config *h3_config_load(const char *filepath) {
    if (!filepath) return NULL;

    @autoreleasepool {
        NSString *path = [NSString stringWithUTF8String:filepath];
        NSData *data = [NSData dataWithContentsOfFile:path];
        if (!data) {
            fprintf(stderr, "Error: Could not read config file at path: %s\n", filepath);
            return NULL;
        }

        NSError *error = nil;
        id jsonObject = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
        if (error || ![jsonObject isKindOfClass:[NSDictionary class]]) {
            fprintf(stderr, "Error: Failed to parse JSON config: %s\n",
                    [[error localizedDescription] UTF8String] ? [[error localizedDescription] UTF8String] : "Root is not a dictionary");
            return NULL;
        }

        NSDictionary *dict = (NSDictionary *)jsonObject;
        BOOL hasError = NO;

        // Define valid configuration keys to catch typos
        NSSet *validKeys = [NSSet setWithObjects:
            @"model-dir", @"prompt", @"output",
            @"width", @"height", @"render-width", @"render-height", @"frames", @"seconds",
            @"steps", @"reuse", @"layers", @"core-reuse", @"seed",
            @"reuse-steps",
            @"first-frame", @"last-frame", @"ref-image-size", @"frames-dir",
            @"references",
            @"show", @"zoom", @"preview-frames", @"preview-mode", @"preview-denoise",
            @"text-enc-size", @"use-f16-dit", @"loras", @"lup-loras",
            @"lup-enabled", @"lup-scale", @"lup-denoise", @"lup-steps",
            @"lup-shift", @"lup-start-offset",
            @"token-reduction", @"ssd-streaming", @"use-int8-row-fc2", @"use-reference-rope",
            @"use-tensor-ops", @"tensor-ops-mode",
            @"sparse", @"sol-tau", @"sol-min-tokens", @"sol-start-fraction",
            @"veda-predictor", @"veda-sparsity", @"veda-reference-sparsity",
            @"use-int8-mlp", @"use-int8-qkv", @"use-int8-attention-out",
            @"use-int8-fused-inputs", @"use-int8-cached-scales",
            @"use-int8-fc1-known-k", @"use-int8-128t-quantizer",
            @"use-int8-fused-qkv-rope", @"use-int8-vector-qkv-rms",
            @"use-int8-head-major-attention-out",
            // Development flags (dev-*): replacements for the
            // H3_* env-var instruments; see h3_dev.h.
            @"dev-disable-veda", @"dev-disable-sol", @"dev-dit-f32-final",
            @"dev-disable-fused-mlp", @"dev-disable-dit-activation-alias", @"dev-disable-fused-patch-cast",
            @"dev-scalar-patch", @"dev-disable-fused-patch-pack", @"dev-disable-fused-final-slice",
            @"dev-disable-fused-final-head", @"dev-disable-fused-gate-adaln", @"dev-disable-nax-mlp",
            @"dev-disable-fused-token-pool-adaln", @"dev-disable-fused-token-adaln", @"dev-disable-fused-cross-block-adaln",
            @"dev-int8-keep-bf16-attention-out", @"dev-int8-keep-bf16-qkv", @"dev-int8-keep-bf16-mlp",
            @"dev-bench-int8-attention-out-ab", @"dev-bench-int8-qkv-ab", @"dev-bench-int8-mlp-ab",
            @"dev-flash-bf16-emulate", @"dev-disable-graph-data-cache", @"dev-debug-gpu-memory",
            @"dev-zero-copy-weights", @"dev-disable-mma-linear", @"dev-disable-nax-linear",
            @"dev-disable-nax-linear-morton4", @"dev-disable-coop-qkv", @"dev-disable-cached-qkv",
            @"dev-disable-split-nax-qkv", @"dev-disable-head-major-sdpa", @"dev-disable-sdpa-flash",
            @"dev-disable-nax-morton", @"dev-disable-nax-morton-fc1", @"dev-disable-nax-morton-fc2",
            @"dev-disable-nax-morton4", @"dev-disable-nax-morton4-fc1", @"dev-disable-nax-morton4-fc2",
            @"dev-int8-vector-quant", @"dev-disable-int8-local-scales", @"dev-disable-int8-linear-known",
            @"dev-disable-int8-group-fc2-threadgroup", @"dev-int8-group-fc2-local128", @"dev-int8-fc1-local",
            @"dev-disable-fc1-full-k", @"dev-disable-exact-simd-gate-adaln", @"dev-disable-vector-gate-adaln",
            @"dev-disable-qkv-local-scales", @"dev-disable-qkv-full-k", @"dev-disable-vector-qkv-rope",
            @"dev-nax-split-rows", @"dev-audio-encoder-trace", @"dev-debug-vision",
            @"dev-debug-vision-steps", @"dev-dit-command-blocks", @"dev-gpu-sampler-window",
            @"dev-qwen-prefetch", @"dev-qwen-prefetch-depth", @"dev-vae-tile-pixels",
            @"dev-conv3d-mma-tile", @"dev-token-reduction-scale", @"dev-int8-activation-clip",
            @"dev-token-reduction-blocks", @"dev-token-reduction-early", @"dev-dit-layer-policy",
            @"dev-flash-bf16-mode", @"dev-flash-f16-mode", @"dev-int8-mlp-stage",
            @"dev-int8-group-quant-128-cache", @"dev-reuse-mps-command", @"dev-veda-mpp",
            @"dev-ffmpeg", @"dev-ffprobe",

            // Deprecated inverted aliases of the use-int8-* keys above;
            // honored when the new key is absent (see the parse block).
            @"use-slower-bf16-mlp", @"use-slower-bf16-qkv",
            @"use-slower-bf16-attention-output",
            @"use-slower-unfused-int8-inputs",
            @"use-slower-uncached-int8-scales", @"use-slower-dynamic-fc1-k",
            @"use-slower-grouped-quantizer",
            @"use-slower-row-major-attention-output",
            @"use-slower-unfused-qkv-rope", @"use-slower-scalar-qkv-rms",
            @"profile", @"info", nil];

        for (NSString *key in dict.allKeys) {
            if (![validKeys containsObject:key]) {
                fprintf(stderr, "Config Warning: Unknown configuration key '%s' found.\n", [key UTF8String]);
            }
        }

        // Allocate configuration struct and initialize with defaults macro
        h3_config *config = (h3_config *)malloc(sizeof(h3_config));
        if (!config) return NULL;

        *config = (h3_config)H3_CONFIG_DEFAULT;

        // --- Populate Core Fields ---
        config->model_dir = h3_dup_string(dict, @"model-dir", &hasError);
        config->prompt = h3_dup_string(dict, @"prompt", &hasError);
        config->output = h3_dup_string(dict, @"output", &hasError);

        #define PARSE_INT(keyStr, targetField) \
            if (dict[keyStr]) { \
                if (!h3_validate_type(dict[keyStr], [NSNumber class], keyStr)) hasError = YES; \
                else targetField = [dict[keyStr] intValue]; \
            }

        #define PARSE_FLOAT(keyStr, targetField) \
            if (dict[keyStr]) { \
                if (!h3_validate_type(dict[keyStr], [NSNumber class], keyStr)) hasError = YES; \
                else targetField = [dict[keyStr] floatValue]; \
            }

        #define PARSE_BOOL(keyStr, targetField) \
            if (dict[keyStr]) { \
                if (!h3_validate_type(dict[keyStr], [NSNumber class], keyStr)) hasError = YES; \
                else targetField = [dict[keyStr] boolValue]; \
            }

        /* Deprecated inverted aliases: the old use-slower-* int8 keys were
         * replaced by use-int8-* keys with the logic reversed (the new keys
         * default true: use the int8 route wherever the hardware allows,
         * apple10). An old key is honored only when its new counterpart is
         * absent; a warning is printed when the old value was true, since
         * that now inverts the route to its slower variant. */
        #define PARSE_DEPRECATED_BOOL_ALIAS(oldKey, newKey, targetField) \
            if (dict[oldKey]) { \
                if (!h3_validate_type(dict[oldKey], [NSNumber class], oldKey)) hasError = YES; \
                else { \
                    BOOL oldValue = [dict[oldKey] boolValue]; \
                    if (!dict[newKey]) targetField = !oldValue; \
                    if (oldValue) \
                        fprintf(stderr, "Config Warning: '%s' is deprecated; " \
                                "use '%s' instead (int8 routes now default on).\n", \
                                [oldKey UTF8String], [newKey UTF8String]); \
                } \
            }

        PARSE_INT(@"width", config->width);
        PARSE_INT(@"height", config->height);
        PARSE_INT(@"render-width", config->render_width);
        PARSE_INT(@"render-height", config->render_height);

        // Mutually Exclusive Check: frames vs seconds
        if (dict[@"frames"] && dict[@"seconds"]) {
            fprintf(stderr, "Config Error: 'frames' and 'seconds' are mutually exclusive. Please specify only one.\n");
            hasError = YES;
        }
        PARSE_INT(@"frames", config->frames);
        if (dict[@"seconds"]) {
            id secVal = dict[@"seconds"];
            if (![secVal isKindOfClass:[NSNumber class]]) {
                fprintf(stderr, "Config Error: 'seconds' must be a number.\n");
                hasError = YES;
            } else {
                double seconds = [secVal doubleValue];
                // Assuming H3_FPS is defined or standard 24.0
                double frames = seconds * (double)H3_FPS;
                if (!isfinite(seconds) || seconds <= 0.0 || !isfinite(frames) || frames > (double)INT32_MAX) {
                    fprintf(stderr, "Config Error: invalid seconds value provided.\n");
                    hasError = YES;
                } else {
                    long long rounded = llround(frames);
                    if (rounded < 1 || rounded > INT32_MAX) {
                        fprintf(stderr, "Config Error: invalid seconds resulting in out-of-bounds frames.\n");
                        hasError = YES;
                    } else {
                        config->seconds = (float)seconds;
                        config->frames = (int)rounded;
                    }
                }
            }
        }

        PARSE_INT(@"steps", config->steps);
        PARSE_INT(@"reuse", config->reuse);
        // Custom reuse schedule: an array of step indices. Increasing
        // and must include 0 and steps-1 (validated where the sigma
        // schedule is known, h3_dit_denoise).
        {
            NSArray *reuseStepsArray = dict[@"reuse-steps"];
            if (reuseStepsArray) {
                if (![reuseStepsArray isKindOfClass:[NSArray class]]) {
                    fprintf(stderr, "Config Error: 'reuse-steps' must be an array.\n");
                    hasError = YES;
                } else {
                    NSUInteger count = reuseStepsArray.count;
                    if (count > 0) {
                        config->reuse_steps =
                            (int32_t *)calloc(count, sizeof(int32_t));
                        config->reuse_steps_count = count;
                        for (NSUInteger i = 0; i < count; i++) {
                            id stepVal = reuseStepsArray[i];
                            if (![stepVal isKindOfClass:[NSNumber class]] ||
                                [stepVal doubleValue] < 0 ||
                                [stepVal doubleValue] > 2147483647.0 ||
                                [stepVal doubleValue] != (double)(NSInteger)[stepVal doubleValue]) {
                                fprintf(stderr, "Config Error: 'reuse-steps' entries must be non-negative integers.\n");
                                hasError = YES;
                                break;
                            }
                            config->reuse_steps[i] = (int32_t)[stepVal intValue];
                        }
                    }
                }
            }
        }
        PARSE_INT(@"layers", config->layers);
        PARSE_INT(@"core-reuse", config->core_reuse);

        if (dict[@"seed"]) {
            if (!h3_validate_type(dict[@"seed"], [NSNumber class], @"seed")) hasError = YES;
            else config->seed = [dict[@"seed"] longLongValue];
        }

        config->first_frame = h3_dup_string(dict, @"first-frame", &hasError);
        config->last_frame = h3_dup_string(dict, @"last-frame", &hasError);
        config->frames_dir = h3_dup_string(dict, @"frames-dir", &hasError);

        if (dict[@"ref-image-size"]) {
            NSString *val = dict[@"ref-image-size"];
            if ([val isKindOfClass:[NSString class]]) {
                if ([val caseInsensitiveCompare:@"match"] == NSOrderedSame) config->reference_image_size = H3_REFERENCE_IMAGE_MATCH;
                else if ([val caseInsensitiveCompare:@"max"] == NSOrderedSame) config->reference_image_size = H3_REFERENCE_IMAGE_MAX;
                else {
                    fprintf(stderr, "Config Error: --ref-image-size must be 'match' or 'max'\n");
                    hasError = YES;
                }
            } else {
                hasError = YES;
            }
        }

        // --- Parse References Array into h3_reference struct array ---
        NSArray *refArray = dict[@"references"];
        if (refArray) {
            if (![refArray isKindOfClass:[NSArray class]]) {
                fprintf(stderr, "Config Error: 'references' must be an array.\n");
                hasError = YES;
            } else {
                NSUInteger count = refArray.count;
                if (count > H3_MAX_REFERENCES) {
                    fprintf(stderr, "Config Error: Too many references (%lu). Maximum allowed is %d.\n", (unsigned long)count, H3_MAX_REFERENCES);
                    hasError = YES;
                    count = H3_MAX_REFERENCES;
                }
                if (count > 0) {
                    config->references = (h3_reference *)calloc(count, sizeof(h3_reference));
                    config->reference_count = count;
                    for (size_t i = 0; i < count; i++) {
                        NSDictionary *refDict = refArray[i];
                        if (![refDict isKindOfClass:[NSDictionary class]]) {
                            fprintf(stderr, "Config Error: Reference item at index %zu must be an object.\n", i);
                            hasError = YES;
                            continue;
                        }
                        NSString *typeStr = refDict[@"type"];
                        NSString *pathStr = refDict[@"path"];
                        if (![typeStr isKindOfClass:[NSString class]] || ![pathStr isKindOfClass:[NSString class]]) {
                            fprintf(stderr, "Config Error: Reference at index %zu requires string 'type' and 'path'.\n", i);
                            hasError = YES;
                            continue;
                        }
                        config->references[i].kind = H3_REFERENCE_IMAGE;
                        config->references[i].path = strdup([pathStr UTF8String]);
                        config->references[i].audio_path = NULL;
                        config->references[i].include_embedded_audio = 1;
                        if ([typeStr caseInsensitiveCompare:@"image"] == NSOrderedSame) {
                            config->references[i].kind = H3_REFERENCE_IMAGE;
                        } else if ([typeStr caseInsensitiveCompare:@"video"] == NSOrderedSame) {
                            config->references[i].kind = H3_REFERENCE_VIDEO;
                            if (refDict[@"audio"] && [refDict[@"audio"] isKindOfClass:[NSNumber class]]) {
                                config->references[i].include_embedded_audio = [refDict[@"audio"] boolValue] ? 1 : 0;
                            }
                        } else if ([typeStr caseInsensitiveCompare:@"silent-video"] == NSOrderedSame) {
                            config->references[i].kind = H3_REFERENCE_VIDEO;
                            config->references[i].include_embedded_audio = 0;
                        } else if ([typeStr caseInsensitiveCompare:@"video-audio"] == NSOrderedSame) {
                            config->references[i].kind = H3_REFERENCE_VIDEO_AUDIO;
                            NSString *audioPathStr = refDict[@"audio-path"];
                            if ([audioPathStr isKindOfClass:[NSString class]]) {
                                config->references[i].audio_path = strdup([audioPathStr UTF8String]);
                            } else {
                                fprintf(stderr, "Config Error: 'video-audio' reference requires 'audio-path'.\n");
                                hasError = YES;
                            }
                        } else if ([typeStr caseInsensitiveCompare:@"audio"] == NSOrderedSame) {
                            config->references[i].kind = H3_REFERENCE_AUDIO;
                        } else {
                            fprintf(stderr, "Config Error: Unknown reference type '%s'.\n", [typeStr UTF8String]);
                            hasError = YES;
                        }
                    }
                }
            }
        }

        PARSE_BOOL(@"show", config->show);
        PARSE_FLOAT(@"zoom", config->zoom);
        PARSE_INT(@"preview-denoise", config->preview_denoise);
        PARSE_INT(@"preview-frames", config->preview_frames);

        if (dict[@"preview-mode"]) {
            NSString *val = dict[@"preview-mode"];
            if ([val isKindOfClass:[NSString class]]) {
                if ([val caseInsensitiveCompare:@"raw"] == NSOrderedSame) config->preview_mode = H3_PREVIEW_RAW;
                else if ([val caseInsensitiveCompare:@"estimate"] == NSOrderedSame) config->preview_mode = H3_PREVIEW_ESTIMATE;
                else {
                    fprintf(stderr, "Config Error: 'preview-mode' must be 'raw' or 'estimate'\n");
                    hasError = YES;
                }
            } else {
                hasError = YES;
            }
        }

        if (dict[@"text-enc-size"]) {
            id encVal = dict[@"text-enc-size"];
            if ([encVal isKindOfClass:[NSString class]]) {
                if ([encVal caseInsensitiveCompare:@"4b"] == NSOrderedSame) config->text_enc_size = H3_TEXT_ENC_4B;
                else if ([encVal caseInsensitiveCompare:@"8b"] == NSOrderedSame) config->text_enc_size = H3_TEXT_ENC_8B;
                else if ([encVal caseInsensitiveCompare:@"32b"] == NSOrderedSame) config->text_enc_size = H3_TEXT_ENC_32B;
                else {
                    fprintf(stderr, "Config Error: 'text-enc-size' must be '4b', '8b', or '32b'\n");
                    hasError = YES;
                }
            } else if ([encVal isKindOfClass:[NSNumber class]]) {
                config->text_enc_size = [encVal intValue];
            } else {
                hasError = YES;
            }
        }

        PARSE_BOOL(@"use-f16-dit", config->use_f16_dit);

        // Parse LoRAs into h3_lora array
        NSArray *loraArray = dict[@"loras"];
        if (loraArray) {
            if (![loraArray isKindOfClass:[NSArray class]]) {
                fprintf(stderr, "Config Error: 'loras' must be an array.\n");
                hasError = YES;
            } else {
                NSUInteger count = loraArray.count;
                if (count > H3_MAX_LORAS) {
                    fprintf(stderr, "Config Error: Too many loras (%lu). Maximum allowed is %d.\n", (unsigned long)count, H3_MAX_LORAS);
                    hasError = YES;
                    count = H3_MAX_LORAS;
                }
                if (count > 0) {
                    config->loras = (h3_lora *)calloc(count, sizeof(h3_lora));
                    config->lora_count = count;
                    for (size_t i = 0; i < count; i++) {
                        NSDictionary *loraDict = loraArray[i];
                        if (![loraDict isKindOfClass:[NSDictionary class]]) {
                            fprintf(stderr, "Config Error: Lora item at index %zu must be an object.\n", i);
                            hasError = YES;
                            continue;
                        }
                        NSString *pathStr = loraDict[@"path"];
                        if (![pathStr isKindOfClass:[NSString class]]) {
                            fprintf(stderr, "Config Error: Lora at index %zu requires string 'path'.\n", i);
                            hasError = YES;
                            continue;
                        }
                        config->loras[i].path = strdup([pathStr UTF8String]);
                        // Default strength to 1.0 if not provided or invalid
                        config->loras[i].strength = 1.0f;
                        id strengthVal = loraDict[@"strength"];
                        if ([strengthVal isKindOfClass:[NSNumber class]]) {
                            config->loras[i].strength = [strengthVal floatValue];
                        }
                    }
                }
            }
        }

        // Parse the optional hi-res-only LoRA set ("lup-loras")
        NSArray *lupLoraArray = dict[@"lup-loras"];
        if (lupLoraArray) {
            if (![lupLoraArray isKindOfClass:[NSArray class]]) {
                fprintf(stderr, "Config Error: 'lup-loras' must be an array.\n");
                hasError = YES;
            } else {
                NSUInteger count = lupLoraArray.count;
                if (count > H3_MAX_LORAS) {
                    fprintf(stderr, "Config Error: Too many lup loras (%lu). Maximum allowed is %d.\n", (unsigned long)count, H3_MAX_LORAS);
                    count = H3_MAX_LORAS;
                }
                if (count > 0) {
                    config->lup_loras = (h3_lora *)calloc(count, sizeof(h3_lora));
                    config->lup_lora_count = count;
                    for (size_t i = 0; i < count; i++) {
                        NSDictionary *loraDict = lupLoraArray[i];
                        if (![loraDict isKindOfClass:[NSDictionary class]]) {
                            fprintf(stderr, "Config Error: Lup lora item at index %zu must be an object.\n", i);
                            hasError = YES;
                            continue;
                        }
                        NSString *pathStr = loraDict[@"path"];
                        if (![pathStr isKindOfClass:[NSString class]]) {
                            fprintf(stderr, "Config Error: Lup lora at index %zu requires string 'path'.\n", i);
                            hasError = YES;
                            continue;
                        }
                        config->lup_loras[i].path = strdup([pathStr UTF8String]);
                        config->lup_loras[i].strength = 1.0f;
                        id strengthVal = loraDict[@"strength"];
                        if ([strengthVal isKindOfClass:[NSNumber class]]) {
                            config->lup_loras[i].strength = [strengthVal floatValue];
                        }
                    }
                }
            }
        }

        PARSE_BOOL(@"lup-enabled", config->lup_config.enabled);
        PARSE_FLOAT(@"lup-scale", config->lup_config.scale);
        PARSE_FLOAT(@"lup-denoise", config->lup_config.denoise);
        PARSE_FLOAT(@"lup-start-offset", config->lup_config.start_offset);
        PARSE_INT(@"lup-steps", config->lup_config.steps);
        PARSE_INT(@"lup-shift", config->lup_config.shift);

        PARSE_BOOL(@"token-reduction", config->token_reduction);
        PARSE_BOOL(@"ssd-streaming", config->ssd_streaming);
        PARSE_BOOL(@"use-int8-row-fc2", config->use_int8_row_fc2);
        PARSE_BOOL(@"use-reference-rope", config->use_reference_rope);
        if (dict[@"sparse"]) {
            id sparseVal = dict[@"sparse"];
            if ([sparseVal isKindOfClass:[NSString class]]) {
                if ([sparseVal caseInsensitiveCompare:@"off"] == NSOrderedSame) config->sparse = H3_SPARSE_OFF;
                else if ([sparseVal caseInsensitiveCompare:@"sol"] == NSOrderedSame) config->sparse = H3_SPARSE_SOL;
                else if ([sparseVal caseInsensitiveCompare:@"veda"] == NSOrderedSame) config->sparse = H3_SPARSE_VEDA;
                else {
                    fprintf(stderr, "Config Error: 'sparse' must be 'off', 'sol', or 'veda'\n");
                    hasError = YES;
                }
            } else {
                hasError = YES;
            }
        }
        PARSE_FLOAT(@"sol-tau", config->sol_tau);
        PARSE_INT(@"sol-min-tokens", config->sol_min_tokens);
        PARSE_FLOAT(@"sol-start-fraction", config->sol_start_fraction);
        config->veda_predictor =
            h3_dup_string(dict, @"veda-predictor", &hasError);
        PARSE_FLOAT(@"veda-sparsity", config->veda_sparsity);
        PARSE_FLOAT(@"veda-reference-sparsity", config->veda_reference_sparsity);
        // Tensor ops (Metal 4 / neural accelerators): the master
        // enablement surface, replacing the old H3_NAX env var. The
        // mode key only acts when use_tensor_ops is true.
        PARSE_BOOL(@"use-tensor-ops", config->use_tensor_ops);
        if (dict[@"tensor-ops-mode"]) {
            id modeVal = dict[@"tensor-ops-mode"];
            if ([modeVal isKindOfClass:[NSString class]]) {
                if ([modeVal caseInsensitiveCompare:@"attn"] == NSOrderedSame) config->tensor_ops_mode = H3_TENSOR_OPS_ATTN;
                else if ([modeVal caseInsensitiveCompare:@"qkv-attn"] == NSOrderedSame) config->tensor_ops_mode = H3_TENSOR_OPS_QKV_ATTN;
                else if ([modeVal caseInsensitiveCompare:@"qkv"] == NSOrderedSame) config->tensor_ops_mode = H3_TENSOR_OPS_QKV;
                else if ([modeVal caseInsensitiveCompare:@"mlp"] == NSOrderedSame) config->tensor_ops_mode = H3_TENSOR_OPS_MLP;
                else {
                    fprintf(stderr, "Config Error: 'tensor-ops-mode' must be 'attn', 'qkv', 'qkv-attn', or 'mlp'\n");
                    hasError = YES;
                }
            } else {
                hasError = YES;
            }
        }
        // int8 route tuning: new use-int8-* keys are canonical (default
        // true); the old use-slower-* keys survive as deprecated inverted
        // aliases so existing config files and studio keep working.
        PARSE_DEPRECATED_BOOL_ALIAS(@"use-slower-bf16-mlp", @"use-int8-mlp", config->use_int8_mlp);
        PARSE_DEPRECATED_BOOL_ALIAS(@"use-slower-bf16-qkv", @"use-int8-qkv", config->use_int8_qkv);
        PARSE_DEPRECATED_BOOL_ALIAS(@"use-slower-bf16-attention-output", @"use-int8-attention-out", config->use_int8_attention_out);
        PARSE_DEPRECATED_BOOL_ALIAS(@"use-slower-unfused-int8-inputs", @"use-int8-fused-inputs", config->use_int8_fused_inputs);
        PARSE_DEPRECATED_BOOL_ALIAS(@"use-slower-uncached-int8-scales", @"use-int8-cached-scales", config->use_int8_cached_scales);
        PARSE_DEPRECATED_BOOL_ALIAS(@"use-slower-dynamic-fc1-k", @"use-int8-fc1-known-k", config->use_int8_fc1_known_k);
        PARSE_DEPRECATED_BOOL_ALIAS(@"use-slower-grouped-quantizer", @"use-int8-128t-quantizer", config->use_int8_128t_quantizer);
        PARSE_DEPRECATED_BOOL_ALIAS(@"use-slower-row-major-attention-output", @"use-int8-head-major-attention-out", config->use_int8_head_major_attention_out);
        PARSE_DEPRECATED_BOOL_ALIAS(@"use-slower-unfused-qkv-rope", @"use-int8-fused-qkv-rope", config->use_int8_fused_qkv_rope);
        PARSE_DEPRECATED_BOOL_ALIAS(@"use-slower-scalar-qkv-rms", @"use-int8-vector-qkv-rms", config->use_int8_vector_qkv_rms);

        // --- Development flags (dev-*): the env-to-config phase 3
        // conversion. All default to the old env-unset behavior.
        PARSE_BOOL(@"dev-disable-veda", config->dev_disable_veda);
        PARSE_BOOL(@"dev-disable-sol", config->dev_disable_sol);
        PARSE_BOOL(@"dev-dit-f32-final", config->dev_dit_f32_final);
        PARSE_BOOL(@"dev-disable-fused-mlp", config->dev_disable_fused_mlp);
        PARSE_BOOL(@"dev-disable-dit-activation-alias", config->dev_disable_dit_activation_alias);
        PARSE_BOOL(@"dev-disable-fused-patch-cast", config->dev_disable_fused_patch_cast);
        PARSE_BOOL(@"dev-scalar-patch", config->dev_scalar_patch);
        PARSE_BOOL(@"dev-disable-fused-patch-pack", config->dev_disable_fused_patch_pack);
        PARSE_BOOL(@"dev-disable-fused-final-slice", config->dev_disable_fused_final_slice);
        PARSE_BOOL(@"dev-disable-fused-final-head", config->dev_disable_fused_final_head);
        PARSE_BOOL(@"dev-disable-fused-gate-adaln", config->dev_disable_fused_gate_adaln);
        PARSE_BOOL(@"dev-disable-nax-mlp", config->dev_disable_nax_mlp);
        PARSE_BOOL(@"dev-disable-fused-token-pool-adaln", config->dev_disable_fused_token_pool_adaln);
        PARSE_BOOL(@"dev-disable-fused-token-adaln", config->dev_disable_fused_token_adaln);
        PARSE_BOOL(@"dev-disable-fused-cross-block-adaln", config->dev_disable_fused_cross_block_adaln);
        PARSE_BOOL(@"dev-int8-keep-bf16-attention-out", config->dev_int8_keep_bf16_attention_out);
        PARSE_BOOL(@"dev-int8-keep-bf16-qkv", config->dev_int8_keep_bf16_qkv);
        PARSE_BOOL(@"dev-int8-keep-bf16-mlp", config->dev_int8_keep_bf16_mlp);
        PARSE_BOOL(@"dev-bench-int8-attention-out-ab", config->dev_bench_int8_attention_out_ab);
        PARSE_BOOL(@"dev-bench-int8-qkv-ab", config->dev_bench_int8_qkv_ab);
        PARSE_BOOL(@"dev-bench-int8-mlp-ab", config->dev_bench_int8_mlp_ab);
        PARSE_BOOL(@"dev-flash-bf16-emulate", config->dev_flash_bf16_emulate);
        PARSE_BOOL(@"dev-disable-graph-data-cache", config->dev_disable_graph_data_cache);
        PARSE_BOOL(@"dev-debug-gpu-memory", config->dev_debug_gpu_memory);
        config->dev_zero_copy_weights = h3_dup_string(dict, @"dev-zero-copy-weights", &hasError);
        PARSE_BOOL(@"dev-disable-mma-linear", config->dev_disable_mma_linear);
        PARSE_BOOL(@"dev-disable-nax-linear", config->dev_disable_nax_linear);
        PARSE_BOOL(@"dev-disable-nax-linear-morton4", config->dev_disable_nax_linear_morton4);
        PARSE_BOOL(@"dev-disable-coop-qkv", config->dev_disable_coop_qkv);
        PARSE_BOOL(@"dev-disable-cached-qkv", config->dev_disable_cached_qkv);
        PARSE_BOOL(@"dev-disable-split-nax-qkv", config->dev_disable_split_nax_qkv);
        PARSE_BOOL(@"dev-disable-head-major-sdpa", config->dev_disable_head_major_sdpa);
        PARSE_BOOL(@"dev-disable-sdpa-flash", config->dev_disable_sdpa_flash);
        PARSE_BOOL(@"dev-disable-nax-morton", config->dev_disable_nax_morton);
        PARSE_BOOL(@"dev-disable-nax-morton-fc1", config->dev_disable_nax_morton_fc1);
        PARSE_BOOL(@"dev-disable-nax-morton-fc2", config->dev_disable_nax_morton_fc2);
        PARSE_BOOL(@"dev-disable-nax-morton4", config->dev_disable_nax_morton4);
        PARSE_BOOL(@"dev-disable-nax-morton4-fc1", config->dev_disable_nax_morton4_fc1);
        PARSE_BOOL(@"dev-disable-nax-morton4-fc2", config->dev_disable_nax_morton4_fc2);
        PARSE_BOOL(@"dev-int8-vector-quant", config->dev_int8_vector_quant);
        PARSE_BOOL(@"dev-disable-int8-local-scales", config->dev_disable_int8_local_scales);
        PARSE_BOOL(@"dev-disable-int8-linear-known", config->dev_disable_int8_linear_known);
        PARSE_BOOL(@"dev-disable-int8-group-fc2-threadgroup", config->dev_disable_int8_group_fc2_threadgroup);
        PARSE_BOOL(@"dev-int8-group-fc2-local128", config->dev_int8_group_fc2_local128);
        PARSE_BOOL(@"dev-int8-fc1-local", config->dev_int8_fc1_local);
        PARSE_BOOL(@"dev-disable-fc1-full-k", config->dev_disable_fc1_full_k);
        PARSE_BOOL(@"dev-disable-exact-simd-gate-adaln", config->dev_disable_exact_simd_gate_adaln);
        PARSE_BOOL(@"dev-disable-vector-gate-adaln", config->dev_disable_vector_gate_adaln);
        PARSE_BOOL(@"dev-disable-qkv-local-scales", config->dev_disable_qkv_local_scales);
        PARSE_BOOL(@"dev-disable-qkv-full-k", config->dev_disable_qkv_full_k);
        PARSE_BOOL(@"dev-disable-vector-qkv-rope", config->dev_disable_vector_qkv_rope);
        PARSE_INT(@"dev-nax-split-rows", config->dev_nax_split_rows);
        PARSE_BOOL(@"dev-audio-encoder-trace", config->dev_audio_encoder_trace);
        PARSE_BOOL(@"dev-debug-vision", config->dev_debug_vision);
        PARSE_BOOL(@"dev-debug-vision-steps", config->dev_debug_vision_steps);
        PARSE_INT(@"dev-dit-command-blocks", config->dev_dit_command_blocks);
        PARSE_INT(@"dev-gpu-sampler-window", config->dev_gpu_sampler_window);
        PARSE_INT(@"dev-qwen-prefetch", config->dev_qwen_prefetch);
        PARSE_INT(@"dev-qwen-prefetch-depth", config->dev_qwen_prefetch_depth);
        PARSE_INT(@"dev-vae-tile-pixels", config->dev_vae_tile_pixels);
        PARSE_INT(@"dev-conv3d-mma-tile", config->dev_conv3d_mma_tile);
        PARSE_FLOAT(@"dev-token-reduction-scale", config->dev_token_reduction_scale);
        PARSE_FLOAT(@"dev-int8-activation-clip", config->dev_int8_activation_clip);
        config->dev_token_reduction_blocks = h3_dup_string(dict, @"dev-token-reduction-blocks", &hasError);
        config->dev_token_reduction_early = h3_dup_string(dict, @"dev-token-reduction-early", &hasError);
        config->dev_dit_layer_policy = h3_dup_string(dict, @"dev-dit-layer-policy", &hasError);
        config->dev_flash_bf16_mode = h3_dup_string(dict, @"dev-flash-bf16-mode", &hasError);
        config->dev_flash_f16_mode = h3_dup_string(dict, @"dev-flash-f16-mode", &hasError);
        config->dev_int8_mlp_stage = h3_dup_string(dict, @"dev-int8-mlp-stage", &hasError);
        config->dev_int8_group_quant_128_cache = h3_dup_string(dict, @"dev-int8-group-quant-128-cache", &hasError);
        config->dev_reuse_mps_command = h3_dup_string(dict, @"dev-reuse-mps-command", &hasError);
        config->dev_veda_mpp = h3_dup_string(dict, @"dev-veda-mpp", &hasError);
        config->dev_ffmpeg = h3_dup_string(dict, @"dev-ffmpeg", &hasError);
        config->dev_ffprobe = h3_dup_string(dict, @"dev-ffprobe", &hasError);
        PARSE_BOOL(@"use-int8-mlp", config->use_int8_mlp);
        PARSE_BOOL(@"use-int8-qkv", config->use_int8_qkv);
        PARSE_BOOL(@"use-int8-attention-out", config->use_int8_attention_out);
        PARSE_BOOL(@"use-int8-fused-inputs", config->use_int8_fused_inputs);
        PARSE_BOOL(@"use-int8-cached-scales", config->use_int8_cached_scales);
        PARSE_BOOL(@"use-int8-fc1-known-k", config->use_int8_fc1_known_k);
        PARSE_BOOL(@"use-int8-128t-quantizer", config->use_int8_128t_quantizer);
        PARSE_BOOL(@"use-int8-fused-qkv-rope", config->use_int8_fused_qkv_rope);
        PARSE_BOOL(@"use-int8-vector-qkv-rms", config->use_int8_vector_qkv_rms);
        PARSE_BOOL(@"use-int8-head-major-attention-out", config->use_int8_head_major_attention_out);

        PARSE_BOOL(@"profile", config->profile);
        PARSE_BOOL(@"info", config->info);

        #undef PARSE_INT
        #undef PARSE_FLOAT
        #undef PARSE_BOOL
        #undef PARSE_DEPRECATED_BOOL_ALIAS

        if (hasError) {
            fprintf(stderr, "Error: Configuration validation failed.\n");
            h3_config_free(config);
            return NULL;
        }

        return config;
    }
}

void h3_config_free(h3_config *config) {
    if (!config) return;

    free(config->model_dir);
    free(config->prompt);
    free(config->output);
    free(config->first_frame);
    free(config->last_frame);
    free(config->frames_dir);
    free(config->veda_predictor);
    free(config->reuse_steps);
    free((char *)config->dev_token_reduction_blocks);
    free((char *)config->dev_token_reduction_early);
    free((char *)config->dev_dit_layer_policy);
    free((char *)config->dev_flash_bf16_mode);
    free((char *)config->dev_flash_f16_mode);
    free((char *)config->dev_int8_mlp_stage);
    free((char *)config->dev_int8_group_quant_128_cache);
    free((char *)config->dev_reuse_mps_command);
    free((char *)config->dev_veda_mpp);
    free((char *)config->dev_ffmpeg);
    free((char *)config->dev_zero_copy_weights);
    free((char *)config->dev_ffprobe);

    if (config->references) {
        for (size_t i = 0; i < config->reference_count; i++) {
            free(config->references[i].path);
            free(config->references[i].audio_path);
        }
        free(config->references);
    }

    if (config->loras) {
        for (size_t i = 0; i < config->lora_count; i++) {
            free(config->loras[i].path);
        }
        free(config->loras);
    }

    if (config->lup_loras) {
        for (size_t i = 0; i < config->lup_lora_count; i++) {
            free(config->lup_loras[i].path);
        }
        free(config->lup_loras);
    }

    free(config);
}
