#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "h3_gpu.h"
#include "h3_host.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    MPSDataType mps;
    size_t size;
    NSString *str;
} gpu_dtype;

static gpu_dtype gpu_dtypes[] = {
    { MPSDataTypeFloat32,   4, @"f32" },    // H3_GPU_F32
    { MPSDataTypeBFloat16,  2, @"bf16" },   // H3_GPU_BF32
    { MPSDataTypeInt8,      1, @"i8" },     // H3_GPU_I8
    { MPSDataTypeUInt32,    4, @"u32" },    // H3_GPU_U32
    { MPSDataTypeFloat16,   2, @"f16" },    // H3_GPU_F16
};

@class H3GPU;
@interface H3Tensor : NSObject
@property(nonatomic, strong) id<MTLBuffer> buffer;
@property(nonatomic) size_t elements;
@property(nonatomic) size_t bytes;
@property(nonatomic) h3_gpu_dtype dtype;
@property(nonatomic, weak) H3GPU *owner;
@property(nonatomic, strong) MPSGraphTensorData *graphData;
@property(nonatomic, strong) NSArray<NSNumber *> *graphDataShape;
@property(nonatomic) MPSDataType graphDataType;
@end
@implementation H3Tensor
@end

@interface H3SDPA : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphTensor *query;
@property(nonatomic, strong) MPSGraphTensor *key;
@property(nonatomic, strong) MPSGraphTensor *value;
@property(nonatomic, strong) MPSGraphTensor *output;
@property(nonatomic, strong) NSArray<NSNumber *> *inputShape;
@property(nonatomic, strong) NSArray<NSNumber *> *outputShape;
@end
@implementation H3SDPA
@end

@interface H3GQA : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphTensor *query;
@property(nonatomic, strong) MPSGraphTensor *key;
@property(nonatomic, strong) MPSGraphTensor *value;
@property(nonatomic, strong) MPSGraphTensor *output;
@property(nonatomic, strong) NSArray<NSNumber *> *queryShape;
@property(nonatomic, strong) NSArray<NSNumber *> *kvShape;
@end
@implementation H3GQA
@end

@interface H3Linear : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphTensor *input;
@property(nonatomic, strong) MPSGraphTensor *weight;
@property(nonatomic, strong) MPSGraphTensor *bias;
@property(nonatomic, strong) MPSGraphTensor *output;
@property(nonatomic, strong) NSArray<NSNumber *> *inputShape;
@property(nonatomic, strong) NSArray<NSNumber *> *weightShape;
@property(nonatomic, strong) NSArray<NSNumber *> *biasShape;
@property(nonatomic, strong) NSArray<NSNumber *> *outputShape;
@end
@implementation H3Linear
@end

@interface H3MLP : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphTensor *input;
@property(nonatomic, strong) MPSGraphTensor *fc1;
@property(nonatomic, strong) MPSGraphTensor *fc2;
@property(nonatomic, strong) MPSGraphTensor *output;
@property(nonatomic, strong) NSArray<NSNumber *> *inputShape;
@property(nonatomic, strong) NSArray<NSNumber *> *fc1Shape;
@property(nonatomic, strong) NSArray<NSNumber *> *fc2Shape;
@property(nonatomic, strong) NSArray<NSNumber *> *outputShape;
@end
@implementation H3MLP
@end

@interface H3Conv : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphTensor *input;
@property(nonatomic, strong) MPSGraphTensor *weight;
@property(nonatomic, strong) MPSGraphTensor *bias;
@property(nonatomic, strong) MPSGraphTensor *output;
@property(nonatomic, strong) NSArray<NSNumber *> *inputShape;
@property(nonatomic, strong) NSArray<NSNumber *> *weightShape;
@property(nonatomic, strong) NSArray<NSNumber *> *biasShape;
@property(nonatomic, strong) NSArray<NSNumber *> *outputShape;
@end
@implementation H3Conv
@end

@interface H3Norm : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphTensor *input;
@property(nonatomic, strong) MPSGraphTensor *weight;
@property(nonatomic, strong) MPSGraphTensor *bias;
@property(nonatomic, strong) MPSGraphTensor *output;
@property(nonatomic, strong) NSArray<NSNumber *> *inoutShape;
@property(nonatomic, strong) NSArray<NSNumber *> *weightShape;
@property(nonatomic, strong) NSArray<NSNumber *> *biasShape;
@end
@implementation H3Norm
@end

@interface H3Embed : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphTensor *input;
@property(nonatomic, strong) MPSGraphTensor *embed;
@property(nonatomic, strong) MPSGraphTensor *output;
@property(nonatomic, strong) NSArray<NSNumber *> *inoutShape;
@property(nonatomic, strong) NSArray<NSNumber *> *embedShape;
@end
@implementation H3Embed
@end

@interface H3Pad : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphTensor *input;
@property(nonatomic, strong) MPSGraphTensor *output;
@property(nonatomic, strong) NSArray<NSNumber *> *inputShape;
@property(nonatomic, strong) NSArray<NSNumber *> *outputShape;
@end
@implementation H3Pad
@end

@interface H3Slice : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphTensor *input;
@property(nonatomic, strong) MPSGraphTensor *output;
@property(nonatomic, strong) NSArray<NSNumber *> *inputShape;
@property(nonatomic, strong) NSArray<NSNumber *> *outputShape;
@end
@implementation H3Slice
@end

@interface H3Blend : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphTensor *input;
@property(nonatomic, strong) MPSGraphTensor *chunk;
@property(nonatomic, strong) MPSGraphTensor *output;
@property(nonatomic, strong) NSArray<NSNumber *> *inoutShape;
@property(nonatomic, strong) NSArray<NSNumber *> *chunkShape;
@end
@implementation H3Blend
@end

@interface H3Interpolate : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphTensor *input;
@property(nonatomic, strong) MPSGraphTensor *output;
@property(nonatomic, strong) NSArray<NSNumber *> *inputShape;
@property(nonatomic, strong) NSArray<NSNumber *> *outputShape;
@end
@implementation H3Interpolate
@end

@interface H3GPU : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLLibrary> library;
@property(nonatomic, strong) id<MTLCommandBuffer> command;
@property(nonatomic, strong) NSMutableArray<id<MTLCommandBuffer>> *inflightCommands;
@property(nonatomic, strong) NSDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
@property(nonatomic, strong) NSMutableDictionary<NSString *, H3SDPA *> *sdpaCache;
@property(nonatomic, strong) NSMutableDictionary<NSString *, H3GQA *> *gqaCache;
@property(nonatomic, strong) NSMutableDictionary<NSString *, H3Linear *> *linearCache;
@property(nonatomic, strong) NSMutableDictionary<NSString *, H3MLP *> *mlpCache;
@property(nonatomic, strong) NSMutableDictionary<NSString *, H3Conv *> *convCache;
@property(nonatomic, strong) NSMutableDictionary<NSString *, H3Norm *> *normCache;
@property(nonatomic, strong) NSMutableDictionary<NSString *, H3Embed *> *embedCache;
@property(nonatomic, strong) NSMutableDictionary<NSString *, H3Pad *> *padCache;
@property(nonatomic, strong) NSMutableDictionary<NSString *, H3Slice *> *sliceCache;
@property(nonatomic, strong) NSMutableDictionary<NSString *, H3Blend *> *blendCache;
@property(nonatomic, strong) NSMutableDictionary<NSString *, H3Interpolate *> *interpCache;
@property(nonatomic, strong) MPSCommandBuffer *mpsCommand;
@property(nonatomic) BOOL reuseMPSCommandDefault;
@property(nonatomic, copy) NSString *lastError;
@property(nonatomic) h3_gpu_stats stats;
@property(nonatomic, copy) NSString *profileLabel;
@property(nonatomic) BOOL tensorOpsEnabled;
@property(nonatomic) NSUInteger tensorOpsMode;
@property(nonatomic) BOOL headMajorSDPAInputs;
@property(nonatomic) h3_gpu_stats profileStartStats;
@property(nonatomic) h3_gpu_stats profileMarkStats;
@property(nonatomic) double profileStartWall;
@property(nonatomic) double profileMarkWall;
@property(nonatomic) double commandStartWall;
@end
@implementation H3GPU
@end

static H3GPU *GPU(h3_gpu *gpu) {
    return (__bridge H3GPU *)gpu;
}

static H3Tensor *TENSOR(const h3_gpu_tensor *tensor) {
    return (__bridge H3Tensor *)(void *)tensor;
}

static MPSGraphTensorData *h3_gpu_graph_data(const h3_gpu_tensor *tensor,
                                             NSArray<NSNumber *> *shape,
                                             MPSDataType data_type,
                                             int stable) {
    H3Tensor *object = TENSOR(tensor);
    if (!stable || getenv("H3_DISABLE_GRAPH_DATA_CACHE"))
        return [[MPSGraphTensorData alloc] initWithMTLBuffer:object.buffer
            shape:shape dataType:data_type];
    if (object.graphData && object.graphDataShape == shape &&
        object.graphDataType == data_type) return object.graphData;
    MPSGraphTensorData *data = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:object.buffer shape:shape dataType:data_type];
    if (!object.graphData) {
        object.graphData = data;
        object.graphDataShape = shape;
        object.graphDataType = data_type;
    }
    return data;
}

static MPSCommandBuffer *h3_gpu_mps_command(H3GPU *gpu) {
    const char *override = getenv("H3_REUSE_MPS_COMMAND");
    BOOL reuse = override ? (*override && strcmp(override, "0")) :
                            gpu.reuseMPSCommandDefault;
    if (!reuse)
        return [MPSCommandBuffer commandBufferWithCommandBuffer:gpu.command];
    if (!gpu.mpsCommand || gpu.mpsCommand.rootCommandBuffer != gpu.command)
        gpu.mpsCommand =
            [MPSCommandBuffer commandBufferWithCommandBuffer:gpu.command];
    return gpu.mpsCommand;
}

static double h3_gpu_now(void) {
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time) != 0) return 0.0;
    return (double)time.tv_sec + (double)time.tv_nsec * 1e-9;
}

static int h3_gpu_profile_enabled(void) {
    const char *value = getenv("H3_PROFILE");
    return value && *value && strcmp(value, "0");
}

static uint64_t h3_gpu_counter_delta(uint64_t value, uint64_t start) {
    return value >= start ? value - start : 0;
}

static void h3_gpu_profile_emit(H3GPU *gpu, NSString *phase,
                                h3_gpu_stats start, double wall_start) {
    if (!h3_gpu_profile_enabled()) return;
    h3_gpu_stats value = gpu.stats;
    double wall = h3_gpu_now() - wall_start;
    NSString *label = gpu.profileLabel ? gpu.profileLabel : @"Metal context";
    fprintf(stderr,
        "h3 profile: %-24s %-14s wall=%8.3fs encode=%7.3fs "
        "wait=%8.3fs root-gpu=%7.3fs "
        "peak=%7.3fGiB alloc=%7.3fGiB submissions=%llu "
        "direct=%llu linear=%llu conv=%llu attention=%llu\n",
        label.UTF8String, phase.UTF8String, wall,
        value.command_encode_seconds - start.command_encode_seconds,
        value.command_wait_seconds - start.command_wait_seconds,
        value.gpu_seconds - start.gpu_seconds,
        (double)value.peak_live_bytes / (1024.0 * 1024.0 * 1024.0),
        (double)h3_gpu_counter_delta(value.allocated_bytes,
                                     start.allocated_bytes) /
            (1024.0 * 1024.0 * 1024.0),
        (unsigned long long)h3_gpu_counter_delta(value.submissions,
                                                 start.submissions),
        (unsigned long long)h3_gpu_counter_delta(value.direct_dispatches,
                                                 start.direct_dispatches),
        (unsigned long long)h3_gpu_counter_delta(value.mps_linear_dispatches,
                                                 start.mps_linear_dispatches),
        (unsigned long long)h3_gpu_counter_delta(value.mps_conv_dispatches,
                                                 start.mps_conv_dispatches),
        (unsigned long long)h3_gpu_counter_delta(value.mps_sdpa_dispatches,
                                                 start.mps_sdpa_dispatches));
}

static void h3_gpu_set_error(H3GPU *gpu, NSString *format, ...) {
    va_list arguments;
    va_start(arguments, format);
    gpu.lastError = [[NSString alloc] initWithFormat:format arguments:arguments];
    va_end(arguments);
}

static int h3_gpu_require_command(H3GPU *gpu) {
    if (!gpu || !gpu.command) {
        if (gpu) h3_gpu_set_error(gpu, @"h3_gpu_begin() was not called");
        return 0;
    }
    return 1;
}

static int h3_gpu_require_elements(H3GPU *gpu, const h3_gpu_tensor *tensor,
                                   size_t elements, NSString *label) {
    if (!tensor) {
        h3_gpu_set_error(gpu, @"%@ tensor is null", label);
        return 0;
    }
    if (TENSOR(tensor).elements < elements) {
        h3_gpu_set_error(gpu, @"%@ tensor too small (%@ < %@)", label, TENSOR(tensor).elements, elements);
        return 0;
    }
    return 1;
}

static int h3_gpu_require_dtype(H3GPU *gpu, const h3_gpu_tensor *tensor,
                              size_t elements, h3_gpu_dtype dtype, NSString *label) {
    if (!h3_gpu_require_elements(gpu, tensor, elements, label)) return 0;
    if (TENSOR(tensor).dtype != dtype) {
        h3_gpu_set_error(gpu, @"%@ tensor is not %@", label, gpu_dtypes[dtype].str);
        return 0;
    }
    return 1;
}

static id<MTLComputePipelineState> h3_gpu_pipeline(H3GPU *gpu, NSString *name) {
    id<MTLComputePipelineState> pipeline = gpu.pipelines[name];
    if (!pipeline) h3_gpu_set_error(gpu, @"missing Metal pipeline %@", name);
    return pipeline;
}

static int h3_gpu_dispatch_1d(H3GPU *gpu, NSString *name, uint32_t count,
                              void (^bindings)(id<MTLComputeCommandEncoder>)) {
    if (!h3_gpu_require_command(gpu)) return 0;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, name);
    if (!pipeline) return 0;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        bindings(encoder);
        NSUInteger width = MIN((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

static int h3_gpu_dispatch_2d(H3GPU *gpu, NSString *name, uint32_t width,
                              uint32_t height,
                              void (^bindings)(id<MTLComputeCommandEncoder>)) {
    if (!h3_gpu_require_command(gpu)) return 0;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, name);
    if (!pipeline) return 0;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        bindings(encoder);
        NSUInteger x = 16;
        NSUInteger y = MIN((NSUInteger)16, pipeline.maxTotalThreadsPerThreadgroup / x);
        [encoder dispatchThreads:MTLSizeMake(width, height, 1)
           threadsPerThreadgroup:MTLSizeMake(x, y, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

static int h3_gpu_dispatch_3d(H3GPU *gpu, NSString *name, MTLSize grid,
                              void (^bindings)(id<MTLComputeCommandEncoder>)) {
    if (!h3_gpu_require_command(gpu)) return 0;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, name);
    if (!pipeline) return 0;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        bindings(encoder);
        [encoder dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(8, 4, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

static int h3_gpu_dispatch_rows(H3GPU *gpu, NSString *name, uint32_t rows,
                                void (^bindings)(id<MTLComputeCommandEncoder>)) {
    if (!h3_gpu_require_command(gpu)) return 0;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, name);
    if (!pipeline) return 0;
    NSUInteger maximum = MIN((NSUInteger)256,
                             pipeline.maxTotalThreadsPerThreadgroup);
    NSUInteger threads = 1;
    while (threads * 2 <= maximum) threads *= 2;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        bindings(encoder);
        [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

static inline int h3_gpu_dispatch_custom(H3GPU *gpu, NSString *name, MTLSize grid, MTLSize threads,
                              void (^bindings)(id<MTLComputeCommandEncoder>)) {
    if (!h3_gpu_require_command(gpu)) return 0;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, name);
    if (!pipeline) return 0;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        bindings(encoder);
        [encoder dispatchThreads:grid threadsPerThreadgroup:threads];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

h3_gpu *h3_gpu_create(const char *shader_source_path,
                      char *error, size_t error_size) {
    @autoreleasepool {
        H3GPU *gpu = [[H3GPU alloc] init];
        gpu.profileLabel = @"Metal context";
        gpu.profileStartWall = h3_gpu_now();
        gpu.profileMarkWall = gpu.profileStartWall;
        gpu.device = MTLCreateSystemDefaultDevice();
        gpu.queue = [gpu.device newCommandQueue];
        gpu.reuseMPSCommandDefault = YES;
        gpu.inflightCommands = [NSMutableArray array];
        gpu.sdpaCache = [NSMutableDictionary dictionary];
        gpu.gqaCache = [NSMutableDictionary dictionary];
        gpu.linearCache = [NSMutableDictionary dictionary];
        gpu.mlpCache = [NSMutableDictionary dictionary];
        gpu.convCache = [NSMutableDictionary dictionary];
        if (!gpu.device || !gpu.queue) {
            if (error && error_size) snprintf(error, error_size, "cannot initialize Metal");
            return NULL;
        }
        if (getenv("H3_DEBUG_GPU_MEMORY")) {
            fprintf(stderr, "h3: Metal live allocation at GPU startup: "
                    "%.3f GiB\n", (double)gpu.device.currentAllocatedSize /
                    (1024.0 * 1024.0 * 1024.0));
        }
        const char *source_path = shader_source_path ? shader_source_path :
                                                       "h3_shaders.metal";
        NSString *path = [NSString stringWithUTF8String:source_path];
        NSError *libraryError = nil;
        NSString *source = [NSString stringWithContentsOfFile:path
                                                     encoding:NSUTF8StringEncoding
                                                        error:&libraryError];
        if (source) {
            MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
            options.mathMode = MTLMathModeSafe;
            const char *nax = getenv("H3_NAX");
            BOOL m5 = [gpu.device.name rangeOfString:@"M5"].location !=
                      NSNotFound;
            BOOL wantsTensorOps =
                m5 && (!nax || !*nax || strcmp(nax, "0") != 0);
            if (wantsTensorOps)
                options.preprocessorMacros = @{ @"H3_METAL_HAS_TENSOR": @"1" };
            gpu.library = [gpu.device newLibraryWithSource:source
                                                   options:options
                                                     error:&libraryError];
            gpu.tensorOpsEnabled = gpu.library && wantsTensorOps;
            if (gpu.tensorOpsEnabled) {
                const char *mode = nax && *nax ? nax : "qkv-attn";
                gpu.tensorOpsMode = !strcmp(mode, "attn") ? 2u :
                                    !strcmp(mode, "qkv-attn") ? 3u :
                                    !strcmp(mode, "qkv") ? 4u :
                                    !strcmp(mode, "mlp") ? 5u : 1u;
            }
            if (!gpu.library && wantsTensorOps) {
                /* TensorOps is optional: an older runtime must retain the
                 * ordinary MPSGraph/direct Metal implementation. */
                if (getenv("H3_NAX_DIAGNOSTIC"))
                    fprintf(stderr, "h3: TensorOps compile failed: %s\n",
                            libraryError.localizedDescription.UTF8String);
                options.preprocessorMacros = @{};
                libraryError = nil;
                gpu.library = [gpu.device newLibraryWithSource:source
                                                       options:options
                                                         error:&libraryError];
                gpu.tensorOpsEnabled = NO;
                gpu.tensorOpsMode = 0;
            }
        }
        if (!gpu.library) {
            if (error && error_size) {
                const char *description = libraryError.localizedDescription.UTF8String;
                snprintf(error, error_size, "cannot compile %s: %s",
                         source_path, description ? description : "unknown error");
            }
            return NULL;
        }
        NSMutableArray<NSString *> *names = [@[
            @"h3_linear_f32_tiled",
            @"h3_linear_f32_tiled_bf16",
            @"h3_linear_f32_tiled_bf16_map",
            @"h3_cast_f32_to_bf16", @"h3_cast_bf16_to_f32",
            @"h3_cast_f32_to_f16",  @"h3_cast_f16_to_f32",
            @"h3_cast_bf16_to_f16", @"h3_cast_f16_to_bf16",
            @"h3_randn_f32",
            @"h3_patchify_f32", @"h3_unpatchify_f32",
            @"h3_pack_audio_f32", @"h3_unpack_audio_f32",
            @"h3_transpose_f32",
            @"h3_add_f32", @"h3_add_bf16", @"h3_add_f16",
            @"h3_silu_f32", @"h3_silu_bf16", @"h3_silu_f16",
            @"h3_rms_norm_f32", @"h3_rms_norm_bf16",
            @"h3_linear_f32", @"h3_linear_bf16", @"h3_linear_f16",
            @"h3_qkv_rope_bf16", @"h3_qkv_rope_coop_bf16", @"h3_qkv_rope_coop_uncached_bf16",
            @"h3_qkv_rope_f16",  @"h3_qkv_rope_coop_f16",  @"h3_qkv_rope_coop_uncached_f16",
            @"h3_scale_add_f32", @"h3_layer_norm_f32",
            @"h3_video_qkv_rope_f32",
            @"h3_adaln_f32", @"h3_gate_f32", @"h3_qkv_rope_f32",
            @"h3_swiglu_f32",
            @"h3_adaln_bf16", @"h3_gate_bf16",
            @"h3_rms_inverse_bf16", @"h3_adaln_linear_bf16",
            @"h3_gate_adaln_bf16", @"h3_gate_adaln_bf16_exact_simd",
            @"h3_swiglu_bf16",
            @"h3_layer_norm_bf16", @"h3_gelu_bf16",
            @"h3_vision_qkv_rope_bf16",
            @"h3_embedding_bf16",
            @"h3_head_rms_norm_bf16", @"h3_rope_text_bf16",
            @"h3_gqa_causal_bf16", @"h3_sub_bf16",
            @"h3_token_pool_bf16", @"h3_token_pool_adaln_bf16",
            @"h3_token_expand_delta_bf16",
            @"h3_token_expand_adaln_bf16",
            @"h3_euler_bf16", @"h3_silu_mul_bf16",
            @"h3_weight_norm_f32", @"h3_add_scaled_f32",
            @"h3_alias_free_snake_f32", @"h3_snake1d_f32",
            @"h3_audio_qkv_split_f32", @"h3_audio_attention_pool_f32",
            @"h3_geglu_f32", @"h3_clip_f32",
            @"h3_vae_encoder_pad_f32",
            @"h3_vae_encoder_group_norm_silu_f32",
            @"h3_standardize_f32", @"h3_unstandardize_f32",
            @"h3_linear_f16_scale_64",
        ] mutableCopy];
        if (gpu.tensorOpsEnabled) {
            [names addObject:@"h3_linear_bf16_nax_r128"];
            [names addObject:@"h3_linear_bf16_nax_r128_morton"];
            [names addObject:@"h3_linear_bf16_nax_r128_morton4"];
            [names addObject:
                @"h3_qkv_project_split_bf16_nax_r128_morton4"];
            [names addObject:@"h3_qk_rope_bf16_nax_inplace"];
            [names addObject:@"h3_fc1_swiglu_bf16_nax_r128"];
            [names addObject:@"h3_fc1_swiglu_bf16_nax_r128_morton"];
            [names addObject:@"h3_fc1_swiglu_bf16_nax_r128_morton4"];
            [names addObject:@"h3_quantize_bf16_int8_rows"];
            [names addObject:@"h3_quantize_bf16_int8_rows_scalar"];
            [names addObject:
                @"h3_quantize_bf16_int8_head_major_to_rows_cached"];
            [names addObject:@"h3_quantize_bf16_int8_groups"];
            [names addObject:@"h3_quantize_bf16_int8_groups_scalar"];
            [names addObject:@"h3_quantize_bf16_int8_groups_scalar128"];
            [names addObject:
                @"h3_quantize_bf16_int8_groups_scalar128_cached"];
            [names addObject:
                @"h3_qkv_project_split_int8_nax_r128_morton4"];
            [names addObject:
                @"h3_qkv_project_split_int8_rope_nax_r128_morton4"];
            [names addObject:
                @"h3_qkv_project_split_int8_rope_nax_r128_k5376_morton4"];
            [names addObject:
                @"h3_qkv_project_split_int8_rope_local_scales_nax_r128_morton4"];
            [names addObject:
                @"h3_qkv_project_split_int8_rope_local_scales_nax_r128_k5376_morton4"];
            [names addObject:@"h3_fc1_swiglu_int8_nax_r128"];
            [names addObject:@"h3_fc1_swiglu_int8_nax_r128_k5376"];
            [names addObject:@"h3_fc1_swiglu_int8_nax_r128_full_k5376"];
            [names addObject:@"h3_fc1_swiglu_int8_local_nax_r128"];
            [names addObject:@"h3_linear_int8_nax_r128"];
            [names addObject:
                @"h3_linear_int8_nax_r128_full_k14336"];
            [names addObject:
                @"h3_linear_int8_nax_r128x256_full_k14336"];
            [names addObject:@"h3_linear_int8_local_scales_nax_r128"];
            [names addObject:@"h3_linear_int8_local_scales_nax_r128_k7168"];
            [names addObject:@"h3_gate_adaln_quantize_int8"];
            [names addObject:@"h3_gate_adaln_quantize_int8_scalar"];
            [names addObject:@"h3_linear_int8_grouped_nax_r128x64"];
            [names addObject:
                @"h3_linear_int8_grouped_local_nax_r128x64"];
            [names addObject:
                @"h3_linear_int8_grouped_local_nax_r128x128"];
        }
        NSMutableDictionary *pipelines = [NSMutableDictionary dictionary];
        for (NSString *name in names) {
            id<MTLFunction> function = [gpu.library newFunctionWithName:name];
            NSError *pipelineError = nil;
            id<MTLComputePipelineState> pipeline =
                function ? [gpu.device newComputePipelineStateWithFunction:function
                                                                       error:&pipelineError] : nil;
            if (!pipeline) {
                if (error && error_size) {
                    const char *description = pipelineError.localizedDescription.UTF8String;
                    snprintf(error, error_size, "cannot build %s: %s", name.UTF8String,
                             description ? description : "function missing");
                }
                return NULL;
            }
            pipelines[name] = pipeline;
        }
        gpu.pipelines = pipelines;
        return (__bridge_retained h3_gpu *)gpu;
    }
}

void h3_gpu_free(h3_gpu *gpu) {
    if (!gpu) return;
    @autoreleasepool {
        H3GPU *object = CFBridgingRelease(gpu);
        h3_gpu_profile_emit(object, @"total", object.profileStartStats,
                            object.profileStartWall);
        id<MTLDevice> device = object.device;
        NSUInteger before = device.currentAllocatedSize;
        object.command = nil;
        object.inflightCommands = nil;
        object.sdpaCache = nil;
        object.linearCache = nil;
        object.pipelines = nil;
        object.library = nil;
        object.queue = nil;
        object.device = nil;
        if (getenv("H3_DEBUG_GPU_MEMORY")) {
            fprintf(stderr, "h3: Metal live allocation at GPU teardown: "
                    "%.3f GiB\n", (double)before /
                    (1024.0 * 1024.0 * 1024.0));
        }
    }
}

int h3_gpu_is_m5(const h3_gpu *opaque) {
    if (!opaque) return 0;
    H3GPU *gpu = GPU((h3_gpu *)(void *)opaque);
    return [gpu.device.name rangeOfString:@"M5"].location != NSNotFound;
}

int h3_gpu_has_nax_mlp(const h3_gpu *opaque) {
    if (!opaque) return 0;
    H3GPU *gpu = GPU((h3_gpu *)(void *)opaque);
    return gpu.tensorOpsEnabled && gpu.tensorOpsMode == 5;
}

int h3_gpu_has_int8_mlp(const h3_gpu *opaque) {
    if (!opaque) return 0;
    H3GPU *gpu = GPU((h3_gpu *)(void *)opaque);
    return gpu.tensorOpsEnabled;
}

h3_gpu_tensor *h3_gpu_tensor_load(h3_gpu *opaque, const void *values,
                                        size_t elements, h3_gpu_dtype dtype) {
    H3GPU *gpu = GPU(opaque);
    const size_t item_size = gpu_dtypes[dtype].size;
    if (!gpu || elements > SIZE_MAX / item_size) return NULL;
    size_t bytes = elements * item_size;
    H3Tensor *tensor = [[H3Tensor alloc] init];
    tensor.elements = elements;
    tensor.bytes = bytes;
    tensor.dtype = dtype;
    tensor.buffer = [gpu.device newBufferWithLength:MAX(bytes, (size_t)1)
                                            options:MTLResourceStorageModeShared];
    if (!tensor.buffer) {
        h3_gpu_set_error(gpu, @"cannot allocate %zu-byte Metal buffer", bytes);
        return NULL;
    }
    tensor.owner = gpu;
    if (values && bytes) memcpy(tensor.buffer.contents, values, bytes);
    h3_gpu_stats stats = gpu.stats;
    stats.allocated_bytes += bytes;
    stats.live_bytes += bytes;
    if (stats.live_bytes > stats.peak_live_bytes)
        stats.peak_live_bytes = stats.live_bytes;
    stats.tensor_allocations++;
    gpu.stats = stats;
    return (__bridge_retained h3_gpu_tensor *)tensor;
}

h3_gpu_tensor *h3_gpu_tensor_new(h3_gpu *opaque, size_t elements, h3_gpu_dtype dtype) {
    return h3_gpu_tensor_load(opaque, NULL, elements, dtype);
}

h3_gpu_tensor *h3_gpu_tensor_from_f32_nocopy(h3_gpu *opaque, const void *values, size_t elements) {
    H3GPU *gpu = GPU(opaque);
    size_t item_size = sizeof(float);
    if (!gpu || !values || elements > SIZE_MAX / item_size) return NULL;
    size_t bytes = elements * item_size;
    H3Tensor *tensor = [[H3Tensor alloc] init];
    tensor.elements = elements;
    tensor.bytes = bytes;
    tensor.dtype = H3_GPU_F32;
    tensor.buffer = [gpu.device newBufferWithBytesNoCopy:(void *)values
                                                  length:MAX(bytes, (size_t)1)
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
    if (!tensor.buffer) {
        h3_gpu_set_error(gpu, @"cannot wrap %zu-byte pointer in no-copy Metal buffer", bytes);
        return NULL;
    }
    tensor.owner = gpu;
    h3_gpu_stats stats = gpu.stats;
    stats.allocated_bytes += bytes;
    stats.live_bytes += bytes;
    if (stats.live_bytes > stats.peak_live_bytes)
        stats.peak_live_bytes = stats.live_bytes;
    stats.tensor_allocations++;
    gpu.stats = stats;
    return (__bridge_retained h3_gpu_tensor *)tensor;
}

void h3_gpu_tensor_transfer(h3_gpu *gpu_opaque, h3_gpu_tensor *tensor_opaque) {
    H3Tensor *tensor = TENSOR(tensor_opaque);
    H3GPU *gpu = GPU(gpu_opaque);
    if (tensor.owner == gpu) return;
    size_t bytes = tensor.bytes;
    // Remove from old gpu
    if (tensor.owner) {
        h3_gpu_stats stats = tensor.owner.stats;
        stats.allocated_bytes -= bytes;
        stats.live_bytes -= bytes;
        if (stats.live_bytes > stats.peak_live_bytes)
            stats.peak_live_bytes = stats.live_bytes;
        stats.tensor_allocations--;
        tensor.owner.stats = stats;
    }
    // Add to new gpu
    tensor.owner = gpu;
    if (tensor.owner) {
        h3_gpu_stats stats = tensor.owner.stats;
        stats.allocated_bytes += bytes;
        stats.live_bytes += bytes;
        if (stats.live_bytes > stats.peak_live_bytes)
            stats.peak_live_bytes = stats.live_bytes;
        stats.tensor_allocations++;
        tensor.owner.stats = stats;
    }
}

int h3_gpu_tensor_set_dtype(h3_gpu_tensor *tensor, h3_gpu_dtype dtype) {
    TENSOR(tensor).dtype = dtype;
    return 1;
}

h3_gpu_tensor *h3_gpu_tensor_load_file(h3_gpu *opaque, const char *path, uint64_t file_offset,
                                  h3_gpu_dtype dtype, size_t elements) {
    H3GPU *gpu = GPU(opaque);
    size_t item_size = gpu_dtypes[dtype].size;
    NSString *label = gpu_dtypes[dtype].str;
    if (!gpu || !path || !*path || file_offset > INT64_MAX ||
        elements > SIZE_MAX / item_size) return NULL;
    size_t bytes = elements * item_size;
    if ((uint64_t)bytes > (uint64_t)INT64_MAX - file_offset) return NULL;
    const char *zero_copy = getenv("H3_ZERO_COPY_WEIGHTS");
    int transformer_weight = strstr(path, "/transformer/") != NULL;
    int m5 = [gpu.device.name rangeOfString:@"M5"].location != NSNotFound;
    int map_weight = bytes &&
        ((zero_copy && !strcmp(zero_copy, "1")) ||
         (transformer_weight &&
          ((zero_copy && !strcmp(zero_copy, "transformer")) ||
           (!zero_copy && m5))));
    if (map_weight) {
        int descriptor = open(path, O_RDONLY | O_CLOEXEC);
        if (descriptor < 0) {
            h3_gpu_set_error(gpu, @"cannot open %s: %s", path,
                             strerror(errno));
            return NULL;
        }
        size_t page = (size_t)getpagesize();
        uint64_t aligned_offset = file_offset - file_offset % page;
        size_t delta = (size_t)(file_offset - aligned_offset);
        if (bytes > SIZE_MAX - delta) {
            close(descriptor);
            return NULL;
        }
        size_t map_bytes = bytes + delta;
        void *mapping = mmap(NULL, map_bytes, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE, descriptor, (off_t)aligned_offset);
        int map_error = errno;
        close(descriptor);
        if (mapping == MAP_FAILED) {
            h3_gpu_set_error(gpu, @"cannot map %s payload from %s: %s", label,
                             path, strerror(map_error));
            return NULL;
        }
        void *values = (unsigned char *)mapping + delta;
        id<MTLBuffer> buffer = [gpu.device
            newBufferWithBytesNoCopy:values length:MAX(bytes, (size_t)1)
            options:MTLResourceStorageModeShared
            deallocator:^(void *pointer, NSUInteger length) {
                (void)pointer;
                (void)length;
                munmap(mapping, map_bytes);
            }];
        if (!buffer) {
            munmap(mapping, map_bytes);
            h3_gpu_set_error(gpu, @"cannot map %zu-byte Metal buffer", bytes);
            return NULL;
        }
        H3Tensor *tensor = [[H3Tensor alloc] init];
        tensor.elements = elements;
        tensor.bytes = bytes;
        tensor.dtype = dtype;
        tensor.buffer = buffer;
        tensor.owner = gpu;
        h3_gpu_stats stats = gpu.stats;
        stats.allocated_bytes += bytes;
        stats.live_bytes += bytes;
        if (stats.live_bytes > stats.peak_live_bytes)
            stats.peak_live_bytes = stats.live_bytes;
        stats.tensor_allocations++;
        gpu.stats = stats;
        return (__bridge_retained h3_gpu_tensor *)tensor;
    }
    h3_gpu_tensor *opaque_tensor = h3_gpu_tensor_new(
        opaque, elements, dtype);
    if (!opaque_tensor) return NULL;
    H3Tensor *tensor = TENSOR(opaque_tensor);
    int descriptor = open(path, O_RDONLY | O_CLOEXEC);
    if (descriptor < 0) {
        h3_gpu_set_error(gpu, @"cannot open %s: %s", path, strerror(errno));
        h3_gpu_tensor_free(opaque_tensor);
        return NULL;
    }
    size_t remaining = bytes;
    size_t completed = 0;
    while (remaining) {
        size_t request = MIN(remaining, (size_t)SSIZE_MAX);
        ssize_t count = pread(descriptor,
                              (unsigned char *)tensor.buffer.contents + completed,
                              request, (off_t)(file_offset + completed));
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) {
            int detail = count < 0 ? errno : 0;
            h3_gpu_set_error(gpu, @"cannot read %s payload from %s: %s", label,
                             path, detail ? strerror(detail) :
                                            "unexpected end of file");
            close(descriptor);
            h3_gpu_tensor_free(opaque_tensor);
            return NULL;
        }
        completed += (size_t)count;
        remaining -= (size_t)count;
    }
    close(descriptor);
    return opaque_tensor;
}

static int h3_gpu_tensor_read_file_impl(
                                 h3_gpu_tensor *opaque, const char *path,
                                 uint64_t file_offset, size_t elements,
                                 int uncached,
                                 char *error, size_t error_size) {
    size_t item_size = gpu_dtypes[TENSOR(opaque).dtype].size;
    if (error && error_size) error[0] = '\0';
    if (!opaque || !path || !*path ||
        elements != TENSOR(opaque).elements ||
        elements > SIZE_MAX / item_size || file_offset > INT64_MAX) {
        if (error && error_size)
            snprintf(error, error_size, "invalid file read request");
        return 0;
    }
    size_t bytes = elements * item_size;
    if ((uint64_t)bytes > (uint64_t)INT64_MAX - file_offset) {
        if (error && error_size)
            snprintf(error, error_size, "file read range overflows");
        return 0;
    }
    int descriptor = open(path, O_RDONLY | O_CLOEXEC);
    if (descriptor < 0) {
        if (error && error_size)
            snprintf(error, error_size, "cannot open %s: %s", path,
                     strerror(errno));
        return 0;
    }
#ifdef F_NOCACHE
    if (uncached) (void)fcntl(descriptor, F_NOCACHE, 1);
#else
    (void)uncached;
#endif
    unsigned char *destination = TENSOR(opaque).buffer.contents;
    size_t completed = 0;
    while (completed < bytes) {
        size_t request = MIN(bytes - completed, (size_t)SSIZE_MAX);
        ssize_t count = pread(descriptor, destination + completed, request,
                              (off_t)(file_offset + completed));
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) {
            int detail = count < 0 ? errno : 0;
            if (error && error_size) {
                snprintf(error, error_size, "cannot read payload from %s: %s",
                         path, detail ? strerror(detail) :
                                        "unexpected end of file");
            }
            close(descriptor);
            return 0;
        }
        completed += (size_t)count;
    }
    close(descriptor);
    return 1;
}

int h3_gpu_tensor_read_file(h3_gpu_tensor *opaque, const char *path,
                            uint64_t file_offset, size_t elements,
                            char *error, size_t error_size) {
    return h3_gpu_tensor_read_file_impl(
        opaque, path, file_offset, elements, 0, error, error_size);
}

int h3_gpu_tensor_stream_file(h3_gpu_tensor *opaque, const char *path,
                              uint64_t file_offset, size_t elements,
                              char *error, size_t error_size) {
    return h3_gpu_tensor_read_file_impl(
        opaque, path, file_offset, elements, 1, error, error_size);
}

void h3_gpu_tensor_free(h3_gpu_tensor *tensor) {
    if (!tensor) return;
    @autoreleasepool {
        H3Tensor *object = CFBridgingRelease(tensor);
        H3GPU *owner = object.owner;
        if (owner) {
            h3_gpu_stats stats = owner.stats;
            stats.live_bytes = stats.live_bytes >= object.bytes ?
                stats.live_bytes - object.bytes : 0;
            owner.stats = stats;
        }
        [object.buffer setPurgeableState:MTLPurgeableStateEmpty];
        object.buffer = nil;
    }
}

size_t h3_gpu_tensor_elements(const h3_gpu_tensor *tensor) {
    return tensor ? TENSOR(tensor).elements : -1;
}

h3_gpu_dtype h3_gpu_tensor_dtype(const h3_gpu_tensor *tensor) {
    return tensor ? TENSOR(tensor).dtype : -1;
}

void *h3_gpu_tensor_buffer(const h3_gpu_tensor *tensor) {
    return TENSOR(tensor).buffer.contents;
}

static int h3_gpu_tensor_read_impl(const h3_gpu_tensor *tensor,
                                   size_t source_offset, void *values,
                                   size_t elements) {
    if (!tensor || !values || source_offset > TENSOR(tensor).elements ||
        elements > TENSOR(tensor).elements - source_offset) return 0;
    const size_t item_size = gpu_dtypes[TENSOR(tensor).dtype].size;
    const unsigned char *source = TENSOR(tensor).buffer.contents;
    memcpy(values, source + source_offset * item_size, elements * item_size);
    return 1;
}

int h3_gpu_tensor_read(const h3_gpu_tensor *tensor, void *values,
                       size_t elements) {
    return h3_gpu_tensor_read_impl(tensor, 0, values, elements);
}

int h3_gpu_tensor_read_range(const h3_gpu_tensor *tensor,
                             size_t source_offset, void *values,
                             size_t elements) {
    return h3_gpu_tensor_read_impl(tensor, source_offset, values, elements);
}

static int h3_gpu_tensor_write_impl(h3_gpu_tensor *tensor,
                                    size_t destination_offset,
                                    const void *values, size_t elements) {
    if (!tensor || !values || destination_offset > TENSOR(tensor).elements ||
        elements > TENSOR(tensor).elements - destination_offset) return 0;
    const size_t item_size = gpu_dtypes[TENSOR(tensor).dtype].size;
    unsigned char *destination = TENSOR(tensor).buffer.contents;
    memcpy(destination + destination_offset * item_size, values,
           elements * item_size);
    return 1;
}

int h3_gpu_tensor_write(h3_gpu_tensor *tensor, const void *values,
                        size_t elements) {
    return h3_gpu_tensor_write_impl(tensor, 0, values, elements);
}

int h3_gpu_tensor_write_range(h3_gpu_tensor *tensor,
                              size_t destination_offset,
                              const void *values, size_t elements) {
    return h3_gpu_tensor_write_impl(tensor, destination_offset, values,
                                    elements);
}

int h3_gpu_begin(h3_gpu *opaque) {
    H3GPU *gpu = GPU(opaque);
    if (!gpu || gpu.command || gpu.inflightCommands.count) return 0;
    gpu.lastError = nil;
    @autoreleasepool {
        gpu.command = [gpu.queue commandBuffer];
    }
    if (!gpu.command) {
        h3_gpu_set_error(gpu, @"cannot create Metal command buffer");
        return 0;
    }
    gpu.commandStartWall = h3_gpu_now();
    return 1;
}

int h3_gpu_continue(h3_gpu *opaque) {
    H3GPU *gpu = GPU(opaque);
    if (!gpu || !gpu.command) return 0;
    @autoreleasepool {
        id<MTLCommandBuffer> command = gpu.command;
        gpu.command = nil;
        gpu.mpsCommand = nil;
        double commit_time = h3_gpu_now();
        [command commit];
        [gpu.inflightCommands addObject:command];
        h3_gpu_stats stats = gpu.stats;
        stats.submissions++;
        stats.command_encode_seconds += commit_time - gpu.commandStartWall;
        gpu.stats = stats;
        gpu.command = [gpu.queue commandBuffer];
    }
    if (!gpu.command) {
        h3_gpu_set_error(gpu, @"cannot continue Metal command chain");
        return 0;
    }
    gpu.commandStartWall = h3_gpu_now();
    return 1;
}

int h3_gpu_submit(h3_gpu *opaque) {
    H3GPU *gpu = GPU(opaque);
    if (!gpu || !gpu.command) return 0;
    @autoreleasepool {
        id<MTLCommandBuffer> command = gpu.command;
        gpu.command = nil;
        gpu.mpsCommand = nil;
        double commit_time = h3_gpu_now();
        [command commit];
        [gpu.inflightCommands addObject:command];
        for (id<MTLCommandBuffer> pending in gpu.inflightCommands)
            [pending waitUntilCompleted];
        double complete_time = h3_gpu_now();
        for (id<MTLCommandBuffer> pending in gpu.inflightCommands) {
            if (pending.status == MTLCommandBufferStatusError) {
                h3_gpu_set_error(gpu, @"Metal command failed: %@",
                                 pending.error.localizedDescription);
                [gpu.inflightCommands removeAllObjects];
                return 0;
            }
        }
        h3_gpu_stats stats = gpu.stats;
        stats.submissions++;
        stats.command_encode_seconds += commit_time - gpu.commandStartWall;
        stats.command_wait_seconds += complete_time - commit_time;
        for (id<MTLCommandBuffer> pending in gpu.inflightCommands) {
            if (pending.GPUEndTime >= pending.GPUStartTime)
                stats.gpu_seconds += pending.GPUEndTime - pending.GPUStartTime;
        }
        gpu.stats = stats;
        [gpu.inflightCommands removeAllObjects];
    }
    return 1;
}

const char *h3_gpu_error(const h3_gpu *opaque) {
    H3GPU *gpu = GPU((h3_gpu *)(void *)opaque);
    const char *message = gpu.lastError.UTF8String;
    return message ? message : "unknown Metal error";
}

int h3_gpu_get_stats(const h3_gpu *opaque, h3_gpu_stats *stats) {
    if (!opaque || !stats) return 0;
    *stats = GPU((h3_gpu *)(void *)opaque).stats;
    return 1;
}

void h3_gpu_profile_set_label(h3_gpu *opaque, const char *label) {
    H3GPU *gpu = GPU(opaque);
    if (!gpu || !label || !*label) return;
    gpu.profileLabel = [NSString stringWithUTF8String:label];
}

void h3_gpu_profile_mark(h3_gpu *opaque, const char *phase) {
    H3GPU *gpu = GPU(opaque);
    if (!gpu || !phase || !*phase || !h3_gpu_profile_enabled()) return;
    h3_gpu_profile_emit(gpu, [NSString stringWithUTF8String:phase],
                        gpu.profileMarkStats, gpu.profileMarkWall);
    gpu.profileMarkStats = gpu.stats;
    gpu.profileMarkWall = h3_gpu_now();
}

typedef struct { uint32_t rows, input_dim, output_dim, has_bias; } linear_args;
typedef struct { uint32_t rows, columns; float clip; } int8_quant_args;
typedef struct {
    uint32_t rows, padded_rows, heads, head_dim;
    float clip;
} int8_head_major_quant_args;
typedef struct { uint32_t rows, columns, group_size, groups; }
    int8_group_quant_args;
typedef struct { uint32_t rows, width; float epsilon; } norm_args;
typedef struct {
    uint32_t rows, width, slots, shift_slot, scale_slot;
    float epsilon;
} adaln_args;
typedef struct { uint32_t rows, width, slots, gate_slot; } gate_args;
typedef struct {
    uint32_t sequence, heads, head_dim, rope_half, grouped;
    float epsilon;
} qkv_args;
typedef struct { uint32_t outer, inner; } weight_norm_args;
typedef struct { uint32_t elements; float left_scale, right_scale; }
    add_scaled_args;
typedef struct { uint32_t batch, length, channels; } audio_activation_args;
typedef struct { uint32_t batch, length, heads, head_dim; } audio_qkv_args;
typedef struct {
    uint32_t batch, length, heads, head_dim, output_dim;
} audio_pool_args;
typedef struct { uint32_t elements; float minimum, maximum; } clip_args;
typedef struct {
    uint32_t batch, depth, height, width, channels, depth_front;
    uint32_t height_before, height_after, width_before, width_after;
} vae_encoder_pad_args;
typedef struct {
    uint32_t batch, depth, height, width, channels, groups;
    float epsilon;
} vae_encoder_norm_args;
typedef struct { uint32_t rows, width; } swiglu_args;
typedef struct { uint32_t elements, approximate; } gelu_bf16_args;
typedef struct { uint32_t tokens, vocab_size, width; } embedding_args;
typedef struct { uint32_t sequence, heads, head_dim; float epsilon; } head_norm_args;
typedef struct { uint32_t sequence, query_heads, kv_heads, head_dim; } text_rope_inplace_args;
typedef struct {
    uint32_t sequence, query_heads, kv_heads, head_dim;
    float scale;
} gqa_args;
typedef struct { uint32_t sample_offset, elements; float delta, ratio; }
    euler_args;

int h3_gpu_zero(h3_gpu *opaque, h3_gpu_tensor *inout, size_t elements, size_t item_size) {
    H3GPU *gpu = GPU(opaque);
    if (!gpu || elements > SIZE_MAX / item_size) return 0;
    size_t bytes = elements * item_size;
    memset(TENSOR(inout).buffer.contents, 0, bytes);
    return 1;
}

int h3_gpu_cast(h3_gpu *opaque,
                h3_gpu_tensor *output, const h3_gpu_tensor *input,
                uint32_t elements) {
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    h3_gpu_dtype input_dtype  = TENSOR(input).dtype;
    //if (output_dtype == input_dtype) return 1;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_elements(gpu, input, elements, @"cast input") ||
        !h3_gpu_require_elements(gpu, output, elements, @"cast output")) return 0;
    NSString *name = [NSString stringWithFormat:@"h3_cast_%@_to_%@",
                                gpu_dtypes[input_dtype].str,
                                gpu_dtypes[output_dtype].str];
    return h3_gpu_dispatch_1d(gpu, name, elements,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&elements length:sizeof(elements) atIndex:2];
        });
}

int h3_gpu_cast_bf16_to_f16_inplace(h3_gpu *opaque, h3_gpu_tensor *inout, uint32_t elements) {
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_dtype(gpu, inout, elements, H3_GPU_BF16, @"cast inplace")) return 0;
    TENSOR(inout).dtype = H3_GPU_F16;
    return h3_gpu_dispatch_1d(gpu, @"h3_cast_bf16_to_f16", elements,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(inout).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(inout).buffer offset:0 atIndex:1];
            [encoder setBytes:&elements length:sizeof(elements) atIndex:2];
        });
}

int h3_gpu_randn(h3_gpu *opaque, h3_gpu_tensor *inout,
                 h3_rng *rng, float amount, uint32_t elements) {
    h3_gpu_dtype inout_dtype = TENSOR(inout).dtype;
    H3GPU *gpu = GPU(opaque);
    // We add 3 before dividing to handle odd element counts perfectly
    uint32_t grid_elements = (elements + 3) / 4;
    uint64_t seed = rng->seed;
    uint64_t seed_offset = h3_rng_next(rng, (size_t)grid_elements);
    if (!h3_gpu_require_elements(gpu, inout, elements, @"randn inout")) return 0;
    NSString *name = [NSString stringWithFormat:@"h3_randn_%@", gpu_dtypes[inout_dtype].str];
    return h3_gpu_dispatch_1d(gpu, name, grid_elements,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(inout).buffer offset:0 atIndex:0];
            [encoder setBytes:&elements length:sizeof(elements) atIndex:1];
            [encoder setBytes:&seed length:sizeof(seed) atIndex:2];
            [encoder setBytes:&seed_offset length:sizeof(seed_offset) atIndex:3];
            [encoder setBytes:&amount length:sizeof(amount) atIndex:4];
        });
}

int h3_gpu_copy(h3_gpu *opaque,
                h3_gpu_tensor *output, size_t output_offset,
                const h3_gpu_tensor *input, size_t input_offset,
                size_t elements) {
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    h3_gpu_dtype input_dtype = TENSOR(input).dtype;
    if (output_dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t element_size = gpu_dtypes[output_dtype].size;
    if (!output || !input ||
        input_offset > TENSOR(input).elements ||
        elements > TENSOR(input).elements - input_offset ||
        output_offset > TENSOR(output).elements ||
        elements > TENSOR(output).elements - output_offset ||
        elements > SIZE_MAX / element_size ||
        !h3_gpu_require_command(gpu)) return 0;
    @autoreleasepool {
        id<MTLBlitCommandEncoder> encoder = [gpu.command blitCommandEncoder];
        [encoder copyFromBuffer:TENSOR(input).buffer
                    sourceOffset:input_offset * element_size
                        toBuffer:TENSOR(output).buffer
                destinationOffset:output_offset * element_size
                            size:elements * element_size];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.blit_copies++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_transpose(h3_gpu *opaque, h3_gpu_tensor *output,
                    const h3_gpu_tensor *input,
                    uint32_t rows, uint32_t cols) {
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    h3_gpu_dtype input_dtype = TENSOR(input).dtype;
    if (output_dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t elements = (size_t)rows * cols;
    if (!h3_gpu_require_elements(gpu, input,  elements, @"transpose input") ||
        !h3_gpu_require_elements(gpu, output, elements, @"transpose output")) return 0;
    NSString *name = [NSString stringWithFormat:@"h3_transpose_%@",
                                gpu_dtypes[output_dtype].str];
    return h3_gpu_dispatch_2d(gpu, name, cols, rows,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&rows length:sizeof(rows) atIndex:2];
            [encoder setBytes:&cols length:sizeof(cols) atIndex:3];
        });
}

int h3_gpu_add(h3_gpu *opaque, h3_gpu_tensor *output,
                    const h3_gpu_tensor *left, const h3_gpu_tensor *right,
                    uint32_t elements) {
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    h3_gpu_dtype left_dtype = TENSOR(left).dtype;
    h3_gpu_dtype right_dtype = TENSOR(right).dtype;
    if (output_dtype != left_dtype || output_dtype != right_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_elements(gpu, left, elements, @"add left") ||
        !h3_gpu_require_elements(gpu, right, elements, @"add right") ||
        !h3_gpu_require_elements(gpu, output, elements, @"add output")) return 0;
    NSString *name = [NSString stringWithFormat:@"h3_add_%@",
                                gpu_dtypes[output_dtype].str];
    return h3_gpu_dispatch_1d(gpu, name, elements,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(left).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(right).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:2];
            [encoder setBytes:&elements length:sizeof(elements) atIndex:3];
        });
}

int h3_gpu_silu(h3_gpu *opaque,
                h3_gpu_tensor *output, const h3_gpu_tensor *input,
                uint32_t elements) {
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    h3_gpu_dtype input_dtype = TENSOR(input).dtype;
    if (output_dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_elements(gpu, input, elements, @"SiLU input") ||
        !h3_gpu_require_elements(gpu, output, elements, @"SiLU output")) return 0;
    NSString *name = [NSString stringWithFormat:@"h3_silu_%@",
                                gpu_dtypes[input_dtype].str];
    return h3_gpu_dispatch_1d(gpu, name, elements,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&elements length:sizeof(elements) atIndex:2];
        });
}

int h3_gpu_rms_norm(h3_gpu *opaque, h3_gpu_tensor *output,
                    const h3_gpu_tensor *input,
                    const h3_gpu_tensor *weight, uint32_t rows,
                    uint32_t width, float epsilon) {
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    h3_gpu_dtype input_dtype  = TENSOR(input).dtype;
    if (output_dtype != input_dtype || TENSOR(weight).dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t count = (size_t)rows * width;
    if (!h3_gpu_require_elements(gpu, input, count, @"RMSNorm input") ||
        !h3_gpu_require_elements(gpu, weight, width, @"RMSNorm weight") ||
        !h3_gpu_require_elements(gpu, output, count, @"RMSNorm output")) return 0;
    norm_args args = {rows, width, epsilon};
    NSString *name = [NSString stringWithFormat:@"h3_rms_norm_%@",
                                gpu_dtypes[input_dtype].str];
    return h3_gpu_dispatch_rows(gpu, name, rows,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:2];
            [encoder setBytes:&args length:sizeof(args) atIndex:3];
        });
}

typedef struct {
    uint32_t c, t, h, w;
} shape_4d;

typedef struct {
    uint32_t h, w;
} shape_2d;

typedef struct {
    uint p_w;    // w / 2
    uint f2_hw;  // h * p_w
    uint f2_thw; // t * f2_hw
    uint f4_nc;  // ((h / 2) * p_w) * (token_size / 4)
} patchify_params;

int h3_gpu_patchify(h3_gpu *opaque, h3_gpu_tensor *output, size_t offset,
                    const h3_gpu_tensor *input,
                    uint32_t t, uint32_t h, uint32_t w) {
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    h3_gpu_dtype input_dtype  = TENSOR(input).dtype;
    if (output_dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t count = (size_t)H3_VIDEO_CHANNELS * t * h * w;
    if (!h3_gpu_require_elements(gpu, output, count + offset, @"patchify output") ||
        !h3_gpu_require_elements(gpu, input, count, @"patchify input")) return 0;
    // Pre-compute invariant constants on the host side
    const uint H3_VIDEO_TOKEN_SIZE_F4 = H3_VIDEO_TOKEN_SIZE >> 2;
    patchify_params params;
    params.p_w = w >> 1;
    uint   p_h = h >> 1;
    params.f2_hw = h * params.p_w;
    params.f2_thw = t * params.f2_hw;
    params.f4_nc = (p_h * params.p_w) * H3_VIDEO_TOKEN_SIZE_F4; // (Bitwise: / 4)
    NSString *name = [NSString stringWithFormat:@"h3_patchify_%@",
                                gpu_dtypes[input_dtype].str];
    return h3_gpu_dispatch_custom(gpu, name,
        MTLSizeMake(params.p_w, p_h, t * H3_VIDEO_CHANNELS),
        MTLSizeMake(32, 1, 1), // TODO: Add kernel bounds checking
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:(offset * gpu_dtypes[output_dtype].size) atIndex:1];
            [encoder setBytes:&params length:sizeof(params) atIndex:2];
        });
}

int h3_gpu_unpatchify(h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input, size_t offset,
                      uint32_t t, uint32_t h, uint32_t w) {
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    h3_gpu_dtype input_dtype  = TENSOR(input).dtype;
    if (output_dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t count = (size_t)H3_VIDEO_CHANNELS * t * h * w;
    if (!h3_gpu_require_elements(gpu, output, count, @"unpatchify output") ||
        !h3_gpu_require_elements(gpu, input, count + offset, @"unpatchify input")) return 0;
    // Pre-compute invariant constants on the host side
    const uint H3_VIDEO_TOKEN_SIZE_F4 = H3_VIDEO_TOKEN_SIZE >> 2;
    patchify_params params;
    params.p_w = w >> 1;
    uint   p_h = h >> 1;
    params.f2_hw = h * params.p_w;
    params.f2_thw = t * params.f2_hw;
    params.f4_nc = (p_h * params.p_w) * H3_VIDEO_TOKEN_SIZE_F4; // (Bitwise: / 4)
    NSString *name = [NSString stringWithFormat:@"h3_unpatchify_%@",
                                gpu_dtypes[input_dtype].str];
    return h3_gpu_dispatch_custom(gpu, name,
        MTLSizeMake(params.p_w * H3_VIDEO_TOKEN_SIZE_F4, p_h, t),
        MTLSizeMake(H3_VIDEO_TOKEN_SIZE_F4, 1, 1),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:(offset * gpu_dtypes[input_dtype].size) atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&params length:sizeof(params) atIndex:2];
        });
}

int h3_gpu_pack_audio(h3_gpu *opaque, h3_gpu_tensor *output, size_t offset,
                      const h3_gpu_tensor *input,
                      uint32_t time) {
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    h3_gpu_dtype input_dtype  = TENSOR(input).dtype;
    if (output_dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t count = (size_t)H3_AUDIO_CHANNELS * H3_AUDIO_STREAMS * time;
    if (!h3_gpu_require_elements(gpu, output, count + offset, @"pack_audio output") ||
        !h3_gpu_require_elements(gpu, input, count, @"pack_audio input")) return 0;
    NSString *name = [NSString stringWithFormat:@"h3_pack_audio_%@",
                                gpu_dtypes[input_dtype].str];
    return h3_gpu_dispatch_custom(gpu, name,
        MTLSizeMake(time, H3_AUDIO_STREAMS, H3_AUDIO_CHANNELS),
        MTLSizeMake(32, H3_AUDIO_STREAMS, 1),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:(offset * gpu_dtypes[output_dtype].size) atIndex:1];
            [encoder setBytes:&time length:sizeof(time) atIndex:2];
        });
}

// TODO: I think there is something wrong with this, but seems like we dont need it anymore so???
int h3_gpu_unpack_audio(h3_gpu *opaque, h3_gpu_tensor *output,
                        const h3_gpu_tensor *input, size_t offset,
                        uint32_t time) {
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    h3_gpu_dtype input_dtype  = TENSOR(input).dtype;
    if (output_dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t count = (size_t)H3_AUDIO_CHANNELS * H3_AUDIO_STREAMS * time;
    if (!h3_gpu_require_elements(gpu, output, count, @"unpack_audio output") ||
        !h3_gpu_require_elements(gpu, input, count + offset, @"unpack_audio input")) return 0;
    NSString *name = [NSString stringWithFormat:@"h3_unpack_audio_%@",
                                gpu_dtypes[input_dtype].str];
    return h3_gpu_dispatch_custom(gpu, name,
        MTLSizeMake(H3_AUDIO_CHANNELS, time, H3_AUDIO_STREAMS),
        MTLSizeMake(H3_AUDIO_CHANNELS, 1, H3_AUDIO_STREAMS),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:(offset * gpu_dtypes[input_dtype].size) atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&time length:sizeof(time) atIndex:2];
        });
}

static inline H3Linear *h3_gpu_linear_graph(H3GPU *gpu, int output_dtype, int input_dtype,
                                        uint32_t rows, uint32_t input_dim, uint32_t output_dim,
                                        int has_bias) {
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat:@"%u:%u:%u:%u:%d:%u",
            output_dtype, input_dtype, rows, input_dim, output_dim, has_bias];
        H3Linear *cached = gpu.linearCache[key];
        if (cached) return cached;
        H3Linear *linear = [[H3Linear alloc] init];
        linear.graph = [[MPSGraph alloc] init];
        linear.inputShape = @[@1, @(rows), @(input_dim)];
        linear.weightShape = @[@1, @(output_dim), @(input_dim)];
        linear.biasShape = @[@1, @1, @(output_dim)];
        linear.outputShape = @[@1, @(rows), @(output_dim)];
        linear.input  = [linear.graph placeholderWithShape:linear.inputShape  dataType:gpu_dtypes[input_dtype].mps name:nil];
        linear.weight = [linear.graph placeholderWithShape:linear.weightShape dataType:gpu_dtypes[input_dtype].mps name:nil];
        MPSGraphTensor *weight_T = [linear.graph transposeTensor:linear.weight dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *output = [linear.graph matrixMultiplicationWithPrimaryTensor:linear.input secondaryTensor:weight_T name:nil];
        if (has_bias) {
            linear.bias = [linear.graph placeholderWithShape:linear.biasShape dataType:gpu_dtypes[input_dtype].mps name:nil];
            output = [linear.graph additionWithPrimaryTensor:output secondaryTensor:linear.bias name:nil];
        }
        linear.output = [linear.graph castTensor:output toType:gpu_dtypes[output_dtype].mps name:nil];
        gpu.linearCache[key] = linear;
        return linear;
    }
}

static inline int h3_gpu_linear_mps(H3GPU *gpu, h3_gpu_tensor *output,
                                const h3_gpu_tensor *input,
                                const h3_gpu_tensor *weight,
                                const h3_gpu_tensor *bias, uint32_t rows,
                                uint32_t input_dim, uint32_t output_dim) {
    if (!h3_gpu_require_command(gpu)) return 0;
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    h3_gpu_dtype input_dtype  = TENSOR(input).dtype;
    H3Linear *linear = h3_gpu_linear_graph(gpu, output_dtype, input_dtype,
                                            rows, input_dim, output_dim, bias != NULL);
    if (!linear) return 0;
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *output_data = h3_gpu_graph_data(
            output, linear.outputShape, gpu_dtypes[output_dtype].mps, 0);
        MPSGraphTensorData *input_data = h3_gpu_graph_data(
            input, linear.inputShape, gpu_dtypes[input_dtype].mps, 0);
        MPSGraphTensorData *weight_data = h3_gpu_graph_data(
            weight, linear.weightShape, gpu_dtypes[input_dtype].mps, 1);
        NSMutableDictionary *feeds = [@{linear.input: input_data,
                                            linear.weight: weight_data} mutableCopy];
        if (bias) {
            MPSGraphTensorData *bias_data = h3_gpu_graph_data(
                bias, linear.biasShape, gpu_dtypes[input_dtype].mps, 1);
            feeds[linear.bias] = bias_data;
        }
        NSDictionary *results = @{linear.output: output_data};
        @try {
            [linear.graph encodeToCommandBuffer:command feeds:feeds
                targetOperations:nil resultsDictionary:results
                executionDescriptor:nil];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph linear failed: %@", exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    h3_gpu_stats stats = gpu.stats;
    stats.mps_linear_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_linear(h3_gpu *opaque,
                    h3_gpu_tensor *output, const h3_gpu_tensor *input,
                    const h3_gpu_tensor *weight, const h3_gpu_tensor *bias,
                    uint32_t rows, uint32_t input_dim, uint32_t output_dim) {
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    h3_gpu_dtype input_dtype  = TENSOR(input).dtype;
    if (output_dtype != input_dtype ||
        TENSOR(weight).dtype != input_dtype ||
        (bias && (TENSOR(bias).dtype != input_dtype))) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t input_count  = (size_t)rows * input_dim;
    size_t weight_count = (size_t)output_dim * input_dim;
    size_t output_count = (size_t)rows * output_dim;
    if (!h3_gpu_require_elements(gpu, input, input_count, @"linear input") ||
        !h3_gpu_require_elements(gpu, weight, weight_count, @"linear weight") ||
        !h3_gpu_require_elements(gpu, output, output_count, @"linear output") ||
        (bias && !h3_gpu_require_elements(gpu, bias, output_dim, @"linear bias"))) return 0;
    // User tensor ops only if enabled and input/output is bf16
    if (!gpu.tensorOpsEnabled || input_dtype != H3_GPU_BF16) goto skip_tensor_ops;
    const char *splitRowsValue = getenv("H3_NAX_SPLIT_ROWS");
    BOOL autoSplitRows = gpu.tensorOpsEnabled && rows > 2048 && rows <= 3072 &&
        (gpu.tensorOpsMode == 2 || gpu.tensorOpsMode == 3 ||
            gpu.tensorOpsMode == 4);
    BOOL splitRows = rows > 2048 &&
        (autoSplitRows || (splitRowsValue && *splitRowsValue));
    BOOL specializedRows = rows <= 2048 || splitRows;
    BOOL naxShape = gpu.tensorOpsMode == 1 ||
        (specializedRows && gpu.tensorOpsMode == 2 &&
            input_dim == 7168 && output_dim == 5376) ||
        (specializedRows && gpu.tensorOpsMode == 3 &&
            ((input_dim == 7168 && output_dim == 5376) ||
            (input_dim == 5376 && output_dim == 21504))) ||
        (specializedRows && gpu.tensorOpsMode == 4 &&
            input_dim == 5376 && output_dim == 21504);
    if (naxShape && !bias && rows >= 128 &&
        !getenv("H3_DISABLE_NAX_LINEAR") &&
        (input_dim % 32) == 0 && (output_dim % 64) == 0) {
        if (!h3_gpu_require_command(gpu)) return 0;
        uint32_t column_tiles = (output_dim + 63) / 64;
        BOOL morton4 = (rows <= 2048 || splitRows) &&
                        !(column_tiles % 4) &&
                        getenv("H3_DISABLE_NAX_LINEAR_MORTON4") == NULL;
        id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(
            gpu, morton4 ? @"h3_linear_bf16_nax_r128_morton4" :
                            @"h3_linear_bf16_nax_r128");
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 128) {
            h3_gpu_set_error(gpu, @"device cannot dispatch M5 BF16 TensorOps");
            return 0;
        }
        uint32_t splitAt = splitRows ? 2048 : rows;
        if (splitRows) {
            unsigned long requested = splitRowsValue ?
                strtoul(splitRowsValue, NULL, 10) : 0;
            if (requested >= 128 && requested <= 2048)
                splitAt = (uint32_t)requested;
        }
        uint32_t dispatches = 0;
        for (uint32_t rowOffset = 0; rowOffset < rows;
                rowOffset += splitAt) @autoreleasepool {
            uint32_t chunkRows = MIN(splitAt, rows - rowOffset);
            linear_args args = {chunkRows, input_dim, output_dim, 0};
            uint32_t row_tiles = (chunkRows + 127) / 128;
            id<MTLComputeCommandEncoder> encoder =
                [gpu.command computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            [encoder setBuffer:TENSOR(input).buffer
                            offset:(NSUInteger)rowOffset * input_dim *
                                sizeof(uint16_t) atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(output).buffer
                            offset:(NSUInteger)rowOffset * output_dim *
                                sizeof(uint16_t) atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
            if (morton4) {
                [encoder dispatchThreadgroups:
                    MTLSizeMake((NSUInteger)row_tiles * column_tiles, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [encoder dispatchThreadgroups:
                    MTLSizeMake(row_tiles, column_tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [encoder endEncoding];
            dispatches++;
        }
        h3_gpu_stats stats = gpu.stats;
        stats.direct_dispatches += dispatches;
        gpu.stats = stats;
        return 1;
    }
skip_tensor_ops:
    // Use tiled metal shader for a specific use-case
    if (input_dtype != H3_GPU_F32) goto skip_tiled;
    if (!getenv("H3_SCALAR_PATCH") && rows >= 16 && output_dim == 5376 &&
        (input_dim == 32 || input_dim == 96)) {
        linear_args args = {rows, input_dim, output_dim, bias ? 1u : 0u};
        const h3_gpu_tensor *bias_buffer = bias ? bias : input;
        if (!h3_gpu_require_command(gpu)) return 0;
        id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, @"h3_linear_f32_tiled");
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 256) {
            h3_gpu_set_error(gpu, @"device cannot dispatch the F32 16x16 tile");
            return 0;
        }
        @autoreleasepool {
            id<MTLComputeCommandEncoder> encoder = [gpu.command computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(bias_buffer).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
            [encoder dispatchThreadgroups:MTLSizeMake((output_dim + 15) / 16,
                                                            (rows + 15) / 16, 1)
                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [encoder endEncoding];
        }
        h3_gpu_stats stats = gpu.stats;
        stats.direct_dispatches++;
        gpu.stats = stats;
        return 1;
    }
skip_tiled:
    // Use mps graph for larger ops
    if (rows < 32 || input_dim < 256 || output_dim < 256) goto skip_mps;
    if (h3_gpu_linear_mps(gpu, output, input, weight, bias, rows, input_dim, output_dim)) return 1;
skip_mps:
    // Use metal shader for smaller ops
    if (!h3_gpu_require_command(gpu)) return 0;
    linear_args args = {rows, input_dim, output_dim, bias ? 1u : 0u};
    const h3_gpu_tensor *bias_buffer = bias ? bias : input;
    NSString *name = [NSString stringWithFormat:@"h3_linear_%@", gpu_dtypes[input_dtype].str];
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, name);
    if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 256) {
        h3_gpu_set_error(gpu, @"device cannot dispatch the 16x16 BF16 linear tile");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(bias_buffer).buffer offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
        [encoder setBytes:&args length:sizeof(args) atIndex:4];
        [encoder dispatchThreadgroups:MTLSizeMake((output_dim + 15) / 16,
                                                    (rows + 15) / 16, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

static int h3_gpu_qkv_rope_impl(h3_gpu *opaque,
                                       h3_gpu_tensor *query,
                                       h3_gpu_tensor *key,
                                       h3_gpu_tensor *value,
                                       const h3_gpu_tensor *qkv,
                                       const h3_gpu_tensor *q_norm,
                                       const h3_gpu_tensor *k_norm,
                                       const h3_gpu_tensor *rope_cos,
                                       const h3_gpu_tensor *rope_sin,
                                       uint32_t sequence, uint32_t heads,
                                       uint32_t head_dim, uint32_t rope_half,
                                       uint32_t grouped, float epsilon) {
    h3_gpu_dtype dtype = TENSOR(qkv).dtype;
    if (TENSOR(query).dtype != dtype ||
        TENSOR(key).dtype != dtype ||
        TENSOR(value).dtype != dtype ||
        TENSOR(q_norm).dtype != dtype ||
        TENSOR(k_norm).dtype != dtype ||
        TENSOR(rope_cos).dtype != dtype ||
        TENSOR(rope_sin).dtype != dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t inner = (size_t)heads * head_dim;
    size_t count = (size_t)sequence * inner;
    size_t rope_count = (size_t)sequence * rope_half;
    if (!h3_gpu_require_elements(gpu, qkv, count * 3, @"QKV input") ||
        !h3_gpu_require_elements(gpu, q_norm, head_dim, @"Q norm") ||
        !h3_gpu_require_elements(gpu, k_norm, head_dim, @"K norm") ||
        !h3_gpu_require_elements(gpu, rope_cos, rope_count, @"RoPE cosine") ||
        !h3_gpu_require_elements(gpu, rope_sin, rope_count, @"RoPE sine") ||
        !h3_gpu_require_elements(gpu, query, count, @"query") ||
        !h3_gpu_require_elements(gpu, key, count, @"key") ||
        !h3_gpu_require_elements(gpu, value, count, @"value") ||
        rope_half * 2 > head_dim) return 0;
    qkv_args args = {sequence, heads, head_dim, rope_half, grouped, epsilon};
    if (head_dim == 128 && !(heads % 4) &&
        !getenv("H3_DISABLE_COOP_QKV")) {
        if (!h3_gpu_require_command(gpu)) return 0;
        NSString *name_coop_uncached = [NSString stringWithFormat:@"h3_qkv_rope_coop_uncached_%@", gpu_dtypes[dtype].str];
        NSString *name_coop = [NSString stringWithFormat:@"h3_qkv_rope_coop_%@", gpu_dtypes[dtype].str];
        NSString *name = getenv("H3_DISABLE_CACHED_QKV") ? name_coop_uncached : name_coop;
        id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, name);
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < head_dim) {
            h3_gpu_set_error(gpu,
                @"cooperative QKV/RoPE needs a 128-thread threadgroup");
            return 0;
        }
        @autoreleasepool {
            id<MTLComputeCommandEncoder> encoder =
                [gpu.command computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            [encoder setBuffer:TENSOR(qkv).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(q_norm).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(k_norm).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(rope_cos).buffer offset:0 atIndex:3];
            [encoder setBuffer:TENSOR(rope_sin).buffer offset:0 atIndex:4];
            [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:5];
            [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:6];
            [encoder setBuffer:TENSOR(value).buffer offset:0 atIndex:7];
            [encoder setBytes:&args length:sizeof(args) atIndex:8];
            [encoder dispatchThreadgroups:MTLSizeMake(heads / 4, sequence, 1)
                     threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
            [encoder endEncoding];
        }
        h3_gpu_stats stats = gpu.stats;
        stats.direct_dispatches++;
        gpu.stats = stats;
        return 1;
    }
    // NOTE: Shader below is seemingly unused in practice
    NSString *name = [NSString stringWithFormat:@"h3_qkv_rope_%@", gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_3d(gpu, name,
        MTLSizeMake(head_dim, heads, sequence),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(qkv).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(q_norm).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(k_norm).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(rope_cos).buffer offset:0 atIndex:3];
            [encoder setBuffer:TENSOR(rope_sin).buffer offset:0 atIndex:4];
            [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:5];
            [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:6];
            [encoder setBuffer:TENSOR(value).buffer offset:0 atIndex:7];
            [encoder setBytes:&args length:sizeof(args) atIndex:8];
        });
}

int h3_gpu_qkv_rope(h3_gpu *opaque, h3_gpu_tensor *query,
                    h3_gpu_tensor *key, h3_gpu_tensor *value,
                    const h3_gpu_tensor *qkv,
                    const h3_gpu_tensor *q_norm,
                    const h3_gpu_tensor *k_norm,
                    const h3_gpu_tensor *rope_cos,
                    const h3_gpu_tensor *rope_sin, uint32_t sequence,
                    uint32_t heads, uint32_t head_dim,
                    uint32_t rope_half, float epsilon) {
    return h3_gpu_qkv_rope_impl(
        opaque, query, key, value, qkv, q_norm, k_norm, rope_cos, rope_sin,
        sequence, heads, head_dim, rope_half, 0, epsilon);
}

int h3_gpu_grouped_qkv_rope(h3_gpu *opaque, h3_gpu_tensor *query,
                            h3_gpu_tensor *key, h3_gpu_tensor *value,
                            const h3_gpu_tensor *qkv,
                            const h3_gpu_tensor *q_norm,
                            const h3_gpu_tensor *k_norm,
                            const h3_gpu_tensor *rope_cos,
                            const h3_gpu_tensor *rope_sin,
                            uint32_t sequence, uint32_t heads,
                            uint32_t head_dim, uint32_t rope_half,
                            float epsilon) {
    return h3_gpu_qkv_rope_impl(
        opaque, query, key, value, qkv, q_norm, k_norm, rope_cos, rope_sin,
        sequence, heads, head_dim, rope_half, 1, epsilon);
}

int h3_gpu_grouped_qkv_linear_rope(h3_gpu *opaque,
                                    h3_gpu_tensor *query,
                                    h3_gpu_tensor *key,
                                    h3_gpu_tensor *value,
                                    h3_gpu_tensor *qkv,
                                    const h3_gpu_tensor *input,
                                    const h3_gpu_tensor *weight,
                                    const h3_gpu_tensor *q_norm,
                                    const h3_gpu_tensor *k_norm,
                                    const h3_gpu_tensor *rope_cos,
                                    const h3_gpu_tensor *rope_sin,
                                    uint32_t rows, uint32_t input_dim,
                                    uint32_t heads, uint32_t head_dim,
                                    uint32_t rope_half, float epsilon) {
    h3_gpu_dtype dtype = TENSOR(qkv).dtype;
    H3GPU *gpu = GPU(opaque);
    gpu.headMajorSDPAInputs = NO;
    uint32_t inner = heads * head_dim;
    if (!gpu.tensorOpsEnabled || dtype != H3_GPU_BF16) goto skip_tensor_ops;
    BOOL candidate = rows >= 64 && rows <= 2048 &&
        input_dim == 5376 && heads == 56 && head_dim == 128 &&
        rope_half == 48 &&
        (gpu.tensorOpsMode == 1 || gpu.tensorOpsMode == 3 ||
         gpu.tensorOpsMode == 4) &&
        !getenv("H3_DISABLE_NAX_LINEAR") &&
        !getenv("H3_DISABLE_SPLIT_NAX_QKV");
    if (candidate) {
        size_t projected = (size_t)rows * inner;
        size_t rope_count = (size_t)rows * rope_half;
        if (!h3_gpu_require_dtype(gpu, input, (size_t)rows * input_dim, H3_GPU_BF16,
                                 @"split QKV projection input") ||
            !h3_gpu_require_dtype(gpu, weight,
                                 (size_t)inner * 3 * input_dim, H3_GPU_BF16,
                                 @"split QKV projection weight") ||
            !h3_gpu_require_dtype(gpu, q_norm, head_dim, H3_GPU_BF16,
                                 @"split Q norm") ||
            !h3_gpu_require_dtype(gpu, k_norm, head_dim, H3_GPU_BF16,
                                 @"split K norm") ||
            !h3_gpu_require_dtype(gpu, rope_cos, rope_count, H3_GPU_BF16,
                                 @"split RoPE cosine") ||
            !h3_gpu_require_dtype(gpu, rope_sin, rope_count, H3_GPU_BF16,
                                 @"split RoPE sine") ||
            !h3_gpu_require_dtype(gpu, query, projected, H3_GPU_BF16, @"split query") ||
            !h3_gpu_require_dtype(gpu, key, projected, H3_GPU_BF16, @"split key") ||
            !h3_gpu_require_dtype(gpu, value, projected, H3_GPU_BF16, @"split value") ||
            !h3_gpu_require_command(gpu)) return 0;
        uint32_t headMajor = getenv("H3_DISABLE_HEAD_MAJOR_SDPA") == NULL;
        typedef struct {
            uint32_t rows, input_dim, heads, head_dim, rope_half, head_major;
            float epsilon;
        } qkv_project_rope_args;
        qkv_project_rope_args args = {
            rows, input_dim, heads, head_dim, rope_half, headMajor, epsilon
        };
        id<MTLComputePipelineState> projection = h3_gpu_pipeline(
            gpu, @"h3_qkv_project_split_bf16_nax_r128_morton4");
        id<MTLComputePipelineState> rope = h3_gpu_pipeline(
            gpu, @"h3_qk_rope_bf16_nax_inplace");
        const NSUInteger threads = 128;
        if (!projection || !rope ||
            projection.maxTotalThreadsPerThreadgroup < threads ||
            rope.maxTotalThreadsPerThreadgroup < threads) {
            h3_gpu_set_error(gpu,
                @"split M5 QKV projection/RoPE needs 128 threads");
            return 0;
        }
        @autoreleasepool {
            id<MTLComputeCommandEncoder> encoder =
                [gpu.command computeCommandEncoder];
            [encoder setComputePipelineState:projection];
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:3];
            [encoder setBuffer:TENSOR(value).buffer offset:0 atIndex:4];
            [encoder setBytes:&args length:sizeof(args) atIndex:5];
            NSUInteger groups = (NSUInteger)((rows + 127) / 128) * heads * 6;
            [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            [encoder endEncoding];
            encoder = [gpu.command computeCommandEncoder];
            [encoder setComputePipelineState:rope];
            [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(q_norm).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(k_norm).buffer offset:0 atIndex:3];
            [encoder setBuffer:TENSOR(rope_cos).buffer offset:0 atIndex:4];
            [encoder setBuffer:TENSOR(rope_sin).buffer offset:0 atIndex:5];
            [encoder setBytes:&args length:sizeof(args) atIndex:6];
            [encoder dispatchThreadgroups:MTLSizeMake(heads / 4, rows, 1)
                     threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            [encoder endEncoding];
        }
        h3_gpu_stats stats = gpu.stats;
        stats.direct_dispatches += 2;
        gpu.stats = stats;
        gpu.headMajorSDPAInputs = headMajor != 0;
        return 1;
    }
skip_tensor_ops:
    return h3_gpu_linear(opaque, qkv, input, weight, NULL,
                         rows, input_dim, inner * 3) &&
           h3_gpu_qkv_rope_impl(opaque, query, key, value,
                                qkv, q_norm, k_norm,
                                rope_cos, rope_sin,
                                rows, heads,
                                head_dim, rope_half,
                                1, epsilon);
}

static inline H3MLP *h3_gpu_mlp_graph(H3GPU *gpu, h3_gpu_dtype output_dtype, h3_gpu_dtype input_dtype,
                                    uint32_t rows, uint32_t input_dim,
                                    uint32_t hidden_dim, uint32_t output_dim) {
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat:@"%u:%u:%u:%u",
            rows, input_dim, hidden_dim, output_dim];
        H3MLP *cached = gpu.mlpCache[key];
        if (cached) return cached;
        H3MLP *mlp = [[H3MLP alloc] init];
        mlp.graph = [[MPSGraph alloc] init];
        mlp.inputShape = @[@1, @(rows), @(input_dim)];
        mlp.fc1Shape = @[@1, @(hidden_dim * 2), @(input_dim)];
        mlp.fc2Shape = @[@1, @(output_dim), @(hidden_dim)];
        mlp.outputShape = @[@1, @(rows), @(output_dim)];
        mlp.input = [mlp.graph placeholderWithShape:mlp.inputShape dataType:gpu_dtypes[input_dtype].mps name:nil];
        mlp.fc1   = [mlp.graph placeholderWithShape:mlp.fc1Shape   dataType:gpu_dtypes[input_dtype].mps name:nil];
        mlp.fc2   = [mlp.graph placeholderWithShape:mlp.fc2Shape   dataType:gpu_dtypes[input_dtype].mps name:nil];
        MPSGraphTensor *fc1Transposed = [mlp.graph transposeTensor:mlp.fc1 dimension:1
                                                   withDimension:2 name:nil];
        MPSGraphTensor *fused = [mlp.graph matrixMultiplicationWithPrimaryTensor:mlp.input
                                           secondaryTensor:fc1Transposed name:nil];
        NSArray<MPSGraphTensor *> *chunked = [mlp.graph splitTensor:fused numSplits:2 axis:2 name:nil];
        MPSGraphTensor *sigmoid = [mlp.graph sigmoidWithTensor:chunked[0] name:nil];
        MPSGraphTensor *silu = [mlp.graph multiplicationWithPrimaryTensor:chunked[0]
                                          secondaryTensor:sigmoid name:nil];
        MPSGraphTensor *activated = [mlp.graph multiplicationWithPrimaryTensor:silu
                                               secondaryTensor:chunked[1] name:nil];
        MPSGraphTensor *fc2Transposed = [mlp.graph transposeTensor:mlp.fc2 dimension:1
                                                   withDimension:2 name:nil];
        MPSGraphTensor *output = [mlp.graph matrixMultiplicationWithPrimaryTensor:activated
                                            secondaryTensor:fc2Transposed name:nil];
        mlp.output = [mlp.graph castTensor:output toType:gpu_dtypes[output_dtype].mps name:nil];
        gpu.mlpCache[key] = mlp;
        return mlp;
    }
}

int h3_gpu_mlp(h3_gpu *opaque, h3_gpu_tensor *output,
               const h3_gpu_tensor *input,
               const h3_gpu_tensor *fc1,
               const h3_gpu_tensor *fc2,
               uint32_t rows, uint32_t input_dim,
               uint32_t hidden_dim, uint32_t output_dim) {
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    h3_gpu_dtype input_dtype = TENSOR(output).dtype;
    if (TENSOR(fc1).dtype != input_dtype || TENSOR(fc2).dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_elements(gpu, input, (size_t)rows * input_dim, @"MLP input") ||
        !h3_gpu_require_elements(gpu, fc1, (size_t)hidden_dim * 2 * input_dim, @"MLP fc1") ||
        !h3_gpu_require_elements(gpu, fc2, (size_t)output_dim * hidden_dim, @"MLP fc2") ||
        !h3_gpu_require_elements(gpu, output, (size_t)rows * output_dim, @"MLP output") ||
        !h3_gpu_require_command(gpu)) return 0;
    H3MLP *mlp = h3_gpu_mlp_graph(gpu, output_dtype, input_dtype, rows, input_dim, hidden_dim, output_dim);
    if (!mlp) return 0;
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *outputData = h3_gpu_graph_data(output, mlp.outputShape, gpu_dtypes[output_dtype].mps, 0);
        MPSGraphTensorData *inputData =  h3_gpu_graph_data(input,  mlp.inputShape,  gpu_dtypes[input_dtype].mps,  0);
        MPSGraphTensorData *fc1Data =    h3_gpu_graph_data(fc1,    mlp.fc1Shape,    gpu_dtypes[input_dtype].mps,  1);
        MPSGraphTensorData *fc2Data =    h3_gpu_graph_data(fc2,    mlp.fc2Shape,    gpu_dtypes[input_dtype].mps,  1);
        NSDictionary *feeds = @{mlp.input: inputData,
                                mlp.fc1: fc1Data,
                                mlp.fc2: fc2Data};
        NSDictionary *results = @{mlp.output: outputData};
        @try {
            [mlp.graph encodeToCommandBuffer:command feeds:feeds
                targetOperations:nil resultsDictionary:results
                executionDescriptor:nil];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph MLP failed: %@", exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    h3_gpu_stats stats = gpu.stats;
    stats.mps_linear_dispatches += 2;
    gpu.stats = stats;
    return 1;
}

static inline H3SDPA *h3_gpu_sdpa_graph(H3GPU *gpu, h3_gpu_dtype output_dtype, h3_gpu_dtype input_dtype,
                                        uint32_t batch, uint32_t sequence,
                                        uint32_t heads, uint32_t head_dim,
                                        float scale,
                                        int causal, int headMajor, int outputHeadMajor) {
    @autoreleasepool {
        NSString *cacheKey = [NSString stringWithFormat: @"%u:%u:%u:%u:%u:%u:%.9g:%d:%d:%d",
            output_dtype, input_dtype,
            batch, sequence, heads, head_dim,
            scale,
            causal, headMajor, outputHeadMajor];
        H3SDPA *cached = gpu.sdpaCache[cacheKey];
        if (cached) return cached;
        H3SDPA *sdpa = [[H3SDPA alloc] init];
        sdpa.graph = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *rowMajorShape = @[@(batch), @(sequence), @(heads), @(head_dim)];
        NSArray<NSNumber *> *headMajorShape = @[@(batch), @(heads), @(sequence), @(head_dim)];
        sdpa.inputShape  = headMajor       ? headMajorShape : rowMajorShape;
        sdpa.outputShape = outputHeadMajor ? headMajorShape : rowMajorShape;
        sdpa.query = [sdpa.graph placeholderWithShape:sdpa.inputShape dataType:gpu_dtypes[input_dtype].mps name:nil];
        sdpa.key =   [sdpa.graph placeholderWithShape:sdpa.inputShape dataType:gpu_dtypes[input_dtype].mps name:nil];
        sdpa.value = [sdpa.graph placeholderWithShape:sdpa.inputShape dataType:gpu_dtypes[input_dtype].mps name:nil];
        MPSGraphTensor *qt = headMajor ? sdpa.query : [sdpa.graph transposeTensor:sdpa.query dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *kt = headMajor ? sdpa.key   : [sdpa.graph transposeTensor:sdpa.key   dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *vt = headMajor ? sdpa.value : [sdpa.graph transposeTensor:sdpa.value dimension:1 withDimension:2 name:nil];
        if (![sdpa.graph respondsToSelector:@selector(scaledDotProductAttentionWithQueryTensor:keyTensor:valueTensor:scale:name:)]) {
            h3_gpu_set_error(gpu, @"native MPSGraph SDPA is unavailable");
            return nil;
        }
        MPSGraphTensor *attention;
        if (causal) {
            size_t mask_count = (size_t)sequence * sequence;
            float *mask_values = malloc(mask_count * sizeof(*mask_values));
            if (!mask_values) return nil;
            for (uint32_t row = 0; row < sequence; row++)
                for (uint32_t column = 0; column < sequence; column++)
                    mask_values[(size_t)row * sequence + column] =
                        column <= row ? 0.0f : -INFINITY;
            NSData *mask_data = [NSData dataWithBytesNoCopy:mask_values
                length:mask_count * sizeof(*mask_values) freeWhenDone:YES];
            MPSGraphTensor *mask = [sdpa.graph constantWithData:mask_data shape:@[@1, @1, @(sequence), @(sequence)] dataType:MPSDataTypeFloat32];
            attention = [sdpa.graph scaledDotProductAttentionWithQueryTensor:qt
                                    keyTensor:kt valueTensor:vt maskTensor:mask scale:scale name:nil];
        } else {
            attention = [sdpa.graph scaledDotProductAttentionWithQueryTensor:qt
                                    keyTensor:kt valueTensor:vt scale:scale name:nil];
        }
        MPSGraphTensor *output = outputHeadMajor ? attention : [sdpa.graph transposeTensor:attention dimension:1 withDimension:2 name:nil];
        sdpa.output = [sdpa.graph castTensor:output toType:gpu_dtypes[output_dtype].mps name:nil];
        gpu.sdpaCache[cacheKey] = sdpa;
        return sdpa;
    }
}

static int h3_gpu_sdpa_impl(h3_gpu *opaque,
                                   h3_gpu_tensor *output,
                                   const h3_gpu_tensor *query,
                                   const h3_gpu_tensor *key,
                                   const h3_gpu_tensor *value,
                                   uint32_t batch, uint32_t sequence,
                                   uint32_t heads, uint32_t head_dim,
                                   float scale,
                                   int causal, int outputHeadMajor) {
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    h3_gpu_dtype input_dtype = TENSOR(query).dtype;
    if (TENSOR(key).dtype != input_dtype || TENSOR(value).dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    // TODO: This check feels hacky so we need to fix it
    // - Seems like the F32 use cases (video, etc) do not ever require headMajor input
    // - Also seems like the I8 use cases might not use it as well? Will need to dig at some point.
    int headMajor_dtype = (input_dtype == H3_GPU_BF16) || (input_dtype == H3_GPU_F16);
    int headMajor = headMajor_dtype && gpu.headMajorSDPAInputs && batch == 1 && !causal;
    // - This seems like a reset for the above hack, once we "catch/follow" the headMajor OP we then reset it for any following
    gpu.headMajorSDPAInputs = NO;
    size_t count = (size_t)batch * sequence * heads * head_dim;
    if (!batch || !sequence || !heads || !head_dim ||
        !h3_gpu_require_command(gpu) ||
        !h3_gpu_require_elements(gpu, query, count, @"SDPA query") ||
        !h3_gpu_require_elements(gpu, key, count, @"SDPA key") ||
        !h3_gpu_require_elements(gpu, value, count, @"SDPA value") ||
        !h3_gpu_require_elements(gpu, output, count, @"SDPA output")) return 0;
    H3SDPA *sdpa = h3_gpu_sdpa_graph(gpu, output_dtype, input_dtype, batch, sequence, heads, head_dim,
                                      scale, causal, headMajor, outputHeadMajor);
    if (!sdpa) return 0;
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *outputData = h3_gpu_graph_data(output, sdpa.outputShape, gpu_dtypes[output_dtype].mps, 0);
        MPSGraphTensorData *queryData  = h3_gpu_graph_data(query,  sdpa.inputShape,  gpu_dtypes[input_dtype].mps,  0);
        MPSGraphTensorData *keyData    = h3_gpu_graph_data(key,    sdpa.inputShape,  gpu_dtypes[input_dtype].mps,  0);
        MPSGraphTensorData *valueData  = h3_gpu_graph_data(value,  sdpa.inputShape,  gpu_dtypes[input_dtype].mps,  0);
        NSDictionary *feeds = @{sdpa.query: queryData,
                                sdpa.key:   keyData,
                                sdpa.value: valueData};
        NSDictionary *results = @{sdpa.output: outputData};
        @try {
            // Disabling extra optimization fixes the macos 27 "Failed to import MPS module" error for now
            MPSGraphCompilationDescriptor *compilationDescriptor = [[MPSGraphCompilationDescriptor alloc] init];
            compilationDescriptor.optimizationLevel = MPSGraphOptimizationLevel0;
            MPSGraphExecutionDescriptor *executionDescriptor = [[MPSGraphExecutionDescriptor alloc] init];
            executionDescriptor.compilationDescriptor = compilationDescriptor;
            [sdpa.graph encodeToCommandBuffer:command feeds:feeds targetOperations:nil
                        resultsDictionary:results executionDescriptor:executionDescriptor];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph SDPA failed: %@", exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    h3_gpu_stats stats = gpu.stats;
    stats.mps_sdpa_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_sdpa(h3_gpu *opaque, h3_gpu_tensor *output,
                const h3_gpu_tensor *query, const h3_gpu_tensor *key,
                const h3_gpu_tensor *value, uint32_t sequence,
                uint32_t heads, uint32_t head_dim,
                float scale) {
    return h3_gpu_sdpa_impl(opaque, output, query, key, value, 1, sequence,
                            heads, head_dim, scale, 0, 0);
}

int h3_gpu_sdpa_causal(h3_gpu *opaque, h3_gpu_tensor *output,
                       const h3_gpu_tensor *query, const h3_gpu_tensor *key,
                       const h3_gpu_tensor *value,
                       uint32_t batch, uint32_t sequence,
                       uint32_t heads, uint32_t head_dim,
                       float scale) {
    return h3_gpu_sdpa_impl(opaque, output, query, key, value, batch, sequence,
                            heads, head_dim, scale, 1, 0);
}

int h3_gpu_sdpa_head_major_output(
                     h3_gpu *opaque, h3_gpu_tensor *output,
                     const h3_gpu_tensor *query, const h3_gpu_tensor *key,
                     const h3_gpu_tensor *value, uint32_t sequence,
                     uint32_t heads, uint32_t head_dim, float scale) {
    return h3_gpu_sdpa_impl(opaque, output, query, key, value, 1, sequence, heads,
                       head_dim, scale, 0, 1);
}

int h3_gpu_patch_linear_offset_bf16(
                             h3_gpu *opaque, h3_gpu_tensor *output,
                             size_t output_offset,
                             const h3_gpu_tensor *input, size_t input_offset,
                             const h3_gpu_tensor *weight,
                             const h3_gpu_tensor *bias, uint32_t rows,
                             uint32_t input_dim, uint32_t output_dim) {
    H3GPU *gpu = GPU(opaque);
    size_t input_count = (size_t)rows * input_dim;
    size_t weight_count = (size_t)output_dim * input_dim;
    size_t output_count = (size_t)rows * output_dim;
    if (output_dim != 5376 || (input_dim != 32 && input_dim != 96)) {
        h3_gpu_set_error(gpu, @"unsupported fused patch projection shape");
        return 0;
    }
    if (input_offset > SIZE_MAX - input_count ||
        output_offset > SIZE_MAX - output_count ||
        input_offset > SIZE_MAX / sizeof(float) ||
        output_offset > SIZE_MAX / sizeof(uint16_t)) {
        h3_gpu_set_error(gpu, @"fused patch projection offset is out of range");
        return 0;
    }
    if (!h3_gpu_require_dtype(gpu, input, input_offset + input_count, H3_GPU_F32,
                                @"patch projection input") ||
        !h3_gpu_require_dtype(gpu, weight, weight_count, H3_GPU_F32,
                                @"patch projection weight") ||
        !h3_gpu_require_dtype(gpu, output, output_offset + output_count, H3_GPU_BF16,
                                @"patch projection output") ||
        (bias && !h3_gpu_require_dtype(gpu, bias, output_dim, H3_GPU_F32,
                                @"patch projection bias")) ||
        !h3_gpu_require_command(gpu)) return 0;
    linear_args args = {rows, input_dim, output_dim, bias ? 1u : 0u};
    const h3_gpu_tensor *bias_buffer = bias ? bias : input;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(
        gpu, @"h3_linear_f32_tiled_bf16");
    if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 256) {
        h3_gpu_set_error(gpu,
                         @"device cannot dispatch the fused F32/BF16 tile");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(input).buffer
                       offset:input_offset * sizeof(float) atIndex:0];
        [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(bias_buffer).buffer offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(output).buffer
                       offset:output_offset * sizeof(uint16_t) atIndex:3];
        [encoder setBytes:&args length:sizeof(args) atIndex:4];
        [encoder dispatchThreadgroups:MTLSizeMake((output_dim + 15) / 16,
                                                  (rows + 15) / 16, 1)
                 threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_patch_linear_bf16(h3_gpu *opaque, h3_gpu_tensor *output,
                             const h3_gpu_tensor *input,
                             const h3_gpu_tensor *weight,
                             const h3_gpu_tensor *bias, uint32_t rows,
                             uint32_t input_dim, uint32_t output_dim) {
    return h3_gpu_patch_linear_offset_bf16(
        opaque, output, 0, input, 0, weight, bias, rows, input_dim,
        output_dim);
}

int h3_gpu_patch_linear_map_bf16(
                             h3_gpu *opaque, h3_gpu_tensor *output,
                             const h3_gpu_tensor *input,
                             const h3_gpu_tensor *weight,
                             const h3_gpu_tensor *bias,
                             const h3_gpu_tensor *row_map,
                             uint32_t output_rows, uint32_t rows,
                             uint32_t input_dim, uint32_t output_dim) {
    H3GPU *gpu = GPU(opaque);
    size_t input_count = (size_t)rows * input_dim;
    size_t weight_count = (size_t)output_dim * input_dim;
    size_t output_count = (size_t)output_rows * output_dim;
    if (output_dim != 5376 || (input_dim != 32 && input_dim != 96)) {
        h3_gpu_set_error(gpu, @"unsupported mapped patch projection shape");
        return 0;
    }
    if (!h3_gpu_require_dtype(gpu, input, input_count, H3_GPU_F32, @"mapped patch input") ||
        !h3_gpu_require_dtype(gpu, weight, weight_count, H3_GPU_F32, @"mapped patch weight") ||
        !h3_gpu_require_dtype(gpu, output, output_count, H3_GPU_BF16, @"mapped patch output") ||
        !h3_gpu_require_dtype(gpu, row_map, rows, H3_GPU_U32, @"mapped patch row map") ||
        (bias && !h3_gpu_require_dtype(gpu, bias, output_dim, H3_GPU_F32, @"mapped patch bias")) ||
        !h3_gpu_require_command(gpu)) return 0;
    linear_args args = {rows, input_dim, output_dim, bias ? 1u : 0u};
    const h3_gpu_tensor *bias_buffer = bias ? bias : input;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(
        gpu, @"h3_linear_f32_tiled_bf16_map");
    if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 256) {
        h3_gpu_set_error(gpu,
                         @"device cannot dispatch the mapped patch tile");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(bias_buffer).buffer offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
        [encoder setBytes:&args length:sizeof(args) atIndex:4];
        [encoder setBuffer:TENSOR(row_map).buffer offset:0 atIndex:5];
        [encoder dispatchThreadgroups:MTLSizeMake((output_dim + 15) / 16,
                                                  (rows + 15) / 16, 1)
                 threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_adaln_offset(h3_gpu *opaque, h3_gpu_tensor *output,
                        const h3_gpu_tensor *input, size_t input_offset,
                        const h3_gpu_tensor *norm_weight,
                        const h3_gpu_tensor *modulation,
                        const h3_gpu_tensor *row_map, uint32_t rows,
                        uint32_t width, uint32_t slots, uint32_t shift_slot,
                        uint32_t scale_slot, float epsilon) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(input).dtype || dtype != TENSOR(norm_weight).dtype ||
        dtype != TENSOR(modulation).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    const size_t item_size = gpu_dtypes[dtype].size;
    size_t count = (size_t)rows * width;
    if (input_offset > SIZE_MAX - count ||
        input_offset > SIZE_MAX / item_size) {
        h3_gpu_set_error(gpu, @"AdaLN input offset is out of range");
        return 0;
    }
    if (!h3_gpu_require_dtype(gpu, input, input_offset + count, dtype,
                              @"AdaLN input") ||
        !h3_gpu_require_dtype(gpu, norm_weight, width, dtype, @"AdaLN norm") ||
        !h3_gpu_require_dtype(gpu, modulation, 1, dtype, @"AdaLN modulation") ||
        !h3_gpu_require_dtype(gpu, row_map, rows, H3_GPU_U32, @"AdaLN row map") ||
        !h3_gpu_require_dtype(gpu, output, count, dtype, @"AdaLN output") ||
        shift_slot >= slots || scale_slot >= slots) return 0;
    adaln_args args = {rows, width, slots, shift_slot, scale_slot, epsilon};
    NSString *name = [NSString stringWithFormat:@"h3_adaln_%@",
                                          gpu_dtypes[dtype].str];
    void (^bindings)(id<MTLComputeCommandEncoder>) =
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer
                         offset:input_offset * item_size atIndex:0];
            [encoder setBuffer:TENSOR(norm_weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(modulation).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(row_map).buffer offset:0 atIndex:3];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:4];
            [encoder setBytes:&args length:sizeof(args) atIndex:5];
        };
    /* The f32 kernel dispatches one thread per (row, column); the bf16
     * kernel reduces each row inside one threadgroup. */
    if (dtype == H3_GPU_F32)
        return h3_gpu_dispatch_2d(gpu, name, width, rows, bindings);
    return h3_gpu_dispatch_rows(gpu, name, rows, bindings);
}

int h3_gpu_adaln(h3_gpu *opaque, h3_gpu_tensor *output,
                 const h3_gpu_tensor *input,
                 const h3_gpu_tensor *norm_weight,
                 const h3_gpu_tensor *modulation,
                 const h3_gpu_tensor *row_map, uint32_t rows,
                 uint32_t width, uint32_t slots, uint32_t shift_slot,
                 uint32_t scale_slot, float epsilon) {
    return h3_gpu_adaln_offset(opaque, output, input, 0, norm_weight,
                               modulation, row_map, rows, width, slots,
                               shift_slot, scale_slot, epsilon);
}

int h3_gpu_gate(h3_gpu *opaque, h3_gpu_tensor *output,
                const h3_gpu_tensor *residual,
                const h3_gpu_tensor *branch,
                const h3_gpu_tensor *modulation,
                const h3_gpu_tensor *row_map, uint32_t rows,
                uint32_t width, uint32_t slots, uint32_t gate_slot) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(residual).dtype || dtype != TENSOR(branch).dtype ||
        dtype != TENSOR(modulation).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t count = (size_t)rows * width;
    if (!h3_gpu_require_dtype(gpu, residual, count, dtype, @"gate residual") ||
        !h3_gpu_require_dtype(gpu, branch, count, dtype, @"gate branch") ||
        !h3_gpu_require_dtype(gpu, modulation, 1, dtype, @"gate modulation") ||
        !h3_gpu_require_dtype(gpu, row_map, rows, H3_GPU_U32, @"gate row map") ||
        !h3_gpu_require_dtype(gpu, output, count, dtype, @"gate output") ||
        gate_slot >= slots) return 0;
    gate_args args = {rows, width, slots, gate_slot};
    NSString *name = [NSString stringWithFormat:@"h3_gate_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_2d(gpu, name, width, rows,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(residual).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(branch).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(modulation).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(row_map).buffer offset:0 atIndex:3];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:4];
            [encoder setBytes:&args length:sizeof(args) atIndex:5];
        });
}

int h3_gpu_qkv_rope_f32(h3_gpu *opaque, h3_gpu_tensor *query,
                        h3_gpu_tensor *key, h3_gpu_tensor *value,
                        const h3_gpu_tensor *qkv,
                        const h3_gpu_tensor *q_norm,
                        const h3_gpu_tensor *k_norm,
                        const h3_gpu_tensor *rope_cos,
                        const h3_gpu_tensor *rope_sin, uint32_t sequence,
                        uint32_t heads, uint32_t head_dim,
                        uint32_t rope_half, float epsilon) {
    H3GPU *gpu = GPU(opaque);
    size_t inner = (size_t)heads * head_dim;
    size_t count = (size_t)sequence * inner;
    size_t rope_count = (size_t)sequence * rope_half;
    if (!h3_gpu_require_elements(gpu, qkv, count * 3, @"QKV input") ||
        !h3_gpu_require_elements(gpu, q_norm, head_dim, @"Q norm") ||
        !h3_gpu_require_elements(gpu, k_norm, head_dim, @"K norm") ||
        !h3_gpu_require_elements(gpu, rope_cos, rope_count, @"RoPE cosine") ||
        !h3_gpu_require_elements(gpu, rope_sin, rope_count, @"RoPE sine") ||
        !h3_gpu_require_elements(gpu, query, count, @"query") ||
        !h3_gpu_require_elements(gpu, key, count, @"key") ||
        !h3_gpu_require_elements(gpu, value, count, @"value") ||
        rope_half * 2 > head_dim) return 0;
    qkv_args args = {sequence, heads, head_dim, rope_half, 0, epsilon};
    return h3_gpu_dispatch_3d(gpu, @"h3_qkv_rope_f32",
        MTLSizeMake(head_dim, heads, sequence),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(qkv).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(q_norm).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(k_norm).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(rope_cos).buffer offset:0 atIndex:3];
            [encoder setBuffer:TENSOR(rope_sin).buffer offset:0 atIndex:4];
            [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:5];
            [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:6];
            [encoder setBuffer:TENSOR(value).buffer offset:0 atIndex:7];
            [encoder setBytes:&args length:sizeof(args) atIndex:8];
        });
}

int h3_gpu_swiglu(h3_gpu *opaque, h3_gpu_tensor *output,
                  const h3_gpu_tensor *fused, uint32_t rows,
                  uint32_t width) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(fused).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_dtype(gpu, fused, (size_t)rows * width * 2, dtype,
                              @"SwiGLU input") ||
        !h3_gpu_require_dtype(gpu, output, (size_t)rows * width, dtype,
                              @"SwiGLU output")) return 0;
    swiglu_args args = {rows, width};
    NSString *name = [NSString stringWithFormat:@"h3_swiglu_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_2d(gpu, name, width, rows,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(fused).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&args length:sizeof(args) atIndex:2];
        });
}

int h3_gpu_scale_add(h3_gpu *opaque, h3_gpu_tensor *output,
                     const h3_gpu_tensor *residual,
                     const h3_gpu_tensor *branch,
                     const h3_gpu_tensor *scale, uint32_t rows,
                     uint32_t width) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(residual).dtype || dtype != TENSOR(branch).dtype ||
        dtype != TENSOR(scale).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t count = (size_t)rows * width;
    if (!h3_gpu_require_dtype(gpu, residual, count, dtype, @"scale-add residual") ||
        !h3_gpu_require_dtype(gpu, branch, count, dtype, @"scale-add branch") ||
        !h3_gpu_require_dtype(gpu, scale, width, dtype, @"scale-add scale") ||
        !h3_gpu_require_dtype(gpu, output, count, dtype, @"scale-add output")) return 0;
    swiglu_args args = {rows, width};
    NSString *name = [NSString stringWithFormat:@"h3_scale_add_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_2d(gpu, name, width, rows,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(residual).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(branch).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(scale).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
}

int h3_gpu_layer_norm(h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t rows,
                      uint32_t width, float epsilon) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(input).dtype || dtype != TENSOR(weight).dtype ||
        dtype != TENSOR(bias).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t count = (size_t)rows * width;
    if (!h3_gpu_require_dtype(gpu, input, count, dtype, @"LayerNorm input") ||
        !h3_gpu_require_dtype(gpu, weight, width, dtype, @"LayerNorm weight") ||
        !h3_gpu_require_dtype(gpu, bias, width, dtype, @"LayerNorm bias") ||
        !h3_gpu_require_dtype(gpu, output, count, dtype,
                              @"LayerNorm output")) return 0;
    norm_args args = {rows, width, epsilon};
    NSString *name = [NSString stringWithFormat:@"h3_layer_norm_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_rows(gpu, name, rows,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(bias).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
}

int h3_gpu_video_qkv_rope(h3_gpu *opaque, h3_gpu_tensor *query,
                          h3_gpu_tensor *key, h3_gpu_tensor *value,
                          const h3_gpu_tensor *qkv,
                          const h3_gpu_tensor *rope_cos,
                          const h3_gpu_tensor *rope_sin,
                          uint32_t sequence, uint32_t heads,
                          uint32_t head_dim, uint32_t rope_half,
                          float epsilon) {
    h3_gpu_dtype dtype = TENSOR(qkv).dtype;
    if (dtype != TENSOR(query).dtype || dtype != TENSOR(key).dtype ||
        dtype != TENSOR(value).dtype || dtype != TENSOR(rope_cos).dtype ||
        dtype != TENSOR(rope_sin).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t inner = (size_t)heads * head_dim;
    size_t count = (size_t)sequence * inner;
    size_t rope_count = (size_t)sequence * rope_half;
    if (!h3_gpu_require_dtype(gpu, qkv, count * 3, dtype, @"video QKV") ||
        !h3_gpu_require_dtype(gpu, rope_cos, rope_count, dtype, @"video RoPE cosine") ||
        !h3_gpu_require_dtype(gpu, rope_sin, rope_count, dtype, @"video RoPE sine") ||
        !h3_gpu_require_dtype(gpu, query, count, dtype, @"video query") ||
        !h3_gpu_require_dtype(gpu, key, count, dtype, @"video key") ||
        !h3_gpu_require_dtype(gpu, value, count, dtype, @"video value") ||
        rope_half * 2 > head_dim) return 0;
    qkv_args args = {sequence, heads, head_dim, rope_half, 0, epsilon};
    NSString *name = [NSString stringWithFormat:@"h3_video_qkv_rope_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_3d(gpu, name,
        MTLSizeMake(head_dim, heads, sequence),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(qkv).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(rope_cos).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(rope_sin).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:3];
            [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:4];
            [encoder setBuffer:TENSOR(value).buffer offset:0 atIndex:5];
            [encoder setBytes:&args length:sizeof(args) atIndex:6];
        });
}

static H3Conv *h3_gpu_conv_graph(H3GPU *gpu, h3_gpu_dtype dtype,
                                 uint32_t batch,
                                 uint32_t length, uint32_t input_channels,
                                 uint32_t output_channels, uint32_t kernel,
                                 uint32_t stride, uint32_t padding,
                                 uint32_t dilation, uint32_t output_length,
                                 int transpose, int has_bias) {
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat:
            @"%d:%u:%u:%u:%u:%u:%u:%u:%u:%u:%d", transpose, dtype, batch,
            length, input_channels, output_channels, kernel, stride,
            padding, dilation, has_bias];
        H3Conv *cached = gpu.convCache[key];
        if (cached) return cached;

        const MPSDataType mps_dtype = gpu_dtypes[dtype].mps;
        H3Conv *conv = [[H3Conv alloc] init];
        conv.graph = [[MPSGraph alloc] init];
        conv.inputShape = @[@(batch), @1, @(length), @(input_channels)];
        conv.weightShape = transpose ?
            @[@(input_channels), @(output_channels), @1, @(kernel)] :
            @[@(output_channels), @(input_channels), @1, @(kernel)];
        conv.biasShape = @[@1, @1, @1, @(output_channels)];
        conv.outputShape = @[@(batch), @1, @(output_length),
                             @(output_channels)];
        conv.input = [conv.graph placeholderWithShape:conv.inputShape
                                              dataType:mps_dtype
                                                  name:nil];
        conv.weight = [conv.graph placeholderWithShape:conv.weightShape
                                               dataType:mps_dtype
                                                   name:nil];
        MPSGraphConvolution2DOpDescriptor *descriptor =
            [MPSGraphConvolution2DOpDescriptor
                descriptorWithStrideInX:stride strideInY:1
                dilationRateInX:dilation dilationRateInY:1 groups:1
                paddingLeft:padding paddingRight:padding
                paddingTop:0 paddingBottom:0
                paddingStyle:MPSGraphPaddingStyleExplicit
                dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        MPSGraphTensor *result = transpose ?
            [conv.graph convolutionTranspose2DWithSourceTensor:conv.input
                 weightsTensor:conv.weight outputShape:conv.outputShape
                 descriptor:descriptor name:nil] :
            [conv.graph convolution2DWithSourceTensor:conv.input
                 weightsTensor:conv.weight descriptor:descriptor name:nil];
        if (has_bias) {
            conv.bias = [conv.graph placeholderWithShape:conv.biasShape
                                                dataType:mps_dtype
                                                    name:nil];
            result = [conv.graph additionWithPrimaryTensor:result
                                           secondaryTensor:conv.bias name:nil];
        }
        conv.output = result;
        gpu.convCache[key] = conv;
        return conv;
    }
}

static int h3_gpu_conv_mps(H3GPU *gpu, h3_gpu_dtype dtype,
                           h3_gpu_tensor *output,
                           const h3_gpu_tensor *input,
                           const h3_gpu_tensor *weight,
                           const h3_gpu_tensor *bias, uint32_t batch,
                           uint32_t length, uint32_t input_channels,
                           uint32_t output_channels, uint32_t kernel,
                           uint32_t stride, uint32_t padding,
                           uint32_t dilation, uint32_t output_length,
                           int transpose) {
    if (!h3_gpu_require_command(gpu)) return 0;
    H3Conv *conv = h3_gpu_conv_graph(
        gpu, dtype, batch, length, input_channels, output_channels, kernel,
        stride, padding, dilation, output_length, transpose, bias != NULL);
    if (!conv) return 0;
    const MPSDataType mps_dtype = gpu_dtypes[dtype].mps;
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *input_data = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:TENSOR(input).buffer shape:conv.inputShape
            dataType:mps_dtype];
        MPSGraphTensorData *weight_data = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:TENSOR(weight).buffer shape:conv.weightShape
            dataType:mps_dtype];
        MPSGraphTensorData *output_data = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:TENSOR(output).buffer shape:conv.outputShape
            dataType:mps_dtype];
        NSMutableDictionary *feeds = [@{conv.input: input_data,
                                         conv.weight: weight_data} mutableCopy];
        if (bias) {
            MPSGraphTensorData *bias_data = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:TENSOR(bias).buffer shape:conv.biasShape
                dataType:mps_dtype];
            feeds[conv.bias] = bias_data;
        }
        NSDictionary *results = @{conv.output: output_data};
        @try {
            [conv.graph encodeToCommandBuffer:command feeds:feeds
                targetOperations:nil resultsDictionary:results
                executionDescriptor:nil];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph Conv1d failed: %@",
                             exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    h3_gpu_stats stats = gpu.stats;
    stats.mps_conv_dispatches++;
    gpu.stats = stats;
    return 1;
}

static H3Conv *h3_gpu_conv3d_graph_f32(
        H3GPU *gpu, uint32_t batch, uint32_t depth, uint32_t height,
        uint32_t width, uint32_t input_channels, uint32_t output_channels,
        uint32_t kernel_depth, uint32_t kernel_height, uint32_t kernel_width,
        uint32_t stride_depth, uint32_t stride_height, uint32_t stride_width,
        uint32_t output_depth, uint32_t output_height, uint32_t output_width,
        int has_bias) {
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat:
            @"3:%u:%u:%u:%u:%u:%u:%u:%u:%u:%u:%u:%u:%d", batch, depth,
            height, width, input_channels, output_channels, kernel_depth,
            kernel_height, kernel_width, stride_depth, stride_height,
            stride_width, has_bias];
        H3Conv *cached = gpu.convCache[key];
        if (cached) return cached;
        H3Conv *conv = [[H3Conv alloc] init];
        conv.graph = [[MPSGraph alloc] init];
        conv.inputShape = @[@(batch), @(depth), @(height), @(width),
                            @(input_channels)];
        conv.weightShape = @[@(output_channels), @(input_channels),
                             @(kernel_depth), @(kernel_height), @(kernel_width)];
        conv.biasShape = @[@1, @1, @1, @1, @(output_channels)];
        conv.outputShape = @[@(batch), @(output_depth), @(output_height),
                             @(output_width), @(output_channels)];
        conv.input = [conv.graph placeholderWithShape:conv.inputShape
                                              dataType:MPSDataTypeFloat32
                                                  name:nil];
        conv.weight = [conv.graph placeholderWithShape:conv.weightShape
                                               dataType:MPSDataTypeFloat32
                                                   name:nil];
        MPSGraphConvolution3DOpDescriptor *descriptor =
            [MPSGraphConvolution3DOpDescriptor
                descriptorWithStrideInX:stride_width
                strideInY:stride_height strideInZ:stride_depth
                dilationRateInX:1 dilationRateInY:1 dilationRateInZ:1 groups:1
                paddingLeft:0 paddingRight:0 paddingTop:0 paddingBottom:0
                paddingFront:0 paddingBack:0
                paddingStyle:MPSGraphPaddingStyleExplicit
                dataLayout:MPSGraphTensorNamedDataLayoutNDHWC
                weightsLayout:MPSGraphTensorNamedDataLayoutOIDHW];
        MPSGraphTensor *result = [conv.graph
            convolution3DWithSourceTensor:conv.input weightsTensor:conv.weight
            descriptor:descriptor name:nil];
        if (has_bias) {
            conv.bias = [conv.graph placeholderWithShape:conv.biasShape
                                                dataType:MPSDataTypeFloat32
                                                    name:nil];
            result = [conv.graph additionWithPrimaryTensor:result
                                           secondaryTensor:conv.bias name:nil];
        }
        conv.output = result;
        gpu.convCache[key] = conv;
        return conv;
    }
}

int h3_gpu_conv3d_f32(h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t input_channels, uint32_t output_channels,
                      uint32_t kernel_depth, uint32_t kernel_height,
                      uint32_t kernel_width, uint32_t stride_depth,
                      uint32_t stride_height, uint32_t stride_width) {
    H3GPU *gpu = GPU(opaque);
    if (!batch || !depth || !height || !width || !input_channels ||
        !output_channels || !kernel_depth || !kernel_height || !kernel_width ||
        !stride_depth || !stride_height || !stride_width ||
        depth < kernel_depth || height < kernel_height || width < kernel_width)
        return 0;
    uint32_t output_depth = (depth - kernel_depth) / stride_depth + 1;
    uint32_t output_height = (height - kernel_height) / stride_height + 1;
    uint32_t output_width = (width - kernel_width) / stride_width + 1;
    size_t input_count = (size_t)batch * depth * height * width * input_channels;
    size_t weight_count = (size_t)output_channels * input_channels *
                          kernel_depth * kernel_height * kernel_width;
    size_t output_count = (size_t)batch * output_depth * output_height *
                          output_width * output_channels;
    if (!h3_gpu_require_dtype(gpu, input, input_count, H3_GPU_F32, @"Conv3d input") ||
        !h3_gpu_require_dtype(gpu, weight, weight_count, H3_GPU_F32, @"Conv3d weight") ||
        !h3_gpu_require_dtype(gpu, output, output_count, H3_GPU_F32, @"Conv3d output") ||
        (bias && !h3_gpu_require_dtype(gpu, bias, output_channels, H3_GPU_F32, @"Conv3d bias")) ||
        !h3_gpu_require_command(gpu)) return 0;
    H3Conv *conv = h3_gpu_conv3d_graph_f32(
        gpu, batch, depth, height, width, input_channels, output_channels,
        kernel_depth, kernel_height, kernel_width, stride_depth, stride_height,
        stride_width, output_depth, output_height, output_width, bias != NULL);
    if (!conv) return 0;
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *input_data = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:TENSOR(input).buffer shape:conv.inputShape
            dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *weight_data = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:TENSOR(weight).buffer shape:conv.weightShape
            dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *output_data = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:TENSOR(output).buffer shape:conv.outputShape
            dataType:MPSDataTypeFloat32];
        NSMutableDictionary *feeds = [@{conv.input: input_data,
                                         conv.weight: weight_data} mutableCopy];
        if (bias) {
            MPSGraphTensorData *bias_data = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:TENSOR(bias).buffer shape:conv.biasShape
                dataType:MPSDataTypeFloat32];
            feeds[conv.bias] = bias_data;
        }
        NSDictionary *results = @{conv.output: output_data};
        @try {
            [conv.graph encodeToCommandBuffer:command feeds:feeds
                targetOperations:nil resultsDictionary:results
                executionDescriptor:nil];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph Conv3d failed: %@",
                             exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    h3_gpu_stats stats = gpu.stats;
    stats.mps_conv_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_conv1d_stride(h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t stride, uint32_t padding,
                      uint32_t dilation) {
    h3_gpu_dtype dtype = TENSOR(input).dtype;
    if (dtype != TENSOR(weight).dtype || dtype != TENSOR(output).dtype ||
        (bias && dtype != TENSOR(bias).dtype)) return 0;
    H3GPU *gpu = GPU(opaque);
    uint64_t effective = (uint64_t)dilation * (kernel - 1) + 1;
    if (!batch || !length || !input_channels || !output_channels || !kernel ||
        !stride || !dilation || (uint64_t)length + 2 * padding < effective)
        return 0;
    uint32_t output_length = (uint32_t)(((uint64_t)length + 2 * padding -
                                         effective) / stride + 1);
    size_t input_count = (size_t)batch * length * input_channels;
    size_t weight_count = (size_t)output_channels * input_channels * kernel;
    size_t output_count = (size_t)batch * output_length * output_channels;
    if (!h3_gpu_require_dtype(gpu, input, input_count, dtype, @"Conv1d input") ||
        !h3_gpu_require_dtype(gpu, weight, weight_count, dtype, @"Conv1d weight") ||
        !h3_gpu_require_dtype(gpu, output, output_count, dtype, @"Conv1d output") ||
        (bias && !h3_gpu_require_dtype(gpu, bias, output_channels, dtype, @"Conv1d bias"))) return 0;
    return h3_gpu_conv_mps(gpu, dtype, output, input, weight, bias, batch,
        length, input_channels, output_channels, kernel, stride, padding,
        dilation, output_length, 0);
}

int h3_gpu_conv1d(h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t padding, uint32_t dilation) {
    return h3_gpu_conv1d_stride(opaque, output, input, weight, bias,
        batch, length, input_channels, output_channels, kernel, 1, padding,
        dilation);
}

int h3_gpu_conv_transpose1d(
                      h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t stride, uint32_t padding) {
    h3_gpu_dtype dtype = TENSOR(input).dtype;
    if (dtype != TENSOR(weight).dtype || dtype != TENSOR(output).dtype ||
        (bias && dtype != TENSOR(bias).dtype)) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!batch || !length || !input_channels || !output_channels || !kernel ||
        !stride || (uint64_t)(length - 1) * stride + kernel < 2 * padding)
        return 0;
    uint32_t output_length = (uint32_t)((uint64_t)(length - 1) * stride +
                                        kernel - 2 * padding);
    size_t input_count = (size_t)batch * length * input_channels;
    size_t weight_count = (size_t)input_channels * output_channels * kernel;
    size_t output_count = (size_t)batch * output_length * output_channels;
    if (!h3_gpu_require_dtype(gpu, input, input_count, dtype, @"ConvTranspose1d input") ||
        !h3_gpu_require_dtype(gpu, weight, weight_count, dtype, @"ConvTranspose1d weight") ||
        !h3_gpu_require_dtype(gpu, output, output_count, dtype, @"ConvTranspose1d output") ||
        (bias && !h3_gpu_require_dtype(gpu, bias, output_channels, dtype, @"ConvTranspose1d bias"))) return 0;
    return h3_gpu_conv_mps(gpu, dtype, output, input, weight, bias, batch,
        length, input_channels, output_channels, kernel, stride, padding, 1,
        output_length, 1);
}

int h3_gpu_weight_norm(h3_gpu *opaque, h3_gpu_tensor *output,
                       const h3_gpu_tensor *vector,
                       const h3_gpu_tensor *magnitude,
                       uint32_t outer, uint32_t inner) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(vector).dtype || dtype != TENSOR(magnitude).dtype)
        return 0;
    H3GPU *gpu = GPU(opaque);
    size_t count = (size_t)outer * inner;
    if (!outer || !inner ||
        !h3_gpu_require_dtype(gpu, vector, count, dtype, @"weight-norm vector") ||
        !h3_gpu_require_dtype(gpu, magnitude, outer, dtype, @"weight-norm magnitude") ||
        !h3_gpu_require_dtype(gpu, output, count, dtype, @"weight-norm output")) return 0;
    weight_norm_args args = {outer, inner};
    NSString *name = [NSString stringWithFormat:@"h3_weight_norm_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_1d(gpu, name, outer,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(vector).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(magnitude).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:2];
            [encoder setBytes:&args length:sizeof(args) atIndex:3];
        });
}

int h3_gpu_add_scaled(h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *left,
                      const h3_gpu_tensor *right, float left_scale,
                      float right_scale, uint32_t elements) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(left).dtype || dtype != TENSOR(right).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_dtype(gpu, left, elements, dtype, @"scaled-add left") ||
        !h3_gpu_require_dtype(gpu, right, elements, dtype, @"scaled-add right") ||
        !h3_gpu_require_dtype(gpu, output, elements, dtype, @"scaled-add output")) return 0;
    add_scaled_args args = {elements, left_scale, right_scale};
    NSString *name = [NSString stringWithFormat:@"h3_add_scaled_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_1d(gpu, name, elements,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(left).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(right).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:2];
            [encoder setBytes:&args length:sizeof(args) atIndex:3];
        });
}

int h3_gpu_alias_free_snake(
                          h3_gpu *opaque, h3_gpu_tensor *output,
                          const h3_gpu_tensor *input,
                          const h3_gpu_tensor *alpha_log,
                          const h3_gpu_tensor *beta_log,
                          const h3_gpu_tensor *upsample_filter,
                          const h3_gpu_tensor *downsample_filter,
                          uint32_t batch, uint32_t length,
                          uint32_t channels) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(input).dtype || dtype != TENSOR(alpha_log).dtype ||
        dtype != TENSOR(beta_log).dtype ||
        dtype != TENSOR(upsample_filter).dtype ||
        dtype != TENSOR(downsample_filter).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t count = (size_t)batch * length * channels;
    if (!batch || !length || !channels ||
        !h3_gpu_require_dtype(gpu, input, count, dtype, @"Snake input") ||
        !h3_gpu_require_dtype(gpu, output, count, dtype, @"Snake output") ||
        !h3_gpu_require_dtype(gpu, alpha_log, channels, dtype, @"Snake alpha") ||
        !h3_gpu_require_dtype(gpu, beta_log, channels, dtype, @"Snake beta") ||
        !h3_gpu_require_dtype(gpu, upsample_filter, 12, dtype, @"Snake upsample filter") ||
        !h3_gpu_require_dtype(gpu, downsample_filter, 12, dtype, @"Snake downsample filter")) return 0;
    audio_activation_args args = {batch, length, channels};
    NSString *name = [NSString stringWithFormat:@"h3_alias_free_snake_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_3d(gpu, name,
        MTLSizeMake(channels, length, batch),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(alpha_log).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(beta_log).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(upsample_filter).buffer offset:0 atIndex:3];
            [encoder setBuffer:TENSOR(downsample_filter).buffer offset:0 atIndex:4];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:5];
            [encoder setBytes:&args length:sizeof(args) atIndex:6];
        });
}

int h3_gpu_snake1d(h3_gpu *opaque, h3_gpu_tensor *output,
                   const h3_gpu_tensor *input,
                   const h3_gpu_tensor *alpha, uint32_t batch,
                   uint32_t length, uint32_t channels) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(input).dtype || dtype != TENSOR(alpha).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t count = (size_t)batch * length * channels;
    if (!batch || !length || !channels || count > UINT32_MAX ||
        !h3_gpu_require_dtype(gpu, input, count, dtype, @"Snake1d input") ||
        !h3_gpu_require_dtype(gpu, alpha, channels, dtype, @"Snake1d alpha") ||
        !h3_gpu_require_dtype(gpu, output, count, dtype, @"Snake1d output")) return 0;
    audio_activation_args args = {batch, length, channels};
    NSString *name = [NSString stringWithFormat:@"h3_snake1d_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_1d(gpu, name, (uint32_t)count,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(alpha).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:2];
            [encoder setBytes:&args length:sizeof(args) atIndex:3];
        });
}

int h3_gpu_audio_qkv_split(h3_gpu *opaque,
                       h3_gpu_tensor *query, h3_gpu_tensor *key,
                       h3_gpu_tensor *value, const h3_gpu_tensor *qkv,
                       const h3_gpu_tensor *q_bias,
                       const h3_gpu_tensor *k_bias,
                       const h3_gpu_tensor *v_bias, uint32_t batch,
                       uint32_t length, uint32_t heads,
                       uint32_t head_dim) {
    h3_gpu_dtype dtype = TENSOR(qkv).dtype;
    if (dtype != TENSOR(query).dtype || dtype != TENSOR(key).dtype ||
        dtype != TENSOR(value).dtype || dtype != TENSOR(q_bias).dtype ||
        dtype != TENSOR(k_bias).dtype || dtype != TENSOR(v_bias).dtype)
        return 0;
    H3GPU *gpu = GPU(opaque);
    size_t width = (size_t)heads * head_dim;
    size_t count = (size_t)batch * length * width;
    if (!batch || !length || !heads || !head_dim || count > UINT32_MAX ||
        !h3_gpu_require_dtype(gpu, qkv, count * 3, dtype, @"audio QKV") ||
        !h3_gpu_require_dtype(gpu, q_bias, width, dtype, @"audio Q bias") ||
        !h3_gpu_require_dtype(gpu, k_bias, width, dtype, @"audio K bias") ||
        !h3_gpu_require_dtype(gpu, v_bias, width, dtype, @"audio V bias") ||
        !h3_gpu_require_dtype(gpu, query, count, dtype, @"audio query") ||
        !h3_gpu_require_dtype(gpu, key, count, dtype, @"audio key") ||
        !h3_gpu_require_dtype(gpu, value, count, dtype, @"audio value")) return 0;
    audio_qkv_args args = {batch, length, heads, head_dim};
    NSString *name = [NSString stringWithFormat:@"h3_audio_qkv_split_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_1d(gpu, name,
        (uint32_t)count, ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(qkv).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(q_bias).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(k_bias).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(v_bias).buffer offset:0 atIndex:3];
            [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:4];
            [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:5];
            [encoder setBuffer:TENSOR(value).buffer offset:0 atIndex:6];
            [encoder setBytes:&args length:sizeof(args) atIndex:7];
        });
}

int h3_gpu_audio_attention_pool(h3_gpu *opaque,
                       h3_gpu_tensor *output,
                       const h3_gpu_tensor *attended, uint32_t batch,
                       uint32_t length, uint32_t heads,
                       uint32_t head_dim, uint32_t output_dim) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(attended).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t input_count = (size_t)batch * length * heads * head_dim;
    size_t output_count = (size_t)batch * length * output_dim;
    if (!batch || !length || !heads || !head_dim || !output_dim ||
        head_dim % output_dim || output_count > UINT32_MAX ||
        !h3_gpu_require_dtype(gpu, attended, input_count, dtype, @"audio attended values") ||
        !h3_gpu_require_dtype(gpu, output, output_count, dtype, @"audio pooled values")) return 0;
    audio_pool_args args = {batch, length, heads, head_dim, output_dim};
    NSString *name = [NSString stringWithFormat:@"h3_audio_attention_pool_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_1d(gpu, name,
        (uint32_t)output_count, ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(attended).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&args length:sizeof(args) atIndex:2];
        });
}

int h3_gpu_geglu(h3_gpu *opaque, h3_gpu_tensor *output,
                 const h3_gpu_tensor *gate,
                 const h3_gpu_tensor *linear, uint32_t elements) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(gate).dtype || dtype != TENSOR(linear).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_dtype(gpu, gate, elements, dtype, @"GeGLU gate") ||
        !h3_gpu_require_dtype(gpu, linear, elements, dtype, @"GeGLU linear") ||
        !h3_gpu_require_dtype(gpu, output, elements, dtype, @"GeGLU output")) return 0;
    NSString *name = [NSString stringWithFormat:@"h3_geglu_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_1d(gpu, name, elements,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(gate).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(linear).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:2];
            [encoder setBytes:&elements length:sizeof(elements) atIndex:3];
        });
}

int h3_gpu_clip(h3_gpu *opaque, h3_gpu_tensor *output,
                const h3_gpu_tensor *input, uint32_t elements,
                float minimum, float maximum) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(input).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!(minimum <= maximum) ||
        !h3_gpu_require_dtype(gpu, input, elements, dtype, @"clip input") ||
        !h3_gpu_require_dtype(gpu, output, elements, dtype, @"clip output")) return 0;
    clip_args args = {elements, minimum, maximum};
    NSString *name = [NSString stringWithFormat:@"h3_clip_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_1d(gpu, name, elements,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&args length:sizeof(args) atIndex:2];
        });
}

int h3_gpu_vae_encoder_pad(
                    h3_gpu *opaque, h3_gpu_tensor *output,
                    const h3_gpu_tensor *input, uint32_t batch,
                    uint32_t depth, uint32_t height, uint32_t width,
                    uint32_t channels, uint32_t depth_front,
                    uint32_t height_before, uint32_t height_after,
                    uint32_t width_before, uint32_t width_after) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(input).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!batch || !depth || height < 2 || width < 2 || !channels ||
        height_before >= height || height_after >= height ||
        width_before >= width || width_after >= width) return 0;
    uint32_t output_depth = depth + depth_front;
    uint32_t output_height = height + height_before + height_after;
    uint32_t output_width = width + width_before + width_after;
    size_t input_count = (size_t)batch * depth * height * width * channels;
    size_t output_count = (size_t)batch * output_depth * output_height *
                          output_width * channels;
    if (!h3_gpu_require_dtype(gpu, input, input_count, dtype, @"VAE encoder pad input") ||
        !h3_gpu_require_dtype(gpu, output, output_count, dtype, @"VAE encoder pad output")) return 0;
    vae_encoder_pad_args args = {
        batch, depth, height, width, channels, depth_front,
        height_before, height_after, width_before, width_after
    };
    NSString *name = [NSString stringWithFormat:@"h3_vae_encoder_pad_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_3d(gpu, name,
        MTLSizeMake(channels, output_width,
                    (NSUInteger)batch * output_depth * output_height),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&args length:sizeof(args) atIndex:2];
        });
}

int h3_gpu_vae_encoder_group_norm_silu(
                      h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t channels, uint32_t groups, float epsilon) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(input).dtype || dtype != TENSOR(weight).dtype ||
        dtype != TENSOR(bias).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t count = (size_t)batch * depth * height * width * channels;
    if (!batch || !depth || !height || !width || !channels || !groups ||
        channels % groups || !(epsilon > 0.0f) ||
        !h3_gpu_require_dtype(gpu, input, count, dtype, @"VAE encoder norm input") ||
        !h3_gpu_require_dtype(gpu, weight, channels, dtype, @"VAE encoder norm weight") ||
        !h3_gpu_require_dtype(gpu, bias, channels, dtype, @"VAE encoder norm bias") ||
        !h3_gpu_require_dtype(gpu, output, count, dtype, @"VAE encoder norm output")) return 0;
    vae_encoder_norm_args args = {
        batch, depth, height, width, channels, groups, epsilon
    };
    uint64_t rows = (uint64_t)batch * depth * groups;
    if (rows > UINT32_MAX) return 0;
    NSString *name = [NSString
        stringWithFormat:@"h3_vae_encoder_group_norm_silu_%@",
                         gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_rows(
        gpu, name, (uint32_t)rows,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(bias).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
}

static int h3_gpu_fc1_swiglu_nax_bf16(h3_gpu *opaque, h3_gpu_tensor *output,
                                      const h3_gpu_tensor *input,
                                      const h3_gpu_tensor *weight,
                                      uint32_t rows, uint32_t input_dim,
                                      uint32_t hidden_dim) {
    H3GPU *gpu = GPU(opaque);
    if (!gpu.tensorOpsEnabled ||
        (gpu.tensorOpsMode != 5 && !h3_gpu_has_int8_mlp(opaque)) ||
        !h3_gpu_require_dtype(gpu, input, (size_t)rows * input_dim, H3_GPU_BF16, @"NAX FC1 input") ||
        !h3_gpu_require_dtype(gpu, weight, (size_t)hidden_dim * 2 * input_dim, H3_GPU_BF16, @"NAX FC1 weight") ||
        !h3_gpu_require_dtype(gpu, output, (size_t)rows * hidden_dim, H3_GPU_BF16, @"NAX FC1 output") ||
        !rows || (input_dim % 32) || (hidden_dim % 64) ||
        !h3_gpu_require_command(gpu)) return 0;
    BOOL morton = getenv("H3_DISABLE_NAX_MORTON") == NULL &&
                  getenv("H3_DISABLE_NAX_MORTON_FC1") == NULL;
    uint32_t row_tiles = (rows + 127) / 128;
    uint32_t column_tiles = (hidden_dim + 63) / 64;
    BOOL morton4 = morton && !(column_tiles % 4) &&
                   getenv("H3_DISABLE_NAX_MORTON4") == NULL &&
                   getenv("H3_DISABLE_NAX_MORTON4_FC1") == NULL;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(
        gpu, morton4 ? @"h3_fc1_swiglu_bf16_nax_r128_morton4" :
        morton ? @"h3_fc1_swiglu_bf16_nax_r128_morton" :
                 @"h3_fc1_swiglu_bf16_nax_r128");
    if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 128) {
        h3_gpu_set_error(gpu, @"device cannot dispatch fused M5 FC1/SwiGLU");
        return 0;
    }
    linear_args args = {rows, input_dim, hidden_dim, 0};
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:2];
        [encoder setBytes:&args length:sizeof(args) atIndex:3];
        [encoder setThreadgroupMemoryLength:128 * 64 * 2 * sizeof(uint16_t)
                                   atIndex:0];
        if (morton4) {
            [encoder dispatchThreadgroups:
                MTLSizeMake((NSUInteger)row_tiles * column_tiles, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (morton) {
            uint32_t row_codes = 1, column_codes = 1;
            while (row_codes < row_tiles) row_codes <<= 1;
            while (column_codes < column_tiles) column_codes <<= 1;
            [encoder dispatchThreadgroups:
                MTLSizeMake((NSUInteger)row_codes * column_codes, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [encoder dispatchThreadgroups:
                MTLSizeMake(row_tiles, column_tiles, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_mlp_nax_bf16(h3_gpu *opaque, h3_gpu_tensor *output,
                        h3_gpu_tensor *activated,
                        const h3_gpu_tensor *input,
                        const h3_gpu_tensor *fc1_weight,
                        const h3_gpu_tensor *fc2_weight, uint32_t rows,
                        uint32_t input_dim, uint32_t hidden_dim,
                        uint32_t output_dim) {
    H3GPU *gpu = GPU(opaque);
    if (!gpu.tensorOpsEnabled || gpu.tensorOpsMode != 5 || rows < 128 ||
        (hidden_dim % 32) || (output_dim % 64) ||
        !h3_gpu_require_dtype(gpu, fc2_weight, (size_t)output_dim * hidden_dim, H3_GPU_BF16, @"NAX FC2 weight") ||
        !h3_gpu_require_dtype(gpu, output, (size_t)rows * output_dim, H3_GPU_BF16, @"NAX FC2 output") ||
        !h3_gpu_fc1_swiglu_nax_bf16(opaque, activated, input, fc1_weight,
                                     rows, input_dim, hidden_dim)) return 0;
    BOOL morton = getenv("H3_DISABLE_NAX_MORTON") == NULL &&
                  getenv("H3_DISABLE_NAX_MORTON_FC2") == NULL;
    uint32_t row_tiles = (rows + 127) / 128;
    uint32_t column_tiles = (output_dim + 63) / 64;
    BOOL morton4 = morton && !(column_tiles % 4) &&
                   getenv("H3_DISABLE_NAX_MORTON4") == NULL &&
                   getenv("H3_DISABLE_NAX_MORTON4_FC2") == NULL;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(
        gpu, morton4 ? @"h3_linear_bf16_nax_r128_morton4" :
        morton ? @"h3_linear_bf16_nax_r128_morton" :
                 @"h3_linear_bf16_nax_r128");
    if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 128) {
        h3_gpu_set_error(gpu, @"device cannot dispatch M5 BF16 TensorOps FC2");
        return 0;
    }
    linear_args args = {rows, hidden_dim, output_dim, 0};
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(activated).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(fc2_weight).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
        [encoder setBytes:&args length:sizeof(args) atIndex:4];
        if (morton4) {
            [encoder dispatchThreadgroups:
                MTLSizeMake((NSUInteger)row_tiles * column_tiles, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (morton) {
            uint32_t row_codes = 1, column_codes = 1;
            while (row_codes < row_tiles) row_codes <<= 1;
            while (column_codes < column_tiles) column_codes <<= 1;
            [encoder dispatchThreadgroups:
                MTLSizeMake((NSUInteger)row_codes * column_codes, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [encoder dispatchThreadgroups:
                MTLSizeMake(row_tiles, column_tiles, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

static int h3_gpu_quantize_bf16_int8_rows(
                        h3_gpu *opaque, h3_gpu_tensor *output,
                        h3_gpu_tensor *scales,
                        const h3_gpu_tensor *input, uint32_t rows,
                        uint32_t dispatch_rows, uint32_t columns,
                        float clip, NSString *label) {
    H3GPU *gpu = GPU(opaque);
    if (!gpu.tensorOpsEnabled || !rows || dispatch_rows < rows || !columns ||
        !h3_gpu_require_dtype(gpu, input, (size_t)rows * columns, H3_GPU_BF16, label) ||
        !h3_gpu_require_dtype(gpu, output, (size_t)dispatch_rows * columns, H3_GPU_I8, @"int8 quantized output") ||
        !h3_gpu_require_dtype(gpu, scales, dispatch_rows, H3_GPU_F32, @"int8 quantization scales") ||
        !h3_gpu_require_command(gpu)) return 0;
    BOOL vector_quantizer =
        [label isEqualToString:@"int8 MLP FC2 input"] ||
        getenv("H3_INT8_VECTOR_QUANT");
    NSString *kernel = vector_quantizer ?
        @"h3_quantize_bf16_int8_rows" :
        @"h3_quantize_bf16_int8_rows_scalar";
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, kernel);
    if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 256) {
        h3_gpu_set_error(gpu, @"device cannot dispatch M5 int8 quantizer");
        return 0;
    }
    int8_quant_args args = {rows, columns, clip};
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(scales).buffer offset:0 atIndex:2];
        [encoder setBytes:&args length:sizeof(args) atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake(dispatch_rows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

static int h3_gpu_quantize_bf16_int8_head_major_rows(
                        h3_gpu *opaque, h3_gpu_tensor *output,
                        h3_gpu_tensor *scales,
                        const h3_gpu_tensor *input, uint32_t rows,
                        uint32_t padded_rows, uint32_t heads,
                        uint32_t head_dim) {
    H3GPU *gpu = GPU(opaque);
    size_t columns = (size_t)heads * head_dim;
    if (!gpu.tensorOpsEnabled || !rows || padded_rows < rows ||
        heads != 56 || head_dim != 128 ||
        !h3_gpu_require_dtype(gpu, input, (size_t)rows * columns, H3_GPU_BF16, @"head-major int8 linear input") ||
        !h3_gpu_require_dtype(gpu, output, (size_t)padded_rows * columns, H3_GPU_I8, @"head-major int8 quantized output") ||
        !h3_gpu_require_dtype(gpu, scales, padded_rows, H3_GPU_F32, @"head-major int8 quantization scales") ||
        !h3_gpu_require_command(gpu)) return 0;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(
        gpu, @"h3_quantize_bf16_int8_head_major_to_rows_cached");
    if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 256) {
        h3_gpu_set_error(
            gpu, @"device cannot dispatch M5 head-major int8 quantizer");
        return 0;
    }
    int8_head_major_quant_args args = {
        rows, padded_rows, heads, head_dim, 1.0f
    };
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(scales).buffer offset:0 atIndex:2];
        [encoder setBytes:&args length:sizeof(args) atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake(padded_rows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

static int h3_gpu_quantize_bf16_int8_groups(
                        h3_gpu *opaque, h3_gpu_tensor *output,
                        h3_gpu_tensor *scales,
                        const h3_gpu_tensor *input, uint32_t rows,
                        uint32_t dispatch_rows, uint32_t columns,
                        uint32_t group_size,
                        int use_slower_grouped_quantizer) {
    H3GPU *gpu = GPU(opaque);
    if (!group_size || (group_size % 4)) return 0;
    uint32_t groups = (columns + group_size - 1) / group_size;
    if (!gpu.tensorOpsEnabled || !rows || dispatch_rows < rows || !columns ||
        (columns % group_size) ||
        !h3_gpu_require_dtype(gpu, input, (size_t)rows * columns, H3_GPU_BF16, @"grouped int8 input") ||
        !h3_gpu_require_dtype(gpu, output, (size_t)dispatch_rows * columns, H3_GPU_I8, @"grouped int8 output") ||
        !h3_gpu_require_dtype(gpu, scales, (size_t)dispatch_rows * groups, H3_GPU_F32, @"grouped int8 scales") ||
        !h3_gpu_require_command(gpu)) return 0;
    BOOL scalar128 = !use_slower_grouped_quantizer && rows <= 2048;
    const char *quantizer_override = getenv("H3_INT8_GROUP_QUANT_128");
    if (quantizer_override)
        scalar128 = *quantizer_override && strcmp(quantizer_override, "0");
    BOOL cached128 = scalar128 && group_size == 1024;
    const char *cache_override = getenv("H3_INT8_GROUP_QUANT_128_CACHE");
    if (cache_override)
        cached128 = cached128 && *cache_override &&
            strcmp(cache_override, "0");
    NSString *kernel = getenv("H3_INT8_VECTOR_QUANT") ?
        @"h3_quantize_bf16_int8_groups" : cached128 ?
        @"h3_quantize_bf16_int8_groups_scalar128_cached" : scalar128 ?
        @"h3_quantize_bf16_int8_groups_scalar128" :
        @"h3_quantize_bf16_int8_groups_scalar";
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, kernel);
    NSUInteger threads = scalar128 ? 128u : 256u;
    if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < threads) {
        h3_gpu_set_error(gpu,
                         @"device cannot dispatch grouped M5 int8 quantizer");
        return 0;
    }
    int8_group_quant_args args = {
        rows, columns, group_size, groups
    };
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(scales).buffer offset:0 atIndex:2];
        [encoder setBytes:&args length:sizeof(args) atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake(dispatch_rows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_quantize_weight_int8(h3_gpu *opaque, h3_gpu_tensor *output,
                                h3_gpu_tensor *scales,
                                const h3_gpu_tensor *input, uint32_t rows,
                                uint32_t columns) {
    return h3_gpu_quantize_bf16_int8_rows(
        opaque, output, scales, input, rows, rows, columns,
        1.0f, @"BF16 weight to quantize");
}

static int h3_gpu_linear_int8_bf16_layout(
                            h3_gpu *opaque, h3_gpu_tensor *output,
                            h3_gpu_tensor *quantized_input,
                            h3_gpu_tensor *input_scales,
                            const h3_gpu_tensor *input,
                            const h3_gpu_tensor *weight,
                            const h3_gpu_tensor *weight_scales,
                            uint32_t rows, uint32_t input_dim,
                            uint32_t output_dim,
                            int use_slower_uncached_int8_scales,
                            BOOL headMajorInput, uint32_t heads,
                            uint32_t headDim) {
    H3GPU *gpu = GPU(opaque);
    uint32_t padded_rows = (rows + 127u) & ~127u;
    if (!gpu.tensorOpsEnabled || rows < 128 || input_dim % 128 ||
        output_dim % 128 ||
        !h3_gpu_require_dtype(gpu, weight, (size_t)output_dim * input_dim, H3_GPU_I8, @"int8 linear weight") ||
        !h3_gpu_require_dtype(gpu, weight_scales, output_dim, H3_GPU_F32, @"int8 linear weight scales") ||
        !h3_gpu_require_dtype(gpu, output, (size_t)rows * output_dim, H3_GPU_BF16, @"int8 linear output") ||
        !h3_gpu_require_command(gpu)) return 0;
    if (headMajorInput) {
        if (use_slower_uncached_int8_scales || heads * headDim != input_dim ||
            !h3_gpu_quantize_bf16_int8_head_major_rows(
                opaque, quantized_input, input_scales, input, rows,
                padded_rows, heads, headDim)) return 0;
    } else if (!h3_gpu_quantize_bf16_int8_rows(
                   opaque, quantized_input, input_scales, input, rows,
                   padded_rows, input_dim, 1.0f,
                   @"int8 linear input")) return 0;
    BOOL local_scales = !use_slower_uncached_int8_scales &&
        getenv("H3_DISABLE_INT8_LOCAL_SCALES") == NULL;
    BOOL known_linear = local_scales && rows <= 2048 && input_dim == 7168 &&
        output_dim == 5376 &&
        getenv("H3_DISABLE_INT8_LINEAR_KNOWN") == NULL;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(
        gpu, known_linear ? @"h3_linear_int8_local_scales_nax_r128_k7168" :
             local_scales ? @"h3_linear_int8_local_scales_nax_r128" :
                            @"h3_linear_int8_nax_r128");
    if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 256) {
        h3_gpu_set_error(gpu, @"int8 M5 linear projection is unavailable");
        return 0;
    }
    linear_args args = {rows, input_dim, output_dim, 0};
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(quantized_input).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(input_scales).buffer offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(weight_scales).buffer offset:0 atIndex:3];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:4];
        [encoder setBytes:&args length:sizeof(args) atIndex:5];
        NSUInteger groups = (NSUInteger)(padded_rows / 128u) *
                            (output_dim / 128u);
        [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_linear_int8_bf16(h3_gpu *opaque, h3_gpu_tensor *output,
                            h3_gpu_tensor *quantized_input,
                            h3_gpu_tensor *input_scales,
                            const h3_gpu_tensor *input,
                            const h3_gpu_tensor *weight,
                            const h3_gpu_tensor *weight_scales,
                            uint32_t rows, uint32_t input_dim,
                            uint32_t output_dim,
                            int use_slower_uncached_int8_scales) {
    return h3_gpu_linear_int8_bf16_layout(
        opaque, output, quantized_input, input_scales, input, weight,
        weight_scales, rows, input_dim, output_dim,
        use_slower_uncached_int8_scales, NO, 0, 0);
}

int h3_gpu_linear_int8_head_major_bf16(
                            h3_gpu *opaque, h3_gpu_tensor *output,
                            h3_gpu_tensor *quantized_input,
                            h3_gpu_tensor *input_scales,
                            const h3_gpu_tensor *input,
                            const h3_gpu_tensor *weight,
                            const h3_gpu_tensor *weight_scales,
                            uint32_t rows, uint32_t heads,
                            uint32_t head_dim, uint32_t output_dim) {
    return h3_gpu_linear_int8_bf16_layout(
        opaque, output, quantized_input, input_scales, input, weight,
        weight_scales, rows, heads * head_dim, output_dim, 0, YES, heads,
        head_dim);
}

int h3_gpu_mlp_int8_bf16(h3_gpu *opaque, h3_gpu_tensor *output,
                         h3_gpu_tensor *activated,
                         h3_gpu_tensor *quantized_activation,
                         h3_gpu_tensor *activation_scales,
                         const h3_gpu_tensor *input,
                         const h3_gpu_tensor *fc1_weight,
                         const h3_gpu_tensor *fc1_scales,
                         const h3_gpu_tensor *fc2_weight,
                         const h3_gpu_tensor *fc2_scales,
                         const h3_gpu_tensor *fc1_bf16,
                         const h3_gpu_tensor *fc2_bf16, uint32_t rows,
                         uint32_t input_dim, uint32_t hidden_dim,
                         uint32_t output_dim,
                         int use_slower_grouped_quantizer,
                         int use_slower_dynamic_fc1_k,
                         int use_int8_row_fc2,
                         int input_is_quantized) {
    H3GPU *gpu = GPU(opaque);
    uint32_t padded_rows = (rows + 127u) & ~127u;
    uint32_t fc2_scale_groups = hidden_dim / 1024u;
    size_t activation_capacity = (size_t)padded_rows *
        MAX(input_dim, hidden_dim);
    const char *stage = getenv("H3_INT8_MLP_STAGE");
    BOOL int8_fc1 = !stage || (strcmp(stage, "fc2") &&
                               strcmp(stage, "bf16"));
    BOOL int8_fc2 = !stage || (strcmp(stage, "fc1") &&
                               strcmp(stage, "bf16"));
    if (!gpu.tensorOpsEnabled || rows < 128 || rows > UINT32_MAX - 127u ||
        (input_dim % 128) || (hidden_dim % 128) || (output_dim % 128) ||
        !h3_gpu_require_dtype(gpu, quantized_activation, activation_capacity, H3_GPU_I8,
                                @"int8 MLP activation") ||
        !h3_gpu_require_dtype(gpu, activation_scales, (size_t)padded_rows * MAX(fc2_scale_groups, 1u), H3_GPU_F32,
                                @"int8 MLP activation scales") ||
        !h3_gpu_require_dtype(gpu, fc1_weight, (size_t)hidden_dim * 2 * input_dim, H3_GPU_I8,
                                @"int8 MLP FC1 weight") ||
        !h3_gpu_require_dtype(gpu, fc1_scales, (size_t)hidden_dim * 2, H3_GPU_F32,
                                @"int8 MLP FC1 scales") ||
        !h3_gpu_require_dtype(gpu, fc2_weight, (size_t)output_dim * hidden_dim, H3_GPU_I8,
                                @"int8 MLP FC2 weight") ||
        !h3_gpu_require_dtype(gpu, fc2_scales, output_dim, H3_GPU_F32,
                                @"int8 MLP FC2 scales") ||
        (!int8_fc1 && !h3_gpu_require_dtype(
            gpu, fc1_bf16, (size_t)hidden_dim * 2 * input_dim, H3_GPU_BF16,
                                @"diagnostic BF16 MLP FC1 weight")) ||
        (!int8_fc2 && !h3_gpu_require_dtype(
            gpu, fc2_bf16, (size_t)output_dim * hidden_dim, H3_GPU_BF16,
                                @"diagnostic BF16 MLP FC2 weight")) ||
        (!input_is_quantized &&
         !h3_gpu_require_dtype(gpu, input, (size_t)rows * input_dim, H3_GPU_BF16,
                                @"int8 MLP input")) ||
         !h3_gpu_require_dtype(gpu, activated, (size_t)rows * hidden_dim, H3_GPU_BF16,
                                @"int8 MLP activated") ||
         !h3_gpu_require_dtype(gpu, output, (size_t)rows * output_dim, H3_GPU_BF16,
                                @"int8 MLP output") ||
         !h3_gpu_require_command(gpu)) return 0;

    id<MTLComputePipelineState> fc1 = h3_gpu_pipeline(
        gpu, @"h3_fc1_swiglu_int8_nax_r128");
    id<MTLComputePipelineState> fc1_known = h3_gpu_pipeline(
        gpu, @"h3_fc1_swiglu_int8_nax_r128_k5376");
    id<MTLComputePipelineState> fc1_full = h3_gpu_pipeline(
        gpu, @"h3_fc1_swiglu_int8_nax_r128_full_k5376");
    id<MTLComputePipelineState> fc1_local = h3_gpu_pipeline(
        gpu, @"h3_fc1_swiglu_int8_local_nax_r128");
    id<MTLComputePipelineState> fc2 = h3_gpu_pipeline(
        gpu, @"h3_linear_int8_nax_r128");
    id<MTLComputePipelineState> fc2_full = h3_gpu_pipeline(
        gpu, @"h3_linear_int8_nax_r128_full_k14336");
    id<MTLComputePipelineState> fc2_full_n256 = h3_gpu_pipeline(
        gpu, @"h3_linear_int8_nax_r128x256_full_k14336");
    id<MTLComputePipelineState> fc2_grouped = h3_gpu_pipeline(
        gpu, @"h3_linear_int8_grouped_nax_r128x64");
    id<MTLComputePipelineState> fc2_grouped_local = h3_gpu_pipeline(
        gpu, @"h3_linear_int8_grouped_local_nax_r128x64");
    id<MTLComputePipelineState> fc2_grouped_local128 = h3_gpu_pipeline(
        gpu, @"h3_linear_int8_grouped_local_nax_r128x128");
    if (!fc1 || !fc1_known || !fc1_full || !fc1_local || !fc2 ||
        !fc2_full || !fc2_full_n256 ||
        fc1.maxTotalThreadsPerThreadgroup < 256 ||
        fc1_known.maxTotalThreadsPerThreadgroup < 256 ||
        fc1_full.maxTotalThreadsPerThreadgroup < 256 ||
        fc1_local.maxTotalThreadsPerThreadgroup < 256 ||
        fc2.maxTotalThreadsPerThreadgroup < 256 ||
        fc2_full.maxTotalThreadsPerThreadgroup < 256 ||
        fc2_full_n256.maxTotalThreadsPerThreadgroup < 512 || !fc2_grouped ||
        fc2_grouped.maxTotalThreadsPerThreadgroup < 128 ||
        !fc2_grouped_local ||
        fc2_grouped_local.maxTotalThreadsPerThreadgroup < 256 ||
        !fc2_grouped_local128 ||
        fc2_grouped_local128.maxTotalThreadsPerThreadgroup < 256) {
        h3_gpu_set_error(gpu, @"device cannot dispatch M5 int8 MLP");
        return 0;
    }
    float activation_clip = 1.0f;
    const char *clip_value = getenv("H3_INT8_ACTIVATION_CLIP");
    if (clip_value) {
        float parsed = strtof(clip_value, NULL);
        if (parsed >= 0.1f && parsed <= 1.0f) activation_clip = parsed;
    }
    BOOL grouped_fc2 = int8_fc2 && !use_int8_row_fc2;
    BOOL row_fc2_n256 = use_int8_row_fc2 && rows <= 2048;
    BOOL grouped_fc2_local = grouped_fc2 &&
        getenv("H3_INT8_GROUP_FC2_THREADGROUP") == NULL;
    BOOL grouped_fc2_local128 = grouped_fc2 &&
        getenv("H3_INT8_GROUP_FC2_LOCAL128") != NULL;
    BOOL int8_fc1_local = int8_fc1 &&
        getenv("H3_INT8_FC1_LOCAL") != NULL;
    BOOL int8_fc1_known = int8_fc1 && input_dim == 5376 &&
        !use_slower_dynamic_fc1_k;
    const char *known_override = getenv("H3_INT8_FC1_KNOWN");
    if (known_override)
        int8_fc1_known = int8_fc1 && input_dim == 5376 &&
            strcmp(known_override, "0") != 0;
    BOOL int8_fc1_full = int8_fc1_known &&
        getenv("H3_DISABLE_FC1_FULL_K") == NULL;
    uint32_t row_tiles = padded_rows / 128;
    if (input_is_quantized && !int8_fc1) {
        h3_gpu_set_error(gpu,
            @"prequantized MLP input requires the int8 FC1 path");
        return 0;
    }
    if (int8_fc1 && !input_is_quantized &&
        !h3_gpu_quantize_bf16_int8_rows(
            opaque, quantized_activation, activation_scales, input, rows,
            padded_rows, input_dim, activation_clip,
            @"int8 MLP input")) return 0;
    if (int8_fc1) @autoreleasepool {
        linear_args fc1_args = {rows, input_dim, hidden_dim, 0};
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:int8_fc1_local ? fc1_local :
            int8_fc1_full ? fc1_full :
            int8_fc1_known ? fc1_known : fc1];
        [encoder setBuffer:TENSOR(quantized_activation).buffer
                         offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(fc1_weight).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(activation_scales).buffer
                         offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(fc1_scales).buffer offset:0 atIndex:3];
        [encoder setBuffer:TENSOR(activated).buffer offset:0 atIndex:4];
        [encoder setBytes:&fc1_args length:sizeof(fc1_args) atIndex:5];
        [encoder dispatchThreadgroups:
            MTLSizeMake((NSUInteger)row_tiles * (hidden_dim / 128), 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
    } else if (!h3_gpu_fc1_swiglu_nax_bf16(
                   opaque, activated, input, fc1_bf16,
                   rows, input_dim, hidden_dim)) {
        return 0;
    }
    if (int8_fc1) {
        h3_gpu_stats stats = gpu.stats;
        stats.direct_dispatches++;
        gpu.stats = stats;
    }

    if (int8_fc2 && grouped_fc2 &&
        !h3_gpu_quantize_bf16_int8_groups(
            opaque, quantized_activation, activation_scales, activated, rows,
            padded_rows, hidden_dim, 1024,
            use_slower_grouped_quantizer)) return 0;
    if (int8_fc2 && !grouped_fc2 &&
        !h3_gpu_quantize_bf16_int8_rows(
            opaque, quantized_activation, activation_scales, activated, rows,
            padded_rows, hidden_dim, activation_clip,
            @"int8 MLP FC2 input")) return 0;
    if (int8_fc2) @autoreleasepool {
        linear_args fc2_args = {rows, hidden_dim, output_dim, 0};
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:grouped_fc2_local128 ?
            fc2_grouped_local128 : grouped_fc2_local ?
            fc2_grouped_local : grouped_fc2 ? fc2_grouped :
            row_fc2_n256 ? fc2_full_n256 :
            hidden_dim == 14336u && output_dim == 5376u ? fc2_full : fc2];
        [encoder setBuffer:TENSOR(quantized_activation).buffer
                         offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(fc2_weight).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(activation_scales).buffer
                         offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(fc2_scales).buffer offset:0 atIndex:3];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:4];
        [encoder setBytes:&fc2_args length:sizeof(fc2_args) atIndex:5];
        [encoder dispatchThreadgroups:
            MTLSizeMake((NSUInteger)row_tiles *
                        (output_dim /
                         (row_fc2_n256 ? 256u :
                          grouped_fc2 && !grouped_fc2_local128 ?
                          64u : 128u)), 1, 1)
                 threadsPerThreadgroup:
                    MTLSizeMake(row_fc2_n256 ? 512u :
                        grouped_fc2_local ? 256u :
                        grouped_fc2 ? 128u : 256u, 1, 1)];
        [encoder endEncoding];
    } else if (!h3_gpu_linear(
                   opaque, output, activated, fc2_bf16, NULL,
                   rows, hidden_dim, output_dim)) {
        return 0;
    }
    if (int8_fc2) {
        h3_gpu_stats stats = gpu.stats;
        stats.direct_dispatches++;
        gpu.stats = stats;
    }
    return 1;
}

int h3_gpu_gelu(h3_gpu *opaque, h3_gpu_tensor *output,
                const h3_gpu_tensor *input, uint32_t elements,
                int approximate) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(input).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_dtype(gpu, input, elements, dtype, @"GELU input") ||
        !h3_gpu_require_dtype(gpu, output, elements, dtype, @"GELU output")) return 0;
    gelu_bf16_args args = {elements, approximate ? 1u : 0u};
    NSString *name = [NSString stringWithFormat:@"h3_gelu_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_1d(gpu, name, elements,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&args length:sizeof(args) atIndex:2];
        });
}

int h3_gpu_vision_qkv_rope(
                     h3_gpu *opaque, h3_gpu_tensor *query,
                     h3_gpu_tensor *key, h3_gpu_tensor *value,
                     const h3_gpu_tensor *qkv,
                     const h3_gpu_tensor *rope_cos,
                     const h3_gpu_tensor *rope_sin, uint32_t sequence,
                     uint32_t heads, uint32_t head_dim,
                     uint32_t rope_half) {
    h3_gpu_dtype dtype = TENSOR(qkv).dtype;
    if (dtype != TENSOR(query).dtype || dtype != TENSOR(key).dtype ||
        dtype != TENSOR(value).dtype || dtype != TENSOR(rope_cos).dtype ||
        dtype != TENSOR(rope_sin).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t inner = (size_t)heads * head_dim;
    size_t count = (size_t)sequence * inner;
    size_t rope_count = (size_t)sequence * rope_half;
    if (!h3_gpu_require_dtype(gpu, qkv, count * 3, dtype, @"vision QKV") ||
        !h3_gpu_require_dtype(gpu, rope_cos, rope_count, dtype,
                              @"vision RoPE cosine") ||
        !h3_gpu_require_dtype(gpu, rope_sin, rope_count, dtype,
                              @"vision RoPE sine") ||
        !h3_gpu_require_dtype(gpu, query, count, dtype, @"vision query") ||
        !h3_gpu_require_dtype(gpu, key, count, dtype, @"vision key") ||
        !h3_gpu_require_dtype(gpu, value, count, dtype, @"vision value") ||
        rope_half * 2 != head_dim) return 0;
    qkv_args args = {sequence, heads, head_dim, rope_half, 0, 0.0f};
    NSString *name = [NSString stringWithFormat:@"h3_vision_qkv_rope_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_3d(gpu, name,
        MTLSizeMake(head_dim, heads, sequence),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(qkv).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(rope_cos).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(rope_sin).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:3];
            [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:4];
            [encoder setBuffer:TENSOR(value).buffer offset:0 atIndex:5];
            [encoder setBytes:&args length:sizeof(args) atIndex:6];
        });
}

int h3_gpu_adaln_linear_bf16(
                      h3_gpu *opaque, h3_gpu_tensor *output,
                      h3_gpu_tensor *inverse,
                      const h3_gpu_tensor *input, size_t input_offset,
                      const h3_gpu_tensor *norm_weight,
                      const h3_gpu_tensor *modulation,
                      const h3_gpu_tensor *row_map,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t rows,
                      uint32_t width, uint32_t output_dim, uint32_t slots,
                      uint32_t shift_slot, uint32_t scale_slot,
                      float epsilon) {
    H3GPU *gpu = GPU(opaque);
    size_t input_count = (size_t)rows * width;
    size_t weight_count = (size_t)output_dim * width;
    size_t output_count = (size_t)rows * output_dim;
    if (input_offset > SIZE_MAX - input_count ||
        input_offset > SIZE_MAX / sizeof(uint16_t)) {
        h3_gpu_set_error(gpu, @"fused final head input offset is out of range");
        return 0;
    }
    if (!h3_gpu_require_dtype(gpu, input, input_offset + input_count, H3_GPU_BF16,
                                @"fused final head input") ||
        !h3_gpu_require_dtype(gpu, inverse, rows, H3_GPU_F32,
                                @"fused final head inverse RMS") ||
        !h3_gpu_require_dtype(gpu, norm_weight, width, H3_GPU_BF16,
                                @"fused final head norm") ||
        !h3_gpu_require_dtype(gpu, modulation, 1, H3_GPU_BF16,
                                @"fused final head modulation") ||
        !h3_gpu_require_dtype(gpu, row_map, rows, H3_GPU_U32,
                                @"fused final head row map") ||
        !h3_gpu_require_dtype(gpu, weight, weight_count, H3_GPU_BF16,
                                @"fused final head weight") ||
        !h3_gpu_require_dtype(gpu, output, output_count, H3_GPU_BF16,
                                @"fused final head output") ||
        (bias && !h3_gpu_require_dtype(gpu, bias, output_dim, H3_GPU_BF16,
                                @"fused final head bias")) ||
        shift_slot >= slots || scale_slot >= slots) return 0;
    norm_args rms_args = {rows, width, epsilon};
    if (!h3_gpu_dispatch_rows(
            gpu, @"h3_rms_inverse_bf16", rows,
            ^(id<MTLComputeCommandEncoder> encoder) {
                [encoder setBuffer:TENSOR(input).buffer
                             offset:input_offset * sizeof(uint16_t) atIndex:0];
                [encoder setBuffer:TENSOR(inverse).buffer offset:0 atIndex:1];
                [encoder setBytes:&rms_args length:sizeof(rms_args) atIndex:2];
            })) return 0;
    typedef struct {
        uint32_t rows, width, output_dim, slots, shift_slot, scale_slot;
        uint32_t has_bias;
    } adaln_linear_args;
    adaln_linear_args args = {
        rows, width, output_dim, slots, shift_slot, scale_slot,
        bias ? 1u : 0u
    };
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(
        gpu, @"h3_adaln_linear_bf16");
    if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 256) {
        h3_gpu_set_error(gpu,
                         @"device cannot dispatch fused final BF16 head");
        return 0;
    }
    const h3_gpu_tensor *bias_buffer = bias ? bias : input;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(input).buffer
                     offset:input_offset * sizeof(uint16_t) atIndex:0];
        [encoder setBuffer:TENSOR(inverse).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(norm_weight).buffer offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(modulation).buffer offset:0 atIndex:3];
        [encoder setBuffer:TENSOR(row_map).buffer offset:0 atIndex:4];
        [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:5];
        [encoder setBuffer:TENSOR(bias_buffer).buffer offset:0 atIndex:6];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:7];
        [encoder setBytes:&args length:sizeof(args) atIndex:8];
        [encoder dispatchThreadgroups:
            MTLSizeMake((output_dim + 15) / 16, (rows + 15) / 16, 1)
                 threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_gate_adaln_bf16(
                     h3_gpu *opaque, h3_gpu_tensor *gated_residual,
                     h3_gpu_tensor *output,
                     const h3_gpu_tensor *residual,
                     const h3_gpu_tensor *branch,
                     const h3_gpu_tensor *norm_weight,
                     const h3_gpu_tensor *gate_modulation,
                     const h3_gpu_tensor *norm_modulation,
                     const h3_gpu_tensor *row_map, uint32_t rows,
                     uint32_t width, uint32_t slots, uint32_t gate_slot,
                     uint32_t shift_slot, uint32_t scale_slot,
                     float epsilon) {
    H3GPU *gpu = GPU(opaque);
    size_t elements = (size_t)rows * width;
    if (!rows || !width || width > 5376 || gate_slot >= slots ||
        shift_slot >= slots || scale_slot >= slots ||
        elements > UINT32_MAX ||
        !h3_gpu_require_dtype(gpu, residual, elements, H3_GPU_BF16,
                                @"fused gate AdaLN residual") ||
        !h3_gpu_require_dtype(gpu, branch, elements, H3_GPU_BF16,
                                @"fused gate AdaLN branch") ||
        !h3_gpu_require_dtype(gpu, norm_weight, width, H3_GPU_BF16,
                                @"fused gate AdaLN norm") ||
        !h3_gpu_require_dtype(gpu, gate_modulation, 1, H3_GPU_BF16,
                                @"fused gate AdaLN gate modulation") ||
        !h3_gpu_require_dtype(gpu, norm_modulation, 1, H3_GPU_BF16,
                                @"fused gate AdaLN norm modulation") ||
        !h3_gpu_require_dtype(gpu, row_map, rows, H3_GPU_U32,
                                @"fused gate AdaLN row map") ||
        !h3_gpu_require_dtype(gpu, gated_residual, elements, H3_GPU_BF16,
                                @"fused gate AdaLN gated residual") ||
        !h3_gpu_require_dtype(gpu, output, elements, H3_GPU_BF16,
                                @"fused gate AdaLN output") ||
        !h3_gpu_require_command(gpu)) return 0;
    typedef struct {
        uint32_t rows, width, slots, gate_slot, shift_slot, scale_slot;
        float epsilon;
    } gate_adaln_args;
    gate_adaln_args args = {
        rows, width, slots, gate_slot, shift_slot, scale_slot, epsilon
    };
    NSString *pipeline_name = getenv("H3_DISABLE_EXACT_SIMD_GATE_ADALN") ?
        @"h3_gate_adaln_bf16" : @"h3_gate_adaln_bf16_exact_simd";
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(
        gpu, pipeline_name);
    if (!pipeline) return 0;
    const NSUInteger threads = 256;
    if (pipeline.maxTotalThreadsPerThreadgroup < threads) {
        h3_gpu_set_error(gpu,
            @"fused gate AdaLN needs a 256-thread threadgroup");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(residual).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(branch).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(gate_modulation).buffer offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(row_map).buffer offset:0 atIndex:3];
        [encoder setBuffer:TENSOR(norm_weight).buffer offset:0 atIndex:4];
        [encoder setBuffer:TENSOR(norm_modulation).buffer offset:0 atIndex:5];
        [encoder setBuffer:TENSOR(gated_residual).buffer offset:0 atIndex:6];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:7];
        [encoder setBytes:&args length:sizeof(args) atIndex:8];
        [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_gate_adaln_quantize_int8(
                     h3_gpu *opaque, h3_gpu_tensor *gated_residual,
                     h3_gpu_tensor *quantized_output,
                     h3_gpu_tensor *quantized_scales,
                     const h3_gpu_tensor *residual,
                     const h3_gpu_tensor *branch,
                     const h3_gpu_tensor *norm_weight,
                     const h3_gpu_tensor *gate_modulation,
                     const h3_gpu_tensor *norm_modulation,
                     const h3_gpu_tensor *row_map, uint32_t rows,
                     uint32_t padded_rows, uint32_t width, uint32_t slots,
                     uint32_t gate_slot, uint32_t shift_slot,
                     uint32_t scale_slot, float epsilon) {
    H3GPU *gpu = GPU(opaque);
    size_t elements = (size_t)rows * width;
    size_t padded_elements = (size_t)padded_rows * width;
    if (!gpu.tensorOpsEnabled || !rows || padded_rows < rows || !width ||
        width > 5376 || gate_slot >= slots || shift_slot >= slots ||
        scale_slot >= slots || elements > UINT32_MAX ||
        !h3_gpu_require_dtype(gpu, residual, elements, H3_GPU_BF16,
                                @"fused int8 gate AdaLN residual") ||
        !h3_gpu_require_dtype(gpu, branch, elements, H3_GPU_BF16,
                                @"fused int8 gate AdaLN branch") ||
        !h3_gpu_require_dtype(gpu, norm_weight, width, H3_GPU_BF16,
                                @"fused int8 gate AdaLN norm") ||
        !h3_gpu_require_dtype(gpu, gate_modulation, 1, H3_GPU_BF16,
                                @"fused int8 gate modulation") ||
        !h3_gpu_require_dtype(gpu, norm_modulation, 1, H3_GPU_BF16,
                                @"fused int8 norm modulation") ||
        !h3_gpu_require_dtype(gpu, row_map, rows, H3_GPU_U32,
                                @"fused int8 gate AdaLN row map") ||
        !h3_gpu_require_dtype(gpu, gated_residual, elements, H3_GPU_BF16,
                                @"fused int8 gated residual") ||
        !h3_gpu_require_dtype(gpu, quantized_output, padded_elements, H3_GPU_I8,
                                @"fused int8 AdaLN output") ||
        !h3_gpu_require_dtype(gpu, quantized_scales, padded_rows, H3_GPU_F32,
                                @"fused int8 AdaLN scales") ||
        !h3_gpu_require_command(gpu)) return 0;
    typedef struct {
        uint32_t rows, width, slots, gate_slot, shift_slot, scale_slot;
        float epsilon;
    } gate_adaln_args;
    gate_adaln_args args = {
        rows, width, slots, gate_slot, shift_slot, scale_slot, epsilon
    };
    NSString *pipeline_name = width == 5376 &&
        getenv("H3_DISABLE_VECTOR_GATE_ADALN") == NULL ?
        @"h3_gate_adaln_quantize_int8" :
        @"h3_gate_adaln_quantize_int8_scalar";
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(
        gpu, pipeline_name);
    if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 256) {
        h3_gpu_set_error(gpu,
            @"fused M5 int8 gate AdaLN needs a 256-thread threadgroup");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(residual).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(branch).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(gate_modulation).buffer offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(row_map).buffer offset:0 atIndex:3];
        [encoder setBuffer:TENSOR(norm_weight).buffer offset:0 atIndex:4];
        [encoder setBuffer:TENSOR(norm_modulation).buffer offset:0 atIndex:5];
        [encoder setBuffer:TENSOR(gated_residual).buffer offset:0 atIndex:6];
        [encoder setBuffer:TENSOR(quantized_output).buffer offset:0 atIndex:7];
        [encoder setBuffer:TENSOR(quantized_scales).buffer offset:0 atIndex:8];
        [encoder setBytes:&args length:sizeof(args) atIndex:9];
        [encoder dispatchThreadgroups:MTLSizeMake(padded_rows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}



int h3_gpu_grouped_qkv_linear_rope_int8(
                                 h3_gpu *opaque,
                                 h3_gpu_tensor *query,
                                 h3_gpu_tensor *key,
                                 h3_gpu_tensor *value,
                                 h3_gpu_tensor *quantized_input,
                                 h3_gpu_tensor *input_scales,
                                 const h3_gpu_tensor *input,
                                 const h3_gpu_tensor *weight,
                                 const h3_gpu_tensor *weight_scales,
                                 const h3_gpu_tensor *q_norm,
                                 const h3_gpu_tensor *k_norm,
                                 const h3_gpu_tensor *rope_cos,
                                 const h3_gpu_tensor *rope_sin,
                                 uint32_t rows, uint32_t input_dim,
                                 uint32_t heads, uint32_t head_dim,
                                 uint32_t rope_half, float epsilon,
                                 int input_is_quantized,
                                 int use_slower_unfused_qkv_rope,
                                 int use_slower_scalar_qkv_rms,
                                 int use_slower_uncached_int8_scales) {
    H3GPU *gpu = GPU(opaque);
    gpu.headMajorSDPAInputs = NO;
    uint32_t inner = heads * head_dim;
    uint32_t padded_rows = (rows + 127u) & ~127u;
    size_t projected = (size_t)rows * inner;
    size_t rope_count = (size_t)rows * rope_half;
    if (!gpu.tensorOpsEnabled || rows < 128 || input_dim % 128 ||
        head_dim != 128 || heads % 4 || rope_half != 48 ||
        !h3_gpu_require_dtype(gpu, weight,
                           (size_t)inner * 3 * input_dim, H3_GPU_I8,
                           @"int8 QKV projection weight") ||
        !h3_gpu_require_dtype(gpu, weight_scales, inner * 3, H3_GPU_F32,
                            @"int8 QKV weight scales") ||
        !h3_gpu_require_dtype(gpu, quantized_input,
                           (size_t)padded_rows * input_dim, H3_GPU_I8,
                           @"int8 QKV input") ||
        !h3_gpu_require_dtype(gpu, input_scales, padded_rows, H3_GPU_F32,
                            @"int8 QKV input scales") ||
        (!input_is_quantized &&
         !h3_gpu_require_dtype(gpu, input, (size_t)rows * input_dim, H3_GPU_BF16,
                              @"BF16 QKV input")) ||
        !h3_gpu_require_dtype(gpu, q_norm, head_dim, H3_GPU_BF16, @"int8 Q norm") ||
        !h3_gpu_require_dtype(gpu, k_norm, head_dim, H3_GPU_BF16, @"int8 K norm") ||
        !h3_gpu_require_dtype(gpu, rope_cos, rope_count, H3_GPU_BF16,
                             @"int8 RoPE cosine") ||
        !h3_gpu_require_dtype(gpu, rope_sin, rope_count, H3_GPU_BF16,
                             @"int8 RoPE sine") ||
        !h3_gpu_require_dtype(gpu, query, projected, H3_GPU_BF16, @"int8 query") ||
        !h3_gpu_require_dtype(gpu, key, projected, H3_GPU_BF16, @"int8 key") ||
        !h3_gpu_require_dtype(gpu, value, projected, H3_GPU_BF16, @"int8 value") ||
        !h3_gpu_require_command(gpu)) return 0;
    if (!input_is_quantized && !h3_gpu_quantize_bf16_int8_rows(
            opaque, quantized_input, input_scales, input, rows, padded_rows,
            input_dim, 1.0f, @"int8 QKV input")) return 0;
    BOOL fused_rope = !use_slower_unfused_qkv_rope &&
        getenv("H3_DISABLE_FUSED_INT8_QKV_ROPE") == NULL;
    BOOL local_scales = fused_rope && rows > 2048 &&
        !use_slower_uncached_int8_scales &&
        getenv("H3_DISABLE_QKV_LOCAL_SCALES") == NULL;
    BOOL full_k = fused_rope && input_dim == 5376u &&
        getenv("H3_DISABLE_QKV_FULL_K") == NULL;
    id<MTLComputePipelineState> projection = h3_gpu_pipeline(
        gpu, local_scales && full_k ?
            @"h3_qkv_project_split_int8_rope_local_scales_nax_r128_k5376_morton4" :
            local_scales ?
            @"h3_qkv_project_split_int8_rope_local_scales_nax_r128_morton4" :
            full_k ?
            @"h3_qkv_project_split_int8_rope_nax_r128_k5376_morton4" :
            fused_rope ?
            @"h3_qkv_project_split_int8_rope_nax_r128_morton4" :
            @"h3_qkv_project_split_int8_nax_r128_morton4");
    id<MTLComputePipelineState> rope = fused_rope ? nil : h3_gpu_pipeline(
        gpu, @"h3_qk_rope_bf16_nax_inplace");
    if (!projection || projection.maxTotalThreadsPerThreadgroup < 256 ||
        (!fused_rope &&
         (!rope || rope.maxTotalThreadsPerThreadgroup < 128))) {
        h3_gpu_set_error(gpu, @"int8 M5 QKV projection is unavailable");
        return 0;
    }
    typedef struct {
        uint32_t rows, input_dim, heads, head_dim, rope_half, head_major;
        float epsilon;
    } qkv_project_rope_args;
    /* The historical layout field now carries fused-epilogue mode bits:
     * bit 1 selects ordered BF16x4 RMS loads, bit 2 packs norm/RoPE by four. */
    uint32_t rms_mode = 1u;
    if (fused_rope && rows <= 2048 && !use_slower_scalar_qkv_rms &&
        getenv("H3_DISABLE_VECTOR_QKV_RMS") == NULL)
        rms_mode |= 2u;
    if (fused_rope && getenv("H3_DISABLE_VECTOR_QKV_ROPE") == NULL)
        rms_mode |= 4u;
    qkv_project_rope_args args = {
        rows, input_dim, heads, head_dim, rope_half, rms_mode, epsilon
    };
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:projection];
        [encoder setBuffer:TENSOR(quantized_input).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(input_scales).buffer offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(weight_scales).buffer offset:0 atIndex:3];
        [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:4];
        [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:5];
        [encoder setBuffer:TENSOR(value).buffer offset:0 atIndex:6];
        if (fused_rope) {
            [encoder setBuffer:TENSOR(q_norm).buffer offset:0 atIndex:7];
            [encoder setBuffer:TENSOR(k_norm).buffer offset:0 atIndex:8];
            [encoder setBuffer:TENSOR(rope_cos).buffer offset:0 atIndex:9];
            [encoder setBuffer:TENSOR(rope_sin).buffer offset:0 atIndex:10];
            [encoder setBytes:&args length:sizeof(args) atIndex:11];
        } else {
            [encoder setBytes:&args length:sizeof(args) atIndex:7];
        }
        NSUInteger groups = (NSUInteger)(padded_rows / 128u) * heads * 3u;
        [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
        if (!fused_rope) {
            encoder = [gpu.command computeCommandEncoder];
            [encoder setComputePipelineState:rope];
            [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(q_norm).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(k_norm).buffer offset:0 atIndex:3];
            [encoder setBuffer:TENSOR(rope_cos).buffer offset:0 atIndex:4];
            [encoder setBuffer:TENSOR(rope_sin).buffer offset:0 atIndex:5];
            [encoder setBytes:&args length:sizeof(args) atIndex:6];
            [encoder dispatchThreadgroups:MTLSizeMake(heads / 4, rows, 1)
                     threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [encoder endEncoding];
        }
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches += fused_rope ? 1 : 2;
    gpu.stats = stats;
    gpu.headMajorSDPAInputs = YES;
    return 1;
}

int h3_gpu_embedding(h3_gpu *opaque, h3_gpu_tensor *output,
                     const h3_gpu_tensor *weight,
                     const h3_gpu_tensor *token_ids, uint32_t tokens,
                     uint32_t vocab_size, uint32_t width) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(weight).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_dtype(gpu, weight, (size_t)vocab_size * width, dtype, @"embedding weight") ||
        !h3_gpu_require_dtype(gpu, token_ids, tokens, H3_GPU_U32, @"token IDs") ||
        !h3_gpu_require_dtype(gpu, output, (size_t)tokens * width, dtype, @"embedding output")) return 0;
    embedding_args args = {tokens, vocab_size, width};
    NSString *name = [NSString stringWithFormat:@"h3_embedding_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_2d(gpu, name, width, tokens,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(token_ids).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:2];
            [encoder setBytes:&args length:sizeof(args) atIndex:3];
        });
}

int h3_gpu_head_rms_norm(h3_gpu *opaque, h3_gpu_tensor *tensor,
                         const h3_gpu_tensor *weight,
                         uint32_t sequence, uint32_t heads,
                         uint32_t head_dim, float epsilon) {
    h3_gpu_dtype dtype = TENSOR(tensor).dtype;
    if (dtype != TENSOR(weight).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t count = (size_t)sequence * heads * head_dim;
    if (!h3_gpu_require_dtype(gpu, tensor, count, dtype, @"head norm tensor") ||
        !h3_gpu_require_dtype(gpu, weight, head_dim, dtype, @"head norm weight")) return 0;
    head_norm_args args = {sequence, heads, head_dim, epsilon};
    NSString *name = [NSString stringWithFormat:@"h3_head_rms_norm_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_2d(gpu, name, sequence, heads,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(tensor).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBytes:&args length:sizeof(args) atIndex:2];
        });
}

int h3_gpu_rope_text(h3_gpu *opaque, h3_gpu_tensor *query,
                     h3_gpu_tensor *key,
                     const h3_gpu_tensor *rope_cos_f32,
                     const h3_gpu_tensor *rope_sin_f32,
                     uint32_t sequence, uint32_t query_heads,
                     uint32_t kv_heads, uint32_t head_dim) {
    h3_gpu_dtype dtype = TENSOR(query).dtype;
    if (dtype != TENSOR(key).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t query_count = (size_t)sequence * query_heads * head_dim;
    size_t key_count = (size_t)sequence * kv_heads * head_dim;
    size_t rope_count = (size_t)sequence * (head_dim / 2);
    /* RoPE tables stay f32 regardless of the query/key dtype. */
    if (head_dim % 2 || !kv_heads || query_heads % kv_heads ||
        !h3_gpu_require_dtype(gpu, query, query_count, dtype, @"RoPE query") ||
        !h3_gpu_require_dtype(gpu, key, key_count, dtype, @"RoPE key") ||
        !h3_gpu_require_dtype(gpu, rope_cos_f32, rope_count, H3_GPU_F32, @"RoPE cosine") ||
        !h3_gpu_require_dtype(gpu, rope_sin_f32, rope_count, H3_GPU_F32, @"RoPE sine")) return 0;
    text_rope_inplace_args args = {sequence, query_heads, kv_heads, head_dim};
    uint32_t maximum_heads = query_heads > kv_heads ? query_heads : kv_heads;
    NSString *name = [NSString stringWithFormat:@"h3_rope_text_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_2d(gpu, name, sequence, maximum_heads,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(rope_cos_f32).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(rope_sin_f32).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
}

static H3GQA *h3_gpu_gqa_graph(H3GPU *gpu, uint32_t sequence,
                               uint32_t query_heads, uint32_t kv_heads,
                               uint32_t head_dim, float scale) {
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat:@"%u:%u:%u:%u:%.9g",
                         sequence, query_heads, kv_heads, head_dim, scale];
        H3GQA *cached = gpu.gqaCache[key];
        if (cached) return cached;
        if (!kv_heads || query_heads % kv_heads) return nil;
        MPSGraph *graph = [[MPSGraph alloc] init];
        MPSShape *query_shape = @[@1, @(sequence), @(query_heads), @(head_dim)];
        MPSShape *kv_shape = @[@1, @(sequence), @(kv_heads), @(head_dim)];
        MPSGraphTensor *query = [graph placeholderWithShape:query_shape
                                                   dataType:MPSDataTypeBFloat16
                                                       name:nil];
        MPSGraphTensor *key_tensor = [graph placeholderWithShape:kv_shape
                                                         dataType:MPSDataTypeBFloat16
                                                             name:nil];
        MPSGraphTensor *value = [graph placeholderWithShape:kv_shape
                                                   dataType:MPSDataTypeBFloat16
                                                       name:nil];
        MPSGraphTensor *qt = [graph transposeTensor:query dimension:1
                                      withDimension:2 name:nil];
        MPSGraphTensor *kt = [graph transposeTensor:key_tensor dimension:1
                                      withDimension:2 name:nil];
        MPSGraphTensor *vt = [graph transposeTensor:value dimension:1
                                      withDimension:2 name:nil];
        uint32_t groups = query_heads / kv_heads;
        MPSShape *split_shape = @[@1, @(kv_heads), @1, @(sequence), @(head_dim)];
        MPSShape *broadcast_shape = @[@1, @(kv_heads), @(groups),
                                      @(sequence), @(head_dim)];
        MPSShape *expanded_shape = @[@1, @(query_heads), @(sequence),
                                     @(head_dim)];
        kt = [graph reshapeTensor:kt withShape:split_shape name:nil];
        vt = [graph reshapeTensor:vt withShape:split_shape name:nil];
        kt = [graph broadcastTensor:kt toShape:broadcast_shape name:nil];
        vt = [graph broadcastTensor:vt toShape:broadcast_shape name:nil];
        kt = [graph reshapeTensor:kt withShape:expanded_shape name:nil];
        vt = [graph reshapeTensor:vt withShape:expanded_shape name:nil];
        size_t mask_count = (size_t)sequence * sequence;
        uint16_t *mask_values = malloc(mask_count * sizeof(*mask_values));
        if (!mask_values) return nil;
        for (uint32_t row = 0; row < sequence; row++)
            for (uint32_t column = 0; column < sequence; column++)
                mask_values[(size_t)row * sequence + column] =
                    column <= row ? 0u : UINT16_C(0xff80);
        NSData *mask_data = [NSData dataWithBytesNoCopy:mask_values
                                                 length:mask_count * sizeof(*mask_values)
                                           freeWhenDone:YES];
        MPSGraphTensor *mask = [graph constantWithData:mask_data
            shape:@[@1, @1, @(sequence), @(sequence)]
            dataType:MPSDataTypeBFloat16];
        MPSGraphTensor *attention = [graph
            scaledDotProductAttentionWithQueryTensor:qt keyTensor:kt
            valueTensor:vt maskTensor:mask scale:scale name:nil];
        H3GQA *result = [[H3GQA alloc] init];
        result.graph = graph;
        result.query = query;
        result.key = key_tensor;
        result.value = value;
        result.output = [graph transposeTensor:attention dimension:1
                                 withDimension:2 name:nil];
        result.queryShape = query_shape;
        result.kvShape = kv_shape;
        gpu.gqaCache[key] = result;
        return result;
    }
}

static int h3_gpu_gqa_mps(H3GPU *gpu, h3_gpu_tensor *output,
                          const h3_gpu_tensor *query,
                          const h3_gpu_tensor *key,
                          const h3_gpu_tensor *value,
                          uint32_t sequence, uint32_t query_heads,
                          uint32_t kv_heads, uint32_t head_dim,
                          float scale) {
    if (!h3_gpu_require_command(gpu)) return 0;
    H3GQA *cache = h3_gpu_gqa_graph(gpu, sequence, query_heads, kv_heads,
                                    head_dim, scale);
    if (!cache) {
        h3_gpu_set_error(gpu, @"cannot build MPSGraph causal GQA");
        return 0;
    }
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *query_data = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:TENSOR(query).buffer shape:cache.queryShape
            dataType:MPSDataTypeBFloat16];
        MPSGraphTensorData *(^kv_data)(const h3_gpu_tensor *) =
            ^MPSGraphTensorData *(const h3_gpu_tensor *tensor) {
                return [[MPSGraphTensorData alloc]
                    initWithMTLBuffer:TENSOR(tensor).buffer shape:cache.kvShape
                    dataType:MPSDataTypeBFloat16];
            };
        MPSGraphTensorData *output_data = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:TENSOR(output).buffer shape:cache.queryShape
            dataType:MPSDataTypeBFloat16];
        NSDictionary *feeds = @{cache.query: query_data,
                                cache.key: kv_data(key),
                                cache.value: kv_data(value)};
        NSDictionary *results = @{cache.output: output_data};
        @try {
            [cache.graph encodeToCommandBuffer:command feeds:feeds
                targetOperations:nil resultsDictionary:results
                executionDescriptor:nil];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph causal GQA failed: %@",
                             exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    h3_gpu_stats stats = gpu.stats;
    stats.mps_sdpa_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_gqa_causal(h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *query,
                      const h3_gpu_tensor *key,
                      const h3_gpu_tensor *value,
                      uint32_t sequence, uint32_t query_heads,
                      uint32_t kv_heads, uint32_t head_dim,
                      float scale) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(query).dtype || dtype != TENSOR(key).dtype ||
        dtype != TENSOR(value).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t query_count = (size_t)sequence * query_heads * head_dim;
    size_t kv_count = (size_t)sequence * kv_heads * head_dim;
    if (!sequence || !query_heads || !kv_heads || !head_dim ||
        query_heads % kv_heads || head_dim > 128 ||
        !h3_gpu_require_dtype(gpu, query, query_count, dtype, @"GQA query") ||
        !h3_gpu_require_dtype(gpu, key, kv_count, dtype, @"GQA key") ||
        !h3_gpu_require_dtype(gpu, value, kv_count, dtype, @"GQA value") ||
        !h3_gpu_require_dtype(gpu, output, query_count, dtype, @"GQA output") ||
        !h3_gpu_require_command(gpu)) return 0;
    /* The MPSGraph path is built for bf16 tensors only. */
    if (dtype == H3_GPU_BF16 && getenv("H3_MPS_GQA") && h3_gpu_gqa_mps(
            gpu, output, query, key, value, sequence, query_heads,
            kv_heads, head_dim, scale)) return 1;
    size_t score_bytes = (size_t)sequence * sizeof(float);
    NSString *name = [NSString stringWithFormat:@"h3_gqa_causal_%@",
                                          gpu_dtypes[dtype].str];
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, name);
    if (!pipeline) return 0;
    if (score_bytes + pipeline.staticThreadgroupMemoryLength >
        gpu.device.maxThreadgroupMemoryLength) {
        h3_gpu_set_error(gpu, @"causal attention sequence exceeds threadgroup memory");
        return 0;
    }
    NSUInteger maximum_threads = MIN((NSUInteger)128,
                                     pipeline.maxTotalThreadsPerThreadgroup);
    NSUInteger threads = 1;
    while (threads * 2 <= maximum_threads) threads *= 2;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(value).buffer offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
        gqa_args args = {sequence, query_heads, kv_heads, head_dim, scale};
        [encoder setBytes:&args length:sizeof(args) atIndex:4];
        [encoder setThreadgroupMemoryLength:score_bytes atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(sequence, query_heads, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_sub(h3_gpu *opaque, h3_gpu_tensor *output,
               const h3_gpu_tensor *left, const h3_gpu_tensor *right,
               uint32_t elements) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(left).dtype || dtype != TENSOR(right).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_dtype(gpu, left, elements, dtype, @"subtract left") ||
        !h3_gpu_require_dtype(gpu, right, elements, dtype, @"subtract right") ||
        !h3_gpu_require_dtype(gpu, output, elements, dtype, @"subtract output"))
        return 0;
    NSString *name = [NSString stringWithFormat:@"h3_sub_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_1d(gpu, name, elements,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(left).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(right).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:2];
            [encoder setBytes:&elements length:sizeof(elements) atIndex:3];
        });
}

int h3_gpu_token_pool(h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      size_t input_offset,
                      h3_gpu_tensor *original,
                      size_t original_offset,
                      h3_gpu_tensor *baseline,
                      size_t baseline_offset,
                      const h3_gpu_tensor *baseline_indices,
                      const h3_gpu_tensor *pairs, uint32_t input_rows,
                      uint32_t rows, uint32_t baseline_rows,
                      uint32_t width) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(input).dtype || dtype != TENSOR(original).dtype ||
        dtype != TENSOR(baseline).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t elements = (size_t)rows * width;
    size_t input_elements = (size_t)input_rows * width;
    size_t baseline_elements = (size_t)baseline_rows * width;
    if (!input_rows || !rows || rows > input_rows ||
        baseline_rows > rows || !width ||
        elements > UINT32_MAX || input_offset > UINT32_MAX ||
        input_elements > UINT32_MAX - input_offset ||
        original_offset > UINT32_MAX ||
        input_elements > UINT32_MAX - original_offset ||
        baseline_offset > UINT32_MAX ||
        baseline_elements > UINT32_MAX - baseline_offset ||
        input_offset > TENSOR(input).elements ||
        input_elements > TENSOR(input).elements - input_offset ||
        original_offset > TENSOR(original).elements ||
        input_elements > TENSOR(original).elements - original_offset ||
        baseline_offset > TENSOR(baseline).elements ||
        baseline_elements > TENSOR(baseline).elements - baseline_offset ||
        !h3_gpu_require_dtype(gpu, input, input_offset + input_elements,
                              dtype, @"token pool input") ||
        !h3_gpu_require_dtype(gpu, original, original_offset + input_elements,
                              dtype, @"token pool original") ||
        !h3_gpu_require_dtype(gpu, baseline, baseline_offset + baseline_elements,
                              dtype, @"token pool baseline") ||
        !h3_gpu_require_dtype(gpu, output, elements, dtype, @"token pool output") ||
        !h3_gpu_require_dtype(gpu, baseline_indices, rows, H3_GPU_U32,
                                 @"token pool baseline indices") ||
        !h3_gpu_require_dtype(gpu, pairs, (size_t)rows * 2, H3_GPU_U32,
                                 @"token pool pairs")) return 0;
    typedef struct {
        uint32_t input_offset, original_offset, baseline_offset;
        uint32_t rows, width;
    } token_pool_args;
    token_pool_args args = {
        (uint32_t)input_offset, (uint32_t)original_offset,
        (uint32_t)baseline_offset, rows, width
    };
    NSString *name = [NSString stringWithFormat:@"h3_token_pool_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_2d(gpu, name, width, rows,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(pairs).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(baseline).buffer offset:0 atIndex:3];
            [encoder setBuffer:TENSOR(baseline_indices).buffer
                          offset:0 atIndex:4];
            [encoder setBuffer:TENSOR(original).buffer offset:0 atIndex:5];
            [encoder setBytes:&args length:sizeof(args) atIndex:6];
        });
}

int h3_gpu_token_pool_adaln(
                           h3_gpu *opaque, h3_gpu_tensor *residual,
                           h3_gpu_tensor *output,
                           const h3_gpu_tensor *input, size_t input_offset,
                           h3_gpu_tensor *original, size_t original_offset,
                           h3_gpu_tensor *baseline, size_t baseline_offset,
                           const h3_gpu_tensor *baseline_indices,
                           const h3_gpu_tensor *pairs,
                           const h3_gpu_tensor *norm_weight,
                           const h3_gpu_tensor *modulation,
                           const h3_gpu_tensor *row_map,
                           uint32_t input_rows, uint32_t rows,
                           uint32_t baseline_rows, uint32_t width,
                           uint32_t slots, uint32_t shift_slot,
                           uint32_t scale_slot, float epsilon) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(input).dtype || dtype != TENSOR(original).dtype ||
        dtype != TENSOR(baseline).dtype || dtype != TENSOR(residual).dtype ||
        dtype != TENSOR(norm_weight).dtype || dtype != TENSOR(modulation).dtype)
        return 0;
    H3GPU *gpu = GPU(opaque);
    size_t elements = (size_t)rows * width;
    size_t input_elements = (size_t)input_rows * width;
    size_t baseline_elements = (size_t)baseline_rows * width;
    if (!input_rows || !rows || rows > input_rows || !width || width > 5376 ||
        baseline_rows > rows || shift_slot >= slots || scale_slot >= slots ||
        elements > UINT32_MAX || input_offset > UINT32_MAX ||
        input_elements > UINT32_MAX - input_offset ||
        original_offset > UINT32_MAX ||
        input_elements > UINT32_MAX - original_offset ||
        baseline_offset > UINT32_MAX ||
        baseline_elements > UINT32_MAX - baseline_offset ||
        input_offset > TENSOR(input).elements ||
        input_elements > TENSOR(input).elements - input_offset ||
        original_offset > TENSOR(original).elements ||
        input_elements > TENSOR(original).elements - original_offset ||
        baseline_offset > TENSOR(baseline).elements ||
        baseline_elements > TENSOR(baseline).elements - baseline_offset ||
        !h3_gpu_require_dtype(gpu, input, input_offset + input_elements,
                              dtype, @"fused token pool input") ||
        !h3_gpu_require_dtype(gpu, original, original_offset + input_elements,
                              dtype, @"fused token pool original") ||
        !h3_gpu_require_dtype(gpu, baseline, baseline_offset + baseline_elements,
                              dtype, @"fused token pool baseline") ||
        !h3_gpu_require_dtype(gpu, residual, elements, dtype,
                             @"fused token pool residual") ||
        !h3_gpu_require_dtype(gpu, baseline_indices, rows, H3_GPU_U32,
                                 @"fused token pool baseline indices") ||
        !h3_gpu_require_dtype(gpu, pairs, (size_t)rows * 2, H3_GPU_U32,
                                 @"fused token pool pairs") ||
        !h3_gpu_require_dtype(gpu, norm_weight, width, dtype,
                             @"fused token pool norm") ||
        !h3_gpu_require_dtype(gpu, modulation, 1, dtype,
                             @"fused token pool modulation") ||
        !h3_gpu_require_dtype(gpu, row_map, rows, H3_GPU_U32,
                                 @"fused token pool row map") ||
        !h3_gpu_require_dtype(gpu, output, elements, dtype,
                             @"fused token pool AdaLN output") ||
        !h3_gpu_require_command(gpu)) return 0;
    typedef struct {
        uint32_t input_offset, original_offset, baseline_offset;
        uint32_t rows, width, slots, shift_slot, scale_slot;
        float epsilon;
    } token_pool_adaln_args;
    token_pool_adaln_args args = {
        (uint32_t)input_offset, (uint32_t)original_offset,
        (uint32_t)baseline_offset, rows, width, slots, shift_slot,
        scale_slot, epsilon
    };
    NSString *name = [NSString stringWithFormat:@"h3_token_pool_adaln_%@",
                                          gpu_dtypes[dtype].str];
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, name);
    if (!pipeline) return 0;
    const NSUInteger threads = 256;
    if (pipeline.maxTotalThreadsPerThreadgroup < threads) {
        h3_gpu_set_error(gpu,
            @"fused token pool AdaLN needs a 256-thread threadgroup");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(pairs).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(residual).buffer offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(baseline).buffer offset:0 atIndex:3];
        [encoder setBuffer:TENSOR(baseline_indices).buffer offset:0 atIndex:4];
        [encoder setBuffer:TENSOR(original).buffer offset:0 atIndex:5];
        [encoder setBuffer:TENSOR(norm_weight).buffer offset:0 atIndex:6];
        [encoder setBuffer:TENSOR(modulation).buffer offset:0 atIndex:7];
        [encoder setBuffer:TENSOR(row_map).buffer offset:0 atIndex:8];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:9];
        [encoder setBytes:&args length:sizeof(args) atIndex:10];
        [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_token_expand_delta(
                           h3_gpu *opaque, h3_gpu_tensor *output,
                           const h3_gpu_tensor *original,
                           size_t original_offset,
                           const h3_gpu_tensor *reduced,
                           const h3_gpu_tensor *baseline,
                           size_t baseline_offset,
                           const h3_gpu_tensor *baseline_indices,
                           const h3_gpu_tensor *parents, uint32_t rows,
                           uint32_t reduced_rows, uint32_t baseline_rows,
                           uint32_t width,
                           uint32_t exact_prefix_rows,
                           float update_scale) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(original).dtype || dtype != TENSOR(reduced).dtype ||
        dtype != TENSOR(baseline).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t elements = (size_t)rows * width;
    size_t reduced_elements = (size_t)reduced_rows * width;
    size_t baseline_elements = (size_t)baseline_rows * width;
    if (!rows || !reduced_rows || reduced_rows > rows ||
        baseline_rows > reduced_rows || !width ||
        exact_prefix_rows > reduced_rows || elements > UINT32_MAX ||
        reduced_elements > UINT32_MAX || original_offset > UINT32_MAX ||
        elements > UINT32_MAX - original_offset ||
        baseline_offset > UINT32_MAX ||
        baseline_elements > UINT32_MAX - baseline_offset ||
        original_offset > TENSOR(original).elements ||
        elements > TENSOR(original).elements - original_offset ||
        baseline_offset > TENSOR(baseline).elements ||
        baseline_elements > TENSOR(baseline).elements - baseline_offset ||
        !h3_gpu_require_dtype(gpu, original, original_offset + elements,
                              dtype, @"token expand original") ||
        !h3_gpu_require_dtype(gpu, output, elements, dtype,
                             @"token expand output") ||
        !h3_gpu_require_dtype(gpu, reduced, reduced_elements, dtype,
                             @"token expand reduced") ||
        !h3_gpu_require_dtype(gpu, baseline, baseline_offset + baseline_elements,
                              dtype, @"token expand baseline") ||
        !h3_gpu_require_dtype(gpu, baseline_indices, reduced_rows, H3_GPU_U32,
                                 @"token expand baseline indices") ||
        !h3_gpu_require_dtype(gpu, parents, rows, H3_GPU_U32,
                                 @"token expand parents")) return 0;
    typedef struct {
        uint32_t original_offset, baseline_offset;
        uint32_t rows, width, exact_prefix_rows;
        float update_scale;
    } token_expand_args;
    token_expand_args args = {
        (uint32_t)original_offset, (uint32_t)baseline_offset,
        rows, width, exact_prefix_rows, update_scale
    };
    NSString *name = [NSString stringWithFormat:@"h3_token_expand_delta_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_2d(gpu, name, width, rows,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(original).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(reduced).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(baseline).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(baseline_indices).buffer
                          offset:0 atIndex:3];
            [encoder setBuffer:TENSOR(parents).buffer offset:0 atIndex:4];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:5];
            [encoder setBytes:&args length:sizeof(args) atIndex:6];
        });
}

int h3_gpu_token_expand_adaln(
                           h3_gpu *opaque, h3_gpu_tensor *residual,
                           h3_gpu_tensor *output,
                           const h3_gpu_tensor *original,
                           size_t original_offset,
                           const h3_gpu_tensor *reduced,
                           const h3_gpu_tensor *baseline,
                           size_t baseline_offset,
                           const h3_gpu_tensor *baseline_indices,
                           const h3_gpu_tensor *parents,
                           const h3_gpu_tensor *norm_weight,
                           const h3_gpu_tensor *modulation,
                           const h3_gpu_tensor *row_map,
                           uint32_t rows, uint32_t reduced_rows,
                           uint32_t baseline_rows, uint32_t width,
                           uint32_t exact_prefix_rows, float update_scale,
                           uint32_t slots, uint32_t shift_slot,
                           uint32_t scale_slot, float epsilon) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(original).dtype || dtype != TENSOR(reduced).dtype ||
        dtype != TENSOR(baseline).dtype || dtype != TENSOR(residual).dtype ||
        dtype != TENSOR(norm_weight).dtype || dtype != TENSOR(modulation).dtype)
        return 0;
    H3GPU *gpu = GPU(opaque);
    size_t elements = (size_t)rows * width;
    size_t reduced_elements = (size_t)reduced_rows * width;
    size_t baseline_elements = (size_t)baseline_rows * width;
    if (!rows || !reduced_rows || reduced_rows > rows || !width ||
        width > 5376 || baseline_rows > reduced_rows ||
        exact_prefix_rows > reduced_rows || shift_slot >= slots ||
        scale_slot >= slots || elements > UINT32_MAX ||
        reduced_elements > UINT32_MAX || original_offset > UINT32_MAX ||
        elements > UINT32_MAX - original_offset ||
        baseline_offset > UINT32_MAX ||
        baseline_elements > UINT32_MAX - baseline_offset ||
        original_offset > TENSOR(original).elements ||
        elements > TENSOR(original).elements - original_offset ||
        baseline_offset > TENSOR(baseline).elements ||
        baseline_elements > TENSOR(baseline).elements - baseline_offset ||
        !h3_gpu_require_dtype(gpu, original, original_offset + elements,
                              dtype, @"fused token AdaLN original") ||
        !h3_gpu_require_dtype(gpu, reduced, reduced_elements, dtype,
                             @"fused token AdaLN reduced input") ||
        !h3_gpu_require_dtype(gpu, baseline, baseline_offset + baseline_elements,
                              dtype, @"fused token AdaLN baseline") ||
        !h3_gpu_require_dtype(gpu, baseline_indices, reduced_rows, H3_GPU_U32,
                                 @"fused token AdaLN baseline indices") ||
        !h3_gpu_require_dtype(gpu, parents, rows, H3_GPU_U32,
                                 @"fused token AdaLN parents") ||
        !h3_gpu_require_dtype(gpu, residual, elements, dtype,
                             @"fused token AdaLN residual") ||
        !h3_gpu_require_dtype(gpu, norm_weight, width, dtype,
                             @"fused token AdaLN norm") ||
        !h3_gpu_require_dtype(gpu, modulation, 1, dtype,
                             @"fused token AdaLN modulation") ||
        !h3_gpu_require_dtype(gpu, row_map, rows, H3_GPU_U32,
                                 @"fused token AdaLN row map") ||
        !h3_gpu_require_dtype(gpu, output, elements, dtype,
                             @"fused token AdaLN output") ||
        !h3_gpu_require_command(gpu)) return 0;
    typedef struct {
        uint32_t original_offset, baseline_offset, rows, width;
        uint32_t exact_prefix_rows, slots, shift_slot, scale_slot;
        float update_scale, epsilon;
    } token_expand_adaln_args;
    token_expand_adaln_args args = {
        (uint32_t)original_offset, (uint32_t)baseline_offset, rows, width,
        exact_prefix_rows, slots, shift_slot, scale_slot,
        update_scale, epsilon
    };
    NSString *name = [NSString stringWithFormat:@"h3_token_expand_adaln_%@",
                                          gpu_dtypes[dtype].str];
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, name);
    if (!pipeline) return 0;
    const NSUInteger threads = 256;
    if (pipeline.maxTotalThreadsPerThreadgroup < threads) {
        h3_gpu_set_error(gpu,
            @"fused token AdaLN needs a 256-thread threadgroup");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(original).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(reduced).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(baseline).buffer offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(baseline_indices).buffer offset:0 atIndex:3];
        [encoder setBuffer:TENSOR(parents).buffer offset:0 atIndex:4];
        [encoder setBuffer:TENSOR(residual).buffer offset:0 atIndex:5];
        [encoder setBuffer:TENSOR(norm_weight).buffer offset:0 atIndex:6];
        [encoder setBuffer:TENSOR(modulation).buffer offset:0 atIndex:7];
        [encoder setBuffer:TENSOR(row_map).buffer offset:0 atIndex:8];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:9];
        [encoder setBytes:&args length:sizeof(args) atIndex:10];
        [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_euler(h3_gpu *opaque, h3_gpu_tensor *sample,
                 size_t sample_offset, const h3_gpu_tensor *last,
                 const h3_gpu_tensor *previous, uint32_t elements,
                 float delta, float ratio) {
    /* The velocity tensors carry the working dtype; the sample accumulator
     * is always f32. */
    h3_gpu_dtype dtype = TENSOR(last).dtype;
    if (dtype != TENSOR(previous).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_dtype(gpu, sample, sample_offset + elements,
                              H3_GPU_F32, @"Euler sample") ||
        !h3_gpu_require_dtype(gpu, last, elements, dtype, @"Euler last velocity") ||
        !h3_gpu_require_dtype(gpu, previous, elements, dtype,
                             @"Euler previous velocity") ||
        sample_offset > UINT32_MAX || elements > UINT32_MAX - sample_offset)
        return 0;
    euler_args args = {(uint32_t)sample_offset, elements, delta, ratio};
    NSString *name = [NSString stringWithFormat:@"h3_euler_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_1d(gpu, name, elements,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(sample).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(last).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(previous).buffer offset:0 atIndex:2];
            [encoder setBytes:&args length:sizeof(args) atIndex:3];
        });
}

int h3_gpu_silu_mul(h3_gpu *opaque, h3_gpu_tensor *output,
                    const h3_gpu_tensor *gate,
                    const h3_gpu_tensor *up, uint32_t elements) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(gate).dtype || dtype != TENSOR(up).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_dtype(gpu, gate, elements, dtype, @"SiLU gate") ||
        !h3_gpu_require_dtype(gpu, up, elements, dtype, @"SiLU up") ||
        !h3_gpu_require_dtype(gpu, output, elements, dtype, @"SiLU product")) return 0;
    NSString *name = [NSString stringWithFormat:@"h3_silu_mul_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_1d(gpu, name, elements,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(gate).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(up).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:2];
            [encoder setBytes:&elements length:sizeof(elements) atIndex:3];
        });
}

int h3_gpu_standardize(h3_gpu *opaque, h3_gpu_tensor *output,
                    const h3_gpu_tensor *input,
                    const h3_gpu_tensor *mean, const h3_gpu_tensor *std,
                    uint32_t elements, uint32_t feature_dim, uint32_t inner_dim) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(input).dtype || dtype != TENSOR(mean).dtype ||
        dtype != TENSOR(std).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_dtype(gpu, input, elements, dtype, @"input") ||
        !h3_gpu_require_dtype(gpu, mean, feature_dim, dtype, @"mean") ||
        !h3_gpu_require_dtype(gpu, std, feature_dim, dtype, @"std") ||
        !h3_gpu_require_dtype(gpu, output, elements, dtype, @"output")) return 0;
    NSString *name = [NSString stringWithFormat:@"h3_standardize_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_1d(gpu, name, elements,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(mean).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(std).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&elements length:sizeof(elements) atIndex:4];
            [encoder setBytes:&feature_dim length:sizeof(feature_dim) atIndex:5];
            [encoder setBytes:&inner_dim length:sizeof(inner_dim) atIndex:6];
        });
}

int h3_gpu_unstandardize(h3_gpu *opaque, h3_gpu_tensor *output,
                    const h3_gpu_tensor *input,
                    const h3_gpu_tensor *mean, const h3_gpu_tensor *std,
                    uint32_t elements, uint32_t feature_dim, uint32_t inner_dim) {
    h3_gpu_dtype dtype = TENSOR(output).dtype;
    if (dtype != TENSOR(input).dtype || dtype != TENSOR(mean).dtype ||
        dtype != TENSOR(std).dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_dtype(gpu, input, elements, dtype, @"input") ||
        !h3_gpu_require_dtype(gpu, mean, feature_dim, dtype, @"mean") ||
        !h3_gpu_require_dtype(gpu, std, feature_dim, dtype, @"std") ||
        !h3_gpu_require_dtype(gpu, output, elements, dtype, @"output")) return 0;
    NSString *name = [NSString stringWithFormat:@"h3_unstandardize_%@",
                                          gpu_dtypes[dtype].str];
    return h3_gpu_dispatch_1d(gpu, name, elements,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(mean).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(std).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&elements length:sizeof(elements) atIndex:4];
            [encoder setBytes:&feature_dim length:sizeof(feature_dim) atIndex:5];
            [encoder setBytes:&inner_dim length:sizeof(inner_dim) atIndex:6];
        });
}

static inline H3Linear *h3_gpu_linear_f16_scale_64_graph(H3GPU *gpu, uint32_t rows,
                                            uint32_t input_dim, uint32_t output_dim,
                                            int has_bias) {
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat:@"f16:%u:%u:%u:%d:%u", rows,
                         input_dim, output_dim, has_bias, (unsigned)MPSDataTypeFloat16];
        H3Linear *cached = gpu.linearCache[key];
        if (cached) return cached;

        H3Linear *linear = [[H3Linear alloc] init];
        linear.graph = [[MPSGraph alloc] init];
        linear.inputShape = @[@1, @(rows), @(input_dim)];
        linear.weightShape = @[@1, @(output_dim), @(input_dim)];
        linear.biasShape = @[@1, @1, @(output_dim)];
        linear.outputShape = @[@1, @(rows), @(output_dim)];
        linear.input = [linear.graph placeholderWithShape:linear.inputShape
                                                 dataType:MPSDataTypeFloat16 name:nil];
        linear.weight = [linear.graph placeholderWithShape:linear.weightShape
                                                  dataType:MPSDataTypeFloat16 name:nil];
        MPSGraphTensor *scale_f16 = [linear.graph constantWithScalar:64.0 dataType:MPSDataTypeFloat16];
        MPSGraphTensor *input =
            [linear.graph divisionWithPrimaryTensor:linear.input
                                 secondaryTensor:scale_f16 name:nil];

        MPSGraphTensor *transposed =
            [linear.graph transposeTensor:linear.weight dimension:1
                            withDimension:2 name:nil];
        MPSGraphTensor *output =
            [linear.graph matrixMultiplicationWithPrimaryTensor:input
                                                secondaryTensor:transposed name:nil];

        MPSGraphTensor *scale_f32 = [linear.graph constantWithScalar:64.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *output_f32 = [linear.graph castTensor:output toType:MPSDataTypeFloat32 name:nil];
        output =
            [linear.graph multiplicationWithPrimaryTensor:output_f32
                                       secondaryTensor:scale_f32 name:nil];

        if (has_bias) {
            linear.bias = [linear.graph placeholderWithShape:linear.biasShape
                                                    dataType:MPSDataTypeFloat16 name:nil];
            MPSGraphTensor *bias = [linear.graph castTensor:linear.bias toType:MPSDataTypeFloat32 name:nil];
            output = [linear.graph additionWithPrimaryTensor:output
                                            secondaryTensor:bias name:nil];
        }

        linear.output = [linear.graph castTensor:output toType:MPSDataTypeBFloat16 name:nil];
        gpu.linearCache[key] = linear;
        return linear;
    }
}

static inline int h3_gpu_linear_f16_scale_64_mps(H3GPU *gpu, h3_gpu_tensor *output,
                             const h3_gpu_tensor *input,
                             const h3_gpu_tensor *weight,
                             const h3_gpu_tensor *bias, uint32_t rows,
                             uint32_t input_dim, uint32_t output_dim) {
    if (!h3_gpu_require_command(gpu)) return 0;
    H3Linear *linear = h3_gpu_linear_f16_scale_64_graph(gpu, rows, input_dim, output_dim,
                                           bias != NULL);
    if (!linear) return 0;
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *input_data = h3_gpu_graph_data(
            input, linear.inputShape, MPSDataTypeFloat16, 0);
        MPSGraphTensorData *weight_data = h3_gpu_graph_data(
            weight, linear.weightShape, MPSDataTypeFloat16, 1);
        MPSGraphTensorData *output_data = h3_gpu_graph_data(
            output, linear.outputShape, MPSDataTypeBFloat16, 0);
        NSMutableDictionary *feeds = [@{linear.input: input_data,
                                         linear.weight: weight_data} mutableCopy];
        if (bias) {
            MPSGraphTensorData *bias_data = h3_gpu_graph_data(
                bias, linear.biasShape, MPSDataTypeFloat16, 1);
            feeds[linear.bias] = bias_data;
        }
        NSDictionary *results = @{linear.output: output_data};
        @try {
            // Bypass ANE by reducing optimizationLevel
            MPSGraphCompilationDescriptor *compilationDescriptor = [[MPSGraphCompilationDescriptor alloc] init];
            compilationDescriptor.optimizationLevel = MPSGraphOptimizationLevel0;
            MPSGraphExecutionDescriptor *executionDescriptor = [[MPSGraphExecutionDescriptor alloc] init];
            executionDescriptor.compilationDescriptor = compilationDescriptor;
            [linear.graph encodeToCommandBuffer:command feeds:feeds
                targetOperations:nil resultsDictionary:results
                executionDescriptor:executionDescriptor];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph linear failed: %@", exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    h3_gpu_stats stats = gpu.stats;
    stats.mps_linear_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_gpu_linear_f16_scale_64(h3_gpu *opaque, h3_gpu_tensor *output,
                         const h3_gpu_tensor *input,
                         const h3_gpu_tensor *weight,
                         const h3_gpu_tensor *bias, uint32_t rows,
                         uint32_t input_dim, uint32_t output_dim) {
    H3GPU *gpu = GPU(opaque);
    size_t input_count = (size_t)rows * input_dim;
    size_t weight_count = (size_t)output_dim * input_dim;
    size_t output_count = (size_t)rows * output_dim;
    if (!h3_gpu_require_dtype(gpu, input, input_count, H3_GPU_F16, @"linear input") ||
        !h3_gpu_require_dtype(gpu, weight, weight_count, H3_GPU_F16, @"linear weight") ||
        !h3_gpu_require_dtype(gpu, output, output_count, H3_GPU_BF16, @"linear output") ||
        (bias && !h3_gpu_require_dtype(gpu, bias, output_dim, H3_GPU_F16, @"linear bias"))) return 0;
    if (rows >= 32 && input_dim >= 256 && output_dim >= 256 &&
        h3_gpu_linear_f16_scale_64_mps(gpu, output, input, weight, bias, rows,
                          input_dim, output_dim)) return 1;
    printf("\nh3_linear_f16_scale_64\n");
    fflush(stdout);
    linear_args args = {rows, input_dim, output_dim, bias ? 1u : 0u};
    const h3_gpu_tensor *bias_buffer = bias ? bias : input;
    if (!h3_gpu_require_command(gpu)) return 0;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu,
                                                           @"h3_linear_f16_scale_64");
    if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 256) {
        h3_gpu_set_error(gpu, @"device cannot dispatch the 16x16 F16 linear tile");
        return 0;
    }
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(bias_buffer).buffer offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
        [encoder setBytes:&args length:sizeof(args) atIndex:4];
        [encoder dispatchThreadgroups:MTLSizeMake((output_dim + 15) / 16,
                                                  (rows + 15) / 16, 1)
                 threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

static inline H3MLP *h3_gpu_mlp_graph_f16_scale_256(H3GPU *gpu, uint32_t rows,
                                       uint32_t input_dim, uint32_t hidden_dim,
                                       uint32_t output_dim) {
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat:@"f16:%u:%u:%u:%u", rows,
                         input_dim, hidden_dim, output_dim];
        H3MLP *cached = gpu.mlpCache[key];
        if (cached) return cached;

        H3MLP *mlp = [[H3MLP alloc] init];
        mlp.graph = [[MPSGraph alloc] init];
        mlp.inputShape = @[@1, @(rows), @(input_dim)];
        mlp.fc1Shape = @[@1, @(hidden_dim * 2), @(input_dim)];
        mlp.fc2Shape = @[@1, @(output_dim), @(hidden_dim)];
        mlp.outputShape = @[@1, @(rows), @(output_dim)];
        mlp.input = [mlp.graph placeholderWithShape:mlp.inputShape dataType:MPSDataTypeBFloat16 name:nil];
        mlp.fc1 = [mlp.graph placeholderWithShape:mlp.fc1Shape dataType:MPSDataTypeFloat16 name:nil];
        mlp.fc2 = [mlp.graph placeholderWithShape:mlp.fc2Shape dataType:MPSDataTypeFloat16 name:nil];
        MPSGraphTensor *fc1Transposed = [mlp.graph transposeTensor:mlp.fc1 dimension:1
                         withDimension:2 name:nil];
        MPSGraphTensor *input = [mlp.graph castTensor:mlp.input toType:MPSDataTypeFloat16 name:nil];
        MPSGraphTensor *fused = [mlp.graph matrixMultiplicationWithPrimaryTensor:input
                                           secondaryTensor:fc1Transposed name:nil];
        NSArray<MPSGraphTensor *> *chunked = [mlp.graph splitTensor:fused numSplits:2 axis:2 name:nil];
        MPSGraphTensor *gate = [mlp.graph castTensor:chunked[0] toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *up = [mlp.graph castTensor:chunked[1] toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *sigmoid = [mlp.graph sigmoidWithTensor:gate name:nil];
        MPSGraphTensor *silu = [mlp.graph multiplicationWithPrimaryTensor:gate
                                          secondaryTensor:sigmoid name:nil];
        MPSGraphTensor *activated = [mlp.graph multiplicationWithPrimaryTensor:silu
                                               secondaryTensor:up name:nil];
        MPSGraphTensor *scale = [mlp.graph constantWithScalar:256.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *activated_scaled = [mlp.graph divisionWithPrimaryTensor:activated
                                                      secondaryTensor:scale name:nil];
        MPSGraphTensor *activated_scaled_f16 = [mlp.graph castTensor:activated_scaled toType:MPSDataTypeFloat16 name:nil];
        MPSGraphTensor *fc2Transposed = [mlp.graph transposeTensor:mlp.fc2 dimension:1
                                                   withDimension:2 name:nil];
        MPSGraphTensor *output_scaled_f16 = [mlp.graph matrixMultiplicationWithPrimaryTensor:activated_scaled_f16
                                                secondaryTensor:fc2Transposed name:nil];
        MPSGraphTensor *output_scaled = [mlp.graph castTensor:output_scaled_f16 toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *output = [mlp.graph multiplicationWithPrimaryTensor:output_scaled
                                            secondaryTensor:scale name:nil];
        mlp.output = [mlp.graph castTensor:output toType:MPSDataTypeBFloat16 name:nil];
        gpu.mlpCache[key] = mlp;
        return mlp;
    }
}

int h3_gpu_mlp_f16_scale_256(h3_gpu *opaque, h3_gpu_tensor *output,
                       const h3_gpu_tensor *input,
                       const h3_gpu_tensor *fc1,
                       const h3_gpu_tensor *fc2, uint32_t rows,
                       uint32_t input_dim, uint32_t hidden_dim,
                       uint32_t output_dim) {
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_dtype(gpu, input,  (size_t)rows * input_dim,           H3_GPU_BF16, @"MLP input") ||
        !h3_gpu_require_dtype(gpu, fc1,    (size_t)hidden_dim * 2 * input_dim, H3_GPU_F16,  @"MLP fc1") ||
        !h3_gpu_require_dtype(gpu, fc2,    (size_t)output_dim * hidden_dim,    H3_GPU_F16,  @"MLP fc2") ||
        !h3_gpu_require_dtype(gpu, output, (size_t)rows * output_dim,          H3_GPU_BF16, @"MLP output") ||
        !h3_gpu_require_command(gpu)) return 0;
    H3MLP *mlp = h3_gpu_mlp_graph_f16_scale_256(gpu, rows, input_dim, hidden_dim,
                                  output_dim);
    if (!mlp) return 0;
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *inputData = h3_gpu_graph_data(input, mlp.inputShape, MPSDataTypeBFloat16, 0);
        MPSGraphTensorData *fc1Data = h3_gpu_graph_data(fc1, mlp.fc1Shape, MPSDataTypeFloat16, 1);
        MPSGraphTensorData *fc2Data = h3_gpu_graph_data(fc2, mlp.fc2Shape, MPSDataTypeFloat16, 1);
        MPSGraphTensorData *outputData = h3_gpu_graph_data(output, mlp.outputShape, MPSDataTypeBFloat16, 0);
        NSDictionary *feeds = @{mlp.input: inputData,
                                mlp.fc1: fc1Data,
                                mlp.fc2: fc2Data};
        NSDictionary *results = @{mlp.output: outputData};
        @try {
            // Bypass ANE by reducing optimizationLevel
            MPSGraphCompilationDescriptor *compilationDescriptor = [[MPSGraphCompilationDescriptor alloc] init];
            compilationDescriptor.optimizationLevel = MPSGraphOptimizationLevel0;
            MPSGraphExecutionDescriptor *executionDescriptor = [[MPSGraphExecutionDescriptor alloc] init];
            executionDescriptor.compilationDescriptor = compilationDescriptor;
            [mlp.graph encodeToCommandBuffer:command feeds:feeds
                targetOperations:nil resultsDictionary:results
                executionDescriptor:executionDescriptor];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph MLP failed: %@", exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    h3_gpu_stats stats = gpu.stats;
    stats.mps_linear_dispatches += 2;
    gpu.stats = stats;
    return 1;
}

static inline H3Linear *h3_gpu_lora_graph(H3GPU *gpu,
                                          h3_gpu_dtype inout_dtype, h3_gpu_dtype lora_dtype,
                                          uint32_t output_dim, uint32_t rank, uint32_t input_dim) {
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat:@"lora:%u:%u:%u:%u:%u",
            inout_dtype, lora_dtype, output_dim, rank, input_dim];
        H3Linear *cached = gpu.linearCache[key];
        if (cached) return cached;
        H3Linear *lora = [[H3Linear alloc] init];
        lora.graph = [[MPSGraph alloc] init];
        lora.inputShape = @[@1, @(output_dim), @(rank)];
        lora.weightShape = @[@1, @(rank), @(input_dim)];
        lora.outputShape = @[@1, @(output_dim), @(input_dim)];
        lora.input = [lora.graph placeholderWithShape:lora.inputShape dataType:gpu_dtypes[lora_dtype].mps name:nil];
        lora.weight = [lora.graph placeholderWithShape:lora.weightShape dataType:gpu_dtypes[lora_dtype].mps name:nil];
        lora.bias = [lora.graph placeholderWithShape:lora.outputShape dataType:gpu_dtypes[inout_dtype].mps name:nil];
        MPSGraphTensor *output = [lora.graph matrixMultiplicationWithPrimaryTensor:lora.input
                                             secondaryTensor:lora.weight name:nil];
        output = [lora.graph castTensor:output toType:gpu_dtypes[inout_dtype].mps name:nil];
        lora.output = [lora.graph additionWithPrimaryTensor:output secondaryTensor:lora.bias name:nil];
        gpu.linearCache[key] = lora;
        return lora;
    }
}

int h3_gpu_lora(h3_gpu *opaque, h3_gpu_tensor *inout,
                       const h3_gpu_tensor *lora_b,
                       const h3_gpu_tensor *lora_a,
                       uint32_t output_dim, uint32_t rank, uint32_t input_dim) {
    h3_gpu_dtype inout_dtype = TENSOR(inout).dtype;
    h3_gpu_dtype lora_dtype = TENSOR(lora_b).dtype;
    if (TENSOR(lora_a).dtype != lora_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t lora_b_count = (size_t)output_dim * rank;
    size_t lora_a_count = (size_t)rank * input_dim;
    size_t tensor_count = (size_t)output_dim * input_dim;
    if (!h3_gpu_require_elements(gpu, lora_b, lora_b_count, @"lora b") ||
        !h3_gpu_require_elements(gpu, lora_a, lora_a_count, @"lora a") ||
        !h3_gpu_require_elements(gpu, inout, tensor_count, @"lora tensor") ||
        !h3_gpu_require_command(gpu)) return 0;
    H3Linear *lora = h3_gpu_lora_graph(gpu, inout_dtype, lora_dtype, output_dim, rank, input_dim);
    if (!lora) return 0;
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *inout_data = h3_gpu_graph_data(
            inout, lora.outputShape, gpu_dtypes[inout_dtype].mps, 0);
        MPSGraphTensorData *lora_b_data = h3_gpu_graph_data(
            lora_b, lora.inputShape, gpu_dtypes[lora_dtype].mps, 1);
        MPSGraphTensorData *lora_a_data = h3_gpu_graph_data(
            lora_a, lora.weightShape, gpu_dtypes[lora_dtype].mps, 1);
        NSMutableDictionary *feeds = [@{lora.input: lora_b_data,
                                        lora.weight: lora_a_data,
                                        lora.bias: inout_data
                                        } mutableCopy];
        NSDictionary *results = @{lora.output: inout_data};
        @try {
            // Bypass ANE by reducing optimizationLevel
            MPSGraphCompilationDescriptor *compilationDescriptor = [[MPSGraphCompilationDescriptor alloc] init];
            compilationDescriptor.optimizationLevel = MPSGraphOptimizationLevel0;
            MPSGraphExecutionDescriptor *executionDescriptor = [[MPSGraphExecutionDescriptor alloc] init];
            executionDescriptor.compilationDescriptor = compilationDescriptor;
            [lora.graph encodeToCommandBuffer:command feeds:feeds
                targetOperations:nil resultsDictionary:results
                executionDescriptor:executionDescriptor];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph lora failed: %@", exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    h3_gpu_stats stats = gpu.stats;
    stats.mps_linear_dispatches++;
    gpu.stats = stats;
    return 1;
}

static inline H3Interpolate *h3_gpu_interpolate_graph(H3GPU *gpu, h3_gpu_dtype output_dtype, h3_gpu_dtype input_dtype,
                                    uint32_t c, uint32_t h, uint32_t w,
                                    uint32_t h_out, uint32_t w_out) {
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat:@"%u:%u:%u:%u:%u:%u:%u",
            output_dtype, input_dtype,
            c, h, w, h_out, w_out];
        H3Interpolate *cached = gpu.interpCache[key];
        if (cached) return cached;
        H3Interpolate *interp = [[H3Interpolate alloc] init];
        interp.graph = [[MPSGraph alloc] init];
        interp.inputShape  = @[@(c), @(h), @(w)];
        interp.outputShape = @[@(c), @(h_out), @(w_out)];
        interp.input = [interp.graph placeholderWithShape:interp.inputShape dataType:gpu_dtypes[input_dtype].mps name:nil];
        NSArray<NSNumber *> *outputSize = @[@(h_out), @(w_out)];
        MPSGraphTensor *output = [interp.graph resizeTensor:interp.input size:outputSize
                                          mode:MPSGraphResizeBilinear centerResult:NO alignCorners:NO
                                          layout:MPSGraphTensorNamedDataLayoutCHW name:nil];
        interp.output = [interp.graph castTensor:output toType:gpu_dtypes[output_dtype].mps name:nil];
        gpu.interpCache[key] = interp;
        return interp;
    }
}

int h3_gpu_interpolate(h3_gpu *opaque, h3_gpu_tensor *output, const h3_gpu_tensor *input,
                            uint32_t c, uint32_t h, uint32_t w,
                            uint32_t h_out, uint32_t w_out) {
    h3_gpu_dtype input_dtype = TENSOR(input).dtype;
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    H3GPU *gpu = GPU(opaque);
    size_t output_count = (size_t)c * h_out * w_out;
    size_t input_count = (size_t)c * h * w;
    if (!h3_gpu_require_elements(gpu, output, output_count, @"interpolate output") ||
        !h3_gpu_require_elements(gpu, input, input_count, @"interpolate input") ||
        !h3_gpu_require_command(gpu)) return 0;
    H3Interpolate *interp = h3_gpu_interpolate_graph(gpu, output_dtype, input_dtype, c, h, w, h_out, w_out);
    if (!interp) return 0;
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *output_data = h3_gpu_graph_data(
            output, interp.outputShape, gpu_dtypes[output_dtype].mps, 0);
        MPSGraphTensorData *input_data = h3_gpu_graph_data(
            input, interp.inputShape, gpu_dtypes[input_dtype].mps, 0);
        NSMutableDictionary *feeds = [@{interp.input: input_data} mutableCopy];
        NSDictionary *results = @{interp.output: output_data};
        @try {
            [interp.graph encodeToCommandBuffer:command feeds:feeds
                targetOperations:nil resultsDictionary:results
                executionDescriptor:nil];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph interpolate failed: %@", exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    //h3_gpu_stats stats = gpu.stats;
    //stats.mps_conv_dispatches++;
    //gpu.stats = stats;
    return 1;
}

static inline H3Norm *h3_gpu_group_norm_graph(H3GPU *gpu, h3_gpu_dtype output_dtype, h3_gpu_dtype input_dtype,
                                    uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                                    uint32_t groups) {
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat:@"%u:%u:%u:%u:%u:%u:%u:%u",
            output_dtype, input_dtype,
            b, c, t, h, w, groups];
        H3Norm *cached = gpu.normCache[key];
        if (cached) return cached;
        H3Norm *norm = [[H3Norm alloc] init];
        norm.graph = [[MPSGraph alloc] init];
        uint32_t c_per_group = c / groups;
        norm.inoutShape  = @[ @(b), @(groups), @(c_per_group), @(t), @(h), @(w) ];
        norm.weightShape = @[@1, @(groups), @(c_per_group), @1, @1, @1];
        norm.biasShape   = @[@1, @(groups), @(c_per_group), @1, @1, @1];
        norm.input  = [norm.graph placeholderWithShape:norm.inoutShape  dataType:gpu_dtypes[input_dtype].mps name:nil];
        norm.weight = [norm.graph placeholderWithShape:norm.weightShape dataType:gpu_dtypes[input_dtype].mps name:nil];
        norm.bias   = [norm.graph placeholderWithShape:norm.biasShape   dataType:gpu_dtypes[input_dtype].mps name:nil];
        // Mean and variance
        NSArray<NSNumber *> *axes = @[@2, @3, @4, @5];
        MPSGraphTensor *mean = [norm.graph meanOfTensor:norm.input axes:axes name:nil];
        MPSGraphTensor *variance = [norm.graph varianceOfTensor:norm.input meanTensor:mean axes:axes name:nil];
        // Normalization
        float epsilon = 1e-5f;
        MPSGraphTensor *output = [norm.graph normalizationWithTensor:norm.input
                                             meanTensor:mean varianceTensor:variance
                                             gammaTensor:norm.weight betaTensor:norm.bias
                                             epsilon:epsilon name:nil];
        norm.output = [norm.graph castTensor:output toType:gpu_dtypes[output_dtype].mps name:nil];
        gpu.normCache[key] = norm;
        return norm;
    }
}

int h3_gpu_group_norm(h3_gpu *opaque, h3_gpu_tensor *output, h3_gpu_tensor *input,
                        const h3_gpu_tensor *weight, const h3_gpu_tensor *bias,
                        uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                        uint32_t groups) {
    h3_gpu_dtype input_dtype = TENSOR(input).dtype;
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    if (TENSOR(weight).dtype != input_dtype || TENSOR(bias).dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t inout_count = (size_t)b * c * t * h * w;
    if (!h3_gpu_require_elements(gpu, output, inout_count, @"group_norm output") ||
        !h3_gpu_require_elements(gpu, input, inout_count, @"group_norm input") ||
        !h3_gpu_require_elements(gpu, weight, c, @"group_norm weight") ||
        !h3_gpu_require_elements(gpu, bias, c, @"group_norm bias") ||
        !h3_gpu_require_command(gpu)) return 0;
    H3Norm *norm = h3_gpu_group_norm_graph(gpu, output_dtype, input_dtype, b, c, t, h, w, groups);
    if (!norm) return 0;
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *output_data = h3_gpu_graph_data(
            output, norm.inoutShape, gpu_dtypes[output_dtype].mps, 0);
        MPSGraphTensorData *input_data = h3_gpu_graph_data(
            input, norm.inoutShape, gpu_dtypes[input_dtype].mps, 0);
        MPSGraphTensorData *weight_data = h3_gpu_graph_data(
            weight, norm.weightShape, gpu_dtypes[input_dtype].mps, 1);
        MPSGraphTensorData *bias_data = h3_gpu_graph_data(
            bias, norm.biasShape, gpu_dtypes[input_dtype].mps, 1);
        NSMutableDictionary *feeds = [@{norm.input: input_data,
                                        norm.weight: weight_data,
                                        norm.bias: bias_data} mutableCopy];
        NSDictionary *results = @{norm.output: output_data};
        @try {
            [norm.graph encodeToCommandBuffer:command feeds:feeds targetOperations:nil
                resultsDictionary:results executionDescriptor:nil];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph group norm failed: %@", exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    //h3_gpu_stats stats = gpu.stats;
    //stats.mps_conv_dispatches++;
    //gpu.stats = stats;
    return 1;
}

static H3Conv *h3_gpu_conv3d_graph(H3GPU *gpu, h3_gpu_dtype output_dtype, h3_gpu_dtype input_dtype,
                        uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                        uint32_t c_out, uint32_t groups,
                        uint32_t kernel_t, uint32_t kernel_h, uint32_t kernel_w,
                        uint32_t pad_t, uint32_t pad_h, uint32_t pad_w,
                        uint32_t output_t, uint32_t output_h, uint32_t output_w) {
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat:
            @"%u:%u:%u:%u:%u:%u:%u:%u:%u:%u:%u:%u:%u:%u:%u",
            output_dtype, input_dtype,
            b, c, t, h, w, c_out, groups,
            kernel_t, kernel_h, kernel_w,
            pad_t, pad_h, pad_w];
        H3Conv *cached = gpu.convCache[key];
        if (cached) return cached;
        H3Conv *conv = [[H3Conv alloc] init];
        conv.graph = [[MPSGraph alloc] init];
        // 5D Layout NCDHW: [B, C, D, H, W]
        conv.inputShape  = @[@(b), @(c), @(t), @(h), @(w)];
        // Weights Layout OIDHW: [Out_C, In_C, T, H, W]
        conv.weightShape = @[@(c_out), @(c / groups), @(kernel_t), @(kernel_h), @(kernel_w)];
        // Bias Layout NCDHW broadcast: [1, Out_C, 1, 1, 1]
        conv.biasShape   = @[@1, @(c_out), @1, @1, @1];
        // Output Shape NCDHW: [B, Out_C, Out_D, Out_H, Out_W]
        conv.outputShape = @[@(b), @(c_out), @(output_t), @(output_h), @(output_w)];
        conv.input  = [conv.graph placeholderWithShape:conv.inputShape  dataType:gpu_dtypes[input_dtype].mps name:nil];
        conv.weight = [conv.graph placeholderWithShape:conv.weightShape dataType:gpu_dtypes[input_dtype].mps name:nil];
        conv.bias   = [conv.graph placeholderWithShape:conv.biasShape   dataType:gpu_dtypes[input_dtype].mps name:nil];
        MPSGraphConvolution3DOpDescriptor *descriptor = [MPSGraphConvolution3DOpDescriptor
            descriptorWithStrideInX:1 strideInY:1 strideInZ:1
            dilationRateInX:1 dilationRateInY:1 dilationRateInZ:1
            groups:groups
            paddingLeft:pad_w paddingRight:pad_w
            paddingTop:pad_h paddingBottom:pad_h
            paddingFront:pad_t paddingBack:pad_t
            paddingStyle:MPSGraphPaddingStyleExplicit
            dataLayout:MPSGraphTensorNamedDataLayoutNCDHW
            weightsLayout:MPSGraphTensorNamedDataLayoutOIDHW];
        MPSGraphTensor *output = [conv.graph convolution3DWithSourceTensor:conv.input weightsTensor:conv.weight
                                                                descriptor:descriptor name:nil];
        output = [conv.graph additionWithPrimaryTensor:output secondaryTensor:conv.bias name:nil];
        conv.output = [conv.graph castTensor:output toType:gpu_dtypes[output_dtype].mps name:nil];
        gpu.convCache[key] = conv;
        return conv;
    }
}

int h3_gpu_conv3d(h3_gpu *opaque, h3_gpu_tensor *output, const h3_gpu_tensor *input,
                    const h3_gpu_tensor *weight, const h3_gpu_tensor *bias,
                    uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                    uint32_t c_out, uint32_t groups,
                    uint32_t kernel_t, uint32_t kernel_h, uint32_t kernel_w,
                    uint32_t pad_t, uint32_t pad_h, uint32_t pad_w) {
    if (!b || !c || !t || !h || !w || !c_out ||
        !kernel_t || !kernel_h || !kernel_w)
        return 0;
    h3_gpu_dtype input_dtype = TENSOR(input).dtype;
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    if (TENSOR(weight).dtype != input_dtype || TENSOR(bias).dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    // Output dimension formula accounting for explicit padding on both ends
    uint32_t stride_t = 1, stride_h = 1, stride_w = 1;
    uint32_t output_t = (t + 2 * pad_t - kernel_t) / stride_t + 1;
    uint32_t output_h = (h + 2 * pad_h - kernel_h) / stride_h + 1;
    uint32_t output_w = (w + 2 * pad_w - kernel_w) / stride_w + 1;
    size_t input_count  = (size_t)b * c * t * h * w;
    size_t weight_count = (size_t)c_out * (c / groups) * kernel_t * kernel_h * kernel_w;
    size_t output_count = (size_t)b * c_out * output_t * output_h * output_w;
    if (!h3_gpu_require_elements(gpu, output, output_count, @"conv3d output") ||
        !h3_gpu_require_elements(gpu, input, input_count, @"conv3d input") ||
        !h3_gpu_require_elements(gpu, weight, weight_count, @"conv3d weight") ||
        !h3_gpu_require_elements(gpu, bias, c_out, @"conv3d bias") ||
        !h3_gpu_require_command(gpu)) return 0;
    H3Conv *conv = h3_gpu_conv3d_graph(
        gpu, output_dtype, input_dtype,
        b, c, t, h, w, c_out, groups,
        kernel_t, kernel_h, kernel_w,
        pad_t, pad_h, pad_w,
        output_t, output_h, output_w);
    if (!conv) return 0;
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *input_data = h3_gpu_graph_data(
            input, conv.inputShape, gpu_dtypes[input_dtype].mps, 0);
        MPSGraphTensorData *weight_data = h3_gpu_graph_data(
            weight, conv.weightShape, gpu_dtypes[input_dtype].mps, 1);
        MPSGraphTensorData *bias_data = h3_gpu_graph_data(
            bias, conv.biasShape, gpu_dtypes[input_dtype].mps, 1);
        MPSGraphTensorData *output_data = h3_gpu_graph_data(
            output, conv.outputShape, gpu_dtypes[output_dtype].mps, 0);
        NSMutableDictionary *feeds = [@{conv.input: input_data,
                                        conv.weight: weight_data,
                                        conv.bias: bias_data} mutableCopy];
        NSDictionary *results = @{conv.output: output_data};
        @try {
            [conv.graph encodeToCommandBuffer:command feeds:feeds targetOperations:nil
                            resultsDictionary:results executionDescriptor:nil];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph conv3d failed: %@", exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    h3_gpu_stats stats = gpu.stats;
    stats.mps_conv_dispatches++;
    gpu.stats = stats;
    return 1;
}

static H3Embed *h3_gpu_scale_embed_graph(H3GPU *gpu, h3_gpu_dtype output_dtype, h3_gpu_dtype input_dtype,
                                         uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w) {
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat: @"%u:%u:%u:%u:%u", b, c, t, h, w];
        H3Embed *cached = gpu.embedCache[key];
        if (cached) return cached;
        H3Embed *emb = [[H3Embed alloc] init];
        emb.graph = [[MPSGraph alloc] init];
        emb.inoutShape  = @[@(b), @(c), @(t), @(h), @(w)];
        uint32_t c_emb = c * 2;
        emb.embedShape = @[ @1, @(c_emb), @1, @1, @1 ];
        emb.input = [emb.graph placeholderWithShape:emb.inoutShape dataType:gpu_dtypes[input_dtype].mps name:nil];
        emb.embed = [emb.graph placeholderWithShape:emb.embedShape dataType:gpu_dtypes[input_dtype].mps name:nil];
        // Slice scale: [B, 0 : channels, 1, 1, 1]
        MPSGraphTensor *scale = [emb.graph sliceTensor:emb.embed dimension:1 start:0 length:c name:nil];
        // Slice shift: [B, channels : channels, 1, 1, 1]
        MPSGraphTensor *shift = [emb.graph sliceTensor:emb.embed dimension:1 start:c length:c name:nil];
        // Create constant 1.0 scalar in bfloat16: (1.0 + scale)
        MPSGraphTensor *one = [emb.graph constantWithScalar:1.0 dataType:gpu_dtypes[input_dtype].mps];
        MPSGraphTensor *one_plus_scale = [emb.graph additionWithPrimaryTensor:scale secondaryTensor:one name:nil];
        // Modulate tensor: scaled = input * (1.0 + scale)
        MPSGraphTensor *scaled = [emb.graph multiplicationWithPrimaryTensor:emb.input secondaryTensor:one_plus_scale name:nil];
        // Add shift: output = scaled + shift
        MPSGraphTensor *output = [emb.graph additionWithPrimaryTensor:scaled secondaryTensor:shift name:nil];
        emb.output = [emb.graph castTensor:output toType:gpu_dtypes[output_dtype].mps name:nil];
        gpu.embedCache[key] = emb;
        return emb;
    }
}

int h3_gpu_scale_embed(h3_gpu *opaque, h3_gpu_tensor *output, h3_gpu_tensor *input, const h3_gpu_tensor *embed,
                    uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w) {
    if (!b || !c || !t || !h || !w) return 0;
    h3_gpu_dtype input_dtype = TENSOR(input).dtype;
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    if (TENSOR(embed).dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t inout_count = (size_t)b * c * t * h * w;
    size_t embed_count = (size_t)c * 2;
    if (!h3_gpu_require_elements(gpu, output, inout_count, @"scale_embed output") ||
        !h3_gpu_require_elements(gpu, input, inout_count, @"scale_embed input") ||
        !h3_gpu_require_elements(gpu, embed, embed_count, @"scale_embed embed") ||
        !h3_gpu_require_command(gpu)) return 0;
    H3Embed *emb = h3_gpu_scale_embed_graph(gpu, output_dtype, input_dtype, b, c, t, h, w);
    if (!emb) return 0;
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *output_data = h3_gpu_graph_data(
            output, emb.inoutShape, gpu_dtypes[output_dtype].mps, 0);
        MPSGraphTensorData *input_data = h3_gpu_graph_data(
            input, emb.inoutShape, gpu_dtypes[input_dtype].mps, 0);
        MPSGraphTensorData *embed_data = h3_gpu_graph_data(
            embed, emb.embedShape, gpu_dtypes[input_dtype].mps, 0);
        NSMutableDictionary *feeds = [@{emb.input: input_data,
                                        emb.embed: embed_data} mutableCopy];
        NSDictionary *results = @{emb.output: output_data};
        @try {
            [emb.graph encodeToCommandBuffer:command feeds:feeds targetOperations:nil
                            resultsDictionary:results executionDescriptor:nil];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph scale embed failed: %@", exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    //h3_gpu_stats stats = gpu.stats;
    //stats.mps_conv_dispatches++;
    //gpu.stats = stats;
    return 1;
}

static inline H3Pad *h3_gpu_temporal_pad_graph(H3GPU *gpu, h3_gpu_dtype output_dtype, h3_gpu_dtype input_dtype,
                                    uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                                    uint32_t overlap) {
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat:@"%u:%u:%u:%u:%u:%u:%u:%u",
            output_dtype, input_dtype,
            b, c, t, h, w, overlap];
        H3Pad *cached = gpu.padCache[key];
        if (cached) return cached;
        H3Pad *pad = [[H3Pad alloc] init];
        pad.graph = [[MPSGraph alloc] init];
        pad.inputShape = @[ @(b), @(c), @(t), @(h), @(w) ];
        uint32_t t_pad = t + (overlap * 2);
        pad.outputShape = @[@(b), @(c), @(t_pad), @(h), @(w)];
        pad.input = [pad.graph placeholderWithShape:pad.inputShape dataType:gpu_dtypes[input_dtype].mps name:nil];
        NSArray<NSNumber *> *leftPadding  = @[@0, @0, @(overlap), @0, @0];
        NSArray<NSNumber *> *rightPadding = @[ @0, @0, @(overlap), @0, @0 ];
        MPSGraphTensor *output = [pad.graph padTensor:pad.input withPaddingMode:MPSGraphPaddingModeClampToEdge
                                    leftPadding:leftPadding rightPadding:rightPadding constantValue:0.0 name:nil];
        pad.output = [pad.graph castTensor:output toType:gpu_dtypes[output_dtype].mps name:nil];
        gpu.padCache[key] = pad;
        return pad;
    }
}

int h3_gpu_temporal_pad(h3_gpu *opaque, h3_gpu_tensor *output, const h3_gpu_tensor *input,
                            uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                            uint32_t overlap) {
    h3_gpu_dtype input_dtype = TENSOR(input).dtype;
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    H3GPU *gpu = GPU(opaque);
    size_t output_count = (size_t)b * c * (t + overlap * 2) * h * w;
    size_t input_count = (size_t)b * c * t * h * w;
    if (!h3_gpu_require_elements(gpu, output, output_count, @"pad output") ||
        !h3_gpu_require_elements(gpu, input, input_count, @"pad input") ||
        !h3_gpu_require_command(gpu)) return 0;
    H3Pad *pad = h3_gpu_temporal_pad_graph(gpu, output_dtype, input_dtype, b, c, t, h, w, overlap);
    if (!pad) return 0;
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *output_data = h3_gpu_graph_data(
            output, pad.outputShape, gpu_dtypes[output_dtype].mps, 0);
        MPSGraphTensorData *input_data = h3_gpu_graph_data(
            input, pad.inputShape, gpu_dtypes[input_dtype].mps, 0);
        NSMutableDictionary *feeds = [@{pad.input: input_data} mutableCopy];
        NSDictionary *results = @{pad.output: output_data};
        @try {
            [pad.graph encodeToCommandBuffer:command feeds:feeds
                targetOperations:nil resultsDictionary:results
                executionDescriptor:nil];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph temporal pad failed: %@", exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    //h3_gpu_stats stats = gpu.stats;
    //stats.mps_conv_dispatches++;
    //gpu.stats = stats;
    return 1;
}

static inline H3Slice *h3_gpu_temporal_slice_graph(H3GPU *gpu, h3_gpu_dtype output_dtype, h3_gpu_dtype input_dtype,
                                    uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                                    uint32_t start, uint32_t end) {
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat:@"%u:%u:%u:%u:%u:%u:%u:%u:%u",
            output_dtype, input_dtype,
            b, c, t, h, w, start, end];
        H3Slice *cached = gpu.sliceCache[key];
        if (cached) return cached;
        H3Slice *slice = [[H3Slice alloc] init];
        slice.graph = [[MPSGraph alloc] init];
        slice.inputShape = @[ @(b), @(c), @(t), @(h), @(w) ];
        uint32_t count = end - start;
        slice.outputShape = @[@(b), @(c), @(count), @(h), @(w)];
        slice.input = [slice.graph placeholderWithShape:slice.inputShape dataType:gpu_dtypes[input_dtype].mps name:nil];
        NSArray<NSNumber *> *starts  = @[ @(0), @(0), @(start), @(0), @(0) ];
        NSArray<NSNumber *> *ends    = @[ @(b), @(c), @(end),   @(h), @(w) ];
        NSArray<NSNumber *> *strides = @[ @(1), @(1), @(1),     @(1), @(1) ];
        MPSGraphTensor *output = [slice.graph sliceTensor:slice.input
                                    starts:starts ends:ends strides:strides name:nil];
        slice.output = [slice.graph castTensor:output toType:gpu_dtypes[output_dtype].mps name:nil];
        gpu.sliceCache[key] = slice;
        return slice;
    }
}

int h3_gpu_temporal_slice(h3_gpu *opaque, h3_gpu_tensor *output, const h3_gpu_tensor *input,
                            uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                            uint32_t start, uint32_t end) {
    h3_gpu_dtype input_dtype = TENSOR(input).dtype;
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    H3GPU *gpu = GPU(opaque);
    size_t output_count = (size_t)b * c * (end - start) * h * w;
    size_t input_count = (size_t)b * c * t * h * w;
    if (!h3_gpu_require_elements(gpu, output, output_count, @"slice output") ||
        !h3_gpu_require_elements(gpu, input, input_count, @"slice input") ||
        !h3_gpu_require_command(gpu)) return 0;
    H3Slice *slice = h3_gpu_temporal_slice_graph(gpu, output_dtype, input_dtype, b, c, t, h, w, start, end);
    if (!slice) return 0;
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *output_data = h3_gpu_graph_data(
            output, slice.outputShape, gpu_dtypes[output_dtype].mps, 0);
        MPSGraphTensorData *input_data = h3_gpu_graph_data(
            input, slice.inputShape, gpu_dtypes[input_dtype].mps, 0);
        NSMutableDictionary *feeds = [@{slice.input: input_data} mutableCopy];
        NSDictionary *results = @{slice.output: output_data};
        @try {
            [slice.graph encodeToCommandBuffer:command feeds:feeds
                targetOperations:nil resultsDictionary:results
                executionDescriptor:nil];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph temporal slice failed: %@", exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    //h3_gpu_stats stats = gpu.stats;
    //stats.mps_conv_dispatches++;
    //gpu.stats = stats;
    return 1;
}

static H3Blend *h3_gpu_temporal_blend_graph(H3GPU *gpu, h3_gpu_dtype output_dtype, h3_gpu_dtype input_dtype,
                                        uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                                        uint32_t t_chunk,
                                        uint32_t overlap_start, uint32_t overlap_end,
                                        uint32_t offset) {
    @autoreleasepool {
        NSString *key = [NSString stringWithFormat:@"%u:%u:%u:%u:%u:%u:%u:%u:%u:%u:%u",
            output_dtype, input_dtype,
            b, c, t, h, w, t_chunk, overlap_start, overlap_end, offset];
        H3Blend *cached = gpu.blendCache[key];
        if (cached) return cached;
        H3Blend *blend = [[H3Blend alloc] init];
        blend.graph = [[MPSGraph alloc] init];
        blend.inoutShape  = @[@(b), @(c), @(t), @(h), @(w)];
        blend.chunkShape  = @[@(b), @(c), @(t_chunk), @(h), @(w)];
        blend.input = [blend.graph placeholderWithShape:blend.inoutShape dataType:gpu_dtypes[input_dtype].mps name:nil];
        blend.chunk = [blend.graph placeholderWithShape:blend.chunkShape dataType:gpu_dtypes[input_dtype].mps name:nil];
        // TODO: Cosine overlap instead of linear: start = ((1 - cos(coords * pi/overlap)) / 2) and end = ((1 + cos(coords * pi/overlap)) / 2)
        MPSGraphTensor *chunk = blend.chunk;
        // Start overlap
        if (overlap_start > 0) {
            NSArray<NSNumber *> *overlapShape = @[@1, @1, @(overlap_start), @1, @1];
            MPSGraphTensor *coords = [blend.graph coordinateAlongAxis:2 withShape:overlapShape name:nil];
            coords = [blend.graph castTensor:coords toType:gpu_dtypes[input_dtype].mps name:nil];
            MPSGraphTensor *one = [blend.graph constantWithScalar:1.0f dataType:gpu_dtypes[input_dtype].mps];
            MPSGraphTensor *numer = [blend.graph additionWithPrimaryTensor:coords secondaryTensor:one name:nil];
            MPSGraphTensor *denom = [blend.graph constantWithScalar:(float)(overlap_start + 1) dataType:gpu_dtypes[input_dtype].mps];
            MPSGraphTensor *ramp = [blend.graph divisionWithPrimaryTensor:numer secondaryTensor:denom name:nil];
            MPSGraphTensor *chunk_slice = [blend.graph sliceTensor:chunk dimension:2 start:0 length:overlap_start name:nil];
            MPSGraphTensor *chunk_slice_weighted = [blend.graph multiplicationWithPrimaryTensor:chunk_slice secondaryTensor:ramp name:nil];
            NSArray<NSNumber *> *starts = @[@0, @0, @0, @0, @0];
            NSArray<NSNumber *> *ends = @[@(b), @(c), @(overlap_start), @(h), @(w)];
            NSArray<NSNumber *> *strides = @[@1, @1, @1, @1, @1];
            chunk = [blend.graph sliceUpdateDataTensor:chunk updateTensor:chunk_slice_weighted starts:starts ends:ends strides:strides name:nil];
        }
        // End overlap
        if (overlap_end > 0) {
            NSArray<NSNumber *> *overlapShape = @[@1, @1, @(overlap_end), @1, @1];
            MPSGraphTensor *coords = [blend.graph coordinateAlongAxis:2 withShape:overlapShape name:nil];
            coords = [blend.graph castTensor:coords toType:MPSDataTypeBFloat16 name:nil];
            MPSGraphTensor *one = [blend.graph constantWithScalar:1.0f dataType:gpu_dtypes[input_dtype].mps];
            MPSGraphTensor *numer = [blend.graph additionWithPrimaryTensor:coords secondaryTensor:one name:nil];
            MPSGraphTensor *denom = [blend.graph constantWithScalar:(float)(overlap_end + 1) dataType:gpu_dtypes[input_dtype].mps];
            MPSGraphTensor *ramp = [blend.graph divisionWithPrimaryTensor:numer secondaryTensor:denom name:nil];
            MPSGraphTensor *ramp_dec = [blend.graph subtractionWithPrimaryTensor:one secondaryTensor:ramp name:nil];
            uint32_t overlap_offset = t_chunk - overlap_end;
            MPSGraphTensor *chunk_slice = [blend.graph sliceTensor:chunk dimension:2 start:overlap_offset length:overlap_end name:nil];
            MPSGraphTensor *chunk_slice_weighted = [blend.graph multiplicationWithPrimaryTensor:chunk_slice secondaryTensor:ramp_dec name:nil];
            NSArray<NSNumber *> *starts  = @[@0, @0, @(overlap_offset), @0, @0];
            NSArray<NSNumber *> *ends    = @[@(b), @(c), @(t_chunk), @(h), @(w)];
            NSArray<NSNumber *> *strides = @[@1, @1, @1, @1, @1];
            chunk = [blend.graph sliceUpdateDataTensor:chunk updateTensor:chunk_slice_weighted starts:starts ends:ends strides:strides name:nil];
        }
        // Update output with windowed chunk
        MPSGraphTensor *slice = [blend.graph sliceTensor:blend.input dimension:2 start:offset length:t_chunk name:nil];
        MPSGraphTensor *slice_update = [blend.graph additionWithPrimaryTensor:slice secondaryTensor:chunk name:nil];
        NSArray<NSNumber *> *starts  = @[@0, @0, @(offset), @0, @0];
        NSArray<NSNumber *> *ends    = @[@(b), @(c), @(offset + t_chunk), @(h), @(w)];
        NSArray<NSNumber *> *strides = @[@1, @1, @1, @1, @1];
        MPSGraphTensor *output = [blend.graph sliceUpdateDataTensor:blend.input updateTensor:slice_update
                                                starts:starts ends:ends strides:strides name:nil];
        blend.output = [blend.graph castTensor:output toType:gpu_dtypes[output_dtype].mps name:nil];
        gpu.blendCache[key] = blend;
        return blend;
    }
}

int h3_gpu_temporal_blend(h3_gpu *opaque, h3_gpu_tensor *inout, const h3_gpu_tensor *chunk,
                    uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                    uint32_t t_chunk,
                    uint32_t overlap_start, uint32_t overlap_end,
                    uint32_t offset) {
    if (!b || !c || !t || !h || !w || !t_chunk) return 0;
    h3_gpu_dtype input_dtype = TENSOR(inout).dtype;
    h3_gpu_dtype output_dtype = TENSOR(inout).dtype;
    if (TENSOR(chunk).dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t inout_count = (size_t)b * c * t * h * w;
    size_t chunk_count = (size_t)b * c * t_chunk * h * w;
    if (!h3_gpu_require_elements(gpu, inout, inout_count, @"blend inout") ||
        !h3_gpu_require_elements(gpu, chunk, chunk_count, @"blend chunk") ||
        !h3_gpu_require_command(gpu)) return 0;
    H3Blend *blend = h3_gpu_temporal_blend_graph(gpu, output_dtype, input_dtype, b, c, t, h, w, t_chunk, overlap_start, overlap_end, offset);
    if (!blend) return 0;
    @autoreleasepool {
        MPSCommandBuffer *command = h3_gpu_mps_command(gpu);
        MPSGraphTensorData *output_data = h3_gpu_graph_data(
            inout, blend.inoutShape, gpu_dtypes[output_dtype].mps, 0);
        MPSGraphTensorData *input_data = h3_gpu_graph_data(
            inout, blend.inoutShape, gpu_dtypes[input_dtype].mps, 0);
        MPSGraphTensorData *chunk_data = h3_gpu_graph_data(
            chunk, blend.chunkShape, gpu_dtypes[input_dtype].mps, 0);
        NSMutableDictionary *feeds = [@{blend.input: input_data,
                                        blend.chunk: chunk_data} mutableCopy];
        NSDictionary *results = @{blend.output: output_data};
        @try {
            [blend.graph encodeToCommandBuffer:command feeds:feeds targetOperations:nil
                            resultsDictionary:results executionDescriptor:nil];
        } @catch (NSException *exception) {
            h3_gpu_set_error(gpu, @"MPSGraph blend failed: %@", exception.reason);
            return 0;
        }
        gpu.command = command.rootCommandBuffer;
    }
    //h3_gpu_stats stats = gpu.stats;
    //stats.mps_conv_dispatches++;
    //gpu.stats = stats;
    return 1;
}
