#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "h3_dev.h"
#include "h3_gpu.h"
#include "h3_host.h"
#include "h3_metal.h"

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
    size_t size;
    NSString *str;
} gpu_dtype;

static gpu_dtype gpu_dtypes[] = {
    { 4, @"f32" },    // H3_GPU_F32
    { 2, @"bf16" },   // H3_GPU_BF32
    { 1, @"i8" },     // H3_GPU_I8
    { 4, @"u32" },    // H3_GPU_U32
    { 2, @"f16" },    // H3_GPU_F16
};

@class H3GPU;
@interface H3Tensor : NSObject
@property(nonatomic, strong) id<MTLBuffer> buffer;
@property(nonatomic) size_t elements;
@property(nonatomic) size_t bytes;
@property(nonatomic) h3_gpu_dtype dtype;
@property(nonatomic, weak) H3GPU *owner;
@end
@implementation H3Tensor
@end

// Cached scratch for the un-fused MLP splits (FC1 / SwiGLU / FC2 as
// separate dispatches; f16 scale-256 and bf16 variants share the class,
// keyed by dtype): one entry per shape, kept for the GPU lifetime
// so the big intermediates are allocated once. Released with the cache
// at teardown; the diagnostic live-bytes stat is not decremented per
// tensor (teardown-only). Slots that a variant does not use stay nil.
@interface H3MLPSplit : NSObject
@property(nonatomic, strong) H3Tensor *input; // rows * input_dim, f16
@property(nonatomic, strong) H3Tensor *fc1;   // rows * hidden_dim * 2, f16
@property(nonatomic, strong) H3Tensor *act;   // rows * hidden_dim, f16
@property(nonatomic, strong) H3Tensor *fc2;   // rows * output_dim, f16
@end
@implementation H3MLPSplit
@end

// Cached scratch for the un-fused scale-64 linear (input scale, matmul,
// epilogue): one entry per shape, kept for the GPU lifetime so the
// intermediates are allocated once. Released with the cache at teardown.
@interface H3LinearSplit : NSObject
@property(nonatomic, strong) H3Tensor *input;  // rows * input_dim, f16 (scaled)
@property(nonatomic, strong) H3Tensor *matmul; // rows * output_dim, f16
@end
@implementation H3LinearSplit
@end

// Cached scratch for the SDPA flash V^T staging ([head, dim, token],
// tokens padded to a multiple of 32): one entry per (sequence, heads),
// kept for the GPU lifetime so the staging buffer is allocated once and
// reused by every block and step. Released with the caches at teardown.
@interface H3SDPAFlash : NSObject
@property(nonatomic, strong) H3Tensor *vt;
@end
@implementation H3SDPAFlash
@end

@interface H3GPU : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLLibrary> library;
@property(nonatomic, strong) id<MTLCommandBuffer> command;
@property(nonatomic, strong) NSMutableArray<id<MTLCommandBuffer>> *inflightCommands;
@property(nonatomic, strong) NSDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
@property(nonatomic, strong) NSMutableDictionary<NSString *, H3MLPSplit *> *mlpSplitCache;
@property(nonatomic, strong) NSMutableDictionary<NSString *, H3LinearSplit *> *linearSplitCache;
@property(nonatomic, strong) NSMutableDictionary<NSString *, H3SDPAFlash *> *sdpaFlashCache;
@property(nonatomic, strong) NSMutableDictionary<NSString *, H3Tensor *> *mmaInputPadCache;
@property(nonatomic, copy) NSString *lastError;
@property(nonatomic) h3_gpu_stats stats;
@property(nonatomic, copy) NSString *profileLabel;
@property(nonatomic) BOOL tensorOpsEnabled;
@property(nonatomic) NSUInteger tensorOpsMode;
@property(nonatomic) int gpuFamily;
@property(nonatomic) h3_gpu_caps caps;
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

static double h3_gpu_now(void) {
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time) != 0) return 0.0;
    return (double)time.tv_sec + (double)time.tv_nsec * 1e-9;
}

/* Process-wide profiling flag, set from the config "profile" key by the
 * orchestration layer (h3_generate). Replaces the old H3_PROFILE env
 * var: config is the single source of truth, so a saved config fully
 * describes a run. */
static int h3_gpu_profile_flag = 0;

void h3_gpu_profile_set_enabled(int enabled) {
    h3_gpu_profile_flag = enabled != 0;
}

int h3_gpu_profile_is_enabled(void) {
    return h3_gpu_profile_flag;
}

static int h3_gpu_profile_enabled(void) {
    return h3_gpu_profile_flag;
}

/* Process-wide tensor-ops policy, set from the config use-tensor-ops /
 * tensor-ops-mode keys by the orchestration layer (h3_generate); it
 * replaced the old H3_NAX env var. The library cache compiles tensor-ops
 * kernels on any apple10 hardware; this policy decides whether instances
 * use them at all, and in which mode (the runtime mode bits: 2 = attn,
 * 3 = qkv-attn, 4 = qkv, 5 = mlp). Defaults match the old H3_NAX
 * default: enabled, mode qkv-attn. */
static int h3_gpu_tensor_ops_policy_enabled = 1;
static NSUInteger h3_gpu_tensor_ops_policy_mode = 3;

void h3_gpu_set_tensor_ops_policy(int enabled, unsigned mode) {
    h3_gpu_tensor_ops_policy_enabled = enabled != 0;
    h3_gpu_tensor_ops_policy_mode = mode;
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
        "direct=%llu mma_linear=%llu\n",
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
        (unsigned long long)h3_gpu_counter_delta(value.mma_linear_dispatches,
                                                 start.mma_linear_dispatches));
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
        /* %zu, not %@: the counts are size_t primitives — passing them
         * to object placeholders made CFString dereference the raw
         * integers as pointers and segfault here, turning every
         * too-small decline into a crash instead of an error. */
        h3_gpu_set_error(gpu, @"%@ tensor too small (%zu < %zu)", label,
                         TENSOR(tensor).elements, elements);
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

/* Caps-aware kernel-name suffix (docs/bf16-native.md): bf16 is the
 * one dtype with two kernel forms — the native bfloat kernels (real
 * MSL bfloat storage, hardware conversions) for family 9+, and the
 * bf16-emu kernels (ushort storage, f32-widened math through the bit
 * helpers) for the families without a working bfloat path. Generic
 * per-element ops build their names through this helper so apple9+
 * never runs an emu kernel. Cast/conversion ops keep the raw
 * gpu_dtypes suffix: their names encode dtype pairs, not variants. */
static NSString *h3_gpu_dtype_kernel_suffix(const H3GPU *gpu,
                                            h3_gpu_dtype dtype) {
    if (dtype == H3_GPU_BF16 && !gpu.caps.apple9) return @"bf16_emu";
    return gpu_dtypes[dtype].str;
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

/* K7 increment 6: the threadgroup-count sibling of h3_gpu_dispatch_custom
 * for kernels that reduce within a threadgroup (the first arg is a
 * threadgroup count, not a total thread count — dispatch_custom's
 * dispatchThreads is total-thread semantics and must not be reused for
 * these). */
static inline int h3_gpu_dispatch_threadgroups(H3GPU *gpu, NSString *name,
                              MTLSize threadgroups, MTLSize threads,
                              void (^bindings)(id<MTLComputeCommandEncoder>)) {
    if (!h3_gpu_require_command(gpu)) return 0;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, name);
    if (!pipeline) return 0;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        bindings(encoder);
        [encoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threads];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

/* --------------------------------------------------------------------- */
/* GPU family detection and the compile-once kernel library.               */
/*                                                                         */
/* Every h3_gpu shares the system default Metal device and the same shader */
/* source, and compiling h3_shaders.metal costs seconds, so the first      */
/* h3_gpu_create compiles it and every later instance reuses the result.   */
/* Family detection runs before compilation so the source's family         */
/* conditionals (H3_GPU_FAMILY, H3_METAL_HAS_TENSOR) see the real device   */
/* instead of a device-name guess. The cache holds its own strong          */
/* references for the process lifetime, so per-instance teardown           */
/* (library = nil) never frees a library another instance still uses.      */

/* E8.1: the longest sequence still handed to the device-direct f16
 * flash kernel (256 threads, K read from device, V from the V^T
 * pre-pass) instead of the staged one (128 threads, K/V staged per
 * threadgroup). Direct is ahead from 128 through 16,384 (+38% at 128,
 * +14% at 4,096, +9.4% at the production 8,009), a wash at ~15,360,
 * and collapsed by 24,576 (−8.4%) once a head's K/V falls out of
 * cache. See docs/kernel-rewrite-plan.md §4b E8.1. Superseded by K7
 * increment 15b: the eight-sg staged f16 kernel is the default route
 * at every sequence now (it beats both incumbents everywhere); the
 * boundary is kept for the A/B hatches' history. */
#define H3_FLASH_F16_DIRECT_MAX 16384u

/* E11.1: the same boundary for bf16, and it is four times further out.
 * The two direct kernels are structurally identical (256 threads, K
 * from device, V from the V^T pre-pass) and start at nearly the same
 * rate (f16 7.53 TF at 4,096, bf16 6.78), so what differs is the floor
 * they fall to: Apple7 has no bf16 matrix unit, so bf16 runs fp32 FMA
 * and its staged kernel ceiling is 4.56 TF against f16's 6.73. Direct
 * surrenders that 1.48x factor by ~18k for f16 and by ~70k for bf16.
 * Measured (TF, best of 1 submit at 65,536+):
 *
 *      S        direct   staged
 *    16,384      6.73     4.55
 *    32,768      6.26     4.55
 *    57,600      4.83     4.57
 *    65,536      4.78     4.57   <- direct still +4.6% here
 *    81,920      4.27     4.57   <- staged takes it
 *   131,072      2.78     4.57   <- staged +64%
 *
 * 65,536 is deliberately a little early, exactly as 16,384 is for f16
 * (whose true crossing sits between 17,408 and 18,432): a round power
 * of two, ~7% below the measured one, so the boundary never hands a
 * long sequence to the slower structure by much. Production S is 8,009
 * and this routing does not fire on the current model; it is insurance
 * for long sequences, where direct's per-simdgroup K/V re-reads fall
 * out of cache and cost it 2.4x by 131,072. See docs/kernel-
 * rewrite-plan.md §4b E11.1. */
#define H3_FLASH_BF16_DIRECT_MAX 65536u

static NSLock *library_cache_lock(void) {
    static NSLock *lock;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ lock = [[NSLock alloc] init]; });
    return lock;
}

static id<MTLDevice> s_library_device = nil;
static NSString *s_library_path = nil;
static id<MTLLibrary> s_library = nil;
static int s_library_family = 0;
static BOOL s_library_tensor_ops = NO;

/* Return the process-shared compiled kernel library for (device, path),
 * compiling it exactly once. Tensor-ops kernels compile whenever the
 * hardware supports them (apple10); whether instances use them, and in
 * which mode, is the tensor-ops policy (h3_gpu_set_tensor_ops_policy),
 * applied per instance at creation. On tensor-ops compile failure, retry
 * without them: an older runtime must retain the ordinary direct
 * Metal implementation. Returns nil with *error set on failure. */
static id<MTLLibrary> h3_library_cache_acquire(id<MTLDevice> device,
                                               NSString *path,
                                               int *family,
                                               BOOL *tensor_ops,
                                               NSError **error) {
    NSLock *lock = library_cache_lock();
    [lock lock];
    if (s_library && s_library_device == device &&
        [s_library_path isEqualToString:path]) {
        *family = s_library_family;
        *tensor_ops = s_library_tensor_ops;
        [lock unlock];
        return s_library;
    }
    *family = h3_metal_device_family((__bridge void *)device);
    h3_gpu_caps caps;
    h3_metal_device_caps((__bridge void *)device, &caps);
    BOOL wantsTensorOps = caps.apple10;
    NSString *source = [NSString stringWithContentsOfFile:path
                                                 encoding:NSUTF8StringEncoding
                                                    error:error];
    id<MTLLibrary> library = nil;
    if (source) {
        MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
        options.mathMode = MTLMathModeSafe;
        NSString *familyMacro = [NSString stringWithFormat:@"%d", *family];
        NSMutableDictionary<NSString *, NSString *> *macros =
            [@{ @"H3_GPU_FAMILY": familyMacro } mutableCopy];
        if (wantsTensorOps)
            macros[@"H3_METAL_HAS_TENSOR"] = @"1";
        options.preprocessorMacros = macros;
        library = [device newLibraryWithSource:source options:options error:error];
        if (library && wantsTensorOps) {
            *tensor_ops = YES;
        } else {
            *tensor_ops = NO;
        }
        if (!library && wantsTensorOps) {
            /* TensorOps is optional: an older runtime must retain the
             * ordinary direct Metal implementation. */
            options.preprocessorMacros = @{ @"H3_GPU_FAMILY": familyMacro };
            *error = nil;
            library = [device newLibraryWithSource:source options:options error:error];
            *tensor_ops = NO;
        }
    }
    if (library) {
        s_library_device = device;
        s_library_path = path;
        s_library = library;
        s_library_family = *family;
        s_library_tensor_ops = *tensor_ops;
    }
    [lock unlock];
    return library;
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
        gpu.inflightCommands = [NSMutableArray array];
        gpu.mlpSplitCache = [NSMutableDictionary dictionary];
        gpu.linearSplitCache = [NSMutableDictionary dictionary];
        gpu.sdpaFlashCache = [NSMutableDictionary dictionary];
        gpu.mmaInputPadCache = [NSMutableDictionary dictionary];
        // K7 inc 32: the MPSGraph SDPA/conv graph caches are gone with
        // the graph itself; the native scratch caches above (MLP/linear
        // splits, flash V^T staging, MMA input padding) are allocated
        // once per GPU and released at teardown.
        if (!gpu.device || !gpu.queue) {
            if (error && error_size) snprintf(error, error_size, "cannot initialize Metal");
            return NULL;
        }
        if (h3_dev_get()->dev_debug_gpu_memory) {
            fprintf(stderr, "h3: Metal live allocation at GPU startup: "
                    "%.3f GiB\n", (double)gpu.device.currentAllocatedSize /
                    (1024.0 * 1024.0 * 1024.0));
        }
        const char *source_path = shader_source_path ? shader_source_path :
                                                       "h3_shaders.metal";
        NSString *path = [NSString stringWithUTF8String:source_path];
        if (!path) {
            if (error && error_size)
                snprintf(error, error_size, "invalid shader source path");
            return NULL;
        }
        NSError *libraryError = nil;
        int family = 0;
        BOOL tensorOps = NO;
        gpu.library = h3_library_cache_acquire(gpu.device, path, &family,
                                               &tensorOps, &libraryError);
        if (!gpu.library) {
            if (error && error_size) {
                const char *description = libraryError.localizedDescription.UTF8String;
                snprintf(error, error_size, "cannot compile %s: %s",
                         source_path, description ? description : "unknown error");
            }
            return NULL;
        }
        gpu.gpuFamily = family;
        /* Queried once per instance, right after the family lands: the
         * capabilities the kernel dispatch branches on (native bf16 vs
         * bf16-emu, int8 NAX tensor ops), instead of re-deriving them
         * from the family integer at every check site. */
        h3_gpu_caps caps;
        h3_metal_device_caps((__bridge void *)gpu.device, &caps);
        gpu.caps = caps;
        /* Apple7 (M1) is the assumed floor: the register-MMA linear and
         * conv tiles, the conv surfaces, and the f32/bf16/f16 paths all
         * key off family >= 7, and nothing below it can run the model.
         * One check here replaces the per-op !apple7 declines — on an
         * unsupported device (e.g. an Intel Mac's AMD GPU) the per-op
         * form would silently fall back op by op instead of failing
         * clearly at startup. The only capability checks kept past the
         * floor are real hardware differences, not ceilings on what a
         * newer family may run: apple9 (native bf16 vs the bf16-emu
         * route) and apple10 (the int8 NAX tensor-ops surface, opt-in
         * via the tensor-ops policy). Every other op is family-forward:
         * apple9/apple10 run the apple7 kernels unchanged. */
        if (!caps.apple7) {
            if (error && error_size)
                snprintf(error, error_size,
                         "h3 requires an Apple7-family GPU (M1) or newer; "
                         "this device reports family %d", family);
            return NULL;
        }
        /* The hardware compiled tensor-ops kernels (apple10); whether
         * this instance uses them, and in which mode, is the process
         * tensor-ops policy set from the config use-tensor-ops /
         * tensor-ops-mode keys (h3_gpu_set_tensor_ops_policy). */
        gpu.tensorOpsEnabled = tensorOps &&
            h3_gpu_tensor_ops_policy_enabled;
        gpu.tensorOpsMode = tensorOps ? h3_gpu_tensor_ops_policy_mode : 0;
        NSMutableArray<NSString *> *names = [@[
            @"h3_linear_tiled_f32",
            @"h3_linear_tiled_f32_to_bf16",
            @"h3_linear_tiled_map_f32_to_bf16",
            @"h3_cast_f32_to_bf16", @"h3_cast_bf16_to_f32",
            @"h3_cast_f32_to_f16",  @"h3_cast_f16_to_f32",
            @"h3_cast_bf16_to_f16", @"h3_cast_f16_to_bf16",
            @"h3_randn_f32",
            @"h3_patchify_f32", @"h3_unpatchify_f32",
            @"h3_pack_audio_f32", @"h3_unpack_audio_f32",
            @"h3_transpose_f32",
            @"h3_add_f32", @"h3_add_f16",
            @"h3_silu_f32", @"h3_silu_f16",
            @"h3_rms_norm_f32",
            // (linear bf16 naive floor moved to the gated emu/native
            //  blocks below — docs/bf16-native.md, inc 5)
            @"h3_linear_f32", @"h3_linear_f16",
            // (qkv_rope bf16/coop/coop_uncached moved to the gated
            //  emu/native blocks below — docs/bf16-native.md, inc 4)
            @"h3_qkv_rope_f16",  @"h3_qkv_rope_coop_f16",  @"h3_qkv_rope_coop_uncached_f16",
            @"h3_scale_add_f32", @"h3_layer_norm_f32",
            @"h3_video_qkv_rope_f32",
            @"h3_adaln_f32", @"h3_gate_f32", @"h3_qkv_rope_f32",
            @"h3_swiglu_f32",
            @"h3_swiglu_scaled_f16", @"h3_scale_cast_f16_to_bf16",
            @"h3_scale_f16", @"h3_scale_bias_cast_f16_to_bf16",
            // (adaln / token / embedding bf16 pairs moved to the gated
            //  emu/native blocks below — docs/bf16-native.md, inc 3)
            // (vision_qkv_rope / rope_text bf16 pairs moved to the gated
            //  emu/native blocks below — docs/bf16-native.md, inc 4)
            // (gqa_causal bf16 moved to the gated emu/native blocks
            //  below — docs/bf16-native.md, inc 5)
            @"h3_weight_norm_f32", @"h3_add_scaled_f32",
            @"h3_alias_free_snake_f32", @"h3_snake1d_f32",
            @"h3_audio_qkv_split_f32", @"h3_audio_attention_pool_f32",
            @"h3_geglu_f32", @"h3_clip_f32",
            @"h3_vae_encoder_pad_f32",
            // K7 increment 5: LUP temporal ops (slice/pad) as custom
            // kernels — pure data movement, dtype-suffixed like the
            // elementwise family.
            // (the LUP bf16 instantiations moved to the gated
            //  emu/native blocks below — docs/bf16-native.md,
            //  straggler sweep)
            @"h3_temporal_slice_f32", @"h3_temporal_slice_f16",
            @"h3_temporal_pad_f32", @"h3_temporal_pad_f16",
            // K7 increment 5b: LUP scale_embed + temporal_blend.
            @"h3_scale_embed_f32", @"h3_scale_embed_f16",
            @"h3_temporal_blend_f32", @"h3_temporal_blend_f16",
            // K7 increment 6: LUP group_norm + interpolate.
            @"h3_group_norm_f32", @"h3_group_norm_f16",
            @"h3_interpolate_f32", @"h3_interpolate_f16",
            // K7 increment 7: LoRA weight merge (inout += scale*B@A).
            // (the same-dtype bf16 instantiation moved to the gated
            //  emu/native blocks below; the cross-dtype names stay —
            //  dtype-pair cast/conversion category.)
            @"h3_lora_merge_f32", @"h3_lora_merge_f16",
            // K7 increment 11: cross-dtype LoRA merge (lora operands
            // in their own dtype, base/result in the inout dtype) —
            // the custom-kernel replacement for the retired graph.
            @"h3_lora_merge_f32_from_bf16", @"h3_lora_merge_f32_from_f16",
            @"h3_lora_merge_bf16_from_f32", @"h3_lora_merge_bf16_from_f16",
            @"h3_lora_merge_f16_from_f32", @"h3_lora_merge_f16_from_bf16",
            @"h3_vae_encoder_group_norm_silu_f32",
            @"h3_standardize_f32", @"h3_unstandardize_f32",
            @"h3_linear_scale_64_f16",
            @"h3_veda_gather", @"h3_veda_scatter", @"h3_veda_pool",
            @"h3_veda_project", @"h3_veda_select",
            @"h3_attention_sparse_128",
            @"h3_sol_pool", @"h3_sol_center_keys", @"h3_sol_route",
            @"h3_sol_attention",
            // K7 inc 18: f32 dense conv3d (visual encoder surface).
            @"h3_conv3d_m32n256_f32", @"h3_conv3d_m64n128_f32",
            @"h3_conv3d_m256n32_f32",
            // K7 inc 18: thin-c_in variant (encoder conv_in, c_in <= 4).
            @"h3_conv3d_thin_m64n128_f32",
            // K7 inc 18: LUP dense-conv3d sandwich (transpose wrappers
            // around the validated NDHWC MMA kernel).
            @"h3_sandwich_in_bf16_to_f32", @"h3_sandwich_out_f32_to_bf16",
            @"h3_sandwich_wperm_bf16_to_f32",
            // K7 inc 18: LUP depthwise temporal conv3d.
            // (moved to the gated emu/native blocks below —
            //  docs/bf16-native.md, inc 5)
            // K7 inc 19: native f32 conv_transpose1d (audio VAE decoder
            // upsamples; gather-form direct, scalar — family-agnostic).
            @"h3_conv_transpose1d_gather_f32",
            @"h3_conv_transpose1d_pack_f32",
            // K7 inc 23: native f32 conv1d extreme-geometry tails
            // (encoder initial 1->64 output-write bound; decoder output
            // 8->1 input-read bound). Scalar/threadgroup, family-gated
            // at dispatch (families 7+).
            @"h3_conv1d_cin1_f32",
            @"h3_conv1d_cout1_f32",
            // K7 inc 31: encoder_in specialization (c_in = 1, k = 7,
            // tap-major packed weight; the last pinned conv1d surface)
            // + its load-time tap-major weight pack.
            @"h3_conv1d_cin1k7_f32",
            @"h3_conv1d_pack_cin1_f32",
            // K7 inc 29: small-c square conv1d tiles (decoder stage 5/6
            // residual convs, c_in = c_out in {8, 16}, dilated).
            @"h3_conv1d_c8_f32",
            @"h3_conv1d_c16_f32",
            // K7 inc 27: load-time OIK->OKI weight permute for the
            // dense conv1d GEMM kernel (family-agnostic scalar; only
            // the tap-outer tiles below are family-gated).
            @"h3_conv1d_pack_gemm_f32",
        ] mutableCopy];
        if (gpu.caps.apple7 && !gpu.caps.apple9) {
            /* bf16-emu siblings of the generic elementwise ops: ushort
             * storage with f32-widened math through the bit helpers —
             * the live route on the families without a working bfloat
             * path (docs/bf16-native.md, increment 1). */
            [names addObject:@"h3_add_bf16_emu"];
            [names addObject:@"h3_sub_bf16_emu"];
            [names addObject:@"h3_silu_bf16_emu"];
            [names addObject:@"h3_gelu_bf16_emu"];
            [names addObject:@"h3_silu_mul_bf16_emu"];
            [names addObject:@"h3_swiglu_bf16_emu"];
            [names addObject:@"h3_euler_bf16_emu"];
            [names addObject:@"h3_gate_bf16_emu"];
        }
        if (gpu.caps.apple9) {
            /* Native bfloat siblings (real MSL bfloat storage, hardware
             * conversions; internal f32 math where the op is exp/accum
             * style). Family 9+ never runs an emu kernel. */
            [names addObject:@"h3_add_bf16"];
            [names addObject:@"h3_sub_bf16"];
            [names addObject:@"h3_silu_bf16"];
            [names addObject:@"h3_gelu_bf16"];
            [names addObject:@"h3_silu_mul_bf16"];
            [names addObject:@"h3_swiglu_bf16"];
            [names addObject:@"h3_euler_bf16"];
            [names addObject:@"h3_gate_bf16"];
        }
        if (gpu.caps.apple7 && !gpu.caps.apple9) {
            /* bf16-emu siblings of the norm ops (docs/bf16-native.md,
             * increment 2): ushort I/O, f32 row reductions through the
             * bit helpers. rms_inverse is dispatched by name from the
             * fused final head, which is BF16-only. */
            [names addObject:@"h3_rms_norm_bf16_emu"];
            [names addObject:@"h3_layer_norm_bf16_emu"];
            [names addObject:@"h3_rms_inverse_bf16_emu"];
            [names addObject:@"h3_head_rms_norm_bf16_emu"];
        }
        if (gpu.caps.apple7 && !gpu.caps.apple9) {
            /* bf16-emu siblings of the adaln / token / embedding ops
             * (docs/bf16-native.md, increment 3): ushort I/O, f32 math
             * through the bit helpers, bf16 rounding boundaries kept. */
            [names addObject:@"h3_adaln_bf16_emu"];
            [names addObject:@"h3_adaln_linear_bf16_emu"];
            [names addObject:@"h3_gate_adaln_bf16_emu"];
            [names addObject:@"h3_gate_adaln_exact_simd_bf16_emu"];
            [names addObject:@"h3_token_pool_bf16_emu"];
            [names addObject:@"h3_token_pool_adaln_bf16_emu"];
            [names addObject:@"h3_token_expand_delta_bf16_emu"];
            [names addObject:@"h3_token_expand_adaln_bf16_emu"];
            [names addObject:@"h3_embedding_bf16_emu"];
            /* bf16-emu siblings of the rope kernels (docs/bf16-native.md,
             * increment 4): ushort I/O, f32 norm/RoPE math through the
             * bit helpers. */
            [names addObject:@"h3_qkv_rope_bf16_emu"];
            [names addObject:@"h3_qkv_rope_coop_bf16_emu"];
            [names addObject:@"h3_qkv_rope_coop_uncached_bf16_emu"];
            [names addObject:@"h3_vision_qkv_rope_bf16_emu"];
            [names addObject:@"h3_rope_text_bf16_emu"];
            /* bf16-emu siblings of the increment-5 remainders
             * (docs/bf16-native.md): the naive 16x16 linear floor,
             * the LUP depthwise conv3d, and the causal GQA kernel. */
            [names addObject:@"h3_linear_bf16_emu"];
            [names addObject:@"h3_conv3d_depthwise_bf16_emu"];
            [names addObject:@"h3_gqa_causal_bf16_emu"];
            /* bf16-emu siblings of the LUP macro kernels (docs/
             * bf16-native.md, straggler sweep): ushort storage with
             * the bit-helper conversions. */
            [names addObject:@"h3_temporal_slice_bf16_emu"];
            [names addObject:@"h3_temporal_pad_bf16_emu"];
            [names addObject:@"h3_scale_embed_bf16_emu"];
            [names addObject:@"h3_temporal_blend_bf16_emu"];
            [names addObject:@"h3_group_norm_bf16_emu"];
            [names addObject:@"h3_interpolate_bf16_emu"];
            [names addObject:@"h3_lora_merge_bf16_emu"];
            /* Package B1 (bf16 reference-VAE encoder): bf16-emu twins of
             * the encoder's conv3d dense/thin MMA tiles, pad, and
             * group-norm+silu, plus the scaled add (shared with the
             * audio VAE, which stays f32). ushort I/O with hardware f32
             * MMAs / f32 math. Family 9+ dispatches the native _bf16
             * twins registered below (Package B4). */
            [names addObject:@"h3_conv3d_m32n256_bf16_emu"];
            [names addObject:@"h3_conv3d_m64n128_bf16_emu"];
            [names addObject:@"h3_conv3d_m256n32_bf16_emu"];
            [names addObject:@"h3_conv3d_thin_m64n128_bf16_emu"];
            [names addObject:@"h3_vae_encoder_pad_bf16_emu"];
            [names addObject:@"h3_vae_encoder_group_norm_silu_bf16_emu"];
            [names addObject:@"h3_add_scaled_bf16_emu"];
            /* Package 4 (bf16 decoder route): bf16-emu twins of the
             * decoder's per-column scaled residual add and the fused
             * video QK-norm/RoPE split (ushort I/O, f32 math through
             * the bit helpers; the rope tables stay f32). */
            [names addObject:@"h3_scale_add_bf16_emu"];
            [names addObject:@"h3_video_qkv_rope_bf16_emu"];
        }
        if (gpu.caps.apple9) {
            /* Package B4 (native bf16 encoder, family 9+): native bfloat
             * twins of the encoder's conv3d dense/thin MMA tiles
             * (hardware bfloat MMA, fp32 accumulate), pad,
             * group-norm+silu, and the scaled add (bfloat I/O, hardware
             * conversions, identical f32 math). Family 9+ never runs the
             * emu encoder kernels (docs/bf16-native.md rule 1). */
            [names addObject:@"h3_conv3d_m32n256_bf16"];
            [names addObject:@"h3_conv3d_m64n128_bf16"];
            [names addObject:@"h3_conv3d_m256n32_bf16"];
            [names addObject:@"h3_conv3d_thin_m64n128_bf16"];
            [names addObject:@"h3_vae_encoder_pad_bf16"];
            [names addObject:@"h3_vae_encoder_group_norm_silu_bf16"];
            [names addObject:@"h3_add_scaled_bf16"];
            /* Package 4 (bf16 decoder route, family 9+): native bfloat
             * twins of the scaled residual add and the fused video
             * QK-norm/RoPE split (bfloat I/O, hardware conversions;
             * f32 math; rope tables stay f32). Family 9+ never runs
             * the emu decoder kernels (docs/bf16-native.md rule 1). */
            [names addObject:@"h3_scale_add_bf16"];
            [names addObject:@"h3_video_qkv_rope_bf16"];
        }
        if (gpu.caps.apple9) {
            /* Native bfloat norm twins — bfloat I/O with hardware
             * conversions, f32 reductions (the accumulation genuinely
             * must stay f32). Family 9+ never runs an emu norm. */
            [names addObject:@"h3_rms_norm_bf16"];
            [names addObject:@"h3_layer_norm_bf16"];
            [names addObject:@"h3_rms_inverse_bf16"];
            [names addObject:@"h3_head_rms_norm_bf16"];
        }
        if (gpu.caps.apple9) {
            /* Native bfloat adaln / token / embedding twins — bfloat I/O
             * with hardware conversions; f32 reductions and the bf16
             * rounding boundaries are unchanged. Family 9+ never runs
             * an emu kernel here. */
            [names addObject:@"h3_adaln_bf16"];
            [names addObject:@"h3_adaln_linear_bf16"];
            [names addObject:@"h3_gate_adaln_bf16"];
            [names addObject:@"h3_gate_adaln_exact_simd_bf16"];
            [names addObject:@"h3_token_pool_bf16"];
            [names addObject:@"h3_token_pool_adaln_bf16"];
            [names addObject:@"h3_token_expand_delta_bf16"];
            [names addObject:@"h3_token_expand_adaln_bf16"];
            [names addObject:@"h3_embedding_bf16"];
            /* Native bfloat rope twins — bfloat I/O with hardware
             * conversions; the norm and RoPE math stay f32 in the same
             * order (docs/bf16-native.md, increment 4). rope_text keeps
             * its f32 cos/sin tables; Q/K remain bfloat at the
             * boundary. */
            [names addObject:@"h3_qkv_rope_bf16"];
            [names addObject:@"h3_qkv_rope_coop_bf16"];
            [names addObject:@"h3_qkv_rope_coop_uncached_bf16"];
            [names addObject:@"h3_vision_qkv_rope_bf16"];
            [names addObject:@"h3_rope_text_bf16"];
            /* Native bfloat twins of the increment-5 remainders —
             * bfloat I/O with hardware conversions; f32 tiles /
             * accumulators / reduction trees unchanged, the gqa
             * scaled-Q bfloat boundary kept (docs/bf16-native.md).
             * Family 9+ never runs an emu kernel here. */
            [names addObject:@"h3_linear_bf16"];
            [names addObject:@"h3_conv3d_depthwise_bf16"];
            [names addObject:@"h3_gqa_causal_bf16"];
            /* Native bfloat instantiations of the LUP macro kernels —
             * bfloat storage with hardware conversions (the f16/f32
             * instantiations already ride the type-name functional
             * cast pattern). Family 9+ never runs an emu kernel
             * here. */
            [names addObject:@"h3_temporal_slice_bf16"];
            [names addObject:@"h3_temporal_pad_bf16"];
            [names addObject:@"h3_scale_embed_bf16"];
            [names addObject:@"h3_temporal_blend_bf16"];
            [names addObject:@"h3_group_norm_bf16"];
            [names addObject:@"h3_interpolate_bf16"];
            [names addObject:@"h3_lora_merge_bf16"];
        }
        if (gpu.caps.apple7) {
            // Register-streaming simdgroup MMA dense linear for
            // Apple7+ (see h3_shaders.metal; dispatched from
            // h3_gpu_linear). K2 2026-12-12: f16's cap widened 8 -> 9
            // to match bf16 — the kernels are family-agnostic.
            [names addObject:@"h3_linear_m32n256_f16"];
            [names addObject:@"h3_linear_m64n128_f16"];
            // K4a-2: fused FC1+SwiGLU tile, f16 scale-256 twin (the
            // f16 DiT route's MLP; see h3_gpu_mlp_swiglu_fused_f16).
            // f16 MMAs are the family 7+ register floor — unlike the
            // bf16 twins there is no emu variant.
            [names addObject:@"h3_linear_swiglu_scale256_m32n256_f16"];
        }
        if (gpu.caps.apple7 && !gpu.caps.apple9) {
            // bf16-emu twin of the f16 tiles (gate in
            // h3_gpu_mma_linear_tile: family 7 added 2026-12-09 with
            // user approval — the kernel code is family-agnostic and
            // was measured on M1 Max via a forced family-8 compile).
            // The emu route is f32-widened (operands widen, hardware
            // f32 MMAs): Apple7/8 have no bf16 matrix unit. Family 9+
            // dispatches the native _bf16 tiles instead
            // (docs/bf16-native.md, gap G1).
            [names addObject:@"h3_linear_m32n256_bf16_emu"];
            [names addObject:@"h3_linear_m64n128_bf16_emu"];
            // K4a: fused FC1+SwiGLU tile (m32n256 only — the shape
            // production FC1 always lands on; see
            // h3_gpu_mlp_swiglu_fused_bf16).
            [names addObject:@"h3_linear_swiglu_m32n256_bf16_emu"];
            // K4b: fused QKV+norm+RoPE tile (emu twin; m32n256 only —
            // see h3_gpu_qkv_rope_fused_bf16).
            [names addObject:@"h3_qkv_rope_fused_m32n256_bf16_emu"];
        }
        if (gpu.caps.apple9) {
            // Native bfloat tiles — clones of the f16 register-stream
            // structure with real bfloat operands (hardware bfloat MMA,
            // fp32 accumulation). Family 9+ (the first generation with a
            // working bfloat matrix unit); apple10 runs these too — the
            // int8 NAX surface is an opt-in overlay on top (tensor-ops
            // policy), not a replacement, so with NAX darkened apple10
            // still has a native bf16 linear route instead of falling
            // to the naive floor. Untestable on the M1 Max (native
            // bfloat MMA corrupts below family 9); the family-9 metal
            // compile is the verification.
            [names addObject:@"h3_linear_m32n256_bf16"];
            [names addObject:@"h3_linear_m64n128_bf16"];
            // K4a: fused FC1+SwiGLU tile — native bf16 twin.
            [names addObject:@"h3_linear_swiglu_m32n256_bf16"];
            // K4b: fused QKV+norm+RoPE tile — native bf16 twin.
            [names addObject:@"h3_qkv_rope_fused_m32n256_bf16"];
        }
        if (gpu.caps.apple7) {
            // K7 increment 9: f32 twin of the tiles above (same lane
            // map / K blocks / fp32 MMAs, 4-byte elements). Increment
            // 10: the gate selects them unconditionally (MPSGraph is
            // gone from every linear function; the fallback is the
            // naive 16x16 kernel).
            [names addObject:@"h3_linear_m32n256_f32"];
            [names addObject:@"h3_linear_m64n128_f32"];
            // K1 research: exact-fit N=64 tile (audio VAE encoder
            // residual pointwise K=N=64).
            [names addObject:@"h3_linear_m64n64_f32"];
            // K7 inc 27: native f32 dense conv1d tap-outer tiles (the
            // audio VAE residual / encoder-dilated surface; m128n64 for
            // c_out >= 64, m256n32 for c_out <= 32). See
            // h3_gpu_conv1d_dense_f32. K7 inc 30 adds the stage-5 c16
            // surface: the tap-pair m256n16 (routed) and the
            // single-tap ci-masked m256n16 (library waypoint, measured
            // 0.73-0.89x vs the graph at inc 30).
            [names addObject:@"h3_conv1d_tapouter_m128n64_f32"];
            [names addObject:@"h3_conv1d_tapouter_m256n32_f32"];
            [names addObject:@"h3_conv1d_tappair_m256n16_f32"];
            [names addObject:@"h3_conv1d_tappair_m128n16_f32"];
            [names addObject:@"h3_conv1d_tapouter_m256n16_masked_f32"];
            // K7 n8 research: quad-tap tile for the stage-6 c_in = c_out
            // = 8 residual surface (zero-padded OKI weight pack,
            // ksize_pad taps); the A/B against the scalar c8 tile
            // decides whether stage 6 routes here.
            [names addObject:@"h3_conv1d_tappair_n8_m256_f32"];
        }
        if (gpu.caps.apple7) {
            // K7 increment 4: register-MMA flash attention for the DiT
            // full (non-causal) SDPA, adapted from splash-m1's Apple7/8
            // register-matrix paged attention; dispatched from
            // h3_gpu_sdpa_flash_bf16 / h3_gpu_sdpa_flash_bf16_emu /
            // h3_gpu_sdpa_flash_f16 (gate: head_dim 128, family 7+,
            // dev-disable-sdpa-flash opts out). The bf16 kernels here are
            // the emulated (fp32-widened) forms; E12/E13 add the
            // native-bf16 pair for family 9+, the first generation with
            // a working bfloat simdgroup MMA.
            [names addObject:@"h3_sdpa_flash_emu_direct_bf16"];
            [names addObject:@"h3_sdpa_flash_f16"];
            // E8.1/E8.2: the two second structures the sequence routing
            // picks — f16 device-direct below the crossover, bf16
            // staged above it.
            [names addObject:@"h3_sdpa_flash_direct_f16"];
            [names addObject:@"h3_sdpa_flash_emu_staged_bf16"];
            // K7 increment 15b: the eight-simdgroup staged structure
            // (A/B hatches: dev-flash-bf16-mode=staged8,
            // dev-flash-f16-mode=staged8).
            [names addObject:@"h3_sdpa_flash_staged8_emu_bf16"];
            [names addObject:@"h3_sdpa_flash_staged8_f16"];
            // K7 increment 16: the D=72 (vision encoder) emulated
            // staged kernel — 72 zero-pads to the 64-dim QK block.
            [names addObject:@"h3_sdpa_flash_d72_staged8_emu_bf16"];
            // K7 inc 36: the D=64 (4b vision encoder) twin — 64 is one
            // clean QK block, the d72 body minus its tail.
            [names addObject:@"h3_sdpa_flash_d64_staged8_emu_bf16"];
            [names addObject:@"h3_sdpa_vt_u16"];
            // K7 increment 15: the f32 head_dim-64 twin (video VAE
            // decoder attention), staged structure — no V^T pre-pass.
            [names addObject:@"h3_sdpa_flash_staged_f32"];
            // K7 increment 17: the f32 D=256 causal device-direct
            // kernel (audio VAE encoder) + its batched f32 V^T
            // pre-pass.
            [names addObject:@"h3_sdpa_flash_d256_causal_direct_f32"];
            [names addObject:@"h3_sdpa_vt_f32"];
            if (gpu.caps.apple9) {
                [names addObject:@"h3_sdpa_flash_direct_bf16"];
                [names addObject:@"h3_sdpa_flash_staged_bf16"];
            }
        }
        if (gpu.tensorOpsEnabled) {
            [names addObject:@"h3_attention_sparse_128_mpp"];
            [names addObject:@"h3_linear_nax_r128_bf16"];
            [names addObject:@"h3_linear_nax_r128_morton_bf16"];
            [names addObject:@"h3_linear_nax_r128_morton4_bf16"];
            [names addObject:
                @"h3_qkv_project_split_nax_r128_morton4_bf16"];
            [names addObject:@"h3_qk_rope_nax_inplace_bf16"];
            [names addObject:@"h3_fc1_swiglu_nax_r128_bf16"];
            [names addObject:@"h3_fc1_swiglu_nax_r128_morton_bf16"];
            [names addObject:@"h3_fc1_swiglu_nax_r128_morton4_bf16"];
            [names addObject:@"h3_quantize_rows_bf16_to_int8"];
            [names addObject:@"h3_quantize_rows_scalar_bf16_to_int8"];
            [names addObject:
                @"h3_quantize_head_major_to_rows_cached_bf16_to_int8"];
            [names addObject:@"h3_quantize_groups_bf16_to_int8"];
            [names addObject:@"h3_quantize_groups_scalar_bf16_to_int8"];
            [names addObject:@"h3_quantize_groups_scalar128_bf16_to_int8"];
            [names addObject:
                @"h3_quantize_groups_scalar128_cached_bf16_to_int8"];
            [names addObject:
                @"h3_qkv_project_split_nax_r128_morton4_int8"];
            [names addObject:
                @"h3_qkv_project_split_rope_nax_r128_morton4_int8"];
            [names addObject:
                @"h3_qkv_project_split_rope_nax_r128_k5376_morton4_int8"];
            [names addObject:
                @"h3_qkv_project_split_rope_local_scales_nax_r128_morton4_int8"];
            [names addObject:
                @"h3_qkv_project_split_rope_local_scales_nax_r128_k5376_morton4_int8"];
            [names addObject:@"h3_fc1_swiglu_nax_r128_int8"];
            [names addObject:@"h3_fc1_swiglu_nax_r128_k5376_int8"];
            [names addObject:@"h3_fc1_swiglu_nax_r128_full_k5376_int8"];
            [names addObject:@"h3_fc1_swiglu_local_nax_r128_int8"];
            [names addObject:@"h3_linear_nax_r128_int8"];
            [names addObject:
                @"h3_linear_nax_r128_full_k14336_int8"];
            [names addObject:
                @"h3_linear_nax_r128x256_full_k14336_int8"];
            [names addObject:@"h3_linear_local_scales_nax_r128_int8"];
            [names addObject:@"h3_linear_local_scales_nax_r128_k7168_int8"];
            [names addObject:@"h3_gate_adaln_quantize_int8"];
            [names addObject:@"h3_gate_adaln_quantize_scalar_int8"];
            [names addObject:@"h3_linear_grouped_nax_r128x64_int8"];
            [names addObject:
                @"h3_linear_grouped_local_nax_r128x64_int8"];
            [names addObject:
                @"h3_linear_grouped_local_nax_r128x128_int8"];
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
        object.mlpSplitCache = nil;
        object.linearSplitCache = nil;
        object.sdpaFlashCache = nil;
        object.mmaInputPadCache = nil;
        object.pipelines = nil;
        object.library = nil;
        object.queue = nil;
        object.device = nil;
        if (h3_dev_get()->dev_debug_gpu_memory) {
            fprintf(stderr, "h3: Metal live allocation at GPU teardown: "
                    "%.3f GiB\n", (double)before /
                    (1024.0 * 1024.0 * 1024.0));
        }
    }
}

int h3_gpu_family(const h3_gpu *opaque) {
    if (!opaque) return 0;
    H3GPU *gpu = GPU((h3_gpu *)(void *)opaque);
    return gpu.gpuFamily;
}

int h3_gpu_get_caps(const h3_gpu *opaque, h3_gpu_caps *caps) {
    if (!caps) return 0;
    memset(caps, 0, sizeof(*caps));
    if (!opaque) return 0;
    H3GPU *gpu = GPU((h3_gpu *)(void *)opaque);
    *caps = gpu.caps;
    return 1;
}

int h3_gpu_has_tensor_ops(const h3_gpu *opaque) {
    if (!opaque) return 0;
    H3GPU *gpu = GPU((h3_gpu *)(void *)opaque);
    return gpu.caps.apple10;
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
    const char *zero_copy = h3_dev_get()->dev_zero_copy_weights;
    int transformer_weight = strstr(path, "/transformer/") != NULL;
    /* Tensor-ops-class generation (apple10, M5 and later): trust
     * zero-copy mmap for transformer weights by default. */
    int tensor_ops_class = gpu.caps.apple10;
    int map_weight = bytes &&
        ((zero_copy && !strcmp(zero_copy, "1")) ||
         (transformer_weight &&
          ((zero_copy && !strcmp(zero_copy, "transformer")) ||
           (!zero_copy && tensor_ops_class))));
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
typedef struct { uint32_t rows, input_dim, output_dim; } linear_swiglu_args;

// K7 inc 18: native conv3d arg mirror (h3_shaders.metal conv3d_args).
typedef struct {
    uint32_t batch;
    uint32_t depth_in, height_in, width_in;
    uint32_t depth_out, height_out, width_out;
    uint32_t c_in, c_out;
    uint32_t kt, kh, kw;
    uint32_t sd, sh, sw;
    uint32_t has_bias;
    uint32_t dd, dh, dw;   // dilation (1 = dense)
} conv3d_args;

// K7 inc 18: LUP sandwich arg mirrors (h3_shaders.metal).
typedef struct {
    uint32_t batch, c;
    uint32_t depth_in, height_in, width_in;
    uint32_t pt, ph, pw;
    uint32_t depth_out, height_out, width_out;
    uint32_t cp;   // padded input channels (multiple of 32, >= c)
} sandwich_in_args;
typedef struct {
    uint32_t batch, c, depth, height, width;
} sandwich_out_args;
typedef struct { uint32_t c_out, c_in, kvol; uint32_t cp; } sandwich_wperm_args;
// K7 inc 18: LUP depthwise temporal conv3d arg mirror.
typedef struct {
    uint32_t batch, c, t, h, w;
    uint32_t kt, pt;
} dwconv_args;

// K7 increment 5: host-side mirrors of the MSL arg structs (h3_shaders.metal)
// for the LUP temporal slice/pad kernels.
typedef struct { uint32_t t, t_out, hw, start, count; } temporal_slice_args;
typedef struct { uint32_t t, t_pad, hw, overlap, count; } temporal_pad_args;
// K7 increment 5b: scale_embed + temporal_blend arg mirrors.
typedef struct { uint32_t plane_stride, c, count; } scale_embed_args;
typedef struct { uint32_t t, t_chunk, hw, offset, overlap_start, overlap_end,
                 count; } temporal_blend_args;
// K7 increment 6: group_norm + interpolate arg mirrors.
typedef struct { uint32_t group_size, batch_stride, plane_stride, groups; }
    group_norm_args;
typedef struct { uint32_t h, w, h_out, w_out, count; } interpolate_args;
// K7 increment 7: LoRA merge arg mirror (rank, input_dim, count, scale).
typedef struct { uint32_t rank, input_dim, count; float scale; }
    lora_merge_args;
// K7 increment 4: register-MMA flash attention (the bf16 emulated /
// native and f16 kernels + h3_sdpa_vt_u16 in h3_shaders.metal;
// dispatched from h3_gpu_sdpa_flash_bf16 / h3_gpu_sdpa_flash_bf16_emu
// / h3_gpu_sdpa_flash_f16).
typedef struct {
    uint32_t sequence, q_row_stride, q_head_stride, k_row_stride,
        k_head_stride, vt_dim_stride, o_row_stride, o_head_stride;
    float scale;
    // K7 increment 17: head count — the batched kernels decode their
    // V^T slab as (batch * heads + head); batch-1 kernels ignore it.
    uint32_t heads;
} sdpa_flash_args;
typedef struct {
    uint32_t sequence, v_row_stride, v_head_stride, vt_dim_stride;
    // K7 increment 17: grid z runs heads * batch; slab index tg.z.
    uint32_t heads;
} sdpa_vt_args;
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
// K4b: fused QKV+norm+RoPE tile (mirrors qkv_rope_fused_args in
// shaders/args.metal; grouped layout and head_dim == 128 are kernel
// gates, not args).
typedef struct {
    uint32_t rows, input_dim, heads, head_dim, rope_half;
    float epsilon;
} qkv_rope_fused_args;
typedef struct { uint32_t outer, inner; } weight_norm_args;
typedef struct { uint32_t elements; float left_scale, right_scale; }
    add_scaled_args;
typedef struct { uint32_t batch, length, channels; } audio_activation_args;
typedef struct { uint32_t batch, length, heads, head_dim; } audio_qkv_args;
typedef struct {
    uint32_t batch, length, heads, head_dim, output_dim;
} audio_pool_args;
typedef struct {
    uint32_t batch, length, out_length, c_in, c_out, kernel, stride,
        padding, has_bias, total, m_chunks, n_strips;
} conv_transpose1d_args;
typedef struct { uint32_t c_in, c_out, ksize, total; }
    conv_transpose1d_pack_args;
typedef struct {
    uint32_t batch, length, out_length, c_in, c_out, ksize, padding,
        dilation, has_bias, total;
} conv1d_direct_args;
typedef struct {
    uint32_t batch, length, out_length, c_in, c_out, ksize, stride, padding,
        dilation, has_bias, ksize_pad;
} conv1d_dense_args;
typedef struct { uint32_t c_in, ksize, ksize_pad, total; } conv1d_pack_gemm_args;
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
typedef struct { uint32_t rows, width; float scale; } swiglu_scale_args;
typedef struct { uint32_t count; float scale; } scale_args;
typedef struct { uint32_t rows, width; float scale; uint32_t has_bias; } scale_bias_cast_args;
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

int h3_gpu_randn(h3_gpu *opaque, h3_gpu_tensor *inout, size_t offset,
                 h3_rng *rng, float amount, uint32_t elements) {
    h3_gpu_dtype inout_dtype = TENSOR(inout).dtype;
    H3GPU *gpu = GPU(opaque);
    // We add 3 before dividing to handle odd element counts perfectly
    uint32_t grid_elements = (elements + 3) / 4;
    uint64_t seed = rng->seed;
    uint64_t seed_offset = h3_rng_next(rng, (size_t)grid_elements);
    if (!h3_gpu_require_elements(gpu, inout, offset + elements, @"randn inout"))
        return 0;
    NSString *name = [NSString stringWithFormat:@"h3_randn_%@", gpu_dtypes[inout_dtype].str];
    size_t element_size = gpu_dtypes[inout_dtype].size;
    return h3_gpu_dispatch_1d(gpu, name, grid_elements,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(inout).buffer offset:offset * element_size atIndex:0];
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
                                h3_gpu_dtype_kernel_suffix(gpu, output_dtype)];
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
                                h3_gpu_dtype_kernel_suffix(gpu, input_dtype)];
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
                                h3_gpu_dtype_kernel_suffix(gpu, input_dtype)];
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

// Pure predicate for the register-streaming MMA linear gate: would
// h3_gpu_linear dispatch the MMA kernel for this shape, and which tile?
// F16: family 7+. BF16: family 7+ (emu below 9, native at 9+; family 7 added 2026-12-09 with
// user approval; f16's cap widened 8 -> 9 2026-12-12 as K2 — both
// kernels are family-agnostic simdgroup code, the f16 pair measured on
// M1 Max via a forced family-8 compile; below 9 the f16 DiT's linears
// were falling back to MPSGraph while bf16's rode the MMA tiles).
// K7 increment 8: universal over rows and N (K must still be % 32 —
// the register-stream K-block layout; K % 32 != 0 keeps its older
// fall-through). N tails are handled by clamped weight-row pointers
// plus the store guard, so the tile pick is a pure perf preference:
// m32n256 for K >= 4096 with N % 256 == 0, else m64n128.
// K7 increment 10: small-shape floor — rows < 32 or N < 256 declines
// to the naive 16x16 kernel (measured 2026-12-13; see the gate
// comment). K is NOT part of the floor: the patchify shapes
// (K = 32/96, N = 2048) measured tile wins of 1.6-3x.
// dev-disable-mma-linear opts out. Shared with the un-fused MLP paths
// so both routes agree on what "MMA territory" means.
//
// Row tails: any rows passes — the kernels read input rows up to
// align64(rows) unconditionally and their store guard (args.rows)
// keeps writes inside the caller's exact-sized output, the same
// contract splash's DenseLinear runs under (paddedRows in
// DenseLinear.cpp). h3_gpu_linear supplies the padded input capacity
// (directly when the tensor has it, else a cached zero-tailed
// scratch); internal scratch that feeds these kernels is allocated
// with the padding so those dispatches stay copy-free.
static inline uint64_t h3_gpu_mma_padded_elements(uint32_t rows,
                                                  uint32_t cols) {
    return (uint64_t)((rows + 63u) & ~63u) * cols;
}

static int h3_gpu_mma_linear_tile(H3GPU *gpu, h3_gpu_dtype dtype,
                                  uint32_t rows, uint32_t k, uint32_t n,
                                  const char **tile, uint32_t *tile_m,
                                  uint32_t *tile_n, uint32_t *threads) {
    if (h3_dev_get()->dev_disable_mma_linear) return 0;
    const int f16 = dtype == H3_GPU_F16;
    const int bf16 = dtype == H3_GPU_BF16;
    // K7 increment 10: f32 rides the tiles unconditionally. The user
    // directive removes MPSGraph from every linear function, so the
    // fallback is the naive 16x16 kernel (~1.1 TF vs the tiles' 6-7);
    // increment 9's A/B (tiles win 1.25-1.4x on MPS cliff shapes, lose
    // 1.03-1.19x on healthy ones) has no MPS left to trade against.
    const int f32 = dtype == H3_GPU_F32;
    if (!f16 && !bf16 && !f32) return 0;
    if (!gpu.caps.apple7) return 0;
    // rows == 0 would dispatch zero threadgroups anyway; decline so
    // the shape keeps its previous fall-through behavior.
    if (rows == 0) return 0;
    // K % 32: the register-stream layout consumes K in 32-column
    // blocks; a remainder would read past each row. Not a production
    // shape (every model dim here is % 256); those keep the older
    // fall-through.
    if ((k % 32) != 0) return 0;
    // K7 increment 10 small-shape floor (measured 2026-12-13, M1 Max
    // 32-core, best of 7, all three dtypes): the naive 16x16 kernel
    // wins the dispatch-bound tiny shapes — rows=16 measures
    // 1.01-1.11x, N=32/64 measures 1.07-1.20x — while the tiles win
    // everything above: rows=32 0.75-0.85x, rows=64 0.35-0.55x,
    // rows>=128 at N=2048 0.30-0.35x, the K=32/96 patchify shapes
    // 0.33-0.65x (hence no K clause), production dit rows>=256
    // 0.13-0.19x. This is the old MPS guard boundary minus its
    // K >= 256 clause, which was MPS-cliff-specific rather than a
    // property of the tiles.
    // K1 research: the N floor is dtype-scoped. f32 measured 1.09-1.36x
    // for the tiles at N=64/128 (audio VAE k1 s1/s2: exact-fit m64n64
    // for N<128, m64n128 for N=128), so f32 drops to the n < 64 floor;
    // f16/bf16 keep the measured 2026-12-13 n < 256 floor — their
    // N=64/128 territory was never re-measured and stays declined.
    if (rows < 32 || (f32 ? n < 64 : n < 256)) return 0;
    if (k >= 4096 && (n % 256) == 0) {
        *tile = f16 ? "h3_linear_m32n256_f16"
              : bf16 ? (gpu.caps.apple9 ? "h3_linear_m32n256_bf16"
                                        : "h3_linear_m32n256_bf16_emu")
              : "h3_linear_m32n256_f32";
        *tile_m = 32;
        *tile_n = 256;
        // Lane map: (32/(4*8)) row bands x (256/(4*8)) col bands x 32.
        *threads = 256;
        return 1;
    }
    // K1 research: f32 N in [64,128) rides the exact-fit m64n64 tile —
    // the audio VAE encoder residual pointwise (K=N=64, rows 640k) ran
    // 0.77x on the n128 tile's wasted half-width there. f16/bf16 keep
    // m64n128 (no production N=64 shape below family 9's twins).
    if (f32 && n < 128) {
        *tile = "h3_linear_m64n64_f32";
        *tile_m = 64;
        *tile_n = 64;
        // (64/(4*8)) x (64/(4*8)) x 32 = 128 threads.
        *threads = 128;
        return 1;
    }
    // K1 research (measured, reverted): f32 k >= 256 stays on the plain
    // m64n128 tile. The thin (FN=2) twins — kept on the k7.k1pw branch
    // as the negative record, stripped from main per the routed-only
    // merge convention — and the fatter K-loop variants
    // (manual prefetch, unroll-2) all measured worse on the short-K
    // audio VAE shapes (0.16-0.82x vs the plain tile's 0.86-0.92x at
    // s4/s5) — the FM=FN=4 body is a strong local optimum; the residual
    // gap to MPSGraph (62-67% vs 73% of the f32 pipe) is inside the
    // kernel body and unreachable without disassembly (see
    // docs/kernel-rewrite-plan.md).
    *tile = f16 ? "h3_linear_m64n128_f16"
          : bf16 ? (gpu.caps.apple9 ? "h3_linear_m64n128_bf16"
                                    : "h3_linear_m64n128_bf16_emu")
          : "h3_linear_m64n128_f32";
    *tile_m = 64;
    *tile_n = 128;
    // (64/(4*8)) x (128/(4*8)) x 32 = 256 threads.
    *threads = 256;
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
    int32_t split_rows = h3_dev_get()->dev_nax_split_rows;
    BOOL autoSplitRows = gpu.tensorOpsEnabled && rows > 2048 && rows <= 3072 &&
        (gpu.tensorOpsMode == 2 || gpu.tensorOpsMode == 3 ||
            gpu.tensorOpsMode == 4);
    BOOL splitRows = rows > 2048 && (autoSplitRows || split_rows >= 0);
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
        !h3_dev_get()->dev_disable_nax_linear &&
        (input_dim % 32) == 0 && (output_dim % 64) == 0) {
        if (!h3_gpu_require_command(gpu)) return 0;
        uint32_t column_tiles = (output_dim + 63) / 64;
        BOOL morton4 = (rows <= 2048 || splitRows) &&
                        !(column_tiles % 4) &&
                        !h3_dev_get()->dev_disable_nax_linear_morton4;
        id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(
            gpu, morton4 ? @"h3_linear_nax_r128_morton4_bf16" :
                            @"h3_linear_nax_r128_bf16");
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 128) {
            h3_gpu_set_error(gpu, @"device cannot dispatch M5 BF16 TensorOps");
            return 0;
        }
        uint32_t splitAt = splitRows ? 2048 : rows;
        if (splitRows && split_rows >= 128 && split_rows <= 2048)
            splitAt = (uint32_t)split_rows;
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
    if (!h3_dev_get()->dev_scalar_patch && rows >= 16 && output_dim == 5376 &&
        (input_dim == 32 || input_dim == 96)) {
        linear_args args = {rows, input_dim, output_dim, bias ? 1u : 0u};
        const h3_gpu_tensor *bias_buffer = bias ? bias : input;
        if (!h3_gpu_require_command(gpu)) return 0;
        id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, @"h3_linear_tiled_f32");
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
    // Register-streaming simdgroup MMA dense linear (Apple7+ F16,
    // BF16, and F32; kernels and measured rates in h3_shaders.metal).
    // Universal over rows and N since K7 increment 8 (K still % 32).
    // The gate and tile pick live in h3_gpu_mma_linear_tile so the
    // un-fused MLP path agrees with this dispatch on what "MMA
    // territory" means; K7 increment 10 removed MPSGraph from every
    // linear function, so gate declines (rows < 32 or N < 256 — the
    // measured small-shape floor, K % 32 != 0, families below 7,
    // dev-disable-mma-linear for A/B runs) fall straight through to
    // the naive 16x16 kernels below.
    {
        const char *tile_name = NULL;
        uint32_t tile_m = 0, tile_n = 0, threads = 0;
        if (h3_gpu_mma_linear_tile(gpu, input_dtype, rows, input_dim,
                                   output_dim, &tile_name, &tile_m, &tile_n,
                                   &threads)) {
            NSString *tile = [NSString stringWithUTF8String:tile_name];
            if (!h3_gpu_require_command(gpu)) return 0;
            id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, tile);
            if (!pipeline) return 0;
            // Row-tail capacity (splash's paddedRows contract): the
            // kernel reads input rows up to align64(rows); the store
            // guard keeps writes inside the caller's exact-sized
            // output. Dispatch on the input directly when it already
            // has that capacity (over-allocated producers and the
            // internally padded MLP scratch), else copy the valid rows
            // into a cached scratch whose tail is never rewritten —
            // tail values never reach a stored output, so their
            // contents are irrelevant.
            const uint64_t padded_elements =
                h3_gpu_mma_padded_elements(rows, input_dim);
            const h3_gpu_tensor *mma_input = input;
            if (TENSOR(input).elements < padded_elements) {
                NSString *padKey = [NSString stringWithFormat:@"pad:%@:%u:%u",
                    gpu_dtypes[input_dtype].str, rows, input_dim];
                H3Tensor *pad = gpu.mmaInputPadCache[padKey];
                if (!pad) {
                    // +1 retained handle; the dictionary takes ownership.
                    pad = CFBridgingRelease(h3_gpu_tensor_new(
                        opaque, (size_t)padded_elements, input_dtype));
                    if (!pad) {
                        h3_gpu_set_error(gpu,
                                         @"cannot allocate MMA row-pad scratch");
                        return 0;
                    }
                    gpu.mmaInputPadCache[padKey] = pad;
                }
                @autoreleasepool {
                    id<MTLBlitCommandEncoder> encoder =
                        [gpu.command blitCommandEncoder];
                    [encoder copyFromBuffer:TENSOR(input).buffer
                                sourceOffset:0
                                    toBuffer:pad.buffer
                            destinationOffset:0
                                        size:(size_t)rows * input_dim *
                                                 gpu_dtypes[input_dtype].size];
                    [encoder endEncoding];
                }
                mma_input = (h3_gpu_tensor *)(__bridge void *)pad;
            }
            linear_args args = {rows, input_dim, output_dim, bias ? 1u : 0u};
            const h3_gpu_tensor *bias_buffer = bias ? bias : input;
            @autoreleasepool {
                id<MTLComputeCommandEncoder> encoder = [gpu.command computeCommandEncoder];
                [encoder setComputePipelineState:pipeline];
                [encoder setBuffer:TENSOR(mma_input).buffer offset:0 atIndex:0];
                [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
                [encoder setBuffer:TENSOR(bias_buffer).buffer offset:0 atIndex:2];
                [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
                [encoder setBytes:&args length:sizeof(args) atIndex:4];
                // Threadgroup = the tile's lane map, returned by the
                // gate: (tile_m/(FM*8)) row bands x (tile_n/(FN*8)) col
                // bands x 32 lanes — 256 for the FM=FN=4 wide tiles,
                // 128 for m64n64. The gate computes it because the lane
                // map's fragment count is not derivable from tile size
                // alone. Hardcoding 256 would run the lane map's
                // undefined simdgroups (duplicating the next tile's
                // work) or starve it. The grid covers both tail tiles
                // (K7 increment 8: N tails mask inside the kernel);
                // for rows % tile_m == 0 and N % tile_n == 0 it is
                // identical to exact division.
                [encoder dispatchThreadgroups:
                        MTLSizeMake((rows + tile_m - 1) / tile_m,
                                    (output_dim + tile_n - 1) / tile_n, 1)
                             threadsPerThreadgroup:
                                MTLSizeMake(threads, 1, 1)];
                [encoder endEncoding];
            }
            h3_gpu_stats stats = gpu.stats;
            stats.mma_linear_dispatches++;
            gpu.stats = stats;
            return 1;
        }
    }
    // K7 increment 10: MPSGraph is gone from every linear function;
    // gate declines (K % 32 != 0, family, dev-disable-mma-linear) fall
    // straight to the naive 16x16 kernel below — the universal floor
    // for small and odd shapes.
    // Use metal shader for the remaining shapes
    if (!h3_gpu_require_command(gpu)) return 0;
    linear_args args = {rows, input_dim, output_dim, bias ? 1u : 0u};
    const h3_gpu_tensor *bias_buffer = bias ? bias : input;
    NSString *name = [NSString stringWithFormat:@"h3_linear_%@", h3_gpu_dtype_kernel_suffix(gpu, input_dtype)];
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
        !h3_dev_get()->dev_disable_coop_qkv) {
        if (!h3_gpu_require_command(gpu)) return 0;
        NSString *name_coop_uncached = [NSString stringWithFormat:@"h3_qkv_rope_coop_uncached_%@", h3_gpu_dtype_kernel_suffix(gpu, dtype)];
        NSString *name_coop = [NSString stringWithFormat:@"h3_qkv_rope_coop_%@", h3_gpu_dtype_kernel_suffix(gpu, dtype)];
        NSString *name = h3_dev_get()->dev_disable_cached_qkv ? name_coop_uncached : name_coop;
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
    NSString *name = [NSString stringWithFormat:@"h3_qkv_rope_%@", h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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

// K4b: fused QKV projection + per-head RMSNorm + RoPE + scatter tile
// (bf16, MMA territory). One dispatch replaces the split's two —
// h3_gpu_linear's m32n256 tile (which writes the grouped
// [rows][heads*3*head_dim] qkv intermediate) plus the cooperative
// h3_qkv_rope kernel (norm + RoPE + scatter) — and never writes the
// qkv intermediate at all (it is write-only before SDPA overwrites
// it: run_sdpa_flash's output buffer). The fused epilogue stages the
// RNE-rounded accumulator to threadgroup memory and runs the coop
// kernel's body per (section, row) job, so the output is byte-exact
// with the split (the coop kernel's serial sum chain is the contract;
// the non-coop h3_qkv_rope kernel has the identical algebra, so no
// dev-disable-coop-qkv decline is needed either).
// Declines silently (to the NAX candidate / split below) on: any
// non-bf16 tensor (the f16 route keeps the split; an f16 twin is a
// follow-up, K4a-2 precedent), head_dim != 128, rope_half * 2 >
// head_dim, the MMA gate's declines (rows < 32, K % 32, N < 256,
// dev-disable-mma-linear), any tile other than m32n256 (the epilogue
// is that shape only), and the tensor-ops surface (apple10+ owns QKV
// there via the nax candidate in the entry).
static int h3_gpu_qkv_rope_fused_bf16(h3_gpu *opaque,
                                      h3_gpu_tensor *query,
                                      h3_gpu_tensor *key,
                                      h3_gpu_tensor *value,
                                      const h3_gpu_tensor *input,
                                      const h3_gpu_tensor *weight,
                                      const h3_gpu_tensor *q_norm,
                                      const h3_gpu_tensor *k_norm,
                                      const h3_gpu_tensor *rope_cos,
                                      const h3_gpu_tensor *rope_sin,
                                      uint32_t rows, uint32_t input_dim,
                                      uint32_t heads, uint32_t head_dim,
                                      uint32_t rope_half, float epsilon) {
    if (TENSOR(query).dtype != H3_GPU_BF16 ||
        TENSOR(key).dtype != H3_GPU_BF16 ||
        TENSOR(value).dtype != H3_GPU_BF16 ||
        TENSOR(input).dtype != H3_GPU_BF16 ||
        TENSOR(weight).dtype != H3_GPU_BF16 ||
        TENSOR(q_norm).dtype != H3_GPU_BF16 ||
        TENSOR(k_norm).dtype != H3_GPU_BF16 ||
        TENSOR(rope_cos).dtype != H3_GPU_BF16 ||
        TENSOR(rope_sin).dtype != H3_GPU_BF16) return 0;
    if (head_dim != 128 || rope_half * 2 > head_dim) return 0;
    H3GPU *gpu = GPU(opaque);
    const uint32_t inner = heads * head_dim;
    // The shared MMA gate decides "MMA territory" (and honors
    // dev-disable-mma-linear); the fused kernel exists only for the
    // m32n256 tile — production QKV (K = 5376 >= 4096, N = 3*INNER
    // % 256 == 0) always lands there, anything else declines to the
    // split. n is the qkv weight's full row count (3*inner).
    const char *tile_name = NULL;
    uint32_t tile_m = 0, tile_n = 0, threads = 0;
    if (!h3_gpu_mma_linear_tile(gpu, H3_GPU_BF16, rows, input_dim,
                                inner * 3, &tile_name, &tile_m,
                                &tile_n, &threads)) return 0;
    if (tile_n != 256) return 0;
    // The tensor-ops surface owns QKV on apple10+ (the nax split
    // candidate in the entry); the fused tile is the non-tensor-ops
    // (MMA-territory) route only.
    if (gpu.tensorOpsEnabled) return 0;
    NSString *fused = [NSString stringWithUTF8String:
        gpu.caps.apple9 ? "h3_qkv_rope_fused_m32n256_bf16"
                        : "h3_qkv_rope_fused_m32n256_bf16_emu"];
    if (!h3_gpu_require_command(gpu)) return 0;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, fused);
    if (!pipeline) return 0;
    // rope_half == 0 (the refiner's dummy-table case) requires zero
    // rope elements; the kernel never reads the tables then.
    size_t rope_count = (size_t)rows * rope_half;
    if (!h3_gpu_require_dtype(gpu, input, (size_t)rows * input_dim,
                              H3_GPU_BF16, @"fused QKV input") ||
        !h3_gpu_require_dtype(gpu, weight,
                              (size_t)inner * 3 * input_dim, H3_GPU_BF16,
                              @"fused QKV weight") ||
        !h3_gpu_require_dtype(gpu, q_norm, head_dim, H3_GPU_BF16,
                              @"fused Q norm") ||
        !h3_gpu_require_dtype(gpu, k_norm, head_dim, H3_GPU_BF16,
                              @"fused K norm") ||
        !h3_gpu_require_dtype(gpu, rope_cos, rope_count, H3_GPU_BF16,
                              @"fused RoPE cosine") ||
        !h3_gpu_require_dtype(gpu, rope_sin, rope_count, H3_GPU_BF16,
                              @"fused RoPE sine") ||
        !h3_gpu_require_dtype(gpu, query, (size_t)rows * inner,
                              H3_GPU_BF16, @"fused query") ||
        !h3_gpu_require_dtype(gpu, key, (size_t)rows * inner,
                              H3_GPU_BF16, @"fused key") ||
        !h3_gpu_require_dtype(gpu, value, (size_t)rows * inner,
                              H3_GPU_BF16, @"fused value")) return 0;
    // Row-tail capacity, exactly as h3_gpu_linear's tile dispatch and
    // the K4a fused MLP: the kernel reads input rows up to align64
    // (rows); the store guards keep writes inside the exact sizes.
    // Same pad cache and key, so a shape's split linear and this
    // share one pad buffer.
    const uint64_t padded_elements =
        h3_gpu_mma_padded_elements(rows, input_dim);
    const h3_gpu_tensor *mma_input = input;
    if (TENSOR(input).elements < padded_elements) {
        NSString *padKey = [NSString stringWithFormat:@"pad:%@:%u:%u",
            gpu_dtypes[H3_GPU_BF16].str, rows, input_dim];
        H3Tensor *pad = gpu.mmaInputPadCache[padKey];
        if (!pad) {
            // +1 retained handle; the dictionary takes ownership.
            pad = CFBridgingRelease(h3_gpu_tensor_new(
                opaque, (size_t)padded_elements, H3_GPU_BF16));
            if (!pad) {
                h3_gpu_set_error(gpu,
                                 @"cannot allocate MMA row-pad scratch");
                return 0;
            }
            gpu.mmaInputPadCache[padKey] = pad;
        }
        @autoreleasepool {
            id<MTLBlitCommandEncoder> encoder =
                [gpu.command blitCommandEncoder];
            [encoder copyFromBuffer:TENSOR(input).buffer
                        sourceOffset:0
                            toBuffer:pad.buffer
                    destinationOffset:0
                                size:(size_t)rows * input_dim *
                                         gpu_dtypes[H3_GPU_BF16].size];
            [encoder endEncoding];
        }
        mma_input = (h3_gpu_tensor *)(__bridge void *)pad;
    }
    qkv_rope_fused_args args = {rows, input_dim, heads, head_dim,
                                rope_half, epsilon};
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(mma_input).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(q_norm).buffer offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(k_norm).buffer offset:0 atIndex:3];
        [encoder setBuffer:TENSOR(rope_cos).buffer offset:0 atIndex:4];
        [encoder setBuffer:TENSOR(rope_sin).buffer offset:0 atIndex:5];
        [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:6];
        [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:7];
        [encoder setBuffer:TENSOR(value).buffer offset:0 atIndex:8];
        [encoder setBytes:&args length:sizeof(args) atIndex:9];
        // Grid: the tile's own row axis x the grouped projection's
        // column tiles (N = 3*inner is % tile_n == 0 by the gate).
        // Each 256-col tile covers exactly two whole head sections.
        [encoder dispatchThreadgroups:
                MTLSizeMake((rows + tile_m - 1) / tile_m,
                            (inner * 3) / tile_n, 1)
                     threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    // The fused dispatch replaces the split's linear-tile mma+1 and
    // coop direct+1 with a single MMA-territory dispatch (K4a's
    // fused-tile counting precedent).
    stats.mma_linear_dispatches++;
    gpu.stats = stats;
    return 1;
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
    // K4b: the fused QKV+norm+RoPE tile (bf16, MMA territory,
    // non-tensor-ops) replaces the linear tile + coop epilogue with
    // one dispatch and never writes the qkv intermediate. Declines
    // silently to the NAX candidate / split below (the f16 route
    // keeps the split; see h3_gpu_qkv_rope_fused_bf16).
    if (dtype == H3_GPU_BF16 &&
        !h3_dev_get()->dev_disable_fused_qkv_rope &&
        h3_gpu_qkv_rope_fused_bf16(opaque, query, key, value, input,
                                   weight, q_norm, k_norm, rope_cos,
                                   rope_sin, rows, input_dim, heads,
                                   head_dim, rope_half, epsilon)) {
        return 1;
    }
    if (!gpu.tensorOpsEnabled || dtype != H3_GPU_BF16) goto skip_tensor_ops;
    BOOL candidate = rows >= 64 && rows <= 2048 &&
        input_dim == 5376 && heads == 56 && head_dim == 128 &&
        rope_half == 48 &&
        (gpu.tensorOpsMode == 1 || gpu.tensorOpsMode == 3 ||
         gpu.tensorOpsMode == 4) &&
        !h3_dev_get()->dev_disable_nax_linear &&
        !h3_dev_get()->dev_disable_split_nax_qkv;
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
        uint32_t headMajor = !h3_dev_get()->dev_disable_head_major_sdpa;
        typedef struct {
            uint32_t rows, input_dim, heads, head_dim, rope_half, head_major;
            float epsilon;
        } qkv_project_rope_args;
        qkv_project_rope_args args = {
            rows, input_dim, heads, head_dim, rope_half, headMajor, epsilon
        };
        id<MTLComputePipelineState> projection = h3_gpu_pipeline(
            gpu, @"h3_qkv_project_split_nax_r128_morton4_bf16");
        id<MTLComputePipelineState> rope = h3_gpu_pipeline(
            gpu, @"h3_qk_rope_nax_inplace_bf16");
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

// bf16 MLP scratch accessor (K4a). act (the SwiGLU output, padded to
// align64 rows for FC2's MMA input — splash's paddedRows contract) is
// allocated for both routes; fc1 (rows*2FFN) only for the split — the
// fused FC1+SwiGLU tile writes act directly, so fc1 is allocated lazily
// on first split use. Keyed per shape for the GPU lifetime, released
// with the cache at teardown; the input/fc2 slots stay nil (FC2 writes
// the caller's output directly). The f16 scale-256 variant shares the
// class under its own dtype-prefixed keys.
static H3MLPSplit *h3_gpu_mlp_bf16_scratch(h3_gpu *opaque, uint32_t rows,
                                 uint32_t input_dim, uint32_t hidden_dim,
                                 uint32_t output_dim, int need_fc1) {
    H3GPU *gpu = GPU(opaque);
    NSString *key = [NSString stringWithFormat:@"bf16:%u:%u:%u:%u", rows,
                     input_dim, hidden_dim, output_dim];
    H3MLPSplit *scratch = gpu.mlpSplitCache[key];
    if (scratch && (!need_fc1 || scratch.fc1)) return scratch;
    if (!scratch) scratch = [[H3MLPSplit alloc] init];
    if (!scratch.act) {
        // h3_gpu_tensor_new returns a +1 retained handle; hand it to
        // the strong properties (one owner, released with the cache).
        // Padded to align64 rows: FC2's input feeds the MMA linear,
        // which reads up to align64(rows) rows (splash's paddedRows
        // contract), so that dispatch stays copy-free for any rows.
        scratch.act = CFBridgingRelease(
            h3_gpu_tensor_new(opaque,
                              (size_t)h3_gpu_mma_padded_elements(rows,
                                                                 hidden_dim),
                              H3_GPU_BF16));
        if (!scratch.act) {
            h3_gpu_set_error(gpu, @"cannot allocate un-fused bf16 MLP scratch");
            return 0;
        }
    }
    if (need_fc1 && !scratch.fc1) {
        scratch.fc1 = CFBridgingRelease(
            h3_gpu_tensor_new(opaque, (size_t)rows * hidden_dim * 2,
                              H3_GPU_BF16));
        if (!scratch.fc1) {
            h3_gpu_set_error(gpu, @"cannot allocate un-fused bf16 MLP scratch");
            return 0;
        }
    }
    gpu.mlpSplitCache[key] = scratch;
    return scratch;
}

// Un-fused bf16 MLP: FC1 / SwiGLU / FC2 as separate dispatches so the
// two matmuls ride h3_gpu_linear (and therefore the MMA-linear gate).
// Numerics: bf16 matmuls with fp32 accumulation, SwiGLU in fp32
// rounded to bf16 (h3_swiglu_bf16 — the retired graph rounded per op,
// so a few bf16 ulps may differ), FC2 writes the caller's bf16 output
// directly (no scale chain). This is the split leg of the K4a A/B and
// the fallback for every fused-decline shape.
static int h3_gpu_mlp_split_bf16(h3_gpu *opaque, h3_gpu_tensor *output,
                                 const h3_gpu_tensor *input,
                                 const h3_gpu_tensor *fc1,
                                 const h3_gpu_tensor *fc2, uint32_t rows,
                                 uint32_t input_dim, uint32_t hidden_dim,
                                 uint32_t output_dim) {
    H3MLPSplit *scratch = h3_gpu_mlp_bf16_scratch(opaque, rows, input_dim,
                                                  hidden_dim, output_dim, 1);
    if (!scratch) return 0;
    if (!h3_gpu_require_command(GPU(opaque))) return 0;
    if (!h3_gpu_linear(opaque, (h3_gpu_tensor *)(__bridge void *)scratch.fc1,
                       input, fc1, NULL, rows, input_dim,
                       hidden_dim * 2)) return 0;
    if (!h3_gpu_swiglu(opaque, (h3_gpu_tensor *)(__bridge void *)scratch.act,
                       (h3_gpu_tensor *)(__bridge void *)scratch.fc1,
                       rows, hidden_dim)) return 0;
    if (!h3_gpu_linear(opaque, output,
                       (h3_gpu_tensor *)(__bridge void *)scratch.act, fc2,
                       NULL, rows, hidden_dim, output_dim)) return 0;
    return 1;
}

// K4a: FC1+SwiGLU fused bf16 MLP entry. FC1 rides the m32n256 MMA tile
// with the SwiGLU epilogue (linear_tile.metal: the weight rows are
// remapped in-kernel — fragment i=0 reads gate row o, i=1 the up row
// FFN+o, i=2/3 the o+8 pair — so the weight keeps its original
// [2*FFN][K] layout, no repack), writing the padded act buffer
// directly: the rows*2FFN fc1 round-trip (write + read) and the
// standalone swiglu dispatch disappear (3 dispatches -> 2). Byte-exact
// with the split: the epilogue rounds the fp32 accumulator to bf16
// in-register before the silu product — the same rounding boundary the
// split's store (h3_f32_to_bf16 / bfloat()) and readback
// (h3_bf16_to_f32 / float()) sit on. Every decline returns 0 before
// any compute dispatch (the internal pad scratch is the only side
// effect, and it is idempotent), so the split fallback is safe.
static int h3_gpu_mlp_swiglu_fused_bf16(h3_gpu *opaque, h3_gpu_tensor *output,
                                        const h3_gpu_tensor *input,
                                        const h3_gpu_tensor *fc1,
                                        const h3_gpu_tensor *fc2, uint32_t rows,
                                        uint32_t input_dim, uint32_t hidden_dim,
                                        uint32_t output_dim) {
    H3GPU *gpu = GPU(opaque);
    // The shared MMA gate decides "MMA territory" (and honors
    // dev-disable-mma-linear); the fused kernel exists only for the
    // m32n256 tile — production FC1 (K >= 4096, N = 2*FFN % 256 == 0)
    // always lands there, anything else declines to the split. n is
    // the fc1 weight's full row count (2*FFN).
    const char *tile_name = NULL;
    uint32_t tile_m = 0, tile_n = 0, threads = 0;
    if (!h3_gpu_mma_linear_tile(gpu, H3_GPU_BF16, rows, input_dim,
                                hidden_dim * 2, &tile_name, &tile_m,
                                &tile_n, &threads)) return 0;
    if (tile_n != 256) return 0;
    // The tensor-ops surface owns FC1 on apple10+ (nax linear, or the
    // full nax MLP route via h3_gpu_mlp_nax_bf16); the fused tile is
    // the non-tensor-ops (MMA-territory) route only.
    if (gpu.tensorOpsEnabled) return 0;
    NSString *fused = [NSString stringWithUTF8String:
        gpu.caps.apple9 ? "h3_linear_swiglu_m32n256_bf16"
                        : "h3_linear_swiglu_m32n256_bf16_emu"];
    if (!h3_gpu_require_command(gpu)) return 0;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, fused);
    if (!pipeline) return 0;
    H3MLPSplit *scratch = h3_gpu_mlp_bf16_scratch(opaque, rows, input_dim,
                                                  hidden_dim, output_dim, 0);
    if (!scratch) return 0;
    // Row-tail capacity, exactly as h3_gpu_linear's tile dispatch: the
    // kernel reads input rows up to align64(rows); the store guard
    // keeps writes inside the exact-sized act. Same pad cache and key
    // as h3_gpu_linear, so a shape's split FC1 and this share one pad
    // buffer.
    const uint64_t padded_elements =
        h3_gpu_mma_padded_elements(rows, input_dim);
    const h3_gpu_tensor *mma_input = input;
    if (TENSOR(input).elements < padded_elements) {
        NSString *padKey = [NSString stringWithFormat:@"pad:%@:%u:%u",
            gpu_dtypes[H3_GPU_BF16].str, rows, input_dim];
        H3Tensor *pad = gpu.mmaInputPadCache[padKey];
        if (!pad) {
            // +1 retained handle; the dictionary takes ownership.
            pad = CFBridgingRelease(h3_gpu_tensor_new(
                opaque, (size_t)padded_elements, H3_GPU_BF16));
            if (!pad) {
                h3_gpu_set_error(gpu,
                                 @"cannot allocate MMA row-pad scratch");
                return 0;
            }
            gpu.mmaInputPadCache[padKey] = pad;
        }
        @autoreleasepool {
            id<MTLBlitCommandEncoder> encoder =
                [gpu.command blitCommandEncoder];
            [encoder copyFromBuffer:TENSOR(input).buffer
                        sourceOffset:0
                            toBuffer:pad.buffer
                    destinationOffset:0
                                size:(size_t)rows * input_dim *
                                         gpu_dtypes[H3_GPU_BF16].size];
            [encoder endEncoding];
        }
        mma_input = (h3_gpu_tensor *)(__bridge void *)pad;
    }
    linear_swiglu_args args = {rows, input_dim, hidden_dim};
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(mma_input).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(fc1).buffer offset:0 atIndex:1];
        [encoder setBuffer:scratch.act.buffer offset:0 atIndex:2];
        [encoder setBytes:&args length:sizeof(args) atIndex:3];
        // Grid over SwiGLU output columns: the tile's TileN weight
        // columns are TileN/2 outputs, so ceil(hidden_dim / (tile_n/2))
        // column tiles; the row axis is the tile's own ceil(rows/tile_m).
        [encoder dispatchThreadgroups:
                MTLSizeMake((rows + tile_m - 1) / tile_m,
                            (hidden_dim + tile_n / 2 - 1) / (tile_n / 2), 1)
                     threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.mma_linear_dispatches++;
    gpu.stats = stats;
    // FC2 rides h3_gpu_linear on the padded act — the same dispatch the
    // split's FC2 makes (MMA tile for the production shape).
    if (!h3_gpu_linear(opaque, output,
                       (h3_gpu_tensor *)(__bridge void *)scratch.act, fc2,
                       NULL, rows, hidden_dim, output_dim)) return 0;
    return 1;
}

int h3_gpu_mlp(h3_gpu *opaque, h3_gpu_tensor *output,
               const h3_gpu_tensor *input,
               const h3_gpu_tensor *fc1,
               const h3_gpu_tensor *fc2,
               uint32_t rows, uint32_t input_dim,
               uint32_t hidden_dim, uint32_t output_dim) {
    h3_gpu_dtype input_dtype = TENSOR(output).dtype;
    if (TENSOR(fc1).dtype != input_dtype || TENSOR(fc2).dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_require_elements(gpu, input, (size_t)rows * input_dim, @"MLP input") ||
        !h3_gpu_require_elements(gpu, fc1, (size_t)hidden_dim * 2 * input_dim, @"MLP fc1") ||
        !h3_gpu_require_elements(gpu, fc2, (size_t)output_dim * hidden_dim, @"MLP fc2") ||
        !h3_gpu_require_elements(gpu, output, (size_t)rows * output_dim, @"MLP output") ||
        !h3_gpu_require_command(gpu)) return 0;
    // K7 increment 10: MPSGraph is gone from every linear function.
    // K4a: the bf16 MLP first tries the fused FC1+SwiGLU tile (2
    // dispatches including FC2; dev-disable-fused-mlp keeps the
    // 3-dispatch split as the A/B escape hatch — h3_dit.c gates its
    // inline diagnostic path on the same knob). Gate declines (rows <
    // 32, K % 32, small N, dev-disable-mma-linear, tile != m32n256,
    // the tensor-ops surface) fall through to the split: FC1 / SwiGLU
    // / FC2 ride h3_gpu_linear (MMA tiles where the gate accepts, the
    // naive 16x16 kernel for odd shapes). Other dtypes have no split
    // path and no caller — the bf16 default DiT route is the only user
    // (the f16 route has its own scale-256 function).
    if (input_dtype != H3_GPU_BF16) {
        h3_gpu_set_error(gpu,
            @"MLP supports bf16 only (the f16 route uses h3_gpu_mlp_scale_256_f16)");
        return 0;
    }
    if (!h3_dev_get()->dev_disable_fused_mlp &&
        h3_gpu_mlp_swiglu_fused_bf16(opaque, output, input, fc1, fc2,
                                     rows, input_dim, hidden_dim,
                                     output_dim)) {
        return 1;
    }
    return h3_gpu_mlp_split_bf16(opaque, output, input, fc1, fc2,
                                 rows, input_dim, hidden_dim, output_dim);
}

static int h3_sdpa_flash_f32_d64(h3_gpu *opaque, h3_gpu_tensor *output,
                                 const h3_gpu_tensor *query,
                                 const h3_gpu_tensor *key,
                                 const h3_gpu_tensor *value,
                                 uint32_t sequence, uint32_t heads,
                                 float scale);
static int h3_sdpa_flash_bf16_d72(h3_gpu *opaque, h3_gpu_tensor *output,
                                  const h3_gpu_tensor *query,
                                  const h3_gpu_tensor *key,
                                  const h3_gpu_tensor *value,
                                  uint32_t sequence, uint32_t heads,
                                  float scale);
static int h3_sdpa_flash_bf16_d64(h3_gpu *opaque, h3_gpu_tensor *output,
                                  const h3_gpu_tensor *query,
                                  const h3_gpu_tensor *key,
                                  const h3_gpu_tensor *value,
                                  uint32_t sequence, uint32_t heads,
                                  float scale);
static int h3_sdpa_flash_f32_d256_causal(h3_gpu *opaque,
                                         h3_gpu_tensor *output,
                                         const h3_gpu_tensor *query,
                                         const h3_gpu_tensor *key,
                                         const h3_gpu_tensor *value,
                                         uint32_t batch,
                                         uint32_t sequence,
                                         uint32_t heads, float scale);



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
    /* K7 increment 15: f32 non-causal batch-1 head_dim-64 SDPA (the
     * video VAE decoder) rides the f32 flash kernel. K7 inc 32: the
     * graph fallback is retired — a decline (dev-disable-sdpa-flash,
     * family < 7) or a failed attempt is a hard error below. */
    if (input_dtype == H3_GPU_F32 && output_dtype == H3_GPU_F32 &&
        batch == 1 && !causal && !outputHeadMajor && head_dim == 64) {
        if (h3_sdpa_flash_f32_d64(opaque, output, query, key, value,
                                  sequence, heads, scale)) return 1;
    }
    /* K7 increment 16: bf16 non-causal batch-1 ROW-MAJOR head_dim-72
     * SDPA (the Qwen vision encoder) rides the emulated staged flash
     * kernel — 72 = 64 + 8 zero-pads to the family's 64-dim QK block
     * inside h3_sdpa_flash_d72_staged8_emu_bf16. Family 9+ also runs
     * the emu route for now: the native D=72 twin follows the
     * family-9 hardware A/B (the native bfloat path is unmeasurable
     * on this box). Row-major only — the headMajor flag was consumed
     * above, so the local variable gates a head-major caller's branch
     * off; a head-major caller declines (inc 32: no graph fallback). */
    if (input_dtype == H3_GPU_BF16 && output_dtype == H3_GPU_BF16 &&
        batch == 1 && !causal && !outputHeadMajor && head_dim == 72 &&
        !headMajor) {
        if (h3_sdpa_flash_bf16_d72(opaque, output, query, key, value,
                                   sequence, heads, scale)) return 1;
    }
    /* K7 inc 36: bf16 non-causal batch-1 ROW-MAJOR head_dim-64 SDPA
     * (the 4b Qwen vision tower — head_dim 64 where the 8b/32b towers
     * are 72) rides the D=64 staged8 emu kernel: the d72 clone minus
     * its tail, since 64 is exactly one QK block (no zero-padded
     * chunks, no guarded loads, no tail-step skip). Same gate shape
     * as the d72 entry — row-major only, head-major callers decline. */
    if (input_dtype == H3_GPU_BF16 && output_dtype == H3_GPU_BF16 &&
        batch == 1 && !causal && !outputHeadMajor && head_dim == 64 &&
        !headMajor) {
        if (h3_sdpa_flash_bf16_d64(opaque, output, query, key, value,
                                   sequence, heads, scale)) return 1;
    }
    /* K7 increment 17: f32 CAUSAL head_dim-256 SDPA (the audio VAE
     * encoder — f32, 8 heads, batch 2) rides the device-direct causal
     * flash kernel: the last SDPA graph surface. Batched (grid z) with
     * a per-batch causal mask; f32 inputs are never head-major (the
     * headMajor flag above is bf16/f16-only), so the layout is always
     * row-major [batch][row][head][dim]. A decline is an error
     * (inc 32: the graph is retired). */
    if (input_dtype == H3_GPU_F32 && output_dtype == H3_GPU_F32 &&
        causal && !outputHeadMajor && head_dim == 256) {
        if (h3_sdpa_flash_f32_d256_causal(opaque, output, query, key,
                                          value, batch, sequence, heads,
                                          scale))
            return 1;
    }
    /* K7 inc 32: MPSGraph is retired. The flash gates above cover every
     * production SDPA surface (video VAE decoder f32 d64, Qwen vision
     * bf16 d72, 4b Qwen vision bf16 d64, audio VAE
     * encoder f32 d256 causal); a shape outside them has no route left
     * — a decline is a hard error, the same precedent the DiT flash
     * entries took when their graph fallback went. */
    h3_gpu_set_error(gpu,
        @"SDPA outside the native flash gates (batch %u, sequence %u, "
        @"heads %u, head_dim %u, causal %d, head-major %d)",
        batch, sequence, heads, head_dim, causal, outputHeadMajor);
    return 0;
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

// K7 increment 4 gate: the register-MMA flash attention covers bf16
// and f16 full (non-causal) SDPA at head_dim 128 on family 7+ — the
// emulated bf16 path widens to exact fp32 and runs fp32 MMAs (the
// only correct option below family 9, where the native bfloat simdgroup
// path silently corrupts — 2026-12-11 probe); family 9+ routes the
// direct structure to the native-bf16 kernel. dev-disable-sdpa-flash
// opts out (the MPSGraph fallback is gone, so this is now a hard
// error, kept for proving the flash kernel is load-bearing).
static int h3_gpu_sdpa_flash_ok(H3GPU *gpu, uint32_t sequence,
                                uint32_t heads, uint32_t head_dim,
                                uint32_t expect_head_dim) {
    if (h3_dev_get()->dev_disable_sdpa_flash) return 0;
    if (!gpu.caps.apple7) return 0;
    if (head_dim != expect_head_dim || !sequence || !heads) return 0;
    return 1;
}

// Shared flash dispatch: everything except the dtype check, the
// scratch tag and the flash kernel name is identical between the bf16
// and f16 entries (the V^T staging kernel is dtype-neutral).
static int h3_sdpa_flash_dispatch(h3_gpu *opaque, h3_gpu_tensor *output,
                                  const h3_gpu_tensor *query,
                                  const h3_gpu_tensor *key,
                                  const h3_gpu_tensor *value,
                                  uint32_t batch,
                                  uint32_t sequence, uint32_t heads,
                                  uint32_t head_dim, float scale,
                                  int output_head_major,
                                  h3_gpu_dtype dtype,
                                  NSString *kernel_name,
                                  int staged_v,
                                  uint32_t expect_head_dim,
                                  NSString *vt_kernel_name,
                                  uint32_t threads) {
    if (TENSOR(output).dtype != dtype || TENSOR(query).dtype != dtype ||
        TENSOR(key).dtype != dtype || TENSOR(value).dtype != dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    if (!h3_gpu_sdpa_flash_ok(gpu, sequence, heads, head_dim,
                              expect_head_dim)) return 0;
    size_t count = (size_t)batch * sequence * heads * head_dim;
    if (!h3_gpu_require_command(gpu) ||
        !h3_gpu_require_elements(gpu, query, count, @"flash SDPA query") ||
        !h3_gpu_require_elements(gpu, key, count, @"flash SDPA key") ||
        !h3_gpu_require_elements(gpu, value, count, @"flash SDPA value") ||
        !h3_gpu_require_elements(gpu, output, count, @"flash SDPA output"))
        return 0;
    // V^T staging buffer ([head, dim, token], tokens padded to 32),
    // cached per (sequence, heads, dtype) so every block and step
    // reuses it. The staged-V variant (E5 f16) reads raw V inside the
    // flash kernel instead and skips the pre-pass entirely.
    const uint32_t vt_stride = (sequence + 31) & ~31u;
    h3_gpu_tensor *t_vt = NULL;
    id<MTLComputePipelineState> vt_pipeline = nil;
    if (!staged_v) {
        NSString *cacheKey = [NSString stringWithFormat:@"vt:%u:%u:%u:%d",
                                               sequence, heads, batch,
                                               (int)dtype];
        H3SDPAFlash *scratch = gpu.sdpaFlashCache[cacheKey];
        if (!scratch) {
            scratch = [[H3SDPAFlash alloc] init];
            // h3_gpu_tensor_new returns a +1 retained handle; hand it
            // to the strong property (one owner, released with the
            // cache).
            scratch.vt = CFBridgingRelease(
                h3_gpu_tensor_new(opaque,
                                  (size_t)batch * heads * head_dim *
                                      vt_stride,
                                  dtype));
            if (!scratch.vt) {
                h3_gpu_set_error(gpu,
                                 @"cannot allocate flash SDPA V^T scratch");
                return 0;
            }
            gpu.sdpaFlashCache[cacheKey] = scratch;
        }
        t_vt = (h3_gpu_tensor *)(__bridge void *)scratch.vt;
        vt_pipeline = h3_gpu_pipeline(gpu, vt_kernel_name);
    }
    id<MTLComputePipelineState> pipeline =
        h3_gpu_pipeline(gpu, kernel_name);
    if ((!staged_v && !vt_pipeline) || !pipeline) return 0;
    // Input layout: head-major [1, heads, sequence, head_dim] when a
    // fused producer set the flag, else row-major
    // [1, sequence, heads, head_dim] — the same detection as
    // h3_gpu_sdpa_impl. The flag is consumed only now that dispatch is
    // guaranteed, so a gated-out caller can still fall back to the
    // graph path with it intact.
    const int headMajor = gpu.headMajorSDPAInputs;
    gpu.headMajorSDPAInputs = NO;
    const uint32_t row_stride = headMajor ? head_dim : heads * head_dim;
    const uint32_t head_stride = headMajor ? sequence * head_dim : head_dim;
    const uint32_t o_row_stride =
        output_head_major ? head_dim : heads * head_dim;
    const uint32_t o_head_stride =
        output_head_major ? sequence * head_dim : head_dim;

    if (!staged_v) {
        sdpa_vt_args vt_args = {sequence, row_stride, head_stride,
                                vt_stride, heads};
        @autoreleasepool {
            id<MTLComputeCommandEncoder> encoder =
                [gpu.command computeCommandEncoder];
            [encoder setComputePipelineState:vt_pipeline];
            [encoder setBuffer:TENSOR(value).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(t_vt).buffer offset:0 atIndex:1];
            [encoder setBytes:&vt_args length:sizeof(vt_args) atIndex:2];
            [encoder dispatchThreadgroups:
                MTLSizeMake(vt_stride / 32, head_dim / 32, heads * batch)
                         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [encoder endEncoding];
        }
    }

    // E5 staged-V variant: the scale is pre-multiplied by log2(e) so
    // the kernel's softmax runs natively in the exp2/SFU domain, and
    // buffer 2 carries raw V (same [row, head, dim] layout as K).
    const float kernel_scale =
        staged_v ? scale * 1.4426950408889634f : scale;
    sdpa_flash_args args = {sequence, row_stride, head_stride,
                            row_stride, head_stride, vt_stride,
                            o_row_stride, o_head_stride, kernel_scale,
                            heads};
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:1];
        [encoder setBuffer:(staged_v ? TENSOR(value).buffer
                                     : TENSOR(t_vt).buffer)
                    offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
        [encoder setBytes:&args length:sizeof(args) atIndex:4];
        [encoder dispatchThreadgroups:
            MTLSizeMake((sequence + 63) / 64, heads, batch)
                     threadsPerThreadgroup:
                         MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches += staged_v ? 1 : 2;
    gpu.stats = stats;
    return 1;
}

// Native bf16 flash (the default DiT dtype on family 9+): hardware
// bfloat x bfloat MMA in both structures. Two structures, routed on
// sequence — the crossover history is E11.1's: the EMULATED direct
// kernel declines monotonically (6.73 at 16,384 to 2.78 at 131,072)
// while the emulated staged kernel holds 4.57 flat, so they cross near
// 70,000 and H3_FLASH_BF16_DIRECT_MAX = 65,536 routes the long tail to
// staged. The native staged twin (E13) exists to lift that floor: with
// hardware MMA the staged structure should reach f16-class rates and
// the native crossover should land near f16's ~16,384 — unmeasured
// until an M3/M4+ machine, so the shared constant keeps E11.1's value
// until the A/B says otherwise. dev-flash-bf16-mode=direct|staged pins
// one for benchmarking.
//
// Family 9+ only: the native bfloat simdgroup path silently corrupts
// on Apple7 (2026-12-11 probe), so families 7-8 run
// h3_gpu_sdpa_flash_bf16_emu instead — the caller's cascade
// (run_sdpa_flash in h3_dit.c) checks the family first. This entry
// gates out below 9 rather than silently substituting.
int h3_gpu_sdpa_flash_bf16(h3_gpu *opaque, h3_gpu_tensor *output,
                           const h3_gpu_tensor *query,
                           const h3_gpu_tensor *key,
                           const h3_gpu_tensor *value, uint32_t sequence,
                           uint32_t heads, uint32_t head_dim, float scale,
                           int output_head_major) {
    const H3GPU *gpu = GPU(opaque);
    if (!gpu.caps.apple9) return 0;
    const char *mode = h3_dev_get()->dev_flash_bf16_mode;
    int staged = sequence > H3_FLASH_BF16_DIRECT_MAX;
    if (mode && strcmp(mode, "direct") == 0) staged = 0;
    else if (mode && strcmp(mode, "staged") == 0) staged = 1;
    return h3_sdpa_flash_dispatch(opaque, output, query, key, value,
                                  1, sequence, heads, head_dim, scale,
                                  output_head_major, H3_GPU_BF16,
                                  staged ? @"h3_sdpa_flash_staged_bf16"
                                         : @"h3_sdpa_flash_direct_bf16",
                                  staged ? 1 : 0, 128,
                                  staged ? nil : @"h3_sdpa_vt_u16",
                                  staged ? 128 : 256);
}

// Emulated bf16 flash (families 7-8, and the H3_FLASH_BF16_EMULATE
// A/B fallback on 9+): the fp32-widened kernels — operands widen by
// bit shift and the MMAs run fp32, the only correct bf16 path below
// family 9 where the native bfloat simdgroup path silently corrupts.
// Same two-structure sequence routing and the same
// H3_FLASH_BF16_DIRECT_MAX crossover as the native entry (the 65,536
// boundary was measured on exactly these kernels, E11.1).
int h3_gpu_sdpa_flash_bf16_emu(h3_gpu *opaque, h3_gpu_tensor *output,
                               const h3_gpu_tensor *query,
                               const h3_gpu_tensor *key,
                               const h3_gpu_tensor *value, uint32_t sequence,
                               uint32_t heads, uint32_t head_dim, float scale,
                               int output_head_major) {
    const char *mode = h3_dev_get()->dev_flash_bf16_mode;
    int staged = sequence > H3_FLASH_BF16_DIRECT_MAX;
    int staged8 = 0;
    if (mode && strcmp(mode, "direct") == 0) staged = 0;
    else if (mode && strcmp(mode, "staged") == 0) staged = 1;
    else if (mode && strcmp(mode, "staged8") == 0) { staged = 1; staged8 = 1; }
    return h3_sdpa_flash_dispatch(opaque, output, query, key, value,
                                  1, sequence, heads, head_dim, scale,
                                  output_head_major, H3_GPU_BF16,
                                  staged8 ? @"h3_sdpa_flash_staged8_emu_bf16"
                                  : staged ? @"h3_sdpa_flash_emu_staged_bf16"
                                           : @"h3_sdpa_flash_emu_direct_bf16",
                                  staged ? 1 : 0, 128,
                                  staged ? nil : @"h3_sdpa_vt_u16",
                                  staged8 ? 256 : (staged ? 128 : 256));
}

// f16 twin (the --use-f16-dit path): E5 staged-K/V variant (gemini
// spec) — raw V staged inside the kernel (no V^T pre-pass), 4
// simdgroups x 16 rows, register Q, log2-domain softmax. Gate and
// numerics otherwise unchanged: exact half -> fp32 widening and fp32
// MMAs.
int h3_gpu_sdpa_flash_f16(h3_gpu *opaque, h3_gpu_tensor *output,
                          const h3_gpu_tensor *query,
                          const h3_gpu_tensor *key,
                          const h3_gpu_tensor *value, uint32_t sequence,
                          uint32_t heads, uint32_t head_dim, float scale,
                          int output_head_major) {
    /* E8.1 routed two structures by sequence; K7 increment 15b
     * superseded the routing: the eight-simdgroup staged structure
     * (h3_sdpa_flash_staged8_f16) measured above BOTH incumbents at
     * every length — 7.0-7.7 TF flat from 1,797 to 131,072, against
     * the device-direct twin's decline (7.53 at 4,096 down to 6.20 at
     * 28,800 — the K/V restreaming decline, E11.1) and the 4-sg
     * staged kernel's ~6.6 ceiling. It also folds away the V^T
     * pre-pass, so the f16 route is one kernel at every sequence.
     * dev-flash-f16-mode=direct|staged|staged8 pins one for A/B. */
    const char *mode = h3_dev_get()->dev_flash_f16_mode;
    int staged8 = 1;
    int direct = 0;
    if (mode && strcmp(mode, "direct") == 0) { staged8 = 0; direct = 1; }
    else if (mode && (strcmp(mode, "staged") == 0 ||
                      strcmp(mode, "stage") == 0)) { staged8 = 0; }
    return h3_sdpa_flash_dispatch(opaque, output, query, key, value,
                                  1, sequence, heads, head_dim, scale,
                                  output_head_major, H3_GPU_F16,
                                  staged8 ? @"h3_sdpa_flash_staged8_f16"
                                  : direct ? @"h3_sdpa_flash_direct_f16"
                                           : @"h3_sdpa_flash_f16",
                                  direct ? 0 : 1, 128,
                                  direct ? @"h3_sdpa_vt_u16" : nil,
                                  staged8 ? 256 : (direct ? 256 : 128));
}

// K7 increment 15: the f32 flash entry for the video VAE decoder's
// attention — f32, non-causal, batch 1, head_dim 64, the surface the
// D=128 gate never covered. Staged structure (E5 family) at the
// direct family's eight simdgroups: raw V staged inside the kernel,
// no V^T pre-pass, 256 threads. Routed from
// h3_gpu_sdpa_impl; the gate (family 7+, dev-disable-sdpa-flash opts
// out) matches the bf16/f16 family. The graph fallback still serves
// declines for A/B.
static int h3_sdpa_flash_f32_d64(h3_gpu *opaque, h3_gpu_tensor *output,
                                 const h3_gpu_tensor *query,
                                 const h3_gpu_tensor *key,
                                 const h3_gpu_tensor *value,
                                 uint32_t sequence, uint32_t heads,
                                 float scale) {
    return h3_sdpa_flash_dispatch(opaque, output, query, key, value,
                                  1, sequence, heads, 64, scale, 0,
                                  H3_GPU_F32, @"h3_sdpa_flash_staged_f32",
                                  1, 64, nil, 256);
}

// K7 inc 36: the bf16 head_dim-64 flash entry (the 4b Qwen vision
// tower). The D=64 staged8 emu kernel is the d72 clone minus its
// tail — 64 is exactly one QK block, so there are no zero-padded
// chunks, no guarded loads, and no tail-step skip. Same one-dispatch
// staged structure (the V transpose folded into the cooperative
// load); no mode hatch — the A/B is dev-disable-sdpa-flash.
static int h3_sdpa_flash_bf16_d64(h3_gpu *opaque, h3_gpu_tensor *output,
                                  const h3_gpu_tensor *query,
                                  const h3_gpu_tensor *key,
                                  const h3_gpu_tensor *value,
                                  uint32_t sequence, uint32_t heads,
                                  float scale) {
    return h3_sdpa_flash_dispatch(opaque, output, query, key, value,
                                  1, sequence, heads, 64, scale, 0,
                                  H3_GPU_BF16,
                                  @"h3_sdpa_flash_d64_staged8_emu_bf16",
                                  1, 64, nil, 256);
}

// K7 increment 16: the bf16 head_dim-72 flash entry (the Qwen vision
// encoder). The emulated staged structure zero-pads 72 to the family's
// 64-dim QK block; no mode hatch — the A/B against the MPSGraph
// incumbent is dev-disable-sdpa-flash (the graph is the fallback, per
// the arc's standing rule). One dispatch: the staged kernel folds the
// V transpose into its cooperative load (no V^T pre-pass).
static int h3_sdpa_flash_bf16_d72(h3_gpu *opaque, h3_gpu_tensor *output,
                                  const h3_gpu_tensor *query,
                                  const h3_gpu_tensor *key,
                                  const h3_gpu_tensor *value,
                                  uint32_t sequence, uint32_t heads,
                                  float scale) {
    return h3_sdpa_flash_dispatch(opaque, output, query, key, value,
                                  1, sequence, heads, 72, scale, 0,
                                  H3_GPU_BF16,
                                  @"h3_sdpa_flash_d72_staged8_emu_bf16",
                                  1, 72, nil, 256);
}

// K7 increment 17: the f32 causal head_dim-256 flash entry (the audio
// VAE encoder's attention — f32, causal, batch 2). Device-direct
// structure: a batched V^T pre-pass (the f32 twin of h3_sdpa_vt_u16)
// plus h3_sdpa_flash_d256_causal_direct_f32; staged K is infeasible
// at D=256 f32 (a 32-token K tile is the whole 32 KiB threadgroup
// budget). No mode hatch — the A/B against the MPSGraph incumbent is
// dev-disable-sdpa-flash (the graph is the fallback, per the arc's
// standing rule).
static int h3_sdpa_flash_f32_d256_causal(h3_gpu *opaque,
                                         h3_gpu_tensor *output,
                                         const h3_gpu_tensor *query,
                                         const h3_gpu_tensor *key,
                                         const h3_gpu_tensor *value,
                                         uint32_t batch,
                                         uint32_t sequence,
                                         uint32_t heads, float scale) {
    return h3_sdpa_flash_dispatch(opaque, output, query, key, value,
                                  batch, sequence, heads, 256, scale, 0,
                                  H3_GPU_F32,
                                  @"h3_sdpa_flash_d256_causal_direct_f32",
                                  0, 256, @"h3_sdpa_vt_f32", 256);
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
        gpu, @"h3_linear_tiled_f32_to_bf16");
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
        gpu, @"h3_linear_tiled_map_f32_to_bf16");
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
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
    /* Package 4: caps-aware suffix — family 7-8 ride the emu twin,
     * family 9+ the native one (docs/bf16-native.md rule 1). */
    NSString *name = [NSString stringWithFormat:@"h3_scale_add_%@",
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
        dtype != TENSOR(value).dtype) return 0;
    /* Package 4: the rope tables are always f32 (the rope_text
     * convention — the cos/sin tables keep full precision; Q/K carry
     * the route dtype at the boundary). Both the f32 and the bf16
     * twins read float tables. */
    if (TENSOR(rope_cos).dtype != H3_GPU_F32 ||
        TENSOR(rope_sin).dtype != H3_GPU_F32) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t inner = (size_t)heads * head_dim;
    size_t count = (size_t)sequence * inner;
    size_t rope_count = (size_t)sequence * rope_half;
    if (!h3_gpu_require_dtype(gpu, qkv, count * 3, dtype, @"video QKV") ||
        !h3_gpu_require_dtype(gpu, rope_cos, rope_count, H3_GPU_F32, @"video RoPE cosine") ||
        !h3_gpu_require_dtype(gpu, rope_sin, rope_count, H3_GPU_F32, @"video RoPE sine") ||
        !h3_gpu_require_dtype(gpu, query, count, dtype, @"video query") ||
        !h3_gpu_require_dtype(gpu, key, count, dtype, @"video key") ||
        !h3_gpu_require_dtype(gpu, value, count, dtype, @"video value") ||
        rope_half * 2 > head_dim) return 0;
    qkv_args args = {sequence, heads, head_dim, rope_half, 0, epsilon};
    /* Package 4: caps-aware suffix — family 7-8 ride the emu twin,
     * family 9+ the native one (docs/bf16-native.md rule 1). */
    NSString *name = [NSString stringWithFormat:@"h3_video_qkv_rope_%@",
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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

// K7 inc 18: the visual encoder's f32 dense conv3d (h3_conv3d_m*_f32
// simdgroup MMA kernels). NDHWC / caller-padded / groups=1 / stride /
// dilation contract, but the weight must be laid out [c_out][tap][ci]
// (tap = kt*kh*kw flattened, ci fastest — the GEMM B-operand order) and
// c_in must be a multiple of 32 (clean 32-ci reduction blocks per tap).
// The encoder permutes weights once at load time; the c_in <= 4 surface
// (conv_in) routes h3_gpu_conv3d_thin_f32 and k1 no-pad convs route
// h3_gpu_linear (measured faster than this kernel's kvol=1 path).
// Families below 7 decline.
int h3_gpu_conv3d_dense_f32(h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t input_channels, uint32_t output_channels,
                      uint32_t kernel_depth, uint32_t kernel_height,
                      uint32_t kernel_width, uint32_t stride_depth,
                      uint32_t stride_height, uint32_t stride_width,
                      uint32_t dilation_depth, uint32_t dilation_height,
                      uint32_t dilation_width) {
    H3GPU *gpu = GPU(opaque);
    // Dilation 0 means "dense" (the probe's positional-init tables leave
    // the fields zeroed); everything else must be >= 1.
    const uint32_t dd = dilation_depth ? dilation_depth : 1;
    const uint32_t dh = dilation_height ? dilation_height : 1;
    const uint32_t dw = dilation_width ? dilation_width : 1;
    const uint32_t ekd = dd * (kernel_depth - 1) + 1;
    const uint32_t ekh = dh * (kernel_height - 1) + 1;
    const uint32_t ekw = dw * (kernel_width - 1) + 1;
    if (!batch || !depth || !height || !width || !input_channels ||
        !output_channels || !kernel_depth || !kernel_height ||
        !kernel_width || !stride_depth || !stride_height || !stride_width ||
        depth < ekd || height < ekh || width < ekw ||
        (input_channels % 32) != 0)
        return 0;
    if (!gpu.caps.apple7) return 0;
    uint32_t output_depth = (depth - ekd) / stride_depth + 1;
    uint32_t output_height = (height - ekh) / stride_height + 1;
    uint32_t output_width = (width - ekw) / stride_width + 1;
    const uint64_t rows = (uint64_t)batch * output_depth * output_height *
                          output_width;
    if (rows < 32) return 0;  // dispatch-bound tiny shapes stay on the graph
    size_t input_count  = (size_t)batch * depth * height * width *
                          input_channels;
    size_t weight_count = (size_t)output_channels * input_channels *
                          kernel_depth * kernel_height * kernel_width;
    size_t output_count = (size_t)batch * output_depth * output_height *
                          output_width * output_channels;
    if (!h3_gpu_require_dtype(gpu, input, input_count, H3_GPU_F32,
                              @"conv3d dense input") ||
        !h3_gpu_require_dtype(gpu, weight, weight_count, H3_GPU_F32,
                              @"conv3d dense weight") ||
        !h3_gpu_require_dtype(gpu, output, output_count, H3_GPU_F32,
                              @"conv3d dense output") ||
        (bias && !h3_gpu_require_dtype(gpu, bias, output_channels,
                                       H3_GPU_F32, @"conv3d dense bias")) ||
        !h3_gpu_require_command(gpu)) return 0;
    // Tile pick: measured 2026-12-15 (M1 Max), m64n128 ties or beats
    // m32n256 on every dense encoder shape (m32n256's N=256 tile wastes
    // half its width when c_out=128), so the default is m64n128;
    // dev-conv3d-mma-tile=32|64|256 still forces for future A/B runs.
    // Narrow-N exception: c_out <= 32 takes m256n32 — the n128 tile
    // wastes >=75% of the MMA work at c_out=24 (LUP conv_out measured
    // 1.19 TF ~= 6.11 x 24/128, pure waste bound); n32 cuts it to
    // 1.33x. Only when c_out <= 32 (grid_y stays 1; wider c_out would
    // multiply input re-reads by the extra y-tiles).
    int32_t dev_tile = h3_dev_get()->dev_conv3d_mma_tile;
    int force_tile = dev_tile >= 0 ? (int)dev_tile : 0;
    const char *tile_name;
    uint32_t tile_m, tile_n;
    if (force_tile == 32) {
        tile_name = "h3_conv3d_m32n256_f32"; tile_m = 32; tile_n = 256;
    } else if (force_tile == 256 ||
               (force_tile == 0 && output_channels <= 32)) {
        tile_name = "h3_conv3d_m256n32_f32"; tile_m = 256; tile_n = 32;
    } else {
        tile_name = "h3_conv3d_m64n128_f32"; tile_m = 64; tile_n = 128;
    }
    NSString *tile = [NSString stringWithUTF8String:tile_name];
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, tile);
    if (!pipeline) return 0;
    conv3d_args args = {
        batch, depth, height, width,
        output_depth, output_height, output_width,
        input_channels, output_channels,
        kernel_depth, kernel_height, kernel_width,
        stride_depth, stride_height, stride_width,
        bias ? 1u : 0u,
        dd, dh, dw
    };
    const h3_gpu_tensor *bias_tensor = bias ? bias : output;
    return h3_gpu_dispatch_threadgroups(gpu, tile,
        MTLSizeMake((rows + tile_m - 1) / tile_m,
                    (output_channels + tile_n - 1) / tile_n, 1),
        MTLSizeMake(256, 1, 1),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(bias_tensor).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
}

// Package B1 (bf16 reference-VAE encoder): bf16-emu twin of the dense
// conv3d. Mirrors h3_gpu_conv3d_dense_f32 exactly — same geometry gate,
// same tile pick (dev-conv3d-mma-tile honored), same dispatch — but the
// tensors are bf16 and the kernels are the _bf16_emu twins (bf16 I/O,
// hardware f32 MMAs, identical accumulation order). Registered for
// family 7-8 only; family 9+ declines cleanly (no pipeline registered).
int h3_gpu_conv3d_dense_bf16(h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t input_channels, uint32_t output_channels,
                      uint32_t kernel_depth, uint32_t kernel_height,
                      uint32_t kernel_width, uint32_t stride_depth,
                      uint32_t stride_height, uint32_t stride_width,
                      uint32_t dilation_depth, uint32_t dilation_height,
                      uint32_t dilation_width) {
    H3GPU *gpu = GPU(opaque);
    const uint32_t dd = dilation_depth ? dilation_depth : 1;
    const uint32_t dh = dilation_height ? dilation_height : 1;
    const uint32_t dw = dilation_width ? dilation_width : 1;
    const uint32_t ekd = dd * (kernel_depth - 1) + 1;
    const uint32_t ekh = dh * (kernel_height - 1) + 1;
    const uint32_t ekw = dw * (kernel_width - 1) + 1;
    if (!batch || !depth || !height || !width || !input_channels ||
        !output_channels || !kernel_depth || !kernel_height ||
        !kernel_width || !stride_depth || !stride_height || !stride_width ||
        depth < ekd || height < ekh || width < ekw ||
        (input_channels % 32) != 0)
        return 0;
    if (!gpu.caps.apple7) return 0;
    uint32_t output_depth = (depth - ekd) / stride_depth + 1;
    uint32_t output_height = (height - ekh) / stride_height + 1;
    uint32_t output_width = (width - ekw) / stride_width + 1;
    const uint64_t rows = (uint64_t)batch * output_depth * output_height *
                          output_width;
    if (rows < 32) return 0;  // dispatch-bound tiny shapes decline
    size_t input_count  = (size_t)batch * depth * height * width *
                          input_channels;
    size_t weight_count = (size_t)output_channels * input_channels *
                          kernel_depth * kernel_height * kernel_width;
    size_t output_count = (size_t)batch * output_depth * output_height *
                          output_width * output_channels;
    if (!h3_gpu_require_dtype(gpu, input, input_count, H3_GPU_BF16,
                              @"conv3d dense bf16 input") ||
        !h3_gpu_require_dtype(gpu, weight, weight_count, H3_GPU_BF16,
                              @"conv3d dense bf16 weight") ||
        !h3_gpu_require_dtype(gpu, output, output_count, H3_GPU_BF16,
                              @"conv3d dense bf16 output") ||
        (bias && !h3_gpu_require_dtype(gpu, bias, output_channels,
                                       H3_GPU_BF16, @"conv3d dense bf16 bias")) ||
        !h3_gpu_require_command(gpu)) return 0;
    int32_t dev_tile = h3_dev_get()->dev_conv3d_mma_tile;
    int force_tile = dev_tile >= 0 ? (int)dev_tile : 0;
    const char *tile_shape;
    uint32_t tile_m, tile_n;
    if (force_tile == 32) {
        tile_shape = "m32n256"; tile_m = 32; tile_n = 256;
    } else if (force_tile == 256 ||
               (force_tile == 0 && output_channels <= 32)) {
        tile_shape = "m256n32"; tile_m = 256; tile_n = 32;
    } else {
        tile_shape = "m64n128"; tile_m = 64; tile_n = 128;
    }
    // Package B4: family 9+ dispatches the native bfloat tiles (hardware
    // bfloat MMA, fp32 accumulate); families 7-8 keep the f32-widened
    // emu tiles (docs/bf16-native.md rule 1 — apple9+ never runs emu).
    NSString *tile = gpu.caps.apple9
        ? [NSString stringWithFormat:@"h3_conv3d_%s_bf16", tile_shape]
        : [NSString stringWithFormat:@"h3_conv3d_%s_bf16_emu", tile_shape];
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, tile);
    if (!pipeline) return 0;
    conv3d_args args = {
        batch, depth, height, width,
        output_depth, output_height, output_width,
        input_channels, output_channels,
        kernel_depth, kernel_height, kernel_width,
        stride_depth, stride_height, stride_width,
        bias ? 1u : 0u,
        dd, dh, dw
    };
    const h3_gpu_tensor *bias_tensor = bias ? bias : output;
    return h3_gpu_dispatch_threadgroups(gpu, tile,
        MTLSizeMake((rows + tile_m - 1) / tile_m,
                    (output_channels + tile_n - 1) / tile_n, 1),
        MTLSizeMake(256, 1, 1),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(bias_tensor).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
}

// K7 inc 18: thin-c_in MMA f32 conv3d (h3_conv3d_thin_m*_f32) — the
// small-channel surfaces (c_in <= 4, e.g. the encoder's conv_in, c=3)
// that the dense kernel's 32-ci-block gate declines. Same NDHWC /
// caller-padded / groups=1 / stride / dilation contract as
// h3_gpu_conv3d_dense_f32 (dilation 0 normalizes to 1), but the weight
// must be pre-packed [c_out][blk][8 taps][4 ci slots]:
// packed[co][blk][tap_local*4 + ci] = weight[co][blk*8 + tap_local][ci]
// for valid taps and ci < c_in, else 0 (tail taps' slots are zero and
// the kernel clamps their gather to the last real tap). K pads to
// ceil(kvol/8)*32 slots. Tile: m64n128 only (conv_in's c_out=128 fills
// it exactly). experimental: measured against the graph before any
// caller is routed here.
int h3_gpu_conv3d_thin_f32(h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t input_channels, uint32_t output_channels,
                      uint32_t kernel_depth, uint32_t kernel_height,
                      uint32_t kernel_width, uint32_t stride_depth,
                      uint32_t stride_height, uint32_t stride_width,
                      uint32_t dilation_depth, uint32_t dilation_height,
                      uint32_t dilation_width) {
    H3GPU *gpu = GPU(opaque);
    const uint32_t dd = dilation_depth ? dilation_depth : 1;
    const uint32_t dh = dilation_height ? dilation_height : 1;
    const uint32_t dw = dilation_width ? dilation_width : 1;
    const uint32_t ekd = dd * (kernel_depth - 1) + 1;
    const uint32_t ekh = dh * (kernel_height - 1) + 1;
    const uint32_t ekw = dw * (kernel_width - 1) + 1;
    if (!batch || !depth || !height || !width || !input_channels ||
        !output_channels || !kernel_depth || !kernel_height ||
        !kernel_width || !stride_depth || !stride_height || !stride_width ||
        depth < ekd || height < ekh || width < ekw || input_channels > 4)
        return 0;
    if (!gpu.caps.apple7) return 0;
    uint32_t output_depth = (depth - ekd) / stride_depth + 1;
    uint32_t output_height = (height - ekh) / stride_height + 1;
    uint32_t output_width = (width - ekw) / stride_width + 1;
    const uint64_t rows = (uint64_t)batch * output_depth * output_height *
                          output_width;
    if (rows < 32) return 0;
    const uint32_t kvol = kernel_depth * kernel_height * kernel_width;
    const uint32_t nblk = (kvol + 7) / 8;
    size_t input_count  = (size_t)batch * depth * height * width *
                          input_channels;
    size_t weight_count = (size_t)output_channels * nblk * 32;
    size_t output_count = (size_t)batch * output_depth * output_height *
                          output_width * output_channels;
    if (!h3_gpu_require_dtype(gpu, input, input_count, H3_GPU_F32,
                              @"conv3d thin input") ||
        !h3_gpu_require_dtype(gpu, weight, weight_count, H3_GPU_F32,
                              @"conv3d thin weight") ||
        !h3_gpu_require_dtype(gpu, output, output_count, H3_GPU_F32,
                              @"conv3d thin output") ||
        (bias && !h3_gpu_require_dtype(gpu, bias, output_channels,
                                       H3_GPU_F32, @"conv3d thin bias")) ||
        !h3_gpu_require_command(gpu)) return 0;
    const char *tile_name = "h3_conv3d_thin_m64n128_f32";
    NSString *tile = [NSString stringWithUTF8String:tile_name];
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, tile);
    if (!pipeline) return 0;
    conv3d_args args = {
        batch, depth, height, width,
        output_depth, output_height, output_width,
        input_channels, output_channels,
        kernel_depth, kernel_height, kernel_width,
        stride_depth, stride_height, stride_width,
        bias ? 1u : 0u,
        dd, dh, dw
    };
    const h3_gpu_tensor *bias_tensor = bias ? bias : output;
    return h3_gpu_dispatch_threadgroups(gpu, tile,
        MTLSizeMake((rows + 63) / 64,
                    (output_channels + 127) / 128, 1),
        MTLSizeMake(256, 1, 1),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(bias_tensor).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
}

// Package B1 (bf16 reference-VAE encoder): bf16-emu twin of the thin
// conv3d. Mirrors h3_gpu_conv3d_thin_f32 exactly — same c_in <= 4 gate,
// same m64n128 tile, same dispatch — but bf16 tensors and the
// _bf16_emu kernel. Registered for family 7-8 only.
int h3_gpu_conv3d_thin_bf16(h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t depth, uint32_t height, uint32_t width,
                      uint32_t input_channels, uint32_t output_channels,
                      uint32_t kernel_depth, uint32_t kernel_height,
                      uint32_t kernel_width, uint32_t stride_depth,
                      uint32_t stride_height, uint32_t stride_width,
                      uint32_t dilation_depth, uint32_t dilation_height,
                      uint32_t dilation_width) {
    H3GPU *gpu = GPU(opaque);
    const uint32_t dd = dilation_depth ? dilation_depth : 1;
    const uint32_t dh = dilation_height ? dilation_height : 1;
    const uint32_t dw = dilation_width ? dilation_width : 1;
    const uint32_t ekd = dd * (kernel_depth - 1) + 1;
    const uint32_t ekh = dh * (kernel_height - 1) + 1;
    const uint32_t ekw = dw * (kernel_width - 1) + 1;
    if (!batch || !depth || !height || !width || !input_channels ||
        !output_channels || !kernel_depth || !kernel_height ||
        !kernel_width || !stride_depth || !stride_height || !stride_width ||
        depth < ekd || height < ekh || width < ekw || input_channels > 4)
        return 0;
    if (!gpu.caps.apple7) return 0;
    uint32_t output_depth = (depth - ekd) / stride_depth + 1;
    uint32_t output_height = (height - ekh) / stride_height + 1;
    uint32_t output_width = (width - ekw) / stride_width + 1;
    const uint64_t rows = (uint64_t)batch * output_depth * output_height *
                          output_width;
    if (rows < 32) return 0;
    const uint32_t kvol = kernel_depth * kernel_height * kernel_width;
    const uint32_t nblk = (kvol + 7) / 8;
    size_t input_count  = (size_t)batch * depth * height * width *
                          input_channels;
    size_t weight_count = (size_t)output_channels * nblk * 32;
    size_t output_count = (size_t)batch * output_depth * output_height *
                          output_width * output_channels;
    if (!h3_gpu_require_dtype(gpu, input, input_count, H3_GPU_BF16,
                              @"conv3d thin bf16 input") ||
        !h3_gpu_require_dtype(gpu, weight, weight_count, H3_GPU_BF16,
                              @"conv3d thin bf16 weight") ||
        !h3_gpu_require_dtype(gpu, output, output_count, H3_GPU_BF16,
                              @"conv3d thin bf16 output") ||
        (bias && !h3_gpu_require_dtype(gpu, bias, output_channels,
                                       H3_GPU_BF16, @"conv3d thin bf16 bias")) ||
        !h3_gpu_require_command(gpu)) return 0;
    // Package B4: family 9+ dispatches the native bfloat thin tile.
    NSString *tile = gpu.caps.apple9
        ? @"h3_conv3d_thin_m64n128_bf16" : @"h3_conv3d_thin_m64n128_bf16_emu";
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, tile);
    if (!pipeline) return 0;
    conv3d_args args = {
        batch, depth, height, width,
        output_depth, output_height, output_width,
        input_channels, output_channels,
        kernel_depth, kernel_height, kernel_width,
        stride_depth, stride_height, stride_width,
        bias ? 1u : 0u,
        dd, dh, dw
    };
    const h3_gpu_tensor *bias_tensor = bias ? bias : output;
    return h3_gpu_dispatch_threadgroups(gpu, tile,
        MTLSizeMake((rows + 63) / 64,
                    (output_channels + 127) / 128, 1),
        MTLSizeMake(256, 1, 1),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(bias_tensor).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
}

// K7 inc 18: the LUP dense-conv3d sandwich. Contract mirrors the graph's
// h3_gpu_conv3d (NCDHW bf16, internal pad, bias mandatory, stride 1) so
// LUP call sites can swap it in 1:1; the extras the validated NDHWC MMA
// kernel needs are handled inside: weight OIDHW bf16 -> [c_out][tap][ci]
// f32 (per-call for now; production permutes once at LUP load), input
// NCDHW bf16 -> padded NDHWC f32, conv (no bias — the output transpose
// adds it in f32 before the narrow, matching the graph's add-then-cast
// order), NDHWC f32 -> NCDHW bf16. The MMA kernel requires c_in % 32 ==
// 0, so the input/weight transposes ci-pad to 32 (zero-filled tail —
// the conv_in c=24 surface rides this route). Gates: groups == 1,
// family 7+, rows >= 32 (the MMA kernel's own gates). Everything else
// (dwconv groups) declines and stays on the graph until its own native
// route lands. experimental: measured against the graph before any
// caller is routed here.
int h3_gpu_conv3d_sandwich_bf16(
                      h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t b,
                      uint32_t c, uint32_t t, uint32_t h,
                      uint32_t w, uint32_t c_out, uint32_t groups,
                      uint32_t kt, uint32_t kh, uint32_t kw,
                      uint32_t pt, uint32_t ph, uint32_t pw) {
    H3GPU *gpu = GPU(opaque);
    if (!b || !c || !t || !h || !w || !c_out || !kt || !kh || !kw ||
        !bias || groups != 1)
        return 0;
    if (!gpu.caps.apple7) return 0;
    const uint32_t tp = t + 2 * pt, hp = h + 2 * ph, wp = w + 2 * pw;
    if (tp < kt || hp < kh || wp < kw) return 0;
    const uint32_t ot = tp - kt + 1, oh = hp - kh + 1, ow = wp - kw + 1;
    const uint64_t rows = (uint64_t)b * ot * oh * ow;
    if (rows < 32) return 0;
    const uint32_t kvol = kt * kh * kw;
    // ci-pad-to-32: the MMA kernel needs c_in % 32 == 0; pad the input
    // and weight channel axis up to a multiple of 32 (zero tail) so
    // shapes like conv_in's c=24 ride the validated kernel unchanged.
    const uint32_t cp = (c + 31) & ~31u;
    if (!h3_gpu_require_dtype(gpu, input, (size_t)b * c * t * h * w,
                              H3_GPU_BF16, @"sandwich input") ||
        !h3_gpu_require_dtype(gpu, weight,
                              (size_t)c_out * c * kvol, H3_GPU_BF16,
                              @"sandwich weight") ||
        !h3_gpu_require_dtype(gpu, output,
                              (size_t)b * c_out * ot * oh * ow, H3_GPU_BF16,
                              @"sandwich output") ||
        !h3_gpu_require_dtype(gpu, bias, c_out, H3_GPU_BF16,
                              @"sandwich bias") ||
        !h3_gpu_require_command(gpu))
        return 0;
    // f32 scratch: padded NDHWC input (cp channels), NDHWC conv output,
    // permuted weight ([c_out][tap][cp]).
    h3_gpu_tensor *sin = h3_gpu_tensor_new(
        opaque, (size_t)b * tp * hp * wp * cp, H3_GPU_F32);
    h3_gpu_tensor *sout = h3_gpu_tensor_new(opaque, rows * c_out, H3_GPU_F32);
    h3_gpu_tensor *swt =
        h3_gpu_tensor_new(opaque, (size_t)c_out * kvol * cp, H3_GPU_F32);
    if (!sin || !sout || !swt) {
        if (sin) h3_gpu_tensor_free(sin);
        if (sout) h3_gpu_tensor_free(sout);
        if (swt) h3_gpu_tensor_free(swt);
        return 0;
    }
    int ok = 1;
    // 1. weight: OIDHW bf16 -> [c_out][tap][ci] f32 (ci axis padded to
    // cp; tail channels zero).
    if (kvol == 1 && cp == c) {
        // Fast path: [co][ci][1] is already in linear [co][ci] order —
        // the permute is the identity, all that's needed is the widen.
        // Reuses the production elementwise cast kernel (the tiled
        // transpose spent scattered reads on an identity permutation).
        // Only valid when cp == c (no channel padding to place).
        const h3_gpu_tensor *wt = weight, *wo = swt;
        ok = h3_gpu_dispatch_1d(
            gpu, @"h3_cast_bf16_to_f32", (uint32_t)c_out * c,
            ^(id<MTLComputeCommandEncoder> encoder) {
                [encoder setBuffer:TENSOR(wt).buffer offset:0 atIndex:0];
                [encoder setBuffer:TENSOR(wo).buffer offset:0 atIndex:1];
            });
    } else {
        // Tiled (ci, tap) transpose; grid = tap tiles x ci tiles x c_out.
        sandwich_wperm_args wa = { c_out, c, kvol, cp };
        const h3_gpu_tensor *wt = weight, *wo = swt;
        ok = h3_gpu_dispatch_threadgroups(
            gpu, @"h3_sandwich_wperm_bf16_to_f32",
            MTLSizeMake((kvol + 31) / 32, cp / 32, c_out),
            MTLSizeMake(256, 1, 1),
            ^(id<MTLComputeCommandEncoder> encoder) {
                [encoder setBuffer:TENSOR(wt).buffer offset:0 atIndex:0];
                [encoder setBuffer:TENSOR(wo).buffer offset:0 atIndex:1];
                [encoder setBytes:&wa length:sizeof(wa) atIndex:2];
            });
    }
    // 2. input: NCDHW bf16 -> padded NDHWC f32 (cp channels, tail zero).
    if (ok) {
        sandwich_in_args sa = { b, c, t, h, w, pt, ph, pw, tp, hp, wp, cp };
        const h3_gpu_tensor *ii = input, *io = sin;
        ok = h3_gpu_dispatch_threadgroups(
            gpu, @"h3_sandwich_in_bf16_to_f32",
            MTLSizeMake((wp + 31) / 32, cp / 32, b * tp * hp),
            MTLSizeMake(256, 1, 1),
            ^(id<MTLComputeCommandEncoder> encoder) {
                [encoder setBuffer:TENSOR(ii).buffer offset:0 atIndex:0];
                [encoder setBuffer:TENSOR(io).buffer offset:0 atIndex:1];
                [encoder setBytes:&sa length:sizeof(sa) atIndex:2];
            });
    }
    // 3. the validated NDHWC MMA conv (no bias — step 4 adds it).
    if (ok)
        ok = h3_gpu_conv3d_dense_f32(opaque, sout, sin, swt, NULL, b, tp, hp,
                                   wp, cp, c_out, kt, kh, kw, 1, 1, 1,
                                   1, 1, 1);
    // 4. conv output: NDHWC f32 + bf16 bias -> NCDHW bf16.
    if (ok) {
        sandwich_out_args so = { b, c_out, ot, oh, ow };
        const h3_gpu_tensor *oi = sout, *ob = bias, *oo = output;
        ok = h3_gpu_dispatch_threadgroups(
            gpu, @"h3_sandwich_out_f32_to_bf16",
            MTLSizeMake((ow + 31) / 32, (c_out + 31) / 32, b * ot * oh),
            MTLSizeMake(256, 1, 1),
            ^(id<MTLComputeCommandEncoder> encoder) {
                [encoder setBuffer:TENSOR(oi).buffer offset:0 atIndex:0];
                [encoder setBuffer:TENSOR(ob).buffer offset:0 atIndex:1];
                [encoder setBuffer:TENSOR(oo).buffer offset:0 atIndex:2];
                [encoder setBytes:&so length:sizeof(so) atIndex:3];
            });
    }
    h3_gpu_tensor_free(sin);
    h3_gpu_tensor_free(sout);
    h3_gpu_tensor_free(swt);
    return ok;
}

// K7 inc 18: LUP depthwise temporal conv3d (h3_conv3d_depthwise_bf16).
// Contract: NCDHW bf16, groups == c (depthwise), kernel (kt,1,1), pad
// (pt,0,0), stride 1, bias mandatory — output shape == input shape. The
// graph runs this surface at 0.01 TF; the direct per-output-thread kernel
// is bandwidth-bound (~28 MB moved at hi-res). experimental: measured
// against the graph before any caller is routed here.
int h3_gpu_conv3d_depthwise_bf16(
                      h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t b,
                      uint32_t c, uint32_t t, uint32_t h,
                      uint32_t w, uint32_t kt, uint32_t pt) {
    H3GPU *gpu = GPU(opaque);
    if (!b || !c || !t || !h || !w || !kt || !bias) return 0;
    if (!gpu.caps.apple7) return 0;
    if ((uint64_t)t + 2 * (uint64_t)pt < kt) return 0;
    const size_t in_n = (size_t)b * c * t * h * w;
    const size_t wt_n = (size_t)c * kt;  // OIDHW [c][1][kt][1][1]
    if (!h3_gpu_require_dtype(gpu, input, in_n, H3_GPU_BF16,
                              @"depthwise conv input") ||
        !h3_gpu_require_dtype(gpu, weight, wt_n, H3_GPU_BF16,
                              @"depthwise conv weight") ||
        !h3_gpu_require_dtype(gpu, output, in_n, H3_GPU_BF16,
                              @"depthwise conv output") ||
        !h3_gpu_require_dtype(gpu, bias, c, H3_GPU_BF16,
                              @"depthwise conv bias") ||
        !h3_gpu_require_command(gpu))
        return 0;
    dwconv_args args = { b, c, t, h, w, kt, pt };
    const h3_gpu_tensor *ii = input, *ww = weight, *bb = bias, *oo = output;
    NSString *name = [NSString stringWithFormat:@"h3_conv3d_depthwise_%@",
                                          h3_gpu_dtype_kernel_suffix(gpu,
                                                                     H3_GPU_BF16)];
    return h3_gpu_dispatch_1d(gpu, name,
        (uint32_t)in_n,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(ii).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(ww).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(bb).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(oo).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
}

// K7 inc 19: native f32 conv_transpose1d (gather-form direct kernel;
// see h3_shaders.metal). Same contract as h3_gpu_conv_transpose1d —
// output length (L-1)*S + K - 2P, bias optional — except the weight
// must be packed [kernel][input_channels][output_channels] (the
// PyTorch IOK weight permuted once at load by
// h3_gpu_conv_transpose1d_pack_f32), input_channels % 4 == 0 and
// output_channels % 8 == 0 (every production shape passes).
// Families below 7 decline. Routed from h3_audio_vae.c for
// transposed convs when the family and shape gates pass at load.
int h3_gpu_conv_transpose1d_gather_f32(
                      h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t stride, uint32_t padding) {
    H3GPU *gpu = GPU(opaque);
    if (!batch || !length || !input_channels || !output_channels ||
        !kernel || !stride ||
        (uint64_t)(length - 1) * stride + kernel <
            2 * (uint64_t)padding ||
        (input_channels % 4) || (output_channels % 8))
        return 0;
    if (!gpu.caps.apple7) return 0;
    uint32_t output_length = (uint32_t)((uint64_t)(length - 1) * stride +
                                        kernel - 2 * padding);
    size_t input_count = (size_t)batch * length * input_channels;
    size_t weight_count = (size_t)input_channels * output_channels * kernel;
    size_t output_count = (size_t)batch * output_length * output_channels;
    if (!h3_gpu_require_dtype(gpu, input, input_count, H3_GPU_F32,
                              @"conv transpose1d input") ||
        !h3_gpu_require_dtype(gpu, weight, weight_count, H3_GPU_F32,
                              @"conv transpose1d weight") ||
        !h3_gpu_require_dtype(gpu, output, output_count, H3_GPU_F32,
                              @"conv transpose1d output") ||
        (bias && !h3_gpu_require_dtype(gpu, bias, output_channels,
                                       H3_GPU_F32, @"conv transpose1d bias")))
        return 0;
    const uint32_t n_strips = output_channels / 8;
    const uint32_t m_max = (output_length + stride - 1) / stride;
    const uint32_t m_chunks = (m_max + 3) / 4;
    uint64_t total64 = (uint64_t)batch * stride * m_chunks * n_strips;
    if (!total64 || total64 > UINT32_MAX) return 0;
    conv_transpose1d_args args = {
        batch, length, output_length, input_channels, output_channels,
        kernel, stride, padding, bias ? 1u : 0u, (uint32_t)total64,
        m_chunks, n_strips
    };
    const h3_gpu_tensor *bias_tensor = bias ? bias : output;
    uint32_t group_count = (uint32_t)((total64 + 255) / 256);
    return h3_gpu_dispatch_threadgroups(gpu,
        @"h3_conv_transpose1d_gather_f32",
        MTLSizeMake(group_count, 1, 1), MTLSizeMake(256, 1, 1),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(bias_tensor).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
}

// K7 inc 19: load-time permute of a ConvTranspose1d weight from the
// PyTorch IOK layout [input_channels][output_channels][kernel] into the
// packed [kernel][input_channels][output_channels] layout that
// h3_gpu_conv_transpose1d_gather_f32 reads. Both tensors are f32;
// output holds input_channels * output_channels * kernel elements.
int h3_gpu_conv_transpose1d_pack_f32(h3_gpu *opaque, h3_gpu_tensor *output,
                                     const h3_gpu_tensor *weight,
                                     uint32_t input_channels,
                                     uint32_t output_channels,
                                     uint32_t kernel) {
    H3GPU *gpu = GPU(opaque);
    if (!input_channels || !output_channels || !kernel) return 0;
    size_t count = (size_t)input_channels * output_channels * kernel;
    if (count > UINT32_MAX) return 0;
    if (!h3_gpu_require_dtype(gpu, weight, count, H3_GPU_F32,
                              @"conv transpose1d pack weight") ||
        !h3_gpu_require_dtype(gpu, output, count, H3_GPU_F32,
                              @"conv transpose1d pack output"))
        return 0;
    conv_transpose1d_pack_args args = {input_channels, output_channels,
                                       kernel, (uint32_t)count};
    uint32_t group_count = (uint32_t)((count + 255) / 256);
    return h3_gpu_dispatch_threadgroups(gpu,
        @"h3_conv_transpose1d_pack_f32",
        MTLSizeMake(group_count, 1, 1), MTLSizeMake(256, 1, 1),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&args length:sizeof(args) atIndex:2];
        });
}

// K7 inc 23: native f32 conv1d for the audio VAE's extreme-geometry
// tails (stride 1). c_in == 1 (encoder initial 1->64) rides
// h3_conv1d_cin1_f32; c_out == 1 (decoder output 8->1) rides
// h3_conv1d_cout1_f32. These are the shapes the dense/direct kernels
// decline (their c_in % 4 / c_out % 8 gates) and where MPSGraph's
// implicit GEMM leaves its tile mostly empty (measured 135.9 / 40.3 GB/s
// vs a ~400 GB/s ceiling). The OIK weight [c_out][c_in][k] is read
// directly — the weights are tiny, no repack. K7 inc 29 adds the
// small-c tail: square c_in = c_out in {8, 16} (the decoder stage 5/6
// residual convs) ride h3_conv1d_c{8,16}_f32 at any dilation whose
// halo fits the tile ((k-1)*dilation <= 64). Returns 0 for every other
// shape — with the graph retired (inc 32) a decline is a hard error
// for the caller.
int h3_gpu_conv1d_thin_f32(
                      h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t padding, uint32_t dilation) {
    H3GPU *gpu = GPU(opaque);
    if (!gpu.caps.apple7) return 0;
    if (!batch || !length || !input_channels || !output_channels ||
        !kernel || !dilation ||
        (uint64_t)length + 2 * (uint64_t)padding <
            (uint64_t)dilation * (kernel - 1) + 1)
        return 0;
    /* The inc-23 tails are dilation-1 shapes; the inc-29 small-c tail
     * adds dilated shapes (the stage 6 residual convs ride dilation
     * 1/3/5), bounded by the tile's static halo capacity. c_in == 16
     * (stage 5) is not admitted here: the TM=1/TM=2 scalar tiles
     * measured 0.37-0.84x against the graph (tests/conv1d_smallc_ab.c)
     * — at 2816 FMAs + ~2816 weight loads per position the scalar
     * kernel cannot beat the graph's MMA instruction density (512 FMAs
     * per MMA instruction), and both kernel generations plateau at
     * ~graph parity. Stage 5 left the graph at inc 30 on the tap-pair
     * MMA tile (the dense flag in h3_audio_vae.c routes it past this
     * entry); the h3_conv1d_c16_f32 kernel stays in the library
     * unrouted (the inc-23 cin1 pattern) as the measured waypoint. */
    const int cin_tail = dilation == 1 &&
        (input_channels == 1 && (output_channels % 4) == 0);
    const int cout_tail = dilation == 1 &&
        (output_channels == 1 && input_channels <= 8 && kernel <= 16);
    const int c_tail =
        input_channels == 8 && output_channels == 8 &&
        (kernel - 1) * dilation <= 64;
    if (!cin_tail && !cout_tail && !c_tail) return 0;
    uint32_t output_length = (uint32_t)((uint64_t)length +
                                        2 * (uint64_t)padding -
                                        (uint64_t)dilation * (kernel - 1));
    size_t input_count = (size_t)batch * length * input_channels;
    size_t weight_count = (size_t)output_channels * input_channels * kernel;
    size_t output_count = (size_t)batch * output_length * output_channels;
    if (!h3_gpu_require_dtype(gpu, input, input_count, H3_GPU_F32,
                              @"conv1d thin input") ||
        !h3_gpu_require_dtype(gpu, weight, weight_count, H3_GPU_F32,
                              @"conv1d thin weight") ||
        !h3_gpu_require_dtype(gpu, output, output_count, H3_GPU_F32,
                              @"conv1d thin output") ||
        (bias && !h3_gpu_require_dtype(gpu, bias, output_channels,
                                       H3_GPU_F32, @"conv1d thin bias")))
        return 0;
    conv1d_direct_args args = {
        batch, length, output_length, input_channels, output_channels,
        kernel, padding, dilation, bias ? 1u : 0u, 0
    };
    const h3_gpu_tensor *bias_tensor = bias ? bias : output;
    if (cin_tail) {
        const uint32_t l_chunks = (output_length + 3) / 4;
        const uint32_t o_blocks = output_channels / 4;
        uint64_t total64 = (uint64_t)batch * l_chunks * o_blocks;
        if (!total64 || total64 > UINT32_MAX) return 0;
        args.total = (uint32_t)total64;
        uint32_t group_count = (uint32_t)((total64 + 255) / 256);
        return h3_gpu_dispatch_threadgroups(gpu,
            @"h3_conv1d_cin1_f32",
            MTLSizeMake(group_count, 1, 1), MTLSizeMake(256, 1, 1),
            ^(id<MTLComputeCommandEncoder> encoder) {
                [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
                [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
                [encoder setBuffer:TENSOR(bias_tensor).buffer offset:0 atIndex:2];
                [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
                [encoder setBytes:&args length:sizeof(args) atIndex:4];
            });
    }
    if (c_tail) {
        /* K7 inc 29: one threadgroup per 256-position tile (128 threads
         * x TM=2 positions), per batch; the static threadgroup tile is
         * sized for the (k-1)*dilation <= 64 halo bound at the entry.
         * The gate admits c_in == 8 only — the c_in == 16 tile is in
         * the library unrouted (the inc-23 cin1 pattern; see the pin
         * note above the gates). */
        const uint32_t tiles = (output_length + 255) / 256;
        if (!tiles) return 0;
        return h3_gpu_dispatch_threadgroups(gpu, @"h3_conv1d_c8_f32",
            MTLSizeMake(tiles, batch, 1), MTLSizeMake(128, 1, 1),
            ^(id<MTLComputeCommandEncoder> encoder) {
                [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
                [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
                [encoder setBuffer:TENSOR(bias_tensor).buffer offset:0 atIndex:2];
                [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
                [encoder setBytes:&args length:sizeof(args) atIndex:4];
            });
    }
    // cout_tail: one threadgroup per 256-output-position tile, per batch.
    const uint32_t tiles = (output_length + 255) / 256;
    if (!tiles) return 0;
    return h3_gpu_dispatch_threadgroups(gpu,
        @"h3_conv1d_cout1_f32",
        MTLSizeMake(tiles, batch, 1), MTLSizeMake(256, 1, 1),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(bias_tensor).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
}

/* K7 inc 31: the encoder_in specialization — c_in = 1, k = 7,
 * dilation 1, stride 1 (the audio VAE encoder's initial 1->64 conv;
 * the last pinned conv1d surface). The weight must be packed
 * tap-major [k][c_out] (the PyTorch OIK weight transposed once at
 * load — 448 floats at production). h3_gpu_conv1d_thin_f32 keeps the
 * other c_in = 1 shapes on the OIK-read cin1 tile; this entry exists
 * because the packed layout is what buys the float4 weight loads.
 * Declines families below 7, c_out % 4 != 0, length % 4 != 0 (the
 * batch row base must stay 16 B aligned for the kernel's float4
 * window loads; production pads to HOP_LENGTH = 800), and any shape
 * whose threadgroup would exceed the pipeline's thread cap. */
int h3_gpu_conv1d_cin1k7_f32(
                      h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t output_channels,
                      uint32_t padding) {
    H3GPU *gpu = GPU(opaque);
    if (!gpu.caps.apple7) return 0;
    /* padding == 3 is part of the gate: the kernel bakes the pad-3
     * window offset (m = n+t+1 over the l0-4-aligned base) — args is
     * not read for the offset. Production (encoder.block.0) is always
     * pad 3. */
    if (!batch || !length || !output_channels || padding != 3 ||
        (output_channels % 4) != 0 || (length % 4) != 0 ||
        (uint64_t)length + 6 < 7)
        return 0;
    const uint32_t o_blocks = output_channels / 4;
    if (o_blocks > 64) return 0;  // c_out <= 256: the threadgroup stays sane
    uint32_t output_length = (uint32_t)((uint64_t)length +
                                        2 * (uint64_t)padding - 6);
    size_t input_count = (size_t)batch * length;
    size_t weight_count = (size_t)output_channels * 7;
    size_t output_count = (size_t)batch * output_length * output_channels;
    if (!h3_gpu_require_dtype(gpu, input, input_count, H3_GPU_F32,
                              @"conv1d cin1k7 input") ||
        !h3_gpu_require_dtype(gpu, weight, weight_count, H3_GPU_F32,
                              @"conv1d cin1k7 weight") ||
        !h3_gpu_require_dtype(gpu, output, output_count, H3_GPU_F32,
                              @"conv1d cin1k7 output") ||
        (bias && !h3_gpu_require_dtype(gpu, bias, output_channels,
                                       H3_GPU_F32, @"conv1d cin1k7 bias")))
        return 0;
    conv1d_direct_args args = {
        batch, length, output_length, 1, output_channels, 7, padding,
        1, bias ? 1u : 0u, 0
    };
    const h3_gpu_tensor *bias_tensor = bias ? bias : output;
    const uint32_t l_chunks = (output_length + 7) / 8;
    const uint32_t tiles = (l_chunks + 15) / 16;
    if (!tiles) return 0;
    NSString *name = @"h3_conv1d_cin1k7_f32";
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, name);
    if (!pipeline) return 0;
    // Threads (o_blocks, 16, 1): consecutive lanes walk o-blocks so the
    // float4 stores coalesce; the cap guard is the codebase standard
    // (an over-cap dispatch is silently dropped by the driver).
    const uint32_t threads = o_blocks * 16;
    if (pipeline.maxTotalThreadsPerThreadgroup < threads) return 0;
    return h3_gpu_dispatch_threadgroups(gpu, name,
        MTLSizeMake(tiles, 1, batch), MTLSizeMake(o_blocks, 16, 1),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(bias_tensor).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
}

// K7 inc 31: load-time permute of the encoder_in weight (c_in = 1,
// normalized OIK [c_out][1][k]) into the tap-major [kernel][c_out]
// layout h3_gpu_conv1d_cin1k7_f32 reads. Both tensors are f32; output
// holds output_channels * kernel elements (c_in == 1 by construction,
// so the element count is the same and the c_in field of the shared
// pack args is unused). Runs once per weight at load.
int h3_gpu_conv1d_pack_cin1_f32(h3_gpu *opaque, h3_gpu_tensor *output,
                                const h3_gpu_tensor *weight,
                                uint32_t output_channels,
                                uint32_t kernel) {
    H3GPU *gpu = GPU(opaque);
    if (!output_channels || !kernel) return 0;
    size_t count = (size_t)output_channels * kernel;
    if (count > UINT32_MAX) return 0;
    if (!h3_gpu_require_dtype(gpu, weight, count, H3_GPU_F32,
                              @"conv1d pack cin1 weight") ||
        !h3_gpu_require_dtype(gpu, output, count, H3_GPU_F32,
                              @"conv1d pack cin1 output"))
        return 0;
    conv_transpose1d_pack_args args = {1, output_channels, kernel,
                                       (uint32_t)count};
    uint32_t group_count = (uint32_t)((count + 255) / 256);
    return h3_gpu_dispatch_threadgroups(gpu,
        @"h3_conv1d_pack_cin1_f32",
        MTLSizeMake(group_count, 1, 1), MTLSizeMake(256, 1, 1),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&args length:sizeof(args) atIndex:2];
        });
}

// K7 inc 28: native f32 dense conv1d at any stride (kernel > 1) — the
// tap-outer MMA tile generalized from inc-27's stride-1 surface to the
// audio VAE encoder's 5 strided downsamples. The weight must be packed
// [c_out][kernel][c_in] by h3_gpu_conv1d_pack_gemm_f32 (the caller
// permutes once at load; the pack is stride-independent). Routes to the
// tap-outer MMA tile: m256n32 for c_out <= 32 (the n64 tile wastes
// >=75% of the MMA work there), m128n64 otherwise (fills N exactly at
// 64, fewer B re-stream passes above). Declines families below 7 and
// c_in % 32 != 0. K7 inc 34: the rows < 32 floor is gone — it was
// inc-27 graph-fallback routing ("dispatch-bound tiny shapes"), and the
// graph retired in inc 32, leaving the decline a silent dead end (the
// packed weight has no fallback). Every tile bounds-checks its tails
// (clamped M loads, guarded M/N stores), so any rows >= 1 is exact;
// the 5-frame still-image clip needs rows = 16 at the decoder input
// pre conv (STEREO x audio_t = 2 x 8).
int h3_gpu_conv1d_dense_strided_f32(
                      h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t stride, uint32_t padding,
                      uint32_t dilation) {
    H3GPU *gpu = GPU(opaque);
    if (!batch || !length || !input_channels || !output_channels ||
        !kernel || !stride || !dilation ||
        (uint64_t)length + 2 * (uint64_t)padding <
            (uint64_t)dilation * (kernel - 1) + 1)
        return 0;
    /* K7 inc 30: the c16 route — the decoder stage 5 residual convs
     * (c_in == c_out == 16, stride 1) ride the tap-pair tile below
     * (two taps per 32-k-slot MMA block, 3D grid over batch). This
     * gate must match the load-time dense flag in h3_audio_vae.c
     * exactly — a packed weight has no graph fallback. The pair
     * algebra is exact for c_in == 16 (contiguous taps at the pack
     * layout, lane split at fm 4); the gate admits c_in = 16 only. */
    const int masked_ci = input_channels == 16 && output_channels == 16 &&
                          stride == 1;
    // K7 n8 research: the stage-6 c_in = c_out = 8 stride-1 residuals
    // join on the quad-tap n8 tile; the weight pack is zero-padded to
    // align4(kernel) taps and the tile loops ksize_pad in quads.
    const int c8_ci = input_channels == 8 && output_channels == 8 &&
                      stride == 1;
    if (input_channels % 32 && !masked_ci && !c8_ci)
        return 0;
    if (!gpu.caps.apple7) return 0;
    uint32_t output_length = (uint32_t)(((uint64_t)length +
                                         2 * (uint64_t)padding -
                                         (uint64_t)dilation * (kernel - 1) -
                                         1) /
                                        stride + 1);
    const uint64_t rows = (uint64_t)batch * output_length;
    // K7 inc 34: no rows floor — inc 27's rows < 32 decline routed
    // dispatch-bound tiny shapes to the (now retired) graph; the tiles
    // clamp/guard their M tails, so rows >= 1 is exact here.
    // The kernel's gather/store bases are uint (the 64-bit path cost
    // real ALU in the first cut's profile): gate the element counts
    // below UINT32_MAX. Largest production shape ~41M — far under.
    if ((uint64_t)batch * length * input_channels >= UINT32_MAX ||
        rows * output_channels >= UINT32_MAX)
        return 0;
    size_t input_count = (size_t)batch * length * input_channels;
    // K7 n8 research: the c8 tile reads a zero-padded pack (align4
    // taps), so its weight contract is the padded element count.
    size_t weight_count = (size_t)input_channels * output_channels *
                          (c8_ci ? ((kernel + 3) & ~3u) : kernel);
    size_t output_count = (size_t)batch * output_length * output_channels;
    if (!h3_gpu_require_dtype(gpu, input, input_count, H3_GPU_F32,
                              @"conv1d dense input") ||
        !h3_gpu_require_dtype(gpu, weight, weight_count, H3_GPU_F32,
                              @"conv1d dense weight") ||
        !h3_gpu_require_dtype(gpu, output, output_count, H3_GPU_F32,
                              @"conv1d dense output") ||
        (bias && !h3_gpu_require_dtype(gpu, bias, output_channels,
                                       H3_GPU_F32, @"conv1d dense bias")))
        return 0;
    const char *tile_name;
    uint32_t tile_m, tile_n;
    MTLSize grid;
    if (masked_ci) {
        /* K7 inc 30: tap-pair tile — the stage-5 c_in = c_out = 16
         * residual convs. 3D grid (position tiles, batch): N = 16
         * fills one threadgroup's columns exactly and the row base
         * needs no div/mod. See h3_conv1d_tile_tappair_f32. */
        tile_name = "h3_conv1d_tappair_m256n16_f32";
        tile_m = 256; tile_n = 16;
        grid = MTLSizeMake((output_length + tile_m - 1) / tile_m, batch, 1);
    } else if (c8_ci) {
        /* K7 n8 research: quad-tap n8 tile — the stage-6 c_in = c_out
         * = 8 residuals. Same 3D grid shape; N = 8 fills the single
         * FN = 1 column band exactly. The weight pack is zero-padded
         * to align4(kernel) taps (ksize_pad). See
         * h3_conv1d_tile_tappair_n8_f32. */
        tile_name = "h3_conv1d_tappair_n8_m256_f32";
        tile_m = 256; tile_n = 8;
        grid = MTLSizeMake((output_length + tile_m - 1) / tile_m, batch, 1);
    } else if (output_channels <= 32) {
        tile_name = "h3_conv1d_tapouter_m256n32_f32";
        tile_m = 256; tile_n = 32;
        grid = MTLSizeMake((uint32_t)((rows + tile_m - 1) / tile_m),
                           (output_channels + tile_n - 1) / tile_n, 1);
    } else {
        tile_name = "h3_conv1d_tapouter_m128n64_f32";
        tile_m = 128; tile_n = 64;
        grid = MTLSizeMake((uint32_t)((rows + tile_m - 1) / tile_m),
                           (output_channels + tile_n - 1) / tile_n, 1);
    }
    NSString *tile = [NSString stringWithUTF8String:tile_name];
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu, tile);
    if (!pipeline) return 0;
    // Threadgroup size = 32 * rowgroups * SGN, mirroring the shader's
    // simdgroup decomposition: FM = TileM<32 ? TileM/8 : 4, rowgroups =
    // TileM/(FM*8), FN = TileN >= 32 ? 4 : (TileN >= 16 ? 2 : 1) (the
    // inc-30 c16 tiles run FN = 2; the n8 research tile FN = 1),
    // SGN = TileN/(FN*8). The tap-outer tiles land on 256 threads (8
    // simdgroups); the tap-pair m256 on 256, its m128 variant on 128;
    // the n8 m256 on 256 (one FN = 1 column band, SGN = 1).
    const uint32_t fm = tile_m < 32 ? tile_m / 8 : 4;
    const uint32_t rowgroups = tile_m / (fm * 8);
    const uint32_t fn = tile_n >= 32 ? 4 : (tile_n >= 16 ? 2 : 1);
    const uint32_t sgn = tile_n / (fn * 8);
    const uint32_t threads = 32 * rowgroups * sgn;
    // The dispatch is only valid up to the pipeline's threadgroup cap
    // (register-file bound — the c16 tiles' instantiation fits 14
    // simdgroups = 448 threads on family 7, and an over-cap dispatch is
    // silently dropped by the driver rather than erroring the buffer).
    if (pipeline.maxTotalThreadsPerThreadgroup < threads) return 0;
    conv1d_dense_args args = {
        batch, length, output_length, input_channels, output_channels,
        kernel, stride, padding, dilation, bias ? 1u : 0u,
        c8_ci ? ((kernel + 3) & ~3u) : kernel
    };
    const h3_gpu_tensor *bias_tensor = bias ? bias : output;
    return h3_gpu_dispatch_threadgroups(gpu, tile, grid,
        MTLSizeMake(threads, 1, 1),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(bias_tensor).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
}

// K7 inc 27: stride-1 dense conv1d — the strided kernel above with
// stride fixed to 1 (the audio VAE residual / encoder-dilated surface).
int h3_gpu_conv1d_dense_f32(
                      h3_gpu *opaque, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input,
                      const h3_gpu_tensor *weight,
                      const h3_gpu_tensor *bias, uint32_t batch,
                      uint32_t length, uint32_t input_channels,
                      uint32_t output_channels, uint32_t kernel,
                      uint32_t padding, uint32_t dilation) {
    return h3_gpu_conv1d_dense_strided_f32(
        opaque, output, input, weight, bias, batch, length,
        input_channels, output_channels, kernel, 1, padding, dilation);
}

// K7 inc 27: load-time permute of a Conv1d weight from the PyTorch OIK
// layout [output_channels][input_channels][kernel] into the GEMM
// B-operand layout [output_channels][kernel][input_channels] (ci
// fastest) that h3_gpu_conv1d_dense_f32 reads. Both tensors are f32;
// runs once per weight.
int h3_gpu_conv1d_pack_gemm_f32(h3_gpu *opaque, h3_gpu_tensor *output,
                                const h3_gpu_tensor *weight,
                                uint32_t input_channels,
                                uint32_t output_channels,
                                uint32_t kernel, uint32_t ksize_pad) {
    H3GPU *gpu = GPU(opaque);
    if (!input_channels || !output_channels || !kernel) return 0;
    if (ksize_pad < kernel) return 0;
    /* K7 n8 route: the source OIK weight carries `kernel` taps; the
     * packed output carries ksize_pad (align4 of kernel for the c8 n8
     * tile, else kernel — no padding, byte-for-byte the old pack). */
    size_t weight_count = (size_t)input_channels * output_channels * kernel;
    size_t packed_count = (size_t)input_channels * output_channels * ksize_pad;
    if (packed_count > UINT32_MAX) return 0;
    if (!h3_gpu_require_dtype(gpu, weight, weight_count, H3_GPU_F32,
                              @"conv1d pack gemm weight") ||
        !h3_gpu_require_dtype(gpu, output, packed_count, H3_GPU_F32,
                              @"conv1d pack gemm output"))
        return 0;
    conv1d_pack_gemm_args args = {input_channels, kernel, ksize_pad,
                                  (uint32_t)packed_count};
    uint32_t group_count = (uint32_t)((packed_count + 255) / 256);
    return h3_gpu_dispatch_threadgroups(gpu,
        @"h3_conv1d_pack_gemm_f32",
        MTLSizeMake(group_count, 1, 1), MTLSizeMake(256, 1, 1),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&args length:sizeof(args) atIndex:2];
        });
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
    // Package B1/B4: suffix-based naming — bf16 dispatches the _bf16_emu
    // twin on family 7-8 and the native _bf16 kernel on family 9+ (f32
    // unchanged; docs/bf16-native.md rule 1).
    NSString *name = [NSString stringWithFormat:@"h3_add_scaled_%@",
                                h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
    // Package B1/B4: suffix-based naming (bf16 -> _bf16_emu on family
    // 7-8, native _bf16 on family 9+).
    NSString *name = [NSString stringWithFormat:@"h3_vae_encoder_pad_%@",
                                h3_gpu_dtype_kernel_suffix(gpu, dtype)];
    uint64_t rows = (uint64_t)batch * output_depth * output_height;
    if (rows * 256u > UINT32_MAX) return 0;
    /* K2 inc 2: one 256-thread threadgroup per output row (flat
     * (row, lane) thread grid); the kernel loops over the row. */
    return h3_gpu_dispatch_custom(
        gpu, name, MTLSizeMake((NSUInteger)rows * 256u, 1, 1),
        MTLSizeMake(256, 1, 1),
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
    // Package B1/B4: suffix-based naming (bf16 -> _bf16_emu on family
    // 7-8, native _bf16 on family 9+).
    NSString *name = [NSString
        stringWithFormat:@"h3_vae_encoder_group_norm_silu_%@",
                         h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
    BOOL morton = !h3_dev_get()->dev_disable_nax_morton &&
                  !h3_dev_get()->dev_disable_nax_morton_fc1;
    uint32_t row_tiles = (rows + 127) / 128;
    uint32_t column_tiles = (hidden_dim + 63) / 64;
    BOOL morton4 = morton && !(column_tiles % 4) &&
                   !h3_dev_get()->dev_disable_nax_morton4 &&
                   !h3_dev_get()->dev_disable_nax_morton4_fc1;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(
        gpu, morton4 ? @"h3_fc1_swiglu_nax_r128_morton4_bf16" :
        morton ? @"h3_fc1_swiglu_nax_r128_morton_bf16" :
                 @"h3_fc1_swiglu_nax_r128_bf16");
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
    BOOL morton = !h3_dev_get()->dev_disable_nax_morton &&
                  !h3_dev_get()->dev_disable_nax_morton_fc2;
    uint32_t row_tiles = (rows + 127) / 128;
    uint32_t column_tiles = (output_dim + 63) / 64;
    BOOL morton4 = morton && !(column_tiles % 4) &&
                   !h3_dev_get()->dev_disable_nax_morton4 &&
                   !h3_dev_get()->dev_disable_nax_morton4_fc2;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(
        gpu, morton4 ? @"h3_linear_nax_r128_morton4_bf16" :
        morton ? @"h3_linear_nax_r128_morton_bf16" :
                 @"h3_linear_nax_r128_bf16");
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
        h3_dev_get()->dev_int8_vector_quant;
    NSString *kernel = vector_quantizer ?
        @"h3_quantize_rows_bf16_to_int8" :
        @"h3_quantize_rows_scalar_bf16_to_int8";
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
        gpu, @"h3_quantize_head_major_to_rows_cached_bf16_to_int8");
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
                        int use_int8_128t_quantizer) {
    H3GPU *gpu = GPU(opaque);
    if (!group_size || (group_size % 4)) return 0;
    uint32_t groups = (columns + group_size - 1) / group_size;
    if (!gpu.tensorOpsEnabled || !rows || dispatch_rows < rows || !columns ||
        (columns % group_size) ||
        !h3_gpu_require_dtype(gpu, input, (size_t)rows * columns, H3_GPU_BF16, @"grouped int8 input") ||
        !h3_gpu_require_dtype(gpu, output, (size_t)dispatch_rows * columns, H3_GPU_I8, @"grouped int8 output") ||
        !h3_gpu_require_dtype(gpu, scales, (size_t)dispatch_rows * groups, H3_GPU_F32, @"grouped int8 scales") ||
        !h3_gpu_require_command(gpu)) return 0;
    BOOL scalar128 = use_int8_128t_quantizer && rows <= 2048;
    BOOL cached128 = scalar128 && group_size == 1024;
    const char *cache_override = h3_dev_get()->dev_int8_group_quant_128_cache;
    if (cache_override)
        cached128 = cached128 && *cache_override &&
            strcmp(cache_override, "0");
    NSString *kernel = h3_dev_get()->dev_int8_vector_quant ?
        @"h3_quantize_groups_bf16_to_int8" : cached128 ?
        @"h3_quantize_groups_scalar128_cached_bf16_to_int8" : scalar128 ?
        @"h3_quantize_groups_scalar128_bf16_to_int8" :
        @"h3_quantize_groups_scalar_bf16_to_int8";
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
                            int use_int8_cached_scales,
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
        if (!use_int8_cached_scales || heads * headDim != input_dim ||
            !h3_gpu_quantize_bf16_int8_head_major_rows(
                opaque, quantized_input, input_scales, input, rows,
                padded_rows, heads, headDim)) return 0;
    } else if (!h3_gpu_quantize_bf16_int8_rows(
                   opaque, quantized_input, input_scales, input, rows,
                   padded_rows, input_dim, 1.0f,
                   @"int8 linear input")) return 0;
    BOOL local_scales = use_int8_cached_scales &&
        !h3_dev_get()->dev_disable_int8_local_scales;
    BOOL known_linear = local_scales && rows <= 2048 && input_dim == 7168 &&
        output_dim == 5376 &&
        !h3_dev_get()->dev_disable_int8_linear_known;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(
        gpu, known_linear ? @"h3_linear_local_scales_nax_r128_k7168_int8" :
             local_scales ? @"h3_linear_local_scales_nax_r128_int8" :
                            @"h3_linear_nax_r128_int8");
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
                            int use_int8_cached_scales) {
    return h3_gpu_linear_int8_bf16_layout(
        opaque, output, quantized_input, input_scales, input, weight,
        weight_scales, rows, input_dim, output_dim,
        use_int8_cached_scales, NO, 0, 0);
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
                         int use_int8_128t_quantizer,
                         int use_int8_fc1_known_k,
                         int use_int8_row_fc2,
                         int input_is_quantized) {
    H3GPU *gpu = GPU(opaque);
    uint32_t padded_rows = (rows + 127u) & ~127u;
    uint32_t fc2_scale_groups = hidden_dim / 1024u;
    size_t activation_capacity = (size_t)padded_rows *
        MAX(input_dim, hidden_dim);
    const char *stage = h3_dev_get()->dev_int8_mlp_stage;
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
        gpu, @"h3_fc1_swiglu_nax_r128_int8");
    id<MTLComputePipelineState> fc1_known = h3_gpu_pipeline(
        gpu, @"h3_fc1_swiglu_nax_r128_k5376_int8");
    id<MTLComputePipelineState> fc1_full = h3_gpu_pipeline(
        gpu, @"h3_fc1_swiglu_nax_r128_full_k5376_int8");
    id<MTLComputePipelineState> fc1_local = h3_gpu_pipeline(
        gpu, @"h3_fc1_swiglu_local_nax_r128_int8");
    id<MTLComputePipelineState> fc2 = h3_gpu_pipeline(
        gpu, @"h3_linear_nax_r128_int8");
    id<MTLComputePipelineState> fc2_full = h3_gpu_pipeline(
        gpu, @"h3_linear_nax_r128_full_k14336_int8");
    id<MTLComputePipelineState> fc2_full_n256 = h3_gpu_pipeline(
        gpu, @"h3_linear_nax_r128x256_full_k14336_int8");
    id<MTLComputePipelineState> fc2_grouped = h3_gpu_pipeline(
        gpu, @"h3_linear_grouped_nax_r128x64_int8");
    id<MTLComputePipelineState> fc2_grouped_local = h3_gpu_pipeline(
        gpu, @"h3_linear_grouped_local_nax_r128x64_int8");
    id<MTLComputePipelineState> fc2_grouped_local128 = h3_gpu_pipeline(
        gpu, @"h3_linear_grouped_local_nax_r128x128_int8");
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
    float clip_value = h3_dev_get()->dev_int8_activation_clip;
    if (clip_value != -1.0f && clip_value >= 0.1f && clip_value <= 1.0f)
        activation_clip = clip_value;
    BOOL grouped_fc2 = int8_fc2 && !use_int8_row_fc2;
    BOOL row_fc2_n256 = use_int8_row_fc2 && rows <= 2048;
    BOOL grouped_fc2_local = grouped_fc2 &&
        !h3_dev_get()->dev_disable_int8_group_fc2_threadgroup;
    BOOL grouped_fc2_local128 = grouped_fc2 &&
        h3_dev_get()->dev_int8_group_fc2_local128;
    BOOL int8_fc1_local = int8_fc1 &&
        h3_dev_get()->dev_int8_fc1_local;
    BOOL int8_fc1_known = int8_fc1 && input_dim == 5376 &&
        use_int8_fc1_known_k;
    BOOL int8_fc1_full = int8_fc1_known &&
        !h3_dev_get()->dev_disable_fc1_full_k;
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
            use_int8_128t_quantizer)) return 0;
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
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
        !h3_gpu_require_dtype(gpu, value, count, dtype, @"vision value"))
        return 0;
    if (rope_half * 2 != head_dim) {
        h3_gpu_set_error(gpu, @"vision RoPE half %u does not pair head_dim "
                              @"%u (needs half = head_dim / 2)",
                         rope_half, head_dim);
        return 0;
    }
    qkv_args args = {sequence, heads, head_dim, rope_half, 0, 0.0f};
    NSString *name = [NSString stringWithFormat:@"h3_vision_qkv_rope_%@",
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
    /* Caps-aware like the generic wrappers: the fused final head is a
     * BF16-only path, but family 9+ must still avoid the emu kernel
     * (docs/bf16-native.md, increment 2; the adjacent adaln_linear
     * kernel followed in increment 3). */
    NSString *rms_name = [NSString stringWithFormat:@"h3_rms_inverse_%@",
                          h3_gpu_dtype_kernel_suffix(gpu, H3_GPU_BF16)];
    if (!h3_gpu_dispatch_rows(
            gpu, rms_name, rows,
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
    NSString *adaln_linear_name = [NSString stringWithFormat:
        @"h3_adaln_linear_%@", h3_gpu_dtype_kernel_suffix(gpu, H3_GPU_BF16)];
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(
        gpu, adaln_linear_name);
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
    NSString *gate_adaln_variant =
        h3_dev_get()->dev_disable_exact_simd_gate_adaln ?
        @"h3_gate_adaln_" : @"h3_gate_adaln_exact_simd_";
    NSString *pipeline_name = [NSString stringWithFormat:@"%@%@",
        gate_adaln_variant, h3_gpu_dtype_kernel_suffix(gpu, H3_GPU_BF16)];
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
        !h3_dev_get()->dev_disable_vector_gate_adaln ?
        @"h3_gate_adaln_quantize_int8" :
        @"h3_gate_adaln_quantize_scalar_int8";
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
                                 int use_int8_fused_qkv_rope,
                                 int use_int8_vector_qkv_rms,
                                 int use_int8_cached_scales) {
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
    BOOL fused_rope = use_int8_fused_qkv_rope;
    BOOL local_scales = fused_rope && rows > 2048 &&
        use_int8_cached_scales &&
        !h3_dev_get()->dev_disable_qkv_local_scales;
    BOOL full_k = fused_rope && input_dim == 5376u &&
        !h3_dev_get()->dev_disable_qkv_full_k;
    id<MTLComputePipelineState> projection = h3_gpu_pipeline(
        gpu, local_scales && full_k ?
            @"h3_qkv_project_split_rope_local_scales_nax_r128_k5376_morton4_int8" :
            local_scales ?
            @"h3_qkv_project_split_rope_local_scales_nax_r128_morton4_int8" :
            full_k ?
            @"h3_qkv_project_split_rope_nax_r128_k5376_morton4_int8" :
            fused_rope ?
            @"h3_qkv_project_split_rope_nax_r128_morton4_int8" :
            @"h3_qkv_project_split_nax_r128_morton4_int8");
    id<MTLComputePipelineState> rope = fused_rope ? nil : h3_gpu_pipeline(
        gpu, @"h3_qk_rope_nax_inplace_bf16");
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
    if (fused_rope && rows <= 2048 && use_int8_vector_qkv_rms)
        rms_mode |= 2u;
    if (fused_rope && !h3_dev_get()->dev_disable_vector_qkv_rope)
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
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
    return h3_gpu_dispatch_2d(gpu, name, sequence, maximum_heads,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(rope_cos_f32).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(rope_sin_f32).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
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
    /* K7 increment 14: the kernel is the only path. The custom
     * scalar-attention kernel (threadgroup scores) is bf16-only —
     * the env-gated MPSGraph A/B hatch (H3_MPS_GQA) is gone. */
    if (dtype != H3_GPU_BF16) {
        h3_gpu_set_error(gpu, @"causal GQA supports bf16 only");
        return 0;
    }
    size_t score_bytes = (size_t)sequence * sizeof(float);
    NSString *name = [NSString stringWithFormat:@"h3_gqa_causal_%@",
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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
                                          h3_gpu_dtype_kernel_suffix(gpu, dtype)];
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

// Un-fused scale-64 linear: the graph's chain as separate dispatches so
// the matmul rides h3_gpu_linear (and therefore the MMA-linear gate)
// instead of hiding inside one MPSGraph encode. Numerics mirror the
// graph: input divided by 64 in f16 (exact — power of two), f16 matmul
// with fp32 accumulation, then x64 + bias in fp32 cast to bf16. Bias
// stays out of the matmul: the graph adds it after the x64, in fp32.
// Scratch (scaled input + matmul result, f16) cached per shape.
static int h3_gpu_linear_split_scale_64_f16(h3_gpu *opaque, h3_gpu_tensor *output,
                                    const h3_gpu_tensor *input,
                                    const h3_gpu_tensor *weight,
                                    const h3_gpu_tensor *bias, uint32_t rows,
                                    uint32_t input_dim, uint32_t output_dim) {
    H3GPU *gpu = GPU(opaque);
    NSString *key = [NSString stringWithFormat:@"f16scale64:%u:%u:%u",
                     rows, input_dim, output_dim];
    H3LinearSplit *scratch = gpu.linearSplitCache[key];
    if (!scratch) {
        scratch = [[H3LinearSplit alloc] init];
        // h3_gpu_tensor_new returns a +1 retained handle; hand it to the
        // strong properties (one owner, released with the cache).
        // Padded to align64 rows: the scaled input feeds the MMA
        // linear, which reads up to align64(rows) rows (splash's
        // paddedRows contract), so that dispatch stays copy-free.
        scratch.input = CFBridgingRelease(
            h3_gpu_tensor_new(opaque,
                              (size_t)h3_gpu_mma_padded_elements(rows, input_dim),
                              H3_GPU_F16));
        scratch.matmul = CFBridgingRelease(
            h3_gpu_tensor_new(opaque, (size_t)rows * output_dim, H3_GPU_F16));
        if (!scratch.input || !scratch.matmul) {
            h3_gpu_set_error(gpu, @"cannot allocate un-fused scale-64 linear scratch");
            return 0;
        }
        gpu.linearSplitCache[key] = scratch;
    }
    if (!h3_gpu_require_command(gpu)) return 0;
    // input / 64, matching the graph's f16 range guard. The scale
    // kernel takes its element count in constant buffer 2.
    uint32_t input_count = rows * input_dim;
    scale_args scale = {input_count, 1.0f / 64.0f};
    if (!h3_gpu_dispatch_1d(gpu, @"h3_scale_f16", input_count,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:scratch.input.buffer offset:0 atIndex:1];
            [encoder setBytes:&scale length:sizeof(scale) atIndex:2];
        })) return 0;
    if (!h3_gpu_linear(opaque, (h3_gpu_tensor *)(__bridge void *)scratch.matmul,
                       (h3_gpu_tensor *)(__bridge void *)scratch.input, weight,
                       NULL, rows, input_dim, output_dim)) return 0;
    scale_bias_cast_args epilogue = {rows, output_dim, 64.0f, bias ? 1u : 0u};
    if (!h3_gpu_dispatch_2d(gpu, @"h3_scale_bias_cast_f16_to_bf16",
                            output_dim, rows,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:scratch.matmul.buffer offset:0 atIndex:0];
            [encoder setBuffer:(bias ? TENSOR(bias).buffer
                                     : scratch.matmul.buffer)
                        offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:2];
            [encoder setBytes:&epilogue length:sizeof(epilogue) atIndex:3];
        })) return 0;
    return 1;
}

int h3_gpu_linear_scale_64_f16(h3_gpu *opaque, h3_gpu_tensor *output,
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
    // Un-fuse when the matmul is MMA territory (same predicate as
    // h3_gpu_linear, so the matmul rides the MMA tiles); off-gate
    // shapes keep the dedicated fused 16x16 kernel below. K7
    // increment 10: MPSGraph is gone from every linear function.
    const char *tile = NULL;
    uint32_t tile_m = 0, tile_n = 0, threads = 0;
    if (h3_gpu_mma_linear_tile(gpu, H3_GPU_F16, rows, input_dim, output_dim,
                               &tile, &tile_m, &tile_n, &threads))
        return h3_gpu_linear_split_scale_64_f16(opaque, output, input, weight,
                                                bias, rows, input_dim,
                                                output_dim);
    linear_args args = {rows, input_dim, output_dim, bias ? 1u : 0u};
    const h3_gpu_tensor *bias_buffer = bias ? bias : input;
    if (!h3_gpu_require_command(gpu)) return 0;
    id<MTLComputePipelineState> pipeline = h3_gpu_pipeline(gpu,
                                                           @"h3_linear_scale_64_f16");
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

// f16 scale-256 MLP scratch accessor (K4a-2). input (the bf16->f16
// cast target, padded to align64 rows so both the split's FC1 MMA and
// the fused tile's row-tail reads stay inside the buffer), act (the
// SwiGLU output, padded likewise for FC2's MMA input — splash's
// paddedRows contract), and fc2 (rows*output_dim) serve both routes;
// fc1 (rows*2FFN) only for the split — the fused FC1+SwiGLU tile
// writes act directly, so fc1 is allocated lazily on first split use.
// Keyed per shape for the GPU lifetime, released with the cache at
// teardown; shares H3MLPSplit with the bf16 route under its own
// dtype-prefixed keys.
static H3MLPSplit *h3_gpu_mlp_f16_scratch(h3_gpu *opaque, uint32_t rows,
                                 uint32_t input_dim, uint32_t hidden_dim,
                                 uint32_t output_dim, int need_fc1) {
    H3GPU *gpu = GPU(opaque);
    NSString *key = [NSString stringWithFormat:@"f16:%u:%u:%u:%u", rows,
                     input_dim, hidden_dim, output_dim];
    H3MLPSplit *scratch = gpu.mlpSplitCache[key];
    if (scratch && (!need_fc1 || scratch.fc1)) return scratch;
    if (!scratch) scratch = [[H3MLPSplit alloc] init];
    if (!scratch.input) {
        // h3_gpu_tensor_new returns a +1 retained handle; hand it to the
        // strong properties (one owner, released with the cache).
        scratch.input = CFBridgingRelease(
            h3_gpu_tensor_new(opaque,
                              (size_t)h3_gpu_mma_padded_elements(rows, input_dim),
                              H3_GPU_F16));
        scratch.act = CFBridgingRelease(
            h3_gpu_tensor_new(opaque,
                              (size_t)h3_gpu_mma_padded_elements(rows, hidden_dim),
                              H3_GPU_F16));
        scratch.fc2 = CFBridgingRelease(
            h3_gpu_tensor_new(opaque, (size_t)rows * output_dim, H3_GPU_F16));
        if (!scratch.input || !scratch.act || !scratch.fc2) {
            h3_gpu_set_error(gpu, @"cannot allocate un-fused MLP scratch");
            return 0;
        }
    }
    if (need_fc1 && !scratch.fc1) {
        scratch.fc1 = CFBridgingRelease(
            h3_gpu_tensor_new(opaque, (size_t)rows * hidden_dim * 2,
                              H3_GPU_F16));
        if (!scratch.fc1) {
            h3_gpu_set_error(gpu, @"cannot allocate un-fused MLP scratch");
            return 0;
        }
    }
    gpu.mlpSplitCache[key] = scratch;
    return scratch;
}

// Un-fused f16 MLP: the same rounding boundaries the retired fused
// scale-256 graph had, but FC1 / SwiGLU / FC2 are separate dispatches
// so the two matmuls ride h3_gpu_linear (and therefore the MMA-linear
// gate) instead
// of hiding inside one MPSGraph encode. Scratch tensors are cached per
// shape for the GPU lifetime. Numerics: bf16 input cast to f16, FC1 in
// f16 with fp32 accumulation, SwiGLU in fp32 with the graph's 1/256
// range guard rounded back to f16, FC2 likewise, output multiplied by
// 256 in fp32 and cast to bf16. This is the split leg of the K4a-2 A/B
// and the fallback for every fused-decline shape.
static int h3_gpu_mlp_split_scale_256_f16(h3_gpu *opaque, h3_gpu_tensor *output,
                                    const h3_gpu_tensor *input,
                                    const h3_gpu_tensor *fc1,
                                    const h3_gpu_tensor *fc2, uint32_t rows,
                                    uint32_t input_dim, uint32_t hidden_dim,
                                    uint32_t output_dim) {
    H3GPU *gpu = GPU(opaque);
    H3MLPSplit *scratch = h3_gpu_mlp_f16_scratch(opaque, rows, input_dim,
                                                 hidden_dim, output_dim, 1);
    if (!scratch) return 0;
    if (!h3_gpu_require_command(gpu)) return 0;
    // bf16 input -> f16, matching the graph's input cast. The cast
    // kernel takes its element count in constant buffer 2.
    uint32_t input_count = rows * input_dim;
    if (!h3_gpu_dispatch_1d(gpu, @"h3_cast_bf16_to_f16", input_count,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:scratch.input.buffer offset:0 atIndex:1];
            [encoder setBytes:&input_count length:sizeof(input_count)
                       atIndex:2];
        })) return 0;
    if (!h3_gpu_linear(opaque, (h3_gpu_tensor *)(__bridge void *)scratch.fc1,
                       (h3_gpu_tensor *)(__bridge void *)scratch.input, fc1,
                       NULL, rows, input_dim, hidden_dim * 2)) return 0;
    swiglu_scale_args swiglu = {rows, hidden_dim, 1.0f / 256.0f};
    if (!h3_gpu_dispatch_2d(gpu, @"h3_swiglu_scaled_f16", hidden_dim, rows,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:scratch.fc1.buffer offset:0 atIndex:0];
            [encoder setBuffer:scratch.act.buffer offset:0 atIndex:1];
            [encoder setBytes:&swiglu length:sizeof(swiglu) atIndex:2];
        })) return 0;
    if (!h3_gpu_linear(opaque, (h3_gpu_tensor *)(__bridge void *)scratch.fc2,
                       (h3_gpu_tensor *)(__bridge void *)scratch.act, fc2,
                       NULL, rows, hidden_dim, output_dim)) return 0;
    scale_args cast = {rows * output_dim, 256.0f};
    if (!h3_gpu_dispatch_1d(gpu, @"h3_scale_cast_f16_to_bf16",
                            rows * output_dim,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:scratch.fc2.buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&cast length:sizeof(cast) atIndex:2];
        })) return 0;
    return 1;
}

// K4a-2: FC1+SwiGLU fused f16 scale-256 MLP entry. FC1 rides the
// m32n256 f16 MMA tile with the scaled-SwiGLU epilogue
// (linear_tile.metal: the weight rows are remapped in-kernel — the
// weight keeps its original [2*FFN][K] layout — and the 1/256 range
// guard is baked in), writing the padded act buffer directly: the
// rows*2FFN fc1 round-trip (write + read) and the standalone swiglu
// dispatch disappear (5 dispatches -> 4). The bf16->f16 input cast and
// the x256->bf16 scale-cast stay separate dispatches — the fused tile
// keeps the proven f16 K loop (packed-load bit-reinterpreted operands,
// zero conversion ALU) intact, so the chain stays byte-exact with the
// split: the epilogue rounds the fp32 accumulator to half in-register
// before the scaled silu product — the same rounding boundary the
// split's store (half()) and readback (float()) sit on. Every decline
// returns 0 before any compute dispatch (the internal pad scratch is
// the only side effect, and it is idempotent), so the split fallback
// is safe. f16 never rides the tensor-ops surface (that is bf16-only,
// see h3_gpu_linear), so there is no tensor-ops decline here.
static int h3_gpu_mlp_swiglu_fused_f16(h3_gpu *opaque, h3_gpu_tensor *output,
                                        const h3_gpu_tensor *input,
                                        const h3_gpu_tensor *fc1,
                                        const h3_gpu_tensor *fc2, uint32_t rows,
                                        uint32_t input_dim, uint32_t hidden_dim,
                                        uint32_t output_dim) {
    H3GPU *gpu = GPU(opaque);
    // The shared MMA gate decides "MMA territory" (and honors
    // dev-disable-mma-linear); the fused kernel exists only for the
    // m32n256 tile — production FC1 (K >= 4096, N = 2*FFN % 256 == 0)
    // always lands there, anything else declines to the split. n is
    // the fc1 weight's full row count (2*FFN).
    const char *tile_name = NULL;
    uint32_t tile_m = 0, tile_n = 0, threads = 0;
    if (!h3_gpu_mma_linear_tile(gpu, H3_GPU_F16, rows, input_dim,
                                hidden_dim * 2, &tile_name, &tile_m,
                                &tile_n, &threads)) return 0;
    if (tile_n != 256) return 0;
    if (!h3_gpu_require_command(gpu)) return 0;
    id<MTLComputePipelineState> pipeline =
        h3_gpu_pipeline(gpu, @"h3_linear_swiglu_scale256_m32n256_f16");
    if (!pipeline) return 0;
    H3MLPSplit *scratch = h3_gpu_mlp_f16_scratch(opaque, rows, input_dim,
                                                 hidden_dim, output_dim, 0);
    if (!scratch) return 0;
    // bf16 input -> f16 into the padded cast target — the split's
    // first dispatch verbatim; the fused tile's row-tail reads (up to
    // align64(rows)) stay inside the padded buffer, and the store
    // guard drops the tail rows' outputs.
    uint32_t input_count = rows * input_dim;
    if (!h3_gpu_dispatch_1d(gpu, @"h3_cast_bf16_to_f16", input_count,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:scratch.input.buffer offset:0 atIndex:1];
            [encoder setBytes:&input_count length:sizeof(input_count)
                       atIndex:2];
        })) return 0;
    linear_swiglu_args args = {rows, input_dim, hidden_dim};
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder =
            [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:scratch.input.buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(fc1).buffer offset:0 atIndex:1];
        [encoder setBuffer:scratch.act.buffer offset:0 atIndex:2];
        [encoder setBytes:&args length:sizeof(args) atIndex:3];
        // Grid over SwiGLU output columns: the tile's TileN weight
        // columns are TileN/2 outputs, so ceil(hidden_dim / (tile_n/2))
        // column tiles; the row axis is the tile's own ceil(rows/tile_m).
        [encoder dispatchThreadgroups:
                MTLSizeMake((rows + tile_m - 1) / tile_m,
                            (hidden_dim + tile_n / 2 - 1) / (tile_n / 2), 1)
                     threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.mma_linear_dispatches++;
    gpu.stats = stats;
    // FC2 rides h3_gpu_linear on the padded act — the same dispatch the
    // split's FC2 makes (MMA tile for the production shape) — and the
    // x256 scale-cast to bf16 is the split's last dispatch.
    if (!h3_gpu_linear(opaque, (h3_gpu_tensor *)(__bridge void *)scratch.fc2,
                       (h3_gpu_tensor *)(__bridge void *)scratch.act, fc2,
                       NULL, rows, hidden_dim, output_dim)) return 0;
    scale_args cast = {rows * output_dim, 256.0f};
    if (!h3_gpu_dispatch_1d(gpu, @"h3_scale_cast_f16_to_bf16",
                            rows * output_dim,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:scratch.fc2.buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&cast length:sizeof(cast) atIndex:2];
        })) return 0;
    return 1;
}

int h3_gpu_mlp_scale_256_f16(h3_gpu *opaque, h3_gpu_tensor *output,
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
    // K7 increment 10: MPSGraph is gone from every linear function, so
    // the f16 scale-256 MLP un-fuses: the two matmuls ride h3_gpu_linear
    // (MMA tiles where the gate accepts, the naive 16x16 kernel for odd
    // shapes). The rounding boundaries are the ones the retired fused
    // graph had. K4a-2: the MLP first tries the fused FC1+SwiGLU tile
    // (4 dispatches incl. the input cast and the x256 scale-cast;
    // dev-disable-fused-mlp keeps the 5-dispatch split as the A/B
    // escape hatch — h3_dit.c gates its inline diagnostic path on the
    // same knob). Gate declines (rows < 32, K % 32, small N,
    // dev-disable-mma-linear, tile != m32n256) fall through to the
    // split.
    if (!h3_dev_get()->dev_disable_fused_mlp &&
        h3_gpu_mlp_swiglu_fused_f16(opaque, output, input, fc1, fc2,
                                    rows, input_dim, hidden_dim,
                                    output_dim)) {
        return 1;
    }
    return h3_gpu_mlp_split_scale_256_f16(opaque, output, input, fc1,
                                          fc2, rows, input_dim,
                                          hidden_dim, output_dim);
}

int h3_gpu_lora(h3_gpu *opaque, h3_gpu_tensor *inout,
                       const h3_gpu_tensor *lora_b,
                       const h3_gpu_tensor *lora_a,
                       uint32_t output_dim, uint32_t rank, uint32_t input_dim,
                       float scale) {
    if (!(scale > 0.0f) && scale != 0.0f) return 0; /* NaN or negative */
    if (scale == 0.0f) return 1;                    /* zero strength is a no-op */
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
    int scale_milli = (int)lrintf(scale * 1024.0f);
    /* K7 increment 7: the same-dtype merge is a custom kernel (the
     * graph rounded the matmul result to the storage dtype before
     * scaling and adding; the kernel widens to f32 and rounds once on
     * store, so it is strictly more accurate). The quantized scale
     * (scale_milli/1024) is passed so the multiplier matches the graph
     * exactly. K7 increment 11: the cross-dtype merge rides the same
     * kernel family (h3_lora_merge_<inout>_from_<lora>) - each operand
     * widens from its own dtype, the dot accumulates in f32, and the
     * result rounds once on store to the inout dtype; the MPSGraph it
     * replaces rounded at every step (matmul to the lora dtype, cast,
     * scale, add), so the kernel is strictly more accurate there too.
     * This was the last MPSGraph site in the linear class. */
    NSString *name;
    if (inout_dtype == lora_dtype) {
        name = [NSString stringWithFormat:@"h3_lora_merge_%@",
                                    h3_gpu_dtype_kernel_suffix(gpu,
                                                               inout_dtype)];
    } else {
        name = [NSString stringWithFormat:@"h3_lora_merge_%@_from_%@",
                gpu_dtypes[inout_dtype].str, gpu_dtypes[lora_dtype].str];
    }
    lora_merge_args args = {rank, input_dim, (uint32_t)tensor_count,
                            (float)scale_milli / 1024.0f};
    return h3_gpu_dispatch_1d(gpu, name, (uint32_t)tensor_count,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(lora_b).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(lora_a).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(inout).buffer offset:0 atIndex:2];
            [encoder setBytes:&args length:sizeof(args) atIndex:3];
        });
}

int h3_gpu_interpolate(h3_gpu *opaque, h3_gpu_tensor *output, const h3_gpu_tensor *input,
                            uint32_t c, uint32_t h, uint32_t w,
                            uint32_t h_out, uint32_t w_out) {
    h3_gpu_dtype input_dtype = TENSOR(input).dtype;
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    /* K7 increment 12: the cross-dtype MPSGraph fallback is gone (the
     * inc-5b blend precedent). Both production callers are same-dtype
     * by construction - the DiT keyframe migration builds f32 in/out,
     * LUP allocates x_in/x_out with lup->dtype - so the graph's cast
     * was never live and there is no fallback case to serve. */
    if (output_dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t output_count = (size_t)c * h_out * w_out;
    size_t input_count = (size_t)c * h * w;
    if (!h3_gpu_require_elements(gpu, output, output_count, @"interpolate output") ||
        !h3_gpu_require_elements(gpu, input, input_count, @"interpolate input") ||
        !h3_gpu_require_command(gpu)) return 0;
    /* K7 increment 6: bilinear resize is a custom kernel (the graph's
     * centerResult:NO alignCorners:NO convention). */
    NSString *name = [NSString stringWithFormat:@"h3_interpolate_%@",
                                h3_gpu_dtype_kernel_suffix(gpu,
                                                           output_dtype)];
    interpolate_args args = {h, w, h_out, w_out, (uint32_t)output_count};
    return h3_gpu_dispatch_1d(gpu, name, (uint32_t)output_count,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&args length:sizeof(args) atIndex:2];
        });
}

int h3_gpu_group_norm(h3_gpu *opaque, h3_gpu_tensor *output, h3_gpu_tensor *input,
                        const h3_gpu_tensor *weight, const h3_gpu_tensor *bias,
                        uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                        uint32_t groups) {
    h3_gpu_dtype input_dtype = TENSOR(input).dtype;
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    if (TENSOR(weight).dtype != input_dtype || TENSOR(bias).dtype != input_dtype) return 0;
    /* K7 increment 12: the cross-dtype MPSGraph fallback is gone (the
     * inc-5b blend precedent). LUP never exercises the cast - the
     * weight/bias dtype check above already forces every operand to
     * one dtype - so there is no fallback case to serve. */
    if (output_dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t inout_count = (size_t)b * c * t * h * w;
    if (!h3_gpu_require_elements(gpu, output, inout_count, @"group_norm output") ||
        !h3_gpu_require_elements(gpu, input, inout_count, @"group_norm input") ||
        !h3_gpu_require_elements(gpu, weight, c, @"group_norm weight") ||
        !h3_gpu_require_elements(gpu, bias, c, @"group_norm bias") ||
        !h3_gpu_require_command(gpu)) return 0;
    /* K7 increment 6: group norm is a custom kernel (one threadgroup
     * per (batch, group), two-pass Kahan stats). c % groups == 0 is
     * assumed, exactly like the graph was. */
    NSString *name = [NSString stringWithFormat:@"h3_group_norm_%@",
                                h3_gpu_dtype_kernel_suffix(gpu,
                                                           input_dtype)];
    const uint32_t plane = t * h * w;
    group_norm_args args = {(c / groups) * plane, c * plane, plane,
                            groups};
    return h3_gpu_dispatch_threadgroups(gpu, name,
        MTLSizeMake(b * groups, 1, 1), MTLSizeMake(256, 1, 1),
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(bias).buffer offset:0 atIndex:2];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
            [encoder setBytes:&args length:sizeof(args) atIndex:4];
        });
}

int h3_gpu_scale_embed(h3_gpu *opaque, h3_gpu_tensor *output, h3_gpu_tensor *input, const h3_gpu_tensor *embed,
                    uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w) {
    if (!b || !c || !t || !h || !w) return 0;
    h3_gpu_dtype input_dtype = TENSOR(input).dtype;
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    if (TENSOR(embed).dtype != input_dtype) return 0;
    /* K7 increment 13: the cross-dtype MPSGraph fallback is gone (the
     * inc-5b blend / inc-12 precedent). LUP allocates every tensor
     * with the checkpoint dtype, so the graph's cast was never live
     * and there is no fallback case to serve. */
    if (output_dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t inout_count = (size_t)b * c * t * h * w;
    size_t embed_count = (size_t)c * 2;
    if (!h3_gpu_require_elements(gpu, output, inout_count, @"scale_embed output") ||
        !h3_gpu_require_elements(gpu, input, inout_count, @"scale_embed input") ||
        !h3_gpu_require_elements(gpu, embed, embed_count, @"scale_embed embed") ||
        !h3_gpu_require_command(gpu)) return 0;
    /* K7 increment 5b: modulation is a custom kernel (the graph
     * rounded three times in the storage dtype; the kernel widens to
     * f32 and rounds once). */
    NSString *name = [NSString stringWithFormat:@"h3_scale_embed_%@",
                                h3_gpu_dtype_kernel_suffix(gpu,
                                                           output_dtype)];
    scale_embed_args args = {t * h * w, c, (uint32_t)inout_count};
    return h3_gpu_dispatch_1d(gpu, name, (uint32_t)inout_count,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(embed).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:2];
            [encoder setBytes:&args length:sizeof(args) atIndex:3];
        });
}

int h3_gpu_temporal_pad(h3_gpu *opaque, h3_gpu_tensor *output, const h3_gpu_tensor *input,
                            uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                            uint32_t overlap) {
    h3_gpu_dtype input_dtype = TENSOR(input).dtype;
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    /* K7 increment 13: the cross-dtype MPSGraph fallback is gone (the
     * inc-5b blend / inc-12 precedent). Every LUP tensor carries the
     * checkpoint dtype, so the graph's cast was never live. */
    if (output_dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t output_count = (size_t)b * c * (t + overlap * 2) * h * w;
    size_t input_count = (size_t)b * c * t * h * w;
    if (!h3_gpu_require_elements(gpu, output, output_count, @"pad output") ||
        !h3_gpu_require_elements(gpu, input, input_count, @"pad input") ||
        !h3_gpu_require_command(gpu)) return 0;
    /* K7 increment 5: clamp-to-edge temporal copy, custom kernel. */
    NSString *name = [NSString stringWithFormat:@"h3_temporal_pad_%@",
                                h3_gpu_dtype_kernel_suffix(gpu,
                                                           output_dtype)];
    temporal_pad_args args = {t, t + overlap * 2, h * w, overlap,
                              (uint32_t)output_count};
    return h3_gpu_dispatch_1d(gpu, name, (uint32_t)output_count,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&args length:sizeof(args) atIndex:2];
        });
}

int h3_gpu_temporal_slice(h3_gpu *opaque, h3_gpu_tensor *output, const h3_gpu_tensor *input,
                            uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                            uint32_t start, uint32_t end) {
    h3_gpu_dtype input_dtype = TENSOR(input).dtype;
    h3_gpu_dtype output_dtype = TENSOR(output).dtype;
    /* K7 increment 13: the cross-dtype MPSGraph fallback is gone (the
     * inc-5b blend / inc-12 precedent). Every LUP tensor carries the
     * checkpoint dtype, so the graph's cast was never live. */
    if (output_dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t output_count = (size_t)b * c * (end - start) * h * w;
    size_t input_count = (size_t)b * c * t * h * w;
    if (!h3_gpu_require_elements(gpu, output, output_count, @"slice output") ||
        !h3_gpu_require_elements(gpu, input, input_count, @"slice input") ||
        !h3_gpu_require_command(gpu)) return 0;
    /* K7 increment 5: temporal gather, custom kernel. */
    NSString *name = [NSString stringWithFormat:@"h3_temporal_slice_%@",
                                h3_gpu_dtype_kernel_suffix(gpu,
                                                           output_dtype)];
    temporal_slice_args args = {t, end - start, h * w, start,
                                (uint32_t)output_count};
    return h3_gpu_dispatch_1d(gpu, name, (uint32_t)output_count,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
            [encoder setBytes:&args length:sizeof(args) atIndex:2];
        });
}

int h3_gpu_temporal_blend(h3_gpu *opaque, h3_gpu_tensor *inout, const h3_gpu_tensor *chunk,
                    uint32_t b, uint32_t c, uint32_t t, uint32_t h, uint32_t w,
                    uint32_t t_chunk,
                    uint32_t overlap_start, uint32_t overlap_end,
                    uint32_t offset) {
    if (!b || !c || !t || !h || !w || !t_chunk) return 0;
    h3_gpu_dtype input_dtype = TENSOR(inout).dtype;
    if (TENSOR(chunk).dtype != input_dtype) return 0;
    H3GPU *gpu = GPU(opaque);
    size_t inout_count = (size_t)b * c * t * h * w;
    size_t chunk_count = (size_t)b * c * t_chunk * h * w;
    if (!h3_gpu_require_elements(gpu, inout, inout_count, @"blend inout") ||
        !h3_gpu_require_elements(gpu, chunk, chunk_count, @"blend chunk") ||
        !h3_gpu_require_command(gpu)) return 0;
    /* K7 increment 5b: the ramp-weighted chunk accumulation is a custom
     * kernel, and the MPSGraph path is gone — this entry's dtypes are
     * equal by construction (inout is one tensor; chunk is checked
     * against it), so the graph's cross-dtype cast was never live and
     * there is no fallback case to serve. The graph also rebuilt per
     * call anyway: the blend cache was never initialized. */
    NSString *name = [NSString stringWithFormat:@"h3_temporal_blend_%@",
                                h3_gpu_dtype_kernel_suffix(gpu,
                                                           input_dtype)];
    temporal_blend_args args = {t, t_chunk, h * w, offset,
                                overlap_start, overlap_end,
                                (uint32_t)inout_count};
    return h3_gpu_dispatch_1d(gpu, name, (uint32_t)inout_count,
        ^(id<MTLComputeCommandEncoder> encoder) {
            [encoder setBuffer:TENSOR(inout).buffer offset:0 atIndex:0];
            [encoder setBuffer:TENSOR(chunk).buffer offset:0 atIndex:1];
            [encoder setBuffer:TENSOR(inout).buffer offset:0 atIndex:2];
            [encoder setBytes:&args length:sizeof(args) atIndex:3];
        });
}

/* ------------------------------------------------------------------ */
/* Veda learned sparse attention                                       */

typedef struct {
    h3_gpu_tensor *order;
    h3_gpu_tensor *starts;
    h3_gpu_tensor *lengths;
    h3_gpu_tensor *small_starts;
    h3_gpu_tensor *small_lengths;
    h3_gpu_tensor *allowed;
    size_t tiles;
    size_t video_tiles;
    size_t reference_tiles;
} veda_shape;

typedef struct {
    size_t shape;
    uint32_t members;
    h3_gpu_tensor *heads;
} veda_group;

struct h3_veda_gpu_pass {
    H3GPU *gpu;
    size_t rows;
    uint32_t heads;
    uint32_t layers;
    h3_veda_plan_choice choice;
    veda_shape *shapes;
    size_t shape_count;
    veda_group **groups; /* [layers], owned */
    size_t *group_counts;
    size_t members; /* the most heads a group has */
    size_t video;   /* the most video tiles a shape has */
    size_t small;   /* the most tiles of 64 a shape has */
    int mpp;        /* attend on the matrix units, FP16 copies */
    uint64_t possible; /* video tile slots the selects could have kept */
    h3_gpu_tensor *query_weights, *key_weights;
    h3_gpu_tensor *query_scales, *key_scales;
    h3_gpu_tensor *copy_query, *copy_key, *copy_value, *attended;
    h3_gpu_tensor *pooled_queries, *pooled_keys;
    h3_gpu_tensor *projected_queries, *projected_keys;
    h3_gpu_tensor *routes, *counts, *kept;
};

static void veda_shape_free(veda_shape *shape) {
    if (!shape) return;
    h3_gpu_tensor_free(shape->order);
    h3_gpu_tensor_free(shape->starts);
    h3_gpu_tensor_free(shape->lengths);
    h3_gpu_tensor_free(shape->small_starts);
    h3_gpu_tensor_free(shape->small_lengths);
    h3_gpu_tensor_free(shape->allowed);
    memset(shape, 0, sizeof(*shape));
}

static void veda_group_free(veda_group *group) {
    if (!group) return;
    h3_gpu_tensor_free(group->heads);
    memset(group, 0, sizeof(*group));
}

static h3_gpu_tensor *veda_upload_u32(H3GPU *gpu, const uint32_t *values,
                                      size_t count) {
    h3_gpu_tensor *tensor =
        h3_gpu_tensor_load((__bridge h3_gpu *)gpu, values, count ? count : 1,
                           H3_GPU_U32);
    return tensor;
}

/* One shape's tables uploaded as they were built. */
static int veda_shape_upload(H3GPU *gpu, const h3_veda_gpu_tables *tables,
                             veda_shape *out, const char **error_out) {
    memset(out, 0, sizeof(*out));
    out->tiles = tables->tiles;
    out->video_tiles = tables->video_tiles;
    out->reference_tiles = tables->reference_tiles;
    out->order = veda_upload_u32(gpu, tables->order, tables->tokens);
    out->starts = veda_upload_u32(gpu, tables->starts, tables->tiles);
    out->lengths = veda_upload_u32(gpu, tables->lengths, tables->tiles);
    out->small_starts =
        veda_upload_u32(gpu, tables->small_starts, 2 * tables->tiles);
    out->small_lengths =
        veda_upload_u32(gpu, tables->small_lengths, 2 * tables->tiles);
    out->allowed =
        veda_upload_u32(gpu, tables->allowed, 2 * tables->video_tiles);
    if (!out->order || !out->starts || !out->lengths || !out->small_starts ||
        !out->small_lengths || !out->allowed) {
        if (error_out) *error_out = h3_gpu_error((__bridge h3_gpu *)gpu);
        return 0;
    }
    return 1;
}

h3_veda_gpu_pass *h3_veda_gpu_pass_create(
    h3_gpu *opaque, const h3_veda_predictor *predictor,
    const h3_layout *layout, double sparsity, double reference_sparsity,
    char *error, size_t error_size) {
    H3GPU *gpu = GPU(opaque);
    if (error && error_size) error[0] = '\0';
    if (!gpu || !predictor || !layout) {
        if (error && error_size)
            snprintf(error, error_size, "no Veda GPU context");
        return NULL;
    }
    if (predictor->head_dim != 128) {
        if (error && error_size)
            snprintf(error, error_size,
                     "Veda on Metal takes heads of 128, not %u",
                     predictor->head_dim);
        return NULL;
    }
    uint32_t grid[3];
    if (!h3_veda_target_grid(layout, grid)) {
        if (error && error_size)
            snprintf(error, error_size,
                     "the packed layout has no video segment to tile");
        return NULL;
    }
    h3_veda_gpu_pass *pass = calloc(1, sizeof(*pass));
    if (!pass) {
        if (error && error_size) snprintf(error, error_size, "out of memory");
        return NULL;
    }
    pass->gpu = gpu;
    pass->rows = layout->seq_len;
    pass->heads = predictor->heads;
    pass->layers = predictor->layers;
    if (!h3_veda_select_plan(predictor->plans, predictor->plan_count, grid,
                             &pass->choice, error, error_size)) {
        free(pass);
        return NULL;
    }
    const h3_veda_plan *plan = &pass->choice.plan;
    /* One table set per tile shape the plan's heads use. */
    size_t used = 0;
    for (size_t index = 0; index < plan->shape_count; index++) used++;
    pass->shapes = calloc(used ? used : 1, sizeof(*pass->shapes));
    pass->shape_count = used;
    if (!pass->shapes) goto oom;
    int tile_references = reference_sparsity > 0.0;
    for (size_t index = 0; index < plan->shape_count; index++) {
        h3_veda_tiling tiling;
        char detail[256];
        if (!h3_veda_tile(layout, plan->shapes[index], tile_references,
                          &tiling, detail, sizeof(detail))) {
            if (error && error_size)
                snprintf(error, error_size, "%s", detail);
            goto fail;
        }
        h3_veda_gpu_tables tables;
        if (!h3_veda_gpu_tables_build(&tiling, sparsity, reference_sparsity,
                                      &tables, detail, sizeof(detail))) {
            if (error && error_size)
                snprintf(error, error_size, "%s", detail);
            h3_veda_tiling_free(&tiling);
            goto fail;
        }
        h3_veda_tiling_free(&tiling);
        const char *failed = NULL;
        int ok = veda_shape_upload(gpu, &tables, &pass->shapes[index],
                                   &failed);
        h3_veda_gpu_tables_free(&tables);
        if (!ok) {
            if (error && error_size)
                snprintf(error, error_size, "%s", failed ? failed : "upload");
            goto fail;
        }
        if (pass->shapes[index].video_tiles > pass->video)
            pass->video = pass->shapes[index].video_tiles;
        if (2 * pass->shapes[index].tiles > pass->small)
            pass->small = 2 * pass->shapes[index].tiles;
    }
    /* Each layer's head groups, heads of one shape together in order. */
    pass->groups = calloc(pass->layers ? pass->layers : 1,
                          sizeof(*pass->groups));
    pass->group_counts = calloc(pass->layers ? pass->layers : 1,
                                sizeof(*pass->group_counts));
    if (!pass->groups || !pass->group_counts) goto oom;
    for (uint32_t layer = 0; layer < pass->layers; layer++) {
        /* Count the groups first. */
        size_t count = 0;
        for (size_t index = 0; index < plan->shape_count; index++) {
            int any = 0;
            for (uint32_t head = 0; head < pass->heads; head++) {
                if (plan->head_shape[layer * pass->heads + head] == index)
                    any = 1;
            }
            count += any ? 1 : 0;
        }
        veda_group *groups = calloc(count ? count : 1, sizeof(*groups));
        if (!groups) goto oom;
        size_t into = 0;
        for (size_t index = 0; index < plan->shape_count; index++) {
            uint32_t members = 0;
            for (uint32_t head = 0; head < pass->heads; head++) {
                if (plan->head_shape[layer * pass->heads + head] == index)
                    members++;
            }
            if (!members) continue;
            uint32_t *heads = calloc(members, sizeof(*heads));
            if (!heads) {
                free(groups);
                goto oom;
            }
            size_t member = 0;
            for (uint32_t head = 0; head < pass->heads; head++) {
                if (plan->head_shape[layer * pass->heads + head] == index)
                    heads[member++] = head;
            }
            groups[into].shape = index;
            groups[into].members = members;
            groups[into].heads =
                veda_upload_u32(gpu, heads, members);
            free(heads);
            if (!groups[into].heads) goto oom;
            if (members > pass->members) pass->members = members;
            into++;
        }
        pass->groups[layer] = groups;
        pass->group_counts[layer] = into;
    }
    /* The projections of every layer, FP8 bytes and their FP32 scales. */
    size_t weight_bytes =
        (size_t)pass->layers * pass->heads * 3 * 128 * 128;
    pass->query_weights = h3_gpu_tensor_load(opaque, NULL, weight_bytes,
                                             H3_GPU_I8);
    pass->key_weights = h3_gpu_tensor_load(opaque, NULL, weight_bytes,
                                           H3_GPU_I8);
    pass->query_scales = h3_gpu_tensor_load(
        opaque, NULL, (size_t)pass->layers * pass->heads, H3_GPU_F32);
    pass->key_scales = h3_gpu_tensor_load(
        opaque, NULL, (size_t)pass->layers * pass->heads, H3_GPU_F32);
    if (!pass->query_weights || !pass->key_weights || !pass->query_scales ||
        !pass->key_scales) {
        h3_gpu_set_error(gpu, @"cannot allocate Veda projections");
        goto fail;
    }
    uint8_t *query = TENSOR(pass->query_weights).buffer.contents;
    uint8_t *key = TENSOR(pass->key_weights).buffer.contents;
    float *query_scale = TENSOR(pass->query_scales).buffer.contents;
    float *key_scale = TENSOR(pass->key_scales).buffer.contents;
    size_t head_weights = (size_t)3 * 128 * 128;
    for (uint32_t layer = 0; layer < pass->layers; layer++) {
        for (uint32_t head = 0; head < pass->heads; head++) {
            size_t at = ((size_t)layer * pass->heads + head) * head_weights;
            memcpy(query + at, predictor->projections[layer][0].fp8 +
                                   (size_t)head * head_weights,
                   head_weights);
            memcpy(key + at, predictor->projections[layer][1].fp8 +
                                   (size_t)head * head_weights,
                   head_weights);
            query_scale[(size_t)layer * pass->heads + head] =
                predictor->projections[layer][0].scales[head];
            key_scale[(size_t)layer * pass->heads + head] =
                predictor->projections[layer][1].scales[head];
        }
    }
    /* The scratch every block and group serves in turn. The matrix-unit
     * attention takes FP16 queries, keys and values, so its gathers write
     * FP16 copies; the scalar kernel's write FP32. TensorOps runs only on
     * the M5's Neural Accelerators and only in the modes that include
     * attention; dev-veda-mpp=0 turns the path off for A/B runs. */
    int mpp = gpu.tensorOpsEnabled &&
              (gpu.tensorOpsMode == 1 || gpu.tensorOpsMode == 2 ||
               gpu.tensorOpsMode == 3);
    const char *mpp_force = h3_dev_get()->dev_veda_mpp;
    if (mpp_force && !strcmp(mpp_force, "0"))
        mpp = 0;
    else if (mpp_force && !strcmp(mpp_force, "1") && gpu.tensorOpsEnabled)
        mpp = 1;
    pass->mpp = mpp;
    const h3_gpu_dtype copy_dtype = mpp ? H3_GPU_F16 : H3_GPU_F32;
    size_t copy_elements = pass->rows * (pass->members ? pass->members : 1) *
                           128;
    pass->copy_query = h3_gpu_tensor_new(opaque, copy_elements, copy_dtype);
    pass->copy_key = h3_gpu_tensor_new(opaque, copy_elements, copy_dtype);
    pass->copy_value = h3_gpu_tensor_new(opaque, copy_elements, copy_dtype);
    pass->attended = h3_gpu_tensor_new(opaque, copy_elements, H3_GPU_F32);
    size_t video = pass->video ? pass->video : 1;
    size_t members = pass->members ? pass->members : 1;
    size_t small = pass->small ? pass->small : 1;
    pass->pooled_queries =
        h3_gpu_tensor_new(opaque, members * video * 3 * 128, H3_GPU_F32);
    pass->pooled_keys =
        h3_gpu_tensor_new(opaque, members * video * 3 * 128, H3_GPU_F32);
    pass->projected_queries =
        h3_gpu_tensor_new(opaque, members * video * 128, H3_GPU_F32);
    pass->projected_keys =
        h3_gpu_tensor_new(opaque, members * video * 128, H3_GPU_F32);
    pass->routes =
        h3_gpu_tensor_new(opaque, members * small * small, H3_GPU_U32);
    pass->counts = h3_gpu_tensor_new(opaque, members * small, H3_GPU_U32);
    pass->kept = h3_gpu_tensor_new(opaque, 1, H3_GPU_U32);
    if (!pass->copy_query || !pass->copy_key || !pass->copy_value ||
        !pass->attended || !pass->pooled_queries || !pass->pooled_keys ||
        !pass->projected_queries || !pass->projected_keys || !pass->routes ||
        !pass->counts || !pass->kept) {
        h3_gpu_set_error(gpu, @"cannot allocate Veda scratch");
        goto fail;
    }
    h3_gpu_zero(opaque, pass->kept, 1, sizeof(uint32_t));
    return pass;

oom:
    h3_gpu_set_error(gpu, @"out of memory building the Veda pass");
fail:
    h3_veda_gpu_pass_free(pass);
    if (error && error_size && !error[0]) {
        const char *message = gpu.lastError.UTF8String;
        snprintf(error, error_size, "%s", message ? message
                                                  : "Veda pass failed");
    }
    return NULL;
}

void h3_veda_gpu_pass_free(h3_veda_gpu_pass *opaque) {
    if (!opaque) return;
    h3_veda_gpu_pass *pass = (h3_veda_gpu_pass *)opaque;
    for (uint32_t layer = 0; layer < pass->layers; layer++) {
        for (size_t index = 0; index < pass->group_counts[layer]; index++)
            veda_group_free(&pass->groups[layer][index]);
        free(pass->groups[layer]);
    }
    free(pass->groups);
    free(pass->group_counts);
    for (size_t index = 0; index < pass->shape_count; index++)
        veda_shape_free(&pass->shapes[index]);
    free(pass->shapes);
    h3_veda_plan_choice_free(&pass->choice);
    h3_gpu_tensor_free(pass->query_weights);
    h3_gpu_tensor_free(pass->key_weights);
    h3_gpu_tensor_free(pass->query_scales);
    h3_gpu_tensor_free(pass->key_scales);
    h3_gpu_tensor_free(pass->copy_query);
    h3_gpu_tensor_free(pass->copy_key);
    h3_gpu_tensor_free(pass->copy_value);
    h3_gpu_tensor_free(pass->attended);
    h3_gpu_tensor_free(pass->pooled_queries);
    h3_gpu_tensor_free(pass->pooled_keys);
    h3_gpu_tensor_free(pass->projected_queries);
    h3_gpu_tensor_free(pass->projected_keys);
    h3_gpu_tensor_free(pass->routes);
    h3_gpu_tensor_free(pass->counts);
    h3_gpu_tensor_free(pass->kept);
    free(pass);
}

int h3_veda_gpu_pass_read_kept(h3_veda_gpu_pass *opaque, uint32_t *kept) {
    if (!opaque || !kept) return 0;
    *kept = *(uint32_t *)TENSOR(opaque->kept).buffer.contents;
    return 1;
}

int h3_veda_gpu_pass_read_kept_slots(h3_veda_gpu_pass *opaque,
                                     uint32_t *kept, uint64_t *possible) {
    if (!h3_veda_gpu_pass_read_kept(opaque, kept)) return 0;
    if (possible) *possible = opaque->possible;
    return 1;
}

const char *h3_veda_gpu_pass_plan_name(const h3_veda_gpu_pass *pass) {
    return pass ? pass->choice.plan.name : NULL;
}

int h3_veda_gpu_pass_plan_exact(const h3_veda_gpu_pass *pass) {
    return pass ? pass->choice.exact : 0;
}

int h3_veda_gpu_pass_uses_mpp(const h3_veda_gpu_pass *pass) {
    return pass ? pass->mpp : 0;
}

void h3_veda_gpu_pass_plan_grid(const h3_veda_gpu_pass *pass,
                                uint32_t grid[3]) {
    if (pass && grid) memcpy(grid, pass->choice.plan.grid, sizeof(grid[0]) * 3);
}

/* Debug: copy the route counts of the last attend to the host. */
int h3_veda_gpu_pass_debug_counts(h3_veda_gpu_pass *opaque,
                                  uint32_t *counts, size_t count) {
    if (!opaque || !counts) return 0;
    size_t have = TENSOR(opaque->counts).elements;
    if (count > have) count = have;
    memcpy(counts, TENSOR(opaque->counts).buffer.contents,
           count * sizeof(uint32_t));
    return (int)count;
}

void h3_veda_gpu_pass_reset_kept(h3_veda_gpu_pass *opaque) {
    if (!opaque) return;
    memset(TENSOR(opaque->kept).buffer.contents, 0, sizeof(uint32_t));
}

typedef struct {
    uint32_t rows, heads, members, input_offset, output_offset, type,
        output_type;
} veda_gather_params;

typedef struct {
    uint32_t rows, heads, members, type;
} veda_scatter_params;

typedef struct {
    uint32_t video, members, half;
} veda_pool_params;

typedef struct {
    uint32_t video, members, layer, heads;
} veda_project_params;

typedef struct {
    uint32_t tiles, video, reference;
    uint32_t scale_bits;
} veda_select_params;

typedef struct {
    uint32_t tiles, heads;
    uint32_t scale_log2_bits;
} veda_attention_params;

int h3_veda_gpu_pass_attend(h3_veda_gpu_pass *opaque, h3_gpu *gpu_opaque,
                            h3_gpu_tensor *output,
                            const h3_gpu_tensor *query,
                            const h3_gpu_tensor *key,
                            const h3_gpu_tensor *value, uint32_t rows,
                            uint32_t heads, uint32_t layer) {
    h3_veda_gpu_pass *pass = opaque;
    H3GPU *gpu = GPU(gpu_opaque);
    if (!pass || !gpu) return 0;
    size_t elements = (size_t)rows * heads * 128;
    if (!h3_gpu_require_elements(gpu, output, elements, @"Veda output") ||
        !h3_gpu_require_elements(gpu, query, elements, @"Veda query") ||
        !h3_gpu_require_elements(gpu, key, elements, @"Veda key") ||
        !h3_gpu_require_elements(gpu, value, elements, @"Veda value")) {
        return 0;
    }
    if (rows != pass->rows || heads != pass->heads || layer >= pass->layers) {
        h3_gpu_set_error(gpu, @"Veda inputs do not match its sequence");
        return 0;
    }
    /* The gather and scatter kernels convert between the tensor's dtype
     * (0 FP32, 1 FP16, 2 BF16) and the FP32 the kernels run in. */
    uint32_t input_type, output_type;
    switch (TENSOR(query).dtype) {
        case H3_GPU_F32: input_type = 0; break;
        case H3_GPU_F16: input_type = 1; break;
        case H3_GPU_BF16: input_type = 2; break;
        default:
            h3_gpu_set_error(gpu, @"Veda attention takes FP32, FP16 or BF16");
            return 0;
    }
    if (TENSOR(key).dtype != TENSOR(query).dtype ||
        TENSOR(value).dtype != TENSOR(query).dtype) {
        h3_gpu_set_error(gpu, @"Veda query, key and value must share a dtype");
        return 0;
    }
    switch (TENSOR(output).dtype) {
        case H3_GPU_F32: output_type = 0; break;
        case H3_GPU_F16: output_type = 1; break;
        case H3_GPU_BF16: output_type = 2; break;
        default:
            h3_gpu_set_error(gpu, @"Veda attention outputs FP32, FP16 or BF16");
            return 0;
    }
    const float scale = 1.0f / sqrtf(128.0f);
    const float scale_log2 = scale * 1.4426950408889634f;
    uint32_t scale_bits, scale_log2_bits;
    memcpy(&scale_bits, &scale, sizeof(scale_bits));
    memcpy(&scale_log2_bits, &scale_log2, sizeof(scale_log2_bits));
    for (size_t index = 0; index < pass->group_counts[layer]; index++) {
        const veda_group *group = &pass->groups[layer][index];
        const veda_shape *shape = &pass->shapes[group->shape];
        const uint32_t members = group->members;
        /* Each video query tile of 128 can keep at most the video tiles. */
        pass->possible += (uint64_t)members * shape->video_tiles *
                          shape->video_tiles;
        veda_gather_params gather = {rows, heads, members, 0, 0, input_type,
                                     pass->mpp ? 1u : 0u};
        veda_scatter_params scatter = {rows, heads, members, output_type};
        veda_pool_params pool = {(uint32_t)shape->video_tiles, members, 0};
        veda_project_params project = {
            (uint32_t)shape->video_tiles, members, layer, heads};
        veda_select_params select = {
            (uint32_t)shape->tiles, (uint32_t)shape->video_tiles,
            (uint32_t)shape->reference_tiles, scale_bits};
        veda_attention_params attention = {
            (uint32_t)(2 * shape->tiles), members, scale_log2_bits};
        uint32_t gather_threads =
            (uint32_t)(rows * (size_t)members * 128);
        if (!h3_gpu_dispatch_1d(gpu, @"h3_veda_gather", gather_threads,
                                ^(id<MTLComputeCommandEncoder> encoder) {
                                    [encoder setBuffer:TENSOR(query).buffer
                                                offset:0 atIndex:0];
                                    [encoder
                                        setBuffer:TENSOR(pass->copy_query)
                                            .buffer offset:0 atIndex:1];
                                    [encoder
                                        setBuffer:TENSOR(shape->order).buffer
                                            offset:0 atIndex:2];
                                    [encoder
                                        setBuffer:TENSOR(group->heads).buffer
                                            offset:0 atIndex:3];
                                    [encoder setBytes:&gather
                                              length:sizeof(gather)
                                              atIndex:4];
                                }) ||
            !h3_gpu_dispatch_1d(gpu, @"h3_veda_gather", gather_threads,
                                ^(id<MTLComputeCommandEncoder> encoder) {
                                    [encoder setBuffer:TENSOR(key).buffer
                                                offset:0 atIndex:0];
                                    [encoder
                                        setBuffer:TENSOR(pass->copy_key)
                                            .buffer offset:0 atIndex:1];
                                    [encoder
                                        setBuffer:TENSOR(shape->order).buffer
                                            offset:0 atIndex:2];
                                    [encoder
                                        setBuffer:TENSOR(group->heads).buffer
                                            offset:0 atIndex:3];
                                    [encoder setBytes:&gather
                                              length:sizeof(gather)
                                              atIndex:4];
                                }) ||
            !h3_gpu_dispatch_1d(gpu, @"h3_veda_gather", gather_threads,
                                ^(id<MTLComputeCommandEncoder> encoder) {
                                    [encoder setBuffer:TENSOR(value).buffer
                                                offset:0 atIndex:0];
                                    [encoder
                                        setBuffer:TENSOR(pass->copy_value)
                                            .buffer offset:0 atIndex:1];
                                    [encoder
                                        setBuffer:TENSOR(shape->order).buffer
                                            offset:0 atIndex:2];
                                    [encoder
                                        setBuffer:TENSOR(group->heads).buffer
                                            offset:0 atIndex:3];
                                    [encoder setBytes:&gather
                                              length:sizeof(gather)
                                              atIndex:4];
                                }) ||
            !h3_gpu_dispatch_custom(
                gpu, @"h3_veda_pool",
                /* dispatchThreads counts threads: 256 per threadgroup. */
                MTLSizeMake((NSUInteger)(shape->video_tiles *
                                         ((members + 1) / 2) * 256), 1, 1),
                MTLSizeMake(256, 1, 1),
                ^(id<MTLComputeCommandEncoder> encoder) {
                    [encoder setBuffer:TENSOR(pass->copy_query).buffer
                                offset:0 atIndex:0];
                    [encoder setBuffer:TENSOR(pass->copy_key).buffer
                                offset:0 atIndex:1];
                    [encoder setBuffer:TENSOR(shape->starts).buffer
                                offset:0 atIndex:2];
                    [encoder setBuffer:TENSOR(shape->lengths).buffer
                                offset:0 atIndex:3];
                    [encoder setBuffer:TENSOR(pass->pooled_queries).buffer
                                offset:0 atIndex:4];
                    [encoder setBuffer:TENSOR(pass->pooled_keys).buffer
                                offset:0 atIndex:5];
                    [encoder setBytes:&pool length:sizeof(pool) atIndex:6];
                }) ||
            !h3_gpu_dispatch_custom(
                gpu, @"h3_veda_project",
                MTLSizeMake((NSUInteger)(members *
                                         ((shape->video_tiles + 7) / 8) *
                                         256), 1, 1),
                MTLSizeMake(256, 1, 1),
                ^(id<MTLComputeCommandEncoder> encoder) {
                    [encoder
                        setBuffer:TENSOR(pass->pooled_queries).buffer
                            offset:0 atIndex:0];
                    [encoder setBuffer:TENSOR(pass->query_weights).buffer
                                offset:0 atIndex:1];
                    [encoder setBuffer:TENSOR(pass->query_scales).buffer
                                offset:0 atIndex:2];
                    [encoder setBuffer:TENSOR(group->heads).buffer
                                offset:0 atIndex:3];
                    [encoder
                        setBuffer:TENSOR(pass->projected_queries).buffer
                            offset:0 atIndex:4];
                    [encoder setBytes:&project length:sizeof(project)
                                atIndex:5];
                }) ||
            !h3_gpu_dispatch_custom(
                gpu, @"h3_veda_project",
                MTLSizeMake((NSUInteger)(members *
                                         ((shape->video_tiles + 7) / 8) *
                                         256), 1, 1),
                MTLSizeMake(256, 1, 1),
                ^(id<MTLComputeCommandEncoder> encoder) {
                    [encoder
                        setBuffer:TENSOR(pass->pooled_keys).buffer
                            offset:0 atIndex:0];
                    [encoder setBuffer:TENSOR(pass->key_weights).buffer
                                offset:0 atIndex:1];
                    [encoder setBuffer:TENSOR(pass->key_scales).buffer
                                offset:0 atIndex:2];
                    [encoder setBuffer:TENSOR(group->heads).buffer
                                offset:0 atIndex:3];
                    [encoder
                        setBuffer:TENSOR(pass->projected_keys).buffer
                            offset:0 atIndex:4];
                    [encoder setBytes:&project length:sizeof(project)
                                atIndex:5];
                }) ||
            !h3_gpu_dispatch_custom(
                gpu, @"h3_veda_select",
                MTLSizeMake((NSUInteger)(shape->tiles * members * 256), 1, 1),
                MTLSizeMake(256, 1, 1),
                ^(id<MTLComputeCommandEncoder> encoder) {
                    [encoder
                        setBuffer:TENSOR(pass->projected_queries).buffer
                            offset:0 atIndex:0];
                    [encoder
                        setBuffer:TENSOR(pass->projected_keys).buffer
                            offset:0 atIndex:1];
                    [encoder setBuffer:TENSOR(shape->lengths).buffer
                                offset:0 atIndex:2];
                    [encoder setBuffer:TENSOR(shape->allowed).buffer
                                offset:0 atIndex:3];
                    [encoder setBuffer:TENSOR(pass->routes).buffer
                                offset:0 atIndex:4];
                    [encoder setBuffer:TENSOR(pass->counts).buffer
                                offset:0 atIndex:5];
                    [encoder setBuffer:TENSOR(pass->kept).buffer
                                offset:0 atIndex:6];
                    [encoder setBytes:&select length:sizeof(select)
                                atIndex:7];
                }) ||
            !(pass->mpp
                  ? h3_gpu_dispatch_custom(
                        gpu, @"h3_attention_sparse_128_mpp",
                        MTLSizeMake(
                            (NSUInteger)(2 * shape->tiles * members * 128),
                            1, 1),
                        MTLSizeMake(128, 1, 1),
                        ^(id<MTLComputeCommandEncoder> encoder) {
                            [encoder setBuffer:TENSOR(pass->copy_query).buffer
                                        offset:0 atIndex:0];
                            [encoder setBuffer:TENSOR(pass->copy_key).buffer
                                        offset:0 atIndex:1];
                            [encoder setBuffer:TENSOR(pass->copy_value)
                                        .buffer offset:0 atIndex:2];
                            [encoder setBuffer:TENSOR(pass->attended).buffer
                                        offset:0 atIndex:3];
                            [encoder setBuffer:TENSOR(shape->small_starts)
                                        .buffer offset:0 atIndex:4];
                            [encoder setBuffer:TENSOR(shape->small_lengths)
                                        .buffer offset:0 atIndex:5];
                            [encoder
                                setBuffer:TENSOR(pass->routes).buffer
                                    offset:0 atIndex:6];
                            [encoder
                                setBuffer:TENSOR(pass->counts).buffer
                                    offset:0 atIndex:7];
                            [encoder setBytes:&attention
                                        length:sizeof(attention)
                                        atIndex:8];
                        })
                  : h3_gpu_dispatch_custom(
                        gpu, @"h3_attention_sparse_128",
                        MTLSizeMake(
                            (NSUInteger)(2 * shape->tiles * members * 8 *
                                         256),
                            1, 1),
                        MTLSizeMake(256, 1, 1),
                        ^(id<MTLComputeCommandEncoder> encoder) {
                            [encoder setBuffer:TENSOR(pass->copy_query).buffer
                                        offset:0 atIndex:0];
                            [encoder setBuffer:TENSOR(pass->copy_key).buffer
                                        offset:0 atIndex:1];
                            [encoder setBuffer:TENSOR(pass->copy_value)
                                        .buffer offset:0 atIndex:2];
                            [encoder setBuffer:TENSOR(pass->attended).buffer
                                        offset:0 atIndex:3];
                            [encoder setBuffer:TENSOR(shape->small_starts)
                                        .buffer offset:0 atIndex:4];
                            [encoder setBuffer:TENSOR(shape->small_lengths)
                                        .buffer offset:0 atIndex:5];
                            [encoder
                                setBuffer:TENSOR(pass->routes).buffer
                                    offset:0 atIndex:6];
                            [encoder
                                setBuffer:TENSOR(pass->counts).buffer
                                    offset:0 atIndex:7];
                            [encoder setBytes:&attention
                                        length:sizeof(attention)
                                        atIndex:8];
                        })) ||
            !h3_gpu_dispatch_1d(gpu, @"h3_veda_scatter",
                                (uint32_t)(rows * (size_t)members * 128),
                                ^(id<MTLComputeCommandEncoder> encoder) {
                                    [encoder setBuffer:TENSOR(pass->attended)
                                            .buffer offset:0 atIndex:0];
                                    [encoder setBuffer:TENSOR(output).buffer
                                                offset:0 atIndex:1];
                                    [encoder
                                        setBuffer:TENSOR(shape->order).buffer
                                            offset:0 atIndex:2];
                                    [encoder
                                        setBuffer:TENSOR(group->heads).buffer
                                            offset:0 atIndex:3];
                                    [encoder setBytes:&scatter
                                              length:sizeof(scatter)
                                              atIndex:4];
                                })) {
            return 0;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------ */
/* Sol-Attn block-sparse attention                                     */

struct h3_sol_gpu_pass {
    H3GPU *gpu;
    size_t rows;
    size_t tiles;
    uint32_t heads;
    float tau;
    h3_sol_plan plan;
    h3_gpu_tensor *starts, *lengths;
    h3_gpu_tensor *pooled_queries, *pooled_keys, *pooled_values;
    h3_gpu_tensor *key_mean, *key_variance;
    h3_gpu_tensor *routes, *counts, *tails, *routed;
    uint64_t slots; /* (head, query block, key block) slots the routes
                     * covered, accumulated per attend on the host. */
};

typedef struct {
    uint32_t tiles, heads, type;
} sol_pool_params;

typedef struct {
    uint32_t tiles, heads;
} sol_center_params;

typedef struct {
    uint32_t tiles, heads, tau_bits, scale_log2_bits, key_sink_start,
        key_sink_end, query_sink_start, query_sink_end;
} sol_route_params;

typedef struct {
    uint32_t tiles, heads, scale_log2_bits, type, output_type;
} sol_attention_params;

h3_sol_gpu_pass *h3_sol_gpu_pass_create(h3_gpu *opaque,
                                        const h3_layout *layout, float tau,
                                        uint32_t heads, char *error,
                                        size_t error_size) {
    H3GPU *gpu = GPU(opaque);
    if (error && error_size) error[0] = '\0';
    if (!gpu || !layout || !heads || !(tau > 0.0f) || !isfinite(tau)) {
        if (error && error_size)
            snprintf(error, error_size, "no Sol-Attn GPU context");
        return NULL;
    }
    h3_sol_gpu_pass *pass = calloc(1, sizeof(*pass));
    if (!pass) {
        if (error && error_size) snprintf(error, error_size, "out of memory");
        return NULL;
    }
    pass->gpu = gpu;
    pass->heads = heads;
    pass->tau = tau;
    char detail[256];
    if (!h3_sol_plan_build(layout, &pass->plan, detail, sizeof(detail))) {
        if (error && error_size) snprintf(error, error_size, "%s", detail);
        free(pass);
        return NULL;
    }
    pass->rows = pass->plan.tokens;
    pass->tiles = pass->plan.blocks;
    uint32_t *starts = malloc(pass->tiles * sizeof(*starts));
    uint32_t *lengths = malloc(pass->tiles * sizeof(*lengths));
    if (!starts || !lengths) goto oom;
    for (size_t block = 0; block < pass->tiles; block++) {
        starts[block] = (uint32_t)pass->plan.starts[block];
        lengths[block] = (uint32_t)pass->plan.lengths[block];
    }
    pass->starts = veda_upload_u32(gpu, starts, pass->tiles);
    pass->lengths = veda_upload_u32(gpu, lengths, pass->tiles);
    free(starts);
    free(lengths);
    size_t pooled = (size_t)heads * pass->tiles * 128;
    pass->pooled_queries = h3_gpu_tensor_new(opaque, pooled, H3_GPU_F32);
    pass->pooled_keys = h3_gpu_tensor_new(opaque, pooled, H3_GPU_F32);
    pass->pooled_values = h3_gpu_tensor_new(opaque, pooled, H3_GPU_F32);
    pass->key_mean =
        h3_gpu_tensor_new(opaque, (size_t)heads * 128, H3_GPU_F32);
    pass->key_variance =
        h3_gpu_tensor_new(opaque, (size_t)heads * 128, H3_GPU_F32);
    /* The routes are ushorts the kernel writes over a byte-typed buffer. */
    pass->routes = h3_gpu_tensor_new(opaque,
                                     (size_t)heads * pass->tiles *
                                         pass->tiles * 2,
                                     H3_GPU_I8);
    pass->counts =
        h3_gpu_tensor_new(opaque, (size_t)heads * pass->tiles, H3_GPU_U32);
    pass->tails =
        h3_gpu_tensor_new(opaque, (size_t)heads * pass->tiles * 130,
                          H3_GPU_F32);
    /* One u32 counter per head; the host sums them. */
    pass->routed = h3_gpu_tensor_new(opaque, heads, H3_GPU_U32);
    if (!pass->starts || !pass->lengths || !pass->pooled_queries ||
        !pass->pooled_keys || !pass->pooled_values || !pass->key_mean ||
        !pass->key_variance || !pass->routes || !pass->counts ||
        !pass->tails || !pass->routed) {
        h3_gpu_set_error(gpu, @"cannot allocate Sol-Attn scratch");
        goto fail;
    }
    h3_gpu_zero(opaque, pass->routed, heads, sizeof(uint32_t));
    return pass;

oom:
    h3_gpu_set_error(gpu, @"out of memory building the Sol-Attn pass");
fail:
    h3_sol_gpu_pass_free(pass);
    if (error && error_size && !error[0]) {
        const char *message = gpu.lastError.UTF8String;
        snprintf(error, error_size, "%s", message ? message
                                                  : "Sol-Attn pass failed");
    }
    return NULL;
}

void h3_sol_gpu_pass_free(h3_sol_gpu_pass *opaque) {
    if (!opaque) return;
    h3_sol_gpu_pass *pass = (h3_sol_gpu_pass *)opaque;
    h3_sol_plan_free(&pass->plan);
    h3_gpu_tensor_free(pass->starts);
    h3_gpu_tensor_free(pass->lengths);
    h3_gpu_tensor_free(pass->pooled_queries);
    h3_gpu_tensor_free(pass->pooled_keys);
    h3_gpu_tensor_free(pass->pooled_values);
    h3_gpu_tensor_free(pass->key_mean);
    h3_gpu_tensor_free(pass->key_variance);
    h3_gpu_tensor_free(pass->routes);
    h3_gpu_tensor_free(pass->counts);
    h3_gpu_tensor_free(pass->tails);
    h3_gpu_tensor_free(pass->routed);
    free(pass);
}

int h3_sol_gpu_pass_attend(h3_sol_gpu_pass *opaque, h3_gpu *gpu_opaque,
                           h3_gpu_tensor *output,
                           const h3_gpu_tensor *query,
                           const h3_gpu_tensor *key,
                           const h3_gpu_tensor *value, uint32_t rows,
                           uint32_t heads) {
    h3_sol_gpu_pass *pass = opaque;
    H3GPU *gpu = GPU(gpu_opaque);
    if (!pass || !gpu) return 0;
    size_t elements = (size_t)rows * heads * 128;
    if (!h3_gpu_require_elements(gpu, output, elements, @"Sol output") ||
        !h3_gpu_require_elements(gpu, query, elements, @"Sol query") ||
        !h3_gpu_require_elements(gpu, key, elements, @"Sol key") ||
        !h3_gpu_require_elements(gpu, value, elements, @"Sol value")) {
        return 0;
    }
    if (rows != pass->rows || heads != pass->heads) {
        h3_gpu_set_error(gpu, @"Sol inputs do not match its sequence");
        return 0;
    }
    uint32_t input_type, output_type;
    switch (TENSOR(query).dtype) {
        case H3_GPU_F32: input_type = 0; break;
        case H3_GPU_F16: input_type = 1; break;
        case H3_GPU_BF16: input_type = 2; break;
        default:
            h3_gpu_set_error(gpu, @"Sol attention takes FP32, FP16 or BF16");
            return 0;
    }
    if (TENSOR(key).dtype != TENSOR(query).dtype ||
        TENSOR(value).dtype != TENSOR(query).dtype) {
        h3_gpu_set_error(gpu, @"Sol query, key and value must share a dtype");
        return 0;
    }
    switch (TENSOR(output).dtype) {
        case H3_GPU_F32: output_type = 0; break;
        case H3_GPU_F16: output_type = 1; break;
        case H3_GPU_BF16: output_type = 2; break;
        default:
            h3_gpu_set_error(gpu, @"Sol attention outputs FP32, FP16 or BF16");
            return 0;
    }
    const float scale = 1.0f / sqrtf(128.0f);
    const float scale_log2 = scale * 1.4426950408889634f;
    uint32_t tau_bits, scale_log2_bits;
    memcpy(&tau_bits, &pass->tau, sizeof(tau_bits));
    memcpy(&scale_log2_bits, &scale_log2, sizeof(scale_log2_bits));
    const uint32_t tiles = (uint32_t)pass->tiles;
    sol_pool_params pool = {tiles, heads, input_type};
    sol_center_params center = {tiles, heads};
    sol_route_params route = {
        tiles, heads, tau_bits, scale_log2_bits,
        (uint32_t)pass->plan.sinks.key_start,
        (uint32_t)pass->plan.sinks.key_stop,
        (uint32_t)pass->plan.sinks.query_start,
        (uint32_t)pass->plan.sinks.query_stop};
    sol_attention_params attention = {tiles, heads, scale_log2_bits,
                                      input_type, output_type};
    /* dispatchThreads counts threads: 256 per threadgroup. */
    if (!h3_gpu_dispatch_custom(
            gpu, @"h3_sol_pool",
            MTLSizeMake((NSUInteger)(tiles * ((heads + 1) / 2) * 256), 1, 1),
            MTLSizeMake(256, 1, 1),
            ^(id<MTLComputeCommandEncoder> encoder) {
                [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:0];
                [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:1];
                [encoder setBuffer:TENSOR(value).buffer offset:0 atIndex:2];
                [encoder setBuffer:TENSOR(pass->starts).buffer offset:0
                                               atIndex:3];
                [encoder setBuffer:TENSOR(pass->lengths).buffer offset:0
                                               atIndex:4];
                [encoder setBuffer:TENSOR(pass->pooled_queries).buffer
                             offset:0 atIndex:5];
                [encoder setBuffer:TENSOR(pass->pooled_keys).buffer
                             offset:0 atIndex:6];
                [encoder setBuffer:TENSOR(pass->pooled_values).buffer
                             offset:0 atIndex:7];
                [encoder setBytes:&pool length:sizeof(pool) atIndex:8];
            }) ||
        !h3_gpu_dispatch_custom(
            gpu, @"h3_sol_center_keys",
            MTLSizeMake((NSUInteger)(((heads + 1) / 2) * 256), 1, 1),
            MTLSizeMake(256, 1, 1),
            ^(id<MTLComputeCommandEncoder> encoder) {
                [encoder setBuffer:TENSOR(pass->pooled_keys).buffer
                             offset:0 atIndex:0];
                [encoder setBuffer:TENSOR(pass->key_mean).buffer offset:0
                                               atIndex:1];
                [encoder setBuffer:TENSOR(pass->key_variance).buffer
                             offset:0 atIndex:2];
                [encoder setBytes:&center length:sizeof(center) atIndex:3];
            }) ||
        !h3_gpu_dispatch_custom(
            gpu, @"h3_sol_route",
            MTLSizeMake((NSUInteger)(tiles * heads * 256), 1, 1),
            MTLSizeMake(256, 1, 1),
            ^(id<MTLComputeCommandEncoder> encoder) {
                [encoder setBuffer:TENSOR(pass->pooled_queries).buffer
                             offset:0 atIndex:0];
                [encoder setBuffer:TENSOR(pass->pooled_keys).buffer
                             offset:0 atIndex:1];
                [encoder setBuffer:TENSOR(pass->pooled_values).buffer
                             offset:0 atIndex:2];
                [encoder setBuffer:TENSOR(pass->key_variance).buffer
                             offset:0 atIndex:3];
                [encoder setBuffer:TENSOR(pass->lengths).buffer offset:0
                                               atIndex:4];
                [encoder setBuffer:TENSOR(pass->routes).buffer offset:0
                                               atIndex:5];
                [encoder setBuffer:TENSOR(pass->counts).buffer offset:0
                                               atIndex:6];
                [encoder setBuffer:TENSOR(pass->tails).buffer offset:0
                                               atIndex:7];
                [encoder setBuffer:TENSOR(pass->routed).buffer offset:0
                                               atIndex:8];
                [encoder setBytes:&route length:sizeof(route) atIndex:9];
            }) ||
        !h3_gpu_dispatch_custom(
            gpu, @"h3_sol_attention",
            MTLSizeMake((NSUInteger)(tiles * heads * 8 * 256), 1, 1),
            MTLSizeMake(256, 1, 1),
            ^(id<MTLComputeCommandEncoder> encoder) {
                [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:0];
                [encoder setBuffer:TENSOR(key).buffer offset:0 atIndex:1];
                [encoder setBuffer:TENSOR(value).buffer offset:0 atIndex:2];
                [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
                [encoder setBuffer:TENSOR(pass->starts).buffer offset:0
                                               atIndex:4];
                [encoder setBuffer:TENSOR(pass->lengths).buffer offset:0
                                               atIndex:5];
                [encoder setBuffer:TENSOR(pass->routes).buffer offset:0
                                               atIndex:6];
                [encoder setBuffer:TENSOR(pass->counts).buffer offset:0
                                               atIndex:7];
                [encoder setBuffer:TENSOR(pass->tails).buffer offset:0
                                               atIndex:8];
                [encoder setBuffer:TENSOR(pass->key_mean).buffer offset:0
                                               atIndex:9];
                [encoder setBytes:&attention length:sizeof(attention)
                                              atIndex:10];
            })) {
        return 0;
    }
    pass->slots += (uint64_t)heads * pass->tiles * pass->tiles;
    return 1;
}

int h3_sol_gpu_pass_read_routed(h3_sol_gpu_pass *opaque, uint64_t *routed,
                                uint64_t *slots) {
    if (!opaque || !routed || !slots) return 0;
    const uint32_t *counts = TENSOR(opaque->routed).buffer.contents;
    uint64_t total = 0;
    for (uint32_t head = 0; head < opaque->heads; head++)
        total += counts[head];
    *routed = total;
    *slots = opaque->slots;
    return 1;
}

void h3_sol_gpu_pass_reset(h3_sol_gpu_pass *opaque) {
    if (!opaque) return;
    memset(TENSOR(opaque->routed).buffer.contents, 0,
           (size_t)opaque->heads * sizeof(uint32_t));
    opaque->slots = 0;
}

float h3_sol_gpu_pass_tau(const h3_sol_gpu_pass *opaque) {
    return opaque ? opaque->tau : 0.0f;
}
