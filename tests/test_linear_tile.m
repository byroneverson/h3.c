// Kernel-level test for the register-streaming simdgroup MMA linear
// tiles in h3_shaders.metal: h3_linear_m32n256_f16 / h3_linear_m64n128_f16
// and their bf16-emu twins h3_linear_m32n256_bf16_emu /
// h3_linear_m64n128_bf16_emu (bf16 widened to f32; Apple7 has no
// bf16 matrix unit — see the shader header naming rule), plus the
// f32 twins h3_linear_m32n256_f32 / h3_linear_m64n128_f32
// (K7 increment 9).
//
// The production shader is compiled with a forced H3_GPU_FAMILY=8 macro
// — the kernel code is family-agnostic and the macro only selects what
// compiles — so all six tiles are verified on any machine, including
// ones where the host dispatch (family 7-9 for both dtypes) would
// never fire. This is the piece tests/test_mma_linear.c cannot do
// off-gate: it checks the kernels themselves, not the dispatch.
//
// All values are exact in the element dtype (small integer multiples of
// powers of two), so every product and partial sum is exact in fp32
// regardless of accumulation order; the CPU reference rounds to the
// output dtype with the same round-to-nearest-even the shader uses, so
// the kernel output must match it to within a hair. Grid geometry
// mirrors h3_gpu_linear: threadgroups (ceil(rows/tile_m),
// ceil(N/tile_n)), 256 threads (8 simdgroups). The tail shapes cover
// the K7 increment 8 universal contract: row tails (zero-padded input
// buffer, mirroring the host pad-scratch capacity) and N % tile_n
// remainders (clamped weight rows + store guard); K stays a multiple
// of 32, the kernels' block layout. No fixture needed — runs
// unconditionally under make test.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Layout-identical to the shader's linear_args.
typedef struct {
    uint32_t rows;
    uint32_t input_dim;
    uint32_t output_dim;
    uint32_t has_bias;
} linear_args_t;

static void fail(const char *message) {
    fprintf(stderr, "FAIL tests/test_linear_tile.m: %s\n", message);
    exit(1);
}

static void require(int condition, const char *message) {
    if (!condition) fail(message);
}

// Exact-value fill patterns (same scheme as tests/test_mma_linear.c).
static float pattern_input(size_t r, size_t c) {
    return (float)(((int)((r * 7 + c * 3) % 17)) - 8) * 0.0625f;
}

static float pattern_weight(size_t c, size_t k) {
    return (float)(((int)((c * 5 + k * 11) % 13)) - 6) * 0.03125f;
}

static float pattern_bias(size_t c) {
    return (float)(((int)((c * 3) % 7)) - 3) * 0.0625f;
}

static uint16_t f32_to_f16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exponent = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mantissa = bits & 0x7fffffu;
    if (exponent >= 31) return (uint16_t)(sign | 0x7c00u);
    if (exponent <= 0) {
        if (exponent < -10) return (uint16_t)sign;
        mantissa |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exponent);
        const uint32_t odd = (mantissa >> shift) & 1u;
        mantissa = (mantissa >> shift) + odd;
        return (uint16_t)(sign | mantissa);
    }
    const uint32_t lsb = (mantissa >> 13) & 1u;
    const uint32_t rounded = (mantissa + 0x0fffu + lsb) >> 13;
    if (rounded == 0x400u)
        return (uint16_t)(sign | ((uint32_t)(exponent + 1) << 10));
    return (uint16_t)(sign | ((uint32_t)exponent << 10) | rounded);
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exponent = (h >> 10) & 0x1fu;
    const uint32_t mantissa = h & 0x3ffu;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            uint32_t m = mantissa, s = 0;
            while (m > 1u) { m >>= 1; s++; }
            bits = sign | ((103u + s) << 23) |
                   ((mantissa - (1u << s)) << (23 - s));
        }
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

// bf16 helpers: the same RNE rounding the shader's h3_f32_to_bf16 uses.
static uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

typedef struct {
    const char *fn;
    uint32_t tile_m;
    uint32_t tile_n;
    int bf16;
} tile_t;

// One tile at one shape vs the CPU fp32 reference (bias on). Values are
// exact in the dtype, so the match must be within a hair of zero.
static void check_tile(id<MTLDevice> device, id<MTLLibrary> library,
                       const tile_t *tile, uint32_t rows, uint32_t k,
                       uint32_t n) {
    NSError *error = nil;
    id<MTLComputePipelineState> pipeline =
        [device newComputePipelineStateWithFunction:
                  [library newFunctionWithName:
                      [NSString stringWithUTF8String:tile->fn]]
                                             error:&error];
    if (!pipeline) {
        const char *detail = error.localizedDescription.UTF8String;
        fprintf(stderr, "FAIL tests/test_linear_tile.m: %s: %s\n", tile->fn,
                detail ? detail : "pipeline creation failed");
        exit(1);
    }

    // Row-tail contract (mirrors h3_gpu_linear's pad-scratch): the
    // kernels read input rows up to align64(rows), so the input
    // buffer carries zeroed padding to that capacity. The tail rows'
    // outputs die in the store guard; the zeros keep the run
    // deterministic.
    const uint32_t in_rows = (rows + 63u) & ~63u;
    uint16_t *input = calloc((size_t)in_rows * k, sizeof(*input));
    uint16_t *weight = malloc((size_t)n * k * sizeof(*weight));
    uint16_t *bias = malloc((size_t)n * sizeof(*bias));
    uint16_t *reference = malloc((size_t)rows * n * sizeof(*reference));
    require(input && weight && bias && reference, "host allocation failed");
    for (size_t r = 0; r < rows; r++)
        for (size_t c = 0; c < k; c++)
            input[r * k + c] = tile->bf16 ? f32_to_bf16(pattern_input(r, c))
                                          : f32_to_f16(pattern_input(r, c));
    for (size_t c = 0; c < n; c++)
        for (size_t k2 = 0; k2 < k; k2++)
            weight[c * k + k2] =
                tile->bf16 ? f32_to_bf16(pattern_weight(c, k2))
                           : f32_to_f16(pattern_weight(c, k2));
    for (size_t c = 0; c < n; c++)
        bias[c] = tile->bf16 ? f32_to_bf16(pattern_bias(c))
                             : f32_to_f16(pattern_bias(c));
    for (size_t r = 0; r < rows; r++)
        for (size_t c = 0; c < n; c++) {
            float sum = tile->bf16 ? bf16_to_f32(bias[c]) : f16_to_f32(bias[c]);
            for (size_t k2 = 0; k2 < k; k2++) {
                const float a = tile->bf16 ? bf16_to_f32(input[r * k + k2])
                                           : f16_to_f32(input[r * k + k2]);
                const float b = tile->bf16 ? bf16_to_f32(weight[c * k + k2])
                                           : f16_to_f32(weight[c * k + k2]);
                sum += a * b;
            }
            reference[r * n + c] =
                tile->bf16 ? f32_to_bf16(sum) : f32_to_f16(sum);
        }

    id<MTLBuffer> input_buffer =
        [device newBufferWithBytes:input length:(size_t)in_rows * k * 2
                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> weight_buffer =
        [device newBufferWithBytes:weight length:(size_t)n * k * 2
                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> bias_buffer =
        [device newBufferWithBytes:bias length:(size_t)n * 2
                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> output_buffer =
        [device newBufferWithLength:(size_t)rows * n * 2
                            options:MTLResourceStorageModeShared];
    require(input_buffer && weight_buffer && bias_buffer && output_buffer,
            "buffer allocation failed");
    linear_args_t args = {rows, k, n, 1};
    id<MTLCommandQueue> queue = [device newCommandQueue];
    require(queue != nil, "command queue");
    __block MTLCommandBufferStatus status = MTLCommandBufferStatusError;
    @autoreleasepool {
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:input_buffer offset:0 atIndex:0];
        [encoder setBuffer:weight_buffer offset:0 atIndex:1];
        [encoder setBuffer:bias_buffer offset:0 atIndex:2];
        [encoder setBuffer:output_buffer offset:0 atIndex:3];
        [encoder setBytes:&args length:sizeof(args) atIndex:4];
        [encoder dispatchThreadgroups:
            MTLSizeMake((rows + tile->tile_m - 1) / tile->tile_m,
                        (n + tile->tile_n - 1) / tile->tile_n, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        status = command.status;
    }
    require(status == MTLCommandBufferStatusCompleted,
            "command buffer failed");

    const uint16_t *got = (const uint16_t *)[output_buffer contents];
    double worst = 0.0;
    for (size_t i = 0; i < (size_t)rows * n; i++) {
        const double delta = fabs((double)(tile->bf16
                ? bf16_to_f32(got[i]) : f16_to_f32(got[i])) -
                (double)(tile->bf16 ? bf16_to_f32(reference[i])
                                    : f16_to_f32(reference[i])));
        if (delta > worst) worst = delta;
    }
    printf("%-24s %ux%ux%u (bias): max abs %.4g vs CPU ref\n", tile->fn,
           rows, k, n, worst);
    // Half a bf16 ulp at the largest possible output (~12.4) is 0.03;
    // 0.001 catches any 1-ulp mismatch while tolerating nothing real.
    require(worst < 0.001, "tile output diverges from the CPU reference");
    free(input); free(weight); free(bias); free(reference);
}

// f32 twin of check_tile (K7 increment 9): the patterns are already
// exact f32, so there are no conversion helpers — buffers, reference,
// and comparison are all float. Same geometry and strictness: the
// products and partial sums of the pattern values are exact in fp32,
// so the kernel must match the CPU reference to within a hair.
static void check_tile_f32(id<MTLDevice> device, id<MTLLibrary> library,
                           const char *fn, uint32_t tile_m, uint32_t tile_n,
                           uint32_t rows, uint32_t k, uint32_t n) {
    NSError *error = nil;
    id<MTLComputePipelineState> pipeline =
        [device newComputePipelineStateWithFunction:
                  [library newFunctionWithName:
                      [NSString stringWithUTF8String:fn]]
                                             error:&error];
    if (!pipeline) {
        const char *detail = error.localizedDescription.UTF8String;
        fprintf(stderr, "FAIL tests/test_linear_tile.m: %s: %s\n", fn,
                detail ? detail : "pipeline creation failed");
        exit(1);
    }

    const uint32_t in_rows = (rows + 63u) & ~63u;
    float *input = calloc((size_t)in_rows * k, sizeof(*input));
    float *weight = malloc((size_t)n * k * sizeof(*weight));
    float *bias = malloc((size_t)n * sizeof(*bias));
    float *reference = malloc((size_t)rows * n * sizeof(*reference));
    require(input && weight && bias && reference, "host allocation failed");
    for (size_t r = 0; r < rows; r++)
        for (size_t c = 0; c < k; c++)
            input[r * k + c] = pattern_input(r, c);
    for (size_t c = 0; c < n; c++)
        for (size_t k2 = 0; k2 < k; k2++)
            weight[c * k + k2] = pattern_weight(c, k2);
    for (size_t c = 0; c < n; c++) bias[c] = pattern_bias(c);
    for (size_t r = 0; r < rows; r++)
        for (size_t c = 0; c < n; c++) {
            float sum = bias[c];
            for (size_t k2 = 0; k2 < k; k2++)
                sum += input[r * k + k2] * weight[c * k + k2];
            reference[r * n + c] = sum;
        }

    id<MTLBuffer> input_buffer =
        [device newBufferWithBytes:input length:(size_t)in_rows * k * 4
                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> weight_buffer =
        [device newBufferWithBytes:weight length:(size_t)n * k * 4
                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> bias_buffer =
        [device newBufferWithBytes:bias length:(size_t)n * 4
                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> output_buffer =
        [device newBufferWithLength:(size_t)rows * n * 4
                            options:MTLResourceStorageModeShared];
    require(input_buffer && weight_buffer && bias_buffer && output_buffer,
            "buffer allocation failed");
    linear_args_t args = {rows, k, n, 1};
    id<MTLCommandQueue> queue = [device newCommandQueue];
    require(queue != nil, "command queue");
    __block MTLCommandBufferStatus status = MTLCommandBufferStatusError;
    @autoreleasepool {
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:input_buffer offset:0 atIndex:0];
        [encoder setBuffer:weight_buffer offset:0 atIndex:1];
        [encoder setBuffer:bias_buffer offset:0 atIndex:2];
        [encoder setBuffer:output_buffer offset:0 atIndex:3];
        [encoder setBytes:&args length:sizeof(args) atIndex:4];
        [encoder dispatchThreadgroups:
            MTLSizeMake((rows + tile_m - 1) / tile_m,
                        (n + tile_n - 1) / tile_n, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        status = command.status;
    }
    require(status == MTLCommandBufferStatusCompleted,
            "command buffer failed");

    const float *got = (const float *)[output_buffer contents];
    double worst = 0.0;
    for (size_t i = 0; i < (size_t)rows * n; i++) {
        const double delta = fabs((double)got[i] - (double)reference[i]);
        if (delta > worst) worst = delta;
    }
    printf("%-24s %ux%ux%u (bias): max abs %.4g vs CPU ref\n", fn,
           rows, k, n, worst);
    require(worst < 0.001, "f32 tile output diverges from the CPU reference");
    free(input); free(weight); free(bias); free(reference);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "FAIL tests/test_linear_tile.m: no Metal device\n");
            return 1;
        }
        NSString *source = [NSString
            stringWithContentsOfFile:@"h3_shaders.metal"
                           encoding:NSUTF8StringEncoding
                                error:nil];
        if (!source) fail("cannot read h3_shaders.metal (run from the repo root)");
        MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
        options.mathMode = MTLMathModeSafe;
        // Family 8 compiles both the f16 (7..8) and bf16 (8..9) tiles.
        options.preprocessorMacros = @{@"H3_GPU_FAMILY": @"8"};
        NSError *error = nil;
        id<MTLLibrary> library =
            [device newLibraryWithSource:source options:options error:&error];
        if (!library) {
            const char *detail = error.localizedDescription.UTF8String;
            fail(detail ? detail : "shader compile failed");
        }

        const tile_t tiles[] = {
            {"h3_linear_m64n128_f16", 64, 128, 0},
            {"h3_linear_m32n256_f16", 32, 256, 0},
            {"h3_linear_m64n128_bf16_emu", 64, 128, 1},
            {"h3_linear_m32n256_bf16_emu", 32, 256, 1},
        };
        // rows=128 keeps both tiles' grids exact (128 % 64 == 0,
        // 128 % 32 == 0) and the run fast; K=64 spans two K blocks;
        // N equals the tile width, the smallest grid that fits it.
        for (size_t i = 0; i < sizeof(tiles) / sizeof(tiles[0]); i++)
            check_tile(device, library, &tiles[i], 128, 64, tiles[i].tile_n);

        // K7 increment 8: the universal tail shapes — row tails
        // (padded input buffer) and N % tile_n remainders (clamped
        // weight rows + store guard), alone and combined. K stays
        // % 32 (the kernels' block layout). N = tile_n + n_extra.
        const struct {
            uint32_t rows;
            uint32_t k;
            uint32_t n_extra;
        } tails[] = {
            {65, 32, 0},   // row tail only
            {1, 32, 0},    // minimal rows
            {64, 64, 37},  // N tail only
            {33, 96, 13},  // row + N tails at once
        };
        for (size_t i = 0; i < sizeof(tiles) / sizeof(tiles[0]); i++)
            for (size_t t = 0; t < sizeof(tails) / sizeof(tails[0]); t++)
                check_tile(device, library, &tiles[i], tails[t].rows,
                           tails[t].k, tiles[i].tile_n + tails[t].n_extra);

        // K7 increment 9: the f32 tiles — same geometry, tail shapes,
        // and strictness as the 16-bit tiles above.
        const struct {
            const char *fn;
            uint32_t tile_m;
            uint32_t tile_n;
        } f32_tiles[] = {
            {"h3_linear_m64n128_f32", 64, 128},
            {"h3_linear_m32n256_f32", 32, 256},
        };
        for (size_t i = 0; i < sizeof(f32_tiles) / sizeof(f32_tiles[0]); i++)
            check_tile_f32(device, library, f32_tiles[i].fn,
                           f32_tiles[i].tile_m, f32_tiles[i].tile_n,
                           128, 64, f32_tiles[i].tile_n);
        for (size_t i = 0; i < sizeof(f32_tiles) / sizeof(f32_tiles[0]); i++)
            for (size_t t = 0; t < sizeof(tails) / sizeof(tails[0]); t++)
                check_tile_f32(device, library, f32_tiles[i].fn,
                               f32_tiles[i].tile_m, f32_tiles[i].tile_n,
                               tails[t].rows, tails[t].k,
                               f32_tiles[i].tile_n + tails[t].n_extra);
        puts("ok: simdgroup MMA linear tiles match the CPU reference at both "
             "tiles and all three dtypes, including row and N tails");
    }
    return 0;
}