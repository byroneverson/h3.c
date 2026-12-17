#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "h3_metal.h"

#include <stdio.h>
#include <string.h>

static void h3_copy_string(char *destination, size_t size, NSString *value) {
    if (!destination || !size) return;
    const char *source = value ? value.UTF8String : "unknown";
    snprintf(destination, size, "%s", source ? source : "unknown");
}

/* Apple GPU families are cumulative: a device supporting family N supports
 * every family below it, and MTLGPUFamilyAppleN == 1000 + N. Walking
 * newest-first therefore yields the device's exact family, and unknown raw
 * values simply report unsupported. The ceiling sits far above any shipping
 * generation so future silicon is detected without a code change. */
#define H3_METAL_FAMILY_CEILING 32

int h3_metal_device_family(void *opaque) {
    id<MTLDevice> device = (__bridge id<MTLDevice>)opaque;
    if (!device) return 0;
    for (int family = H3_METAL_FAMILY_CEILING; family >= 1; family--) {
        if ([device supportsFamily:(MTLGPUFamily)(1000 + family)])
            return family;
    }
    return 0;
}

/* Capability queries: one supportsFamily call per Apple family we care
 * about, stored as-is — a static record of what the API reported, so
 * check sites read their family's field directly instead of comparing a
 * family integer. Apple7 is the assumed floor (the original M1); Apple9
 * is native bf16 (below it in-kernel bfloat corrupts and the bf16-emu
 * kernels are the live route); Apple10 is Metal tensor ops, the int8 NAX
 * surface. The Apple1-11 enum values need no @available guards (the
 * whole MTLGPUFamily enum is macOS 10.15+). Families beyond apple10 are
 * not queried — the exact family for the shader-side H3_GPU_FAMILY
 * compile macro still comes from h3_metal_device_family. */
void h3_metal_device_caps(void *opaque, h3_gpu_caps *caps) {
    if (!caps) return;
    id<MTLDevice> device = (__bridge id<MTLDevice>)opaque;
    memset(caps, 0, sizeof(*caps));
    if (!device) return;
    caps->apple7 = [device supportsFamily:MTLGPUFamilyApple7];
    caps->apple8 = [device supportsFamily:MTLGPUFamilyApple8];
    caps->apple9 = [device supportsFamily:MTLGPUFamilyApple9];
    caps->apple10 = [device supportsFamily:MTLGPUFamilyApple10];
}

int h3_metal_probe(h3_device_info *info, char *error, size_t error_size) {
    if (!info) return 0;
    memset(info, 0, sizeof(*info));
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            if (error && error_size) snprintf(error, error_size, "no Metal device available");
            return 0;
        }
        h3_copy_string(info->name, sizeof(info->name), device.name);
        if (@available(macOS 14.0, *)) {
            h3_copy_string(info->architecture, sizeof(info->architecture),
                           device.architecture.name);
        } else {
            h3_copy_string(info->architecture, sizeof(info->architecture), @"unknown");
        }
        info->physical_memory = NSProcessInfo.processInfo.physicalMemory;
        info->recommended_working_set = device.recommendedMaxWorkingSetSize;
        info->max_buffer_length = device.maxBufferLength;
        info->unified_memory = device.hasUnifiedMemory ? 1 : 0;
        info->apple_gpu_family = h3_metal_device_family((__bridge void *)device);
        if (@available(macOS 26.0, *)) {
            info->metal4 = [device supportsFamily:MTLGPUFamilyMetal4] ? 1 : 0;
        }
    }
    return 1;
}
