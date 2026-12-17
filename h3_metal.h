#ifndef H3_METAL_H
#define H3_METAL_H

#include "h3.h"

int h3_metal_probe(h3_device_info *info, char *error, size_t error_size);

/* The Apple GPU family number of an id<MTLDevice> (passed as void* so this
 * header stays C-compatible): 1 = Apple1 ... 11 = Apple11 (M6), or 0 when
 * the device is NULL or supports no Apple GPU family. Apple families are
 * cumulative, so this is the device's exact family, detected through
 * supportsFamily rather than device-name matching; future generations are
 * found without a code change. */
int h3_metal_device_family(void *device);

/* The GPU family features the kernels actually branch on: a static
 * record of the API query — one field per Apple family we care about,
 * set when the device supports that family. Check sites read their
 * family's field directly (native bf16 = apple9, the int8 NAX surface
 * = apple10) instead of comparing a family integer. Families we do not
 * care about are not queried; the exact family (for the shader-side
 * H3_GPU_FAMILY compile macro) stays h3_metal_device_family. */
typedef struct {
    bool apple7;  /* simdgroup matrix ops — the assumed floor (M1) */
    bool apple8;
    bool apple9;  /* native bf16; below it the bf16-emu kernels are
                   * the live route */
    bool apple10; /* Metal tensor ops — the int8 NAX surface */
} h3_gpu_caps;

/* Query an id<MTLDevice> (passed as void* so this header stays
 * C-compatible): one supportsFamily call per family we care about,
 * nothing else. *caps is zeroed first, so a NULL device, or one that
 * supports no Apple GPU family, leaves every field false. */
void h3_metal_device_caps(void *device, h3_gpu_caps *caps);

#endif
