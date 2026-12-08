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

#endif
