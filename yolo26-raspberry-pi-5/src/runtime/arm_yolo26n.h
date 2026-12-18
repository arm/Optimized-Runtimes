#ifndef ARM_YOLO26N_H
#define ARM_YOLO26N_H

#include "arm_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Return the YOLO26n inference API. The table is valid while the library is loaded. */
ARM_RUNTIME_API const arm_runtime_api* arm_yolo26n_get_api(void);

typedef int32_t y26_native_pixel_format;

enum {
  Y26_NATIVE_BGR = 0,
  Y26_NATIVE_RGB = 1,
  Y26_NATIVE_BGRX = 2,
};

/*
 * Resize a packed RGB, BGR or BGRX image to fit the model while preserving
 * its aspect ratio. Center it with value-114 padding and write planar RGB
 * floats in [0, 1]. The output must match the model input byte count.
 * Rows may have trailing padding. Input and output must not overlap.
 * This call uses the runtime's worker pool and requires exclusive access.
 */
ARM_RUNTIME_API arm_runtime_status y26_native_preprocess_image(
    arm_runtime* runtime, const uint8_t* image, size_t image_bytes, size_t height, size_t width,
    size_t row_stride_bytes, y26_native_pixel_format pixel_format, float* output,
    size_t output_bytes);

/*
 * Convert an RGB, BGR, or BGRX image to the runtime's planar float input.
 * The exact output byte count selects one supported square model resolution;
 * the image must have one side equal to it and neither side may exceed it. The
 * function adds centered 114-valued padding but never resizes. image_bytes
 * must cover the last addressed pixel, including row stride. output must
 * provide exactly 3 * resolution * resolution floats. Input and output
 * buffers must not overlap.
 */
ARM_RUNTIME_API arm_runtime_status y26_native_preprocess_image_no_resize(
    const uint8_t* image, size_t image_bytes, size_t height, size_t width, size_t row_stride_bytes,
    y26_native_pixel_format pixel_format, float* output, size_t output_bytes);

/* Size in bytes of a YOLO26n instance's shared activation arena. NULL returns zero. */
ARM_RUNTIME_API size_t y26_native_arena_bytes(const arm_runtime* runtime);

#ifdef __cplusplus
}
#endif

#endif
