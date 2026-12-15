#ifndef YOLO26N_PREPROCESS_H
#define YOLO26N_PREPROCESS_H

#include <pthreadpool.h>

#include "arm_yolo26n.h"

// A null pool selects the standalone, no-resize API.
arm_runtime_status PreprocessImage(pthreadpool_t pool, const uint8_t* image, size_t image_bytes,
                                   size_t height, size_t width, size_t row_stride_bytes,
                                   y26_native_pixel_format format, float* output,
                                   size_t output_bytes);

#endif
