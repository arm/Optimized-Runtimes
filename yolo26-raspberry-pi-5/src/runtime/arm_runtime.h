#ifndef ARM_RUNTIME_H
#define ARM_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__)
#define ARM_RUNTIME_API __attribute__((visibility("default")))
#else
#define ARM_RUNTIME_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct arm_runtime arm_runtime;
typedef int32_t arm_runtime_status;

enum {
  ARM_RUNTIME_OK = 0,
  ARM_RUNTIME_INVALID_ARGUMENT = 1,
  ARM_RUNTIME_EXECUTION_FAILED = 2,
  ARM_RUNTIME_NONFINITE_OUTPUT = 3,
  ARM_RUNTIME_INVALID_MODEL = 4,
  ARM_RUNTIME_OUT_OF_MEMORY = 5,
  ARM_RUNTIME_INITIALIZATION_FAILED = 6,
};

typedef int32_t arm_runtime_dtype;

enum { ARM_RUNTIME_FP32 = 1 };

/* The ABI describes one input tensor and one output tensor, each with at most
 * four dimensions. The YOLO26n implementation uses FP32 for both. */
typedef struct {
  arm_runtime_dtype dtype;
  uint32_t rank;
  size_t shape[4];
  size_t byte_strides[4];
  size_t byte_size;
  size_t alignment;
} arm_runtime_tensor_info;

/* Load model bytes in the format supported by the linked implementation.
 * The caller can release the model bytes when this call returns. On success,
 * destroy *out_runtime when finished. On failure, *out_runtime is NULL.
 * An incompatible model returns ARM_RUNTIME_INVALID_MODEL. */
ARM_RUNTIME_API arm_runtime_status arm_runtime_create(const void* model_data, size_t model_size,
                                                      arm_runtime** out_runtime);

/* Static text for a status code. Unknown codes return "unknown status". */
ARM_RUNTIME_API const char* arm_runtime_status_message(arm_runtime_status status);

/* Describe the input or output for the lifetime of this instance. Shape and
 * strides use the first rank entries. Unused entries are zero. Both size
 * and alignment are in bytes. Failed queries leave *info unchanged. */
ARM_RUNTIME_API arm_runtime_status arm_runtime_get_input_info(const arm_runtime* runtime,
                                                              arm_runtime_tensor_info* info);
ARM_RUNTIME_API arm_runtime_status arm_runtime_get_output_info(const arm_runtime* runtime,
                                                               arm_runtime_tensor_info* info);

/* Run synchronously using one caller-owned host buffer per tensor. The
 * buffers must be disjoint and match the sizes, layouts and alignments
 * reported above. The runtime retains neither pointer after returning.
 * Calls using the same instance must not overlap. */
ARM_RUNTIME_API arm_runtime_status arm_runtime_execute(arm_runtime* runtime, const void* input,
                                                       size_t input_bytes, void* output,
                                                       size_t output_bytes);

/* All calls using this instance must finish before destruction. NULL is valid. */
ARM_RUNTIME_API void arm_runtime_destroy(arm_runtime* runtime);

#ifdef __cplusplus
}
#endif

#endif
