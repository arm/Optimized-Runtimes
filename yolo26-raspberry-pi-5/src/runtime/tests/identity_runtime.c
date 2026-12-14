/* A second C runtime with one FP32 value as both its input and output. */
#include <string.h>

#include "arm_runtime.h"

/* The identity operation needs no per-instance state. */
struct arm_runtime {
  char unused;
};

static arm_runtime_status create(const void* data, size_t bytes, arm_runtime** runtime) {
  if (!runtime) return ARM_RUNTIME_INVALID_ARGUMENT;
  *runtime = NULL;
  if (!data || !bytes) return ARM_RUNTIME_INVALID_ARGUMENT;
  if (bytes != 8 || memcmp(data, "identity", 8) != 0) return ARM_RUNTIME_INVALID_MODEL;
  static arm_runtime instance;
  *runtime = &instance;
  return ARM_RUNTIME_OK;
}

static const char* status_message(arm_runtime_status status) {
  static const char* const messages[] = {"success",
                                         "invalid argument",
                                         "execution failed",
                                         "non-finite output",
                                         "invalid identity model",
                                         "out of memory",
                                         "initialization failed"};
  return (size_t)status < sizeof(messages) / sizeof(messages[0]) ? messages[status]
                                                                 : "unknown status";
}

static arm_runtime_status tensor_info(const arm_runtime* runtime, arm_runtime_tensor_info* info) {
  if (!runtime || !info) return ARM_RUNTIME_INVALID_ARGUMENT;
  *info = (arm_runtime_tensor_info){.dtype = ARM_RUNTIME_FP32,
                                    .rank = 1,
                                    .shape = {1},
                                    .byte_strides = {sizeof(float)},
                                    .byte_size = sizeof(float),
                                    .alignment = _Alignof(float)};
  return ARM_RUNTIME_OK;
}

static arm_runtime_status execute(arm_runtime* runtime, const void* input, size_t input_bytes,
                                  void* output, size_t output_bytes) {
  if (!runtime || !input || !output || input == output || input_bytes != sizeof(float) ||
      output_bytes != sizeof(float) || (uintptr_t)input % _Alignof(float) != 0 ||
      (uintptr_t)output % _Alignof(float) != 0) {
    return ARM_RUNTIME_INVALID_ARGUMENT;
  }
  memcpy(output, input, sizeof(float));
  return ARM_RUNTIME_OK;
}

static void destroy(arm_runtime* runtime) { (void)runtime; }

ARM_RUNTIME_API const arm_runtime_api* arm_identity_get_api(void) {
  static const arm_runtime_api api = {create,      status_message, tensor_info,
                                      tensor_info, execute,        destroy};
  return &api;
}
