/* Check the public C ABI directly. Malformed model spans, ownership after
 * creation, and caller-buffer errors are hard to exercise through Python,
 * which validates or copies inputs before calling the runtime. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "arm_runtime.h"
#include "arm_yolo26n.h"

enum {
  // Little-endian model.bin header and first-directory-entry fields.
  kResolutionOffset = 12,
  kClassCountOffset = 16,
  kSlotCountOffset = 20,
  kFirstSlotSizeOffset = 72,
};

_Static_assert(ARM_RUNTIME_OK == 0 && ARM_RUNTIME_INVALID_ARGUMENT == 1 &&
                   ARM_RUNTIME_EXECUTION_FAILED == 2 && ARM_RUNTIME_NONFINITE_OUTPUT == 3 &&
                   ARM_RUNTIME_INVALID_MODEL == 4 && ARM_RUNTIME_OUT_OF_MEMORY == 5 &&
                   ARM_RUNTIME_INITIALIZATION_FAILED == 6,
               "unexpected public status values");

typedef arm_runtime_status (*execute_fn)(arm_runtime*, const void*, size_t, void*, size_t);
_Static_assert(_Generic(((arm_runtime_api*)0)->execute, execute_fn: 1, default: 0),
               "execute must accept caller-owned buffers with byte sizes");

static void fail(const char* message) {
  fprintf(stderr, "%s\n", message);
  exit(EXIT_FAILURE);
}

static unsigned char* read_model(const char* path, size_t* size) {
  FILE* file = fopen(path, "rb");
  if (file == NULL || fseek(file, 0, SEEK_END) != 0) fail("could not open test model");
  const long end = ftell(file);
  if (end <= 0 || fseek(file, 0, SEEK_SET) != 0) fail("could not size test model");

  *size = (size_t)end;
  unsigned char* data = malloc(*size);
  if (data == NULL || fread(data, 1, *size, file) != *size) fail("could not read test model");
  if (fclose(file) != 0) fail("could not close test model");
  return data;
}

static void require_model_rejected(const arm_runtime_api* api, unsigned char* data, size_t size,
                                   arm_runtime_status expected, const char* message) {
  arm_runtime* runtime = (arm_runtime*)data;
  if (api->create(data, size, &runtime) != expected || runtime != NULL) fail(message);
}

static void check_tensor_info(const arm_runtime_tensor_info* info, uint32_t rank,
                              const size_t shape[4]) {
  if (info->dtype != ARM_RUNTIME_FP32 || info->rank != rank || info->alignment != _Alignof(float)) {
    fail("incorrect tensor type, rank, or alignment");
  }
  size_t stride = sizeof(float);
  for (size_t axis = rank; axis-- > 0;) {
    if (info->shape[axis] != shape[axis] || info->byte_strides[axis] != stride) {
      fail("incorrect tensor shape or byte strides");
    }
    stride *= shape[axis];
  }
  if (stride != info->byte_size) fail("tensor byte size does not match its shape");
  for (size_t axis = rank; axis < 4; ++axis) {
    if (info->shape[axis] != 0 || info->byte_strides[axis] != 0) {
      fail("unused tensor dimensions were not cleared");
    }
  }
}

static float* float_aligned_buffer(size_t bytes, void** storage) {
  *storage = malloc(bytes + sizeof(float));
  if (*storage == NULL) fail("could not allocate test buffer");
  float* buffer = *storage;
  // Caller buffers need float alignment, not the internal arena's 64 bytes.
  if ((uintptr_t)buffer % 64 == 0) ++buffer;
  return buffer;
}

int main(void) {
  const arm_runtime_api* api = arm_yolo26n_get_api();
  if (api == NULL) fail("missing YOLO26n API");
  for (arm_runtime_status status = ARM_RUNTIME_OK; status <= ARM_RUNTIME_INITIALIZATION_FAILED;
       ++status) {
    const char* message = api->status_message(status);
    if (message == NULL || message[0] == '\0' || strcmp(message, "unknown status") == 0) {
      fail("missing status message");
    }
  }
  if (strcmp(api->status_message(-1), "unknown status") != 0) {
    fail("unknown status was not handled");
  }
  arm_runtime_tensor_info info;
  memset(&info, 0xa5, sizeof(info));
  unsigned char original_info[sizeof(info)];
  memcpy(original_info, &info, sizeof(info));
  if (api->get_input_info(NULL, &info) != ARM_RUNTIME_INVALID_ARGUMENT ||
      memcmp(original_info, &info, sizeof(info)) != 0 ||
      api->get_output_info(NULL, &info) != ARM_RUNTIME_INVALID_ARGUMENT ||
      memcmp(original_info, &info, sizeof(info)) != 0) {
    fail("failed metadata queries changed their output");
  }
  api->destroy(NULL);
  if (y26_native_arena_bytes(NULL) != 0) fail("null runtime reported an activation arena");

  const char* model_path = getenv("YOLO26N_RUNTIME_API_TEST_MODEL");
  if (model_path == NULL || model_path[0] == '\0') {
    printf("YOLO26N_RUNTIME_API_TEST_MODEL is not set\n");
    return 77;
  }

  size_t model_size = 0;
  unsigned char* model_data = read_model(model_path, &model_size);
  if (model_size < kFirstSlotSizeOffset + sizeof(uint64_t)) fail("test model is too short");
  arm_runtime* runtime = (arm_runtime*)model_data;
  if (api->create(NULL, model_size, &runtime) != ARM_RUNTIME_INVALID_ARGUMENT || runtime != NULL) {
    fail("null model span did not clear the runtime output");
  }
  require_model_rejected(api, model_data, 0, ARM_RUNTIME_INVALID_ARGUMENT,
                         "empty model span was not rejected");
  require_model_rejected(api, model_data, 8, ARM_RUNTIME_INVALID_MODEL,
                         "truncated model was not rejected");
  if (api->create(model_data, model_size, NULL) != ARM_RUNTIME_INVALID_ARGUMENT) {
    fail("null runtime output was not rejected");
  }

  uint32_t slot_count;
  memcpy(&slot_count, model_data + kSlotCountOffset, sizeof(slot_count));
  const struct {
    size_t offset;
    uint32_t value;
    const char* message;
  } invalid_fields[] = {
      {kResolutionOffset, 321, "unsupported resolution was not rejected"},
      {kClassCountOffset, 0, "zero class count was not rejected"},
      {kClassCountOffset, UINT32_C(2147483648), "unrepresentable dimensions were not rejected"},
      {kSlotCountOffset, slot_count - 1, "incomplete weight directory was not rejected"},
  };
  for (size_t i = 0; i < sizeof(invalid_fields) / sizeof(invalid_fields[0]); ++i) {
    unsigned char* field = model_data + invalid_fields[i].offset;
    uint32_t original;
    memcpy(&original, field, sizeof(original));
    memcpy(field, &invalid_fields[i].value, sizeof(original));
    require_model_rejected(api, model_data, model_size, ARM_RUNTIME_INVALID_MODEL,
                           invalid_fields[i].message);
    memcpy(field, &original, sizeof(original));
  }

  // Changing a slot extent without changing its payload range leaves a
  // structurally readable file, but it no longer matches the fixed graph.
  unsigned char original_size[8];
  memcpy(original_size, model_data + kFirstSlotSizeOffset, sizeof(original_size));
  uint64_t first_slot_size = 0;
  memcpy(&first_slot_size, original_size, sizeof(first_slot_size));
  if (first_slot_size <= 1) fail("test model has an unexpectedly small first weight");
  --first_slot_size;
  memcpy(model_data + kFirstSlotSizeOffset, &first_slot_size, sizeof(first_slot_size));
  require_model_rejected(api, model_data, model_size, ARM_RUNTIME_INVALID_MODEL,
                         "incorrect weight extent was not rejected");
  memcpy(model_data + kFirstSlotSizeOffset, original_size, sizeof(original_size));

  if (api->create(model_data, model_size, &runtime) != ARM_RUNTIME_OK || runtime == NULL) {
    fail("could not create runtime from model");
  }
  if (y26_native_arena_bytes(runtime) == 0) fail("runtime reported an empty activation arena");
  if (api->get_input_info(runtime, NULL) != ARM_RUNTIME_INVALID_ARGUMENT ||
      api->get_output_info(runtime, NULL) != ARM_RUNTIME_INVALID_ARGUMENT) {
    fail("null tensor info output was not rejected");
  }

  uint32_t resolution = 0, classes = 0;
  memcpy(&resolution, model_data + kResolutionOffset, sizeof(resolution));
  memcpy(&classes, model_data + kClassCountOffset, sizeof(classes));
  size_t positions = 0;
  for (size_t stride = 8; stride <= 32; stride *= 2) {
    const size_t side = resolution / stride;
    positions += side * side;
  }
  const size_t input_shape[4] = {1, 3, resolution, resolution};
  const size_t output_shape[4] = {1, 4 + (size_t)classes, positions, 0};
  if (api->get_input_info(runtime, &info) != ARM_RUNTIME_OK) fail("input query failed");
  check_tensor_info(&info, 4, input_shape);
  const size_t required_input_bytes = info.byte_size;
  if (api->get_output_info(runtime, &info) != ARM_RUNTIME_OK) fail("output query failed");
  check_tensor_info(&info, 3, output_shape);
  const size_t required_output_bytes = info.byte_size;

  const size_t shared_bytes =
      required_input_bytes > required_output_bytes ? required_input_bytes : required_output_bytes;
  void* input_storage = NULL;
  void* output_storage = NULL;
  float* input = float_aligned_buffer(required_input_bytes, &input_storage);
  float* output = float_aligned_buffer(required_output_bytes, &output_storage);
  float* expected = malloc(required_output_bytes);
  unsigned char* shared = malloc(shared_bytes + 1);
  if (expected == NULL || shared == NULL) fail("could not allocate test buffers");

  // OpenCV INTER_LINEAR rounds these horizontal and vertical ramps differently
  // at the center. A single final rounding would give red = 1 instead of 0.
  const uint8_t ramp[] = {0, 0, 2, 1, 0, 2, 0, 1, 2, 1, 1, 2};
  const size_t plane = resolution * resolution;
  const size_t center = (resolution / 2) * resolution + resolution / 2;
  if (y26_native_preprocess_image(runtime, ramp, sizeof(ramp), 2, 2, 6, Y26_NATIVE_RGB, input,
                                  required_input_bytes) != ARM_RUNTIME_OK ||
      input[center] != 0.0f || input[plane + center] != 1.0f / 255 ||
      input[2 * plane + center] != 2.0f / 255) {
    fail("incorrect bilinear rounding");
  }

  // The standalone entry point still accepts a row matching the model width.
  memset(shared, 255, 3 * resolution);
  if (y26_native_preprocess_image_no_resize(shared, 3 * resolution, 1, resolution, 3 * resolution,
                                            Y26_NATIVE_RGB, input,
                                            required_input_bytes) != ARM_RUNTIME_OK ||
      input[0] != 114.0f / 255 || input[((resolution - 1) / 2) * resolution] != 1.0f) {
    fail("incorrect standalone row padding");
  }

  // Exercise image admission without Python's layout and buffer checks.
  const uint8_t pixel[] = {0, 0, 255};
  if (y26_native_preprocess_image(runtime, pixel, sizeof(pixel), 1, 1, 3, Y26_NATIVE_BGR, input,
                                  required_input_bytes) != ARM_RUNTIME_OK ||
      input[0] != 1.0f || input[resolution * resolution] != 0.0f) {
    fail("could not resize a single BGR pixel");
  }
  if (y26_native_preprocess_image(runtime, pixel, 2, 1, 1, 3, Y26_NATIVE_BGR, input,
                                  required_input_bytes) != ARM_RUNTIME_INVALID_ARGUMENT ||
      y26_native_preprocess_image(runtime, (const uint8_t*)input, 3, 1, 1, 3, Y26_NATIVE_BGR, input,
                                  required_input_bytes) != ARM_RUNTIME_INVALID_ARGUMENT ||
      y26_native_preprocess_image(runtime, pixel, 3, 1, 1, 3, Y26_NATIVE_BGR, input,
                                  required_input_bytes - 1) != ARM_RUNTIME_INVALID_ARGUMENT ||
      y26_native_preprocess_image_no_resize(pixel, 3, 1, 1, 3, Y26_NATIVE_BGR, input,
                                            required_input_bytes) != ARM_RUNTIME_INVALID_ARGUMENT) {
    fail("invalid image preprocessing arguments were accepted");
  }
  for (size_t i = 0; i < required_input_bytes / sizeof(float); ++i)
    input[i] = (float)(i % 257) / 256.0f;

  // Get a reference result before overwriting and releasing the caller's model.
  arm_runtime* reference_runtime = NULL;
  if (api->create(model_data, model_size, &reference_runtime) != ARM_RUNTIME_OK ||
      api->execute(reference_runtime, input, required_input_bytes, expected,
                   required_output_bytes) != ARM_RUNTIME_OK) {
    fail("could not generate the reference result");
  }
  api->destroy(reference_runtime);
  for (size_t i = 0; i < model_size; ++i) ((volatile unsigned char*)model_data)[i] = 0;
  free(model_data);

  const arm_runtime_status wrong_size = api->execute(
      runtime, input, required_input_bytes - sizeof(float), output, required_output_bytes);
  const arm_runtime_status overlap =
      api->execute(runtime, shared, required_input_bytes, shared, required_output_bytes);

  if (wrong_size != ARM_RUNTIME_INVALID_ARGUMENT) fail("incorrect input size was not rejected");
  if (overlap != ARM_RUNTIME_INVALID_ARGUMENT) fail("overlapping buffers were not rejected");
  if (api->execute(runtime, shared + 1, required_input_bytes, output, required_output_bytes) !=
          ARM_RUNTIME_INVALID_ARGUMENT ||
      api->execute(runtime, input, required_input_bytes, shared + 1, required_output_bytes) !=
          ARM_RUNTIME_INVALID_ARGUMENT) {
    fail("misaligned buffers were not rejected");
  }
  if (api->execute(runtime, input, required_input_bytes, output, required_output_bytes) !=
          ARM_RUNTIME_OK ||
      memcmp(expected, output, required_output_bytes) != 0) {
    fail("inference changed after caller released the model bytes");
  }

  free(shared);
  free(expected);
  free(output_storage);
  free(input_storage);
  api->destroy(runtime);
  return EXIT_SUCCESS;
}
