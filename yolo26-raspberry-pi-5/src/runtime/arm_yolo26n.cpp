#include "arm_yolo26n.h"

#include <pthreadpool.h>
#include <xnnpack.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>

#include "buffer_validation.h"
#include "fixed_graph.h"
#include "fixed_schedule.h"
#include "model_store.h"
#include "preprocess.h"

namespace {

// Owns the complete lifetime of one runtime instance. Members are declared in
// dependency order; explicit teardown releases graph runtimes before their
// shared workspace, threadpool, scratch buffers, and model storage disappear.
struct Runtime {
  Runtime() = default;
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;
  ~Runtime() {
    for (xnn_runtime_t runtime : runtimes) {
      if (runtime) xnn_delete_runtime(runtime);
    }
    if (workspace) xnn_release_workspace(workspace);
    if (threadpool) pthreadpool_destroy(threadpool);
    std::free(arena);
    std::free(project);
  }

  ModelStore model;
  ScheduleState schedule;
  std::array<xnn_runtime_t, kGraphCount> runtimes{};
  xnn_workspace_t workspace = nullptr;
  pthreadpool_t threadpool = nullptr;
  uint8_t* arena = nullptr;
  uint16_t* project = nullptr;
};

bool Allocate(void** output, size_t bytes) {
  return bytes != 0 && posix_memalign(output, yolo26::kTensorAlignment, bytes) == 0;
}

arm_runtime_status InitializationStatus(xnn_status status) {
  if (status == xnn_status_success) return ARM_RUNTIME_OK;
  return status == xnn_status_out_of_memory ? ARM_RUNTIME_OUT_OF_MEMORY
                                            : ARM_RUNTIME_INITIALIZATION_FAILED;
}

arm_runtime_status Initialize(Runtime* runtime, const void* model_data, size_t model_size) {
  // Validate model-derived dimensions before creating any native execution
  // resources. The destructor handles every partially initialized state.
  if (!runtime->model.Load(model_data, model_size) ||
      !InitializeSchedule(runtime->model.resolution(), runtime->model.class_count(),
                          &runtime->schedule)) {
    return ARM_RUNTIME_INVALID_MODEL;
  }
  const auto initialized = InitializationStatus(xnn_initialize(nullptr));
  if (initialized != ARM_RUNTIME_OK) return initialized;
  const auto workspace = InitializationStatus(xnn_create_workspace(&runtime->workspace));
  if (workspace != ARM_RUNTIME_OK) return workspace;
  runtime->threadpool = pthreadpool_create(yolo26::kThreadCount);
  if (!runtime->threadpool ||
      pthreadpool_get_threads_count(runtime->threadpool) != yolo26::kThreadCount) {
    return ARM_RUNTIME_INITIALIZATION_FAILED;
  }
  if (!Allocate(reinterpret_cast<void**>(&runtime->arena), runtime->schedule.arena_bytes) ||
      !Allocate(reinterpret_cast<void**>(&runtime->project), runtime->schedule.project_bytes)) {
    return ARM_RUNTIME_OUT_OF_MEMORY;
  }
  const GraphContext graphs{
      &runtime->model,
      runtime->workspace,
      runtime->threadpool,
      &runtime->runtimes,
  };
  return BuildFixedGraphs(graphs) && ConfigureFixedProjection(runtime->runtimes)
             ? ARM_RUNTIME_OK
             : ARM_RUNTIME_INITIALIZATION_FAILED;
}

arm_runtime_tensor_info TensorInfo(const std::array<size_t, 4>& shape, uint32_t rank) {
  arm_runtime_tensor_info info{};
  info.dtype = ARM_RUNTIME_FP32;
  info.rank = rank;
  info.alignment = alignof(float);
  size_t stride = sizeof(float);
  for (size_t axis = rank; axis-- > 0;) {
    info.shape[axis] = shape[axis];
    info.byte_strides[axis] = stride;
    stride *= shape[axis];
  }
  info.byte_size = stride;
  return info;
}

arm_runtime_status Create(const void* model_data, size_t model_size, arm_runtime** out_runtime) {
  if (!out_runtime) return ARM_RUNTIME_INVALID_ARGUMENT;
  *out_runtime = nullptr;
  if (!model_data || model_size == 0) return ARM_RUNTIME_INVALID_ARGUMENT;
  try {
    auto runtime = std::make_unique<Runtime>();
    const auto status = Initialize(runtime.get(), model_data, model_size);
    if (status != ARM_RUNTIME_OK) return status;
    *out_runtime = reinterpret_cast<arm_runtime*>(runtime.release());
    return ARM_RUNTIME_OK;
  } catch (const InvalidModelWeight&) {
    return ARM_RUNTIME_INVALID_MODEL;
  } catch (const std::bad_alloc&) {
    return ARM_RUNTIME_OUT_OF_MEMORY;
  } catch (...) {
    return ARM_RUNTIME_INITIALIZATION_FAILED;
  }
}

const char* StatusMessage(arm_runtime_status status) {
  static constexpr std::array messages{"success",
                                       "invalid argument",
                                       "execution failed",
                                       "non-finite output",
                                       "invalid or unsupported model",
                                       "out of memory",
                                       "runtime initialization failed"};
  const auto index = static_cast<uint32_t>(status);
  return index < messages.size() ? messages[index] : "unknown status";
}

arm_runtime_status GetInputInfo(const arm_runtime* handle, arm_runtime_tensor_info* info) {
  const auto* runtime = reinterpret_cast<const Runtime*>(handle);
  if (!runtime || !info) return ARM_RUNTIME_INVALID_ARGUMENT;
  const size_t resolution = runtime->model.resolution();
  *info = TensorInfo({1, 3, resolution, resolution}, 4);
  return ARM_RUNTIME_OK;
}

arm_runtime_status GetOutputInfo(const arm_runtime* handle, arm_runtime_tensor_info* info) {
  const auto* runtime = reinterpret_cast<const Runtime*>(handle);
  if (!runtime || !info) return ARM_RUNTIME_INVALID_ARGUMENT;
  const size_t channels = size_t{runtime->model.class_count()} + yolo26::kBoxCoordinateChannels;
  *info = TensorInfo({1, channels, yolo26::DetectionPositions(runtime->model.resolution()), 0}, 3);
  return ARM_RUNTIME_OK;
}

arm_runtime_status Execute(arm_runtime* handle, const void* input, size_t input_bytes, void* output,
                           size_t output_bytes) {
  auto* runtime = reinterpret_cast<Runtime*>(handle);
  if (!runtime || !input || !output || input_bytes != runtime->schedule.input_bytes ||
      output_bytes != runtime->schedule.output_bytes ||
      reinterpret_cast<uintptr_t>(input) % alignof(float) != 0 ||
      reinterpret_cast<uintptr_t>(output) % alignof(float) != 0 ||
      yolo26::BuffersOverlap(input, input_bytes, output, output_bytes)) {
    return ARM_RUNTIME_INVALID_ARGUMENT;
  }
  auto* output_values = static_cast<float*>(output);
  if (!RunFixedSchedule(runtime->schedule, runtime->runtimes, runtime->threadpool, runtime->arena,
                        runtime->project, static_cast<const float*>(input), output_values)) {
    return ARM_RUNTIME_EXECUTION_FAILED;
  }
  if (!OutputIsFinite(runtime->schedule, output_values)) return ARM_RUNTIME_NONFINITE_OUTPUT;
  return ARM_RUNTIME_OK;
}

void Destroy(arm_runtime* handle) { delete reinterpret_cast<Runtime*>(handle); }

}  // namespace

extern "C" const arm_runtime_api* arm_yolo26n_get_api(void) {
  static constexpr arm_runtime_api api{Create,        StatusMessage, GetInputInfo,
                                       GetOutputInfo, Execute,       Destroy};
  return &api;
}

extern "C" arm_runtime_status y26_native_preprocess_image(arm_runtime* handle, const uint8_t* image,
                                                          size_t image_bytes, size_t height,
                                                          size_t width, size_t row_stride_bytes,
                                                          y26_native_pixel_format format,
                                                          float* output, size_t output_bytes) {
  auto* runtime = reinterpret_cast<Runtime*>(handle);
  if (!runtime || output_bytes != runtime->schedule.input_bytes)
    return ARM_RUNTIME_INVALID_ARGUMENT;
  return PreprocessImage(runtime->threadpool, image, image_bytes, height, width, row_stride_bytes,
                         format, output, output_bytes);
}

extern "C" size_t y26_native_arena_bytes(const arm_runtime* handle) {
  const auto* runtime = reinterpret_cast<const Runtime*>(handle);
  return runtime ? runtime->schedule.arena_bytes : 0;
}
