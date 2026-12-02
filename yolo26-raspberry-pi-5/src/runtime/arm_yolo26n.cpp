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

// Owns the complete lifetime of one runtime instance. Members are declared in
// dependency order; explicit teardown releases graph runtimes before their
// shared workspace, threadpool, scratch buffers, and model storage disappear.
struct arm_runtime {
  arm_runtime() = default;
  arm_runtime(const arm_runtime&) = delete;
  arm_runtime& operator=(const arm_runtime&) = delete;
  ~arm_runtime() {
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

namespace {

bool Allocate(void** output, size_t bytes) {
  return bytes != 0 && posix_memalign(output, yolo26::kTensorAlignment, bytes) == 0;
}

arm_runtime_status InitializationStatus(xnn_status status) {
  if (status == xnn_status_success) return ARM_RUNTIME_OK;
  return status == xnn_status_out_of_memory ? ARM_RUNTIME_OUT_OF_MEMORY
                                            : ARM_RUNTIME_INITIALIZATION_FAILED;
}

arm_runtime_status Initialize(arm_runtime* runtime, const void* model_data, size_t model_size) {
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

}  // namespace

extern "C" arm_runtime_status arm_runtime_create(const void* model_data, size_t model_size,
                                                 arm_runtime** out_runtime) {
  if (!out_runtime) return ARM_RUNTIME_INVALID_ARGUMENT;
  *out_runtime = nullptr;
  if (!model_data || model_size == 0) return ARM_RUNTIME_INVALID_ARGUMENT;
  try {
    auto runtime = std::make_unique<arm_runtime>();
    const auto status = Initialize(runtime.get(), model_data, model_size);
    if (status != ARM_RUNTIME_OK) return status;
    *out_runtime = runtime.release();
    return ARM_RUNTIME_OK;
  } catch (const InvalidModelWeight&) {
    return ARM_RUNTIME_INVALID_MODEL;
  } catch (const std::bad_alloc&) {
    return ARM_RUNTIME_OUT_OF_MEMORY;
  } catch (...) {
    return ARM_RUNTIME_INITIALIZATION_FAILED;
  }
}

extern "C" const char* arm_runtime_status_message(arm_runtime_status status) {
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

extern "C" arm_runtime_status arm_runtime_get_input_info(const arm_runtime* runtime,
                                                         arm_runtime_tensor_info* info) {
  if (!runtime || !info) return ARM_RUNTIME_INVALID_ARGUMENT;
  const size_t resolution = runtime->model.resolution();
  *info = TensorInfo({1, 3, resolution, resolution}, 4);
  return ARM_RUNTIME_OK;
}

extern "C" arm_runtime_status arm_runtime_get_output_info(const arm_runtime* runtime,
                                                          arm_runtime_tensor_info* info) {
  if (!runtime || !info) return ARM_RUNTIME_INVALID_ARGUMENT;
  const size_t channels = size_t{runtime->model.class_count()} + yolo26::kBoxCoordinateChannels;
  *info = TensorInfo({1, channels, yolo26::DetectionPositions(runtime->model.resolution()), 0}, 3);
  return ARM_RUNTIME_OK;
}

extern "C" arm_runtime_status arm_runtime_execute(arm_runtime* runtime, const void* input,
                                                  size_t input_bytes, void* output,
                                                  size_t output_bytes) {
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

extern "C" void arm_runtime_destroy(arm_runtime* runtime) { delete runtime; }

extern "C" size_t y26_native_arena_bytes(const arm_runtime* runtime) {
  return runtime ? runtime->schedule.arena_bytes : 0;
}
