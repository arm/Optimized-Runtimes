# Native runtime

This is a fixed YOLO26n program tuned for the Raspberry Pi 5 CPU. Compatible
weights may change, including the class count; supported square resolutions
are 320, 480, 640, 800, 960, and 1280. Each instance fixes these dimensions at
creation and builds nineteen XNNPACK graphs. It cannot load other topologies.

Include `arm_runtime.h` to load a model, inspect its tensors and run inference.
The C interface supports one input and one output, each with at most four
dimensions. This implementation uses FP32 for both and runs synchronously on
four CPU workers. Most intermediate tensors are FP16.

## File layout

- `arm_runtime.h` defines the inference API. `arm_yolo26n.cpp` owns the model,
  worker threads, graphs and scratch memory for each runtime instance.
- `arm_yolo26n.h` and `preprocess.cpp` provide YOLO26n image preprocessing.
- `model_contract.h` defines supported resolutions and tensor dimensions.
  `model_store.cpp` validates the model file and locates its weights.
- `fixed_graph.cpp` and the `fixed_graph_*.inc` files build the XNNPACK graphs.
  `fixed_schedule.cpp` runs them and moves data between them.
- `fixed_memory_plan.cpp` assigns intermediate tensors to the shared arena.
  `projection_optimization.cpp` writes two early projections directly into
  the layout the next graph consumes.
- `CMakeLists.txt` builds, tests and packages the runtime. `patches/` holds
  dependency patches, and `tests/` holds the public C API behavior test.

## Building

From the `yolo26-raspberry-pi-5/` runtime directory, run:

```sh
make runtime
```

The top-level Make target configures CMake, builds and tests the native runtime,
and installs it under `dist/runtime/`. CMake fetches the pinned native
dependencies and includes their license notices from `licenses/` in the
installed runtime.

## Runtime details

### Fixed runtime topology

YOLO26n builds progressively smaller feature maps in its backbone, combines
them from coarse to fine in its neck, then predicts boxes and classes at three
scales in its detection head. This runtime uses conventional pyramid names for
those feature levels:

| Level | Spatial size for resolution `R` | Role |
| --- | --- | --- |
| P2 | `R / 4` | Early backbone features used by the split-projection optimization. |
| P3 | `R / 8` | Finest detection scale; preserves the most spatial detail. |
| P4 | `R / 16` | Middle backbone, neck, and detection scale. |
| P5 | `R / 32` | Coarsest backbone and detection scale; contains the attention blocks. |

The topology is divided into nineteen XNNPACK subgraphs. These partitions are
not independently configurable models; together they form one fixed YOLO26n
program. Boundaries occur where the runtime performs explicit data movement
for attention reshaping, upsampling, output conversion, or split-projection
optimization.

### Memory planning

The standard 640-pixel, 80-class model uses a compact placement benchmarked on
Raspberry Pi 5. Other supported resolutions or class counts use an aligned
sequential placement calculated from their tensor sizes, with one reuse where
`P3Fusion` takes over the no-longer-needed `BackboneP3` storage. This uses
more memory but avoids applying size-specific offsets to incompatible tensor
shapes.

Call `y26_native_arena_bytes(runtime)` from `arm_yolo26n.h` to get the size in
bytes of the shared activation arena allocated for that instance.

### Runtime lifecycle and buffers

`arm_runtime_create(model_data, model_size, &runtime)` copies the supplied
`model.bin` bytes and builds the graphs. You can release the bytes when it
returns. Check the status before using the handle. For any failed API call,
`arm_runtime_status_message` gives the reason.

Call `arm_runtime_get_input_info` and `arm_runtime_get_output_info` once.
Allocate a separate buffer for each tensor using its reported byte size and
alignment, and reuse both buffers across frames. Ordinary `malloc` satisfies
the FP32 alignment this runtime requires. The input is planar RGB with shape
`[1, 3, R, R]`, where `R` is the model resolution.

`arm_runtime_execute` returns raw predictions, not final detections. Its output
has shape `[1, 4 + classes, positions]`; the first four channels contain
`xywh` boxes and the remaining channels contain per-class scores. Native API
callers must apply confidence filtering, non-maximum suppression, and any
required coordinate scaling. The high-level Python `Yolo26Detector` performs
these steps and returns final detections; the low-level Python
`Yolo26nTensorSession` exposes the same raw output as the native API.

Concurrent inference requires one instance per caller. A caller must not destroy
an instance while a call is using it. `arm_runtime_destroy` releases the
complete instance.

`y26_native_preprocess_image_no_resize` accepts images whose longer side
already matches the model resolution. It normalizes pixels, separates color
channels, and pads the shorter side, but deliberately does not resize.
