# Arm YOLO26n Python APIs

This package provides two intentionally separate interfaces to the fixed
YOLO26n runtime:

- `Yolo26nTensorSession` is the low-level interface for callers that already
  own preprocessing and postprocessing. It accepts and returns FP32 NumPy
  arrays.
- `Yolo26Detector` is the high-level image interface. It accepts uint8 NumPy
  images and returns class-labelled detections in source-image coordinates.

Both interfaces take the converted model directory and automatically look for
the wheel's bundled library first, then the system-installed library. The
package reads `model.bin` once, verifies the bytes against the manifest, and
checks the model and tensor contract before creating the native handle.

See [Installing the Python API](../../../../../README.md#installing-the-python-api)
and [Acquiring a model](../../../../../README.md#acquiring-a-model). The examples
use the extracted `yolo26n-640` directory. For the Debian model package, use
`model="/usr/share/arm-yolo26n/"`.

## Raw tensor execution

Use `Yolo26nTensorSession` when integrating with an existing tensor pipeline:

```python
import numpy as np

from arm_yolo26n import Yolo26nTensorSession

with Yolo26nTensorSession(model="yolo26n-640") as session:
    model_input = np.random.default_rng().random(session.input_shape, dtype=np.float32)
    raw_prediction = session.execute(model_input)
```

Inputs must be contiguous or convertible to contiguous FP32 NCHW arrays with
the exact shape recorded by the model. Outputs are FP32 NumPy arrays of raw
predictions with shape `[1, 4 + classes, positions]`. The first four channels
contain `xywh` boxes and the remaining channels contain per-class scores.
Callers that need final detections must apply confidence filtering,
non-maximum suppression, and any required coordinate scaling, or use the
[high-level detection API](#image-detection).

## Image detection

For wheel installs, use the `images` extra if your environment lacks OpenCV.

Use `Yolo26Detector` when starting with an image. Here `frame_bgr` is a uint8
NumPy array with shape `[height, width, 3]` and BGR channel order.

```python
from arm_yolo26n import DetectorConfig, Yolo26Detector

config = DetectorConfig(confidence=0.25, iou=0.45)
with Yolo26Detector(model="yolo26n-640", config=config) as detector:
    result = detector.detect(frame_bgr, pixel_format="BGR")
    for detection in result.detections:
        print(detection.class_name, detection.confidence, detection.box)
```

The detector handles letterboxing, channel conversion, normalization, native
execution, non-maximum suppression, and scaling boxes back to source-image
coordinates. It accepts interleaved `BGR`, `RGB`, and four-channel `BGRX`
arrays. The `BGRX` path lets Picamera2 `XRGB8888` buffers be consumed without
repacking them into a second three-channel image.

Sessions and detectors own native resources and are intentionally
non-reentrant. Use them as context managers, and use independent processes
when concurrent isolation is required.

For a custom build, pass the library path as `runtime=` to either interface.
This bypasses the CPU feature check for the packaged library because a custom
build can target different CPU features.

See the [prerecorded-video example](../../../../../examples/video/README.md) for repeatable
workload benchmarking and the [Picamera2 example](../../../../../examples/picamera2/README.md)
for live camera integration.
