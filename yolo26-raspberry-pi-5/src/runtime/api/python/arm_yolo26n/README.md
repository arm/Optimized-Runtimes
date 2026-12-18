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

Install from the [checkout](../../../../../README.md#installing-the-python-api),
[wheel](#install-from-a-release) or [Debian packages](../../../../../README.md#installing-the-debian-packages).
For the Debian model, use `model="/usr/share/arm-yolo26n/"` in the examples below.

## Raw tensor execution

Use `Yolo26nTensorSession` when integrating with an existing tensor pipeline:

```python
import numpy as np

from arm_yolo26n import Yolo26nTensorSession

with Yolo26nTensorSession(model="dist/yolo26n-640") as session:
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

Replace the blank frame with your own uint8 RGB image.

```python
import numpy as np
from arm_yolo26n import Yolo26Detector

frame = np.zeros((640, 640, 3), dtype=np.uint8)
with Yolo26Detector(model="dist/yolo26n-640") as detector:
    result = detector.detect(frame, pixel_format="RGB")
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

## Install from a release

Put the runtime wheel, model archive and its `.sha256` file from the same
[release](https://github.com/arm/Optimized-Runtimes/releases) in an empty directory.
On 64-bit Raspberry Pi OS Trixie, run these commands there in an active
[Python 3.13 virtual environment](https://docs.python.org/3.13/tutorial/venv.html#creating-virtual-environments).

```sh
python -m pip install ./arm_yolo26n-*.whl
sha256sum --check arm-yolo26n-model-*.tar.gz.sha256 &&
  mkdir -p dist/yolo26n-640 &&
  tar -xzf arm-yolo26n-model-*.tar.gz -C dist/yolo26n-640
```

If you have a converted model, install just the wheel and pass the model
directory as `model=`. The optional `images` extra adds OpenCV for video and overlays.
