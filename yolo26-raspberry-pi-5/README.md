---
license: apache-2.0
pipeline_tag: object-detection
base_model: yolo26n
tags:
  - arm
  - arm-optimized
  - edge-linux
  - raspberry-pi-5
  - xnnpack
---

# Arm Runtime for YOLO26 on Raspberry Pi 5

## About

This runtime runs YOLO26n on Raspberry Pi 5 with Raspberry Pi OS Trixie. It is
a fixed-graph implementation that uses model-specific memory planning, custom
operators, and operator fusion to maximize throughput on the Raspberry Pi CPU.

The runtime supports the pretrained YOLO26n model and compatible fine-tuned
variants at square resolutions of 320, 480, 640, 800, 960, and 1280 pixels.

## Performance

The following YOLO26n results were measured on Raspberry Pi 5 at 640x640,
batch 1, against the 128-image, 1,025-instance
[`coco-128-by-sa`](https://huggingface.co/datasets/Arm/coco-128-by-sa/tree/97d6ea181e9dd0784db880b705e426ad23d424e1)
published dataset revision. Inference time excludes
preprocessing and postprocessing.

| Runtime | Inference (ms/image) | mAP50-95 |
| --- | ---: | ---: |
| Arm Runtime (this project) | 36.60 | 0.4863 |
| NCNN | 67.20 | 0.4902 |
| MNN | 90.90 | 0.4753 |
| OpenVINO | 102.00 | 0.4812 |
| ONNX Runtime | 126.90 | 0.4812 |
| ExecuTorch | 136.90 | 0.4880 |

See the [performance baseline](benchmarks/reporting/baseline.md) for the Arm
Runtime measurement and host context.

## Quick start

### Prerequisites

On 64-bit Raspberry Pi OS Trixie, install the required packages:

```bash
sudo apt update
sudo apt install --yes --no-install-recommends \
  ca-certificates \
  curl \
  git \
  libgl1 \
  libglib2.0-0t64 \
  make \
  patch \
  python3 \
  python3-venv \
  tar \
  gzip
```

Clone the repository:

```bash
git clone https://github.com/arm/Optimized-Runtimes.git
cd Optimized-Runtimes/yolo26-raspberry-pi-5
```

### Run an example

Run object detection on a sample video using the pretrained YOLO26n checkpoint:

```bash
make example-video
```

For a fine-tuned checkpoint, your own video, or live camera input, see
[Usage](#usage).

### Run the benchmark

Run the [Ultralytics benchmark harness](https://docs.ultralytics.com/guides/raspberry-pi/#raspberry-pi-5-yolo26-benchmarks)
using this runtime:

```bash
make ultralytics-benchmark
```

See the [Ultralytics benchmark documentation](benchmarks/ultralytics/README.md)
for configuration options.

## Usage

### Installing the Python API

Install the runtime and pretrained 640 × 640 model for your own Python scripts.

```sh
make install-python
```

Use `model="dist/yolo26n-640"` in your script and run it with
`.venv-runtime/bin/python my_script.py`. See the [Python guide](src/runtime/api/python/arm_yolo26n/README.md)
for examples and installation without cloning the repository.

### Installing the Debian packages

For system Python on 64-bit Raspberry Pi OS Trixie, download these three
`.deb` files from the same [release](https://github.com/arm/Optimized-Runtimes/releases)
and install them from the download directory.

```sh
sudo apt install ./libarm-yolo26n1_*.deb ./python3-arm-yolo26n_*.deb \
  ./arm-yolo26n-model_*.deb
```

Use `model="/usr/share/arm-yolo26n/"` or omit the model package and pass
your own converted model directory.

For C or C++, install the matching `libarm-yolo26n-dev` package and use
`pkg-config --cflags --libs arm-yolo26n`. See the [Debian build guide](debian/README.md)
to build the packages yourself.

### Acquiring a runtime

The examples and benchmark download the matching release if the runtime is
missing from `dist/runtime/`. You can also [build it from source](src/runtime/README.md#building).

### Acquiring a model

The examples and benchmark download and convert the pretrained `yolo26n.pt`
at 640 × 640 by default. To use your own checkpoint, pass it to `example-video`
or `example-camera` and choose a new directory for the converted model.

```bash
make example-video CHECKPOINT=/path/to/weights/best.pt MODEL=dist/models/my-model
```

See the [converter guide](src/converter/README.md) for other resolutions
and conversion on another machine.

## Examples and benchmarks

- [Object detection on prerecorded video](examples/video/README.md)
- [Object detection on live video from a Raspberry Pi Camera](examples/picamera2/README.md)
- [Ultralytics benchmark](benchmarks/ultralytics/README.md)

## Other information

Run `make help` for other useful commands.

### Project layout

- `src/converter/` - Converts compatible YOLO26n PyTorch checkpoints into the runtime model format.
- `src/runtime/` - Implements the fixed YOLO26n runtime.
- `src/runtime/patches/` - Contains project changes to XNNPACK and pthreadpool.
- `src/runtime/api/python/arm_yolo26n/` - Provides the Python API.
- `examples/` - Contains prerecorded-video and live-camera examples.
- `benchmarks/ultralytics/` - Integrates the runtime with the Ultralytics benchmark.
