# YOLO26n model converter

The converter turns a compatible YOLO26n PyTorch checkpoint into the
`model.bin` and `manifest.json` files consumed by the native runtime. It uses
the Python 3.13 standard library and does not import Torch or Ultralytics.

Export and validate a checkpoint from the `yolo26-raspberry-pi-5/` runtime
directory:

```sh
make model RESOLUTION=640 CHECKPOINT=/absolute/yolo26n.pt
make model-check RESOLUTION=640 CHECKPOINT=/absolute/yolo26n.pt
```

Supported resolutions are 320, 480, 640, 800, 960, and 1280. Each converted
model has one static input resolution. The same native runtime library can
execute models at any supported resolution.

## Python API

The runtime packages run a converted model on the Pi. The separate converter
wheel lets you prepare that model on a machine with Python 3.13. Install it
from the directory containing the wheel (`dist/packages/` after `make release`).

```sh
python3.13 -m venv .venv-converter
.venv-converter/bin/python -m pip install ./arm_yolo26n_converter-0.2.0-py3-none-any.whl
```

Run the following with `.venv-converter/bin/python`, using the path to your
[training checkpoint](#fine-tuned-checkpoints).

```python
from pathlib import Path

from converter import export_model, write_export

exported = export_model(Path("weights/best.pt"), resolution=640)
write_export(Path("best_arm_yolo26n_pi5_model"), exported)
```

`export_model` returns an `ExportedModel` without writing files. `write_export`
atomically creates the output directory and rejects an existing one. Copy the
directory containing `model.bin` and `manifest.json` to the Pi and pass its
path as `model=` to the [Python API](../runtime/api/python/arm_yolo26n/README.md).

The Ultralytics integration uses the existing module import, which is also supported.

```python
from converter.export_yolo26n import export_model, write_export
```

### Fine-tuned checkpoints

Use the PyTorch checkpoint from your YOLO26n training run, typically
`weights/best.pt` in the training output directory. The converter requires a
`model` entry and intact BatchNorm modules.

## Conversion pipeline

1. `checkpoint_decoder` reads the supported Torch archive without importing
   executable model code.
2. `model_validation` validates the model type, operator topology, routing,
   tensor inventory, class labels, and detection-head geometry required by the
   fixed runtime.
3. `weight_lowering` folds BatchNorm, converts convolution layouts, and
   creates the split projections used by the runtime.
4. `model_format` serializes the named weight slots, resolution, and class
   metadata to `model.bin`.
5. `export_yolo26n` publishes `model.bin` and `manifest.json` together.
