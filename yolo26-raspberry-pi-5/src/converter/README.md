# YOLO26n model converter

Use Python 3.13 and the PyTorch checkpoint from your YOLO26n training run,
typically `weights/best.pt`.

From `yolo26-raspberry-pi-5/`, run the converter with a new output directory.

```sh
make model CHECKPOINT=/path/to/weights/best.pt MODEL=dist/models/my-model
```

The default input size is 640 × 640. To change it, set `RESOLUTION` to
320, 480, 800, 960 or 1280.

Copy the directory containing `model.bin` and `manifest.json` to the Pi if
needed. Pass its path as `model=` to the [Python API](../runtime/api/python/arm_yolo26n/README.md).

## Python API

To convert on another machine, download the converter wheel from
[Releases](https://github.com/arm/Optimized-Runtimes/releases) and install it
from the download directory.

```sh
python3.13 -m venv .venv-converter
.venv-converter/bin/python -m pip install ./arm_yolo26n_converter-*.whl
```

Run this example with `.venv-converter/bin/python` to create the same files.

```python
from pathlib import Path

from converter import export_model, write_export

model = export_model(Path("/path/to/weights/best.pt"), resolution=640)
write_export(Path("dist/models/my-model"), model)
```
