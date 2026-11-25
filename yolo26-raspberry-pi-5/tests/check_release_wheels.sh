#!/usr/bin/env bash
set -euo pipefail

model=${1:?Pass the path to a converted YOLO26n model directory}
version=$(cat VERSION)
wheel="dist/packages/arm_yolo26n-$version-py3-none-manylinux_2_41_aarch64.whl"
converter="dist/packages/arm_yolo26n_converter-$version-py3-none-any.whl"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

python3 -m venv "$work/tensor"
"$work/tensor/bin/python" -m pip install -c requirements.in "$wheel" "$converter"
"$work/tensor/bin/python" -I - "$model" <<'PY'
import hashlib
import sys
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path

import arm_yolo26n
import numpy as np
from arm_yolo26n import Yolo26nTensorSession
from converter import export_model, write_export

package = Path(arm_yolo26n.__file__).parent
bundled = package / "lib/libarm-yolo26n.so.1"
installed = Path("dist/runtime/lib/libarm-yolo26n.so.1")
assert hashlib.sha256(bundled.read_bytes()).digest() == hashlib.sha256(installed.read_bytes()).digest()
docs = Path("dist/runtime/share/doc/arm-yolo26n")
assert (package / "licenses/LICENSE").read_bytes() == (docs / "LICENSE").read_bytes()
for dependency in ("cpuinfo", "fxdiv", "pthreadpool", "xnnpack"):
    licence = Path("licenses") / dependency / "LICENSE"
    assert (package / licence).read_bytes() == (docs / licence).read_bytes()
metadata = distribution("arm-yolo26n").read_text("WHEEL")
assert "Tag: py3-none-manylinux_2_41_aarch64" in metadata
assert "Root-Is-Purelib: false" in metadata
assert callable(export_model) and callable(write_export)
assert find_spec("cv2") is None
with Yolo26nTensorSession(model=sys.argv[1]) as session:
    assert bundled.samefile(session._native._library._name)
    prediction = session.execute(np.zeros(session.input_shape, dtype=np.float32))
    assert prediction.shape == session.output_shape and np.isfinite(prediction).all()
PY

python3 -m venv "$work/images"
"$work/images/bin/python" -m pip install -c requirements.in "${wheel}[images]"
"$work/images/bin/python" -I - "$model" <<'PY'
import sys

import numpy as np
from arm_yolo26n import Yolo26Detector

with Yolo26Detector(model=sys.argv[1]) as detector:
    detector.detect(np.zeros((240, 300, 3), dtype=np.uint8), pixel_format="BGR")
PY
