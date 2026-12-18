#!/usr/bin/env bash
set -euo pipefail

packages=$1
runtime=$2
version=$(cat VERSION)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

bash tests/check_release_packages.sh build "$packages" > "$work/SHA256SUMS-build"

# Exercise the documented install using the files awaiting release.
cp --parents Makefile VERSION debian/model/SHA256SUMS "$work"
ln -s "$(realpath "$packages")" "$work/release"
PIP_CONSTRAINT="$PWD/requirements.in" make -C "$work" install-python \
    SOURCE_REVISION=test RELEASE_URL="file://$work/release"

# Compare the installed model and notices with the Debian package.
model="$work/dist/yolo26n-640"
cmp "$model/copyright" debian/model/copyright
cmp "$model/AGPL-3.0" /usr/share/common-licenses/AGPL-3.0

deb_version=$(dpkg-parsechangelog -l debian/model/changelog -SVersion)
dpkg-deb -x "$packages/arm-yolo26n-model_${deb_version}_all.deb" "$work/deb"
for file in model.bin manifest.json; do
    cmp "$model/$file" "$work/deb/usr/share/arm-yolo26n/$file"
done
{ cat "$model/copyright"; echo; cat "$model/AGPL-3.0"; } |
    cmp - "$work/deb/usr/share/doc/arm-yolo26n-model/copyright"

# Run the installed wheels against the model from the archive.
converter="$packages/arm_yolo26n_converter-$version-py3-none-any.whl"
python="$work/.venv-runtime/bin/python"
"$python" -m pip install -c requirements.in "$converter"
"$python" -I - "$model" "$runtime" <<'PY'
import hashlib
import sys
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path

import arm_yolo26n
import numpy as np
from arm_yolo26n import Yolo26Detector, Yolo26nTensorSession
from converter import export_model, write_export

package = Path(arm_yolo26n.__file__).parent
bundled = package / "lib/libarm-yolo26n.so.1"
runtime = Path(sys.argv[2])
installed = runtime / "lib/libarm-yolo26n.so.1"
assert hashlib.sha256(bundled.read_bytes()).digest() == hashlib.sha256(installed.read_bytes()).digest()
docs = runtime / "share/doc/arm-yolo26n"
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
with Yolo26Detector(model=sys.argv[1]) as detector:
    detector.detect(np.zeros((240, 300, 3), dtype=np.uint8), pixel_format="BGR")
PY

mv "$work/SHA256SUMS-build" "$packages/SHA256SUMS-build"
