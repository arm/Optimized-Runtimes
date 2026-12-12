#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
venv=${1:-"$repo/benchmarks/ultralytics/.venv"}
offline=${2:-}
api_wheel=${3:-}
python=${PYTHON:-python3}
pip_flags=()

# Source builds need the validated host. Offline installs use prebuilt wheels;
# pip checks their interpreter/platform tags and the worker selects the target.
if [[ -z "$offline" ]]; then
  if [[ $(uname -m) != aarch64 ]]; then
    printf 'error: the optimized runtime requires aarch64\n' >&2
    exit 1
  fi
  if [[ ! -r /etc/os-release ]] || ! grep -q '^VERSION_CODENAME=trixie$' /etc/os-release; then
    printf 'error: the validated workflow requires Debian/Raspberry Pi OS trixie\n' >&2
    exit 1
  fi
  if [[ ! -r /proc/device-tree/model ]] || ! grep -q 'Raspberry Pi 5' /proc/device-tree/model; then
    printf 'error: the optimized runtime is validated on Raspberry Pi 5\n' >&2
    exit 1
  fi
fi

"$python" -m venv --clear "$venv"
if [[ -n "$offline" ]]; then
  # Both arguments are attempt-local paths supplied by the queued benchmark.
  test -f "$api_wheel"
  PIP_CONFIG_FILE=/dev/null "$venv/bin/python" -m pip --isolated install \
    --no-index --find-links "$offline/wheels" --require-hashes \
    --only-binary=:all: --no-cache-dir --no-compile -r "$offline/requirements.txt"
  pip_flags=(--no-index --no-cache-dir --no-compile)
else
  wheel_directory=$(mktemp -d)
  trap 'rm -rf "$wheel_directory"' EXIT
  PIP_CONFIG_FILE=/dev/null "$venv/bin/python" -m pip install --require-hashes \
    --requirement "$repo/requirements-build.txt"
  PIP_CONFIG_FILE=/dev/null "$venv/bin/python" -m pip wheel --no-deps --no-build-isolation \
    --wheel-dir "$wheel_directory" "$repo"
  PIP_CONFIG_FILE=/dev/null "$venv/bin/python" -m pip install --require-hashes \
    --requirement "$repo/benchmarks/ultralytics/requirements.txt"
  api_wheel=("$wheel_directory"/arm_yolo26n-*.whl)
fi
PIP_CONFIG_FILE=/dev/null "$venv/bin/python" -m pip install \
  --no-deps "${pip_flags[@]}" "${api_wheel[@]}"

site=$("$venv/bin/python" - <<'PY'
import site
print(site.getsitepackages()[0])
PY
)
install -m 0644 "$repo/benchmarks/ultralytics/arm_yolo26n_pi5_backend.py" \
  "$site/ultralytics/nn/backends/arm_yolo26n_pi5.py"

integration_patch="$repo/benchmarks/ultralytics/patches/ultralytics-8.4.108-arm-yolo26-pi5.patch"
if patch --dry-run --forward -p1 -d "$site" < "$integration_patch" >/dev/null; then
  patch --forward -p1 -d "$site" < "$integration_patch"
elif ! patch --dry-run --reverse -p1 -d "$site" < "$integration_patch" >/dev/null; then
  printf 'error: Ultralytics 8.4.108 integration patch does not apply cleanly\n' >&2
  exit 1
fi

if [[ -n "$offline" ]]; then
  # Ultralytics requests a plotting font even with plots=False. Suppress this
  # unused network lookup only in the disposable, offline environment.
  "$venv/bin/python" - "$site/ultralytics/data/utils.py" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
lookup = '    check_font("Arial.ttf" if is_ascii(data["names"]) else "Arial.Unicode.ttf")  # download fonts\n'
text = path.read_text()
assert text.count(lookup) == 1, "pinned Ultralytics font lookup changed"
path.write_text(text.replace(lookup, ""))
PY
fi

"$venv/bin/python" - <<'PY'
import ultralytics

assert ultralytics.__version__ == "8.4.108", ultralytics.__version__
from arm_yolo26n import Yolo26nTensorSession
from ultralytics.nn.backends import ArmYolo26nPi5Backend

assert Yolo26nTensorSession is not None
assert ArmYolo26nPi5Backend is not None
print("installed ArmYolo26nPi5Backend")
PY
