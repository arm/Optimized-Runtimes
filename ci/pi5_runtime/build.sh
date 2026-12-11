#!/bin/sh
# Run only inside the network-disabled native build container after configure.sh.
set -eu
test "$#" = 1
output=$1
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
project="$root/source/yolo26-raspberry-pi-5"
test "$(uname -m)" = aarch64
test -f "$root/source-info.json"
test -f "$root/inputs/yolo26n.pt"
test -d "$output"
work=/work

test -f "$work/runtime/CMakeCache.txt"
# CMake already acquired and patched dependencies during the isolated configure
# stage. Reconfigure offline through the same project, using its retained state.
cmake -S "$project/src/runtime" -B "$work/runtime" -DFETCHCONTENT_FULLY_DISCONNECTED=ON

cmake --build "$work/runtime" --parallel "$(getconf _NPROCESSORS_ONLN)"
ctest --test-dir "$work/runtime" --output-on-failure --tests-regex '^yolo26n_runtime_binary$'

mkdir -p "$output/runtime/lib" "$output/bin" "$output/models" "$output/inputs"
cp -L "$work/runtime/libarm-yolo26n.so.0" "$output/runtime/lib/libarm-yolo26n.so.0"
test -f "$work/runtime/yolo26n_runtime_api_test"
for target in yolo26n_runtime_api_test yolo26n_handoff_checks yolo26n_operator_checks \
    yolo26n_allocation_checks yolo26n_schedule_facts; do
  if test -f "$work/runtime/$target"; then
    cp "$work/runtime/$target" "$output/bin/$target"
  fi
done
if grep -q '^YOLO26N_VERIFY_COMPONENTS_ONLY:BOOL=' "$work/runtime/CMakeCache.txt"; then
  cmake -S "$project/src/runtime" -B "$work/components" \
    -DYOLO26N_VERIFY_COMPONENTS_ONLY=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_ASM_COMPILER=gcc-14 \
    -DCMAKE_EXE_LINKER_FLAGS=-static-libubsan
  cmake --build "$work/components" --parallel "$(getconf _NPROCESSORS_ONLN)"
  cp "$work/components/verification/yolo26n_component_checks" "$output/bin/"
fi

# Conversion is repository code plus the builder image's NumPy, not a released
# runtime download. Keep all six supported resolutions for the behavior suites.
for resolution in 320 480 640 800 960 1280; do
  PYTHONPATH="$project/src" python3 -m converter.export_yolo26n \
    --checkpoint "$root/inputs/yolo26n.pt" --resolution "$resolution" \
    --output-dir "$output/models/yolo26n-$resolution"
done
cp -R "$root/source" "$output/source"
cp "$root/inputs/yolo26n.pt" "$output/inputs/yolo26n.pt"
cp "$root/source-info.json" "$output/provenance.json"
cp "$work/runtime/libarm-yolo26n.map" "$output/runtime/"
cp "$work/runtime/CMakeCache.txt" "$output/runtime/"
cp /opt/loom/build-packages.tsv "$output/runtime/"

python3 - "$output" <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy

output = Path(sys.argv[1])
provenance = json.loads((output / 'provenance.json').read_text())
tests = {
    key: 'bin/' + name
    for key, name in {
        'runtime_api': 'yolo26n_runtime_api_test',
        'handoff': 'yolo26n_handoff_checks',
        'operators': 'yolo26n_operator_checks',
        'allocation': 'yolo26n_allocation_checks',
        'schedule': 'yolo26n_schedule_facts',
        'components': 'yolo26n_component_checks',
    }.items()
    if (output / 'bin' / name).is_file()
}
provenance['build_environment'] = {
    'gcc': subprocess.check_output(['gcc-14', '--version'], text=True).splitlines()[0],
    'cmake': subprocess.check_output(['cmake', '--version'], text=True).splitlines()[0],
    'python': sys.version, 'numpy': numpy.__version__,
    'production_build_type': 'Release',
    'verification_build_type': 'RelWithDebInfo, undefined sanitizer; static sanitizer runtime',
}
(output / 'provenance.json').write_text(json.dumps(provenance, sort_keys=True, indent=2) + '\n')
runtime = 'runtime/lib/libarm-yolo26n.so.0'
manifest = {
    'schema_version': 'loom.pi5-runtime-regression-package/v1',
    'source_repository': provenance['repository'],
    'source_revision': provenance['revision'],
    'source_root': 'source/yolo26-raspberry-pi-5',
    'runtime_library': runtime,
    'runtime_sha256': hashlib.sha256((output / runtime).read_bytes()).hexdigest(),
    'native_tests': tests,
    'models': [f'models/yolo26n-{size}' for size in (320, 480, 640, 800, 960, 1280)],
    'checkpoint': 'inputs/yolo26n.pt',
    'dependency_snapshot_sha256': provenance['dependency_snapshot_sha256'],
}
(output / 'package.json').write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n')
PY
