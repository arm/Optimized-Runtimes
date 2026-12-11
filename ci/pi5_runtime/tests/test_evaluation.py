"""Behavior checks with only expensive native/validation commands substituted."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import base64
import csv
from pathlib import Path
import platform
import sys
import tarfile
import zipfile

import pytest

spec = importlib.util.spec_from_file_location("runtime_target_runner", Path(__file__).parents[1] / "target_runner.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def file(path, content, executable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    path.chmod(0o700 if executable else 0o600)
    return path


def archive(root, output):
    with tarfile.open(output, "w:gz" if output.name.endswith(".gz") else "w:") as stream:
        for path in sorted(root.rglob("*")):
            stream.add(path, arcname=path.relative_to(root), recursive=False)


def wheel(root, name, version, modules):
    """Build a small valid wheel for an external ML/test dependency fixture."""
    directory = name.replace("-", "_") + "-" + version + ".dist-info"
    members = {path: content.encode() for path, content in modules.items()}
    members[directory + "/METADATA"] = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n".encode()
    members[directory + "/WHEEL"] = b"Wheel-Version: 1.0\nGenerator: fixture\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    record = io.StringIO()
    writer = csv.writer(record)
    for path, raw in members.items():
        checksum = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")
        writer.writerow((path, "sha256=" + checksum, len(raw)))
    writer.writerow((directory + "/RECORD", "", ""))
    members[directory + "/RECORD"] = record.getvalue().encode()
    target = root / "wheels" / f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w") as stream:
        for path, raw in members.items():
            stream.writestr(path, raw)
    return target


def environment_bundle(directory, destination, *, failed_sample=False, broken=None):
    """Use real venv/pip; replace only expensive third-party ML execution."""
    root = directory / "environment-package"
    validator = """from types import SimpleNamespace
class DetectionValidator:
    def __init__(self, args):
        self.args = args
        assert args['plots'] is False
        from ultralytics.data.utils import check_det_dataset
        assert check_det_dataset({'names': ['object']}) == {'names': ['object']}
        self.seen = 128
        self.metrics = SimpleNamespace(results_dict={'metrics/mAP50-95(B)': 0.73})
        self.speed = {'inference': float(args['name'][-1]) + 35}
    def __call__(self):
        if FAIL_SAMPLE and self.args['name'] == 'sample-2':
            raise ValueError('external validation failed')
""".replace("FAIL_SAMPLE", repr(failed_sample))
    packages = {
        "ultralytics": ("8.4.108", {
            "ultralytics/__init__.py": "__version__ = '8.4.108'\n",
            "ultralytics/probe.py": "old\n",
            "ultralytics/data/utils.py": '''def check_font(*args): raise AssertionError("unexpected font lookup")
def is_ascii(names): return True
def check_det_dataset(data):
    check_font("Arial.ttf" if is_ascii(data["names"]) else "Arial.Unicode.ttf")  # download fonts
    return data
''',
            "ultralytics/nn/backends/__init__.py": "",
            "ultralytics/models/yolo/detect/__init__.py": validator,
            "ultralytics/utils/__init__.py": """import json
from pathlib import Path
class YAML:
    @staticmethod
    def load(path): return {}
    @staticmethod
    def save(path, data): Path(path).write_text(json.dumps(data))
""",
        }),
        "torch": ("2.14.1", {"torch/__init__.py": "__version__ = '2.14.1'\ndef set_num_threads(n): assert n == 4\n"}),
        "numpy": ("2.5.2", {"numpy/__init__.py": "__version__ = '2.5.2'\n"}),
        "torchvision": ("0.29.1", {"torchvision/__init__.py": "__version__ = '0.29.1'\n"}),
        "pytest": ("9.1.1", {"pytest/__init__.py": "", "pytest/__main__.py": """import os, pathlib, sys
assert sys.prefix != sys.base_prefix
assert pathlib.Path(os.environ['YOLO26N_E2E_RUNTIME']).is_file()
assert len(os.environ['YOLO26N_E2E_MODELS'].split(':')) == 6
print('end-to-end external tests completed')
"""}),
    }
    wheels = [wheel(root, name, version, modules) for name, (version, modules) in packages.items()]
    for filename, names in (("requirements.txt", packages.keys() - {"pytest"}),
                            ("requirements-tests.txt", ["pytest"])):
        file(root / filename, "".join(f"{name}=={packages[name][0]} --hash=sha256:{runner.digest(next(path for path in wheels if path.name.startswith(name + '-')))}\n"
                                       for name in sorted(names)))
    runner.save(root / "environment.json", {
        "schema_version": "loom.pi5-runtime-regression-environment/v1",
        "source_revision": "b" * 40,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "platform": "linux-" + platform.machine(),
        "requirements_sha256": {name: runner.digest(root / name) for name in ("requirements.txt", "requirements-tests.txt")},
        "wheels": [{"filename": path.name, "sha256": runner.digest(path), "bytes": path.stat().st_size} for path in wheels],
    })
    if broken == "missing-wheel":
        wheels[0].unlink()
    elif broken == "changed-wheel":
        wheels[0].write_bytes(b"changed wheel bytes")
    archive(root, destination)


def example(tmp_path, monkeypatch, *, role="candidate", failed_check=False, failed_sample=False):
    package = tmp_path / "staged"
    source = package / "source/yolo26-raspberry-pi-5"
    models = []
    for resolution in (320, 480, 640, 800, 960, 1280):
        name = f"models/yolo26n-{resolution}"
        file(package / name / "manifest.json", json.dumps({"model": {"input_shape": [1, 3, resolution, resolution]}}))
        file(package / name / "model.bin", "converted fixture")
        models.append(name)
    runtime = file(package / "runtime/lib/libarm-yolo26n.so.0", "exact built library")
    file(package / "inputs/yolo26n.pt", "frozen checkpoint")
    native_tests = {}
    names = ("runtime_api",) if role == "baseline" else ("runtime_api", "handoff", "operators", "allocation", "components")
    for name in names:
        native_tests[name] = "bin/" + name
        file(package / native_tests[name], "#!/bin/sh\nprintf '%s\\n' \"$@\"\n" +
             ("exit 3\n" if failed_check and name == "handoff" else "exit 0\n"), True)
    file(package / "package.json", json.dumps({"schema_version": runner.PACKAGE_SCHEMA,
        "source_revision": "a" * 40, "source_root": "source/yolo26-raspberry-pi-5",
        "runtime_library": "runtime/lib/libarm-yolo26n.so.0", "runtime_sha256": hashlib.sha256(runtime.read_bytes()).hexdigest(),
        "checkpoint": "inputs/yolo26n.pt", "models": models, "native_tests": native_tests}))
    file(source / "benchmarks/ultralytics/arm_yolo26n_pi5_backend.py", "# source backend\n")
    file(source / "benchmarks/ultralytics/patches/ultralytics-8.4.108-arm-yolo26-pi5.patch",
         "--- a/ultralytics/probe.py\n+++ b/ultralytics/probe.py\n@@ -1 +1 @@\n-old\n+new\n")
    work = tmp_path / "work"
    work.mkdir()
    environment_bundle(tmp_path, work / "environment.tar.gz", failed_sample=failed_sample)
    archive(package, work / "package.tar.gz")
    dataset = tmp_path / "dataset"
    file(dataset / "data.yaml", "path: original\nval: images\n")
    archive(dataset, work / "dataset.tar")
    file(work / "checkpoint.pt", "frozen checkpoint")
    file(work / "contract.json", json.dumps({"schema_version": runner.CONTRACT_SCHEMA,
        "source_revision": "a" * 40, "role": role, "benchmark_repetitions": 3,
        "input_size": 640, "batch_size": 1, "threads": 4, "ultralytics_version": "8.4.108",
        "dataset_yaml": "benchmark.yaml", "environment_sha256": runner.digest(work / "environment.tar.gz")}))
    inputs = []
    for path, media in ((work / "package.tar.gz", runner.PACKAGE_TYPE), (work / "dataset.tar", runner.DATASET_TYPE),
                        (work / "checkpoint.pt", runner.CHECKPOINT_TYPE), (work / "contract.json", runner.CONTRACT_TYPE),
                        (work / "environment.tar.gz", runner.ENVIRONMENT_TYPE)):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        inputs.append({"path": str(path), "media_type": media, "sha256": digest,
                       "artifact_id": "artifact_" + digest, "bytes": path.stat().st_size})
    return work, {"output_directory": str(work / "outputs"), "inputs": inputs,
                  "task": {"task_id": "task_fixture", "budget": {"timeout_seconds": 60}}}, runtime


@pytest.mark.parametrize("role", ["baseline", "candidate"])
def test_full_regression_uses_exact_library_all_resolutions_and_clean_validation_children(tmp_path, monkeypatch, role):
    work, context, runtime = example(tmp_path, monkeypatch, role=role)
    result = runner.evaluate(context, work)
    assert result["status"] == "completed", result
    assert result["qualification"] == "passed"
    assert result["runtime_library"]["sha256"] == hashlib.sha256(runtime.read_bytes()).hexdigest()
    assert result["performance"]["median_inference_ms"] == 37
    assert [sample["speed"]["inference"] for sample in result["samples"]] == [36, 37, 38]
    assert all(sample["accuracy"]["metrics/mAP50-95(B)"] == .73 for sample in result["samples"])
    assert len([name for name in result["checks"] if name.startswith("runtime_api_")]) == 6
    if role == "candidate":
        assert (work / "outputs/allocation_cold_320.log").read_text().endswith("cold\n")
        assert (work / "outputs/allocation_warm_640.log").read_text().endswith("warm\n")
        assert result["checks"]["handoff_1280"]["status"] == "passed"
    else:
        assert result["checks"]["allocation_cold_640"]["status"] == "not_available_in_revision"
    assert (work / "site/ultralytics/probe.py").read_text() == "new\n"
    installed = result["python_environment"]["installed"]
    assert Path(installed["executable"]).is_relative_to(work / "venv")
    assert installed["packages"]["ultralytics"] == "8.4.108"
    package_path = Path(json.loads((work / "outputs/python-environment.log").read_text())[0])
    assert package_path.is_relative_to(work / "venv")
    assert (package_path / "probe.py").read_text() == "old\n"
    assert "include-system-site-packages = false" in (work / "venv/pyvenv.cfg").read_text()
    assert (work / "dataset/data.yaml").read_text().startswith("path: original")
    assert str(work / "dataset") in (work / "dataset/benchmark.yaml").read_text()


def test_failed_qualification_retains_results_and_does_not_disguise_execution_as_correctness(tmp_path, monkeypatch):
    work, context, _ = example(tmp_path, monkeypatch, failed_check=True)
    result = runner.evaluate(context, work)
    assert result["status"] == "completed"
    assert result["qualification"] == "failed"
    assert result["checks"]["handoff_640"]["exit_code"] == 3
    assert len(result["samples"]) == 3
    assert (work / "outputs/handoff_640.log").is_file()


def test_failed_validation_preserves_partial_measurements_and_diagnostics(tmp_path, monkeypatch):
    work, context, _ = example(tmp_path, monkeypatch, failed_sample=True)
    result = runner.evaluate(context, work)
    assert result["status"] == "failed"
    assert len(result["samples"]) == 1
    assert "external validation failed" in (work / "outputs/sample-2.log").read_text()
    assert result["environment"]["after"]
    assert json.loads((work / "outputs/regression.json").read_bytes()) == result
