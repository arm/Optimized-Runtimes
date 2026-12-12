"""Run the real staging/venv/benchmark/recorder path, substituting only ML wheels."""

import base64
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import platform
import shutil
import sys
import tarfile
import zipfile

import pytest

spec = importlib.util.spec_from_file_location("runtime_target_runner", Path(__file__).parents[1] / "target_runner.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
BENCHMARKS = Path(__file__).parents[3] / "yolo26-raspberry-pi-5/benchmarks"


def file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def archive(root, output):
    with tarfile.open(output, "w:gz") as stream:
        for path in sorted(root.rglob("*")):
            stream.add(path, arcname=path.relative_to(root), recursive=False)


def wheel(root, name, modules):
    version = "8.4.108" if name == "ultralytics" else "1.0.0"
    directory = name + "-" + version + ".dist-info"
    members = {path: content.encode() for path, content in modules.items()}
    members[directory + "/METADATA"] = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n".encode()
    members[directory + "/WHEEL"] = b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    if name == "ultralytics":
        members[directory + "/entry_points.txt"] = b"[console_scripts]\nyolo = ultralytics.cfg:entrypoint\n"
    record = io.StringIO()
    writer = csv.writer(record)
    for path, raw in members.items():
        checksum = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")
        writer.writerow((path, "sha256=" + checksum, len(raw)))
    writer.writerow((directory + "/RECORD", "", ""))
    members[directory + "/RECORD"] = record.getvalue().encode()
    target = root / f"{name}-{version}-py3-none-any.whl"
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w") as stream:
        for path, raw in members.items():
            stream.writestr(path, raw)
    return target


def environment_bundle(directory, destination, *, failed_sample=False, broken=False):
    root = directory / "environment-package"
    validator = '''import json, os
from pathlib import Path
from types import SimpleNamespace
class DetectionValidator:
    def __init__(self, args):
        self.args = args
        self.callback = None
        assert args['plots'] is False and args['batch'] == 1 and args['imgsz'] == 640
        assert args['workers'] == 0 and args['mode'] == 'val'
        from ultralytics.data.utils import check_det_dataset
        check_det_dataset({'names': ['object']})
        assert 'path: ' in Path(args['data']).read_text()
        descriptor = json.loads((Path(args['model']) / 'arm-yolo26n-pi5.yaml').read_text())
        assert Path(descriptor['runtime']).read_text() == 'exact built library'
        self.seen = 128
        self.metrics = SimpleNamespace(nt_per_class=SimpleNamespace(sum=lambda: 929))
        self.speed = {'preprocess': 1.0, 'inference': float(args['name'][-1]) + 35, 'postprocess': 2.0}
    def add_callback(self, name, callback):
        assert name == 'on_val_start'
        self.callback = callback
    def __call__(self):
        self.callback(self)
        if FAIL_SAMPLE and self.args['name'] == 'sample-2':
            raise ValueError('external validation failed')
        print('validator pid=' + str(os.getpid()))
        return {'metrics/mAP50-95(B)': .73}
'''.replace("FAIL_SAMPLE", repr(failed_sample))
    packages = {
        "ultralytics": {
            "ultralytics/__init__.py": """from types import SimpleNamespace
__version__ = '8.4.108'
class YOLO:
    def __init__(self, model, task):
        self.model, self.task, self.callbacks = model, task, {}
    def add_callback(self, name, callback):
        self.callbacks[name] = callback
    def val(self, **overrides):
        from ultralytics.models.yolo.detect import DetectionValidator
        validator = DetectionValidator(args={'model': self.model, 'task': self.task, 'mode': 'val', **overrides})
        validator.add_callback('on_val_start', self.callbacks['on_val_start'])
        accuracy = validator()
        self.callbacks['on_val_end'](validator)
        return SimpleNamespace(results_dict=accuracy, speed=validator.speed, nt_per_class=validator.metrics.nt_per_class)
""",
            "ultralytics/cfg/__init__.py": """import ast
def parse_key_value_pair(argument):
    key, value = argument.split('=', 1)
    try: value = ast.literal_eval(value)
    except (ValueError, SyntaxError): pass
    return key, value
""",
            "ultralytics/probe.py": "old\n",
            "ultralytics/data/utils.py": '''def check_font(*args): raise AssertionError("unexpected font lookup")
def is_ascii(names): return True
def check_det_dataset(data):
    check_font("Arial.ttf" if is_ascii(data["names"]) else "Arial.Unicode.ttf")  # download fonts
    return data
''',
            "ultralytics/nn/backends/__init__.py": "",
            "ultralytics/models/yolo/detect/__init__.py": validator,
        },
        "torch": {"torch/__init__.py": "def set_num_threads(n): assert n == 4\n"},
    }
    wheels = [wheel(root / "wheels", name, modules) for name, modules in packages.items()]
    file(root / "requirements.txt", "".join(
        f"{path.name.split('-')[0]}=={path.name.split('-')[1]} --hash=sha256:{runner.digest(path)}\n" for path in wheels))
    runner.save(root / "environment.json", {
        "schema_version": "loom.pi5-runtime-regression-environment/v1",
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "platform": "linux-" + platform.machine(),
        "requirements_sha256": {"requirements.txt": runner.digest(root / "requirements.txt")},
        "wheels": [{"filename": path.name, "sha256": runner.digest(path), "bytes": path.stat().st_size} for path in wheels],
    })
    if broken:
        wheels[0].write_bytes(b"changed wheel")
    archive(root, destination)


def example(tmp_path, monkeypatch, *, role="candidate", failed_sample=False, broken_environment=False, bad_build=False, wrong_resolution=False):
    program = tmp_path / "program"
    shutil.copytree(BENCHMARKS, program / "benchmarks", ignore=shutil.ignore_patterns(".venv", "output", "__pycache__"))
    monkeypatch.setattr(runner, "__file__", str(program / "target_runner.py"))
    # Use a tiny stand-in for the external integration patch, not our benchmark.
    file(program / "benchmarks/ultralytics/patches/ultralytics-8.4.108-arm-yolo26-pi5.patch",
         "--- a/ultralytics/probe.py\n+++ b/ultralytics/probe.py\n@@ -1 +1 @@\n-old\n+new\n")
    release = tmp_path / "release-package"
    runtime = file(release / "lib/libarm-yolo26n.so.0.1.0", "exact built library")
    (release / "lib/libarm-yolo26n.so.0").symlink_to(runtime.name)
    wheel(release / "python", "arm_yolo26n", {"arm_yolo26n/__init__.py": "# packaged API\n"})
    package = tmp_path / "github-artifact"
    name = "arm-yolo26n-0.1.0-rpi5-trixie-arm64.tar.gz"
    target = package / "dist/packages" / name
    target.parent.mkdir(parents=True)
    archive(release, target)
    file(target.with_name(name + ".sha256"), runner.digest(target) + "  " + name + "\n")
    checkpoint = "frozen checkpoint"
    model = package / "dist/models/yolo26n-640"
    file(model / "model.bin", "converted fixture")
    runner.save(model / "manifest.json", {"kind": "yolo26n-exported-model", "version": 1,
        "model": {"input_shape": [1, 3, 320, 320] if wrong_resolution else [1, 3, 640, 640],
                  "checkpoint_sha256": hashlib.sha256(checkpoint.encode()).hexdigest()},
        "artifact": {"sha256": runner.digest(model / "model.bin")}})
    runner.save(package / "build/ci/build-info.json", {"repository": "arm/Optimized-Runtimes",
        "built_sha": "b" * 40 if bad_build else "a" * 40, "run_id": "123", "run_attempt": 2})
    work = tmp_path / "work"
    work.mkdir()
    with zipfile.ZipFile(work / "package.zip", "w") as stream:
        for path in package.rglob("*"):
            if path.is_file():
                stream.write(path, path.relative_to(package))
    environment_bundle(tmp_path, work / "environment.tar.gz", failed_sample=failed_sample, broken=broken_environment)
    dataset = tmp_path / "dataset-package"
    file(dataset / "data.yaml", "path: original\nval: images\n")
    archive(dataset, work / "dataset.tar.gz")
    file(work / "checkpoint.pt", checkpoint)
    runner.save(work / "contract.json", {"schema_version": runner.CONTRACT_SCHEMA,
        "source_revision": "a" * 40, "role": role, "repository": "arm/Optimized-Runtimes",
        "build": {"run_id": "123", "run_attempt": 2, "artifact_digest": "sha256:" + runner.digest(work / "package.zip")},
        "benchmark_repetitions": 3, "input_size": 640, "batch_size": 1, "threads": 4, "ultralytics_version": "8.4.108",
        "dataset_yaml": "benchmark.yaml", "environment_sha256": runner.digest(work / "environment.tar.gz")})
    inputs = []
    for path, media in ((work / "package.zip", runner.PACKAGE_TYPE), (work / "dataset.tar.gz", runner.DATASET_TYPE),
                        (work / "checkpoint.pt", runner.CHECKPOINT_TYPE), (work / "contract.json", runner.CONTRACT_TYPE),
                        (work / "environment.tar.gz", runner.ENVIRONMENT_TYPE)):
        checksum = runner.digest(path)
        inputs.append({"path": str(path), "media_type": media, "sha256": checksum,
                       "artifact_id": "artifact_" + checksum, "bytes": path.stat().st_size})
    return work, {"output_directory": str(work / "outputs"), "inputs": inputs,
                  "task": {"task_id": "task_fixture", "budget": {"timeout_seconds": 90}}}


@pytest.mark.parametrize("role", ["baseline", "candidate"])
def test_original_github_release_uses_existing_benchmark_and_recorder_in_three_fresh_children(tmp_path, monkeypatch, role):
    work, context = example(tmp_path, monkeypatch, role=role)
    result = runner.evaluate(context, work)
    assert result["status"] == "completed", result
    assert result["performance"]["median_inference_ms"] == 37
    assert [s["metrics"]["speed"]["inference"] for s in result["samples"]] == [36, 37, 38]
    pids = set()
    for index, sample in enumerate(result["samples"], 1):
        assert sample["metrics"]["accuracy"]["metrics/mAP50-95(B)"] == .73
        assert sample["metrics"]["threads"] == 4
        assert sample["metrics"]["instances"] == 929
        assert "memory_bytes" in sample["host"]["before"]
        assert sample["runtime_library"]["sha256"] == hashlib.sha256(b"exact built library").hexdigest()
        pids.add((work / f"outputs/sample-{index}/benchmark.log").read_text().strip())
        assert json.loads((work / f"outputs/sample-{index}/results.json").read_text()) == sample
    assert len(pids) == 3
    assert (work / "dataset/data.yaml").read_text().startswith("path: original")
    assert str(work / "dataset") in (work / "dataset/benchmark.yaml").read_text()
    assert not list((work / "outputs").glob("*allocation*"))
    assert "include-system-site-packages = false" in (work / "venv/pyvenv.cfg").read_text()


def test_failed_repository_benchmark_preserves_partial_metrics_and_existing_recorder_diagnostics(tmp_path, monkeypatch):
    work, context = example(tmp_path, monkeypatch, failed_sample=True)
    result = runner.evaluate(context, work)
    assert result["status"] == "failed"
    assert len(result["samples"]) == 1
    assert "external validation failed" in (work / "outputs/sample-2/benchmark.log").read_text()
    assert json.loads((work / "outputs/sample-2/results.json").read_text())["exit_code"] != 0
    assert json.loads((work / "outputs/regression.json").read_bytes()) == result


@pytest.mark.parametrize("option", ["bad_build", "broken_environment", "wrong_resolution"])
def test_rejects_changed_build_identity_or_pinned_wheels_before_measurement(tmp_path, monkeypatch, option):
    work, context = example(tmp_path, monkeypatch, **{option: True})
    result = runner.evaluate(context, work)
    assert result["status"] == "failed"
    assert not result["samples"]
    assert not (work / "venv").exists()


def test_zip_paths_cannot_escape_attempt_scratch(tmp_path):
    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as stream:
        stream.writestr("../escaped", b"untrusted")
    with pytest.raises(ValueError, match="relative path"):
        runner.unpack_build(archive_path, tmp_path / "unpack", {})
    assert not (tmp_path / "escaped").exists()


def test_adapter_delivers_reviewed_benchmark_owner_through_python_program_only(tmp_path, monkeypatch):
    from functools import partial
    from loominfra.execution.adapter_contracts import PythonPackageAdapterSpec, StagedInput
    from loominfra.execution.adapter_packages import stage_adapter_package, verify_staged_package

    repository = Path(__file__).parents[3]
    members = {"ci/__init__.py": b"", "ci/pi5_runtime/__init__.py": b"",
               "adapter.json": json.dumps({"schema_version": "loom.adapter-package/v1",
                                            "module": "ci.pi5_runtime.adapter", "entrypoint": "execute"}).encode()}
    for name in ("ci/pi5_runtime/adapter.py", "ci/pi5_runtime/target_runner.py"):
        members[name] = (repository / name).read_bytes()
    for name in ("__init__.py", "ultralytics/benchmark.py", "ultralytics/arm_yolo26n_pi5_backend.py",
                 "ultralytics/patches/ultralytics-8.4.108-arm-yolo26-pi5.patch", "reporting/__init__.py",
                 "reporting/record_benchmark.py", "reporting/host_metrics.py"):
        members["yolo26-raspberry-pi-5/benchmarks/" + name] = (BENCHMARKS / name).read_bytes()
    package = tmp_path / "approved-adapter.tar.gz"
    with tarfile.open(package, "w:gz") as bundle:
        for name, data in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            bundle.addfile(member, io.BytesIO(data))
    checksum = runner.digest(package)
    package_spec = PythonPackageAdapterSpec("benchmarks/yolo26-runtime-regression/v1", checksum,
        {"uri": f"s3://artifacts/sha256/{checksum[:2]}/{checksum}", "version_id": "approved-version",
         "sha256": checksum, "bytes": package.stat().st_size}, 90, {"source_revision": "a" * 40})
    staged_spec = stage_adapter_package(package_spec, package, tmp_path / "staged-adapter")
    verify_staged_package(staged_spec)
    module_spec = importlib.util.spec_from_file_location(staged_spec.package_module, staged_spec.module)
    adapter = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(adapter)
    assert adapter.BENCHMARKS == staged_spec.package_root / "yolo26-raspberry-pi-5/benchmarks"

    work, context = example(tmp_path, monkeypatch)
    staged = [StagedInput(**{key: (Path(item[key]) if key == "path" else item[key])
                            for key in ("artifact_id", "path", "sha256", "bytes", "media_type")}) for item in context["inputs"]]
    session = file(tmp_path / "pi5-session.json", json.dumps({"schema_version": "loom.pi5-ssh-session/v1",
        "host": "192.0.2.5", "username": "loom", "python": "/usr/bin/python3", "expected_hostname": "queued-pi",
        "expected_architecture": "aarch64", "ssh_arguments": ["/usr/bin/ssh", "-F", "/dev/null"]}))
    session.chmod(0o600)
    monkeypatch.setattr(adapter, "load_session", partial(adapter.load_session, session))

    def pi_run(session, delivered, inputs, output, *, program, **budget):
        files = dict(adapter.transport._program_files(program))
        assert program.module == "target_runner" and program.entrypoint == "run"
        assert program.input_suffixes[runner.PACKAGE_TYPE] == ".zip"
        for name in ("ultralytics/benchmark.py", "reporting/record_benchmark.py", "reporting/host_metrics.py"):
            assert files["program/benchmarks/" + name].read_bytes() == (BENCHMARKS / name).read_bytes()
        contract = json.loads(next(item.path for item in inputs if item.media_type == runner.CONTRACT_TYPE).read_bytes())
        result = {"schema_version": runner.RESULT_SCHEMA, "task_id": delivered["task"]["task_id"],
            "plugin_ref": runner.PLUGIN, "status": "completed", "role": contract["role"],
            "source_revision": contract["source_revision"], "input_artifacts": sorted(item.artifact_id for item in inputs),
            "benchmark_contract_sha256": hashlib.sha256(runner.canonical(contract)).hexdigest(),
            "performance": {"measurement_boundary": "Ultralytics validation inference ms/image"}}
        runner.save(output / "received/outputs/regression.json", result)
        runner.save(output / "received/result.json", result)
        receipt = {"cleanup_confirmed": True, "exit_code": 0, "outputs_received": False}
        runner.save(output / "transport.json", receipt)
        return receipt

    monkeypatch.setattr(adapter.transport, "run", pi_run)
    task = {"target_id": adapter.TARGET_ID, "parameters": {}, "plugins": [{"ref": runner.PLUGIN}],
            "dispatch_id": "dispatch-fixture", "contract": {},
            "budget": {"timeout_seconds": 90, "max_output_bytes": 1000000}}
    result = getattr(adapter, staged_spec.entrypoint)(task, {}, staged, work / "adapter-output")
    assert result.environment["hostname"] == "queued-pi"
    assert {item.kind for item in result.outputs} == {"measurement", "package"}
