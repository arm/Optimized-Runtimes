"""Exercise package loading, offline setup and real benchmark/recorder commands.

Only the external ML packages and physical-target connection are substituted.
"""

import base64
import csv
import hashlib
import importlib.util
import io
import json
import shutil
import tarfile
import zipfile
from functools import partial
from pathlib import Path

import pytest
from pi5_runtime import target_runner as runner

REPOSITORY = Path(__file__).parents[3]
BENCHMARKS = REPOSITORY / "yolo26-raspberry-pi-5/benchmarks"


def file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def example(tmp_path, monkeypatch, *, fault=None):
    program = tmp_path / "program"
    shutil.copytree(BENCHMARKS, program / "benchmarks", ignore=shutil.ignore_patterns(".venv", "output", "__pycache__"))
    monkeypatch.setattr(runner, "__file__", str(program / "target_runner.py"))
    # Registration in the external ML package is outside this system's boundary.
    file(program / "benchmarks/ultralytics/patches/ultralytics-8.4.108-arm-yolo26-pi5.patch",
         "--- a/ultralytics/probe.py\n+++ b/ultralytics/probe.py\n@@ -1 +1 @@\n-old\n+new\n")
    dependencies = tmp_path / "dependencies"
    packages = {
        "ultralytics": {"ultralytics/__init__.py": '''import os
from pathlib import Path
from types import SimpleNamespace
__version__ = '8.4.108'
class YOLO:
    def __init__(self, model, task): self.model, self.callbacks = model, {}
    def add_callback(self, name, callback): self.callbacks[name] = callback
    def val(self, **args):
        import json
        from ultralytics.data.utils import check_det_dataset
        check_det_dataset({'names': ['object']})
        descriptor = json.loads((Path(self.model) / 'arm-yolo26n-pi5.yaml').read_text())
        assert Path(descriptor['runtime']).read_text() == 'exact built library'
        assert args['imgsz'] == 640 and args['batch'] == 1 and not args['plots'] and args['workers'] == 0
        self.callbacks['on_val_start'](None)
        if FAIL_SAMPLE and args['name'] == 'sample-2': raise ValueError('external validation failed')
        self.callbacks['on_val_end'](SimpleNamespace(seen=128))
        print('validator pid=' + str(os.getpid()))
        return SimpleNamespace(results_dict={'mAP': .73}, nt_per_class=SimpleNamespace(sum=lambda: 929),
            speed={'preprocess': 1., 'inference': float(args['name'][-1]) + 35, 'postprocess': 2.})
'''.replace("FAIL_SAMPLE", repr(fault == "measurement")),
            "ultralytics/cfg/__init__.py": '''import ast
def parse_key_value_pair(argument):
    key, value = argument.split('=', 1)
    try: value = ast.literal_eval(value)
    except (ValueError, SyntaxError): pass
    return key, value
''', "ultralytics/probe.py": "old\n",
            "ultralytics/data/utils.py": '''def check_font(*args): raise AssertionError('unexpected font lookup')
def is_ascii(names): return True
def check_det_dataset(data):
    check_font("Arial.ttf" if is_ascii(data["names"]) else "Arial.Unicode.ttf")  # download fonts
    return data
''', "ultralytics/nn/backends/__init__.py": "ArmYolo26nPi5Backend = object\n"},
        "torch": {"torch/__init__.py": "def set_num_threads(n): assert n == 4\n"}}
    wheels = [wheel(dependencies / "wheels", name, modules) for name, modules in packages.items()]
    file(dependencies / "requirements.txt", "".join(
        f"{p.name.split('-')[0]}=={p.name.split('-')[1]} --hash=sha256:{digest(p)}\n" for p in wheels))
    if fault == "dependencies":
        wheels[0].write_bytes(b"changed wheel")
    release = tmp_path / "release"
    runtime = file(release / "lib/libarm-yolo26n.so.0.1.0", "exact built library")
    (release / "lib/libarm-yolo26n.so.0").symlink_to(runtime.name)
    wheel(release / "python", "arm_yolo26n", {"arm_yolo26n/__init__.py": "Yolo26nTensorSession = object\n"})
    build = tmp_path / "github"
    package = build / "dist/packages/arm-yolo26n-0.1.0-rpi5-trixie-arm64.tar.gz"
    package.parent.mkdir(parents=True)
    archive(release, package)
    model = build / "dist/models/yolo26n-640"
    file(model / "model.bin", "converted fixture")
    runner.save(model / "manifest.json", {"kind": "yolo26n-exported-model", "version": 1,
        "model": {"input_shape": [1, 3, 320, 320] if fault == "resolution" else [1, 3, 640, 640],
                  "checkpoint_sha256": "c" * 64}})
    runner.save(build / "build/ci/build-info.json", {"repository": "arm/Optimized-Runtimes",
        "built_sha": "b" * 40 if fault == "revision" else "a" * 40, "run_id": "123", "run_attempt": 2})
    work = tmp_path / "work"
    work.mkdir()
    with zipfile.ZipFile(work / "package.zip", "w") as stream:
        for path in build.rglob("*"):
            if path.is_file():
                stream.write(path, path.relative_to(build))
        stream.writestr("../escaped", b"not a selected build output")
    archive(dependencies, work / "environment.tar.gz")
    dataset = tmp_path / "dataset"
    file(dataset / "data.yaml", "path: original\nval: images\n")
    archive(dataset, work / "dataset.tar.gz")
    if fault == "archive":
        with tarfile.open(work / "dataset.tar.gz", "w:gz") as stream:
            member = tarfile.TarInfo("../escaped")
            member.size = 4
            stream.addfile(member, io.BytesIO(b"data"))
    inputs = [{"path": str(work / name), "media_type": media, "sha256": digest(work / name),
               "artifact_id": "artifact_" + digest(work / name), "bytes": (work / name).stat().st_size}
              for name, media in (("package.zip", runner.PACKAGE_TYPE), ("dataset.tar.gz", runner.DATASET_TYPE),
                                  ("environment.tar.gz", runner.ENVIRONMENT_TYPE))]
    return work, {"output_directory": str(work / "outputs"), "inputs": inputs,
        "task": {"parameters": {"source_revision": "a" * 40, "role": "candidate", "checkpoint_sha256": "c" * 64,
            "repository": "arm/Optimized-Runtimes", "build": {"run_id": "123", "run_attempt": 2}}}}


@pytest.mark.parametrize("fault", [None, "revision", "resolution", "dependencies", "archive", "measurement"])
def test_queued_benchmark_uses_offline_setup_and_retains_success_or_failure_evidence(tmp_path, monkeypatch, fault):
    work, context = example(tmp_path, monkeypatch, fault=fault)
    result = runner.evaluate(context, work)
    assert json.loads((work / "outputs/regression.json").read_bytes()) == result
    assert not (work / "escaped").exists() and not (tmp_path / "escaped").exists()
    if fault:
        assert result["status"] == "failed", result
        assert len(result["samples"]) == (1 if fault == "measurement" else 0)
        if fault == "measurement":
            assert "external validation failed" in (work / "outputs/sample-2/benchmark.log").read_text()
            assert json.loads((work / "outputs/sample-2/results.json").read_text())["exit_code"] != 0
        return
    assert result["status"] == "completed", result
    assert [sample["metrics"]["speed"]["inference"] for sample in result["samples"]] == [36, 37, 38]
    pids = {(work / f"outputs/sample-{i}/benchmark.log").read_text().strip() for i in (1, 2, 3)}
    assert len(pids) == 3
    for sample in result["samples"]:
        assert sample["metrics"]["accuracy"] == {"mAP": .73}
        assert sample["runtime_library"]["sha256"] == hashlib.sha256(b"exact built library").hexdigest()
        assert "memory_bytes" in sample["host"]["before"]
    assert "include-system-site-packages = false" in (work / "venv/pyvenv.cfg").read_text()


def test_approved_adapter_package_delivers_existing_benchmark_through_shared_transport(tmp_path, monkeypatch):
    pytest.importorskip("loominfra", reason="requires the platform checkout on PYTHONPATH")
    from loominfra.execution.adapter_contracts import (
        PythonPackageAdapterSpec,
        StagedInput,
    )
    from loominfra.execution.adapter_packages import stage_adapter_package
    from pi5_runtime import adapter as source_adapter

    members = {"ci/__init__.py": b"", "ci/pi5_runtime/__init__.py": b"", "adapter.json": json.dumps({
        "schema_version": "loom.adapter-package/v1", "module": "ci.pi5_runtime.adapter", "entrypoint": "execute"}).encode()}
    members.update({f"ci/pi5_runtime/{name}": (REPOSITORY / "ci/pi5_runtime" / name).read_bytes()
                    for name in ("adapter.py", "target_runner.py")})
    members.update({"yolo26-raspberry-pi-5/benchmarks/" + name: (BENCHMARKS / name).read_bytes()
                    for name in source_adapter.BENCHMARK_FILES})
    package = tmp_path / "adapter.tar.gz"
    with tarfile.open(package, "w:gz") as bundle:
        for name, data in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            bundle.addfile(member, io.BytesIO(data))
    checksum = digest(package)
    spec = PythonPackageAdapterSpec("benchmarks/yolo26-runtime-regression/v1", checksum,
        {"uri": f"s3://artifacts/sha256/{checksum[:2]}/{checksum}", "version_id": "v1",
         "sha256": checksum, "bytes": package.stat().st_size}, 90, {})
    staged = stage_adapter_package(spec, package, tmp_path / "staged")
    module_spec = importlib.util.spec_from_file_location(staged.package_module, staged.module)
    adapter = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(adapter)
    session = file(tmp_path / "pi5-session.json", json.dumps({"schema_version": "loom.pi5-ssh-session/v1",
        "host": "192.0.2.5", "username": "loom", "python": "/usr/bin/python3", "expected_hostname": "queued-pi",
        "expected_architecture": "aarch64", "ssh_arguments": ["/usr/bin/ssh", "-F", "/dev/null"]}))
    session.chmod(0o600)
    monkeypatch.setattr(adapter, "load_session", partial(adapter.load_session, session))
    work, context = example(tmp_path, monkeypatch)
    inputs = [StagedInput(**{**item, "path": Path(item["path"])}) for item in context["inputs"]]

    def physical_target(session, delivered, inputs, output, *, program, **budget):
        assert program.module == "target_runner"
        files = dict(adapter.transport._program_files(program))
        for name in source_adapter.BENCHMARK_FILES:
            assert files["program/benchmarks/" + name].read_bytes() == (BENCHMARKS / name).read_bytes()
        runner.save(output / "received/result.json", {"status": "completed"})
        receipt = {"cleanup_confirmed": True, "exit_code": 0, "outputs_received": False}
        runner.save(output / "transport.json", receipt)
        return receipt

    monkeypatch.setattr(adapter.transport, "run", physical_target)
    task = {"parameters": context["task"]["parameters"], "plugins": [], "dispatch_id": "test", "contract": {},
            "budget": {"timeout_seconds": 90, "max_output_bytes": 1000000}}
    result = adapter.execute(task, {}, inputs, work / "adapter-output")
    assert result.environment["hostname"] == "queued-pi"
    assert {item.kind for item in result.outputs} == {"measurement", "package"}
