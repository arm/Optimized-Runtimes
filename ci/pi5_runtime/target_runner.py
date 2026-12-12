"""Stage exact build artifacts and run the repository benchmark on the queued Pi."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
import zipfile


PLUGIN = "benchmarks/yolo26-runtime-regression/v1"
CONTRACT_SCHEMA = "loom.pi5-runtime-regression-contract/v1"
RESULT_SCHEMA = "loom.pi5-runtime-regression-result/v1"
PACKAGE_TYPE = "application/vnd.arm.optimized-runtimes.ci-build+zip"
CONTRACT_TYPE = "application/vnd.arm.loom.yolo26-benchmark+json"
DATASET_TYPE = "application/vnd.arm.loom.coco128+tar"
CHECKPOINT_TYPE = "application/octet-stream"
ENVIRONMENT_TYPE = "application/vnd.arm.loom.pi5-runtime-environment+tar"


def canonical(document):
    return json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def save(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical(document) + b"\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(root, name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or str(path) != name:
        raise ValueError("archive path is not a normalized relative path")
    resolved = root.joinpath(*path.parts)
    if not resolved.resolve().is_relative_to(root.resolve()):
        raise ValueError("archive path leaves its directory")
    return resolved


def unpack(archive_path, destination, *, release=False):
    """Extract ordinary files; permit contained library symlinks only in releases."""
    destination.mkdir(mode=0o700)
    seen, links = set(), []
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive:
            name = member.name.removeprefix("./").rstrip("/")
            if not name:
                continue
            target = relative(destination, name)
            if name in seen or member.sparse is not None:
                raise ValueError("archive contains duplicate or sparse entries")
            seen.add(name)
            if release and member.issym():
                if not (target.parent / member.linkname).resolve().is_relative_to(destination.resolve()):
                    raise ValueError("library link leaves release")
                links.append((target, member.linkname))
            elif member.isdir():
                target.mkdir(parents=True, exist_ok=True, mode=0o700)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                with archive.extractfile(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
            else:
                raise ValueError("archive contains a link or special file")
    for target, name in links:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(name)
        if not target.resolve().is_relative_to(destination.resolve()) or not target.is_file():
            raise ValueError("invalid release library link")


def unpack_build(archive_path, destination, contract):
    destination.mkdir(mode=0o700)
    seen = set()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            name = member.filename.rstrip("/")
            target = relative(destination, name)
            if name in seen or (member.external_attr >> 16) & 0o170000 not in {0, 0o100000, 0o040000}:
                raise ValueError("build ZIP contains duplicate or special entries")
            seen.add(name)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
    info = json.loads((destination / "build/ci/build-info.json").read_bytes())
    build = contract["build"]
    if (info["repository"] != contract["repository"] or info["built_sha"] != contract["source_revision"]
            or str(info["run_id"]) != build["run_id"] or info["run_attempt"] != build["run_attempt"]):
        raise ValueError("GitHub build metadata differs from the selected successful build")
    packages = list((destination / "dist/packages").glob("arm-yolo26n-*-rpi5-trixie-arm64.tar.gz"))
    if len(packages) != 1:
        raise ValueError("build must contain one normal runtime release archive")
    package = packages[0]
    checksum = package.with_name(package.name + ".sha256").read_text().split()
    if len(checksum) != 2 or checksum[0] != digest(package) or checksum[1] != package.name:
        raise ValueError("runtime release checksum differs from the original build")
    return package, destination / "dist/models/yolo26n-640"


def run_command(arguments, *, cwd, environment, log, timeout):
    with log.open("xb") as stream:
        try:
            return subprocess.run(["/usr/bin/timeout", "--signal=TERM", "--kill-after=5s",
                f"{timeout}s", *arguments], cwd=cwd, env=environment, stdout=stream,
                stderr=subprocess.STDOUT, timeout=timeout + 10).returncode
        except subprocess.TimeoutExpired:
            return 124


def prepare_environment(bundle, work, output, remaining):
    """Install the existing hash-pinned wheel bundle in attempt-local scratch."""
    root = work / "dependencies"
    unpack(bundle, root)
    manifest = json.loads((root / "environment.json").read_bytes())
    if (manifest["schema_version"] != "loom.pi5-runtime-regression-environment/v1"
            or manifest["python_version"] != f"{sys.version_info.major}.{sys.version_info.minor}"
            or manifest["platform"] != f"{sys.platform}-{platform.machine()}"):
        raise ValueError("dependency bundle does not match the configured Python runtime")
    for name, expected in manifest["requirements_sha256"].items():
        if digest(relative(root, name)) != expected:
            raise ValueError("dependency requirements do not match their manifest")
    wheels = manifest["wheels"]
    if not wheels or {path.name for path in (root / "wheels").iterdir()} != {item["filename"] for item in wheels}:
        raise ValueError("dependency bundle has missing or undeclared wheels")
    for item in wheels:
        path = relative(root / "wheels", item["filename"])
        if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            raise ValueError("dependency wheel does not match its manifest")
    environment = {"PATH": "/usr/bin:/bin", "HOME": str(work / "home"), "LANG": "C.UTF-8"}
    python = str(work / "venv/bin/python")
    commands = [("venv-create.log", [sys.executable, "-I", "-m", "venv", str(work / "venv")]),
        ("dependencies-install.log", [python, "-I", "-m", "pip", "--isolated", "install",
            "--no-index", "--find-links", str(root / "wheels"), "--require-hashes",
            "--only-binary=:all:", "--no-cache-dir", "--no-compile", "-r", str(root / "requirements.txt")])]
    for name, command in commands:
        if run_command(command, cwd=work, environment=environment, log=output / name, timeout=remaining()):
            raise ValueError(f"attempt-local dependency setup failed; inspect {name}")
    return python


def prepare_backend(program, work, environment, output, remaining, python, release):
    wheels = sorted((release / "python").glob("arm_yolo26n-*.whl"))
    if len(wheels) != 1:
        raise ValueError("release must contain its Python API wheel")
    if run_command([python, "-I", "-m", "pip", "--isolated", "install", "--no-index", "--no-deps",
                    "--no-cache-dir", "--no-compile", str(wheels[0])], cwd=work, environment=environment,
                    log=output / "runtime-api-install.log", timeout=remaining()):
        raise ValueError("runtime Python API installation failed")
    site = next((work / "venv/lib").glob("python*/site-packages"))
    source = program / "benchmarks/ultralytics"
    shutil.copyfile(source / "arm_yolo26n_pi5_backend.py", site / "ultralytics/nn/backends/arm_yolo26n_pi5.py")
    if run_command(["/usr/bin/patch", "--forward", "--batch", "-p1", "-d", str(site), "--input",
                    str(source / "patches/ultralytics-8.4.108-arm-yolo26-pi5.patch")], cwd=work,
                    environment=environment, log=output / "ultralytics-patch.log", timeout=remaining()):
        raise ValueError("pinned Ultralytics integration patch does not apply")
    # The pinned release requests an unused plotting font even with plots=False.
    # Keep this offline-only adjustment inside the disposable environment.
    utils = site / "ultralytics/data/utils.py"
    lookup = '    check_font("Arial.ttf" if is_ascii(data["names"]) else "Arial.Unicode.ttf")  # download fonts\n'
    text = utils.read_text()
    if text.count(lookup) != 1:
        raise ValueError("pinned Ultralytics font lookup changed")
    utils.write_text(text.replace(lookup, ""))


def evaluate(context, work):
    output = Path(context["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    inputs = context["inputs"]
    if len(inputs) != 5 or {item["media_type"] for item in inputs} != {
            PACKAGE_TYPE, CONTRACT_TYPE, DATASET_TYPE, CHECKPOINT_TYPE, ENVIRONMENT_TYPE}:
        raise ValueError("runtime comparison requires five exact inputs")
    for item in inputs:
        path = Path(item["path"])
        if (not path.resolve().is_relative_to(work.resolve()) or path.is_symlink()
                or path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]
                or item["artifact_id"] != "artifact_" + item["sha256"]):
            raise ValueError("input does not match its content identity")
    paths = {item["media_type"]: Path(item["path"]) for item in inputs}
    contract = json.loads(paths[CONTRACT_TYPE].read_bytes())
    if (contract["schema_version"] != CONTRACT_SCHEMA or contract["role"] not in {"baseline", "candidate"}
            or contract["benchmark_repetitions"] != 3 or contract["input_size"] != 640
            or contract["batch_size"] != 1 or contract["threads"] != 4
            or contract["ultralytics_version"] != "8.4.108"
            or digest(paths[ENVIRONMENT_TYPE]) != contract["environment_sha256"]
            or "sha256:" + digest(paths[PACKAGE_TYPE]) != contract["build"]["artifact_digest"]):
        raise ValueError("unsupported runtime comparison contract")
    result = {"schema_version": RESULT_SCHEMA, "status": "failed", "task_id": context["task"]["task_id"],
        "plugin_ref": PLUGIN, "source_revision": contract["source_revision"], "role": contract["role"],
        "input_artifacts": sorted(item["artifact_id"] for item in inputs),
        "benchmark_contract_sha256": hashlib.sha256(canonical(contract)).hexdigest(), "samples": [],
        "python_environment": {"bundle_sha256": contract["environment_sha256"]}}
    try:
        deadline = time.monotonic() + context["task"]["budget"]["timeout_seconds"] - 10

        def remaining():
            seconds = int(deadline - time.monotonic())
            if seconds < 1:
                raise ValueError("benchmark budget exhausted; inspect logs")
            return seconds

        (work / "home").mkdir()
        package, model = unpack_build(paths[PACKAGE_TYPE], work / "build", contract)
        release = work / "release"
        unpack(package, release, release=True)
        runtime = release / "lib/libarm-yolo26n.so.0"
        manifest = json.loads((model / "manifest.json").read_bytes())
        if (manifest["model"]["input_shape"] != [1, 3, 640, 640]
                or manifest["model"]["checkpoint_sha256"] != digest(paths[CHECKPOINT_TYPE])
                or manifest["artifact"]["sha256"] != digest(model / "model.bin")):
            raise ValueError("converted model does not match checkpoint or manifest")
        unpack(paths[DATASET_TYPE], work / "dataset")
        dataset = relative(work / "dataset", contract["dataset_yaml"])
        original = dataset if dataset.is_file() else dataset.with_name("data.yaml")
        original_sha = digest(original)
        lines = original.read_text().splitlines()
        lines = [line for line in lines if not line.startswith("path:")]
        dataset.write_text("path: " + json.dumps(str(work / "dataset")) + "\n" + "\n".join(lines) + "\n")
        result["dataset"] = {"name": "coco-128-by-sa", "artifact_sha256": digest(paths[DATASET_TYPE]),
                             "configuration_sha256": original_sha}
        python = prepare_environment(paths[ENVIRONMENT_TYPE], work, output, remaining)
        program = Path(__file__).resolve().parent
        environment = {"PATH": str(work / "venv/bin") + ":/usr/bin:/bin", "HOME": str(work / "home"),
            "LANG": "C.UTF-8", "PYTHONPATH": str(program), "LD_LIBRARY_PATH": str(runtime.parent),
            "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "4",
            "YOLO_AUTOINSTALL": "false", "YOLO_OFFLINE": "true", "PYTHONNOUSERSITE": "1", "PIP_NO_INDEX": "1",
            "YOLO_CONFIG_DIR": str(work / "home/ultralytics"), "MPLCONFIGDIR": str(work / "home/matplotlib")}
        prepare_backend(program, work, environment, output, remaining, python, release)
        for index in range(1, 4):
            sample = output / f"sample-{index}"
            command = [python, "-m", "benchmarks.ultralytics.benchmark", "--runtime", str(runtime),
                "--model", str(model), "--data", str(dataset), "--venv", str(work / "venv"),
                "--output-dir", str(sample), "--revision", contract["source_revision"], "--structured-metrics", "--threads", "4",
                "--", "save_json=False", f"project={output / 'validation'}", f"name=sample-{index}"]
            code = run_command(command, cwd=work, environment=environment,
                               log=output / f"sample-{index}.log", timeout=remaining())
            if code:
                raise ValueError("repository benchmark failed; inspect sample logs and results.json")
            record = json.loads((sample / "results.json").read_bytes())
            metrics = record["metrics"]
            if (metrics["images"] != 128 or metrics["ultralytics_version"] != "8.4.108" or metrics["threads"] != 4
                    or not math.isfinite(metrics["speed"]["inference"]) or metrics["speed"]["inference"] <= 0
                    or not metrics["accuracy"] or any(not math.isfinite(v) for v in metrics["accuracy"].values())):
                raise ValueError("repository benchmark returned invalid metrics")
            result["samples"].append(record)
            save(output / "regression.json", result)
        result["performance"] = {"measurement_boundary": "Ultralytics validation inference ms/image",
            "aggregation": "median of three fresh-process full COCO128 validations",
            "median_inference_ms": statistics.median(s["metrics"]["speed"]["inference"] for s in result["samples"])}
        result["status"] = "completed"
    except (OSError, ValueError, KeyError, TypeError, StopIteration, tarfile.TarError, zipfile.BadZipFile) as error:
        result["error"] = {"code": "RUNTIME_BENCHMARK_FAILED", "description": str(error)}
    save(output / "regression.json", result)
    return result


def run(context):
    result = evaluate(context, Path(os.environ["LOOM_TARGET_WORK_ROOT"]))
    save(Path(os.environ["LOOM_TARGET_RESULT"]), result)
    return 0 if result["status"] == "completed" else 2
