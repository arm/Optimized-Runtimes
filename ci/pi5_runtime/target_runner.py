#!/usr/bin/python3
"""Run the packaged runtime's checks and COCO128 validation in private scratch.

Delivered by the approved adapter with each queued attempt. Its Python
dependencies are installed offline in an attempt-local venv. It never changes
the Pi's governor, caches, services, or persistent Python environments.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tarfile
import time


PLUGIN = "benchmarks/yolo26-runtime-regression/v1"
PACKAGE_SCHEMA = "loom.pi5-runtime-regression-package/v1"
CONTRACT_SCHEMA = "loom.pi5-runtime-regression-contract/v1"
RESULT_SCHEMA = "loom.pi5-runtime-regression-result/v1"
PACKAGE_TYPE = "application/vnd.arm.loom.pi5-candidate+tar"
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
    if not isinstance(name, str):
        raise ValueError("package path is not a string")
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or str(path) != name:
        raise ValueError("package path is not a normalized relative path")
    resolved = root.joinpath(*path.parts)
    if not resolved.resolve().is_relative_to(root.resolve()):
        raise ValueError("package path leaves its directory")
    return resolved


def unpack(archive_path, destination):
    """Accept ordinary source files/directories, never links or special files."""
    destination.mkdir(mode=0o700)
    seen = set()
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive:
            name = member.name.removeprefix("./").rstrip("/")
            if not name:
                continue
            target = relative(destination, name)
            if name in seen or member.sparse is not None or not (member.isfile() or member.isdir()):
                raise ValueError("archive contains a duplicate, link or special file")
            seen.add(name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True, mode=0o700)
            else:
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError("archive file is unreadable")
                with stream, target.open("xb") as output:
                    shutil.copyfileobj(stream, output)
                target.chmod(0o700 if member.mode & 0o111 else 0o600)


def snapshot():
    """Descriptive state only: no cache dropping, clock changes or cleanup."""
    result = {"captured_at": datetime.now(timezone.utc).isoformat(),
              "hostname": platform.node(), "architecture": platform.machine(),
              "kernel": platform.release(), "load_average": list(os.getloadavg())}
    files = {"memory": "/proc/meminfo", "os_release": "/etc/os-release",
             "temperature_millicelsius": "/sys/class/thermal/thermal_zone0/temp",
             "cpu_governor": "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor",
             "cpu_frequency_khz": "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"}
    for key, name in files.items():
        try:
            result[key] = Path(name).read_text().strip()
        except OSError:
            result[key] = None
    usage = shutil.disk_usage(Path.cwd())
    result["disk_bytes"] = {"total": usage.total, "used": usage.used, "free": usage.free}
    vcgencmd = shutil.which("vcgencmd")
    if vcgencmd:
        try:
            probe = subprocess.run([vcgencmd, "get_throttled"], capture_output=True, text=True, timeout=5)
            result["throttle_state"] = probe.stdout.strip() if probe.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            result["throttle_state"] = None
    return result


def run_command(arguments, *, cwd, environment, log, timeout):
    """Preserve diagnostics and run a real child, including on nonzero exit."""
    started = time.monotonic()
    with log.open("xb") as stream:
        try:
            # The native allocation checker forks, and pytest starts public
            # CLI subprocesses. GNU timeout signals their process group, not
            # only the immediate parent, so a timed-out check leaves no work
            # running during the subsequent measurement.
            child = subprocess.run(["/usr/bin/timeout", "--signal=TERM", "--kill-after=5s",
                                    f"{timeout}s", *arguments], cwd=cwd, env=environment, stdout=stream,
                                   stderr=subprocess.STDOUT, timeout=timeout + 10)
            code = child.returncode
        except subprocess.TimeoutExpired:
            code = 124
        except OSError as error:
            stream.write((type(error).__name__ + ": " + str(error) + "\n").encode())
            code = 127
    return {"status": "passed" if code == 0 else "failed", "exit_code": code,
            "elapsed_seconds": time.monotonic() - started, "log": log.name}


def _contract(document):
    expected = {"schema_version", "source_revision", "role", "benchmark_repetitions",
                "input_size", "batch_size", "threads", "ultralytics_version", "dataset_yaml",
                "environment_sha256"}
    if (set(document) != expected or document["schema_version"] != CONTRACT_SCHEMA
            or document["role"] not in {"baseline", "candidate"}
            or not isinstance(document["source_revision"], str)
            or len(document["source_revision"]) != 40
            or any(c not in "0123456789abcdef" for c in document["source_revision"])
            or not isinstance(document["environment_sha256"], str)
            or len(document["environment_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in document["environment_sha256"])
            or document["benchmark_repetitions"] != 3 or document["input_size"] != 640
            or document["batch_size"] != 1 or document["threads"] != 4
            or document["ultralytics_version"] != "8.4.108"):
        raise ValueError("unsupported runtime regression contract")
    return document


def _environment(source, runtime, work):
    return {"PATH": str(work / "venv/bin") + ":/usr/bin:/bin", "HOME": str(work / "home"), "LANG": "C.UTF-8",
            "PYTHONPATH": os.pathsep.join([str(work / "site"), str(source / "src/runtime/api/python"),
                                           str(source / "src"), str(source)]),
            "LD_LIBRARY_PATH": str(runtime.parent), "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "4", "YOLO_AUTOINSTALL": "false",
            "YOLO_OFFLINE": "true", "PYTHONNOUSERSITE": "1", "PIP_NO_INDEX": "1",
            "YOLO_CONFIG_DIR": str(work / "home/ultralytics"), "MPLCONFIGDIR": str(work / "home/matplotlib")}


def prepare_environment(bundle, work, output, remaining):
    """Install declared wheels with pip; never inherit another workload's site."""
    root = work / "dependencies"
    unpack(bundle, root)
    manifest = json.loads((root / "environment.json").read_bytes())
    if (manifest["schema_version"] != "loom.pi5-runtime-regression-environment/v1"
            or manifest["python_version"] != f"{sys.version_info.major}.{sys.version_info.minor}"
            or manifest["platform"] != f"{sys.platform}-{platform.machine()}"):
        raise ValueError("dependency bundle does not match the configured Python runtime")
    for name in ("requirements.txt", "requirements-tests.txt"):
        if digest(root / name) != manifest["requirements_sha256"][name]:
            raise ValueError("dependency requirements do not match their manifest")
    wheels = manifest["wheels"]
    if not wheels or {path.name for path in (root / "wheels").iterdir()} != {item["filename"] for item in wheels}:
        raise ValueError("dependency bundle has missing or undeclared wheels")
    for item in wheels:
        path = relative(root / "wheels", item["filename"])
        if (not path.is_file() or path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]):
            raise ValueError("dependency wheel does not match its manifest")
    environment = {"PATH": "/usr/bin:/bin", "HOME": str(work / "home"), "LANG": "C.UTF-8"}
    python = str(work / "venv/bin/python")
    commands = [
        ("venv-create.log", [sys.executable, "-I", "-m", "venv", str(work / "venv")]),
        ("dependencies-install.log", [python, "-I", "-m", "pip", "--isolated", "install",
            "--no-index", "--find-links", str(root / "wheels"), "--require-hashes",
            "--only-binary=:all:", "--no-cache-dir", "--no-compile",
            "-r", str(root / "requirements.txt"), "-r", str(root / "requirements-tests.txt")]),
        ("dependencies-check.log", [python, "-I", "-m", "pip", "--isolated", "check"]),
        ("dependencies-installed.json", [python, "-I", "-c", "\n".join([
            "import importlib.metadata as m,json,pathlib,site,sys",
            "assert sys.prefix != sys.base_prefix and not site.ENABLE_USER_SITE",
            "packages = list(m.distributions())",
            "assert all(pathlib.Path(d.locate_file('')).resolve().is_relative_to(pathlib.Path(sys.prefix)) for d in packages)",
            "print(json.dumps({'python':sys.version,'executable':sys.executable,'packages':{d.metadata['Name']:d.version for d in packages}},sort_keys=True))",
        ])]),
    ]
    for name, command in commands:
        outcome = run_command(command, cwd=work, environment=environment, log=output / name, timeout=remaining())
        if outcome["exit_code"] != 0:
            raise ValueError(f"attempt-local dependency setup failed; inspect {name}")
    return python, manifest


def prepare_backend(source, work, environment, output, timeout, python):
    """Copy and patch only private Ultralytics code; installed packages stay intact."""
    probe = run_command([python, "-c", "import importlib.util,json; s=importlib.util.find_spec('ultralytics'); "
                         "print(json.dumps(list(s.submodule_search_locations)))"], cwd=work,
                        environment=environment, log=output / "python-environment.log", timeout=timeout)
    if probe["exit_code"]:
        raise ValueError("benchmark Python environment is unavailable")
    locations = json.loads((output / "python-environment.log").read_text())
    if not isinstance(locations, list) or len(locations) != 1:
        raise ValueError("benchmark package location is ambiguous")
    site = work / "site"
    site.mkdir()
    shutil.copytree(Path(locations[0]), site / "ultralytics", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(source / "benchmarks/ultralytics/arm_yolo26n_pi5_backend.py",
                    site / "ultralytics/nn/backends/arm_yolo26n_pi5.py")
    patch = source / "benchmarks/ultralytics/patches/ultralytics-8.4.108-arm-yolo26-pi5.patch"
    check = run_command(["/usr/bin/patch", "--forward", "--batch", "-p1", "-d", str(site),
                         "--input", str(patch)], cwd=work, environment=environment,
                        log=output / "ultralytics-patch.log", timeout=timeout)
    if check["exit_code"]:
        # A dedicated environment may already contain this reviewed patch.
        check = run_command(["/usr/bin/patch", "--reverse", "--dry-run", "--batch", "-p1", "-d", str(site),
                             "--input", str(patch)], cwd=work, environment=environment,
                            log=output / "ultralytics-patch-check.log", timeout=timeout)
        if check["exit_code"]:
            raise ValueError("Ultralytics integration patch does not apply")
    # Ultralytics 8.4.108 checks this plotting font unconditionally while
    # validating a dataset, even when plots=False and YOLO_OFFLINE=true.
    # Remove only that unused lookup from our private benchmark copy. This
    # neither changes validation metrics nor writes to the installed package.
    dataset_utils = site / "ultralytics/data/utils.py"
    font_lookup = '    check_font("Arial.ttf" if is_ascii(data["names"]) else "Arial.Unicode.ttf")  # download fonts\n'
    text = dataset_utils.read_text()
    if text.count(font_lookup) != 1:
        raise ValueError("the pinned Ultralytics dataset/font integration changed")
    dataset_utils.write_text(text.replace(font_lookup, ""))


def evaluate(context, work):
    output = Path(context["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    inputs = context["inputs"]
    expected_types = {PACKAGE_TYPE, CONTRACT_TYPE, DATASET_TYPE, CHECKPOINT_TYPE, ENVIRONMENT_TYPE}
    if len(inputs) != 5 or {item["media_type"] for item in inputs} != expected_types:
        raise ValueError("runtime regression requires five exact inputs")
    for item in inputs:
        path = Path(item["path"])
        if (not path.resolve().is_relative_to(work.resolve()) or path.is_symlink()
                or path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]
                or item["artifact_id"] != "artifact_" + item["sha256"]):
            raise ValueError("input does not match its content identity")
    by_type = {item["media_type"]: Path(item["path"]) for item in inputs}
    contract = _contract(json.loads(by_type[CONTRACT_TYPE].read_bytes()))
    if digest(by_type[ENVIRONMENT_TYPE]) != contract["environment_sha256"]:
        raise ValueError("dependency bundle differs from the benchmark contract")
    result = {"schema_version": RESULT_SCHEMA, "status": "failed", "task_id": context["task"]["task_id"],
              "plugin_ref": PLUGIN, "source_revision": contract["source_revision"], "role": contract["role"],
              "input_artifacts": sorted(item["artifact_id"] for item in inputs),
              "benchmark_contract_sha256": hashlib.sha256(canonical(contract)).hexdigest(),
              "checks": {}, "samples": [], "environment": {"before": snapshot()}}
    save(output / "regression.json", result)
    try:
        timeout = max(1, int(context["task"]["budget"]["timeout_seconds"]))
        deadline = time.monotonic() + timeout - min(60, timeout / 10)

        def remaining():
            seconds = int(deadline - time.monotonic())
            if seconds < 1:
                raise ValueError("evaluation budget exhausted; inspect partial checks and logs")
            return seconds

        for directory in ("home/ultralytics", "home/matplotlib"):
            (work / directory).mkdir(parents=True)
        python, dependency_manifest = prepare_environment(by_type[ENVIRONMENT_TYPE], work, output, remaining)
        result["python_environment"] = {"bundle_sha256": digest(by_type[ENVIRONMENT_TYPE]),
                                       "manifest": dependency_manifest,
                                       "installed": json.loads((output / "dependencies-installed.json").read_bytes())}
        save(output / "regression.json", result)
        unpack(by_type[PACKAGE_TYPE], work / "package")
        unpack(by_type[DATASET_TYPE], work / "dataset")
        package_root = work / "package"
        package = json.loads((package_root / "package.json").read_bytes())
        if package["schema_version"] != PACKAGE_SCHEMA or package["source_revision"] != contract["source_revision"]:
            raise ValueError("built package does not match the selected source")
        source = relative(package_root, package["source_root"])
        runtime = relative(package_root, package["runtime_library"])
        models = [relative(package_root, path) for path in package["models"]]
        model = next(path for path in models if json.loads((path / "manifest.json").read_bytes())["model"]["input_shape"] == [1, 3, 640, 640])
        if not runtime.is_file() or runtime.is_symlink():
            raise ValueError("the built runtime library is missing")
        result["runtime_library"] = {"sha256": digest(runtime), "bytes": runtime.stat().st_size,
                                     "package_path": package["runtime_library"]}
        if result["runtime_library"]["sha256"] != package["runtime_sha256"]:
            raise ValueError("the runtime differs from its build manifest")
        if digest(relative(package_root, package["checkpoint"])) != digest(by_type[CHECKPOINT_TYPE]):
            raise ValueError("the built models and benchmark use different checkpoint inputs")
        result["model_manifest_sha256"] = digest(model / "manifest.json")
        environment = _environment(source, runtime, work)
        tests = package["native_tests"]
        native = [("operators", "operators", [], {})]
        resolutions = set()
        for test_model in models:
            resolution = json.loads((test_model / "manifest.json").read_bytes())["model"]["input_shape"][2]
            resolutions.add(resolution)
            model_bin = str(test_model / "model.bin")
            native.extend([(f"runtime_api_{resolution}", "runtime_api", [], {"YOLO26N_RUNTIME_API_TEST_MODEL": model_bin}),
                           (f"handoff_{resolution}", "handoff", [model_bin], {})])
            # The repository's qualification uses complete allocation-failure
            # sweeps at 320 and 640, rather than sampling arbitrary indices.
            if resolution in {320, 640}:
                native.extend((f"allocation_{mode}_{resolution}", "allocation", [model_bin, mode], {})
                              for mode in ("cold", "warm"))
        if resolutions != {320, 480, 640, 800, 960, 1280}:
            raise ValueError("qualification requires all six supported resolutions")
        for name, key, arguments, additions in native:
            executable = tests.get(key)
            if executable is None:
                result["checks"][name] = {"status": "not_available_in_revision"}
                continue
            executable = relative(package_root, executable)
            result["checks"][name] = run_command([str(executable), *arguments], cwd=source,
                environment={**environment, **additions}, log=output / (name + ".log"), timeout=remaining())
            save(output / "regression.json", result)
        if tests.get("components"):
            for check in ("contracts", "padding"):
                result["checks"]["components_" + check] = run_command(
                    [str(relative(package_root, tests["components"])), check], cwd=source,
                    environment=environment, log=output / ("components_" + check + ".log"), timeout=remaining())
        prepare_backend(source, work, environment, output, remaining(), python)
        result["checks"]["end_to_end"] = run_command([python, "-m", "pytest", "tests/end_to_end", "-q"],
            cwd=source, environment={**environment, "YOLO26N_E2E_RUNTIME": str(runtime),
                                    "YOLO26N_E2E_MODELS": ":".join(str(path) for path in models)},
            log=output / "end_to_end.log", timeout=remaining())
        # Both revisions see the same frozen dataset. The child resets its YAML
        # root to this private extraction, not the path used during packaging.
        dataset_yaml = relative(work / "dataset", contract["dataset_yaml"])
        if dataset_yaml.name == "benchmark.yaml" and not dataset_yaml.exists():
            # Match this repository's download_dataset.sh without fetching
            # anything: the pinned HF snapshot contains data.yaml. Only the
            # extraction-local root differs; the source YAML remains intact.
            data_yaml = dataset_yaml.with_name("data.yaml")
            lines = data_yaml.read_text().splitlines()
            lines = ["path: " + json.dumps(str(work / "dataset")) if line.startswith("path:") else line
                     for line in lines]
            dataset_yaml.write_text("\n".join(lines) + "\n")
        for index in range(3):
            sample_path = output / f"sample-{index + 1}.json"
            command = [python, str(Path(__file__).resolve()), "--benchmark-child", str(runtime),
                       str(model), str(dataset_yaml), str(work / "dataset"), str(sample_path)]
            outcome = run_command(command, cwd=source, environment=environment,
                                  log=output / f"sample-{index + 1}.log", timeout=remaining())
            if outcome["exit_code"] != 0:
                raise ValueError("COCO128 validation did not complete")
            sample = json.loads(sample_path.read_bytes())
            if (sample["images"] != 128 or sample["runtime_sha256"] != result["runtime_library"]["sha256"]
                    or not math.isfinite(sample["speed"]["inference"]) or sample["speed"]["inference"] <= 0
                    or not sample["accuracy"] or not all(math.isfinite(value) for value in sample["accuracy"].values())):
                raise ValueError("COCO128 validation returned invalid metrics")
            result["samples"].append(sample)
            save(output / "regression.json", result)
        result["performance"] = {"measurement_boundary": "Ultralytics validation inference ms/image",
                                 "aggregation": "median of three clean-process full COCO128 validations",
                                 "median_inference_ms": statistics.median(sample["speed"]["inference"] for sample in result["samples"])}
        result["qualification"] = "passed" if all(check["status"] in {"passed", "not_available_in_revision"}
            for check in result["checks"].values()) else "failed"
        result["status"] = "completed"
    except (OSError, ValueError, KeyError, TypeError, StopIteration, tarfile.TarError) as error:
        result["error"] = {"code": "RUNTIME_REGRESSION_FAILED", "description": str(error)}
        result["qualification"] = "failed" if any(check["status"] == "failed" for check in result["checks"].values()) else "incomplete"
    finally:
        result["environment"]["after"] = snapshot()
        save(output / "regression.json", result)
    return result


def benchmark_child(runtime, model, dataset_yaml, dataset_root, output):
    """Use Ultralytics' own validation results, not log-text metric parsing."""
    import torch
    import ultralytics
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils import YAML
    if ultralytics.__version__ != "8.4.108":
        raise ValueError("benchmark requires Ultralytics 8.4.108")
    torch.set_num_threads(4)
    before = snapshot()
    descriptor = output.parent / (output.stem + "_arm_yolo26n_pi5_model")
    descriptor.mkdir()
    save(descriptor / "arm-yolo26n-pi5.yaml", {"backend": "arm_yolo26n_pi5", "runtime": str(runtime), "model": str(model)})
    data = YAML.load(str(dataset_yaml))
    data.pop("download", None)
    data["path"] = str(dataset_root)
    local_yaml = output.parent / (output.stem + "-dataset.yaml")
    YAML.save(str(local_yaml), data)
    validator = DetectionValidator(args={"model": str(descriptor), "task": "detect", "mode": "val",
        "data": str(local_yaml), "imgsz": 640, "batch": 1, "device": "cpu", "workers": 0,
        "plots": False, "save_json": False, "project": str(output.parent / "validation"),
        "name": output.stem, "exist_ok": False})
    validator()
    metrics = validator.metrics
    save(output, {"ultralytics_version": ultralytics.__version__, "images": validator.seen,
                  "runtime_sha256": digest(runtime), "accuracy": {str(key): float(value) for key, value in metrics.results_dict.items()},
                  "speed": {str(key): float(value) for key, value in validator.speed.items()},
                  "dependencies": {"python": platform.python_version(), "torch": torch.__version__,
                                   "numpy": __import__("numpy").__version__,
                                   "torchvision": __import__("torchvision").__version__},
                  "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  "environment": {"before": before, "after": snapshot()}})


def run(context):
    result = evaluate(context, Path(os.environ["LOOM_TARGET_WORK_ROOT"]))
    save(Path(os.environ["LOOM_TARGET_RESULT"]), result)
    return 0 if result["status"] == "completed" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-child", nargs=5)
    arguments = parser.parse_args()
    if arguments.benchmark_child:
        benchmark_child(*(Path(value) for value in arguments.benchmark_child))
        return 0
    parser.error("invoke the queued adapter entry point")


if __name__ == "__main__":
    raise SystemExit(main())
