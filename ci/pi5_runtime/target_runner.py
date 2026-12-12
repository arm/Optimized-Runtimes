"""Prepare retained build outputs and invoke the repository benchmark on the Pi."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

PACKAGE_TYPE = "application/vnd.arm.optimized-runtimes.ci-build+zip"
DATASET_TYPE = "application/vnd.arm.loom.coco128+tar"
ENVIRONMENT_TYPE = "application/vnd.arm.loom.pi5-runtime-environment+tar"


def save(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, allow_nan=False) + "\n")


def unpack(path, destination):
    # Python's data filter rejects escaping paths/links and special files while
    # preserving the release package's ordinary, contained soname symlinks.
    with tarfile.open(path) as archive:
        archive.extractall(destination, filter="data")


def unpack_build(path, destination, parameters):
    """Read only the known outputs; never extract arbitrary ZIP member paths."""
    with zipfile.ZipFile(path) as archive:
        info = json.loads(archive.read("build/ci/build-info.json"))
        build = parameters["build"]
        if (info["built_sha"] != parameters["source_revision"]
                or info["repository"] != parameters["repository"]
                or str(info["run_id"]) != build["run_id"] or info["run_attempt"] != build["run_attempt"]):
            raise ValueError("build metadata differs from the selected successful build")
        packages = [name for name in archive.namelist()
                    if Path(name).match("dist/packages/arm-yolo26n-*-rpi5-trixie-arm64.tar.gz")]
        if len(packages) != 1:
            raise ValueError("build must contain one runtime release archive")
        members = {packages[0]: destination / "release.tar.gz",
                   **{f"dist/models/yolo26n-640/{name}": destination / "model" / name
                      for name in ("model.bin", "manifest.json")}}
        for name, target in members.items():
            if archive.namelist().count(name) != 1:
                raise ValueError("build contains duplicate output files")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
    unpack(destination / "release.tar.gz", destination / "release")
    return destination / "release", destination / "model"


def command(arguments, work, environment, log):
    # The shared transport supervises this job and its complete process group,
    # including pip and the benchmark. Do not add another timeout supervisor.
    with log.open("xb") as stream:
        subprocess.run(arguments, cwd=work, env=environment, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def evaluate(context, work):
    output = Path(context["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    parameters = context["task"]["parameters"]
    inputs = {item["media_type"]: item for item in context["inputs"]}
    result = {"status": "failed", "source_revision": parameters["source_revision"],
              "role": parameters["role"], "samples": [],
              "python_environment": {"bundle_sha256": inputs[ENVIRONMENT_TYPE]["sha256"]}}
    try:
        release, model = unpack_build(inputs[PACKAGE_TYPE]["path"], work / "build", parameters)
        manifest = json.loads((model / "manifest.json").read_bytes())
        if (manifest["model"]["input_shape"] != [1, 3, 640, 640]
                or manifest["model"]["checkpoint_sha256"] != parameters["checkpoint_sha256"]):
            raise ValueError("exported model differs from the fixed checkpoint or input size")
        unpack(inputs[DATASET_TYPE]["path"], work / "dataset")
        original = work / "dataset/data.yaml"
        dataset = work / "dataset/benchmark.yaml"
        original_bytes = original.read_bytes()
        lines = [line for line in original_bytes.decode().splitlines() if not line.startswith("path:")]
        dataset.write_text("path: " + json.dumps(str(work / "dataset")) + "\n" + "\n".join(lines) + "\n")
        result["dataset"] = {"name": "coco-128-by-sa", "artifact_sha256": inputs[DATASET_TYPE]["sha256"],
                             "configuration_sha256": hashlib.sha256(original_bytes).hexdigest()}
        unpack(inputs[ENVIRONMENT_TYPE]["path"], work / "dependencies")
        environment = {"PATH": "/usr/bin:/bin", "PYTHON": sys.executable,
            "HOME": str(work / "home"), "LANG": "C.UTF-8", "PYTHONPATH": str(Path(__file__).parent),
            "LD_LIBRARY_PATH": str(release / "lib"), "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "4", "YOLO_AUTOINSTALL": "false",
            "YOLO_OFFLINE": "true", "PYTHONNOUSERSITE": "1", "PIP_NO_INDEX": "1",
            "YOLO_CONFIG_DIR": str(work / "home/ultralytics"), "MPLCONFIGDIR": str(work / "home/matplotlib")}
        script = Path(__file__).parent / "benchmarks/ultralytics/patch.sh"
        wheels = list((release / "python").glob("arm_yolo26n-*.whl"))
        if len(wheels) != 1:
            raise ValueError("release must contain its Python API wheel")
        command(["/bin/bash", str(script), str(work / "venv"), str(work / "dependencies"), str(wheels[0])],
                work, environment, output / "environment-setup.log")
        for index in range(1, 4):
            sample = output / f"sample-{index}"
            command([str(work / "venv/bin/python"), "-m", "benchmarks.ultralytics.benchmark",
                     "--runtime", str(release / "lib/libarm-yolo26n.so.0"), "--model", str(model),
                     "--data", str(dataset), "--venv", str(work / "venv"), "--output-dir", str(sample),
                     "--revision", parameters["source_revision"], "--structured-metrics", "--threads", "4",
                     "--", "save_json=False", f"project={output / 'validation'}", f"name=sample-{index}"],
                    work, environment, output / f"sample-{index}.log")
            result["samples"].append(json.loads((sample / "results.json").read_bytes()))
            save(output / "regression.json", result)
        result["status"] = "completed"
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError, zipfile.BadZipFile,
            subprocess.CalledProcessError) as error:
        result["error"] = {"code": "RUNTIME_BENCHMARK_FAILED", "description": str(error)}
    save(output / "regression.json", result)
    return result


def run(context):
    result = evaluate(context, Path(os.environ["LOOM_TARGET_WORK_ROOT"]))
    save(Path(os.environ["LOOM_TARGET_RESULT"]), result)
    return 0 if result["status"] == "completed" else 2
