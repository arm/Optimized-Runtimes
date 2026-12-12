"""Deliver the reviewed benchmark through the shared Pi transport."""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

from loominfra.campaigns import canonical_json_bytes
from loominfra.execution.adapter_contracts import (
    AdapterFailure,
    AdapterResult,
    OutputFile,
)
from loominfra.targets.pi5 import transport
from loominfra.targets.pi5.session import load_session

RUNNER = Path(__file__).with_name("target_runner.py")
BENCHMARKS = RUNNER.parents[2] / "yolo26-raspberry-pi-5/benchmarks"
MEASUREMENT_TYPE = "application/vnd.arm.loom.pi5-runtime-regression+json"
BENCHMARK_FILES = ("__init__.py", "ultralytics/benchmark.py", "ultralytics/patch.sh",
    "ultralytics/arm_yolo26n_pi5_backend.py", "ultralytics/patches/ultralytics-8.4.108-arm-yolo26-pi5.patch",
    "reporting/__init__.py", "reporting/record_benchmark.py", "reporting/host_metrics.py")


def evidence(output):
    receipt_path = output / "transport.json"
    try:
        receipt = json.loads(receipt_path.read_bytes())
        if not isinstance(receipt, dict):
            receipt = {}
    except (OSError, ValueError):
        receipt = {}
    archive = output / "evidence.tar"
    with tarfile.open(archive, "a:" if receipt.get("outputs_received") and archive.is_file() else "w:") as bundle:
        if receipt_path.is_file():
            bundle.add(receipt_path, arcname="transport.json", recursive=False)
    return receipt, OutputFile("package", archive, "application/x-tar")


def execute(task, lease, inputs, output_directory):
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    try:
        session = load_session()
        identity = {key: task[key] for key in ("dispatch_id", "contract", "plugins")}
        context = {"task": {**task, "task_id": "task_" + hashlib.sha256(canonical_json_bytes(identity)).hexdigest()},
                   "lease": dict(lease)}
        # The queue worker has checked exact inputs; transport checks the whole
        # transfer. Only the reviewed benchmark code is added here.
        with tempfile.TemporaryDirectory(prefix="program-", dir=output) as temporary:
            root = Path(temporary).resolve()
            shutil.copyfile(RUNNER, root / "target_runner.py")
            for name in BENCHMARK_FILES:
                target = root / "benchmarks" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(BENCHMARKS / name, target)
            program = transport.PythonProgram(session["python"], root, "target_runner", "run")
            receipt = transport.run(session, context, inputs, output,
                timeout_seconds=task["budget"]["timeout_seconds"] - 5,
                max_output_bytes=task["budget"]["max_output_bytes"], program=program)
        if receipt.get("cleanup_confirmed") is not True:
            raise AdapterFailure("PI5_CLEANUP_UNCONFIRMED", "Inspect target cleanup evidence", retryable=False)
        if receipt["exit_code"] == 75:
            raise AdapterFailure("PI5_TARGET_BUSY", "The Pi is busy", retryable=True, retry_after_seconds=60)
        path = output / "received/result.json"
        result = json.loads(path.read_bytes())
        if receipt["exit_code"] or result["status"] != "completed":
            raise AdapterFailure("PI5_BENCHMARK_FAILED", "Inspect benchmark logs", retryable=False)
        _, archive = evidence(output)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return AdapterResult([OutputFile("measurement", path, MEASUREMENT_TYPE), archive],
            {name: {"predicate": "pi5.runtime-regression." + name, "result": "pass", "details_sha256": digest}
             for name in ("execution", "measurement")},
            {"hostname": session["expected_hostname"], "architecture": session["expected_architecture"]})
    except (AdapterFailure, transport.TransportError, OSError, ValueError, KeyError, TypeError) as error:
        if isinstance(error, transport.TransportError):
            failure = AdapterFailure("PI5_TRANSPORT_FAILED", "Inspect transport evidence",
                                     **transport.failure_metadata(error, output))
        elif isinstance(error, AdapterFailure):
            failure = error
        else:
            failure = AdapterFailure("PI5_RESULT_INVALID", "Inspect benchmark evidence", retryable=False)
        receipt, archive = evidence(output)
        failure.outputs = (archive,)
        failure.details = {**(failure.details or {}), "cleanup_confirmed": receipt.get("cleanup_confirmed") is True}
        raise failure from None
