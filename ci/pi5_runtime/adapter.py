"""Run the repository regression evaluator through the existing Pi transport."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

from loominfra.campaigns import canonical_json_bytes
from loominfra.execution.adapter_contracts import AdapterFailure, AdapterResult, OutputFile
from loominfra.targets.pi5 import transport
from loominfra.targets.pi5.session import load_session


PLUGIN = "benchmarks/yolo26-runtime-regression/v1"
MEASUREMENT_TYPE = "application/vnd.arm.loom.pi5-runtime-regression+json"
RUNNER = Path(__file__).with_name("target_runner.py")
BENCHMARKS = RUNNER.parents[2] / "yolo26-raspberry-pi-5/benchmarks"
TARGET_ID = "raspberry-pi-5/v1"
INPUT_SUFFIXES = {
    "application/octet-stream": ".pt",
    "application/vnd.arm.loom.coco128+tar": ".tar",
    "application/vnd.arm.loom.yolo26-benchmark+json": ".json",
    "application/vnd.arm.optimized-runtimes.ci-build+zip": ".zip",
    "application/vnd.arm.loom.pi5-runtime-environment+tar": ".tar.gz",
}
CONTRACT_TYPE = "application/vnd.arm.loom.yolo26-benchmark+json"


def failure(code, *, retryable=False):
    return AdapterFailure("PI5_RUNTIME_" + code, "Runtime regression did not complete; inspect the evidence",
                          retryable=retryable, retry_after_seconds=60 if retryable else None)


def _evidence(output):
    receipt = output / "transport.json"
    archive = output / "evidence.tar"
    if not receipt.is_file():
        return ()
    try:
        received = json.loads(receipt.read_bytes()).get("outputs_received") is True
    except (ValueError, OSError):
        received = False
    with tarfile.open(archive, "a:" if received and archive.is_file() else "w:") as stream:
        stream.add(receipt, arcname="transport.json", recursive=False)
    return (OutputFile("package", archive, "application/x-tar"),)


def _attach_failure(error, output):
    try:
        receipt = json.loads((output / "transport.json").read_bytes())
        cleanup = isinstance(receipt, dict) and receipt.get("cleanup_confirmed") is True
    except (OSError, ValueError):
        cleanup = False
    error.details = {**(error.details or {}), "cleanup_confirmed": cleanup}
    error.outputs = _evidence(output)


def execute(task, lease, inputs, output_directory):
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    try:
        session = load_session()
        runner_sha = hashlib.sha256(RUNNER.read_bytes()).hexdigest()
        if (task["target_id"] != TARGET_ID or task.get("parameters") != {}
                or len(task["plugins"]) != 1 or task["plugins"][0]["ref"] != PLUGIN
                or len(inputs) != 5 or {item.media_type for item in inputs} != set(INPUT_SUFFIXES)
                or len({item.artifact_id for item in inputs}) != 5):
            raise failure("INPUT_INVALID")
        for item in inputs:
            if (item.path.is_symlink() or not item.path.is_file() or item.path.stat().st_size != item.bytes
                    or item.artifact_id != "artifact_" + item.sha256):
                raise failure("INPUT_INVALID")
            with item.path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != item.sha256:
                    raise failure("INPUT_INVALID")
        contract = json.loads(next(item.path for item in inputs if item.media_type == CONTRACT_TYPE).read_bytes())
        contract_sha = hashlib.sha256(canonical_json_bytes(contract)).hexdigest()
        task_id = "task_" + hashlib.sha256(canonical_json_bytes({"dispatch_id": task["dispatch_id"],
            "contract": task["contract"], "plugin": task["plugins"][0]})).hexdigest()
        context = {"schema_version": "loom.target-adapter-context/v1", "lease": dict(lease),
                   "task": {**task, "task_id": task_id, "stage": "benchmark",
                            "required_attestations": ["execution", "measurement"]}}
        timeout, maximum = task["budget"]["timeout_seconds"], task["budget"]["max_output_bytes"]
        if type(timeout) is not int or not 30 <= timeout <= 43200 or type(maximum) is not int or maximum < 1:
            raise failure("BUDGET_INVALID")
        try:
            with tempfile.TemporaryDirectory(prefix="program-", dir=output) as temporary:
                source_root = Path(temporary).resolve()
                shutil.copyfile(RUNNER, source_root / "target_runner.py")
                for name in ("__init__.py", "ultralytics/benchmark.py",
                             "ultralytics/arm_yolo26n_pi5_backend.py",
                             "ultralytics/patches/ultralytics-8.4.108-arm-yolo26-pi5.patch",
                             "reporting/__init__.py", "reporting/record_benchmark.py", "reporting/host_metrics.py"):
                    target = source_root / "benchmarks" / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(BENCHMARKS / name, target)
                program = transport.PythonProgram(session["python"], source_root,
                                                  "target_runner", "run", INPUT_SUFFIXES)
                receipt = transport.run(session, context, inputs, output,
                                        timeout_seconds=timeout - 5, max_output_bytes=maximum, program=program)
        except transport.TransportError as error:
            raise failure(str(error).upper(), retryable=str(error) == "input_transfer_failed") from None
        if receipt.get("cleanup_confirmed") is not True:
            raise failure("CLEANUP_UNCONFIRMED")
        if receipt["exit_code"] == 75:
            raise failure("TARGET_BUSY", retryable=True)
        path = output / "received/outputs/regression.json"
        result = json.loads(path.read_bytes())
        remote_result = json.loads((output / "received/result.json").read_bytes())
        if (remote_result != result or result["schema_version"] != "loom.pi5-runtime-regression-result/v1"
                or result["task_id"] != task_id or result["plugin_ref"] != PLUGIN
                or result["source_revision"] != contract["source_revision"] or result["role"] != contract["role"]
                or result["input_artifacts"] != sorted(item.artifact_id for item in inputs)
                or result["benchmark_contract_sha256"] != contract_sha):
            raise failure("RESULT_INVALID")
        if receipt["exit_code"] != 0 or result["status"] != "completed":
            raise failure("EVALUATION_FAILED")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        receipt.update({"schema_version": "loom.pi5-runtime-regression-transport/v1", "task_id": task_id,
                        "dispatch_id": task["dispatch_id"],
                        "program": {"module": program.module, "entrypoint": program.entrypoint,
                                    "python": program.python, "runner_sha256": runner_sha},
                        "promotion_eligible": False})
        (output / "transport.json").write_bytes(canonical_json_bytes(receipt) + b"\n")
        files = _evidence(output)
        return AdapterResult([OutputFile("measurement", path, MEASUREMENT_TYPE), *files],
            {"execution": {"predicate": "pi5.runtime-regression.completed", "result": "pass", "details_sha256": digest},
             "measurement": {"predicate": "pi5.runtime-regression.recorded", "result": "pass", "details_sha256": digest}},
            {"hostname": session["expected_hostname"], "architecture": session["expected_architecture"],
             "measurement_boundary": result["performance"]["measurement_boundary"]})
    except AdapterFailure as error:
        _attach_failure(error, output)
        raise
    except (OSError, ValueError, TypeError, KeyError, StopIteration):
        error = failure("RESULT_INVALID")
        _attach_failure(error, output)
        raise error from None
