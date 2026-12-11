"""YOLO26n workload policy used by the trusted cloud comparison controller.

The controller image includes this module from its reviewed workflow revision.
Selected candidate sources are data here; their CMake, Python and test commands
run only inside the build containers or through the queued target adapter.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import statistics
import tarfile
import tempfile
from urllib.parse import urlsplit

from .source_prepare import CHECKPOINT_SHA256, REPOSITORY, canonical, sha256


CONTRACT_TYPE = "application/vnd.arm.loom.yolo26-benchmark+json"
ENVIRONMENT_TYPE = "application/vnd.arm.loom.pi5-runtime-environment+tar"


def exact(reference):
    uri = urlsplit(reference["uri"])
    if uri.scheme != "s3" or not uri.netloc or uri.query or uri.fragment:
        raise ValueError("expected an exact S3 input reference")
    return {"bucket": uri.netloc, "key": uri.path[1:], "version_id": reference["version_id"],
            "sha256": reference["sha256"], "size_bytes": reference["bytes"]}


def publish(s3, bucket, path, media_type):
    from loominfra.mobile_ngp_source_builder import _put_file_once

    digest = sha256(path)
    key = f"sha256/{digest[:2]}/{digest}"
    version = _put_file_once(s3, bucket=bucket, key=key, path=path, digest=digest, content_type=media_type)
    return {"uri": f"s3://{bucket}/{key}", "version_id": version, "sha256": digest, "bytes": path.stat().st_size}


def metadata(path):
    """Inspect only trusted preparation metadata; never execute archive contents."""
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        if len({member.name for member in members}) != len(members):
            raise ValueError("source bundle has duplicate members")
        selected = archive.getmember("source-info.json")
        if not selected.isfile() or selected.size > 65536:
            raise ValueError("source preparation metadata is invalid")
        with archive.extractfile(selected) as stream:
            result = json.load(stream)
        expected = {}
        for filename in ("configure.sh", "build.sh", "package_build.py"):
            member = archive.getmember(filename)
            if not member.isfile():
                raise ValueError("source bundle is missing a regular build recipe")
            with archive.extractfile(member) as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != sha256(Path(__file__).with_name(filename)):
                raise ValueError("source was prepared by a different workload recipe; submit a new run")
            expected[filename] = digest
    if result.get("recipes") != expected:
        raise ValueError("source metadata does not bind its build recipes")
    if result.get("checkpoint", {}).get("sha256") != CHECKPOINT_SHA256:
        raise ValueError("source metadata uses a different checkpoint")
    snapshot = hashlib.sha256(canonical({
        "repository_archive_sha256": result["repository_archive_sha256"],
        "checkpoint_sha256": CHECKPOINT_SHA256, "recipes": expected,
    })).hexdigest()
    if result.get("dependency_snapshot_sha256") != snapshot:
        raise ValueError("source dependency identity is invalid")
    return result


def prepare(s3, request, config, directory):
    """Create exact native-build requests from the maintainer's staged sources."""
    from loominfra.mobile_ngp_source_builder import _download_exact, _put_json_once
    from loominfra.mobile_ngp_source_preflight import build_identity, validate_preflight_request

    if request["repository"] != REPOSITORY:
        raise ValueError("this workload supports arm/Optimized-Runtimes only")
    if request["inputs"]["checkpoint"]["sha256"] != CHECKPOINT_SHA256:
        raise ValueError("comparison checkpoint differs from the frozen benchmark")
    if "inputs" in config and request["inputs"] != config["inputs"]:
        raise ValueError("submission changed the configured benchmark inputs")
    artifacts, records = config["artifacts_bucket"], config["records_bucket"]
    namespace = config.get("build_namespace", "pi5-runtime-regression")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    builds = {}
    for role in ("baseline", "candidate"):
        source = request["sources"][role]
        reference = exact(source)
        if reference["bucket"] != artifacts:
            raise ValueError("comparison source is outside the artifact boundary")
        archive = directory / (role + "-source.tar.gz")
        _download_exact(s3, reference, archive, maximum_bytes=None)
        info = metadata(archive)
        revision = request["revisions"][role]
        if (info.get("schema_version") != "loom.pi5-runtime-regression-input/v1"
                or info.get("repository") != REPOSITORY or info.get("revision") != revision):
            raise ValueError("source preparation does not match the selected repository revision")
        build = validate_preflight_request({
            "schema_version": "loom.mobile-ngp-source-toolchain-preflight/v1",
            "campaign_id": namespace, "attempt_id": f"{request['run_id']}-{role}",
            "build_recipe_revision": config["recipe_revision"], "builder_image": config["builder_image"],
            "supported_configuration": "pi5-linux-arm64-v1", "source_bundle": reference,
            "dependency_snapshot_sha256": hashlib.sha256(canonical({
                "prepared_inputs": info["dependency_snapshot_sha256"],
                "outer_builder_image": config["outer_image"],
            })).hexdigest(),
            "sources": {"campaign": {"revision": revision, "patch": None}},
        }, artifacts_bucket=artifacts)
        saved = _put_json_once(s3, bucket=records,
            key=f"campaign-builds/v1/{namespace}/requests/{request['run_id']}-{role}.json", value=build)
        builds[role] = {"revision": revision, "source": source,
            "request": saved, "build_identity": build_identity(build)}
    return {"schema_version": "loom.pi5-runtime-regression-request/v1", "run_id": request["run_id"],
        "repository": REPOSITORY, "inputs": request["inputs"], "builds": builds,
        "artifacts_bucket": artifacts, "records_bucket": records,
        "dataset_revision": "97d6ea181e9dd0784db880b705e426ad23d424e1"}


def make_workload(s3, run_id, role, submission, receipt):
    """Declare exact benchmark inputs; all target work belongs to the adapter."""
    from loominfra.execution.workload_inputs import load_workload_inputs
    from loominfra.mobile_ngp_source_builder import _download_exact, _put_json_once

    with tempfile.TemporaryDirectory(prefix="pi5-runtime-package-") as temporary:
        path = Path(temporary) / "package.tar.gz"
        _download_exact(s3, receipt["toolchain"], path, maximum_bytes=None)
        package = publish(s3, submission["artifacts_bucket"], path, "application/vnd.arm.loom.pi5-candidate+tar")
        contract = {"schema_version": "loom.pi5-runtime-regression-contract/v1",
            "source_revision": submission["builds"][role]["revision"], "role": role,
            "benchmark_repetitions": 3, "input_size": 640, "batch_size": 1, "threads": 4,
            "ultralytics_version": "8.4.108", "dataset_yaml": "benchmark.yaml",
            "environment_sha256": submission["inputs"]["environment"]["sha256"]}
        path = Path(temporary) / "contract.json"
        path.write_bytes(canonical(contract))
        contract_reference = publish(s3, submission["artifacts_bucket"], path, CONTRACT_TYPE)
    references = [(submission["inputs"]["dataset"], "application/vnd.arm.loom.coco128+tar"),
        (submission["inputs"]["checkpoint"], "application/octet-stream"),
        (contract_reference, CONTRACT_TYPE), (package, "application/vnd.arm.loom.pi5-candidate+tar"),
        (submission["inputs"]["environment"], ENVIRONMENT_TYPE)]
    document = {"schema_version": "loom.workload-inputs/v1", "parameters": {}, "inputs": [
        {**ref, "artifact_id": "artifact_" + ref["sha256"], "media_type": media} for ref, media in references]}
    load_workload_inputs(canonical(document), artifacts_bucket=submission["artifacts_bucket"])
    return _put_json_once(s3, bucket=submission["records_bucket"],
        key=f"campaigns/v1/pi5/workloads/runtime-regression-{run_id}-{role}.json", value=document)


def compare(run_id, submission, results):
    """Compare the same three-sample procedure, without inventing pass thresholds."""
    values = {role: results[role]["measurement"] for role in ("baseline", "candidate")}
    for role, value in values.items():
        if (value["source_revision"] != submission["builds"][role]["revision"]
                or value["role"] != role or value["status"] != "completed" or len(value["samples"]) != 3
                or value["python_environment"]["bundle_sha256"] != submission["inputs"]["environment"]["sha256"]):
            raise ValueError("comparison does not contain three valid measurements of each selected revision")
    metrics = set(values["baseline"]["samples"][0]["accuracy"])
    timings, quality = {}, {}
    if not metrics:
        raise ValueError("comparison has no accuracy metrics")
    for role, value in values.items():
        for sample in value["samples"]:
            latency = sample["speed"]["inference"]
            if (sample["images"] != 128 or not math.isfinite(latency) or latency <= 0
                    or set(sample["accuracy"]) != metrics
                    or any(not math.isfinite(number) for number in sample["accuracy"].values())):
                raise ValueError("comparison contains invalid or mismatched benchmark samples")
        timings[role] = statistics.median(sample["speed"]["inference"] for sample in value["samples"])
    for key in sorted(metrics):
        before, after = (statistics.median(sample["accuracy"][key] for sample in values[role]["samples"])
                         for role in ("baseline", "candidate"))
        quality[key] = {"baseline": before, "candidate": after, "difference": after - before}
    return {"schema_version": "loom.pi5-runtime-regression-comparison/v1", "run_id": run_id,
        "repository": submission["repository"], "status": "completed",
        "revisions": {role: build["revision"] for role, build in submission["builds"].items()},
        "median_inference_ms": timings,
        "latency_change_percent": 100 * (timings["candidate"] / timings["baseline"] - 1),
        "accuracy": quality, "qualification": {role: value["qualification"] for role, value in values.items()},
        "results": results, "scope": "selected baseline-versus-candidate comparison; not blind-campaign evidence"}
