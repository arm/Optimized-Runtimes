"""Compare existing GitHub build artifacts through the queued Pi benchmark."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import statistics
from urllib.parse import quote, urlencode, urlsplit


REPOSITORY = "arm/Optimized-Runtimes"
CONTRACT_TYPE = "application/vnd.arm.loom.yolo26-benchmark+json"
PACKAGE_TYPE = "application/vnd.arm.optimized-runtimes.ci-build+zip"
ENVIRONMENT_TYPE = "application/vnd.arm.loom.pi5-runtime-environment+tar"


def canonical(document):
    return json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def exact(reference):
    uri = urlsplit(reference["uri"])
    if uri.scheme != "s3" or not uri.netloc or not uri.path[1:] or uri.query or uri.fragment:
        raise ValueError("expected an exact S3 input reference")
    return {"bucket": uri.netloc, "key": uri.path[1:], "version_id": reference["version_id"],
            "sha256": reference["sha256"], "size_bytes": reference["bytes"]}


def publish(s3, bucket, path, media_type):
    from loominfra.mobile_ngp_source_builder import _put_file_once

    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    key = f"sha256/{digest[:2]}/{digest}"
    version = _put_file_once(s3, bucket=bucket, key=key, path=path, digest=digest, content_type=media_type)
    return {"uri": f"s3://{bucket}/{key}", "version_id": version, "sha256": digest, "bytes": path.stat().st_size}


def prepare(s3, request, config, directory):
    """Pass through immutable successful-build ZIPs; never build or execute code."""
    if request["schema_version"] != "loom.runtime-comparison-submission/v1" or request["repository"] != REPOSITORY:
        raise ValueError("unsupported runtime comparison submission")
    if "inputs" in config and request["inputs"] != config["inputs"]:
        raise ValueError("submission changed the configured benchmark inputs")
    for reference in [*request["packages"].values(), *request["inputs"].values()]:
        if exact(reference)["bucket"] != config["artifacts_bucket"]:
            raise ValueError("comparison input is outside the artifact boundary")
    return {**request, "artifacts_bucket": config["artifacts_bucket"],
            "records_bucket": config["records_bucket"]}


def make_workload(s3, run_id, role, submission):
    """Declare five exact inputs for the existing queued PythonProgram adapter."""
    from loominfra.execution.workload_inputs import load_workload_inputs
    from loominfra.mobile_ngp_source_builder import _download_exact, _put_json_once
    import tempfile

    contract = {"schema_version": "loom.pi5-runtime-regression-contract/v1",
        "source_revision": submission["revisions"][role], "role": role,
        "repository": submission["repository"], "build": submission["builds"][role],
        "benchmark_repetitions": 3, "input_size": 640, "batch_size": 1, "threads": 4,
        "ultralytics_version": "8.4.108", "dataset_yaml": "benchmark.yaml",
        "environment_sha256": submission["inputs"]["environment"]["sha256"]}
    with tempfile.TemporaryDirectory(prefix="pi5-runtime-contract-") as temporary:
        # The queue's established content store requires /sha256/... URIs.
        # Import the original ZIP byte-for-byte; never unpack or repackage it
        # on this credentialed host. The submission retains its original ref.
        path = Path(temporary) / "github-artifact.zip"
        _download_exact(s3, exact(submission["packages"][role]), path, maximum_bytes=None)
        package_reference = publish(s3, submission["artifacts_bucket"], path, PACKAGE_TYPE)
        path = Path(temporary) / "contract.json"
        path.write_bytes(canonical(contract))
        contract_reference = publish(s3, submission["artifacts_bucket"], path, CONTRACT_TYPE)
    references = [(submission["inputs"]["dataset"], "application/vnd.arm.loom.coco128+tar"),
        (submission["inputs"]["checkpoint"], "application/octet-stream"),
        (contract_reference, CONTRACT_TYPE), (package_reference, PACKAGE_TYPE),
        (submission["inputs"]["environment"], ENVIRONMENT_TYPE)]
    document = {"schema_version": "loom.workload-inputs/v1", "parameters": {}, "inputs": [
        {**ref, "artifact_id": "artifact_" + ref["sha256"], "media_type": media} for ref, media in references]}
    load_workload_inputs(canonical(document), artifacts_bucket=submission["artifacts_bucket"])
    return _put_json_once(s3, bucket=submission["records_bucket"],
        key=f"campaigns/v1/pi5/workloads/runtime-regression-{run_id}-{role}.json", value=document)


def evidence_link(label, reference):
    uri = urlsplit(reference["uri"])
    query = urlencode({"region": "us-west-2", "prefix": uri.path[1:], "versionId": reference["version_id"]})
    return f"[{label}](https://s3.console.aws.amazon.com/s3/object/{quote(uri.netloc, safe='')}?{query})"


def host_context(role, samples):
    """Summarize only the established recorder's measured Pi snapshots."""
    first = samples[0]["host"]["before"]
    lines = [f"- {role.title()} measured host: {first.get('model') or 'model unavailable'}; "
             f"{first.get('machine', 'architecture unavailable')}; kernel {first.get('kernel', 'unavailable')}."]
    for index, sample in enumerate(samples, 1):
        phases = [sample["host"][phase] for phase in ("before", "after")]
        summaries = []
        for host in phases:
            memory = host.get("memory_bytes", {})
            temperatures = [v["millidegrees_celsius"] / 1000 for v in host.get("temperature", [])
                            if v.get("millidegrees_celsius") is not None]
            summaries.append("; ".join([
                f"throttling={host.get('throttling')}", f"max temperature C={max(temperatures) if temperatures else 'unavailable'}",
                *(f"{key} bytes={memory.get(key, 'unavailable')}" for key in ("MemAvailable", "Cached", "SwapTotal", "SwapFree"))]))
        before, after = [host.get("virtual_memory_events", {}) for host in phases]
        deltas = ", ".join(f"{key} delta={after[key] - before[key] if key in before and key in after else 'unavailable'}"
                           for key in ("pgmajfault", "pswpin", "pswpout"))
        lines.append(f"- {role.title()} sample {index}, before → after: {summaries[0]} → {summaries[1]}; {deltas}.")
    return lines


def compare(run_id, submission, results):
    """Compare recorder evidence, leaving acceptance decisions to reviewers."""
    values = {role: results[role]["measurement"] for role in ("baseline", "candidate")}
    for role, value in values.items():
        if (value["source_revision"] != submission["revisions"][role]
                or value["role"] != role or value["status"] != "completed" or len(value["samples"]) != 3
                or value["python_environment"]["bundle_sha256"] != submission["inputs"]["environment"]["sha256"]
                or value["dataset"]["artifact_sha256"] != submission["inputs"]["dataset"]["sha256"]):
            raise ValueError("comparison does not contain three valid measurements of each selected revision")
    metrics = set(values["baseline"]["samples"][0]["metrics"]["accuracy"])
    timings, quality = {}, {}
    if not metrics:
        raise ValueError("comparison has no accuracy metrics")
    for role, value in values.items():
        for sample in value["samples"]:
            measured = sample["metrics"]
            latency = measured["speed"]["inference"]
            if (sample["exit_code"] != 0 or measured["images"] != 128
                    or not math.isfinite(latency) or latency <= 0
                    or set(measured["accuracy"]) != metrics
                    or any(not math.isfinite(number) for number in measured["accuracy"].values())):
                raise ValueError("comparison contains invalid or mismatched benchmark samples")
        timings[role] = statistics.median(sample["metrics"]["speed"]["inference"] for sample in value["samples"])
    for key in sorted(metrics):
        before, after = (statistics.median(sample["metrics"]["accuracy"][key] for sample in values[role]["samples"])
                         for role in ("baseline", "candidate"))
        quality[key] = {"baseline": before, "candidate": after, "difference": after - before}
    change = 100 * (timings["candidate"] / timings["baseline"] - 1)
    # Follow benchmarks/reporting/performance-report-template.md; retain every
    # recorder result in the evidence rather than updating canonical reports.
    rows = []
    for label, getter in (
        ("Source revision", lambda v: v["source_revision"]),
        ("Model manifest SHA-256", lambda v: v["samples"][0]["model_manifest"]["sha256"]),
        ("Runtime library SHA-256", lambda v: v["samples"][0]["runtime_library"]["sha256"]),
        ("Dataset name", lambda v: v["dataset"]["name"]),
        ("Dataset source-tree identity", lambda v: "archive sha256:" + v["dataset"]["artifact_sha256"]),
        ("Dataset configuration SHA-256", lambda v: v["dataset"]["configuration_sha256"]),
        ("Dataset images", lambda v: v["samples"][0]["metrics"]["images"]),
        ("Dataset instances", lambda v: v["samples"][0]["metrics"]["instances"]),
        ("Ultralytics arguments", lambda v: " ".join(v["samples"][0]["metrics"]["arguments"])),
    ):
        rows.append(f"| {label} | `{getter(values['baseline'])}` | `{getter(values['candidate'])}` |")
    measurement_rows = [f"| {key} | {value['baseline']:.6g} | {value['candidate']:.6g} | {value['difference']:+.6g} |"
                        for key, value in quality.items()]
    for stage in ("preprocess", "inference", "postprocess"):
        before, after = (statistics.median(sample["metrics"]["speed"][stage] for sample in values[role]["samples"])
                         for role in ("baseline", "candidate"))
        measurement_rows.append(f"| {stage} (ms/image) | {before:.6g} | {after:.6g} | {after-before:+.6g} |")
    evidence = {role: {key: value for key, value in results[role].items() if key != "measurement"}
                for role in values}
    links = []
    for role in values:
        references = [f"[GitHub build]({submission['builds'][role]['url']})",
                      evidence_link("execution event", results[role]["event"])]
        references.extend(evidence_link("recorder logs and results.json archive", output)
                          for output in results[role].get("outputs", []) if output["kind"] == "package")
        links.append(f"- {role.title()} evidence: " + ", ".join(references) + ".")
    markdown = "\n".join(["# YOLO26n performance review", "", "## Measured revisions", "",
        "| | Reference | Current |", "| --- | --- | --- |", *rows, "", "## Ultralytics results", "",
        "Median of three fresh-process validations per revision.", "",
        "| Measurement | Reference | Current | Difference |", "| --- | ---: | ---: | ---: |",
        *measurement_rows, "", f"Inference latency change: {change:+.3f}%.", "",
        *links,
        "", "## Measurement context", "",
        *(line for role in values for line in host_context(role, values[role]["samples"])), "",
        "The evidence archives contain all three sample-N/results.json files and benchmark.log files for each role.",
        "The comparison controller's host is not measurement evidence.", "", "## Review", "",
        "Selected baseline-versus-candidate evidence only; reviewer acceptance is required. Native qualification belongs to the successful GitHub build.", ""])
    return {"schema_version": "loom.pi5-runtime-regression-comparison/v1", "run_id": run_id,
        "repository": submission["repository"], "status": "completed", "revisions": submission["revisions"],
        "median_inference_ms": timings, "latency_change_percent": change, "accuracy": quality,
        "evidence": evidence, "report_markdown": markdown, "results": results,
        "scope": "selected baseline-versus-candidate comparison; not blind-campaign evidence"}
