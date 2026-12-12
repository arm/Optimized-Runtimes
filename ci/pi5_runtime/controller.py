"""Compare existing GitHub build artifacts through the queued Pi benchmark."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from urllib.parse import quote, urlencode, urlsplit

REPOSITORY = "arm/Optimized-Runtimes"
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


def make_workload(s3, run_id, role, submission):
    """Submit the retained build with the existing dataset and offline wheels."""
    import tempfile

    from loominfra.execution.workload_inputs import load_workload_inputs
    from loominfra.mobile_ngp_source_builder import _download_exact, _put_json_once

    parameters = {"source_revision": submission["revisions"][role], "role": role,
        "repository": submission["repository"], "build": submission["builds"][role],
        "checkpoint_sha256": submission["inputs"]["checkpoint"]["sha256"]}
    with tempfile.TemporaryDirectory(prefix="pi5-build-import-") as temporary:
        # The queue's established content store requires /sha256/... URIs.
        # Import the original ZIP byte-for-byte; never unpack or repackage it
        # on this credentialed host. The submission retains its original ref.
        path = Path(temporary) / "github-artifact.zip"
        _download_exact(s3, exact(submission["packages"][role]), path, maximum_bytes=None)
        package_reference = publish(s3, submission["artifacts_bucket"], path, PACKAGE_TYPE)
    references = [(submission["inputs"]["dataset"], "application/vnd.arm.loom.coco128+tar"),
        (package_reference, PACKAGE_TYPE),
        (submission["inputs"]["environment"], ENVIRONMENT_TYPE)]
    document = {"schema_version": "loom.workload-inputs/v1", "parameters": parameters, "inputs": [
        {**ref, "artifact_id": "artifact_" + ref["sha256"], "media_type": media} for ref, media in references]}
    load_workload_inputs(canonical(document), artifacts_bucket=submission["artifacts_bucket"])
    return _put_json_once(s3, bucket=submission["records_bucket"],
        key=f"campaigns/v1/pi5/workloads/runtime-regression-{run_id}-{role}.json", value=document)


def evidence_link(label, reference):
    uri = urlsplit(reference["uri"])
    query = urlencode({"region": "us-west-2", "prefix": uri.path[1:], "versionId": reference["version_id"]})
    return f"[{label}](https://s3.console.aws.amazon.com/s3/object/{quote(uri.netloc, safe='')}?{query})"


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
    rows = [f"| Source revision | `{submission['revisions']['baseline']}` | `{submission['revisions']['candidate']}` |"]
    for field in ("model_manifest", "runtime_library"):
        hashes = [values[role]["samples"][0][field]["sha256"] for role in values]
        rows.append(f"| {field.replace('_', ' ').title()} SHA-256 | `{hashes[0]}` | `{hashes[1]}` |")
    measurement_rows = [f"| {key} | {value['baseline']:.6g} | {value['candidate']:.6g} | {value['difference']:+.6g} |"
                        for key, value in quality.items()]
    for stage in ("preprocess", "inference", "postprocess"):
        before, after = (statistics.median(sample["metrics"]["speed"][stage] for sample in values[role]["samples"])
                         for role in ("baseline", "candidate"))
        measurement_rows.append(f"| {stage} (ms/image) | {before:.6g} | {after:.6g} | {after-before:+.6g} |")
    links, context = [], []
    for role in values:
        references = [f"[GitHub build]({submission['builds'][role]['url']})",
                      evidence_link("execution event", results[role]["event"])]
        references.extend(evidence_link("recorder logs and results.json archive", output)
                          for output in results[role].get("outputs", []) if output["kind"] == "package")
        links.append(f"- {role.title()} evidence: " + ", ".join(references) + ".")
        hosts = [sample["host"][phase] for sample in values[role]["samples"] for phase in ("before", "after")]
        first = hosts[0]
        temperatures = [zone["millidegrees_celsius"] / 1000 for host in hosts
                        for zone in host.get("temperature", []) if zone.get("millidegrees_celsius") is not None]
        throttling = [host.get("throttling") for host in hosts]
        flags = sorted({item["raw"] for item in throttling if item is not None})
        context.append(f"- {role.title()}: {first.get('model') or 'model unavailable'}, "
            f"{first.get('machine', 'architecture unavailable')}, kernel {first.get('kernel', 'unavailable')}; "
            f"peak observed temperature: {max(temperatures) if temperatures else 'unavailable'} °C; "
            f"throttle flags: {', '.join(flags) if all(throttling) else 'incomplete observations'}.")
    dataset = values["baseline"]["dataset"]
    markdown = "\n".join(["# YOLO26n performance review", "", "## Measured revisions", "",
        "| | Reference | Current |", "| --- | --- | --- |", *rows, "", "## Ultralytics results", "",
        "Median of three fresh-process validations per revision.", "",
        "| Measurement | Reference | Current | Difference |", "| --- | ---: | ---: | ---: |",
        *measurement_rows, "", f"Inference latency change: {change:+.3f}%.", "",
        *links,
        "", "## Measurement context", "",
        f"Dataset: {dataset['name']}, 128 images; archive SHA-256 `{dataset['artifact_sha256']}`.", "", *context, "",
        ("Each evidence archive contains three results.json files and benchmark logs, including arguments, dataset configuration, "
         "memory, page-cache, page-fault and swap observations."), "", "## Review", "",
        "Selected baseline-versus-candidate evidence only; reviewer acceptance is required. Native qualification belongs to the successful GitHub build.", ""])
    return {"schema_version": "loom.pi5-runtime-regression-comparison/v1", "run_id": run_id,
        "repository": submission["repository"], "status": "completed", "revisions": submission["revisions"],
        "median_inference_ms": timings, "latency_change_percent": change, "accuracy": quality,
        "evidence": results, "report_markdown": markdown,
        "scope": "selected baseline-versus-candidate comparison; not blind-campaign evidence"}
