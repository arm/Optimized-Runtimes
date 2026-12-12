"""Exercise pass-through submission, workload creation, and recorder comparisons."""

import copy
import hashlib
import io
import json

import pytest

from pi5_runtime import controller


def reference(character):
    return {"uri": "s3://artifacts/sha256/" + character * 2 + "/" + character * 64, "version_id": "exact-version",
            "sha256": character * 64, "bytes": 123}


def submission():
    return {"schema_version": "loom.runtime-comparison-submission/v1", "run_id": "pi5-gh-123",
        "repository": controller.REPOSITORY, "requested_runs": {"baseline": "111", "candidate": "222"},
        "revisions": {"baseline": "a" * 40, "candidate": "b" * 40},
        "packages": {"baseline": reference("a"), "candidate": reference("b")},
        "inputs": {name: reference(character) for name, character in (("dataset", "c"), ("checkpoint", "d"), ("environment", "e"))},
        "builds": {role: {"revision": character * 40, "run_id": run, "run_attempt": 2,
                          "artifact_id": artifact, "artifact_digest": "sha256:" + character * 64,
                          "url": "https://github.com/arm/Optimized-Runtimes/actions/runs/" + run}
                   for role, character, run, artifact in (("baseline", "a", "111", 1001), ("candidate", "b", "222", 1002))}}


def test_preparation_passes_original_build_zip_refs_without_build_or_candidate_execution(tmp_path):
    request = submission()
    prepared = controller.prepare(object(), request,
        {"artifacts_bucket": "artifacts", "records_bucket": "records", "inputs": request["inputs"]}, tmp_path)
    assert prepared["packages"] == request["packages"]
    assert prepared["builds"] == request["builds"]
    assert not list(tmp_path.iterdir())


def test_workload_imports_original_zip_unchanged_through_real_platform_input_validation(tmp_path):
    """Only versioned S3 is substituted; publication/download/schema code is real."""
    from loominfra.execution.workload_inputs import load_workload_inputs
    from loominfra.mobile_ngp_source_builder import _read_exact_json
    from urllib.parse import urlsplit

    class S3:
        def __init__(self):
            self.objects = {}

        def put_object(self, *, Bucket, Key, Body, Metadata, **kwargs):
            body = Body.read() if hasattr(Body, "read") else Body
            version = "v" + str(len(self.objects))
            self.objects[Bucket, Key, version] = (body, Metadata)
            return {"VersionId": version}

        def get_object(self, *, Bucket, Key, VersionId):
            body, metadata = self.objects[Bucket, Key, VersionId]
            return {"Body": io.BytesIO(body), "ContentLength": len(body), "Metadata": metadata, "VersionId": VersionId}

    s3 = S3()
    request = controller.prepare(object(), submission(),
        {"artifacts_bucket": "artifacts", "records_bucket": "records"}, tmp_path)
    original = b'original GitHub ZIP bytes; not repackaged'
    digest = hashlib.sha256(original).hexdigest()
    key = "runtime-comparisons/v1/github/1380346866/pi5-gh-123/inputs/candidate.zip"
    version = s3.put_object(Bucket="artifacts", Key=key, Body=original, Metadata={"sha256": digest})["VersionId"]
    request["packages"]["candidate"] = {"uri": "s3://artifacts/" + key, "version_id": version, "bytes": len(original), "sha256": digest}
    original_ref = copy.deepcopy(request["packages"]["candidate"])
    reference = controller.make_workload(s3, request["run_id"], "candidate", request)
    document = _read_exact_json(s3, controller.exact(reference))
    _, inputs = load_workload_inputs(controller.canonical(document), artifacts_bucket="artifacts")
    package = next(item for item in inputs if item["media_type"] == controller.PACKAGE_TYPE)
    assert package["uri"] == f"s3://artifacts/sha256/{digest[:2]}/{digest}"
    assert s3.objects["artifacts", urlsplit(package["uri"]).path[1:], package["version_id"]][0] == original
    assert request["packages"]["candidate"] == original_ref
    contract_ref = next(item for item in inputs if item["media_type"] == controller.CONTRACT_TYPE)
    contract = _read_exact_json(s3, controller.exact(contract_ref))
    assert contract["build"] == request["builds"]["candidate"]
    assert contract["benchmark_repetitions"] == 3
    assert len(inputs) == 5


def comparison_results(request):
    results = {}
    for role, timings, accuracy in (("baseline", [10, 20, 30], .7), ("candidate", [9, 18, 27], .69)):
        results[role] = {"event": reference("f"), "outputs": [{"kind": "package", **reference("a")}],
            "measurement": {"status": "completed", "role": role,
            "source_revision": request["revisions"][role],
            "python_environment": {"bundle_sha256": request["inputs"]["environment"]["sha256"]},
            "dataset": {"name": "coco-128-by-sa", "artifact_sha256": request["inputs"]["dataset"]["sha256"],
                        "configuration_sha256": "d" * 64},
            "samples": [{"exit_code": 0, "metrics": {"images": 128, "instances": 929,
                "speed": {"preprocess": 1, "inference": value, "postprocess": 2},
                "accuracy": {"mAP": accuracy}, "arguments": ["val", "batch=1"]},
                "runtime_library": {"sha256": ("a" if role == "baseline" else "b") * 64},
                "model_manifest": {"sha256": "c" * 64},
                "host": {phase: {"machine": "aarch64", "model": "Raspberry Pi 5"} for phase in ("before", "after")}}
                for value in timings]}}
    return results


def test_comparison_reports_latency_accuracy_and_real_dataset_identity_without_claiming_acceptance():
    request = submission()
    results = comparison_results(request)
    original = copy.deepcopy(results)
    report = controller.compare("pi5-gh-123", request, results)
    assert report["status"] == "completed"
    assert report["median_inference_ms"] == {"baseline": 20, "candidate": 18}
    assert report["latency_change_percent"] == pytest.approx(-10)
    assert report["accuracy"]["mAP"]["difference"] == pytest.approx(-.01)
    markdown = report["report_markdown"]
    assert all(heading in markdown for heading in ("## Measured revisions", "## Ultralytics results", "## Measurement context", "## Review"))
    assert "coco-128-by-sa" in markdown and "c" * 64 in markdown
    assert "reviewer acceptance is required" in markdown
    assert "Raspberry Pi 5" in markdown and "aarch64" in markdown
    assert "[GitHub build](https://github.com/" in markdown
    assert "[recorder logs and results.json archive](https://s3.console.aws.amazon.com/" in markdown
    assert "versionId=exact-version" in markdown
    assert "host" not in report  # never substitute controller-host observations
    assert results == original
    assert report["evidence"]["candidate"]["event"] == results["candidate"]["event"]


@pytest.mark.parametrize("changed", ["environment", "dataset", "revision", "images", "latency"])
def test_comparison_rejects_incomparable_or_invalid_measurements(changed):
    request = submission()
    results = comparison_results(request)
    value = results["candidate"]["measurement"]
    if changed == "environment":
        value["python_environment"]["bundle_sha256"] = "d" * 64
    elif changed == "dataset":
        value["dataset"]["artifact_sha256"] = "d" * 64
    elif changed == "revision":
        value["source_revision"] = "d" * 40
    elif changed == "images":
        value["samples"][1]["metrics"]["images"] = 127
    else:
        value["samples"][1]["metrics"]["speed"]["inference"] = float("nan")
    with pytest.raises(ValueError):
        controller.compare("pi5-gh-123", request, results)
