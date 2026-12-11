"""Test manual authorization and the GitHub-to-cloud submission boundary."""

import io

import pytest

from pi5_runtime import github


class AwsError(Exception):
    def __init__(self, code):
        self.response = {"Error": {"Code": code}}


class S3:
    def __init__(self):
        self.objects = {}

    def get_object(self, *, Bucket, Key, **kwargs):
        if (Bucket, Key) not in self.objects:
            raise AwsError("NoSuchKey")
        body, digest = self.objects[Bucket, Key]
        return {"Body": io.BytesIO(body), "VersionId": "v1", "Metadata": {"sha256": digest}}

    def put_object(self, *, Bucket, Key, Body, Metadata, IfNoneMatch, **kwargs):
        assert IfNoneMatch == "*"
        if (Bucket, Key) in self.objects:
            raise AwsError("PreconditionFailed")
        self.objects[Bucket, Key] = (Body.read(), Metadata["sha256"])
        return {"VersionId": "v1"}

    def head_object(self, *, Bucket, Key):
        body, digest = self.objects[Bucket, Key]
        return {"VersionId": "v1", "ContentLength": len(body), "Metadata": {"sha256": digest}}


def environment():
    return {"GITHUB_REPOSITORY": github.REPOSITORY, "GITHUB_REPOSITORY_ID": github.REPOSITORY_ID,
        "GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_REF": "refs/heads/main",
        "GITHUB_WORKFLOW_REF": github.REPOSITORY + "/.github/workflows/pi5-runtime-comparison.yml@refs/heads/main",
        "GITHUB_ACTOR": "maintainer", "GITHUB_TRIGGERING_ACTOR": "rerunner", "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "1", "GITHUB_SHA": "c" * 40, "CANDIDATE_REF": "feature/experiment",
        "BASELINE_REF": ""}


def test_only_maintainers_can_start_or_rerun_the_default_branch_workflow():
    env = environment()
    github.authorize(env, lambda path: {"role_name": "maintain"})
    github.authorize(env, lambda path: {"role_name": "admin"})
    for denied in ("maintainer", "rerunner"):
        with pytest.raises(PermissionError):
            github.authorize(env, lambda path: {"role_name": "write" if f"/{denied}/" in path else "maintain"})
    for key, value in (("GITHUB_REF", "refs/heads/feature"), ("GITHUB_EVENT_NAME", "pull_request"),
                       ("GITHUB_REPOSITORY_ID", "1")):
        with pytest.raises(ValueError):
            github.authorize({**env, key: value}, lambda path: pytest.fail("Must reject before permission lookup"))


def test_rerun_keeps_original_commits_after_a_branch_moves(tmp_path):
    s3, env = S3(), environment()
    config = {"records_bucket": "records", "artifacts_bucket": "artifacts", "inputs": {"fixed": "inputs"}}
    calls = []

    def api(path):
        calls.append(path)
        return {"sha": "b" * 40, "parents": [{"sha": "a" * 40}]}

    def prepare(revision, output, cache):
        output.mkdir()
        bundle = output / "source.tar.gz"
        bundle.write_bytes(revision.encode())
        return {"source_bundle": {"path": str(bundle)}}

    original, reference = github.submission(s3, config, env, tmp_path, api=api, preparer=prepare)
    assert calls == [f"repos/{github.REPOSITORY}/commits/feature%2Fexperiment"]
    assert original["revisions"] == {"baseline": "a" * 40, "candidate": "b" * 40}
    env["GITHUB_RUN_ATTEMPT"] = "2"
    request, repeated = github.submission(s3, config, env, tmp_path,
        api=lambda path: pytest.fail("A rerun must not resolve moving refs"),
        preparer=lambda *args: pytest.fail("A rerun must not rebuild source archives"))
    assert (request, repeated) == (original, reference)
    assert request["github"]["run_attempt"] == 1
    with pytest.raises(ValueError, match="different inputs"):
        github.submission(s3, config, {**env, "CANDIDATE_REF": "other"}, tmp_path)
    path = tmp_path / "collision"
    path.write_bytes(b"different source")
    with pytest.raises(ValueError, match="different inputs"):
        github.publish(s3, "artifacts", github.PREFIX + "pi5-gh-123/inputs/candidate.tar.gz", path, "application/gzip")


def test_completed_cloud_result_produces_accuracy_and_latency_summary(tmp_path):
    s3 = S3()
    root = github.PREFIX + "pi5-gh-123/"
    config = {"cluster_arn": "cluster", "task_definition": "reviewed:7", "container_name": "controller",
              "network_configuration": {}, "records_bucket": "records", "log_group": "/comparison"}
    report = {"run_id": "pi5-gh-123", "revisions": {"baseline": "a" * 40, "candidate": "b" * 40},
        "median_inference_ms": {"baseline": 40, "candidate": 38}, "latency_change_percent": -5,
        "accuracy": {"mAP": {"baseline": .7, "candidate": .69, "difference": -.01}},
        "qualification": {"baseline": "passed", "candidate": "passed"}}
    path = tmp_path / "comparison.json"
    path.write_bytes(github.canonical(report))
    ref = github.publish(s3, "records", root + "comparison.json", path, "application/json")
    path.write_bytes(github.canonical({"status": "completed", "comparison": ref}))
    github.publish(s3, "records", root + "attempts/2/result.json", path, "application/json")

    class ECS:
        def run_task(self, **args):
            assert args["taskDefinition"] == "reviewed:7"
            command = args["overrides"]["containerOverrides"][0]["command"]
            assert command[-2:] == ["--attempt", "2"]
            assert "--request-version-id" in command
            return {"tasks": [{"taskArn": "task"}]}

    request_ref = {"uri": "s3://records/" + root + "request.json", "version_id": "v1", "sha256": "d" * 64, "bytes": 1}
    actual, result_ref = github.watch(ECS(), s3, config, {"run_id": "pi5-gh-123"}, request_ref, 2)
    text = github.summary(actual, result_ref)
    assert "-5.00%" in text and "38.0000 ms/image" in text
    assert "mAP | 0.700000 | 0.690000 | -0.010000" in text
    assert "versionId=v1" in text
    body, _ = s3.objects["records", root + "comparison.json"]
    s3.objects["records", root + "comparison.json"] = (body, "0" * 64)
    with pytest.raises(ValueError, match="digest"):
        github.watch(ECS(), s3, config, {"run_id": "pi5-gh-123"}, request_ref, 2)
