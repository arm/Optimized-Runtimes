"""Exercise maintainer submission using GitHub and AWS service boundaries."""

import hashlib
import io
import json
from urllib.request import Request
import zipfile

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
            # Prefix-restricted ListBucket does not give GET permission to
            # distinguish an absent object from a forbidden object.
            raise AwsError("AccessDenied")
        body, digest = self.objects[Bucket, Key]
        return {"Body": io.BytesIO(body), "VersionId": "v1", "Metadata": {"sha256": digest}}

    def list_objects_v2(self, *, Bucket, Prefix, MaxKeys):
        keys = sorted(key for bucket, key in self.objects if bucket == Bucket and key.startswith(Prefix))
        return {"Contents": [{"Key": key} for key in keys[:MaxKeys]]}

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
        "GITHUB_RUN_ATTEMPT": "1", "GITHUB_SHA": "c" * 40, "CANDIDATE_RUN_ID": "12", "BASELINE_RUN_ID": "11"}


class GitHub:
    def __init__(self):
        self.runs, self.artifacts, self.downloads = {}, {}, {}
        for run_id, event, branch, revision in (("11", "push", "main", "a" * 40),
                                                ("12", "pull_request", "feature", "b" * 40)):
            self.runs[run_id] = {"id": int(run_id), "repository": {"id": int(github.REPOSITORY_ID)},
                "workflow_id": 17, "status": "completed", "conclusion": "success", "event": event,
                "head_branch": branch, "head_sha": revision if event == "push" else "d" * 40,
                "run_attempt": 2, "html_url": f"https://github.com/{github.REPOSITORY}/actions/runs/{run_id}"}
            metadata = {"repository": github.REPOSITORY, "built_sha": revision, "run_id": run_id, "run_attempt": 2}
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as archive:
                archive.writestr("build/ci/build-info.json", json.dumps(metadata))
                archive.writestr("dist/packages/runtime.tar.gz", b"not executed by submission")
            self.downloads[int(run_id)] = data.getvalue()
            self.artifacts[run_id] = {"id": int(run_id), "name": f"pi5-benchmark-{run_id}-2", "expired": False,
                "digest": "sha256:" + hashlib.sha256(data.getvalue()).hexdigest()}

    def api(self, path):
        if path.endswith("/actions/workflows/" + github.BUILD_WORKFLOW):
            return {"id": 17}
        run_id = path.split("/actions/runs/", 1)[1].split("/", 1)[0]
        if "/artifacts?" in path:
            return {"artifacts": [self.artifacts[run_id]], "total_count": 1}
        return self.runs[run_id]

    def download(self, artifact_id, destination):
        destination.write_bytes(self.downloads[artifact_id])


CONFIG = {"records_bucket": "records", "artifacts_bucket": "artifacts", "inputs": {"fixed": "inputs"}}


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
            github.authorize({**env, key: value}, lambda path: pytest.fail("Reject before permission lookup"))


def test_submission_stages_original_builds_and_rerun_keeps_their_identities(tmp_path):
    s3, env, service = S3(), environment(), GitHub()
    s3.objects["records", github.PREFIX + "pi5-gh-123/request.json.extra"] = (b"{}", "unused")
    request, reference = github.submission(s3, CONFIG, env, tmp_path, api=service.api, downloader=service.download)
    assert request["revisions"] == {"baseline": "a" * 40, "candidate": "b" * 40}
    # PR checkout is the built merge SHA, not the workflow run's head SHA.
    assert request["revisions"]["candidate"] != service.runs["12"]["head_sha"]
    for role, run_id in request["requested_runs"].items():
        key = github.PREFIX + f"pi5-gh-123/inputs/{role}.zip"
        assert s3.objects["artifacts", key][0] == service.downloads[int(run_id)]
        assert request["packages"][role]["uri"] == "s3://artifacts/" + key
        assert request["builds"][role]["run_attempt"] == 2
    env["GITHUB_RUN_ATTEMPT"] = "2"
    request_again, ref_again = github.submission(s3, CONFIG, env, tmp_path,
        api=lambda path: pytest.fail("A rerun uses saved artifacts even if GitHub artifacts expired"))
    assert (request_again, ref_again) == (request, reference)
    with pytest.raises(ValueError, match="different inputs"):
        github.submission(s3, CONFIG, {**env, "CANDIDATE_RUN_ID": "99"}, tmp_path)
    path = tmp_path / "collision.zip"
    path.write_bytes(b"different artifact")
    with pytest.raises(ValueError, match="different inputs"):
        github.publish(s3, "artifacts", github.PREFIX + "pi5-gh-123/inputs/candidate.zip", path, "application/zip")


@pytest.mark.parametrize("denied_operation", ["list", "get"])
def test_submission_does_not_treat_storage_access_denied_as_a_new_run(tmp_path, denied_operation):
    class Forbidden(S3):
        def list_objects_v2(self, **kwargs):
            if denied_operation == "list":
                raise AwsError("AccessDenied")
            return super().list_objects_v2(**kwargs)

        def get_object(self, **kwargs):
            raise AwsError("AccessDenied")

    s3 = Forbidden()
    key = github.PREFIX + "pi5-gh-123/request.json"
    s3.objects["records", key] = (b"{}", hashlib.sha256(b"{}").hexdigest())
    with pytest.raises(AwsError) as failed:
        github.submission(s3, CONFIG, environment(), tmp_path,
                          api=lambda path: pytest.fail("Do not submit new work after access failure"))
    assert failed.value.response["Error"]["Code"] == "AccessDenied"


@pytest.mark.parametrize("role,field,value", [
    ("12", "workflow_id", 99), ("12", "conclusion", "failure"), ("12", "event", "push"),
    ("12", "repository", {"id": 99}), ("11", "head_branch", "feature"),
])
def test_unapproved_or_unsuccessful_build_cannot_be_submitted(tmp_path, role, field, value):
    service = GitHub()
    service.runs[role][field] = value
    with pytest.raises(ValueError, match="successful"):
        github.submission(S3(), CONFIG, environment(), tmp_path, api=service.api, downloader=service.download)


@pytest.mark.parametrize("failure", ["expired", "digest", "metadata"])
def test_missing_or_mismatched_artifact_cannot_be_submitted(tmp_path, failure):
    service = GitHub()
    if failure == "expired":
        service.artifacts["12"]["expired"] = True
    elif failure == "digest":
        service.downloads[12] += b"modified"
    else:
        service.runs["12"]["run_attempt"] = 3
        service.artifacts["12"]["name"] = "pi5-benchmark-12-3"
    with pytest.raises(ValueError):
        github.submission(S3(), CONFIG, environment(), tmp_path, api=service.api, downloader=service.download)


def test_artifact_storage_redirect_does_not_receive_github_token():
    request = Request("https://api.github.com/artifact", headers={"Authorization": "Bearer test-token"})
    redirected = github.ArtifactRedirect().redirect_request(request, None, 302, "Found", {}, "https://storage.example/file")
    assert not redirected.has_header("Authorization")
    with pytest.raises(ValueError, match="HTTPS"):
        github.ArtifactRedirect().redirect_request(request, None, 302, "Found", {}, "http://storage.example/file")


def test_completed_cloud_result_publishes_workload_report_without_editing_repo(tmp_path):
    s3 = S3()
    root = github.PREFIX + "pi5-gh-123/"
    config = {"cluster_arn": "cluster", "task_definition": "reviewed:7", "container_name": "controller",
              "network_configuration": {}, "records_bucket": "records", "log_group": "/comparison"}
    report = {"report_markdown": "## Performance review\n\nBaseline: 40 ms. Candidate: 38 ms (-5%)."}
    path = tmp_path / "comparison.json"
    path.write_bytes(github.canonical(report))
    ref = github.publish(s3, "records", root + "comparison.json", path, "application/json")
    path.write_bytes(github.canonical({"status": "completed", "comparison": ref}))

    def complete():
        github.publish(s3, "records", root + "attempts/2/result.json", path, "application/json")

    class ECS:
        def run_task(self, **args):
            assert args["taskDefinition"] == "reviewed:7"
            command = args["overrides"]["containerOverrides"][0]["command"]
            assert command[-2:] == ["--attempt", "2"]
            return {"tasks": [{"taskArn": "task"}]}

        def describe_tasks(self, **args):
            return {"tasks": [{"lastStatus": "RUNNING"}]}

    request_ref = {"uri": "s3://records/" + root + "request.json", "version_id": "v1", "sha256": "d" * 64, "bytes": 1}
    # A missing result must keep polling despite missing GET returning 403.
    actual, result_ref = github.watch(ECS(), s3, config, {"run_id": "pi5-gh-123"}, request_ref, 2, wait=complete)
    text = github.summary(actual, result_ref)
    assert text.startswith(report["report_markdown"]) and "versionId=v1" in text
    assert list(tmp_path.iterdir()) == [path]
    body, _ = s3.objects["records", root + "comparison.json"]
    s3.objects["records", root + "comparison.json"] = (body, "0" * 64)
    with pytest.raises(ValueError, match="digest"):
        github.watch(ECS(), s3, config, {"run_id": "pi5-gh-123"}, request_ref, 2)
