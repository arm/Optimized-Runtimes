"""Submit an explicitly authorized GitHub run; never execute selected source."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

from .source_prepare import REPOSITORY, canonical, prepare, sha256


REPOSITORY_ID = "1380346866"
PREFIX = f"runtime-comparisons/v1/github/{REPOSITORY_ID}/"


def github(path):
    request = Request("https://api.github.com/" + path, headers={
        "Authorization": "Bearer " + os.environ["GH_TOKEN"],
        "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
    })
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def authorize(environ=os.environ, api=github):
    expected = REPOSITORY + "/.github/workflows/pi5-runtime-comparison.yml@refs/heads/main"
    if (environ.get("GITHUB_REPOSITORY") != REPOSITORY
            or environ.get("GITHUB_REPOSITORY_ID") != REPOSITORY_ID
            or environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or environ.get("GITHUB_REF") != "refs/heads/main"
            or environ.get("GITHUB_WORKFLOW_REF") != expected):
        raise ValueError("Use the manual comparison workflow from this repository's main branch")
    for actor in {environ["GITHUB_ACTOR"], environ["GITHUB_TRIGGERING_ACTOR"]}:
        permission = api(f"repos/{REPOSITORY}/collaborators/{quote(actor, safe='')}/permission")
        if permission.get("role_name") not in ("maintain", "admin"):
            raise PermissionError("Only a repository maintainer or administrator may start or rerun this comparison")


def code(error):
    return getattr(error, "response", {}).get("Error", {}).get("Code")


def stored(s3, bucket, key, *, version=None):
    try:
        response = s3.get_object(Bucket=bucket, Key=key, **({"VersionId": version} if version else {}))
    except Exception as error:
        if code(error) in ("NoSuchKey", "404"):
            return None
        raise
    with response["Body"] as body:
        raw = body.read()
    digest = hashlib.sha256(raw).hexdigest()
    if response.get("Metadata", {}).get("sha256") != digest:
        raise ValueError("Stored comparison record does not match its digest")
    reference = {"uri": f"s3://{bucket}/{key}", "version_id": response["VersionId"],
                 "sha256": digest, "bytes": len(raw)}
    return json.loads(raw), reference


def publish(s3, bucket, key, path, media_type):
    digest, size = sha256(path), path.stat().st_size
    try:
        with path.open("rb") as body:
            response = s3.put_object(Bucket=bucket, Key=key, Body=body, IfNoneMatch="*",
                                    ContentType=media_type, Metadata={"sha256": digest})
    except Exception as error:
        if code(error) not in ("PreconditionFailed", "ConditionalRequestConflict", "412"):
            raise
        response = s3.head_object(Bucket=bucket, Key=key)
        if response.get("ContentLength") != size or response.get("Metadata", {}).get("sha256") != digest:
            raise ValueError("Immutable submission already contains different inputs") from None
    version = response.get("VersionId")
    if not version or version == "null":
        raise ValueError("Submission storage did not return an exact object version")
    return {"uri": f"s3://{bucket}/{key}", "version_id": version, "sha256": digest, "bytes": size}


def selected(api, ref):
    commit = api(f"repos/{REPOSITORY}/commits/{quote(ref, safe='')}")
    if re.fullmatch(r"[0-9a-f]{40}", commit["sha"]) is None:
        raise ValueError("GitHub did not resolve a full commit SHA")
    return commit


def submission(s3, config, environ, directory, *, api=github, preparer=prepare):
    run_id = "pi5-gh-" + environ["GITHUB_RUN_ID"]
    if re.fullmatch(r"pi5-gh-[1-9][0-9]{0,19}", run_id) is None:
        raise ValueError("Invalid GitHub run ID")
    root = PREFIX + run_id + "/"
    refs = {"baseline": environ.get("BASELINE_REF", ""), "candidate": environ["CANDIDATE_REF"]}
    if not refs["candidate"]:
        raise ValueError("Candidate ref is required")
    existing = stored(s3, config["records_bucket"], root + "request.json")
    if existing is not None:
        request, reference = existing
        if (request["requested_refs"] != refs or request["repository"] != REPOSITORY
                or request["repository_id"] != REPOSITORY_ID or request["run_id"] != run_id
                or request["inputs"] != config["inputs"]):
            raise ValueError("This GitHub run already submitted different inputs; start a new workflow run")
        return request, reference
    candidate = selected(api, refs["candidate"])
    if refs["baseline"]:
        baseline = selected(api, refs["baseline"])["sha"]
    else:
        if not candidate.get("parents"):
            raise ValueError("Candidate has no parent; supply a baseline ref")
        baseline = candidate["parents"][0]["sha"]
    revisions = {"baseline": baseline, "candidate": candidate["sha"]}
    sources = {}
    # Source preparation copies files and trusted recipes. Candidate CMake and
    # Python run only in CodeBuild and the queued target adapter, respectively.
    for role, revision in revisions.items():
        prepared = preparer(revision, directory / role, directory / "cache")
        path = Path(prepared["source_bundle"]["path"])
        sources[role] = publish(s3, config["artifacts_bucket"], root + f"inputs/{role}.tar.gz",
                                path, "application/gzip")
    request = {"schema_version": "loom.runtime-comparison-submission/v1", "run_id": run_id,
        "repository": REPOSITORY, "repository_id": REPOSITORY_ID,
        "github": {"run_id": environ["GITHUB_RUN_ID"], "run_attempt": int(environ["GITHUB_RUN_ATTEMPT"]),
                   "actor": environ["GITHUB_ACTOR"], "workflow_sha": environ["GITHUB_SHA"]},
        "requested_refs": refs, "revisions": revisions, "sources": sources, "inputs": config["inputs"]}
    path = directory / "request.json"
    path.write_bytes(canonical(request))
    return request, publish(s3, config["records_bucket"], root + "request.json", path, "application/json")


def watch(ecs, s3, config, request, reference, attempt, *, wait=lambda: time.sleep(20)):
    parsed = urlsplit(reference["uri"])
    command = ["--request-bucket", parsed.netloc, "--request-key", parsed.path[1:],
        "--request-version-id", reference["version_id"], "--request-sha256", reference["sha256"],
        "--request-bytes", str(reference["bytes"]), "--attempt", str(attempt)]
    started = ecs.run_task(cluster=config["cluster_arn"], taskDefinition=config["task_definition"],
        launchType="FARGATE", count=1, networkConfiguration=config["network_configuration"],
        clientToken=hashlib.sha256(f"{request['run_id']}:{attempt}".encode()).hexdigest(),
        startedBy="github-pi5-comparison",
        overrides={"containerOverrides": [{"name": config["container_name"], "command": command}]})
    if started.get("failures") or len(started.get("tasks", [])) != 1:
        raise RuntimeError("Comparison controller did not start")
    arn = started["tasks"][0]["taskArn"]
    key = PREFIX + request["run_id"] + f"/attempts/{attempt}/result.json"
    while True:
        result = stored(s3, config["records_bucket"], key)
        if result is not None:
            outcome, _ = result
            if outcome["status"] != "completed":
                raise RuntimeError(f"Comparison failed ({outcome.get('error_type', 'unknown')}); inspect {config['log_group']}")
            ref = outcome["comparison"]
            location = urlsplit(ref["uri"])
            if location.netloc != config["records_bucket"] or location.path[1:] != PREFIX + request["run_id"] + "/comparison.json":
                raise ValueError("Controller returned a result outside this comparison")
            report, actual = stored(s3, location.netloc, location.path[1:], version=ref["version_id"])
            if actual != ref:
                raise ValueError("Comparison result differs from its exact reference")
            return report, ref
        status = ecs.describe_tasks(cluster=config["cluster_arn"], tasks=[arn])
        if status.get("failures") or len(status.get("tasks", [])) != 1:
            raise RuntimeError("Controller status is unknown; do not submit a replacement comparison")
        if status["tasks"][0]["lastStatus"] == "STOPPED":
            # Re-read after STOPPED: the result can be published between the two calls.
            if stored(s3, config["records_bucket"], key) is None:
                raise RuntimeError(f"Controller stopped without a result; inspect {config['log_group']}")
        wait()


def summary(report, reference):
    revisions, timing = report["revisions"], report["median_inference_ms"]
    lines = ["## YOLO26n / Raspberry Pi 5 comparison", "",
        f"Run: `{report['run_id']}`", "", "| Revision | Commit | Median inference |",
        "| --- | --- | --- |"]
    for role in ("baseline", "candidate"):
        sha = revisions[role]
        lines.append(f"| {role.title()} | [{sha[:12]}](https://github.com/{REPOSITORY}/commit/{sha}) | {timing[role]:.4f} ms/image |")
    lines += ["", f"Latency change: **{report['latency_change_percent']:+.2f}%** (positive is slower).",
        "Median of three complete COCO128 evaluations per revision, 640×640, batch 1, four threads.",
        "", "| Accuracy metric | Baseline | Candidate | Difference |", "| --- | --- | --- | --- |"]
    for name, value in sorted(report["accuracy"].items()):
        lines.append(f"| {name} | {value['baseline']:.6f} | {value['candidate']:.6f} | {value['difference']:+.6f} |")
    for role, qualification in report["qualification"].items():
        lines += ["", f"{role.title()} qualification: `{json.dumps(qualification, sort_keys=True)}`"]
    uri = urlsplit(reference["uri"])
    query = urlencode({"region": "us-west-2", "prefix": uri.path[1:], "versionId": reference["version_id"]})
    lines += ["", f"[Full comparison and evidence](https://s3.console.aws.amazon.com/s3/object/{uri.netloc}?{query})",
              "", "Execution completion is not an accuracy or performance acceptance decision."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("authorize", "run"))
    args = parser.parse_args()
    authorize()
    if not os.environ.get("COMPARISON_CONFIG"):
        raise ValueError("Comparison is not activated: configure the reviewed LOOM_PI5_RUNTIME_COMPARISON Actions variable")
    config = json.loads(os.environ["COMPARISON_CONFIG"])
    if (config["repository"] != REPOSITORY or config["repository_id"] != REPOSITORY_ID
            or config["submission_prefix"] != PREFIX):
        raise ValueError("Repository comparison configuration is outside the approved integration")
    if args.action == "authorize":
        return
    import boto3
    session = boto3.Session(region_name="us-west-2")
    if session.client("sts").get_caller_identity()["Account"] != "899042280320":
        raise ValueError("AWS credentials are outside Loom DEV")
    s3 = session.client("s3")
    with tempfile.TemporaryDirectory(prefix="github-pi5-") as directory:
        request, reference = submission(s3, config, os.environ, Path(directory))
    # A cancelled GitHub wait does not cancel AWS or release target admission.
    print("Submitted", request["run_id"], "— AWS retains execution and cleanup ownership", flush=True)
    report, reference = watch(session.client("ecs"), s3, config, request, reference,
                              int(os.environ["GITHUB_RUN_ATTEMPT"]))
    text = summary(report, reference)
    print(text)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as output:
        output.write(text)


if __name__ == "__main__":
    main()
