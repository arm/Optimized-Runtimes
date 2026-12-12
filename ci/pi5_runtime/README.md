# Raspberry Pi runtime comparison

A maintainer can measure a pull request's YOLO26n runtime against a main-branch
reference on the Raspberry Pi 5. The comparison uses packages from successful
[repository builds](../../.github/workflows/yolo26-raspberry-pi-5-build.yml), runs
the [existing benchmark](../../yolo26-raspberry-pi-5/benchmarks/ultralytics/README.md)
through the Pi work queue, and publishes a performance-review report.

## Start a comparison

In GitHub Actions, open **Compare YOLO26n on Raspberry Pi 5** on `main`.
Supply the Actions run IDs of a successful PR build and a successful main build.
Both must have retained benchmark artifacts. A missing or expired artifact
requires a normal build with the artifact-retention steps; the comparison does
not build arbitrary revisions. Only users with Maintain or Admin permission
can submit or rerun device work. Ordinary PR builds do not reserve the Pi.

The workflow checks the build runs, downloads their original artifact ZIPs and
checks their GitHub digests. Each ZIP contains the normal release packages, the
640-pixel exported model and metadata identifying the actual checked-out commit.
A PR build can test a merge commit rather than its branch head; the report
identifies the commit actually built. Selected binaries never execute in the
AWS-authorized submission job. That job uses short-lived GitHub OIDC credentials
to upload inputs and start the cloud controller.

## Measurement and ownership

This repository owns builds, benchmark settings and result interpretation.
The [platform](https://gitlab-iac.arm.com/loom/iac) owns the Fargate controller,
queue consumer, target admission and transport. `controller.py` prepares the
workload manifest and compares returned measurements. `adapter.py` supplies the
target runner and reviewed benchmark modules to the existing Python-program
transport. Neither starts a separate SSH installation or measurement.

For each revision, the queued attempt creates a scratch virtual environment,
installs the pinned offline wheel bundle and packaged runtime API, and calls the
repository benchmark entry point three times in fresh processes. Installation
uses the benchmark's existing `patch.sh` with offline inputs. Each run uses
the selected 640-pixel model, batch one, four native workers and the same pinned
128-image dataset. The existing evidence recorder captures accuracy, stage
timings, runtime/model identities and host observations. The report compares
the median inference time and accuracy across the three runs for each revision.
The successful GitHub builds supply their existing qualification-test results.

The runner records host conditions; it does not change governor, swap or
page-cache policy. Logs, measurements and cleanup evidence return through the
queue before target admission is released.

## Reports

The comparison follows the repository's
[performance-report format](../../yolo26-raspberry-pi-5/benchmarks/reporting/performance-report-template.md).
GitHub's run summary includes both build links and the report, with links to
the saved evidence. Files remain in the existing S3 artifact and records
buckets. A rerun resumes the original comparison rather than selecting new
builds. Execution completion is separate from a reviewer's acceptance of the
measured change.

No run edits `benchmarks/reporting/baseline.md` or commits results to the
repository. Updating the accepted baseline remains part of release review.

## Activation and validation

The workflow requires the reviewed platform deployment and the repository
Actions variable `LOOM_PI5_RUNTIME_COMPARISON`; provisioning and the first
queue-based comparison are separate deployment steps. The platform's
[deployment guide](https://gitlab-iac.arm.com/loom/iac/-/blob/main/docs/operations/github-runtime-comparisons.md)
lists them. The first reference build must contain the artifact-retention
steps; rerunning a historical workflow without those steps cannot supply it.

The build workflow runs behavior tests for artifact submission, scratch
installation, the existing benchmark/recorder and comparison. External services
and expensive ML execution are substituted. Run them locally with
`PYTHONPATH=ci python -m pytest ci/pi5_runtime/tests`. Two cross-repository tests
also need the platform's `src/` directory on `PYTHONPATH`; without it, pytest
reports those tests as skipped. A live queued run is still required before
declaring activation complete.
