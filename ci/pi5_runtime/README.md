# Raspberry Pi runtime comparison

This test compares two YOLO26n runtime commits on the Raspberry Pi 5. It lets a
maintainer check an unmerged change against a selected baseline. It reports
inference latency, accuracy differences, native-test outcomes and the files
needed to inspect the results.

The manual GitHub workflow accepts a candidate commit, branch or tag and an
optional baseline. The baseline defaults to the candidate's first parent.
Both become full commit SHAs before submission. Only a maintainer can submit
the AWS work. The workflow and these test tools come from the trusted default
branch; the selected candidate supplies runtime source, not AWS controller code.

## Responsibilities

This directory owns YOLO26n build and measurement policy. The
[platform repository](https://gitlab-iac.arm.com/loom/iac) owns AWS submission,
build supervision, the Pi work queue, target access, retries and stored results.
The workload adapter uses that platform's existing queued Python-program
interface. It does not introduce a separate Pi worker or direct SSH setup step.

`source_prepare.py` copies the selected source archive, the fixed checkpoint
and the trusted build scripts into a build input. It does not execute candidate
code or interpret its dependency declarations. `controller.py` declares the
build requests and benchmark inputs, then compares the returned measurements.
The platform installs that controller module in its reviewed cloud image.

## Native build

CMake owns the runtime's native dependencies, patches and compilation. Each
selected commit's `src/runtime/CMakeLists.txt` remains the authority for them.
The trusted `package_build.py` recipe uses the platform's existing package
builder for source validation, container supervision and output publication.
The platform provisions a separate CodeBuild project for these comparisons,
with public download access; the campaign build project's network rules stay
unchanged. The project starts an ephemeral host with two container stages:

1. `configure.sh` runs CMake in a container with public download access. This
   lets CMake fetch and patch its declared dependencies without a second
   dependency downloader or patch list in the submission code.
2. `build.sh` uses the retained CMake build directory to compile without a
   network. It packages the runtime, the checks available in that revision,
   and converted models for the six supported input sizes.

Neither container receives AWS credentials, the Docker socket or writable host
source files. They run as an unprivileged user with dropped capabilities and a
read-only root filesystem. The preparation container has its own Docker
network. Host firewall rules block metadata, private-network and host access;
they permit public HTTPS and DNS through `1.1.1.1` or `1.0.0.1`. IPv6 is
disabled in the containers as well as on the Docker network.
Preparation stops if these rules cannot be installed. The recipe removes its
network and rules after the supervised containers stop. If Docker cannot remove
the network, its firewall guards stay installed until the ephemeral build host
is torn down.

The build identity includes the exact source package, build recipes and inner
and outer builder images. An unchanged identity can reuse a successful native
package. A changed source or recipe requires a different build identity.

## Queued measurement

`adapter.py` submits `target_runner.py` through the existing Pi transport. All
target setup, checks and measurements run within that queued attempt.

The controller declares one fixed dataset, checkpoint and Python wheel bundle
for both revisions. The target runner creates a fresh scratch virtual
environment and installs those wheels with offline, hash-checked pip. It does
not inherit a campaign environment or install packages on the host. A private
copy of the pinned Ultralytics package receives the runtime backend patch and
removes its unused plotting-font download. Installed packages stay unchanged.

For each revision, the runner executes its packaged checks and three
fresh-process Ultralytics validations over all 128 COCO images, at 640 pixels,
batch size one and four CPU threads. The report compares the median inference
time from those three validations and the accuracy metrics from the same runs.
It preserves raw samples, logs, package identities and target observations.
Missing revision-specific checks are identified explicitly. Completion, check
outcomes and accuracy changes are separate results; this test does not impose
a new regression threshold.

The runner does not change governors, swap or page-cache policy. The platform
collects evidence and removes attempt scratch before releasing Pi admission.

## Validation and activation

Run the local workload behavior tests with:

```sh
PYTHONPATH=ci python -m pytest ci/pi5_runtime/tests
```

They exercise source staging, real scratch virtual
environments, offline pip, patching, child execution and comparison. Small
fixtures replace the expensive native runtime and third-party ML computations.

Cloud activation has not been performed. Before enabling the workflow, deploy
the reviewed images, adapter binding and Terraform configuration; verify the
preparation container's permitted downloads and blocked metadata/private
access; then complete a GitHub-triggered comparison through the Pi queue.
