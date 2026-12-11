"""Exercise source staging and comparison without builds, downloads or a target."""

import hashlib
import io
import subprocess
from pathlib import Path
import tarfile

import pytest

from pi5_runtime import controller, package_build, source_prepare


@pytest.mark.parametrize("revision", ["a" * 40, "b" * 40])
def test_arbitrary_commit_staging_preserves_cmake_and_does_not_execute_it(tmp_path, monkeypatch, revision):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"frozen external checkpoint fixture")
    checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    monkeypatch.setattr(source_prepare, "CHECKPOINT_SHA256", checksum)
    monkeypatch.setattr(controller, "CHECKPOINT_SHA256", checksum)
    archive = tmp_path / "github.tar.gz"
    # This source is intentionally executable CMake. Staging must copy it, not
    # configure it on the credentialed submission/controller host.
    cmake = f'file(WRITE "{tmp_path / "candidate-ran"}" "bad")\n# arbitrary pin {revision}\n'.encode()
    with tarfile.open(archive, "w:gz") as stream:
        root = tarfile.TarInfo("arm-Optimized-Runtimes-" + revision)
        root.type = tarfile.DIRTYPE
        stream.addfile(root)
        item = tarfile.TarInfo(root.name + "/yolo26-raspberry-pi-5/src/runtime/CMakeLists.txt")
        item.size = len(cmake)
        stream.addfile(item, io.BytesIO(cmake))
    prepared = source_prepare.prepare(revision, tmp_path / "prepared", tmp_path / "cache",
                                     archive=archive, checkpoint=checkpoint)
    bundle = Path(prepared["source_bundle"]["path"])
    assert controller.metadata(bundle)["revision"] == revision
    with tarfile.open(bundle) as stream:
        assert stream.extractfile("source/yolo26-raspberry-pi-5/src/runtime/CMakeLists.txt").read() == cmake
        assert not any(name.startswith("dependencies/") for name in stream.getnames())
    assert not (tmp_path / "candidate-ran").exists()
    assert prepared["source_bundle"]["sha256"] == source_prepare.sha256(bundle)


def test_source_archive_cannot_write_outside_its_root(tmp_path):
    archive = tmp_path / "unsafe.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        item = tarfile.TarInfo("root/../../outside")
        item.size = 1
        stream.addfile(item, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="unsafe path"):
        source_prepare.extract(archive, tmp_path / "source")
    assert not (tmp_path / "outside").exists()


def test_comparison_preserves_accuracy_and_qualification_separately_from_completion():
    inputs = {"environment": {"sha256": "e" * 64}}
    submission = {"repository": source_prepare.REPOSITORY, "inputs": inputs,
                  "builds": {role: {"revision": revision * 40}
                             for role, revision in (("baseline", "a"), ("candidate", "b"))}}
    results = {}
    for role, timings, accuracy in (("baseline", [10, 20, 30], .7), ("candidate", [9, 18, 27], .69)):
        results[role] = {"measurement": {"status": "completed", "role": role,
            "source_revision": submission["builds"][role]["revision"],
            "qualification": "passed" if role == "baseline" else "failed",
            "python_environment": {"bundle_sha256": inputs["environment"]["sha256"]},
            "samples": [{"images": 128, "speed": {"inference": value}, "accuracy": {"mAP": accuracy}}
                        for value in timings]}}
    report = controller.compare("pi5-gh-123", submission, results)
    assert report["status"] == "completed"
    assert report["median_inference_ms"] == {"baseline": 20, "candidate": 18}
    assert report["latency_change_percent"] == pytest.approx(-10)
    assert report["accuracy"]["mAP"]["difference"] == pytest.approx(-.01)
    assert report["qualification"]["candidate"] == "failed"
    results["candidate"]["measurement"]["python_environment"]["bundle_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="selected revision"):
        controller.compare("pi5-gh-123", submission, results)


@pytest.mark.parametrize("live_container", [False, True])
def test_preparation_guard_is_not_removed_while_its_network_might_be_live(monkeypatch, live_container):
    calls = []

    def host(*arguments):
        calls.append(arguments)
        if arguments[:3] == ("docker", "network", "rm") and live_container:
            raise subprocess.CalledProcessError(1, arguments, stderr="network has active endpoints")
        return ""

    monkeypatch.setattr(package_build, "command", host)
    if live_container:
        with pytest.raises(package_build.NetworkCleanupError, match="guards retained"):
            with package_build.preparation_network():
                pass
        assert not any("-D" in arguments or "-F" in arguments or "-X" in arguments for arguments in calls)
    else:
        with package_build.preparation_network():
            pass
        assert any("-D" in arguments for arguments in calls)


def test_missing_firewall_support_prevents_preparation_from_starting(monkeypatch):
    calls = []

    def host(*arguments):
        calls.append(arguments)
        if arguments[0] == "iptables":
            raise FileNotFoundError("iptables")
        return ""

    monkeypatch.setattr(package_build, "command", host)
    with pytest.raises(FileNotFoundError):
        with package_build.preparation_network():
            pytest.fail("preparation must not start without its guard")
    assert not any(arguments[:3] == ("docker", "network", "create") for arguments in calls)
