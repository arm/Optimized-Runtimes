#!/usr/bin/env python3
"""Use the shared Pi package builder with a CMake-owned preparation stage.

Only the ephemeral CodeBuild host runs this trusted recipe. Candidate CMake
runs without credentials in a public-egress-only container. Native compilation
then runs without a network, reusing that CMake configuration and its sources.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

# Block non-public IPv4 destinations, including both AWS metadata ranges and
# the host's Docker gateway. IPv6 is disabled on this dedicated bridge.
NON_PUBLIC = (
    "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8",
    "169.254.0.0/16", "172.16.0.0/12", "192.0.0.0/24", "192.0.2.0/24",
    "192.168.0.0/16", "198.18.0.0/15", "198.51.100.0/24", "203.0.113.0/24",
    "224.0.0.0/4", "240.0.0.0/4",
)


class NetworkCleanupError(RuntimeError):
    """A preparation network may still be live; its guard must remain installed."""


def command(*arguments):
    return subprocess.run(arguments, check=True, capture_output=True, text=True).stdout.strip()


@contextmanager
def preparation_network():
    """Fail closed if the ephemeral host cannot enforce the egress boundary."""
    suffix = uuid.uuid4().hex[:12]
    name, bridge, chain = "pi5-" + suffix, "bp" + suffix, "PI5_" + suffix
    cleanup = []
    try:
        # Install the complete guard before the first untrusted container can
        # join this bridge. DOCKER-USER covers forwarding; INPUT covers the host.
        command("iptables", "-w", "-N", chain)
        cleanup.append(("iptables", "-w", "-X", chain))
        cleanup.append(("iptables", "-w", "-F", chain))
        for destination in NON_PUBLIC:
            command("iptables", "-w", "-A", chain, "-d", destination, "-j", "REJECT")
        for resolver in ("1.1.1.1", "1.0.0.1"):
            for protocol in ("udp", "tcp"):
                command("iptables", "-w", "-A", chain, "-d", resolver, "-p", protocol,
                        "--dport", "53", "-j", "RETURN")
        command("iptables", "-w", "-A", chain, "-p", "tcp",
                "--dport", "443", "-j", "RETURN")
        command("iptables", "-w", "-A", chain, "-j", "REJECT")
        command("iptables", "-w", "-I", "DOCKER-USER", "1", "-i", bridge, "-j", chain)
        cleanup.append(("iptables", "-w", "-D", "DOCKER-USER", "-i", bridge, "-j", chain))
        command("iptables", "-w", "-I", "INPUT", "1", "-i", bridge, "-j", "REJECT")
        cleanup.append(("iptables", "-w", "-D", "INPUT", "-i", bridge, "-j", "REJECT"))
        command("docker", "network", "create", "--driver", "bridge", "--ipv6=false",
                "--opt", "com.docker.network.bridge.name=" + bridge, name)
        cleanup.append(("docker", "network", "rm", name))
        yield name
    finally:
        failures = []
        for arguments in reversed(cleanup):
            try:
                command(*arguments)
            except (OSError, subprocess.SubprocessError) as error:
                if arguments[:3] == ("docker", "network", "rm"):
                    # A supervised create/stop can be uncertain. If Docker
                    # cannot remove the network, leave every guard in place
                    # until the ephemeral CodeBuild host is torn down.
                    raise NetworkCleanupError("Pi preparation network may still be in use; firewall guards retained") from error
                failures.append(str(error))
        if failures:
            raise NetworkCleanupError("Pi preparation network cleanup unconfirmed: " + "; ".join(failures))


def container_script(root, source, output, image, network):
    common = ["--rm", "--pull", "never", "--platform", "linux/arm64", "--user", "65534:65534",
        "--cap-drop=ALL", "--security-opt", "no-new-privileges", "--read-only",
        "--sysctl", "net.ipv6.conf.all.disable_ipv6=1",
        "--sysctl", "net.ipv6.conf.default.disable_ipv6=1",
        "--tmpfs", "/tmp:rw,nosuid,nodev", "--mount", f"type=bind,src={source},dst=/source,readonly",
        "--mount", f"type=bind,src={root / 'native'},dst=/work", "--workdir", "/source",
        "--env", "HOME=/tmp", "--env", "SOURCE_DATE_EPOCH=0", "--entrypoint", "/bin/sh"]
    body = "#!/bin/sh\nset -eu\n"
    for phase, selected, script, extra in (
        ("configure", network, "/source/configure.sh", []),
        ("compile", "none", "/source/build.sh", ["/output"]),
    ):
        arguments = common + ["--network", selected]
        if phase == "configure":
            arguments += ["--dns", "1.1.1.1", "--dns", "1.0.0.1"]
        if phase == "compile":
            arguments += ["--mount", f"type=bind,src={output},dst=/output"]
        arguments += [image, script, *extra]
        body += f"phase={phase}\n"
        body += ': > "${LOOM_PREFLIGHT_DOCKER_CONTROL}/${phase}.launched"\nstatus=0\n'
        body += 'docker run --name "${LOOM_PREFLIGHT_DOCKER_ATTEMPT}-${phase}" '
        body += '--label "loom.preflight-attempt=${LOOM_PREFLIGHT_DOCKER_ATTEMPT}" '
        body += '--cidfile "${LOOM_PREFLIGHT_DOCKER_CONTROL}/${phase}.cid" '
        body += shlex.join(arguments) + ' || status=$?\n'
        body += 'printf \'%s\' "$status" > "${LOOM_PREFLIGHT_DOCKER_CONTROL}/${phase}.returned"\n'
        body += 'test "$status" = 0 || exit "$status"\n'
    path = root / "run-container.sh"
    path.write_text(body)
    path.chmod(0o700)
    return path


def build(value, *, source_bundle, patch_directory, work_root, output_directory):
    from loom.mobile_ngp.pi5_package_build import (
        CONFIGURATION, RESULT_SCHEMA, _extract, _package, _patch, _request,
    )
    from loom.mobile_ngp.source_toolchain_build import (
        SourceToolchainBuildError, _canonical, _failure_detail, _run_preflight,
        _sha256_file, _tree_sha256,
    )

    request = _request(value)
    if work_root.exists() or output_directory.exists():
        raise SourceToolchainBuildError("Pi work and output directories must not exist")
    source = work_root / "source"
    _extract(source_bundle, source, request)
    patch_set = _patch(source, patch_directory, request)
    for name in ("configure.sh", "build.sh"):
        if not (source / name).is_file():
            raise SourceToolchainBuildError("Pi runtime source is missing " + name)
    source_bindings = {
        "source_bundle_sha256": request["source_bundle_sha256"],
        "dependency_snapshot_sha256": request["dependency_snapshot_sha256"],
        "source_patch_set": patch_set,
        "source_patch_set_sha256": hashlib.sha256(_canonical(patch_set)).hexdigest(),
        "patched_source_tree_sha256": _tree_sha256(source),
    }
    source.chmod(0o755)
    package = work_root / "package"
    for path in (package, work_root / "native"):
        path.mkdir()
        path.chmod(0o777)  # Private ephemeral host directories; containers use UID 65534.
    environment = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp", "LANG": "C.UTF-8"}
    with preparation_network() as network:
        script = container_script(work_root, source.resolve(), package.resolve(), request["builder_image"], network)
        completed = _run_preflight([str(script)], environment, output_directory)
        if completed.returncode:
            raise SourceToolchainBuildError("Pi runtime build failed: " + _failure_detail(completed.stdout, completed.stderr))
    archive = output_directory / "toolchain.tar.gz"
    manifest_sha = _package(package, archive, request, source_bindings)
    result = {
        "schema_version": RESULT_SCHEMA, "build_id": request["build_id"], "status": "provisional",
        **source_bindings, "supported_configuration": CONFIGURATION,
        "builder_image": request["builder_image"], "build_recipe_revision": request["build_recipe_revision"],
        "toolchain": {"path": archive.name, "sha256": _sha256_file(archive),
            "size_bytes": archive.stat().st_size, "manifest_sha256": manifest_sha},
        "authority": "provisional-source-build", "independent_verification_required": True,
        "promotion_eligible": False,
    }
    (output_directory / "build-result.json").write_bytes(_canonical(result) + b"\n")
    return result


def main():
    from loom.mobile_ngp.source_toolchain_build import PreflightDockerCleanupError

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "source-bundle", "patch-directory", "work-root", "output-directory"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        build(json.loads(args.request.read_bytes()), source_bundle=args.source_bundle,
            patch_directory=args.patch_directory, work_root=args.work_root, output_directory=args.output_directory)
        return 0
    except (PreflightDockerCleanupError, NetworkCleanupError) as error:
        print(str(error), file=sys.stderr)
        return 126
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
