"""Prepare immutable repository inputs without executing candidate code.

CMake in the credentialless build container owns native dependency retrieval,
patching and configuration. This module only normalizes a GitHub source archive,
adds the trusted build recipe and pinned checkpoint, and records their identities.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import posixpath
import re
import shutil
import tarfile
import tempfile
import urllib.request


REPOSITORY = "arm/Optimized-Runtimes"
PROJECT = "yolo26-raspberry-pi-5"
CHECKPOINT_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
CHECKPOINT_SHA256 = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as opened:
        while chunk := opened.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path, expected: str) -> None:
    if destination.exists():
        if sha256(destination) != expected:
            raise ValueError(f"Cached input has the wrong hash: {destination.name}")
        return
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open("xb") as output:
            shutil.copyfileobj(response, output)
        if sha256(temporary) != expected:
            raise ValueError(f"Downloaded input has the wrong hash: {url}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def extract(archive: Path, destination: Path) -> None:
    """Remove one wrapper; materialize internal file links without creating links."""
    destination.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as opened:
        members = opened.getmembers()
        roots = {PurePosixPath(member.name).parts[0] for member in members}
        if len(roots) != 1:
            raise ValueError("Source archive must contain one root")
        by_name = {member.name.rstrip("/"): member for member in members}
        if len(by_name) != len(members):
            raise ValueError("Source archive contains duplicate members")

        def regular_member(member: tarfile.TarInfo, visited: set[str]) -> tarfile.TarInfo:
            if member.isfile():
                return member
            if not member.issym() or member.name in visited:
                raise ValueError(f"Source archive contains an unsupported link: {member.name}")
            link = PurePosixPath(member.linkname)
            target = posixpath.normpath(str(PurePosixPath(member.name).parent / link))
            if link.is_absolute() or target not in by_name or target.split("/", 1)[0] not in roots:
                raise ValueError("Source archive link leaves its root")
            return regular_member(by_name[target], visited | {member.name})
        seen: set[str] = set()
        for member in members:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise ValueError("Source archive contains an unsafe path")
            if len(path.parts) == 1:
                if not member.isdir():
                    raise ValueError("Source archive wrapper must be a directory")
                continue
            relative = PurePosixPath(*path.parts[1:])
            if relative.as_posix() in seen:
                raise ValueError("Source archive contains a duplicate path")
            seen.add(relative.as_posix())
            target = destination.joinpath(*relative.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                regular = regular_member(member, set())
                target.parent.mkdir(parents=True, exist_ok=True)
                source = opened.extractfile(regular)
                if source is None:
                    raise ValueError("Cannot read source archive member")
                with source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                target.chmod(0o755 if regular.mode & 0o111 else 0o644)


def archive_tree(root: Path, destination: Path) -> None:
    with destination.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as opened:
            for path in sorted(root.rglob("*")):
                if path.is_symlink() or not (path.is_file() or path.is_dir()):
                    raise ValueError(f"Prepared input is not a regular file/directory: {path}")
                info = opened.gettarinfo(str(path), arcname=path.relative_to(root).as_posix())
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ""
                info.mode = 0o755 if path.is_dir() or path.stat().st_mode & 0o111 else 0o644
                if path.is_file():
                    with path.open("rb") as body:
                        opened.addfile(info, body)
                else:
                    opened.addfile(info)


def prepare(revision, output, cache, *, archive=None, checkpoint=None, repository=REPOSITORY):
    """Stage a full commit SHA; do not interpret its CMake or execute its code."""
    if repository != REPOSITORY or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("select a full arm/Optimized-Runtimes commit SHA")
    output.mkdir(parents=True, exist_ok=False)
    cache.mkdir(parents=True, exist_ok=True)
    if archive is None:
        archive = cache / f"repository-{revision}.tar.gz"
        if not archive.exists():
            partial = archive.with_suffix(".part")
            try:
                with urllib.request.urlopen(
                    f"https://api.github.com/repos/{repository}/tarball/{revision}", timeout=120
                ) as response, partial.open("xb") as body:
                    shutil.copyfileobj(response, body)
                partial.replace(archive)
            finally:
                partial.unlink(missing_ok=True)
    if checkpoint is None:
        checkpoint = cache / f"yolo26n-{CHECKPOINT_SHA256}.pt"
        download(CHECKPOINT_URL, checkpoint, CHECKPOINT_SHA256)
    if sha256(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("checkpoint differs from the fixed comparison checkpoint")
    with tempfile.TemporaryDirectory(prefix="pi5-runtime-input-", dir=output) as temporary:
        root = Path(temporary)
        extract(archive, root / "source")
        project = root / "source" / PROJECT
        if not (project / "src/runtime/CMakeLists.txt").is_file():
            raise ValueError("revision does not contain the supported YOLO26n CMake project")
        (root / "inputs").mkdir()
        shutil.copyfile(checkpoint, root / "inputs/yolo26n.pt")
        recipes = {}
        for filename in ("configure.sh", "build.sh", "package_build.py"):
            path = root / filename
            shutil.copyfile(Path(__file__).with_name(filename), path)
            path.chmod(0o755)
            recipes[filename] = sha256(path)
        metadata = {
            "schema_version": "loom.pi5-runtime-regression-input/v1",
            "repository": repository, "revision": revision,
            "repository_archive_sha256": sha256(archive),
            "checkpoint": {"url": CHECKPOINT_URL, "sha256": CHECKPOINT_SHA256},
            "recipes": recipes,
            "native_dependencies": "selected revision's CMake FetchContent declarations",
        }
        metadata["dependency_snapshot_sha256"] = hashlib.sha256(canonical({
            "repository_archive_sha256": metadata["repository_archive_sha256"],
            "checkpoint_sha256": CHECKPOINT_SHA256, "recipes": recipes,
        })).hexdigest()
        (root / "source-info.json").write_bytes(canonical(metadata) + b"\n")
        bundle = output / "source.tar.gz"
        archive_tree(root, bundle)
    receipt = {**metadata, "source_bundle": {"path": str(bundle.resolve()),
               "sha256": sha256(bundle), "size_bytes": bundle.stat().st_size}}
    (output / "source-preparation.json").write_bytes(canonical(receipt) + b"\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--repository", default=REPOSITORY, choices=[REPOSITORY])
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--cache-directory", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.revision, args.output_directory.resolve(),
        args.cache_directory.resolve(), archive=args.archive, checkpoint=args.checkpoint,
        repository=args.repository), indent=2))


if __name__ == "__main__":
    main()
