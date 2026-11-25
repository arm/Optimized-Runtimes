"""Refresh the vendor Copyright fields from the pinned source archives."""

import argparse
import re
import sys
import tarfile
from collections import defaultdict
from difflib import unified_diff
from itertools import groupby
from pathlib import Path

# Match standalone notices in licences and source comments, including undated ones.
NOTICE = re.compile(
    rb"^[ \t/*#]*(?:Copyright(?:[ \t]*\(c\))?|SPDX-FileCopyrightText:|\xc2\xa9)[ \t]+(.+)",
    re.IGNORECASE | re.MULTILINE,
)

# Spellings used interchangeably in XNNPACK's headers.
ALIASES = {
    "Andes Technology": "Andes Technology Corporation",
    "Google": "Google LLC",
    "Google, inc.": "Google, Inc.",
    "Imagination Technologies inc.": "Imagination Technologies, Inc.",
    "Imagination Technologies, inc.": "Imagination Technologies, Inc.",
    "Microchip": "Microchip, Inc.",
}


def notices(archive: Path) -> set[str]:
    found = set()
    with tarfile.open(archive, "r|gz") as source:
        for entry in source:
            # cpuinfo includes recorded kernel messages as test fixtures.
            if not entry.isfile() or Path(entry.name).match("test/dmesg/*.log"):
                continue
            data = source.extractfile(entry)
            assert data is not None
            found.update(line.decode().strip() for line in NOTICE.findall(data.read()))
    return found


def format_years(years: set[int]) -> str:
    ranges = []
    for _, group in groupby(enumerate(sorted(years)), lambda pair: pair[1] - pair[0]):
        run = [year for _, year in group]
        ranges.append(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}")
    return ", ".join(ranges)


def attribution(archive: Path) -> str:
    holders: dict[str, set[int]] = defaultdict(set)
    for line in notices(archive):
        line = line.removesuffix("*/").strip().removesuffix(" All rights reserved.")
        if re.match(r"(?:holders?|notice)\b", line, re.IGNORECASE):
            continue
        match = re.fullmatch(r"((?:\d{4}(?:-\d{4})?,?\s+)*)([^\d\s].*)", line)
        if not match:
            raise SystemExit(f"Unrecognised copyright notice in {archive.name}: {line}")
        dates, name = match.groups()
        if archive.name == "xnnpack.tar.gz":
            name = ALIASES.get(name, name)
        if not name.endswith("Inc."):
            name = name.removesuffix(".")
        years = holders[name]
        for start, end in re.findall(r"(\d{4})(?:-(\d{4}))?", dates):
            first, last = int(start), int(end or start)
            if first > last:
                raise SystemExit(f"Reversed copyright years in {archive.name}: {line}")
            years.update(range(first, last + 1))
    if not holders:
        raise SystemExit(f"No copyright holders found in {archive}")
    return "\n           ".join(
        f"{format_years(years)} {name}".strip() for name, years in sorted(holders.items())
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = Path("debian/copyright")
    original = path.read_text()
    remaining = {p.parent.name for p in Path("src/runtime/licenses").glob("*/LICENSE")}

    def refresh(field: re.Match[str]) -> str:
        name = field[2]
        if name not in remaining:
            raise SystemExit(f"Missing LICENSE or duplicate vendor entry for {name}")
        remaining.remove(name)
        return field[1] + attribution(args.inputs / f"{name}.tar.gz")

    field = r"(^Files: .*vendor/([\w-]+)\.tar\.gz\nCopyright: ).*(?:\n[ \t].*)*"
    updated, count = re.subn(field, refresh, original, flags=re.MULTILINE)
    if not count or remaining:
        raise SystemExit(f"Missing vendor attribution in {path}: {sorted(remaining)}")
    if original == updated:
        return
    if args.write:
        path.write_text(updated)
        return
    sys.stderr.writelines(
        unified_diff(
            original.splitlines(True), updated.splitlines(True), str(path), "upstream notices"
        )
    )
    raise SystemExit("Run 'make debian-copyright' and review the changes.")


if __name__ == "__main__":
    main()
