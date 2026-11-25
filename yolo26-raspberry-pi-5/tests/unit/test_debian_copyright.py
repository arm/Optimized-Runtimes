"""Exercise attribution updates without downloading dependencies."""

import subprocess
import sys
import tarfile
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory


class DebianCopyrightTests(unittest.TestCase):
    def test_check_and_refresh_vendor_notices(self) -> None:
        script = Path(__file__).resolve().parents[2] / "debian/update_copyright.py"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            licence = root / "src/runtime/licenses/cpuinfo/LICENSE"
            licence.parent.mkdir(parents=True)
            licence.touch()
            with tarfile.open(root / "cpuinfo.tar.gz", "w:gz") as archive:
                for path, data in {
                    "LICENSE": b"Copyright (c) 2019-2020 Example Inc.\nCOPYRIGHT HOLDERS AND CONTRIBUTORS\n",
                    "src/test.c": b"// Copyright 2020-2021 Example Inc.\n",
                    "deps/LICENSE": b"Copyright 2024 Example Inc.\nCopyright (c) Other Authors\n",
                    "test/dmesg/boot.log": b"Copyright 2023 Kernel Driver\n",
                }.items():
                    entry = tarfile.TarInfo(f"cpuinfo-revision/{path}")
                    entry.size = len(data)
                    archive.addfile(entry, BytesIO(data))

            path = root / "debian/copyright"
            path.parent.mkdir()
            template = "Files: vendor/cpuinfo.tar.gz\nCopyright: {}\nLicense: BSD-2-clause\n"
            original = template.format("Out of date")
            path.write_text(original)
            command = [sys.executable, str(script), "."]
            check = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertNotEqual(check.returncode, 0)
            self.assertIn("make debian-copyright", check.stderr)
            self.assertEqual(path.read_text(), original)
            subprocess.run([*command, "--write"], cwd=root, check=True)
            expected = template.format("2019-2021, 2024 Example Inc.\n           Other Authors")
            self.assertEqual(path.read_text(), expected)
            subprocess.run(command, cwd=root, check=True)

            licence.unlink()
            check = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertNotEqual(check.returncode, 0)
            self.assertIn("Missing LICENSE", check.stderr)
