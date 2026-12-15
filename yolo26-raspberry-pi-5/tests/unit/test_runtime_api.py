"""Public Python runtime admission behavior that does not require Pi hardware."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from arm_yolo26n import Yolo26Detector, Yolo26nError, Yolo26nTensorSession, yolo26n
from arm_yolo26n.detector import _scale_boxes


def _write_model(directory: Path, payload: bytes) -> None:
    directory.mkdir()
    (directory / "model.bin").write_bytes(payload)
    manifest = {
        "kind": "yolo26n-exported-model",
        "version": 1,
        "model": {
            "checkpoint_sha256": "0" * 64,
            "class_names": ["first", "second"],
            "input_shape": [1, 3, 320, 320],
            "output_shape": [1, 6, 2100],
            "target": {
                "version": 1,
                "target": "linux-aarch64-raspberry-pi-5",
                "input_shape": [1, 3, 320, 320],
                "input_dtype": "fp32",
                "output_dtype": "fp32",
                "thread_count": 4,
            },
        },
        "artifact": {
            "path": "model.bin",
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
    }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class RuntimeAdmissionTests(unittest.TestCase):
    def test_default_library_prefers_the_matching_platform_wheel(self) -> None:
        bundled = Path(yolo26n.__file__).parent / "lib" / "libarm-yolo26n.so.1"
        with (
            patch.object(Path, "is_file", return_value=True),
            patch.object(Path, "read_text", side_effect=FileNotFoundError),
            patch.object(yolo26n.platform, "system", return_value="Linux"),
            patch.object(yolo26n.platform, "machine", return_value="aarch64"),
            patch.object(yolo26n, "_linux_aarch64_hwcap", return_value=yolo26n._REQUIRED_HWCAP),
        ):
            self.assertEqual(yolo26n._default_runtime_path(), bundled)

    def test_default_library_finds_the_debian_multiarch_install(self) -> None:
        system = Path("/usr/lib/aarch64-linux-gnu/libarm-yolo26n.so.1")
        with (
            patch.object(Path, "is_file", autospec=True, side_effect=lambda path: path == system),
            patch.object(yolo26n.platform, "system", return_value="Linux"),
            patch.object(yolo26n.platform, "machine", return_value="aarch64"),
            patch.object(yolo26n, "_linux_aarch64_hwcap", return_value=yolo26n._REQUIRED_HWCAP),
        ):
            self.assertEqual(yolo26n._default_runtime_path(), system)

    def test_default_library_requires_the_builds_cpu_features(self) -> None:
        cmake = Path(__file__).resolve().parents[2] / "src/runtime/CMakeLists.txt"
        # Revisit the Linux arm64 HWCAP bits when changing the packaged ISA.
        self.assertEqual(re.findall(r"-march=([\w.+-]+)", cmake.read_text()), ["armv8.2-a+fp16"])
        bits = (0, 1, 7, 8, 9, 10, 12)
        self.assertEqual(yolo26n._REQUIRED_HWCAP, sum(1 << bit for bit in bits))
        with (
            patch.object(Path, "is_file", return_value=True),
            patch.object(yolo26n.platform, "system", return_value="Linux"),
            patch.object(yolo26n.platform, "machine", return_value="aarch64"),
            patch.object(yolo26n, "_linux_aarch64_hwcap") as hwcap,
        ):
            for bit in bits:
                with self.subTest(bit=bit), self.assertRaisesRegex(Yolo26nError, "Armv8.2-A"):
                    hwcap.return_value = yolo26n._REQUIRED_HWCAP & ~(1 << bit)
                    yolo26n._default_runtime_path()

    def test_missing_library_names_the_install_options(self) -> None:
        with (
            patch.object(Path, "is_file", return_value=False),
            self.assertRaisesRegex(FileNotFoundError, "python3-arm-yolo26n.*wheel"),
        ):
            yolo26n._default_runtime_path()

    def test_default_library_requires_linux_aarch64(self) -> None:
        with (
            patch.object(Path, "is_file", return_value=True),
            patch.object(yolo26n.platform, "system", return_value="Linux"),
            patch.object(yolo26n.platform, "machine", return_value="x86_64"),
            self.assertRaisesRegex(Yolo26nError, "Linux AArch64"),
        ):
            yolo26n._default_runtime_path()

    def test_runtime_imports_do_not_load_opencv(self) -> None:
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from arm_yolo26n import Yolo26Detector, Yolo26nTensorSession; "
                "import sys; assert 'cv2' not in sys.modules",
            ],
            check=True,
        )

    def test_only_the_detector_requires_image_preprocessing(self) -> None:
        with (
            TemporaryDirectory() as directory,
            patch.object(yolo26n, "_NativeLibrary") as library,
            patch.object(yolo26n, "_validate_tensor"),
        ):
            model = Path(directory) / "model"
            _write_model(model, b"model")
            native = library.return_value
            native.preprocess_image = None
            native.tensor_info.return_value = (None, None)
            with Yolo26nTensorSession(runtime=__file__, model=model) as session:
                self.assertFalse(session.closed)
            native.destroy.reset_mock()
            with self.assertRaisesRegex(Yolo26nError, "make runtime"):
                Yolo26Detector(runtime=__file__, model=model)
            native.destroy.assert_called_once_with(native.create.return_value)

    def test_session_requires_runtime_and_model_as_separate_inputs(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(FileNotFoundError, "runtime library"):
                Yolo26nTensorSession(runtime=root / "missing.so", model=root / "missing-model")

            runtime = root / "libarm-yolo26n.so.1"
            runtime.write_bytes(b"not loaded because model admission fails first")
            with (
                patch.object(yolo26n, "_default_runtime_path", side_effect=AssertionError),
                self.assertRaisesRegex(FileNotFoundError, "model directory"),
            ):
                Yolo26nTensorSession(runtime=runtime, model=root / "missing-model")

    def test_session_rejects_a_model_that_does_not_match_its_manifest(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = root / "libarm-yolo26n.so.1"
            runtime.write_bytes(b"not loaded because model admission fails first")
            model = root / "model"
            _write_model(model, b"model")
            (model / "model.bin").write_bytes(b"damaged")

            with self.assertRaisesRegex(Yolo26nError, "'model.bin' does not match its manifest"):
                Yolo26nTensorSession(runtime=runtime, model=model)


class BoxScalingTests(unittest.TestCase):
    def test_only_a_side_rounded_to_zero_uses_the_one_pixel_scale(self) -> None:
        for length, expected in ((2, [0.5, 1]), (3, [1, 2])):
            for shape, axis in (((length, 2560), 1), ((2560, length), 0)):
                with self.subTest(shape=shape):
                    box = np.array([[32, 32, 64, 64]], dtype=np.float32)
                    box[0, axis::2] = [319.25, 319.5]
                    _scale_boxes(box, (640, 640), shape)
                    np.testing.assert_array_equal(box[0, axis::2], expected)
                    np.testing.assert_array_equal(box[0, 1 - axis :: 2], [128, 256])


if __name__ == "__main__":
    unittest.main()
