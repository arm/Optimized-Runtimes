"""Exercise the generic Python binding with an independent C runtime."""

import ctypes
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from arm_yolo26n._runtime import FP32, RuntimeBindings

_RUNTIME = Path(__file__).resolve().parents[2] / "src" / "runtime"


class RuntimeBindingsTests(unittest.TestCase):
    def test_identity_runtime(self) -> None:
        with TemporaryDirectory() as directory:
            library = Path(directory) / "libidentity.so"
            subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-shared",
                    "-fPIC",
                    "-I",
                    str(_RUNTIME),
                    str(_RUNTIME / "tests" / "identity_runtime.c"),
                    "-o",
                    str(library),
                ],
                check=True,
            )
            bindings = RuntimeBindings(ctypes.CDLL(str(library)), "arm_identity_get_api")
            with self.assertRaisesRegex(
                RuntimeError, r"runtime creation failed with status 4 \(invalid identity model\)"
            ):
                bindings.create(b"invalid")
            handle = bindings.create(b"identity")
            try:
                source = ctypes.c_float(1.25)
                destination = ctypes.c_float()
                size = ctypes.sizeof(source)
                for info in bindings.tensor_info(handle):
                    self.assertEqual((info.dtype, info.rank, info.shape[0]), (FP32, 1, 1))
                    self.assertEqual((info.byte_size, info.byte_strides[0]), (size, size))
                    self.assertEqual(info.alignment, ctypes.alignment(ctypes.c_float))
                bindings.execute(
                    handle, ctypes.addressof(source), size, ctypes.addressof(destination), size
                )
                self.assertEqual(destination.value, source.value)
            finally:
                bindings.destroy(handle)
