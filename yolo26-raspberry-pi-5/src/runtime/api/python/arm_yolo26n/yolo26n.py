"""Low-level tensor access to the native YOLO26n runtime."""

from __future__ import annotations

import ctypes
import os
import platform
import threading
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np
from numpy.typing import NDArray

from ._model import _load_model
from .errors import Yolo26nError

__all__ = ["Yolo26nTensorSession"]

_NATIVE_FP32 = 1
_NATIVE_STATUS_OK = 0
# Linux arm64 <asm/hwcap.h> flags for the packaged -march=armv8.2-a+fp16 build.
_AT_HWCAP = 16
_REQUIRED_HWCAP = (
    (1 << 0)  # FP
    | (1 << 1)  # ASIMD
    | (1 << 7)  # CRC32
    | (1 << 8)  # ATOMICS
    | (1 << 9)  # FPHP
    | (1 << 10)  # ASIMDHP
    | (1 << 12)  # ASIMDRDM
)
type _FloatArray = NDArray[np.float32]
type _Uint8Array = NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class _PixelFormat:
    """Python view of one y26_native_pixel_format value."""

    native_value: int
    channels: int


# Native values must remain synchronized with y26_native_pixel_format in
# arm_yolo26n.h. Channel counts validate the interleaved source array.
_PIXEL_FORMATS = {
    "BGR": _PixelFormat(native_value=0, channels=3),
    "RGB": _PixelFormat(native_value=1, channels=3),
    "BGRX": _PixelFormat(native_value=2, channels=4),
}


class _TensorInfo(ctypes.Structure):
    """Layout of arm_runtime_tensor_info from arm_runtime.h."""

    _fields_ = [
        ("dtype", ctypes.c_int32),
        ("rank", ctypes.c_uint32),
        ("shape", ctypes.c_size_t * 4),
        ("byte_strides", ctypes.c_size_t * 4),
        ("byte_size", ctypes.c_size_t),
        ("alignment", ctypes.c_size_t),
    ]

    def validate(self, shape: tuple[int, ...]) -> None:
        if self.rank != len(shape) or tuple(self.shape[: self.rank]) != shape:
            raise Yolo26nError("YOLO26n runtime and model shapes disagree")
        fp32 = np.dtype(np.float32)
        size = fp32.itemsize
        for axis in reversed(range(self.rank)):
            if self.byte_strides[axis] != size:
                raise Yolo26nError("YOLO26n runtime requires a different tensor layout")
            size *= shape[axis]
        if self.dtype != _NATIVE_FP32 or self.byte_size != size or self.alignment != fp32.alignment:
            raise Yolo26nError("YOLO26n runtime requires incompatible FP32 buffers")


def _linux_aarch64_hwcap() -> int:
    # glibc reads the process's ELF auxiliary vector even when procfs is hidden.
    getauxval = ctypes.CDLL(None).getauxval
    getauxval.argtypes = [ctypes.c_ulong]
    getauxval.restype = ctypes.c_ulong
    return int(getauxval(_AT_HWCAP))


def _default_runtime_path() -> Path:
    runtime = Path(__file__).parent / "lib" / "libarm-yolo26n.so.1"
    # Prefer the wheel's bundled library, then the system package.
    if not runtime.is_file():
        runtime = Path("/usr/lib/aarch64-linux-gnu/libarm-yolo26n.so.1")
    if not runtime.is_file():
        raise FileNotFoundError(
            "the Arm YOLO26n native library is not installed; install libarm-yolo26n1 "
            "or the Raspberry Pi 5 platform wheel, or pass runtime=/path/to/libarm-yolo26n.so.1"
        )
    if platform.system() != "Linux" or platform.machine() not in {"aarch64", "arm64"}:
        raise Yolo26nError("the packaged YOLO26n runtime requires Linux AArch64")
    if _linux_aarch64_hwcap() & _REQUIRED_HWCAP != _REQUIRED_HWCAP:
        raise Yolo26nError("the packaged YOLO26n runtime requires Armv8.2-A with FP16")
    return runtime


class _NativeLibrary:
    """Bind the YOLO26n C API and translate calls to Python values."""

    def __init__(self, path: Path) -> None:
        self._raw = ctypes.CDLL(str(path), mode=os.RTLD_NOW | os.RTLD_LOCAL)
        self._raw.arm_runtime_create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._raw.arm_runtime_create.restype = ctypes.c_int32
        self._raw.arm_runtime_status_message.argtypes = [ctypes.c_int32]
        self._raw.arm_runtime_status_message.restype = ctypes.c_char_p
        for query in (self._raw.arm_runtime_get_input_info, self._raw.arm_runtime_get_output_info):
            query.argtypes = [ctypes.c_void_p, ctypes.POINTER(_TensorInfo)]
            query.restype = ctypes.c_int32
        self._raw.arm_runtime_execute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        self._raw.arm_runtime_execute.restype = ctypes.c_int32
        self._raw.y26_native_preprocess_image_no_resize.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        self._raw.y26_native_preprocess_image_no_resize.restype = ctypes.c_int32
        self._raw.arm_runtime_destroy.argtypes = [ctypes.c_void_p]
        self._raw.arm_runtime_destroy.restype = None

    def _check_status(self, status: int, operation: str) -> None:
        if status != _NATIVE_STATUS_OK:
            message = self._raw.arm_runtime_status_message(status).decode("ascii")
            raise Yolo26nError(f"YOLO26n {operation} failed with status {status} ({message})")

    def create(self, model: bytes) -> ctypes.c_void_p:
        model_pointer = ctypes.cast(ctypes.c_char_p(model), ctypes.c_void_p)
        handle = ctypes.c_void_p()
        status = self._raw.arm_runtime_create(model_pointer, len(model), ctypes.byref(handle))
        self._check_status(status, "runtime creation")
        return handle

    def validate_tensors(
        self, handle: ctypes.c_void_p, input_shape: tuple[int, ...], output_shape: tuple[int, ...]
    ) -> None:
        for query, shape in (
            (self._raw.arm_runtime_get_input_info, input_shape),
            (self._raw.arm_runtime_get_output_info, output_shape),
        ):
            info = _TensorInfo()
            self._check_status(query(handle, ctypes.byref(info)), "tensor query")
            info.validate(shape)

    def execute(
        self,
        handle: ctypes.c_void_p,
        model_input: _FloatArray,
        output: _FloatArray,
    ) -> None:
        status = self._raw.arm_runtime_execute(
            handle, model_input.ctypes.data, model_input.nbytes, output.ctypes.data, output.nbytes
        )
        self._check_status(status, "runtime execution")

    def preprocess_image_no_resize(
        self,
        frame: _Uint8Array,
        pixel_format: int,
        output: _FloatArray,
    ) -> None:
        """Invoke native preprocessing while preserving padded source rows."""
        status = self._raw.y26_native_preprocess_image_no_resize(
            frame.ctypes.data,
            _image_span_bytes(frame),
            frame.shape[0],
            frame.shape[1],
            frame.strides[0],
            pixel_format,
            output.ctypes.data,
            output.nbytes,
        )
        self._check_status(status, "runtime preprocessing")

    def destroy(self, handle: ctypes.c_void_p) -> None:
        self._raw.arm_runtime_destroy(handle)


def _image_span_bytes(frame: _Uint8Array) -> int:
    """Return bytes through the final pixel, including padding between rows."""
    final_row_offset = (frame.shape[0] - 1) * frame.strides[0]
    visible_row_bytes = frame.shape[1] * frame.shape[2]
    return int(final_row_offset + visible_row_bytes)


class Yolo26nTensorSession:
    """Execute raw tensors with the native runtime and converted model.

    This is the low-level Python interface. Use it when the caller already
    owns preprocessing and postprocessing and needs direct FP32 NCHW tensor
    execution. `Yolo26Detector` is the image-oriented API.

    A session owns one native model handle and its worker resources. Calls are
    deliberately non-reentrant; create independent sessions in separate
    processes when concurrent isolation is required. Prefer using the session
    as a context manager so the native resources are released deterministically.
    The runtime and model paths are keyword-only so callers cannot silently
    reverse two path-like arguments.
    """

    def __init__(self, *, model: str | Path, runtime: str | Path | None = None) -> None:
        runtime_path = _default_runtime_path() if runtime is None else Path(runtime)
        runtime_path = runtime_path.expanduser().resolve()
        if not runtime_path.is_file():
            raise FileNotFoundError(f"YOLO26n runtime library does not exist: {runtime_path}")
        model_data = _load_model(model)
        self.input_shape = model_data.input_shape
        self.output_shape = model_data.output_shape
        self.class_names = model_data.class_names
        self._lifecycle_lock = threading.Lock()
        self._handle = ctypes.c_void_p()
        try:
            self._native = _NativeLibrary(runtime_path)
            self._handle = self._native.create(model_data.model_bytes)
            self._native.validate_tensors(self._handle, self.input_shape, self.output_shape)
        except BaseException:
            self.close()
            raise

    @property
    def closed(self) -> bool:
        return not bool(self._handle.value)

    def execute(self, tensor: _FloatArray) -> _FloatArray:
        """Execute one FP32 NCHW tensor and return the raw YOLO26n prediction.

        The input must match `input_shape`. Unaligned or non-contiguous arrays
        are copied before entering native code. The returned FP32 array always
        has `output_shape`.
        """
        if self.closed:
            raise Yolo26nError("YOLO26n runtime is closed")
        if not isinstance(tensor, np.ndarray):
            raise TypeError("input must be a numpy.ndarray")
        if tensor.dtype != np.float32:
            raise TypeError("input array must have dtype float32")
        if tuple(tensor.shape) != self.input_shape:
            raise ValueError(f"input shape {tuple(tensor.shape)} does not match {self.input_shape}")
        # Native FP32 buffers require C-contiguous storage and natural float alignment.
        tensor = np.require(tensor, requirements=["C", "A"])
        if not self._lifecycle_lock.acquire(blocking=False):
            raise Yolo26nError("concurrent execution or close is not supported")
        try:
            if self.closed:
                raise Yolo26nError("YOLO26n runtime is closed")
            output = np.empty(self.output_shape, dtype=np.float32)
            self._native.execute(self._handle, tensor, output)
            return output
        finally:
            self._lifecycle_lock.release()

    def _prepare_image_without_resize(
        self,
        frame: _Uint8Array,
        *,
        pixel_format: str,
        output: _FloatArray,
    ) -> None:
        """Fill a model-input tensor from an image that needs padding but no resize.

        The detector uses this package-internal fast path after determining
        that the source image's longest side already equals the model
        resolution. Native code fuses centered value-114 padding, BGR/BGRX to
        RGB conversion, HWC-to-NCHW conversion, and FP32 normalization. Callers
        of the public tensor API should prepare their own input instead.
        """
        if self.closed:
            raise Yolo26nError("YOLO26n runtime is closed")
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
            raise TypeError("frame must be a uint8 numpy.ndarray")
        try:
            format_contract = _PIXEL_FORMATS[pixel_format]
        except KeyError as error:
            raise ValueError("pixel_format must be 'BGR', 'RGB', or 'BGRX'") from error
        if frame.ndim != 3 or frame.shape[2] != format_contract.channels:
            raise ValueError(
                f"{pixel_format} frame must have shape [height, width, {format_contract.channels}]"
            )
        if frame.strides[1:] != (format_contract.channels, 1) or frame.strides[0] <= 0:
            raise ValueError("frame must have interleaved, forward uint8 pixels")
        if (
            not isinstance(output, np.ndarray)
            or output.dtype != np.float32
            or tuple(output.shape) != self.input_shape
            or not output.flags.c_contiguous
        ):
            raise ValueError(
                f"output must be a contiguous FP32 array with shape {self.input_shape}"
            )
        if not self._lifecycle_lock.acquire(blocking=False):
            raise Yolo26nError("concurrent execution or close is not supported")
        try:
            if self.closed:
                raise Yolo26nError("YOLO26n runtime is closed")
            self._native.preprocess_image_no_resize(
                frame,
                format_contract.native_value,
                output,
            )
        finally:
            self._lifecycle_lock.release()

    def close(self) -> None:
        """Release the native model handle; repeated calls are safe."""
        lock = getattr(self, "_lifecycle_lock", None)
        if lock is None:
            return
        with lock:
            handle = getattr(self, "_handle", None)
            native = getattr(self, "_native", None)
            if handle is not None and handle.value and native is not None:
                native.destroy(handle)
                self._handle = ctypes.c_void_p()

    def __enter__(self) -> Self:
        if self.closed:
            raise Yolo26nError("YOLO26n runtime is closed")
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
