"""ctypes binding for the function table and tensor metadata in arm_runtime.h."""

from __future__ import annotations

import ctypes
from collections.abc import Callable

FP32 = 1


class TensorInfo(ctypes.Structure):
    """Layout of arm_runtime_tensor_info from arm_runtime.h."""

    _fields_ = [
        ("dtype", ctypes.c_int32),
        ("rank", ctypes.c_uint32),
        ("shape", ctypes.c_size_t * 4),
        ("byte_strides", ctypes.c_size_t * 4),
        ("byte_size", ctypes.c_size_t),
        ("alignment", ctypes.c_size_t),
    ]


_Query = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(TensorInfo))


class _RuntimeApi(ctypes.Structure):
    """Layout of the immutable arm_runtime_api returned by an implementation."""

    _fields_ = [
        (
            "create",
            ctypes.CFUNCTYPE(
                ctypes.c_int32, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)
            ),
        ),
        ("status_message", ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_int32)),
        ("get_input_info", _Query),
        ("get_output_info", _Query),
        (
            "execute",
            ctypes.CFUNCTYPE(
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ),
        ),
        ("destroy", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
    ]


class RuntimeBindings:
    """Call one runtime's C implementation through its named API getter."""

    def __init__(
        self,
        library: ctypes.CDLL,
        getter_name: str,
        error: Callable[[str], Exception] = RuntimeError,
    ) -> None:
        # The function pointers are valid for the lifetime of the library.
        self._library = library
        getter = getattr(library, getter_name)
        getter.argtypes = []
        getter.restype = ctypes.POINTER(_RuntimeApi)
        self._api = getter().contents
        self._error = error

    def check_status(self, status: int, operation: str) -> None:
        if status != 0:
            message = self._api.status_message(status).decode("ascii")
            raise self._error(f"{operation} failed with status {status} ({message})")

    def create(self, model: bytes) -> ctypes.c_void_p:
        model_pointer = ctypes.cast(ctypes.c_char_p(model), ctypes.c_void_p)
        handle = ctypes.c_void_p()
        status = self._api.create(model_pointer, len(model), ctypes.byref(handle))
        self.check_status(status, "runtime creation")
        return handle

    def tensor_info(self, handle: ctypes.c_void_p) -> tuple[TensorInfo, TensorInfo]:
        input_info, output_info = TensorInfo(), TensorInfo()
        self.check_status(
            self._api.get_input_info(handle, ctypes.byref(input_info)), "tensor query"
        )
        self.check_status(
            self._api.get_output_info(handle, ctypes.byref(output_info)), "tensor query"
        )
        return input_info, output_info

    def execute(
        self,
        handle: ctypes.c_void_p,
        input_addr: int,
        input_bytes: int,
        output_addr: int,
        output_bytes: int,
    ) -> None:
        status = self._api.execute(handle, input_addr, input_bytes, output_addr, output_bytes)
        self.check_status(status, "runtime execution")

    def destroy(self, handle: ctypes.c_void_p) -> None:
        self._api.destroy(handle)
