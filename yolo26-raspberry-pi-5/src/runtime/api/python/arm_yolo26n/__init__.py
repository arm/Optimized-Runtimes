"""Tensor and image APIs for the purpose-built YOLO26n runtime."""

from importlib import import_module
from typing import TYPE_CHECKING

from .errors import Yolo26nError
from .yolo26n import Yolo26nTensorSession

if TYPE_CHECKING:
    from .detector import (
        Detection,
        DetectionResult,
        DetectorConfig,
        DetectorTimings,
        PixelFormat,
        Yolo26Detector,
    )

__all__ = [
    "Detection",
    "DetectionResult",
    "DetectorConfig",
    "DetectorTimings",
    "PixelFormat",
    "Yolo26Detector",
    "Yolo26nTensorSession",
    "Yolo26nError",
]


def __getattr__(name: str) -> object:
    if name in __all__:
        value = getattr(import_module(".detector", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
