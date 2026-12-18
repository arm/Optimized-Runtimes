"""Checkpoint validation, YOLO26n lowering, and model artifact export."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .export_yolo26n import ExportedModel, export_model, write_export

__all__ = ["ExportedModel", "export_model", "write_export"]


def __getattr__(name: str) -> object:
    if name in __all__:
        value = getattr(import_module(".export_yolo26n", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
