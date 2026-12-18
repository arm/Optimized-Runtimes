"""Build a three-class model for the native and installed Python API tests.

The class count changes the shape of classification weights as well as the header.
Read their sizes from the fixed graph so the test can build a complete model without
downloading a checkpoint. Zero weights suffice here.
"""

import argparse
import math
import re
import struct
from pathlib import Path

_RESOLUTION = 320
_CLASS_NAMES = ("first", "second", "third")


def _model_bytes() -> bytes:
    runtime = Path(__file__).resolve().parents[1] / "src/runtime"
    slots = {
        name: int(index)
        for name, index in re.findall(
            r"(k\w+)\s*=\s*(\d+)", (runtime / "fixed_weight_slots.inc").read_text()
        )
    }
    sizes: dict[int, int] = {}
    for source in runtime.glob("fixed_graph*.inc"):
        for dtype, shape, name in re.findall(
            r"graph\.DefineWeight\(\s*ValueType::(\w+)\s*,\s*\{([^}]+)\}\s*,\s*"
            r"WeightSlot::(\w+)\s*\)",
            source.read_text(),
        ):
            shape = shape.replace("ClassificationWidth()", "64")
            shape = shape.replace("ClassCount()", str(len(_CLASS_NAMES)))
            shape = re.sub(r"Constant\((\d+)\)", r"\1", shape)
            elements = math.prod(int(extent.strip()) for extent in shape.split(","))
            size = elements * {"kFp32": 4, "kFp16": 2}[dtype]
            index = slots[name]
            if index in sizes and sizes[index] != size:
                raise ValueError(f"Conflicting shapes for {name}")
            sizes[index] = size
    slot_count = len(slots)
    if not slot_count or set(sizes) != set(range(slot_count)):
        raise ValueError(f"Fixture must cover all {slot_count} runtime weight slots")
    directory_end = 64 + slot_count * 16
    data = bytearray(directory_end + (-directory_end % 64))
    struct.pack_into(
        "<8sIIIIQ", data, 0, b"Y26MOD01", 1, _RESOLUTION, len(_CLASS_NAMES), slot_count, len(data)
    )
    for index in range(slot_count):
        data.extend(bytes(-len(data) % 64))
        struct.pack_into("<QQ", data, 64 + index * 16, len(data), sizes[index])
        data.extend(bytes(sizes[index]))
    return bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--export",
        action="store_true",
        help="Write a model directory with a manifest (PYTHONPATH=src).",
    )
    args = parser.parse_args()
    payload = _model_bytes()
    if not args.export:
        args.output.write_bytes(payload)
        return

    from converter.converter_io import sha256_bytes
    from converter.export_yolo26n import ExportedModel, ExportManifest, write_export
    from converter.model_contract import ModelResolution

    resolution = ModelResolution(_RESOLUTION)
    manifest = ExportManifest(
        checkpoint_sha256="0" * 64,  # This fixture has no source checkpoint.
        class_names=_CLASS_NAMES,
        input_shape=resolution.input_shape,
        output_shape=resolution.output_shape(len(_CLASS_NAMES)),
        target=resolution.target_manifest(),
        artifact_bytes=len(payload),
        artifact_sha256=sha256_bytes(payload),
    )
    write_export(args.output, ExportedModel(payload, manifest))


if __name__ == "__main__":
    main()
