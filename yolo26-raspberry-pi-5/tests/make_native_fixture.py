"""Build a three-class model to check the output shape the C API reports.

The class count changes the shape of classification weights as well as the header.
Read their sizes from the fixed graph so the test can build a complete model without
downloading a second checkpoint or running the converter. Zero weights suffice here.
"""

import math
import re
import struct
import sys
from pathlib import Path


def main() -> None:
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
            shape = shape.replace("ClassificationWidth()", "64").replace("ClassCount()", "3")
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
    struct.pack_into("<8sIIIIQ", data, 0, b"Y26MOD01", 1, 320, 3, slot_count, len(data))
    for index in range(slot_count):
        data.extend(bytes(-len(data) % 64))
        struct.pack_into("<QQ", data, 64 + index * 16, len(data), sizes[index])
        data.extend(bytes(sizes[index]))
    Path(sys.argv[1]).write_bytes(data)


if __name__ == "__main__":
    main()
