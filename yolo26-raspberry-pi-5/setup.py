"""Optionally bundle the runtime and licences installed by CMake."""

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py


class RuntimeBuild(build_py):
    """Add the native files to the wheel build without touching the Python sources."""

    def run(self) -> None:
        super().run()
        runtime = Path(os.environ["ARM_YOLO26N_RUNTIME_DIR"])
        docs = runtime / "share/doc/arm-yolo26n"
        package = Path(self.build_lib) / "arm_yolo26n"
        (package / "lib").mkdir(exist_ok=True)
        shutil.copy(runtime / "lib/libarm-yolo26n.so.1", package / "lib")
        shutil.copytree(docs / "licenses", package / "licenses")
        shutil.copy(docs / "LICENSE", package / "licenses")


class RuntimeDistribution(Distribution):
    """Keep the platform build separate from the Python-only build."""

    def has_ext_modules(self) -> bool:
        return True


class RuntimeWheel(bdist_wheel):
    """Tag the ctypes library for its platform, independent of Python's ABI."""

    def get_tag(self) -> tuple[str, str, str]:
        return "py3", "none", super().get_tag()[2]


if os.environ.get("ARM_YOLO26N_RUNTIME_DIR"):
    # A reused build directory can include modules and licences removed since the last release.
    with TemporaryDirectory() as build_base:
        setup(
            options={"build": {"build_base": build_base}},
            distclass=RuntimeDistribution,
            cmdclass={"build_py": RuntimeBuild, "bdist_wheel": RuntimeWheel},
        )
else:
    setup()
