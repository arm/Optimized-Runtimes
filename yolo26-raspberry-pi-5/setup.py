"""Package CMake's runtime library without rebuilding it."""

from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel

_BUNDLED_RUNTIME = Path("src/runtime/api/python/arm_yolo26n/lib/libarm-yolo26n.so.1")


class RuntimeDistribution(Distribution):
    """Install the bundled library in platlib."""

    def has_ext_modules(self) -> bool:
        return _BUNDLED_RUNTIME.is_file() or bool(super().has_ext_modules())


class RuntimeWheel(bdist_wheel):
    """Tag the ctypes library for its platform, independent of Python's ABI."""

    def get_tag(self) -> tuple[str, str, str]:
        python, abi, platform = super().get_tag()
        if _BUNDLED_RUNTIME.is_file():
            return "py3", "none", platform
        return python, abi, platform


setup(distclass=RuntimeDistribution, cmdclass={"bdist_wheel": RuntimeWheel})
