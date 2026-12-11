# builds the rust library with cargo and drops it next to the python package.
# everything else lives in pyproject.toml.
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:  # setuptools < 70
    from wheel.bdist_wheel import bdist_wheel

ROOT = Path(__file__).resolve().parent


def lib_name():
    if sys.platform == "win32":
        return "petrel.dll"
    if sys.platform == "darwin":
        return "libpetrel.dylib"
    return "libpetrel.so"


class BuildWithCargo(build_py):
    def run(self):
        subprocess.check_call(["cargo", "build", "--release", "--lib"], cwd=ROOT)
        super().run()
        dst = Path(self.build_lib) / "petrel"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "target" / "release" / lib_name(), dst / lib_name())


class BinaryDistribution(Distribution):
    # the wheel carries a native library, so it must get a platform tag.
    def has_ext_modules(self):
        return True


class AnyPython(bdist_wheel):
    # the library is loaded with ctypes and never links against python, so one
    # wheel per platform works on every python 3: py3-none-<platform>.
    def get_tag(self):
        _, _, plat = super().get_tag()
        return "py3", "none", plat


setup(
    cmdclass={"build_py": BuildWithCargo, "bdist_wheel": AnyPython},
    distclass=BinaryDistribution,
)
