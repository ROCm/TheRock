# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Build the MLIR bindings wheel for the compiler's Python ABI."""

import importlib.util
import os
from pathlib import Path
import re
import sysconfig

from setuptools import find_packages, setup
from setuptools.command.bdist_wheel import bdist_wheel


THIS_DIR = Path(__file__).resolve().parent
MLIR_DIR = THIS_DIR / "src" / "mlir"
EXTENSION_ABI_RE = re.compile(r"\.cpython-(3[0-9]+)-[^/]+\.so$")


def detect_python_abi() -> tuple[str, str]:
    """Read the ABI of the compiled MLIR modules, not the wheel builder."""
    abis = {
        match.group(1)
        for path in MLIR_DIR.rglob("*.so")
        if (match := EXTENSION_ABI_RE.search(path.name)) is not None
    }
    if len(abis) != 1:
        raise RuntimeError(
            f"Expected one MLIR Python ABI in {MLIR_DIR}, found {sorted(abis)}"
        )
    abi = abis.pop()
    return f"cp{abi}", f">=3.{int(abi[1:])},<3.{int(abi[1:]) + 1}"


class MlirBdistWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        _, _, platform_tag = super().get_tag()
        return python_tag, python_tag, platform_tag


dist_info_path = THIS_DIR / "src" / "rocm_mlir_python" / "_dist_info.py"
spec = importlib.util.spec_from_file_location("rocm_mlir_dist_info", dist_info_path)
if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load generated metadata from {dist_info_path}")
dist_info = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dist_info)

python_tag, python_requires = detect_python_abi()

setup(
    name="rocm-mlir-python",
    version=dist_info.__version__,
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    include_package_data=True,
    zip_safe=False,
    install_requires=[dist_info.ALL_PACKAGES["core"].get_dist_package_require()],
    python_requires=python_requires,
    options={
        "bdist_wheel": {
            "plat_name": os.getenv(
                "ROCM_SDK_WHEEL_PLATFORM_TAG", sysconfig.get_platform()
            )
        }
    },
    cmdclass={"bdist_wheel": MlirBdistWheel},
)
