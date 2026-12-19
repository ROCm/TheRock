# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Main rocm meta package.

This package is a bit unique because we only distribute it as an sdist: it is
intended to be built implicitly on a target machine, where the environment can
be inspected to dynamically determine its deps.

There are also a number of magic environment variables to be used in "full"
installs, docker building, etc to force selection of a certain set of GPU
families for inclusion.

Note that this file is executed for building both sdists and bdists and needs
to be sensical for both.
"""

import importlib.util
from setuptools import setup, find_packages
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent


# The built package contains a pre-generated _dist_info.py file, which would
# normally be accessible at runtime. However, to make it available at
# package build time (here!), we have to dynamically import it.
def import_dist_info():
    dist_info_path = THIS_DIR / "src" / "rocm_sdk" / "_dist_info.py"
    if not dist_info_path.exists():
        raise RuntimeError(f"No _dist_info.py file found: {dist_info_path}")
    module_name = "rocm_sdk_dist_info"
    spec = importlib.util.spec_from_file_location(module_name, dist_info_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


dist_info = import_dist_info()
print(
    f"Loaded rocm dist_info: version={dist_info.__version__}, "
    f"suffix_nonce='{dist_info.PY_PACKAGE_SUFFIX_NONCE}', "
    f"default_target_family='{dist_info.DEFAULT_TARGET_FAMILY}', "
    f"available_target_families={dist_info.AVAILABLE_TARGET_FAMILIES}, "
    f"packages={dist_info.ALL_PACKAGES}"
)


TARGET_RESOLUTION = dist_info.resolve_target_family()
TARGET_FAMILY = TARGET_RESOLUTION.target_family
INSTALL_REQUIRES = dist_info.build_install_requires(target_family=TARGET_FAMILY)
print(f"install_requires={INSTALL_REQUIRES}")
# Build optional extras, including per-target `device-<target>` and `device-all`
# extras (with cross-platform `sys_platform` markers where needed). For sdists
# with multiple device packages, the generic `device` extra is omitted when
# target resolution falls back to `DEFAULT_TARGET_FAMILY` (e.g. fresh venvs or
# GPU-less runners where `offload-arch` is not yet available) so callers do not
# silently get an unrelated default device wheel. Sdists with one device package
# (including targets like `gfx1250` and `gfx1250-strict` that share one device
# package) keep the generic `device` extra because no per-target alternatives
# exist.
EXTRAS_REQUIRE = dist_info.build_extras_require(target_resolution=TARGET_RESOLUTION)
if (
    TARGET_RESOLUTION.source == "default"
    and "device" not in EXTRAS_REQUIRE
    and "device-all" in EXTRAS_REQUIRE
):
    print(
        "Omitting generic 'device' extra because target GPU was not detected "
        "and ROCM_SDK_TARGET_FAMILY is not set; install a specific "
        "rocm[device-<target>] extra, rocm[device-all], or set "
        "ROCM_SDK_TARGET_FAMILY."
    )

print(f"extras_require={EXTRAS_REQUIRE}")
packages = find_packages(where="./src")
print("Found packages:", packages)

setup(
    name="rocm",
    version=dist_info.__version__,
    package_dir={"": "src"},
    packages=packages,
    entry_points={
        "console_scripts": [
            "rocm-sdk = rocm_sdk.__main__:main",
        ],
    },
    install_requires=INSTALL_REQUIRES,
    extras_require=EXTRAS_REQUIRE,
)
