# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Main rocm-sdk-core (OS specific)."""

import importlib.util
import os
import platform
from setuptools import setup, find_packages
from distutils.command.build_scripts import build_scripts
import sys
import sysconfig
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent


# The built package contains a pre-generated _dist_info.py file, which would
# normally be accessible at runtime. However, to make it available at
# package build time (here!), we have to dynamically import it.
def import_dist_info():
    dist_info_path = THIS_DIR / "src" / "rocm_sdk_core" / "_dist_info.py"
    if not dist_info_path.exists():
        raise RuntimeError(f"No _dist_info.py file found: {dist_info_path}")
    module_name = "rocm_sdk_dist_info"
    spec = importlib.util.spec_from_file_location(module_name, dist_info_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


dist_info = import_dist_info()
my_package = dist_info.ALL_PACKAGES["core"]
print(f"Loaded dist_info package: {my_package}")
packages = find_packages(where="./src")
platform_package_name = my_package.get_py_package_name()
packages.append(platform_package_name)
print("Found packages:", packages)

WINDOWS_CONSOLE_SCRIPTS = [
    "hipInfo=rocm_sdk_core._cli:hipInfo",
]
if (
    platform.system() == "Windows"
    and (
        THIS_DIR / "platform" / platform_package_name / "bin" / "rocminfo.exe"
    ).exists()
):
    WINDOWS_CONSOLE_SCRIPTS.append("rocminfo=rocm_sdk_core._cli:rocm_info")


class BuildScripts(build_scripts):
    """On Windows, builds an amdclang++.exe instead of copying scripts/amdclang++.

    It is the launcher that pip also uses for console scripts, and starts the
    `amdclangpp` console script in the same directory.
    """

    def copy_scripts(self):
        if platform.system() != "Windows":
            return super().copy_scripts()

        # Windows-only build dependency.
        from distlib.scripts import ScriptMaker

        maker = ScriptMaker(None, self.build_dir)
        maker.variants = {""}
        maker.executable = r"<launcher_dir>\amdclangpp.exe"
        # The launcher never runs the Python function that has to be given here.
        files = maker.make(
            "amdclang++ = unused:unused", {"interpreter_args": ["--from-launcher"]}
        )
        return files, files


setup(
    name=f"rocm-sdk-core",
    version=dist_info.__version__,
    packages=packages,
    package_dir={
        "": "src",
        platform_package_name: f"platform/{platform_package_name}",
    },
    zip_safe=False,
    include_package_data=True,
    options={
        "bdist_wheel": {
            "plat_name": os.getenv(
                "ROCM_SDK_WHEEL_PLATFORM_TAG", sysconfig.get_platform()
            ),
        },
    },
    cmdclass={"build_scripts": BuildScripts},
    scripts=["scripts/amdclang++"],
    # The license of the launcher requires shipping this notice with it.
    license_files=(
        ["third_party/distlib-launcher.txt"] if platform.system() == "Windows" else None
    ),
    entry_points={
        "console_scripts": [
            "amdclang=rocm_sdk_core._cli:amdclang",
            # Started by `amdclang++`, which is not a console script because uv >= 0.14
            # rejects names with a '+'. See scripts/amdclang++ and BuildScripts.
            "amdclangpp=rocm_sdk_core._cli:amdclangpp",
            "amdclang-cpp=rocm_sdk_core._cli:amdclang_cpp",
            "amdclang-cl=rocm_sdk_core._cli:amdclang_cl",
            "amdflang=rocm_sdk_core._cli:amdflang",
            "amdlld=rocm_sdk_core._cli:amdlld",
            "clang-offload-bundler=rocm_sdk_core._cli:clang_offload_bundler",
            "hipcc=rocm_sdk_core._cli:hipcc",
            "hipconfig=rocm_sdk_core._cli:hipconfig",
            "hipify-clang=rocm_sdk_core._cli:hipify_clang",
            "offload-arch=rocm_sdk_core._cli:offload_arch",
        ]
        + (
            [
                # These tools are only available on Linux.
                "amd-smi=rocm_sdk_core._cli:amd_smi",
                "hipify-perl=rocm_sdk_core._cli:hipify_perl",
                "rocm_agent_enumerator=rocm_sdk_core._cli:rocm_agent_enumerator",
                "rocminfo=rocm_sdk_core._cli:rocm_info",
                "rocm-smi=rocm_sdk_core._cli:rocm_smi",
                "roccoremerge=rocm_sdk_core._cli:roccoremerge",
                "rocgdb=rocm_sdk_core._cli:rocgdb",
                "rocpd=rocm_sdk_core._cli:rocpd",
                "rocpd2csv=rocm_sdk_core._cli:rocpd2csv",
                "rocpd2otf2=rocm_sdk_core._cli:rocpd2otf2",
                "rocpd2pftrace=rocm_sdk_core._cli:rocpd2pftrace",
                "rocpd2summary=rocm_sdk_core._cli:rocpd2summary",
                "rocprofv3=rocm_sdk_core._cli:rocprofv3",
                "rocprof-attach=rocm_sdk_core._cli:rocprof_attach",
                "rocprofv3-avail=rocm_sdk_core._cli:rocprofv3_avail",
            ]
            if platform.system() != "Windows"
            else WINDOWS_CONSOLE_SCRIPTS
        ),
    },
)
