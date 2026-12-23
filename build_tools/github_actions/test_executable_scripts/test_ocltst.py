# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Runs the ocltst OpenCL suite against the ROCm build under test.

core-ocl installs ocltst and the exclude lists to bin/, and the test modules
to bin/ (Windows) or lib/ (Linux).

The suite must load the build's OpenCL runtime, not a driver-installed one.
On Windows the system ICD loader enumerates the DriverStore and would resolve
amdocl64.dll to the display driver's copy, so we run from a staging directory
whose application-local OpenCL.dll is the built amdocl64.dll. On Linux we pin
the vendor via OCL_ICD_VENDORS / OCL_ICD_FILENAMES. Same approach as
tests/test_rocm_sanity.py.

TEST_TYPE picks the test set. Only "quick" and "full" are defined; the other
tiers are tracked in https://github.com/ROCm/TheRock/issues/4192.
"""

import logging
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

logging.basicConfig(level=logging.INFO)

IS_WINDOWS = sys.platform == "win32"

TEST_MODULE = "oclruntime.dll" if IS_WINDOWS else "liboclruntime.so"
EXCLUDE_FILE = "oclruntime.exclude"  # skips the perf cases
THREAD_COUNT = 16

# 1106s of a 1187s run on gfx94X-dcgpu, overrunning the quick budget alone.
QUICK_EXCLUDES = ("OCLPinnedMemory",)

# Actions passes "" for a blank input, which a getenv() default would not catch.
TEST_TYPE = (os.getenv("TEST_TYPE") or "full").lower()


def _bin_dir() -> Path:
    raw = os.getenv("THEROCK_BIN_DIR")
    if raw is None:
        logging.error("env(THEROCK_BIN_DIR) is not set; point it at the build's bin/")
        sys.exit(1)
    bin_dir = Path(raw).resolve()
    if not bin_dir.is_dir():
        logging.error(f"THEROCK_BIN_DIR does not exist: {bin_dir}")
        sys.exit(1)
    return bin_dir


def _require(path: Path, what: str) -> Path:
    if not path.is_file():
        logging.error(f"{what} not found: {path}")
        sys.exit(1)
    return path


def _describe(label: str, path: Path) -> None:
    real = path.resolve()
    size = real.stat().st_size if real.is_file() else -1
    logging.info(f"++   {label:<22} {real}  ({size} bytes)")


def _stage_windows(bin_dir: Path, stage: Path) -> Path:
    """Stages ocltst so it loads the built runtime. Returns the run directory."""
    vendor = _require(bin_dir / "amdocl64.dll", "OpenCL vendor runtime")

    for name in ("ocltst.exe", TEST_MODULE, EXCLUDE_FILE):
        shutil.copy2(_require(bin_dir / name, name), stage / name)

    # The exe's own directory precedes System32 in the DLL search order, so this
    # is the OpenCL.dll that loads and the ICD loader stays out of the process.
    shutil.copy2(vendor, stage / "OpenCL.dll")

    # Keep Comgr beside the vendor so CLR cannot pick up a driver-installed copy.
    for name in ("amd_comgr.dll", "AMD.ROCM.Comgr.MANIFEST", "rocm_kpack.dll"):
        source = bin_dir / name
        if source.is_file():
            shutil.copy2(source, stage / name)

    logging.info(f"++ Staged ocltst in {stage}")
    logging.info("++ OpenCL runtime under test:")
    _describe("vendor runtime", vendor)
    _describe("staged as", stage / "OpenCL.dll")
    if (bin_dir / "amd_comgr.dll").is_file():
        _describe("code object manager", bin_dir / "amd_comgr.dll")
    _describe("ocltst driver", bin_dir / "ocltst.exe")
    _describe("test module", bin_dir / TEST_MODULE)
    return stage


def _env_linux(bin_dir: Path, env: dict) -> Path:
    """Pins the OpenCL vendor. Returns the run directory."""
    lib_dir = bin_dir.parent / "lib"
    vendor = _require(lib_dir / "opencl" / "libamdocl64.so", "OpenCL vendor runtime")

    # Covers both the ocl-icd and Khronos loaders, without a system-wide ICD.
    env["OCL_ICD_VENDORS"] = str(vendor)
    env["OCL_ICD_FILENAMES"] = str(vendor)

    # ocltst dlopen()s the test module by bare name.
    library_dirs = [
        lib_dir,
        lib_dir / "opencl",
        lib_dir / "llvm" / "lib",
        lib_dir / "rocm_sysdeps" / "lib",
    ]
    library_path = [str(path) for path in library_dirs if path.is_dir()]
    if env.get("LD_LIBRARY_PATH"):
        library_path.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(library_path)

    logging.info(f"++ OCL_ICD_VENDORS={env['OCL_ICD_VENDORS']}")
    logging.info(f"++ LD_LIBRARY_PATH={env['LD_LIBRARY_PATH']}")
    logging.info("++ OpenCL runtime under test:")
    _describe("vendor runtime", vendor)
    for comgr in sorted(lib_dir.glob("libamd_comgr.so*")):
        if comgr.is_file():
            _describe("code object manager", comgr)
            break
    _describe("ocltst driver", bin_dir / "ocltst")
    _describe("test module", lib_dir / TEST_MODULE)

    return bin_dir  # the exclude list is read relative to the cwd


def _filter_args() -> list[str]:
    """Per-tier exclusions. -a adds to the same avoid list as -A, and with no
    "[first-last]" suffix it skips every subtest."""
    if TEST_TYPE != "quick":
        return []
    return [arg for name in QUICK_EXCLUDES for arg in ("-a", name)]


def _run(run_dir: Path, env: dict) -> int:
    ocltst = run_dir / ("ocltst.exe" if IS_WINDOWS else "ocltst")
    # ocltst only has short options; see opencl/tests/ocltst/env/ocltst.cpp.
    cmd = [
        str(ocltst),
        "-m",
        TEST_MODULE,  # test module
        "-s",
        str(THREAD_COUNT),  # worker threads
        "-A",
        EXCLUDE_FILE,  # tests to skip
    ] + _filter_args()
    logging.info(f"++ ocltst test category TEST_TYPE={TEST_TYPE}")
    logging.info(f"++ Exec [{run_dir}]$ {shlex.join(cmd)}")
    return subprocess.run(cmd, cwd=run_dir, env=env, check=False).returncode


def main() -> int:
    bin_dir = _bin_dir()
    env = os.environ.copy()

    if not IS_WINDOWS:
        return _run(_env_linux(bin_dir, env), env)

    # Lets dynamically loaded sibling DLLs resolve from the real bin/.
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    with tempfile.TemporaryDirectory(prefix="therock-ocltst-") as directory:
        return _run(_stage_windows(bin_dir, Path(directory)), env)


if __name__ == "__main__":
    sys.exit(main())
