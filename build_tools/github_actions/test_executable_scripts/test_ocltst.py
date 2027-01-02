# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Runs the ocltst OpenCL suite against the ROCm build under test.

core-ocl installs ocltst and the exclude lists to bin/, and the test modules
to bin/ (Windows) or lib/ (Linux).

The suite must load the build's OpenCL runtime, not a driver-installed one.
OCL_ICD_FILENAMES pins it on both platforms: the ICD loader reads it in its
shared loader/icd.c with no platform guard, ahead of the Windows registry and
/etc/OpenCL/vendors, and appends vendors, so the build's runtime is vendor 0 --
the platform index ocltst defaults to. A driver's runtime may enumerate behind
it, at an index the suite never reads.

The loader must therefore be the one core-ocl-icd builds, which --ocltst
fetches; the System32 one a display driver installs may predate the override.
OCL_ICD_ENABLE_TRACE and AMD_LOG_MASK make the run report what it loaded, which
_check_loaded_libraries() turns into a verdict.

TEST_TYPE picks the test set: "quick" trims the long-running cases to fit that
tier's budget, every other tier runs the whole suite. Further filtering is
tracked in https://github.com/ROCm/TheRock/issues/4192.
"""

import logging
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO)

IS_WINDOWS = sys.platform == "win32"

OCLTST = "ocltst.exe" if IS_WINDOWS else "ocltst"
TEST_MODULE = "oclruntime.dll" if IS_WINDOWS else "liboclruntime.so"
EXCLUDE_FILE = "oclruntime.exclude"  # skips the perf cases
THREAD_COUNT = 16

# 1106s of a 1187s run on gfx94X-dcgpu, overrunning the quick budget alone.
QUICK_EXCLUDES = ("OCLPinnedMemory",)

# Actions passes "" for a blank input, which a getenv() default would not catch.
TEST_TYPE = (os.getenv("TEST_TYPE") or "standard").lower()

# LOG_INIT | LOG_COMGR (rocclr/utils/debug.hpp). Masked because the whole info
# stream over a 16-thread suite would bury the CI log.
AMD_LOG_LEVEL = os.getenv("AMD_LOG_LEVEL") or "3"  # LOG_INFO
AMD_LOG_MASK = os.getenv("AMD_LOG_MASK") or "0x100800"

VENDOR_LOADED = re.compile(r"successfully added vendor (.+?) with suffix")
COMGR_MENTION = re.compile(r"comgr", re.IGNORECASE)
MAX_COMGR_LINES = 20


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


def _same_file(left: str, right: Path) -> bool:
    """Path equality that survives case and separator differences on Windows."""
    try:
        return Path(left).resolve() == right.resolve()
    except OSError:
        return os.path.normcase(os.path.normpath(left)) == os.path.normcase(
            os.path.normpath(str(right))
        )


def _vendor_runtime(bin_dir: Path) -> Path:
    """The OpenCL runtime this build produced."""
    if IS_WINDOWS:
        return _require(bin_dir / "amdocl64.dll", "OpenCL vendor runtime")
    return _require(
        bin_dir.parent / "lib" / "opencl" / "libamdocl64.so", "OpenCL vendor runtime"
    )


def _pin_vendor(bin_dir: Path, env: dict) -> Path:
    """Points the ICD loader at the built runtime. Returns the vendor library."""
    vendor = _vendor_runtime(bin_dir)

    if IS_WINDOWS:
        _require(bin_dir / "OpenCL.dll", "OpenCL ICD loader (core-ocl-icd)")

    env["OCL_ICD_FILENAMES"] = str(vendor)  # Khronos loader, both platforms
    env["OCL_ICD_VENDORS"] = str(vendor)  # ocl-icd; ignored on Windows
    env["OCL_ICD_ENABLE_TRACE"] = "1"  # names each vendor it loads
    env["AMD_LOG_LEVEL"] = AMD_LOG_LEVEL
    env["AMD_LOG_MASK"] = AMD_LOG_MASK

    if not IS_WINDOWS:
        # ocltst dlopen()s the test module by bare name; on Windows it is
        # found in bin/, beside ocltst.exe.
        lib_dir = bin_dir.parent / "lib"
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
        logging.info(f"++ LD_LIBRARY_PATH={env['LD_LIBRARY_PATH']}")

    logging.info(f"++ OCL_ICD_FILENAMES={env['OCL_ICD_FILENAMES']}")
    logging.info(f"++ AMD_LOG_LEVEL={AMD_LOG_LEVEL} AMD_LOG_MASK={AMD_LOG_MASK}")
    logging.info("++ OpenCL runtime under test:")
    _describe("vendor runtime", vendor)
    if IS_WINDOWS:
        _describe("icd loader", bin_dir / "OpenCL.dll")
        comgr = bin_dir / "amd_comgr.dll"
        if comgr.is_file():
            _describe("code object manager", comgr)
    else:
        for comgr in sorted((bin_dir.parent / "lib").glob("libamd_comgr.so*")):
            if comgr.is_file():
                _describe("code object manager", comgr)
                break
    _describe("ocltst driver", bin_dir / OCLTST)
    _describe(
        "test module",
        bin_dir / TEST_MODULE if IS_WINDOWS else bin_dir.parent / "lib" / TEST_MODULE,
    )
    return vendor


def _filter_args() -> list[str]:
    """Quick-tier exclusions; standard/comprehensive/full run the whole suite.
    -a adds to the same avoid list as -A, and with no "[first-last]" suffix it
    skips every subtest."""
    if TEST_TYPE != "quick":
        return []
    return [arg for name in QUICK_EXCLUDES for arg in ("-a", name)]


def _check_loaded_libraries(vendor: Path, vendors: list[str], comgr: list[str]) -> bool:
    """Reports what actually loaded. False if it was not the build under test."""
    logging.info("++ Libraries loaded at runtime:")

    if not vendors:
        # ocl-icd honours OCL_ICD_VENDORS but not OCL_ICD_ENABLE_TRACE.
        if IS_WINDOWS:
            logging.error(
                "++   no ICD trace from the loader -- OCL_ICD_ENABLE_TRACE was "
                "ignored, so the loader in use is not the one core-ocl-icd built"
            )
            return False
        logging.warning(
            "++   no ICD trace (loader is likely ocl-icd, which does not "
            "implement it); cannot confirm the vendor from the log"
        )
    else:
        for loaded in vendors:
            mark = "<= under test" if _same_file(loaded, vendor) else "(also present)"
            logging.info(f"++   vendor   {loaded}  {mark}")
        if not any(_same_file(loaded, vendor) for loaded in vendors):
            logging.error(
                f"++   the build's runtime never loaded: expected {vendor}, "
                f"loader reported {vendors}"
            )
            return False

    if comgr:
        for line in comgr:
            logging.info(f"++   comgr    {line}")
    else:
        logging.warning(
            "++   no Comgr line in the log; raise AMD_LOG_LEVEL/AMD_LOG_MASK "
            "(LOG_COMGR is 0x100000) if the Comgr path is needed"
        )
    return True


def _run(run_dir: Path, env: dict) -> tuple[int, list[str], list[str]]:
    """Runs the suite, streaming output through while scanning it."""
    # ocltst only has short options; see opencl/tests/ocltst/env/ocltst.cpp.
    cmd = [
        str(run_dir / OCLTST),
        "-m",
        TEST_MODULE,  # test module
        "-s",
        str(THREAD_COUNT),  # worker threads
        "-A",
        EXCLUDE_FILE,  # tests to skip
    ] + _filter_args()
    logging.info(f"++ ocltst test category TEST_TYPE={TEST_TYPE}")
    logging.info(f"++ Exec [{run_dir}]$ {shlex.join(cmd)}")

    vendors: list[str] = []
    comgr: list[str] = []
    # Loader traces and CLR logs go to stderr; fold them in to keep CI log order.
    process = subprocess.Popen(
        cmd,
        cwd=run_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        sys.stdout.write(line)
        match = VENDOR_LOADED.search(line)
        if match and match.group(1) not in vendors:
            vendors.append(match.group(1))
        elif COMGR_MENTION.search(line) and len(comgr) < MAX_COMGR_LINES:
            comgr.append(line.strip())
    sys.stdout.flush()
    return process.wait(), vendors, comgr


def main() -> int:
    bin_dir = _bin_dir()
    env = os.environ.copy()
    vendor = _pin_vendor(bin_dir, env)

    # cwd=bin/ resolves the exclude list, and on Windows puts the runtime's
    # sibling DLLs (Comgr, hsa-runtime64) ahead of System32.
    returncode, vendors, comgr = _run(bin_dir, env)

    if not _check_loaded_libraries(vendor, vendors, comgr):
        logging.error("++ ocltst did not run against this build; failing the job")
        return returncode or 1
    return returncode


if __name__ == "__main__":
    sys.exit(main())
