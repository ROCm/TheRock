#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exports the environment that ASAN-instrumented test jobs need to GITHUB_ENV.

Test jobs for `asan` and `host-asan` artifact groups run binaries that link
against instrumented ROCm libraries. Two paths have to be discovered rather than
hardcoded:

* The ASAN runtime, so that executables built without `-fsanitize=address`
  (Python, hip_check) can preload it. Without the preload they abort with
  "ASan runtime does not come first in initial library list".
* The symbolizer, so that ASAN reports resolve to function names instead of
  raw hex offsets. This must be absolute: it is read by processes whose working
  directory is not the workspace root (hip_check runs from build/bin), where a
  relative path resolves to nothing.

Both paths are discovered by asking a compiler on PATH, following
docs/development/sanitizers.md. Callers are responsible for putting one there:
a Python install gets `amdclang++` from `rocm-sdk-core`, and artifact-tree
callers add the extracted `llvm/bin` to PATH. `--artifacts-dir` only supplies
LD_LIBRARY_PATH, which cannot be derived from PATH.

Which steps consume these values is left to the workflow; this script only
exports them. Leak detection stays on: LSAN_OPTIONS points at a suppressions
file that silences the uninstrumented interpreter without hiding leaks in ROCm
libraries. Callers with their own suppressions pass `--lsan-suppressions`.

HSA_XNACK=1 is needed for device-side ASAN. Host-only ASAN builds do not
instrument device code and can pass `--hsa-xnack=0`.

Used by `test_component.yml` and `test_rocm_wheels.yml`.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from github_actions_api import gha_set_env
from sanitizer_env import (
    SanitizerEnvironmentError,
    resolve_compiler,
    resolve_library_path,
    resolve_runtime,
    resolve_symbolizer,
    runtime_library_names,
)

# Applied to every ASAN test job.
#   detect_odr_violation=0      : instrumented ROCm libraries trip ODR checks
#                                 that are not actionable from a test job.
#   quarantine_size_mb=600      : bounds ASAN's quarantine for freed memory.
#   verify_asan_link_order=0    : uninstrumented binaries that load instrumented
#                                 ROCm libraries abort unless the runtime is
#                                 first in the library list. ASAN_RUNTIME_PATH
#                                 below lets callers preload it where they
#                                 control the process, but tests also invoke
#                                 tools they do not spawn directly (amdclang++,
#                                 for example). Disabling the check keeps those
#                                 running; it suppresses the guard rather than
#                                 fixing the ordering, so preload where you can.
STATIC_ASAN_ENV = {
    "ASAN_OPTIONS": (
        "detect_odr_violation=0:quarantine_size_mb=600:verify_asan_link_order=0"
    ),
}

ASAN_RUNTIME_LIBS = runtime_library_names("asan")

LSAN_SUPPRESSIONS = (
    Path(__file__).resolve().parents[2] / "test_tools" / "lsan_suppressions.txt"
)


AsanEnvironmentError = SanitizerEnvironmentError


def _resolve_asan_runtime(clang: Path) -> Path:
    return resolve_runtime(clang, ASAN_RUNTIME_LIBS, "ASAN")


def get_asan_runtime_path(artifacts_dir: Path) -> Path:
    """Returns the configured runtime, or discovers it for standalone launchers."""
    configured = os.environ.get("ASAN_RUNTIME_PATH")
    if configured:
        runtime = Path(configured)
        if not runtime.is_file():
            raise FileNotFoundError(f"ASAN_RUNTIME_PATH does not exist: {runtime}")
        return runtime.resolve()

    # FileNotFoundError rather than AsanEnvironmentError: this is the entry
    # point standalone launchers call, and they already handle the former.
    try:
        return _resolve_asan_runtime(resolve_compiler(artifacts_dir))
    except AsanEnvironmentError as e:
        raise FileNotFoundError(str(e)) from e


def resolve_asan_env(
    artifacts_dir: Optional[Path] = None,
    *,
    hsa_xnack: str = "1",
    lsan_suppressions: Path = LSAN_SUPPRESSIONS,
) -> tuple[dict[str, str], list[str]]:
    """Returns (environment variables to export, warnings to surface).

    Raises AsanEnvironmentError if the runtime or the suppressions file cannot
    be resolved.
    """
    env = dict(STATIC_ASAN_ENV)
    env["HSA_XNACK"] = hsa_xnack
    warnings: list[str] = []

    clang = resolve_compiler(artifacts_dir)
    runtime = _resolve_asan_runtime(clang)
    env["ASAN_RUNTIME_PATH"] = str(runtime)

    symbolizer, warning = resolve_symbolizer(clang, "ASAN")
    if symbolizer:
        env["ASAN_SYMBOLIZER_PATH"] = str(symbolizer)
    if warning:
        warnings.append(warning)

    # Python packages carry their own RPATH; only the artifact tree needs help
    # finding its libraries.
    if artifacts_dir is not None:
        env["LD_LIBRARY_PATH"] = resolve_library_path(artifacts_dir, runtime)

    if not lsan_suppressions.is_file():
        raise AsanEnvironmentError(
            f"LSan suppressions file not found: {lsan_suppressions}"
        )
    env["LSAN_OPTIONS"] = f"suppressions={lsan_suppressions.resolve()}"

    return env, warnings


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        help=(
            "Directory ROCm artifacts were extracted into "
            "(OUTPUT_ARTIFACTS_DIR), used to build LD_LIBRARY_PATH. Omit when "
            "ROCm is installed as Python packages, which carry their own RPATH."
        ),
    )
    parser.add_argument(
        "--hsa-xnack",
        choices=("0", "1"),
        default="1",
        help=(
            "Value to export as HSA_XNACK (default: %(default)s). Device-side "
            "ASAN needs 1; host-only ASAN builds can use 0."
        ),
    )
    parser.add_argument(
        "--lsan-suppressions",
        type=Path,
        default=LSAN_SUPPRESSIONS,
        help=(
            "LeakSanitizer suppressions file to export in LSAN_OPTIONS "
            "(default: %(default)s)."
        ),
    )
    args = parser.parse_args(argv)

    env, warnings = resolve_asan_env(
        args.artifacts_dir,
        hsa_xnack=args.hsa_xnack,
        lsan_suppressions=args.lsan_suppressions,
    )

    for warning in warnings:
        print(f"::warning::{warning}")
    print(f"Resolved ASAN runtime: {env['ASAN_RUNTIME_PATH']}")
    if "ASAN_SYMBOLIZER_PATH" in env:
        print(f"Resolved ASAN symbolizer: {env['ASAN_SYMBOLIZER_PATH']}")
    if "LD_LIBRARY_PATH" in env:
        print(f"Resolved LD_LIBRARY_PATH: {env['LD_LIBRARY_PATH']}")

    gha_set_env(env)
    return 0


if __name__ == "__main__":
    sys.exit(main())
