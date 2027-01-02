#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exports the environment that UBSAN-instrumented test jobs need to GITHUB_ENV.

UBSAN builds use recoverable checks (see cmake/therock_sanitizers.cmake), so an
instrumented binary reports a finding and still exits 0. The exported
UBSAN_OPTIONS makes the finding fail the test. Without this step a UBSAN test
job passes whatever it finds.

Compared with configure_asan_env.py:

* Nothing is preloaded. An uninstrumented process such as Python can load a
  UBSAN-instrumented library as long as the loader can find the runtime, so
  LD_LIBRARY_PATH is enough.
* HSA_XNACK is not set; device-side UBSAN does not need it.

The runtime and the symbolizer are discovered by asking a compiler. Callers put
one on PATH, or pass `--artifacts-dir` to use the one in an artifact tree.

Used by `test_component.yml`.
"""

import argparse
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

UBSAN_OPTIONS = "print_stacktrace=1:halt_on_error=1"

UBSAN_RUNTIME_LIBS = runtime_library_names("ubsan_standalone")

UBSAN_SUPPRESSIONS = (
    Path(__file__).resolve().parents[2] / "test_tools" / "ubsan_suppressions.txt"
)


def resolve_ubsan_env(
    artifacts_dir: Optional[Path] = None,
    *,
    suppressions: Path = UBSAN_SUPPRESSIONS,
) -> tuple[dict[str, str], list[str]]:
    """Returns (environment variables to export, warnings to surface).

    Raises SanitizerEnvironmentError if the runtime or the suppressions file
    cannot be resolved.
    """
    env: dict[str, str] = {}
    warnings: list[str] = []

    clang = resolve_compiler(artifacts_dir)
    runtime = resolve_runtime(clang, UBSAN_RUNTIME_LIBS, "UBSAN")

    symbolizer, warning = resolve_symbolizer(clang, "UBSAN")
    if symbolizer:
        env["UBSAN_SYMBOLIZER_PATH"] = str(symbolizer)
    if warning:
        warnings.append(warning)

    # Python packages carry their own RPATH; only the artifact tree needs help
    # finding its libraries.
    if artifacts_dir is not None:
        env["LD_LIBRARY_PATH"] = resolve_library_path(artifacts_dir, runtime)

    if not suppressions.is_file():
        raise SanitizerEnvironmentError(
            f"UBSan suppressions file not found: {suppressions}"
        )
    env["UBSAN_OPTIONS"] = f"{UBSAN_OPTIONS}:suppressions={suppressions.resolve()}"

    return env, warnings


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        help=(
            "Directory ROCm artifacts were extracted into "
            "(OUTPUT_ARTIFACTS_DIR), used to find the toolchain and to build "
            "LD_LIBRARY_PATH. Omit when ROCm is installed as Python packages, "
            "which carry their own RPATH."
        ),
    )
    parser.add_argument(
        "--suppressions",
        type=Path,
        default=UBSAN_SUPPRESSIONS,
        help=(
            "UBSan suppressions file to export in UBSAN_OPTIONS "
            "(default: %(default)s)."
        ),
    )
    args = parser.parse_args(argv)

    env, warnings = resolve_ubsan_env(
        args.artifacts_dir, suppressions=args.suppressions
    )

    for warning in warnings:
        print(f"::warning::{warning}")
    for name, value in env.items():
        print(f"Resolved {name}: {value}")

    gha_set_env(env)
    return 0


if __name__ == "__main__":
    sys.exit(main())
