#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exports the environment that UBSAN-instrumented test jobs need to GITHUB_ENV.

Test jobs for `ubsan` artifact groups run binaries that link against
instrumented ROCm libraries. Two paths have to be discovered rather than
hardcoded:

* The UBSAN runtime, so that steps that want to preload it (or inspect where it
  lives) can find it. Unlike ASAN, UBSAN does not require the runtime to be
  preloaded: instrumented libraries carry an RPATH to it, and uninstrumented
  binaries that merely load them do not abort with a link-order check. The
  runtime path is exported as UBSAN_RUNTIME_PATH for callers that do want to
  preload it.
* The symbolizer, so that UBSAN reports resolve to function names instead of
  raw hex offsets. This must be absolute: it is read by processes whose working
  directory is not the workspace root, where a relative path resolves to
  nothing.

Both paths are discovered by asking a compiler on PATH, following
docs/development/sanitizers.md. Callers are responsible for putting one there:
a Python install gets `amdclang++` from `rocm-sdk-core`, and artifact-tree
callers add the extracted `llvm/bin` to PATH. `--artifacts-dir` only supplies
LD_LIBRARY_PATH, which cannot be derived from PATH.

Unlike public ASAN builds, UBSAN needs no HSA_XNACK setting and no LeakSanitizer
suppressions. Which steps consume these values is left to the workflow; this
script only exports them.

Used by `test_component.yml` and `test_rocm_wheels.yml`.
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from github_actions_api import gha_set_env

# Applied to every UBSAN test job.
#   print_stacktrace=1 : resolve reports to source locations via the symbolizer.
#   halt_on_error=1    : fail fast on the first undefined-behavior report.
STATIC_UBSAN_ENV = {
    "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
}

# Which of these exists depends on LLVM_ENABLE_PER_TARGET_RUNTIME_DIR: ON
# installs <resource-dir>/lib/<triple>/libclang_rt.ubsan_standalone.so, OFF
# installs <resource-dir>/lib/linux/libclang_rt.ubsan_standalone-<arch>.so.
# TheRock has flipped between the two (#8077), so try both rather than pinning
# one.
UBSAN_RUNTIME_LIBS = (
    "libclang_rt.ubsan_standalone.so",
    f"libclang_rt.ubsan_standalone-{platform.machine()}.so",
)

# Searched on PATH in order. The first two are the console scripts
# rocm-sdk-core installs; the last two are what an extracted artifact tree
# carries in llvm/bin.
COMPILERS = ("amdclang++", "amdclang", "clang++", "clang")


class UbsanEnvironmentError(Exception):
    """Raised when a required UBSAN path cannot be resolved."""


def _resolve_compiler(artifacts_dir: Optional[Path] = None) -> Path:
    """Locates the clang that owns the UBSAN runtime under test.

    An artifact tree is anchored on its own llvm/bin, so library callers do not
    have to put it on PATH first. Python-package installs have no such tree and
    fall back to PATH, where rocm-sdk-core's console scripts live.
    """
    if artifacts_dir is not None:
        clang = artifacts_dir / "llvm" / "bin" / "clang"
        if os.access(clang, os.X_OK):
            return clang
    for name in COMPILERS:
        found = shutil.which(name)
        if found:
            return Path(found)
    raise UbsanEnvironmentError(
        f"none of {', '.join(COMPILERS)} are on PATH; the caller is responsible "
        "for putting the ROCm toolchain there"
    )


def _ask_compiler(clang: Path, flag: str, name: str) -> Optional[Path]:
    """Runs a clang -print-*-name query, returning the path only if it exists.

    clang echoes the name back when it cannot find the file, so the result is
    only meaningful once it resolves to something on disk.
    """
    try:
        result = subprocess.run(
            [str(clang), f"-{flag}={name}"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, OSError) as e:
        raise UbsanEnvironmentError(f"could not query {clang} for {name}: {e}") from e

    candidate = Path(result.stdout.strip())
    return candidate.resolve() if candidate.is_file() else None


def _resolve_ubsan_runtime(clang: Path) -> Path:
    """Asks clang where its UBSAN runtime lives. Raises if it ships none."""
    for name in UBSAN_RUNTIME_LIBS:
        runtime = _ask_compiler(clang, "print-file-name", name)
        if runtime:
            return runtime
    raise UbsanEnvironmentError(
        f"UBSAN runtime not found, tried {', '.join(UBSAN_RUNTIME_LIBS)} via "
        f"{clang}; the build under test is probably not UBSAN-instrumented"
    )


def _resolve_symbolizer(clang: Path) -> tuple[Optional[Path], Optional[str]]:
    """Locates llvm-symbolizer beside the compiler.

    Unsymbolized reports are still usable, so this warns instead of raising.
    Returns (path, warning); exactly one is set.
    """
    symbolizer = _ask_compiler(clang, "print-prog-name", "llvm-symbolizer")
    if not symbolizer:
        return (
            None,
            f"{clang} reports no llvm-symbolizer, UBSAN reports will be unsymbolized",
        )
    return symbolizer, None


def get_ubsan_runtime_path(artifacts_dir: Path) -> Path:
    """Returns the configured runtime, or discovers it for standalone launchers."""
    configured = os.environ.get("UBSAN_RUNTIME_PATH")
    if configured:
        runtime = Path(configured)
        if not runtime.is_file():
            raise FileNotFoundError(f"UBSAN_RUNTIME_PATH does not exist: {runtime}")
        return runtime.resolve()

    # FileNotFoundError rather than UbsanEnvironmentError: this is the entry
    # point standalone launchers call, and they already handle the former.
    try:
        return _resolve_ubsan_runtime(_resolve_compiler(artifacts_dir))
    except UbsanEnvironmentError as e:
        raise FileNotFoundError(str(e)) from e


def _resolve_library_path(artifacts_dir: Path, runtime: Path | None = None) -> str:
    lib_dir = (artifacts_dir / "lib").resolve()
    parts = [str(lib_dir), str(lib_dir / "rocm_sysdeps" / "lib")]
    # -shared-libsan binaries and Python extensions need the clang resource
    # directory as well as ROCm/lib.
    if runtime:
        parts.append(str(runtime.parent))
    existing = os.environ.get("LD_LIBRARY_PATH")
    if existing:
        parts.append(existing)
    return ":".join(parts)


def resolve_ubsan_env(
    artifacts_dir: Optional[Path] = None,
) -> tuple[dict[str, str], list[str]]:
    """Returns (environment variables to export, warnings to surface).

    Raises UbsanEnvironmentError if the runtime cannot be resolved.
    """
    env = dict(STATIC_UBSAN_ENV)
    warnings: list[str] = []

    clang = _resolve_compiler(artifacts_dir)
    runtime = _resolve_ubsan_runtime(clang)
    env["UBSAN_RUNTIME_PATH"] = str(runtime)

    symbolizer, warning = _resolve_symbolizer(clang)
    if symbolizer:
        env["UBSAN_SYMBOLIZER_PATH"] = str(symbolizer)
    if warning:
        warnings.append(warning)

    # Python packages carry their own RPATH; only the artifact tree needs help
    # finding its libraries.
    if artifacts_dir is not None:
        env["LD_LIBRARY_PATH"] = _resolve_library_path(artifacts_dir, runtime)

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
    args = parser.parse_args(argv)

    env, warnings = resolve_ubsan_env(args.artifacts_dir)

    for warning in warnings:
        print(f"::warning::{warning}")
    print(f"Resolved UBSAN runtime: {env['UBSAN_RUNTIME_PATH']}")
    if "UBSAN_SYMBOLIZER_PATH" in env:
        print(f"Resolved UBSAN symbolizer: {env['UBSAN_SYMBOLIZER_PATH']}")
    if "LD_LIBRARY_PATH" in env:
        print(f"Resolved LD_LIBRARY_PATH: {env['LD_LIBRARY_PATH']}")

    gha_set_env(env)
    return 0


if __name__ == "__main__":
    sys.exit(main())
