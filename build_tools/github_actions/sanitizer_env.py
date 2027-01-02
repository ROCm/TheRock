# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Toolchain lookup shared by configure_asan_env.py and configure_ubsan_env.py.

The sanitizer runtime and llvm-symbolizer move between LLVM layouts, so both are
found by asking a compiler, following docs/development/sanitizers.md.
"""

import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Optional

# Searched on PATH in order. The first two are the console scripts
# rocm-sdk-core installs; the last two are what an extracted artifact tree
# carries in llvm/bin.
COMPILERS = ("amdclang++", "amdclang", "clang++", "clang")


class SanitizerEnvironmentError(Exception):
    """Raised when a required sanitizer path cannot be resolved."""


def runtime_library_names(runtime: str) -> tuple[str, str]:
    """Returns the file names a shared runtime such as "asan" may have.

    Which of these exists depends on LLVM_ENABLE_PER_TARGET_RUNTIME_DIR: ON
    installs <resource-dir>/lib/<triple>/libclang_rt.asan.so, OFF installs
    <resource-dir>/lib/linux/libclang_rt.asan-<arch>.so. TheRock has flipped
    between the two (#8077), so try both rather than pinning one.
    """
    return (
        f"libclang_rt.{runtime}.so",
        f"libclang_rt.{runtime}-{platform.machine()}.so",
    )


def resolve_compiler(artifacts_dir: Optional[Path] = None) -> Path:
    """Locates the clang that owns the sanitizer runtime under test.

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
    raise SanitizerEnvironmentError(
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
        raise SanitizerEnvironmentError(
            f"could not query {clang} for {name}: {e}"
        ) from e

    candidate = Path(result.stdout.strip())
    return candidate.resolve() if candidate.is_file() else None


def resolve_runtime(clang: Path, names: tuple[str, ...], sanitizer: str) -> Path:
    """Asks clang where a sanitizer runtime lives. Raises if it ships none."""
    for name in names:
        runtime = _ask_compiler(clang, "print-file-name", name)
        if runtime:
            return runtime
    raise SanitizerEnvironmentError(
        f"{sanitizer} runtime not found, tried {', '.join(names)} via "
        f"{clang}; the build under test is probably not {sanitizer}-instrumented"
    )


def resolve_symbolizer(
    clang: Path, sanitizer: str
) -> tuple[Optional[Path], Optional[str]]:
    """Locates llvm-symbolizer beside the compiler.

    Unsymbolized reports are still usable, so this warns instead of raising.
    Returns (path, warning); exactly one is set.
    """
    symbolizer = _ask_compiler(clang, "print-prog-name", "llvm-symbolizer")
    if not symbolizer:
        return (
            None,
            f"{clang} reports no llvm-symbolizer, {sanitizer} reports will be "
            "unsymbolized",
        )
    return symbolizer, None


def resolve_library_path(artifacts_dir: Path, runtime: Path) -> str:
    """Returns LD_LIBRARY_PATH for running binaries from an artifact tree."""
    lib_dir = (artifacts_dir / "lib").resolve()
    # -shared-libsan binaries and Python extensions need the clang resource
    # directory as well as ROCm/lib, even when they do not preload the runtime.
    parts = [
        str(lib_dir),
        str(lib_dir / "rocm_sysdeps" / "lib"),
        str(runtime.parent),
    ]
    existing = os.environ.get("LD_LIBRARY_PATH")
    if existing:
        parts.append(existing)
    return ":".join(parts)
