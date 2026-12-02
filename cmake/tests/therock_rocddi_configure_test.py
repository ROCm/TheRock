#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Configure-only tests for the Linux rocddi build option."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

_THEROCK_ROOT = Path(__file__).resolve().parents[2]
_RUNTIME_TARGET = "rocm-runtimes+build"

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="TheRock's rocddi build option is Linux-only"
)


@pytest.fixture(scope="module")
def host_triple() -> str:
    # Supply host metadata when the amd-llvm submodule is uninitialized.
    return subprocess.check_output(["cc", "-dumpmachine"], text=True).strip()


def configure(build_dir: Path, host_triple: str, *options: str) -> None:
    subprocess.run(
        [
            "cmake",
            "-S",
            str(_THEROCK_ROOT),
            "-B",
            str(build_dir),
            "-G",
            "Ninja",
            "-DTHEROCK_AMDGPU_FAMILIES=gfx94X-dcgpu",
            "-DTHEROCK_BUNDLE_SYSDEPS=OFF",
            "-DBUILD_TESTING=OFF",
            f"-DLLVM_HOST_TRIPLE={host_triple}",
            *options,
        ],
        check=True,
    )


def ninja_output(build_dir: Path, *arguments: str) -> str:
    return subprocess.check_output(
        ["ninja", "-C", str(build_dir), "-t", *arguments], text=True
    )


def targets(build_dir: Path) -> set[str]:
    return {
        line.partition(": ")[0]
        for line in ninja_output(build_dir, "targets", "all").splitlines()
    }


def assert_runtime_disabled(build_dir: Path) -> None:
    cache = (build_dir / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
    assert "THEROCK_ENABLE_ROCDDI_RUNTIMES:BOOL=OFF" in cache
    assert _RUNTIME_TARGET not in targets(build_dir)


def test_runtime_is_off_by_default(tmp_path: Path, host_triple: str) -> None:
    # Keep the global feature default on while avoiding the host dependencies
    # of libhipcxx (lit) and rocGDB (patchelf).
    configure(
        tmp_path,
        host_triple,
        "-DTHEROCK_ENABLE_ALL=ON",
        "-DTHEROCK_ENABLE_MATH_LIBS=OFF",
        "-DTHEROCK_ENABLE_ROCGDB=OFF",
    )
    assert_runtime_disabled(tmp_path)


def test_runtime_opt_in_and_reset(tmp_path: Path, host_triple: str) -> None:
    configure(
        tmp_path,
        host_triple,
        "-DTHEROCK_ENABLE_ALL=OFF",
        "-DTHEROCK_ENABLE_ROCDDI_RUNTIMES=ON",
    )
    cache = (tmp_path / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
    assert "THEROCK_ENABLE_ROCDDI_RUNTIMES:BOOL=ON" in cache
    assert {_RUNTIME_TARGET, "rocm-cmake+dist", "amd-llvm+dist"} <= targets(tmp_path)

    graph = ninja_output(tmp_path, "graph", "all", "dist")
    assert not re.search(
        r'label="(?:core/)?rocm-runtimes[+/"]', graph
    ), "rocddi runtimes are reachable from all or dist"

    configure(tmp_path, host_triple, "-DTHEROCK_RESET_FEATURES=ON")
    assert_runtime_disabled(tmp_path)
