# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check the installed Linux TSAN SDK in the ROCm artifact sanity suite."""

import os
from pathlib import Path
import re
import subprocess
import sys

import pytest


pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or os.getenv("BUILD_VARIANT") != "tsan",
    reason="requires a Linux TSAN SDK",
)


@pytest.fixture
def sdk() -> Path:
    return Path(os.environ["THEROCK_BIN_DIR"]).resolve().parent


def test_rocr_has_tsan_access_checks(sdk: Path) -> None:
    # ccache previously dropped -Xarch_host while compiling the shipped runtime.
    library = sdk / "lib" / "libhsa-runtime64.so"
    symbols = subprocess.check_output(
        ["nm", "--dynamic", "--undefined-only", library], text=True
    )
    assert re.search(r"\b__tsan_(?:unaligned_)?(?:read|write)\d+\b", symbols), library


def test_tsan_reports_a_host_race(sdk: Path, tmp_path: Path) -> None:
    compiler = sdk / "lib" / "llvm" / "bin" / "clang++"
    # Use the runtime shipped with this compiler, independent of the test runner.
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("LD_PRELOAD", None)
    env["TSAN_OPTIONS"] = "halt_on_error=1:exitcode=86"
    runtime = subprocess.check_output(
        [compiler, "-print-runtime-dir"], env=env, text=True
    ).strip()
    program = tmp_path / "control"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-pthread",
            "-fsanitize=thread",
            "-shared-libsan",
            f"-Wl,-rpath,{runtime}",
            Path(__file__).with_name("host_sanitizer") / "control.cpp",
            "-o",
            program,
        ],
        env=env,
        check=True,
    )
    libraries = subprocess.check_output(["ldd", program], env=env, text=True)
    tsan = re.search(
        r"^\s*libclang_rt\.tsan(?:-[\w-]+)?\.so(?:\.\d+)* => (/.+) \(0x[\da-fA-F]+\)$",
        libraries,
        re.MULTILINE,
    )
    assert tsan and Path(tsan[1]).resolve(strict=True).is_relative_to(sdk), libraries
    subprocess.run([program], env=env, timeout=60, check=True)
    race = subprocess.run(
        [program, "race"], env=env, capture_output=True, text=True, timeout=60
    )
    assert race.returncode == 86, race.stderr
    assert "ThreadSanitizer: data race" in race.stderr
