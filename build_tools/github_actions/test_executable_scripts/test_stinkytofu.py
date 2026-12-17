# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Run the installed StinkyTofu CPU tests, including the rocisa integration."""

import logging
import os
import shlex
import subprocess
import sys
from pathlib import Path


def main() -> None:
    bin_dir = Path(os.environ["THEROCK_BIN_DIR"]).resolve()
    rocm_dir = bin_dir.parent
    test_dir = bin_dir / "stinkytofu"
    tensilelite_dir = rocm_dir / "share" / "hipblaslt" / "tensilelite"
    intrinsics = test_dir / "intrinsics.st.bc"
    if not intrinsics.is_file():
        raise FileNotFoundError(intrinsics)

    fixtures = sorted(
        p for p in (test_dir / "filecheck").rglob("*") if p.suffix in (".s", ".stir")
    )
    if not fixtures:
        raise FileNotFoundError(f"No FileCheck fixtures in {test_dir / 'filecheck'}")

    env = {
        **os.environ,
        "ROCM_PATH": str(rocm_dir),
        "STINKYTOFU_INTRINSICS_PATH": str(intrinsics),
        "LD_LIBRARY_PATH": os.pathsep.join(
            filter(None, [str(rocm_dir / "lib"), os.environ.get("LD_LIBRARY_PATH")])
        ),
    }

    def run(*args: str | Path, python_path: Path | None = None) -> None:
        command = [str(arg) for arg in args]
        logging.info("++ %s", shlex.join(command))
        child_env = (
            env if python_path is None else {**env, "PYTHONPATH": str(python_path)}
        )
        subprocess.run(command, cwd=test_dir, env=child_env, check=True)

    run(test_dir / "unit_tests")
    for fixture in fixtures:
        run(
            test_dir / "stinkytofu-check",
            fixture,
            "--stinkytofu-opt",
            test_dir / "stinkytofu-opt",
        )
    logging.info("Passed %d FileCheck tests", len(fixtures))
    # TheRock's pytest config only collects `*_test.py`; these modules use `test_*.py`.
    run(
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-o",
        "python_files=test_*.py",
        test_dir / "python-tests",
        python_path=test_dir,
    )
    run(
        sys.executable,
        "-m",
        "pytest",
        "-q",
        tensilelite_dir / "rocisa_tests" / "test_streamk_fences.py",
        python_path=tensilelite_dir,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
