#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Build Origami's Python wheel against an installed ROCm prefix."""

import argparse
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def build_wheel(
    source_dir: Path,
    rocm_dir: Path,
    wheel_dir: Path,
    *,
    isolation: bool = True,
    sdk_version: str | None = None,
    sdk_targets: list[str] | None = None,
) -> None:
    with tempfile.TemporaryDirectory(prefix="origami-wheel-") as temporary_dir:
        command = [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--outdir",
            str(wheel_dir.resolve()),
            f"-Ccmake.define.CMAKE_PREFIX_PATH={rocm_dir.resolve()}",
            f"-Cbuild-dir={temporary_dir}/build",
        ]
        if not isolation:
            command.append("--no-isolation")
        command.append(str(source_dir.resolve()))
        environment = os.environ.copy()
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment.pop("ROCM_SDK_VERSION", None)
        environment.pop("ROCM_SDK_TARGETS", None)
        if sdk_version is not None:
            environment["ROCM_SDK_VERSION"] = sdk_version
            if sdk_targets is None:
                sdk_targets = [
                    extra.removeprefix("device-")
                    for extra in importlib.metadata.metadata("rocm").get_all(
                        "Provides-Extra", []
                    )
                    if extra.startswith("device-gfx")
                ]
            environment["ROCM_SDK_TARGETS"] = ",".join(sdk_targets)
        subprocess.run(command, check=True, env=environment)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sdk-version",
        help="Exact ROCm SDK version to pin; omit for a system-ROCm wheel",
    )
    parser.add_argument(
        "--sdk-target",
        action="append",
        help="SDK target for device extras (repeatable); defaults to installed rocm extras",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Origami source directory containing pyproject.toml",
    )
    parser.add_argument(
        "--rocm-dir",
        type=Path,
        required=True,
        help="Installed ROCm prefix with Origami's shared CMake package",
    )
    parser.add_argument(
        "--wheel-dir", type=Path, required=True, help="Wheel output directory"
    )
    parser.add_argument(
        "--no-isolation",
        action="store_true",
        help="Use build dependencies already installed in this interpreter",
    )
    args = parser.parse_args(argv)
    build_wheel(
        args.source_dir,
        args.rocm_dir,
        args.wheel_dir,
        isolation=not args.no_isolation,
        sdk_version=args.sdk_version,
        sdk_targets=args.sdk_target,
    )


if __name__ == "__main__":
    main()
