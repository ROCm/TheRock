#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Build Origami's Python wheel against an installed ROCm prefix."""

import argparse
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from origami_wheel_provenance import verify_sdk_source


def build_wheel(
    source_dir: Path,
    rocm_dir: Path,
    wheel_dir: Path,
    *,
    isolation: bool = True,
    sdk_version: str | None = None,
    sdk_targets: list[str] | None = None,
    provenance: Path | None = None,
) -> None:
    evidence = None
    if provenance is not None:
        if sdk_version is None:
            raise ValueError("Build provenance requires an SDK version")
        evidence = verify_sdk_source(source_dir, sdk_version)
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
    if evidence is not None:
        wheels = list(wheel_dir.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError("Provenance requires exactly one output wheel")
        evidence["wheel_sha256"] = hashlib.sha256(wheels[0].read_bytes()).hexdigest()
        evidence["sdk_targets"] = sdk_targets
        provenance.parent.mkdir(parents=True, exist_ok=True)
        provenance.write_text(json.dumps(evidence, indent=2) + "\n")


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
        "--provenance",
        type=Path,
        help="Verify the installed SDK's source manifest and record build provenance",
    )
    parser.add_argument(
        "--no-isolation",
        action="store_true",
        help="Use build dependencies already installed in this interpreter",
    )
    parser.add_argument(
        "--family-info",
        default="[]",
        help="JSON per-family build information for this SDK run",
    )
    args = parser.parse_args(argv)
    targets = (
        sorted(
            {t for t in args.sdk_target or [] if t}
            | {
                t
                for family in json.loads(args.family_info)
                for t in family["amdgpu_targets"].split(",")
                if t
            }
        )
        or None
    )
    build_wheel(
        args.source_dir,
        args.rocm_dir,
        args.wheel_dir,
        isolation=not args.no_isolation,
        sdk_version=args.sdk_version,
        sdk_targets=targets,
        provenance=args.provenance,
    )


if __name__ == "__main__":
    main()
