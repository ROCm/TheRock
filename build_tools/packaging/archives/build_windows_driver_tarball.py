#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Package compiler bump Windows driver artifacts into a tarball.

``build`` fetches the library and debug components of the Comgr and HIP/OpenCL
runtime artifacts that multi_arch_ci_windows_driver.yml uploaded to the CI
bucket, checks for the driver DLLs and the Comgr PDB, and writes
``therock-dist-windows-driver-{version}.tar.gz``.

``upload`` copies the tarball to the run's dev ``tarballs/`` directory, which
the compiler bump's publish step copies to the dev tarball index. Run it after
configuring AWS credentials; ``build`` needs none.

    python build_tools/packaging/archives/build_windows_driver_tarball.py build \\
        --run-id=49472752996 --package-version=10.4.0.dev0+abc123 \\
        --output-dir=build/driver-tarball
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

_ARCHIVES_DIR = Path(__file__).resolve().parent
_BUILD_TOOLS_DIR = _ARCHIVES_DIR.parents[1]
sys.path.insert(0, str(_ARCHIVES_DIR))
sys.path.insert(0, str(_BUILD_TOOLS_DIR))

from build_tarballs import compress_tarball
from _therock_utils.storage_backend import create_storage_backend
from _therock_utils.workflow_outputs import WorkflowOutputRoot

DRIVER_ARTIFACTS = ["amd-llvm", "core-hip", "core-ocl", "core-ocl-icd", "core-kpack"]
REQUIRED_FILES = [
    "bin/amd_comgr*.dll",
    "bin/amd_comgr*.pdb",
    "bin/amdhip64_*.dll",
    "bin/hiprtc[0-9]*.dll",
    "bin/hiprtc-builtins*.dll",
    "bin/amdocl64.dll",
    "bin/OpenCL.dll",
    "bin/rocm_kpack.dll",
]
TARBALL_PREFIX = "therock-dist-windows-driver-"


def build(run_id: str, package_version: str, output_dir: Path) -> None:
    work_dir = output_dir / ".work"
    root = work_dir / "root"
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True)
    artifacts_file = work_dir / "artifacts.txt"
    artifacts_file.write_text("\n".join(DRIVER_ARTIFACTS) + "\n")

    # artifact_manager.py reads from the bucket selected by RELEASE_TYPE.
    subprocess.check_call(
        [
            sys.executable,
            str(_BUILD_TOOLS_DIR / "artifact_manager.py"),
            "fetch",
            f"--run-id={run_id}",
            "--platform=windows",
            "--generic-only",
            f"--artifacts-file={artifacts_file}",
            "--exclude-components=run,dev,sys,doc,test",
            f"--download-cache-dir={work_dir / 'cache'}",
            f"--output-dir={root}",
            "--flatten",
        ],
        env={**os.environ, "RELEASE_TYPE": "ci"},
    )

    for pattern in REQUIRED_FILES:
        matches = list(root.glob(pattern))
        if len(matches) != 1:
            raise ValueError(f"Expected one {pattern}, found {len(matches)}")

    compress_tarball(
        source_dir=root,
        tarball_path=output_dir / f"{TARBALL_PREFIX}{package_version}.tar.gz",
    )
    shutil.rmtree(work_dir)


def upload(run_id: str, input_dir: Path) -> None:
    tarballs = list(input_dir.glob(f"{TARBALL_PREFIX}*.tar.gz"))
    if len(tarballs) != 1:
        raise FileNotFoundError(f"Expected one driver tarball in {input_dir}")
    output_root = WorkflowOutputRoot.from_workflow_run(
        run_id=run_id, platform="windows", release_type="dev"
    )
    dest = output_root.tarball(tarballs[0].name)
    print(f"Uploading {tarballs[0]} -> {dest.s3_uri}")
    create_storage_backend().upload_file(tarballs[0], dest)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["build", "upload"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--package-version", help="Required for build")
    args = parser.parse_args(argv)
    if args.command == "build":
        if not args.package_version:
            parser.error("build requires --package-version")
        build(args.run_id, args.package_version, args.output_dir)
    else:
        upload(args.run_id, args.output_dir)


if __name__ == "__main__":
    main()
