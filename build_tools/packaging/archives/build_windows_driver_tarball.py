#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Package Windows driver Comgr and runtime artifacts into a tarball.

``multi_arch_ci_windows_driver.yml`` builds Comgr and the HIP/OpenCL runtimes
with the ``windows-release-driver`` preset and uploads them as ordinary stage
artifacts. This script has two commands:

``build``
    Fetches the library and debug components of the driver artifacts from a
    workflow run, flattens them into an install-prefix layout, checks that the
    driver DLLs and the Comgr PDB are present, and writes
    ``therock-dist-windows-driver-{version}.tar.gz`` to ``--output-dir``.

``upload``
    Uploads that tarball to a workflow run's ``tarballs/`` directory, from
    which ``publish_rocm_to_release_buckets.py`` publishes tarballs.

Fetching needs no AWS credentials because the artifact buckets allow public
reads, so CI runs ``build`` before configuring credentials for ``upload``.

Example
-------
    python build_tools/packaging/archives/build_windows_driver_tarball.py build \\
        --run-id=49472752996 \\
        --package-version="10.4.0.dev0+abc123" \\
        --output-dir=build/driver-tarball
"""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

_ARCHIVES_DIR = Path(__file__).resolve().parent
_BUILD_TOOLS_DIR = _ARCHIVES_DIR.parents[1]
sys.path.insert(0, str(_ARCHIVES_DIR))
sys.path.insert(0, str(_BUILD_TOOLS_DIR))

from build_tarballs import compress_tarball, log
from _therock_utils.storage_backend import create_storage_backend
from _therock_utils.workflow_outputs import WorkflowOutputRoot

# Host artifacts that hold Comgr, the HIP and OpenCL runtimes, the OpenCL
# loader, and kpack, which the HIP runtime loads.
DRIVER_ARTIFACTS = ("amd-llvm", "core-hip", "core-ocl", "core-ocl-icd", "core-kpack")
# Driver consumers need the DLLs ("lib") and the Comgr PDB ("dbg").
EXCLUDED_COMPONENTS = ("run", "dev", "sys", "doc", "test")

# Files a driver tarball must contain, relative to the install prefix.
REQUIRED_RUNTIME_FILES = (
    "bin/amdhip64_*.dll",
    "bin/hiprtc[0-9]*.dll",
    "bin/hiprtc-builtins*.dll",
    "bin/amdocl64.dll",
    "bin/OpenCL.dll",
    "bin/rocm_kpack.dll",
)
COMGR_DLL_PATTERN = "bin/amd_comgr*.dll"

TARBALL_PREFIX = "therock-dist-windows-driver-"


@dataclass(frozen=True)
class DriverFiles:
    comgr_dll: Path
    comgr_pdb: Path
    runtime_files: tuple[Path, ...]


def tarball_name(package_version: str) -> str:
    if not package_version:
        raise ValueError("A package version is required to name the tarball")
    return f"{TARBALL_PREFIX}{package_version}.tar.gz"


def _find_one(root: Path, pattern: str) -> Path:
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected one file matching {pattern}, found {len(matches)}")
    path = matches[0]
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Expected a nonempty file: {path}")
    return path


def validate_driver_files(root: Path) -> DriverFiles:
    """Checks that a flattened tree has the driver DLLs and the Comgr PDB."""
    comgr_dll = _find_one(root, COMGR_DLL_PATTERN)
    comgr_pdb = _find_one(root, f"bin/{comgr_dll.stem}.pdb")
    runtime_files = tuple(_find_one(root, p) for p in REQUIRED_RUNTIME_FILES)
    return DriverFiles(
        comgr_dll=comgr_dll, comgr_pdb=comgr_pdb, runtime_files=runtime_files
    )


def fetch_driver_artifacts(
    *,
    run_id: str,
    run_github_repo: str | None,
    artifacts_release_type: str,
    work_dir: Path,
    output_dir: Path,
) -> None:
    artifacts_file = work_dir / "driver-artifacts.txt"
    artifacts_file.write_text("\n".join(DRIVER_ARTIFACTS) + "\n", encoding="utf-8")
    cmd = [
        sys.executable,
        str(_BUILD_TOOLS_DIR / "artifact_manager.py"),
        "fetch",
        f"--run-id={run_id}",
        "--platform=windows",
        "--generic-only",
        f"--artifacts-file={artifacts_file}",
        f"--exclude-components={','.join(EXCLUDED_COMPONENTS)}",
        f"--download-cache-dir={work_dir / 'download-cache'}",
        f"--output-dir={output_dir}",
        "--flatten",
    ]
    if run_github_repo:
        cmd.append(f"--run-github-repo={run_github_repo}")
    log(f"++ Exec$ RELEASE_TYPE={artifacts_release_type} {shlex.join(cmd)}")
    # artifact_manager.py selects the bucket from RELEASE_TYPE.
    subprocess.check_call(
        cmd,
        env={**os.environ, "RELEASE_TYPE": artifacts_release_type},
        stdin=subprocess.DEVNULL,
    )


def build(args: argparse.Namespace) -> Path:
    name = tarball_name(args.package_version)
    work_dir = args.output_dir / ".work"
    staging_dir = work_dir / "windows-driver"
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True)

    fetch_driver_artifacts(
        run_id=args.run_id,
        run_github_repo=args.run_github_repo,
        artifacts_release_type=args.artifacts_release_type,
        work_dir=work_dir,
        output_dir=staging_dir,
    )
    driver_files = validate_driver_files(staging_dir)
    log(f"Found Comgr {driver_files.comgr_dll.name} and {driver_files.comgr_pdb.name}")

    tarball_path = args.output_dir / name
    compress_tarball(source_dir=staging_dir, tarball_path=tarball_path)
    shutil.rmtree(work_dir)
    return tarball_path


def upload(args: argparse.Namespace) -> None:
    tarballs = sorted(args.input_dir.glob(f"{TARBALL_PREFIX}*.tar.gz"))
    if len(tarballs) != 1:
        raise FileNotFoundError(
            f"Expected one {TARBALL_PREFIX}*.tar.gz in {args.input_dir}, "
            f"found {len(tarballs)}"
        )
    tarball = tarballs[0]
    output_root = WorkflowOutputRoot.from_workflow_run(
        run_id=args.run_id, platform="windows", release_type=args.release_type
    )
    dest = output_root.tarball(tarball.name)
    log(f"Uploading {tarball} -> {dest.s3_uri}")
    backend = create_storage_backend(staging_dir=args.local_output_dir)
    backend.upload_file(tarball, dest)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    build_parser = commands.add_parser("build", help="Build the driver tarball")
    build_parser.add_argument(
        "--run-id", required=True, help="Workflow run with driver artifacts"
    )
    build_parser.add_argument(
        "--run-github-repo",
        default=None,
        help="Repository of --run-id in 'owner/repo' format (default: from env)",
    )
    build_parser.add_argument(
        "--artifacts-release-type",
        default="ci",
        help="Release type of the bucket holding the driver artifacts (default: ci)",
    )
    build_parser.add_argument(
        "--package-version", required=True, help="Version used in the tarball name"
    )
    build_parser.add_argument(
        "--output-dir", type=Path, required=True, help="Directory for the tarball"
    )

    upload_parser = commands.add_parser("upload", help="Upload the driver tarball")
    upload_parser.add_argument(
        "--input-dir", type=Path, required=True, help="Directory with the tarball"
    )
    upload_parser.add_argument(
        "--run-id", required=True, help="Workflow run to upload the tarball to"
    )
    upload_parser.add_argument(
        "--release-type",
        required=True,
        help="Release type of the destination artifacts bucket (e.g. dev)",
    )
    upload_parser.add_argument(
        "--local-output-dir",
        type=Path,
        default=None,
        help="Copy to this local directory instead of S3 (for testing)",
    )

    args = parser.parse_args(argv)
    if args.command == "build":
        build(args)
    else:
        upload(args)


if __name__ == "__main__":
    main()
