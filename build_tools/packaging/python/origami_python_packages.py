#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Build matrices and transfer, install and upload SDK binding wheels."""

import argparse
from email import message_from_bytes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from github_actions.github_actions_api import gha_set_output
from github_actions.origami_jobs import BUILD_PYTHON_VERSIONS, PYTHON_VERSIONS


def wheel_metadata(wheel: Path):
    with zipfile.ZipFile(wheel) as archive:
        return message_from_bytes(
            archive.read(
                next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
            )
        )


def wheel_targets(wheel: Path) -> set[str]:
    return {
        extra.removeprefix("device-")
        for extra in wheel_metadata(wheel).get_all("Provides-Extra", [])
        if extra.startswith("device-gfx")
    }


def install(
    wheel: Path, find_links: str, index_url: str, published: bool, sdk_target: str = ""
) -> None:
    targets = sorted(wheel_targets(wheel))
    if not targets:
        raise RuntimeError("SDK binding must declare device extras")
    target = sdk_target or targets[0]
    if target not in targets:
        raise RuntimeError(f"Binding does not declare device-{target}")
    index = ["--index-url", index_url] if index_url else ["--find-links", find_links]
    with tempfile.TemporaryDirectory(prefix="origami-consumer-") as tmp:
        selected = wheel
        if published:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "download",
                    *index,
                    "--no-deps",
                    "--only-binary=:all:",
                    "--dest",
                    tmp,
                    "rocm-origami==" + wheel_metadata(wheel)["Version"],
                ],
                check=True,
            )
            selected = next(Path(tmp).glob("*.whl"))
            if (
                hashlib.sha256(selected.read_bytes()).digest()
                != hashlib.sha256(wheel.read_bytes()).digest()
            ):
                raise RuntimeError(
                    "Published wheel differs from the validated artifact"
                )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                *index,
                str(selected) + f"[test,device-{target}]",
            ],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "python-matrix",
            "fetch-wheels",
            "version",
            "install",
            "upload",
        ],
    )
    parser.add_argument("--wheel-dir", type=Path)
    parser.add_argument("--python-version", choices=PYTHON_VERSIONS)
    parser.add_argument("--find-links", default="")
    parser.add_argument("--index-url", default="")
    parser.add_argument("--published", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--sdk-target", default="")
    args = parser.parse_args()
    if args.command == "python-matrix":
        gha_set_output(
            {
                "build_matrix": json.dumps({"python-version": BUILD_PYTHON_VERSIONS}),
                "test_matrix": json.dumps({"python-version": PYTHON_VERSIONS}),
            }
        )
        return
    if args.wheel_dir is None:
        parser.error("--wheel-dir is required for artifact commands")
    if args.command == "fetch-wheels":
        from _therock_utils.workflow_outputs import WorkflowOutputRoot
        from python_workflow_artifacts import download_outputs

        root = WorkflowOutputRoot.from_workflow_run(
            run_id=args.run_id or os.environ["GITHUB_RUN_ID"], platform="linux"
        )
        versions = (
            BUILD_PYTHON_VERSIONS
            if args.python_version is None
            else ("3.11" if args.python_version == "3.11" else "3.12",)
        )
        for minor in versions:
            directory = args.wheel_dir if len(versions) == 1 else args.wheel_dir / minor
            download_outputs(root, f"origami-build-{minor}", directory)
        return
    wheels = sorted(args.wheel_dir.rglob("*.whl"))
    if not wheels:
        raise RuntimeError("No binding wheels found")
    if args.command == "version":
        versions = {wheel_metadata(w)["Version"] for w in wheels}
        if len(versions) != 1:
            raise RuntimeError("Binding ABI wheels have different versions")
        gha_set_output({"binding_version": versions.pop()})
    elif args.command == "install":
        if len(wheels) != 1 or not (args.find_links or args.index_url):
            raise RuntimeError("Consumer install requires one wheel and an SDK index")
        install(
            wheels[0], args.find_links, args.index_url, args.published, args.sdk_target
        )
    elif args.command == "upload":
        with tempfile.TemporaryDirectory(prefix="origami-upload-") as tmp:
            for wheel in wheels:
                shutil.copy2(wheel, tmp)
            # Use the shared uploader CLI, including its storage credentials.
            subprocess.run(
                [
                    sys.executable,
                    str(
                        Path(__file__).resolve().parents[2]
                        / "github_actions/upload_python_packages.py"
                    ),
                    "--input-packages-dir",
                    tmp,
                    "--run-id",
                    args.run_id,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
