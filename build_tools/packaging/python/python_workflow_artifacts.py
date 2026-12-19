#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Transfer Python job outputs through TheRock's workflow artifact bucket."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile
from urllib.parse import quote
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _therock_utils.storage_backend import create_storage_backend
from _therock_utils.storage_location import StorageLocation
from _therock_utils.workflow_outputs import WorkflowOutputRoot
from github_actions.github_actions_api import gha_append_step_summary


def output_location(root: WorkflowOutputRoot, group: str) -> StorageLocation:
    if not group or "/" in group or "\\" in group or group in {".", ".."}:
        raise ValueError("Output group must be a directory name")
    stage = root.log_stage_dir("python-packages")
    return StorageLocation(stage.bucket, f"{stage.relative_path}/{group}")


def upload_outputs(root, group, directory, backend, *, allow_empty=False):
    location = output_location(root, group)
    files = sorted(
        p for p in directory.rglob("*") if p.is_file() and not p.is_symlink()
    )
    if not files and not allow_empty:
        raise RuntimeError("No job outputs to upload")
    manifest = [
        {
            "name": p.relative_to(directory).as_posix(),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in files
    ]
    if any(row["name"] == "files.json" for row in manifest):
        raise ValueError("files.json is reserved for the transfer manifest")
    if files:
        backend.upload_directory(directory, location)
    # Publish the manifest last so readers cannot consume an incomplete transfer.
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "files.json"
        source.write_text(json.dumps(manifest, indent=2) + "\n")
        backend.upload_file(
            source,
            StorageLocation(location.bucket, f"{location.relative_path}/files.json"),
        )
    return location


def download_outputs(root, group, directory, *, staging_dir=None):
    location = output_location(root, group)

    def read(name):
        if staging_dir is not None:
            return (location.local_path(staging_dir) / name).read_bytes()
        with urlopen(
            f"{location.https_url}/{quote(name, safe='/')}", timeout=60
        ) as response:
            return response.read()

    manifest = json.loads(read("files.json"))
    if not manifest:
        raise RuntimeError("No job outputs in the transfer manifest")
    for row in manifest:
        name = row["name"]
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or not path.name:
            raise ValueError("Manifest contains an invalid output path")
        data = read(name)
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise RuntimeError(f"Job output differs from transfer manifest: {name}")
        destination = directory / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    return location


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["upload", "download"])
    parser.add_argument(
        "--run-id",
        default=os.environ.get("GITHUB_RUN_ID"),
        required=not os.environ.get("GITHUB_RUN_ID"),
    )
    parser.add_argument("--group", action="append", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--staging-dir", type=Path)
    parser.add_argument("--allow-empty", action="store_true")
    args = parser.parse_args()
    root = (
        WorkflowOutputRoot.for_local(run_id=args.run_id, platform="linux")
        if args.staging_dir
        else WorkflowOutputRoot.from_workflow_run(run_id=args.run_id, platform="linux")
    )
    if args.command == "upload" and len(args.group) != 1:
        parser.error("Upload requires one output group")
    for group in args.group:
        if args.command == "upload":
            location = upload_outputs(
                root,
                group,
                args.directory,
                create_storage_backend(staging_dir=args.staging_dir),
                allow_empty=args.allow_empty,
            )
        else:
            directory = (
                args.directory if len(args.group) == 1 else args.directory / group
            )
            location = download_outputs(
                root, group, directory, staging_dir=args.staging_dir
            )
        gha_append_step_summary(
            f"[Python job outputs: {group}]({location.https_url}/index.html)\n"
        )


if __name__ == "__main__":
    main()
