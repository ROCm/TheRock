# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check binding sources against the installed SDK's native source manifest."""

import hashlib
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess


def sdk_manifest() -> tuple[dict, str]:
    distribution = importlib.metadata.distribution("rocm-sdk-core")
    paths = [
        distribution.locate_file(path)
        for path in distribution.files or []
        if Path(str(path).replace("\\", "/")).parts[-3:]
        == ("share", "therock", "therock_manifest.json")
    ]
    if len(paths) != 1:
        raise RuntimeError("SDK must contain exactly one TheRock source manifest")
    data = paths[0].read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def source_revision(source_dir: Path) -> str:
    revision = subprocess.check_output(
        ["git", "-C", str(source_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    changes = subprocess.check_output(
        [
            "git",
            "-C",
            str(source_dir),
            "status",
            "--porcelain",
            "--untracked-files=all",
        ],
        text=True,
    )
    if changes.strip():
        raise RuntimeError("Binding provenance requires a clean source checkout")
    return revision


def verify_sdk_source(
    source_dir: Path, sdk_version: str, submodule_path: str = "rocm-libraries"
) -> dict:
    if importlib.metadata.version("rocm") != sdk_version:
        raise RuntimeError("Installed SDK differs from the requested build version")
    manifest, digest = sdk_manifest()
    rows = [
        row
        for row in manifest.get("submodules", [])
        if row.get("submodule_path") == submodule_path
    ]
    if len(rows) != 1:
        raise RuntimeError("SDK manifest must identify one matching source revision")
    revision = source_revision(source_dir)
    if rows[0].get("pin_sha") != revision:
        raise RuntimeError("Binding checkout differs from the SDK's source revision")
    if rows[0].get("patches"):
        raise RuntimeError(
            "This pilot requires unpatched source inputs; SDK patches need "
            "native input verification before reuse"
        )
    return {
        "sdk_version": sdk_version,
        "source_revision": revision,
        "source_submodule": submodule_path,
        "sdk_manifest_sha256": digest,
        "sdk_manifest": manifest,
    }


def verify_build_report(
    report: Path, wheel: Path, source_dir: Path, sdk_version: str
) -> dict:
    recorded = json.loads(report.read_text())
    current = verify_sdk_source(source_dir, sdk_version)
    for key, value in current.items():
        if recorded.get(key) != value:
            raise RuntimeError(f"Build provenance differs from validation: {key}")
    if recorded.get("wheel_sha256") != hashlib.sha256(wheel.read_bytes()).hexdigest():
        raise RuntimeError("Downloaded wheel differs from the recorded build")
    return recorded


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-source", action="store_true", required=True)
    parser.add_argument("--submodule", default="rocm-libraries")
    args = parser.parse_args()
    submodule_path = args.submodule
    manifest, _ = sdk_manifest()
    rows = [
        r
        for r in manifest.get("submodules", [])
        if r.get("submodule_path") == submodule_path
    ]
    if len(rows) != 1 or rows[0].get("patches"):
        raise RuntimeError("SDK must identify one unpatched matching source")
    revision = rows[0]["pin_sha"]
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise RuntimeError("SDK source must be a full commit SHA")
    print(revision)
