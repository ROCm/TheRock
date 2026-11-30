#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Copy one ROCm version's structured Python packages between release streams.

Copies the ROCm Core packages for one version (e.g. `10.3.0a20261120`) from one
repo.amd.com product bucket into another, keeping the same keys:

    s3://therock-repo-amd-nightly-core/v5/rocm/core/whl-next/rocm-sdk-core/<file>
      -> s3://therock-repo-amd-dev-core/v5/rocm/core/whl-next/rocm-sdk-core/<file>

Files that already exist at the destination are never replaced. Package index
pages are regenerated server-side once new files land, as they are for the
publishing workflows (see `build_tools/third_party/s3_management/README.md`).

Each bucket keeps its own credentials: listing and downloads use
`--source-profile` and destination checks and uploads use `--dest-profile`
(named AWS profiles), so files stream through a local work directory one at a
time.

Without `--execute` this only prints the copy plan. Computing the plan still
needs read access to both buckets.

Example:

    python build_tools/packaging/copy_structured_python_packages.py \\
        --version=10.3.0a20261120 \\
        --source-release-type=nightly \\
        --dest-release-type=dev \\
        --source-profile=source \\
        --dest-profile=dest
"""

import argparse
import dataclasses
import sys
import tempfile
from pathlib import Path

_BUILD_TOOLS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BUILD_TOOLS_DIR))

import boto3

from _therock_utils.python_package_paths import (
    DEFAULT_INDEX,
    INDEX_NAMES,
    PlannedCopy,
    plan_key_copies,
)
from _therock_utils.s3_buckets import (
    get_product_release_bucket_config,
    get_release_stream,
)
from _therock_utils.storage_backend import StorageBackend, create_storage_backend
from _therock_utils.storage_location import StorageLocation
from download_python_packages import (
    PackageEntry,
    download_file,
    list_packages_structured,
)

_PRODUCT = "core"
_BYTES_PER_MIB = 1024 * 1024


@dataclasses.dataclass
class CopyPlan:
    """Planned copies, split by whether the destination already has the file.

    Attributes:
        to_copy: Copies whose destination key does not exist yet.
        already_present: Copies skipped because the destination key exists.
        sizes: Source object size in bytes, keyed by source key.
    """

    to_copy: list[PlannedCopy]
    already_present: list[PlannedCopy]
    sizes: dict[str, int]


def list_existing_keys(
    dest_backend: StorageBackend, plans: list[PlannedCopy]
) -> set[str]:
    """Return the destination keys that already exist for `plans`.

    Lists only the package directories the plans write into, not the whole
    index, since the dev stream keeps every build ever published.
    """
    package_dirs = sorted(
        {
            (plan.dest.bucket, plan.dest.relative_path.rsplit("/", 1)[0])
            for plan in plans
        }
    )
    existing: set[str] = set()
    for bucket, package_dir in package_dirs:
        locations = dest_backend.list_files(StorageLocation(bucket, package_dir))
        existing.update(location.relative_path for location in locations)
    return existing


def build_copy_plan(
    *,
    source_entries: list[PackageEntry],
    dest_bucket: str,
    index: str,
    dest_backend: StorageBackend,
) -> CopyPlan:
    """Map source packages to destination keys and drop ones already there."""
    plans: list[PlannedCopy] = []
    for source_bucket in sorted({entry.bucket for entry in source_entries}):
        plans.extend(
            plan_key_copies(
                source_keys=[
                    entry.key
                    for entry in source_entries
                    if entry.bucket == source_bucket
                ],
                source_bucket=source_bucket,
                dest_bucket=dest_bucket,
                product=_PRODUCT,
                index=index,
            )
        )
    existing = list_existing_keys(dest_backend, plans)
    return CopyPlan(
        to_copy=[plan for plan in plans if plan.dest.relative_path not in existing],
        already_present=[plan for plan in plans if plan.dest.relative_path in existing],
        sizes={entry.key: entry.size for entry in source_entries},
    )


def print_plan(plan: CopyPlan, *, execute: bool) -> None:
    def size_mib(planned: PlannedCopy) -> float:
        return plan.sizes[planned.source.relative_path] / _BYTES_PER_MIB

    total_mib = sum(size_mib(planned) for planned in plan.to_copy)
    verb = "Copying" if execute else "[DRY RUN] Would copy"
    print(f"{verb} {len(plan.to_copy)} files ({total_mib:.1f} MiB):")
    for planned in plan.to_copy:
        print(
            f"  {planned.source.s3_uri} -> {planned.dest.s3_uri}"
            f" ({size_mib(planned):.1f} MiB)"
        )
    print(
        f"Already at the destination, not replaced: {len(plan.already_present)} files"
    )
    for planned in plan.already_present:
        print(f"  {planned.dest.s3_uri}")


def copy_planned_files(
    *,
    plans: list[PlannedCopy],
    source_client,
    dest_backend: StorageBackend,
    work_dir: Path,
) -> None:
    """Download each planned file with the source credentials and upload it
    with the destination credentials, keeping one file on disk at a time."""
    for plan in plans:
        local_path = work_dir / Path(plan.source.relative_path).name
        if not download_file(
            source_client, plan.source.bucket, plan.source.relative_path, local_path
        ):
            raise RuntimeError(f"Failed to download {plan.source.s3_uri}")
        try:
            dest_backend.upload_file(local_path, plan.dest)
        finally:
            local_path.unlink()
        print(f"Copied {plan.source.s3_uri} -> {plan.dest.s3_uri}")


def parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copy one ROCm version's structured Python packages from one "
            "repo.amd.com release stream to another, never replacing files."
        )
    )
    parser.add_argument(
        "--version",
        required=True,
        help="ROCm package version to copy, e.g. 10.3.0a20261120",
    )
    parser.add_argument(
        "--source-release-type",
        choices=["nightly", "prerelease"],
        default="nightly",
        help="Release type to copy from (default: nightly)",
    )
    parser.add_argument(
        "--dest-release-type",
        choices=["dev"],
        default="dev",
        help="Release type to copy to (default: dev)",
    )
    parser.add_argument(
        "--index",
        choices=INDEX_NAMES,
        default=DEFAULT_INDEX,
        help=f"Product-local index to copy (default: {DEFAULT_INDEX})",
    )
    parser.add_argument(
        "--source-profile",
        help="AWS profile that can read the source bucket (default: boto3 chain)",
    )
    parser.add_argument(
        "--dest-profile",
        help="AWS profile that can write the destination bucket (default: boto3 chain)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="Directory for the file being copied (default: system temp dir)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Copy the files. Without this, only print the copy plan.",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> None:
    args = parse_arguments(argv)
    dest_bucket = get_product_release_bucket_config(
        args.dest_release_type, _PRODUCT
    ).name
    source_client = boto3.Session(profile_name=args.source_profile).client("s3")
    dest_backend = create_storage_backend(profile_name=args.dest_profile)

    source_entries = list_packages_structured(
        source_client,
        get_release_stream(args.source_release_type),
        [_PRODUCT],
        args.index,
        args.version,
    )
    plan = build_copy_plan(
        source_entries=source_entries,
        dest_bucket=dest_bucket,
        index=args.index,
        dest_backend=dest_backend,
    )
    print_plan(plan, execute=args.execute)
    if not args.execute:
        return

    with tempfile.TemporaryDirectory(dir=args.work_dir) as work_dir:
        copy_planned_files(
            plans=plan.to_copy,
            source_client=source_client,
            dest_backend=dest_backend,
            work_dir=Path(work_dir),
        )
    print(f"Copied {len(plan.to_copy)} files")


if __name__ == "__main__":
    main(sys.argv[1:])
