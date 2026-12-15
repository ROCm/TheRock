#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Promote the Python packages of an RC (wheels and the rocm sdist) to a release, a few at a time.

Each package of the RC is downloaded from the RC bucket, repacked with the final version, uploaded
to the stable-staging bucket and deleted locally, so the disk needed depends on --max-concurrency,
not on the size of the release. The RC objects are left in place.

  s3://therock-repo-amd-rc-<product>/v5/rocm/<product>/<index>/<package>/
  -> s3://therock-repo-amd-stable-staging-<product>/ (same layout, promoted filename)

Nothing is written without --execute. A rerun skips packages that were already promoted from the same
RC object (each upload carries a therock-wheel-promotion-* stamp), so an interrupted run is resumed
by running the same command again. After the first failed package no new package is started, the ones
in flight finish, and the report lists what was promoted and what failed.

Exit codes: 0 success, 1 plan/validation error (nothing uploaded), 2 some packages failed.

PREREQUISITES:
  - pip install -r ./build_tools/packaging/requirements.txt
  - AWS credentials configured. Dry run needs read and list access on the RC and stable-staging
    buckets and s3:GetBucketVersioning on stable-staging; --execute also needs write access on stable-staging.

TYPICAL USAGE:
  # Show what would be promoted for 10.2.0rc2 -> 10.2.0:
  python ./build_tools/packaging/promote_wheels.py --source-version=10.2.0rc2

  # Promote:
  python ./build_tools/packaging/promote_wheels.py --source-version=10.2.0rc2 --execute

  # Only the PyTorch packages, 4 at a time, with the temporary files on a bigger disk:
  python ./build_tools/packaging/promote_wheels.py --source-version=10.2.0rc2 --product=pytorch --max-concurrency=4 --work-dir=/mnt/scratch --execute

  # Only packages whose filename matches (repeatable; --exclude-package-glob works the same way and wins):
  python ./build_tools/packaging/promote_wheels.py --source-version=10.1.0rc3 --product=pytorch --include-package-glob='torch-2.15*' --execute

  # Replace destination packages that exist but were not promoted from this RC (old versions are kept):
  python ./build_tools/packaging/promote_wheels.py --source-version=10.2.0rc2 --overwrite --execute
"""

import argparse
import os
import sys
import tempfile
from collections.abc import Sequence
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import boto3
    from boto3.s3.transfer import TransferConfig
    from botocore.config import Config
    from botocore.exceptions import BotoCoreError, ClientError
except ImportError:
    print("[ERROR]: boto3 not installed. Please run:")
    print("  pip install -r ./build_tools/packaging/requirements.txt")
    sys.exit(1)

from _therock_utils.python_package_paths import DEFAULT_INDEX, INDEX_NAMES
from promotion_common import (
    UsageParser,
    caller_name,
    now_utc,
    parse_source_version,
)
from wheel_promotion.plan import (
    PRODUCTS,
    Action,
    WheelEntry,
    WheelPlan,
    check_disk_space,
    plan_entries,
    preflight,
)
from wheel_promotion.process import process_entry, thread_output
from wheel_promotion.report import print_plan, print_result, write_report
from wheel_promotion.runner import run_entries

# 2, 4, 8 and 16 took 710, 433, 365 and 331 s on 40 packages (2.9 GiB); the gain flattens after 8.
DEFAULT_MAX_CONCURRENCY = 8
# S3 transfer threads inside each upload; a package is a few hundred MiB at most.
UPLOAD_THREADS = 4


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses CLI arguments; usage errors exit 1 (see UsageParser)."""
    parser = UsageParser(
        # The module docstring (with the usage examples) doubles as the --help text.
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source-version",
        required=True,
        help="RC version to promote, X.Y.ZrcN (e.g. 10.2.0rc2); promoted as X.Y.Z",
    )
    parser.add_argument(
        "--product",
        action="append",
        choices=PRODUCTS,
        help=f"Product to promote; repeat for several (default: {', '.join(PRODUCTS)})",
    )
    parser.add_argument(
        "--include-package-glob",
        action="append",
        default=[],
        help="Promote only packages whose filename matches this pattern, e.g. 'torch-2.15*'; repeatable (default: all)",
    )
    parser.add_argument(
        "--exclude-package-glob",
        action="append",
        default=[],
        help="Do not promote packages whose filename matches this pattern, e.g. 'torch-2.8*'; repeatable, wins over include",
    )
    parser.add_argument(
        "--python-index",
        choices=INDEX_NAMES,
        default=DEFAULT_INDEX,
        help=f"Index to promote, whl is the flat one and whl-next the device-extra one (default: {DEFAULT_INDEX})",
    )
    parser.add_argument(
        "--execute", action="store_true", help="Promote (default: dry run)"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace destination packages that were not promoted from this RC (versioning keeps the old one)",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=DEFAULT_MAX_CONCURRENCY,
        help=f"Packages promoted at the same time; each needs about 4x its size on disk (default: {DEFAULT_MAX_CONCURRENCY})",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(tempfile.gettempdir()),
        help="Directory for the temporary files, needs 4x the sum of the largest packages in flight free (default: the system temporary directory)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Report path (default: wheel-promotion-report-<version>-<timestamp>.json)",
    )
    args = parser.parse_args(argv)
    if args.max_concurrency < 1:
        parser.error("--max-concurrency must be at least 1")
    if not args.work_dir.is_dir():
        parser.error(f"--work-dir is not a directory: {args.work_dir}")
    if not os.access(args.work_dir, os.W_OK):
        parser.error(f"--work-dir is not writable: {args.work_dir}")
    return args


def run(argv: Sequence[str] | None = None) -> WheelPlan:
    """Preflights, plans, optionally promotes, and always writes the report; returns the plan."""
    args = parse_arguments(argv)
    promoted_version = parse_source_version(args.source_version)
    products = args.product or list(PRODUCTS)
    started_at = now_utc()
    report_path = args.report or Path(
        f"wheel-promotion-report-{args.source_version}-{started_at:%Y%m%dT%H%M%SZ}.json"
    )

    session = boto3.Session()
    client = session.client(
        "s3",
        config=Config(
            retries={"mode": "adaptive", "max_attempts": 10},
            # Per package: one connection to download or verify plus the upload threads.
            max_pool_connections=args.max_concurrency * (UPLOAD_THREADS + 1) + 1,
        ),
    )
    plan = WheelPlan(
        started_at=started_at,
        caller=caller_name(session),
        source_version=args.source_version,
        promoted_version=promoted_version,
        index=args.python_index,
        products=products,
        execute=args.execute,
        overwrite=args.overwrite,
        max_concurrency=args.max_concurrency,
        include_globs=args.include_package_glob,
        exclude_globs=args.exclude_package_glob,
    )
    # Fails on an unwritable --report path before anything is read or uploaded.
    write_report(plan, report_path)
    try:
        # Also on a dry run, so a clean dry run means --execute will get past preflight.
        preflight(client, products)
        plan.entries = plan_entries(
            client,
            args.source_version,
            products,
            args.python_index,
            args.overwrite,
            args.include_package_glob,
            args.exclude_package_glob,
        )
        print_plan(plan)
        if not plan.entries:
            raise RuntimeError(f"No {args.source_version} packages found")
        collisions = [e.dest_key for e in plan.entries if e.action is Action.COLLISION]
        if collisions:
            raise RuntimeError(
                "Destination packages were not promoted from this RC (use --overwrite to replace):\n  "
                + "\n  ".join(collisions)
            )
        check_disk_space(args.work_dir, plan.entries, args.max_concurrency)
        if not args.execute:
            plan.status = "dry_run"
        else:
            plan.status = "executing"
            # The plan is persisted before any upload, so a crash still leaves the pre-state.
            write_report(plan, report_path)
            try:
                promote_all(client, plan, args.work_dir, report_path)
            except OSError as exc:
                # Packages may already be uploaded, so this is a partial failure (exit 2), not a plan error (exit 1).
                plan.error = f"{type(exc).__name__}: {exc}"
                print(f"[ERROR] {plan.error}", file=sys.stderr)
            failed = plan.error or any(e.status == "failed" for e in plan.entries)
            plan.status = "partial_failure" if failed else "complete"
    except (ValueError, RuntimeError, BotoCoreError, ClientError) as exc:
        plan.status = "failed"
        plan.error = str(exc)
        raise
    finally:
        plan.completed_at = now_utc()
        write_final_report(plan, report_path)
        print(f"Report: {report_path}")
    print_result(plan)
    return plan


def write_final_report(plan: WheelPlan, report_path: Path) -> None:
    """Writes the last report; after an execute that failing is a partial failure (exit 2), as the uploads happened."""
    try:
        write_report(plan, report_path)
    except OSError as exc:
        if not (plan.execute and plan.status in ("complete", "partial_failure")):
            raise
        plan.status = "partial_failure"
        print(f"[ERROR] The report was not written: {exc}", file=sys.stderr)


def promote_all(client, plan: WheelPlan, work_dir: Path, report_path: Path) -> None:
    """Promotes every planned package in parallel, rewriting the report after each one."""
    todo = sum(e.action in (Action.PROMOTE, Action.OVERWRITE) for e in plan.entries)
    finished = 0

    def on_finished(entry: WheelEntry) -> None:
        nonlocal finished
        finished += 1
        name = entry.dest_key.rsplit("/", 1)[-1]
        if entry.status == "promoted":
            print(f"[OK] {finished}/{todo} {name}")
        else:
            print(f"[FAILED] {finished}/{todo} {name}: {entry.error}", file=sys.stderr)
        write_report(plan, report_path)

    # The repack unpacks into the system temporary directory, which is where --work-dir points.
    previous_tempdir = tempfile.tempdir
    tempfile.tempdir = str(work_dir)
    try:
        with thread_output() as output:
            run_entries(
                plan.entries,
                partial(
                    process_entry,
                    client=client,
                    transfer_config=TransferConfig(max_concurrency=UPLOAD_THREADS),
                    output=output,
                ),
                plan.max_concurrency,
                on_finished,
            )
    finally:
        tempfile.tempdir = previous_tempdir


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: returns 0 on success, 1 on plan/validation errors, 2 if some packages failed."""
    try:
        plan = run(argv)
    except (ValueError, RuntimeError, OSError, BotoCoreError, ClientError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 2 if plan.status == "partial_failure" else 0


if __name__ == "__main__":
    sys.exit(main())
