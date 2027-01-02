#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Promote the Python packages of an RC (wheels and the rocm sdist) to a release, a few at a time.

Each package of the RC is downloaded from the RC bucket, repacked with the final version, uploaded
to the stable-staging bucket and deleted locally, so the disk needed depends on --max-concurrency,
not on the size of the release. The RC objects are left in place.

  s3://therock-repo-amd-rc-<product>/v5/rocm/<product>/<index>/<package>/
  -> s3://therock-repo-amd-stable-staging-<product>/ (same layout, promoted filename)

Without --execute, the command writes a local report but does not upload packages. After the first
failure, packages in flight finish and no new ones start.

RERUNS:
  Resume without --overwrite to skip packages already promoted from the same RC object.
  You can reuse --report=report.json. Each run preserves earlier reports and their rollback
  version IDs by choosing the first available name (report.json, report-1.json, report-2.json, ...).
  The command prints the actual report path. The same rule applies to timestamped defaults.

COLLISIONS:
  If an existing destination cannot be verified against the RC, the run stops before any uploads.
  Choose one of these options:
  - Use --overwrite to repack every selected package, including those already promoted from this RC.
    Without filters, this repacks the entire release.
  - Promote the rest first with --exclude-package-glob=<RC filename> for each collision. Then replace
    those exclusions with --include-package-glob=<RC filename> and add --overwrite to repack only
    the conflicting packages. Use the exact RC filenames, not the destination filenames.
  Preview each selection without --execute, then repeat with --execute.

Exit codes: 0 success, 1 plan/validation error (nothing uploaded), 2 some packages failed.

PREREQUISITES:
  - pip install -r ./build_tools/packaging/requirements.txt
  - AWS credentials configured. Dry run needs read and list access on the RC and stable-staging
    buckets and s3:GetBucketVersioning on stable-staging; --execute also needs write access on stable-staging.
  - Each staging bucket must have versioning enabled, even for a dry run.
  - If temporary space is limited, use --work-dir to select another directory or lower --max-concurrency.

TYPICAL USAGE:
  # Show what would be promoted for 10.2.0rc2 -> 10.2.0:
  python ./build_tools/packaging/promote_wheels.py --source-version=10.2.0rc2

  # Promote:
  python ./build_tools/packaging/promote_wheels.py --source-version=10.2.0rc2 --execute

  # Only the PyTorch packages, 4 at a time, with the temporary files on a bigger disk:
  python ./build_tools/packaging/promote_wheels.py --source-version=10.2.0rc2 --product=pytorch --max-concurrency=4 --work-dir=/mnt/scratch --execute

  # Only packages whose filename matches (repeatable; --exclude-package-glob works the same way and wins):
  python ./build_tools/packaging/promote_wheels.py --source-version=10.1.0rc3 --product=pytorch --include-package-glob='torch-2.15*' --execute

  # Preview repacking one previously promoted wheel:
  python ./build_tools/packaging/promote_wheels.py --source-version=10.0.0rc4 --include-package-glob='rocm_sdk_core-10.0.0rc4-py3-none-linux_x86_64.whl' --overwrite
"""

import argparse
import dataclasses
import enum
import json
import os
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from functools import partial
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from packaging.version import InvalidVersion, Version

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _therock_utils.python_package_paths import DEFAULT_INDEX, INDEX_NAMES
from wheel_promotion.plan import (
    BYTES_PER_GIB,
    PRODUCTS,
    Action,
    WheelEntry,
    WheelPlan,
    check_disk_space,
    now_utc,
    plan_entries,
    preflight,
)

FIRST_SUPPORTED_ROCM_MAJOR = 10
# 2, 4, 8 and 16 took 710, 433, 365 and 331 s on 40 packages (2.9 GiB); the gain flattens after 8.
DEFAULT_MAX_CONCURRENCY = 8
# S3 transfer threads inside each upload; a package is a few hundred MiB at most.
UPLOAD_THREADS = 4


class UsageParser(argparse.ArgumentParser):
    def error(self, message):
        # Exit 1 (not argparse's 2), since 2 means "some packages failed".
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def parse_source_version(version: str) -> str:
    """Returns the promoted version, e.g. 10.2.0rc2 -> 10.2.0."""
    try:
        parsed = Version(version)
    except InvalidVersion as exc:
        raise ValueError(f"Invalid version {version!r}: {exc}") from exc
    is_plain_rc = (
        parsed.pre is not None
        and parsed.pre[0] == "rc"
        and not (parsed.local or parsed.dev is not None or parsed.post is not None)
    )
    if not is_plain_rc:
        raise ValueError(f"{version!r} must be exactly X.Y.ZrcN, e.g. 10.2.0rc2")
    if parsed.major < FIRST_SUPPORTED_ROCM_MAJOR:
        raise ValueError(
            f"{version!r} is not supported; "
            f"only {FIRST_SUPPORTED_ROCM_MAJOR}.x and later"
        )
    return parsed.base_version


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
        help="Repack every selected package, including those already promoted from the same RC",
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
        help="Report path (default: wheel-promotion-report-<version>-<timestamp>.json). "
        "Reruns use the first free numbered filename (report-1.json, report-2.json, ...) "
        "instead of replacing an existing report.",
    )
    args = parser.parse_args(argv)
    if args.max_concurrency < 1:
        parser.error("--max-concurrency must be at least 1")
    if not args.work_dir.is_dir():
        parser.error(f"--work-dir is not a directory: {args.work_dir}")
    if not os.access(args.work_dir, os.W_OK):
        parser.error(f"--work-dir is not writable: {args.work_dir}")
    return args


def caller_name(session) -> str:
    """Role or user name only, never the full ARN."""
    arn = session.client("sts").get_caller_identity()["Arn"]
    resource = arn.split(":", 5)[-1]
    return "/".join(resource.split("/")[1:]) or resource


def reserve_report_path(path: Path) -> Path:
    """Claim one filename for all report updates in this run."""
    candidate = path
    number = 0
    while True:
        try:
            candidate.touch(exist_ok=False)
            return candidate
        except FileExistsError:
            if candidate.is_dir():
                raise IsADirectoryError(f"Report path is a directory: {candidate}")
            number += 1
            candidate = path.with_name(f"{path.stem}-{number}{path.suffix}")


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
    report_path = reserve_report_path(report_path)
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
        collisions = [
            f"  {Path(e.source.key).name} -> {e.dest_key}"
            for e in plan.entries
            if e.action is Action.COLLISION
        ]
        if collisions:
            raise RuntimeError(
                "Destination collisions (RC filename -> destination key). Nothing uploaded:\n"
                + "\n".join(collisions)
                + "\nTo repack all selected packages, use --overwrite (the entire release without filters).\n"
                "Or promote the rest first with --exclude-package-glob=<RC filename> for each collision.\n"
                "Then replace those exclusions with --include-package-glob=<RC filename> and add "
                "--overwrite to repack only the conflicting packages."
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
    except (ImportError, ValueError, RuntimeError, BotoCoreError, ClientError) as exc:
        plan.status = "failed"
        plan.error = str(exc)
        raise
    finally:
        plan.completed_at = now_utc()
        write_final_report(plan, report_path)
        print(f"Report: {report_path}")
    print_result(plan)
    return plan


def summarize(plan: WheelPlan) -> dict:
    """Counts and bytes by action, product and status, plus bytes promoted and run duration."""
    by_action = {}
    by_product = {product: {"packages": 0, "bytes": 0} for product in plan.products}
    for entry in plan.entries:
        for totals, name in (
            (by_action, entry.action.value),
            (by_product, entry.product),
        ):
            counts = totals.setdefault(name, {"packages": 0, "bytes": 0})
            counts["packages"] += 1
            counts["bytes"] += entry.source.size
    end = plan.completed_at or now_utc()
    return {
        "packages": len(plan.entries),
        "bytes": sum(e.source.size for e in plan.entries),
        "bytes_uploaded": sum(e.promoted_size or 0 for e in plan.entries),
        "by_action": by_action,
        "by_product": by_product,
        "by_status": Counter(entry.status for entry in plan.entries),
        "duration_seconds": round((end - plan.started_at).total_seconds(), 1),
    }


def print_plan(plan: WheelPlan) -> None:
    """Prints the totals per product and action, and every package that will not simply be promoted."""
    mode = "EXECUTE" if plan.execute else "DRY RUN"
    print(
        f"[{mode}] {plan.source_version} -> {plan.promoted_version} ({plan.index}): "
        f"s3://therock-repo-amd-rc-<product> -> s3://therock-repo-amd-stable-staging-<product>"
    )
    if plan.include_globs:
        print(f"  only packages matching: {', '.join(plan.include_globs)}")
    if plan.exclude_globs:
        print(f"  except packages matching: {', '.join(plan.exclude_globs)}")
    for entry in plan.entries:
        if entry.action is not Action.PROMOTE:
            print(f"  {entry.action.value:<14} {entry.dest_key}")
    summary = summarize(plan)
    for product, counts in summary["by_product"].items():
        count = counts["packages"]
        unit = "package" if count == 1 else "packages"
        print(f"  {product}: {count} {unit}, {counts['bytes'] / BYTES_PER_GIB:.2f} GiB")
    for action, counts in summary["by_action"].items():
        print(f"  {action}: {counts['packages']}")


def print_result(plan: WheelPlan) -> None:
    """Prints the one-line outcome of the run."""
    summary = summarize(plan)
    statuses = summary["by_status"]
    counts = ", ".join(
        f"{name} {statuses[name]}"
        for name in ("promoted", "skipped", "failed", "planned")
        if statuses.get(name)
    )
    print(
        f"{plan.status}: {counts} of {summary['packages']} packages "
        f"({summary['bytes_uploaded'] / BYTES_PER_GIB:.2f} GiB uploaded), {summary['duration_seconds']}s"
    )


def json_value(value):
    """JSON encoder fallback for datetimes and enums in the report."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, enum.Enum):
        return value.value
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_report(plan: WheelPlan, path: Path) -> None:
    """Writes the plan and results as JSON; called after every package and on failures, via a rename so it is never half written."""
    report = {**dataclasses.asdict(plan), "summary": summarize(plan)}
    # A fixed .partial name could itself be an earlier run's requested report path.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / "report.json"
        partial.write_text(json.dumps(report, indent=2, default=json_value) + "\n")
        partial.replace(path)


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
    # Dry runs don't need the wheel-rewrite tool or its dependencies.
    from wheel_promotion.process import process_entry, run_entries, thread_output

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
