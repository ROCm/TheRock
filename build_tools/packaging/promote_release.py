#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

r"""Promote everything of an RC (tarballs and Python packages) to stable-staging with one version number.

Runs promote_tarballs_s3.py and promote_wheels.py, which are independent of each other and have their own
help and safety checks:

  1. Dry run of both, so a problem in either one is found before anything is written.
  2. With --execute: copy the tarballs and promote the Python packages. A failure in one does not stop the other.

Nothing is written without --execute. Rerunning the same command after a failure resumes: whatever
was already promoted from the same RC objects is skipped. One report per step is written to --report-dir.

Exit codes: 0 success, 1 plan/validation error (nothing written by the step that failed), 2 some objects failed.

PREREQUISITES: see promote_tarballs_s3.py and promote_wheels.py (both need boto3 and AWS credentials).

TYPICAL USAGE:
  # Show what would be promoted for 10.2.0rc2 -> 10.2.0:
  python ./build_tools/packaging/promote_release.py --source-version=10.2.0rc2

  # Promote:
  python ./build_tools/packaging/promote_release.py --source-version=10.2.0rc2 --execute

  # Filter by filename: each glob goes to one step, can be repeated, and an exclude wins over an include.
  # Only the wheels of torch, and every tarball except the ones for gfx90X:
  python ./build_tools/packaging/promote_release.py --source-version=10.2.0rc2 \
    --wheel-include-glob='torch*' \
    --tarball-exclude-glob='*gfx90X*' \
    --execute

  # Tune the transfers: tarballs are copied inside S3 (no disk used), so they take many more parallel
  # copies (default 128); wheels are downloaded, repacked and uploaded, so --work-dir needs 4x the sum of
  # the largest packages in flight free (default 8 in flight, in the system temporary directory; about
  # 22 GiB for 10.1 at 8, about 15 GiB at 4):
  python ./build_tools/packaging/promote_release.py --source-version=10.2.0rc2 \
    --tarball-max-concurrency=64 \
    --wheel-max-concurrency=4 \
    --work-dir=/mnt/scratch \
    --execute
"""

import argparse
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from botocore.exceptions import BotoCoreError, ClientError
except ImportError:
    print("[ERROR]: boto3 not installed. Please run:")
    print("  pip install -r ./build_tools/packaging/requirements.txt")
    sys.exit(1)

import promote_tarballs_s3
import promote_wheels
from promotion_common import UsageParser, now_utc


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses CLI arguments; usage errors exit 1 (see UsageParser)."""
    parser = UsageParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source-version",
        required=True,
        help="RC version to promote, X.Y.ZrcN (e.g. 10.2.0rc2); promoted as X.Y.Z",
    )
    parser.add_argument(
        "--execute", action="store_true", help="Promote (default: dry run)"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace destination objects that were not promoted from this RC (versioning keeps the old ones)",
    )
    for kind, script, flag_kind in (
        ("tarball", "promote_tarballs_s3.py", "tarball"),
        ("wheel", "promote_wheels.py", "package"),
    ):
        parser.add_argument(
            f"--{kind}-max-concurrency",
            type=int,
            help=f"Passed to {script} as --max-concurrency (default: its default)",
        )
        parser.add_argument(
            f"--{kind}-include-glob",
            action="append",
            default=[],
            help=f"Passed to {script} as --include-{flag_kind}-glob: only {kind}s whose filename matches; repeatable",
        )
        parser.add_argument(
            f"--{kind}-exclude-glob",
            action="append",
            default=[],
            help=f"Passed to {script} as --exclude-{flag_kind}-glob: skip {kind}s whose filename matches, wins over include; repeatable",
        )
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="Passed to promote_wheels.py as --work-dir; needs 4x the sum of the largest packages in flight free, e.g. about 22 GiB for 10.1 at 8 in flight (default: the system temporary directory)",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("."),
        help="Directory for the reports (default: the current directory)",
    )
    args = parser.parse_args(argv)
    if not args.report_dir.is_dir():
        parser.error(f"--report-dir is not a directory: {args.report_dir}")
    return args


def step_arguments(
    args: argparse.Namespace, started_at: datetime, execute: bool
) -> tuple[list[str], list[str]]:
    """Returns the argv of the tarball step and of the wheel step, e.g. (["--source-version=10.2.0rc2", ...], [...])."""
    phase = "execute" if execute else "dry-run"
    stamp = f"{args.source_version}-{started_at:%Y%m%dT%H%M%SZ}-{phase}"
    common = [f"--source-version={args.source_version}"]
    if execute:
        common.append("--execute")
    if args.overwrite:
        common.append("--overwrite")
    tarballs = common + [f"--report={args.report_dir / f'tarballs-{stamp}.json'}"]
    wheels = common + [f"--report={args.report_dir / f'wheels-{stamp}.json'}"]
    if args.tarball_max_concurrency is not None:
        tarballs.append(f"--max-concurrency={args.tarball_max_concurrency}")
    if args.wheel_max_concurrency is not None:
        wheels.append(f"--max-concurrency={args.wheel_max_concurrency}")
    tarballs += [f"--include-tarball-glob={g}" for g in args.tarball_include_glob]
    tarballs += [f"--exclude-tarball-glob={g}" for g in args.tarball_exclude_glob]
    wheels += [f"--include-package-glob={g}" for g in args.wheel_include_glob]
    wheels += [f"--exclude-package-glob={g}" for g in args.wheel_exclude_glob]
    if args.work_dir is not None:
        wheels.append(f"--work-dir={args.work_dir}")
    return tarballs, wheels


def run_step(name: str, run, argv: list[str]) -> int:
    """Runs one step; returns 0 on success, 1 on a plan/validation error, 2 if some objects failed."""
    print(f"\n=== {name} ===")
    try:
        plan = run(argv)
    except (ValueError, RuntimeError, OSError, BotoCoreError, ClientError) as exc:
        print(f"[ERROR] {name}: {exc}", file=sys.stderr)
        return 1
    return 2 if plan.status == "partial_failure" else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Dry-runs both steps, then with --execute runs both for real; returns the worst exit code."""
    args = parse_arguments(argv)
    started_at = now_utc()
    for execute in (False, True) if args.execute else (False,):
        phase = "execute" if execute else "dry run"
        tarball_argv, wheel_argv = step_arguments(args, started_at, execute)
        # The steps do not depend on each other, so both run even if the first one fails.
        codes = {
            name: run_step(f"{name} ({phase})", step, step_argv)
            for name, step, step_argv in (
                ("tarballs", promote_tarballs_s3.run, tarball_argv),
                ("wheels", promote_wheels.run, wheel_argv),
            )
        }
        if any(codes.values()):
            failed = ", ".join(name for name, code in codes.items() if code)
            print(f"[ERROR] {phase} failed for: {failed}", file=sys.stderr)
            if not execute:
                print("Nothing was written; --execute was not started", file=sys.stderr)
            return max(codes.values())
    return 0


if __name__ == "__main__":
    sys.exit(main())
