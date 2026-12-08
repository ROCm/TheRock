#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Resolve a build run whose artifacts a test-only workflow can run against.

Test-only workflows (e.g. test_weekly.yml) build nothing, so they need an
``artifact_run_id`` naming an earlier run. Automatic stage reuse cannot supply
one: it is driven by a changed-file diff, and scheduled events have no prior
commit to diff against, so configure_multi_arch_ci.py hands them an empty git
context and every stage is marked rebuild.

This delegates to baseline_runs.select_baseline_run(), which applies the same
gates stage reuse uses: completed, recent, commit-compatible, healthy build
jobs, and artifacts still present in storage.

Requirements are a small explicit core set rather than everything the build
topology declares. BUILD_TOPOLOGY.toml is a superset of what CI publishes --
fmt, grpc, openmpi, spdlog, sysdeps-libmnl, sysdeps-libnl, composable-kernel,
hipdnn-samples, libhipcxx and the whole fortran-bindings stage are declared but
absent from every run -- so requiring a full stage never matches. The defaults
below are verified present on real multi_arch_ci.yml runs and are enough to
show the run published a usable SDK for the requested targets.

Outputs (via $GITHUB_OUTPUT): run_id, head_sha, html_url.
"""

import argparse
import logging
import os
from pathlib import Path
import sys

# Add build_tools to the path so sibling CI modules and _therock_utils import
# cleanly regardless of the current working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baseline_runs import RequiredArtifact, select_baseline_run
from github_actions_api import gha_query_recent_branch_commits, gha_set_output

logger = logging.getLogger(__name__)

# Target-neutral artifacts published under the "generic" family. Windows has no
# core-runtime artifact.
DEFAULT_GENERIC_ARTIFACTS = {
    "linux": "base,core-runtime,core-hip,amd-llvm",
    "windows": "base,core-hip,amd-llvm",
}

# Target-specific artifacts, required for "generic" and each concrete target.
# RCCL is Linux-only.
DEFAULT_TARGET_ARTIFACTS = {
    "linux": "blas,rand,fft,prim,sparse,solver,rccl",
    "windows": "blas,rand,fft,prim,sparse,solver",
}

GENERIC_FAMILY = "generic"


def _comma_list(raw: str) -> list[str]:
    return [value.strip() for value in raw.split(",") if value.strip()]


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--platform",
        required=True,
        choices=["linux", "windows"],
        help="Artifact platform to verify availability for.",
    )
    parser.add_argument(
        "--amdgpu-targets",
        required=True,
        help=(
            "Comma-separated concrete GPU targets the artifacts must cover "
            '(e.g. "gfx942"). Pass per_family_info.amdgpu_targets.'
        ),
    )
    parser.add_argument(
        "--generic-artifacts",
        default="",
        help=(
            "Comma-separated target-neutral artifacts to require. Defaults per "
            f"platform: {DEFAULT_GENERIC_ARTIFACTS}"
        ),
    )
    parser.add_argument(
        "--target-artifacts",
        default="",
        help=(
            "Comma-separated target-specific artifacts to require. Defaults per "
            f"platform: {DEFAULT_TARGET_ARTIFACTS}"
        ),
    )
    parser.add_argument(
        "--github-repository",
        default=os.environ.get("GITHUB_REPOSITORY", "ROCm/TheRock"),
        help="Repository in owner/repo format to search for candidate runs.",
    )
    parser.add_argument(
        "--workflow-name",
        default="multi_arch_ci.yml",
        help="Workflow filename whose runs produce the artifacts to test.",
    )
    parser.add_argument(
        "--branch",
        default="main",
        help="Branch whose runs are considered.",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=20,
        help="Maximum number of recent completed runs to inspect.",
    )
    parser.add_argument(
        "--max-age-hours",
        type=float,
        default=168.0,
        help="Reject runs older than this. Artifacts are garbage collected.",
    )
    parser.add_argument(
        "--commit-history",
        type=int,
        default=100,
        help="Recent branch commits fetched to establish baseline ancestry.",
    )
    parser.add_argument(
        "--required-job",
        action="append",
        dest="required_jobs",
        default=None,
        help=(
            "Job-name substring that must match only successful jobs. "
            "Repeatable. Defaults to the build-stage jobs for --platform; the "
            "default must stay platform-scoped, since an unrelated failure on "
            "the other platform says nothing about these artifacts."
        ),
    )
    parser.add_argument(
        "--build-variant-label",
        default="release",
        help="Build variant segment of the job names to match.",
    )
    parser.add_argument(
        "--current-commit-sha",
        default=os.environ.get("GITHUB_SHA", ""),
        help=(
            "Require the baseline commit to equal or precede this one. Test "
            "scripts come from the checked-out ref, so artifacts built from a "
            "divergent commit are not safe to test. Empty disables the check."
        ),
    )
    return parser.parse_args(argv)


def build_required_artifacts(args: argparse.Namespace) -> list[RequiredArtifact]:
    """Expand the configured artifact names into artifact/family pairs."""
    targets = _comma_list(args.amdgpu_targets)
    if not targets:
        raise ValueError("--amdgpu-targets must name at least one target")

    generic_artifacts = (
        args.generic_artifacts or DEFAULT_GENERIC_ARTIFACTS[args.platform]
    )
    target_artifacts = args.target_artifacts or DEFAULT_TARGET_ARTIFACTS[args.platform]

    required = [
        RequiredArtifact(name=name, target_family=GENERIC_FAMILY)
        for name in _comma_list(generic_artifacts)
    ]
    for name in _comma_list(target_artifacts):
        for family in (GENERIC_FAMILY, *targets):
            required.append(RequiredArtifact(name=name, target_family=family))

    if not required:
        raise ValueError("No artifacts requested; refusing to accept any run")
    return required


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_arguments(argv)

    required_artifacts = build_required_artifacts(args)
    logger.info(
        "Requiring %d artifact/family pairs on %s for targets %s",
        len(required_artifacts),
        args.platform,
        args.amdgpu_targets,
    )

    ordered_commit_shas = None
    current_commit_sha = args.current_commit_sha.strip() or None
    if current_commit_sha:
        ordered_commit_shas = gha_query_recent_branch_commits(
            args.github_repository,
            args.branch,
            args.commit_history,
        )

    platform_label = "Windows" if args.platform == "windows" else "Linux"
    required_jobs = args.required_jobs or [
        f"{platform_label}::{args.build_variant_label} / Build Multi-Arch Stages"
    ]

    baseline = select_baseline_run(
        required_artifacts=required_artifacts,
        required_successful_job_name_substrings=required_jobs,
        github_repository=args.github_repository,
        workflow_name=args.workflow_name,
        branch=args.branch,
        platform=args.platform,
        max_runs=args.max_runs,
        max_age_hours=args.max_age_hours,
        current_commit_sha=current_commit_sha,
        ordered_commit_shas=ordered_commit_shas,
    )

    if baseline is None:
        logger.error(
            "No %s run on %s in the last %s hours has the %s artifacts for %s.",
            args.workflow_name,
            args.branch,
            args.max_age_hours,
            args.platform,
            args.amdgpu_targets,
        )
        return 1

    logger.info("Selected run %s (%s)", baseline.run_id, baseline.html_url)
    gha_set_output(
        {
            "run_id": baseline.run_id,
            "head_sha": baseline.head_sha,
            "html_url": baseline.html_url,
        }
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
