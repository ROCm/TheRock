#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Resolve a workflow run that can supply build artifacts to a test-only workflow.

Workflows that only run tests (e.g. test_weekly.yml) have no artifacts of their
own, so they need an ``artifact_run_id`` pointing at an earlier build run. This
scans recent completed runs of a workflow on a branch, newest first, and emits
the first one whose build jobs completed successfully.

Only the GitHub API is used; artifact presence is not checked here. A run whose
build jobs are healthy but whose artifacts have since expired will fail later,
in the artifact fetch step of the test job.

Outputs (via $GITHUB_OUTPUT): run_id, head_sha, html_url.
"""

import argparse
import logging
import os
import sys

from baseline_runs import (
    query_completed_workflow_runs,
    query_jobs_for_workflow_run,
    validate_required_jobs_successful,
    validate_run_recency,
)
from github_actions_api import gha_set_output

logger = logging.getLogger(__name__)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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
        help=(
            "Reject candidate runs older than this. Artifacts are garbage "
            "collected, so testing a very old run is rarely useful."
        ),
    )
    parser.add_argument(
        "--required-job",
        action="append",
        dest="required_jobs",
        default=None,
        help=(
            "Job-name substring that must match at least one successful job in "
            "the candidate run. Repeatable. Defaults to 'Build Multi-Arch Stages'."
        ),
    )
    return parser.parse_args(argv)


def resolve_artifact_run_id(args: argparse.Namespace) -> dict[str, str] | None:
    """Return the newest candidate run with healthy build jobs, or None."""
    required_jobs = args.required_jobs or ["Build Multi-Arch Stages"]

    candidates = query_completed_workflow_runs(
        github_repository=args.github_repository,
        workflow_name=args.workflow_name,
        branch=args.branch,
        max_runs=args.max_runs,
    )
    logger.info(
        "Inspecting %d completed runs of %s on %s",
        len(candidates),
        args.workflow_name,
        args.branch,
    )

    for workflow_run in candidates:
        run_id = str(workflow_run["id"])

        recency = validate_run_recency(
            workflow_run=workflow_run,
            max_age_hours=args.max_age_hours,
        )
        if not recency.is_valid:
            logger.info(
                "Skipping run %s: age_hours=%s exceeds max_age_hours=%s",
                run_id,
                recency.age_hours,
                recency.max_age_hours,
            )
            continue

        workflow_jobs = query_jobs_for_workflow_run(
            workflow_run, args.github_repository
        )
        job_health = validate_required_jobs_successful(
            workflow_jobs=workflow_jobs,
            required_name_substrings=required_jobs,
        )
        if not job_health.is_valid:
            logger.info(
                "Skipping run %s: build jobs not healthy (failed=%s, missing=%s)",
                run_id,
                job_health.failed_job_names,
                job_health.missing_name_substrings,
            )
            continue

        logger.info("Selected run %s", run_id)
        return {
            "run_id": run_id,
            "head_sha": workflow_run.get("head_sha", ""),
            "html_url": workflow_run.get("html_url", ""),
        }

    return None


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_arguments(argv)

    resolved = resolve_artifact_run_id(args)
    if resolved is None:
        logger.error(
            "No %s run on %s within the last %s hours has healthy build jobs.",
            args.workflow_name,
            args.branch,
            args.max_age_hours,
        )
        return 1

    gha_set_output(resolved)
    return 0


if __name__ == "__main__":
    sys.exit(main())
