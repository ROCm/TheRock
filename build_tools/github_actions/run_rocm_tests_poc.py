#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run selected ROCm/rocm-tests tests against an installed TheRock tree.

Driver for the POC workflow in .github/workflows/test_rocm_tests_poc.yml.
Run it with the Python from the rocm-tests environment (the one with pytest
and rocm-tests' requirements installed). This module imports only the standard
library, pytest and github_actions_api.

The run always passes --mock-gpu, because the POC targets runners without a
GPU. At ROCm/rocm-tests b6388d0 the flag alone does not work in local mode:
remote_node_plugin detects GPUs in its pytest_configure before gpu_plugin
installs the mock detector, so the run exits with rc=3. EarlyMockGpuPlugin
installs the mock first. Remove it once rocm-tests fixes the ordering upstream.
"""

import argparse
import contextlib
from pathlib import Path
import sys

import pytest

from github_actions_api import gha_append_step_summary


class EarlyMockGpuPlugin:
    """Installs the mock GPU detector before rocm-tests' own plugins configure."""

    @pytest.hookimpl(tryfirst=True)
    def pytest_configure(self, config: pytest.Config) -> None:
        # Imported inside the hook: `framework` exists only in the rocm-tests
        # checkout, and this module is also imported by unit tests without it.
        from framework.gpu.detector import MockGpuDetector

        config._gpu_detector = MockGpuDetector()  # type: ignore[attr-defined]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rocm-tests-dir",
        type=Path,
        required=True,
        help="rocm-tests checkout. The run uses it as the working directory.",
    )
    parser.add_argument(
        "--rock-dir",
        type=Path,
        required=True,
        help="Installed TheRock/ROCm tree, passed to rocm-tests as --rock-dir.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Directory for the HTML, Markdown and JSON reports.",
    )
    parser.add_argument(
        "--test-paths",
        required=True,
        help="Comma-separated test paths relative to --rocm-tests-dir.",
    )
    parser.add_argument(
        "--marker",
        required=True,
        help='pytest -m expression, e.g. "hw.cpu_only and ci.nightly".',
    )
    parser.add_argument(
        "--rocm-tests-ref",
        default="unknown",
        help="rocm-tests commit, shown in the step summary only.",
    )
    parser.add_argument(
        "--rock-source",
        default="unknown",
        help="Where the ROCm install came from, shown in the step summary only.",
    )
    return parser.parse_args(argv)


def build_pytest_args(
    *,
    test_paths: list[str],
    rock_dir: Path,
    marker: str,
    results_dir: Path,
) -> list[str]:
    """Returns the pytest command-line arguments for the rocm-tests run."""
    return [
        *test_paths,
        f"--rock-dir={rock_dir}",
        "-m",
        marker,
        "--mock-gpu",
        "-p",
        "no:cacheprovider",
        "-v",
        "--tb=short",
        f"--html={results_dir / 'report.html'}",
        "--self-contained-html",
        "--md-report",
        "--md-report-verbose=1",
        "--md-report-color=never",
        "--md-report-flavor",
        "gfm",
        f"--md-report-output={results_dir / 'summary.md'}",
        "--json-report",
        f"--json-report-file={results_dir / 'report.json'}",
    ]


def publish_summary(
    *,
    results_dir: Path,
    rocm_tests_ref: str,
    rock_source: str,
    exit_code: int | None,
) -> None:
    """Appends the run result to the GitHub Actions job summary.

    `exit_code` is None when pytest raised before it returned.
    """
    lines = [
        "## rocm-tests POC",
        "",
        f"- rocm-tests ref: `{rocm_tests_ref}`",
        f"- ROCm source: {rock_source}",
        f"- pytest exit code: {exit_code if exit_code is not None else 'not returned'}",
        "",
    ]
    summary_md = results_dir / "summary.md"
    if summary_md.is_file():
        lines.append(summary_md.read_text(encoding="utf-8"))
    else:
        lines.append("_No summary.md produced (tests did not start)._")
    gha_append_step_summary("\n".join(lines))


def run_tests(
    *,
    rocm_tests_dir: Path,
    rock_dir: Path,
    results_dir: Path,
    test_paths: list[str],
    marker: str,
    rocm_tests_ref: str,
    rock_source: str,
) -> int:
    """Runs pytest in the rocm-tests checkout and returns its exit code.

    Publishes the job summary even when pytest raises.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    pytest_args = build_pytest_args(
        test_paths=test_paths,
        rock_dir=rock_dir,
        marker=marker,
        results_dir=results_dir,
    )
    exit_code: int | None = None
    # rocm-tests writes ./output relative to the working directory, so run from its checkout.
    with contextlib.chdir(rocm_tests_dir):
        try:
            exit_code = int(pytest.main(pytest_args, plugins=[EarlyMockGpuPlugin()]))
        finally:
            publish_summary(
                results_dir=results_dir,
                rocm_tests_ref=rocm_tests_ref,
                rock_source=rock_source,
                exit_code=exit_code,
            )
    return exit_code


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    rocm_tests_dir = args.rocm_tests_dir.resolve()
    if not rocm_tests_dir.is_dir():
        raise FileNotFoundError(f"rocm-tests checkout not found: {rocm_tests_dir}")

    return run_tests(
        rocm_tests_dir=rocm_tests_dir,
        rock_dir=args.rock_dir.resolve(),
        results_dir=args.results_dir.resolve(),
        test_paths=[p.strip() for p in args.test_paths.split(",") if p.strip()],
        marker=args.marker,
        rocm_tests_ref=args.rocm_tests_ref,
        rock_source=args.rock_source,
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
