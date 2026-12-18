#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Launch ROCm/rocm-tests smoke tests against an installed ROCm prefix.

Creates an isolated venv for rocm-tests' dependencies, runs pytest from the
rocm-tests checkout against ``--rock-dir``, and appends the Markdown report to
``GITHUB_STEP_SUMMARY``.
"""

import argparse
from pathlib import Path
import subprocess
import sys

from github_actions_api import gha_append_step_summary


def build_pytest_cmd(
    *,
    venv_python: Path,
    test_paths: list[str],
    rock_dir: Path,
    marker: str,
    summary_md: Path,
) -> list[str]:
    """Returns the pytest command line for the rocm-tests run."""
    return [
        str(venv_python),
        "-m",
        "pytest",
        *test_paths,
        f"--rock-dir={rock_dir}",
        "-m",
        marker,
        "-p",
        "no:cacheprovider",
        "-v",
        "--tb=short",
        "--md-report",
        "--md-report-verbose=1",
        "--md-report-color=never",
        "--md-report-flavor",
        "gfm",
        f"--md-report-output={summary_md}",
    ]


def publish_summary(
    *,
    summary_md: Path,
    rocm_tests_ref: str,
    rock_source: str,
    exit_code: int | None,
) -> None:
    """Appends the run result to the GitHub Actions job summary."""
    lines = [
        "## rocm-tests smoke",
        "",
        f"- rocm-tests ref: `{rocm_tests_ref}`",
        f"- ROCm source: {rock_source}",
        f"- pytest exit code: {exit_code if exit_code is not None else 'not returned'}",
        "",
    ]
    if summary_md.is_file():
        lines.append(summary_md.read_text(encoding="utf-8"))
    else:
        lines.append("_No summary.md produced (tests did not start)._")
    gha_append_step_summary("\n".join(lines))


def run_smoke(
    *,
    rocm_tests_dir: Path,
    rock_dir: Path,
    venv_dir: Path,
    results_dir: Path,
    test_paths: list[str],
    marker: str,
    rocm_tests_ref: str,
    rock_source: str,
) -> int:
    """Sets up the rocm-tests venv, runs pytest, and publishes the summary."""
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_md = results_dir / "summary.md"

    subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
    venv_python = venv_dir / "bin" / "python"
    subprocess.run(
        [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "--quiet",
            "-r",
            str(rocm_tests_dir / "requirements.txt"),
        ],
        check=True,
    )

    cmd = build_pytest_cmd(
        venv_python=venv_python,
        test_paths=test_paths,
        rock_dir=rock_dir,
        marker=marker,
        summary_md=summary_md,
    )
    exit_code: int | None = None
    try:
        exit_code = subprocess.run(cmd, cwd=rocm_tests_dir, check=False).returncode
    finally:
        publish_summary(
            summary_md=summary_md,
            rocm_tests_ref=rocm_tests_ref,
            rock_source=rock_source,
            exit_code=exit_code,
        )
    return exit_code


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rocm-tests-dir", type=Path, required=True)
    parser.add_argument("--rock-dir", type=Path, required=True)
    parser.add_argument("--venv-dir", type=Path, default=Path("/tmp/rocm-tests-venv"))
    parser.add_argument(
        "--results-dir", type=Path, default=Path("/tmp/rocm-tests-results")
    )
    parser.add_argument("--test-paths", required=True)
    parser.add_argument("--marker", required=True)
    parser.add_argument("--rocm-tests-ref", default="unknown")
    parser.add_argument("--rock-source", default="unknown")
    args = parser.parse_args(argv)

    rocm_tests_dir = args.rocm_tests_dir.resolve()
    if not rocm_tests_dir.is_dir():
        raise FileNotFoundError(f"rocm-tests checkout not found: {rocm_tests_dir}")

    rock_dir = args.rock_dir.resolve()
    if not rock_dir.is_dir():
        raise FileNotFoundError(f"ROCm install directory not found: {rock_dir}")

    test_paths = [p.strip() for p in args.test_paths.split(",") if p.strip()]
    if not test_paths:
        raise ValueError("--test-paths must contain at least one non-empty path")

    return run_smoke(
        rocm_tests_dir=rocm_tests_dir,
        rock_dir=rock_dir,
        venv_dir=args.venv_dir.resolve(),
        results_dir=args.results_dir.resolve(),
        test_paths=test_paths,
        marker=args.marker,
        rocm_tests_ref=args.rocm_tests_ref,
        rock_source=args.rock_source,
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
