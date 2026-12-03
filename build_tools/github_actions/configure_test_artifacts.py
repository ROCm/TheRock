#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Configure artifact tests using the generator from a selected source checkout.

The workflow supplies this helper separately from the source checkout so it can
validate requests against older generators. Other generator inputs, including
GITHUB_OUTPUT and CI_CONFIG_PATH, are inherited from the environment.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def select_test_platform(gpu_runner: str, cpu_runner: str) -> str:
    """Prefer Windows on either runner; only the GPU runner selects WSL."""
    gpu_runner = gpu_runner.lower()
    cpu_runner = cpu_runner.lower()
    if "windows" in gpu_runner or "windows" in cpu_runner:
        return "windows"
    if "wsl" in gpu_runner:
        return "wsl"
    return "linux"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Source checkout containing the test configuration generator.",
    )
    parser.add_argument(
        "--test-scope",
        choices=("all", "family", "generic"),
        default="all",
        help="Select all tests, per-family tests, or CPU tests of generic artifacts.",
    )
    parser.add_argument("--test-runs-on", default="", help="GPU test runner label.")
    parser.add_argument("--test-runs-on-cpu", default="", help="CPU test runner label.")
    parser.add_argument(
        "--sanity-check-only-for-family",
        type=str.lower,
        choices=("true", "false"),
        default="false",
        help="Whether the workflow will run only the family's sanity check.",
    )
    args = parser.parse_args(argv)
    if args.test_scope == "generic" and args.sanity_check_only_for_family == "true":
        parser.error(
            "test_scope=generic cannot be combined with sanity_check_only_for_family."
        )

    source_dir = args.source_dir.resolve()
    generator_path = (
        source_dir / "build_tools/github_actions/fetch_test_configurations.py"
    )
    if not generator_path.is_file():
        parser.error(f"Test configuration generator not found: {generator_path}")
    generator = [sys.executable, str(generator_path)]
    generator_env = {
        **os.environ,
        "TEST_RUNS_ON": args.test_runs_on,
        "TEST_RUNS_ON_CPU": args.test_runs_on_cpu,
    }
    generator_args = [
        "--platform",
        select_test_platform(args.test_runs_on, args.test_runs_on_cpu),
    ]
    if args.test_scope != "all":
        # Legacy generators silently ignore unrecognized arguments. Check their
        # CLI before requesting a scope that would otherwise run the wrong tests.
        help_result = subprocess.run(
            [*generator, "--help"],
            cwd=source_dir,
            env=generator_env,
            stdout=subprocess.PIPE,
            text=True,
        )
        if help_result.returncode:
            print(help_result.stdout, end="", file=sys.stderr)
            return help_result.returncode
        if "--test-scope" not in help_result.stdout:
            parser.error(
                f"The selected TheRock ref does not support test_scope={args.test_scope!r}. "
                "Use all or a newer ref."
            )
        generator_args.extend(["--test-scope", args.test_scope])
    return subprocess.run(
        [*generator, *generator_args], cwd=source_dir, env=generator_env
    ).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
