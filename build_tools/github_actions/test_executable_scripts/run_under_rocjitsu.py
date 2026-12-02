#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run a component's test script on a GPU emulated by rocjitsu.

rj test jobs (platform "rocjitsu" in fetch_test_configurations.py) wrap each
component's test script with this. The rocjitsu launcher, in daemon mode, makes
the script and every process it starts (ctest, test executables) see one
emulated GPU, as configured by a file in share/rocjitsu/configs.

Emulated device memory lives in host RAM, and a test process does not give it
back until it exits. With --batches N, the job's shard runs as N consecutive
sub-shards, each with a fresh emulator and test process: shard k of T becomes
sub-shards k, k+T, ..., k+(N-1)T of N*T, passed to the script through
SHARD_INDEX and TOTAL_SHARDS. Every batch runs; the exit status is nonzero if
any batch failed.

Tests take many times longer on the emulator than on a GPU. --timeout-multiplier
is exported as ROCM_TEST_TIMEOUT_MULTIPLIER, which test runners and tests use to
stretch their timeouts by that factor.

--time-budget-minutes bounds the whole shard, so one slow batch cannot use up the
job's step timeout and leave later batches unrun and unreported. Each batch may
use the budget that remains, less a reserve for every batch after it: up to
BATCH_RESERVE_SECONDS each, and never more than half the budget in total. A batch
that runs out of time is killed with its emulator and reported as timed out; a
batch with no time left is reported as not run.

Environment: THEROCK_BIN_DIR (default build/bin), OUTPUT_ARTIFACTS_DIR (default
build), SHARD_INDEX and TOTAL_SHARDS (1-based, default 1).

Example:
    python run_under_rocjitsu.py --config gfx1250_mi455x.json --batches 40 \\
        --timeout-multiplier 20 --time-budget-minutes 175 \\
        --script "python build_tools/github_actions/test_executable_scripts/test_runner.py"
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

# Most time held back for each batch still waiting when a batch starts.
BATCH_RESERVE_SECONDS = 60


def batch_reserve_seconds(budget_seconds: float, batches: int) -> float:
    """Reserve per waiting batch: BATCH_RESERVE_SECONDS, capped at half the budget."""
    return min(BATCH_RESERVE_SECONDS, budget_seconds / (2 * batches))


def batch_time_limit(
    remaining_seconds: float, batches_after: int, reserve_seconds: float
) -> float:
    """Seconds the next batch may run, leaving a reserve for each later batch."""
    return remaining_seconds - batches_after * reserve_seconds


def sub_shards(
    shard_index: int, total_shards: int, batches: int
) -> list[tuple[int, int]]:
    """The (SHARD_INDEX, TOTAL_SHARDS) pair of each batch of a 1-based shard."""
    return [
        (shard_index + total_shards * batch, total_shards * batches)
        for batch in range(batches)
    ]


def emulator_env(base: dict[str, str], timeout_multiplier: int = 1) -> dict[str, str]:
    """The environment for a process that runs on the emulated GPU.

    HSA_ENABLE_DXG_DETECTION=0 keeps the runtime off the WSL /dev/dxg path,
    which would bypass the emulator's /dev/kfd interposer. HSA_HOTSWAP_ENABLE is
    removed so the HSA hotswap tool never rewrites code objects: rj tests run
    them as built.
    """
    env = dict(base)
    env.pop("HSA_HOTSWAP_ENABLE", None)
    env["HSA_ENABLE_DXG_DETECTION"] = "0"
    env["ROCM_TEST_TIMEOUT_MULTIPLIER"] = str(timeout_multiplier)
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a test script on a GPU emulated by rocjitsu."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="rocjitsu config: a file name in share/rocjitsu/configs, or a path",
    )
    parser.add_argument(
        "--batches",
        type=int,
        default=1,
        help="Run the shard as this many consecutive sub-shards (default: 1)",
    )
    parser.add_argument(
        "--timeout-multiplier",
        type=int,
        default=1,
        help="Export as ROCM_TEST_TIMEOUT_MULTIPLIER, the factor tests stretch "
        "their timeouts by (default: 1)",
    )
    parser.add_argument(
        "--time-budget-minutes",
        type=float,
        default=None,
        help="Time budget for all batches together (default: no limit)",
    )
    parser.add_argument(
        "--script",
        required=True,
        help="Shell program to run (with bash -c) on the emulated GPU",
    )
    args = parser.parse_args(argv)
    if args.batches < 1:
        parser.error("--batches must be at least 1")
    if args.timeout_multiplier < 1:
        parser.error("--timeout-multiplier must be at least 1")
    if args.time_budget_minutes is not None and args.time_budget_minutes <= 0:
        parser.error("--time-budget-minutes must be positive")

    bin_dir = Path(os.environ.get("THEROCK_BIN_DIR", "build/bin"))
    artifacts_dir = Path(os.environ.get("OUTPUT_ARTIFACTS_DIR", "build"))
    config = Path(args.config)
    if not config.is_absolute():
        config = artifacts_dir / "share" / "rocjitsu" / "configs" / config
    launcher = bin_dir / "rocjitsu"
    for path in (launcher, config):
        if not path.exists():
            print(f"error: {path} not found", file=sys.stderr)
            return 1

    shard_index = int(os.environ.get("SHARD_INDEX") or 1)
    total_shards = int(os.environ.get("TOTAL_SHARDS") or 1)
    command = [
        str(launcher),
        "--daemon",
        "--config",
        str(config),
        "--",
        "bash",
        "-c",
        args.script,
    ]

    batches = sub_shards(shard_index, total_shards, args.batches)
    deadline = reserve = None
    if args.time_budget_minutes is not None:
        budget = args.time_budget_minutes * 60
        deadline = time.monotonic() + budget
        reserve = batch_reserve_seconds(budget, len(batches))
    failed, timed_out, not_run = [], [], []
    for number, (index, total) in enumerate(batches, start=1):
        label = f"rj batch {number} (shard {index} of {total})"
        limit = None
        if deadline is not None:
            limit = batch_time_limit(
                deadline - time.monotonic(), len(batches) - number, reserve
            )
            if limit <= 0:
                print(f"error: {label} not run: time budget used up", flush=True)
                not_run.append(number)
                continue

        env = emulator_env(dict(os.environ), args.timeout_multiplier)
        env["SHARD_INDEX"] = str(index)
        env["TOTAL_SHARDS"] = str(total)
        print(
            f"::group::rj batch {number}/{len(batches)}: shard {index} of {total}",
            flush=True,
        )
        # Its own session, so a timeout kills the launcher, the emulator daemon,
        # and the tests together.
        process = subprocess.Popen(command, env=env, start_new_session=True)
        try:
            returncode = process.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            returncode = None
        print("::endgroup::", flush=True)
        if returncode is None:
            print(f"error: {label} timed out after {limit:.0f} s", flush=True)
            timed_out.append(number)
        elif returncode != 0:
            print(f"error: {label} exited with {returncode}", flush=True)
            failed.append(number)

    problems = [
        (failed, "failed"),
        (timed_out, "timed out"),
        (not_run, "not run: time budget used up"),
    ]
    for numbers, reason in problems:
        if numbers:
            print(
                f"error: {len(numbers)} of {len(batches)} rj batches {reason}: "
                f"{numbers}",
                flush=True,
            )
    return 1 if failed or timed_out or not_run else 0


if __name__ == "__main__":
    sys.exit(main())
