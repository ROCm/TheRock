#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run a component's test script on a GPU emulated by rocjitsu.

Emulated "<component> (rocjitsu)" jobs in fetch_test_configurations.py wrap each
component's test script with this. The rocjitsu launcher, in daemon mode, makes
the script and every process it starts (ctest, test executables) see one
emulated GPU, as configured by a file in share/rocjitsu/configs.

Emulated device memory lives in host RAM, and a test process does not give it
back until it exits. With --batches N, the job's shard runs as N consecutive
sub-shards, each with a fresh emulator and test process: shard k of T becomes
sub-shards k, k+T, ..., k+(N-1)T of N*T, passed to the script through
SHARD_INDEX and TOTAL_SHARDS. Every batch runs; the exit status is nonzero if
any batch failed.

Each batch's output is captured and printed whole when it ends. An empty gtest
shard exits 0, so a filter that matches nothing would otherwise pass: the shard
fails if the batches' gtest summaries add up to 0 tests. A script that prints no
gtest summary gets a warning instead.

One emulator keeps only a few host cores busy most of the time, so --parallel N
runs up to N batches at once, each with its own emulator. At the end, the
container's CPU use (from its cgroup) is reported, to show how busy the runner
was.

Tests take many times longer on the emulator than on a GPU. --timeout-multiplier
is exported as ROCM_TEST_TIMEOUT_MULTIPLIER, which test runners and tests use to
stretch their timeouts by that factor.

--time-budget-minutes bounds the whole shard, so one slow batch cannot use up the
job's step timeout and leave later batches unrun and unreported. Each batch may
use the budget that remains, less a reserve for every wave of --parallel batches
still waiting after it: up to
BATCH_RESERVE_SECONDS each, and never more than half the budget in total. A batch
that runs out of time is killed with its emulator and reported as timed out; a
batch with no time left is reported as not run. SIGINT or SIGTERM (a cancelled
or timed-out step) kills the running batch's emulator and tests too.

Environment: THEROCK_BIN_DIR (default build/bin in the TheRock checkout this
script is in; the configs are under its parent's share/rocjitsu/configs),
SHARD_INDEX and TOTAL_SHARDS (1-based, default 1).

Example:
    python run_under_rocjitsu.py --config gfx1250_mi455x.json --batches 40 \\
        --timeout-multiplier 20 --time-budget-minutes 175 \\
        --script "python build_tools/github_actions/test_executable_scripts/test_runner.py"
"""

import argparse
import dataclasses
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import IO

THEROCK_DIR = Path(__file__).resolve().parents[3]

# gtest's end-of-run summary, e.g. "[==========] 10 tests from 3 test suites ran."
# ctest -V prefixes it with the ctest test number.
GTEST_SUMMARY_RE = re.compile(
    rb"\[==========\] (\d+) tests? from \d+ test (?:suites?|cases?) ran"
)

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
    removed so the HSA hotswap tool never rewrites code objects: emulated tests run
    them as built.
    """
    env = dict(base)
    env.pop("HSA_HOTSWAP_ENABLE", None)
    env["HSA_ENABLE_DXG_DETECTION"] = "0"
    env["ROCM_TEST_TIMEOUT_MULTIPLIER"] = str(timeout_multiplier)
    return env


def gtest_tests_run(output: bytes) -> int | None:
    """Tests run according to gtest's summaries in output, or None if it has none."""
    counts = [int(n) for n in GTEST_SUMMARY_RE.findall(output)]
    return sum(counts) if counts else None


def kill_session(process: subprocess.Popen) -> None:
    """Kill a batch's whole session: launcher, emulator daemon, and tests."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # The session already exited.


def cgroup_cpu_seconds() -> float | None:
    """CPU time used so far by this container's cgroup, if the host exposes it."""
    try:
        for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines():
            key, value = line.split()
            if key == "usage_usec":
                return int(value) / 1e6
    except (OSError, ValueError):
        pass
    return None


def host_cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


@dataclasses.dataclass
class Batch:
    number: int
    label: str
    process: subprocess.Popen
    started: float
    kill_at: float | None
    log: IO[bytes]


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
        "--parallel",
        type=int,
        default=1,
        help="Run up to this many batches at once, each with its own emulator "
        "(default: 1)",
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
    if args.parallel < 1:
        parser.error("--parallel must be at least 1")
    if args.timeout_multiplier < 1:
        parser.error("--timeout-multiplier must be at least 1")
    if args.time_budget_minutes is not None and args.time_budget_minutes <= 0:
        parser.error("--time-budget-minutes must be positive")

    bin_dir = Path(os.environ.get("THEROCK_BIN_DIR", THEROCK_DIR / "build" / "bin"))
    config = Path(args.config)
    if not config.is_absolute():
        # Same location print_driver_gpu_info.py --rocjitsu-config uses.
        config = bin_dir.parent / "share" / "rocjitsu" / "configs" / config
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
    waves = math.ceil(len(batches) / args.parallel)
    start = time.monotonic()
    start_cpu = cgroup_cpu_seconds()
    deadline = reserve = None
    if args.time_budget_minutes is not None:
        budget = args.time_budget_minutes * 60
        deadline = start + budget
        reserve = batch_reserve_seconds(budget, waves)

    pending = list(enumerate(batches, start=1))
    running: list[Batch] = []
    tests_run: list[int] = []

    def on_terminate(signum, _frame):
        for batch in running:
            kill_session(batch.process)
        sys.exit(128 + signum)

    def start_batch(number: int, index: int, total: int) -> None:
        label = f"rocjitsu batch {number} (shard {index} of {total})"
        kill_at = None
        if deadline is not None:
            # Leave a reserve for each wave of batches still waiting after this one.
            waves_after = math.ceil(len(pending) / args.parallel)
            limit = batch_time_limit(deadline - time.monotonic(), waves_after, reserve)
            if limit <= 0:
                print(f"error: {label} not run: time budget used up", flush=True)
                not_run.append(number)
                return
            kill_at = time.monotonic() + limit
        env = emulator_env(dict(os.environ), args.timeout_multiplier)
        env["SHARD_INDEX"] = str(index)
        env["TOTAL_SHARDS"] = str(total)
        header = (
            f"::group::rocjitsu batch {number}/{len(batches)}: shard {index} of {total}"
        )
        log = tempfile.TemporaryFile()
        log.write(f"{header}\n".encode())
        log.flush()
        process = subprocess.Popen(
            command,
            env=env,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        running.append(Batch(number, label, process, time.monotonic(), kill_at, log))

    def finish_batch(batch: Batch, returncode: int | None) -> None:
        running.remove(batch)
        elapsed = time.monotonic() - batch.started
        batch.log.seek(0)
        output = batch.log.read()
        batch.log.close()
        sys.stdout.write(output.decode(errors="replace"))
        print("::endgroup::", flush=True)
        ran = gtest_tests_run(output)
        if ran is not None:
            tests_run.append(ran)
        if returncode is None:
            print(f"error: {batch.label} timed out after {elapsed:.0f} s", flush=True)
            timed_out.append(batch.number)
        elif returncode != 0:
            print(f"error: {batch.label} exited with {returncode}", flush=True)
            failed.append(batch.number)
        else:
            ran_text = "" if ran is None else f", {ran} tests"
            print(f"{batch.label} passed in {elapsed:.0f} s{ran_text}", flush=True)

    # The runner sends SIGINT, then SIGTERM, to a cancelled or timed-out step.
    previous_handlers = {
        signum: signal.signal(signum, on_terminate)
        for signum in (signal.SIGINT, signal.SIGTERM)
    }
    failed, timed_out, not_run = [], [], []
    try:
        while pending or running:
            while pending and len(running) < args.parallel:
                number, (index, total) = pending.pop(0)
                start_batch(number, index, total)
            for batch in list(running):
                returncode = batch.process.poll()
                if returncode is None and batch.kill_at is not None:
                    if time.monotonic() >= batch.kill_at:
                        kill_session(batch.process)
                        batch.process.wait()
                        finish_batch(batch, None)
                        continue
                if returncode is not None:
                    finish_batch(batch, returncode)
            if running:
                time.sleep(0.2)
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)

    wall = time.monotonic() - start
    end_cpu = cgroup_cpu_seconds()
    if start_cpu is not None and end_cpu is not None and wall > 0:
        cpu = end_cpu - start_cpu
        print(
            f"rocjitsu CPU use: {cpu:.0f} CPU-seconds in {wall:.0f} s, "
            f"{cpu / wall:.1f} of {host_cpu_count()} cores busy on average "
            f"({len(batches)} batches, {args.parallel} at a time)",
            flush=True,
        )

    problems = [
        (failed, "failed"),
        (timed_out, "timed out"),
        (not_run, "not run: time budget used up"),
    ]
    for numbers, reason in problems:
        if numbers:
            print(
                f"error: {len(numbers)} of {len(batches)} rocjitsu batches {reason}: "
                f"{numbers}",
                flush=True,
            )
    no_tests = bool(tests_run) and sum(tests_run) == 0
    if no_tests:
        print("error: the rocjitsu batches ran 0 tests in total", flush=True)
    elif tests_run:
        print(
            f"rocjitsu tests run: {sum(tests_run)} (from gtest summaries)", flush=True
        )
    else:
        print("warning: no gtest summary found; cannot confirm tests ran", flush=True)
    return 1 if failed or timed_out or not_run or no_tests else 0


if __name__ == "__main__":
    sys.exit(main())
