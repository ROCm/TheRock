#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run a test script on a GPU emulated by rocjitsu, in parallel batches.

Emulated test jobs run their test script through this. It first checks that the
emulator presents the expected GPU, then runs the script.

Batches: emulated device memory lives in host RAM, and a test process holds it
until it exits. With --batches N, the job's shard runs as N sub-shards, each with a
fresh emulator and test process: shard k of T becomes sub-shards k, k+T, ...,
k+(N-1)T of N*T, passed to the script as SHARD_INDEX and TOTAL_SHARDS. One emulator
keeps only a few host cores busy, so --parallel N runs up to N batches at once,
capped at one per CORES_PER_EMULATOR host cores.

Time budget: --time-budget-minutes bounds all batches together, so one slow batch
cannot use up the job's step timeout and leave the rest unreported. Each batch gets
the time left, less a reserve for each wave of batches after it. A batch that runs
out of time is killed with its emulator; a batch with no time left is not run.
SIGINT or SIGTERM (a cancelled or timed-out step) kills the running batches too.

Results: each batch's output is printed whole when it ends. gtest writes a JSON
report per test process (GTEST_OUTPUT). An empty gtest shard exits 0, so the run
fails if the reports add up to 0 tests; a script with no gtest reports gets a
warning instead.

Environment: THEROCK_BIN_DIR (default build/bin in this checkout), SHARD_INDEX and
TOTAL_SHARDS (1-based, default 1), AMDGPU_TARGETS (the GPU the sanity check
expects).

Example:
    python run_under_rocjitsu.py --config gfx1250_mi455x.json --batches 40 \\
        --parallel 4 --script "python build_tools/github_actions/test_executable_scripts/test_runner.py"
"""

import argparse
import concurrent.futures
import dataclasses
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

THEROCK_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(THEROCK_DIR / "build_tools"))
from _therock_utils.rocjitsu_helpers import (  # noqa: E402
    DEFAULT_TIMEOUT_MULTIPLIER,
    RocjitsuLauncher,
    emulator_env,
    run_sanity_check,
)

# Most time held back for each wave of batches still waiting when a batch starts.
BATCH_RESERVE_SECONDS = 60

# Host cores to allow per emulator when capping --parallel: a hipBLASLt emulator
# keeps about 10 cores busy on average.
CORES_PER_EMULATOR = 12


def batch_reserve_seconds(budget_seconds: float, waves: int) -> float:
    """Reserve per waiting wave: BATCH_RESERVE_SECONDS, capped at half the budget."""
    return min(BATCH_RESERVE_SECONDS, budget_seconds / (2 * waves))


def batch_time_limit(
    remaining_seconds: float, waves_after: int, reserve_seconds: float
) -> float:
    """Seconds a batch may run, leaving a reserve for each later wave."""
    return remaining_seconds - waves_after * reserve_seconds


def sub_shards(
    shard_index: int, total_shards: int, batches: int
) -> list[tuple[int, int]]:
    """The (SHARD_INDEX, TOTAL_SHARDS) pair of each batch of a 1-based shard."""
    return [
        (shard_index + total_shards * batch, total_shards * batches)
        for batch in range(batches)
    ]


def capped_parallel(requested: int, cpu_count: int) -> int:
    """Batches to run at once: requested, at most one per CORES_PER_EMULATOR cores."""
    return max(1, min(requested, cpu_count // CORES_PER_EMULATOR))


def host_cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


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


def kill_session(process: subprocess.Popen) -> None:
    """Kill a batch's whole session: launcher, emulator daemon, and tests."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # The session already exited.


def gtest_tests_run(report_dir: Path) -> int | None:
    """Tests run according to the gtest JSON reports in report_dir, or None if none."""
    reports = sorted(report_dir.glob("*.json"))
    if not reports:
        return None
    return sum(json.loads(report.read_text()).get("tests", 0) for report in reports)


@dataclasses.dataclass
class BatchResult:
    number: int
    label: str
    # "passed", "failed", "timed out" or "not run"
    status: str
    message: str
    output: str = ""
    tests_run: int | None = None


class BatchRunner:
    """Runs batches of a test script, each on a fresh emulator, within a time budget.

    run() is called from worker threads. stop() kills every running batch and keeps
    any more from starting, for a cancelled step.
    """

    def __init__(
        self,
        command: list[str],
        env: dict[str, str],
        total_batches: int,
        parallel: int,
        budget_seconds: float | None,
    ):
        self.command = command
        self.env = env
        self.total_batches = total_batches
        self.parallel = parallel
        self.deadline = self.reserve = None
        if budget_seconds is not None:
            self.deadline = time.monotonic() + budget_seconds
            waves = math.ceil(total_batches / parallel)
            self.reserve = batch_reserve_seconds(budget_seconds, waves)
        self._lock = threading.Lock()
        self._running: set[subprocess.Popen] = set()
        self._stopping = False

    def stop(self) -> None:
        with self._lock:
            self._stopping = True
            for process in self._running:
                kill_session(process)

    def time_limit(self, number: int) -> float | None:
        """Seconds batch number (1-based, in start order) may run, or None for no limit."""
        if self.deadline is None:
            return None
        waves_after = math.ceil((self.total_batches - number) / self.parallel)
        return batch_time_limit(
            self.deadline - time.monotonic(), waves_after, self.reserve
        )

    def run(self, number: int, index: int, total: int) -> BatchResult:
        label = f"rocjitsu batch {number} (shard {index} of {total})"
        limit = self.time_limit(number)
        if limit is not None and limit <= 0:
            return BatchResult(number, label, "not run", "not run: time budget used up")
        with tempfile.TemporaryDirectory() as reports, tempfile.TemporaryFile() as log:
            env = dict(self.env)
            env.update(
                SHARD_INDEX=str(index),
                TOTAL_SHARDS=str(total),
                GTEST_OUTPUT=f"json:{reports}/",
            )
            started = time.monotonic()
            with self._lock:
                if self._stopping:
                    return BatchResult(number, label, "not run", "not run: cancelled")
                process = subprocess.Popen(
                    self.command,
                    env=env,
                    start_new_session=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                self._running.add(process)
            try:
                returncode = process.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                kill_session(process)
                process.wait()
                returncode = None
            finally:
                with self._lock:
                    self._running.discard(process)
            elapsed = time.monotonic() - started
            log.seek(0)
            output = log.read().decode(errors="replace")
            tests_run = gtest_tests_run(Path(reports))
        if returncode is None:
            return BatchResult(
                number, label, "timed out", f"timed out after {elapsed:.0f} s", output
            )
        if returncode != 0:
            return BatchResult(
                number, label, "failed", f"exited with {returncode}", output, tests_run
            )
        tests = "" if tests_run is None else f", {tests_run} tests"
        return BatchResult(
            number,
            label,
            "passed",
            f"passed in {elapsed:.0f} s{tests}",
            output,
            tests_run,
        )


def report_batch(result: BatchResult, total_batches: int) -> None:
    """Print a finished batch's output whole, then its result."""
    if result.status != "not run":
        print(f"::group::{result.label} of {total_batches} batches")
        sys.stdout.write(result.output)
        print("::endgroup::")
    prefix = "" if result.status == "passed" else "error: "
    print(f"{prefix}{result.label} {result.message}", flush=True)


def report_summary(results: list[BatchResult], parallel: int, wall: float, cpu) -> int:
    """Print the CPU use and any problems; return the exit status."""
    if cpu is not None and wall > 0:
        print(
            f"rocjitsu CPU use: {cpu:.0f} CPU-seconds in {wall:.0f} s, "
            f"{cpu / wall:.1f} of {host_cpu_count()} cores busy on average "
            f"({len(results)} batches, {parallel} at a time)",
            flush=True,
        )
    problems = False
    for status in ("failed", "timed out", "not run"):
        numbers = sorted(r.number for r in results if r.status == status)
        if numbers:
            problems = True
            print(
                f"error: {len(numbers)} of {len(results)} rocjitsu batches "
                f"{status}: {numbers}",
                flush=True,
            )
    counts = [r.tests_run for r in results if r.tests_run is not None]
    if counts and sum(counts) == 0:
        print("error: the rocjitsu batches ran 0 tests in total", flush=True)
        problems = True
    elif counts:
        print(f"rocjitsu tests run: {sum(counts)} (from gtest reports)", flush=True)
    else:
        print("warning: no gtest reports found; cannot confirm tests ran", flush=True)
    return 1 if problems else 0


def run_batches(
    runner: BatchRunner, batches: list[tuple[int, int]], parallel: int
) -> list[BatchResult]:
    """Run every batch, up to parallel at once, reporting each as it finishes."""
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
        futures = [
            pool.submit(runner.run, number, index, total)
            for number, (index, total) in enumerate(batches, start=1)
        ]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            report_batch(result, len(batches))
            results.append(result)
    return results


def parse_args(argv: list[str] | None) -> argparse.Namespace:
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
        help="Run the shard as this many sub-shards (default: 1)",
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
        default=DEFAULT_TIMEOUT_MULTIPLIER,
        help="Export as ROCM_TEST_TIMEOUT_MULTIPLIER, the factor tests stretch "
        f"their timeouts by (default: {DEFAULT_TIMEOUT_MULTIPLIER})",
    )
    parser.add_argument(
        "--time-budget-minutes",
        type=float,
        default=None,
        help="Time budget for all batches together (default: no limit)",
    )
    parser.add_argument(
        "--skip-sanity-check",
        action="store_true",
        help="Do not check the emulated GPU before running the script",
    )
    parser.add_argument(
        "--script",
        required=True,
        help="Shell program to run (with bash -c) on the emulated GPU",
    )
    args = parser.parse_args(argv)
    for name in ("batches", "parallel", "timeout_multiplier"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.time_budget_minutes is not None and args.time_budget_minutes <= 0:
        parser.error("--time-budget-minutes must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bin_dir = Path(os.environ.get("THEROCK_BIN_DIR", THEROCK_DIR / "build" / "bin"))
    rocjitsu = RocjitsuLauncher.from_install(bin_dir, args.config)
    rocjitsu.check_installed()
    if not args.skip_sanity_check:
        expected = [t for t in os.getenv("AMDGPU_TARGETS", "").split(",") if t]
        if not run_sanity_check(rocjitsu, bin_dir, expected):
            raise SystemExit("error: the emulated GPU failed its sanity check")

    parallel = capped_parallel(args.parallel, host_cpu_count())
    if parallel < args.parallel:
        print(
            f"--parallel {args.parallel} capped to {parallel} for "
            f"{host_cpu_count()} host cores",
            flush=True,
        )
    shard_index = int(os.environ.get("SHARD_INDEX") or 1)
    total_shards = int(os.environ.get("TOTAL_SHARDS") or 1)
    batches = sub_shards(shard_index, total_shards, args.batches)
    budget = None
    if args.time_budget_minutes is not None:
        budget = args.time_budget_minutes * 60
    runner = BatchRunner(
        rocjitsu.command("bash", "-c", args.script),
        emulator_env(dict(os.environ), args.timeout_multiplier),
        len(batches),
        parallel,
        budget,
    )

    def on_signal(signum, _frame):
        runner.stop()
        raise SystemExit(128 + signum)

    # The runner sends SIGINT, then SIGTERM, to a cancelled or timed-out step.
    previous = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
    start, start_cpu = time.monotonic(), cgroup_cpu_seconds()
    try:
        results = run_batches(runner, batches, parallel)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    end_cpu = cgroup_cpu_seconds()
    cpu = None if start_cpu is None or end_cpu is None else end_cpu - start_cpu
    return report_summary(results, parallel, time.monotonic() - start, cpu)


if __name__ == "__main__":
    sys.exit(main())
