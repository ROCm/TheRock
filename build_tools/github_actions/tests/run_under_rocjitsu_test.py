# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import contextlib
import io
import os
import platform
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent / "test_executable_scripts"))

import run_under_rocjitsu

# Stands in for the rocjitsu launcher: drops its options up to "--", then runs
# the rest of the command line.
_STUB_LAUNCHER = (
    '#!/bin/bash\nwhile [[ "$1" != "--" ]]; do shift; done\nshift\nexec "$@"\n'
)


# Writes a gtest JSON report with $1 tests, the way a test binary does when
# GTEST_OUTPUT is "json:<dir>/".
_REPORT = (
    'd=${GTEST_OUTPUT#json:}; echo "{\\"tests\\": $1}" > "${d}report_$SHARD_INDEX.json"'
)


def _report(tests: str) -> str:
    return f"report() {{ {_REPORT}; }}; report {tests}"


class GtestTestsRunTest(unittest.TestCase):
    def test_sums_every_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.json").write_text('{"tests": 10, "failures": 0}')
            Path(tmp, "b.json").write_text('{"tests": 1}')
            self.assertEqual(run_under_rocjitsu.gtest_tests_run(Path(tmp)), 11)

    def test_none_without_a_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(run_under_rocjitsu.gtest_tests_run(Path(tmp)))


class SubShardsTest(unittest.TestCase):
    def test_one_batch_keeps_the_shard(self):
        self.assertEqual(run_under_rocjitsu.sub_shards(3, 10, 1), [(3, 10)])

    def test_batches_of_every_shard_cover_each_sub_shard_once(self):
        total, batches = 10, 4
        covered = sorted(
            index
            for shard in range(1, total + 1)
            for index, sub_total in run_under_rocjitsu.sub_shards(shard, total, batches)
            if sub_total == total * batches
        )
        self.assertEqual(covered, list(range(1, total * batches + 1)))


class BatchTimeLimitTest(unittest.TestCase):
    def test_reserves_time_for_each_later_batch(self):
        self.assertEqual(run_under_rocjitsu.batch_time_limit(600, 0, 60), 600)
        self.assertEqual(run_under_rocjitsu.batch_time_limit(600, 3, 60), 420)

    def test_reserve_capped_at_half_the_budget(self):
        reserve = run_under_rocjitsu.batch_reserve_seconds
        # CI: 175-minute budget, 40 batches -> the full 60 s each.
        self.assertEqual(reserve(175 * 60, 40), 60)
        # A small budget: the 39 later batches together hold back half of it.
        self.assertEqual(reserve(600, 40), 7.5)
        first_batch = run_under_rocjitsu.batch_time_limit(600, 39, reserve(600, 40))
        self.assertGreaterEqual(first_batch, 300)


class CappedParallelTest(unittest.TestCase):
    def test_one_emulator_per_16_cores(self):
        capped = run_under_rocjitsu.capped_parallel
        self.assertEqual(capped(8, 128), 8)
        self.assertEqual(capped(8, 32), 2)
        self.assertEqual(capped(8, 4), 1)
        self.assertEqual(capped(1, 128), 1)


@unittest.skipIf(platform.system() == "Windows", "the stub launcher needs bash")
class MainTest(unittest.TestCase):
    """Runs main() against a stub launcher, so the batches really execute."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        launcher = self.tmp / "bin" / "rocjitsu"
        launcher.parent.mkdir()
        launcher.write_text(_STUB_LAUNCHER)
        launcher.chmod(0o755)
        configs = self.tmp / "share" / "rocjitsu" / "configs"
        configs.mkdir(parents=True)
        (configs / "cfg.json").write_text("{}")
        self.out = self.tmp / "out.txt"

    def tearDown(self):
        self._tmp.cleanup()

    def run_main(
        self,
        script,
        batches,
        shard_index="1",
        total_shards="1",
        timeout_multiplier=1,
        time_budget_minutes=None,
        parallel=1,
        cores=128,
        **env,
    ):
        environ = {
            "PATH": os.environ["PATH"],
            "THEROCK_BIN_DIR": str(self.tmp / "bin"),
            "SHARD_INDEX": shard_index,
            "TOTAL_SHARDS": total_shards,
            **env,
        }
        argv = [
            "--config",
            "cfg.json",
            "--batches",
            str(batches),
            "--timeout-multiplier",
            str(timeout_multiplier),
            "--parallel",
            str(parallel),
            "--skip-sanity-check",
            "--script",
            script,
        ]
        if time_budget_minutes is not None:
            argv += ["--time-budget-minutes", str(time_budget_minutes)]
        self.messages = io.StringIO()
        # 128 cores by default, so the test machine does not cap --parallel.
        with mock.patch.dict(os.environ, environ, clear=True), mock.patch.object(
            run_under_rocjitsu, "host_cpu_count", return_value=cores
        ):
            with contextlib.redirect_stdout(self.messages):
                with contextlib.redirect_stderr(io.StringIO()):
                    rc = run_under_rocjitsu.main(argv)
        lines = self.out.read_text().split() if self.out.exists() else []
        return rc, lines

    def test_each_batch_gets_its_sub_shard(self):
        rc, lines = self.run_main(
            f'echo "$SHARD_INDEX/$TOTAL_SHARDS" >> {self.out}',
            batches=4,
            shard_index="3",
            total_shards="10",
        )
        self.assertEqual(rc, 0)
        self.assertEqual(lines, ["3/40", "13/40", "23/40", "33/40"])

    def test_failing_batch_fails_after_all_batches_run(self):
        rc, lines = self.run_main(
            f'echo "$SHARD_INDEX" >> {self.out}; [[ $SHARD_INDEX != 11 ]]',
            batches=3,
            total_shards="10",
        )
        self.assertEqual(rc, 1)
        self.assertEqual(lines, ["1", "11", "21"])

    def test_script_sees_emulator_environment(self):
        rc, lines = self.run_main(
            f'echo "${{HSA_HOTSWAP_ENABLE:-unset}}:$HSA_ENABLE_DXG_DETECTION:'
            f'$ROCM_TEST_EMULATION:$ROCM_TEST_TIMEOUT_MULTIPLIER" >> {self.out}',
            batches=1,
            timeout_multiplier=20,
            HSA_HOTSWAP_ENABLE="1",
        )
        self.assertEqual(rc, 0)
        self.assertEqual(lines, ["unset:0:1:20"])

    def test_slow_batch_is_killed_and_later_batches_still_run(self):
        """A batch over its limit is killed with its children; the rest run."""
        pid_file = self.tmp / "sleeper.pid"
        script = (
            f'echo "$SHARD_INDEX" >> {self.out}; '
            f"if [[ $SHARD_INDEX == 2 ]]; then sleep 300 & echo $! > {pid_file}; wait; fi"
        )
        # 4 s budget, 1 s reserve per later batch: batch 2 gets about 3 s.
        with mock.patch.object(run_under_rocjitsu, "BATCH_RESERVE_SECONDS", 1):
            rc, lines = self.run_main(script, batches=3, time_budget_minutes=4 / 60)
        self.assertEqual(rc, 1)
        self.assertEqual(lines, ["1", "2", "3"])
        self.assertIn(
            "rocjitsu batch 2 (shard 2 of 3) timed out", self.messages.getvalue()
        )
        sleeper = int(pid_file.read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(sleeper, 0)

    def test_batch_with_no_time_left_is_reported_not_run(self):
        script = (
            f'echo "$SHARD_INDEX" >> {self.out}; [[ $SHARD_INDEX != 1 ]] || sleep 300'
        )
        with mock.patch.object(run_under_rocjitsu, "BATCH_RESERVE_SECONDS", 0):
            rc, lines = self.run_main(script, batches=2, time_budget_minutes=1.5 / 60)
        self.assertEqual(rc, 1)
        self.assertEqual(lines, ["1"])
        messages = self.messages.getvalue()
        self.assertIn("rocjitsu batch 1 (shard 1 of 2) timed out", messages)
        self.assertIn("rocjitsu batch 2 (shard 2 of 2) not run", messages)

    def test_parallel_batches_run_at_once(self):
        begun = time.monotonic()
        rc, lines = self.run_main(
            f'sleep 1; echo "$SHARD_INDEX/$TOTAL_SHARDS" >> {self.out}',
            batches=4,
            parallel=4,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(sorted(lines), ["1/4", "2/4", "3/4", "4/4"])
        self.assertLess(time.monotonic() - begun, 3)

    def test_parallel_capped_on_a_small_host(self):
        rc, _ = self.run_main(f"echo x >> {self.out}", batches=4, parallel=4, cores=16)
        self.assertEqual(rc, 0)
        self.assertIn(
            "--parallel 4 capped to 1 for 16 host cores", self.messages.getvalue()
        )
        self.assertIn("4 batches, 1 at a time", self.messages.getvalue())

    def test_parallel_batch_output_is_printed_whole(self):
        rc, _ = self.run_main(
            'echo "begin $SHARD_INDEX"; sleep 0.5; echo "end $SHARD_INDEX"',
            batches=3,
            parallel=3,
        )
        self.assertEqual(rc, 0)
        lines = self.messages.getvalue().splitlines()
        for shard in ("1", "2", "3"):
            begin = lines.index(f"begin {shard}")
            self.assertEqual(lines[begin + 1], f"end {shard}")

    def test_shard_whose_gtest_batches_ran_no_tests_fails(self):
        rc, _ = self.run_main(_report("0"), batches=3, parallel=2)
        self.assertEqual(rc, 1)
        self.assertIn("ran 0 tests in total", self.messages.getvalue())

    def test_empty_batches_pass_when_others_ran_tests(self):
        script = "n=0; [[ $SHARD_INDEX == 2 ]] && n=7; " + _report("$n")
        rc, _ = self.run_main(script, batches=3, parallel=3)
        self.assertEqual(rc, 0)
        messages = self.messages.getvalue()
        self.assertIn("rocjitsu tests run: 7", messages)
        self.assertIn("rocjitsu batch 2 (shard 2 of 3) passed in", messages)
        self.assertIn(", 7 tests", messages)

    def test_script_without_gtest_reports_only_warns(self):
        rc, _ = self.run_main(f"touch {self.out}", batches=2)
        self.assertEqual(rc, 0)
        self.assertIn("no gtest reports found", self.messages.getvalue())

    def test_parallel_failure_and_timeout_are_reported(self):
        script = (
            f'echo "$SHARD_INDEX" >> {self.out}; '
            "[[ $SHARD_INDEX != 2 ]] || exit 3; [[ $SHARD_INDEX != 3 ]] || sleep 300"
        )
        with mock.patch.object(run_under_rocjitsu, "BATCH_RESERVE_SECONDS", 0):
            rc, lines = self.run_main(
                script, batches=4, parallel=2, time_budget_minutes=3 / 60
            )
        self.assertEqual(rc, 1)
        self.assertEqual(sorted(lines), ["1", "2", "3", "4"])
        messages = self.messages.getvalue()
        self.assertIn("rocjitsu batch 2 (shard 2 of 4) exited with 3", messages)
        self.assertIn("rocjitsu batch 3 (shard 3 of 4) timed out", messages)

    def test_missing_config_fails_without_running(self):
        environ = {
            "THEROCK_BIN_DIR": str(self.tmp / "bin"),
        }
        argv = ["--config", "nope.json", "--script", f"touch {self.out}"]
        with mock.patch.dict(os.environ, environ):
            with self.assertRaisesRegex(FileNotFoundError, "nope.json not found"):
                run_under_rocjitsu.main(argv)
        self.assertFalse(self.out.exists())

    def test_failed_sanity_check_stops_before_running(self):
        environ = {"THEROCK_BIN_DIR": str(self.tmp / "bin")}
        argv = ["--config", "cfg.json", "--script", f"touch {self.out}"]
        with mock.patch.dict(os.environ, environ), mock.patch.object(
            run_under_rocjitsu, "run_sanity_check", return_value=False
        ):
            with self.assertRaisesRegex(SystemExit, "failed its sanity check"):
                run_under_rocjitsu.main(argv)
        self.assertFalse(self.out.exists())

    def test_kill_session_tolerates_exited_batch(self):
        process = subprocess.Popen(["true"], start_new_session=True)
        process.wait()
        run_under_rocjitsu.kill_session(process)

    def test_cancel_signal_kills_the_running_batch(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=signum.name):
                pid_file = self.tmp / f"{signum.name}.pid"
                wrapper = subprocess.Popen(
                    [
                        sys.executable,
                        run_under_rocjitsu.__file__,
                        "--config",
                        "cfg.json",
                        "--skip-sanity-check",
                        "--script",
                        f"echo $$ > {pid_file}; exec sleep 60",
                    ],
                    env={
                        "PATH": os.environ["PATH"],
                        "THEROCK_BIN_DIR": str(self.tmp / "bin"),
                    },
                    stdout=subprocess.DEVNULL,
                )
                deadline = time.monotonic() + 10
                while not pid_file.exists() or not pid_file.read_text().strip():
                    self.assertLess(time.monotonic(), deadline, "batch never started")
                    time.sleep(0.05)
                batch_pid = int(pid_file.read_text())

                wrapper.send_signal(signum)
                self.assertEqual(wrapper.wait(timeout=10), 128 + signum)
                while _process_exists(batch_pid):
                    self.assertLess(time.monotonic(), deadline, "batch outlived it")
                    time.sleep(0.05)


def _process_exists(pid: int) -> bool:
    """True if pid is a live (not zombie) process."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state != "Z"


if __name__ == "__main__":
    unittest.main()
