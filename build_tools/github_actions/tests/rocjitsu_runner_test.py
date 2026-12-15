# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import contextlib
import io
import json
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

import rocjitsu_runner

# Stands in for the rocjitsu launcher: drops its options up to "--", then runs
# the rest of the command line.
_STUB_LAUNCHER = (
    '#!/bin/bash\nwhile [[ "$1" != "--" ]]; do shift; done\nshift\nexec "$@"\n'
)


# Writes a gtest JSON report with $1 completed tests and $2 skipped ones, the way
# a test binary does when GTEST_OUTPUT is "json:<dir>/".
_REPORT = (
    'd=${GTEST_OUTPUT#json:}; t=""; '
    'for ((i=0; i<$1; i++)); do t="$t{\\"result\\": \\"COMPLETED\\"},"; done; '
    'for ((i=0; i<${2:-0}; i++)); do t="$t{\\"result\\": \\"SKIPPED\\"},"; done; '
    'echo "{\\"testsuites\\": [{\\"testsuite\\": [${t%,}]}]}" > "${d}report_$SHARD_INDEX.json"'
)


def _report(passed: str, skipped: str = "0") -> str:
    return f"report() {{ {_REPORT}; }}; report {passed} {skipped}"


def _write_report(path: Path, results: list[dict]) -> None:
    path.write_text(json.dumps({"testsuites": [{"testsuite": results}]}))


class GtestCountsTest(unittest.TestCase):
    def test_counts_passed_and_total_across_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_report(
                Path(tmp, "a.json"),
                [{"result": "COMPLETED"}, {"result": "SKIPPED"}],
            )
            _write_report(
                Path(tmp, "b.json"),
                [{"result": "COMPLETED", "failures": [{"failure": "x"}]}],
            )
            self.assertEqual(rocjitsu_runner.gtest_counts(Path(tmp)), (1, 3))

    def test_none_without_a_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(rocjitsu_runner.gtest_counts(Path(tmp)))

    def test_unreadable_report_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.json").write_text("{not json")
            with self.assertRaises(ValueError):
                rocjitsu_runner.gtest_counts(Path(tmp))


class RocjitsuLauncherTest(unittest.TestCase):
    def test_relative_config_is_in_the_install(self):
        launcher = rocjitsu_runner.RocjitsuLauncher.from_install(
            Path("/opt/rocm/bin"), "cfg.json"
        )
        self.assertEqual(launcher.launcher, Path("/opt/rocm/bin/rocjitsu"))
        self.assertEqual(
            launcher.config, Path("/opt/rocm/share/rocjitsu/configs/cfg.json")
        )

    def test_absolute_config_is_kept(self):
        config = Path(tempfile.gettempdir()).resolve() / "cfg.json"
        launcher = rocjitsu_runner.RocjitsuLauncher.from_install(
            Path("/opt/rocm/bin"), str(config)
        )
        self.assertEqual(launcher.config, config)

    def test_command(self):
        launcher = rocjitsu_runner.RocjitsuLauncher(
            Path("/b/rocjitsu"), Path("/c/cfg.json")
        )
        self.assertEqual(
            launcher.command("rocminfo", "-v"),
            [
                str(Path("/b/rocjitsu")),
                "--daemon",
                "--config",
                str(Path("/c/cfg.json")),
                "--",
                "rocminfo",
                "-v",
            ],
        )


class EmulatorEnvTest(unittest.TestCase):
    def test_env(self):
        env = rocjitsu_runner.emulator_env({"HSA_HOTSWAP_ENABLE": "1", "KEEP": "x"}, 5)
        self.assertNotIn("HSA_HOTSWAP_ENABLE", env)
        self.assertEqual(env["HSA_ENABLE_DXG_DETECTION"], "0")
        self.assertEqual(env["ROCM_TEST_EMULATION"], "1")
        self.assertEqual(env["ROCM_TEST_TIMEOUT_MULTIPLIER"], "5")
        self.assertEqual(env["KEEP"], "x")


class CheckEmulatedGpuTest(unittest.TestCase):
    check = staticmethod(rocjitsu_runner.check_emulated_gpu)

    def test_expected_target_with_shipping_revision(self):
        self.check([{"name": "gfx1250", "revision": 1}], ["gfx1250"])

    def test_gfx1250_revision_zero_fails(self):
        with self.assertRaisesRegex(rocjitsu_runner.EmulatedGpuError, "revision 0"):
            self.check([{"name": "gfx1250", "revision": 0}], ["gfx1250"])

    def test_revision_zero_is_fine_for_other_targets(self):
        self.check([{"name": "gfx942", "revision": 0}], ["gfx942"])

    def test_wrong_target_fails(self):
        with self.assertRaisesRegex(rocjitsu_runner.EmulatedGpuError, "gfx950"):
            self.check([{"name": "gfx1250", "revision": 1}], ["gfx950"])

    def test_no_agents_fails(self):
        with self.assertRaisesRegex(rocjitsu_runner.EmulatedGpuError, "no GPU agent"):
            self.check([], ["gfx1250"])

    def test_no_expected_targets_accepts_any_agent(self):
        self.check([{"name": "gfx950", "revision": 0}], [])


class ParseArgsTest(unittest.TestCase):
    def test_print_gpu_agents_needs_no_config_or_script(self):
        with mock.patch.object(rocjitsu_runner, "print_gpu_agents") as print_agents:
            self.assertEqual(
                rocjitsu_runner.main(["--print-gpu-agents", "/lib/libhsa.so"]), 0
            )
        print_agents.assert_called_once_with(Path("/lib/libhsa.so"))

    def test_config_and_script_are_required_otherwise(self):
        for argv in (["--script", "true"], ["--config", "cfg.json"]):
            with self.subTest(argv=argv):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        rocjitsu_runner.parse_args(argv)


class RunSanityCheckTest(unittest.TestCase):
    """run_sanity_check runs rocminfo and the agent query under the emulator."""

    def run_check(self, agents_stdout, agents_returncode=0):
        launcher = rocjitsu_runner.RocjitsuLauncher(
            Path("/b/rocjitsu"), Path("/c/cfg.json")
        )

        def fake_run(argv, **_kwargs):
            if argv[-1].endswith("rocminfo"):
                return subprocess.CompletedProcess(argv, 0, "rocminfo output", "")
            return subprocess.CompletedProcess(
                argv, agents_returncode, agents_stdout, ""
            )

        with mock.patch.object(rocjitsu_runner.subprocess, "run", fake_run):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                rocjitsu_runner.run_sanity_check(launcher, Path("/b"), ["gfx1250"])
        return out.getvalue()

    def test_passes_for_the_expected_gpu(self):
        out = self.run_check('[{"name": "gfx1250", "revision": 1}]\n')
        self.assertIn("rocminfo output", out)

    def test_raises_when_the_agent_query_fails(self):
        with self.assertRaisesRegex(rocjitsu_runner.EmulatedGpuError, "exit 1"):
            self.run_check("", agents_returncode=1)

    def test_raises_for_the_wrong_gpu(self):
        with self.assertRaises(rocjitsu_runner.EmulatedGpuError):
            self.run_check('[{"name": "gfx950", "revision": 1}]\n')


class SubShardsTest(unittest.TestCase):
    def test_one_batch_keeps_the_shard(self):
        self.assertEqual(rocjitsu_runner.sub_shards(3, 10, 1), [(3, 10)])

    def test_batches_of_every_shard_cover_each_sub_shard_once(self):
        total, batches = 10, 4
        covered = sorted(
            index
            for shard in range(1, total + 1)
            for index, sub_total in rocjitsu_runner.sub_shards(shard, total, batches)
            if sub_total == total * batches
        )
        self.assertEqual(covered, list(range(1, total * batches + 1)))


class BatchTimeLimitTest(unittest.TestCase):
    def test_reserves_time_for_each_later_batch(self):
        self.assertEqual(rocjitsu_runner.batch_time_limit(600, 0, 60), 600)
        self.assertEqual(rocjitsu_runner.batch_time_limit(600, 3, 60), 420)

    def test_reserve_capped_at_half_the_budget(self):
        reserve = rocjitsu_runner.batch_reserve_seconds
        # CI: 175-minute budget, 40 batches -> the full 60 s each.
        self.assertEqual(reserve(175 * 60, 40), 60)
        # A small budget: the 39 later batches together hold back half of it.
        self.assertEqual(reserve(600, 40), 7.5)
        first_batch = rocjitsu_runner.batch_time_limit(600, 39, reserve(600, 40))
        self.assertGreaterEqual(first_batch, 300)


class CappedParallelTest(unittest.TestCase):
    def test_one_emulator_per_16_cores(self):
        capped = rocjitsu_runner.capped_parallel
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
        passing_report=False,
        **env,
    ):
        # passing_report: also write a gtest report with one passed test, for tests
        # about something other than the reports.
        if passing_report:
            script = f"{script}; {_report('1')}"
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
            rocjitsu_runner, "host_cpu_count", return_value=cores
        ):
            with contextlib.redirect_stdout(self.messages):
                with contextlib.redirect_stderr(io.StringIO()):
                    rc = rocjitsu_runner.main(argv)
        lines = self.out.read_text().split() if self.out.exists() else []
        return rc, lines

    def test_each_batch_gets_its_sub_shard(self):
        rc, lines = self.run_main(
            f'echo "$SHARD_INDEX/$TOTAL_SHARDS" >> {self.out}',
            batches=4,
            shard_index="3",
            total_shards="10",
            passing_report=True,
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
            passing_report=True,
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
        with mock.patch.object(rocjitsu_runner, "BATCH_RESERVE_SECONDS", 1):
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
        with mock.patch.object(rocjitsu_runner, "BATCH_RESERVE_SECONDS", 0):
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
            passing_report=True,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(sorted(lines), ["1/4", "2/4", "3/4", "4/4"])
        self.assertLess(time.monotonic() - begun, 3)

    def test_parallel_capped_on_a_small_host(self):
        rc, _ = self.run_main(
            f"echo x >> {self.out}",
            batches=4,
            parallel=4,
            cores=16,
            passing_report=True,
        )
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
            passing_report=True,
        )
        self.assertEqual(rc, 0)
        lines = self.messages.getvalue().splitlines()
        for shard in ("1", "2", "3"):
            begin = lines.index(f"begin {shard}")
            self.assertEqual(lines[begin + 1], f"end {shard}")

    def test_shard_whose_gtest_batches_ran_no_tests_fails(self):
        rc, _ = self.run_main(_report("0"), batches=3, parallel=2)
        self.assertEqual(rc, 1)
        self.assertIn("no test passed (0 tests ran", self.messages.getvalue())

    def test_shard_whose_tests_all_skipped_fails(self):
        rc, _ = self.run_main(_report("0", "4"), batches=2)
        self.assertEqual(rc, 1)
        self.assertIn("no test passed (8 tests ran", self.messages.getvalue())

    def test_empty_batches_pass_when_others_ran_tests(self):
        script = "n=0; [[ $SHARD_INDEX == 2 ]] && n=7; " + _report("$n")
        rc, _ = self.run_main(script, batches=3, parallel=3)
        self.assertEqual(rc, 0)
        messages = self.messages.getvalue()
        self.assertIn("rocjitsu tests passed: 7 of 7", messages)
        self.assertIn("rocjitsu batch 2 (shard 2 of 3) passed in", messages)
        self.assertIn(", 7 of 7 tests passed", messages)

    def test_script_without_gtest_reports_fails(self):
        rc, _ = self.run_main(f"touch {self.out}", batches=2)
        self.assertEqual(rc, 1)
        self.assertIn("no gtest reports found", self.messages.getvalue())

    def test_parallel_failure_and_timeout_are_reported(self):
        script = (
            f'echo "$SHARD_INDEX" >> {self.out}; '
            "[[ $SHARD_INDEX != 2 ]] || exit 3; [[ $SHARD_INDEX != 3 ]] || sleep 300"
        )
        with mock.patch.object(rocjitsu_runner, "BATCH_RESERVE_SECONDS", 0):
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
                rocjitsu_runner.main(argv)
        self.assertFalse(self.out.exists())

    def test_failed_sanity_check_stops_before_running(self):
        environ = {"THEROCK_BIN_DIR": str(self.tmp / "bin")}
        argv = ["--config", "cfg.json", "--script", f"touch {self.out}"]
        failure = rocjitsu_runner.EmulatedGpuError("no GPU agent")
        with mock.patch.dict(os.environ, environ), mock.patch.object(
            rocjitsu_runner, "run_sanity_check", side_effect=failure
        ):
            with self.assertRaisesRegex(
                rocjitsu_runner.EmulatedGpuError, "no GPU agent"
            ):
                rocjitsu_runner.main(argv)
        self.assertFalse(self.out.exists())

    def test_kill_session_tolerates_exited_batch(self):
        process = subprocess.Popen(["true"], start_new_session=True)
        process.wait()
        rocjitsu_runner.kill_session(process)

    def test_cancel_signal_kills_the_running_batch(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=signum.name):
                pid_file = self.tmp / f"{signum.name}.pid"
                wrapper = subprocess.Popen(
                    [
                        sys.executable,
                        rocjitsu_runner.__file__,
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
