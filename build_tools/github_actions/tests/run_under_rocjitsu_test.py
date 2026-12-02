# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import contextlib
import io
import os
import sys
import tempfile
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


class EmulatorEnvTest(unittest.TestCase):
    def test_hotswap_removed_and_dxg_detection_off(self):
        env = run_under_rocjitsu.emulator_env(
            {"HSA_HOTSWAP_ENABLE": "1", "HSA_ENABLE_DXG_DETECTION": "1", "KEEP": "x"}
        )
        self.assertNotIn("HSA_HOTSWAP_ENABLE", env)
        self.assertEqual(env["HSA_ENABLE_DXG_DETECTION"], "0")
        self.assertEqual(env["KEEP"], "x")
        self.assertEqual(env["ROCM_TEST_TIMEOUT_MULTIPLIER"], "1")

    def test_timeout_multiplier_exported(self):
        env = run_under_rocjitsu.emulator_env({}, timeout_multiplier=20)
        self.assertEqual(env["ROCM_TEST_TIMEOUT_MULTIPLIER"], "20")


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
        **env,
    ):
        environ = {
            "PATH": os.environ["PATH"],
            "THEROCK_BIN_DIR": str(self.tmp / "bin"),
            "OUTPUT_ARTIFACTS_DIR": str(self.tmp),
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
            "--script",
            script,
        ]
        with mock.patch.dict(os.environ, environ, clear=True):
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
            f'$ROCM_TEST_TIMEOUT_MULTIPLIER" >> {self.out}',
            batches=1,
            timeout_multiplier=20,
            HSA_HOTSWAP_ENABLE="1",
        )
        self.assertEqual(rc, 0)
        self.assertEqual(lines, ["unset:0:20"])

    def test_missing_config_fails_without_running(self):
        environ = {
            "THEROCK_BIN_DIR": str(self.tmp / "bin"),
            "OUTPUT_ARTIFACTS_DIR": str(self.tmp),
        }
        argv = ["--config", "nope.json", "--script", f"touch {self.out}"]
        with mock.patch.dict(os.environ, environ):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(run_under_rocjitsu.main(argv), 1)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
