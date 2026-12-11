# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _therock_utils import rocjitsu_helpers
from _therock_utils.rocjitsu_helpers import (
    RocjitsuLauncher,
    check_emulated_gpu,
    emulator_env,
)


class RocjitsuLauncherTest(unittest.TestCase):
    def test_relative_config_is_in_the_install(self):
        rocjitsu = RocjitsuLauncher.from_install(Path("/opt/rocm/bin"), "cfg.json")
        self.assertEqual(rocjitsu.launcher, Path("/opt/rocm/bin/rocjitsu"))
        self.assertEqual(
            rocjitsu.config, Path("/opt/rocm/share/rocjitsu/configs/cfg.json")
        )

    def test_absolute_config_is_kept(self):
        config = Path(tempfile.gettempdir()).resolve() / "cfg.json"
        rocjitsu = RocjitsuLauncher.from_install(Path("/opt/rocm/bin"), str(config))
        self.assertEqual(rocjitsu.config, config)

    def test_check_installed_raises_for_a_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / "bin"
            bin_dir.mkdir()
            (bin_dir / "rocjitsu").write_text("")
            rocjitsu = RocjitsuLauncher.from_install(bin_dir, "cfg.json")
            with self.assertRaisesRegex(FileNotFoundError, "cfg.json not found"):
                rocjitsu.check_installed()

    def test_command(self):
        rocjitsu = RocjitsuLauncher(Path("/b/rocjitsu"), Path("/c/cfg.json"))
        self.assertEqual(
            rocjitsu.command("rocminfo", "-v"),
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
        env = emulator_env({"HSA_HOTSWAP_ENABLE": "1", "KEEP": "x"}, 5)
        self.assertNotIn("HSA_HOTSWAP_ENABLE", env)
        self.assertEqual(env["HSA_ENABLE_DXG_DETECTION"], "0")
        self.assertEqual(env["ROCM_TEST_EMULATION"], "1")
        self.assertEqual(env["ROCM_TEST_TIMEOUT_MULTIPLIER"], "5")
        self.assertEqual(env["KEEP"], "x")


class CheckEmulatedGpuTest(unittest.TestCase):
    def test_expected_target_with_shipping_revision(self):
        ok, message = check_emulated_gpu("gfx1250 1\n", ["gfx1250"])
        self.assertTrue(ok, message)

    def test_gfx1250_revision_zero_fails(self):
        ok, message = check_emulated_gpu("gfx1250 0\n", ["gfx1250"])
        self.assertFalse(ok)
        self.assertIn("revision 0", message)

    def test_revision_zero_is_fine_for_other_targets(self):
        ok, message = check_emulated_gpu("gfx942 0\n", ["gfx942"])
        self.assertTrue(ok, message)

    def test_wrong_target_fails(self):
        ok, message = check_emulated_gpu("gfx1250 1\n", ["gfx950"])
        self.assertFalse(ok)
        self.assertIn("gfx950", message)

    def test_no_agents_fails(self):
        ok, _ = check_emulated_gpu("rocjitsu: could not start\n", ["gfx1250"])
        self.assertFalse(ok)

    def test_no_expected_targets_accepts_any_agent(self):
        ok, message = check_emulated_gpu("noise\ngfx950 0\n", [])
        self.assertTrue(ok, message)


class RunSanityCheckTest(unittest.TestCase):
    """run_sanity_check runs rocminfo and the agent query under the emulator."""

    def run_check(self, agents_stdout, agents_returncode=0):
        rocjitsu = RocjitsuLauncher(Path("/b/rocjitsu"), Path("/c/cfg.json"))

        def fake_run(argv, **_kwargs):
            if argv[-1].endswith("rocminfo"):
                return subprocess.CompletedProcess(argv, 0, "rocminfo output")
            return subprocess.CompletedProcess(argv, agents_returncode, agents_stdout)

        with mock.patch.object(rocjitsu_helpers.subprocess, "run", fake_run):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                ok = rocjitsu_helpers.run_sanity_check(
                    rocjitsu, Path("/b"), ["gfx1250"]
                )
        return ok, out.getvalue()

    def test_passes_for_the_expected_gpu(self):
        ok, out = self.run_check("gfx1250 1\n")
        self.assertTrue(ok)
        self.assertIn("rocminfo output", out)

    def test_fails_when_the_agent_query_fails(self):
        ok, out = self.run_check("", agents_returncode=1)
        self.assertFalse(ok)
        self.assertIn("querying the emulated GPU agents failed", out)

    def test_fails_for_the_wrong_gpu(self):
        ok, _ = self.run_check("gfx950 1\n")
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
