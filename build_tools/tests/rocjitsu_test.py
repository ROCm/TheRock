# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _therock_utils.rocjitsu import RocjitsuLauncher, emulator_env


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

    def test_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / "bin"
            bin_dir.mkdir()
            (bin_dir / "rocjitsu").write_text("")
            rocjitsu = RocjitsuLauncher.from_install(bin_dir, "cfg.json")
            self.assertEqual(rocjitsu.missing(), [rocjitsu.config])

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
        env = emulator_env({"HSA_HOTSWAP_ENABLE": "1", "KEEP": "x"})
        self.assertNotIn("HSA_HOTSWAP_ENABLE", env)
        self.assertEqual(env["HSA_ENABLE_DXG_DETECTION"], "0")
        self.assertEqual(env["KEEP"], "x")
        self.assertNotIn("ROCM_TEST_TIMEOUT_MULTIPLIER", env)
        self.assertEqual(
            emulator_env({}, timeout_multiplier=20)["ROCM_TEST_TIMEOUT_MULTIPLIER"],
            "20",
        )


if __name__ == "__main__":
    unittest.main()
