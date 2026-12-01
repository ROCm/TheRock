#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for build_tools/print_driver_gpu_info.py."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class ImportTest(unittest.TestCase):
    def test_module_imports_on_any_platform(self):
        """The module must be importable without error on any OS.

        fcntl is a Unix-only stdlib module used inside print_driver_gpu_info.
        Importing it at the top level causes a ModuleNotFoundError on Windows.
        This test catches that class of mistakes by running on CPU-only runners
        before any GPU job has a chance to fail.
        """
        import print_driver_gpu_info  # noqa: F401


class CheckEmulatedGpuTest(unittest.TestCase):
    """The rj sanity check on the GPU agents the rocjitsu emulator presents."""

    def check(self, output, targets):
        import print_driver_gpu_info

        return print_driver_gpu_info.check_emulated_gpu(output, targets)

    def test_expected_target_with_shipping_revision(self):
        ok, message = self.check("gfx1250 1\n", ["gfx1250"])
        self.assertTrue(ok, message)

    def test_gfx1250_revision_zero_fails(self):
        ok, message = self.check("gfx1250 0\n", ["gfx1250"])
        self.assertFalse(ok)
        self.assertIn("revision 0", message)

    def test_revision_zero_is_fine_for_other_targets(self):
        ok, message = self.check("gfx942 0\n", ["gfx942"])
        self.assertTrue(ok, message)

    def test_wrong_target_fails(self):
        ok, message = self.check("gfx1250 1\n", ["gfx950"])
        self.assertFalse(ok)
        self.assertIn("gfx950", message)

    def test_no_agents_fails(self):
        ok, _ = self.check("rocjitsu: could not start\n", ["gfx1250"])
        self.assertFalse(ok)

    def test_no_expected_targets_accepts_any_agent(self):
        ok, message = self.check("noise\ngfx950 0\n", [])
        self.assertTrue(ok, message)


if __name__ == "__main__":
    unittest.main()
