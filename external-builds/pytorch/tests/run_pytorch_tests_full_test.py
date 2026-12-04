# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os
import sys
import tempfile
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, os.fspath(THIS_DIR.parent))

import run_pytorch_tests_full as m


class WheelTestSuitesTest(unittest.TestCase):
    """The named module sets test_pytorch_wheels.yml runs."""

    def setUp(self) -> None:
        # cmd_arguments validates that a real PyTorch checkout is present.
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.pytorch_dir = Path(tmp)
        test_dir = self.pytorch_dir / "test"
        test_dir.mkdir()
        (test_dir / "run_test.py").touch()

    def _parse(self, *extra: str):
        args, _ = m.cmd_arguments(
            ["--pytorch-dir", os.fspath(self.pytorch_dir), *extra]
        )
        return args

    def test_suite_expands_to_its_module_list(self):
        args = self._parse("--suite", "reduced")
        self.assertEqual(args.include, m.WHEEL_TEST_SUITES["reduced"])

    def test_suite_and_include_are_mutually_exclusive(self):
        with self.assertRaises(SystemExit):
            self._parse("--suite", "reduced", "--include", "test_nn")

    def test_include_still_works_without_a_suite(self):
        args = self._parse("--include", "test_nn")
        self.assertEqual(args.include, ["test_nn"])

    def test_no_suite_leaves_include_unset(self):
        """run_test.py then runs everything for the test config."""
        self.assertIsNone(self._parse().include)

    def test_reduced_is_a_subset_of_standard(self):
        self.assertTrue(
            set(m.WHEEL_TEST_SUITES["reduced"]) <= set(m.WHEEL_TEST_SUITES["standard"])
        )

    def test_only_standard_runs_transformers(self):
        self.assertEqual(m.WHEEL_TEST_SUITE_TRANSFORMERS, {"standard"})
        self.assertTrue(m.WHEEL_TEST_SUITE_TRANSFORMERS <= set(m.WHEEL_TEST_SUITES))


if __name__ == "__main__":
    unittest.main()
