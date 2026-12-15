#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for promotion_common.py."""

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

from promotion_common import is_selected


class IsSelectedTest(unittest.TestCase):
    def test_everything_is_selected_without_globs(self):
        self.assertTrue(is_selected("torch-2.15.0.whl", [], []))

    def test_a_filename_must_match_an_include_glob_when_there_are_any(self):
        self.assertTrue(is_selected("torch-2.15.0.whl", ["rocm_*", "torch-2.15*"], []))
        self.assertFalse(is_selected("torch-2.14.0.whl", ["torch-2.15*"], []))

    def test_exclude_wins_over_include(self):
        self.assertFalse(is_selected("torch-2.15.0.whl", ["torch-*"], ["*2.15*"]))
        self.assertFalse(is_selected("torch-2.15.0.whl", [], ["*2.15*"]))

    def test_globs_match_the_whole_filename_and_respect_case(self):
        self.assertFalse(is_selected("torch-2.15.0.whl", ["Torch-2.15*"], []))
        self.assertFalse(is_selected("my-torch-2.15.0.whl", ["torch-2.15*"], []))


if __name__ == "__main__":
    unittest.main()
