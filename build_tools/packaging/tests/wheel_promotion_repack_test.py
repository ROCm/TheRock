#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests of the thread-safe helpers in wheel_promotion/repack.py."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
sys.path.insert(0, os.fspath(Path(__file__).parent.parent.parent))

from packaging.version import Version

from wheel_promotion import repack


class RewriteLinesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_rewrites_every_file_without_redirecting_stdout(self):
        first, second = self.dir / "a.txt", self.dir / "b.txt"
        first.write_text("rc1\nkeep\nrc1")
        second.write_text("rc1\n")
        stdout = sys.stdout

        def rewrite(line):
            self.assertIs(sys.stdout, stdout)
            return line.replace("rc1", "1.0")

        repack.rewrite_lines([first, second], rewrite)

        self.assertIs(sys.stdout, stdout)
        self.assertEqual(first.read_text(), "1.0\nkeep\n1.0")
        self.assertEqual(second.read_text(), "1.0\n")

    def test_a_failing_rewrite_leaves_the_file_as_it_was(self):
        path = self.dir / "a.txt"
        path.write_text("one\ntwo\n")

        def rewrite(line):
            if line.startswith("two"):
                raise ValueError("bad line")
            return line.upper()

        with self.assertRaises(ValueError):
            repack.rewrite_lines([path], rewrite)

        self.assertEqual(path.read_text(), "one\ntwo\n")


class WheelChangeExtraFilesTest(unittest.TestCase):
    def test_missing_distribution_metadata_fails_before_rewriting_module(self):
        slug = "rocm_sdk_libraries_gfx94x_dcgpu"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / f"{slug}-10.2.0"
            root.mkdir()
            with self.assertRaises(FileNotFoundError) as raised:
                repack.wheel_change_extra_files(
                    root, Version("10.2.0rc2"), Version("10.2.0")
                )
            self.assertEqual(
                Path(raised.exception.filename),
                root / f"{slug}-10.2.0rc2.dist-info" / "METADATA",
            )


class ReplaceVersionTest(unittest.TestCase):
    def test_replaces_exact_versions_but_leaves_longer_rc_numbers_alone(self):
        self.assertEqual(
            repack.replace_version(
                "Requires-Dist: rocm==10.2.0rc2 ; x\nv = '2.10.0+rocm10.2.0rc2'\nrocm==10.2.0rc21",
                "10.2.0rc2",
                "10.2.0",
            ),
            "Requires-Dist: rocm==10.2.0 ; x\nv = '2.10.0+rocm10.2.0'\nrocm==10.2.0rc21",
        )


if __name__ == "__main__":
    unittest.main()
