#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests of the thread-safe helpers in wheel_promotion/repack.py."""

import io
import os
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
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

    def test_rewrites_every_line_of_every_file(self):
        first, second = self.dir / "a.txt", self.dir / "b.txt"
        first.write_text("rc1\nkeep\nrc1")
        second.write_text("rc1\n")

        repack.rewrite_lines([first, second], lambda line: line.replace("rc1", "1.0"))

        self.assertEqual(first.read_text(), "1.0\nkeep\n1.0")
        self.assertEqual(second.read_text(), "1.0\n")

    def test_does_not_touch_stdout(self):
        path = self.dir / "a.txt"
        path.write_text("rc1\n")
        out = io.StringIO()

        with redirect_stdout(out):
            repack.rewrite_lines([path], lambda line: line.upper())
            print("after")

        self.assertEqual(out.getvalue(), "after\n")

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

    def test_files_rewritten_in_parallel_keep_their_own_contents(self):
        paths = [self.dir / f"{i}.txt" for i in range(8)]
        for i, path in enumerate(paths):
            path.write_text(f"rc{i}\n" * 5000)
        errors = []

        def work(i):
            try:
                repack.rewrite_lines(
                    [paths[i]], lambda line: line.replace(f"rc{i}", f"v{i}")
                )
            except Exception as exc:  # reported through the assertion below
                errors.append(exc)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(len(paths))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        for i, path in enumerate(paths):
            self.assertEqual(path.read_text(), f"v{i}\n" * 5000)


class PromotedWheelVersionTest(unittest.TestCase):
    def test_rocm_wheel_drops_the_rc_marker(self):
        self.assertEqual(
            repack.promoted_wheel_version(Version("10.2.0rc2")),
            ("10.2.0", None),
        )

    def test_torch_wheel_drops_the_rc_marker_from_its_local_version(self):
        self.assertEqual(
            repack.promoted_wheel_version(Version("2.10.0+rocm10.2.0rc2")),
            ("2.10.0", "rocm10.2.0"),
        )

    def test_wheel_without_an_rc_marker_has_nothing_to_promote(self):
        self.assertIsNone(repack.promoted_wheel_version(Version("2.10.0+rocm10.2.0")))
        self.assertIsNone(repack.promoted_wheel_version(Version("10.2.0")))


class ReplaceVersionTest(unittest.TestCase):
    def test_replaces_the_whole_version_wherever_it_stands(self):
        self.assertEqual(
            repack.replace_version(
                "Requires-Dist: rocm==10.2.0rc2 ; x\nv = '2.10.0+rocm10.2.0rc2'",
                "10.2.0rc2",
                "10.2.0",
            ),
            "Requires-Dist: rocm==10.2.0 ; x\nv = '2.10.0+rocm10.2.0'",
        )

    def test_leaves_a_longer_rc_number_alone(self):
        self.assertEqual(
            repack.replace_version("rocm==10.2.0rc21", "10.2.0rc2", "10.2.0"),
            "rocm==10.2.0rc21",
        )

    def test_only_an_rc_after_a_digit_is_stripped(self):
        self.assertEqual(
            repack.compute_new_version_str("2.10.0+rocm10.2.0rc2"),
            "2.10.0+rocm10.2.0",
        )
        self.assertIsNone(repack.compute_new_version_str("2.10.0+arc"))


if __name__ == "__main__":
    unittest.main()
