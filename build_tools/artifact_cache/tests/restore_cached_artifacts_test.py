#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for restore_cached_artifacts.py; no build, network, or AWS access.

The lookup, the fetch, and CMake are replaced by fakes that act on a temporary
build directory the way the real tools do.
"""

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import restore_cached_artifacts as restore

FINGERPRINT = "f" * 64


class RestoreCachedArtifactsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.build = Path(temp.name) / "build"
        (self.build / "artifacts").mkdir(parents=True)
        for stem in ("amd-llvm_lib_generic", "base_lib_generic"):
            (self.build / "artifacts" / f"{stem}.fprint").write_text(FINGERPRINT)
        # An inbound artifact restored earlier by the stage job.
        (self.build / "base" / "stage.prebuilt").parent.mkdir(parents=True)
        (self.build / "base" / "stage.prebuilt").touch()
        self.summary = Path(temp.name) / "summary.md"
        self.configures = 0

    def fake_lookup(self, reused: str, code: int = 0):
        def lookup(argv):
            Path(argv[argv.index("--reused-artifacts-file") + 1]).write_text(
                reused + "\n"
            )
            return code

        return lookup

    def fake_fetch(self, argv):
        marker = self.build / "compiler" / "amd-llvm" / "stage.prebuilt"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()

    def fake_configure(self, change_fingerprint: bool = False):
        def configure(build_dir):
            self.configures += 1
            if change_fingerprint:
                path = build_dir / "artifacts" / "amd-llvm_lib_generic.fprint"
                path.write_text("0" * 64)
            return "-- Including subproject amd-llvm\n--   DISABLING BUILD: Marked as pre-built\n"

        return configure

    def run_restore(self, lookup, fetch=None, configure=None):
        argv = [
            "--build-dir", str(self.build), "--stage", "compiler-runtime",
            "--platform", "linux", "--run-id", "50000000000",
            "--summary-file", str(self.summary),
        ]  # fmt: skip
        out = io.StringIO()
        with mock.patch.object(
            restore.setup_artifact_cache, "main", lookup
        ), mock.patch.object(
            restore.artifact_manager, "main", fetch or self.fake_fetch
        ), mock.patch.object(
            restore, "configure", configure or self.fake_configure()
        ), redirect_stdout(
            out
        ):
            code = restore.main(argv)
        return code, out.getvalue()

    def llvm_marker(self) -> Path:
        return self.build / "compiler" / "amd-llvm" / "stage.prebuilt"

    def test_hits_are_restored_as_prebuilt(self):
        """Restored artifacts get markers, and configure skips their builds."""
        code, out = self.run_restore(self.fake_lookup("amd-llvm"))
        self.assertEqual(code, 0)
        self.assertTrue(self.llvm_marker().exists())
        self.assertEqual(self.configures, 1)
        self.assertIn("Restored amd-llvm (1 subprojects marked as prebuilt)", out)
        self.assertIn("Restored amd-llvm", self.summary.read_text())

    def test_nothing_to_restore_leaves_the_build_alone(self):
        code, out = self.run_restore(self.fake_lookup(""))
        self.assertEqual(code, 0)
        self.assertEqual(self.configures, 0)
        self.assertIn("Nothing to restore", out)

    def test_changed_fingerprint_falls_back_to_building(self):
        """Only the markers added by the restore are removed, then reconfigured."""
        code, out = self.run_restore(
            self.fake_lookup("amd-llvm"),
            configure=self.fake_configure(change_fingerprint=True),
        )
        self.assertEqual(code, 0)
        self.assertFalse(self.llvm_marker().exists())
        self.assertTrue((self.build / "base" / "stage.prebuilt").exists())
        self.assertEqual(self.configures, 2)
        self.assertIn("fingerprints changed after restoring", out)
        self.assertIn("amd-llvm_lib_generic", out)

    def test_failed_fetch_falls_back_to_building(self):
        def failing_fetch(argv):
            self.fake_fetch(argv)
            raise RuntimeError("download failed")

        code, out = self.run_restore(self.fake_lookup("amd-llvm"), fetch=failing_fetch)
        self.assertEqual(code, 0)
        self.assertFalse(self.llvm_marker().exists())
        self.assertIn("restoring failed (download failed)", out)

    def test_lookup_errors_are_returned(self):
        """A broken index or build directory is an error, as in the lookup."""
        code, _ = self.run_restore(self.fake_lookup("", code=2))
        self.assertEqual(code, 2)
        self.assertEqual(self.configures, 0)


if __name__ == "__main__":
    unittest.main()
