#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for restore_cached_artifacts.py; no build, network, or AWS access.

The fetch and CMake are replaced by fakes that act on a temporary build
directory the way the real tools do: the fetch writes a `.prebuilt` marker,
and configure rewrites the fingerprints.
"""

from collections.abc import Callable
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import restore_cached_artifacts as restore

FINGERPRINT = "f" * 64
LLVM_LIB = "amd-llvm_lib_generic"


class RestoreCachedArtifactsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.build = Path(temp.name) / "build"
        (self.build / "artifacts").mkdir(parents=True)
        for stem in (LLVM_LIB, "base_lib_generic"):
            (self.build / "artifacts" / f"{stem}.fprint").write_text(FINGERPRINT)
        # An inbound artifact restored earlier by the stage job.
        (self.build / "base" / "stage").mkdir(parents=True)
        (self.build / "base" / "stage" / "base.txt").touch()
        (self.build / "base" / "stage.prebuilt").touch()
        self.configures = 0
        self.fetched: list[list[str]] = []

    def fake_fetch(self, argv: list[str]) -> None:
        # The names file only exists during the call.
        names_file = Path(argv[argv.index("--artifacts-file") + 1])
        self.fetched.append(names_file.read_text().splitlines())
        self.llvm_stage().mkdir(parents=True, exist_ok=True)
        (self.llvm_stage() / "clang").touch()
        self.llvm_marker().touch()

    def fake_configure(self, change_fingerprint: bool = False) -> Callable[[Path], str]:
        def configure(build_dir: Path) -> str:
            self.configures += 1
            if change_fingerprint:
                (build_dir / "artifacts" / f"{LLVM_LIB}.fprint").write_text("0" * 64)
            return "--   DISABLING BUILD: Marked as pre-built\n"

        return configure

    def llvm_stage(self) -> Path:
        return self.build / "compiler" / "amd-llvm" / "stage"

    def llvm_marker(self) -> Path:
        return self.build / "compiler" / "amd-llvm" / "stage.prebuilt"

    def run_restore(
        self,
        expected: dict[str, str] | None = None,
        fetch: Callable[[list[str]], None] | None = None,
        configure: Callable[[Path], str] | None = None,
    ) -> tuple[int, str]:
        expected = {LLVM_LIB: FINGERPRINT} if expected is None else expected
        argv = [
            "--build-dir", str(self.build), "--platform", "linux",
            "--run-id", "50000000000", "--artifacts", "amd-llvm",
            "--fingerprints", json.dumps(expected),
        ]  # fmt: skip
        out = io.StringIO()
        with mock.patch.object(
            restore.artifact_manager, "main", fetch or self.fake_fetch
        ), mock.patch.object(
            restore, "configure", configure or self.fake_configure()
        ), redirect_stdout(
            out
        ):
            code = restore.main(argv)
        return code, out.getvalue()

    def test_copied_artifacts_are_restored_as_prebuilt(self):
        code, out = self.run_restore()
        self.assertEqual(code, 0)
        self.assertTrue(self.llvm_marker().exists())
        self.assertEqual(self.configures, 1)
        self.assertEqual(self.fetched, [["amd-llvm"]])

    def test_other_configured_fingerprints_restore_nothing(self):
        """The stage must have the fingerprints the cache lookup saw."""
        code, out = self.run_restore(expected={LLVM_LIB: "1" * 64})
        self.assertEqual(code, 0)
        self.assertEqual(self.fetched, [])
        self.assertEqual(self.configures, 0)
        self.assertIn("other fingerprints than the cache lookup", out)

    def test_changed_fingerprint_falls_back_to_building(self):
        """Only what the restore added is removed, then reconfigured."""
        code, out = self.run_restore(
            configure=self.fake_configure(change_fingerprint=True)
        )
        self.assertEqual(code, 0)
        self.assertFalse(self.llvm_marker().exists())
        self.assertFalse(self.llvm_stage().exists())
        self.assertTrue((self.build / "base" / "stage.prebuilt").exists())
        self.assertTrue((self.build / "base" / "stage" / "base.txt").exists())
        self.assertEqual(self.configures, 2)
        self.assertIn(f"fingerprints changed after restoring ({LLVM_LIB})", out)

    def test_failed_fetch_falls_back_to_building(self):
        for failure in (RuntimeError("no matching artifacts"), SystemExit(1)):
            with self.subTest(failure=repr(failure)):

                def failing_fetch(argv: list[str]) -> None:
                    self.fake_fetch(argv)
                    raise failure

                code, out = self.run_restore(fetch=failing_fetch)
                self.assertEqual(code, 0)
                self.assertFalse(self.llvm_marker().exists())
                self.assertIn("fetch failed", out)

    def test_fetch_without_markers_falls_back_to_building(self):
        def empty_fetch(argv: list[str]) -> None:
            pass

        code, out = self.run_restore(fetch=empty_fetch)
        self.assertEqual(code, 0)
        self.assertEqual(self.configures, 1)
        self.assertIn("fetch added no prebuilt markers", out)

    def test_failed_configure_falls_back_to_building(self):
        def configure(build_dir: Path) -> str:
            self.configures += 1
            if self.configures == 1:
                raise subprocess.CalledProcessError(1, ["cmake"])
            return ""

        code, out = self.run_restore(configure=configure)
        self.assertEqual(code, 0)
        self.assertFalse(self.llvm_marker().exists())
        self.assertEqual(self.configures, 2)
        self.assertIn("configure failed", out)

    def test_unexpected_fetch_errors_are_raised(self):
        """Bugs and environment problems stop the step instead of building."""
        for error in (ValueError("bad name"), OSError("disk full"), SystemExit(2)):
            with self.subTest(error=repr(error)):

                def failing_fetch(argv: list[str]) -> None:
                    raise error

                with self.assertRaises(type(error)):
                    self.run_restore(fetch=failing_fetch)

    def test_invalid_fingerprints_are_an_error(self):
        for value in ("not json", "{}", "[]"):
            with self.subTest(value=value):
                argv = [
                    "--build-dir", str(self.build), "--platform", "linux",
                    "--run-id", "1", "--artifacts", "amd-llvm",
                    "--fingerprints", value,
                ]  # fmt: skip
                with mock.patch("sys.stderr", io.StringIO()):
                    self.assertEqual(restore.main(argv), 2)


if __name__ == "__main__":
    unittest.main()
