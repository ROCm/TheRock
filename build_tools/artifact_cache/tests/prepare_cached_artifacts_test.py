#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for prepare_cached_artifacts.py; no network or AWS access.

CI runs are simulated with the local directory backend, as in
artifact_cache_test.py.
"""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
sys.path.insert(0, os.fspath(Path(__file__).parent))

from artifact_cache_test import BASE, LLVM, RUN_ID, CacheTestCase, make_run, sha
import prepare_cached_artifacts


class PrepareCachedArtifactsTest(CacheTestCase):
    def setUp(self):
        super().setUp()
        make_run(
            self.staging,
            fingerprints={
                **dict.fromkeys(LLVM, sha("a")),
                **dict.fromkeys(BASE, sha("b")),
            },
        )
        self.record(".")
        self.work_dir = self.root / "work"
        self.github_output = self.root / "github_output"
        self.summary = self.root / "summary.md"

    def prepare(
        self, fingerprints: dict[str, str | None], *include: str
    ) -> tuple[int, dict[str, str]]:
        argv = [
            "--fingerprints-dir", str(self.local_fingerprints(fingerprints)),
            "--platform", "linux", "--run-id", "local-run",
            "--work-dir", str(self.work_dir), "--index", str(self.index_path),
            "--summary-file", str(self.summary), *include,
        ]  # fmt: skip
        with mock.patch.dict(
            os.environ, {"GITHUB_OUTPUT": str(self.github_output)}
        ), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = prepare_cached_artifacts.main(argv)
        outputs = {}
        if self.github_output.exists():
            for line in self.github_output.read_text().splitlines():
                key, _, value = line.partition("=")
                outputs[key] = value
        return code, outputs

    def test_a_hit_is_copied_and_reported(self):
        code, outputs = self.prepare(dict.fromkeys(LLVM, sha("a")))
        self.assertEqual(code, 0)
        self.assertEqual(outputs["reused_artifacts"], "amd-llvm")
        self.assertEqual(
            json.loads(outputs["reused_fingerprints"]),
            dict.fromkeys(LLVM, sha("a")),
        )
        copied = self.staging / "local-run-linux"
        self.assertTrue((copied / "amd-llvm_lib_generic.tar.zst").exists())
        summary = self.summary.read_text()
        self.assertIn("Reused: `amd-llvm`", summary)
        # The per-artifact table is collapsed under the result line.
        self.assertLess(summary.index("Reused:"), summary.index("<details>"))
        self.assertIn("</details>", summary)
        self.assertIn(f"actions/runs/{RUN_ID}", summary)

    def test_only_the_included_artifacts_are_looked_up(self):
        """The default is amd-llvm; `base` hits too but is not looked up."""
        code, outputs = self.prepare(
            {**dict.fromkeys(LLVM, sha("a")), **dict.fromkeys(BASE, sha("b"))}
        )
        self.assertEqual(code, 0)
        self.assertEqual(outputs["reused_artifacts"], "amd-llvm")

    def test_a_miss_reuses_nothing(self):
        code, outputs = self.prepare(dict.fromkeys(LLVM, sha("changed")))
        self.assertEqual(code, 0)
        self.assertEqual(outputs["reused_artifacts"], "")
        self.assertEqual(json.loads(outputs["reused_fingerprints"]), {})
        self.assertIn("Nothing reused", self.summary.read_text())
        copied = self.staging / "local-run-linux"
        self.assertEqual(list(copied.glob("*")) if copied.exists() else [], [])

    def test_a_failed_copy_reuses_nothing(self):
        (self.staging / f"{RUN_ID}-linux" / "amd-llvm_lib_generic.tar.zst").unlink()
        code, outputs = self.prepare(dict.fromkeys(LLVM, sha("a")))
        self.assertEqual(code, 0)
        self.assertEqual(outputs["reused_artifacts"], "")
        self.assertIn("source_unavailable", self.summary.read_text())

    def test_an_invalid_index_is_an_error(self):
        self.index_path.write_text("not json")
        code, outputs = self.prepare(dict.fromkeys(LLVM, sha("a")))
        self.assertEqual(code, 2)
        self.assertEqual(outputs, {})


if __name__ == "__main__":
    unittest.main()
