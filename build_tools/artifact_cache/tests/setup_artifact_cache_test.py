#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for setup_artifact_cache.py; no build, network, or AWS access required.

CI runs are simulated with the local directory backend, as in
artifact_cache_test.py, whose fixtures these tests reuse.
"""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, os.fspath(Path(__file__).parent))
sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

from artifact_cache_test import BASE, LLVM, RUN_ID, CacheTestCase, make_run, sha
import setup_artifact_cache

OTHER_RUN_ID = "43936062481"


class SetupArtifactCacheTest(CacheTestCase):
    def setUp(self):
        super().setUp()
        # amd-llvm comes from one run and base from another.
        make_run(self.staging, RUN_ID)
        make_run(
            self.staging,
            OTHER_RUN_ID,
            fingerprints={stem: sha("fingerprint-" + stem[:3]) for stem in BASE},
        )
        self.assertEqual(self.record()[0], 0)
        self.assertEqual(self.record(".", run_id=OTHER_RUN_ID)[0], 0)
        self.fingerprints = self.local_fingerprints(
            {stem: sha("fingerprint-" + stem[:3]) for stem in LLVM + BASE}
        )

    def setup_cache(self, *extra: str, fingerprints: Path | None = None):
        """Run the script; return (exit code, plan, report, stderr)."""
        plan_path = self.root / "plan.json"
        argv = [
            "--fingerprints-dir", fingerprints or self.fingerprints,
            "--platform", "linux", "--index", self.index_path,
            "--plan", plan_path, *extra,
        ]  # fmt: skip
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = setup_artifact_cache.main([str(a) for a in argv])
        plan = json.loads(plan_path.read_text()) if plan_path.exists() else None
        return code, plan, out.getvalue(), err.getvalue()

    def test_hits_are_reported(self):
        """Matching fingerprints are hits in the plan and the report."""
        code, plan, report, _ = self.setup_cache(".")
        self.assertEqual(code, 0)
        self.assertEqual(plan["status"], "hit")
        self.assertIn("`amd-llvm_lib_generic` | hit | matching_index_entry", report)
        self.assertIn("`base_lib_generic` | hit | matching_index_entry", report)

    def test_misses_are_reported(self):
        """A changed fingerprint is a miss: reported, and not an error."""
        fingerprints = self.local_fingerprints({stem: sha("changed") for stem in LLVM})
        code, plan, report, _ = self.setup_cache(fingerprints=fingerprints)
        self.assertEqual(code, 0)
        self.assertEqual(plan["status"], "miss")
        self.assertIn("`amd-llvm_lib_generic` | miss | no_matching_index_entry", report)

    def test_no_fingerprints_is_a_normal_result(self):
        """A build that wrote no .fprint files has nothing to look up."""
        code, _, report, _ = self.setup_cache(fingerprints=self.local_fingerprints({}))
        self.assertEqual(code, 0)
        self.assertIn("No artifacts to look up (no_local_fingerprints)", report)

    def test_missing_fingerprints_directory_is_an_error(self):
        """No directory at all means the build was not configured."""
        code, plan, _, err = self.setup_cache(fingerprints=self.root / "missing")
        self.assertEqual(code, 2)
        self.assertIsNone(plan)
        self.assertIn("configure the build first", err)


if __name__ == "__main__":
    unittest.main()
