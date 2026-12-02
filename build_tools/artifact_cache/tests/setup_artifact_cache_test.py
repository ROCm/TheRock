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
DEST_RUN_ID = "50000000000"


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
        self.summary_path = self.root / "summary.md"

    def setup_cache(self, *extra: str, fingerprints: Path | None = None):
        """Run the script; return (exit code, plan, report, stderr)."""
        plan_path = self.root / "plan.json"
        argv = [
            "--fingerprints-dir", fingerprints or self.fingerprints,
            "--platform", "linux", "--index", self.index_path,
            "--plan", plan_path, "--summary-file", self.summary_path, *extra,
        ]  # fmt: skip
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = setup_artifact_cache.main([str(a) for a in argv])
        plan = json.loads(plan_path.read_text()) if plan_path.exists() else None
        return code, plan, out.getvalue(), err.getvalue()

    def dest_files(self) -> set[str]:
        dest = self.staging / f"{DEST_RUN_ID}-linux"
        return {p.name for p in dest.iterdir()} if dest.exists() else set()

    def test_hits_are_copied_from_each_source_run(self):
        """Each hit is copied, with its checksum, from the run that produced it."""
        code, _, report, _ = self.setup_cache(".", "--copy-to-run-id", DEST_RUN_ID)
        self.assertEqual(code, 0)
        expected = {
            name
            for stem in LLVM + BASE
            for name in (f"{stem}.tar.zst", f"{stem}.tar.zst.sha256sum")
        }
        self.assertEqual(self.dest_files(), expected)
        self.assertIn("`amd-llvm_lib_generic` | copied | matching_index_entry", report)

    def test_without_a_destination_hits_are_only_reported(self):
        """An empty --copy-to-run-id, as the workflow passes, copies nothing."""
        code, plan, report, _ = self.setup_cache("--copy-to-run-id", "")
        self.assertEqual(code, 0)
        self.assertEqual(plan["status"], "hit")
        self.assertEqual(self.dest_files(), set())
        self.assertIn("`amd-llvm_lib_generic` | hit |", report)
        self.assertIn("Report only", report)

    def test_missing_source_archive_rejects_the_whole_group(self):
        """A group is reused as a whole, so one missing archive stops all of it."""
        (self.staging / f"{RUN_ID}-linux" / "amd-llvm_dev_generic.tar.zst").unlink()
        code, _, report, _ = self.setup_cache(".", "--copy-to-run-id", DEST_RUN_ID)
        self.assertEqual(code, 0)
        self.assertFalse(any(name.startswith("amd-llvm") for name in self.dest_files()))
        self.assertIn("base_lib_generic.tar.zst", self.dest_files())
        self.assertIn(
            "`amd-llvm_lib_generic` | unverified | archive_missing_in_source_run",
            report,
        )

    def test_checksum_that_differs_from_the_index_is_not_reused(self):
        """The source run's checksum must still match the digest in the index."""
        checksum = (
            self.staging / f"{RUN_ID}-linux" / "amd-llvm_lib_generic.tar.zst.sha256sum"
        )
        checksum.write_text(sha("changed") + "\n")
        code, _, report, _ = self.setup_cache("--copy-to-run-id", DEST_RUN_ID)
        self.assertEqual(code, 0)
        self.assertEqual(self.dest_files(), set())
        self.assertIn("unverified | checksum_differs_from_index", report)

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

    def test_report_is_appended_to_the_step_summary(self):
        """The step summary gets the report, with a link to each source run."""
        self.setup_cache(".", "--copy-to-run-id", DEST_RUN_ID)
        self.setup_cache(".")
        summary = self.summary_path.read_text()
        self.assertEqual(summary.count("## Artifact cache (experimental)"), 2)
        url = f"https://github.com/ROCm/TheRock/actions/runs/{OTHER_RUN_ID}"
        self.assertIn(
            "| `base_lib_generic` | copied | matching_index_entry | [", summary
        )
        self.assertIn(f"[{OTHER_RUN_ID}]({url})", summary)


if __name__ == "__main__":
    unittest.main()
