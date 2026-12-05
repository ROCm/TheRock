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
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent))
sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

from artifact_cache_test import BASE, LLVM, RUN_ID, CacheTestCase, make_run, sha
import setup_artifact_cache

OTHER_RUN_ID = "43936062481"
DEST_RUN_ID = "50000000000"

# Stage "toolchain" builds amd-llvm, base, and core-hip; "emulation" builds
# rocjitsu.
TOPOLOGY = """
[build_stages.toolchain]
artifact_groups = ["toolchain"]
[build_stages.emulation]
artifact_groups = ["emulation"]
[artifact_groups.toolchain]
type = "generic"
[artifact_groups.emulation]
type = "generic"
[artifacts.amd-llvm]
artifact_group = "toolchain"
[artifacts.base]
artifact_group = "toolchain"
[artifacts.core-hip]
artifact_group = "toolchain"
[artifacts.rocjitsu]
artifact_group = "emulation"
"""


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
        self.topology_path = self.root / "BUILD_TOPOLOGY.toml"
        self.topology_path.write_text(TOPOLOGY)
        self.cached_stages_path = self.root / "cached_stages.txt"
        # The configured build provides amd-llvm and base, not core-hip.
        self.write_manifest("amd-llvm", "base")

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

    def write_manifest(self, *artifacts: str) -> None:
        """Write artifact_subprojects.json, as configuring the build does."""
        manifest = {name: [name] for name in artifacts}
        (self.root / "artifact_subprojects.json").write_text(json.dumps(manifest))

    def setup_stage(self, stage: str, *extra: str, copy: bool = True, **kwargs):
        """Run the script for a whole stage; return its results and cached stages."""
        copy_args = ["--copy-to-run-id", DEST_RUN_ID] if copy else []
        code, plan, report, err = self.setup_cache(
            "--stage", stage, "--topology", self.topology_path,
            "--cached-stages-file", self.cached_stages_path, *copy_args, *extra,
            **kwargs,
        )  # fmt: skip
        cached = (
            self.cached_stages_path.read_text().split()
            if self.cached_stages_path.exists()
            else []
        )
        return code, cached, report, err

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

    def test_stage_is_skipped_when_every_artifact_is_copied(self):
        """A stage whose artifacts all hit is copied and listed as cached.

        core-hip is in the stage, but this build does not provide it, so it
        does not count.
        """
        code, cached, report, _ = self.setup_stage("toolchain")
        self.assertEqual(code, 0)
        self.assertEqual(cached, ["toolchain"])
        self.assertIn("amd-llvm_lib_generic.tar.zst", self.dest_files())
        self.assertIn("base_lib_generic.tar.zst", self.dest_files())
        self.assertIn("**toolchain:** all 2 artifacts copied; **skipped**.", report)
        self.assertIn(f"Hits are copied into run {DEST_RUN_ID}.", report)

    def test_artifact_without_fingerprint_means_the_stage_is_built(self):
        """core-hip is provided but has no .fprint: nothing is copied."""
        self.write_manifest("amd-llvm", "base", "core-hip")
        code, cached, report, _ = self.setup_stage("toolchain")
        self.assertEqual(code, 0)
        self.assertEqual(cached, [])
        self.assertEqual(self.dest_files(), set())
        self.assertIn("2 of 3 artifacts can be reused", report)
        self.assertIn("7 archives: 7 hit.", report)
        self.assertIn("Nothing copied: the stage is built.", report)
        self.assertIn("`core-hip` (no_fingerprint)", report)
        self.assertIn("| `core-hip_*` | miss | no_fingerprint | |", report)

    def test_miss_means_the_stage_is_built(self):
        """One changed fingerprint is enough to build the stage."""
        fingerprints = self.local_fingerprints(
            {stem: sha("changed") for stem in LLVM}
            | {stem: sha("fingerprint-" + stem[:3]) for stem in BASE}
        )
        code, cached, report, _ = self.setup_stage(
            "toolchain", fingerprints=fingerprints
        )
        self.assertEqual(code, 0)
        self.assertEqual(cached, [])
        self.assertEqual(self.dest_files(), set())
        self.assertIn("`amd-llvm` (miss: no_matching_index_entry)", report)

    def test_report_only_never_skips_a_stage(self):
        """Without a destination run, a stage that would hit is still built."""
        code, cached, report, _ = self.setup_stage("toolchain", copy=False)
        self.assertEqual(code, 0)
        self.assertEqual(cached, [])
        self.assertIn("all 2 artifacts hit, but report only; built.", report)

    def test_failed_copy_means_the_stage_is_built(self):
        """A stage is skipped only if its artifacts really were copied."""
        with mock.patch.object(
            setup_artifact_cache, "copy_single_artifact", return_value=False
        ):
            code, cached, report, err = self.setup_stage("toolchain")
        self.assertEqual(code, 1)
        self.assertEqual(cached, [])
        self.assertIn("(copy_failed)", report)
        self.assertIn("failed to copy", err)

    def test_only_the_stage_artifacts_are_considered(self):
        """Other stages' artifacts in the build are neither reported nor copied."""
        self.write_manifest("amd-llvm", "base", "rocjitsu")
        code, cached, report, _ = self.setup_stage("emulation")
        self.assertEqual(code, 0)
        self.assertEqual(cached, [])
        self.assertEqual(self.dest_files(), set())
        self.assertNotIn("amd-llvm_lib_generic", report)
        self.assertIn("`rocjitsu` (no_fingerprint)", report)

    def reuse_artifacts(self, *extra: str, **kwargs):
        """Run for a stage that is built, reusing artifacts one by one."""
        reused_path = self.root / "reused.txt"
        code, cached, report, err = self.setup_stage(
            "toolchain",
            "--reuse-artifacts",
            "--reused-artifacts-file",
            str(reused_path),
            *extra,
            **kwargs,
        )
        reused = reused_path.read_text().strip() if reused_path.exists() else None
        return code, cached, reused, report, err

    def test_reuse_copies_the_hits_of_a_partly_cached_stage(self):
        """core-hip has no fingerprint, yet amd-llvm and base are reused."""
        self.write_manifest("amd-llvm", "base", "core-hip")
        code, cached, reused, report, _ = self.reuse_artifacts()
        self.assertEqual(code, 0)
        self.assertEqual(cached, [])
        self.assertEqual(reused, "amd-llvm,base")
        self.assertIn("amd-llvm_lib_generic.tar.zst", self.dest_files())
        self.assertIn("base_lib_generic.tar.zst", self.dest_files())
        self.assertIn(
            "**toolchain:** 2 of 3 artifacts reused; built: `core-hip` "
            "(no_fingerprint).",
            report,
        )

    def test_reuse_leaves_out_artifacts_that_missed(self):
        """A miss is built; the artifacts that hit are still reused."""
        fingerprints = self.local_fingerprints(
            {stem: sha("changed") for stem in LLVM}
            | {stem: sha("fingerprint-" + stem[:3]) for stem in BASE}
        )
        code, _, reused, _, _ = self.reuse_artifacts(fingerprints=fingerprints)
        self.assertEqual(code, 0)
        self.assertEqual(reused, "base")
        self.assertFalse(any(n.startswith("amd-llvm") for n in self.dest_files()))

    def test_reuse_failed_copy_is_built_not_an_error(self):
        """Without its archives an artifact is simply built."""
        with mock.patch.object(
            setup_artifact_cache, "copy_single_artifact", return_value=False
        ):
            code, cached, reused, report, err = self.reuse_artifacts()
        self.assertEqual(code, 0)
        self.assertEqual(cached, [])
        self.assertEqual(reused, "")
        self.assertIn("(copy_failed)", report)
        self.assertIn("WARNING: failed to copy", err)

    def test_unknown_stage_is_an_error(self):
        code, cached, _, err = self.setup_stage("no-such-stage")
        self.assertEqual(code, 2)
        self.assertEqual(cached, [])
        self.assertIn("Unknown build stage", err)


if __name__ == "__main__":
    unittest.main()
