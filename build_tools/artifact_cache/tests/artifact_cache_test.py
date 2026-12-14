#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Artifact cache tests; no build, network, or AWS credentials required.

CI runs are simulated with the local directory backend, which reads the same
layout as S3: {staging}/{run_id}-{platform}/{artifact files}.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager, redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from urllib.parse import urlsplit
from urllib.request import url2pathname

from boto3.exceptions import S3UploadFailedError
from botocore.client import BaseClient
from botocore.exceptions import ClientError

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
sys.path.insert(0, os.fspath(Path(__file__).resolve().parent.parent.parent))

import artifact_cache
import artifact_manager
from artifact_cache import (
    CacheError,
    CacheIndex,
    LocalDirectoryBackend,
    S3Backend,
    lookup_artifacts_by_fingerprint,
    main,
)
from _therock_utils.workflow_outputs import WorkflowOutputRoot


LLVM = [f"amd-llvm_{c}_generic" for c in ("dbg", "dev", "doc", "lib", "run")]
BASE = [f"base_{c}_generic" for c in ("dev", "lib")]
RUN_ID = "43936062480"
ARCHIVE_BYTES = b"archive"


def sha(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()


def archive_digest() -> str:
    """Return the SHA-256 of the content that make_run gives every archive."""
    return hashlib.sha256(ARCHIVE_BYTES).hexdigest()


def make_run(
    staging: Path,
    run_id: str = RUN_ID,
    platform: str = "linux",
    fingerprints: dict[str, str | None] | None = None,
    suffix: str = ".tar.zst",
) -> Path:
    """Create a fake CI run. A None fingerprint means no .fprint file."""
    if fingerprints is None:
        fingerprints = {stem: sha("fingerprint-" + stem[:3]) for stem in LLVM}
    run_dir = staging / f"{run_id}-{platform}"
    run_dir.mkdir(parents=True, exist_ok=True)
    for stem, fingerprint in fingerprints.items():
        archive = stem + suffix
        (run_dir / archive).write_bytes(ARCHIVE_BYTES)
        (run_dir / (archive + ".sha256sum")).write_text(
            f"{archive_digest()}  {archive}\n"
        )
        if fingerprint is not None:
            (run_dir / (stem + ".fprint")).write_text(fingerprint + "\n")
    return run_dir


class CacheTestCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.staging = self.root / "staging"
        self.index_path = self.root / "index.json"
        self.index_path.write_text('{"schema_version": 2, "entries": []}\n')
        env = mock.patch.dict(
            os.environ, {"THEROCK_LOCAL_STAGING_DIR": str(self.staging)}
        )
        env.start()
        self.addCleanup(env.stop)

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main([str(a) for a in argv])
        return code, out.getvalue(), err.getvalue()

    def record(self, *extra: str, run_id: str = RUN_ID, platform: str = "linux"):
        return self.run_cli(
            "record", "--index", self.index_path, "--run-id", run_id,
            "--platform", platform, *extra,
        )  # fmt: skip

    def lookup(self, fingerprints_dir: Path, *extra: str, platform: str = "linux"):
        output = self.root / "plan.json"
        code, out, err = self.run_cli(
            "lookup", "--index", self.index_path, "--fingerprints-dir", fingerprints_dir,
            "--platform", platform, "--output", output, *extra,
        )  # fmt: skip
        plan = json.loads(output.read_text()) if output.exists() else None
        return code, plan

    def index(self) -> dict:
        return json.loads(self.index_path.read_text())

    def local_fingerprints(self, fingerprints: dict[str, str | None]) -> Path:
        directory = self.root / f"local-{len(list(self.root.glob('local-*')))}"
        directory.mkdir()
        for stem, fingerprint in fingerprints.items():
            if fingerprint is not None:
                (directory / (stem + ".fprint")).write_text(fingerprint + "\n")
        return directory

    def statuses(self, plan: dict) -> dict[str, tuple[str, str]]:
        return {
            f"{a['name']}_{a['component']}_{a['target']}": (a["status"], a["reason"])
            for a in plan["artifacts"]
        }


class RecordTest(CacheTestCase):
    def test_default_records_only_amd_llvm(self):
        make_run(
            self.staging,
            fingerprints={
                **dict.fromkeys(LLVM, sha("a")),
                **dict.fromkeys(BASE, sha("b")),
            },
        )
        code, out, _ = self.record()
        self.assertEqual(code, 0)
        self.assertIn("5 added", out)
        entries = self.index()["entries"]
        self.assertEqual({e["name"] for e in entries}, {"amd-llvm"})
        self.assertEqual(
            {e["component"] for e in entries}, {"dbg", "dev", "doc", "lib", "run"}
        )
        entry = next(e for e in entries if e["component"] == "lib")
        archive = "amd-llvm_lib_generic.tar.zst"
        self.assertEqual(entry["platform"], "linux")
        self.assertEqual(entry["target"], "generic")
        self.assertEqual(entry["fingerprint"], sha("a"))
        self.assertEqual(
            entry["provenance"], {"repository": "ROCm/TheRock", "run_id": RUN_ID}
        )
        self.assertEqual(entry["outputs"][0]["key"], archive)
        self.assertEqual(entry["outputs"][0]["digest"], archive_digest())
        run_dir = self.staging / f"{RUN_ID}-linux"
        self.assertEqual(
            (
                entry["outputs"][0]["uri"],
                entry["outputs"][0]["checksum_uri"],
                entry["fingerprint_uri"],
            ),
            (
                (run_dir / archive).resolve().as_uri(),
                (run_dir / (archive + ".sha256sum")).resolve().as_uri(),
                (run_dir / "amd-llvm_lib_generic.fprint").resolve().as_uri(),
            ),
        )
        self.assertEqual(self.index()["status"], "prototype")

    def test_include_and_exclude_patterns_select_other_artifacts(self):
        make_run(
            self.staging,
            fingerprints={
                **dict.fromkeys(LLVM, sha("a")),
                **dict.fromkeys(BASE, sha("b")),
            },
        )
        code, _, _ = self.record("base")
        self.assertEqual(code, 0)
        self.assertEqual({e["name"] for e in self.index()["entries"]}, {"base"})
        code, _, _ = self.record(".", "--exclude", "_dbg_", "_doc_")
        self.assertEqual(code, 0)
        recorded = {(e["name"], e["component"]) for e in self.index()["entries"]}
        self.assertIn(("amd-llvm", "lib"), recorded)
        self.assertIn(("base", "dev"), recorded)
        self.assertNotIn(("amd-llvm", "dbg"), recorded)
        self.assertNotIn(("amd-llvm", "doc"), recorded)

    def test_repeating_a_record_leaves_the_index_unchanged(self):
        make_run(self.staging)
        self.record()
        before = self.index_path.read_bytes()
        code, out, _ = self.record(run_id=RUN_ID)
        self.assertEqual(code, 0)
        self.assertIn("5 already indexed; index unchanged", out)
        self.assertEqual(self.index_path.read_bytes(), before)

    def test_matching_fingerprints_keep_the_original_run(self):
        make_run(self.staging)
        self.record()
        make_run(self.staging, run_id="43936062999")
        code, out, _ = self.record(run_id="43936062999")
        self.assertEqual(code, 0)
        self.assertEqual(
            {e["provenance"]["run_id"] for e in self.index()["entries"]}, {RUN_ID}
        )

    def test_changed_fingerprint_replaces_only_that_artifact_and_platform(self):
        make_run(
            self.staging,
            fingerprints={
                **dict.fromkeys(LLVM, sha("a")),
                **dict.fromkeys(BASE, sha("b")),
            },
        )
        make_run(
            self.staging, platform="windows", fingerprints=dict.fromkeys(LLVM, sha("w"))
        )
        self.record(".")
        self.record(platform="windows")
        make_run(
            self.staging,
            run_id="43936062999",
            fingerprints=dict.fromkeys(LLVM, sha("new")),
        )
        code, out, _ = self.record(run_id="43936062999")
        self.assertEqual(code, 0)
        self.assertIn("5 replaced", out)
        by_key = {
            (e["platform"], e["name"], e["component"]): e
            for e in self.index()["entries"]
        }
        self.assertEqual(len(by_key), 12)
        for component in ("dbg", "dev", "doc", "lib", "run"):
            replaced = by_key["linux", "amd-llvm", component]
            self.assertEqual(replaced["fingerprint"], sha("new"))
            self.assertEqual(replaced["provenance"]["run_id"], "43936062999")
            self.assertEqual(
                by_key["windows", "amd-llvm", component]["fingerprint"], sha("w")
            )
        self.assertEqual(by_key["linux", "base", "lib"]["fingerprint"], sha("b"))
        self.assertEqual(by_key["linux", "base", "lib"]["provenance"]["run_id"], RUN_ID)

    def test_epoch_is_recorded_when_given(self):
        make_run(self.staging)
        self.record("--epoch", "7")
        self.assertEqual({e["epoch"] for e in self.index()["entries"]}, {"7"})

    def make_run_with_unfingerprinted_base(self):
        make_run(
            self.staging,
            fingerprints={**dict.fromkeys(LLVM, sha("a")), **dict.fromkeys(BASE, None)},
        )

    def test_artifacts_without_fingerprints_are_skipped_and_counted(self):
        self.make_run_with_unfingerprinted_base()
        code, out, _ = self.record(".")
        self.assertEqual(code, 0)
        self.assertIn("Skipped 2 artifacts (no_fingerprint); use --verbose", out)
        self.assertNotIn("base_dev_generic", out)
        self.assertEqual({e["name"] for e in self.index()["entries"]}, {"amd-llvm"})

    def test_verbose_lists_each_skipped_artifact(self):
        self.make_run_with_unfingerprinted_base()
        code, out, _ = self.record(".", "--verbose")
        self.assertEqual(code, 0)
        self.assertIn("Skipped base_dev_generic: no_fingerprint", out)
        self.assertIn("Skipped base_lib_generic: no_fingerprint", out)
        self.assertNotIn("use --verbose", out)

    def test_nothing_is_reported_when_no_artifact_is_skipped(self):
        make_run(self.staging)
        _, out, _ = self.record()
        self.assertNotIn("Skipped", out)

    def test_fingerprint_without_a_checksum_is_an_error(self):
        run_dir = make_run(self.staging)
        (run_dir / "amd-llvm_dbg_generic.tar.zst.sha256sum").unlink()
        before = self.index_path.read_bytes()
        code, _, err = self.record()
        self.assertEqual(code, 2)
        self.assertIn("amd-llvm_dbg_generic has a fingerprint but no checksum", err)
        self.assertEqual(self.index_path.read_bytes(), before)

    def test_run_without_any_fingerprints_is_an_error(self):
        make_run(self.staging, fingerprints=dict.fromkeys(LLVM, None))
        code, _, err = self.record()
        self.assertEqual(code, 2)
        self.assertIn("No artifacts with fingerprints", err)

    def test_components_must_share_a_fingerprint_and_the_index_is_kept(self):
        fingerprints = dict.fromkeys(LLVM, sha("a"))
        fingerprints["amd-llvm_lib_generic"] = sha("different")
        make_run(self.staging, fingerprints=fingerprints)
        before = self.index_path.read_bytes()
        code, _, err = self.record()
        self.assertEqual(code, 2)
        self.assertIn("record all components together", err)
        self.assertEqual(self.index_path.read_bytes(), before)

    def test_updating_part_of_a_group_is_rejected(self):
        make_run(self.staging)
        self.record()
        make_run(
            self.staging,
            run_id="43936062999",
            fingerprints=dict.fromkeys(LLVM, sha("new")),
        )
        before = self.index_path.read_bytes()
        code, _, err = self.record("amd-llvm_lib", run_id="43936062999")
        self.assertEqual(code, 2)
        self.assertIn("record all components together", err)
        self.assertEqual(self.index_path.read_bytes(), before)

    def test_invalid_fingerprint_is_an_error(self):
        make_run(
            self.staging,
            fingerprints={
                **dict.fromkeys(LLVM, sha("a")),
                "amd-llvm_lib_generic": "not-a-hash",
            },
        )
        code, _, err = self.record()
        self.assertEqual(code, 2)
        self.assertIn("lowercase SHA-256", err)

    def read_checksum(self, text: str) -> str:
        archive = "amd-llvm_lib_generic.tar.zst"
        path = self.root / (archive + ".sha256sum")
        path.write_text(text)
        return artifact_cache.read_checksum(path, archive)

    def test_checksum_file_may_hold_only_the_digest(self):
        self.assertEqual(self.read_checksum(sha("x") + "\n"), sha("x"))

    def test_checksum_file_may_name_the_archive(self):
        archive = "amd-llvm_lib_generic.tar.zst"
        self.assertEqual(self.read_checksum(f"{sha('x')} *{archive}\n"), sha("x"))
        self.assertEqual(self.read_checksum(f"{sha('x')}  {archive}\n"), sha("x"))

    def test_checksum_file_for_another_archive_is_rejected(self):
        with self.assertRaisesRegex(CacheError, "Checksum filename mismatch"):
            self.read_checksum(f"{sha('x')}  other.tar.zst\n")

    def test_malformed_checksum_files_are_rejected(self):
        with self.assertRaisesRegex(CacheError, "Invalid checksum file"):
            self.read_checksum("a b c\n")
        with self.assertRaisesRegex(CacheError, "Empty checksum file"):
            self.read_checksum("\n")
        with self.assertRaisesRegex(CacheError, "lowercase SHA-256"):
            self.read_checksum("XYZ\n")

    def test_xz_archives_are_supported(self):
        make_run(self.staging, suffix=".tar.xz")
        self.record()
        self.assertEqual(
            {e["outputs"][0]["key"] for e in self.index()["entries"]},
            {stem + ".tar.xz" for stem in LLVM},
        )

    def test_a_missing_index_is_created(self):
        make_run(self.staging)
        self.index_path.unlink()
        code, _, _ = self.record()
        self.assertEqual(code, 0)
        self.assertEqual(len(self.index()["entries"]), 5)

    def test_run_id_must_be_numeric(self):
        code, _, err = self.record(run_id="abc")
        self.assertEqual(code, 2)
        self.assertIn("run-id must be numeric", err)

    def test_repository_comes_from_the_flag_then_the_environment(self):
        make_run(self.staging)
        with mock.patch.dict(os.environ, {"GITHUB_REPOSITORY": "env-owner/env-repo"}):
            self.record()
            self.assertEqual(
                {e["provenance"]["repository"] for e in self.index()["entries"]},
                {"env-owner/env-repo"},
            )
            self.index_path.write_text('{"schema_version": 2, "entries": []}\n')
            self.record("--run-github-repo", "flag-owner/flag-repo")
            self.assertEqual(
                {e["provenance"]["repository"] for e in self.index()["entries"]},
                {"flag-owner/flag-repo"},
            )

    def test_invalid_repository_is_an_error(self):
        make_run(self.staging)
        code, _, err = self.record("--run-github-repo", "not-a-repository")
        self.assertEqual(code, 2)
        self.assertIn("owner/repository", err)

    def test_record_gets_its_source_backend_from_artifact_manager(self):
        make_run(self.staging)
        real = artifact_cache._create_source_backend
        with mock.patch.object(
            artifact_cache, "_create_source_backend", wraps=real
        ) as create_backend:
            self.record("--run-github-repo", "flag-owner/flag-repo")
        create_backend.assert_called_once_with(
            platform="linux",
            source_run_id=RUN_ID,
            source_repository="flag-owner/flag-repo",
            local_staging_dir=None,
        )

    def test_s3_locations_are_public_https_urls(self):
        root = WorkflowOutputRoot(
            bucket="therock-ci-artifacts",
            external_repo="",
            run_id=RUN_ID,
            platform="linux",
        )
        self.assertEqual(
            artifact_cache.archive_uri(S3Backend(root), "amd-llvm_lib_generic.tar.zst"),
            "https://therock-ci-artifacts.s3.amazonaws.com/43936062480-linux/amd-llvm_lib_generic.tar.zst",
        )


class LookupTest(CacheTestCase):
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

    def test_hit_requires_every_component(self):
        code, plan = self.lookup(self.local_fingerprints(dict.fromkeys(LLVM, sha("a"))))
        self.assertEqual(code, 0)
        self.assertEqual((plan["status"], plan["action"]), ("hit", "populate"))
        self.assertEqual(plan["plan_version"], 1)
        self.assertEqual(len(plan["artifacts"]), 5)
        for artifact in plan["artifacts"]:
            self.assertEqual(artifact["status"], "hit")
            self.assertEqual(artifact["provenance"]["run_id"], RUN_ID)
            self.assertEqual(len(artifact["outputs"]), 1)

    def test_empty_fingerprints_directory_is_a_miss(self):
        code, plan = self.lookup(self.local_fingerprints({}))
        self.assertEqual(code, 0)
        self.assertEqual((plan["status"], plan["action"]), ("miss", "build"))
        self.assertEqual(plan["reason"], "no_local_fingerprints")
        self.assertEqual(plan["artifacts"], [])

    def test_empty_fingerprints_directory_is_named_in_the_output(self):
        directory = self.local_fingerprints({})
        output = self.root / "plan.json"
        _, out, _ = self.run_cli(
            "lookup", "--index", self.index_path, "--fingerprints-dir", directory,
            "--platform", "linux", "--output", output,
        )  # fmt: skip
        self.assertIn(f"No selected fingerprints in {directory}", out)

    def test_every_output_line_is_tagged(self):
        """CI logs are searched for `[artifact-cache]`."""
        _, out, _ = self.run_cli(
            "lookup", "--index", self.index_path,
            "--fingerprints-dir", self.local_fingerprints({}),
            "--platform", "linux", "--output", self.root / "plan.json",
        )  # fmt: skip
        _, _, err = self.record(run_id="abc")
        lines = (out + err).splitlines()
        self.assertGreater(len(lines), 1)
        for line in lines:
            self.assertTrue(line.startswith("[artifact-cache] "), line)

    def test_indexed_components_missing_locally_are_misses(self):
        fingerprints = dict.fromkeys(LLVM[:3], sha("a"))
        _, plan = self.lookup(self.local_fingerprints(fingerprints))
        statuses = self.statuses(plan)
        self.assertEqual(len(statuses), 5)
        self.assertEqual(
            statuses["amd-llvm_run_generic"], ("miss", "missing_expected_fingerprint")
        )
        self.assertEqual(statuses["amd-llvm_dbg_generic"], ("miss", "incomplete_group"))

    def test_artifacts_the_build_does_not_produce_are_not_checked(self):
        directory = self.local_fingerprints(dict.fromkeys(LLVM, sha("a")))
        _, plan = self.lookup(directory, ".")  # The index also holds base.
        self.assertEqual({a["name"] for a in plan["artifacts"]}, {"amd-llvm"})
        self.assertEqual((plan["status"], plan["action"]), ("hit", "populate"))

    def test_incomplete_group_is_still_detected_with_a_broad_pattern(self):
        fingerprints = dict.fromkeys(LLVM, sha("a"))
        fingerprints["amd-llvm_dbg_generic"] = None
        _, plan = self.lookup(self.local_fingerprints(fingerprints), ".")
        self.assertEqual({a["name"] for a in plan["artifacts"]}, {"amd-llvm"})
        self.assertEqual(plan["status"], "miss")
        self.assertEqual(
            self.statuses(plan)["amd-llvm_dbg_generic"],
            ("miss", "missing_expected_fingerprint"),
        )

    def test_a_group_found_only_through_excluded_files_is_not_checked(self):
        directory = self.local_fingerprints({"amd-llvm_dbg_generic": sha("a")})
        _, plan = self.lookup(directory, "--exclude", "_dbg_")
        self.assertEqual(plan["artifacts"], [])
        self.assertEqual(plan["reason"], "no_artifacts_selected")

    def test_changed_fingerprints_miss(self):
        _, plan = self.lookup(
            self.local_fingerprints(dict.fromkeys(LLVM, sha("other")))
        )
        self.assertEqual(plan["status"], "miss")
        self.assertEqual(
            set(self.statuses(plan).values()), {("miss", "no_matching_index_entry")}
        )
        self.assertNotIn("outputs", plan["artifacts"][0])

    def test_incomplete_group_never_allows_partial_reuse(self):
        fingerprints = dict.fromkeys(LLVM, sha("a"))
        fingerprints["amd-llvm_dbg_generic"] = None
        _, plan = self.lookup(self.local_fingerprints(fingerprints))
        statuses = self.statuses(plan)
        self.assertEqual(plan["status"], "miss")
        self.assertEqual(
            statuses["amd-llvm_dbg_generic"], ("miss", "missing_expected_fingerprint")
        )
        for stem in LLVM[1:]:
            self.assertEqual(statuses[stem], ("miss", "incomplete_group"))
            self.assertNotIn(
                "outputs",
                next(
                    a for a in plan["artifacts"] if a["component"] == stem.split("_")[1]
                ),
            )

    def test_extra_local_component_that_is_not_indexed_misses(self):
        fingerprints = {
            **dict.fromkeys(LLVM, sha("a")),
            "amd-llvm_sys_generic": sha("a"),
        }
        _, plan = self.lookup(self.local_fingerprints(fingerprints))
        self.assertEqual(plan["status"], "miss")
        self.assertEqual(
            self.statuses(plan)["amd-llvm_lib_generic"], ("miss", "incomplete_group")
        )

    def test_inconsistent_fingerprints_in_one_group_miss(self):
        fingerprints = dict.fromkeys(LLVM, sha("a"))
        fingerprints["amd-llvm_run_generic"] = sha("stale")
        _, plan = self.lookup(self.local_fingerprints(fingerprints))
        statuses = self.statuses(plan)
        self.assertEqual(plan["status"], "miss")
        self.assertEqual(
            statuses["amd-llvm_lib_generic"],
            ("miss", "inconsistent_group_fingerprints"),
        )
        self.assertEqual(
            statuses["amd-llvm_run_generic"], ("miss", "no_matching_index_entry")
        )

    def test_invalid_fingerprint_file_is_a_miss(self):
        directory = self.local_fingerprints(dict.fromkeys(LLVM, sha("a")))
        (directory / "amd-llvm_lib_generic.fprint").write_text("garbage\n")
        _, plan = self.lookup(directory)
        self.assertEqual(
            self.statuses(plan)["amd-llvm_lib_generic"],
            ("miss", "invalid_expected_fingerprint"),
        )
        self.assertEqual(plan["status"], "miss")

    def test_other_artifacts_need_include_patterns(self):
        directory = self.local_fingerprints(
            {**dict.fromkeys(LLVM, sha("a")), **dict.fromkeys(BASE, sha("b"))}
        )
        _, plan = self.lookup(directory)
        self.assertEqual({a["name"] for a in plan["artifacts"]}, {"amd-llvm"})
        self.assertEqual(plan["includes"], ["amd-llvm"])
        _, plan = self.lookup(directory, "base")
        self.assertEqual({a["name"] for a in plan["artifacts"]}, {"base"})
        self.assertEqual(plan["status"], "hit")
        _, plan = self.lookup(directory, ".")
        self.assertEqual(len(plan["artifacts"]), 7)
        self.assertEqual(plan["status"], "hit")

    def test_exclude_removes_artifacts_from_the_plan(self):
        directory = self.local_fingerprints(
            {s: sha("a") for s in LLVM if "_dbg_" not in s}
        )
        _, plan = self.lookup(directory)
        self.assertEqual(plan["status"], "miss")  # The index still has dbg.
        _, plan = self.lookup(directory, "--exclude", "_dbg_")
        self.assertEqual(plan["status"], "hit")
        self.assertEqual(plan["excludes"], ["_dbg_"])
        self.assertEqual(len(plan["artifacts"]), 4)

    def test_groups_are_independent(self):
        directory = self.local_fingerprints(
            {**dict.fromkeys(LLVM, sha("a")), **dict.fromkeys(BASE, sha("changed"))}
        )
        _, plan = self.lookup(directory, ".")
        statuses = self.statuses(plan)
        self.assertEqual(plan["status"], "miss")
        self.assertEqual(
            statuses["amd-llvm_lib_generic"], ("hit", "matching_index_entry")
        )
        self.assertEqual(
            statuses["base_lib_generic"], ("miss", "no_matching_index_entry")
        )

    def test_entries_for_other_platforms_do_not_match(self):
        make_run(
            self.staging, platform="windows", fingerprints=dict.fromkeys(LLVM, sha("w"))
        )
        self.record(platform="windows")
        directory = self.local_fingerprints(dict.fromkeys(LLVM, sha("w")))
        _, plan = self.lookup(directory, platform="linux")
        self.assertEqual(plan["status"], "miss")
        _, plan = self.lookup(directory, platform="windows")
        self.assertEqual(plan["status"], "hit")

    def test_no_selected_artifacts_is_a_miss(self):
        directory = self.local_fingerprints(dict.fromkeys(LLVM, sha("a")))
        _, plan = self.lookup(directory, "nothing-matches-this")
        self.assertEqual(
            (plan["status"], plan["reason"]), ("miss", "no_artifacts_selected")
        )
        self.assertEqual(plan["artifacts"], [])

    def test_epoch_is_checked_only_when_both_sides_have_one(self):
        directory = self.local_fingerprints(dict.fromkeys(LLVM, sha("a")))
        _, plan = self.lookup(directory, "--epoch", "3")  # Index has no epoch.
        self.assertEqual(plan["status"], "hit")
        make_run(
            self.staging,
            run_id="43936062999",
            fingerprints=dict.fromkeys(LLVM, sha("e")),
        )
        self.record("--epoch", "2", run_id="43936062999")
        directory = self.local_fingerprints(dict.fromkeys(LLVM, sha("e")))
        _, plan = self.lookup(directory, "--epoch", "2")
        self.assertEqual(plan["status"], "hit")
        _, plan = self.lookup(directory, "--epoch", "3")
        self.assertEqual(
            set(self.statuses(plan).values()), {("miss", "epoch_mismatch")}
        )
        _, plan = self.lookup(directory)
        self.assertEqual(plan["status"], "hit")

    def test_unsuccessful_lookup_removes_an_old_plan(self):
        directory = self.local_fingerprints(dict.fromkeys(LLVM, sha("a")))
        _, plan = self.lookup(directory)
        self.assertEqual(plan["status"], "hit")
        self.index_path.write_text("not json")
        code, plan = self.lookup(directory)
        self.assertEqual(code, 2)
        self.assertIsNone(plan)

    def test_plan_may_not_overwrite_the_index(self):
        code, _, err = self.run_cli(
            "lookup", "--index", self.index_path, "--fingerprints-dir", self.root,
            "--platform", "linux", "--output", self.index_path,
        )  # fmt: skip
        self.assertEqual(code, 2)
        self.assertIn("must not overwrite the index", err)

    def test_lookup_function_leaves_the_index_unchanged(self):
        index = artifact_cache.load_index(self.index_path)
        before = json.dumps(artifact_cache.to_json(index))
        lookup_artifacts_by_fingerprint(
            index, self.local_fingerprints({}), "linux", ["."], []
        )
        self.assertEqual(json.dumps(artifact_cache.to_json(index)), before)


class IndexTest(CacheTestCase):
    def entry(self, **overrides) -> dict:
        archive = "amd-llvm_lib_generic.tar.zst"
        entry = {
            "platform": "linux",
            "name": "amd-llvm",
            "component": "lib",
            "target": "generic",
            "fingerprint": sha("a"),
            "fingerprint_uri": "https://example.com/amd-llvm_lib_generic.fprint",
            "provenance": {"repository": "ROCm/TheRock", "run_id": RUN_ID},
            "outputs": [
                {
                    "key": archive,
                    "uri": "https://example.com/" + RUN_ID + "-linux/" + archive,
                    "checksum_uri": "https://example.com/" + archive + ".sha256sum",
                    "digest": sha("d"),
                }
            ],
        }
        entry.update(overrides)
        return entry

    def load(self, *entries: dict, schema_version: int = 2) -> CacheIndex:
        self.index_path.write_text(
            json.dumps({"schema_version": schema_version, "entries": list(entries)})
        )
        return artifact_cache.load_index(self.index_path)

    def test_valid_entries_load(self):
        index = self.load(self.entry(), self.entry(component="dev", outputs=[{
            "key": "amd-llvm_dev_generic.tar.xz",
            "uri": "file:///cache/amd-llvm_dev_generic.tar.xz",
            "checksum_uri": "s3://cache/sums/amd-llvm_dev_generic.tar.xz.sha256sum",
            "digest": sha("d"),
        }]))  # fmt: skip
        self.assertEqual(len(index.entries), 2)
        self.assertEqual(index.status, "prototype")

    def test_invalid_entries_are_rejected(self):
        archive = "amd-llvm_lib_generic.tar.zst"
        output = {
            "key": archive,
            "uri": "https://example.com/" + archive,
            "checksum_uri": "https://example.com/" + archive + ".sha256sum",
            "digest": sha("d"),
        }

        def with_output(**changes: str) -> list[dict]:
            return [self.entry(outputs=[{**output, **changes}])]

        missing_provenance = self.entry()
        del missing_provenance["provenance"]
        missing_fingerprint_uri = self.entry()
        del missing_fingerprint_uri["fingerprint_uri"]
        missing_checksum_uri = {k: v for k, v in output.items() if k != "checksum_uri"}
        cases = {
            "fingerprint": [self.entry(fingerprint="ABC")],
            "digest": with_output(digest="abc"),
            "scheme": with_output(uri="ftp://example.com/" + archive),
            "credentials": with_output(uri="https://user:pw@example.com/" + archive),
            "query": with_output(uri="https://example.com/" + archive + "?x=1"),
            "relative file": with_output(uri="file://relative/" + archive),
            "checksum_uri scheme": with_output(checksum_uri="ftp://example.com/x"),
            "fingerprint_uri scheme": [
                self.entry(fingerprint_uri="ftp://example.com/x")
            ],
            "missing checksum_uri": [self.entry(outputs=[missing_checksum_uri])],
            "missing fingerprint_uri": [missing_fingerprint_uri],
            "key/artifact mismatch": with_output(key="base_lib_generic.tar.zst"),
            "no outputs": [self.entry(outputs=[])],
            "underscore in name": [self.entry(name="amd_llvm")],
            "backslash in name": [self.entry(name="amd\\llvm")],
            "colon in name": [self.entry(name="amd:llvm")],
            "dot as name": [self.entry(name=".")],
            "dot dot as name": [self.entry(name="..")],
            "missing field": [missing_provenance],
            "duplicate": [self.entry(), self.entry()],
        }
        for label, entries in cases.items():
            with self.subTest(label):
                with self.assertRaises(CacheError):
                    self.load(*entries)

    def test_unsupported_schema_version_is_rejected(self):
        # Version 1 entries had no checksum or fingerprint locations.
        for version in (1, 3):
            with self.subTest(version=version):
                with self.assertRaisesRegex(
                    CacheError, "Unsupported index schema_version"
                ):
                    self.load(self.entry(), schema_version=version)

    def test_invalid_index_gives_exit_code_2(self):
        self.index_path.write_text(
            json.dumps(
                {"schema_version": 2, "entries": [self.entry(fingerprint="bad")]}
            )
        )
        code, plan = self.lookup(self.root)
        self.assertEqual(code, 2)
        self.assertIsNone(plan)

    def test_json_output_omits_unset_fields_and_leaves_no_temporary_files(self):
        entry = artifact_cache.CacheEntry(
            platform="linux",
            name="amd-llvm",
            component="lib",
            target="generic",
            fingerprint=sha("a"),
            fingerprint_uri="s3://b/amd-llvm_lib_generic.fprint",
            provenance=artifact_cache.Provenance(
                repository="ROCm/TheRock", run_id=RUN_ID
            ),
            outputs=[
                artifact_cache.Output(
                    key="amd-llvm_lib_generic.tar.zst",
                    uri="s3://b/amd-llvm_lib_generic.tar.zst",
                    checksum_uri="s3://b/amd-llvm_lib_generic.tar.zst.sha256sum",
                    digest=sha("d"),
                )
            ],
        )
        index = CacheIndex(schema_version=2, status="prototype", entries=[entry])
        path = self.root / "out" / "index.json"
        artifact_cache.write_json(path, index)
        self.assertNotIn("epoch", json.loads(path.read_text())["entries"][0])
        self.assertEqual([p.name for p in path.parent.iterdir()], ["index.json"])

    def test_checked_in_index_is_valid(self):
        index = artifact_cache.load_index(artifact_cache.DEFAULT_INDEX)
        self.assertEqual(index.status, "prototype")
        for platform in ("linux", "windows"):
            with self.subTest(platform):
                entries = [e for e in index.entries if e.platform == platform]
                self.assertEqual(
                    {e.component for e in entries}, {"dbg", "dev", "doc", "lib", "run"}
                )
                self.assertEqual({e.name for e in entries}, {"amd-llvm"})
                self.assertEqual(len({e.fingerprint for e in entries}), 1)


class PopulateTest(CacheTestCase):
    """Copies from a recorded CI run into the current run's artifact location."""

    DEST_RUN = "local-run"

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
        self.source_dir = self.staging / f"{RUN_ID}-linux"
        self.dest_dir = self.staging / f"{self.DEST_RUN}-linux"
        self.plan_path = self.root / "plan.json"
        self.result_path = self.root / "result.json"

    def make_plan(
        self, fingerprints: dict[str, str | None], *extra: str
    ) -> dict[str, object]:
        """Runs lookup against local fingerprints and returns the plan."""
        _, plan = self.lookup(self.local_fingerprints(fingerprints), *extra)
        return plan

    def populate(self, *extra: str) -> tuple[int, str, str, dict[str, object] | None]:
        code, out, err = self.run_cli(
            "populate", "--index", self.index_path, "--plan", self.plan_path,
            "--output", self.result_path, "--run-id", self.DEST_RUN, *extra,
        )  # fmt: skip
        result = (
            json.loads(self.result_path.read_text())
            if self.result_path.exists()
            else None
        )
        return code, out, err, result

    def edit_plan(self, edit: Callable[[dict[str, object]], None]) -> None:
        plan = json.loads(self.plan_path.read_text())
        edit(plan)
        self.plan_path.write_text(json.dumps(plan))

    def group_results(self, result: dict[str, object]) -> dict[str, tuple[str, str]]:
        return {
            f"{g['name']}_{g['target']}": (g["status"], g["reason"])
            for g in result["groups"]
        }

    def dest_files(self) -> list[str]:
        return sorted(p.name for p in self.dest_dir.iterdir())

    def expected_llvm_files(self) -> list[str]:
        return sorted(
            [f"{stem}.tar.zst" for stem in LLVM]
            + [f"{stem}.tar.zst.sha256sum" for stem in LLVM]
            + [f"{stem}.fprint" for stem in LLVM]
        )

    def edit_source(self, name: str, text: str) -> None:
        (self.source_dir / name).write_text(text)

    def failing_copies(
        self, error: Exception, fails: Callable[[str], bool]
    ) -> AbstractContextManager[None]:
        """Makes copies to destination names for which `fails` is true raise."""
        real = artifact_cache.copy_file

        def copy(
            file_copy: artifact_cache.FileCopy, s3_client: BaseClient | None
        ) -> None:
            if fails(file_copy.destination.path.name):
                raise error
            real(file_copy, s3_client)

        return mock.patch.object(artifact_cache, "copy_file", copy)

    def test_hit_copies_archives_checksums_and_fingerprints(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        code, out, _, result = self.populate()
        self.assertEqual(code, 0)
        self.assertEqual(result["status"], "reused")
        self.assertEqual(self.dest_files(), self.expected_llvm_files())
        for name in self.dest_files():
            self.assertEqual(
                (self.dest_dir / name).read_bytes(),
                (self.source_dir / name).read_bytes(),
            )
        self.assertIn("REUSED (1/1 artifact groups)", out)

    def test_result_describes_the_destination_and_each_group(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        _, _, _, result = self.populate()
        self.assertEqual(result["result_version"], 1)
        self.assertEqual(result["platform"], "linux")
        self.assertEqual(result["destination"], str(self.dest_dir))
        (group,) = result["groups"]
        self.assertEqual(
            (group["name"], group["target"], group["status"], group["reason"]),
            ("amd-llvm", "generic", "reused", "all_files_copied"),
        )
        self.assertEqual(group["artifacts"], sorted(LLVM))

    def test_only_groups_that_hit_are_copied(self):
        self.make_plan(
            {**dict.fromkeys(LLVM, sha("a")), **dict.fromkeys(BASE, sha("changed"))},
            ".",
        )
        code, _, _, result = self.populate()
        self.assertEqual(code, 0)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(
            self.group_results(result),
            {
                "amd-llvm_generic": ("reused", "all_files_copied"),
                "base_generic": ("skipped", "group_not_a_hit"),
            },
        )
        self.assertEqual(self.dest_files(), self.expected_llvm_files())

    def test_a_plan_with_no_hits_copies_nothing(self):
        self.make_plan(dict.fromkeys(LLVM, sha("other")))
        code, _, _, result = self.populate()
        self.assertEqual(code, 0)
        self.assertEqual(result["status"], "none")
        self.assertEqual(self.dest_files(), [])

    def test_missing_source_files_fail_the_group_and_copy_nothing(self):
        for name in (
            "amd-llvm_lib_generic.tar.zst",
            "amd-llvm_lib_generic.tar.zst.sha256sum",
            "amd-llvm_lib_generic.fprint",
        ):
            with self.subTest(missing=name):
                self.make_plan(dict.fromkeys(LLVM, sha("a")))
                source = self.source_dir / name
                saved = source.read_bytes()
                source.unlink()
                code, _, _, result = self.populate()
                source.write_bytes(saved)
                self.assertEqual(code, 0)
                self.assertEqual(result["status"], "none")
                self.assertEqual(
                    self.group_results(result)["amd-llvm_generic"],
                    ("failed", "source_unavailable"),
                )
                self.assertEqual(self.dest_files(), [])

    def test_source_checksum_that_differs_from_the_index_fails(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        archive = "amd-llvm_lib_generic.tar.zst"
        self.edit_source(archive + ".sha256sum", f"{sha('replaced')}  {archive}\n")
        _, _, _, result = self.populate()
        self.assertEqual(
            self.group_results(result)["amd-llvm_generic"],
            ("failed", "source_checksum_mismatch"),
        )
        self.assertEqual(self.dest_files(), [])

    def test_malformed_source_checksum_fails(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        self.edit_source("amd-llvm_lib_generic.tar.zst.sha256sum", "not a checksum\n")
        _, _, _, result = self.populate()
        self.assertEqual(
            self.group_results(result)["amd-llvm_generic"],
            ("failed", "source_checksum_mismatch"),
        )

    def test_source_fingerprint_that_differs_from_the_index_fails(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        self.edit_source("amd-llvm_lib_generic.fprint", sha("changed") + "\n")
        _, _, _, result = self.populate()
        self.assertEqual(
            self.group_results(result)["amd-llvm_generic"],
            ("failed", "source_fingerprint_mismatch"),
        )
        self.assertEqual(self.dest_files(), [])

    def test_a_copy_failure_is_reported_and_not_reused(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        with self.failing_copies(
            OSError("disk full"), lambda name: True
        ), mock.patch.object(artifact_cache, "_delay_for_retry"):
            code, _, _, result = self.populate()
        self.assertEqual(code, 0)
        self.assertEqual(result["status"], "none")
        self.assertEqual(
            self.group_results(result)["amd-llvm_generic"], ("failed", "copy_failed")
        )

    def test_a_failed_fingerprint_copy_is_reported(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        with self.failing_copies(
            OSError("disk full"), lambda name: name.endswith(".fprint")
        ), mock.patch.object(artifact_cache, "_delay_for_retry"):
            _, _, _, result = self.populate()
        self.assertEqual(result["status"], "none")
        self.assertEqual(
            self.group_results(result)["amd-llvm_generic"], ("failed", "copy_failed")
        )

    def test_an_s3_upload_error_is_reported_as_a_failed_copy(self):
        """S3 uploads raise boto3's S3UploadFailedError, which is not a ClientError."""
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        with self.failing_copies(
            S3UploadFailedError("upload failed"), lambda name: True
        ), mock.patch.object(artifact_cache, "_delay_for_retry"):
            code, _, _, result = self.populate()
        self.assertEqual(code, 0)
        self.assertEqual(result["status"], "none")
        self.assertEqual(
            self.group_results(result)["amd-llvm_generic"], ("failed", "copy_failed")
        )

    def test_a_plan_missing_a_component_is_not_copied(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        self.edit_plan(
            lambda plan: plan["artifacts"].remove(
                next(a for a in plan["artifacts"] if a["component"] == "dbg")
            )
        )
        _, _, _, result = self.populate()
        self.assertEqual(
            self.group_results(result)["amd-llvm_generic"],
            ("skipped", "incomplete_group"),
        )
        self.assertEqual(self.dest_files(), [])

    def test_a_plan_with_differing_fingerprints_is_not_copied(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        self.edit_plan(lambda plan: plan["artifacts"][0].update(fingerprint=sha("b")))
        _, _, _, result = self.populate()
        self.assertEqual(
            self.group_results(result)["amd-llvm_generic"],
            ("skipped", "inconsistent_group_fingerprints"),
        )
        self.assertEqual(self.dest_files(), [])

    def test_a_hit_that_is_not_in_the_index_is_an_error(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        self.edit_plan(
            lambda plan: [
                a.update(fingerprint=sha("unknown")) for a in plan["artifacts"]
            ]
        )
        code, _, err, result = self.populate()
        self.assertEqual(code, 2)
        self.assertIn("is a hit in the plan but is not in the index", err)
        self.assertIsNone(result)

    def test_locations_come_from_the_index_not_the_plan(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        self.edit_plan(
            lambda plan: [
                a.update(
                    outputs=[
                        {
                            "key": "x",
                            "uri": "https://evil.example/x",
                            "digest": sha("x"),
                        }
                    ]
                )
                for a in plan["artifacts"]
            ]
        )
        _, _, _, result = self.populate()
        self.assertEqual(result["status"], "reused")
        self.assertEqual(self.dest_files(), self.expected_llvm_files())

    def test_files_are_copied_from_their_recorded_locations(self):
        """Locations are used as recorded, in any layout and with any names."""
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        elsewhere = self.root / "elsewhere" / "linux" / "artifacts"
        elsewhere.mkdir(parents=True)
        index = self.index()
        for entry in index["entries"]:
            for field, holder in [("fingerprint_uri", entry)] + [
                (f, output)
                for output in entry["outputs"]
                for f in ("uri", "checksum_uri")
            ]:
                source = Path(url2pathname(urlsplit(holder[field]).path))
                moved = elsewhere / ("moved-" + source.name)
                source.rename(moved)
                holder[field] = moved.as_uri()
        self.index_path.write_text(json.dumps(index))
        _, _, _, result = self.populate()
        self.assertEqual(result["status"], "reused")
        self.assertEqual(self.dest_files(), self.expected_llvm_files())

    def test_a_location_populate_cannot_copy_fails_the_group(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        index = self.index()
        output = index["entries"][0]["outputs"][0]
        output["uri"] = "https://example.com/" + output["key"]
        self.index_path.write_text(json.dumps(index))
        _, _, _, result = self.populate()
        self.assertEqual(
            self.group_results(result)["amd-llvm_generic"],
            ("failed", "unsupported_location"),
        )
        self.assertEqual(self.dest_files(), [])

    def test_artifacts_recorded_from_different_runs_are_copied_from_each(self):
        other_run = "43936062999"
        make_run(
            self.staging, run_id=other_run, fingerprints=dict.fromkeys(BASE, sha("c"))
        )
        self.record("base", run_id=other_run)
        self.make_plan(
            {**dict.fromkeys(LLVM, sha("a")), **dict.fromkeys(BASE, sha("c"))}, "."
        )
        _, _, _, result = self.populate()
        self.assertEqual(result["status"], "reused")
        self.assertEqual(
            (self.dest_dir / "base_lib_generic.tar.zst").read_bytes(),
            (
                self.staging / f"{other_run}-linux" / "base_lib_generic.tar.zst"
            ).read_bytes(),
        )
        self.assertIn("amd-llvm_lib_generic.tar.zst", self.dest_files())

    def flaky_reads(
        self, failures_allowed: int
    ) -> tuple[
        Callable[[artifact_cache.FileLocation, BaseClient | None], str], list[str]
    ]:
        """Makes reads of checksum files fail with OSError a number of times."""
        real = artifact_cache.read_text
        failures: list[str] = []

        def read(
            location: artifact_cache.FileLocation, s3_client: BaseClient | None
        ) -> str:
            if location.path.name.endswith(".sha256sum") and (
                len(failures) < failures_allowed
            ):
                failures.append(location.path.name)
                raise OSError("temporary failure")
            return real(location, s3_client)

        return read, failures

    def test_a_transient_read_error_is_retried(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        read, failures = self.flaky_reads(failures_allowed=1)
        with mock.patch.object(artifact_cache, "read_text", read), mock.patch.object(
            artifact_cache, "_delay_for_retry"
        ):
            _, _, _, result = self.populate()
        self.assertEqual(len(failures), 1)
        self.assertEqual(result["status"], "reused")

    def test_a_read_that_keeps_failing_is_reported_as_unavailable(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        read, failures = self.flaky_reads(failures_allowed=10**6)
        with mock.patch.object(artifact_cache, "read_text", read), mock.patch.object(
            artifact_cache, "_delay_for_retry"
        ):
            code, _, _, result = self.populate()
        self.assertEqual(code, 0)
        self.assertEqual(
            self.group_results(result)["amd-llvm_generic"],
            ("failed", "source_unavailable"),
        )
        self.assertEqual(self.dest_files(), [])

    def test_populating_twice_gives_the_same_result(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        self.populate()
        _, _, _, result = self.populate()
        self.assertEqual(result["status"], "reused")
        self.assertEqual(self.dest_files(), self.expected_llvm_files())

    def test_source_and_destination_backends_must_be_the_same_kind(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        s3_root = WorkflowOutputRoot(
            bucket="b", external_repo="", run_id=self.DEST_RUN, platform="linux"
        )
        with mock.patch.object(
            artifact_cache, "create_backend_from_env", return_value=S3Backend(s3_root)
        ):
            code, _, err, result = self.populate()
        self.assertEqual(code, 2)
        self.assertIn("set THEROCK_LOCAL_STAGING_DIR for both or for neither", err)
        self.assertIsNone(result)

    def test_an_error_removes_a_previous_result(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        self.assertEqual(self.populate()[3]["status"], "reused")
        self.plan_path.write_text("not json")
        code, _, _, result = self.populate()
        self.assertEqual(code, 2)
        self.assertIsNone(result)

    def test_result_may_not_overwrite_the_plan_or_the_index(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        for protected in (self.plan_path, self.index_path):
            with self.subTest(protected=protected.name):
                code, _, err = self.run_cli(
                    "populate", "--index", self.index_path, "--plan", self.plan_path,
                    "--output", protected, "--run-id", self.DEST_RUN,
                )  # fmt: skip
                self.assertEqual(code, 2)
                self.assertIn("must not overwrite the plan or the index", err)

    def test_no_fingerprint_is_copied_when_an_archive_copy_fails(self):
        """Fingerprints are copied last, so a failed group publishes none."""
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        with self.failing_copies(
            OSError("disk full"), lambda name: name == "amd-llvm_lib_generic.tar.zst"
        ), mock.patch.object(artifact_cache, "_delay_for_retry"):
            _, _, _, result = self.populate()
        self.assertEqual(
            self.group_results(result)["amd-llvm_generic"], ("failed", "copy_failed")
        )
        self.assertEqual([n for n in self.dest_files() if n.endswith(".fprint")], [])

    def test_the_destination_must_differ_from_the_source(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        code, _, err, result = self.populate("--run-id", RUN_ID)
        self.assertEqual(code, 2)
        self.assertIn("Destination must differ from every source location", err)
        self.assertIsNone(result)

    def test_invalid_plans_are_rejected(self):
        self.make_plan(dict.fromkeys(LLVM, sha("a")))
        good = json.loads(self.plan_path.read_text())

        def changed(**top_level) -> dict:
            return {**good, **top_level}

        hit_without_fingerprint = json.loads(json.dumps(good))
        del hit_without_fingerprint["artifacts"][0]["fingerprint"]
        bad_status = json.loads(json.dumps(good))
        bad_status["artifacts"][0]["status"] = "maybe"
        missing_field = {k: v for k, v in good.items() if k != "platform"}
        unsafe_name = json.loads(json.dumps(good))
        unsafe_name["artifacts"][0]["name"] = "a\\b"
        cases = {
            "plan_version": changed(plan_version=2),
            "artifacts not a list": changed(artifacts="x"),
            "hit without a fingerprint": hit_without_fingerprint,
            "unknown status": bad_status,
            "missing platform": missing_field,
            "unsafe name": unsafe_name,
            "status disagrees with the artifacts": changed(status="miss"),
            "action disagrees with the artifacts": changed(action="build"),
        }
        for label, plan in cases.items():
            with self.subTest(label):
                self.plan_path.write_text(json.dumps(plan))
                with self.assertRaises(CacheError):
                    artifact_cache.load_plan(self.plan_path)


class FakeS3Client:
    """The S3 calls populate makes, on objects kept in memory."""

    def __init__(self, objects: dict[tuple[str, str], bytes]) -> None:
        self.objects = dict(objects)
        self.calls: list[str] = []

    def _get(self, bucket: str, key: str, operation: str) -> bytes:
        self.calls.append(operation)
        if (bucket, key) not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, operation)
        return self.objects[(bucket, key)]

    def head_object(self, Bucket: str, Key: str) -> dict[str, object]:
        self._get(Bucket, Key, "HeadObject")
        return {}

    def get_object(self, Bucket: str, Key: str) -> dict[str, object]:
        return {"Body": io.BytesIO(self._get(Bucket, Key, "GetObject"))}

    def copy(self, CopySource: dict[str, str], Bucket: str, Key: str) -> None:
        data = self._get(CopySource["Bucket"], CopySource["Key"], "CopyObject")
        self.objects[(Bucket, Key)] = data


class S3PopulateTest(unittest.TestCase):
    """Populate copies S3 objects from their recorded URLs with one client."""

    def test_parse_location(self):
        cases = {
            "https://b.s3.amazonaws.com/1-linux/x.tar.zst": ("b", "1-linux/x.tar.zst"),
            "https://b.s3.us-east-2.amazonaws.com/a/b/x": ("b", "a/b/x"),
            "s3://b/any/layout/x": ("b", "any/layout/x"),
            "https://example.com/x": None,
            "https://b.s3.amazonaws.com/": None,
        }
        for location, expected in cases.items():
            with self.subTest(location):
                parsed = artifact_cache.parse_location(location)
                self.assertEqual(
                    None if parsed is None else (parsed.bucket, parsed.key), expected
                )

    def test_hits_from_several_runs_are_copied_with_one_client(self):
        """Sources in different buckets and layouts; no per-run setup."""
        archive_bytes = b"archive"
        digest = hashlib.sha256(archive_bytes).hexdigest()
        # Two runs in different buckets, one in today's layout and one in another.
        sources = [
            ("dev", "old-bucket", "100-linux/"),
            ("lib", "new-bucket", "200/linux/a/"),
        ]
        entries, objects = [], {}
        for component, bucket, folder in sources:
            stem = f"amd-llvm_{component}_generic"
            files = {
                f"{stem}.tar.zst": archive_bytes,
                f"{stem}.tar.zst.sha256sum": f"{digest}  {stem}.tar.zst\n".encode(),
                f"{stem}.fprint": (sha("a") + "\n").encode(),
            }
            for name, data in files.items():
                objects[(bucket, folder + name)] = data
            url = f"https://{bucket}.s3.amazonaws.com/{folder}"
            entries.append(
                artifact_cache.CacheEntry(
                    platform="linux",
                    name="amd-llvm",
                    component=component,
                    target="generic",
                    fingerprint=sha("a"),
                    fingerprint_uri=url + f"{stem}.fprint",
                    provenance=artifact_cache.Provenance(
                        repository="ROCm/TheRock", run_id=RUN_ID
                    ),
                    outputs=[
                        artifact_cache.Output(
                            key=f"{stem}.tar.zst",
                            uri=url + f"{stem}.tar.zst",
                            checksum_uri=url + f"{stem}.tar.zst.sha256sum",
                            digest=digest,
                        )
                    ],
                )
            )
        index = CacheIndex(schema_version=2, status="prototype", entries=entries)
        plan = artifact_cache.LookupPlan(
            plan_version=1, platform="linux", status="hit", action="populate",
            reason="", includes=[], excludes=[],
            artifacts=[
                artifact_cache.ArtifactMatch(
                    name="amd-llvm", component=c, target="generic", status="hit",
                    reason="matching_index_entry", fingerprint=sha("a"),
                )
                for c in ("dev", "lib")
            ],
        )  # fmt: skip
        destination = S3Backend(
            WorkflowOutputRoot(
                bucket="dest", external_repo="", run_id="300", platform="linux"
            )
        )
        client = FakeS3Client(objects)
        with mock.patch.object(
            artifact_cache, "_create_source_backend"
        ) as create_backend:
            result = artifact_cache.populate_artifacts_from_plan(
                plan, index, destination, s3_client=client
            )
        create_backend.assert_not_called()
        self.assertEqual(result.status, "reused")
        copied = sorted(key for bucket, key in client.objects if bucket == "dest")
        self.assertEqual(
            copied,
            sorted(
                f"300-linux/amd-llvm_{c}_generic{suffix}"
                for c in ("dev", "lib")
                for suffix in (".tar.zst", ".tar.zst.sha256sum", ".fprint")
            ),
        )
        # Per artifact: check the archive, read the checksum and fingerprint,
        # copy the archive, checksum, and fingerprint.
        self.assertEqual(
            sorted(client.calls),
            sorted(["HeadObject", "GetObject", "GetObject"] * 2 + ["CopyObject"] * 6),
        )


if __name__ == "__main__":
    unittest.main()
