#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for two-hop upload_test_outputs.py."""

from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

# Add build_tools and github_actions to path so modules are importable.
sys.path.insert(0, os.fspath(Path(__file__).parent.parent.parent))
sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

from _therock_utils.storage_backend import LocalStorageBackend
from _therock_utils.workflow_outputs import WorkflowOutputRoot
import upload_test_outputs


def _make_metadata(**overrides: object) -> upload_test_outputs.TestOutputMetadata:
    defaults: dict[str, object] = dict(
        artifact_run_id="44642396078",
        test_run_id="44642450111",
        run_attempt=1,
        repository="ROCm/TheRock",
        sha="0123456789abcdef0123456789abcdef01234567",
        ref="refs/heads/main",
        release_type="ci",
        build_variant="release",
        build_platform="linux",
        artifact_group="multi-arch-release",
        amdgpu_family="gfx94X-dcgpu",
        amdgpu_targets="gfx942",
        test_platform="linux",
        component="hipkernelprovider",
        test_type="standard",
        shard_index=2,
        total_shards=4,
        test_outcome="success",
    )
    defaults.update(overrides)
    return upload_test_outputs.TestOutputMetadata(**defaults)  # type: ignore[arg-type]


def _make_trusted(**overrides: object) -> upload_test_outputs.TrustedCollectorContext:
    defaults: dict[str, object] = dict(
        artifact_run_id="44642396078",
        test_run_id="44642450111",
        run_attempt=1,
        repository="ROCm/TheRock",
        release_type="ci",
        build_platform="linux",
        artifact_group="multi-arch-release",
        amdgpu_family="gfx94X-dcgpu",
        test_platform="linux",
    )
    defaults.update(overrides)
    return upload_test_outputs.TrustedCollectorContext(**defaults)  # type: ignore[arg-type]


class TestResolveBuildPlatformAndArtifactNames(unittest.TestCase):
    def test_resolve_build_platform(self):
        self.assertEqual(upload_test_outputs.resolve_build_platform("linux"), "linux")
        self.assertEqual(upload_test_outputs.resolve_build_platform("wsl"), "linux")
        self.assertEqual(
            upload_test_outputs.resolve_build_platform("windows"), "windows"
        )
        with self.assertRaises(ValueError):
            upload_test_outputs.resolve_build_platform("macos")

    def test_artifact_name_matches_family_pattern_and_avoids_cross_family_collisions(
        self,
    ):
        linux_prefix = upload_test_outputs.build_gha_artifact_family_prefix(
            artifact_group="multi-arch-release",
            amdgpu_family="gfx94X-dcgpu",
            test_platform="linux",
            attempt=1,
        )
        wsl_prefix = upload_test_outputs.build_gha_artifact_family_prefix(
            artifact_group="multi-arch-release",
            amdgpu_family="gfx94X-dcgpu",
            test_platform="wsl",
            attempt=1,
        )
        name = upload_test_outputs.build_gha_artifact_name(
            artifact_group="multi-arch-release",
            amdgpu_family="gfx94X-dcgpu",
            test_platform="linux",
            attempt=1,
            component="hipkernelprovider",
            test_type="standard",
            shard_index=3,
        )
        self.assertTrue(name.startswith(f"{linux_prefix}--"))
        self.assertFalse(name.startswith(f"{wsl_prefix}--"))
        self.assertEqual(
            name,
            "therock-test-outputs--multi-arch-release--gfx94X-dcgpu--linux--attempt-1--"
            "hipkernelprovider--standard--shard-3",
        )


class TestShardSidePrepareAndStage(unittest.TestCase):
    def test_prepare_clears_stale_files_and_sets_github_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner_temp = Path(tmp) / "runner_temp"
            runner_temp.mkdir()
            env_file = Path(tmp) / "github_env.txt"
            stale_dir = runner_temp / upload_test_outputs.DEFAULT_SUBDIR_NAME
            stale_dir.mkdir()
            (stale_dir / "stale.json").write_text("{}", encoding="utf-8")

            with mock.patch.dict(
                os.environ,
                {"RUNNER_TEMP": str(runner_temp), "GITHUB_ENV": str(env_file)},
                clear=False,
            ):
                created = upload_test_outputs.prepare_output_dir()

            self.assertEqual(created, stale_dir.resolve())
            self.assertEqual(list(created.iterdir()), [])
            self.assertIn(
                f"THEROCK_TEST_OUTPUT_DIR={created}\n",
                env_file.read_text(encoding="utf-8"),
            )

    def test_stage_empty_dir_sets_has_outputs_false_without_writing_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "empty"
            out_dir.mkdir()
            gha_out = Path(tmp) / "github_output.txt"

            with mock.patch.dict(
                os.environ, {"GITHUB_OUTPUT": str(gha_out)}, clear=False
            ):
                artifact_name = upload_test_outputs.stage_shard_outputs(
                    out_dir, _make_metadata()
                )

            self.assertIsNone(artifact_name)
            self.assertFalse((out_dir / "provenance.json").exists())
            text = gha_out.read_text(encoding="utf-8")
            self.assertIn("has_outputs=false\n", text)
            self.assertIn("artifact_name=\n", text)

    def test_stage_nested_reports_writes_provenance_and_artifact_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            sub = out_dir / "hipdnn-1763584089123-0"
            sub.mkdir(parents=True)
            (sub / "report.json").write_text(
                '{"schema_version": 1}\n', encoding="utf-8"
            )
            gha_out = Path(tmp) / "github_output.txt"

            with mock.patch.dict(
                os.environ, {"GITHUB_OUTPUT": str(gha_out)}, clear=False
            ):
                artifact_name = upload_test_outputs.stage_shard_outputs(
                    out_dir, _make_metadata()
                )

            self.assertEqual(
                artifact_name,
                "therock-test-outputs--multi-arch-release--gfx94X-dcgpu--linux--attempt-1--"
                "hipkernelprovider--standard--shard-2",
            )
            self.assertTrue((out_dir / "provenance.json").is_file())
            text = gha_out.read_text(encoding="utf-8")
            self.assertIn("has_outputs=true\n", text)
            self.assertIn(f"artifact_name={artifact_name}\n", text)


class TestCollectionIsolation(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.downloads = Path(tmp.name) / "downloads"
        self.staging = Path(tmp.name) / "staging"
        self.backend = LocalStorageBackend(self.staging)
        self.root = WorkflowOutputRoot.for_local(run_id="44642396078", platform="linux")
        self.family = (
            self.staging
            / "44642396078-linux/logs/tests/multi-arch-release/gfx94X-dcgpu/linux"
        )
        env = mock.patch.dict(
            os.environ, {"GITHUB_OUTPUT": str(Path(tmp.name) / "out")}
        )
        env.start()
        self.addCleanup(env.stop)

    def _stage(
        self,
        name: str,
        component: str,
        filename: str = "results.json",
        data: str = "{}",
        **kwargs: object,
    ) -> str:
        shard = self.downloads / name
        shard.mkdir(parents=True)
        (shard / filename).write_text(data, encoding="utf-8")
        artifact = upload_test_outputs.stage_shard_outputs(
            shard, _make_metadata(component=component, shard_index=1, **kwargs)
        )
        assert artifact is not None
        return artifact

    def _collect(self, *, write_summary: bool = False, **kwargs: object) -> None:
        upload_test_outputs.collect_and_upload_test_outputs(
            self.downloads,
            _make_trusted(**kwargs),
            self.root,
            self.backend,
            write_step_summary=write_summary,
        )

    def test_components_keep_their_own_reports_and_nested_metadata(self) -> None:
        reports = {
            "rocblas": ("results.xml", "<testsuites/>"),
            "tensilelite": ("results.xml", "<testsuite/>"),
            "hipkernelprovider": ("results.json", '{"coverage": 1}'),
        }
        for component, (filename, data) in reports.items():
            self._stage(component, component, filename, data)
        nested = self.downloads / "rocblas" / "details"
        nested.mkdir()
        (nested / "provenance.json").write_text("component data", encoding="utf-8")

        self._collect()
        for component, (filename, data) in reports.items():
            dest = (
                self.family / component / "standard/run-44642450111/attempt-1/shard-1"
            )
            self.assertEqual((dest / filename).read_text(), data)
            manifest = json.loads((dest / "provenance.json").read_text())
            self.assertEqual(manifest["component"], component)
            if component == "rocblas":
                self.assertEqual(
                    (dest / "details/provenance.json").read_text(), "component data"
                )
                self.assertIn("details/provenance.json", manifest["files"])

    def test_dispatches_against_one_build_do_not_mix_reports(self) -> None:
        for run in ("123", "456"):
            self._stage("shard", "rocblas", f"{run}.json", test_run_id=run)
            self._collect(test_run_id=run)
            shutil.rmtree(self.downloads)
        for run in ("123", "456"):
            dest = self.family / f"rocblas/standard/run-{run}/attempt-1/shard-1"
            self.assertEqual(
                {p.name for p in dest.iterdir()}, {f"{run}.json", "provenance.json"}
            )
            manifest = json.loads((dest / "provenance.json").read_text())
            self.assertEqual(manifest["test_run_id"], run)
            self.assertEqual(manifest["files"], [f"{run}.json"])

    def test_partial_rerun_selects_only_current_artifacts(self) -> None:
        passed = self._stage("passed", "rocblas")
        failed = self._stage("failed", "miopen", test_outcome="failure")
        retried = self._stage("retried", "miopen", run_attempt=2)
        output = self.staging.parent / "pattern"
        with mock.patch.dict(
            os.environ, {"GITHUB_RUN_ATTEMPT": "2", "GITHUB_OUTPUT": str(output)}
        ):
            upload_test_outputs.main(
                [
                    "pattern",
                    "--artifact-group",
                    "multi-arch-release",
                    "--amdgpu-family",
                    "gfx94X-dcgpu",
                    "--test-platform",
                    "linux",
                ]
            )
        pattern = output.read_text().strip().removeprefix("artifact_pattern=")
        self.assertTrue(fnmatchcase(retried, pattern))
        self.assertFalse(fnmatchcase(passed, pattern))
        self.assertFalse(fnmatchcase(failed, pattern))

        # Even a mixed download must not relabel the original shards.
        with self.assertRaisesRegex(ValueError, "Rejected 2"):
            self._collect(run_attempt=2)
        self.assertFalse((self.family / "rocblas").exists())
        dest = self.family / "miopen/standard/run-44642450111/attempt-2/shard-1"
        self.assertEqual(
            json.loads((dest / "provenance.json").read_text())["run_attempt"], 2
        )

    def test_bad_shards_do_not_block_valid_siblings(self) -> None:
        self._stage("a", "invalid")
        (self.downloads / "a/provenance.json").write_text("{", encoding="utf-8")
        self._stage("b", "duplicate")
        self._stage("c", "duplicate")
        self._stage("d", "stale", test_run_id="999")
        self._stage("e", "valid")
        with self.assertRaisesRegex(ValueError, "Rejected 4"):
            self._collect()
        self.assertEqual({p.name for p in self.family.iterdir()}, {"valid"})
        self.assertEqual(len(list(self.family.rglob("results.json"))), 1)

    def test_failed_upload_does_not_block_next_component(self) -> None:
        self._stage("a", "rocblas")
        self._stage("b", "miopen")
        # A file blocking the first destination makes the local backend fail.
        self.family.mkdir(parents=True)
        (self.family / "rocblas").touch()
        summary = self.staging / "summary.md"
        with mock.patch.dict(
            os.environ,
            {"GITHUB_STEP_SUMMARY": str(summary), "RUNNER_TEMP": str(self.staging)},
        ):
            with self.assertRaisesRegex(RuntimeError, "1 shard upload"):
                self._collect(write_summary=True)
        dest = self.family / "miopen/standard/run-44642450111/attempt-1/shard-1"
        self.assertTrue((dest / "results.json").is_file())
        links = summary.read_text(encoding="utf-8")
        self.assertIn(
            "miopen/standard/run-44642450111/attempt-1/shard-1/index.html", links
        )
        self.assertNotIn("rocblas", links)


class TestCollectorSideUploadAndHardening(unittest.TestCase):
    def test_two_hop_stage_then_collect_uploads_multiple_shards_and_summary(self):
        output_root = WorkflowOutputRoot(
            bucket="therock-ci-artifacts",
            external_repo="",
            run_id="44642396078",
            platform="linux",
        )
        trusted = _make_trusted()

        with (
            tempfile.TemporaryDirectory() as shard1_src,
            tempfile.TemporaryDirectory() as shard2_src,
            tempfile.TemporaryDirectory() as downloaded,
            tempfile.TemporaryDirectory() as s3_staging,
        ):
            p1 = Path(shard1_src) / "hipdnn-100-0"
            p2 = Path(shard2_src) / "hipdnn-200-0"
            p1.mkdir()
            p2.mkdir()
            (p1 / "report.json").write_text(
                '{"engine": "HIP_MLOPS_ENGINE"}\n', encoding="utf-8"
            )
            (p2 / "report.json").write_text(
                '{"engine": "ASM_SDPA_ENGINE"}\n', encoding="utf-8"
            )

            name1 = upload_test_outputs.stage_shard_outputs(
                Path(shard1_src), _make_metadata(shard_index=1)
            )
            name2 = upload_test_outputs.stage_shard_outputs(
                Path(shard2_src), _make_metadata(shard_index=2)
            )
            assert name1 is not None and name2 is not None

            # Simulate actions/download-artifact with merge-multiple: false
            shutil.copytree(shard1_src, Path(downloaded) / name1)
            shutil.copytree(shard2_src, Path(downloaded) / name2)

            summary_file = Path(s3_staging) / "step_summary.md"
            runner_temp = Path(s3_staging) / "runner_temp"
            runner_temp.mkdir()
            backend = LocalStorageBackend(Path(s3_staging))

            with mock.patch.dict(
                os.environ,
                {
                    "GITHUB_STEP_SUMMARY": str(summary_file),
                    "RUNNER_TEMP": str(runner_temp),
                },
                clear=False,
            ):
                results = upload_test_outputs.collect_and_upload_test_outputs(
                    artifacts_dir=Path(downloaded),
                    trusted=trusted,
                    output_root=output_root,
                    backend=backend,
                    write_step_summary=True,
                )

            self.assertEqual(len(results), 2)
            base = (
                Path(s3_staging)
                / "44642396078-linux"
                / "logs"
                / "tests"
                / "multi-arch-release"
                / "gfx94X-dcgpu"
                / "linux"
                / "hipkernelprovider"
                / "standard"
                / "run-44642450111"
                / "attempt-1"
            )
            self.assertEqual(
                json.loads(
                    (base / "shard-1" / "hipdnn-100-0" / "report.json").read_text()
                ),
                {"engine": "HIP_MLOPS_ENGINE"},
            )
            self.assertEqual(
                json.loads(
                    (base / "shard-2" / "hipdnn-200-0" / "report.json").read_text()
                ),
                {"engine": "ASM_SDPA_ENGINE"},
            )
            self.assertIn(
                "shard-1/index.html", summary_file.read_text(encoding="utf-8")
            )
            self.assertIn(
                "shard-2/index.html", summary_file.read_text(encoding="utf-8")
            )

    def test_collect_handles_flat_lone_artifact_layout(self):
        """Handles download-artifact extracting a single artifact directly into artifacts_dir."""
        with (
            tempfile.TemporaryDirectory() as downloaded,
            tempfile.TemporaryDirectory() as s3_staging,
        ):
            dl_dir = Path(downloaded)
            (dl_dir / "report.json").write_text('{"ok": true}\n', encoding="utf-8")
            upload_test_outputs.stage_shard_outputs(
                dl_dir,
                _make_metadata(
                    test_run_id="888",
                    run_attempt=2,
                    artifact_group="gfx110X-all",
                    amdgpu_family="gfx110X-all",
                    test_platform="wsl",
                    component="hipdnn-integration-tests",
                    test_type="quick",
                    shard_index=1,
                    total_shards=2,
                ),
            )

            rc = upload_test_outputs.main(
                [
                    "collect",
                    "--artifacts-dir",
                    str(dl_dir),
                    "--run-id",
                    "777",
                    "--test-run-id",
                    "888",
                    "--artifact-group",
                    "",
                    "--amdgpu-family",
                    "gfx110X-all",
                    "--test-platform",
                    "wsl",
                    "--attempt",
                    "2",
                    "--output-dir",
                    str(s3_staging),
                ]
            )
            self.assertEqual(rc, 0)
            staged = (
                Path(s3_staging)
                / "777-linux"
                / "logs"
                / "tests"
                / "gfx110X-all"
                / "gfx110X-all"
                / "wsl"
                / "hipdnn-integration-tests"
                / "quick"
                / "run-888"
                / "attempt-2"
                / "shard-1"
            )
            self.assertTrue((staged / "report.json").is_file())
            prov = json.loads((staged / "provenance.json").read_text())
            self.assertEqual(prov["artifact_run_id"], "777")
            self.assertEqual(prov["run_attempt"], 2)

    def test_collector_enforces_trusted_routing_over_forged_provenance(self):
        """A tampered provenance.json cannot redirect uploads outside trusted family prefix."""
        output_root = WorkflowOutputRoot(
            bucket="therock-ci-artifacts",
            external_repo="",
            run_id="44642396078",
            platform="linux",
        )
        trusted = _make_trusted(
            artifact_run_id="44642396078",
            artifact_group="multi-arch-release",
            amdgpu_family="gfx94X-dcgpu",
            test_platform="linux",
            run_attempt=1,
        )

        with (
            tempfile.TemporaryDirectory() as downloaded,
            tempfile.TemporaryDirectory() as s3_staging,
        ):
            shard_dir = Path(downloaded) / "forged-artifact"
            shard_dir.mkdir()
            (shard_dir / "report.json").write_text("{}", encoding="utf-8")
            # Attempt to forge run_id, family, and platform in provenance.json
            (shard_dir / "provenance.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "artifact_run_id": "99999999999",
                        "test_run_id": trusted.test_run_id,
                        "run_attempt": trusted.run_attempt,
                        "artifact_group": "forged-group",
                        "amdgpu_family": "gfx950-dcgpu",
                        "test_platform": "windows",
                        "component": "hipkernelprovider",
                        "test_type": "standard",
                        "shard_index": 1,
                        "total_shards": 1,
                    }
                ),
                encoding="utf-8",
            )

            backend = LocalStorageBackend(Path(s3_staging))
            upload_test_outputs.collect_and_upload_test_outputs(
                artifacts_dir=Path(downloaded),
                trusted=trusted,
                output_root=output_root,
                backend=backend,
                write_step_summary=False,
            )

            # Must land under trusted 44642396078-linux/.../gfx94X-dcgpu/linux/..., NOT forged path
            expected = (
                Path(s3_staging)
                / "44642396078-linux"
                / "logs"
                / "tests"
                / "multi-arch-release"
                / "gfx94X-dcgpu"
                / "linux"
                / "hipkernelprovider"
                / "standard"
                / "run-44642450111"
                / "attempt-1"
                / "shard-1"
                / "provenance.json"
            )
            self.assertTrue(expected.is_file())
            rewritten = json.loads(expected.read_text())
            self.assertEqual(rewritten["artifact_run_id"], "44642396078")
            self.assertEqual(rewritten["amdgpu_family"], "gfx94X-dcgpu")
            self.assertEqual(rewritten["test_platform"], "linux")
            self.assertEqual(rewritten["run_attempt"], 1)

    def test_collector_rejects_path_traversal_and_symlinks(self):
        output_root = WorkflowOutputRoot.for_local(run_id="1", platform="linux")
        trusted = _make_trusted(artifact_run_id="1")

        # 1. Path traversal in component field
        with (
            tempfile.TemporaryDirectory() as downloaded,
            tempfile.TemporaryDirectory() as s3_staging,
        ):
            shard_dir = Path(downloaded) / "bad-component"
            shard_dir.mkdir()
            (shard_dir / "report.json").write_text("{}", encoding="utf-8")
            (shard_dir / "provenance.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "test_run_id": trusted.test_run_id,
                        "run_attempt": trusted.run_attempt,
                        "component": "../../evil",
                        "test_type": "standard",
                        "shard_index": 1,
                        "total_shards": 1,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                upload_test_outputs.collect_and_upload_test_outputs(
                    artifacts_dir=Path(downloaded),
                    trusted=trusted,
                    output_root=output_root,
                    backend=LocalStorageBackend(Path(s3_staging)),
                    write_step_summary=False,
                )

        # 2. Symlink inside staged artifact
        with (
            tempfile.TemporaryDirectory() as downloaded,
            tempfile.TemporaryDirectory() as outside,
            tempfile.TemporaryDirectory() as s3_staging,
        ):
            secret = Path(outside) / "secret.txt"
            secret.write_text("secret", encoding="utf-8")
            shard_dir = Path(downloaded) / "symlink-shard"
            shard_dir.mkdir()
            (shard_dir / "leak.json").symlink_to(secret)
            (shard_dir / "provenance.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "test_run_id": trusted.test_run_id,
                        "run_attempt": trusted.run_attempt,
                        "component": "hipkernelprovider",
                        "test_type": "standard",
                        "shard_index": 1,
                        "total_shards": 1,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                upload_test_outputs.collect_and_upload_test_outputs(
                    artifacts_dir=Path(downloaded),
                    trusted=trusted,
                    output_root=output_root,
                    backend=LocalStorageBackend(Path(s3_staging)),
                    write_step_summary=False,
                )


if __name__ == "__main__":
    unittest.main()
