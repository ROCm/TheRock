# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import json
import os
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
sys.path.insert(0, os.fspath(Path(__file__).parent.parent.parent))

import component_test_jobs as ctj
import fetch_test_configurations
from _therock_utils.workflow_outputs import WorkflowOutputRoot

MANIFEST = """
schema = 1

[defaults]
shards = { comprehensive = 2 }
timeout_minutes = { quick = 5, standard = 40, comprehensive = 60, full = 90 }
shard_mode = "gtest"

[remainder]
shard_mode = "auto"
timeout_minutes = { quick = 5, standard = 45 }

[[group]]
name = "mlops"
labels = ["^hipkernel_Batchnorm", "^hipkernel_Layernorm"]
shards = { standard = 2, full = { linux = 4, windows = 3, wsl = 2 } }

[[group]]
name = "flydsl"
labels = ["^hipkernel_flydsl_"]
test_types = ["standard", "comprehensive", "full"]
allow_empty = true

[[group.exclude_family]]
platform = "windows"
families = ["gfx110X-all"]
reason = "no gfx11 content"
"""

PYTEST_MANIFEST = """
schema = 1

[defaults]
timeout_minutes = { quick = 5, standard = 30 }

[[group]]
name = "gemm"
labels = ["^gemm$", "batched"]

[[group]]
name = "conv"
labels = ["conv"]
allow_empty = true
"""

BASE_CTEST = {
    "job_name": "comp",
    "test_script": "python ./build_tools/github_actions/test_executable_scripts/test_runner.py",
    "total_shards": 4,
    "shard_arr": [1, 2, 3, 4],
    "timeout_minutes": 30,
    "fetch_artifact_args": "--comp --tests",
}

BASE_PYTEST = {
    "job_name": "pycomp",
    "test_script": "python ./build_tools/github_actions/test_executable_scripts/pytest_runner.py",
    "total_shards": 1,
    "shard_arr": [1],
    "timeout_minutes": 30,
    "fetch_artifact_args": "--pycomp --tests",
}


def _env_of(job):
    """Environment assignments prepended to test_script."""
    env = {}
    for token in shlex.split(job["test_script"]):
        key, sep, value = token.partition("=")
        if not sep or not key.isupper():
            break
        env[key] = value
    return env


def _expand(
    manifest_text=MANIFEST,
    base=BASE_CTEST,
    platform="linux",
    test_type="standard",
    excluded=(),
):
    return {
        j["job_name"]: j
        for j in ctj.expand_jobs(
            base,
            ctj.parse_manifest(manifest_text),
            platform=platform,
            test_type=test_type,
            is_excluded=lambda families: any(f in excluded for f in families),
        )
    }


class ResolutionTest(unittest.TestCase):
    def test_shards_precedence_including_wsl(self):
        manifest = ctj.parse_manifest(MANIFEST)
        mlops, flydsl = manifest.groups
        cases = [
            (mlops, "full", "windows", 3),
            (mlops, "full", "wsl", 2),
            (mlops, "standard", "linux", 2),
            (mlops, "comprehensive", "linux", 2),
            (flydsl, "standard", "linux", 1),
        ]
        for job, tier, platform, expected in cases:
            with self.subTest(job=job.name, tier=tier, platform=platform):
                self.assertEqual(
                    ctj.job_shards(manifest, job, tier, platform), expected
                )

    def test_timeout_precedence_and_quick_default(self):
        manifest = ctj.parse_manifest(MANIFEST)
        self.assertEqual(
            ctj.job_timeout_minutes(manifest, manifest.remainder, "standard", "linux"),
            45,
        )
        self.assertEqual(
            ctj.job_timeout_minutes(manifest, manifest.remainder, "full", "linux"), 90
        )
        no_defaults = ctj.parse_manifest(
            'schema = 1\n[[group]]\nname = "a"\nlabels = ["^A$"]\n'
        )
        self.assertEqual(
            ctj.job_timeout_minutes(
                no_defaults, no_defaults.groups[0], "quick", "linux"
            ),
            ctj.MAX_QUICK_TIMEOUT_MINUTES,
        )
        self.assertEqual(
            ctj.job_timeout_minutes(
                no_defaults, no_defaults.groups[0], "standard", "linux"
            ),
            ctj.DEFAULT_TIMEOUT_MINUTES,
        )


class ValidationTest(unittest.TestCase):
    def assertInvalid(self, text, message):
        with self.assertRaises(ctj.ManifestError) as ctx:
            ctj.parse_manifest(text)
        self.assertIn(message, str(ctx.exception))

    def test_schema_version_required(self):
        self.assertInvalid('[[group]]\nname = "a"\nlabels = ["^A$"]\n', "schema")

    def test_unknown_key_rejected(self):
        self.assertInvalid(
            'schema = 1\n[[group]]\nname = "a"\nlabels = ["^A$"]\nshard = 2\n',
            "unknown key",
        )

    def test_unknown_tier_rejected(self):
        self.assertInvalid(
            'schema = 1\n[[group]]\nname = "a"\nlabels = ["^A$"]\n'
            "shards = { nightly = 2 }\n",
            "unknown key",
        )

    def test_shards_per_job_capped(self):
        self.assertInvalid(
            'schema = 1\n[[group]]\nname = "a"\nlabels = ["^A$"]\n'
            f"shards = {{ standard = {ctj.MAX_SHARDS_PER_JOB + 1} }}\n",
            "outside",
        )

    def test_quick_shards_capped_at_one(self):
        self.assertInvalid(
            'schema = 1\n[[group]]\nname = "a"\nlabels = ["^A$"]\n'
            "shards = { quick = 2 }\n",
            "quick cap",
        )

    def test_quick_timeout_capped_at_five_minutes(self):
        self.assertInvalid(
            'schema = 1\n[[group]]\nname = "a"\nlabels = ["^A$"]\n'
            "timeout_minutes = { quick = 6 }\n",
            "quick cap",
        )

    def test_group_omitting_quick_can_have_higher_standard_timeout(self):
        manifest = ctj.parse_manifest(
            'schema = 1\n[[group]]\nname = "a"\nlabels = ["^A$"]\n'
            'test_types = ["standard", "comprehensive", "full"]\n'
            "timeout_minutes = 60\n"
        )
        self.assertEqual(
            manifest.groups[0].test_types, ("standard", "comprehensive", "full")
        )

    def test_shards_per_component_capped(self):
        groups = "".join(
            f'[[group]]\nname = "g{i}"\nlabels = ["^G{i}$"]\n'
            "shards = { standard = 4 }\n"
            for i in range(3)
        )
        # 3 groups x 4 shards + remainder's 1 = 13 > 12.
        self.assertInvalid("schema = 1\n" + groups, "exceeds")

    def test_label_regex_limited_to_portable_subset(self):
        self.assertInvalid(
            'schema = 1\n[[group]]\nname = "a"\nlabels = ["^A\\\\d$"]\n',
            "portable regex",
        )

    def test_invalid_shard_mode_rejected(self):
        self.assertInvalid(
            'schema = 1\n[[group]]\nname = "a"\nlabels = ["^A$"]\n'
            'shard_mode = "bogus"\n',
            "shard_mode",
        )

    def test_exclusion_requires_reason(self):
        self.assertInvalid(
            'schema = 1\n[[group]]\nname = "a"\nlabels = ["^A$"]\n'
            '[[group.exclude_family]]\nplatform = "linux"\nfamilies = ["gfx942"]\n',
            "reason",
        )

    def test_group_cannot_reuse_remainder_name(self):
        self.assertInvalid(
            'schema = 1\n[[group]]\nname = "unit"\nlabels = ["^A$"]\n', "duplicate"
        )


class ExpandTest(unittest.TestCase):
    def test_remainder_and_groups_become_jobs(self):
        jobs = _expand()
        self.assertEqual(list(jobs), ["comp-unit", "comp-mlops", "comp-flydsl"])
        self.assertEqual(jobs["comp-mlops"]["total_shards"], 2)
        self.assertEqual(jobs["comp-mlops"]["shard_arr"], [1, 2])
        self.assertEqual(jobs["comp-mlops"]["base_project"], "comp")
        self.assertEqual(jobs["comp-unit"]["timeout_minutes"], 45)
        self.assertEqual(jobs["comp-flydsl"]["fetch_artifact_args"], "--comp --tests")

    def test_ctest_label_filters_and_shard_mode_reach_test_script(self):
        jobs = _expand()
        self.assertEqual(
            _env_of(jobs["comp-unit"]),
            {
                "TEST_COMPONENT": "comp",
                "TEST_SHARD_MODE": "auto",
                "CTEST_LABEL_EXCLUDE_REGEX": "^hipkernel_Batchnorm|^hipkernel_Layernorm|^hipkernel_flydsl_",
            },
        )
        self.assertEqual(
            _env_of(jobs["comp-mlops"]),
            {
                "TEST_COMPONENT": "comp",
                "TEST_SHARD_MODE": "gtest",
                "CTEST_LABEL_INCLUDE_REGEX": "^hipkernel_Batchnorm|^hipkernel_Layernorm",
                "CTEST_LABEL_DISJOINT_REGEX": "^hipkernel_flydsl_",
            },
        )
        self.assertEqual(_env_of(jobs["comp-flydsl"])["CTEST_ALLOW_EMPTY"], "1")
        self.assertTrue(jobs["comp-unit"]["test_script"].endswith("test_runner.py"))

    def test_group_skipped_on_unlisted_test_type_still_excluded_from_remainder(self):
        jobs = _expand(test_type="quick")
        self.assertNotIn("comp-flydsl", jobs)
        self.assertIn("comp-mlops", jobs)
        self.assertIn(
            "^hipkernel_flydsl_",
            _env_of(jobs["comp-unit"])["CTEST_LABEL_EXCLUDE_REGEX"],
        )

    def test_excluded_group_dropped_but_still_excluded_from_remainder(self):
        jobs = _expand(platform="windows", excluded={"gfx110X-all"})
        self.assertNotIn("comp-flydsl", jobs)
        self.assertIn(
            "^hipkernel_flydsl_",
            _env_of(jobs["comp-unit"])["CTEST_LABEL_EXCLUDE_REGEX"],
        )

    def test_exclusion_is_scoped_to_its_platform(self):
        self.assertIn(
            "comp-flydsl", _expand(platform="linux", excluded={"gfx110X-all"})
        )

    def test_pytest_runner_emits_marker_env_vars(self):
        jobs = _expand(manifest_text=PYTEST_MANIFEST, base=BASE_PYTEST)
        self.assertEqual(list(jobs), ["pycomp-unit", "pycomp-gemm", "pycomp-conv"])
        self.assertEqual(
            _env_of(jobs["pycomp-unit"]),
            {
                "TEST_COMPONENT": "pycomp",
                "PYTEST_GROUP_EXCLUDE_MARKERS": "gemm,batched,conv",
            },
        )
        self.assertEqual(
            _env_of(jobs["pycomp-gemm"]),
            {
                "TEST_COMPONENT": "pycomp",
                "PYTEST_GROUP_INCLUDE_MARKERS": "gemm,batched",
                "PYTEST_GROUP_DISJOINT_MARKERS": "conv",
            },
        )
        self.assertEqual(_env_of(jobs["pycomp-conv"])["PYTEST_ALLOW_EMPTY"], "1")

    def test_pytest_runner_rejects_regex_label_patterns(self):
        bad = 'schema = 1\n[[group]]\nname = "a"\nlabels = ["^foo.bar$"]\n'
        with self.assertRaises(ctj.ManifestError) as ctx:
            _expand(manifest_text=bad, base=BASE_PYTEST)
        self.assertIn("exact marker names", str(ctx.exception))

    def test_unsupported_runner_rejected_fail_closed(self):
        unsupported = {**BASE_CTEST, "test_script": "python ./test_amdsmi.py"}
        with self.assertRaises(ctj.ManifestError) as ctx:
            _expand(base=unsupported)
        self.assertIn("does not invoke a runner supported", str(ctx.exception))

    def test_chained_test_script_rejected_fail_closed(self):
        chained = {
            **BASE_PYTEST,
            "test_script": (
                "python ./build_tools/github_actions/test_executable_scripts/pytest_runner.py "
                "&& python ./build_tools/github_actions/test_executable_scripts/test_runner.py"
            ),
        }
        with self.assertRaises(ctj.ManifestError) as ctx:
            _expand(manifest_text=PYTEST_MANIFEST, base=chained)
        self.assertIn("chains multiple commands", str(ctx.exception))

    def test_all_test_matrix_manifest_entries_use_supported_runners(self):
        for key, entry in fetch_test_configurations.test_matrix.items():
            if "jobs_manifest" in entry:
                kind = ctj.detect_runner_kind(entry["test_script"])
                self.assertIn(
                    kind, ("ctest", "pytest"), f"{key}: unexpected kind {kind}"
                )


class LoadManifestTest(unittest.TestCase):
    SPEC = {"submodule": "rocm-libraries", "path": "x/ci_jobs.toml"}

    def setUp(self):
        self._env = os.environ.copy()
        os.environ.pop(ctj.override_env_var("comp"), None)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)

    def test_outside_ci_keeps_one_job_without_fetching(self):
        with patch.object(ctj, "fetch_manifest_text") as fetch:
            self.assertIsNone(
                ctj.load_manifest(
                    "comp", self.SPEC, platform="linux", artifact_run_id=None
                )
            )
        fetch.assert_not_called()

    def test_fetch_failure_keeps_one_job(self):
        with patch.object(ctj, "fetch_manifest_text", side_effect=OSError("down")):
            self.assertIsNone(
                ctj.load_manifest(
                    "comp", self.SPEC, platform="linux", artifact_run_id="123"
                )
            )

    def test_fetched_invalid_manifest_raises(self):
        with patch.object(ctj, "fetch_manifest_text", return_value="schema = 2\n"):
            with self.assertRaises(ctj.ManifestError):
                ctj.load_manifest(
                    "comp", self.SPEC, platform="linux", artifact_run_id="123"
                )

    def test_local_override_loads_and_validates(self):
        with tempfile.NamedTemporaryFile(
            "w", suffix=".toml", delete=False, encoding="utf-8"
        ) as f:
            f.write(MANIFEST)
            path = Path(f.name)
        self.addCleanup(path.unlink, missing_ok=True)
        os.environ[ctj.override_env_var("comp")] = str(path)
        manifest = ctj.load_manifest("comp", self.SPEC, platform="linux")
        self.assertIsNotNone(manifest)
        self.assertEqual([g.name for g in manifest.groups], ["mlops", "flydsl"])

    def test_external_repo_current_run_fetches_directly_from_github_sha(self):
        expected_url = "https://raw.githubusercontent.com/ROCm/rocm-libraries/deadbeef/x/ci_jobs.toml"

        def fake_get(url, **_):
            self.assertEqual(url, expected_url)
            return MANIFEST.encode()

        with patch.object(
            WorkflowOutputRoot, "from_workflow_run"
        ) as from_run, patch.object(ctj, "_http_get", side_effect=fake_get):
            text = ctj.fetch_manifest_text(
                self.SPEC,
                run_id="123",
                platform="linux",
                artifact_group=None,
                github_repository="ROCm/rocm-libraries",
                github_sha="deadbeef",
                current_run_id="123",
            )
        self.assertEqual(text, MANIFEST)
        from_run.assert_not_called()

    def test_external_repo_cross_run_uses_s3_therock_manifest(self):
        root = WorkflowOutputRoot.for_local(run_id="999", platform="linux", bucket="b")
        therock_manifest = {
            "submodules": [
                {
                    "submodule_path": "rocm-libraries",
                    "submodule_url": "https://github.com/ROCm/rocm-libraries",
                    "pin_sha": "abc123",
                }
            ]
        }
        responses = {
            root.manifest_root().https_url: json.dumps(therock_manifest).encode(),
            "https://raw.githubusercontent.com/ROCm/rocm-libraries/abc123/x/ci_jobs.toml": MANIFEST.encode(),
        }
        with patch.object(
            WorkflowOutputRoot, "from_workflow_run", return_value=root
        ), patch.object(ctj, "_http_get", side_effect=lambda url, **_: responses[url]):
            text = ctj.fetch_manifest_text(
                self.SPEC,
                run_id="999",
                platform="linux",
                artifact_group=None,
                github_repository="ROCm/rocm-libraries",
                github_sha="deadbeef",
                current_run_id="123",
            )
        self.assertEqual(text, MANIFEST)

    def test_reads_manifest_at_built_submodule_commit(self):
        root = WorkflowOutputRoot.for_local(run_id="123", platform="linux", bucket="b")
        therock_manifest = {
            "submodules": [
                {
                    "submodule_path": "rocm-libraries",
                    "submodule_url": "https://github.com/ROCm/rocm-libraries",
                    "pin_sha": "abc123",
                }
            ]
        }
        responses = {
            root.manifest_root().https_url: json.dumps(therock_manifest).encode(),
            "https://raw.githubusercontent.com/ROCm/rocm-libraries/abc123/x/ci_jobs.toml": MANIFEST.encode(),
        }
        with patch.object(
            WorkflowOutputRoot, "from_workflow_run", return_value=root
        ), patch.object(ctj, "_http_get", side_effect=lambda url, **_: responses[url]):
            text = ctj.fetch_manifest_text(
                self.SPEC,
                run_id="123",
                platform="linux",
                artifact_group=None,
                github_repository="ROCm/TheRock",
            )
        self.assertEqual(text, MANIFEST)

    def test_s3_missing_falls_back_to_local_gitlink_for_current_run(self):
        root = WorkflowOutputRoot.for_local(run_id="123", platform="linux", bucket="b")
        gitlink_url = "https://raw.githubusercontent.com/ROCm/rocm-libraries/cafe1234/x/ci_jobs.toml"

        def fake_get(url, **_):
            if url == gitlink_url:
                return MANIFEST.encode()
            raise OSError("404")

        with patch.object(
            WorkflowOutputRoot, "from_workflow_run", return_value=root
        ), patch.object(
            ctj, "_resolve_local_gitlink_raw_url", return_value=gitlink_url
        ), patch.object(
            ctj, "_http_get", side_effect=fake_get
        ):
            text = ctj.fetch_manifest_text(
                self.SPEC,
                run_id="123",
                platform="linux",
                artifact_group=None,
                github_repository="ROCm/TheRock",
                current_run_id="123",
            )
        self.assertEqual(text, MANIFEST)

    def test_s3_missing_does_not_use_local_gitlink_for_different_run(self):
        root = WorkflowOutputRoot.for_local(run_id="999", platform="linux", bucket="b")
        with patch.object(
            WorkflowOutputRoot, "from_workflow_run", return_value=root
        ), patch.object(ctj, "_resolve_local_gitlink_raw_url") as gitlink, patch.object(
            ctj, "_http_get", side_effect=OSError("404")
        ):
            with self.assertRaises(OSError):
                ctj.fetch_manifest_text(
                    self.SPEC,
                    run_id="999",
                    platform="linux",
                    artifact_group=None,
                    github_repository="ROCm/TheRock",
                    current_run_id="123",
                )
        gitlink.assert_not_called()


if __name__ == "__main__":
    unittest.main()
