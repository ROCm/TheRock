# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for multi_arch_ci_data.py.

These cover the typed interfaces the configuration pipeline passes between its
steps: how CIInputs is parsed from the GitHub event context and validated, and
how GitContext is derived. Tests for the pipeline steps that consume them live
in configure_multi_arch_ci_test.py.
"""

import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
import multi_arch_ci_data as cd
from multi_arch_ci_test_helpers import run_from_environ


class TestCIInputs(unittest.TestCase):
    """Test CIInputs dataclass and its properties."""

    def test_event_type_properties(self):
        """Event type properties are mutually exclusive."""
        inputs = cd.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
        )
        self.assertTrue(inputs.is_pull_request)
        self.assertFalse(inputs.is_push)
        self.assertFalse(inputs.is_schedule)
        self.assertFalse(inputs.is_workflow_dispatch)

    def test_defaults(self):
        """Fields with defaults can be omitted."""
        inputs = cd.CIInputs(
            run_id="12345",
            event_name="push",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
        )
        self.assertEqual(inputs.pr_labels, [])
        self.assertEqual(inputs.linux_amdgpu_families, [])
        self.assertEqual(inputs.prebuilt_stages, "")

    def test_build_and_skip_labels_conflict(self):
        inputs = cd.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
        )
        for job in ("native-linux", "python-packages", "pytorch", "jax"):
            with self.subTest(job=job):
                build_label = f"ci:build-{job}"
                skip_label = f"ci:skip-{job}"
                replace(inputs, pr_labels=[build_label]).validate()
                replace(inputs, pr_labels=[skip_label]).validate()
                with self.assertRaisesRegex(
                    ValueError, f"{build_label} conflicts with {skip_label}"
                ):
                    replace(inputs, pr_labels=[build_label, skip_label]).validate()

    def test_build_stages_rejects_incompatible_test_labels(self):
        """build_stages raises error for test_labels requiring skipped stages."""
        inputs = cd.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            build_stages=["compiler-runtime", "runtime-tests"],
            linux_test_labels=["test:hip-tests", "test:rocblas", "test:miopen"],
        )
        # rocblas/miopen require math-libs/ml-libs, not in build_stages
        # Validation happens in CIInputs.validate() (called by from_environ)
        with self.assertRaises(ValueError) as ctx:
            inputs.validate()
        self.assertIn("rocblas", str(ctx.exception))
        self.assertIn("miopen", str(ctx.exception))

    def test_build_stages_allows_compatible_test_labels(self):
        """build_stages allows test_labels that match available stages."""
        inputs = cd.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            build_stages=["compiler-runtime", "runtime-tests"],
            linux_test_labels=["test:hip-tests", "test:kfdtest"],
        )
        # Validation should pass without raising
        inputs.validate()

    def test_build_stages_allows_ci_control_labels(self):
        """ci: control labels like ci:run-multi-gpu are not rejected by build_stages validation."""
        inputs = cd.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            build_stages=["compiler-runtime", "runtime-tests"],
            linux_test_labels=["test:hip-tests", "ci:run-multi-gpu"],
        )
        # Validation should pass without raising - ci:run-multi-gpu is a control label
        inputs.validate()

    def test_build_stages_with_only_control_labels_auto_selects_tests(self):
        """A partial build with only ci:* labels still gets the stage-compatible
        test labels, so tests for components that were not built are not scheduled."""
        inputs = run_from_environ(
            event_name="workflow_dispatch",
            event_payload={},
            extra_env={
                "LINUX_AMDGPU_FAMILIES": "gfx110X",
                "PR_LABELS": "ci:run-wsl",
                "BUILD_STAGES": "compiler-runtime,runtime-tests,wsl-rocdxg",
            },
        )
        self.assertEqual(
            sorted(inputs.linux_test_labels),
            ["ci:run-wsl", "test:hip-tests", "test:kfdtest", "test:rocrtst"],
        )

    def test_skip_rocm_rejects_conflicting_inputs(self):
        inputs = cd.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            pr_labels=["ci:skip-rocm"],
        )
        cases = [
            (
                {"pr_labels": ["ci:skip-rocm", label]},
                "conflicts with.*require ROCm artifacts",
            )
            for label in (
                "ci:build-python-packages",
                "ci:build-native-linux",
                "ci:build-native-windows",
            )
        ] + [
            ({"build_stages": ["compiler-runtime"]}, "cannot be combined"),
            ({"prebuilt_stages": "compiler-runtime"}, "cannot be combined"),
            ({"baseline_run_id": "54321"}, "cannot be combined"),
        ]
        inputs.validate()
        for overrides, message in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    replace(inputs, **overrides).validate()


class TestCIInputsFromEnviron(unittest.TestCase):
    """Test CIInputs.from_environ() with event payload fixtures.

    GitHub Actions provides the full webhook event payload as a JSON file
    via GITHUB_EVENT_PATH. Each event type has a different payload structure:
    - workflow_dispatch: inputs are in event.inputs
    - pull_request: PR labels are in event.pull_request.labels
    - push: the previous HEAD SHA is in event.before

    See: https://docs.github.com/en/actions/writing-workflows/choosing-what-your-workflow-does/store-information-in-environment-variables#default-environment-variables
    """

    def test_workflow_dispatch_default_inputs(self):
        """Absent optional inputs use defaults; the helper supplies GitHub context."""
        with patch.dict(os.environ, {}, clear=True):
            inputs = run_from_environ(event_name="workflow_dispatch", event_payload={})
        self.assertEqual(inputs.pr_labels, [])
        self.assertEqual(inputs.linux_test_labels, [])
        self.assertEqual(inputs.windows_test_labels, [])
        self.assertEqual(inputs.linux_amdgpu_families, [])
        self.assertEqual(inputs.windows_amdgpu_families, [])
        self.assertEqual(inputs.python_versions, [])
        self.assertEqual(inputs.built_rocm_version, "")
        self.assertEqual(inputs.build_stages, [])
        self.assertEqual(inputs.prebuilt_stages, "")
        self.assertEqual(inputs.baseline_run_id, "")
        self.assertEqual(inputs.release_type, "ci")
        self.assertTrue(inputs.run_rocm_tests)
        self.assertTrue(inputs.build_python_packages)
        self.assertTrue(inputs.build_pytorch)
        self.assertTrue(inputs.build_native_linux)
        self.assertFalse(inputs.build_jax)

    def test_workflow_dispatch_reads_inputs_from_env(self):
        """Workflow inputs (families, labels, prebuilt config) come from env vars."""
        inputs = run_from_environ(
            event_name="workflow_dispatch",
            event_payload={},
            extra_env={
                "LINUX_AMDGPU_FAMILIES": "gfx94X, gfx120X",
                "PR_LABELS": " ci:skip-pytorch, test:rocprim, ,test_filter:comprehensive,some-other-label ",
                "WINDOWS_AMDGPU_FAMILIES": "",
                "PREBUILT_STAGES": "compiler-runtime,runtime-tests",
                "BASELINE_RUN_ID": "12345",
                "BUILD_PYTORCH": "false",
                "BUILD_JAX": "true",
                "RUN_ROCM_TESTS": "false",
                "PYTHON_VERSION": "3.12",
                "ROCM_PACKAGE_VERSION": "10.2.0.dev0+abcdef",
                "THEROCK_CHECKOUT_REF": "main",
                "THEROCK_CHECKOUT_COMMIT": "a" * 40,
                "PULL_REQUEST_OPT_IN_LABEL": "ci:host-asan",
                "PULL_REQUEST_OPT_OUT_LABEL": "ci:no-host-asan",
            },
        )
        self.assertEqual(inputs.linux_amdgpu_families, ["gfx94x", "gfx120x"])

        # pr_labels is parsed but unfiltered
        self.assertEqual(
            inputs.pr_labels,
            [
                "ci:skip-pytorch",
                "test:rocprim",
                "test_filter:comprehensive",
                "some-other-label",
            ],
        )
        # linux_test_labels and windows_test_labels filter to just `test:` and `ci:`
        self.assertEqual(inputs.linux_test_labels, ["test:rocprim", "ci:skip-pytorch"])
        self.assertEqual(
            inputs.windows_test_labels, ["test:rocprim", "ci:skip-pytorch"]
        )

        self.assertEqual(inputs.prebuilt_stages, "compiler-runtime,runtime-tests")
        self.assertEqual(inputs.baseline_run_id, "12345")
        self.assertFalse(inputs.build_pytorch)
        self.assertTrue(inputs.build_jax)
        self.assertFalse(inputs.run_rocm_tests)
        self.assertEqual(inputs.python_versions, ["3.12"])
        self.assertEqual(inputs.built_rocm_version, "10.2.0.dev0+abcdef")
        self.assertEqual(inputs.checkout_ref, "main")
        self.assertEqual(inputs.checkout_commit, "a" * 40)
        self.assertEqual(inputs.pull_request_opt_in_label, "ci:host-asan")
        self.assertEqual(inputs.pull_request_opt_out_label, "ci:no-host-asan")

    def test_pull_request_extracts_labels(self):
        """PR labels are extracted from event.pull_request.labels."""
        inputs = run_from_environ(
            event_name="pull_request",
            event_payload={
                "pull_request": {
                    "labels": [
                        {"name": "ci:gfx950", "id": 1},
                        {"name": "test:rocprim", "id": 2},
                    ]
                }
            },
            commit_ref="feature-branch",
        )
        self.assertEqual(inputs.pr_labels, ["ci:gfx950", "test:rocprim"])
        self.assertEqual(inputs.base_ref, "HEAD^")
        self.assertFalse(inputs.is_draft_pr)

    def test_pull_request_extracts_draft_state(self):
        """event.pull_request.draft is carried into is_draft_pr."""
        inputs = run_from_environ(
            event_name="pull_request",
            event_payload={"pull_request": {"draft": True}},
        )
        self.assertTrue(inputs.is_draft_pr)

    def test_non_pull_request_event_is_never_draft(self):
        """Draft state is only read for pull_request events.

        The payload carries pull_request.draft even though no real push,
        schedule or workflow_dispatch webhook would, so this fails if the
        draft read ever moves out of the pull_request branch.
        """
        for event_name in ("push", "schedule", "workflow_dispatch"):
            with self.subTest(event_name=event_name):
                inputs = run_from_environ(
                    event_name=event_name,
                    event_payload={"pull_request": {"draft": True}},
                )
                self.assertFalse(inputs.is_draft_pr)

    def test_pull_request_test_labels_extracted_to_test_labels(self):
        """PR test:* and ci:* labels are merged into linux/windows_test_labels."""
        inputs = run_from_environ(
            event_name="pull_request",
            event_payload={
                "pull_request": {
                    "labels": [
                        {"name": "test:rccl", "id": 1},
                        {"name": "test:rocprim", "id": 2},
                        {"name": "ci:gfx950", "id": 3},
                    ]
                }
            },
        )
        self.assertEqual(
            inputs.linux_test_labels, ["test:rccl", "test:rocprim", "ci:gfx950"]
        )
        self.assertEqual(
            inputs.windows_test_labels, ["test:rccl", "test:rocprim", "ci:gfx950"]
        )

    def test_ci_run_multi_gpu_label_passed_to_test_labels(self):
        """ci:run-multi-gpu label is included in linux/windows_test_labels."""
        inputs = run_from_environ(
            event_name="pull_request",
            event_payload={
                "pull_request": {
                    "labels": [
                        {"name": "ci:run-multi-gpu", "id": 1},
                        {"name": "test:rccl", "id": 2},
                    ]
                }
            },
        )
        self.assertIn("ci:run-multi-gpu", inputs.linux_test_labels)
        self.assertIn("ci:run-multi-gpu", inputs.windows_test_labels)
        self.assertIn("test:rccl", inputs.linux_test_labels)
        self.assertIn("test:rccl", inputs.windows_test_labels)

    def test_ci_run_multi_gpu_label_alone(self):
        """ci:run-multi-gpu label without other test labels."""
        inputs = run_from_environ(
            event_name="pull_request",
            event_payload={
                "pull_request": {
                    "labels": [
                        {"name": "ci:run-multi-gpu", "id": 1},
                    ]
                }
            },
        )
        self.assertEqual(inputs.linux_test_labels, ["ci:run-multi-gpu"])
        self.assertEqual(inputs.windows_test_labels, ["ci:run-multi-gpu"])

    def test_ci_no_downstream_test_label_passed_to_test_labels(self):
        """ci:no-downstream-test label is included in linux/windows_test_labels."""
        inputs = run_from_environ(
            event_name="pull_request",
            event_payload={
                "pull_request": {
                    "labels": [
                        {"name": "ci:no-downstream-test", "id": 1},
                        {"name": "test:rocblas", "id": 2},
                    ]
                }
            },
        )
        self.assertIn("ci:no-downstream-test", inputs.linux_test_labels)
        self.assertIn("ci:no-downstream-test", inputs.windows_test_labels)
        self.assertIn("test:rocblas", inputs.linux_test_labels)
        self.assertIn("test:rocblas", inputs.windows_test_labels)

    def test_ci_no_downstream_test_label_alone(self):
        """ci:no-downstream-test label without other test labels."""
        inputs = run_from_environ(
            event_name="pull_request",
            event_payload={
                "pull_request": {
                    "labels": [
                        {"name": "ci:no-downstream-test", "id": 1},
                    ]
                }
            },
        )
        self.assertEqual(inputs.linux_test_labels, ["ci:no-downstream-test"])
        self.assertEqual(inputs.windows_test_labels, ["ci:no-downstream-test"])

    def test_push_reads_before_sha(self):
        """Push events use event.before as the diff base."""
        inputs = run_from_environ(
            event_name="push",
            event_payload={"before": "abc123def456"},
        )
        self.assertEqual(inputs.base_ref, "abc123def456")

    def test_push_created_ref_disables_path_filtering(self):
        """Push events for newly created refs do not have a reliable diff base."""
        inputs = run_from_environ(
            event_name="push",
            event_payload={"before": "0" * 40},
        )
        self.assertIsNone(inputs.base_ref)

    def test_external_repo_reads_from_env(self):
        """External repo JSON is read from EXTERNAL_REPO env var."""
        inputs = run_from_environ(
            event_name="workflow_dispatch",
            event_payload={},
            extra_env={
                "EXTERNAL_REPO": '{"repository":"ROCm/rocm-libraries","ref":"abc123"}',
            },
        )
        self.assertEqual(
            inputs.external_repo, '{"repository":"ROCm/rocm-libraries","ref":"abc123"}'
        )

    def test_external_repo_defaults_to_empty(self):
        """External repo defaults to empty string when not set."""
        inputs = run_from_environ(
            event_name="workflow_dispatch",
            event_payload={},
        )
        self.assertEqual(inputs.external_repo, "")


class TestGitContext(unittest.TestCase):
    """Test GitContext methods."""

    def test_from_external_repo_creates_context_with_repo_name(self):
        """from_external_repo creates context with repo name as changed file."""
        git = cd.GitContext.from_external_repo("rocm-libraries")
        self.assertEqual(git.changed_files, ["rocm-libraries"])
        self.assertEqual(git.submodule_paths, ["rocm-libraries"])

    def test_from_external_repo_has_submodule_changes(self):
        """from_external_repo sets has_submodule_changes to True."""
        git = cd.GitContext.from_external_repo("rocm-libraries")
        self.assertTrue(git.has_submodule_changes)

    def test_from_external_repo_empty_name(self):
        """from_external_repo handles empty name."""
        git = cd.GitContext.from_external_repo("")
        self.assertEqual(git.changed_files, [""])
        self.assertEqual(git.submodule_paths, [""])


if __name__ == "__main__":
    unittest.main()
