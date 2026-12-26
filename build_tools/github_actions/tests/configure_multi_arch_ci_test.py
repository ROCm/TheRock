# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for configure_multi_arch_ci.py.

Each test demonstrates the pattern for testing a pipeline step:
construct the input dataclass, call the function, assert on the output.
No environment variables or filesystem access needed (except from_environ tests).
"""

import json
import os
import re
import sys
import tempfile
import unittest
from dataclasses import fields, replace
from pathlib import Path
from unittest.mock import call, patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
import configure_multi_arch_ci as cm
import fetch_test_configurations
import configure_pytorch_release_matrix as pytorch_release_matrix
from amdgpu_family_matrix import (
    MULTI_GPU_RUNNER_KEYS,
    get_all_families_for_trigger_types,
)
from configure_multi_arch_ci_summary import format_summary
from workflow_utils import WORKFLOWS_DIR

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_from_environ(
    event_name: str,
    event_payload: dict,
    *,
    commit_ref: str = "main",
    build_variant: str = "release",
    extra_env: dict[str, str] | None = None,
) -> cm.CIInputs:
    """Call CIInputs.from_environ() with a synthetic event payload.

    GitHub Actions sets GITHUB_EVENT_PATH to a JSON file containing the full
    webhook event payload. This helper writes a temporary JSON file and patches
    the environment to simulate that.

    Workflow inputs (families, labels, prebuilt config) are passed via env vars,
    matching how setup_multi_arch.yml passes them to the script.

    See: https://docs.github.com/en/actions/writing-workflows/choosing-what-your-workflow-does/store-information-in-environment-variables#default-environment-variables
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(event_payload, f)
        event_path = f.name

    try:
        env = {
            "GITHUB_RUN_ID": "12345",
            "GITHUB_EVENT_NAME": event_name,
            "GITHUB_EVENT_PATH": event_path,
            "GITHUB_REF_NAME": commit_ref,
            "BUILD_VARIANT": build_variant,
        }
        if extra_env:
            env.update(extra_env)
        with patch.dict(os.environ, env, clear=False):
            return cm.CIInputs.from_environ()
    finally:
        os.unlink(event_path)


def _jobs(
    *,
    test_type: str = "quick",
    prebuilt_stages: list[str] | None = None,
    baseline_run_id: str = "",
    build_pytorch: bool = True,
    test_pytorch: bool = False,
    build_jax: bool = False,
    test_rocm_action: cm.JobAction = cm.JobAction.RUN,
) -> cm.JobDecisions:
    """Construct default job decisions for tests that exercise later stages."""
    prebuilt_stages = prebuilt_stages or []
    return cm.JobDecisions(
        build_rocm=cm.BuildRocmDecision(
            action=cm.JobAction.RUN,
            stage_decisions={stage: cm.JobAction.PREBUILT for stage in prebuilt_stages},
            baseline_run_id=baseline_run_id,
        ),
        test_rocm=cm.TestRocmDecision(
            action=test_rocm_action,
            test_type=test_type,
        ),
        build_rocm_python=cm.JobGroupDecision(action=cm.JobAction.RUN),
        build_pytorch=cm.JobGroupDecision(
            action=cm.JobAction.RUN if build_pytorch else cm.JobAction.SKIP
        ),
        test_pytorch=cm.JobGroupDecision(
            action=cm.JobAction.RUN if test_pytorch else cm.JobAction.SKIP
        ),
        build_jax=cm.JobGroupDecision(
            action=cm.JobAction.RUN if build_jax else cm.JobAction.SKIP
        ),
    )


def _no_stage_reuse() -> cm.AutoStageReuse:
    """A reuse analysis that found nothing to reuse.

    Stands in for compute_auto_stage_reuse() in tests about other decisions,
    which must not reach GitHub or artifact storage to look for a baseline.
    """
    return cm.AutoStageReuse(
        mode=cm.StageReuseMode.DRY_RUN,
        candidate_stages=(),
        rebuild_stages=(),
        full_rebuild_required=False,
        baseline_run_id="",
        baseline_html_url=None,
        available_stages=(),
        unavailable_stages=(),
        applied_reuse_stages=(),
        reasons=(),
    )


# ---------------------------------------------------------------------------
# CIInputs — construction and properties
# ---------------------------------------------------------------------------


class TestCIInputs(unittest.TestCase):
    """Test CIInputs dataclass and its properties."""

    def test_event_type_properties(self):
        """Event type properties are mutually exclusive."""
        inputs = cm.CIInputs(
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
        inputs = cm.CIInputs(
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
        inputs = cm.CIInputs(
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
        inputs = cm.CIInputs(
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
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            build_stages=["compiler-runtime", "runtime-tests"],
            linux_test_labels=["test:hip-tests", "test:rocrtst"],
        )
        # Validation should pass without raising
        inputs.validate()

    def test_build_stages_allows_ci_control_labels(self):
        """ci: control labels like ci:run-multi-gpu are not rejected by build_stages validation."""
        inputs = cm.CIInputs(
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

    def test_build_stages_validates_a_group_label_by_its_members(self):
        """A group label is judged by the jobs it expands to, not by its name.

        test:rocgdb names no test job of its own: the matrix expands it to
        rocgdb-cpu and rocgdb-gpu, both built by debug-tools. Checking the bare
        name here would reject a label the matrix goes on to run.
        https://github.com/ROCm/TheRock/pull/10434#pullrequestreview-6264937419
        """
        allowed = cm._get_allowed_test_labels_for_stages(["debug-tools"])
        self.assertNotIn("rocgdb", allowed)
        self.assertTrue(
            set(fetch_test_configurations.TEST_LABEL_GROUPS["rocgdb"]) <= set(allowed)
        )

        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            build_stages=["debug-tools"],
            linux_test_labels=["test:rocgdb"],
        )
        inputs.validate()

        # The group is still unsatisfiable when no stage of the build produces
        # any of its members, so expansion widens nothing it should not.
        with self.assertRaisesRegex(ValueError, "test:rocgdb"):
            replace(inputs, build_stages=["math-libs"]).validate()

    def test_build_stages_bound_tests_without_inventing_labels(self):
        """A partial build bounds tests to what it built via stage_test_allowlist.

        The labels stay exactly what was asked for. Synthesizing test:* labels
        here instead would make the bound indistinguishable from a request, and
        downstream a request may override the project scope."""
        stages = ["compiler-runtime", "runtime-tests", "wsl-rocdxg"]
        inputs = _run_from_environ(
            event_name="workflow_dispatch",
            event_payload={},
            extra_env={
                "LINUX_AMDGPU_FAMILIES": "gfx110X",
                "PR_LABELS": "ci:run-wsl",
                "BUILD_STAGES": ",".join(stages),
            },
        )
        self.assertEqual(inputs.linux_test_labels, ["ci:run-wsl"])
        self.assertEqual(
            cm._get_allowed_test_labels_for_stages(stages),
            [
                "amdsmi",
                "aqlprofile",
                "hip-tests",
                "profiler-hub",
                "rocprofiler-sdk",
                "rocrtst",
            ],
        )

    def test_run_wsl_adds_wsl_rocdxg_to_partial_build(self):
        """A narrowed build (e.g. an external repo PR) still builds wsl-rocdxg,
        the WSL libhsakmt that ci:run-wsl tests need, on top of the requested
        stages, which stay unchanged."""
        for labels, expect_wsl in (("ci:run-wsl,ci:gfx110X-all", True), ("", False)):
            with self.subTest(labels=labels):
                inputs = _run_from_environ(
                    event_name="pull_request",
                    event_payload={
                        "pull_request": {
                            "labels": [
                                {"name": name} for name in labels.split(",") if name
                            ],
                            "base": {"ref": "develop"},
                        }
                    },
                    extra_env={"BUILD_STAGES": "compiler-runtime,dctools-core"},
                )
                self.assertEqual(
                    inputs.build_stages, ["compiler-runtime", "dctools-core"]
                )
                skipped = cm.decide_jobs(
                    inputs, cm.GitContext(), cm.TargetSelection()
                ).build_rocm.skipped_stages
                self.assertEqual("wsl-rocdxg" not in skipped, expect_wsl)
                self.assertNotIn("compiler-runtime", skipped)
                self.assertNotIn("dctools-core", skipped)
                self.assertIn("math-libs", skipped)

    def test_skip_rocm_rejects_conflicting_inputs(self):
        inputs = cm.CIInputs(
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


class TestAllowedTestLabelsForStages(unittest.TestCase):
    """The stage -> allowed test label mapping agrees with the build topology."""

    def test_every_allowed_label_is_a_real_test_component(self):
        # _get_allowed_test_labels_for_stages() gates test:* labels on a partial
        # build, so a label it emits that no test job answers to is a label the
        # matrix would go on to drop.
        selectors = {
            selector
            for key, entry in fetch_test_configurations.test_matrix.items()
            for selector in (key, entry.get("base_project", key))
        }
        for stage in cm._get_all_build_stages():
            for label in cm._get_allowed_test_labels_for_stages([stage]):
                self.assertIn(label, selectors, f"{label!r} is not a test job")

    def test_components_are_testable_by_the_stage_that_builds_them(self):
        # math-libs builds miopen, so a math-libs build must be allowed to test
        # it. The mapping is derived from the topology to keep that true.
        allowed = cm._get_allowed_test_labels_for_stages(["math-libs"])
        for component in ["miopen", "miopenprovider", "hipdnn", "rocblas"]:
            self.assertIn(component, allowed)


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
            inputs = _run_from_environ(event_name="workflow_dispatch", event_payload={})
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
        inputs = _run_from_environ(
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
                "LINUX_TEST_AMDGPU_FAMILIES": "gfx90a, gfx950",
                "WINDOWS_TEST_AMDGPU_FAMILIES": "gfx1151",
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
        self.assertEqual(inputs.linux_test_amdgpu_families, ["gfx90a", "gfx950"])
        self.assertEqual(inputs.windows_test_amdgpu_families, ["gfx1151"])

    def test_pull_request_extracts_labels(self):
        """PR labels are extracted from event.pull_request.labels."""
        inputs = _run_from_environ(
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
        inputs = _run_from_environ(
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
                inputs = _run_from_environ(
                    event_name=event_name,
                    event_payload={"pull_request": {"draft": True}},
                )
                self.assertFalse(inputs.is_draft_pr)

    def _run_pull_request_with_live_state(
        self, payload_pr: dict, live_pr: dict | Exception
    ) -> tuple[cm.CIInputs, object]:
        """Run from_environ for a pull_request event with a mocked live lookup.

        Returns the parsed inputs and the mock, so tests can check the call.
        """
        mock_kwargs = (
            {"side_effect": live_pr}
            if isinstance(live_pr, Exception)
            else {"return_value": live_pr}
        )
        with patch.object(cm, "gha_query_pull_request", **mock_kwargs) as query:
            inputs = _run_from_environ(
                event_name="pull_request",
                event_payload={
                    "number": 42,
                    "pull_request": {"number": 42, **payload_pr},
                },
                extra_env={"GITHUB_REPOSITORY": "ROCm/rocm-libraries"},
            )
        return inputs, query

    def test_pull_request_live_draft_state_overrides_stale_payload(self):
        """A late synchronize run whose payload still says draft must build.

        GitHub can start the run for a push made while the pull request was a
        draft after the ready_for_review run that followed it. Its payload
        still has draft=true; trusting it skipped CI on a ready pull request,
        cancelled the real run, and left a green summary.
        """
        inputs, query = self._run_pull_request_with_live_state(
            payload_pr={"draft": True, "labels": []},
            live_pr={"number": 42, "draft": False, "labels": []},
        )
        query.assert_called_once_with("ROCm/rocm-libraries", 42)
        self.assertFalse(inputs.is_draft_pr)
        outputs = cm.configure(
            replace(inputs, built_rocm_version="10.2.0.dev0+abcdef"),
            cm.GitContext(changed_files=["CMakeLists.txt"]),
        )
        self.assertTrue(outputs.is_ci_enabled)
        self.assertEqual(outputs.summary_failure_reason, "")

    def test_pull_request_live_draft_state_still_skips_real_drafts(self):
        """A pull request that is still a draft keeps skipping."""
        inputs, _ = self._run_pull_request_with_live_state(
            payload_pr={"draft": True, "labels": []},
            live_pr={"draft": True, "labels": []},
        )
        self.assertTrue(inputs.is_draft_pr)
        outputs = cm.configure(inputs, cm.GitContext(changed_files=["CMakeLists.txt"]))
        self.assertFalse(outputs.is_ci_enabled)
        self.assertEqual(outputs.summary_failure_reason, cm.DRAFT_SKIP_SUMMARY_FAILURE)

    def test_pull_request_live_labels_override_stale_payload(self):
        """Labels added after the event fired are honored.

        ci:run-on-draft added right after a push must not be lost to the push
        run's older payload, and the derived test label lists follow suit.
        """
        inputs, _ = self._run_pull_request_with_live_state(
            payload_pr={"draft": True, "labels": [{"name": "test:rocprim"}]},
            live_pr={
                "draft": True,
                "labels": [{"name": "test:rocprim"}, {"name": "ci:run-on-draft"}],
            },
        )
        self.assertEqual(inputs.pr_labels, ["test:rocprim", "ci:run-on-draft"])
        self.assertIn("ci:run-on-draft", inputs.linux_test_labels)
        outputs = cm.configure(
            replace(inputs, built_rocm_version="10.2.0.dev0+abcdef"),
            cm.GitContext(changed_files=["CMakeLists.txt"]),
        )
        self.assertTrue(outputs.is_ci_enabled)

    def test_pull_request_lookup_failure_falls_back_to_payload(self):
        """An API error keeps the payload values instead of failing setup."""
        inputs, query = self._run_pull_request_with_live_state(
            payload_pr={"draft": True, "labels": [{"name": "ci:gfx950"}]},
            live_pr=cm.GitHubAPIError("HTTP 502 error"),
        )
        query.assert_called_once()
        self.assertTrue(inputs.is_draft_pr)
        self.assertEqual(inputs.pr_labels, ["ci:gfx950"])

    def test_pull_request_without_number_uses_payload(self):
        """Without a pull request number there is nothing to look up."""
        with patch.object(cm, "gha_query_pull_request") as query:
            inputs = _run_from_environ(
                event_name="pull_request",
                event_payload={"pull_request": {"draft": True}},
                extra_env={"GITHUB_REPOSITORY": "ROCm/TheRock"},
            )
        query.assert_not_called()
        self.assertTrue(inputs.is_draft_pr)

    def test_non_pull_request_events_never_query_pull_request(self):
        """push, schedule and workflow_dispatch runs make no pull request lookup."""
        for event_name in ("push", "schedule", "workflow_dispatch"):
            with self.subTest(event_name=event_name):
                with patch.object(cm, "gha_query_pull_request") as query:
                    _run_from_environ(
                        event_name=event_name,
                        event_payload={"number": 42, "pull_request": {"number": 42}},
                        extra_env={"GITHUB_REPOSITORY": "ROCm/TheRock"},
                    )
                query.assert_not_called()

    def test_pull_request_test_labels_extracted_to_test_labels(self):
        """PR test:* and ci:* labels are merged into linux/windows_test_labels."""
        inputs = _run_from_environ(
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
        inputs = _run_from_environ(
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
        inputs = _run_from_environ(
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
        inputs = _run_from_environ(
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
        inputs = _run_from_environ(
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
        inputs = _run_from_environ(
            event_name="push",
            event_payload={"before": "abc123def456"},
        )
        self.assertEqual(inputs.base_ref, "abc123def456")

    def test_push_created_ref_disables_path_filtering(self):
        """Push events for newly created refs do not have a reliable diff base."""
        inputs = _run_from_environ(
            event_name="push",
            event_payload={"before": "0" * 40},
        )
        self.assertIsNone(inputs.base_ref)

    def test_external_repo_reads_from_env(self):
        """External repo JSON is read from EXTERNAL_REPO env var."""
        inputs = _run_from_environ(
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
        inputs = _run_from_environ(
            event_name="workflow_dispatch",
            event_payload={},
        )
        self.assertEqual(inputs.external_repo, "")


class TestGitContext(unittest.TestCase):
    """Test GitContext methods."""

    def test_from_external_repo_creates_context_with_repo_name(self):
        """from_external_repo creates context with repo name as changed file."""
        git = cm.GitContext.from_external_repo("rocm-libraries")
        self.assertEqual(git.changed_files, ["rocm-libraries"])
        self.assertEqual(git.submodule_paths, ["rocm-libraries"])

    def test_from_external_repo_has_submodule_changes(self):
        """from_external_repo sets has_submodule_changes to True."""
        git = cm.GitContext.from_external_repo("rocm-libraries")
        self.assertTrue(git.has_submodule_changes)

    def test_from_external_repo_empty_name(self):
        """from_external_repo handles empty name."""
        git = cm.GitContext.from_external_repo("")
        self.assertEqual(git.changed_files, [""])
        self.assertEqual(git.submodule_paths, [""])


class TestResolveChangedProjects(unittest.TestCase):
    """What downstream test selection is told changed."""

    _SUBMODULES = ["rocm-libraries", "rocm-systems", "amd-llvm"]

    def _inputs(self, **kwargs):
        return cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="main",
            build_variant="release",
            **kwargs,
        )

    def _resolve(self, changed_files, **input_kwargs):
        return cm.resolve_changed_projects(
            self._inputs(**input_kwargs),
            cm.GitContext(
                changed_files=changed_files, submodule_paths=self._SUBMODULES
            ),
            external_skip_patterns=None,
            repo_projects=[],
        )

    _EXTERNAL = '{"repository":"ROCm/rocm-libraries","ref":"abc123"}'

    def _resolve_external(self, external_changed_files, repo_projects=()):
        return cm.resolve_changed_projects(
            self._inputs(external_repo=self._EXTERNAL),
            cm.GitContext.from_external_repo(
                "rocm-libraries", external_changed_files=external_changed_files
            ),
            external_skip_patterns=None,
            repo_projects=list(repo_projects),
        )

    def test_monorepo_bump_hands_down_its_name(self):
        self.assertEqual(self._resolve(["rocm-libraries"]), ["rocm-libraries"])
        self.assertEqual(self._resolve(["rocm-systems"]), ["rocm-systems"])

    def test_bumping_both_monorepos_reports_both(self):
        self.assertEqual(
            self._resolve(["rocm-systems", "rocm-libraries"]),
            ["rocm-libraries", "rocm-systems"],
        )

    def test_non_monorepo_bump_runs_everything(self):
        # amd-llvm is submoduled separately and carries no attribution to scope by.
        self.assertEqual(self._resolve(["amd-llvm"]), [])
        self.assertEqual(self._resolve(["rocm-libraries", "amd-llvm"]), [])

    def test_bump_alongside_other_changes_runs_everything(self):
        self.assertEqual(self._resolve(["rocm-libraries", "CMakeLists.txt"]), [])

    def test_external_run_falls_back_to_its_own_monorepo(self):
        # The cases that sent rocm-systems tests into rocm-libraries CI: a
        # caller-workflow-only diff, and a scheduled run with no diff at all.
        # Neither narrows to projects, and neither can reach rocm-systems.
        self.assertEqual(
            self._resolve_external([".github/workflows/therock-multi-arch-ci.yml"]),
            ["rocm-libraries"],
        )
        self.assertEqual(self._resolve_external(None), ["rocm-libraries"])

    def test_external_project_scope_beats_the_monorepo_fallback(self):
        # A project path is strictly tighter, so the fallback must not widen it.
        self.assertEqual(
            self._resolve_external(
                ["projects/rocprim/CMakeLists.txt"], repo_projects=["projects/rocprim"]
            ),
            ["projects/rocprim"],
        )

    def test_no_git_context_runs_everything(self):
        self.assertEqual(
            cm.resolve_changed_projects(self._inputs(), cm.GitContext(), None, []),
            [],
        )

    def test_caller_project_list_wins(self):
        # multi_arch_ci.yml passes its changed_projects input into setup, so
        # this branch is the one a caller-pinned scope actually takes.
        self.assertEqual(
            self._resolve(
                ["rocm-libraries"],
                changed_projects=["projects/rocblas", "projects/rocprim"],
            ),
            ["projects/rocblas", "projects/rocprim"],
        )


class TestMonorepoScopeDoesNotNarrowTheBuild(unittest.TestCase):
    """A monorepo name scopes tests; it must not buy extra build reuse.

    changed_projects also feeds prebuilt-stage filtering, where a name that
    resolves to no subproject would otherwise read as "no stage invalidated"
    and copy stages the bump may well have invalidated.
    """

    _PREBUILT = ["cv-libs", "math-libs", "comm-libs"]

    def _prebuilt_stages(self, changed_projects, repo_projects):
        return cm._drop_stages_affected_by_changed_projects(
            self._PREBUILT, changed_projects, repo_projects
        )

    def test_monorepo_name_falls_back_to_the_repo_upper_bound(self):
        # Identical to naming nothing at all: the scope could not be narrowed.
        repo = ["projects/rpp"]
        self.assertEqual(
            self._prebuilt_stages(["rocm-libraries"], repo),
            self._prebuilt_stages([], repo),
        )

    def test_monorepo_name_does_not_pass_off_as_a_narrowed_scope(self):
        # projects/rpp compiles into cv-libs, so cv-libs must not be copied.
        self.assertNotIn(
            "cv-libs", self._prebuilt_stages(["rocm-libraries"], ["projects/rpp"])
        )

    def test_project_paths_still_narrow(self):
        self.assertEqual(
            self._prebuilt_stages(
                ["projects/rpp"], ["projects/rpp", "projects/rocblas"]
            ),
            ["math-libs", "comm-libs"],
        )


# ---------------------------------------------------------------------------
# Step 2: Check Skip CI
# ---------------------------------------------------------------------------


class TestShouldSkipCI(unittest.TestCase):
    """Test the skip CI gate.

    Path filtering logic is tested in configure_ci_path_filters_test.py.
    These tests mock is_ci_run_required and verify should_skip_ci's own
    logic: label handling, None changed_files passthrough, and delegation.
    """

    def _inputs(self, **kwargs):
        defaults = dict(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
        )
        defaults.update(kwargs)
        return cm.CIInputs(**defaults)

    def test_skip_ci_label(self):
        """PR with ci:skip label skips CI regardless of changed files."""
        inputs = self._inputs(pr_labels=["ci:skip"])
        git = cm.GitContext(changed_files=["CMakeLists.txt"])
        self.assertTrue(cm.should_skip_ci(inputs, git))

    def test_pr_without_skip_label_proceeds(self):
        """PR without ci:skip label proceeds to path filtering."""
        inputs = self._inputs(pr_labels=[])
        git = cm.GitContext(changed_files=["CMakeLists.txt"])
        self.assertFalse(cm.should_skip_ci(inputs, git))

    def test_draft_state_is_not_checked(self):
        """configure() checks the draft state after this gate, not this gate.

        The draft skip tests are in TestConfigurePipeline.
        """
        inputs = self._inputs(is_draft_pr=True)
        git = cm.GitContext(changed_files=["CMakeLists.txt"])
        self.assertFalse(cm.should_skip_ci(inputs, git))

    def test_ci_skip_wins_over_run_on_draft(self):
        """ci:skip takes priority when combined with ci:run-on-draft."""
        inputs = self._inputs(
            is_draft_pr=True, pr_labels=["ci:skip", "ci:run-on-draft"]
        )
        git = cm.GitContext(changed_files=["CMakeLists.txt"])
        self.assertTrue(cm.should_skip_ci(inputs, git))

    def test_non_draft_pr_runs(self):
        """Ready-for-review PR runs CI without the opt-in label."""
        inputs = self._inputs(is_draft_pr=False)
        git = cm.GitContext(changed_files=["CMakeLists.txt"])
        self.assertFalse(cm.should_skip_ci(inputs, git))

    @patch("configure_multi_arch_ci.is_ci_run_required", return_value=False)
    def test_path_filter_says_skip(self, mock_filter):
        """When is_ci_run_required returns False, skip CI."""
        inputs = self._inputs()
        git = cm.GitContext(changed_files=["docs/README.md"])
        self.assertTrue(cm.should_skip_ci(inputs, git))
        mock_filter.assert_called_once_with(["docs/README.md"])

    @patch("configure_multi_arch_ci.is_ci_run_required", return_value=True)
    def test_path_filter_says_required(self, mock_filter):
        """When is_ci_run_required returns True, don't skip."""
        inputs = self._inputs()
        git = cm.GitContext(changed_files=["CMakeLists.txt"])
        self.assertFalse(cm.should_skip_ci(inputs, git))

    @patch("configure_multi_arch_ci.is_ci_run_required")
    def test_none_changed_files_skips_path_filter(self, mock_filter):
        """schedule/workflow_dispatch pass None → path filter not called."""
        inputs = self._inputs(event_name="schedule")
        git = cm.GitContext()
        self.assertFalse(cm.should_skip_ci(inputs, git))
        mock_filter.assert_not_called()

    def test_asan_pr_without_label_skips(self):
        """ASAN PR without enabling label skips CI."""
        inputs = self._inputs(build_variant="asan", pr_labels=[])
        git = cm.GitContext(
            changed_files=["CMakeLists.txt", "build_tools/script.py"],
        )
        self.assertTrue(cm.should_skip_ci(inputs, git))

    def test_asan_pr_with_ci_asan_label_runs(self):
        """ASAN PR with ci:asan label runs CI."""
        inputs = self._inputs(build_variant="asan", pr_labels=["ci:asan"])
        git = cm.GitContext(
            changed_files=["CMakeLists.txt", "build_tools/script.py"],
        )
        self.assertFalse(cm.should_skip_ci(inputs, git))

    def test_asan_non_pr_runs(self):
        """ASAN on schedule/push runs regardless of labels."""
        inputs = self._inputs(event_name="schedule", build_variant="asan")
        git = cm.GitContext(changed_files=None)
        self.assertFalse(cm.should_skip_ci(inputs, git))

    def test_release_pr_without_submodule_change_runs(self):
        """Release variant PR without submodule changes still runs (not skipped)."""
        inputs = self._inputs(build_variant="release", pr_labels=[])
        git = cm.GitContext(
            changed_files=["CMakeLists.txt"],
            submodule_paths=["rocm-libraries"],
        )
        self.assertFalse(cm.should_skip_ci(inputs, git))

    def test_empty_opt_labels_leave_behavior_unchanged(self):
        inputs = self._inputs(
            pull_request_opt_in_label="",
            pull_request_opt_out_label="",
            pr_labels=["ci:no-host-asan", "ci:host-asan"],
        )
        git = cm.GitContext(changed_files=["CMakeLists.txt"])
        self.assertFalse(cm.should_skip_ci(inputs, git))

    def test_opt_labels_ignored_for_non_pr_events(self):
        for event_name in ("push", "schedule", "workflow_dispatch"):
            with self.subTest(event_name=event_name):
                inputs = self._inputs(
                    event_name=event_name,
                    pull_request_opt_in_label="ci:host-asan",
                    pull_request_opt_out_label="ci:no-host-asan",
                    pr_labels=["ci:no-host-asan"],
                )
                git = cm.GitContext(changed_files=None)
                self.assertFalse(cm.should_skip_ci(inputs, git))

    @patch("configure_multi_arch_ci.is_ci_run_required", return_value=False)
    def test_path_filter_skip_with_opt_in_label_present(self, mock_filter):
        """Opt-in label does not override path-filter skipping."""
        inputs = self._inputs(
            pull_request_opt_in_label="ci:host-asan", pr_labels=["ci:host-asan"]
        )
        git = cm.GitContext(changed_files=["docs/README.md"])
        self.assertTrue(cm.should_skip_ci(inputs, git))

    def test_label_policy_precedence(self):
        """Expected outcome for combinations of the label policy and other labels.

        Each row is (build_variant, opt_in, opt_out, pr_labels, expect_skip).
        The label policy is evaluated after ci:skip and before the "asan"
        variant label check and the path filters, so ci:asan never satisfies
        an opt-in input and the arch labels (ci:gfx*, ci:run-all-archs) do not
        bypass either input.
        """
        cases = [
            ("windows-driver", "ci:windows-driver", "", [], True),
            ("windows-driver", "ci:windows-driver", "", ["ci:windows-driver"], False),
            (
                "windows-driver",
                "ci:windows-driver",
                "",
                ["ci:windows-driver", "ci:skip"],
                True,
            ),
            ("host-asan", "ci:host-asan", "", ["ci:asan"], True),
            ("host-asan", "ci:host-asan", "", ["ci:host-asan"], False),
            ("asan", "ci:host-asan", "", ["ci:asan"], True),
            # TheRock's asan workflow (opt-in ci:asan) ignores a ci:host-asan-only PR.
            ("asan", "ci:asan", "", ["ci:host-asan"], True),
            ("asan", "ci:asan", "", ["ci:asan"], False),
            ("asan", "ci:host-asan", "", [], True),
            ("asan", "ci:host-asan", "", ["ci:host-asan"], False),
            # The asan variant label check applies when no opt-in input is set.
            ("asan", "", "", [], True),
            ("asan", "", "", ["ci:asan"], False),
            # Opt-out wins over opt-in.
            ("host-asan", "ci:a", "ci:b", ["ci:a", "ci:b"], True),
            ("host-asan", "", "ci:b", ["ci:b", "ci:asan"], True),
            # ci:skip wins over both.
            ("host-asan", "ci:a", "ci:b", ["ci:a", "ci:skip"], True),
            # Arch labels do not bypass the label policy.
            ("host-asan", "ci:a", "", ["ci:run-all-archs"], True),
            ("host-asan", "ci:a", "", ["ci:run-all-archs", "ci:a"], False),
            ("host-asan", "ci:a", "", ["ci:gfx94x"], True),
            ("host-asan", "ci:a", "", ["ci:gfx94x", "ci:a"], False),
            ("host-asan", "", "ci:b", ["ci:run-all-archs", "ci:b"], True),
            ("host-asan", "", "ci:b", ["ci:gfx94x"], False),
        ]
        git = cm.GitContext(changed_files=["CMakeLists.txt"])
        for variant, opt_in, opt_out, labels, expect_skip in cases:
            with self.subTest(
                variant=variant, opt_in=opt_in, opt_out=opt_out, labels=labels
            ):
                inputs = self._inputs(
                    build_variant=variant,
                    pull_request_opt_in_label=opt_in,
                    pull_request_opt_out_label=opt_out,
                    pr_labels=labels,
                )
                self.assertEqual(cm.should_skip_ci(inputs, git), expect_skip)

    @patch("configure_multi_arch_ci.get_changed_files_for_external_repo")
    def test_label_skip_happens_before_external_repo_path_filters(self, mock_changed):
        """A label skip must not query the external repo's changed files."""
        external_repo = json.dumps({"repository": "ROCm/rocm-libraries"})
        for kwargs in (
            dict(pull_request_opt_in_label="ci:host-asan", pr_labels=[]),
            dict(
                pull_request_opt_out_label="ci:no-host-asan",
                pr_labels=["ci:no-host-asan"],
            ),
        ):
            with self.subTest(**kwargs):
                inputs = self._inputs(external_repo=external_repo, **kwargs)
                self.assertTrue(cm.should_skip_ci(inputs, cm.GitContext()))
                mock_changed.assert_not_called()

    @patch("configure_multi_arch_ci.is_ci_run_required")
    def test_external_repo_without_skip_config_runs_ci(self, mock_filter):
        """External repo without skip_ci_config runs CI (uses stage reuse)."""
        mock_filter.return_value = True  # CI required
        inputs = self._inputs(
            external_repo='{"repository":"ROCm/rocm-libraries","ref":"abc123","event_name":"pull_request"}'
        )
        git = cm.GitContext(changed_files=["rocm-libraries"])
        self.assertFalse(cm.should_skip_ci(inputs, git))
        # is_ci_run_required is called with None patterns (no skip config)
        mock_filter.assert_called_once()


# ---------------------------------------------------------------------------
# Step 3: Decide Jobs
# ---------------------------------------------------------------------------


class TestDecideJobs(unittest.TestCase):
    """Test job decision logic and test_type determination."""

    def _inputs(self, **kwargs):
        defaults = dict(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
        )
        defaults.update(kwargs)
        return cm.CIInputs(**defaults)

    def test_all_job_groups_run(self):
        """Without path selection, default inputs run ROCm and PyTorch."""
        result = cm.decide_jobs(
            self._inputs(), git_context=cm.GitContext(), targets=cm.TargetSelection()
        )
        self.assertIsInstance(result, cm.JobDecisions)
        self.assertEqual(result.build_rocm.action, cm.JobAction.RUN)
        self.assertEqual(result.test_rocm.action, cm.JobAction.RUN)
        self.assertEqual(result.build_rocm_python.action, cm.JobAction.RUN)
        self.assertEqual(result.build_pytorch.action, cm.JobAction.RUN)
        # An unavailable diff reports every job group as affected, PyTorch
        # included, so the tests run as they would for a PyTorch change.
        self.assertEqual(result.test_pytorch.action, cm.JobAction.RUN)
        self.assertEqual(result.build_jax.action, cm.JobAction.SKIP)

    def test_run_rocm_tests_true_runs_test_rocm(self):
        jobs = cm.decide_jobs(
            self._inputs(run_rocm_tests=True),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
        )
        self.assertEqual(jobs.test_rocm.action, cm.JobAction.RUN)

    def test_run_rocm_tests_false_skips_test_rocm_only(self):
        jobs = cm.decide_jobs(
            self._inputs(run_rocm_tests=False),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
        )
        self.assertEqual(jobs.build_rocm.action, cm.JobAction.RUN)
        self.assertEqual(jobs.test_rocm.action, cm.JobAction.SKIP)
        self.assertEqual(jobs.test_rocm.test_type_reason, "run_rocm_tests is false")

    @patch("configure_multi_arch_ci.compute_auto_stage_reuse")
    def test_skip_rocm_uses_published_packages_without_baseline_lookup(self, reuse):
        jobs = cm.decide_jobs(
            self._inputs(
                pr_labels=["ci:skip-rocm"],
                build_jax=True,
            ),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(linux_families=["gfx94x"]),
        )
        reuse.assert_not_called()
        self.assertEqual(jobs.build_rocm.action, cm.JobAction.SKIP)
        self.assertEqual(jobs.test_rocm.action, cm.JobAction.SKIP)
        self.assertEqual(jobs.build_rocm_python.action, cm.JobAction.PREBUILT)
        self.assertEqual(jobs.build_pytorch.action, cm.JobAction.RUN)
        # The default context has no diff, so every group counts as affected.
        self.assertEqual(jobs.test_pytorch.action, cm.JobAction.RUN)
        self.assertEqual(jobs.build_jax.action, cm.JobAction.RUN)
        self.assertEqual(jobs.build_rocm.stage_decisions, {})
        self.assertEqual(jobs.build_rocm.baseline_run_id, "")

    def test_skip_rocm_rejects_non_release_variant(self):
        with self.assertRaisesRegex(ValueError, "requires build_variant='release'"):
            cm.decide_jobs(
                self._inputs(pr_labels=["ci:skip-rocm"], build_variant="asan"),
                git_context=cm.GitContext(),
                targets=cm.TargetSelection(),
            )

    @patch("configure_multi_arch_ci.get_jobs_for_changes")
    def test_framework_only_changes_select_the_pruned_graph(self, classify):
        for frameworks in ({"pytorch"}, {"jax"}, {"pytorch", "jax"}):
            with self.subTest(frameworks=frameworks):
                classify.return_value = frameworks
                jobs = cm.decide_jobs(
                    self._inputs(build_pytorch=True, build_jax=True),
                    cm.GitContext(),
                    cm.TargetSelection(),
                )
                self.assertEqual(jobs.build_rocm.action, cm.JobAction.SKIP)
                self.assertEqual(jobs.test_rocm.action, cm.JobAction.SKIP)
                self.assertEqual(jobs.build_rocm_python.action, cm.JobAction.PREBUILT)
                self.assertEqual(
                    jobs.build_pytorch.action,
                    cm.JobAction.RUN if "pytorch" in frameworks else cm.JobAction.SKIP,
                )
                # A PyTorch change tests itself, no label required.
                self.assertEqual(
                    jobs.test_pytorch.action,
                    cm.JobAction.RUN if "pytorch" in frameworks else cm.JobAction.SKIP,
                )
                self.assertEqual(
                    jobs.build_jax.action,
                    cm.JobAction.RUN if "jax" in frameworks else cm.JobAction.SKIP,
                )

    @patch(
        "configure_multi_arch_ci.get_jobs_for_changes",
        return_value={"pytorch", "jax"},
    )
    def test_framework_selection_respects_disabled_build_input(self, classify):
        jobs = cm.decide_jobs(
            self._inputs(build_pytorch=False, build_jax=True),
            cm.GitContext(),
            cm.TargetSelection(),
        )
        self.assertEqual(jobs.build_pytorch.action, cm.JobAction.SKIP)
        self.assertEqual(jobs.build_jax.action, cm.JobAction.RUN)
        self.assertEqual(jobs.build_rocm.action, cm.JobAction.SKIP)

    @patch("configure_multi_arch_ci.get_jobs_for_changes", return_value={"jax"})
    def test_explicit_framework_labels_override_path_selection(self, classify):
        # JAX is affected and enabled by the input, but ci:skip-jax takes precedence.
        # Likewise, ci:build-pytorch enables PyTorch despite its input and paths.
        jobs = cm.decide_jobs(
            self._inputs(
                build_pytorch=False,
                build_jax=True,
                pr_labels=["ci:build-pytorch", "ci:skip-jax"],
            ),
            cm.GitContext(),
            cm.TargetSelection(),
        )
        self.assertEqual(jobs.build_rocm.action, cm.JobAction.SKIP)
        self.assertEqual(jobs.build_pytorch.action, cm.JobAction.RUN)
        self.assertEqual(jobs.build_jax.action, cm.JobAction.SKIP)

    @patch("configure_multi_arch_ci.get_jobs_for_changes", return_value={"rocm"})
    def test_rocm_only_changes_skip_the_tests_without_the_label(self, _classify):
        jobs = cm.decide_jobs(self._inputs(), cm.GitContext(), cm.TargetSelection())
        self.assertEqual(jobs.build_pytorch.action, cm.JobAction.RUN)
        self.assertEqual(jobs.test_pytorch.action, cm.JobAction.SKIP)

    @patch("configure_multi_arch_ci.get_jobs_for_changes", return_value={"rocm"})
    def test_test_pytorch_label_runs_tests(self, _classify):
        jobs = cm.decide_jobs(
            self._inputs(pr_labels=[cm.TEST_PYTORCH_LABEL]),
            cm.GitContext(),
            cm.TargetSelection(),
        )
        self.assertEqual(jobs.build_pytorch.action, cm.JobAction.RUN)
        self.assertEqual(jobs.test_pytorch.action, cm.JobAction.RUN)

    @patch("configure_multi_arch_ci.get_jobs_for_changes", return_value={"rocm"})
    def test_test_pytorch_label_implies_the_build(self, _classify):
        """The tests install this run's wheels, so the build must happen."""
        jobs = cm.decide_jobs(
            self._inputs(build_pytorch=False, pr_labels=[cm.TEST_PYTORCH_LABEL]),
            cm.GitContext(),
            cm.TargetSelection(),
        )
        self.assertEqual(jobs.build_pytorch.action, cm.JobAction.RUN)
        self.assertEqual(jobs.test_pytorch.action, cm.JobAction.RUN)

    @patch("configure_multi_arch_ci.get_jobs_for_changes", return_value={"rocm"})
    def test_test_pytorch_label_runs_tests_with_published_rocm(self, _classify):
        """ci:skip-rocm takes an early return; the label must survive it."""
        jobs = cm.decide_jobs(
            self._inputs(pr_labels=["ci:skip-rocm", cm.TEST_PYTORCH_LABEL]),
            cm.GitContext(),
            cm.TargetSelection(linux_families=["gfx94x"]),
        )
        self.assertEqual(jobs.build_rocm.action, cm.JobAction.SKIP)
        self.assertEqual(jobs.build_pytorch.action, cm.JobAction.RUN)
        self.assertEqual(jobs.test_pytorch.action, cm.JobAction.RUN)

    @patch("configure_multi_arch_ci.get_jobs_for_changes", return_value={"pytorch"})
    def test_skip_pytorch_also_drops_the_tests(self, _classify):
        """Nothing is built, so there is nothing for the tests to install."""
        jobs = cm.decide_jobs(
            self._inputs(pr_labels=["ci:skip-pytorch"]),
            cm.GitContext(),
            cm.TargetSelection(),
        )
        self.assertEqual(jobs.build_pytorch.action, cm.JobAction.SKIP)
        self.assertEqual(jobs.test_pytorch.action, cm.JobAction.SKIP)

    def test_test_pytorch_conflicts_with_skip_pytorch(self):
        with self.assertRaisesRegex(ValueError, "conflicts with ci:skip-pytorch"):
            self._inputs(
                pr_labels=[cm.TEST_PYTORCH_LABEL, "ci:skip-pytorch"]
            ).validate()

    def test_widening_labels_require_test_pytorch(self):
        """On their own they would widen nothing, so reject rather than no-op."""
        for label in (cm.TEST_PYTORCH_ALL_LABEL, cm.TEST_PYTORCH_STANDARD_LABEL):
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, "requires ci:test-pytorch"):
                    self._inputs(pr_labels=[label]).validate()

    @patch(
        "configure_multi_arch_ci.get_jobs_for_changes", return_value={"pytorch", "rocm"}
    )
    def test_other_changes_retain_workflow_input_selection(self, classify):
        jobs = cm.decide_jobs(
            self._inputs(build_pytorch=False, build_jax=True),
            cm.GitContext(),
            cm.TargetSelection(),
        )
        self.assertEqual(jobs.build_rocm.action, cm.JobAction.RUN)
        self.assertEqual(jobs.build_rocm_python.action, cm.JobAction.RUN)
        self.assertEqual(jobs.build_pytorch.action, cm.JobAction.SKIP)
        self.assertEqual(jobs.build_jax.action, cm.JobAction.RUN)

    @patch("configure_multi_arch_ci.get_jobs_for_changes", return_value={"pytorch"})
    def test_implicit_selection_preserves_explicit_rocm_requests(self, classify):
        jobs = cm.decide_jobs(
            self._inputs(pr_labels=["ci:build-native-windows"], build_jax=True),
            cm.GitContext(),
            cm.TargetSelection(),
        )
        self.assertEqual(jobs.build_rocm.action, cm.JobAction.RUN)
        self.assertEqual(jobs.build_pytorch.action, cm.JobAction.RUN)
        self.assertEqual(jobs.build_jax.action, cm.JobAction.RUN)
        classify.assert_called_once_with(None)

    @patch("configure_multi_arch_ci.get_jobs_for_changes", return_value={"pytorch"})
    def test_implicit_selection_does_not_use_published_packages_for_asan(
        self, classify
    ):
        jobs = cm.decide_jobs(
            self._inputs(build_variant="asan", build_jax=True),
            cm.GitContext(),
            cm.TargetSelection(),
        )
        self.assertEqual(jobs.build_rocm.action, cm.JobAction.RUN)
        self.assertEqual(jobs.build_rocm_python.action, cm.JobAction.RUN)
        self.assertEqual(jobs.build_pytorch.action, cm.JobAction.RUN)
        self.assertEqual(jobs.build_jax.action, cm.JobAction.RUN)
        classify.assert_called_once_with(None)

    def test_build_pytorch_input_skips_pytorch_jobs(self):
        result = cm.decide_jobs(
            self._inputs(build_pytorch=False),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
        )

        self.assertEqual(result.build_pytorch.action, cm.JobAction.SKIP)
        self.assertEqual(result.test_pytorch.action, cm.JobAction.SKIP)

    def test_build_jax_input_runs_jax_job(self):
        result = cm.decide_jobs(
            self._inputs(build_jax=True),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
        )

        self.assertEqual(result.build_jax.action, cm.JobAction.RUN)

    def test_default_test_type_is_quick(self):
        """Default test_type for PR/push with no special conditions."""
        git = cm.GitContext(changed_files=["CMakeLists.txt"])
        result = cm.decide_jobs(
            self._inputs(), git_context=git, targets=cm.TargetSelection()
        )
        self.assertEqual(result.test_rocm.test_type, "quick")

    def test_schedule_is_comprehensive(self):
        """Schedule trigger → comprehensive tests."""
        result = cm.decide_jobs(
            self._inputs(event_name="schedule"),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
        )
        self.assertEqual(result.test_rocm.test_type, "comprehensive")

    def test_submodule_change_is_full(self):
        """Changed files matching a submodule path → full tests."""
        git = cm.GitContext(
            changed_files=["rocm-libraries", "CMakeLists.txt"],
            submodule_paths=["rocm-libraries", "rocm-systems"],
        )
        result = cm.decide_jobs(
            self._inputs(), git_context=git, targets=cm.TargetSelection()
        )
        self.assertEqual(result.test_rocm.test_type, "standard")
        self.assertIn("submodule", result.test_rocm.test_type_reason)

    def test_no_submodule_change_stays_quick(self):
        """Changed files not matching any submodule → stays quick."""
        git = cm.GitContext(
            changed_files=["CMakeLists.txt"],
            submodule_paths=["rocm-libraries", "rocm-systems"],
        )
        result = cm.decide_jobs(
            self._inputs(), git_context=git, targets=cm.TargetSelection()
        )
        self.assertEqual(result.test_rocm.test_type, "quick")

    def test_external_repo_ci_only_change_is_quick(self):
        """An external repo diff confined to TheRock CI plumbing → quick tests.

        from_external_repo() makes has_submodule_changes unconditionally True,
        so this must win over the submodule rule to take effect at all.
        """
        git = cm.GitContext.from_external_repo(
            "rocm-libraries",
            external_changed_files=[".github/workflows/therock-multi-arch-ci.yml"],
        )
        result = cm.decide_jobs(
            self._inputs(
                external_repo='{"repository":"ROCm/rocm-libraries","ref":"abc123"}'
            ),
            git_context=git,
            targets=cm.TargetSelection(),
        )
        self.assertEqual(result.test_rocm.test_type, "quick")
        self.assertIn("CI plumbing", result.test_rocm.test_type_reason)

    def test_external_repo_source_change_stays_standard(self):
        """Library source obeys the ruleset, even when mixed with CI plumbing.

        The mixed case is modeled on ROCm/rocm-libraries@10dc0c5: the
        shared/ctest edit widens the run to every project, but the hipdnn CMake
        edit is real source, so Priority 4 must decline and let the submodule
        rule answer rather than riding that breadth down to quick depth.
        """
        for case, files in {
            "source only": ["projects/rocblas/src/rocblas.cpp"],
            "source mixed with shared/ctest": [
                "projects/hipdnn/cmake/Tests.cmake",
                "shared/ctest/tests/CMakeLists.txt",
            ],
        }.items():
            with self.subTest(case=case):
                git = cm.GitContext.from_external_repo(
                    "rocm-libraries", external_changed_files=files
                )
                result = cm.decide_jobs(
                    self._inputs(
                        external_repo='{"repository":"ROCm/rocm-libraries","ref":"abc123"}'
                    ),
                    git_context=git,
                    targets=cm.TargetSelection(),
                )
                self.assertEqual(result.test_rocm.test_type, "standard")
                self.assertIn("submodule", result.test_rocm.test_type_reason)

    def test_external_repo_ci_change_yields_to_test_filter_label(self):
        """The quick downgrade is still overridable by an explicit label."""
        git = cm.GitContext.from_external_repo(
            "rocm-libraries",
            external_changed_files=[".github/workflows/therock-ci.yml"],
        )
        result = cm.decide_jobs(
            self._inputs(
                external_repo='{"repository":"ROCm/rocm-libraries","ref":"abc123"}',
                pr_labels=["test_filter:comprehensive"],
            ),
            git_context=git,
            targets=cm.TargetSelection(),
        )
        self.assertEqual(result.test_rocm.test_type, "comprehensive")

    def test_nightly_release_is_comprehensive(self):
        """Nightly release → comprehensive tests."""
        result = cm.decide_jobs(
            self._inputs(release_type="nightly"),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
        )
        self.assertEqual(result.test_rocm.test_type, "comprehensive")
        self.assertIn("release", result.test_rocm.test_type_reason)

    def test_prerelease_is_full(self):
        """Prerelease → full tests."""
        result = cm.decide_jobs(
            self._inputs(release_type="prerelease"),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
        )
        self.assertEqual(result.test_rocm.test_type, "full")
        self.assertIn("release", result.test_rocm.test_type_reason)

    def test_dev_release_falls_through_to_default(self):
        """Dev release without other signals → quick (falls through)."""
        git = cm.GitContext(changed_files=["CMakeLists.txt"])
        result = cm.decide_jobs(
            self._inputs(release_type="dev"),
            git_context=git,
            targets=cm.TargetSelection(),
        )
        self.assertEqual(result.test_rocm.test_type, "quick")

    def test_test_filter_label_overrides(self):
        """test_filter: PR label overrides the computed test_type."""
        # Even though schedule would set comprehensive, test_filter overrides.
        result = cm.decide_jobs(
            self._inputs(
                event_name="schedule",
                pr_labels=["test_filter:standard"],
            ),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
        )
        self.assertEqual(result.test_rocm.test_type, "standard")

    def test_test_filter_invalid_raises(self):
        """Unrecognized test_filter value raises ValueError."""
        git = cm.GitContext(changed_files=["CMakeLists.txt"])
        with self.assertRaises(ValueError, msg="Unrecognized test_filter"):
            cm.decide_jobs(
                self._inputs(pr_labels=["test_filter:bogus"]),
                git_context=git,
                targets=cm.TargetSelection(),
            )

    def test_workflow_dispatch_test_filter_label_overrides(self):
        """test_filter in workflow_dispatch pr_labels overrides test_type."""
        # workflow_dispatch with test_filter:comprehensive should use comprehensive
        result = cm.decide_jobs(
            self._inputs(
                event_name="workflow_dispatch",
                pr_labels=["test_filter:comprehensive"],
            ),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
        )
        self.assertEqual(result.test_rocm.test_type, "comprehensive")
        self.assertIn("test_filter", result.test_rocm.test_type_reason)

    def test_explicit_prebuilt_stages(self):
        """workflow_dispatch prebuilt_stages input → stage_decisions on BuildRocmDecision."""
        result = cm.decide_jobs(
            self._inputs(
                event_name="workflow_dispatch",
                prebuilt_stages="compiler-runtime,runtime-tests",
            ),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
        )
        self.assertEqual(
            sorted(result.build_rocm.prebuilt_stages),
            ["compiler-runtime", "runtime-tests"],
        )
        self.assertEqual(result.build_rocm.rebuild_stages, [])

    def test_prebuilt_stages_drop_what_the_changed_projects_build_into(self):
        """A caller's static prebuilt list, narrowed by this run's scope.

        rocm-libraries lists cv-libs as prebuilt because it usually does not
        affect that stage, but it holds RPP, so a run scoped to RPP has to
        rebuild cv-libs while the rest of the list still copies from a baseline.
        """
        result = cm.decide_jobs(
            self._inputs(
                event_name="workflow_dispatch",
                prebuilt_stages="cv-libs,comm-libs,debug-tools",
            ),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
            changed_projects=["projects/rpp"],
            repo_projects=["projects/rocblas", "projects/rpp"],
        )
        self.assertEqual(
            sorted(result.build_rocm.prebuilt_stages), ["comm-libs", "debug-tools"]
        )

    def test_prebuilt_stages_fall_back_to_the_repo_when_scope_is_empty(self):
        """An empty scope means "could not narrow", not "nothing changed".

        A diff touching RPP plus one unattributable path resolves to an empty
        scope, so the caller's full subproject registry stands in for it and
        cv-libs is still rebuilt rather than copied.
        """
        result = cm.decide_jobs(
            self._inputs(
                event_name="workflow_dispatch",
                prebuilt_stages="cv-libs,comm-libs,debug-tools",
            ),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
            changed_projects=[],
            repo_projects=["projects/rocblas", "projects/rpp"],
        )
        self.assertEqual(
            sorted(result.build_rocm.prebuilt_stages), ["comm-libs", "debug-tools"]
        )

    def test_prebuilt_stages_survive_a_repo_that_builds_into_none_of_them(self):
        """That fallback is the repo's reach, not a blanket rebuild, so it costs
        nothing where nothing is at risk."""
        result = cm.decide_jobs(
            self._inputs(
                event_name="workflow_dispatch",
                prebuilt_stages="cv-libs,comm-libs,debug-tools",
            ),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
            changed_projects=[],
            repo_projects=["projects/rocblas", "projects/rocprim"],
        )
        self.assertEqual(
            sorted(result.build_rocm.prebuilt_stages),
            ["comm-libs", "cv-libs", "debug-tools"],
        )

    def test_changed_projects_do_not_narrow_the_artifact_rebuild_set(self):
        """Artifact reuse comes from the changed-file analysis alone.

        changed_projects answers which projects a run tests, so it carries no
        information about which artifacts consume them and is not an input to
        the build-side reuse decision.
        """
        result = cm.decide_jobs(
            self._inputs(
                event_name="workflow_dispatch",
                prebuilt_stages="comm-libs",
            ),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
            changed_projects=["projects/rocprim"],
            repo_projects=["projects/rocblas", "projects/rocprim"],
        )
        self.assertEqual(result.build_rocm.rebuild_artifacts, [])
        self.assertEqual(result.build_rocm.reusable_artifacts, [])

    def test_off_ignores_manual_reuse_and_skips_auto_analysis(self):
        with (
            patch.dict(
                os.environ,
                {"STAGE_REUSE_MODE": "off"},
                clear=False,
            ),
            patch.object(
                cm,
                "compute_auto_stage_reuse",
            ) as compute_auto_stage_reuse,
            patch.object(
                cm,
                "_get_all_build_stages",
            ) as get_all_build_stages,
        ):
            result = cm.decide_jobs(
                self._inputs(
                    event_name="workflow_dispatch",
                    prebuilt_stages="all",
                    baseline_run_id="12345",
                    baseline_repository="ROCm/TheRock",
                ),
                git_context=cm.GitContext(),
                targets=cm.TargetSelection(),
            )

        # Strong off must skip both automatic analysis and manual "all" parsing.
        compute_auto_stage_reuse.assert_not_called()
        get_all_build_stages.assert_not_called()

        self.assertEqual(result.build_rocm.stage_decisions, {})
        self.assertEqual(result.build_rocm.prebuilt_stages, [])
        self.assertEqual(result.build_rocm.baseline_run_id, "")
        self.assertEqual(result.build_rocm.baseline_repository, "")
        self.assertIsNone(result.auto_stage_reuse)

    def test_release_branch_events_disable_reuse(self):
        # PRs targeting release branches and pushes after merging must rebuild,
        # even when component workflows request reuse-stage with prebuilt stages.
        release_branch = "release/bkc/therock-10.2-20261013"
        cases = {
            "pull_request": {
                "event_payload": {
                    "pull_request": {
                        "base": {"ref": release_branch},
                        "labels": [],
                    }
                },
                "commit_ref": "123/merge",
            },
            "push": {
                "event_payload": {},
                "commit_ref": release_branch,
            },
        }
        for event_name, event_args in cases.items():
            with self.subTest(event_name=event_name):
                with (
                    patch.dict(
                        os.environ,
                        {
                            "STAGE_REUSE_MODE": "reuse-stage",
                            "THEROCK_CHECKOUT_REF": "main",
                            "PREBUILT_STAGES": "compiler-runtime,runtime-tests",
                            "BASELINE_RUN_ID": "12345",
                            "BASELINE_REPOSITORY": "ROCm/TheRock",
                            "CHANGED_PROJECTS": "projects/rocblas",
                            "EXTERNAL_REPO": '{"repository":"ROCm/rocm-libraries","ref":"abc123"}',
                        },
                    ),
                    patch.object(cm, "compute_auto_stage_reuse") as auto_reuse,
                ):
                    inputs = _run_from_environ(event_name, **event_args)
                    result = cm.decide_jobs(
                        inputs,
                        git_context=cm.GitContext.from_external_repo("rocm-libraries"),
                        targets=cm.TargetSelection(linux_families=["gfx110X-all"]),
                    )

                auto_reuse.assert_not_called()
                self.assertEqual(result.build_rocm.stage_decisions, {})
                self.assertEqual(result.build_rocm.baseline_run_id, "")
                self.assertEqual(result.build_rocm.baseline_repository, "")
                self.assertEqual(result.build_rocm.rebuild_artifacts, [])
                self.assertEqual(result.build_rocm.reusable_artifacts, [])
                self.assertIsNone(result.auto_stage_reuse)

    def test_reuse_scoped_to_selected_targets(self):
        """decide_jobs threads the resolved targets into automatic reuse.
        With no families selected there are no build platforms, so automatic
        reuse is disabled and reports a full rebuild -- confirming the decision
        is scoped to the passed-in target selection.
        """
        result = cm.decide_jobs(
            self._inputs(),
            git_context=cm.GitContext(
                changed_files=["rocm-libraries/projects/rocBLAS/x.cpp"]
            ),
            targets=cm.TargetSelection(),
        )
        self.assertIsNotNone(result.auto_stage_reuse)
        self.assertTrue(result.auto_stage_reuse.full_rebuild_required)
        self.assertEqual(result.auto_stage_reuse.applied_reuse_stages, ())

    def test_no_prebuilt_stages_by_default(self):
        """Without explicit prebuilt_stages, no stage decisions are set."""
        result = cm.decide_jobs(
            self._inputs(), git_context=cm.GitContext(), targets=cm.TargetSelection()
        )
        self.assertEqual(result.build_rocm.prebuilt_stages, [])
        self.assertEqual(result.build_rocm.stage_decisions, {})

    def test_build_rocm_stage_partitioning(self):
        """BuildRocmDecision correctly partitions stages into prebuilt/rebuild."""
        decision = cm.BuildRocmDecision(
            action=cm.JobAction.RUN,
            stage_decisions={
                "compiler-runtime": cm.JobAction.PREBUILT,
                "math-libs": cm.JobAction.RUN,
                "profiler-apps": cm.JobAction.PREBUILT,
            },
        )
        self.assertEqual(
            sorted(decision.prebuilt_stages),
            ["compiler-runtime", "profiler-apps"],
        )
        self.assertEqual(decision.rebuild_stages, ["math-libs"])

    @patch.dict(os.environ, {"STAGE_REUSE_MODE": "reuse-stage"})
    @patch("configure_multi_arch_ci.compute_auto_stage_reuse")
    def test_windows_driver_always_rebuilds_only_compiler_runtime(self, mock_reuse):
        inputs = self._inputs(
            build_variant="windows-driver",
            prebuilt_stages="all",
            baseline_run_id="67890",
            baseline_repository="ROCm/TheRock",
            changed_projects=["clr"],
            pr_labels=["test:rocblas", "ci:build-pytorch", "ci:build-jax"],
        )
        jobs = cm.decide_jobs(inputs, cm.GitContext(), cm.TargetSelection())

        self.assertEqual(jobs.build_rocm.action, cm.JobAction.RUN)
        self.assertEqual(jobs.build_rocm.rebuild_stages, ["compiler-runtime"])
        self.assertEqual(
            set(jobs.build_rocm.skipped_stages),
            set(cm._get_all_build_stages()) - {"compiler-runtime"},
        )
        self.assertEqual(jobs.build_rocm.prebuilt_stages, [])
        self.assertEqual(jobs.build_rocm.baseline_run_id, "")
        self.assertEqual(jobs.build_rocm.baseline_repository, "")
        self.assertEqual(jobs.build_rocm.rebuild_artifacts, [])
        self.assertEqual(jobs.build_rocm.reusable_artifacts, [])
        self.assertIsNone(jobs.auto_stage_reuse)
        for group in (
            jobs.test_rocm,
            jobs.build_rocm_python,
            jobs.build_pytorch,
            jobs.test_pytorch,
            jobs.build_jax,
        ):
            self.assertEqual(group.action, cm.JobAction.SKIP)
        mock_reuse.assert_not_called()

    def test_windows_driver_disables_distribution_jobs_despite_pr_labels(self):
        for event_name in ("pull_request", "workflow_dispatch", "schedule"):
            with self.subTest(event_name=event_name):
                inputs = self._inputs(
                    event_name=event_name,
                    build_variant="windows-driver",
                    run_rocm_tests=True,
                    build_pytorch=True,
                    build_jax=True,
                    pr_labels=[
                        "ci:windows-driver",
                        "ci:gfx110x",
                        "ci:build-python-packages",
                        "ci:build-native-windows",
                        "ci:build-pytorch",
                        "ci:build-jax",
                        "test:rocblas",
                    ],
                )
                targets = cm.TargetSelection(
                    linux_families=["gfx94x"],
                    windows_families=["gfx110x", "gfx1151", "gfx120x"],
                    windows_test_only_families=["gfx110x"],
                )
                jobs = cm.decide_jobs(inputs, cm.GitContext(), targets)
                builds = cm.expand_build_configs(
                    ci_inputs=inputs,
                    git_context=cm.GitContext(),
                    targets=targets,
                    jobs=jobs,
                )
                self.assertIsNone(builds.linux)
                windows = builds.windows
                self.assertEqual(windows.build_variant_label, "windows-driver")
                self.assertEqual(
                    windows.build_variant_cmake_preset, "windows-release-driver"
                )
                self.assertTrue(windows.build_rocm)
                self.assertEqual(len(windows.per_family_info), 3)
                self.assertTrue(
                    all(
                        not family["tests_enabled"]
                        for family in windows.per_family_info
                    )
                )
                self.assertFalse(windows.build_native_linux)
                self.assertFalse(windows.build_native_windows)
                self.assertFalse(windows.build_python_packages)
                self.assertFalse(windows.build_pytorch)
                self.assertFalse(windows.build_jax)
                self.assertEqual(windows.test_python_packages_matrix, [])
                self.assertEqual(windows.pytorch_build_matrix, [])
                self.assertEqual(windows.jax_build_matrix, [])
                self.assertEqual(windows.rocm_package_find_links_url, "")
                self.assertEqual(windows.rocm_package_index_url, "")

    def test_windows_driver_label_preserves_standard_release_configuration(self):
        inputs = self._inputs(
            pr_labels=["ci:windows-driver"],
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        targets = cm.TargetSelection(
            linux_families=["gfx94x"], windows_families=["gfx110x"]
        )
        jobs = cm.decide_jobs(inputs, cm.GitContext(), targets)
        builds = cm.expand_build_configs(
            ci_inputs=inputs,
            git_context=cm.GitContext(),
            targets=targets,
            jobs=jobs,
        )
        self.assertEqual(jobs.build_rocm.skipped_stages, [])
        self.assertEqual(jobs.test_rocm.action, cm.JobAction.RUN)
        self.assertIsNotNone(builds.linux)
        self.assertEqual(builds.windows.build_variant_cmake_preset, "windows-release")
        self.assertTrue(builds.windows.build_python_packages)
        self.assertTrue(builds.windows.build_native_windows)

    def test_build_stages_allowlist_skips_complement(self):
        """Stages outside the build_stages allowlist are skipped."""
        result = cm.decide_jobs(
            self._inputs(build_stages=["compiler-runtime", "runtime-tests"]),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
        )
        self.assertIn("math-libs", result.build_rocm.skipped_stages)
        self.assertNotIn("compiler-runtime", result.build_rocm.skipped_stages)

    def test_build_stages_disables_packages_when_stages_skipped(self):
        """Package builds are disabled when stages are skipped (partial build)."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="push",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            build_stages=["compiler-runtime", "runtime-tests"],
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        targets = cm.TargetSelection(linux_families=["gfx94x"])
        jobs = cm.decide_jobs(inputs, cm.GitContext(), targets)
        result = cm.expand_build_configs(
            ci_inputs=inputs,
            git_context=cm.GitContext(),
            targets=targets,
            jobs=jobs,
        )
        # Packages should be disabled due to skipped stages
        self.assertFalse(result.linux.build_python_packages)
        self.assertFalse(result.linux.build_pytorch)
        self.assertFalse(result.linux.build_jax)
        self.assertFalse(result.linux.build_native_linux)

    def test_debug_tools_stage_allows_all_debugger_tests(self):
        self.assertEqual(
            cm._get_allowed_test_labels_for_stages(["debug-tools"]),
            ["rocgdb-cpu", "rocgdb-gpu", "rocr-debug-agent"],
        )

    def test_math_libs_stage_allows_hipblaslt_rocjitsu_race_label(self):
        stages = ["math-libs", "emulation"]
        labels = ["test:hipblaslt-rocjitsu-race"]
        self.assertEqual(
            cm._apply_stage_test_labels(
                "Linux", labels, stages, cm._get_allowed_test_labels_for_stages(stages)
            ),
            labels,
        )

    @patch("configure_multi_arch_ci.compute_auto_stage_reuse")
    def test_external_repo_stage_reuse_uses_repo_as_changed_file(self, mock_reuse):
        """External repo builds pass repo name to stage-impact analysis.

        When an external repo (e.g., rocm-libraries) triggers a build, the repo
        name should be treated as a changed file for stage-impact analysis.
        This is a plumbing test that verifies the correct arguments are passed
        to compute_auto_stage_reuse.
        """
        # Setup mock to return a valid AutoStageReuse result
        mock_reuse.return_value = cm.AutoStageReuse(
            mode=cm.StageReuseMode.DRY_RUN,
            candidate_stages=(),
            rebuild_stages=(),
            full_rebuild_required=False,
            baseline_run_id="12345",
            baseline_html_url=None,
            available_stages=(),
            unavailable_stages=(),
            applied_reuse_stages=("compiler-rt",),
            reasons=(),
        )

        # Create git context as if from external repo
        git = cm.GitContext.from_external_repo("rocm-libraries")

        # Verify GitContext is set up correctly
        self.assertEqual(git.changed_files, ["rocm-libraries"])
        self.assertEqual(git.submodule_paths, ["rocm-libraries"])
        self.assertTrue(git.has_submodule_changes)

        # Call decide_jobs with external repo context
        result = cm.decide_jobs(
            self._inputs(
                external_repo='{"repository":"ROCm/rocm-libraries","ref":"abc123"}'
            ),
            git_context=git,
            targets=cm.TargetSelection(),
        )

        # Verify compute_auto_stage_reuse was called with correct arguments
        mock_reuse.assert_called_once()
        call_kwargs = mock_reuse.call_args.kwargs
        # The changed_files should be passed through for stage-impact analysis
        self.assertEqual(call_kwargs["changed_files"], ["rocm-libraries"])

        # Verify the result contains the mocked reuse data
        self.assertIsNotNone(result.auto_stage_reuse)
        self.assertEqual(result.auto_stage_reuse.applied_reuse_stages, ("compiler-rt",))
        self.assertEqual(result.auto_stage_reuse.baseline_run_id, "12345")

    def test_packaging_label_overrides(self):
        """PR labels can enable/disable PyTorch and JAX builds."""
        cases = [
            # (label, field, default, expected_action)
            ("ci:build-pytorch", "build_pytorch", False, cm.JobAction.RUN),
            ("ci:skip-pytorch", "build_pytorch", True, cm.JobAction.SKIP),
            ("ci:build-jax", "build_jax", False, cm.JobAction.RUN),
            ("ci:skip-jax", "build_jax", True, cm.JobAction.SKIP),
        ]
        for label, field, default, expected in cases:
            with self.subTest(label=label):
                result = cm.decide_jobs(
                    self._inputs(**{field: default}, pr_labels=[label]),
                    git_context=cm.GitContext(),
                    targets=cm.TargetSelection(),
                )
                actual = getattr(result, field).action
                self.assertEqual(actual, expected)

    def test_exactly_label_leaves_packaging_alone(self):
        """ci:exactly scopes the arch selection, not the packaging jobs."""
        result = cm.decide_jobs(
            self._inputs(build_pytorch=True, pr_labels=["ci:exactly"]),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(),
        )
        self.assertEqual(result.build_pytorch.action, cm.JobAction.RUN)


# ---------------------------------------------------------------------------
# Step 4: Select Targets
# ---------------------------------------------------------------------------


class TestSelectTargets(unittest.TestCase):
    """Test target family selection.

    These tests exercise the trigger-type dispatch and label parsing logic.
    Family names and platform availability come from amdgpu_family_matrix.py
    (the real data), so tests assert on structural properties rather than
    hardcoding specific family names.
    """

    def test_push_includes_postsubmit_families(self):
        """Push trigger selects presubmit+postsubmit families."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="push",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
        )
        result = cm.select_targets(inputs)
        # gfx950 is postsubmit-only, should be present for push
        self.assertIn("gfx950", result.linux_families)
        # gfx125x is build-only, but should still be covered by default builds.
        self.assertIn("gfx125x", result.linux_families)

    def test_schedule_returns_all_families(self):
        """Schedule trigger selects all families (presubmit+postsubmit+nightly)."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="schedule",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
        )
        result = cm.select_targets(inputs)
        # Schedule should have more families than push (nightly families added)
        push_inputs = cm.CIInputs(
            run_id="12345",
            event_name="push",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
        )
        push_result = cm.select_targets(push_inputs)
        self.assertGreater(len(result.linux_families), len(push_result.linux_families))

    def test_schedule_respects_explicit_inputs(self):
        """Schedule trigger uses explicit inputs when provided."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="schedule",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            linux_amdgpu_families=["gfx94x", "gfx950"],
            windows_amdgpu_families=["gfx1151"],
        )
        result = cm.select_targets(inputs)
        # Should use explicit inputs, not all families
        self.assertEqual(result.linux_families, ["gfx94x", "gfx950"])
        self.assertEqual(result.windows_families, ["gfx1151"])

    def test_schedule_none_skips_platform(self):
        """Schedule trigger with 'none' skips that platform."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="schedule",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            linux_amdgpu_families=["gfx94x"],
            windows_amdgpu_families=["none"],
        )
        result = cm.select_targets(inputs)
        self.assertEqual(result.linux_families, ["gfx94x"])
        self.assertEqual(result.windows_families, [])

    def test_pull_request_defaults_to_presubmit_only(self):
        """PR without labels gets presubmit families only, not postsubmit."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
        )
        result = cm.select_targets(inputs)
        self.assertGreater(len(result.linux_families), 0)
        # gfx125x is build-only, but should still be covered by default builds.
        self.assertIn("gfx125x", result.linux_families)
        # gfx950 is postsubmit-only, should NOT be in PR defaults
        self.assertNotIn("gfx950", result.linux_families)

    def test_pull_request_uses_caller_supplied_families(self):
        """PRs use the caller's explicit per-platform build coverage."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            linux_amdgpu_families=["gfx94x", "gfx950", "gfx125x"],
            windows_amdgpu_families=["gfx110x"],
        )
        result = cm.select_targets(inputs)
        self.assertEqual(result.linux_families, ["gfx94x", "gfx950", "gfx125x"])
        self.assertEqual(result.windows_families, ["gfx110x"])

    def test_push_uses_caller_supplied_families(self):
        """Pushes use the caller's explicit per-platform build coverage."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="push",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            linux_amdgpu_families=["gfx94x", "gfx950", "gfx125x"],
            windows_amdgpu_families=["gfx110x"],
        )
        result = cm.select_targets(inputs)
        self.assertEqual(result.linux_families, ["gfx94x", "gfx950", "gfx125x"])
        self.assertEqual(result.windows_families, ["gfx110x"])

    def test_pull_request_can_skip_windows(self):
        """A caller can select Linux families and skip Windows."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="asan",
            linux_amdgpu_families=["gfx94x", "gfx950", "gfx125x"],
        )
        result = cm.select_targets(inputs)
        self.assertEqual(result.linux_families, ["gfx94x", "gfx950", "gfx125x"])
        self.assertEqual(result.windows_families, [])

    def test_schedule_defaults_omitted_platform_to_all(self):
        """Schedules retain all-family coverage for an omitted platform."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="schedule",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            linux_amdgpu_families=["gfx94x"],
        )
        result = cm.select_targets(inputs)
        all_families = cm.get_all_families_for_trigger_types(
            ["presubmit", "postsubmit", "nightly"]
        )
        expected_windows_families = [
            name for name, info in all_families.items() if "windows" in info
        ]
        self.assertEqual(result.linux_families, ["gfx94x"])
        self.assertEqual(result.windows_families, expected_windows_families)

    def test_pull_request_gfx_label_adds_family(self):
        """PR with a gfx label adds that family to the defaults."""
        inputs_without = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
        )
        inputs_with = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            # gfx906 is nightly-only, not in presubmit+postsubmit defaults
            pr_labels=["ci:gfx906"],
        )
        result_without = cm.select_targets(inputs_without)
        result_with = cm.select_targets(inputs_with)
        self.assertNotIn("gfx906", result_without.linux_families)
        self.assertIn("gfx906", result_with.linux_families)

    def test_pull_request_run_all_archs_label(self):
        """PR with ci:run-all-archs label selects all families."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            pr_labels=["ci:run-all-archs"],
        )
        result = cm.select_targets(inputs)
        # Should include nightly-only families
        self.assertIn("gfx906", result.linux_families)
        # gfx125x should be built but not tested (ROCm/rocm-systems#11374)
        self.assertIn("gfx125x", result.linux_families)

    def test_run_all_archs_with_gfx_label_order_independent(self):
        """ci:run-all-archs + ci:gfx* produces the same result regardless of label order.

        Regression test: previously, labels were processed in iteration order
        with a `break` on ci:run-all-archs, so ci:gfx1151 placed before
        ci:run-all-archs would add it to test_only (bypassing trigger gating),
        but the reverse order would not.
        """
        base = dict(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
        )
        result_gfx_first = cm.select_targets(
            cm.CIInputs(**base, pr_labels=["ci:gfx906", "ci:run-all-archs"])
        )
        result_all_first = cm.select_targets(
            cm.CIInputs(**base, pr_labels=["ci:run-all-archs", "ci:gfx906"])
        )
        self.assertEqual(
            sorted(result_gfx_first.linux_families),
            sorted(result_all_first.linux_families),
        )
        self.assertEqual(
            sorted(result_gfx_first.linux_test_only_families),
            sorted(result_all_first.linux_test_only_families),
        )

    def test_exactly_label_drops_default_families(self):
        """ci:exactly limits the run to the labeled family only."""
        base = dict(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
        )
        without = cm.select_targets(cm.CIInputs(**base, pr_labels=["ci:gfx906"]))
        with_exactly = cm.select_targets(
            cm.CIInputs(**base, pr_labels=["ci:exactly", "ci:gfx906"])
        )
        # Without ci:exactly the label adds to the presubmit defaults.
        self.assertGreater(len(without.linux_families), 1)
        # With ci:exactly only the labeled family survives.
        self.assertEqual(with_exactly.linux_families, ["gfx906"])
        self.assertEqual(with_exactly.linux_test_only_families, ["gfx906"])

    def test_exactly_label_honors_build_only_label(self):
        """ci:exactly + ci:build:gfx* builds that family without testing it."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            pr_labels=["ci:exactly", "ci:build:gfx950"],
        )
        result = cm.select_targets(inputs)
        self.assertEqual(result.linux_families, ["gfx950"])
        self.assertEqual(result.linux_build_only_families, ["gfx950"])
        self.assertEqual(result.linux_test_only_families, [])

    def test_exactly_label_keeps_every_labeled_family(self):
        """ci:exactly selects all labeled families, not just the first one."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            pr_labels=["ci:exactly", "ci:gfx950", "ci:gfx94x"],
        )
        result = cm.select_targets(inputs)
        self.assertEqual(sorted(result.linux_families), ["gfx94x", "gfx950"])

    def test_exactly_label_honors_test_only_label(self):
        """ci:exactly + ci:build:gfx* + ci:test:gfx* builds and tests that family."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            pr_labels=["ci:exactly", "ci:build:gfx950", "ci:test:gfx950"],
        )
        result = cm.select_targets(inputs)
        self.assertEqual(result.linux_families, ["gfx950"])
        self.assertEqual(result.linux_test_only_families, ["gfx950"])

    def test_exactly_label_composes_with_platform_label(self):
        """ci:exactly narrows archs while ci:platform:* still narrows platform."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            pr_labels=["ci:exactly", "ci:gfx110X-all", "ci:platform:linux"],
        )
        result = cm.select_targets(inputs)
        self.assertEqual(result.linux_families, ["gfx110x"])
        self.assertEqual(result.windows_families, [])

    def test_exactly_label_with_platform_mismatch_raises(self):
        """ci:exactly fails when no labeled family survives the platform filter."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            # gfx94x has no Windows entry, so restricting to Windows leaves
            # nothing to build.
            pr_labels=["ci:exactly", "ci:gfx94x", "ci:platform:windows"],
        )
        # The arch label is present, so the input-level check passes.
        inputs.validate()
        with self.assertRaisesRegex(ValueError, "selected no architectures"):
            cm.select_targets(inputs)

    def test_exactly_label_with_only_test_label_raises(self):
        """ci:exactly + ci:test:gfx* has no build label, so it fails fast."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            pr_labels=["ci:exactly", "ci:test:gfx950"],
        )
        with self.assertRaisesRegex(ValueError, "requires at least one arch label"):
            inputs.validate()

    def test_exactly_label_applies_to_workflow_dispatch(self):
        """ci:exactly drops caller-supplied families on workflow_dispatch too."""
        base = dict(
            run_id="12345",
            event_name="workflow_dispatch",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            linux_amdgpu_families=["gfx110x"],
            windows_amdgpu_families=["gfx110x"],
        )
        without = cm.select_targets(cm.CIInputs(**base, pr_labels=["ci:gfx906"]))
        with_exactly = cm.select_targets(
            cm.CIInputs(**base, pr_labels=["ci:exactly", "ci:gfx906"])
        )
        self.assertEqual(sorted(without.linux_families), ["gfx110x", "gfx906"])
        self.assertEqual(with_exactly.linux_families, ["gfx906"])

    def test_exactly_label_without_arch_label_raises(self):
        """ci:exactly with no arch label would build nothing, so it fails fast."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            pr_labels=["ci:exactly"],
        )
        with self.assertRaisesRegex(ValueError, "requires at least one arch label"):
            inputs.validate()

    def test_exactly_label_with_run_all_archs_runs_every_family(self):
        """ci:run-all-archs is equivalent to labeling every arch by hand."""
        base = dict(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
        )
        run_all = cm.select_targets(cm.CIInputs(**base, pr_labels=["ci:run-all-archs"]))
        for labels in (
            ["ci:exactly", "ci:run-all-archs"],
            ["ci:run-all-archs", "ci:exactly"],
        ):
            with self.subTest(labels=labels):
                inputs = cm.CIInputs(**base, pr_labels=labels)
                # ci:run-all-archs satisfies the ci:exactly arch-label contract.
                inputs.validate()
                result = cm.select_targets(inputs)
                self.assertEqual(result.linux_families, run_all.linux_families)
                self.assertEqual(result.windows_families, run_all.windows_families)

    def test_exactly_label_ignored_for_push(self):
        """Push carries no labels, so ci:exactly cannot narrow the defaults."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="push",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            pr_labels=["ci:exactly"],
        )
        result = cm.select_targets(inputs)
        self.assertIn("gfx950", result.linux_families)

    def test_pull_request_unknown_gfx_label_raises(self):
        """PR with an unknown ci:gfx label fails fast."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            pr_labels=["ci:gfx9999"],
        )
        with self.assertRaises(ValueError, msg="Unknown GPU families"):
            cm.select_targets(inputs)

    def test_pull_request_platform_linux_label_skips_windows(self):
        """PR with ci:platform:linux label skips Windows builds."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            pr_labels=["ci:platform:linux"],
        )
        result = cm.select_targets(inputs)
        self.assertGreater(len(result.linux_families), 0)
        self.assertEqual(result.windows_families, [])

    def test_pull_request_platform_windows_label_skips_linux(self):
        """PR with ci:platform:windows label skips Linux builds."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            pr_labels=["ci:platform:windows"],
        )
        result = cm.select_targets(inputs)
        self.assertEqual(result.linux_families, [])
        self.assertGreater(len(result.windows_families), 0)

    def test_pull_request_both_platform_labels_includes_both(self):
        """PR with both ci:platform:linux and ci:platform:windows labels includes both."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            pr_labels=["ci:platform:linux", "ci:platform:windows"],
        )
        result = cm.select_targets(inputs)
        self.assertGreater(len(result.linux_families), 0)
        self.assertGreater(len(result.windows_families), 0)

    def test_workflow_dispatch_per_platform(self):
        """workflow_dispatch selects families per platform."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="workflow_dispatch",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            linux_amdgpu_families=["gfx94x", "gfx110x"],
            windows_amdgpu_families=["gfx110x"],
        )
        result = cm.select_targets(inputs)
        self.assertIn("gfx94x", result.linux_families)
        self.assertIn("gfx110x", result.linux_families)
        self.assertIn("gfx110x", result.windows_families)
        # gfx94x has no windows entry in the matrix
        self.assertNotIn("gfx94x", result.windows_families)

    def test_workflow_dispatch_empty_input(self):
        """workflow_dispatch with empty lists returns empty families."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="workflow_dispatch",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
        )
        result = cm.select_targets(inputs)
        self.assertEqual(result.linux_families, [])
        self.assertEqual(result.windows_families, [])

    def test_workflow_dispatch_unknown_family_raises(self):
        """workflow_dispatch with unknown family fails fast."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="workflow_dispatch",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            linux_amdgpu_families=["gfx_bogus"],
        )
        with self.assertRaises(ValueError, msg="Unknown GPU families"):
            cm.select_targets(inputs)

    @unittest.skip(
        "TODO: workflow_dispatch should reject families unavailable on the requested platform"
    )
    def test_workflow_dispatch_wrong_platform_raises(self):
        """Requesting a family for a platform it doesn't support should fail."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="workflow_dispatch",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            # gfx950 has no windows entry — this should be an error, not silently dropped
            windows_amdgpu_families=["gfx950"],
        )
        with self.assertRaises(ValueError):
            cm.select_targets(inputs)

    def test_workflow_dispatch_all_expands_to_all_families(self):
        """workflow_dispatch with 'all' expands to all known families."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="workflow_dispatch",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            release_type="dev",
            linux_amdgpu_families=["all"],
            windows_amdgpu_families=["all"],
        )
        result = cm.select_targets(inputs)
        all_families = get_all_families_for_trigger_types(
            ["presubmit", "postsubmit", "nightly"]
        )
        linux_families_in_matrix = [
            name for name, info in all_families.items() if "linux" in info
        ]
        self.assertEqual(
            sorted(result.linux_families), sorted(linux_families_in_matrix)
        )
        windows_families_in_matrix = [
            name for name, info in all_families.items() if "windows" in info
        ]
        self.assertEqual(
            sorted(result.windows_families), sorted(windows_families_in_matrix)
        )

    def test_workflow_dispatch_empty_means_no_families(self):
        """workflow_dispatch with empty families builds nothing for that platform."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="workflow_dispatch",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            release_type="dev",
            # linux uses "none" sentinel value
            linux_amdgpu_families=["none"],
            # (windows omitted)
        )
        result = cm.select_targets(inputs)
        self.assertEqual(len(result.linux_families), 0)
        self.assertEqual(len(result.windows_families), 0)

    def test_workflow_dispatch_release_type_with_explicit_families(self):
        """workflow_dispatch with release_type AND explicit families uses explicit list."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="workflow_dispatch",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            release_type="dev",
            linux_amdgpu_families=["gfx94x"],
        )
        result = cm.select_targets(inputs)
        self.assertIn("gfx94x", [f.split("-")[0] for f in result.linux_families])
        # Should NOT include all families — explicit list takes precedence
        self.assertLessEqual(len(result.linux_families), 2)

    def test_workflow_dispatch_applies_pr_labels(self):
        """Label filtering also applies when the event is workflow_dispatch."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="workflow_dispatch",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            linux_amdgpu_families=["gfx94x"],
            windows_amdgpu_families=["gfx110x"],
            pr_labels=["ci:platform:windows"],
        )
        targets = cm.select_targets(inputs)
        self.assertEqual(targets.linux_families, [])
        self.assertEqual(targets.windows_families, ["gfx110x"])

    def test_unsupported_event_type_raises(self):
        """Unknown event type raises ValueError."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="repository_dispatch",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
        )
        with self.assertRaises(ValueError, msg="Unsupported event type"):
            cm.select_targets(inputs)

    def test_platform_filtering(self):
        """Families without a platform entry are excluded from that platform."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="push",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
        )
        result = cm.select_targets(inputs)
        # gfx94x is linux-only (no windows entry in presubmit matrix)
        self.assertIn("gfx94x", result.linux_families)
        self.assertNotIn("gfx94x", result.windows_families)

    def test_explicit_strict_linux_dev_selection(self):
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="workflow_dispatch",
            commit_ref="feature",
            base_ref="",
            build_variant="release",
            linux_amdgpu_families=["gfx1250-strict"],
            windows_amdgpu_families=["none"],
        )
        targets = cm.select_targets(inputs)
        self.assertEqual(targets.linux_families, ["gfx1250-strict"])
        self.assertEqual(targets.windows_families, [])

    def test_strict_stays_out_of_default_selections(self):
        for event in ("pull_request", "push", "schedule", "workflow_dispatch"):
            with self.subTest(event=event):
                inputs = cm.CIInputs(
                    run_id="12345",
                    event_name=event,
                    commit_ref="feature",
                    base_ref="HEAD^",
                    build_variant="release",
                    linux_amdgpu_families=(
                        ["all"] if event == "workflow_dispatch" else []
                    ),
                    windows_amdgpu_families=["none"],
                )
                targets = cm.select_targets(inputs)
                self.assertNotIn("gfx1250-strict", targets.linux_families)
                self.assertNotIn("gfx1250-strict", targets.windows_families)

    def test_manual_selection_still_rejects_unknown_family(self):
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="workflow_dispatch",
            commit_ref="feature",
            base_ref="",
            build_variant="release",
            linux_amdgpu_families=["gfx1250-stric"],
        )
        with self.assertRaisesRegex(ValueError, "Unknown GPU families"):
            cm.select_targets(inputs)

    def test_build_only_label_adds_family_to_build_only_list(self):
        """ci:build:gfx* labels add family to both build and build_only lists."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            pr_labels=["ci:build:gfx950"],
        )
        result = cm.select_targets(inputs)
        # Family should be in the build list
        self.assertIn("gfx950", result.linux_families)
        # Family should also be marked as build-only
        self.assertIn("gfx950", result.linux_build_only_families)
        # And not in test-only
        self.assertNotIn("gfx950", result.linux_test_only_families)

    def test_test_only_label_adds_family_to_test_only_list(self):
        """ci:test:gfx* labels add family to test_only list when build exists."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            # Need both build and test labels
            pr_labels=["ci:gfx950", "ci:test:gfx950"],
        )
        result = cm.select_targets(inputs)
        # Family should be in the build list
        self.assertIn("gfx950", result.linux_families)
        # Family should be in test-only list
        self.assertIn("gfx950", result.linux_test_only_families)
        # And not in build-only
        self.assertNotIn("gfx950", result.linux_build_only_families)

    def test_test_only_label_without_build_raises_error(self):
        """Test families without a corresponding build raise an error."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            # Only test label, no build label
            pr_labels=["ci:test:gfx950"],
        )
        with self.assertRaisesRegex(
            ValueError, "ci:test:gfx950 label requires a corresponding build label"
        ):
            cm.select_targets(inputs)
        # Likewise for *_test_amdgpu_families: gfx1151 is listed but not built.
        for platform in ("linux", "windows"):
            families = {
                f"{platform}_amdgpu_families": ["gfx110x"],
                f"{platform}_test_amdgpu_families": ["gfx1151"],
            }
            with self.subTest(platform=platform):
                with self.assertRaisesRegex(ValueError, f"not built on {platform}"):
                    cm.select_targets(replace(inputs, pr_labels=[], **families))

    def test_test_only_label_with_build_only_label_is_valid(self):
        """ci:test:gfx* works when paired with ci:build:gfx* (not just ci:gfx*)."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            # Build-only + test-only labels together
            pr_labels=["ci:build:gfx950", "ci:test:gfx950"],
        )
        result = cm.select_targets(inputs)
        # Family should be in the build list
        self.assertIn("gfx950", result.linux_families)
        # With both labels, build-only is overridden by test-only
        self.assertIn("gfx950", result.linux_build_only_families)
        self.assertIn("gfx950", result.linux_test_only_families)

    def test_test_only_label_with_build_only_label_windows_only_family(self):
        """ci:test:gfx* with ci:build:gfx* works for Windows-only families."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            # gfx110x is Windows-only, test with build-only + test-only labels
            pr_labels=["ci:build:gfx110x", "ci:test:gfx110x", "ci:platform:windows"],
        )
        result = cm.select_targets(inputs)
        # Family should be in the Windows build list
        self.assertIn("gfx110x", result.windows_families)
        self.assertIn("gfx110x", result.windows_build_only_families)
        self.assertIn("gfx110x", result.windows_test_only_families)

    def test_build_and_test_labels_case_insensitive(self):
        """Labels are processed case-insensitively."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            pr_labels=["ci:build:GFX950", "ci:test:GFX950"],
        )
        result = cm.select_targets(inputs)
        self.assertIn("gfx950", result.linux_families)
        self.assertIn("gfx950", result.linux_build_only_families)
        self.assertIn("gfx950", result.linux_test_only_families)

    def test_platform_label_clears_all_excluded_platform_lists(self):
        """Platform labels must clear build_only and test_only lists for excluded platforms.

        Regression test for bug: ci:build:gfx110x + ci:test:gfx110x + ci:platform:windows
        raised ValueError because linux_test_only still had gfx110x but linux_names
        was emptied by the platform filter. The fix ensures all per-platform lists
        (families, build_only, test_only) are cleared when a platform is excluded.

        Also tests ci:gfx* combined with ci:build:* and ci:test:* labels - the ci:gfx*
        label adds to families AND test_only (to bypass trigger gating), but NOT to
        build_only. ci:build:* adds to build_only.
        """
        test_cases = [
            {
                "name": "ci:build + ci:test + ci:platform:windows",
                "labels": [
                    "ci:build:gfx110x",
                    "ci:test:gfx110x",
                    "ci:platform:windows",
                ],
                "expect_linux_empty": True,
                "expect_windows_empty": False,
                "windows_target": "gfx110x",
                "windows_in_build_only": True,
                "windows_in_test_only": True,
            },
            {
                "name": "ci:build + ci:test + ci:platform:linux",
                "labels": ["ci:build:gfx950", "ci:test:gfx950", "ci:platform:linux"],
                "expect_linux_empty": False,
                "expect_windows_empty": True,
                "linux_target": "gfx950",
                "linux_in_build_only": True,
                "linux_in_test_only": True,
            },
            {
                # ci:gfx* adds to families AND test_only; ci:build:* adds to build_only
                # ci:test:* adds to test_only. Combined: family yes, build_only yes, test_only yes
                "name": "ci:gfx + ci:build + ci:test + ci:platform:windows",
                "labels": [
                    "ci:gfx110x",
                    "ci:build:gfx110x",
                    "ci:test:gfx110x",
                    "ci:platform:windows",
                ],
                "expect_linux_empty": True,
                "expect_windows_empty": False,
                "windows_target": "gfx110x",
                "windows_in_build_only": True,
                "windows_in_test_only": True,
            },
            {
                # ci:gfx* adds to families AND test_only (to bypass trigger gating),
                # but NOT to build_only.
                "name": "ci:gfx + ci:platform:windows (no build/test labels)",
                "labels": ["ci:gfx110x", "ci:platform:windows"],
                "expect_linux_empty": True,
                "expect_windows_empty": False,
                "windows_target": "gfx110x",
                "windows_in_build_only": False,
                "windows_in_test_only": True,
            },
        ]
        for tc in test_cases:
            with self.subTest(tc["name"]):
                inputs = cm.CIInputs(
                    run_id="12345",
                    event_name="pull_request",
                    commit_ref="feature",
                    base_ref="HEAD^",
                    build_variant="release",
                    pr_labels=tc["labels"],
                )
                # Should NOT raise ValueError
                result = cm.select_targets(inputs)

                if tc["expect_linux_empty"]:
                    self.assertEqual(result.linux_families, [], "linux_families")
                    self.assertEqual(
                        result.linux_build_only_families, [], "linux_build_only"
                    )
                    self.assertEqual(
                        result.linux_test_only_families, [], "linux_test_only"
                    )
                else:
                    target = tc["linux_target"]
                    self.assertIn(target, result.linux_families)
                    if tc.get("linux_in_build_only"):
                        self.assertIn(target, result.linux_build_only_families)
                    else:
                        self.assertNotIn(target, result.linux_build_only_families)
                    if tc.get("linux_in_test_only"):
                        self.assertIn(target, result.linux_test_only_families)
                    else:
                        self.assertNotIn(target, result.linux_test_only_families)

                if tc["expect_windows_empty"]:
                    self.assertEqual(result.windows_families, [], "windows_families")
                    self.assertEqual(
                        result.windows_build_only_families, [], "windows_build_only"
                    )
                    self.assertEqual(
                        result.windows_test_only_families, [], "windows_test_only"
                    )
                else:
                    target = tc["windows_target"]
                    self.assertIn(target, result.windows_families)
                    if tc.get("windows_in_build_only"):
                        self.assertIn(target, result.windows_build_only_families)
                    else:
                        self.assertNotIn(target, result.windows_build_only_families)
                    if tc.get("windows_in_test_only"):
                        self.assertIn(target, result.windows_test_only_families)
                    else:
                        self.assertNotIn(target, result.windows_test_only_families)


# ---------------------------------------------------------------------------
# Step 5: Build Configs
# ---------------------------------------------------------------------------


class TestExpandBuildConfigs(unittest.TestCase):
    """Test expand_build_configs: TargetSelection + CIInputs + JobDecisions -> BuildConfigs.

    Tests verify structural properties of the output, not specific data values
    from amdgpu_family_matrix.py. Changing a runner label should not require
    test updates here.
    """

    def setUp(self):
        cm._get_published_rocm_version.cache_clear()
        self.addCleanup(cm._get_published_rocm_version.cache_clear)

    def _inputs(self, **kwargs):
        defaults = dict(
            built_rocm_version="10.2.0.dev0+abcdef",
            run_id="12345",
            event_name="push",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
        )
        defaults.update(kwargs)
        return cm.CIInputs(**defaults)

    def test_build_config_to_dict_has_all_fields(self):
        """BuildConfig.to_dict() produces all expected keys."""
        config = cm.BuildConfig(
            per_family_info=[],
            dist_amdgpu_families="",
            artifact_group="multi-arch-release",
            build_variant_label="release",
            build_variant_suffix="",
            build_variant_cmake_preset="",
            build_rocm=True,
            build_native_linux=True,
            build_native_windows=False,
            build_python_packages=True,
            build_pytorch=True,
            build_jax=False,
        )
        d = config.to_dict()
        # to_dict keys should match dataclass fields.
        expected_keys = {f.name for f in fields(cm.BuildConfig)}
        self.assertEqual(set(d.keys()), expected_keys)

    @patch("configure_multi_arch_ci.select_build_runner")
    def test_windows_tarballs_use_large_linux_runner(self, select_runner):
        select_runner.side_effect = (
            lambda platform, variant, size, triggers: f"{platform}-{size}"
        )
        result = cm.expand_build_configs(
            self._inputs(),
            cm.GitContext(),
            cm.TargetSelection(windows_families=["gfx110x"]),
            _jobs(build_pytorch=False),
        )
        self.assertIsNone(result.linux)
        self.assertEqual(result.windows.build_runs_on_large, "windows-large")
        self.assertEqual(result.windows.build_runs_on_tarballs, "linux-large")

    @patch(
        "configure_multi_arch_ci.get_latest_python_package_version",
        return_value="10.1.0",
    )
    def test_published_packages_replace_source_package_dependency(self, lookup):
        jobs = replace(
            _jobs(build_jax=True),
            build_rocm=cm.BuildRocmDecision(action=cm.JobAction.SKIP),
            test_rocm=cm.TestRocmDecision(action=cm.JobAction.SKIP),
            build_rocm_python=cm.JobGroupDecision(action=cm.JobAction.PREBUILT),
        )
        configs = cm.expand_build_configs(
            self._inputs(),
            cm.GitContext(),
            cm.TargetSelection(linux_families=["gfx94x"], windows_families=["gfx110x"]),
            jobs,
        )
        for platform in ("linux", "windows"):
            with self.subTest(platform=platform):
                config = getattr(configs, platform)
                self.assertFalse(config.build_rocm)
                self.assertFalse(config.build_native_linux)
                self.assertFalse(config.build_python_packages)
                self.assertEqual(config.test_python_packages_matrix, [])
                self.assertTrue(config.build_pytorch)
                self.assertTrue(config.pytorch_build_matrix)
                self.assertEqual(
                    config.rocm_package_index_url,
                    "https://nightly.repo.amd.com/rocm/whl-next/",
                )
                self.assertEqual(config.rocm_package_find_links_url, "")
                self.assertEqual(config.framework_rocm_version, "10.1.0")

        lookup.assert_called_once_with("rocm", configs.linux.rocm_package_index_url)
        self.assertTrue(configs.linux.build_jax)
        self.assertTrue(configs.linux.jax_build_matrix)
        self.assertFalse(configs.windows.build_jax)
        self.assertEqual(configs.windows.jax_build_matrix, [])

    @patch("configure_multi_arch_ci.get_latest_python_package_version")
    def test_no_package_inputs_when_package_builds_are_disabled(self, lookup):
        for package_action in (cm.JobAction.RUN, cm.JobAction.PREBUILT):
            with self.subTest(package_action=package_action.value):
                jobs = replace(
                    _jobs(build_pytorch=False, build_jax=False),
                    build_rocm_python=cm.JobGroupDecision(action=package_action),
                )
                configs = cm.expand_build_configs(
                    self._inputs(build_python_packages=False, built_rocm_version=""),
                    cm.GitContext(),
                    cm.TargetSelection(
                        linux_families=["gfx94x"], windows_families=["gfx110x"]
                    ),
                    jobs,
                )
                for config in (configs.linux, configs.windows):
                    self.assertFalse(config.build_python_packages)
                    self.assertFalse(config.build_pytorch)
                    self.assertFalse(config.build_jax)
                    self.assertEqual(config.rocm_package_find_links_url, "")
                    self.assertEqual(config.rocm_package_index_url, "")
                    self.assertEqual(config.framework_rocm_version, "")
        lookup.assert_not_called()

    @patch("configure_multi_arch_ci.get_latest_python_package_version")
    @patch("configure_multi_arch_ci.WorkflowOutputRoot.from_workflow_run")
    def test_source_builds_resolve_run_package_urls(self, output_root, lookup):
        output_root.return_value.python_packages.return_value.https_url = (
            "https://packages.example/run/python"
        )
        configs = cm.expand_build_configs(
            self._inputs(release_type="nightly"),
            cm.GitContext(),
            cm.TargetSelection(linux_families=["gfx94x"], windows_families=["gfx110x"]),
            _jobs(),
        )
        self.assertEqual(
            output_root.call_args_list,
            [
                call(run_id="12345", platform="linux", release_type="nightly"),
                call(run_id="12345", platform="windows", release_type="nightly"),
            ],
        )
        for config in (configs.linux, configs.windows):
            self.assertEqual(
                config.rocm_package_find_links_url,
                "https://packages.example/run/python/index.html",
            )
            self.assertEqual(config.rocm_package_index_url, "")
            self.assertEqual(config.framework_rocm_version, "10.2.0.dev0+abcdef")
        lookup.assert_not_called()

    def test_missing_built_framework_dependency_version_fails(self):
        with self.assertRaisesRegex(ValueError, "No ROCm package version"):
            cm.expand_build_configs(
                self._inputs(built_rocm_version=""),
                cm.GitContext.empty(),
                cm.TargetSelection(linux_families=["gfx94x"]),
                _jobs(),
            )

    @patch(
        "configure_multi_arch_ci.get_latest_python_package_version",
        side_effect=RuntimeError("Index unavailable"),
    )
    def test_published_version_failure_does_not_fall_back_to_built_version(
        self, lookup
    ):
        jobs = replace(
            _jobs(),
            build_rocm=cm.BuildRocmDecision(action=cm.JobAction.SKIP),
            build_rocm_python=cm.JobGroupDecision(action=cm.JobAction.PREBUILT),
        )
        with self.assertRaisesRegex(RuntimeError, "Index unavailable"):
            cm.expand_build_configs(
                self._inputs(),
                cm.GitContext.empty(),
                cm.TargetSelection(linux_families=["gfx94x"]),
                jobs,
            )

    def test_empty_targets_both_none(self):
        """Empty targets on both platforms → both None."""
        targets = cm.TargetSelection()
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )
        self.assertIsNone(result.linux)
        self.assertIsNone(result.windows)

    def test_build_config_serialization_empty_vs_present(self):
        """Workflow YAML gates on build_config != '', so None must serialize
        to '' and present configs must serialize to valid JSON."""
        config = cm.BuildConfig(
            per_family_info=[{"amdgpu_family": "gfx110x"}],
            dist_amdgpu_families="gfx110x",
            artifact_group="multi-arch-release",
            build_variant_label="release",
            build_variant_suffix="",
            build_variant_cmake_preset="release",
            build_rocm=True,
            build_native_linux=True,
            build_native_windows=False,
            build_python_packages=True,
            build_pytorch=True,
            build_jax=False,
        )
        # Present config → valid JSON
        serialized = json.dumps(config.to_dict())
        self.assertTrue(serialized)
        round_tripped = json.loads(serialized)
        self.assertEqual(round_tripped["dist_amdgpu_families"], "gfx110x")

        # None config → empty string (matches workflow `!= ''` gate)
        none_serialized = json.dumps(None.to_dict()) if None else ""
        self.assertEqual(none_serialized, "")

    def test_release_produces_configs_for_both_platforms(self):
        """Release variant with families on both platforms produces both configs
        with correctly structured per-family info."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="push",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        targets = cm.select_targets(inputs)
        result = cm.expand_build_configs(
            ci_inputs=inputs,
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )
        required_keys = {
            "amdgpu_family",
            "amdgpu_targets",
            "test-runs-on",
            "test-runs-on-cpu",
            "tests_enabled",
            "sanity_check_only_for_family",
        }
        optional_keys = {
            "test-runs-on-labels",
            *MULTI_GPU_RUNNER_KEYS,
            "test_type",
        }
        for config in [result.linux, result.windows]:
            self.assertIsNotNone(config)
            per_family = config.per_family_info
            self.assertGreater(len(per_family), 0)
            for entry in per_family:
                entry_keys = set(entry.keys())
                self.assertLessEqual(required_keys, entry_keys)
                self.assertLessEqual(entry_keys, required_keys | optional_keys)

    def test_build_config_structure(self):
        """BuildConfig has correct structure: families, metadata, consistency.

        BuildConfig carries two representations of the family list for
        different workflow consumers:

        per_family_info — JSON array with per-family metadata for
        test and per-arch artifact jobs (fromJSON matrix expansion):

            [
                {
                    "amdgpu_family": "gfx94X-dcgpu",
                    "amdgpu_targets": "gfx942",
                    "test-runs-on": "linux-gfx942-1gpu-ossci-rocm",
                    "sanity_check_only_for_family": false
                },
                ...
            ]

        dist_amdgpu_families — semicolon-separated family names for CMake
        (THEROCK_DIST_AMDGPU_TARGETS) and configure_stage.py:

            "gfx94X-dcgpu;gfx110X-all"

        Both must contain the same set of families.

        wsl_per_family_info — the Linux entries that are also tested on a WSL
        runner (requested here by the nightly release), with that runner as
        "test-runs-on". WSL tests the Linux build, so Windows has none.
        """
        targets = cm.TargetSelection(
            linux_families=["gfx94x", "gfx110x", "gfx1151", "gfx120x"],
            windows_families=["gfx110x"],
        )
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(event_name="schedule", release_type="nightly"),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )

        # All target families that support the variant appear in output.
        linux_per_family = result.linux.per_family_info
        self.assertEqual(len(linux_per_family), 4)
        windows_per_family = result.windows.per_family_info
        self.assertEqual(len(windows_per_family), 1)

        # The two family representations carry the same set of families.
        dist_set = set(result.linux.dist_amdgpu_families.split(";"))
        json_set = {f["amdgpu_family"] for f in linux_per_family}
        self.assertEqual(dist_set, json_set)

        linux_runners = {
            f["amdgpu_family"]: f["test-runs-on"] for f in linux_per_family
        }
        wsl_per_family = result.linux.wsl_per_family_info
        self.assertTrue(wsl_per_family)
        for entry in wsl_per_family:
            self.assertIn(entry["amdgpu_family"], json_set)
            self.assertNotEqual(
                entry["test-runs-on"], linux_runners[entry["amdgpu_family"]]
            )
        self.assertEqual(result.windows.wsl_per_family_info, [])

        # Variant metadata is populated.
        config = result.linux
        self.assertTrue(len(config.build_variant_label) > 0)
        self.assertIn("release", config.artifact_group)
        self.assertIsInstance(config.build_pytorch, bool)

    def test_build_config_includes_python_package_test_matrix(self):
        targets = cm.TargetSelection(
            linux_families=["gfx94x"],
            windows_families=["gfx110x"],
        )
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )

        self.assertEqual(len(result.linux.test_python_packages_matrix), 6)
        self.assertEqual(
            {row["python_version"] for row in result.linux.test_python_packages_matrix},
            {"3.10", "3.11", "3.12"},
        )
        self.assertEqual(
            {
                row["container_image_name"]
                for row in result.linux.test_python_packages_matrix
            },
            {"ubuntu24.04", "ubi10"},
        )

        self.assertEqual(
            result.windows.test_python_packages_matrix,
            [
                {
                    "amdgpu_family": "gfx110X-all",
                    "test_runs_on": "windows-gfx110X-gpu-rocm",
                    "python_version": "3.12",
                    "container_image_name": "native",
                    "container_image_url": "",
                }
            ],
        )

    def test_build_config_omits_python_package_test_matrix_when_disabled(self):
        targets = cm.TargetSelection(
            linux_families=["gfx94x"],
            windows_families=["gfx110x"],
        )
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(build_python_packages=False),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )

        self.assertEqual(result.linux.test_python_packages_matrix, [])
        self.assertEqual(result.windows.test_python_packages_matrix, [])

    def test_build_config_includes_pytorch_build_matrix(self):
        targets = cm.TargetSelection(
            linux_families=["gfx94x"],
            windows_families=["gfx110x"],
        )
        fake_refs = {
            "linux": ["release/fake-ci-linux"],
            "windows": ["release/fake-ci-windows"],
        }
        with patch.object(pytorch_release_matrix, "CI_PYTORCH_REFS", fake_refs):
            result = cm.expand_build_configs(
                ci_inputs=self._inputs(python_versions=["3.12"]),
                git_context=cm.GitContext(),
                targets=targets,
                jobs=_jobs(),
            )

        self.assertEqual(
            result.linux.pytorch_build_matrix,
            [
                {
                    "python_version": "3.12",
                    "pytorch_git_ref": "release/fake-ci-linux",
                    "amdgpu_families": "gfx94X-dcgpu",
                    "exclude_implicit_targets": "",
                    "test_level": "none",
                    "test_amdgpu_families": "auto",
                }
            ],
        )
        self.assertEqual(
            result.windows.pytorch_build_matrix,
            [
                {
                    "python_version": "3.12",
                    "pytorch_git_ref": "release/fake-ci-windows",
                    "amdgpu_families": "gfx110X-all",
                    "exclude_implicit_targets": "",
                    "test_level": "none",
                    "test_amdgpu_families": "auto",
                }
            ],
        )

    def test_build_config_propagates_pytorch_implicit_target_exclusions(self):
        targets = cm.TargetSelection(
            linux_families=["gfx94x"],
            windows_families=[],
        )
        # Keep this propagation test independent of actual release support.
        fake_refs = {"linux": ["release/fake-old", "release/fake-new"]}
        fake_exclusions = {
            "linux": {
                "release/fake-old": {"fake-target-z", "fake-target-a"},
                "release/fake-new": set(),
            },
        }
        with patch.multiple(
            pytorch_release_matrix,
            RELEASE_PYTORCH_REFS=fake_refs,
            EXCLUDED_IMPLICIT_TARGETS=fake_exclusions,
        ):
            result = cm.expand_build_configs(
                ci_inputs=self._inputs(release_type="dev", python_versions=["3.12"]),
                git_context=cm.GitContext(),
                targets=targets,
                jobs=_jobs(),
            )

        exclusions = {
            row["pytorch_git_ref"]: row["exclude_implicit_targets"]
            for row in result.linux.pytorch_build_matrix
        }
        self.assertEqual(
            exclusions,
            {
                "release/fake-old": "fake-target-a;fake-target-z",
                "release/fake-new": "",
            },
        )

    def test_build_config_uses_requested_pytorch_python_versions(self):
        targets = cm.TargetSelection(
            linux_families=["gfx94x"],
            windows_families=[],
        )
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(
                release_type="dev",
                python_versions=["3.13"],
            ),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )

        self.assertEqual(
            {row["python_version"] for row in result.linux.pytorch_build_matrix},
            {"3.13"},
        )

    def test_build_config_disables_pytorch_when_job_skipped(self):
        targets = cm.TargetSelection(
            linux_families=["gfx94x"],
            windows_families=[],
        )
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(build_pytorch=False),
        )

        self.assertFalse(result.linux.build_pytorch)
        self.assertEqual(result.linux.pytorch_build_matrix, [])

    def test_build_config_disables_pytorch_when_matrix_is_empty(self):
        targets = cm.TargetSelection(
            linux_families=["gfx94x"],
            windows_families=[],
        )
        # If the pytorch matrix is empty for some reason (such as only
        # trying to build one GPU target for a pytorch version where that
        # GPU target is unsupported), the build_pytorch result should be false.
        with patch(
            "configure_multi_arch_ci.generate_pytorch_matrix_for_release_type",
            return_value=[],
        ):
            result = cm.expand_build_configs(
                ci_inputs=self._inputs(),
                git_context=cm.GitContext(),
                targets=targets,
                jobs=_jobs(),
            )

        self.assertFalse(result.linux.build_pytorch)
        self.assertEqual(result.linux.pytorch_build_matrix, [])

    def test_build_config_includes_jax_build_matrix(self):
        targets = cm.TargetSelection(
            linux_families=["gfx94x"],
            windows_families=["gfx110x"],
        )
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(python_versions=["3.12"]),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(build_jax=True),
        )

        self.assertTrue(result.linux.build_jax)
        self.assertGreater(len(result.linux.jax_build_matrix), 0)
        self.assertEqual(
            {row["python_version"] for row in result.linux.jax_build_matrix},
            {"3.12"},
        )
        self.assertFalse(result.windows.build_jax)
        self.assertEqual(result.windows.jax_build_matrix, [])

    def test_build_config_disables_jax_when_job_skipped(self):
        targets = cm.TargetSelection(
            linux_families=["gfx94x"],
            windows_families=[],
        )
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(build_jax=False),
        )

        self.assertFalse(result.linux.build_jax)
        self.assertEqual(result.linux.jax_build_matrix, [])

    def test_build_native_linux_input_disables_native_packages(self):
        """build_native_linux=False disables native package builds."""
        targets = cm.TargetSelection(linux_families=["gfx94x"])
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(build_native_linux=False),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )
        self.assertFalse(result.linux.build_native_linux)

    def test_artifact_cache_label_enables_the_cache_job(self):
        """ci:artifact-cache turns the cache on for both platforms, CI runs only."""
        targets = cm.TargetSelection(
            linux_families=["gfx94x"], windows_families=["gfx110x"]
        )
        cases = {
            "labeled CI run": (["ci:artifact-cache"], "ci", True),
            "no label": ([], "ci", False),
            "release run": (["ci:artifact-cache"], "nightly", False),
        }
        for name, (labels, release_type, expected) in cases.items():
            with self.subTest(name):
                with patch(
                    "configure_multi_arch_ci._get_published_rocm_version",
                    return_value="10.2.0",
                ):
                    result = cm.expand_build_configs(
                        ci_inputs=self._inputs(
                            pr_labels=labels, release_type=release_type
                        ),
                        git_context=cm.GitContext(),
                        targets=targets,
                        jobs=_jobs(),
                    )
                self.assertEqual(result.linux.artifact_cache, expected)
                self.assertEqual(result.windows.artifact_cache, expected)

    def test_artifact_cache_needs_compiler_runtime_to_build(self):
        """The cache restores into compiler-runtime, so a prebuilt stage disables it."""
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(pr_labels=["ci:artifact-cache"]),
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(linux_families=["gfx94x"]),
            jobs=_jobs(prebuilt_stages=["compiler-runtime"], baseline_run_id="1"),
        )
        self.assertFalse(result.linux.artifact_cache)

    def test_build_native_windows_input_disables_native_packages(self):
        """build_native_windows=False disables the native Windows build."""
        targets = cm.TargetSelection(windows_families=["gfx110x"])
        enabled = cm.expand_build_configs(
            ci_inputs=self._inputs(build_native_windows=True),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )
        self.assertTrue(enabled.windows.build_native_windows)

        disabled = cm.expand_build_configs(
            ci_inputs=self._inputs(build_native_windows=False),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )
        self.assertFalse(disabled.windows.build_native_windows)

    def test_build_native_windows_only_on_windows_platform(self):
        """build_native_windows never enables the flag on the Linux config."""
        targets = cm.TargetSelection(
            linux_families=["gfx94x"],
            windows_families=["gfx110x"],
        )
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(build_native_windows=True),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )
        self.assertFalse(result.linux.build_native_windows)
        self.assertTrue(result.windows.build_native_windows)

    def test_variant_filters_by_platform_and_family_support(self):
        """ASAN: only gfx94x on linux supports it, gfx110x doesn't, windows has no ASAN config."""
        # gfx94x supports asan, gfx110x is release-only, windows has no asan variant.
        targets = cm.TargetSelection(
            linux_families=["gfx94x", "gfx110x"],
            windows_families=["gfx110x"],
        )
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(build_variant="asan"),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )
        # Only gfx94x on linux survives.
        self.assertIsNotNone(result.linux)
        linux_per_family = result.linux.per_family_info
        self.assertEqual(len(linux_per_family), 1)
        # Windows has no asan variant config at all.
        self.assertIsNone(result.windows)

    def test_variant_filters_by_trigger(self):
        """ASAN: based on event type, we run an expected ASAN build variant"""
        targets = cm.TargetSelection(
            linux_families=["gfx94x"],
        )
        test_cases = [
            ("schedule", "linux-release-asan"),
            ("push", "linux-release-host-asan"),
            ("workflow_dispatch", "linux-release-asan"),
        ]
        for event_name, expected_variant in test_cases:
            with self.subTest(event_name=event_name):
                defaults = dict(
                    run_id="12345",
                    event_name=event_name,
                    commit_ref="main",
                    base_ref="HEAD^1",
                    build_variant="asan",
                )
                ci_inputs = cm.CIInputs(
                    **defaults, built_rocm_version="10.2.0.dev0+abcdef"
                )
                result = cm.expand_build_configs(
                    ci_inputs=ci_inputs,
                    git_context=cm.GitContext(),
                    targets=targets,
                    jobs=_jobs(),
                )
                # Only gfx94x on linux survives.
                self.assertIsNotNone(result.linux)
                build_variant_cmake_preset = result.linux.build_variant_cmake_preset
                self.assertEqual(build_variant_cmake_preset, expected_variant)

    def test_push_asan_excludes_families_without_host_asan_support(self):
        """Push ASAN: gfx110x only supports release, so it must be excluded.

        When build_variant=asan on push events, the effective variant becomes
        host-asan. Families must be filtered using this effective variant, not
        the original asan variant. gfx110x only supports release (not host-asan),
        so it should be excluded from the result.
        """
        # gfx94x supports host-asan, gfx110x only supports release (not host-asan)
        targets = cm.TargetSelection(
            linux_families=["gfx94x", "gfx110x"],
        )
        ci_inputs = cm.CIInputs(
            run_id="12345",
            event_name="push",  # push triggers asan -> host-asan remap
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="asan",
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        result = cm.expand_build_configs(
            ci_inputs=ci_inputs,
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )
        self.assertIsNotNone(result.linux)
        # Verify it's a host-asan build
        self.assertEqual(
            result.linux.build_variant_cmake_preset, "linux-release-host-asan"
        )
        # Only gfx94x should survive (it supports host-asan), gfx110x should be excluded
        family_names = [info["amdgpu_family"] for info in result.linux.per_family_info]
        self.assertIn("gfx94X-dcgpu", family_names)
        self.assertNotIn("gfx110X-all", family_names)
        self.assertEqual(len(result.linux.per_family_info), 1)

    def test_host_asan_variant_from_matrix_is_plumbed_through(self):
        """A family listing host-asan in build_variants builds it; others are skipped.

        Uses a synthetic matrix so the test exercises the configure logic
        without depending on the concrete values in amdgpu_family_matrix.py.
        """

        def _family(name, build_variants):
            return {
                "linux": {
                    "test-runs-on": "mock-runner",
                    "family": name,
                    "fetch-gfx-targets": ["gfx0000"],
                    "build_variants": build_variants,
                    "builds_on_trigger": ["presubmit", "postsubmit", "nightly"],
                    "tests_on_trigger": ["presubmit", "postsubmit", "nightly"],
                }
            }

        mock_families = {
            "mock-host-asan": _family("mock-host-asan", ["release", "host-asan"]),
            "mock-release-only": _family("mock-release-only", ["release"]),
        }
        targets = cm.TargetSelection(linux_families=list(mock_families))
        ci_inputs = cm.CIInputs(
            run_id="12345",
            event_name="push",  # push remaps asan -> host-asan
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="asan",
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        with patch(
            "configure_multi_arch_ci.get_all_families_for_trigger_types",
            return_value=mock_families,
        ):
            result = cm.expand_build_configs(
                ci_inputs=ci_inputs,
                git_context=cm.GitContext(),
                targets=targets,
                jobs=_jobs(),
            )
        self.assertEqual(
            result.linux.build_variant_cmake_preset, "linux-release-host-asan"
        )
        family_names = [info["amdgpu_family"] for info in result.linux.per_family_info]
        self.assertEqual(family_names, ["mock-host-asan"])

    def test_test_runner_kernel_overrides_runner_label(self):
        """test_runner:oem label swaps in kernel-specific runner for gfx1151."""
        targets = cm.TargetSelection(linux_families=["gfx1151"])
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(pr_labels=["test_runner:oem"]),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )
        self.assertIsNotNone(result.linux)
        entry = result.linux.per_family_info[0]
        self.assertEqual(entry["test-runs-on"], "")

    def test_test_runner_kernel_clears_unsupported_family(self):
        """test_runner:oem label clears runner for families without kernel support."""
        # gfx94x has no test-runs-on-kernel entry
        targets = cm.TargetSelection(linux_families=["gfx94x"])
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(pr_labels=["test_runner:oem"]),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )
        self.assertIsNotNone(result.linux)
        entry = result.linux.per_family_info[0]
        self.assertEqual(entry["test-runs-on"], "")

    def test_no_test_runner_label_uses_default(self):
        """Without test_runner: label, default runner labels are used."""
        targets = cm.TargetSelection(linux_families=["gfx908"])
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )
        self.assertIsNotNone(result.linux)
        entry = result.linux.per_family_info[0]
        # Default runner, not the oem one
        self.assertNotEqual(entry["test-runs-on"], "linux-gfx1151-gpu-rocm")
        self.assertNotIn("oem", entry["test-runs-on"])

    def test_explicit_strict_linux_dev_build(self):
        """Explicit selection creates a build config without GPU tests."""
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(event_name="workflow_dispatch"),
            git_context=cm.GitContext.empty(),
            targets=cm.TargetSelection(linux_families=["gfx1250-strict"]),
            jobs=_jobs(),
        )
        self.assertIsNone(result.windows)
        linux = result.linux
        self.assertIsNotNone(linux)
        self.assertEqual(linux.dist_amdgpu_families, "gfx1250-strict")
        self.assertEqual(linux.build_variant_label, "release")
        self.assertEqual(len(linux.per_family_info), 1)
        family = linux.per_family_info[0]
        self.assertEqual(family["amdgpu_family"], "gfx1250-strict")
        self.assertEqual(family["test-runs-on"], "")
        self.assertEqual(family["amdgpu_targets"], "")
        self.assertEqual(linux.test_python_packages_matrix, [])

    def test_build_only_family_disables_tests(self):
        """Family in build_only_families list has tests disabled."""
        # gfx94x normally has tests enabled on presubmit
        targets = cm.TargetSelection(
            linux_families=["gfx94x"],
            linux_build_only_families=["gfx94x"],
        )
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(event_name="pull_request"),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )
        self.assertIsNotNone(result.linux)
        entry = result.linux.per_family_info[0]
        # Build happened (family is in config)
        self.assertEqual(entry["amdgpu_family"], "gfx94X-dcgpu")
        # But tests are disabled
        self.assertEqual(entry["test-runs-on"], "")

    def test_test_amdgpu_families_limits_tests(self):
        """Only listed families run tests; ci:build:gfx* still turns GPU tests off."""
        # On presubmit gfx94x/gfx110x normally test and gfx950/gfx1151 do not.
        # Expected values are (GPU tests, CPU tests) per family.
        for platform, families, build_only, listed, expected in (
            (
                "linux",
                ["gfx94x", "gfx950"],
                [],
                "gfx950",
                {"gfx94X-dcgpu": (False, False), "gfx950-dcgpu": (True, True)},
            ),
            (
                "windows",
                ["gfx110x", "gfx1151"],
                [],
                "gfx1151",
                {"gfx110X-all": (False, False), "gfx1151": (True, True)},
            ),
            (
                "linux",
                ["gfx94x"],
                ["gfx94x"],
                "gfx94x",
                {"gfx94X-dcgpu": (False, True)},
            ),
        ):
            with self.subTest(platform=platform, listed=listed):
                result = cm.expand_build_configs(
                    ci_inputs=self._inputs(
                        event_name="pull_request",
                        **{f"{platform}_test_amdgpu_families": [listed]},
                    ),
                    git_context=cm.GitContext(),
                    targets=cm.TargetSelection(
                        **{
                            f"{platform}_families": families,
                            f"{platform}_build_only_families": build_only,
                        }
                    ),
                    jobs=_jobs(),
                )
                tests = {
                    f["amdgpu_family"]: (
                        bool(f["test-runs-on"]),
                        bool(f["test-runs-on-cpu"]),
                    )
                    for f in getattr(result, platform).per_family_info
                }
                self.assertEqual(tests, expected)

    def test_test_amdgpu_families_keeps_label_test_families(self):
        """Families a ci:gfx*/ci:test:gfx* label asked to test stay tested."""
        # Expected values are (GPU tests, CPU tests) per family. gfx950 does not
        # test on presubmit by default, so it only tests when a label asks.
        for name, build_only, label_test_only, expected in (
            (
                "label-requested family is tested next to the listed one",
                [],
                ["gfx950"],
                {"gfx94X-dcgpu": (True, True), "gfx950-dcgpu": (True, True)},
            ),
            (
                "family no label asked for is build-only",
                [],
                [],
                {"gfx94X-dcgpu": (True, True), "gfx950-dcgpu": (False, False)},
            ),
            (
                "ci:build:gfx* keeps GPU tests off for a listed family",
                ["gfx94x"],
                [],
                {"gfx94X-dcgpu": (False, True), "gfx950-dcgpu": (False, False)},
            ),
            (
                "ci:test:gfx* wins over ci:build:gfx*",
                ["gfx950"],
                ["gfx950"],
                {"gfx94X-dcgpu": (True, True), "gfx950-dcgpu": (True, True)},
            ),
        ):
            with self.subTest(name):
                result = cm.expand_build_configs(
                    ci_inputs=self._inputs(
                        event_name="pull_request",
                        linux_test_amdgpu_families=["gfx94x"],
                    ),
                    git_context=cm.GitContext(),
                    targets=cm.TargetSelection(
                        linux_families=["gfx94x", "gfx950"],
                        linux_build_only_families=build_only,
                        linux_test_only_families=label_test_only,
                    ),
                    jobs=_jobs(),
                )
                tests = {
                    f["amdgpu_family"]: (
                        bool(f["test-runs-on"]),
                        bool(f["test-runs-on-cpu"]),
                    )
                    for f in result.linux.per_family_info
                }
                self.assertEqual(tests, expected)

    def test_test_only_family_force_enables_tests(self):
        """Family in test_only_families list has tests force-enabled."""
        # gfx950 doesn't normally run tests on presubmit (tests_on_trigger=submodule_bump)
        targets = cm.TargetSelection(
            linux_families=["gfx950"],
            linux_test_only_families=["gfx950"],
        )
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(event_name="pull_request"),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )
        self.assertIsNotNone(result.linux)
        entry = result.linux.per_family_info[0]
        # Build happened
        self.assertEqual(entry["amdgpu_family"], "gfx950-dcgpu")
        # Tests are force-enabled despite presubmit trigger not in tests_on_trigger
        self.assertNotEqual(entry["test-runs-on"], "")

    def test_test_only_overrides_build_only(self):
        """When family is in both build_only and test_only, test_only wins."""
        # ci:build:gfx* + ci:test:gfx* = user wants tests (test-only takes precedence)
        targets = cm.TargetSelection(
            linux_families=["gfx94x"],
            linux_build_only_families=["gfx94x"],
            linux_test_only_families=["gfx94x"],
        )
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(event_name="pull_request"),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )
        self.assertIsNotNone(result.linux)
        entry = result.linux.per_family_info[0]
        # Tests should be enabled because test_only overrides build_only
        self.assertNotEqual(entry["test-runs-on"], "")

    def test_packaging_label_overrides(self):
        """PR labels can enable/disable native-linux and python package builds."""
        targets = cm.select_targets(self._inputs(event_name="pull_request"))
        cases = [
            # (label, input_field, config_field, default, expected)
            (
                "ci:build-native-linux",
                "build_native_linux",
                "build_native_linux",
                False,
                True,
            ),
            (
                "ci:skip-native-linux",
                "build_native_linux",
                "build_native_linux",
                True,
                False,
            ),
            (
                "ci:build-python-packages",
                "build_python_packages",
                "build_python_packages",
                False,
                True,
            ),
            (
                "ci:skip-python-packages",
                "build_python_packages",
                "build_python_packages",
                True,
                False,
            ),
        ]
        for label, input_field, config_field, default, expected in cases:
            with self.subTest(label=label):
                result = cm.expand_build_configs(
                    ci_inputs=self._inputs(
                        event_name="pull_request",
                        **{input_field: default},
                        pr_labels=[label],
                    ),
                    git_context=cm.GitContext(),
                    targets=targets,
                    # Disable pytorch/jax so labels control python packages directly.
                    jobs=_jobs(build_pytorch=False, build_jax=False),
                )
                self.assertIsNotNone(result.linux)
                self.assertEqual(getattr(result.linux, config_field), expected)

    def test_native_windows_label_overrides(self):
        """PR labels can enable/disable the native Windows build."""
        targets = cm.TargetSelection(windows_families=["gfx110x"])
        cases = [
            # (label, input_default, expected)
            ("ci:build-native-windows", False, True),
            ("ci:skip-native-windows", True, False),
        ]
        for label, default, expected in cases:
            with self.subTest(label=label):
                result = cm.expand_build_configs(
                    ci_inputs=self._inputs(
                        event_name="pull_request",
                        build_native_windows=default,
                        pr_labels=[label],
                    ),
                    git_context=cm.GitContext(),
                    targets=targets,
                    jobs=_jobs(build_pytorch=False, build_jax=False),
                )
                self.assertIsNotNone(result.windows)
                self.assertEqual(result.windows.build_native_windows, expected)

    def test_test_pytorch_reaches_the_pytorch_build_matrix(self):
        targets = cm.select_targets(self._inputs(event_name="pull_request"))
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(event_name="pull_request"),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(build_pytorch=True, test_pytorch=True),
        )
        self.assertIsNotNone(result.linux)
        self.assertTrue(result.linux.build_pytorch)
        self.assertTrue(result.linux.pytorch_build_matrix)
        for row in result.linux.pytorch_build_matrix:
            self.assertEqual(row["test_level"], "reduced")
            # Narrower than the wheel's target set, which is what the row's
            # amdgpu_families holds.
            self.assertEqual(row["test_amdgpu_families"], "gfx94X-dcgpu")

    def test_test_pytorch_standard_label_selects_the_nightly_level(self):
        inputs = self._inputs(
            event_name="pull_request",
            pr_labels=[cm.TEST_PYTORCH_LABEL, cm.TEST_PYTORCH_STANDARD_LABEL],
        )
        result = cm.expand_build_configs(
            ci_inputs=inputs,
            git_context=cm.GitContext(),
            targets=cm.select_targets(inputs),
            jobs=_jobs(build_pytorch=True, test_pytorch=True),
        )
        self.assertIsNotNone(result.linux)
        self.assertTrue(result.linux.pytorch_build_matrix)
        for row in result.linux.pytorch_build_matrix:
            self.assertEqual(row["test_level"], "standard")
            # Depth and breadth are independent knobs.
            self.assertEqual(row["test_amdgpu_families"], "gfx94X-dcgpu")

    def test_test_pytorch_all_label_widens_to_every_built_family(self):
        inputs = self._inputs(
            event_name="pull_request",
            pr_labels=[cm.TEST_PYTORCH_LABEL, cm.TEST_PYTORCH_ALL_LABEL],
        )
        targets = cm.select_targets(inputs)
        result = cm.expand_build_configs(
            ci_inputs=inputs,
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(build_pytorch=True, test_pytorch=True),
        )
        self.assertIsNotNone(result.linux)
        self.assertTrue(result.linux.pytorch_build_matrix)
        for row in result.linux.pytorch_build_matrix:
            # Each row tests the families it builds, after the PyTorch ref's
            # own family filtering.
            self.assertEqual(row["test_amdgpu_families"], row["amdgpu_families"])

    def test_pytorch_rows_stay_at_test_level_none_without_the_label(self):
        targets = cm.select_targets(self._inputs(event_name="pull_request"))
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(event_name="pull_request"),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(build_pytorch=True, test_pytorch=False),
        )
        self.assertIsNotNone(result.linux)
        self.assertTrue(result.linux.pytorch_build_matrix)
        for row in result.linux.pytorch_build_matrix:
            self.assertEqual(row["test_level"], "none")

    def test_test_pytorch_schedules_nothing_without_a_pytorch_build(self):
        """Nothing to test when no wheels are produced."""
        targets = cm.select_targets(self._inputs(event_name="pull_request"))
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(event_name="pull_request"),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(build_pytorch=False, test_pytorch=True),
        )
        self.assertIsNotNone(result.linux)
        self.assertFalse(result.linux.build_pytorch)
        self.assertEqual(result.linux.pytorch_build_matrix, [])

    def test_pytorch_forces_python_packages_even_with_skip_label(self):
        """PyTorch/JAX depend on python packages, so skip label is ignored."""
        targets = cm.select_targets(self._inputs(event_name="pull_request"))

        # PyTorch enabled + skip-python-packages label -> python packages still enabled
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(
                event_name="pull_request",
                pr_labels=["ci:skip-python-packages"],
            ),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(build_pytorch=True),
        )
        self.assertIsNotNone(result.linux)
        self.assertTrue(result.linux.build_python_packages)
        self.assertTrue(result.linux.build_pytorch)

        # JAX enabled + skip-python-packages label -> python packages still enabled
        result = cm.expand_build_configs(
            ci_inputs=self._inputs(
                event_name="pull_request",
                pr_labels=["ci:skip-python-packages"],
            ),
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(build_pytorch=False, build_jax=True),
        )
        self.assertIsNotNone(result.linux)
        self.assertTrue(result.linux.build_python_packages)
        self.assertTrue(result.linux.build_jax)

    def _expand_mock_family(
        self,
        variant,
        *,
        test_rocm_action=cm.JobAction.RUN,
        sandbox="absent",
        targets=None,
    ):
        """Expands a mock family; returns its per-family info entry."""
        platform_info = {
            "test-runs-on": "linux-regular-runner",
            "family": "mock-fam",
            "fetch-gfx-targets": ["gfx0000"],
            "build_variants": [variant],
            "builds_on_trigger": ["presubmit", "postsubmit", "nightly"],
            "tests_on_trigger": ["presubmit", "postsubmit", "nightly"],
        }
        if sandbox != "absent":
            platform_info["test-runs-on-sandbox"] = sandbox
        with (
            patch(
                "configure_multi_arch_ci.get_all_families_for_trigger_types",
                return_value={"mock-fam": {"linux": platform_info}},
            ),
            patch(
                "configure_multi_arch_ci.get_cpu_test_runner",
                return_value="linux-cpu-runner",
            ),
        ):
            result = cm.expand_build_configs(
                ci_inputs=self._inputs(
                    event_name="pull_request", build_variant=variant
                ),
                git_context=cm.GitContext(),
                targets=targets or cm.TargetSelection(linux_families=["mock-fam"]),
                jobs=_jobs(build_pytorch=False, test_rocm_action=test_rocm_action),
            )
        return result.linux.per_family_info[0]

    def test_asan_variant_uses_sandbox_runner_when_configured(self):
        entry = self._expand_mock_family("asan-debug", sandbox="linux-sandbox-runner")
        self.assertEqual(entry["test-runs-on"], "linux-sandbox-runner")
        self.assertTrue(entry["tests_enabled"])

    def test_asan_variant_falls_back_to_regular_runner(self):
        """A blank ("") or absent sandbox runner uses the regular runner."""
        for sandbox in ["", "absent"]:
            with self.subTest(sandbox=sandbox):
                entry = self._expand_mock_family("asan-debug", sandbox=sandbox)
                self.assertEqual(entry["test-runs-on"], "linux-regular-runner")

    def test_non_asan_variant_ignores_sandbox_runner(self):
        entry = self._expand_mock_family("tsan", sandbox="linux-sandbox-runner")
        self.assertEqual(entry["test-runs-on"], "linux-regular-runner")

    def test_test_rocm_skip_disables_tests(self):
        entry = self._expand_mock_family(
            "asan-debug",
            test_rocm_action=cm.JobAction.SKIP,
            sandbox="linux-sandbox-runner",
        )
        self.assertEqual(entry["test-runs-on"], "")
        self.assertEqual(entry["test-runs-on-cpu"], "")
        self.assertFalse(entry["tests_enabled"])

    def test_test_rocm_skip_is_not_overridden_by_test_label(self):
        entry = self._expand_mock_family(
            "release",
            test_rocm_action=cm.JobAction.SKIP,
            targets=cm.TargetSelection(
                linux_families=["mock-fam"], linux_test_only_families=["mock-fam"]
            ),
        )
        self.assertEqual(entry["test-runs-on"], "")
        self.assertFalse(entry["tests_enabled"])


# ---------------------------------------------------------------------------
# Step 6: Format Outputs
# ---------------------------------------------------------------------------


class TestFormatSummary(unittest.TestCase):
    """Test summary formatting as a function of CI input and output objects."""

    def _inputs(self, **kwargs):
        defaults = dict(
            run_id="12345",
            event_name="push",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
        )
        defaults.update(kwargs)
        return cm.CIInputs(**defaults)

    def test_normal_summary(self):
        jobs = cm.JobDecisions(
            build_rocm=cm.BuildRocmDecision(action=cm.JobAction.RUN),
            test_rocm=cm.TestRocmDecision(action=cm.JobAction.RUN, test_type="full"),
            build_rocm_python=cm.JobGroupDecision(action=cm.JobAction.RUN),
            build_pytorch=cm.JobGroupDecision(action=cm.JobAction.RUN),
            test_pytorch=cm.JobGroupDecision(action=cm.JobAction.RUN),
            build_jax=cm.JobGroupDecision(action=cm.JobAction.SKIP),
        )
        outputs = cm.CIOutputs(is_ci_enabled=True, jobs=jobs)
        result = format_summary(self._inputs(), outputs)

        self.assertIsInstance(result, str)
        # Just check the header. The output is markdown for humans and asserting
        # on more exact formatting would create a change detector test.
        self.assertTrue(result.startswith("## Multi-Arch CI Configuration"))

    def test_skipped_summary(self):
        outputs = cm.CIOutputs.skipped()
        result = format_summary(self._inputs(), outputs)

        self.assertIsInstance(result, str)
        # Just check the header. The output is markdown for humans and asserting
        # on more exact formatting would create a change detector test.
        self.assertTrue(result.startswith("## Multi-Arch CI Configuration"))
        # The summary should also mention that CI was skipped with some
        # explanation for why.
        self.assertIn("skipped", result)

    def test_draft_skip_summary_points_at_opt_in_label(self):
        """A draft skip explains itself and names the opt-in label."""
        inputs = self._inputs(event_name="pull_request", is_draft_pr=True)
        result = format_summary(inputs, cm.CIOutputs.skipped_for_draft())

        self.assertIn("draft", result)
        self.assertIn("ci:run-on-draft", result)

    def test_passing_draft_skip_does_not_point_at_opt_in_label(self):
        """A draft that would skip once ready is not told to add the label.

        A docs-only draft skips with a passing summary; ci:run-on-draft would
        not make it build.
        """
        inputs = self._inputs(event_name="pull_request", is_draft_pr=True)
        result = format_summary(inputs, cm.CIOutputs.skipped())

        self.assertNotIn("ci:run-on-draft", result)

    def test_skip_summary_mentions_failing_check_only_when_it_fails(self):
        """The failing-summary note appears only when the summary will fail."""
        inputs = self._inputs(event_name="pull_request", is_draft_pr=True)
        failing = format_summary(inputs, cm.CIOutputs.skipped_for_draft())
        passing = format_summary(inputs, cm.CIOutputs.skipped())

        self.assertIn("fails", failing)
        self.assertNotIn("fails", passing)


class TestWriteOutputs(unittest.TestCase):
    """Test writing CI configuration to GitHub Actions output files."""

    def _write_outputs(self, outputs: cm.CIOutputs) -> tuple[str, str]:
        ci_inputs = cm.CIInputs(
            run_id="12345",
            event_name="push",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
        )

        # Redirect GitHub Actions outputs to temporary files so these unit tests
        # verify write_outputs() without modifying the live test job summary.
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            runner_temp = tmp_path / "runner_temp"
            runner_temp.mkdir()
            github_output = tmp_path / "github_output"
            step_summary = tmp_path / "step_summary.md"
            env = {
                "GITHUB_OUTPUT": os.fspath(github_output),
                "GITHUB_STEP_SUMMARY": os.fspath(step_summary),
                "RUNNER_TEMP": os.fspath(runner_temp),
            }

            with patch.dict(os.environ, env, clear=False):
                cm.write_outputs(ci_inputs, outputs)

            return (
                github_output.read_text(),
                step_summary.read_text(encoding="utf-8"),
            )

    def test_running_ci(self):
        outputs = cm.CIOutputs(
            is_ci_enabled=True,
            jobs=_jobs(test_type="full"),
        )
        github_output, step_summary = self._write_outputs(outputs)

        self.assertIn("enable_build_jobs=true", github_output)
        self.assertIn("test_type=full", github_output)
        self.assertTrue(step_summary.startswith("## Multi-Arch CI Configuration"))

    def test_skipped_ci(self):
        outputs = cm.CIOutputs.skipped()
        github_output, step_summary = self._write_outputs(outputs)

        # Some outputs should still be emitted even when CI is skipped, so other
        # workflow steps can use them.
        self.assertIn("enable_build_jobs=false", github_output)
        self.assertIn("summary_failure_reason=\n", github_output)
        self.assertTrue(step_summary.startswith("## Multi-Arch CI Configuration"))

    def test_draft_skip_writes_summary_failure_reason(self):
        """The reason reaches GITHUB_OUTPUT for setup_multi_arch.yml to export."""
        outputs = cm.CIOutputs.skipped_for_draft()
        github_output, _ = self._write_outputs(outputs)

        self.assertIn(
            f"summary_failure_reason={cm.DRAFT_SKIP_SUMMARY_FAILURE}\n", github_output
        )

    def test_platform_outputs_follow_selected_stages(self):
        """Linux-only stages must not launch Windows artifact consumers.

        Prebuilt stages count as work, but only inside the build allowlist.
        Exercise the full setup pipeline and the outputs used by workflow gates.
        """
        cases = [
            (["emulation"], "", False),
            (["emulation"], "emulation", False),
            (["emulation"], "compiler-runtime", False),
            (["compiler-runtime"], "", True),
            (["compiler-runtime"], "compiler-runtime", True),
            ([], "", True),
            ([], "all", True),
        ]
        for stages, prebuilt, expect_windows in cases:
            with (
                self.subTest(stages=stages, prebuilt=prebuilt),
                patch.dict(os.environ, {"STAGE_REUSE_MODE": "dry-run"}),
            ):
                inputs = cm.CIInputs(
                    run_id="12345",
                    event_name="pull_request",
                    commit_ref="feature",
                    base_ref="HEAD^",
                    build_variant="release",
                    linux_amdgpu_families=["gfx94x"],
                    windows_amdgpu_families=["gfx110x"],
                    build_stages=stages,
                    prebuilt_stages=prebuilt,
                    baseline_run_id="123" if prebuilt else "",
                    built_rocm_version="10.2.0.dev0+abcdef",
                )
                outputs = cm.configure(
                    inputs,
                    cm.GitContext.empty(),
                )
                github_output, _ = self._write_outputs(outputs)
                values = dict(line.split("=", 1) for line in github_output.splitlines())
                linux = json.loads(values["linux_build_config"])
                self.assertEqual(linux["dist_amdgpu_families"], "gfx94X-dcgpu")
                if expect_windows:
                    windows = json.loads(values["windows_build_config"])
                    self.assertEqual(windows["dist_amdgpu_families"], "gfx110X-all")
                    self.assertEqual(linux["windows_amdgpu_families"], "gfx110X-all")
                    if prebuilt:
                        self.assertIn("compiler-runtime", windows["prebuilt_stages"])
                        self.assertEqual(windows["baseline_run_id"], "123")
                else:
                    self.assertEqual(values["windows_build_config"], "")
                    self.assertEqual(linux["windows_amdgpu_families"], "")


# ---------------------------------------------------------------------------
# End-to-end: configure() pipeline
# ---------------------------------------------------------------------------


class TestConfigurePipeline(unittest.TestCase):
    """Test the full pipeline via configure()."""

    def setUp(self):
        cm._get_published_rocm_version.cache_clear()
        self.addCleanup(cm._get_published_rocm_version.cache_clear)

    def test_skipped_outputs(self):
        """CIOutputs.skipped produces empty, disabled outputs."""
        outputs = cm.CIOutputs.skipped()
        self.assertFalse(outputs.is_ci_enabled)
        self.assertIsNone(outputs.builds.linux)
        self.assertIsNone(outputs.builds.windows)
        self.assertIsNone(outputs.jobs)

    def test_pipeline_run_rocm_tests_false_disables_tests(self):
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="workflow_dispatch",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            built_rocm_version="10.2.0.dev0+abcdef",
            run_rocm_tests=False,
            build_pytorch=False,
            linux_amdgpu_families=["gfx94x"],
        )
        outputs = cm.configure(inputs, cm.GitContext())
        self.assertEqual(outputs.jobs.test_rocm.action, cm.JobAction.SKIP)
        self.assertEqual(outputs.builds.linux.per_family_info[0]["test-runs-on"], "")

    @patch("configure_multi_arch_ci.should_skip_ci")
    def test_pipeline_skips_when_gate_says_skip(self, mock_skip):
        """If should_skip_ci returns True, pipeline short-circuits."""
        mock_skip.return_value = True
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="workflow_dispatch",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        outputs = cm.configure(inputs, cm.GitContext())
        self.assertFalse(outputs.is_ci_enabled)
        self.assertIsNone(outputs.builds.linux)
        self.assertEqual(outputs.summary_failure_reason, "")

    def _pull_request_inputs(self, **kwargs) -> cm.CIInputs:
        defaults = dict(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
        )
        defaults.update(kwargs)
        return cm.CIInputs(**defaults)

    def test_draft_skip_sets_summary_failure_reason(self):
        """A draft skip asks the summary job to fail.

        Otherwise the run reports success after building and testing nothing,
        which satisfies a required check.
        """
        inputs = self._pull_request_inputs(is_draft_pr=True)
        outputs = cm.configure(inputs, cm.GitContext(changed_files=["CMakeLists.txt"]))
        self.assertFalse(outputs.is_ci_enabled)
        self.assertEqual(outputs.summary_failure_reason, cm.DRAFT_SKIP_SUMMARY_FAILURE)

    def test_draft_summary_failure_message_is_shell_safe(self):
        """Callers splice the message into single-quoted shell strings."""
        self.assertNotIn("'", cm.DRAFT_SKIP_SUMMARY_FAILURE)
        self.assertNotIn("\n", cm.DRAFT_SKIP_SUMMARY_FAILURE)

    def test_other_skips_leave_summary_passing(self):
        """Only the draft skip fails the summary; other skips still pass."""
        cases = {
            "ci:skip": self._pull_request_inputs(pr_labels=["ci:skip"]),
            "ci:skip on a draft": self._pull_request_inputs(
                is_draft_pr=True, pr_labels=["ci:skip"]
            ),
            "opt-out label": self._pull_request_inputs(
                pr_labels=["ci:no-host-asan"],
                pull_request_opt_out_label="ci:no-host-asan",
            ),
        }
        for name, inputs in cases.items():
            with self.subTest(name=name):
                outputs = cm.configure(
                    inputs, cm.GitContext(changed_files=["CMakeLists.txt"])
                )
                self.assertFalse(outputs.is_ci_enabled)
                self.assertEqual(outputs.summary_failure_reason, "")

    @patch("configure_multi_arch_ci.is_ci_run_required", return_value=False)
    def test_path_filter_skip_leaves_summary_passing(self, mock_filter):
        """A docs-only pull request skips with a passing summary, draft or not."""
        for is_draft_pr in (False, True):
            with self.subTest(is_draft_pr=is_draft_pr):
                inputs = self._pull_request_inputs(is_draft_pr=is_draft_pr)
                outputs = cm.configure(
                    inputs, cm.GitContext(changed_files=["README.md"])
                )
                self.assertFalse(outputs.is_ci_enabled)
                self.assertEqual(outputs.summary_failure_reason, "")

    def test_asan_draft_without_opt_in_label_leaves_summary_passing(self):
        """An ASAN run on a draft without ci:asan would skip once ready too.

        Failing it would put a red ASAN summary on every draft pull request
        for a run that is never expected to build.
        """
        inputs = self._pull_request_inputs(
            is_draft_pr=True,
            build_variant="asan",
            pull_request_opt_in_label="ci:asan",
        )
        outputs = cm.configure(inputs, cm.GitContext(changed_files=["CMakeLists.txt"]))
        self.assertFalse(outputs.is_ci_enabled)
        self.assertEqual(outputs.summary_failure_reason, "")

    def test_asan_draft_with_opt_in_label_fails_summary(self):
        """With ci:asan the ASAN run would build once ready, so the draft skip fails."""
        inputs = self._pull_request_inputs(
            is_draft_pr=True,
            build_variant="asan",
            pr_labels=["ci:asan"],
            pull_request_opt_in_label="ci:asan",
        )
        outputs = cm.configure(inputs, cm.GitContext(changed_files=["CMakeLists.txt"]))
        self.assertFalse(outputs.is_ci_enabled)
        self.assertEqual(outputs.summary_failure_reason, cm.DRAFT_SKIP_SUMMARY_FAILURE)

    def test_draft_with_run_on_draft_label_runs_without_summary_failure(self):
        """ci:run-on-draft runs CI on a draft, so nothing forces a failure."""
        inputs = self._pull_request_inputs(
            is_draft_pr=True,
            pr_labels=["ci:run-on-draft"],
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        outputs = cm.configure(inputs, cm.GitContext(changed_files=["CMakeLists.txt"]))
        self.assertTrue(outputs.is_ci_enabled)
        self.assertEqual(outputs.summary_failure_reason, "")

    @patch(
        "configure_multi_arch_ci.get_latest_python_package_version",
        return_value="10.2.0a20261015",
    )
    def test_pytorch_path_selects_pytorch_with_published_rocm_packages(self, lookup):
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            build_pytorch=True,
            build_jax=True,
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        outputs = cm.configure(
            inputs,
            cm.GitContext(
                changed_files=["external-builds/pytorch/skip_tests/generic.py"]
            ),
        )
        self.assertTrue(outputs.is_ci_enabled)
        for config in (outputs.builds.linux, outputs.builds.windows):
            self.assertIsNotNone(config)
            # Only build PyTorch, using packages from repo.amd.com.
            self.assertFalse(config.build_rocm)
            self.assertFalse(config.build_python_packages)
            self.assertFalse(config.build_native_windows)
            self.assertTrue(config.build_pytorch)
            self.assertFalse(config.build_jax)
            self.assertEqual(config.framework_rocm_version, "10.2.0a20261015")
            self.assertEqual(
                config.rocm_package_index_url,
                "https://nightly.repo.amd.com/rocm/whl-next/",
            )
            self.assertEqual(config.rocm_package_find_links_url, "")
        lookup.assert_called_once_with(
            "rocm", "https://nightly.repo.amd.com/rocm/whl-next/"
        )

    @patch(
        "configure_multi_arch_ci.get_latest_python_package_version",
        return_value="10.1.0",
    )
    def test_framework_labels_select_builds_without_rocm(self, lookup):
        # These are distinct graphs: either framework alone, or both together.
        for frameworks in (("pytorch",), ("jax",), ("pytorch", "jax")):
            with self.subTest(frameworks=frameworks):
                labels = ["ci:skip-rocm"] + [f"ci:build-{name}" for name in frameworks]
                inputs = _run_from_environ(
                    event_name="pull_request",
                    event_payload={
                        "pull_request": {
                            "labels": [{"name": label} for label in labels]
                        }
                    },
                    extra_env={"BUILD_PYTORCH": "false", "BUILD_JAX": "false"},
                )
                outputs = cm.configure(
                    inputs,
                    cm.GitContext(
                        changed_files=["external-builds/pytorch/build_prod_wheels.py"]
                    ),
                )
                self.assertTrue(outputs.is_ci_enabled)
                for platform in ("linux", "windows"):
                    config = getattr(outputs.builds, platform)
                    self.assertIsNotNone(config)
                    payload = config.to_dict()
                    self.assertFalse(payload["build_rocm"])
                    self.assertFalse(payload["build_python_packages"])
                    self.assertFalse(payload["build_native_linux"])
                    self.assertFalse(payload["build_native_windows"])
                    self.assertEqual(payload["build_pytorch"], "pytorch" in frameworks)
                    self.assertEqual(
                        payload["build_jax"],
                        "jax" in frameworks and platform == "linux",
                    )
                    self.assertEqual(payload["prebuilt_stages"], "")
                    self.assertEqual(payload["baseline_run_id"], "")
                    self.assertEqual(payload["rocm_package_find_links_url"], "")
                    expected_index = (
                        "https://nightly.repo.amd.com/rocm/whl-next/"
                        if payload["build_pytorch"] or payload["build_jax"]
                        else ""
                    )
                    self.assertEqual(payload["rocm_package_index_url"], expected_index)
                    self.assertEqual(
                        payload["framework_rocm_version"],
                        "10.1.0" if expected_index else "",
                    )
        lookup.assert_called_once_with(
            "rocm", "https://nightly.repo.amd.com/rocm/whl-next/"
        )

    def test_skip_rocm_does_not_fail_inactive_asan_workflow(self):
        inputs = _run_from_environ(
            event_name="pull_request",
            build_variant="asan",
            event_payload={"pull_request": {"labels": [{"name": "ci:skip-rocm"}]}},
        )
        outputs = cm.configure(
            inputs,
            cm.GitContext(changed_files=["CMakeLists.txt"]),
        )
        self.assertFalse(outputs.is_ci_enabled)

    def test_test_labels_thread_to_outputs(self):
        """test_labels on CIInputs pass through to CIOutputs."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            linux_test_labels=["test:rccl"],
            windows_test_labels=["test:rccl"],
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        outputs = cm.configure(inputs, cm.GitContext.empty())
        self.assertEqual(outputs.linux_test_labels, ["test:rccl"])
        self.assertEqual(outputs.windows_test_labels, ["test:rccl"])

    def test_no_test_labels_has_empty_outputs(self):
        """Without test labels, outputs are empty lists."""
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        outputs = cm.configure(inputs, cm.GitContext.empty())
        self.assertEqual(outputs.linux_test_labels, [])
        self.assertEqual(outputs.windows_test_labels, [])
        # No caller diff to narrow against, so downstream test selection covers
        # every project.
        self.assertEqual(outputs.changed_projects, [])

    def _configure_external_repo(self, *, external_changed_files, **input_overrides):
        """Run the pipeline for a caller repo.

        Stages the caller's repos-config.json where setup_multi_arch.yml
        sparse-checks it out, since the pipeline reads it from there.
        compute_auto_stage_reuse() is stubbed to a no-reuse result so the run
        stays off GitHub and artifact storage.
        """
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            built_rocm_version="10.2.0.dev0+abcdef",
            external_repo='{"repository":"ROCm/rocm-libraries","ref":"abc123"}',
            **input_overrides,
        )
        git_context = cm.GitContext.from_external_repo(
            "rocm-libraries", external_changed_files=external_changed_files
        )
        with tempfile.TemporaryDirectory() as directory:
            config = (
                Path(directory) / cm.EXTERNAL_REPO_CONFIG_DIR / cm.REPOS_CONFIG_PATH
            )
            config.parent.mkdir(parents=True)
            config.write_text(
                json.dumps(
                    {
                        "repositories": [
                            {
                                "category": "projects",
                                "name": name,
                                "url": f"ROCm/{name}",
                                "branch": "develop",
                            }
                            for name in ("rocblas", "hipblas")
                        ]
                    }
                ),
                encoding="utf-8",
            )
            cwd = os.getcwd()
            os.chdir(directory)
            try:
                with patch(
                    "configure_multi_arch_ci.compute_auto_stage_reuse",
                    return_value=_no_stage_reuse(),
                ):
                    return cm.configure(inputs, git_context)
            finally:
                os.chdir(cwd)

    def test_external_repo_diff_scopes_the_run_to_changed_projects(self):
        """The pipeline derives the scope itself, from the caller's diff and the
        subtree registry checked out beside it."""
        outputs = self._configure_external_repo(
            external_changed_files=["projects/rocblas/src/rocblas.cpp"],
        )
        self.assertEqual(outputs.changed_projects, ["projects/rocblas"])

    def test_explicit_changed_projects_pin_the_scope(self):
        """A caller that already knows its scope can still pass it in, and it
        wins over whatever the diff would have resolved to."""
        outputs = self._configure_external_repo(
            external_changed_files=["projects/rocblas/src/rocblas.cpp"],
            changed_projects=["projects/hipblas"],
        )
        self.assertEqual(outputs.changed_projects, ["projects/hipblas"])

    def test_unattributable_caller_changes_fall_back_to_the_monorepo(self):
        """A path belonging to no subtree cannot narrow the scope to projects.

        The run still belongs to the calling monorepo, so it reports that name
        rather than going empty. Empty means "test every project", which would
        include every component of a monorepo this run cannot reach.
        """
        outputs = self._configure_external_repo(
            external_changed_files=[
                "projects/rocblas/src/rocblas.cpp",
                "CMakeLists.txt",
            ],
        )
        self.assertEqual(outputs.changed_projects, ["rocm-libraries"])

    @patch("configure_multi_arch_ci.decide_jobs")
    def test_configure_propagates_auto_reuse_baseline_run_id(self, mock_decide_jobs):
        """When auto reuse applies, the selected baseline run id reaches BuildConfig."""
        mock_decide_jobs.return_value = cm.JobDecisions(
            build_rocm=cm.BuildRocmDecision(
                action=cm.JobAction.RUN,
                stage_decisions={
                    "compiler-runtime": cm.JobAction.PREBUILT,
                    "math-libs": cm.JobAction.RUN,
                },
                baseline_run_id="123",
            ),
            test_rocm=cm.TestRocmDecision(
                action=cm.JobAction.RUN,
                test_type="quick",
            ),
            build_rocm_python=cm.JobGroupDecision(action=cm.JobAction.RUN),
            build_pytorch=cm.JobGroupDecision(action=cm.JobAction.RUN),
            test_pytorch=cm.JobGroupDecision(action=cm.JobAction.RUN),
            build_jax=cm.JobGroupDecision(action=cm.JobAction.SKIP),
        )

        inputs = cm.CIInputs(
            run_id="12345",
            event_name="push",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            built_rocm_version="10.2.0.dev0+abcdef",
        )

        outputs = cm.configure(inputs, cm.GitContext.empty())

        self.assertIsNotNone(outputs.builds.linux)
        self.assertIsNotNone(outputs.builds.windows)

        self.assertEqual(outputs.builds.linux.baseline_run_id, "123")
        self.assertEqual(outputs.builds.windows.baseline_run_id, "123")
        self.assertIn("compiler-runtime", outputs.builds.linux.prebuilt_stages)
        self.assertIn("compiler-runtime", outputs.builds.windows.prebuilt_stages)

        linux_payload = outputs.builds.linux.to_dict()
        self.assertEqual(linux_payload["baseline_run_id"], "123")
        self.assertEqual(linux_payload["prebuilt_stages"], "compiler-runtime")

    def test_off_clears_reuse_from_platform_build_configs(self):
        inputs = cm.CIInputs(
            run_id="12345",
            event_name="push",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            prebuilt_stages="compiler-runtime,runtime-tests",
            baseline_run_id="12345",
            baseline_repository="ROCm/TheRock",
            built_rocm_version="10.2.0.dev0+abcdef",
        )

        with patch.dict(
            os.environ,
            {"STAGE_REUSE_MODE": "off"},
            clear=False,
        ):
            outputs = cm.configure(
                inputs,
                cm.GitContext.empty(),
            )

        self.assertIsNotNone(outputs.builds.linux)
        self.assertIsNotNone(outputs.builds.windows)

        for build_config in (
            outputs.builds.linux,
            outputs.builds.windows,
        ):
            self.assertEqual(build_config.prebuilt_stages, [])
            self.assertEqual(build_config.baseline_run_id, "")
            self.assertEqual(build_config.baseline_repository, "")

            payload = build_config.to_dict()
            self.assertEqual(payload["prebuilt_stages"], "")
            self.assertEqual(payload["baseline_run_id"], "")
            self.assertEqual(payload["baseline_repository"], "")


# ---------------------------------------------------------------------------
# Contract: BuildConfig fields match workflow YAML references
# ---------------------------------------------------------------------------


class TestBuildConfigWorkflowContract(unittest.TestCase):
    """Verify that workflow YAML references to fromJSON(inputs.build_config).FIELD
    only use fields that exist in BuildConfig.to_dict().

    If a workflow references a field that was renamed or removed in Python,
    this test fails — catching the mismatch before CI does a runtime fromJSON
    and gets null. Fields in Python but not referenced in YAML are fine
    (not every workflow uses every field).
    """

    @staticmethod
    def _extract_build_config_fields(workflow_path):
        """Extract field names referenced as fromJSON(inputs.build_config).X."""
        # We need the raw text, not parsed YAML, to find expression references.
        text = workflow_path.read_text()
        # Match fromJSON(inputs.build_config).FIELD_NAME
        pattern = r"fromJSON\(inputs\.build_config\)\.(\w+)"
        return set(re.findall(pattern, text))

    def _assert_yaml_fields_subset_of_python(self, workflow_path):
        yaml_fields = self._extract_build_config_fields(workflow_path)
        python_fields = {f.name for f in fields(cm.BuildConfig)}
        unknown = yaml_fields - python_fields
        self.assertEqual(
            unknown,
            set(),
            f"{workflow_path.name} references BuildConfig fields that don't "
            f"exist in Python: {unknown}. "
            f"Available fields: {sorted(python_fields)}",
        )

    def test_linux_workflow_uses_all_ci_fields(self):
        """Linux CI workflow should reference every BuildConfig field it consumes."""
        workflow_path = WORKFLOWS_DIR / "multi_arch_ci_linux.yml"
        yaml_fields = self._extract_build_config_fields(workflow_path)
        python_fields = {f.name for f in fields(cm.BuildConfig)}
        # build_native_windows is Windows-only, so Linux CI does not consume it.
        # build_runs_on_tarballs is used by release workflows, not Linux CI.
        unused_fields = {
            "build_native_windows",
            "build_runs_on_tarballs",
        }
        self.assertEqual(
            yaml_fields,
            python_fields - unused_fields,
            f"BuildConfig fields mismatch with {workflow_path.name}.\n"
            f"  In YAML but not Python: {yaml_fields - python_fields}\n"
            f"  In Python but not YAML: {python_fields - yaml_fields - unused_fields}",
        )

    def test_windows_workflow_uses_all_ci_fields(self):
        """Windows CI workflow should reference every BuildConfig field it consumes."""
        workflow_path = WORKFLOWS_DIR / "multi_arch_ci_windows.yml"
        yaml_fields = self._extract_build_config_fields(workflow_path)
        python_fields = {f.name for f in fields(cm.BuildConfig)}
        # build_native_linux is Linux-only. JAX builds are release-only and
        # Linux-only for now, so Windows CI workflows do not consume them.
        # WSL tests the Linux build, so wsl_per_family_info is Linux-only too.
        # Tarballs are release-only.
        unused_fields = {
            "build_native_linux",
            "build_jax",
            "jax_build_matrix",
            "wsl_per_family_info",
            "build_runs_on_tarballs",
            "build_runs_on_native_package",
        }
        self.assertEqual(
            yaml_fields,
            python_fields - unused_fields,
            f"BuildConfig fields mismatch with {workflow_path.name}.\n"
            f"  In YAML but not Python: {yaml_fields - python_fields}\n"
            f"  In Python but not YAML: {python_fields - yaml_fields - unused_fields}",
        )


class TestTriggerBasedTestFiltering(unittest.TestCase):
    """Tests for trigger-based build and test selection.

    Uses mock families to test builds_on_trigger and tests_on_trigger behavior,
    decoupling tests from production configuration. Also includes tests against
    real families for critical behavior verification.

    Key scenarios:
    - PR (presubmit): presubmit families build, presubmit tests run
    - PR + ci:run-all-archs: ALL families build AND test
    - PR + submodule changes: submodule_bump tests enabled
    - Push (postsubmit): presubmit+postsubmit families build/test
    - Schedule (nightly): ALL families build, nightly tests run
    - workflow_dispatch: ALL families build AND test (implicit on_demand)
    """

    # Mock families covering all trigger scenarios
    MOCK_FAMILIES = {
        "mock-primary": {
            "linux": {
                "test-runs-on": "linux-primary-runner",
                "family": "mock-primary",
                "fetch-gfx-targets": ["gfx0000"],
                "build_variants": ["release"],
                "builds_on_trigger": [
                    "presubmit",
                    "postsubmit",
                    "submodule_bump",
                    "nightly",
                ],
                "tests_on_trigger": [
                    "presubmit",
                    "postsubmit",
                    "submodule_bump",
                    "nightly",
                ],
            },
        },
        "mock-postsubmit-only": {
            "linux": {
                "test-runs-on": "linux-postsubmit-runner",
                "family": "mock-postsubmit-only",
                "fetch-gfx-targets": ["gfx0001"],
                "build_variants": ["release"],
                "builds_on_trigger": ["postsubmit", "submodule_bump", "nightly"],
                "tests_on_trigger": ["postsubmit", "nightly"],
            },
        },
        "mock-nightly-only": {
            "linux": {
                "test-runs-on": "linux-nightly-runner",
                "family": "mock-nightly-only",
                "fetch-gfx-targets": ["gfx0002"],
                "build_variants": ["release"],
                "builds_on_trigger": ["nightly"],
                "tests_on_trigger": ["nightly"],
            },
        },
        "mock-submodule-test": {
            "linux": {
                "test-runs-on": "linux-submodule-runner",
                "family": "mock-submodule-test",
                "fetch-gfx-targets": ["gfx0003"],
                "build_variants": ["release"],
                "builds_on_trigger": [
                    "presubmit",
                    "postsubmit",
                    "submodule_bump",
                    "nightly",
                ],
                "tests_on_trigger": ["submodule_bump"],
            },
        },
    }

    def _mock_get_all_families(self, trigger_types):
        """Return mock families filtered by builds_on_trigger."""
        if not trigger_types:
            return dict(self.MOCK_FAMILIES)
        trigger_set = set(trigger_types)
        return {
            name: config
            for name, config in self.MOCK_FAMILIES.items()
            if set(config["linux"].get("builds_on_trigger", [])) & trigger_set
        }

    def _find_family_info(self, outputs, family_name):
        """Helper to find family info in build outputs."""
        if outputs.builds.linux:
            for fi in outputs.builds.linux.per_family_info:
                if fi["amdgpu_family"] == family_name:
                    return fi
        return None

    def _get_built_families(self, outputs):
        """Get list of family names that were built."""
        if not outputs.builds.linux:
            return []
        return [f["amdgpu_family"] for f in outputs.builds.linux.per_family_info]

    def _get_tested_families(self, outputs):
        """Get list of family names that have tests enabled."""
        if not outputs.builds.linux:
            return []
        return [
            f["amdgpu_family"]
            for f in outputs.builds.linux.per_family_info
            if f.get("test-runs-on", "")
        ]

    # -------------------------------------------------------------------------
    # Table-driven tests for event scenarios
    # -------------------------------------------------------------------------

    def test_event_build_selection(self):
        """Verify build selection based on event type and builds_on_trigger."""
        test_cases = [
            (
                "pull_request",
                ["mock-primary", "mock-submodule-test"],
                ["mock-postsubmit-only", "mock-nightly-only"],
            ),
            (
                "push",
                ["mock-primary", "mock-postsubmit-only", "mock-submodule-test"],
                ["mock-nightly-only"],
            ),
        ]
        for event, expected_built, expected_not_built in test_cases:
            with self.subTest(event=event):
                with patch(
                    "configure_multi_arch_ci.get_all_families_for_trigger_types",
                    side_effect=self._mock_get_all_families,
                ):
                    ci_inputs = cm.CIInputs(
                        run_id="12345",
                        event_name=event,
                        commit_ref="feature" if event == "pull_request" else "main",
                        base_ref="main" if event == "pull_request" else "HEAD^",
                        build_variant="release",
                        built_rocm_version="10.2.0.dev0+abcdef",
                    )
                    outputs = cm.configure(
                        ci_inputs,
                        cm.GitContext.empty(),
                    )
                    built = self._get_built_families(outputs)
                    for f in expected_built:
                        self.assertIn(f, built, f"{f} should be built on {event}")
                    for f in expected_not_built:
                        self.assertNotIn(
                            f, built, f"{f} should not be built on {event}"
                        )

    def test_event_test_selection(self):
        """Verify test selection based on event type and tests_on_trigger."""
        test_cases = [
            (
                "pull_request",
                ["mock-primary"],
                ["mock-submodule-test", "mock-postsubmit-only"],
            ),
            ("push", ["mock-primary", "mock-postsubmit-only"], ["mock-submodule-test"]),
            (
                "schedule",
                ["mock-primary", "mock-postsubmit-only", "mock-nightly-only"],
                ["mock-submodule-test"],
            ),
        ]
        for event, expected_tested, expected_not_tested in test_cases:
            with self.subTest(event=event):
                with patch(
                    "configure_multi_arch_ci.get_all_families_for_trigger_types",
                    side_effect=self._mock_get_all_families,
                ):
                    ci_inputs = cm.CIInputs(
                        run_id="12345",
                        event_name=event,
                        commit_ref="feature" if event == "pull_request" else "main",
                        base_ref=(
                            "main"
                            if event == "pull_request"
                            else ("HEAD^" if event == "push" else None)
                        ),
                        build_variant="release",
                        built_rocm_version="10.2.0.dev0+abcdef",
                    )
                    outputs = cm.configure(
                        ci_inputs,
                        cm.GitContext.empty(),
                    )
                    tested = self._get_tested_families(outputs)
                    for f in expected_tested:
                        self.assertIn(f, tested, f"{f} should be tested on {event}")
                    for f in expected_not_tested:
                        self.assertNotIn(
                            f, tested, f"{f} should not be tested on {event}"
                        )

    def test_pr_with_ci_run_all_archs_builds_and_tests_all(self):
        """ci:run-all-archs builds AND tests ALL families with test runners."""
        with patch(
            "configure_multi_arch_ci.get_all_families_for_trigger_types",
            side_effect=self._mock_get_all_families,
        ):
            ci_inputs = cm.CIInputs(
                run_id="12345",
                event_name="pull_request",
                commit_ref="feature",
                base_ref="main",
                build_variant="release",
                pr_labels=["ci:run-all-archs"],
                built_rocm_version="10.2.0.dev0+abcdef",
            )
            outputs = cm.configure(
                ci_inputs,
                cm.GitContext.empty(),
            )
            built = self._get_built_families(outputs)
            tested = self._get_tested_families(outputs)

            # All families should be built
            for f in [
                "mock-primary",
                "mock-postsubmit-only",
                "mock-nightly-only",
                "mock-submodule-test",
            ]:
                self.assertIn(f, built, f"{f} should be built with ci:run-all-archs")
            # All families with test runners should also be tested
            for f in [
                "mock-primary",
                "mock-nightly-only",
                "mock-postsubmit-only",
                "mock-submodule-test",
            ]:
                self.assertIn(f, tested, f"{f} should be tested with ci:run-all-archs")

    def test_submodule_changes_enable_submodule_tests(self):
        """Submodule changes activate submodule_bump trigger for tests."""
        with patch(
            "configure_multi_arch_ci.get_all_families_for_trigger_types",
            side_effect=self._mock_get_all_families,
        ):
            ci_inputs = cm.CIInputs(
                run_id="12345",
                event_name="pull_request",
                commit_ref="feature",
                base_ref="main",
                build_variant="release",
                built_rocm_version="10.2.0.dev0+abcdef",
            )
            git_context = cm.GitContext(
                changed_files=["some-submodule"],
                submodule_paths=["some-submodule"],
            )
            outputs = cm.configure(ci_inputs, git_context)
            tested = self._get_tested_families(outputs)

            self.assertIn("mock-primary", tested)
            self.assertIn("mock-submodule-test", tested)

    def test_workflow_dispatch_builds_and_tests_all(self):
        """workflow_dispatch builds and tests ALL families (implicit on_demand)."""
        with patch(
            "configure_multi_arch_ci.get_all_families_for_trigger_types",
            side_effect=self._mock_get_all_families,
        ):
            ci_inputs = cm.CIInputs(
                run_id="12345",
                event_name="workflow_dispatch",
                commit_ref="main",
                base_ref=None,
                build_variant="release",
                linux_amdgpu_families=["all"],
                built_rocm_version="10.2.0.dev0+abcdef",
            )
            outputs = cm.configure(
                ci_inputs,
                cm.GitContext.empty(),
            )
            built = self._get_built_families(outputs)
            tested = self._get_tested_families(outputs)

            for f in self.MOCK_FAMILIES:
                self.assertIn(f, built, f"{f} should be built on workflow_dispatch")
                self.assertIn(f, tested, f"{f} should be tested on workflow_dispatch")

    def test_workflow_dispatch_specific_family(self):
        """workflow_dispatch with specific family selection."""
        with patch(
            "configure_multi_arch_ci.get_all_families_for_trigger_types",
            side_effect=self._mock_get_all_families,
        ):
            ci_inputs = cm.CIInputs(
                run_id="12345",
                event_name="workflow_dispatch",
                commit_ref="main",
                base_ref=None,
                build_variant="release",
                linux_amdgpu_families=["mock-nightly-only"],
                built_rocm_version="10.2.0.dev0+abcdef",
            )
            outputs = cm.configure(
                ci_inputs,
                cm.GitContext.empty(),
            )

            self.assertEqual(self._get_built_families(outputs), ["mock-nightly-only"])
            self.assertEqual(self._get_tested_families(outputs), ["mock-nightly-only"])

    # -------------------------------------------------------------------------
    # Real family tests for critical behavior
    # -------------------------------------------------------------------------

    def test_real_families_trigger_gating(self):
        """Verify trigger-based test gating for real families."""
        test_cases = [
            # (name, family_name, event, has_submodule, expect_tests)
            # gfx125x tests only on nightly, not on submodule_bump
            ("gfx125x_pr_no_submodule", "gfx125X-dcgpu", "pull_request", False, False),
            ("gfx125x_pr_with_submodule", "gfx125X-dcgpu", "pull_request", True, False),
            ("gfx950_push_no_submodule", "gfx950-dcgpu", "push", False, False),
            ("gfx950_push_with_submodule", "gfx950-dcgpu", "push", True, True),
            (
                "gfx94x_pr",
                "gfx94X-dcgpu",
                "pull_request",
                False,
                True,
            ),  # presubmit enabled
            (
                "gfx950_workflow_dispatch",
                "gfx950-dcgpu",
                "workflow_dispatch",
                False,
                True,
            ),
        ]

        for name, family_name, event, has_submodule, expect_tests in test_cases:
            with self.subTest(name):
                extra_inputs = {}
                if event == "workflow_dispatch":
                    extra_inputs["linux_amdgpu_families"] = ["gfx950"]
                elif "gfx125x" in name.lower():
                    extra_inputs["linux_amdgpu_families"] = ["gfx125x"]

                git_context = cm.GitContext.empty()
                if has_submodule:
                    git_context = cm.GitContext(
                        changed_files=["some-submodule"],
                        submodule_paths=["some-submodule"],
                    )

                ci_inputs = cm.CIInputs(
                    run_id="12345",
                    event_name=event,
                    commit_ref="feature" if event == "pull_request" else "main",
                    base_ref=(
                        None
                        if event == "workflow_dispatch"
                        else ("main" if event == "pull_request" else "HEAD^")
                    ),
                    build_variant="release",
                    **extra_inputs,
                    built_rocm_version="10.2.0.dev0+abcdef",
                )
                outputs = cm.configure(ci_inputs, git_context)
                family_info = self._find_family_info(outputs, family_name)

                self.assertIsNotNone(family_info, f"Family {family_name} not found")
                if expect_tests:
                    self.assertNotEqual(
                        family_info["test-runs-on"], "", f"Expected tests for {name}"
                    )
                else:
                    self.assertEqual(
                        family_info["test-runs-on"], "", f"Expected no tests for {name}"
                    )

    def test_multi_gpu_runners_gated_when_tests_disabled(self):
        """Multi-GPU runners excluded when tests are trigger-gated."""
        # gfx950 tests only on submodule_bump; PR without submodule should gate both
        ci_inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="main",
            build_variant="release",
            linux_amdgpu_families=["gfx950"],
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        outputs = cm.configure(ci_inputs, cm.GitContext.empty())
        family_info = self._find_family_info(outputs, "gfx950-dcgpu")

        self.assertEqual(family_info["test-runs-on"], "")
        self.assertNotIn("test-runs-on-multi-gpu", family_info)
        self.assertNotIn("test-runs-on-multi-gpu-labels", family_info)

        # With submodule change, multi-GPU info should be present
        git_ctx = cm.GitContext(changed_files=["sub"], submodule_paths=["sub"])
        outputs_enabled = cm.configure(ci_inputs, git_ctx)
        family_enabled = self._find_family_info(outputs_enabled, "gfx950-dcgpu")

        self.assertNotEqual(family_enabled["test-runs-on"], "")
        self.assertIn("test-runs-on-multi-gpu", family_enabled)

    def test_test_type_for_family_override(self):
        """test_type_for_family pins the family's tier despite global full."""
        # gfx125x only tests on nightly, so use schedule event
        ci_inputs = cm.CIInputs(
            run_id="12345",
            event_name="schedule",
            commit_ref="main",
            base_ref=None,
            build_variant="release",
            linux_amdgpu_families=["gfx125x"],
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        git_context = cm.GitContext.empty()
        outputs = cm.configure(ci_inputs, git_context)
        family_info = self._find_family_info(outputs, "gfx125X-dcgpu")

        self.assertIsNotNone(family_info)
        self.assertNotEqual(family_info["test-runs-on"], "")
        self.assertEqual(family_info.get("test_type"), "standard")


# ---------------------------------------------------------------------------
# Trigger helper functions
# ---------------------------------------------------------------------------


class TestTriggerHelpers(unittest.TestCase):
    """Unit tests for _get_current_triggers and _should_run_tests_for_family."""

    def test_get_current_triggers_by_event(self):
        """Verify trigger mapping for each event type."""
        test_cases = [
            ("pull_request", "feature", "main", {"presubmit"}),
            ("push", "main", "HEAD^", {"postsubmit"}),
            ("schedule", "main", None, {"nightly"}),
            ("workflow_dispatch", "main", None, set()),  # handled separately
        ]
        for event, ref, base_ref, expected in test_cases:
            with self.subTest(event=event):
                ci_inputs = cm.CIInputs(
                    run_id="12345",
                    event_name=event,
                    commit_ref=ref,
                    base_ref=base_ref,
                    build_variant="release",
                )
                triggers = cm._get_current_triggers(ci_inputs, cm.GitContext.empty())
                self.assertEqual(triggers, expected)

    def test_get_current_triggers_with_submodule_changes(self):
        """Submodule changes add submodule_bump trigger."""
        ci_inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="main",
            build_variant="release",
        )
        git_context = cm.GitContext(
            changed_files=["some-submodule"],
            submodule_paths=["some-submodule"],
        )
        triggers = cm._get_current_triggers(ci_inputs, git_context)
        self.assertEqual(triggers, {"presubmit", "submodule_bump"})

    def test_get_current_triggers_external_repo_no_submodule_bump(self):
        """submodule_bump only applies to TheRock, not external repos."""
        for event, expected in [
            ("pull_request", {"presubmit"}),
            ("push", {"postsubmit"}),
        ]:
            with self.subTest(event=event):
                ci_inputs = cm.CIInputs(
                    run_id="12345",
                    event_name=event,
                    commit_ref="main",
                    base_ref="HEAD^",
                    build_variant="release",
                    external_repo='{"repository":"ROCm/rocm-libraries","ref":"main"}',
                )
                git_context = cm.GitContext.from_external_repo("rocm-libraries")
                triggers = cm._get_current_triggers(ci_inputs, git_context)
                self.assertEqual(triggers, expected)

    def test_should_run_tests_trigger_matching(self):
        """Verify test gating based on trigger match."""
        test_cases = [
            # (tests_on_trigger, event, expected_run)
            (["presubmit", "postsubmit"], "pull_request", True),
            (["nightly"], "pull_request", False),
            ([], "pull_request", False),
            ([], "workflow_dispatch", True),  # workflow_dispatch bypasses
        ]
        for tests_on_trigger, event, expected_run in test_cases:
            with self.subTest(triggers=tests_on_trigger, event=event):
                ci_inputs = cm.CIInputs(
                    run_id="12345",
                    event_name=event,
                    commit_ref="feature" if event == "pull_request" else "main",
                    base_ref="main" if event == "pull_request" else None,
                    build_variant="release",
                )
                should_run, _ = cm._should_run_tests_for_family(
                    {"tests_on_trigger": tests_on_trigger},
                    ci_inputs,
                    cm.GitContext.empty(),
                )
                self.assertEqual(should_run, expected_run)

    def test_should_run_tests_ci_run_all_archs_bypasses_trigger(self):
        """ci:run-all-archs label bypasses trigger-based test gating."""
        ci_inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="main",
            build_variant="release",
            pr_labels=["ci:run-all-archs"],
        )
        for triggers in [["nightly"], [], ["submodule_bump"]]:
            with self.subTest(tests_on_trigger=triggers):
                should_run, reason = cm._should_run_tests_for_family(
                    {"tests_on_trigger": triggers},
                    ci_inputs,
                    cm.GitContext.empty(),
                )
                self.assertTrue(should_run)
                self.assertIn("ci:run-all-archs", reason)

    def test_should_run_tests_ci_run_all_archs_excludes_gfx125x(self):
        """ci:run-all-archs skips tests for gfx125X-dcgpu (ROCm/rocm-systems#11374)."""
        ci_inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="main",
            build_variant="release",
            pr_labels=["ci:run-all-archs"],
        )
        should_run, reason = cm._should_run_tests_for_family(
            {"tests_on_trigger": ["nightly"], "family": "gfx125X-dcgpu"},
            ci_inputs,
            cm.GitContext.empty(),
        )
        self.assertFalse(should_run)
        self.assertIn("gfx125X-dcgpu", reason)

    def test_should_run_tests_ci_run_all_archs_excludes_gfx117x(self):
        """ci:run-all-archs skips tests for gfx117X-all."""
        ci_inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="main",
            build_variant="release",
            pr_labels=["ci:run-all-archs"],
        )
        should_run, reason = cm._should_run_tests_for_family(
            {"tests_on_trigger": ["nightly"], "family": "gfx117X-all"},
            ci_inputs,
            cm.GitContext.empty(),
        )
        self.assertFalse(should_run)
        self.assertIn("gfx117X-all", reason)

    def test_should_run_tests_ci_run_all_archs_excludes_gfx1103(self):
        """ci:run-all-archs (added to bump PRs) skips tests for nightly-only gfx1103."""
        ci_inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="main",
            build_variant="release",
            pr_labels=["ci:run-all-archs"],
        )
        should_run, reason = cm._should_run_tests_for_family(
            {"tests_on_trigger": ["nightly"], "family": "gfx1103"},
            ci_inputs,
            cm.GitContext.empty(),
        )
        self.assertFalse(should_run)
        self.assertIn("gfx1103", reason)

    def test_gfx_specific_label_bypasses_run_all_archs_exclusion(self):
        """ci:gfx* labels run tests even for families excluded from ci:run-all-archs.

        Families in _RUN_ALL_ARCHS_TEST_EXCLUDE (gfx125X-dcgpu, gfx117X-all) have
        tests skipped under ci:run-all-archs, but a gfx-specific label like
        ci:gfx125X-dcgpu adds the family to test_only_families, which bypasses
        _should_run_tests_for_family entirely (line 1716 guard).

        This test verifies the end-to-end configure() path for gfx125x (which
        has test runners configured). gfx117x has no test-runs-on so it is
        verified at the _should_run_tests_for_family unit level above.
        """
        ci_inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="main",
            build_variant="release",
            pr_labels=["ci:gfx125X-dcgpu"],
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        outputs = cm.configure(ci_inputs, cm.GitContext.empty())
        # _find_family_info is on TestRealFamilyMatrix; inline the lookup here.
        family_info = None
        if outputs.builds.linux:
            for fi in outputs.builds.linux.per_family_info:
                if fi["amdgpu_family"] == "gfx125X-dcgpu":
                    family_info = fi
                    break

        self.assertIsNotNone(family_info, "gfx125X-dcgpu should be built")
        self.assertNotEqual(
            family_info["test-runs-on"],
            "",
            "ci:gfx125X-dcgpu label should enable tests despite exclusion set",
        )


# ---------------------------------------------------------------------------
# Multi-label runner selection
# ---------------------------------------------------------------------------


class TestMultiLabelRunnerSelection(unittest.TestCase):
    """Test count-based random selection of multi-label runner configurations.

    These tests validate local amdgpu_family_matrix.py definitions.
    CI_CONFIG_PATH is cleared to ensure external config is not loaded.
    """

    def setUp(self):
        self._orig_env = os.environ.copy()
        # Ensure tests use local fallback, not external config
        if "CI_CONFIG_PATH" in os.environ:
            del os.environ["CI_CONFIG_PATH"]

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._orig_env)

    def test_gfx94x_has_multi_label_config(self):
        """Verify gfx94x has the multi-label configuration."""
        from amdgpu_family_matrix import get_all_families_for_trigger_types

        all_families = get_all_families_for_trigger_types(["presubmit"])
        self.assertIn("gfx94x", all_families)

        gfx94x_linux = all_families["gfx94x"].get("linux", {})
        self.assertIn("test-runs-on", gfx94x_linux)
        self.assertIn("test-runs-on-labels", gfx94x_linux)
        self.assertIn("test-runs-on-multi-gpu-labels", gfx94x_linux)

        # Verify we have 2 labels for 1-gpu
        labels = gfx94x_linux["test-runs-on-labels"]
        self.assertEqual(len(labels), 2)

        # Verify label names
        label_names = [l["label"] for l in labels]
        self.assertIn("linux-gfx942-1gpu-ccs-ossci-rocm", label_names)
        self.assertIn("linux-gfx942-1gpu-ccs-csp-ossci-rocm", label_names)

        # Verify counts are positive integers
        for label_config in labels:
            self.assertIn("count", label_config)
            self.assertGreater(label_config["count"], 0)

    def test_gfx94x_multi_gpu_has_label_config(self):
        """Verify gfx94x has the multi-gpu label configuration."""
        from amdgpu_family_matrix import get_all_families_for_trigger_types

        all_families = get_all_families_for_trigger_types(["presubmit"])
        gfx94x_linux = all_families["gfx94x"].get("linux", {})

        # Verify we have 1 label for 8-gpu
        labels = gfx94x_linux["test-runs-on-multi-gpu-labels"]
        self.assertEqual(len(labels), 1)

        # Verify label names
        label_names = [l["label"] for l in labels]
        self.assertIn("linux-gfx942-8gpu-ossci-rocm", label_names)

        # Verify counts are positive integers
        for label_config in labels:
            self.assertIn("count", label_config)
            self.assertGreater(label_config["count"], 0)

    def test_expand_build_configs_uses_default_runner(self):
        """expand_build_configs uses the default test-runs-on label.

        Note: Per-component count-based runner selection is handled in
        fetch_test_configurations.py, not in expand_build_configs.
        """
        ci_inputs = cm.CIInputs(
            run_id="12345",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^",
            build_variant="release",
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        targets = cm.TargetSelection(linux_families=["gfx94x"])

        builds = cm.expand_build_configs(
            ci_inputs=ci_inputs,
            git_context=cm.GitContext(),
            targets=targets,
            jobs=_jobs(),
        )

        self.assertIsNotNone(builds.linux)
        gfx94x_info = builds.linux.per_family_info[0]
        # Should use the default test-runs-on label (ccs-csp)
        self.assertEqual(
            gfx94x_info["test-runs-on"], "linux-gfx942-1gpu-ccs-csp-ossci-rocm"
        )

    def test_families_without_multi_label_use_primary_only(self):
        """Families without multi-label config should only use primary label."""
        ci_inputs = cm.CIInputs(
            run_id="12345",
            event_name="schedule",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        # gfx103x doesn't have multi-label config
        targets = cm.TargetSelection(linux_families=["gfx103x"])

        # Run multiple times to ensure consistency
        for _ in range(10):
            builds = cm.expand_build_configs(
                ci_inputs=ci_inputs,
                git_context=cm.GitContext(),
                targets=targets,
                jobs=_jobs(test_type="full"),
            )
            if builds.linux and builds.linux.per_family_info:
                gfx103x_info = builds.linux.per_family_info[0]
                # Should always use the primary label
                self.assertEqual(gfx103x_info["test-runs-on"], "linux-gfx1030-gpu-rocm")


# ---------------------------------------------------------------------------
class TestCpuTestOnlyLabel(unittest.TestCase):
    """ci:cpu-test-only label: disable GPU tests, keep CPU-only tests."""

    def _expand(self, pr_labels=None, platform="linux", family="gfx94x"):
        ci_inputs = cm.CIInputs(
            run_id="1",
            event_name="pull_request",
            commit_ref="feature",
            base_ref="HEAD^1",
            build_variant="release",
            pr_labels=pr_labels or [],
            built_rocm_version="10.2.0.dev0+abcdef",
        )
        result = cm.expand_build_configs(
            ci_inputs=ci_inputs,
            git_context=cm.GitContext(),
            targets=cm.TargetSelection(**{f"{platform}_families": [family]}),
            jobs=_jobs(),
        )
        return getattr(result, platform).per_family_info[0]

    def test_label_disables_gpu_keeps_cpu(self):
        """Label disables GPU tests but keeps CPU runner and tests_enabled."""
        entry = self._expand(pr_labels=["ci:cpu-test-only"])
        self.assertEqual(entry["test-runs-on"], "")
        self.assertNotEqual(entry["test-runs-on-cpu"], "")
        self.assertTrue(entry["tests_enabled"])

    def test_without_label_gpu_tests_run(self):
        """Without label, GPU tests run normally."""
        self.assertNotEqual(self._expand()["test-runs-on"], "")

    def test_works_on_windows(self):
        """Label works on Windows."""
        entry = self._expand(["ci:cpu-test-only"], platform="windows", family="gfx110x")
        self.assertEqual(entry["test-runs-on"], "")

    def test_label_disables_multi_gpu(self):
        """Label disables every multi-GPU pool, not just the default one."""
        entry = self._expand(pr_labels=["ci:cpu-test-only"])
        for key in MULTI_GPU_RUNNER_KEYS:
            self.assertNotIn(key, entry)

    def test_without_label_multi_gpu_present(self):
        """Each pool reaches the test matrix with the label the family declares.

        Forwarding the wrong key would send a job to another pool's hardware, so
        assert the values rather than just that the keys exist. Every pool is
        optional (e.g. gfx94x declares no ASan sandbox pool), so only the keys
        the family actually declares are checked.
        """
        entry = self._expand()
        declared = get_all_families_for_trigger_types([])["gfx94x"]["linux"]
        forwarded = [key for key in MULTI_GPU_RUNNER_KEYS if key in declared]
        # Guard against the loop below going empty and passing vacuously.
        self.assertIn("test-runs-on-2gpu", forwarded)
        for key in forwarded:
            self.assertEqual(entry[key], declared[key], f"{key} forwarded wrong")
        # The pools must be distinct, otherwise the split buys nothing.
        self.assertNotEqual(entry["test-runs-on-2gpu"], entry["test-runs-on-multi-gpu"])
        self.assertNotEqual(entry["test-runs-on-4gpu"], entry["test-runs-on-multi-gpu"])


if __name__ == "__main__":
    unittest.main()
