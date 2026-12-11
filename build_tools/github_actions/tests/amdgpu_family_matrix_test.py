#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for data invariants in amdgpu_family_matrix.py."""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

# Clear CI_CONFIG_PATH before importing to ensure tests use local definitions only.
# This prevents external config from affecting test results.
if "CI_CONFIG_PATH" in os.environ:
    del os.environ["CI_CONFIG_PATH"]

import amdgpu_family_matrix
from amdgpu_family_matrix import (
    VALID_DISABLED_FRAMEWORK_TESTS,
    VALID_TRIGGERS,
    get_all_families_for_trigger_types,
    get_build_runner_labels,
    get_wsl_test_runner,
    is_framework_test_disabled_for_family,
    load_external_runner_config,
    select_build_runner,
)


def _get_all_families_local_only():
    """Get all families using only local definitions (no external config)."""
    # Ensure CI_CONFIG_PATH is not set so we use local definitions
    orig_env = os.environ.get("CI_CONFIG_PATH")
    if "CI_CONFIG_PATH" in os.environ:
        del os.environ["CI_CONFIG_PATH"]
    try:
        return get_all_families_for_trigger_types(
            ["presubmit", "postsubmit", "nightly"]
        )
    finally:
        if orig_env is not None:
            os.environ["CI_CONFIG_PATH"] = orig_env


# Load families using local definitions only for invariant tests
ALL_FAMILIES = _get_all_families_local_only()


class TestFamilyMatrixInvariants(unittest.TestCase):
    """Validate structural invariants on the family matrix data."""

    def test_no_duplicate_family_names_per_platform(self):
        """Each (platform, family) pair must be unique across target names.

        Two target names mapping to the same amdgpu_family on the same
        platform would cause silent data loss in matrix expansion.
        """
        for platform in ("linux", "windows"):
            seen: dict[str, str] = {}  # family → target_name
            for target_name, entry in ALL_FAMILIES.items():
                if platform not in entry:
                    continue
                family = entry[platform]["family"]
                if family in seen:
                    self.fail(
                        f"Duplicate family {family!r} on {platform}: "
                        f"target {target_name!r} and {seen[family]!r}"
                    )
                seen[family] = target_name

    def test_required_fields_present(self):
        """Every platform entry must have the required fields."""
        required = {
            "family",
            "fetch-gfx-targets",
            "test-runs-on",
            "build_variants",
            "builds_on_trigger",
            "tests_on_trigger",
        }
        for target_name, entry in ALL_FAMILIES.items():
            for platform in ("linux", "windows"):
                if platform not in entry:
                    continue
                platform_info = entry[platform]
                missing = required - platform_info.keys()
                if missing:
                    self.fail(
                        f"{target_name}/{platform} missing required fields: {missing}"
                    )

    def test_build_variants_non_empty(self):
        """Every platform entry must list at least one build variant."""
        for target_name, entry in ALL_FAMILIES.items():
            for platform in ("linux", "windows"):
                if platform not in entry:
                    continue
                variants = entry[platform].get("build_variants", [])
                if not variants:
                    self.fail(f"{target_name}/{platform} has empty build_variants")

    def test_build_variants_are_defined_for_platform(self):
        """Every listed build variant must have an all_build_variants entry."""
        for target_name, entry in ALL_FAMILIES.items():
            for platform in ("linux", "windows"):
                if platform not in entry:
                    continue
                defined = amdgpu_family_matrix.all_build_variants.get(platform, {})
                for variant in entry[platform]["build_variants"]:
                    self.assertIn(
                        variant, defined, f"{target_name}/{platform}: {variant}"
                    )

    def test_build_variant_presets_exist(self):
        """Every build variant's CMake preset must exist in CMakePresets.json."""
        presets_path = Path(__file__).parents[3] / "CMakePresets.json"
        presets = json.loads(presets_path.read_text())
        preset_names = {p["name"] for p in presets["configurePresets"]}
        for platform, variants in amdgpu_family_matrix.all_build_variants.items():
            for name, config in variants.items():
                preset = config["build_variant_cmake_preset"]
                if preset:
                    self.assertIn(preset, preset_names, f"{platform}/{name}")

    def test_builds_on_trigger_non_empty(self):
        """Every platform entry must list at least one build trigger."""
        for target_name, entry in ALL_FAMILIES.items():
            for platform in ("linux", "windows"):
                if platform not in entry:
                    continue
                triggers = entry[platform].get("builds_on_trigger", [])
                if not triggers:
                    self.fail(f"{target_name}/{platform} has empty builds_on_trigger")

    def test_trigger_values_are_valid(self):
        """builds_on_trigger and tests_on_trigger must contain only valid trigger names."""
        for target_name, entry in ALL_FAMILIES.items():
            for platform in ("linux", "windows"):
                if platform not in entry:
                    continue
                platform_info = entry[platform]

                build_triggers = set(platform_info.get("builds_on_trigger", []))
                invalid_build = build_triggers - VALID_TRIGGERS
                if invalid_build:
                    self.fail(
                        f"{target_name}/{platform} has invalid builds_on_trigger: "
                        f"{invalid_build}. Valid: {VALID_TRIGGERS}"
                    )

                test_triggers = set(platform_info.get("tests_on_trigger", []))
                invalid_test = test_triggers - VALID_TRIGGERS
                if invalid_test:
                    self.fail(
                        f"{target_name}/{platform} has invalid tests_on_trigger: "
                        f"{invalid_test}. Valid: {VALID_TRIGGERS}"
                    )

    def test_tests_on_trigger_subset_of_builds(self):
        """tests_on_trigger should be a subset of builds_on_trigger.

        It doesn't make sense to run tests on triggers where we don't build.
        """
        for target_name, entry in ALL_FAMILIES.items():
            for platform in ("linux", "windows"):
                if platform not in entry:
                    continue
                platform_info = entry[platform]
                build_triggers = set(platform_info.get("builds_on_trigger", []))
                test_triggers = set(platform_info.get("tests_on_trigger", []))

                # tests_on_trigger should be subset of builds_on_trigger
                extra_test_triggers = test_triggers - build_triggers
                if extra_test_triggers:
                    self.fail(
                        f"{target_name}/{platform} has tests_on_trigger values not in "
                        f"builds_on_trigger: {extra_test_triggers}"
                    )


class TestTriggerFiltering(unittest.TestCase):
    """Tests for trigger-based family filtering."""

    def test_presubmit_returns_presubmit_families(self):
        """get_all_families_for_trigger_types(['presubmit']) returns presubmit families."""
        result = get_all_families_for_trigger_types(["presubmit"])
        # gfx94x has presubmit in builds_on_trigger
        self.assertIn("gfx94x", result)
        # gfx900 only has nightly/on_demand in builds_on_trigger
        self.assertNotIn("gfx900", result)

    def test_nightly_returns_all_families(self):
        """get_all_families_for_trigger_types(['nightly']) includes nightly-only families."""
        result = get_all_families_for_trigger_types(["nightly"])
        # gfx900 has nightly in builds_on_trigger
        self.assertIn("gfx900", result)
        # gfx94x also builds on nightly
        self.assertIn("gfx94x", result)

    def test_postsubmit_returns_postsubmit_families(self):
        """get_all_families_for_trigger_types(['postsubmit']) returns postsubmit families."""
        result = get_all_families_for_trigger_types(["postsubmit"])
        # gfx950 builds on postsubmit
        self.assertIn("gfx950", result)
        # gfx900 only builds on nightly
        self.assertNotIn("gfx900", result)

    def test_multiple_triggers_union(self):
        """Multiple trigger types return union of matching families."""
        presubmit_only = get_all_families_for_trigger_types(["presubmit"])
        nightly_only = get_all_families_for_trigger_types(["nightly"])
        combined = get_all_families_for_trigger_types(["presubmit", "nightly"])

        # Combined should include families from both
        self.assertEqual(
            set(combined.keys()),
            set(presubmit_only.keys()) | set(nightly_only.keys()),
        )

    def test_empty_trigger_list_returns_all_families(self):
        """Empty trigger list returns ALL families (workflow_dispatch case)."""
        all_families = get_all_families_for_trigger_types([])
        presubmit = get_all_families_for_trigger_types(["presubmit"])
        nightly = get_all_families_for_trigger_types(["nightly"])

        # Empty list should return all families
        self.assertGreaterEqual(len(all_families), len(presubmit))
        self.assertGreaterEqual(len(all_families), len(nightly))

        # Should include both presubmit-only and nightly-only families
        self.assertIn("gfx94x", all_families)  # presubmit family
        self.assertIn("gfx900", all_families)  # nightly-only family


class TestBuildVariantDataFlow(unittest.TestCase):
    """Tests that build_variants flow through family parsing unchanged."""

    VARIANTS = ["release", "asan-debug", "host-asan"]

    def test_variants_survive_external_runner_overlay(self):
        """An external runner overlay must not clobber build_variants."""
        fake_families = {
            "mock-family": {
                "linux": {
                    "test-runs-on": "local-runner",
                    "family": "mock-family",
                    "fetch-gfx-targets": ["gfx0000"],
                    "build_variants": list(self.VARIANTS),
                    "builds_on_trigger": ["presubmit"],
                    "tests_on_trigger": ["presubmit"],
                }
            }
        }
        fake_external = {
            "runner_labels": {
                "mock-family": {"linux": {"test-runs-on": "external-runner"}}
            }
        }
        with (
            mock.patch.object(
                amdgpu_family_matrix,
                "_get_local_families_for_trigger_types",
                return_value=fake_families,
            ),
            mock.patch.object(
                amdgpu_family_matrix,
                "load_external_runner_config",
                return_value=fake_external,
            ),
        ):
            result = get_all_families_for_trigger_types(["presubmit"])
        self.assertEqual(
            result["mock-family"]["linux"]["build_variants"], self.VARIANTS
        )


class TestExternalConfig(unittest.TestCase):
    """Tests for external config loading functionality."""

    def setUp(self):
        self._orig_env = os.environ.copy()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._orig_env)

    def test_load_external_runner_config_returns_none_when_env_not_set(self):
        """load_external_runner_config returns None when CI_CONFIG_PATH is not set."""
        if "CI_CONFIG_PATH" in os.environ:
            del os.environ["CI_CONFIG_PATH"]
        result = load_external_runner_config()
        self.assertIsNone(result)

    def test_load_external_runner_config_returns_none_when_env_empty(self):
        """load_external_runner_config returns None when CI_CONFIG_PATH is empty."""
        os.environ["CI_CONFIG_PATH"] = ""
        result = load_external_runner_config()
        self.assertIsNone(result)

    def test_load_external_runner_config_returns_none_when_import_fails(self):
        """load_external_runner_config returns None when ci_config_api import fails."""
        os.environ["CI_CONFIG_PATH"] = "/nonexistent/path"
        result = load_external_runner_config()
        self.assertIsNone(result)

    def test_get_all_families_overlays_external_runner_config(self):
        """get_all_families_for_trigger_types overlays external runner labels."""
        # External config provides runner labels that overlay local definitions
        fake_config = {
            "runner_labels": {
                "gfx94x": {
                    "linux": {
                        "test-runs-on": "external-runner-label",
                        "test-runs-on-multi-gpu": "external-multi-gpu-runner",
                    }
                }
            }
        }
        with mock.patch.object(
            amdgpu_family_matrix,
            "load_external_runner_config",
            return_value=fake_config,
        ):
            result = get_all_families_for_trigger_types(["presubmit"])

        # gfx94x should exist from local definitions
        self.assertIn("gfx94x", result)
        # Runner labels should be overlaid from external config
        self.assertEqual(
            result["gfx94x"]["linux"]["test-runs-on"], "external-runner-label"
        )
        self.assertEqual(
            result["gfx94x"]["linux"]["test-runs-on-multi-gpu"],
            "external-multi-gpu-runner",
        )
        # Non-runner fields should come from local definitions
        self.assertEqual(result["gfx94x"]["linux"]["family"], "gfx94X-dcgpu")
        self.assertIn("release", result["gfx94x"]["linux"]["build_variants"])

    def test_get_all_families_falls_back_to_local_when_no_external_config(self):
        """Local fallback keeps ASAN sandbox runners for any caller, unshared."""
        os.environ.pop("CI_CONFIG_PATH", None)
        local = amdgpu_family_matrix.amdgpu_family_info_matrix
        for repository, event in [
            ("ROCm/rocm-systems", "pull_request"),
            ("ROCm/rocm-systems", "schedule"),
            ("ROCm/rockrel", "schedule"),
            ("ROCm/TheRock", "workflow_dispatch"),
        ]:
            os.environ["GITHUB_REPOSITORY"] = repository
            os.environ["GITHUB_EVENT_NAME"] = event
            with self.subTest(repository=repository, event=event):
                result = get_all_families_for_trigger_types([])
                for family in ("gfx94x", "gfx950"):
                    label = local[family]["linux"]["test-runs-on-sandbox"]
                    self.assertTrue(label)
                    self.assertEqual(
                        result[family]["linux"]["test-runs-on-sandbox"], label
                    )
                    # Editing the result must not edit the shared definitions.
                    result[family]["linux"]["test-runs-on-sandbox"] = ""
                    self.assertEqual(
                        local[family]["linux"]["test-runs-on-sandbox"], label
                    )

    def test_get_build_runner_labels_uses_external_config_when_available(self):
        """get_build_runner_labels uses external config when available."""
        fake_config = {
            "build_runners": {
                "linux": {"default": [{"label": "custom-runner", "weight": 1.0}]}
            }
        }
        with mock.patch.object(
            amdgpu_family_matrix,
            "load_external_runner_config",
            return_value=fake_config,
        ):
            result = get_build_runner_labels()
        self.assertEqual(result["linux"]["default"][0]["label"], "custom-runner")

    def test_get_build_runner_labels_falls_back_to_local_when_no_external_config(self):
        """get_build_runner_labels uses local config when no external config."""
        if "CI_CONFIG_PATH" in os.environ:
            del os.environ["CI_CONFIG_PATH"]
        result = get_build_runner_labels()
        # Should contain local BUILD_RUNNER_LABELS
        self.assertIn("linux", result)
        self.assertIn("default", result["linux"])

    def test_families_without_external_runners_still_buildable(self):
        """Families defined locally are buildable even without external runner config."""
        # External config with no runner_labels - simulates external config
        # that only has build_runners but no test runner config for a family
        fake_config = {
            "build_runners": {
                "linux": {"default": [{"label": "build-runner", "weight": 1.0}]}
            },
            "runner_labels": {},  # No test runners configured
        }
        with mock.patch.object(
            amdgpu_family_matrix,
            "load_external_runner_config",
            return_value=fake_config,
        ):
            result = get_all_families_for_trigger_types(["presubmit"])

        # gfx94x should still exist from local definitions
        self.assertIn("gfx94x", result)
        # Should have local runner label (not overlaid)
        self.assertEqual(
            result["gfx94x"]["linux"]["test-runs-on"],
            "linux-gfx942-1gpu-ccs-csp-ossci-rocm",
        )
        # Build variants should still be defined
        self.assertIn("release", result["gfx94x"]["linux"]["build_variants"])

    def test_runner_labels_overlays_all_keys(self):
        """Overlay runner keys, including ASAN sandbox pools, for any caller."""
        fake_config = {
            "runner_labels": {
                "gfx94x": {
                    "linux": {
                        "test-runs-on": "external-runner",
                        "test-runs-on-multi-gpu": "external-multi-gpu",
                        "custom-runner-key": "custom-value",
                        "test-runs-on-sandbox": "external-sandbox",
                        "test-runs-on-sandbox-labels": [
                            {"label": "external-sandbox", "count": 4}
                        ],
                    }
                }
            }
        }
        for repository, event in [
            ("ROCm/rocm-systems", "pull_request"),
            ("ROCm/rocm-systems", "schedule"),
            ("ROCm/rockrel", "schedule"),
            ("ROCm/TheRock", "pull_request"),
        ]:
            os.environ["GITHUB_REPOSITORY"] = repository
            os.environ["GITHUB_EVENT_NAME"] = event
            with self.subTest(repository=repository, event=event), mock.patch.object(
                amdgpu_family_matrix,
                "load_external_runner_config",
                return_value=fake_config,
            ):
                result = get_all_families_for_trigger_types(["presubmit"])
                runners = result["gfx94x"]["linux"]
                # All keys from runner_labels should be overlaid
                self.assertEqual(runners["test-runs-on"], "external-runner")
                self.assertEqual(
                    runners["test-runs-on-multi-gpu"], "external-multi-gpu"
                )
                self.assertEqual(runners["custom-runner-key"], "custom-value")
                self.assertEqual(runners["test-runs-on-sandbox"], "external-sandbox")
                self.assertEqual(
                    runners["test-runs-on-sandbox-labels"],
                    [{"label": "external-sandbox", "count": 4}],
                )
                # Local build config should still be present (not in runner_labels)
                self.assertEqual(runners["family"], "gfx94X-dcgpu")
                self.assertIn("release", runners["build_variants"])

    def test_onboarding_runners_are_drawn_only_by_listed_repositories(self):
        """Other callers read the same config, but no manager may watch their jobs."""
        ossci = {"label": "ossci-1gpu", "count": 9}
        crusoe = {"label": "crusoe-1gpu", "count": 3}
        crusoe_8gpu = {"label": "crusoe-8gpu", "count": 4}
        cases = [
            (["ROCm/TheRock"], "ROCm/TheRock", True),
            (["ROCm/TheRock"], "ROCm/rocm-libraries", False),
            (["ROCm/TheRock"], "ROCm/rockrel", False),
            (["ROCm/TheRock", "ROCm/rocm-libraries"], "ROCm/rocm-libraries", True),
            (None, "ROCm/rockrel", True),
        ]
        for repositories, repository, drawn in cases:
            linux = {
                "test-runs-on": "ossci-1gpu",
                # Docker CSPs join the shared pool, Apptainer ones their own.
                "test-runs-on-labels": [ossci, crusoe],
                "test-runs-on-multi-gpu-apptainer-labels": [crusoe_8gpu],
            }
            if repositories is not None:
                linux["onboarding-runners"] = {
                    "labels": ["crusoe-1gpu", "crusoe-8gpu"],
                    "repositories": repositories,
                }
            fake_config = {"runner_labels": {"gfx950": {"linux": linux}}}
            os.environ["GITHUB_REPOSITORY"] = repository
            with self.subTest(
                repositories=repositories, repository=repository
            ), mock.patch.object(
                amdgpu_family_matrix,
                "load_external_runner_config",
                return_value=fake_config,
            ):
                runners = get_all_families_for_trigger_types([])["gfx950"]["linux"]
                if drawn:
                    self.assertEqual(runners["test-runs-on-labels"], [ossci, crusoe])
                    self.assertEqual(
                        runners["test-runs-on-multi-gpu-apptainer-labels"],
                        [crusoe_8gpu],
                    )
                else:
                    self.assertEqual(runners["test-runs-on-labels"], [ossci])
                    self.assertNotIn("test-runs-on-multi-gpu-apptainer-labels", runners)

    def test_pool_with_apptainer(self):
        ossci = [{"label": "ossci-1gpu", "count": 9}]
        crusoe = [{"label": "crusoe-1gpu", "count": 3}]
        cases = [
            ({"test-runs-on-labels": ossci}, ossci),
            (
                {
                    "test-runs-on-labels": ossci,
                    "test-runs-on-apptainer-labels": crusoe,
                },
                ossci + crusoe,
            ),
            # Never a pool of Apptainer runners alone.
            ({"test-runs-on-apptainer-labels": crusoe}, None),
        ]
        for runners, expected in cases:
            with self.subTest(runners=runners):
                self.assertEqual(
                    amdgpu_family_matrix.pool_with_apptainer(
                        runners, "test-runs-on-labels"
                    ),
                    expected,
                )
        self.assertEqual(
            amdgpu_family_matrix.pool_with_apptainer(
                {"test-runs-on-2gpu-labels": ossci}, "test-runs-on-2gpu-labels"
            ),
            ossci,
        )

    def test_v1_external_config_extracts_runner_labels(self):
        """V1 config format (gpu_families) is handled for backward compatibility."""
        # V1 format has gpu_families organized by trigger type
        fake_v1_config = {
            "gpu_families": {
                "presubmit": {
                    "gfx94x": {
                        "linux": {
                            "test-runs-on": "v1-runner-label",
                            "test-runs-on-multi-gpu": "v1-multi-gpu-runner",
                            "family": "gfx94X-dcgpu",  # Should be ignored
                            "build_variants": ["release"],  # Should be ignored
                        }
                    }
                }
            }
        }
        with mock.patch.object(
            amdgpu_family_matrix,
            "load_external_runner_config",
            return_value=fake_v1_config,
        ):
            result = get_all_families_for_trigger_types(["presubmit"])

        # Runner labels should be extracted and overlaid
        self.assertEqual(result["gfx94x"]["linux"]["test-runs-on"], "v1-runner-label")
        self.assertEqual(
            result["gfx94x"]["linux"]["test-runs-on-multi-gpu"], "v1-multi-gpu-runner"
        )
        # Non-runner keys should come from local definitions
        self.assertEqual(result["gfx94x"]["linux"]["family"], "gfx94X-dcgpu")
        self.assertIn("asan", result["gfx94x"]["linux"]["build_variants"])

    def test_load_external_runner_config_v2_api_success(self):
        """load_external_runner_config successfully calls load_config(version=2)."""
        # Create a mock config object that mimics the v2 API
        mock_config = mock.MagicMock()
        mock_config.get_gpu_runner_labels.return_value = {
            "gfx94x": {
                "linux": {"test-runs-on": "v2-runner-label"},
            }
        }
        mock_config.build_runners = {
            "linux": {"default": [{"label": "v2-build-runner", "weight": 1.0}]}
        }

        # Create mock ci_config_api module
        mock_ci_config_api = mock.MagicMock()
        mock_ci_config_api.load_config.return_value = mock_config

        os.environ["CI_CONFIG_PATH"] = "/fake/config/path"

        with mock.patch.dict(sys.modules, {"ci_config_api": mock_ci_config_api}):
            # Need to reimport to pick up the mocked module
            import importlib

            importlib.reload(amdgpu_family_matrix)
            result = amdgpu_family_matrix.load_external_runner_config()

        # Verify load_config was called with version=2
        mock_ci_config_api.load_config.assert_called_once()
        call_kwargs = mock_ci_config_api.load_config.call_args
        self.assertEqual(call_kwargs.kwargs.get("version"), 2)

        # Verify the result structure
        self.assertIsNotNone(result)
        self.assertIn("runner_labels", result)
        self.assertIn("build_runners", result)
        self.assertEqual(
            result["runner_labels"]["gfx94x"]["linux"]["test-runs-on"],
            "v2-runner-label",
        )
        self.assertEqual(
            result["build_runners"]["linux"]["default"][0]["label"],
            "v2-build-runner",
        )


# ---------------------------------------------------------------------------
# Build runner selection
# ---------------------------------------------------------------------------


class TestBuildRunnerSelection(unittest.TestCase):
    """Tests for select_build_runner() in amdgpu_family_matrix.py.

    CI_CONFIG_PATH is cleared to ensure tests use local definitions only.
    """

    def setUp(self):
        self._orig_env = os.environ.copy()
        if "CI_CONFIG_PATH" in os.environ:
            del os.environ["CI_CONFIG_PATH"]

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._orig_env)

    def test_select_build_runner(self):
        """select_build_runner() returns the correct label for each platform/variant/size."""
        cases = [
            # (platform, variant, size, expected_runner_label)
            ("linux", "release", "large", "aws-linux-scale-rocm-prod"),
            ("windows", "release", "large", "aws-windows-scale-rocm-prod-mix"),
            # Sanitizer large stages use the dedicated sanitizer pool;
            # small/medium stages fall through to their normal pools
            ("linux", "asan", "small", "aws-linux-scale-rocm-small"),
            ("linux", "tsan", "medium", "aws-linux-scale-rocm-medium"),
            ("linux", "release", "small", "aws-linux-scale-rocm-small"),
            # Windows has no small/medium pool — falls back to the Windows default
            ("windows", "release", "small", "aws-windows-scale-rocm-prod-mix"),
            ("linux", "release", "medium", "aws-linux-scale-rocm-medium"),
            ("windows", "release", "medium", "aws-windows-scale-rocm-prod-mix"),
            # native_package: medium for sanitizer, small otherwise
            ("linux", "release", "native_package", "aws-linux-scale-rocm-small"),
            ("linux", "asan", "native_package", "aws-linux-scale-rocm-medium"),
            ("linux", "tsan", "native_package", "aws-linux-scale-rocm-medium"),
        ]
        with patch("random.SystemRandom.random", return_value=0.5):
            for platform, variant, size, expected in cases:
                with self.subTest(platform=platform, variant=variant, size=size):
                    self.assertEqual(
                        select_build_runner(platform, variant, size=size),
                        expected,
                    )

    def test_select_build_runner_bump_trigger(self):
        """submodule_bump trigger falls back to default when no 'bump' pool in local config."""
        # Local BUILD_RUNNER_LABELS has no "bump" key, so it should fall through to default.
        with patch("random.SystemRandom.random", return_value=0.5):
            result = select_build_runner(
                "linux",
                "release",
                size="large",
                triggers={"presubmit", "submodule_bump"},
            )
            self.assertEqual(result, "aws-linux-scale-rocm-prod")


class TestWslTestRunnerSelection(unittest.TestCase):
    """Tests for get_wsl_test_runner() in amdgpu_family_matrix.py."""

    def test_get_wsl_test_runner(self):
        """WSL runs for ci:run-wsl and nightly/dev releases, following Linux tests."""
        wsl_family = {"test-runs-on-wsl": "wsl-runner"}
        cases = [
            # (labels, release_type, test_runs_on, variant, platform_info, expected)
            (["ci:run-wsl"], "ci", "linux-runner", "release", wsl_family, "wsl-runner"),
            ([], "ci", "linux-runner", "release", wsl_family, ""),
            ([], "nightly", "linux-runner", "release", wsl_family, "wsl-runner"),
            ([], "dev", "linux-runner", "release", wsl_family, "wsl-runner"),
            ([], "nightly-bkc", "linux-runner", "release", wsl_family, ""),
            ([], "prerelease", "linux-runner", "release", wsl_family, ""),
            # Follows the family's Linux GPU test decision.
            ([], "nightly", "", "release", wsl_family, ""),
            ([], "nightly", "linux-runner", "asan", wsl_family, ""),
            ([], "nightly", "linux-runner", "release", {}, ""),
        ]
        for labels, release_type, test_runs_on, variant, info, expected in cases:
            with self.subTest(
                labels=labels, release_type=release_type, variant=variant
            ):
                self.assertEqual(
                    get_wsl_test_runner(
                        info,
                        labels=labels,
                        test_runs_on=test_runs_on,
                        build_variant=variant,
                        release_type=release_type,
                    ),
                    expected,
                )


class TestDisabledFrameworkTests(unittest.TestCase):
    """Tests for disabled_framework_tests field."""

    def setUp(self):
        self._orig_env = os.environ.copy()
        if "CI_CONFIG_PATH" in os.environ:
            del os.environ["CI_CONFIG_PATH"]

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._orig_env)

    def test_disabled_framework_tests_field_values_are_valid(self):
        """disabled_framework_tests values must be in VALID_DISABLED_FRAMEWORK_TESTS."""
        for target_name, entry in ALL_FAMILIES.items():
            for platform in ("linux", "windows"):
                if platform not in entry:
                    continue
                disabled = entry[platform].get("disabled_framework_tests", [])
                invalid = set(disabled) - VALID_DISABLED_FRAMEWORK_TESTS
                if invalid:
                    self.fail(f"{target_name}/{platform}: invalid {invalid}")

    def test_is_framework_test_disabled(self):
        """Test is_framework_test_disabled_for_family for various cases."""
        cases = [
            # (family, platform, framework, expected)
            ("gfx125X-dcgpu", "linux", "pytorch", True),  # disabled in matrix
            ("gfx125X-dcgpu", "linux", "jax", False),  # not disabled
            ("gfx94X-dcgpu", "linux", "pytorch", False),  # no disabled_framework_tests
            ("gfx94X-dcgpu", "linux", "jax", False),
            ("unknown-family", "linux", "pytorch", False),  # unknown family
        ]
        for family, platform, framework, expected in cases:
            with self.subTest(family=family, platform=platform, framework=framework):
                result = is_framework_test_disabled_for_family(
                    amdgpu_family=family, platform=platform, framework=framework
                )
                self.assertEqual(result, expected)

    def test_is_framework_test_disabled_raises_for_invalid_framework(self):
        """Invalid framework raises ValueError."""
        with self.assertRaises(ValueError):
            is_framework_test_disabled_for_family(
                amdgpu_family="gfx94X-dcgpu",
                platform="linux",
                framework="invalid",
            )


ROCJITSU_CONFIGS_DIR = (
    Path(__file__).resolve().parents[3]
    / "rocm-systems"
    / "emulation"
    / "rocjitsu"
    / "configs"
)


def _json_values(node, key):
    """Every value stored under `key` anywhere in a parsed JSON document."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key:
                yield v
            else:
                yield from _json_values(v, key)
    elif isinstance(node, list):
        for item in node:
            yield from _json_values(item, key)


class TestRocjitsuFamilies(unittest.TestCase):
    """Emulated (rocjitsu) test helpers and per-family settings."""

    def test_family_from_label(self):
        prefix = amdgpu_family_matrix.ROCJITSU_LABEL_PREFIX
        cases = {
            "ci:rocjitsu:gfx125x": "gfx125x",
            "ci:rocjitsu:gfx125X-dcgpu": "gfx125x",
            "ci:rocjitsu:gfx950": "gfx950",
            "ci:gfx950": None,
            "ci:test:gfx950": None,
            "ci:rocjitsu:": None,
            "ci:run-rocjitsu": None,
            "test:rocblas": None,
        }
        for label, expected in cases.items():
            with self.subTest(label=label):
                self.assertEqual(
                    amdgpu_family_matrix.family_from_label(label, prefix), expected
                )

    def test_required_artifacts(self):
        required = amdgpu_family_matrix.get_ci_label_required_artifacts
        self.assertEqual(required([]), [])
        self.assertEqual(required(["ci:gfx950"]), [])
        self.assertEqual(required(["ci:rocjitsu:gfx125x"]), ["rocjitsu"])
        self.assertEqual(required(["ci:run-rocjitsu"]), ["rocjitsu"])
        self.assertEqual(
            required(["ci:run-wsl", "ci:rocjitsu:gfx125x"]),
            ["rocjitsu", "wsl-rocdxg"],
        )

    def test_rocjitsu_settings_need_a_config(self):
        """rocjitsu-default and rocjitsu-tests-on-trigger only make sense with a config."""
        triggers = {"presubmit", "postsubmit", "submodule_bump", "nightly"}
        for name, family in _get_all_families_local_only().items():
            info = family.get("linux", {})
            with self.subTest(family=name):
                if not info.get("rocjitsu-config"):
                    self.assertNotIn("rocjitsu-default", info)
                    self.assertNotIn("rocjitsu-tests-on-trigger", info)
                self.assertLessEqual(
                    set(info.get("rocjitsu-tests-on-trigger", [])), triggers
                )

    def test_rocjitsu_runner(self):
        runner = amdgpu_family_matrix.get_rocjitsu_test_runner
        with self.subTest("no rocjitsu-config"):
            self.assertEqual(
                runner({"test-runs-on": "gpu"}, build_variant="release"), ""
            )
        with self.subTest("ASAN is not emulated"):
            info = {"rocjitsu-config": "x.json"}
            self.assertEqual(runner(info, build_variant="host-asan"), "")
        info = {"rocjitsu-config": "x.json"}
        with self.subTest("the sanitizer pool by default"):
            self.assertEqual(
                runner(info, build_variant="release"), "aws-linux-scale-rocm-large"
            )
        with self.subTest("a named pool"):
            self.assertEqual(
                runner(info, build_variant="release", pool="default"),
                "aws-linux-scale-rocm-prod",
            )
        with self.subTest("an unknown pool falls back to the default pool"):
            self.assertEqual(
                runner(info, build_variant="release", pool="nope"),
                "aws-linux-scale-rocm-prod",
            )

    def test_emulated_families_are_linux_only_and_not_explicit_only(self):
        """Emulated tests use the Linux build; explicit-only families get none."""
        for name, family in _get_all_families_local_only().items():
            for platform, info in family.items():
                if platform != "linux":
                    self.assertNotIn("rocjitsu-config", info, f"{name}/{platform}")
        for (
            name,
            family,
        ) in amdgpu_family_matrix.amdgpu_family_info_matrix_explicit_only.items():
            for platform, info in family.items():
                self.assertNotIn("rocjitsu-config", info, f"{name}/{platform}")

    def test_rocjitsu_configs_exist(self):
        if not ROCJITSU_CONFIGS_DIR.is_dir():
            self.skipTest("rocm-systems submodule not checked out")
        for name, family in _get_all_families_local_only().items():
            config = family.get("linux", {}).get("rocjitsu-config")
            if config:
                with self.subTest(family=name):
                    self.assertTrue((ROCJITSU_CONFIGS_DIR / config).is_file(), config)

    def test_emulated_gfx1250_matches_shipping_revision(self):
        """The gfx125x rocjitsu config emulates the gfx1250 that ships (nonzero revision)."""
        if not ROCJITSU_CONFIGS_DIR.is_dir():
            self.skipTest("rocm-systems submodule not checked out")
        config = _get_all_families_local_only()["gfx125x"]["linux"]["rocjitsu-config"]
        document = json.loads((ROCJITSU_CONFIGS_DIR / config).read_text())
        revisions = list(_json_values(document, "revision_id"))
        self.assertTrue(revisions, f"{config} sets no revision_id")
        self.assertNotIn(0, revisions, f"{config} emulates revision 0")


if __name__ == "__main__":
    unittest.main()
