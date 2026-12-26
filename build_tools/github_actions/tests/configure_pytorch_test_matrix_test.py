# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, os.fspath(THIS_DIR.parent))
sys.path.insert(0, os.fspath(THIS_DIR.parent.parent))

import configure_pytorch_test_matrix as m


FamilyMatrix = dict[str, dict[str, dict[str, object]]]


FAKE_FAMILY_MATRIX: FamilyMatrix = {
    "gfxalpha": {
        "linux": {
            "family": "gfxalpha-all",
            "test-runs-on": "linux-alpha",
        },
        "windows": {
            "family": "gfxalpha-all",
            "test-runs-on": "windows-alpha",
        },
    },
    "gfxnorunner": {
        "linux": {
            "family": "gfxnorunner",
            "test-runs-on": "",
        }
    },
    "gfxdisabled": {
        "linux": {
            "family": "gfxdisabled-family",
            "test-runs-on": "linux-disabled",
            "disabled_framework_tests": ["pytorch"],
        },
    },
    "gfxpooled": {
        "linux": {
            "family": "gfxpooled",
            "test-runs-on": "linux-pooled-default",
            "test-runs-on-labels": [
                {"label": "linux-pooled-a", "count": 4},
                {"label": "linux-pooled-b", "count": 2},
            ],
            # Apptainer pools are component-test-only, so these must be ignored.
            "test-runs-on-apptainer-labels": [
                {"label": "linux-pooled-apptainer", "count": 9},
            ],
        },
    },
}


def _fake_family_matrix(_trigger_types: list[str]) -> FamilyMatrix:
    return FAKE_FAMILY_MATRIX


class ConfigurePyTorchTestMatrixTest(unittest.TestCase):
    def setUp(self) -> None:
        # CLI tests must not append mock configurations to the CI job summary.
        self.mock_step_summary = self.enterContext(
            mock.patch.object(m, "gha_append_step_summary")
        )

    def test_empty_family_list_returns_empty_matrix(self) -> None:
        matrix = m.build_test_matrix(
            amdgpu_families=[],
            platform="linux",
            test_level="standard",
        )
        self.assertEqual(matrix, {"include": []})

    def test_known_family_without_runner_is_skipped(self) -> None:
        with mock.patch.object(
            m, "get_all_families_for_trigger_types", side_effect=_fake_family_matrix
        ):
            matrix = m.build_test_matrix(
                amdgpu_families=["gfxnorunner"],
                platform="linux",
                test_level="standard",
            )
        self.assertEqual(matrix, {"include": []})

    def test_family_match_is_platform_specific(self) -> None:
        with mock.patch.object(
            m, "get_all_families_for_trigger_types", side_effect=_fake_family_matrix
        ):
            matrix = m.build_test_matrix(
                amdgpu_families=["gfxalpha-all"],
                platform="linux",
                test_level="standard",
            )
        # FAKE_FAMILY_MATRIX also has a windows-alpha runner. The Linux
        # request should only use the Linux platform entry and canonical family.
        self.assertEqual(
            matrix,
            {
                "include": [
                    {
                        "amdgpu_family": "gfxalpha-all",
                        "test_runs_on": "linux-alpha",
                    }
                ]
            },
        )

    def test_unknown_family_errors(self) -> None:
        with mock.patch.object(
            m, "get_all_families_for_trigger_types", side_effect=_fake_family_matrix
        ), self.assertRaisesRegex(ValueError, "not-a-family"):
            m.build_test_matrix(
                amdgpu_families=["not-a-family"],
                platform="linux",
                test_level="standard",
            )

    def test_none_level_skips_gpu_tests(self) -> None:
        matrix = m.build_test_matrix(
            amdgpu_families=["not-a-family"],
            platform="linux",
            test_level="none",
        )
        self.assertEqual(matrix, {"include": []})

    def test_main_writes_outputs(self) -> None:
        with mock.patch.object(
            m, "get_all_families_for_trigger_types", side_effect=_fake_family_matrix
        ), mock.patch.object(m, "gha_set_output") as gha_set_output:
            m.main(
                [
                    "--build-amdgpu-families",
                    "gfxalpha-all",
                    "--test-amdgpu-families",
                    "gfxalpha-all",
                    "--platform",
                    "linux",
                ]
            )

        outputs = gha_set_output.call_args.args[0]
        self.assertEqual(outputs["enabled"], "true")
        matrix = json.loads(outputs["matrix"])
        self.assertEqual(matrix["include"][0]["amdgpu_family"], "gfxalpha-all")
        self.mock_step_summary.assert_called_once()
        self.assertIn("linux-alpha", self.mock_step_summary.call_args.args[0])

    def test_main_auto_uses_built_families(self) -> None:
        with mock.patch.object(
            m, "get_all_families_for_trigger_types", side_effect=_fake_family_matrix
        ), mock.patch.object(m, "gha_set_output") as gha_set_output:
            m.main(
                [
                    "--build-amdgpu-families",
                    "gfxalpha-all;gfxalpha-all",
                    "--test-amdgpu-families",
                    "auto",
                    "--platform",
                    "linux",
                ]
            )

        outputs = gha_set_output.call_args.args[0]
        matrix = json.loads(outputs["matrix"])
        self.assertEqual(matrix["include"][0]["amdgpu_family"], "gfxalpha-all")

    def test_main_rejects_mixed_control_and_explicit_families(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be mixed"):
            m.main(
                [
                    "--build-amdgpu-families",
                    "gfxalpha-all",
                    "--test-amdgpu-families",
                    "auto;gfxalpha-all",
                    "--platform",
                    "linux",
                ]
            )

    def test_main_none_skips_tests(self) -> None:
        with mock.patch.object(m, "gha_set_output") as gha_set_output:
            m.main(
                [
                    "--build-amdgpu-families",
                    "gfxalpha-all",
                    "--test-amdgpu-families",
                    "none",
                    "--platform",
                    "linux",
                ]
            )

        outputs = gha_set_output.call_args.args[0]
        self.assertEqual(outputs["enabled"], "false")
        self.assertEqual(json.loads(outputs["matrix"]), {"include": []})
        self.mock_step_summary.assert_called_once()
        self.assertIn(
            "| Self-hosted GPU test jobs | 0 |",
            self.mock_step_summary.call_args.args[0],
        )

    def test_none_summary_explains_no_gpu_tests(self) -> None:
        summary = m.format_test_summary(
            platform="linux",
            test_level="none",
            built_families=["gfxalpha-all"],
            requested_test_families="auto",
            resolved_test_families=["gfxalpha-all"],
            matrix={"include": []},
        )

        self.assertIn("| Test level | `none` |", summary)
        self.assertIn("| Self-hosted GPU test jobs | 0 |", summary)
        self.assertIn("because the test level is `none`", summary)
        self.assertIn("`sanity_check_wheel.py` as build-time", summary)

    def test_standard_summary_lists_family_runner_mapping(self) -> None:
        summary = m.format_test_summary(
            platform="linux",
            test_level="standard",
            built_families=["gfxalpha-all"],
            requested_test_families="auto",
            resolved_test_families=["gfxalpha-all"],
            matrix={
                "include": [
                    {
                        "amdgpu_family": "gfxalpha-all",
                        "test_runs_on": "linux-alpha",
                    }
                ]
            },
        )

        self.assertIn("| Self-hosted GPU test jobs | 1 |", summary)
        self.assertIn("| `gfxalpha-all` | `linux-alpha` |", summary)

    def test_real_family_matrix_finds_gfx950_runner(self) -> None:
        matrix = m.build_test_matrix(
            amdgpu_families=["gfx950-dcgpu"],
            platform="linux",
            test_level="standard",
        )
        include = matrix["include"]
        self.assertEqual(len(include), 1)
        self.assertEqual(include[0]["amdgpu_family"], "gfx950-dcgpu")
        self.assertTrue(include[0]["test_runs_on"])

    def test_family_with_disabled_pytorch_is_skipped(self) -> None:
        """Families with pytorch in disabled_framework_tests are skipped."""
        with mock.patch.object(
            m, "get_all_families_for_trigger_types", side_effect=_fake_family_matrix
        ), mock.patch.object(
            m,
            "is_framework_test_disabled_for_family",
            side_effect=lambda *, amdgpu_family, platform, framework: (
                amdgpu_family == "gfxdisabled-family" and framework == "pytorch"
            ),
        ):
            matrix = m.build_test_matrix(
                amdgpu_families=["gfxdisabled-family"],
                platform="linux",
                test_level="standard",
            )
        # The family should be skipped because pytorch is disabled
        self.assertEqual(matrix, {"include": []})

    def test_runner_is_drawn_from_the_weighted_pool(self) -> None:
        """A family's default label alone would send every job to one pool."""
        with mock.patch.object(
            m, "get_all_families_for_trigger_types", side_effect=_fake_family_matrix
        ), mock.patch.object(
            m, "select_weighted_label", return_value="linux-pooled-b"
        ) as select_weighted_label:
            matrix = m.build_test_matrix(
                amdgpu_families=["gfxpooled"],
                platform="linux",
                test_level="standard",
            )

        self.assertEqual(matrix["include"][0]["test_runs_on"], "linux-pooled-b")
        self.assertEqual(
            select_weighted_label.call_args.kwargs["labels_config"],
            FAKE_FAMILY_MATRIX["gfxpooled"]["linux"]["test-runs-on-labels"],
        )

    def test_family_without_a_pool_uses_its_default_runner(self) -> None:
        with mock.patch.object(
            m, "get_all_families_for_trigger_types", side_effect=_fake_family_matrix
        ), mock.patch.object(m, "select_weighted_label") as select_weighted_label:
            matrix = m.build_test_matrix(
                amdgpu_families=["gfxalpha-all"],
                platform="linux",
                test_level="standard",
            )

        self.assertEqual(matrix["include"][0]["test_runs_on"], "linux-alpha")
        select_weighted_label.assert_not_called()

    def test_real_family_matrix_skips_gfx125x_pytorch(self) -> None:
        """gfx125X-dcgpu should be skipped for PyTorch tests (disabled in matrix)."""
        matrix = m.build_test_matrix(
            amdgpu_families=["gfx125X-dcgpu"],
            platform="linux",
            test_level="standard",
        )
        # gfx125X-dcgpu has pytorch in disabled_framework_tests
        self.assertEqual(matrix, {"include": []})


if __name__ == "__main__":
    unittest.main()
