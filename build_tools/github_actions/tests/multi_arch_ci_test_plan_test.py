# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for multi_arch_ci_test_plan.py.

The plan is driven through configure() rather than by calling
build_test_configs() with a hand-built BuildConfigs, so that these also cover
the mapping from family_info onto compute_test_configurations().
"""

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
import configure_multi_arch_ci as cm
import multi_arch_ci_data as cd


class TestBuildTestConfigs(unittest.TestCase):
    """Test the per-family test matrices precomputed by configure()."""

    def setUp(self):
        cm._get_published_rocm_version.cache_clear()
        self.addCleanup(cm._get_published_rocm_version.cache_clear)

    def _configure(self, **kwargs):
        defaults = dict(
            run_id="12345",
            event_name="push",
            commit_ref="main",
            base_ref="HEAD^1",
            build_variant="release",
            built_rocm_version="10.2.0.dev0+abcdef",
            build_pytorch=False,
            linux_amdgpu_families=["gfx94x"],
        )
        defaults.update(kwargs)
        return cm.configure(cd.CIInputs(**defaults), cd.GitContext())

    def test_every_built_family_gets_a_config(self):
        # Workflows index these by family without checking for the key first,
        # so a gated family must still resolve to an entry rather than go
        # missing.
        outputs = self._configure()
        expected = {
            info["amdgpu_family"] for info in outputs.builds.linux.per_family_info
        }
        self.assertEqual(set(outputs.test_configs["linux"]), expected)

    def test_config_shape_matches_fetch_test_configurations(self):
        outputs = self._configure()
        for family, config in outputs.test_configs["linux"].items():
            self.assertEqual(
                set(config), {"sanity_component", "components", "platform"}, family
            )
            self.assertEqual(config["platform"], "linux", family)
            self.assertGreater(len(config["components"]), 0, family)

    def test_wsl_does_not_overwrite_the_linux_entry(self):
        # WSL reuses the Linux build, so it resolves from the same family name
        # and would collide with Linux under a single platform key.
        outputs = self._configure(
            event_name="workflow_dispatch",
            run_rocm_tests=True,
            pr_labels=["ci:run-wsl"],
            linux_amdgpu_families=["gfx110x"],
        )
        wsl_families = {
            info["amdgpu_family"] for info in outputs.builds.linux.wsl_per_family_info
        }
        self.assertEqual(set(outputs.test_configs["wsl"]), wsl_families)
        for family in wsl_families:
            self.assertEqual(outputs.test_configs["wsl"][family]["platform"], "wsl")
            self.assertEqual(outputs.test_configs["linux"][family]["platform"], "linux")

    def test_no_configs_when_tests_are_skipped(self):
        # Computing a matrix nobody will run only inflates the payload.
        outputs = self._configure(event_name="workflow_dispatch", run_rocm_tests=False)
        self.assertEqual(outputs.jobs.test_rocm.action, cd.JobAction.SKIP)
        self.assertEqual(outputs.test_configs, {})

    def test_projects_to_test_scopes_the_matrix(self):
        outputs = self._configure(projects_to_test="hipblas")
        for family, config in outputs.test_configs["linux"].items():
            job_names = {c["job_name"] for c in config["components"]}
            self.assertEqual(job_names, {"hipblas"}, family)


if __name__ == "__main__":
    unittest.main()
