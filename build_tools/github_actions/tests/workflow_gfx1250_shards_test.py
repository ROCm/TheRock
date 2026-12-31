# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Keep the gfx1250 opt-in connected through every Linux math build path."""

import unittest

from workflow_utils import WORKFLOWS_DIR, load_workflow


class Gfx1250ShardsTest(unittest.TestCase):
    def test_existing_callers_default_to_an_unsharded_build(self):
        for workflow in (
            "multi_arch_ci_linux.yml",
            "multi_arch_build_portable_linux.yml",
            "multi_arch_build_portable_linux_artifacts.yml",
        ):
            with self.subTest(workflow=workflow):
                data = load_workflow(WORKFLOWS_DIR / workflow)
                triggers = data.get("on") or data[True]
                option = triggers["workflow_call"]["inputs"]["shard_gfx1250"]
                self.assertEqual(option["type"], "boolean")
                self.assertIs(option["default"], False)
                self.assertFalse(option.get("required", False))

    def test_all_math_paths_forward_the_opt_in(self):
        # A per-family job can call the artifact workflow directly, bypassing
        # the shared build workflow. A missing input silently runs on one CPU host.
        staged = "./.github/workflows/multi_arch_build_portable_linux.yml"
        artifacts = "./.github/workflows/multi_arch_build_portable_linux_artifacts.yml"
        paths = set()
        for workflow in (
            "multi_arch_ci_linux.yml",
            "multi_arch_build_portable_linux.yml",
        ):
            jobs = load_workflow(WORKFLOWS_DIR / workflow)["jobs"]
            for name, job in jobs.items():
                target = job.get("uses")
                inputs = job.get("with", {})
                if target == staged or (
                    target == artifacts and inputs.get("stage_name") == "math-libs"
                ):
                    with self.subTest(workflow=workflow, job=name):
                        self.assertEqual(
                            inputs.get("shard_gfx1250"), "${{ inputs.shard_gfx1250 }}"
                        )
                    paths.add(target)
        self.assertEqual(paths, {staged, artifacts})


if __name__ == "__main__":
    unittest.main()
