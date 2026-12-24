# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the UBSAN entry point, multi_arch_ci_ubsan.yml."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from amdgpu_family_matrix import all_build_variants
from configure_ci_labels import get_ci_label_names
from workflow_utils import (
    WORKFLOWS_DIR,
    get_choice_options,
    get_workflow_call_inputs,
    get_workflow_dispatch_inputs,
    get_workflow_job,
    load_workflow,
)

UBSAN_VARIANTS = {v for v in all_build_variants["linux"] if "ubsan" in v}


class WorkflowUbsanTest(unittest.TestCase):
    def setUp(self):
        self.workflow = load_workflow(WORKFLOWS_DIR / "multi_arch_ci_ubsan.yml")
        self.called = load_workflow(WORKFLOWS_DIR / "multi_arch_ci_asan.yml")
        self.passed = get_workflow_job(self.workflow, "ubsan")["with"]

    def test_dispatch_offers_every_ubsan_variant(self):
        self.assertEqual(
            set(get_choice_options(self.workflow, "build_variant")), UBSAN_VARIANTS
        )

    def test_test_artifacts_offers_every_ubsan_variant(self):
        options = get_choice_options(
            load_workflow(WORKFLOWS_DIR / "test_artifacts.yml"), "build_variant"
        )
        self.assertLessEqual(UBSAN_VARIANTS, set(options))

    def test_full_ubsan_is_the_default(self):
        # PyYAML parses the unquoted YAML key `on:` as boolean True.
        inputs = self.workflow[True]["workflow_dispatch"]["inputs"]
        self.assertEqual(inputs["build_variant"]["default"], "ubsan")
        self.assertEqual(
            self.passed["build_variant"], "${{ inputs.build_variant || 'ubsan' }}"
        )

    def test_every_dispatch_input_is_forwarded(self):
        self.assertLessEqual(
            get_workflow_dispatch_inputs(self.workflow), self.passed.keys()
        )
        self.assertLessEqual(self.passed.keys(), get_workflow_call_inputs(self.called))

    def test_opt_in_label_is_defined(self):
        self.assertIn(self.passed["pull_request_opt_in_label"], get_ci_label_names())

    def test_concurrency_group_differs_from_the_called_workflow(self):
        """A shared group would make the called workflow cancel its caller."""
        self.assertNotEqual(
            self.workflow["concurrency"]["group"], self.called["concurrency"]["group"]
        )
        self.assertIn("-entry-", self.workflow["concurrency"]["group"])


if __name__ == "__main__":
    unittest.main()
