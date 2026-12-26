# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent.parent))

import run_torchvision_tests


class KeywordExpressionTest(unittest.TestCase):
    def test_no_skips_selects_cuda_cases(self):
        with mock.patch.object(run_torchvision_tests, "skip_tests", {}):
            self.assertEqual(
                run_torchvision_tests.keyword_expression(["gfx942"]), "cuda"
            )

    def test_skips_common_and_matching_arch_sections(self):
        fixture = {
            "common": {"functional_tensor": ["test_a"]},
            "gfx94": {"transforms_tensor": ["test_b", "test_a"]},
            "gfx120": {"functional_tensor": ["test_c"]},
        }
        with mock.patch.object(run_torchvision_tests, "skip_tests", fixture):
            self.assertEqual(
                run_torchvision_tests.keyword_expression(["gfx942"]),
                "cuda and not test_a and not test_b",
            )
            self.assertEqual(
                run_torchvision_tests.keyword_expression(["gfx1201"]),
                "cuda and not test_a and not test_c",
            )


class SkipListTest(unittest.TestCase):
    def test_entries_are_test_names(self):
        for section, modules in run_torchvision_tests.skip_tests.items():
            with self.subTest(section=section):
                self.assertIsInstance(section, str)
                self.assertIsInstance(modules, dict)
                for module_name, tests in modules.items():
                    self.assertIsInstance(module_name, str)
                    self.assertIsInstance(tests, (list, set, tuple))
                    for name in tests:
                        # Anything else would change the meaning of the -k expression.
                        self.assertTrue(name.isidentifier(), name)


class MainTest(unittest.TestCase):
    def run_main(self, returncodes: list[int]):
        with tempfile.TemporaryDirectory() as tmp:
            vision_dir = Path(tmp)
            (vision_dir / "test").mkdir()
            with (
                mock.patch.object(
                    run_torchvision_tests, "reconcile_agent_visibility_env"
                ),
                mock.patch.object(
                    run_torchvision_tests,
                    "configure_gpu_visibility",
                    return_value=["gfx942"],
                ) as configure_gpus,
                mock.patch.object(
                    run_torchvision_tests.subprocess,
                    "run",
                    side_effect=[mock.Mock(returncode=rc) for rc in returncodes],
                ) as run,
            ):
                returncode = run_torchvision_tests.main(
                    [
                        "--vision-dir",
                        os.fspath(vision_dir),
                        "--amdgpu-family",
                        "gfx94X-dcgpu",
                        "--",
                        "-x",
                    ]
                )
        configure_gpus.assert_called_once_with(
            "gfx94X-dcgpu", device_query="unique", gpu_policy="single"
        )
        return returncode, run.call_args_list, vision_dir / "test"

    def test_runs_preflight_then_pytest_from_test_dir(self):
        returncode, calls, test_dir = self.run_main([0, 1])

        self.assertEqual(returncode, 1)
        preflight, pytest = calls
        self.assertEqual(preflight.kwargs["cwd"], test_dir)
        self.assertEqual(pytest.kwargs["cwd"], test_dir)
        self.assertEqual(
            pytest.args[0][1:],
            [
                "-m",
                "pytest",
                "test_functional_tensor.py",
                "test_transforms_tensor.py",
                "-k",
                run_torchvision_tests.keyword_expression(["gfx942"]),
                "-x",
            ],
        )

    def test_preflight_failure_skips_pytest(self):
        returncode, calls, _ = self.run_main([3])

        self.assertEqual(returncode, 3)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
