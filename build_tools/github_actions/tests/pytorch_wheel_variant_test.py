# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent.parent))

import pytorch_wheel_variant
from pytorch_wheel_variant import plan_for

PYTORCH_BUILDER_DIR = (
    Path(__file__).resolve().parents[3] / "external-builds" / "pytorch"
)


class TorchWheelPlanTest(unittest.TestCase):
    def test_release_keeps_companions(self):
        plan = plan_for("release")

        self.assertEqual(
            plan.companions, {"torchaudio", "torchvision", "triton", "apex"}
        )
        self.assertEqual(plan.build_variant_arg, "")
        self.assertEqual(plan.companion_args, "")
        self.assertTrue(plan.split_torchvision)
        self.assertEqual(plan.versions_args, "")

    def test_empty_variant_is_a_normal_build(self):
        plan = plan_for("  ")

        self.assertEqual(plan.build_variant_arg, "")
        self.assertEqual(plan.companion_args, "")
        self.assertEqual(plan.versions_args, "")

    def test_asan_variants_build_torch_and_the_supported_companions(self):
        for variant in ("asan", "asan-debug", "host-asan", "host-asan-debug"):
            with self.subTest(variant=variant):
                plan = plan_for(variant)

                self.assertEqual(plan.companions, plan_for("release").companions)
                self.assertEqual(plan.build_variant_arg, f"--build-variant={variant}")
                self.assertEqual(
                    plan.companion_args,
                    "--build-pytorch-audio --build-pytorch-vision "
                    "--build-triton --build-apex",
                )
                self.assertEqual(
                    plan.flash_attention_args, "--no-enable-pytorch-flash-attention"
                )
                self.assertTrue(plan.split_torchvision)
                self.assertEqual(plan.versions_args, "")

    def test_release_leaves_flash_attention_to_the_builder(self):
        self.assertEqual(plan_for("release").flash_attention_args, "")

    def test_a_sanitizer_build_without_triton_leaves_flash_attention_alone(self):
        plan = pytorch_wheel_variant.TorchWheelPlan(
            companions=frozenset({"torchaudio"}),
            build_variant_arg="--build-variant=asan",
        )

        self.assertEqual(plan.flash_attention_args, "")

    def test_a_variant_with_no_companions_is_torch_only(self):
        plan = pytorch_wheel_variant.TorchWheelPlan(
            companions=frozenset(), build_variant_arg="--build-variant=asan"
        )

        self.assertEqual(plan.companion_args, "")
        self.assertEqual(plan.versions_args, "--torch-only")

    def test_asan_companions_match_the_wheel_builder(self):
        sys.path.insert(0, os.fspath(PYTORCH_BUILDER_DIR))
        try:
            from setup_pytorch_sanitizer import SANITIZERS
        finally:
            sys.path.remove(os.fspath(PYTORCH_BUILDER_DIR))

        flag_to_attr = {
            "--build-pytorch-audio": "build_pytorch_audio",
            "--build-pytorch-vision": "build_pytorch_vision",
            "--build-triton": "build_triton",
            "--build-apex": "build_apex",
        }
        planned = {
            flag_to_attr[flag] for flag in plan_for("asan").companion_args.split()
        }

        self.assertEqual(planned, SANITIZERS["asan"].companions)

    def test_unsupported_variants_are_rejected(self):
        for variant in ("tsan", "lsan", "asann"):
            with self.subTest(variant=variant):
                with self.assertRaisesRegex(ValueError, "unsupported build variant"):
                    plan_for(variant)

    def test_variant_with_whitespace_is_rejected(self):
        for variant in ("asan debug", "asan\nFOO=bar"):
            with self.subTest(variant=variant):
                with self.assertRaises(ValueError):
                    plan_for(variant)

    def test_github_env_records_a_host_asan_plan(self):
        plan = plan_for("host-asan")
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / "github_env"

            pytorch_wheel_variant.write_github_env(plan, env_file)
            text = env_file.read_text(encoding="utf-8")

        self.assertIn("PYTORCH_BUILD_VARIANT_ARG=--build-variant=host-asan\n", text)
        self.assertIn(
            "PYTORCH_COMPANION_ARGS=--build-pytorch-audio "
            "--build-pytorch-vision --build-triton --build-apex\n",
            text,
        )
        self.assertIn(
            "PYTORCH_FLASH_ATTENTION_ARGS=--no-enable-pytorch-flash-attention\n", text
        )
        self.assertIn("PYTORCH_SPLIT_TORCHVISION=true\n", text)
        self.assertIn("PYTORCH_VERSIONS_ARGS=\n", text)
        for built in ("TORCHAUDIO", "TORCHVISION", "TRITON", "APEX"):
            self.assertIn(f"PYTORCH_BUILD_{built}=true\n", text)

    def test_github_env_records_a_release_plan(self):
        plan = plan_for("release")
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / "github_env"

            pytorch_wheel_variant.write_github_env(plan, env_file)
            text = env_file.read_text(encoding="utf-8")

        self.assertIn("PYTORCH_COMPANION_ARGS=\n", text)
        self.assertIn("PYTORCH_FLASH_ATTENTION_ARGS=\n", text)
        self.assertIn("PYTORCH_VERSIONS_ARGS=\n", text)
        for project in ("TORCHAUDIO", "TORCHVISION", "TRITON", "APEX"):
            self.assertIn(f"PYTORCH_BUILD_{project}=true\n", text)


if __name__ == "__main__":
    unittest.main()
