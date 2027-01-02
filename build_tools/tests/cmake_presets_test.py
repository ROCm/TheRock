#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for settings that CMakePresets.json must keep consistent."""

import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class SanitizerPresetsTest(unittest.TestCase):
    """Checks the presets that turn on THEROCK_SANITIZER."""

    def test_host_blas_is_not_instrumented(self) -> None:
        """Sub-projects built with amd-llvm get THEROCK_SANITIZER by default.

        host-blas uses that toolchain for its OpenMP runtime only, so each
        sanitizer preset must turn instrumentation off for both builds.
        """
        presets = json.loads((REPO_ROOT / "CMakePresets.json").read_text())
        sanitizer_presets = {
            preset["name"]: preset["cacheVariables"]
            for preset in presets["configurePresets"]
            if preset.get("cacheVariables", {}).get("THEROCK_SANITIZER")
        }
        self.assertTrue(sanitizer_presets)
        for name, cache_variables in sanitizer_presets.items():
            for project in ("therock-host-blas", "therock-host-blas64"):
                with self.subTest(preset=name, project=project):
                    self.assertEqual(cache_variables.get(f"{project}_SANITIZER"), "OFF")


if __name__ == "__main__":
    unittest.main()
