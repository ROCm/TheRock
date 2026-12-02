# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os
import sys
import unittest
from pathlib import Path

from packaging.requirements import Requirement

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent.parent))

from build_prod_wheels import WINDOWS_BUILD_CONSTRAINTS, pip_constraint_args


def read_constraints() -> dict[str, Requirement]:
    constraints = {}
    for line in WINDOWS_BUILD_CONSTRAINTS.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            requirement = Requirement(line)
            constraints[requirement.name] = requirement
    return constraints


class PipConstraintArgsTest(unittest.TestCase):
    def test_windows_passes_the_constraints_file(self):
        self.assertEqual(
            pip_constraint_args(True),
            ["--constraint", os.fspath(WINDOWS_BUILD_CONSTRAINTS)],
        )

    def test_other_platforms_are_unconstrained(self):
        self.assertEqual(pip_constraint_args(False), [])


class WindowsBuildConstraintsTest(unittest.TestCase):
    def test_cmake_4_5_is_excluded(self):
        # CMake 4.5 rejects the clang-cl + clang++ mix (ROCm/TheRock#10421).
        cmake = read_constraints()["cmake"]
        self.assertFalse(cmake.specifier.contains("4.5.0"))
        self.assertFalse(cmake.specifier.contains("4.5.1"))

    def test_release_branch_cmake_pins_stay_installable(self):
        cmake = read_constraints()["cmake"]
        for pinned in ("4.4.0", "4.4.2", "4.4.4", "4.4.5"):
            with self.subTest(version=pinned):
                self.assertTrue(cmake.specifier.contains(pinned))


if __name__ == "__main__":
    unittest.main()
