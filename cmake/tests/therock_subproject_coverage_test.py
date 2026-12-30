#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Test the linker flags a coverage build adds to a subproject.

An instrumented subproject links the compiler-rt profile runtime, which needs
libdl and libpthread. `-D<PROJECT>_ENABLE_COVERAGE=ON` for a subproject must
therefore add them to that subproject's executable and shared library link
flags, and only to that subproject's. The option itself must still reach the
subproject unchanged.

The fixture has two subprojects, `cov_source` and `cov_control`; the tests turn
coverage on for `cov_source` only. They drive `cmake/therock_subproject.cmake`
through this small superproject, using the shared setup in
`therock_fingerprint_test_utils.py`, so they need no submodules and no
compiler.
"""

import sys
import unittest
from pathlib import Path

from therock_fingerprint_test_utils import (
    FingerprintTestCase,
    cmake_project_setup,
    write,
)

PROJECTS = ("cov_source", "cov_control")
RUNTIME_LIBS = "-ldl -lpthread"


@unittest.skipUnless(sys.platform.startswith("linux"), "coverage CI builds on Linux")
class CoverageLinkFlagsTest(FingerprintTestCase):
    required_tools = ("cmake", "ninja")

    def setUp(self) -> None:
        super().setUp()
        self.source = self.root / "source"
        self.build = self.root / "build"
        write(
            self.source / "CMakeLists.txt",
            f"""
            {cmake_project_setup("coverage_link_flags")}
            foreach(_name {" ".join(PROJECTS)})
              therock_cmake_subproject_declare(${{_name}}
                EXTERNAL_SOURCE_DIR "${{CMAKE_CURRENT_SOURCE_DIR}}/${{_name}}"
                BINARY_DIR "${{CMAKE_CURRENT_BINARY_DIR}}/${{_name}}"
                DISABLE_AMDGPU_TARGETS
                NO_MERGE_COMPILE_COMMANDS
              )
              therock_cmake_subproject_activate(${{_name}})
              get_target_property(_inner ${{_name}} THEROCK_BINARY_DIR)
              file(WRITE "${{CMAKE_BINARY_DIR}}/${{_name}}.inner" "${{_inner}}")
            endforeach()
            """,
        )
        for name in PROJECTS:
            write(
                self.source / name / "CMakeLists.txt",
                f"""
                cmake_minimum_required(VERSION 3.25)
                project(coverage_output NONE)
                file(WRITE "${{CMAKE_CURRENT_BINARY_DIR}}/probe.txt"
                  "COVERAGE=${{{name.upper()}_ENABLE_COVERAGE}}\\n"
                  "EXE=${{CMAKE_EXE_LINKER_FLAGS}}\\n"
                  "SHARED=${{CMAKE_SHARED_LINKER_FLAGS}}\\n")
                install(FILES "${{CMAKE_CURRENT_BINARY_DIR}}/probe.txt" DESTINATION share)
                """,
            )

    def probe(self, *options: str) -> dict[str, dict[str, str]]:
        """Configures the fixture and returns each subproject's probe values."""
        self.run_command(
            "cmake",
            "-S",
            self.source,
            "-B",
            self.build,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            *options,
        )
        results = {}
        for name in PROJECTS:
            self.run_command(
                "cmake", "--build", self.build, "--target", f"{name}+configure"
            )
            inner_build = Path(
                (self.build / f"{name}.inner").read_text(encoding="utf-8")
            )
            probe = (inner_build / "probe.txt").read_text(encoding="utf-8")
            results[name] = dict(line.split("=", 1) for line in probe.splitlines())
        return results

    def assert_runtime_libs(self, values: dict[str, str], expected: bool) -> None:
        for key in ("EXE", "SHARED"):
            self.assertEqual(RUNTIME_LIBS in values[key], expected, values[key])

    def test_coverage_adds_runtime_libraries_to_that_subproject_only(self) -> None:
        results = self.probe("-DCOV_SOURCE_ENABLE_COVERAGE=ON")
        self.assertEqual(results["cov_source"]["COVERAGE"], "ON")
        self.assert_runtime_libs(results["cov_source"], True)
        self.assertEqual(results["cov_control"]["COVERAGE"], "")
        self.assert_runtime_libs(results["cov_control"], False)

    def test_no_coverage_option_adds_nothing(self) -> None:
        results = self.probe()
        for name in PROJECTS:
            with self.subTest(project=name):
                self.assertEqual(results[name]["COVERAGE"], "")
                self.assert_runtime_libs(results[name], False)

    def test_explicit_off_adds_nothing(self) -> None:
        results = self.probe("-DCOV_SOURCE_ENABLE_COVERAGE=OFF")
        self.assertEqual(results["cov_source"]["COVERAGE"], "OFF")
        self.assert_runtime_libs(results["cov_source"], False)


if __name__ == "__main__":
    unittest.main()
