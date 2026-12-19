#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Test that configure arguments prevent reuse of incompatible cached artifacts.

Changing a subproject's arguments must change its fingerprint and those of its
dependents, while leaving unrelated subprojects unaffected. The tests also run
child configuration to check that the requested values actually take effect.
Strings that happen to contain build-directory paths remain meaningful inputs;
they must not be silently rewritten just to make fingerprints match.

Coverage includes declared `CMAKE_ARGS`, per-subproject overrides, argument
ordering, and empty values. Generator expressions cannot yet be fingerprinted
reliably because their values are evaluated later, so they invalidate the
fingerprint instead.

A small CMake project supplies an argument recipient, a dependent, and an
unrelated control. It uses the real build-system code and shared test helpers,
without a compiler or ROCm submodules.
"""

import unittest
from pathlib import Path

from therock_fingerprint_test_utils import (
    FingerprintTestCase,
    ProjectFingerprints,
    cmake_project_setup,
    write,
)

PROJECTS = ("args_source", "args_consumer", "args_control")


class CMakeArgumentFingerprintTest(FingerprintTestCase):
    required_tools = ("cmake", "ninja")

    def setUp(self) -> None:
        super().setUp()
        self.source = self.root / "source"
        self.build = self.root / "build"
        write(
            self.source / "CMakeLists.txt",
            f"""
            {cmake_project_setup("argument_fingerprints")}
            set(DECLARED_ARGS "" CACHE STRING "Declared configure arguments")
            option(IMPORT_STAGE "Exercise prebuilt fingerprint calculation" OFF)
            set(TEST_ARG_VALUE "" CACHE STRING "Value of a target property")
            foreach(_name args_source args_consumer args_control)
              set(_args)
              set(_deps)
              if(_name STREQUAL "args_source")
                set(_args ${{DECLARED_ARGS}})
              elseif(_name STREQUAL "args_consumer")
                set(_deps RUNTIME_DEPS args_source)
              endif()
              therock_cmake_subproject_declare(${{_name}}
                EXTERNAL_SOURCE_DIR "${{CMAKE_CURRENT_SOURCE_DIR}}/${{_name}}"
                BINARY_DIR "${{CMAKE_CURRENT_BINARY_DIR}}/${{_name}}"
                FPRINT_SOURCE_HASH
                DISABLE_AMDGPU_TARGETS
                NO_MERGE_COMPILE_COMMANDS
                CMAKE_ARGS ${{_args}}
                ${{_deps}}
              )
              # Only a generator expression reads this, so it is not in the
              # argument text.
              set_target_properties(${{_name}} PROPERTIES
                TEST_ARG_VALUE "${{TEST_ARG_VALUE}}")
              get_target_property(_stage ${{_name}} THEROCK_STAGE_DIR)
              if(_name STREQUAL "args_source" AND IMPORT_STAGE)
                file(WRITE "${{_stage}}.prebuilt" "test stage\\n")
              endif()
              therock_cmake_subproject_activate(${{_name}})
              get_target_property(_fprint ${{_name}} THEROCK_FPRINT)
              get_target_property(_inner ${{_name}} THEROCK_BINARY_DIR)
              file(WRITE "${{CMAKE_BINARY_DIR}}/${{_name}}.fprint" "${{_fprint}}")
              file(WRITE "${{CMAKE_BINARY_DIR}}/${{_name}}.inner" "${{_inner}}")
            endforeach()
            """,
        )
        for name in PROJECTS:
            write(
                self.source / name / "CMakeLists.txt",
                """
                cmake_minimum_required(VERSION 3.25)
                project(argument_output NONE)
                if(DEFINED VALUE)
                  set(_value "${VALUE}")
                else()
                  set(_value "<unset>")
                endif()
                file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/probe.txt" "${_value}\\n")
                install(FILES "${CMAKE_CURRENT_BINARY_DIR}/probe.txt" DESTINATION share)
                """,
            )

    def configure(
        self,
        declared: tuple[str, ...] = (),
        overrides: tuple[str, ...] = (),
        *,
        prebuilt: bool = False,
        property_value: str = "",
        invalid: tuple[str, ...] = (),
    ) -> ProjectFingerprints:
        self.run_command(
            "cmake",
            "-S",
            self.source,
            "-B",
            self.build,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DDECLARED_ARGS:STRING=" + ";".join(declared),
            "-Dargs_source_CMAKE_ARGS:STRING=" + ";".join(overrides),
            "-DIMPORT_STAGE:BOOL=" + ("ON" if prebuilt else "OFF"),
            "-DTEST_ARG_VALUE:STRING=" + property_value,
        )
        fingerprints = {
            name: (self.build / f"{name}.fprint").read_text(encoding="utf-8").strip()
            for name in PROJECTS
        }
        for name, fingerprint in fingerprints.items():
            if name in invalid:
                self.assertEqual(fingerprint, "", name)
            else:
                self.assertRegex(fingerprint, r"^[0-9a-f]{64}$", name)
        return fingerprints

    def configured_output(self) -> str:
        self.run_command(
            "cmake", "--build", self.build, "--target", "args_source+configure"
        )
        inner_build = Path(
            (self.build / "args_source.inner").read_text(encoding="utf-8")
        )
        return (inner_build / "probe.txt").read_text(encoding="utf-8")

    def assert_propagation(
        self, before: ProjectFingerprints, after: ProjectFingerprints
    ) -> None:
        changed = {name for name in PROJECTS if before[name] != after[name]}
        self.assertEqual(changed, {"args_source", "args_consumer"})

    def test_declared_argument_changes_output_and_dependency_fingerprints(self) -> None:
        """A changed argument changes the subproject and its dependent, not others."""
        baseline = self.configure(("-DVALUE=baseline",))
        self.assertEqual(self.configured_output(), "baseline\n")
        changed = self.configure(("-DVALUE=changed",))
        self.assertEqual(self.configured_output(), "changed\n")
        self.assert_propagation(baseline, changed)
        self.assertEqual(changed, self.configure(("-DVALUE=changed",)))
        self.assertEqual(baseline, self.configure(("-DVALUE=baseline",)))

    def test_per_project_override_reaches_output_and_fingerprint(self) -> None:
        """A `<name>_CMAKE_ARGS` override counts like a declared argument."""
        declared = ("-DVALUE=declared",)
        baseline = self.configure(declared=declared, overrides=("-DVALUE=first",))
        self.assertEqual(self.configured_output(), "first\n")
        changed = self.configure(declared=declared, overrides=("-DVALUE=second",))
        self.assertEqual(self.configured_output(), "second\n")
        self.assert_propagation(baseline, changed)
        self.assertEqual(
            baseline, self.configure(declared=declared, overrides=("-DVALUE=first",))
        )

    def test_duplicate_argument_order_preserves_last_value_precedence(self) -> None:
        """Reordering repeated arguments counts, because the last value wins."""
        first = ("-DVALUE=first", "-DVALUE=second")
        baseline = self.configure(first)
        self.assertEqual(self.configured_output(), "second\n")
        changed = self.configure(tuple(reversed(first)))
        self.assertEqual(self.configured_output(), "first\n")
        self.assert_propagation(baseline, changed)
        self.assertEqual(baseline, self.configure(first))

    def test_build_path_literals_are_not_normalized(self) -> None:
        """Opaque arguments remain distinct even when they resemble build paths."""
        values = (
            self.build.as_posix() + "/literal",
            "BUILD:literal",
            self.build.as_posix() + "-external/literal",
            "BUILD:-external/literal",
        )
        fingerprints = []
        for value in values:
            with self.subTest(value=value):
                fingerprints.append(self.configure((f"-DVALUE={value}",)))
                self.assertEqual(self.configured_output(), value + "\n")
        for name in ("args_source", "args_consumer"):
            self.assertEqual(
                len({result[name] for result in fingerprints}), len(values)
            )
        self.assertEqual(len({result["args_control"] for result in fingerprints}), 1)

    def test_argument_removal_and_restoration(self) -> None:
        """Adding an argument changes fingerprints; removing it restores them."""
        baseline = self.configure()
        changed = self.configure(("-DVALUE=added",))
        self.assert_propagation(baseline, changed)
        self.assertEqual(baseline, self.configure())

    def test_explicit_empty_value_is_distinct_from_no_argument(self) -> None:
        """`-DVALUE=` is a different argument from no argument at all."""
        baseline = self.configure()
        changed = self.configure(("-DVALUE=",))
        self.assert_propagation(baseline, changed)
        self.assertEqual(baseline, self.configure())

    def test_prebuilt_stage_still_accounts_for_requested_arguments(self) -> None:
        """Arguments count even when the subproject is imported as prebuilt."""
        baseline = self.configure(("-DVALUE=baseline",), prebuilt=True)
        changed = self.configure(("-DVALUE=changed",), prebuilt=True)
        self.assert_propagation(baseline, changed)
        self.assertEqual(baseline, self.configure(("-DVALUE=baseline",), prebuilt=True))

    def test_generator_expression_with_unknown_value_invalidates_fingerprint(
        self,
    ) -> None:
        """Other generator expressions make the fingerprint invalid.

        The argument text stays the same while the property it reads changes,
        and CMake evaluates it after fingerprints are computed, so the text
        cannot identify the value.
        """
        unknown = ("-DVALUE=$<TARGET_PROPERTY:args_source,TEST_ARG_VALUE>",)
        invalid = ("args_source", "args_consumer")
        baseline = self.configure()
        first = self.configure(unknown, property_value="first", invalid=invalid)
        self.assertEqual(self.configured_output(), "first\n")
        self.configure(unknown, property_value="second", invalid=invalid)
        self.assertEqual(self.configured_output(), "second\n")
        self.assertEqual(first["args_control"], baseline["args_control"])
        self.assertEqual(baseline, self.configure())


if __name__ == "__main__":
    unittest.main()
