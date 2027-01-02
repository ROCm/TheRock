#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Test when subproject fingerprints should match, change, or become invalid.

Fingerprints identify build inputs so cached artifacts can be reused. These
tests check both sides of that decision: equivalent inputs should keep the same
fingerprint, while meaningful changes must not silently reuse the old one.

The cases cover:
- Configuring the same inputs in different build directories keeps fingerprints
  stable, including when selecting a compiler built by another subproject.
- Changing dependency contents, flags, build type, external paths, or fetch
  options changes the affected fingerprints.
- Editing tracked source files invalidates their fingerprints. An unrelated
  edit does not invalidate a downloaded source's fingerprint.

Small CMake projects exercise the real build-system code without a compiler,
ROCm submodules, or network downloads. They check fingerprints, not generated
file contents or internal path variables. Real builds validate that the build
configuration works; artifact reuse needs separate integration coverage.

TODO: Extend coverage to the real superproject configured in two build directories,
comparing subproject and artifact fingerprints while accounting for artifacts
that intentionally have no fingerprint.
TODO: Test reuse of real artifacts in another build tree, including installed
consumers that must work after the original build tree is removed.
"""

import shutil
import subprocess
import tarfile
import tempfile
import textwrap
import unittest
from pathlib import Path

from therock_fingerprint_test_utils import (
    FingerprintTestCase,
    ProjectFingerprints,
    cmake_project_setup,
    write,
)

THEROCK_ROOT = Path(__file__).resolve().parents[2]

# The subset of TheRock's CMake modules that therock_subproject.cmake needs to
# be usable outside the superproject.
HARNESS_INCLUDES = (
    "therock_globals",
    "therock_sanitizers",
    "therock_flag_utils",
    "therock_default_targets",
    "therock_subproject",
)

# Stable fingerprint of the simulated downloaded source.
SMREV = "0123456789abcdef"
FINGERPRINT_PROJECTS = ("downloaded_project", "tracked_project")


def write_file(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(contents), encoding="utf-8")


def write_source_project(source_dir: Path, project: str) -> None:
    """Writes a minimal project that a subproject can use as its source."""
    write_file(
        source_dir / "CMakeLists.txt",
        f"""
        cmake_minimum_required(VERSION 3.25)
        project({project} NONE)
        """,
    )


def write_fixture(repo_dir: Path) -> None:
    """Writes a repository with a downloaded source and a tracked source.

    The layout mirrors TheRock, whose `build/` directory is ignored:
      CMakeLists.txt, unrelated.txt   tracked
      tracked_src/                    tracked source directory
      build/downloaded/source         ignored, downloaded source
      build/downloaded/.source.smrev  its stable fingerprint
    """
    includes = "\n".join(f"include({name})" for name in HARNESS_INCLUDES)
    write_file(
        repo_dir / "CMakeLists.txt",
        f"""
        cmake_minimum_required(VERSION 3.25)
        project(therock_subproject_fprint_git_harness NONE)

        set(THEROCK_SOURCE_DIR "{THEROCK_ROOT.as_posix()}")
        set(THEROCK_BINARY_DIR "${{CMAKE_BINARY_DIR}}")
        list(APPEND CMAKE_MODULE_PATH "${{THEROCK_SOURCE_DIR}}/cmake")
        find_package(Python3 COMPONENTS Interpreter REQUIRED)

        # therock_subproject.cmake fingerprints this file. The harness
        # declares no flags, so an empty state file is enough.
        set(ROCM_BUILD_FLAGS_STATE_FILE "${{CMAKE_BINARY_DIR}}/rocm_build_flags_state.cmake")
        file(WRITE "${{ROCM_BUILD_FLAGS_STATE_FILE}}" "# no flags\\n")

        {includes}

        therock_cmake_subproject_declare(downloaded_project
          EXTERNAL_SOURCE_DIR "${{CMAKE_CURRENT_SOURCE_DIR}}/build/downloaded/source"
          BINARY_DIR "${{CMAKE_CURRENT_BINARY_DIR}}/downloaded"
        )
        therock_cmake_subproject_activate(downloaded_project)

        therock_cmake_subproject_declare(tracked_project
          EXTERNAL_SOURCE_DIR "${{CMAKE_CURRENT_SOURCE_DIR}}/tracked_src"
          BINARY_DIR "${{CMAKE_CURRENT_BINARY_DIR}}/tracked"
        )
        therock_cmake_subproject_activate(tracked_project)

        # Record each fingerprint ("" means it could not be computed).
        foreach(_project downloaded_project tracked_project)
          get_target_property(_fprint "${{_project}}" THEROCK_FPRINT)
          if(NOT _fprint)
            set(_fprint "")
          endif()
          file(WRITE "${{CMAKE_BINARY_DIR}}/${{_project}}.fprint" "${{_fprint}}")
        endforeach()
        """,
    )
    write_file(repo_dir / ".gitignore", "build/\n")
    write_file(repo_dir / "unrelated.txt", "unrelated\n")
    write_file(repo_dir / "tracked_src" / "lib.txt", "source\n")
    write_source_project(repo_dir / "tracked_src", "tracked_project")
    write_source_project(
        repo_dir / "build" / "downloaded" / "source", "downloaded_project"
    )
    (repo_dir / "build" / "downloaded" / ".source.smrev").write_text(SMREV)


def run_command(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        args,
        cwd=cwd,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if result.returncode != 0:
        raise AssertionError(f"Command failed: {' '.join(args)}\n{result.stdout}")
    return result


def git(repo_dir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Runs git with a fixed identity, independent of the user's git config."""
    return run_command(
        "git",
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "-c",
        "commit.gpgsign=false",
        *args,
        cwd=repo_dir,
    )


def configure(source_dir: Path, build_dir: Path) -> None:
    run_command(
        "cmake",
        "-S",
        str(source_dir),
        "-B",
        str(build_dir),
        "-GNinja",
        cwd=source_dir,
    )


def read_fingerprints(build_dir: Path) -> dict[str, str]:
    """Returns each project's fingerprint; "" means none could be computed."""
    return {
        project: (build_dir / f"{project}.fprint").read_text(encoding="utf-8")
        for project in FINGERPRINT_PROJECTS
    }


@unittest.skipIf(shutil.which("git") is None, "git is not available")
class SubprojectFprintGitTest(unittest.TestCase):
    """Exercises fingerprints of downloaded and tracked sources."""

    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.source_dir = Path(temp_dir.name)
        self.build_dir = self.source_dir / "build" / "out"
        write_fixture(self.source_dir)
        git(self.source_dir, "init", "-q")
        git(self.source_dir, "add", "-A")
        git(self.source_dir, "commit", "-q", "--no-verify", "-m", "initial")

    def configure_and_read(self) -> dict[str, str]:
        configure(self.source_dir, self.build_dir)
        return read_fingerprints(self.build_dir)

    def test_clean_tree_has_valid_fingerprints(self) -> None:
        """Both a downloaded and a tracked source get a fingerprint."""
        fingerprints = self.configure_and_read()

        self.assertTrue(fingerprints["downloaded_project"])
        self.assertTrue(fingerprints["tracked_project"])

    def test_unrelated_edit_keeps_downloaded_source_fingerprint(self) -> None:
        """Editing a tracked file that no source uses must not drop the fingerprint."""
        clean = self.configure_and_read()

        (self.source_dir / "unrelated.txt").write_text("edited\n")
        dirty = self.configure_and_read()

        self.assertTrue(dirty["downloaded_project"])
        self.assertEqual(dirty["downloaded_project"], clean["downloaded_project"])

    def test_edit_inside_tracked_source_invalidates_its_fingerprint(self) -> None:
        """A real change to a tracked source must still be detected as dirty."""
        self.assertTrue(self.configure_and_read()["tracked_project"])

        (self.source_dir / "tracked_src" / "lib.txt").write_text("edited\n")
        fingerprints = self.configure_and_read()

        self.assertFalse(fingerprints["tracked_project"])


class BuildInputFingerprintTest(FingerprintTestCase):
    required_tools = ("cmake", "ninja")

    def setUp(self) -> None:
        super().setUp()
        self.source = self.root / "source"
        self.builds = (self.root / "build a", self.root / "nested" / "build b")
        write(
            self.source / "CMakeLists.txt",
            cmake_project_setup("build_input_fingerprints")
            + """
            file(WRITE "${ROCM_BUILD_FLAGS_STATE_FILE}" "# ${TEST_FLAG_CONTENT}\n")
            foreach(_name dep amd-llvm hip-clr consumer)
              set(_options)
              if(_name STREQUAL "consumer")
                list(APPEND _options RUNTIME_DEPS dep
                  COMPILER_TOOLCHAIN "${TEST_TOOLCHAIN}")
              endif()
              therock_cmake_subproject_declare(${_name}
                EXTERNAL_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/${_name}"
                BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/${_name}"
                FPRINT_SOURCE_HASH
                DISABLE_AMDGPU_TARGETS
                NO_MERGE_COMPILE_COMMANDS
                INTERFACE_INCLUDE_DIRS include ${TEST_EXTERNAL_INCLUDE}
                INTERFACE_LINK_DIRS lib
                INTERFACE_PROGRAM_DIRS bin
                INTERFACE_PKG_CONFIG_DIRS lib/pkgconfig
                ${_options}
              )
              if(_name STREQUAL "dep")
                therock_cmake_subproject_provide_package(dep
                  PathFixture lib/cmake/PathFixture)
              endif()
              therock_cmake_subproject_activate(${_name})
              get_target_property(_fprint ${_name} THEROCK_FPRINT)
              file(WRITE "${CMAKE_BINARY_DIR}/${_name}.fprint" "${_fprint}")
            endforeach()
            """,
        )
        for name in ("dep", "amd-llvm", "hip-clr", "consumer"):
            write(self.source / name / "payload.txt", "payload\n")
            write(
                self.source / name / "CMakeLists.txt",
                """
                cmake_minimum_required(VERSION 3.25)
                project(fixture NONE)
                """,
            )

    def configure(self, build: Path, *args: str) -> ProjectFingerprints:
        self.run_command(
            "cmake",
            "-S",
            self.source,
            "-B",
            build,
            "-GNinja",
            "-DCMAKE_BUILD_TYPE=Release",
            *args,
        )
        fingerprints = {
            path.stem: path.read_text(encoding="utf-8").strip()
            for path in build.glob("*.fprint")
        }
        self.assertTrue(fingerprints)
        for name, fingerprint in fingerprints.items():
            self.assertRegex(fingerprint, r"^[0-9a-f]{64}$", name)
        return fingerprints

    def test_build_directory_does_not_change_fingerprints(self) -> None:
        """The same inputs produce matching fingerprints in different build trees.

        This holds for the default compiler and compilers built by subprojects,
        including when reconfiguring an existing build tree.
        """
        for toolchain in ("", "amd-llvm", "amd-hip"):
            with self.subTest(toolchain=toolchain):
                args = (f"-DTEST_TOOLCHAIN={toolchain}",)
                first, second = self.builds
                fingerprints = self.configure(first, *args)
                self.assertEqual(
                    set(fingerprints), {"dep", "amd-llvm", "hip-clr", "consumer"}
                )
                self.assertEqual(fingerprints, self.configure(second, *args))
                self.assertEqual(fingerprints, self.configure(first, *args))

    def test_compiler_selection_changes_consumer_fingerprint(self) -> None:
        """Selecting a different compiler changes the consumer's fingerprint.

        Projects whose compiler selection has not changed keep their fingerprints.
        """
        fingerprints = [
            self.configure(self.builds[0], f"-DTEST_TOOLCHAIN={toolchain}")
            for toolchain in ("", "amd-llvm", "amd-hip")
        ]
        self.assertEqual(len({result["consumer"] for result in fingerprints}), 3)
        for name in ("dep", "amd-llvm", "hip-clr"):
            self.assertEqual(len({result[name] for result in fingerprints}), 1, name)

    def test_external_paths_remain_significant(self) -> None:
        """Different external include directories change the consumer's fingerprint.

        Sharing a textual prefix with the build directory does not make an
        external directory part of that build tree.
        """
        build = self.builds[0]
        fingerprints = []
        for suffix in ("-external-a", "-external-b"):
            external = Path(str(build) + suffix) / "include"
            fingerprints.append(
                self.configure(build, f"-DTEST_EXTERNAL_INCLUDE={external.as_posix()}")
            )
        self.assertNotEqual(fingerprints[0]["consumer"], fingerprints[1]["consumer"])

    def test_dependency_content_changes_propagate(self) -> None:
        """A source edit changes its project's fingerprint and its consumer's.

        Projects that do not depend on the edited source keep their fingerprints.
        """
        build = self.builds[0]
        before = self.configure(build)
        write(self.source / "dep" / "payload.txt", "changed\n")
        after = self.configure(build)
        self.assertEqual(
            {name for name in before if before[name] != after[name]},
            {"dep", "consumer"},
        )

    def test_build_type_remains_significant(self) -> None:
        """Release and Debug configurations must not share fingerprints."""
        build = self.builds[0]
        before = self.configure(build)
        after = self.configure(build, "-DCMAKE_BUILD_TYPE=Debug")
        for name in before:
            self.assertNotEqual(before[name], after[name], name)

    def test_flag_file_contents_remain_significant(self) -> None:
        """Changing the shared flag file changes every project's fingerprint.

        The path stays the same; its contents must still contribute to the key.
        """
        build = self.builds[0]
        before = self.configure(build)
        after = self.configure(build, "-DTEST_FLAG_CONTENT=changed")
        for name in before:
            self.assertNotEqual(before[name], after[name], name)

    def create_fetch_fixture(self) -> None:
        """Declare a fetched subproject using a local archive, without fetching it."""
        archive = self.source / "payload.tar"
        with tarfile.open(archive, "w") as output:
            output.add(self.source / "dep", arcname="payload")
        write(
            self.source / "CMakeLists.txt",
            cmake_project_setup("fetch_paths")
            + """
            set(_source "${CMAKE_BINARY_DIR}/downloaded")
            file(MAKE_DIRECTORY "${_source}")
            file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/payload.tar" _hash)
            therock_subproject_fetch(download
              SOURCE_DIR "${_source}"
              PREFIX "${CMAKE_BINARY_DIR}/fetch"
              URL "${CMAKE_CURRENT_SOURCE_DIR}/payload.tar"
              URL_HASH "SHA256=${_hash}"
              PATCH_COMMAND "${CMAKE_COMMAND}" -E echo "${TEST_FETCH_OPTION}"
              CMAKE_PROJECT
            )
            therock_cmake_subproject_declare(fetched
              EXTERNAL_SOURCE_DIR "${_source}"
              BINARY_DIR "${CMAKE_BINARY_DIR}/fetched"
              DISABLE_AMDGPU_TARGETS
              NO_MERGE_COMPILE_COMMANDS
            )
            therock_cmake_subproject_activate(fetched)
            get_target_property(_fprint fetched THEROCK_FPRINT)
            file(WRITE "${CMAKE_BINARY_DIR}/fetched.fprint" "${_fprint}")
            """,
        )

    def test_build_directory_does_not_change_fetched_source_fingerprint(self) -> None:
        """Identical fetch inputs keep their fingerprint across build directories.

        The archive and checksum stay fixed; only the download and build
        directories change. This checks configuration without running the fetch.
        """
        self.create_fetch_fixture()
        first, second = self.builds
        self.assertEqual(self.configure(first), self.configure(second))

    def test_patch_command_changes_fetched_source_fingerprint(self) -> None:
        """Changing a patch-command argument changes the fetched project's key.

        The archive, checksum, and build directory stay fixed. The command is
        fingerprinted at configuration time, not executed by this test.
        """
        self.create_fetch_fixture()
        build = self.builds[0]
        before = self.configure(build)
        self.assertNotEqual(
            before, self.configure(build, "-DTEST_FETCH_OPTION=changed")
        )


if __name__ == "__main__":
    unittest.main()
