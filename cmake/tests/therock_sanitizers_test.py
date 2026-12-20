#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for therock_sanitizer_configure() in therock_sanitizers.cmake.

Each test writes a temporary CMake project and evaluates the generated
sanitizer stanza with CMake script mode. The add_link_options() command is
captured by a small macro because it is not scriptable; this lets the tests
verify the generated compile flags, link options and GPU_TARGETS handling
without a compiler, generator, GPU, or clang installation.
"""

import shutil
import subprocess
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path

THEROCK_ROOT = Path(__file__).resolve().parents[2]
SANITIZERS_MODULE = THEROCK_ROOT / "cmake" / "therock_sanitizers.cmake"
DEP_PROVIDER_MODULE = THEROCK_ROOT / "cmake" / "therock_subproject_dep_provider.cmake"
ROCGDB_PRE_HOOK = THEROCK_ROOT / "debug-tools" / "pre_hook_rocgdb.cmake"

CMAKE = shutil.which("cmake")

UBSAN_COMPILE_FLAGS = (
    "-fsanitize=undefined -fno-omit-frame-pointer "
    "-fno-sanitize-recover=all -fno-sanitize=vptr"
)
HOST_UBSAN_COMPILE_FLAGS = (
    "-Xarch_host -fsanitize=undefined -Xarch_host -fno-omit-frame-pointer "
    "-Xarch_host -fno-sanitize-recover=all -Xarch_host -fno-sanitize=vptr"
)
ASAN_COMPILE_FLAGS = "-fsanitize=address -fno-omit-frame-pointer"
HOST_ASAN_COMPILE_FLAGS = (
    "-Xarch_host -fsanitize=address -Xarch_host -fno-omit-frame-pointer"
)

SHARED_LIBSAN_ARG = (
    "$<$<AND:$<LINK_LANGUAGE:C,CXX,HIP>,"
    "$<OR:$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:AppleClang>>>"
    ":-shared-libsan>"
)

PROJECT_TEMPLATE = """\
cmake_minimum_required(VERSION 3.25)

# add_link_options() is not scriptable. Capture its arguments so the generated
# stanza can still be evaluated in script mode.
macro(add_link_options)
  set(_therock_test_link_options ${ARGN})
endmacro()

include("@SANITIZERS_MODULE@")
set(CMAKE_CXX_COMPILER "@CXX_COMPILER@")
set(THEROCK_SANITIZER "@SANITIZER@")
@SUBPROJECT_SANITIZER_SETUP@
set(GPU_TARGETS gfx90a gfx942 gfx1100)
set(AMDGPU_TARGETS "${GPU_TARGETS}")
set(CMAKE_HIP_ARCHITECTURES "${GPU_TARGETS}")
set(CMAKE_C_FLAGS_INIT "base-c")
set(CMAKE_CXX_FLAGS_INIT "base-cxx")
set(CMAKE_HIP_FLAGS_INIT "base-hip")
set(CMAKE_REQUIRED_LINK_OPTIONS)

therock_sanitizer_configure(
  _stanza
  _selected
  "@CXX_COMPILER@"
  "@TOOLCHAIN@"
  "@PROJECT@"
)

file(WRITE "@OUT_DIR@/selected.txt" "${_selected}")
file(WRITE "@OUT_DIR@/stanza.txt" "${_stanza}")
if(_stanza)
  file(WRITE "@OUT_DIR@/stanza.cmake" "${_stanza}")
  include("@OUT_DIR@/stanza.cmake")
endif()
file(WRITE "@OUT_DIR@/c_flags.txt" "${CMAKE_C_FLAGS_INIT}")
file(WRITE "@OUT_DIR@/cxx_flags.txt" "${CMAKE_CXX_FLAGS_INIT}")
file(WRITE "@OUT_DIR@/hip_flags.txt" "${CMAKE_HIP_FLAGS_INIT}")
file(WRITE "@OUT_DIR@/gpu_targets.txt" "${GPU_TARGETS}")
file(WRITE "@OUT_DIR@/amdgpu_targets.txt" "${AMDGPU_TARGETS}")
file(WRITE "@OUT_DIR@/hip_architectures.txt" "${CMAKE_HIP_ARCHITECTURES}")
file(WRITE "@OUT_DIR@/required_link_options.txt"
  "${CMAKE_REQUIRED_LINK_OPTIONS}")
file(WRITE "@OUT_DIR@/resource_rpath.txt"
  "${THEROCK_INCLUDE_CLANG_RESOURCE_DIR_RPATH}")
file(WRITE "@OUT_DIR@/therock_sanitizer.txt" "${THEROCK_SANITIZER}")
set(_link_options_dump "")
foreach(_opt IN LISTS _therock_test_link_options)
  string(APPEND _link_options_dump "${_opt}\n")
endforeach()
file(WRITE "@OUT_DIR@/link_options.txt" "${_link_options_dump}")
"""


@dataclass
class ConfigureResult:
    returncode: int
    output: str
    selected: str = ""
    stanza: str = ""
    c_flags: str = ""
    cxx_flags: str = ""
    hip_flags: str = ""
    link_options: list[str] = field(default_factory=list)
    gpu_targets: list[str] = field(default_factory=list)
    amdgpu_targets: list[str] = field(default_factory=list)
    hip_architectures: list[str] = field(default_factory=list)
    required_link_options: list[str] = field(default_factory=list)
    resource_rpath: str = ""
    sanitizer: str = ""


@unittest.skipUnless(CMAKE, "cmake not found on PATH")
class SanitizerConfigureTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="therock-sanitizers-")
        self.addCleanup(self._tmp.cleanup)
        # resolve(), as the temp directory can come with Windows 8.3 short names.
        self.tmp = Path(self._tmp.name).resolve()

    def _read_list(self, path: Path, separator: str) -> list[str]:
        text = path.read_text(encoding="utf-8")
        return [item for item in text.split(separator) if item]

    def _configure(
        self,
        sanitizer: str,
        *,
        subproject_sanitizer: str | None = None,
        project: str = "testproj",
        toolchain: str = "amd-llvm",
    ) -> ConfigureResult:
        work = self.tmp / f"{sanitizer or 'off'}-{subproject_sanitizer or 'global'}"
        out = work / "out"
        source = work / "src"
        out.mkdir(parents=True)
        source.mkdir(parents=True)
        if subproject_sanitizer is None:
            override = ""
        else:
            override = f'set({project}_SANITIZER "{subproject_sanitizer}")\n'
        script = source / "CMakeLists.txt"
        script.write_text(
            PROJECT_TEMPLATE.replace(
                "@SANITIZERS_MODULE@", SANITIZERS_MODULE.as_posix()
            )
            .replace("@CXX_COMPILER@", "clang++")
            .replace("@SANITIZER@", sanitizer)
            .replace("@SUBPROJECT_SANITIZER_SETUP@", override)
            .replace("@TOOLCHAIN@", toolchain)
            .replace("@PROJECT@", project)
            .replace("@OUT_DIR@", out.as_posix()),
            encoding="utf-8",
        )
        result = subprocess.run(
            [CMAKE, "-P", str(script)],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(work),
        )
        configure_result = ConfigureResult(
            returncode=result.returncode, output=result.stdout
        )
        if result.returncode != 0:
            return configure_result

        def read(name: str) -> str:
            return (out / name).read_text(encoding="utf-8")

        configure_result.selected = read("selected.txt")
        configure_result.stanza = read("stanza.txt")
        configure_result.c_flags = read("c_flags.txt")
        configure_result.cxx_flags = read("cxx_flags.txt")
        configure_result.hip_flags = read("hip_flags.txt")
        configure_result.link_options = self._read_list(out / "link_options.txt", "\n")
        configure_result.gpu_targets = self._read_list(out / "gpu_targets.txt", ";")
        configure_result.amdgpu_targets = self._read_list(
            out / "amdgpu_targets.txt", ";"
        )
        configure_result.hip_architectures = self._read_list(
            out / "hip_architectures.txt", ";"
        )
        configure_result.required_link_options = self._read_list(
            out / "required_link_options.txt", ";"
        )
        configure_result.resource_rpath = read("resource_rpath.txt")
        configure_result.sanitizer = read("therock_sanitizer.txt")
        return configure_result

    def assert_configured(self, result: ConfigureResult) -> None:
        self.assertEqual(result.returncode, 0, result.output)

    def test_ubsan_flags_link_options_and_gpu_targets(self) -> None:
        result = self._configure("UBSAN")
        self.assert_configured(result)
        self.assertEqual(result.selected, "UBSAN")
        self.assertEqual(result.sanitizer, "UBSAN")
        self.assertEqual(result.c_flags, f"base-c {UBSAN_COMPILE_FLAGS}")
        self.assertEqual(result.cxx_flags, f"base-cxx {UBSAN_COMPILE_FLAGS}")
        self.assertEqual(result.hip_flags, f"base-hip {UBSAN_COMPILE_FLAGS}")
        self.assertEqual(
            result.link_options,
            [
                "$<$<LINK_LANGUAGE:C,CXX,HIP>:-fsanitize=undefined>",
                "$<$<LINK_LANGUAGE:C,CXX,HIP>:-fno-sanitize-recover=all>",
                "$<$<LINK_LANGUAGE:C,CXX,HIP>:-fno-sanitize=vptr>",
                SHARED_LIBSAN_ARG,
            ],
        )
        self.assertEqual(result.required_link_options, ["-shared-libsan"])
        gpu_targets = ["gfx90a", "gfx942", "gfx1100"]
        self.assertEqual(result.gpu_targets, gpu_targets)
        self.assertEqual(result.amdgpu_targets, gpu_targets)
        self.assertEqual(result.hip_architectures, gpu_targets)
        self.assertIn("UBSAN enabled - GPU_TARGETS unchanged", result.output)
        self.assertIn(
            "Sanitizer UBSAN flags for testproj: "
            "-fsanitize=undefined -fno-omit-frame-pointer "
            "-fno-sanitize-recover=all -fno-sanitize=vptr",
            result.output,
        )
        self.assertNotIn("list(TRANSFORM GPU_TARGETS", result.stanza)
        self.assertEqual(result.resource_rpath, "ON")

    def test_host_ubsan_host_scoped_flags_and_gpu_targets(self) -> None:
        result = self._configure("HOST_UBSAN")
        self.assert_configured(result)
        self.assertEqual(result.selected, "HOST_UBSAN")
        self.assertEqual(result.sanitizer, "HOST_UBSAN")
        self.assertEqual(result.c_flags, f"base-c {HOST_UBSAN_COMPILE_FLAGS}")
        self.assertEqual(result.cxx_flags, f"base-cxx {HOST_UBSAN_COMPILE_FLAGS}")
        self.assertEqual(result.hip_flags, f"base-hip {HOST_UBSAN_COMPILE_FLAGS}")
        self.assertEqual(
            result.link_options,
            [
                "$<$<LINK_LANGUAGE:C,CXX,HIP>:-fsanitize=undefined>",
                "$<$<LINK_LANGUAGE:C,CXX,HIP>:-fno-sanitize-recover=all>",
                "$<$<LINK_LANGUAGE:C,CXX,HIP>:-fno-sanitize=vptr>",
                SHARED_LIBSAN_ARG,
            ],
        )
        self.assertEqual(result.required_link_options, ["-shared-libsan"])
        gpu_targets = ["gfx90a", "gfx942", "gfx1100"]
        self.assertEqual(result.gpu_targets, gpu_targets)
        self.assertEqual(result.amdgpu_targets, gpu_targets)
        self.assertEqual(result.hip_architectures, gpu_targets)
        self.assertIn("HOST_UBSAN enabled - GPU_TARGETS unchanged", result.output)
        self.assertIn(
            "Sanitizer HOST_UBSAN flags for testproj: "
            "-Xarch_host -fsanitize=undefined -Xarch_host -fno-omit-frame-pointer "
            "-Xarch_host -fno-sanitize-recover=all -Xarch_host -fno-sanitize=vptr",
            result.output,
        )
        self.assertNotIn("list(TRANSFORM GPU_TARGETS", result.stanza)
        self.assertEqual(result.resource_rpath, "ON")

    def test_host_asan_unaffected(self) -> None:
        result = self._configure("HOST_ASAN")
        self.assert_configured(result)
        self.assertEqual(result.selected, "HOST_ASAN")
        self.assertEqual(result.sanitizer, "HOST_ASAN")
        self.assertEqual(result.c_flags, f"base-c {HOST_ASAN_COMPILE_FLAGS}")
        self.assertEqual(result.cxx_flags, f"base-cxx {HOST_ASAN_COMPILE_FLAGS}")
        self.assertEqual(result.hip_flags, f"base-hip {HOST_ASAN_COMPILE_FLAGS}")
        self.assertEqual(
            result.link_options,
            [
                "$<$<LINK_LANGUAGE:C,CXX,HIP>:-fsanitize=address>",
                SHARED_LIBSAN_ARG,
            ],
        )
        self.assertEqual(result.required_link_options, ["-shared-libsan"])
        gpu_targets = ["gfx90a", "gfx942", "gfx1100"]
        self.assertEqual(result.gpu_targets, gpu_targets)
        self.assertEqual(result.amdgpu_targets, gpu_targets)
        self.assertEqual(result.hip_architectures, gpu_targets)
        self.assertIn("HOST_ASAN enabled - GPU_TARGETS unchanged", result.output)
        self.assertNotIn("-fno-sanitize-recover=all", result.stanza)
        self.assertEqual(result.resource_rpath, "ON")

    def test_asan_target_mapping_unaffected(self) -> None:
        result = self._configure("ASAN")
        self.assert_configured(result)
        self.assertEqual(result.selected, "ASAN")
        self.assertEqual(result.sanitizer, "ASAN")
        self.assertEqual(result.c_flags, f"base-c {ASAN_COMPILE_FLAGS}")
        self.assertEqual(result.cxx_flags, f"base-cxx {ASAN_COMPILE_FLAGS}")
        self.assertEqual(result.hip_flags, f"base-hip {ASAN_COMPILE_FLAGS}")
        self.assertEqual(
            result.link_options,
            [
                "$<$<LINK_LANGUAGE:C,CXX,HIP>:-fsanitize=address>",
                SHARED_LIBSAN_ARG,
            ],
        )
        gpu_targets = ["gfx90a:xnack+", "gfx942:xnack+", "gfx1100"]
        self.assertEqual(result.gpu_targets, gpu_targets)
        self.assertEqual(result.amdgpu_targets, gpu_targets)
        self.assertEqual(result.hip_architectures, gpu_targets)
        self.assertIn(
            "Override ASAN GPU_TARGETS = gfx90a:xnack+;gfx942:xnack+;gfx1100",
            result.output,
        )
        self.assertEqual(result.resource_rpath, "ON")

    def test_tsan_target_mapping_unaffected(self) -> None:
        result = self._configure("TSAN")
        self.assert_configured(result)
        self.assertEqual(result.selected, "TSAN")
        self.assertEqual(
            result.cxx_flags,
            "base-cxx -fsanitize=thread -fno-omit-frame-pointer",
        )
        self.assertIn(
            "$<$<LINK_LANGUAGE:C,CXX,HIP>:-fsanitize=thread>",
            result.link_options,
        )
        gpu_targets = ["gfx90a:xnack+", "gfx942:xnack+", "gfx1100"]
        self.assertEqual(result.gpu_targets, gpu_targets)
        self.assertIn("Override TSAN GPU_TARGETS =", result.output)

    def test_per_subproject_off(self) -> None:
        result = self._configure("UBSAN", subproject_sanitizer="OFF")
        self.assert_configured(result)
        self.assertEqual(result.selected, "")
        self.assertEqual(result.stanza, "")
        self.assertEqual(result.c_flags, "base-c")
        self.assertEqual(result.cxx_flags, "base-cxx")
        self.assertEqual(result.hip_flags, "base-hip")
        self.assertEqual(result.link_options, [])
        self.assertEqual(result.required_link_options, [])
        self.assertEqual(result.gpu_targets, ["gfx90a", "gfx942", "gfx1100"])
        self.assertEqual(result.resource_rpath, "")

    def test_unknown_sanitizer_fatal(self) -> None:
        result = self._configure("BOGUS")
        self.assertNotEqual(result.returncode, 0, result.output)
        self.assertIn("unknown sanitizer", result.output)
        self.assertIn("BOGUS", result.output)


class LauncherSuffixTest(unittest.TestCase):
    def test_ubsan_launcher_suffix_mapping(self) -> None:
        source = DEP_PROVIDER_MODULE.read_text(encoding="utf-8")
        self.assertRegex(
            source,
            r'(?s)elseif\(THEROCK_SANITIZER STREQUAL "UBSAN" OR '
            r'THEROCK_SANITIZER STREQUAL "HOST_UBSAN"\)'
            r'(?:(?!elseif)[\s\S])*?set\(_suffix "ubsan_standalone"\)',
        )
        self.assertIn('set(_suffix "asan")', source)
        self.assertIn('set(_suffix "tsan")', source)


@unittest.skipUnless(CMAKE, "cmake not found on PATH")
class RocgdbPreHookTest(unittest.TestCase):
    def test_link_flags_for_sanitizers(self) -> None:
        cases = {
            "UBSAN": (
                "-fsanitize=undefined -shared-libsan "
                "-fno-sanitize-recover=all -fno-sanitize=vptr"
            ),
            "HOST_UBSAN": (
                "-fsanitize=undefined -shared-libsan "
                "-fno-sanitize-recover=all -fno-sanitize=vptr"
            ),
            "ASAN": "-fsanitize=address -shared-libsan",
            "HOST_ASAN": "-fsanitize=address -shared-libsan",
        }
        for sanitizer, expected in cases.items():
            with self.subTest(sanitizer=sanitizer):
                with tempfile.TemporaryDirectory(
                    prefix="therock-rocgdb-sanitizer-"
                ) as tmp_name:
                    tmp = Path(tmp_name).resolve()
                    script = tmp / "run.cmake"
                    script.write_text(
                        f"""\
set(THEROCK_SANITIZER "{sanitizer}")
set(CMAKE_EXE_LINKER_FLAGS "")
set(CMAKE_SHARED_LINKER_FLAGS "")
include("{ROCGDB_PRE_HOOK.as_posix()}")
file(WRITE "{tmp.as_posix()}/exe.txt" "${{CMAKE_EXE_LINKER_FLAGS}}")
file(WRITE "{tmp.as_posix()}/shared.txt" "${{CMAKE_SHARED_LINKER_FLAGS}}")
""",
                        encoding="utf-8",
                    )
                    result = subprocess.run(
                        [CMAKE, "-P", str(script)],
                        check=False,
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout)
                    self.assertEqual(
                        (tmp / "exe.txt").read_text(encoding="utf-8").strip(),
                        expected,
                    )
                    self.assertEqual(
                        (tmp / "shared.txt").read_text(encoding="utf-8").strip(),
                        expected,
                    )


if __name__ == "__main__":
    unittest.main()
