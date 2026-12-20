#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for therock_sanitizer_configure()."""

import subprocess
import tempfile
import unittest
from pathlib import Path

THEROCK_ROOT = Path(__file__).resolve().parents[2]


class SanitizerConfigureTest(unittest.TestCase):
    def test_sanitizer_flags(self) -> None:
        for mode, sanitizer, scope, target in (
            ("ASAN", "address", "", "gfx942:xnack+"),
            ("HOST_ASAN", "address", "-Xarch_host ", "gfx942"),
            ("UBSAN", "undefined", "", "gfx942"),
            ("HOST_UBSAN", "undefined", "-Xarch_host ", "gfx942"),
            ("TSAN", "thread", "", "gfx942:xnack+"),
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp)
                (source / "CMakeLists.txt").write_text(
                    rf"""cmake_minimum_required(VERSION 3.25)
project(test NONE)
include("{THEROCK_ROOT.as_posix()}/cmake/therock_sanitizers.cmake")
set(THEROCK_SANITIZER "{mode}")
set(GPU_TARGETS gfx942)
therock_sanitizer_configure(stanza selected clang++ amd-hip test)
cmake_language(EVAL CODE "${{stanza}}")
get_directory_property(links LINK_OPTIONS)
include("{THEROCK_ROOT.as_posix()}/debug-tools/pre_hook_rocgdb.cmake")
file(WRITE "${{CMAKE_BINARY_DIR}}/flags.txt"
  "${{selected}}\n${{GPU_TARGETS}}\n${{CMAKE_C_FLAGS_INIT}}\n${{CMAKE_CXX_FLAGS_INIT}}\n"
  "${{CMAKE_HIP_FLAGS_INIT}}\n${{links}}\n${{CMAKE_SHARED_LINKER_FLAGS}}")
""",
                    encoding="utf-8",
                )
                subprocess.run(
                    ["cmake", "-S", ".", "-B", "build", "-GNinja"],
                    cwd=source,
                    check=True,
                )
                output = source / "build" / "flags.txt"
                selected, gpu, c, cxx, hip, links, rocgdb = output.read_text(
                    encoding="utf-8"
                ).splitlines()
                compile_flags = (
                    f" {scope}-fsanitize={sanitizer} {scope}-fno-omit-frame-pointer"
                )
                self.assertEqual(selected, mode)
                self.assertEqual(gpu, target)
                for flags in (c, cxx, hip):
                    self.assertEqual(flags, compile_flags)
                self.assertIn(
                    f"$<LINK_LANGUAGE:C,CXX,HIP>:-fsanitize={sanitizer}>", links
                )
                self.assertIn(":-shared-libsan>", links)
                self.assertEqual(rocgdb, f" -fsanitize={sanitizer} -shared-libsan")


if __name__ == "__main__":
    unittest.main()
