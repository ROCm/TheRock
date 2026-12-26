#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests how sanitizer modes become compile flags, link flags and presets.

The fixture evaluates the stanza that `therock_sanitizer_configure()` generates
for a subproject's toolchain file. It enables no language, so it needs neither a
compiler nor submodules.
"""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

THEROCK_ROOT = Path(__file__).resolve().parents[2]
CMAKE_DIR = THEROCK_ROOT / "cmake"

FIXTURE = f"""
cmake_minimum_required(VERSION 3.25)
project(sanitizer_fixture NONE)
include("{(CMAKE_DIR / "therock_sanitizers.cmake").as_posix()}")
therock_sanitizer_configure(_stanza _selected clang++ "${{TOOLCHAIN}}" fixture)
unset(THEROCK_SANITIZER CACHE)
set(GPU_TARGETS gfx90a gfx942 gfx1100)
file(WRITE "${{CMAKE_BINARY_DIR}}/stanza.cmake" "${{_stanza}}")
include("${{CMAKE_BINARY_DIR}}/stanza.cmake")
get_directory_property(_link LINK_OPTIONS)
file(GENERATE OUTPUT "${{CMAKE_BINARY_DIR}}/result.txt" CONTENT
"selected=${{_selected}}
sanitizer=${{THEROCK_SANITIZER}}
c=${{CMAKE_C_FLAGS_INIT}}
cxx=${{CMAKE_CXX_FLAGS_INIT}}
hip=${{CMAKE_HIP_FLAGS_INIT}}
targets=${{GPU_TARGETS}}
rpath=${{THEROCK_INCLUDE_CLANG_RESOURCE_DIR_RPATH}}
")
file(WRITE "${{CMAKE_BINARY_DIR}}/link.txt" "${{_link}}")
"""

UBSAN_FLAGS = "-fsanitize=undefined -fno-omit-frame-pointer -fno-sanitize=vptr"
HOST_UBSAN_FLAGS = (
    "-Xarch_host -fsanitize=undefined -Xarch_host -fno-omit-frame-pointer "
    "-Xarch_host -fno-sanitize=vptr"
)


class SanitizerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.cmake = shutil.which("cmake")
        if not self.cmake or not shutil.which("ninja"):
            self.skipTest("cmake and ninja are required")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_cmake(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [self.cmake, *args], text=True, capture_output=True, check=False
        )


class SanitizerFlagsTest(SanitizerTestCase):
    def configure(self, *args: str) -> subprocess.CompletedProcess[str]:
        (self.root / "CMakeLists.txt").write_text(FIXTURE, encoding="utf-8")
        self.build = self.root / "build"
        shutil.rmtree(self.build, ignore_errors=True)
        return self.run_cmake(
            "-S", str(self.root), "-B", str(self.build), "-GNinja", *args
        )

    def evaluate(self, *args: str) -> dict[str, str]:
        result = self.configure("-DTOOLCHAIN=amd-hip", *args)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = (self.build / "result.txt").read_text(encoding="utf-8").splitlines()
        values = dict(line.split("=", 1) for line in lines)
        values["link"] = (self.build / "link.txt").read_text(encoding="utf-8")
        values["log"] = result.stdout
        return values

    def test_mode_flags(self) -> None:
        asan = "-fsanitize=address -fno-omit-frame-pointer"
        host_asan = "-Xarch_host -fsanitize=address -Xarch_host -fno-omit-frame-pointer"
        tsan = "-fsanitize=thread -fno-omit-frame-pointer"
        unchanged = "gfx90a;gfx942;gfx1100"
        xnack = "gfx90a:xnack+;gfx942:xnack+;gfx1100"
        cases = {
            "ASAN": (asan, "address", xnack),
            "HOST_ASAN": (host_asan, "address", unchanged),
            "UBSAN": (UBSAN_FLAGS, "undefined", unchanged),
            "HOST_UBSAN": (HOST_UBSAN_FLAGS, "undefined", unchanged),
            "TSAN": (tsan, "thread", xnack),
        }
        for mode, (flags, check, targets) in cases.items():
            with self.subTest(mode=mode):
                values = self.evaluate(f"-DTHEROCK_SANITIZER={mode}")
                self.assertEqual(values["selected"], mode)
                self.assertEqual(values["sanitizer"], mode)
                for language in ("c", "cxx", "hip"):
                    self.assertEqual(values[language].strip(), flags)
                self.assertIn(
                    f"$<$<LINK_LANGUAGE:C,CXX,HIP>:-fsanitize={check}>",
                    values["link"],
                )
                self.assertIn(":-shared-libsan>", values["link"])
                self.assertEqual(values["targets"], targets)
                self.assertEqual(values["rpath"], "ON")
                self.assertIn(
                    f"Sanitizer {mode} for fixture: compile flags '{flags}', "
                    f"link flags '-fsanitize={check} -shared-libsan'",
                    values["log"],
                )

    def test_ubsan_checks_stay_recoverable(self) -> None:
        # Runtime suppressions are ignored for non-recoverable checks.
        for mode in ("UBSAN", "HOST_UBSAN"):
            with self.subTest(mode=mode):
                values = self.evaluate(f"-DTHEROCK_SANITIZER={mode}")
                self.assertNotIn("-fno-sanitize-recover", str(values))

    def test_subproject_override(self) -> None:
        values = self.evaluate(
            "-DTHEROCK_SANITIZER=UBSAN", "-Dfixture_SANITIZER=HOST_UBSAN"
        )
        self.assertEqual(values["cxx"].strip(), HOST_UBSAN_FLAGS)

        values = self.evaluate("-DTHEROCK_SANITIZER=UBSAN", "-Dfixture_SANITIZER=OFF")
        self.assertEqual(values["selected"], "")
        self.assertEqual(values["cxx"], "")
        self.assertEqual(values["link"], "")

    def test_system_toolchain_is_not_instrumented(self) -> None:
        result = self.configure("-DTOOLCHAIN=", "-DTHEROCK_SANITIZER=UBSAN")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("built with the system toolchain", result.stderr)
        self.assertEqual((self.build / "stanza.cmake").read_text(encoding="utf-8"), "")

    def test_unknown_sanitizer_is_rejected(self) -> None:
        for mode in ("BOGUS", "UBSAN2", "HOST_TSAN"):
            with self.subTest(mode=mode):
                result = self.configure(
                    "-DTOOLCHAIN=amd-hip", f"-DTHEROCK_SANITIZER={mode}"
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("unknown sanitizer", result.stderr)


@unittest.skipIf(sys.platform == "win32", "the launcher is set only on Linux")
class SanitizerLauncherTest(SanitizerTestCase):
    def test_runtime_preload(self) -> None:
        # Both compiler-rt layouts: per-target directory, then arch suffix.
        cases = {
            "HOST_ASAN": "libclang_rt.asan.so",
            "UBSAN": "libclang_rt.ubsan_standalone.so",
            "HOST_UBSAN": "libclang_rt.ubsan_standalone-x86_64.so",
        }
        provider = CMAKE_DIR / "therock_subproject_dep_provider.cmake"
        for mode, runtime_name in cases.items():
            with self.subTest(mode=mode):
                root = self.root / mode
                root.mkdir()
                runtime = root / runtime_name
                runtime.touch()
                # Like clang, echo the query back when the file does not exist.
                compiler = root / "clang++"
                compiler.write_text(
                    "#!/bin/sh\n"
                    'name="${1#--print-file-name=}"\n'
                    f'if [ -e "{root}/$name" ]; then echo "{root}/$name"; '
                    'else echo "$name"; fi\n',
                    encoding="utf-8",
                )
                compiler.chmod(0o755)
                script = root / "launcher.cmake"
                script.write_text(
                    "set(LINUX ON)\n"
                    "set(CMAKE_SYSTEM_PROCESSOR x86_64)\n"
                    f'set(CMAKE_CXX_COMPILER "{compiler}")\n'
                    f'include("{provider}")\n'
                    'message("launcher=${THEROCK_SANITIZER_LAUNCHER}")\n',
                    encoding="utf-8",
                )
                result = self.run_cmake(
                    f"-DTHEROCK_SANITIZER={mode}", "-P", str(script)
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"LD_PRELOAD={runtime};--", result.stderr)


class RocgdbPreHookTest(SanitizerTestCase):
    def test_linker_flags(self) -> None:
        hook = THEROCK_ROOT / "debug-tools" / "pre_hook_rocgdb.cmake"
        script = self.root / "hook.cmake"
        script.write_text(
            f'include("{hook.as_posix()}")\n'
            'message("exe=${CMAKE_EXE_LINKER_FLAGS}")\n'
            'message("shared=${CMAKE_SHARED_LINKER_FLAGS}")\n',
            encoding="utf-8",
        )
        cases = {
            "": "",
            "HOST_ASAN": " -fsanitize=address -shared-libsan",
            "UBSAN": " -fsanitize=undefined -shared-libsan",
            "HOST_UBSAN": " -fsanitize=undefined -shared-libsan",
            "TSAN": " -fsanitize=thread -shared-libsan",
        }
        for mode, flags in cases.items():
            with self.subTest(mode=mode):
                result = self.run_cmake(
                    f"-DTHEROCK_SANITIZER={mode}", "-P", str(script)
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                lines = result.stderr.splitlines()
                self.assertIn(f"exe={flags}", lines)
                self.assertIn(f"shared={flags}", lines)


class UbsanPresetTest(unittest.TestCase):
    def setUp(self) -> None:
        contents = (THEROCK_ROOT / "CMakePresets.json").read_text(encoding="utf-8")
        self.presets = {
            preset["name"]: preset
            for preset in json.loads(contents)["configurePresets"]
        }

    def resolve(self, name: str) -> dict[str, str]:
        preset = self.presets[name]
        variables: dict[str, str] = {}
        parents = preset.get("inherits", [])
        for parent in [parents] if isinstance(parents, str) else reversed(parents):
            variables.update(self.resolve(parent))
        variables.update(preset.get("cacheVariables", {}))
        return variables

    def test_presets(self) -> None:
        cases = {
            "linux-release-ubsan": ("UBSAN", "HOST_UBSAN", "Release"),
            "linux-debug-ubsan": ("UBSAN", "HOST_UBSAN", "RelWithDebInfo"),
            "linux-release-host-ubsan": ("HOST_UBSAN", None, "Release"),
            "linux-debug-host-ubsan": ("HOST_UBSAN", None, "RelWithDebInfo"),
        }
        for name, (mode, host_only_mode, build_type) in cases.items():
            with self.subTest(preset=name):
                variables = self.resolve(name)
                self.assertEqual(variables["THEROCK_SANITIZER"], mode)
                for project in ("hip-tests", "composable_kernel"):
                    self.assertEqual(
                        variables.get(f"{project}_SANITIZER"), host_only_mode
                    )
                self.assertEqual(variables["CMAKE_BUILD_TYPE"], build_type)
                self.assertEqual(
                    variables.get("THEROCK_DEBUG_INFO_FLAGS"),
                    "-g1 -gdwarf-4" if build_type == "RelWithDebInfo" else None,
                )
                for project in ("amd-llvm", "amd-comgr"):
                    self.assertEqual(variables[f"{project}_SANITIZER"], "OFF")


if __name__ == "__main__":
    unittest.main()
