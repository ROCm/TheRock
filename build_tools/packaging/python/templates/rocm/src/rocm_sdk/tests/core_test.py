# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Installation package tests for the core package."""

import importlib
import locale
from pathlib import Path
import platform
import shlex
import signal
import subprocess
import sys
import unittest

from .. import _dist_info as di
from . import media_init
from . import utils

import rocm_sdk

utils.assert_is_physical_package(rocm_sdk)

core_mod_name = di.ALL_PACKAGES["core"].get_py_package_name()
core_mod = importlib.import_module(core_mod_name)
utils.assert_is_physical_package(core_mod)

so_paths = utils.get_module_shared_libraries(core_mod)
is_windows = platform.system() == "Windows"

# Console script tests are templated across tuples of
#   (script_name, cl, expected_text, required)
# For example:
#   ("hipcc", ["--help"], "clang LLVM compiler", True)
#   This will run `hipcc --help` and check the output for "clang LLVM compiler".
#   If the script does not exist, the test case will fail.
COMMON_CONSOLE_SCRIPT_TESTS = [
    ("amdclang", ["--help"], "clang LLVM compiler", True),
    ("amdclang++", ["--help"], "clang LLVM compiler", True),
    ("amdclang-cpp", ["--help"], "clang LLVM compiler", True),
    ("amdclang-cl", ["-help"], "clang LLVM compiler", True),
    ("amdflang", ["--help"], "LLVM compiler", True),
    ("amdlld", ["-flavor", "ld.lld", "--help"], "USAGE:", True),
    ("clang-offload-bundler", ["--version"], "clang-offload-bundler", True),
    ("hipcc", ["--help"], "clang LLVM compiler", True),
    ("hipconfig", [], "HIP version:", True),
    ("hipify-clang", ["--help"], "USAGE:", True),
]

LINUX_CONSOLE_SCRIPT_TESTS = [
    ("amd-smi", [], "AMD-SMI", True),
    ("rocm_agent_enumerator", [], "", True),
    ("rocminfo", [], "", True),
    ("rocm-smi", [], "Management", True),
    ("hipify-perl", ["--help"], "USAGE:", True),
    ("rocpd", ["--help"], "Aggregate", True),
    ("rocpd2csv", ["--help"], "Convert", True),
    ("rocpd2otf2", ["--help"], "Convert", True),
    ("rocpd2pftrace", ["--help"], "Convert", True),
    ("rocpd2summary", ["--help"], "Generate summary", True),
    ("rocprofv3", ["--help"], "ROCProfilerV3", True),
    ("rocprof-attach", ["--help"], "attachment", True),
    ("rocprofv3-avail", ["--help"], "query tool", True),
]

WINDOWS_CONSOLE_SCRIPT_TESTS = [
    ("hipInfo", [], "", True),
    ("rocminfo", [], "", False),
]

CONSOLE_SCRIPT_TESTS = COMMON_CONSOLE_SCRIPT_TESTS + (
    WINDOWS_CONSOLE_SCRIPT_TESTS if is_windows else LINUX_CONSOLE_SCRIPT_TESTS
)


class ROCmCoreTest(unittest.TestCase):
    def testInstallationLayout(self):
        """The `rocm_sdk` and core module must be siblings on disk."""
        sdk_path = Path(rocm_sdk.__file__)
        self.assertEqual(
            sdk_path.name,
            "__init__.py",
            msg="Expected `rocm_sdk` module to be a non-namespace package",
        )
        core_path = Path(core_mod.__file__)
        self.assertEqual(
            core_path.name,
            "__init__.py",
            msg="Expected core module to be a non-namespace package",
        )
        self.assertEqual(
            sdk_path.parent.parent,
            core_path.parent.parent,
            msg="Paths are not siblings",
        )

    def testSharedLibrariesLoad(self):
        self.assertTrue(
            so_paths, msg="Expected core package to contain shared libraries"
        )

        for so_path in so_paths:
            if "clang_rt" in str(so_path):
                # clang_rt and sanitizer libraries are not all intended to be
                # loadable arbitrarily.
                continue
            if "libLLVMOffload" in str(so_path):
                # recent addition from upstream, issue tracked in
                # https://github.com/ROCm/TheRock/issues/2537
                continue
            if "libsqtt-marker" in str(so_path):
                # LLVM pass plugin loaded via -fpass-plugin; it has unresolved
                # LLVM symbols and is not intended to be dlopened standalone.
                continue
            if "lib/roctracer" in str(so_path) or "share/roctracer" in str(so_path):
                # Internal roctracer libraries are meant to be pre-loaded
                # explicitly and cannot necessarily be loaded standalone.
                continue
            if (
                "lib/rocprofiler-sdk/" in str(so_path)
                or "libexec/rocprofiler-sdk/" in str(so_path)
                or "share/rocprofiler-sdk/tests/duplicate-sdk/" in str(so_path)
                or "libpyrocpd" in str(so_path)
                or "libpyroctx" in str(so_path)
            ):
                # Internal rocprofiler-sdk libraries cannot necessarily be loaded
                # standalone. The duplicate SDK is a test fixture that requires the
                # primary SDK to be preloaded by its test harness.
                continue
            if "libtest_linking_lib" in str(so_path):
                # rocprim unit tests, not actual library files
                continue
            if (
                "opencl" in str(so_path)
                or "oclruntime" in so_path.name
                or "oclperf" in so_path.name
                or "oclgl" in so_path.name
            ):
                # OpenCL ICD comes from the distro; oclruntime/oclperf are
                # test-only libraries that depend on libOpenCL.
                continue

            extra_setup = ""
            if is_windows:
                # Some libraries (e.g. rocdecode) import DLLs that ship under
                # lib/rocm_sysdeps/bin rather than co-located in bin/. Linux
                # resolves these via RPATH; Windows has no RPATH equivalent, so
                # the sysdeps bin directory must be on the DLL search path. The
                # library lives at <root>/bin/<name>.dll and the sysdeps DLLs at
                # the sibling <root>/lib/rocm_sysdeps/bin.
                sysdeps_bin = so_path.parents[1] / "lib" / "rocm_sysdeps" / "bin"
                if sysdeps_bin.is_dir():
                    sysdeps_dir = str(sysdeps_bin).replace("\\", "\\\\")
                    extra_setup = f"import os; os.add_dll_directory('{sysdeps_dir}'); "

            with self.subTest(msg="Check shared library loads", so_path=so_path):
                # Load each in an isolated process because not all libraries in the tree
                # are designed to load into the same process (i.e. LLVM runtime libs,
                # etc).
                command = (
                    extra_setup + "import ctypes; import sys; ctypes.CDLL(sys.argv[1])"
                )
                cmd = [sys.executable, "-c", command, str(so_path)]
                subprocess.check_call(cmd)

    def testConsoleScripts(self):
        for script_name, cl, expected_text, required in CONSOLE_SCRIPT_TESTS:
            script_path = utils.find_console_script(script_name)
            if not required and script_path is None:
                continue
            with self.subTest(msg=f"Check console-script {script_name}"):
                self.assertIsNotNone(
                    script_path,
                    msg=f"Console script {script_path} does not exist",
                )
                encoding = locale.getpreferredencoding()
                output_text = subprocess.check_output(
                    [script_path] + cl,
                    stderr=subprocess.STDOUT,
                ).decode(encoding)
                if expected_text not in output_text:
                    self.fail(
                        f"Expected '{expected_text}' in console-script {script_name} outuput:\n"
                        f"{output_text}"
                    )

    def testPreloadLibraries(self):
        target_family = di.determine_target_family()

        for lib_entry in di.ALL_LIBRARIES.values():
            # Only test for packages we have installed.
            if lib_entry.package.has_py_package(target_family):
                with self.subTest(
                    msg="Check rocm_sdk.preload_libraries",
                    shortname=lib_entry.shortname,
                ):
                    rocm_sdk.preload_libraries(lib_entry.shortname)

    def testRocJpegInit(self):
        """rocJPEG must create a hardware decoder with the bundled VA-API stack."""
        self._checkMediaInit("rocjpeg")

    def testRocDecodeInit(self):
        """rocDecode must create a decoder with the bundled VA-API stack."""
        self._checkMediaInit("rocdecode")

    def _checkMediaInit(self, library: str) -> None:
        # Loading the library doesn't load the libva and VA driver bundled with
        # it; creating a decoder does. media_init says when the check skips.
        reason = media_init.environment_skip_reason()
        if reason:
            self.skipTest(reason)
        # faulthandler prints the Python stack if a library call crashes.
        command = [
            sys.executable,
            "-X",
            "faulthandler",
            "-m",
            "rocm_sdk.tests.media_init",
            library,
        ]
        timeout_seconds = 60
        try:
            child = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout_seconds,
            )
            exit_code, output = child.returncode, child.stdout
        except subprocess.TimeoutExpired as e:
            exit_code, output = None, e.output
        output = (output or b"").decode(errors="replace")
        message = media_init.result_message(output, exit_code, library)
        if exit_code == media_init.EXIT_PASS and message is not None:
            print(f"{library}: {message}")
            return
        if exit_code == media_init.EXIT_SKIP and message is not None:
            self.skipTest(message)
        if exit_code is None:
            outcome = f"timed out after {timeout_seconds} s"
        elif exit_code < 0:
            signum = -exit_code
            outcome = f"was killed by signal {signum} ({signal.strsignal(signum)})"
        else:
            outcome = f"exited with code {exit_code}"
        self.fail(f"`{shlex.join(command)}` {outcome}:\n{output}")
