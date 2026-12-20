#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for configure_ubsan_env.py"""

import os
import platform
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Optional
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))

import configure_ubsan_env
from configure_ubsan_env import (
    STATIC_UBSAN_ENV,
    UBSAN_RUNTIME_LIBS,
    UbsanEnvironmentError,
    get_ubsan_runtime_path,
    main,
    resolve_ubsan_env,
)

# Currently UBSan is not supported on Windows. The skip marks that platform
# boundary. The stubs happen to be POSIX shell scripts, but Windows support
# would mean rewriting these tests, not just dropping the skip.
requires_posix = unittest.skipIf(
    os.name != "posix", "UBSan is not supported on Windows"
)

ARCH_RUNTIME = f"libclang_rt.ubsan_standalone-{platform.machine()}.so"


def _make_executable(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _make_clang_stub(
    path: Path,
    *,
    runtime: Optional[Path] = None,
    runtime_name: str = "libclang_rt.ubsan_standalone.so",
    symbolizer: Optional[Path] = None,
) -> None:
    """Writes a stub that answers clang's -print-*-name queries.

    Real clang echoes the requested name back when it cannot find the file, so
    the stub does the same for anything it was not told about.
    """
    lines = ["#!/bin/sh", 'arg="$1"']
    if runtime is not None:
        lines.append(
            f'if [ "$arg" = "-print-file-name={runtime_name}" ]; then '
            f'echo "{runtime}"; exit 0; fi'
        )
    if symbolizer is not None:
        lines.append(
            'if [ "$arg" = "-print-prog-name=llvm-symbolizer" ]; then '
            f'echo "{symbolizer}"; exit 0; fi'
        )
    lines.append('echo "${arg#*=}"')
    _make_executable(path, "\n".join(lines) + "\n")


def _make_artifacts(
    root: Path,
    *,
    clang=True,
    symbolizer=True,
    runtime=True,
    runtime_name="libclang_rt.ubsan_standalone.so",
) -> Path:
    """Builds a fake artifact tree; returns the artifacts dir."""
    artifacts = root / "build"
    runtime_path = artifacts / "lib" / "llvm" / "lib" / "clang" / "24" / "ubsan.so"
    symbolizer_path = artifacts / "llvm" / "bin" / "llvm-symbolizer"
    if runtime:
        runtime_path.parent.mkdir(parents=True, exist_ok=True)
        runtime_path.write_text("")
    if symbolizer:
        _make_executable(symbolizer_path, "#!/bin/sh\n")
    if clang:
        _make_clang_stub(
            artifacts / "llvm" / "bin" / "clang",
            runtime=runtime_path if runtime else None,
            runtime_name=runtime_name,
            symbolizer=symbolizer_path if symbolizer else None,
        )
    (artifacts / "llvm" / "bin").mkdir(parents=True, exist_ok=True)
    return artifacts


def _make_python_install(root: Path, *, compiler="amdclang++", **kwargs) -> Path:
    """Builds a fake rocm-sdk-core console-script dir; returns the bin dir."""
    bin_dir = root / "venv" / "bin"
    runtime_path = root / "site-packages" / "rocm_sdk_core" / "lib" / ARCH_RUNTIME
    symbolizer_path = bin_dir / "llvm-symbolizer"

    if kwargs.get("runtime", True):
        runtime_path.parent.mkdir(parents=True, exist_ok=True)
        runtime_path.write_text("")
    if kwargs.get("symbolizer", True):
        _make_executable(symbolizer_path, "#!/bin/sh\n")
    if kwargs.get("clang", True):
        _make_clang_stub(
            bin_dir / compiler,
            runtime=runtime_path if kwargs.get("runtime", True) else None,
            runtime_name=ARCH_RUNTIME,
            symbolizer=symbolizer_path if kwargs.get("symbolizer", True) else None,
        )
    bin_dir.mkdir(parents=True, exist_ok=True)
    return bin_dir


class _IsolatedPath:
    """Makes a directory the whole of PATH for the duration of the block."""

    def __init__(self, directory: Path):
        self._directory = directory

    def __enter__(self):
        self._previous = os.environ.get("PATH", "")
        os.environ["PATH"] = str(self._directory)

    def __exit__(self, *exc):
        os.environ["PATH"] = self._previous


class TestArtifactTree(unittest.TestCase):
    @requires_posix
    def test_resolves_runtime_and_symbolizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = _make_artifacts(Path(tmp))
            with _IsolatedPath(artifacts / "llvm" / "bin"):
                env, warnings = resolve_ubsan_env(artifacts)

            self.assertEqual(warnings, [])
            self.assertTrue(env["UBSAN_RUNTIME_PATH"].endswith("ubsan.so"))
            self.assertTrue(env["UBSAN_SYMBOLIZER_PATH"].endswith("llvm-symbolizer"))
            for key, value in STATIC_UBSAN_ENV.items():
                self.assertEqual(env[key], value)
            self.assertNotIn("HSA_XNACK", env)
            self.assertNotIn("LSAN_OPTIONS", env)

    @requires_posix
    def test_falls_back_to_the_arch_suffixed_runtime_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = _make_artifacts(Path(tmp), runtime_name=ARCH_RUNTIME)
            with _IsolatedPath(artifacts / "llvm" / "bin"):
                env, _ = resolve_ubsan_env(artifacts)

            self.assertTrue(env["UBSAN_RUNTIME_PATH"].endswith("ubsan.so"))

    @requires_posix
    def test_symbolizer_path_is_absolute_for_a_relative_artifacts_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_artifacts(Path(tmp))
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                with _IsolatedPath(Path("./build/llvm/bin")):
                    env, _ = resolve_ubsan_env(Path("./build"))
            finally:
                os.chdir(cwd)

            self.assertTrue(Path(env["UBSAN_SYMBOLIZER_PATH"]).is_absolute())
            self.assertTrue(Path(env["UBSAN_RUNTIME_PATH"]).is_absolute())

    @requires_posix
    def test_library_path_covers_lib_sysdeps_and_runtime_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = _make_artifacts(Path(tmp))
            with _IsolatedPath(artifacts / "llvm" / "bin"):
                env, _ = resolve_ubsan_env(artifacts)

            parts = env["LD_LIBRARY_PATH"].split(":")
            self.assertIn(str((artifacts / "lib").resolve()), parts)
            self.assertIn(
                str((artifacts / "lib" / "rocm_sysdeps" / "lib").resolve()), parts
            )
            self.assertIn(str(Path(env["UBSAN_RUNTIME_PATH"]).parent), parts)

    @requires_posix
    def test_missing_symbolizer_warns_but_keeps_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = _make_artifacts(Path(tmp), symbolizer=False)
            with _IsolatedPath(artifacts / "llvm" / "bin"):
                env, warnings = resolve_ubsan_env(artifacts)

            self.assertIn("UBSAN_RUNTIME_PATH", env)
            self.assertNotIn("UBSAN_SYMBOLIZER_PATH", env)
            self.assertTrue(any("unsymbolized" in w for w in warnings))

    @requires_posix
    def test_missing_runtime_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = _make_artifacts(Path(tmp), runtime=False)
            with _IsolatedPath(artifacts / "llvm" / "bin"):
                with self.assertRaisesRegex(
                    UbsanEnvironmentError, "not UBSAN-instrumented"
                ):
                    resolve_ubsan_env(artifacts)


class TestPythonInstall(unittest.TestCase):
    @requires_posix
    def test_resolves_runtime_from_path_compiler(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = _make_python_install(Path(tmp))
            with _IsolatedPath(bin_dir):
                env, warnings = resolve_ubsan_env()

            self.assertEqual(warnings, [])
            self.assertTrue(env["UBSAN_RUNTIME_PATH"].endswith(ARCH_RUNTIME))
            self.assertNotIn("LD_LIBRARY_PATH", env)


class TestRuntimeNames(unittest.TestCase):
    def test_both_runtime_spellings_are_tried(self):
        self.assertIn("libclang_rt.ubsan_standalone.so", UBSAN_RUNTIME_LIBS)
        self.assertIn(ARCH_RUNTIME, UBSAN_RUNTIME_LIBS)

    def test_static_options_enable_stacktrace_and_halt(self):
        options = STATIC_UBSAN_ENV["UBSAN_OPTIONS"]
        self.assertIn("print_stacktrace=1", options)
        self.assertIn("halt_on_error=1", options)


class TestMain(unittest.TestCase):
    @requires_posix
    def test_exports_environment_via_gha_set_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = _make_artifacts(Path(tmp))
            with mock.patch.object(configure_ubsan_env, "gha_set_env") as gha_set_env:
                self.assertEqual(main(["--artifacts-dir", str(artifacts)]), 0)

            gha_set_env.assert_called_once()
            written = gha_set_env.call_args.args[0]
            self.assertEqual(
                written["UBSAN_OPTIONS"], STATIC_UBSAN_ENV["UBSAN_OPTIONS"]
            )
            self.assertIn("UBSAN_RUNTIME_PATH", written)
            self.assertIn("UBSAN_SYMBOLIZER_PATH", written)
            self.assertIn("LD_LIBRARY_PATH", written)

    @requires_posix
    def test_artifacts_dir_is_optional(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = _make_python_install(Path(tmp))
            with _IsolatedPath(bin_dir):
                with mock.patch.object(
                    configure_ubsan_env, "gha_set_env"
                ) as gha_set_env:
                    self.assertEqual(main([]), 0)

            written = gha_set_env.call_args.args[0]
            self.assertIn("UBSAN_RUNTIME_PATH", written)
            self.assertNotIn("LD_LIBRARY_PATH", written)


class TestGetUbsanRuntimePath(unittest.TestCase):
    def setUp(self):
        self._previous = os.environ.pop("UBSAN_RUNTIME_PATH", None)

    def tearDown(self):
        if self._previous is None:
            os.environ.pop("UBSAN_RUNTIME_PATH", None)
        else:
            os.environ["UBSAN_RUNTIME_PATH"] = self._previous

    def test_configured_path_is_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Path(tmp) / "libclang_rt.ubsan_standalone.so"
            runtime.write_text("")
            os.environ["UBSAN_RUNTIME_PATH"] = str(runtime)

            self.assertEqual(get_ubsan_runtime_path(Path(tmp)), runtime.resolve())

    def test_configured_path_must_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["UBSAN_RUNTIME_PATH"] = str(Path(tmp) / "absent.so")

            with self.assertRaises(FileNotFoundError):
                get_ubsan_runtime_path(Path(tmp))


if __name__ == "__main__":
    unittest.main()
