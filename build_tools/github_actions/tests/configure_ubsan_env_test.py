#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for configure_ubsan_env.py"""

import os
import platform
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from configure_ubsan_env import UBSAN_SUPPRESSIONS, main, resolve_ubsan_env
from sanitizer_env import SanitizerEnvironmentError
from workflow_utils import WORKFLOWS_DIR, get_workflow_job, load_workflow

RUNTIME = "libclang_rt.ubsan_standalone.so"
ARCH_RUNTIME = f"libclang_rt.ubsan_standalone-{platform.machine()}.so"


def _make_toolchain(
    bin_dir: Path,
    *,
    compiler: str = "clang",
    runtime_name: str | None = RUNTIME,
    symbolizer: bool = True,
) -> None:
    """Writes a compiler stub that answers clang's -print-*-name queries.

    Like real clang, it echoes the requested name when it has no such file.
    """
    bin_dir.mkdir(parents=True)
    lines = ["#!/bin/sh"]
    if runtime_name:
        runtime = bin_dir.parent / "runtime" / runtime_name
        runtime.parent.mkdir()
        runtime.touch()
        lines.append(
            f'[ "$1" = "-print-file-name={runtime_name}" ] && echo "{runtime}" && exit'
        )
    if symbolizer:
        path = bin_dir / "llvm-symbolizer"
        path.touch(mode=0o755)
        lines.append(
            f'[ "$1" = "-print-prog-name=llvm-symbolizer" ] && echo "{path}" && exit'
        )
    lines.append('echo "${1#*=}"')
    stub = bin_dir / compiler
    stub.write_text("\n".join(lines) + "\n")
    stub.chmod(0o755)


@unittest.skipIf(os.name != "posix", "UBSan is not supported on Windows")
class ConfigureUbsanEnvTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        self.artifacts = self.tmp / "build"
        # Replace PATH so that a real toolchain on the machine is never found.
        patcher = mock.patch.dict(os.environ, {"PATH": str(self.tmp / "bin")})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("LD_LIBRARY_PATH", None)

    def _artifact_toolchain(self, **kwargs) -> None:
        _make_toolchain(self.artifacts / "llvm" / "bin", **kwargs)

    def test_artifact_tree(self):
        self._artifact_toolchain()
        env, warnings = resolve_ubsan_env(self.artifacts)

        self.assertEqual(warnings, [])
        self.assertEqual(
            env,
            {
                "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1:"
                f"suppressions={UBSAN_SUPPRESSIONS}",
                "UBSAN_SYMBOLIZER_PATH": str(
                    self.artifacts / "llvm" / "bin" / "llvm-symbolizer"
                ),
                "LD_LIBRARY_PATH": ":".join(
                    str(self.artifacts / d)
                    for d in ("lib", "lib/rocm_sysdeps/lib", "llvm/runtime")
                ),
            },
        )

    def test_existing_library_path_is_kept_last(self):
        self._artifact_toolchain()
        os.environ["LD_LIBRARY_PATH"] = "/existing"
        env, _ = resolve_ubsan_env(self.artifacts)
        self.assertTrue(env["LD_LIBRARY_PATH"].endswith("/llvm/runtime:/existing"))

    def test_arch_suffixed_runtime_name(self):
        self._artifact_toolchain(runtime_name=ARCH_RUNTIME)
        env, _ = resolve_ubsan_env(self.artifacts)
        self.assertIn(
            str(self.artifacts / "llvm" / "runtime"),
            env["LD_LIBRARY_PATH"].split(":"),
        )

    def test_python_install_leaves_library_path_alone(self):
        _make_toolchain(self.tmp / "bin", compiler="amdclang++")
        env, _ = resolve_ubsan_env()
        self.assertEqual(set(env), {"UBSAN_OPTIONS", "UBSAN_SYMBOLIZER_PATH"})

    def test_missing_symbolizer_warns(self):
        self._artifact_toolchain(symbolizer=False)
        env, warnings = resolve_ubsan_env(self.artifacts)
        self.assertNotIn("UBSAN_SYMBOLIZER_PATH", env)
        self.assertEqual(len(warnings), 1)
        self.assertIn("UBSAN reports will be unsymbolized", warnings[0])

    def test_missing_compiler_raises(self):
        with self.assertRaisesRegex(SanitizerEnvironmentError, "on PATH"):
            resolve_ubsan_env(self.artifacts)

    def test_missing_runtime_raises(self):
        self._artifact_toolchain(runtime_name=None)
        with self.assertRaisesRegex(
            SanitizerEnvironmentError, "not UBSAN-instrumented"
        ):
            resolve_ubsan_env(self.artifacts)

    def test_missing_suppressions_file_raises(self):
        self._artifact_toolchain()
        with self.assertRaisesRegex(SanitizerEnvironmentError, "suppressions"):
            resolve_ubsan_env(self.artifacts, suppressions=self.tmp / "absent.txt")

    def test_main_writes_github_env(self):
        self._artifact_toolchain()
        custom = self.tmp / "custom.txt"
        custom.touch()
        env_file = self.tmp / "github_env"
        env_file.touch()
        with mock.patch.dict(os.environ, {"GITHUB_ENV": str(env_file)}):
            main(
                ["--artifacts-dir", str(self.artifacts), "--suppressions", str(custom)]
            )

        written = dict(line.split("=", 1) for line in env_file.read_text().splitlines())
        self.assertEqual(
            written["UBSAN_OPTIONS"],
            f"print_stacktrace=1:halt_on_error=1:suppressions={custom}",
        )
        self.assertIn("UBSAN_SYMBOLIZER_PATH", written)
        self.assertIn("LD_LIBRARY_PATH", written)


class UbsanSuppressionsFileTest(unittest.TestCase):
    def test_entries_name_a_specific_check(self):
        for line in UBSAN_SUPPRESSIONS.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            with self.subTest(line=line):
                self.assertRegex(line, r"^[a-z-]+:\S")
                self.assertFalse(line.startswith("undefined:"))


class TestComponentWorkflowTest(unittest.TestCase):
    def test_step_runs_before_tests_for_either_input(self):
        """Release test runs name the sanitizer only in build_variant (#10790)."""
        workflow = load_workflow(WORKFLOWS_DIR / "test_component.yml")
        steps = get_workflow_job(workflow, "test_component")["steps"]
        names = [step.get("name") for step in steps]
        index = names.index("Enable UBSAN test flags")

        self.assertLess(index, names.index("Driver / GPU sanity check"))
        self.assertLess(index, names.index("Test"))
        self.assertIn("configure_ubsan_env.py", steps[index]["run"])
        for name in ("artifact_group", "build_variant"):
            self.assertIn(f"contains(inputs.{name}, 'ubsan')", steps[index]["if"])


if __name__ == "__main__":
    unittest.main()
