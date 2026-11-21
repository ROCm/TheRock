#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise sanitizer runtime discovery and environment export behavior."""

import contextlib
import io
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))
from configure_sanitizer_env import main, resolve_sanitizer_env


def install_tool(path: Path, fixture: str = "clang.sh") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).parent / "testdata/sanitizer_env" / fixture, path)
    path.chmod(0o755)


def artifacts(
    root: Path,
    sanitizer: str,
    *,
    runtime_name: str | None = None,
    tool_directory: str = "llvm/bin",
) -> Path:
    name = runtime_name or f"libclang_rt.{sanitizer}.so"
    runtime = root / "lib/llvm/lib/clang/24/lib" / name
    runtime.parent.mkdir(parents=True, exist_ok=True)
    runtime.touch()
    tool_dir = root / tool_directory
    install_tool(tool_dir / "clang")
    (tool_dir / "runtime-path").write_text(str(runtime) + "\n")
    # Only the symbolizer's executable path is discovered; it is never invoked.
    install_tool(tool_dir / "llvm-symbolizer")
    return runtime


@unittest.skipUnless(
    os.name == "posix", "artifact compiler fixtures use POSIX executables"
)
class SanitizerEnvironmentTest(unittest.TestCase):
    def test_discovers_runtime_names_and_tool_directories(self):
        # LLVM_ENABLE_PER_TARGET_RUNTIME_DIR changes the runtime filename.
        # Artifact installs expose llvm/bin; installed distributions may only
        # expose lib/llvm/bin. Check those independent fallbacks once each.
        for runtime_name, tool_directory in (
            ("libclang_rt.tsan.so", "llvm/bin"),
            (f"libclang_rt.tsan-{platform.machine()}.so", "llvm/bin"),
            ("libclang_rt.tsan.so", "lib/llvm/bin"),
        ):
            with self.subTest(runtime=runtime_name, tools=tool_directory):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    runtime = artifacts(
                        root,
                        "tsan",
                        runtime_name=runtime_name,
                        tool_directory=tool_directory,
                    )
                    env = resolve_sanitizer_env(root, "tsan")
                    self.assertEqual(env["TSAN_RUNTIME_PATH"], str(runtime))
                    self.assertEqual(
                        env["TSAN_SYMBOLIZER_PATH"],
                        str(root / tool_directory / "llvm-symbolizer"),
                    )

    def test_preserves_library_paths_without_preloading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = artifacts(root, "tsan")
            with mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/existing/lib"}):
                env = resolve_sanitizer_env(root, "tsan")
            self.assertEqual(env["LD_LIBRARY_PATH"].split(":")[0], str(runtime.parent))
            self.assertEqual(env["LD_LIBRARY_PATH"].split(":")[-1], "/existing/lib")
            self.assertNotIn("LD_PRELOAD", env)
            self.assertNotIn("HSA_XNACK", env)
            self.assertNotIn("ASAN_OPTIONS", env)

    def test_compiler_failure_warns_immediately(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            install_tool(root / "llvm/bin/clang", "failing-clang.sh")
            with self.assertLogs(level="WARNING") as logs:
                env = resolve_sanitizer_env(root, "tsan")
            self.assertNotIn("TSAN_RUNTIME_PATH", env)
            self.assertIn("Could not query", logs.output[0])

    def test_missing_symbolizer_keeps_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = artifacts(root, "tsan")
            (root / "llvm/bin/llvm-symbolizer").unlink()
            with self.assertLogs(level="WARNING") as logs:
                env = resolve_sanitizer_env(root, "tsan")
            self.assertEqual(env["TSAN_RUNTIME_PATH"], str(runtime))
            self.assertNotIn("TSAN_SYMBOLIZER_PATH", env)
            self.assertTrue(any("unsymbolized" in line for line in logs.output))

    def test_exports_to_github_env(self):
        for variant in ("asan", "host-asan", "asan-debug", "host-asan-debug", "tsan"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                kind = "tsan" if variant == "tsan" else "asan"
                runtime = artifacts(root, kind)
                output = root / "github_env"
                with mock.patch.dict(os.environ, {"GITHUB_ENV": str(output)}):
                    self.assertEqual(
                        main(["--artifacts-dir", tmp, "--build-variant", variant]), 0
                    )
                exported = dict(
                    line.split("=", 1) for line in output.read_text().splitlines()
                )
                self.assertEqual(exported[f"{kind.upper()}_RUNTIME_PATH"], str(runtime))
                self.assertIn(f"{kind.upper()}_OPTIONS", exported)
                if kind == "asan":
                    self.assertNotIn("TSAN_OPTIONS", exported)

    def test_shell_exports_quote_paths_with_spaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "artifact tree"
            runtime = artifacts(root, "tsan")
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                self.assertEqual(
                    main(
                        [
                            "--artifacts-dir",
                            str(root),
                            "--build-variant",
                            "tsan",
                            "--output-format",
                            "shell",
                        ],
                    ),
                    0,
                )
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    captured.getvalue() + '\nprintf "%s" "$TSAN_RUNTIME_PATH"',
                ],
                cwd="/",
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(result.stdout, str(runtime))


class MissingSanitizerEnvironmentTest(unittest.TestCase):
    def test_missing_runtime_policy_and_no_partial_tsan_export(self):
        for variant, expected in (
            ("asan", 0),
            ("host-asan", 0),
            ("asan-debug", 0),
            ("host-asan-debug", 0),
            ("tsan", 1),
        ):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "github_env"
                with mock.patch.dict(
                    os.environ, {"GITHUB_ENV": str(output)}
                ), self.assertLogs(level="WARNING"):
                    result = main(["--artifacts-dir", tmp, "--build-variant", variant])
                self.assertEqual(result, expected)
                if variant == "tsan":
                    self.assertFalse(output.exists())
                else:
                    self.assertNotIn("ASAN_RUNTIME_PATH", output.read_text())

    def test_rejects_unknown_variant(self):
        with self.assertRaises(ValueError):
            resolve_sanitizer_env(Path("/unused"), "release")


if __name__ == "__main__":
    unittest.main()
