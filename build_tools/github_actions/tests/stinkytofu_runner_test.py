# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import subprocess
import sys
from pathlib import Path

import pytest

from github_actions.test_executable_scripts import test_stinkytofu


def test_collects_installed_tests_under_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Match the checkout's suffix-only collection rule and its place above build/.
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npython_files = ["*_test.py"]\n', encoding="utf-8"
    )
    rocm_dir = tmp_path / "build"
    test_dir = rocm_dir / "bin" / "stinkytofu"
    binding_tests = test_dir / "python-tests"
    rocisa_tests = rocm_dir / "share" / "hipblaslt" / "tensilelite" / "rocisa_tests"
    for path in (binding_tests, rocisa_tests, test_dir / "filecheck"):
        path.mkdir(parents=True)
    (test_dir / "intrinsics.st.bc").touch()
    (test_dir / "filecheck" / "fixture.s").touch()
    for path in (
        binding_tests / "test_bindings.py",
        rocisa_tests / "test_streamk_fences.py",
    ):
        path.write_text("def test_installed():\n    pass\n", encoding="utf-8")

    run = subprocess.run
    completed_suites = []

    def run_python(
        command: list[str], *, cwd: Path, env: dict[str, str], check: bool
    ) -> None:
        # Skip only the native tools; run real pytest in each installed location.
        if command[0] == sys.executable:
            run(command, cwd=cwd, env=env, check=check)
            completed_suites.append(Path(command[-1]))

    monkeypatch.setenv("THEROCK_BIN_DIR", str(test_dir.parent))
    monkeypatch.setattr(subprocess, "run", run_python)
    test_stinkytofu.main()

    assert completed_suites == [binding_tests, rocisa_tests / "test_streamk_fences.py"]
