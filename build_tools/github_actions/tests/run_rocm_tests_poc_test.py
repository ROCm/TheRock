# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os
import sys
from pathlib import Path

import pytest

# Add github_actions to path so run_rocm_tests_poc is importable.
sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import run_rocm_tests_poc


@pytest.fixture
def step_summary(tmp_path, monkeypatch) -> Path:
    """Points GITHUB_STEP_SUMMARY and RUNNER_TEMP at files under tmp_path."""
    summary = tmp_path / "step_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", os.fspath(summary))
    monkeypatch.setenv("RUNNER_TEMP", os.fspath(tmp_path / "runner_temp"))
    (tmp_path / "runner_temp").mkdir()
    return summary


def _run_kwargs(tmp_path: Path) -> dict:
    rocm_tests_dir = tmp_path / "rocm-tests"
    rocm_tests_dir.mkdir()
    return {
        "rocm_tests_dir": rocm_tests_dir,
        "rock_dir": tmp_path / "rock",
        "results_dir": tmp_path / "results",
        "test_paths": ["tests/e2e/system_tools/cmake_path_verifier"],
        "marker": "hw.cpu_only and ci.nightly",
        "rocm_tests_ref": "abc123",
        "rock_source": "latest nightly tarball",
    }


def test_build_pytest_args_selects_tests_and_writes_reports(tmp_path):
    args = run_rocm_tests_poc.build_pytest_args(
        test_paths=["tests/a", "tests/b"],
        rock_dir=tmp_path / "rock",
        marker="hw.cpu_only and ci.nightly",
        results_dir=tmp_path / "results",
    )

    assert args[:2] == ["tests/a", "tests/b"]
    assert args[args.index("-m") + 1] == "hw.cpu_only and ci.nightly"
    assert "--mock-gpu" in args
    assert f"--rock-dir={tmp_path / 'rock'}" in args
    assert f"--html={tmp_path / 'results' / 'report.html'}" in args
    assert f"--json-report-file={tmp_path / 'results' / 'report.json'}" in args


def test_main_returns_pytest_exit_code_and_publishes_summary(
    tmp_path, monkeypatch, step_summary
):
    kwargs = _run_kwargs(tmp_path)

    def fake_pytest_main(pytest_args, plugins):
        # rocm-tests writes summary.md at session end; simulate that.
        kwargs["results_dir"].mkdir(parents=True, exist_ok=True)
        (kwargs["results_dir"] / "summary.md").write_text("| TOTAL | 2 passed |\n")
        return 3

    monkeypatch.setattr(run_rocm_tests_poc.pytest, "main", fake_pytest_main)

    assert run_rocm_tests_poc.run_tests(**kwargs) == 3

    published = step_summary.read_text()
    assert "rocm-tests ref: `abc123`" in published
    assert "pytest exit code: 3" in published
    assert "| TOTAL | 2 passed |" in published


def test_summary_is_published_when_pytest_raises(tmp_path, monkeypatch, step_summary):
    kwargs = _run_kwargs(tmp_path)

    def fake_pytest_main(pytest_args, plugins):
        raise RuntimeError("collection exploded")

    monkeypatch.setattr(run_rocm_tests_poc.pytest, "main", fake_pytest_main)

    with pytest.raises(RuntimeError, match="collection exploded"):
        run_rocm_tests_poc.run_tests(**kwargs)

    published = step_summary.read_text()
    assert "pytest exit code: not returned" in published
    assert "No summary.md produced" in published


def test_main_fails_fast_when_rocm_tests_dir_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="rocm-tests checkout not found"):
        run_rocm_tests_poc.main(
            [
                "--rocm-tests-dir",
                os.fspath(tmp_path / "missing"),
                "--rock-dir",
                os.fspath(tmp_path / "rock"),
                "--results-dir",
                os.fspath(tmp_path / "results"),
                "--test-paths",
                "tests/a",
                "--marker",
                "hw.cpu_only",
            ]
        )
