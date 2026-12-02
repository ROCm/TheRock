# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for how the rocm-profiler console scripts start the profiler tools."""

import importlib.util
import os
from pathlib import Path
import sys
import types

import pytest

_CLI_PATH = (
    Path(__file__).resolve().parent.parent
    / "templates"
    / "rocm-profiler"
    / "src"
    / "rocm_profiler"
    / "_cli.py"
)
_PACKAGE = "rocm_profiler_under_test"
_PAYLOAD = "rocm_profiler_payload_under_test"


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """Load the template _cli.py against a fake payload package in tmp_path."""
    payload_dir = tmp_path / _PAYLOAD
    (payload_dir / "bin").mkdir(parents=True)
    for name in ("rocprof-compute", "rocprof-sys-avail"):
        (payload_dir / "bin" / name).write_text("")

    payload = types.ModuleType(_PAYLOAD)
    payload.__file__ = os.fspath(payload_dir / "__init__.py")

    class _Package:
        def get_py_package_name(self):
            return _PAYLOAD

    dist_info = types.ModuleType(f"{_PACKAGE}._dist_info")
    dist_info.ALL_PACKAGES = {"profiler": _Package()}
    package = types.ModuleType(_PACKAGE)
    package.__path__ = []

    spec = importlib.util.spec_from_file_location(f"{_PACKAGE}._cli", _CLI_PATH)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _PACKAGE, package)
    monkeypatch.setitem(sys.modules, f"{_PACKAGE}._dist_info", dist_info)
    monkeypatch.setitem(sys.modules, _PAYLOAD, payload)
    monkeypatch.setitem(sys.modules, f"{_PACKAGE}._cli", module)
    spec.loader.exec_module(module)

    module.payload_bin = payload_dir / "bin"
    return module


@pytest.fixture
def execve(cli, monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli.os, "execve", lambda path, argv, env: calls.append((path, argv, env))
    )
    monkeypatch.setattr(cli.sys, "argv", ["rocprof-compute", "--version"])
    return calls


def test_python_tool_runs_on_the_interpreter_of_the_console_script(cli, execve):
    cli.rocprof_compute()

    tool = os.fspath(cli.payload_bin / "rocprof-compute")
    assert execve[0][0] == sys.executable
    assert execve[0][1] == [sys.executable, tool, "--version"]


def test_python_tool_without_interpreter_path_runs_the_file_itself(
    cli, execve, monkeypatch
):
    monkeypatch.setattr(cli.sys, "executable", "")

    cli.rocprof_compute()

    tool = os.fspath(cli.payload_bin / "rocprof-compute")
    assert execve[0][0] == tool
    assert execve[0][1] == [tool, "--version"]


def test_native_tool_is_not_run_through_python(cli, execve, monkeypatch):
    monkeypatch.setattr(cli.sys, "argv", ["rocprof-sys-avail", "-a"])

    cli.rocprof_sys_avail()

    tool = os.fspath(cli.payload_bin / "rocprof-sys-avail")
    assert execve[0][0] == tool
    assert execve[0][1] == [tool, "-a"]
