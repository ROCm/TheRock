# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

PLUGIN = "_therock_utils.pytest_git_config_plugin"
REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("identity", ["GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"])
def test_git_identity(identity: str, tmp_path: Path) -> None:
    """Check that pytest loads the plugin and Git receives its default identities."""
    result = subprocess.run(
        ["git", "var", identity],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.startswith("TheRock Tests <test@example.com> ")


def test_plugin_registered(pytestconfig: pytest.Config) -> None:
    assert pytestconfig.pluginmanager.has_plugin(PLUGIN)


def test_plugin_not_loaded_with_addopts() -> None:
    """pytest < 8.4 imports `-p` plugins before applying `pythonpath`.

    PyTorch CI pins an older pytest, so the root conftest.py loads the plugin.
    """
    with open(REPO_ROOT / "pyproject.toml", "rb") as f:
        addopts = tomllib.load(f)["tool"]["pytest"]["ini_options"]["addopts"]
    args = shlex.split(" ".join(addopts))
    plugins = [b for a, b in zip(args, args[1:]) if a == "-p"]
    plugins += [a[2:] for a in args if a.startswith("-p") and a != "-p"]
    assert PLUGIN not in plugins


def test_external_config_skips_plugin(tmp_path: Path) -> None:
    """Under another config, `pythonpath` is unset and the plugin is not importable."""
    ini = tmp_path / "pytest.ini"
    ini.write_text("[pytest]\n")
    env = {
        k: v for k, v in os.environ.items() if k not in ("PYTEST_ADDOPTS", "PYTHONPATH")
    }
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-c", str(ini), "-p", "no:cacheprovider"]
        + ["--collect-only", "-q", __file__],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
