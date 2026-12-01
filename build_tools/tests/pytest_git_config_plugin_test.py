# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import subprocess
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
        options = tomllib.load(f)["tool"]["pytest"]["ini_options"]
    assert "-p" not in options["addopts"]
