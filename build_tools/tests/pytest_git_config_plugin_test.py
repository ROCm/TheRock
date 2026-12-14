# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import subprocess
from pathlib import Path

import pytest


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
