# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import write_torch_versions as m


def test_torch_only_accepts_split_ci_wheels(tmp_path):
    version = "2.12.0+devrocm10.2.0.dev0.abcdef"
    (tmp_path / f"torch-{version}-cp312-cp312-linux_x86_64.whl").touch()
    (
        tmp_path / f"amd_torch_device_gfx942-{version}-cp312-cp312-linux_x86_64.whl"
    ).touch()
    assert m.get_all_wheel_versions(tmp_path, torch_only=True) == {
        "torch_version": version
    }


def test_torch_only_requires_torch(tmp_path):
    with pytest.raises(FileNotFoundError, match="Did not find torch wheel"):
        m.get_all_wheel_versions(tmp_path, torch_only=True)


def test_release_still_requires_companion_wheels(tmp_path):
    (tmp_path / "torch-2.12.0-cp312-cp312-win_amd64.whl").touch()
    with pytest.raises(FileNotFoundError, match="Did not find torchaudio wheel"):
        m.get_all_wheel_versions(tmp_path, os="Windows")
