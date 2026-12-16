# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the Windows driver tarball builder."""

import os
from pathlib import Path
import sys
import tarfile
from unittest import mock

import pytest

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import build_windows_driver_tarball as driver_tarball

VERSION = "10.4.0.dev0+abc123"
DRIVER_FILES = (
    "bin/amd_comgr_3.dll",
    "bin/amd_comgr_3.pdb",
    "bin/amdhip64_7.dll",
    "bin/hiprtc0719.dll",
    "bin/hiprtc-builtins0719.dll",
    "bin/amdocl64.dll",
    "bin/OpenCL.dll",
    "bin/rocm_kpack.dll",
)


def write_driver_tree(root: Path, files: tuple[str, ...] = DRIVER_FILES) -> None:
    for relative_path in files:
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"driver file fixture")


def test_validate_finds_comgr_and_runtimes(tmp_path: Path) -> None:
    write_driver_tree(tmp_path)
    found = driver_tarball.validate_driver_files(tmp_path)
    assert found.comgr_dll.name == "amd_comgr_3.dll"
    assert found.comgr_pdb.name == "amd_comgr_3.pdb"
    assert len(found.runtime_files) == len(driver_tarball.REQUIRED_RUNTIME_FILES)


@pytest.mark.parametrize("missing", DRIVER_FILES)
def test_validate_rejects_missing_file(tmp_path: Path, missing: str) -> None:
    write_driver_tree(tmp_path, tuple(f for f in DRIVER_FILES if f != missing))
    with pytest.raises(ValueError, match="found 0"):
        driver_tarball.validate_driver_files(tmp_path)


def test_validate_requires_pdb_matching_comgr_dll(tmp_path: Path) -> None:
    write_driver_tree(tmp_path)
    (tmp_path / "bin/amd_comgr_3.pdb").rename(tmp_path / "bin/amd_comgr.pdb")
    with pytest.raises(ValueError, match=r"amd_comgr_3\.pdb, found 0"):
        driver_tarball.validate_driver_files(tmp_path)


def test_validate_rejects_two_runtime_versions(tmp_path: Path) -> None:
    write_driver_tree(tmp_path, DRIVER_FILES + ("bin/amdhip64_6.dll",))
    with pytest.raises(ValueError, match="found 2"):
        driver_tarball.validate_driver_files(tmp_path)


def test_validate_rejects_empty_file(tmp_path: Path) -> None:
    write_driver_tree(tmp_path)
    (tmp_path / "bin/amdocl64.dll").write_bytes(b"")
    with pytest.raises(ValueError, match="nonempty"):
        driver_tarball.validate_driver_files(tmp_path)


def run_build(tmp_path: Path, fake_fetch) -> Path:
    output_dir = tmp_path / "out"
    with mock.patch.object(driver_tarball, "fetch_driver_artifacts", fake_fetch):
        driver_tarball.main(
            [
                "build",
                "--run-id=12345",
                f"--package-version={VERSION}",
                f"--output-dir={output_dir}",
            ]
        )
    return output_dir


def test_build_packages_fetched_driver_files(tmp_path: Path) -> None:
    fetch = mock.Mock(side_effect=lambda **kw: write_driver_tree(kw["output_dir"]))
    output_dir = run_build(tmp_path, fetch)

    assert fetch.call_args.kwargs["artifacts_release_type"] == "ci"
    tarball = output_dir / f"therock-dist-windows-driver-{VERSION}.tar.gz"
    with tarfile.open(tarball) as archive:
        names = {name.removeprefix("./") for name in archive.getnames()}
    assert set(DRIVER_FILES) <= names
    assert not (output_dir / ".work").exists()


def test_build_fails_without_driver_files(tmp_path: Path) -> None:
    fetch = mock.Mock(side_effect=lambda **kw: kw["output_dir"].mkdir(parents=True))
    with pytest.raises(ValueError, match="found 0"):
        run_build(tmp_path, fetch)
    assert not list((tmp_path / "out").glob("*.tar.gz"))


def test_upload_copies_tarball_to_run_tarballs(tmp_path: Path) -> None:
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    name = f"therock-dist-windows-driver-{VERSION}.tar.gz"
    (input_dir / name).write_bytes(b"tarball fixture")
    staging = tmp_path / "staging"

    driver_tarball.main(
        [
            "upload",
            f"--input-dir={input_dir}",
            "--run-id=12345",
            "--release-type=dev",
            f"--local-output-dir={staging}",
        ]
    )

    assert (staging / "12345-windows" / "tarballs" / name).read_bytes() == (
        b"tarball fixture"
    )


def test_upload_requires_one_driver_tarball(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="found 0"):
        driver_tarball.main(
            [
                "upload",
                f"--input-dir={tmp_path}",
                "--run-id=12345",
                "--release-type=dev",
                f"--local-output-dir={tmp_path / 'staging'}",
            ]
        )
