# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import pytest

from validate_windows_driver import main, validate_artifacts


ARTIFACT_PATHS = (
    "compiler/amd-comgr/stage/bin/amd_comgr.dll",
    "compiler/amd-comgr/stage/bin/amd_comgr.pdb",
    "core/clr/stage/bin/amdhip64_7.dll",
    "core/clr/stage/bin/hiprtc0700.dll",
    "core/clr/stage/bin/hiprtc-builtins0700.dll",
    "core/ocl-clr/stage/bin/amdocl64.dll",
    "core/ocl-icd/stage/bin/OpenCL.dll",
    "core/rocm-kpack/stage/bin/rocm_kpack.dll",
)


@pytest.fixture
def staged_build(tmp_path: Path) -> Path:
    for relative_path in ARTIFACT_PATHS:
        artifact = tmp_path / relative_path
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b"driver artifact fixture")
    return tmp_path


def test_complete_driver_artifacts(staged_build: Path) -> None:
    validate_artifacts(staged_build)


@pytest.mark.parametrize("relative_path", ARTIFACT_PATHS)
def test_missing_driver_artifact(staged_build: Path, relative_path: str) -> None:
    (staged_build / relative_path).unlink()
    with pytest.raises(ValueError, match="Expected one driver artifact"):
        validate_artifacts(staged_build)


@pytest.mark.parametrize("relative_path", ARTIFACT_PATHS)
def test_empty_driver_artifact(staged_build: Path, relative_path: str) -> None:
    (staged_build / relative_path).write_bytes(b"")
    with pytest.raises(ValueError, match="not a nonempty file"):
        validate_artifacts(staged_build)


def test_directory_is_not_an_artifact(staged_build: Path) -> None:
    artifact = staged_build / ARTIFACT_PATHS[0]
    artifact.unlink()
    artifact.mkdir()
    with pytest.raises(ValueError, match="not a nonempty file"):
        validate_artifacts(staged_build)


def test_stale_runtime_version_is_rejected(staged_build: Path) -> None:
    (staged_build / "core/clr/stage/bin/amdhip64_6.dll").write_bytes(b"stale DLL")
    with pytest.raises(ValueError, match="found 2"):
        validate_artifacts(staged_build)


def test_missing_build_tree(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="found 0"):
        validate_artifacts(tmp_path / "missing-build")


def test_custom_comgr_name_cli(staged_build: Path) -> None:
    comgr_bin = staged_build / "compiler/amd-comgr/stage/bin"
    (comgr_bin / "amd_comgr.dll").rename(comgr_bin / "amd_comgr_3.dll")
    (comgr_bin / "amd_comgr.pdb").rename(comgr_bin / "amd_comgr_3.pdb")
    main(["--build-dir", str(staged_build), "--comgr-dll-name", "amd_comgr_3.dll"])


def test_default_comgr_does_not_satisfy_custom_name(staged_build: Path) -> None:
    with pytest.raises(ValueError, match=r"amd_comgr_3\.dll, found 0"):
        validate_artifacts(staged_build, comgr_dll_name="amd_comgr_3.dll")


def test_custom_comgr_requires_matching_pdb(staged_build: Path) -> None:
    comgr_bin = staged_build / "compiler/amd-comgr/stage/bin"
    (comgr_bin / "amd_comgr.dll").rename(comgr_bin / "amd_comgr_3.dll")
    with pytest.raises(ValueError, match=r"amd_comgr_3\.pdb, found 0"):
        validate_artifacts(staged_build, comgr_dll_name="amd_comgr_3.dll")


@pytest.mark.parametrize(
    "name",
    [
        "",
        ".dll",
        "amd_comgr_3",
        "amd_comgr_3.pdb",
        "../amd_comgr_3.dll",
        r"dir\amd_comgr_3.dll",
        "C:/amd_comgr_3.dll",
        "amd_comgr_*.dll",
        "amd_comgr_[3].dll",
    ],
)
def test_invalid_comgr_name(staged_build: Path, name: str) -> None:
    with pytest.raises(ValueError, match="Invalid Comgr DLL filename"):
        validate_artifacts(staged_build, comgr_dll_name=name)


def configure_cmake_fixture(
    tmp_path: Path,
    *,
    comgr_dll_name: str = "",
    missing: str = "",
    windows: bool = True,
    driver: bool = True,
) -> Path:
    for tool in ("cmake", "ninja"):
        if shutil.which(tool) is None:
            pytest.skip(f"{tool} is required for CMake integration tests")

    source_dir = tmp_path / "source"
    build_dir = tmp_path / "build"
    source_dir.mkdir()
    artifact_paths = list(ARTIFACT_PATHS)
    if comgr_dll_name:
        artifact_paths[0] = f"compiler/amd-comgr/stage/bin/{comgr_dll_name}"
        artifact_paths[1] = str(Path(artifact_paths[0]).with_suffix(".pdb"))
    stage_artifacts = {
        "amd-comgr+stage": artifact_paths[:2],
        "hip-clr+stage": [*artifact_paths[2:5], artifact_paths[7]],
        "ocl-clr+stage": artifact_paths[5:7],
    }
    root = Path(__file__).resolve().parents[2]
    project = textwrap.dedent(
        f"""
        cmake_minimum_required(VERSION 3.25)
        project(windows_driver_fixture NONE)
        set(THEROCK_SOURCE_DIR "{root.as_posix()}")
        set(THEROCK_BINARY_DIR "${{CMAKE_BINARY_DIR}}")
        set(Python3_EXECUTABLE "{Path(sys.executable).as_posix()}")
        set(WIN32 {"ON" if windows else "OFF"})
        set(THEROCK_FLAG_WINDOWS_DRIVER_BUILD {"ON" if driver else "OFF"})
        set(THEROCK_BUILD_TESTING OFF)
        set(THEROCK_COMGR_DLL_NAME "{comgr_dll_name}")
        include("${{THEROCK_SOURCE_DIR}}/cmake/therock_testing.cmake")
        """
    )
    # Only the dependency targets create files, so validation must wait for them.
    for target, artifacts in stage_artifacts.items():
        stage_script = source_dir / f"{target}.cmake"
        stage_script.write_text(
            "".join(
                f'file(MAKE_DIRECTORY "{(build_dir / path).parent.as_posix()}")\n'
                f'file(WRITE "{(build_dir / path).as_posix()}" "fixture")\n'
                for path in artifacts
                if Path(path).name != missing
            ),
            encoding="utf-8",
        )
        project += (
            f'add_custom_target({target} COMMAND "${{CMAKE_COMMAND}}" '
            f'-P "{stage_script.as_posix()}")\n'
        )
    project += "therock_add_windows_driver_validation()\n"
    (source_dir / "CMakeLists.txt").write_text(project, encoding="utf-8")
    configured = subprocess.run(
        ["cmake", "-S", str(source_dir), "-B", str(build_dir), "-G", "Ninja"],
        capture_output=True,
        text=True,
    )
    assert configured.returncode == 0, configured.stdout + configured.stderr
    return build_dir


def build_validation_target(build_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--target",
            "therock-validate-windows-driver",
        ],
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("comgr_dll_name", ["", "amd_comgr_3.dll"])
def test_cmake_target_stages_and_validates(tmp_path: Path, comgr_dll_name: str) -> None:
    build_dir = configure_cmake_fixture(tmp_path, comgr_dll_name=comgr_dll_name)
    result = build_validation_target(build_dir)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Validated Windows driver Comgr and runtime artifacts." in result.stdout


def test_cmake_target_rejects_missing_pdb(tmp_path: Path) -> None:
    build_dir = configure_cmake_fixture(
        tmp_path, comgr_dll_name="amd_comgr_3.dll", missing="amd_comgr_3.pdb"
    )
    result = build_validation_target(build_dir)
    assert result.returncode != 0
    assert "amd_comgr_3.pdb, found 0" in result.stdout + result.stderr


@pytest.mark.parametrize("windows,driver", [(False, True), (True, False)])
def test_cmake_target_only_for_windows_driver_builds(
    tmp_path: Path, windows: bool, driver: bool
) -> None:
    build_dir = configure_cmake_fixture(tmp_path, windows=windows, driver=driver)
    result = build_validation_target(build_dir)
    assert result.returncode != 0
    assert "unknown target 'therock-validate-windows-driver'" in result.stderr
