# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from pathlib import Path
import subprocess

import pytest

from therock_fingerprint_test_utils import cmake_project_setup, write


@pytest.mark.parametrize("sanitizer", ["TSAN", "HOST_ASAN", "ASAN", "OFF"])
def test_subproject_sanitizer_toolchain(tmp_path: Path, sanitizer: str) -> None:
    write(
        tmp_path / "parent/CMakeLists.txt",
        cmake_project_setup("sanitizer_toolchain")
        + """
        add_custom_target(hip-clr)
        set_target_properties(hip-clr PROPERTIES
          THEROCK_SUBPROJECT cmake THEROCK_DIST_DIR "${CMAKE_BINARY_DIR}/llvm")
        file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/llvm/lib/llvm/lib/clang/24")
        add_custom_target(child)
        set_target_properties(child PROPERTIES THEROCK_AMDGPU_TARGETS "gfx942;gfx1100")
        foreach(lang C CXX HIP)
          set(CMAKE_${lang}_FLAGS "-DKEEP_${lang}")
          set(CMAKE_${lang}_COMPILER_LAUNCHER "ccache")
        endforeach()
        # Some launchers invoke ccache internally. Observe their environment.
        set(CMAKE_CXX_COMPILER_LAUNCHER "${CMAKE_COMMAND};-P;${CMAKE_CURRENT_SOURCE_DIR}/launcher.cmake")
        _therock_cmake_subproject_setup_toolchain(child amd-hip "${CMAKE_BINARY_DIR}/toolchain.cmake")
        """,
    )
    write(
        tmp_path / "parent/launcher.cmake",
        'file(WRITE "launcher-env.txt" "$ENV{CCACHE_DISABLE}")',
    )
    write(
        tmp_path / "child/CMakeLists.txt",
        """
        cmake_minimum_required(VERSION 3.25)
        project(observe_flags NONE)
        # Exercise CXX link options without needing the ROCm compiler.
        set(CMAKE_CXX_COMPILER_ID Clang)
        set(CMAKE_CXX_LINK_EXECUTABLE "echo <LINK_FLAGS>")
        file(TOUCH "${CMAKE_BINARY_DIR}/probe.o")
        add_executable(probe "${CMAKE_BINARY_DIR}/probe.o")
        set_property(TARGET probe PROPERTY LINKER_LANGUAGE CXX)
        target_link_options(probe PRIVATE --hip-link)
        foreach(lang C CXX HIP)
          file(WRITE "${CMAKE_BINARY_DIR}/${lang}-flags.txt" "${CMAKE_${lang}_FLAGS_INIT}")
        endforeach()
        file(WRITE "${CMAKE_BINARY_DIR}/targets.txt" "${CMAKE_HIP_ARCHITECTURES}")
        file(WRITE "${CMAKE_BINARY_DIR}/launchers.txt" "${CMAKE_C_COMPILER_LAUNCHER}/${CMAKE_HIP_COMPILER_LAUNCHER}")
        unset(ENV{CCACHE_DISABLE})
        execute_process(COMMAND ${CMAKE_CXX_COMPILER_LAUNCHER}
          WORKING_DIRECTORY "${CMAKE_BINARY_DIR}" COMMAND_ERROR_IS_FATAL ANY)
        """,
    )
    parent = tmp_path / "parent-build"
    child = tmp_path / "child-build"
    for name, build, option in (
        ("parent", parent, f"-DTHEROCK_SANITIZER={sanitizer}"),
        ("child", child, f"-DCMAKE_TOOLCHAIN_FILE={parent / 'toolchain.cmake'}"),
    ):
        subprocess.run(
            ["cmake", "-GNinja", "-S", tmp_path / name, "-B", build, option],
            check=True,
        )

    targets = "gfx942:xnack+;gfx1100" if sanitizer == "ASAN" else "gfx942;gfx1100"
    assert (child / "targets.txt").read_text() == targets
    assert (child / "launchers.txt").read_text() == (
        "/" if sanitizer == "TSAN" else "ccache/ccache"
    )
    assert (child / "launcher-env.txt").read_text() == (
        "1" if sanitizer == "TSAN" else ""
    )
    if sanitizer == "TSAN":
        link = subprocess.check_output(
            ["ninja", "-C", child, "-t", "commands", "probe"], text=True
        ).split()
        assert link.count("-fsanitize=thread") == 1
        assert link[link.index("-fsanitize=thread") - 1] == "-Xarch_host"
        assert "-shared-libsan" in link
    for lang in ("C", "CXX", "HIP"):
        flags = (child / f"{lang}-flags.txt").read_text().split()
        assert f"-DKEEP_{lang}" in flags
        if sanitizer == "OFF":
            assert not any(flag.startswith("-fsanitize=") for flag in flags)
        else:
            kind = "thread" if sanitizer == "TSAN" else "address"
            for flag in (f"-fsanitize={kind}", "-fno-omit-frame-pointer"):
                index = flags.index(flag)
                assert (index > 0 and flags[index - 1] == "-Xarch_host") == (
                    sanitizer in ("TSAN", "HOST_ASAN")
                )
