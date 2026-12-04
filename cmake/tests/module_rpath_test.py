# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Load installed modules with TheRock-managed and project-managed RPATHs."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(sys.platform != "linux", reason="ELF RPATH test")
def test_module_rpath(tmp_path: Path) -> None:
    build = tmp_path / "build"
    install = tmp_path / "install"
    (tmp_path / "runtime.c").write_text("int value(void) { return 42; }\n")
    (tmp_path / "module.c").write_text(
        "extern int value(void); int module_value(void) { return value(); }\n"
    )
    (tmp_path / "CMakeLists.txt").write_text(
        f"""
cmake_minimum_required(VERSION 3.25)
project(module_rpath C)
set(THEROCK_SOURCE_DIR "{Path(__file__).resolve().parents[2].as_posix()}")
set(THEROCK_BINARY_DIR "${{CMAKE_BINARY_DIR}}")
set(THEROCK_STAGE_STAMP_FILE "${{CMAKE_BINARY_DIR}}/stage.stamp")
set(THEROCK_HARDENING_POLICY OFF)
set(THEROCK_INSTALL_RPATH_LIBRARY_DIR lib)
set(THEROCK_PRIVATE_INSTALL_RPATH_DIRS lib/runtime)
add_library(runtime_fixture SHARED runtime.c)
install(TARGETS runtime_fixture LIBRARY DESTINATION lib/runtime)

add_library(managed MODULE module.c)
target_link_libraries(managed PRIVATE runtime_fixture)
set_target_properties(managed PROPERTIES THEROCK_INSTALL_RPATH_ORIGIN lib/nested/module)
install(TARGETS managed LIBRARY DESTINATION lib/nested/module)

add_library(custom MODULE module.c)
target_link_libraries(custom PRIVATE runtime_fixture)
set_target_properties(custom PROPERTIES INSTALL_RPATH "$ORIGIN/../runtime")
install(TARGETS custom LIBRARY DESTINATION lib/custom)

include("${{THEROCK_SOURCE_DIR}}/cmake/therock_global_post_subproject.cmake")
"""
    )
    subprocess.run(["cmake", "-S", tmp_path, "-B", build, "-GNinja"], check=True)
    subprocess.run(["cmake", "--build", build], check=True)
    subprocess.run(["cmake", "--install", build, "--prefix", install], check=True)

    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("LD_PRELOAD", None)
    for module in ("lib/nested/module/libmanaged.so", "lib/custom/libcustom.so"):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import ctypes, sys; assert ctypes.CDLL(sys.argv[1]).module_value() == 42",
                install / module,
            ],
            check=True,
            env=env,
        )
