# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from pathlib import Path
import platform
import shutil
import sys

PREFIX = sys.argv[1]

if platform.system() == "Linux":
    lib_dir = Path(PREFIX) / "lib"
    # On Linux only the static library is built. Consumers that link with -lz
    # (zlib.pc, autotools builds) find it as libz.a.
    (lib_dir / "libz.a").symlink_to("librocm_sysdeps_z.a")

# Remove zlib's auto-generated cmake config; TheRock provides its own in
# lib/cmake/ZLIB/. On Windows the case-insensitive filesystem makes
# lib/cmake/zlib the same directory, causing conflicts if both exist.
cmake_dir = Path(PREFIX) / "lib" / "cmake" / "zlib"
if cmake_dir.is_dir():
    shutil.rmtree(cmake_dir)

# Remove zlib's auto-generated pkg-config file, which hardcodes the build-time
# prefix. TheRock installs its own relocatable zlib.pc to the same path, so
# leaving this one in place makes the result depend on install ordering.
pc_file = Path(PREFIX) / "lib" / "pkgconfig" / "zlib.pc"
if pc_file.exists():
    pc_file.unlink()
