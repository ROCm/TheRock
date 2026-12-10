#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run examples/cpp-sdk-user against an installed ROCm prefix.

This is the ``find_package`` check that runs after the native Linux package
install test. It configures, builds, and runs ``examples/cpp-sdk-user`` against
the prefix the packages were installed into, so every ``find_package`` call in
that example is exercised against the installed files.

CI runs this file as a script from the ``find_package cmake test`` step of
``.github/workflows/test_native_linux_packages_install.yml``, right after
``native_linux_package_install_test.py``. ``--help`` shows the invocation.

The script has its own pass or fail result: it exits with the exit code of the
CMake driver, so the test is checked by running it. It has no separate unit
tests.

Steps (invoked one by one from main):

1. Parse the arguments. ``--prefix`` is required. The project and driver
   default to ``examples/cpp-sdk-user`` and
   ``examples/clean_configure_test_project.cmake`` in this checkout.
2. Check the layout: the prefix exists, the project and driver exist, and the
   build directory is outside the prefix.
3. Find ``cmake`` and choose the host C++ compiler (see below).
4. When ``--artifact-group`` is given, turn it into one device target for
   ``CMAKE_HIP_ARCHITECTURES``.
5. Build the ``cmake -E env CMAKE_PREFIX_PATH=<prefix> -- cmake ... -P <driver>``
   command and run it.
6. The driver configures the example, builds it, and runs its ``ctest`` tests.
   This script returns the driver's exit code. Setup errors (a bad path, an
   unknown artifact group, or ``cmake`` that cannot start) return 1 before any
   build.

Design notes:

- The install includes ``amdrocm`` and ``amdrocm-hpc-sdk``, so every
  ``THEROCK_ENABLE_*`` option stays at the project's default of ON. A missing
  config fails inside ``find_package``. This script does not scan the prefix or
  pass those flags.
- The host file ``hip-host-test.cpp`` includes the installed HIP headers. Those
  headers need a compiler newer than RHEL 8's GCC 8, so the host compile uses
  the Clang shipped in the prefix unless ``--cxx-compiler`` is set.
- The example enables the HIP language. Without an architecture, CMake looks
  for a GPU on the machine at configure time. Pass ``--artifact-group`` (the CI
  artifact group, such as ``gfx94X-dcgpu``) so the run does not depend on the
  runner having a GPU. Only the first target of the group is pinned.
"""

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Add build_tools to the import path for the shared AMDGPU target helpers.
BUILD_TOOLS_DIR = Path(__file__).resolve().parent.parent.parent
if str(BUILD_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(BUILD_TOOLS_DIR))

from _therock_utils.cmake_amdgpu_targets import amdgpu_family_map, expand_families
from _therock_utils.package_metadata import package_owner


# The checkout root gives the default --source-dir and --driver under examples/.
REPO_ROOT = BUILD_TOOLS_DIR.parent

# The install job installs ``make`` for this generator.
GENERATOR = "Unix Makefiles"


def _cmake_path(path: Path | str) -> str:
    """Render ``path`` with the forward slashes cmake accepts.

    ``pathlib.Path`` uses backslashes on Windows. Forward slashes keep the
    command line the same on every platform.
    """
    return Path(path).as_posix()


def _resolve_executable(command: str) -> str | None:
    """Return the path of an executable, or None when it cannot be run.

    Args:
        command: Path to an executable file, or a name looked up on ``PATH``.

    Returns:
        The executable path, or None when nothing runnable matches.
    """
    candidate = Path(command)
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return shutil.which(command)


def host_cxx_compiler(prefix: Path, override: str | None = None) -> str | None:
    """Choose the compiler that builds ``hip-host-test``.

    The installed HIP headers use ``__builtin_bit_cast``. RHEL 8's system
    GCC 8 does not provide that builtin, so the default host compiler is
    the Clang shipped in the prefix. ``--cxx-compiler`` replaces that
    default. When the prefix has no Clang, cmake chooses the compiler.

    Args:
        prefix: Installed ROCm prefix.
        override: Compiler from ``--cxx-compiler``, when the caller set one.

    Returns:
        A compiler path, or None to leave the choice to cmake.

    Raises:
        ValueError: ``override`` is set and is not a runnable compiler.
    """
    if override:
        found = _resolve_executable(override)
        if not found:
            raise ValueError(f"C++ compiler not found: {override}")
        return found
    clangxx = prefix / "lib" / "llvm" / "bin" / "clang++"
    if clangxx.is_file():
        return _cmake_path(clangxx)
    return None


def hip_architecture_for_artifact_group(artifact_group: str) -> str:
    """Pick the device target to pin for ``CMAKE_HIP_ARCHITECTURES``.

    The install job knows its AMDGPU families as a CI artifact group, such as
    ``gfx94X-dcgpu``. This expands the families to device targets with the
    shared family map, takes the first target, and maps a build variant such as
    ``gfx1250-strict`` to the target the compiler accepts (``gfx1250``).

    Args:
        artifact_group: Semicolon-separated AMDGPU families.

    Returns:
        The device target of the first expanded family.

    Raises:
        ValueError: A family is unknown, or the group selects no target.
    """
    families = [item.strip() for item in artifact_group.split(";") if item.strip()]
    targets = expand_families(families, amdgpu_family_map())
    if not targets:
        raise ValueError("Artifact group must select at least one AMDGPU target")
    return package_owner(targets[0])


def build_command(
    *,
    cmake: str,
    source_dir: Path,
    binary_dir: Path,
    driver: Path,
    prefix: Path,
    cxx_compiler: str | None = None,
    hip_architecture: str | None = None,
) -> list[str]:
    """Build the ``cmake -E env`` invocation of the existing driver.

    ``CMAKE_PREFIX_PATH`` is an environment variable, matching
    ``examples/CMakeLists.txt``. ``THEROCK_ENABLE_*`` stays at the project
    default, so this command does not pass those flags.

    The example enables the HIP language. Without ``CMAKE_HIP_ARCHITECTURES``,
    CMake looks for a GPU on the machine at configure time. The driver
    forwards that variable to the example when it is defined here.

    Args:
        cmake: cmake executable.
        source_dir: ``examples/cpp-sdk-user``.
        binary_dir: Build directory outside the install prefix.
        driver: ``examples/clean_configure_test_project.cmake``.
        prefix: Installed ROCm prefix.
        cxx_compiler: Host C++ compiler. None leaves the choice to cmake.
        hip_architecture: Device target for ``CMAKE_HIP_ARCHITECTURES``, such
            as ``gfx942``. None leaves CMake to detect a GPU.

    Returns:
        The argv list, with no shell quoting.
    """
    child = [
        cmake,
        f"-DSOURCE_DIR={_cmake_path(source_dir)}",
        f"-DBINARY_DIR={_cmake_path(binary_dir)}",
        f"-DGENERATOR={GENERATOR}",
    ]
    if cxx_compiler:
        child.append(f"-DCMAKE_CXX_COMPILER={_cmake_path(cxx_compiler)}")
    if hip_architecture:
        child.append(f"-DCMAKE_HIP_ARCHITECTURES={hip_architecture}")
    child.extend(["-P", _cmake_path(driver)])
    return [
        cmake,
        "-E",
        "env",
        f"CMAKE_PREFIX_PATH={_cmake_path(prefix)}",
        "--",
        *child,
    ]


def _inside_prefix(path: Path, prefix: Path) -> bool:
    """Return True when ``path`` is ``prefix`` or a directory inside it.

    Args:
        path: Candidate build directory. It does not need to exist yet.
        prefix: Installed ROCm prefix.

    Returns:
        True when resolving ``path`` stays under ``prefix``.
    """
    return path.resolve().is_relative_to(prefix.resolve())


def validate_layout(
    prefix: Path,
    binary_dir: Path,
    source_dir: Path,
    driver: Path,
) -> None:
    """Fail closed before cmake if the prefix or project paths are unusable.

    Args:
        prefix: Installed ROCm prefix. Must be an existing directory.
        binary_dir: Build directory. Must not be inside ``prefix``.
        source_dir: ``examples/cpp-sdk-user``, containing ``CMakeLists.txt``.
        driver: ``clean_configure_test_project.cmake``.

    Raises:
        ValueError: A path is missing, or the build directory is inside the
            install prefix.
    """
    if not prefix.is_dir():
        raise ValueError(f"Install prefix does not exist: {prefix}")
    if not (source_dir / "CMakeLists.txt").is_file():
        raise ValueError(f"cpp-sdk-user project not found: {source_dir}")
    if not driver.is_file():
        raise ValueError(f"CMake driver not found: {driver}")
    if _inside_prefix(binary_dir, prefix):
        raise ValueError(
            f"Build directory must not be inside the install prefix: {binary_dir}"
        )


def resolve_cmake(cmake: str) -> str:
    """Return a usable cmake path.

    Args:
        cmake: Absolute path, or a name looked up on ``PATH``.

    Returns:
        The executable path.

    Raises:
        ValueError: No executable exists at that path and ``PATH`` has no match.
    """
    found = _resolve_executable(cmake)
    if not found:
        raise ValueError(f"cmake executable not found: {cmake}")
    return found


def _nonempty_path(value: str) -> Path:
    """Convert a CLI path argument, rejecting a blank value."""
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("path must not be empty")
    return Path(stripped)


def _nonempty_text(value: str) -> str:
    """Return a CLI text argument with whitespace trimmed, rejecting a blank."""
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("value must not be empty")
    return stripped


_CLI_EXAMPLES_EPILOG = """
Examples:
 # CI step, after the native package install test
 python3 native_linux_cpp_sdk_user_test.py --prefix /opt/rocm/core \\
 --binary-dir "${RUNNER_TEMP}/cpp-sdk-user" --artifact-group gfx94X-dcgpu

 # Local run against an existing install
 python3 native_linux_cpp_sdk_user_test.py --prefix /opt/rocm/core \\
 --artifact-group gfx94X-dcgpu
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments.

    ``--prefix`` is required. ``--artifact-group`` is the option the CI step
    uses to pin the HIP architecture. The other options override the defaults
    for local runs: the build directory (a temp dir), the project and driver
    paths (``examples/`` in this checkout), the ``cmake`` executable, and the
    host C++ compiler (the prefix Clang).

    Args:
        argv: Argument vector without the program name. None reads ``sys.argv``.

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description="Run examples/cpp-sdk-user against an installed ROCm prefix.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_CLI_EXAMPLES_EPILOG,
    )
    parser.add_argument(
        "--prefix",
        required=True,
        type=_nonempty_path,
        help="Installed ROCm prefix.",
    )
    parser.add_argument(
        "--binary-dir",
        type=Path,
        help="Build directory. Must be outside --prefix. Defaults to a temp dir.",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=REPO_ROOT / "examples" / "cpp-sdk-user",
        help="examples/cpp-sdk-user source directory.",
    )
    parser.add_argument(
        "--driver",
        type=Path,
        default=REPO_ROOT / "examples" / "clean_configure_test_project.cmake",
        help="clean_configure_test_project.cmake driver.",
    )
    parser.add_argument("--cmake", default="cmake", help="cmake executable.")
    parser.add_argument(
        "--cxx-compiler",
        help=(
            "Host C++ compiler for hip-host-test. Omit to use the prefix "
            "Clang, which can compile the HIP headers on RHEL 8."
        ),
    )
    parser.add_argument(
        "--artifact-group",
        type=_nonempty_text,
        help=(
            "CI artifact group, such as gfx94X-dcgpu. The first family's first "
            "device target is pinned as CMAKE_HIP_ARCHITECTURES. Omit to let "
            "CMake detect a GPU, which needs one on the machine."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point: parse the arguments, then run the cmake driver.

    Args:
        argv: Argument vector without the program name. None reads ``sys.argv``.

    Returns:
        Zero when the existing CMake driver passes. One when the prefix, the
        project path, cmake, an explicit compiler, or the artifact group is
        unusable, or when cmake cannot be started. The driver's own exit code
        when CMake runs and fails.
    """
    args = parse_args(argv)
    binary_dir = args.binary_dir
    if binary_dir is None:
        binary_dir = Path(tempfile.mkdtemp(prefix="cpp-sdk-user-"))
    source_dir = args.source_dir
    driver = args.driver
    hip_architecture = None
    try:
        validate_layout(
            prefix=args.prefix,
            binary_dir=binary_dir,
            source_dir=source_dir,
            driver=driver,
        )
        cmake = resolve_cmake(args.cmake)
        cxx_compiler = host_cxx_compiler(args.prefix, args.cxx_compiler)
        if args.artifact_group:
            hip_architecture = hip_architecture_for_artifact_group(args.artifact_group)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Installed cpp-sdk-user prefix: {args.prefix}", flush=True)
    if cxx_compiler:
        print(f"CMAKE_CXX_COMPILER={cxx_compiler}", flush=True)
    if hip_architecture:
        print(f"CMAKE_HIP_ARCHITECTURES={hip_architecture}", flush=True)
    command = build_command(
        cmake=cmake,
        source_dir=source_dir,
        binary_dir=binary_dir,
        driver=driver,
        prefix=args.prefix,
        cxx_compiler=cxx_compiler,
        hip_architecture=hip_architecture,
    )
    print("Running:", shlex.join(command), flush=True)
    try:
        completed = subprocess.run(command)
    except OSError as exc:
        print(f"error: could not run cmake: {exc}", file=sys.stderr)
        return 1
    return completed.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
