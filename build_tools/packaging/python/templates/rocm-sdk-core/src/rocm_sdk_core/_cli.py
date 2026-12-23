# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Trampoline for console scripts."""

import importlib
import importlib.util
import os
import platform
import sys
from pathlib import Path

from ._dist_info import ALL_PACKAGES, DEVEL_INITIALIZED

CORE_PACKAGE = ALL_PACKAGES["core"]
CORE_PY_PACKAGE_NAME = CORE_PACKAGE.get_py_package_name()


def _get_core_module_path():
    # NOTE: dependent on there being an __init__.py in the core package.
    core_module = importlib.import_module(CORE_PY_PACKAGE_NAME)
    return Path(core_module.__file__).parent


DEVEL_PACKAGE = ALL_PACKAGES["devel"]
DEVEL_PURE_PY_PACKAGE_NAME = DEVEL_PACKAGE.pure_py_package_name
DEVEL_PY_PACKAGE_NAME = DEVEL_PACKAGE.get_py_package_name()


def _has_devel_module():
    return importlib.util.find_spec(DEVEL_PURE_PY_PACKAGE_NAME) is not None


def _is_devel_module_initialized() -> bool:
    # The platform package exists before `rocm-sdk init` creates its links, so
    # package existence alone does not indicate that initialization completed.
    pure_spec = importlib.util.find_spec(DEVEL_PURE_PY_PACKAGE_NAME)
    assert (
        pure_spec is not None
    ), f"Package {DEVEL_PURE_PY_PACKAGE_NAME!r} disappeared after it was detected"
    if pure_spec.origin is None:
        raise ImportError(
            f"Required package {DEVEL_PURE_PY_PACKAGE_NAME!r} is not file-backed"
        )
    pure_package_path = Path(pure_spec.origin).parent
    state_path = pure_package_path / DEVEL_INITIALIZED
    return state_path.is_file()


def _initialize_devel_module() -> None:
    import subprocess

    try:
        subprocess.check_call([sys.executable, "-m", "rocm_sdk", "init", "--quiet"])
    except subprocess.CalledProcessError:
        print(
            "ERROR: Failed to initialize rocm[devel] package. "
            "Try running `rocm-sdk init` manually for details.",
            file=sys.stderr,
        )
        sys.exit(1)


def _get_devel_module_path():
    # NOTE: dependent on there being an __init__.py in the devel package.
    try:
        devel_module = importlib.import_module(DEVEL_PY_PACKAGE_NAME)
    except ImportError:
        print(
            "WARNING: Failed to import devel module, falling back to core.",
            file=sys.stderr,
        )
        return _get_core_module_path()
    if devel_module.__file__ is None:
        print(
            "WARNING: Devel module has no __file__, falling back to core.",
            file=sys.stderr,
        )
        return _get_core_module_path()
    return Path(devel_module.__file__).parent


def _get_module_path(init_devel: bool) -> Path:
    """Gets the module path, either from 'core' or 'devel'.

    If the 'devel' package IS NOT installed then 'core' is used, ignoring the
    input of `init_devel`.
    If the 'devel' package IS installed AND already initialized then it is used.
    If the 'devel' package IS installed AND NOT already initialized then either
      A) System information tools like amd-smi can choose to run more quickly
         with 'core' by skipping 'devel' initialization.
         These tools should pass `init_devel=False`.
      B) Other tools that benefit from the extra files in the 'devel' package
         will initialize it by passing `init_devel=True`.

    NOTE: the "already initialized" check is one-shot. Once initialization
    completes, the devel tree is returned directly WITHOUT refreshing device
    links (only `_initialize_devel_module()` /
    `rocm-sdk init` does that). So a `rocm-sdk-device-*` wheel installed or
    removed after the first initialization is NOT picked up by these trampolines
    (e.g. hipcc); refresh it with an explicit
    `rocm-sdk init` / `rocm-sdk path` / `rocm-sdk test`.
    This is intentional: refreshing on every compiler invocation would add a
    subprocess + metadata scan to a build hot path.
    """
    if _has_devel_module():
        if _is_devel_module_initialized():
            # One-shot: returns the existing tree without refreshing device
            # links (see NOTE above).
            return _get_devel_module_path()
        elif init_devel:
            _initialize_devel_module()
            return _get_devel_module_path()
        else:
            # Passthrough. Fallback to core module.
            pass

    return _get_core_module_path()


is_windows = platform.system() == "Windows"
exe_suffix = ".exe" if is_windows else ""


def _exec(relpath: str, init_devel: bool = True) -> None:
    # Default is True because most CLI tools are compiler/build tools that
    # need the devel files. System info tools (amd-smi, rocminfo, etc.)
    # override with init_devel=False to avoid initialization.
    full_path = _get_module_path(init_devel) / (relpath + exe_suffix)
    if is_windows:
        # Windows has no real exec() and subprocess is recommended instead.
        # os.execv runs the child in the background (https://bugs.python.org/issue19124)
        # os.spawnv has brittle argument handling (https://discuss.python.org/t/how-to-deal-with-unsafe-broken-os-spawn-arg-handling-behavior-on-windows/20829)
        import subprocess

        sys.exit(subprocess.run([str(full_path)] + sys.argv[1:]).returncode)
    os.execv(full_path, [str(full_path)] + sys.argv[1:])


def amdclang():
    _exec("lib/llvm/bin/amdclang")


def amdclang_cpp():
    _exec("lib/llvm/bin/amdclang-cpp")


def amdclang_cl():
    _exec("lib/llvm/bin/amdclang-cl")


def amdclangpp():
    # On Windows, amdclang++.exe puts this marker and its own path in front of the
    # arguments (see BuildScripts in setup.py).
    if sys.argv[1:2] == ["--from-launcher"]:
        del sys.argv[1:3]
    _exec("lib/llvm/bin/amdclang++")


def amdflang():
    _exec("lib/llvm/bin/amdflang")


def amdlld():
    _exec("lib/llvm/bin/amdlld")


def clang_offload_bundler():
    _exec("lib/llvm/bin/clang-offload-bundler")


def amd_smi():
    _exec("bin/amd-smi", init_devel=False)


def hipcc():
    _exec("bin/hipcc")


def hipconfig():
    _exec("bin/hipconfig")


def hipify_clang():
    _exec("bin/hipify-clang")


def hipify_perl():
    _exec("bin/hipify-perl")


def hipInfo():
    _exec("bin/hipInfo", init_devel=False)


def offload_arch():
    _exec("lib/llvm/bin/offload-arch")


def rocm_agent_enumerator():
    _exec("bin/rocm_agent_enumerator", init_devel=False)


def rocm_info():
    _exec("bin/rocminfo", init_devel=False)


def rocm_smi():
    _exec("bin/rocm-smi", init_devel=False)


def roccoremerge():
    _exec("bin/roccoremerge")


def rocgdb():
    _exec("bin/rocgdb")


def rocpd():
    _exec("bin/rocpd")


def rocpd2csv():
    _exec("bin/rocpd2csv")


def rocpd2otf2():
    _exec("bin/rocpd2otf2")


def rocpd2pftrace():
    _exec("bin/rocpd2pftrace")


def rocpd2summary():
    _exec("bin/rocpd2summary")


def rocprofv3():
    _exec("bin/rocprofv3")


def rocprof_attach():
    _exec("bin/rocprof-attach")


def rocprofv3_avail():
    _exec("bin/rocprofv3-avail")
