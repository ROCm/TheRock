# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check the isolated environment used by the installed rocisa import probe."""

import os
from pathlib import Path
import subprocess
import sys
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test_executable_scripts"))
from test_rocisa_artifact import runtime_import_environment


@pytest.mark.parametrize("shared", [False, True])
def test_runtime_import_keeps_only_interpreter_search_path(shared):
    original = {
        "LD_LIBRARY_PATH": "/rocm/lib:/toolcache/python/lib:/unrelated/lib",
        "LD_PRELOAD": "/rocm/lib/llvm/lib/clang/runtime/libclang_rt.tsan.so",
        "PYTHONPATH": "/rocm/lib/hipblaslt",
    }
    config = {"LIBDIR": "/toolcache/python/lib", "Py_ENABLE_SHARED": shared}
    with mock.patch("sysconfig.get_config_var", side_effect=config.get):
        env = runtime_import_environment(original)
    assert env.get("LD_LIBRARY_PATH") == ("/toolcache/python/lib" if shared else None)
    assert env["LD_PRELOAD"] == original["LD_PRELOAD"]
    assert env["PYTHONPATH"] == original["PYTHONPATH"]
    assert original["LD_LIBRARY_PATH"].startswith("/rocm/lib:")


def test_interpreter_starts_in_runtime_import_environment():
    env = runtime_import_environment(os.environ.copy())
    result = subprocess.run(
        [sys.executable, "-c", "print('interpreter started')"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "interpreter started"
