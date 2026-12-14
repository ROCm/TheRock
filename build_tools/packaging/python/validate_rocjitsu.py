# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check a fresh Linux consumer install before uploading the binding wheel."""

from importlib import metadata, util
import os
from pathlib import Path
import runpy
import subprocess
import sys
import unittest


def libraries():
    return {
        line.split(maxsplit=5)[5]
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "/librocjitsu" in line
    }


def validate(version):
    import rocjitsu
    from rocm_sdk_libraries._dist_info import THIS_PACKAGE_ENTRY

    assert util.find_spec("rocm_sdk_devel") is None
    binding = metadata.distribution("rocjitsu")
    assert not binding.metadata.get_all("Provides-Extra")
    for dist in metadata.distributions():
        name = dist.metadata["Name"].lower().replace("_", "-")
        assert not name.startswith("rocm-sdk-device-"), name
    print(f"Python {sys.version}, rocjitsu {binding.version}, SDK {version}")
    owned = {str(p) for p in binding.files}
    assert all(
        p.endswith((".py", ".pyc")) or ".dist-info/" in p for p in owned
    ), "Unexpected payload in the pure Python binding"
    for name in (
        "rocm",
        "rocm-sdk-core",
        "rocm-sdk-libraries",
    ):
        dist = metadata.distribution(name)
        assert dist.version == version, (name, dist.version)
        for path in dist.files:
            assert str(path) not in owned and "/site-packages/rocjitsu/" not in str(
                path
            ), path

    runtime = metadata.distribution("rocm-sdk-libraries")
    prefix = Path(THIS_PACKAGE_ENTRY.get_py_package().origin).parent
    library = prefix / "lib/librocjitsu.so"
    assert library in {runtime.locate_file(p) for p in runtime.files}
    assert Path(rocjitsu.diagnostics()["executable"]) == prefix / "bin/rocjitsu"
    assert (
        rocjitsu.config.gfx1250_mi455x
        == prefix / "share/rocjitsu/configs/gfx1250_mi455x.json"
    )
    assert not libraries(), "The simulator was loaded in the parent process"
    for preset in (rocjitsu.config.gfx942_cdna3, rocjitsu.config.gfx1250_mi455x):
        with rocjitsu.Session(preset) as session:
            mapped = session.run(libraries, timeout=30)
            print(f"{preset.stem} worker libraries: {mapped}")
            assert str(library.resolve()) in mapped
            assert all(Path(p).parent == library.parent.resolve() for p in mapped)

    for module in ("rocm_sdk", "rocm_sdk_libraries"):
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                f"import {module}; {module}.__version__ = '0'; import rocjitsu",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0 and "RuntimeError" in result.stderr, result


def run_api_tests(test_api):
    # The SDK launcher stays available when sys.prefix and PATH change.
    # Use the upstream wheel-specific missing launcher test in this install.
    tests = runpy.run_path(test_api)
    case = tests["PythonApiTest"]
    suite = unittest.TestSuite(
        case(name)
        for name in unittest.defaultTestLoader.getTestCaseNames(case)
        if name != "test_bad_config_and_missing_launcher"
    )
    suite.addTest(
        tests["PythonInstallationTest"]("test_wheel_runtime_precedes_prefix_and_path")
    )
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    os.environ["PATH"] = os.defpath
    validate(os.environ["ROCM_SDK_VERSION"])
    run_api_tests(sys.argv[1])
