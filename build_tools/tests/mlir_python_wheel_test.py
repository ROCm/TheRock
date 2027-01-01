# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the MLIR Python wheel."""

import shutil
import subprocess
import sys
import sysconfig
import tempfile
import unittest
import zipfile
from pathlib import Path

from _therock_utils.artifacts import ArtifactCatalog
from _therock_utils.py_packaging import Parameters, PopulatedDistPackage, build_packages
from build_python_packages import (
    MLIR_PYTHON_EXCLUDES,
    MLIR_PYTHON_PREFIX,
    core_artifact_filter,
    populate_mlir_python,
)


PYTHON_TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"
PYTHON_REQUIRES = (
    f">={sys.version_info.major}.{sys.version_info.minor},"
    f"<{sys.version_info.major}.{sys.version_info.minor + 1}"
)


def mlir_extension_name() -> str:
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    if not suffix:
        raise RuntimeError("Python extension suffix is unavailable")
    return f"_mlir{suffix}"


class MlirTmpDirTestCase(unittest.TestCase):
    def setUp(self):
        self.temp_context = tempfile.TemporaryDirectory()
        self.temp_dir = Path(self.temp_context.name)

    def tearDown(self):
        self.temp_context.cleanup()

    def write_file(self, relpath: str, content: str = ""):
        path = self.temp_dir / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path


@unittest.skipUnless(
    sys.implementation.name == "cpython" and sys.platform == "linux",
    "MLIR bindings require Linux CPython",
)
class MlirPythonWheelTest(MlirTmpDirTestCase):
    @unittest.skipUnless(
        sys.platform == "linux" and shutil.which("cc") and shutil.which("patchelf"),
        "needs ELF tools",
    )
    def test_extension_rpath_reaches_core_after_install(self):
        artifact_dir = self.temp_dir / "artifacts"
        artifact = artifact_dir / "amd-llvm_lib_generic"
        extension = (
            artifact
            / "stage"
            / MLIR_PYTHON_PREFIX
            / "_mlir_libs"
            / mlir_extension_name()
        )
        extension.parent.mkdir(parents=True)
        source = self.write_file("extension.c", "int mlir_test(void) { return 1; }\n")
        subprocess.run(
            ["cc", "-shared", "-fPIC", str(source), "-o", str(extension)], check=True
        )
        self.write_file(
            str(artifact.relative_to(self.temp_dir) / "artifact_manifest.txt"),
            "stage\n",
        )

        params = Parameters(
            dest_dir=self.temp_dir / "packages",
            version="0.0.1.dev0",
            version_suffix="",
            artifacts=ArtifactCatalog(artifact_dir),
        )
        core = PopulatedDistPackage(params, logical_name="core")
        populate_mlir_python(params, core, None)
        mlir = params.populated_packages[-1]
        self.assertEqual(mlir.logical_name, "mlir_python")

        packaged_extension = mlir.platform_dir / "_mlir_libs" / extension.name
        rpath = subprocess.check_output(
            ["patchelf", "--print-rpath", str(packaged_extension)], text=True
        ).strip()
        self.assertIn("$ORIGIN/../../", rpath)
        installed_site_packages = self.temp_dir / "site-packages"
        expected_core = (
            installed_site_packages / core.entry.get_py_package_name() / "lib/llvm/lib"
        )
        resolved_rpath = (
            installed_site_packages / "mlir/_mlir_libs" / rpath.replace("$ORIGIN/", "")
        ).resolve()
        self.assertEqual(resolved_rpath, expected_core)

    def test_wheel_uses_compiler_abi_and_keeps_shared_wheels_generic(self):
        artifact_dir = self.temp_dir / "artifacts"
        artifact = artifact_dir / "amd-llvm_lib_generic"
        stage = artifact / "stage"
        mlir_dir = stage / MLIR_PYTHON_PREFIX
        self.write_file(str(mlir_dir.relative_to(self.temp_dir) / "__init__.py"))
        self.write_file(
            str(mlir_dir.relative_to(self.temp_dir) / "_mlir_libs/__init__.py")
        )
        self.write_file(
            str(
                mlir_dir.relative_to(self.temp_dir)
                / "_mlir_libs"
                / mlir_extension_name()
            ),
            "synthetic extension",
        )
        self.write_file(
            str(mlir_dir.relative_to(self.temp_dir) / "_mlir_libs/libnanobind-mlir.so"),
            "support",
        )
        self.write_file(
            str(artifact.relative_to(self.temp_dir) / "artifact_manifest.txt"),
            "stage\n",
        )

        params = Parameters(
            dest_dir=self.temp_dir / "packages",
            version="0.0.1.dev0",
            version_suffix="",
            artifacts=ArtifactCatalog(artifact_dir),
        )
        core = PopulatedDistPackage(params, logical_name="core")
        core.populate_runtime_files(
            params.filter_artifacts(core_artifact_filter, excludes=MLIR_PYTHON_EXCLUDES)
        )
        self.assertFalse((core.platform_dir / MLIR_PYTHON_PREFIX).exists())

        populate_mlir_python(params, core, None)
        mlir = params.populated_packages[-1]
        self.assertEqual(mlir.logical_name, "mlir_python")
        devel = PopulatedDistPackage(params, logical_name="devel")
        devel.populate_devel_files(exclude_paths=MLIR_PYTHON_EXCLUDES)
        self.assertFalse((devel.platform_dir / MLIR_PYTHON_PREFIX).exists())

        build_packages(params.dest_dir, package_dirs=[mlir.path], max_workers=1)
        wheels = list((params.dest_dir / "dist").glob("rocm_mlir_python-*.whl"))
        self.assertEqual(len(wheels), 1)
        self.assertIn(f"-{PYTHON_TAG}-{PYTHON_TAG}-", wheels[0].name)
        with zipfile.ZipFile(wheels[0]) as wheel:
            names = wheel.namelist()
            self.assertTrue(
                any(
                    name.endswith(f"mlir/_mlir_libs/{mlir_extension_name()}")
                    for name in names
                )
            )
            self.assertTrue(
                any(
                    name.endswith("mlir/_mlir_libs/libnanobind-mlir.so")
                    for name in names
                )
            )
            metadata_name = next(
                name for name in names if name.endswith(".dist-info/METADATA")
            )
            metadata = wheel.read(metadata_name).decode()
            self.assertIn(f"Requires-Python: {PYTHON_REQUIRES}", metadata)
            self.assertIn("Requires-Dist: rocm-sdk-core==0.0.1.dev0", metadata)
            wheel_name = next(
                name for name in names if name.endswith(".dist-info/WHEEL")
            )
            self.assertIn(
                f"Tag: {PYTHON_TAG}-{PYTHON_TAG}-", wheel.read(wheel_name).decode()
            )
