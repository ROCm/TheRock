# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for _therock_utils/py_packaging.py.

These tests cover:
  - PopulatedFiles: per-instance isolation, dedup semantics
  - Multi-arch packaging: each library package independently tracks its own files
  - params.populated_packages: registration and cross-package search helpers
  - mark_amdsmi_rocm_sdk_core: flagging the amdsmi module shipped in rocm-sdk-core
"""

import argparse
import contextlib
import email
import importlib.util
import json
import os
import stat
import subprocess
import tarfile
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import sys

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

from _therock_utils.artifacts import ArtifactCatalog
from _therock_utils.py_packaging import (
    Parameters,
    PopulatedDistPackage,
    PopulatedFiles,
    build_packages,
)
from build_python_packages import (
    _artifact_catalog_has_matches,
    _run_kpack_split,
    mark_amdsmi_rocm_sdk_core,
    PROFILER_WHEEL_INCLUDES,
    profiler_artifact_filter,
    validate_kpack_split_target_completeness,
)


class TmpDirTestCase(unittest.TestCase):
    def setUp(self):
        override_temp = os.getenv("TEST_TMPDIR")
        if override_temp is not None:
            self.temp_context = None
            self.temp_dir = Path(override_temp)
            self.temp_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.temp_context = tempfile.TemporaryDirectory()
            self.temp_dir = Path(self.temp_context.name)

    def tearDown(self):
        if self.temp_context:
            self.temp_context.cleanup()

    def write_file(self, relpath: str, content: str = ""):
        p = self.temp_dir / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return p


# ---------------------------------------------------------------------------
# Package build concurrency
# ---------------------------------------------------------------------------


class BuildPackagesConcurrencyTest(TmpDirTestCase):
    def _make_package_dirs(self, count: int) -> list[Path]:
        package_dirs = []
        for i in range(count):
            package_dir = self.temp_dir / f"package-{i}"
            package_dir.mkdir()
            (package_dir / "setup.py").write_text("# test fixture\n")
            package_dirs.append(package_dir)
        return package_dirs

    def test_builds_independent_packages_concurrently(self):
        """Both subprocesses must start before either is allowed to finish."""
        package_dirs = self._make_package_dirs(2)
        both_started = threading.Barrier(2, timeout=5)

        def check_call(*args, **kwargs):
            both_started.wait()

        with mock.patch(
            "_therock_utils.py_packaging.subprocess.check_call",
            side_effect=check_call,
        ) as check_call_mock:
            build_packages(
                self.temp_dir,
                package_dirs=package_dirs,
                max_workers=2,
            )

        self.assertEqual(check_call_mock.call_count, 2)

    def test_each_package_logs_to_its_own_file(self):
        """Concurrent setup.py output lands in separate per-package logs."""
        package_dirs = self._make_package_dirs(2)

        def check_call(*args, **kwargs):
            name = Path(kwargs["cwd"]).name
            kwargs["stdout"].write(f"output of {name}\n")

        with mock.patch(
            "_therock_utils.py_packaging.subprocess.check_call",
            side_effect=check_call,
        ):
            build_packages(self.temp_dir, package_dirs=package_dirs, max_workers=2)

        log_dir = self.temp_dir / "logs"
        for name in ("package-0", "package-1"):
            self.assertEqual(
                (log_dir / f"{name}.log").read_text(), f"output of {name}\n"
            )

    def test_failure_stops_queued_packages(self):
        """A failing package re-raises; a package still queued never starts."""
        package_dirs = self._make_package_dirs(3)
        failed = threading.Event()
        started: list[str] = []
        started_lock = threading.Lock()

        def check_call(*args, **kwargs):
            name = Path(kwargs["cwd"]).name
            with started_lock:
                started.append(name)
            if name == "package-0":
                failed.set()
                raise subprocess.CalledProcessError(1, args[0])
            if name == "package-1":
                # Stay busy until package-0 has failed, so the abort flag is
                # set before a worker can take package-2.
                failed.wait(timeout=5)
                time.sleep(0.2)

        with mock.patch(
            "_therock_utils.py_packaging.subprocess.check_call",
            side_effect=check_call,
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                build_packages(self.temp_dir, package_dirs=package_dirs, max_workers=2)

        self.assertIn("package-0", started)
        self.assertNotIn("package-2", started)

    def test_rejects_nonpositive_workers(self):
        with self.assertRaisesRegex(ValueError, "max_workers must be at least 1"):
            build_packages(self.temp_dir, package_dirs=[], max_workers=0)


# ---------------------------------------------------------------------------
# Pure unit tests for PopulatedFiles
# ---------------------------------------------------------------------------


class PopulatedFilesTest(unittest.TestCase):
    """Tests for PopulatedFiles in isolation — no disk I/O."""

    def _fake_package(self):
        """Minimal stand-in for the package argument to mark_populated."""
        import types

        return types.SimpleNamespace(platform_dir=Path("/fake"))

    def test_has_returns_false_when_empty(self):
        files = PopulatedFiles()
        self.assertFalse(files.has("lib/libfoo.so.1"))

    def test_has_returns_true_after_mark_populated(self):
        files = PopulatedFiles()
        files.mark_populated(self._fake_package(), "lib/libfoo.so.1", Path("/dest"))
        self.assertTrue(files.has("lib/libfoo.so.1"))

    def test_mark_populated_stores_package_and_path(self):
        files = PopulatedFiles()
        pkg = self._fake_package()
        dest = Path("/dest/lib/libfoo.so.1")
        files.mark_populated(pkg, "lib/libfoo.so.1", dest)
        stored_pkg, stored_path = files.materialized_relpaths["lib/libfoo.so.1"]
        self.assertIs(stored_pkg, pkg)
        self.assertEqual(stored_path, dest)

    def test_mark_populated_raises_on_duplicate(self):
        """Populating the same relpath twice within one package is always a bug."""
        files = PopulatedFiles()
        pkg = self._fake_package()
        files.mark_populated(pkg, "lib/libfoo.so.1", Path("/dest"))
        with self.assertRaises(AssertionError):
            files.mark_populated(pkg, "lib/libfoo.so.1", Path("/dest"))

    def test_two_instances_are_independent(self):
        """Regression test for the multi-arch dedup bug.

        Before the fix, all packages shared a single params.files instance.
        Whichever target family iterated first would claim every shared relpath,
        leaving the other with an incomplete (empty) package.

        After the fix, each PopulatedDistPackage has its own self.files, so
        both packages can independently own the same relpath.
        """
        f1 = PopulatedFiles()
        f2 = PopulatedFiles()
        pkg1 = self._fake_package()
        pkg2 = self._fake_package()

        dest1 = Path("/pkg1/lib/librocblas.so.5")
        dest2 = Path("/pkg2/lib/librocblas.so.5")

        f1.mark_populated(pkg1, "lib/librocblas.so.5", dest1)

        # f2 must not be affected by f1's population.
        self.assertFalse(f2.has("lib/librocblas.so.5"))
        f2.mark_populated(pkg2, "lib/librocblas.so.5", dest2)
        self.assertTrue(f2.has("lib/librocblas.so.5"))

        # f1 retains its own path, unmodified.
        _, path = f1.materialized_relpaths["lib/librocblas.so.5"]
        self.assertEqual(path, dest1)

    def test_soname_aliases_are_per_instance(self):
        """soname_aliases dict is per-instance, not shared."""
        f1 = PopulatedFiles()
        f2 = PopulatedFiles()
        f1.soname_aliases["lib/libfoo.so"] = "libfoo.so.1"
        self.assertNotIn("lib/libfoo.so", f2.soname_aliases)


# ---------------------------------------------------------------------------
# Integration tests: real artifact directories, real Parameters/PopulatedDistPackage
# ---------------------------------------------------------------------------


class MultiArchPackagingTest(TmpDirTestCase):
    """Integration tests verifying multi-arch library packaging behaviour.

    These tests create minimal artifact directories on disk (text files, no ELF
    binaries) so that ArtifactCatalog and populate_runtime_files work end-to-end
    without patchelf being invoked.
    """

    def _add_artifact(
        self,
        artifact_dir: Path,
        name: str,
        component: str,
        target_family: str,
        files: dict[str, str],
    ):
        """Create a minimal artifact directory with the given files under stage/."""
        subdir = artifact_dir / f"{name}_{component}_{target_family}"
        stage = subdir / "stage"
        for relpath, content in files.items():
            f = stage / relpath
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(content)
        (subdir / "artifact_manifest.txt").write_text("stage\n")

    def _make_params(
        self, artifact_dir: Path, *, kpack_split: bool = False
    ) -> Parameters:
        dest_dir = self.temp_dir / "packages"
        dest_dir.mkdir(parents=True, exist_ok=True)
        return Parameters(
            dest_dir=dest_dir,
            version="0.0.1.test",
            version_suffix="",
            artifacts=ArtifactCatalog(artifact_dir),
            kpack_split=kpack_split,
        )

    def test_each_library_package_independently_owns_shared_relpaths(self):
        """Both arch-specific library packages must contain all their runtime files.

        This is the end-to-end regression test for the global params.files dedup bug.
        When gfx120X-all and gfx94X-dcgpu artifacts share relpaths (e.g.
        lib/librocblas.txt), both packages must end up with that file in their own
        self.files — neither should silently skip it because the other got there first.
        """
        artifact_dir = self.temp_dir / "artifacts"
        shared_files = {
            "lib/librocblas.txt": "arch-specific rocblas",
            "lib/libhipblas.txt": "arch-neutral hipblas wrapper",
        }
        self._add_artifact(artifact_dir, "blas", "lib", "gfx120X-all", shared_files)
        self._add_artifact(artifact_dir, "blas", "lib", "gfx94X-dcgpu", shared_files)

        params = self._make_params(artifact_dir)

        for target_family in sorted(params.all_target_families):
            lib = PopulatedDistPackage(
                params, logical_name="libraries", target_family=target_family
            )
            lib.populate_runtime_files(
                params.filter_artifacts(
                    lambda an, tf=target_family: an.name == "blas"
                    and an.target_family == tf
                )
            )

        self.assertEqual(len(params.populated_packages), 2)
        pkg_gfx120X = next(
            p for p in params.populated_packages if p.target_family == "gfx120X-all"
        )
        pkg_gfx94X = next(
            p for p in params.populated_packages if p.target_family == "gfx94X-dcgpu"
        )

        for relpath in shared_files:
            self.assertTrue(
                pkg_gfx120X.files.has(relpath),
                f"gfx120X-all missing {relpath}",
            )
            self.assertTrue(
                pkg_gfx94X.files.has(relpath),
                f"gfx94X-dcgpu missing {relpath}",
            )

    def test_populate_runtime_files_registers_package(self):
        """Package is appended to params.populated_packages after populate_runtime_files."""
        artifact_dir = self.temp_dir / "artifacts"
        self._add_artifact(
            artifact_dir, "blas", "lib", "gfx120X-all", {"lib/foo.txt": "x"}
        )

        params = self._make_params(artifact_dir)
        self.assertEqual(len(params.populated_packages), 0)

        lib = PopulatedDistPackage(
            params, logical_name="libraries", target_family="gfx120X-all"
        )
        lib.populate_runtime_files(
            params.filter_artifacts(lambda an: an.name == "blas")
        )

        self.assertEqual(len(params.populated_packages), 1)
        self.assertIs(params.populated_packages[0], lib)

    def test_profiler_selection_ignores_artifacts_without_trace_decoder_payload(self):
        """The profiler wheel is only built when selected artifacts contain files.

        profiler_artifact_filter matches the rocprofiler-sdk `lib` artifact so that
        the rocprof_trace_decoder Python API can be packaged. That artifact exists
        in every build, including ROCm versions that ship no Python API at all, so
        matching by artifact name alone is not enough: without a file-level check
        we would emit a rocm-profiler wheel containing no payload whenever
        rocprofiler-systems/-compute are absent. This asserts that selection is
        driven by matched files, not by matched artifact names.
        """
        artifact_dir = self.temp_dir / "artifacts"
        self._add_artifact(
            artifact_dir,
            "rocprofiler-sdk",
            "lib",
            "generic",
            {"lib/librocprof-trace-decoder.so": "so"},
        )

        params = self._make_params(artifact_dir)
        artifacts = params.filter_artifacts(
            profiler_artifact_filter,
            includes=PROFILER_WHEEL_INCLUDES,
        )

        self.assertTrue(artifacts.artifact_names)
        self.assertFalse(_artifact_catalog_has_matches(artifacts))

        self._add_artifact(
            artifact_dir,
            "rocprofiler-sdk",
            "lib",
            "generic",
            {"lib/python3/site-packages/rocprof_trace_decoder/__init__.py": ""},
        )
        params = self._make_params(artifact_dir)
        artifacts = params.filter_artifacts(
            profiler_artifact_filter,
            includes=PROFILER_WHEEL_INCLUDES,
        )
        self.assertTrue(_artifact_catalog_has_matches(artifacts))

    def test_trace_decoder_profiler_setup_builds_wheel_with_python_payload(self):
        """The profiler wheel exposes trace decoder as a normal importable package.

        The trace decoder Python API lands in the platform dir under
        lib/python3/site-packages/. setup.py must remap it to a top level
        `rocprof_trace_decoder` package.
        """
        if importlib.util.find_spec("wheel") is None:
            self.skipTest("wheel package is not available")

        artifact_dir = self.temp_dir / "artifacts"
        artifact_dir.mkdir()
        dest_dir = self.temp_dir / "packages"
        dest_dir.mkdir()
        params = Parameters(
            dest_dir=dest_dir,
            version="0.0.1.dev0",
            version_suffix="",
            artifacts=ArtifactCatalog(artifact_dir),
        )
        profiler = PopulatedDistPackage(params, logical_name="profiler")
        trace_decoder_pkg = (
            profiler.platform_dir
            / "lib"
            / "python3"
            / "site-packages"
            / "rocprof_trace_decoder"
        )
        trace_decoder_pkg.mkdir(parents=True)
        (trace_decoder_pkg / "__init__.py").write_text("__version__ = '0.0.1.dev0'\n")

        wheel_dir = self.temp_dir / "wheels"
        wheel_dir.mkdir()
        subprocess.run(
            [sys.executable, "setup.py", "bdist_wheel", "-d", str(wheel_dir)],
            cwd=profiler.path,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        wheel_path = next(wheel_dir.glob("rocm_profiler-*.whl"))
        with zipfile.ZipFile(wheel_path) as zf:
            names = set(zf.namelist())
            self.assertIn("rocprof_trace_decoder/__init__.py", names)
            metadata_name = next(
                name for name in names if name.endswith(".dist-info/METADATA")
            )
            metadata = zf.read(metadata_name).decode()
            self.assertIn("Requires-Dist: pyelftools", metadata)

    def test_find_populated_searches_across_packages(self):
        """_find_populated locates a file regardless of which package owns it."""
        artifact_dir = self.temp_dir / "artifacts"
        self._add_artifact(
            artifact_dir,
            "blas",
            "lib",
            "gfx120X-all",
            {"lib/librocblas.txt": "gfx120X"},
        )
        self._add_artifact(
            artifact_dir,
            "blas",
            "lib",
            "gfx94X-dcgpu",
            {"lib/librocsolver.txt": "gfx94X"},
        )

        params = self._make_params(artifact_dir)
        lib1 = PopulatedDistPackage(
            params, logical_name="libraries", target_family="gfx120X-all"
        )
        lib1.populate_runtime_files(
            params.filter_artifacts(lambda an: an.target_family == "gfx120X-all")
        )
        lib2 = PopulatedDistPackage(
            params, logical_name="libraries", target_family="gfx94X-dcgpu"
        )
        lib2.populate_runtime_files(
            params.filter_artifacts(lambda an: an.target_family == "gfx94X-dcgpu")
        )

        # Create a devel package and use it as the search context (as in real use).
        devel = PopulatedDistPackage(params, logical_name="devel")

        result = devel._find_populated("lib/librocblas.txt")
        self.assertIsNotNone(result)
        owner, _ = result
        self.assertIs(owner, lib1)

        result = devel._find_populated("lib/librocsolver.txt")
        self.assertIsNotNone(result)
        owner, _ = result
        self.assertIs(owner, lib2)

        self.assertIsNone(devel._find_populated("lib/nonexistent.txt"))

    def test_find_soname_alias_searches_across_packages(self):
        """_find_soname_alias finds an alias from any registered package."""
        artifact_dir = self.temp_dir / "artifacts"
        self._add_artifact(
            artifact_dir, "blas", "lib", "gfx120X-all", {"lib/placeholder.txt": "x"}
        )

        params = self._make_params(artifact_dir)
        lib = PopulatedDistPackage(
            params, logical_name="libraries", target_family="gfx120X-all"
        )
        lib.populate_runtime_files(
            params.filter_artifacts(lambda an: an.name == "blas")
        )

        # Inject a soname alias as populate_runtime_files does for real .so symlinks.
        lib.files.soname_aliases["lib/librocblas.so"] = "librocblas.so.5"

        devel = PopulatedDistPackage(params, logical_name="devel")
        self.assertEqual(
            devel._find_soname_alias("lib/librocblas.so"), "librocblas.so.5"
        )
        self.assertIsNone(devel._find_soname_alias("lib/nonexistent.so"))

    def test_find_populated_prefers_matching_target_family(self):
        """A target-specific devel package skips runtime pkgs from a different arch.

        When gfx120X-all and gfx94X-dcgpu both own the same relpath, a devel
        package for gfx94X-dcgpu must return the gfx94X entry, not gfx120X.
        """
        artifact_dir = self.temp_dir / "artifacts"
        shared_relpath = "lib/librocblas.txt"
        self._add_artifact(
            artifact_dir,
            "blas",
            "lib",
            "gfx120X-all",
            {shared_relpath: "gfx120X rocblas"},
        )
        self._add_artifact(
            artifact_dir,
            "blas",
            "lib",
            "gfx94X-dcgpu",
            {shared_relpath: "gfx94X rocblas"},
        )

        params = self._make_params(artifact_dir)
        lib_gfx120 = PopulatedDistPackage(
            params, logical_name="libraries", target_family="gfx120X-all"
        )
        lib_gfx120.populate_runtime_files(
            params.filter_artifacts(lambda an: an.target_family == "gfx120X-all")
        )
        lib_gfx94 = PopulatedDistPackage(
            params, logical_name="libraries", target_family="gfx94X-dcgpu"
        )
        lib_gfx94.populate_runtime_files(
            params.filter_artifacts(lambda an: an.target_family == "gfx94X-dcgpu")
        )

        devel_gfx94 = PopulatedDistPackage(
            params, logical_name="devel", target_family="gfx94X-dcgpu"
        )
        result = devel_gfx94._find_populated(shared_relpath)
        self.assertIsNotNone(result)
        owner, _ = result
        self.assertIs(owner, lib_gfx94, "gfx94X devel must link to gfx94X libraries")

    def test_devel_manifest_uses_matching_target_family(self):
        """The final devel manifest names its target-specific runtime package."""
        # Create a target-specific runtime artifact.
        artifact_dir = self.temp_dir / "artifacts"
        shared_relpath = "lib/librocblas.txt"
        self._add_artifact(
            artifact_dir,
            "blas",
            "lib",
            "gfx94X-dcgpu",
            {shared_relpath: "gfx94X rocblas"},
        )

        # Package the runtime and devel artifacts.
        params = self._make_params(artifact_dir)
        lib_gfx94 = PopulatedDistPackage(
            params, logical_name="libraries", target_family="gfx94X-dcgpu"
        )
        lib_gfx94.populate_runtime_files(
            params.filter_artifacts(lambda an: an.target_family == "gfx94X-dcgpu")
        )
        devel_gfx94 = PopulatedDistPackage(
            params, logical_name="devel", target_family="gfx94X-dcgpu"
        )
        devel_gfx94.populate_devel_files()

        # Verify the manifest targets the matching runtime package.
        manifest = json.loads(
            (devel_gfx94.pure_dir / ".devel_links/devel.json").read_text()
        )
        self.assertEqual(
            manifest["links"],
            [
                {
                    "relpath": shared_relpath,
                    "target": "../../_rocm_sdk_libraries_gfx94X_dcgpu/lib/librocblas.txt",
                }
            ],
        )

    def test_find_populated_falls_back_to_generic_package(self):
        """A target-specific devel package can find files from a generic (core) package.

        target_family=None on a package means it is arch-neutral; it must never
        be skipped by the target-family filter.
        """
        artifact_dir = self.temp_dir / "artifacts"
        self._add_artifact(
            artifact_dir,
            "base",
            "lib",
            "generic",
            {"lib/librocm_core.txt": "core lib"},
        )
        self._add_artifact(
            artifact_dir,
            "blas",
            "lib",
            "gfx94X-dcgpu",
            {"lib/librocblas.txt": "gfx94X rocblas"},
        )

        params = self._make_params(artifact_dir)

        # core package: target_family=None (no target family)
        core = PopulatedDistPackage(params, logical_name="core")
        core.populate_runtime_files(
            params.filter_artifacts(lambda an: an.name == "base")
        )

        lib_gfx94 = PopulatedDistPackage(
            params, logical_name="libraries", target_family="gfx94X-dcgpu"
        )
        lib_gfx94.populate_runtime_files(
            params.filter_artifacts(lambda an: an.name == "blas")
        )

        devel_gfx94 = PopulatedDistPackage(
            params, logical_name="devel", target_family="gfx94X-dcgpu"
        )

        # The core file (generic package) must be found by the gfx94X devel.
        result = devel_gfx94._find_populated("lib/librocm_core.txt")
        self.assertIsNotNone(result)
        owner, _ = result
        self.assertIs(
            owner,
            core,
            "core (generic) file must be reachable from arch-specific devel",
        )

    def test_devel_package_keeps_files_and_records_runtime_links(self):
        """Keep devel files in wheel staging and record runtime links."""
        # Create runtime and devel artifacts.
        artifact_dir = self.temp_dir / "artifacts"
        self._add_artifact(
            artifact_dir,
            "sdk",
            "lib",
            "generic",
            {"lib/libshared.txt": "runtime payload"},
        )
        self._add_artifact(
            artifact_dir,
            "sdk",
            "dev",
            "generic",
            {"include/direct.h": "development payload"},
        )

        # Package the runtime and devel artifacts.
        params = self._make_params(artifact_dir, kpack_split=True)
        runtime = PopulatedDistPackage(params, logical_name="libraries")
        runtime.populate_runtime_files(
            params.filter_artifacts(lambda an: an.component == "lib")
        )
        devel = PopulatedDistPackage(params, logical_name="devel")
        devel.populate_devel_files()

        # Verify files remain in the wheel and runtime links move to the manifest.
        self.assertEqual(
            (devel.platform_dir / "include/direct.h").read_text(),
            "development payload",
        )
        self.assertFalse(os.path.lexists(devel.platform_dir / "lib/libshared.txt"))
        manifest = json.loads((devel.pure_dir / ".devel_links/devel.json").read_text())
        self.assertEqual(
            manifest,
            {
                "version": "0.0.1.test",
                "links": [
                    {
                        "relpath": "lib/libshared.txt",
                        "target": "../../_rocm_sdk_libraries/lib/libshared.txt",
                    }
                ],
            },
        )

    def test_devel_package_preserves_direct_file_mode(self):
        """A representative direct devel executable retains its source mode."""
        # Create an executable development file.
        artifact_dir = self.temp_dir / "artifacts"
        self._add_artifact(
            artifact_dir,
            "sdk",
            "dev",
            "generic",
            {"bin/direct-tool": "#!/bin/sh\n"},
        )
        source_tool = artifact_dir / "sdk_dev_generic/stage/bin/direct-tool"
        source_tool.chmod(0o755)

        # Package the development artifact.
        params = self._make_params(artifact_dir, kpack_split=True)
        devel = PopulatedDistPackage(params, logical_name="devel")
        devel.populate_devel_files(addl_artifact_names=("sdk",))

        # Verify the staged executable retains its source mode.
        self.assertEqual(
            stat.S_IMODE((devel.platform_dir / "bin/direct-tool").stat().st_mode),
            stat.S_IMODE(source_tool.stat().st_mode),
        )

    def test_devel_package_serializes_source_symlink(self):
        """A source symlink is serialized without entering wheel staging."""
        # Create a development artifact containing a source symlink.
        artifact_dir = self.temp_dir / "artifacts"
        self._add_artifact(
            artifact_dir,
            "sdk",
            "dev",
            "generic",
            {"include/direct.h": "development payload"},
        )
        source_link = artifact_dir / "sdk_dev_generic/stage/include/direct-link.h"
        source_link.symlink_to("direct.h")

        # Package the artifact and inspect the generated link metadata.
        params = self._make_params(artifact_dir, kpack_split=True)
        devel = PopulatedDistPackage(params, logical_name="devel")
        devel.populate_devel_files(addl_artifact_names=("sdk",))

        # Verify the wheel staging tree contains only the target file and the
        # source link is represented by its original path and target.
        self.assertEqual(
            (devel.platform_dir / "include/direct.h").read_text(),
            "development payload",
        )
        self.assertFalse(os.path.lexists(devel.platform_dir / "include/direct-link.h"))
        manifest = json.loads((devel.pure_dir / ".devel_links/devel.json").read_text())
        self.assertEqual(
            manifest["links"],
            [{"relpath": "include/direct-link.h", "target": "direct.h"}],
        )


# ---------------------------------------------------------------------------
# Tests for Parameters construction edge cases
# ---------------------------------------------------------------------------


class ParametersConstructionTest(TmpDirTestCase):
    def test_no_arch_specific_artifacts_does_not_crash(self):
        # Regression: Parameters.__init__ raised IndexError when all_target_families
        # was empty because it did sorted(...)[0] unconditionally.
        artifact_dir = self.temp_dir / "artifacts"
        artifact_dir.mkdir()
        params = Parameters(
            dest_dir=self.temp_dir / "packages",
            version="0.0.1.test",
            version_suffix="",
            artifacts=ArtifactCatalog(artifact_dir),
        )
        self.assertIsNone(params.default_target_family)


# ---------------------------------------------------------------------------
# Tests for kpack-split device packaging
# ---------------------------------------------------------------------------


class DevicePackagingTest(TmpDirTestCase):
    """Tests for kpack-split mode: arch-neutral libraries + per-ISA device wheels."""

    def _add_artifact(
        self,
        artifact_dir: Path,
        name: str,
        component: str,
        target_family: str,
        files: dict[str, str],
    ):
        """Create a minimal artifact directory with the given files under stage/."""
        subdir = artifact_dir / f"{name}_{component}_{target_family}"
        stage = subdir / "stage"
        for relpath, content in files.items():
            f = stage / relpath
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(content)
        (subdir / "artifact_manifest.txt").write_text("stage\n")

    def _make_params(
        self,
        artifact_dir: Path,
        kpack_split: bool = False,
        version: str = "0.0.1.test",
    ) -> Parameters:
        dest_dir = self.temp_dir / "packages"
        dest_dir.mkdir(parents=True, exist_ok=True)
        return Parameters(
            dest_dir=dest_dir,
            version=version,
            version_suffix="",
            artifacts=ArtifactCatalog(artifact_dir),
            kpack_split=kpack_split,
        )

    def _setup_kpack_split_artifacts(
        self, targets: tuple[str, ...] = ("gfx942",)
    ) -> Path:
        """Create a minimal set of generic + per-ISA artifacts."""
        artifact_dir = self.temp_dir / "artifacts"
        # Generic library artifact (host code)
        self._add_artifact(
            artifact_dir,
            "blas",
            "lib",
            "generic",
            {"lib/librocblas.txt": "host library"},
        )
        for target in targets:
            self._add_artifact(
                artifact_dir,
                "blas",
                "lib",
                target,
                {
                    f".kpack/blas_lib_{target}.kpack": "kpack data",
                    f"lib/rocblas/library/Foo_{target}.co": "kernel object",
                },
            )
        return artifact_dir

    def test_kpack_split_libraries_is_arch_neutral(self):
        """kpack_split=True makes the libraries entry non-target-specific."""
        artifact_dir = self._setup_kpack_split_artifacts()
        params = self._make_params(artifact_dir, kpack_split=True)

        libraries_entry = params.dist_info.ALL_PACKAGES["libraries"]
        # Should not raise — libraries is no longer target-specific.
        dist_name = libraries_entry.get_dist_package_name(target_family=None)
        self.assertEqual(dist_name, "rocm-sdk-libraries")
        # py_package_name should also work without a target.
        py_name = libraries_entry.get_py_package_name(target_family=None)
        self.assertTrue(py_name.startswith("_rocm_sdk_libraries"))

    def test_kpack_split_libraries_package_creates_without_target(self):
        """Libraries package with target_family=None should not raise in kpack-split."""
        artifact_dir = self._setup_kpack_split_artifacts()
        params = self._make_params(artifact_dir, kpack_split=True)

        # Should not raise.
        lib = PopulatedDistPackage(params, logical_name="libraries", target_family=None)
        self.assertIsNotNone(lib.path)

    def test_kpack_split_libraries_setup_uses_unsuffixed_pure_package(self):
        """setup.py must not turn target_family=None into a package name suffix."""
        artifact_dir = self._setup_kpack_split_artifacts()
        params = self._make_params(
            artifact_dir,
            kpack_split=True,
            version="0.0.1.dev0",
        )

        lib = PopulatedDistPackage(params, logical_name="libraries", target_family=None)
        result = subprocess.run(
            [sys.executable, "setup.py", "--name"],
            cwd=lib.path,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        self.assertIn(
            "Found packages: ['rocm_sdk_libraries', '_rocm_sdk_libraries']",
            result.stdout,
        )
        self.assertNotIn("rocm_sdk_libraries_None", result.stdout)

    def test_populate_device_files_copies_all_files(self):
        """populate_device_files() should copy .kpack and kernel DB files."""
        artifact_dir = self._setup_kpack_split_artifacts()
        params = self._make_params(artifact_dir, kpack_split=True)

        # Verify xnack-suffixed targets produce valid package names by stripping
        # the suffix (e.g., 'gfx942:xnack+' -> 'rocm-sdk-device-gfx942')
        device_entry = params.dist_info.ALL_PACKAGES["device"]
        # Test xnack+ suffix
        self.assertEqual(
            device_entry.get_dist_package_name("gfx942:xnack+"),
            "rocm-sdk-device-gfx942",
        )
        # Test xnack- suffix
        self.assertEqual(
            device_entry.get_dist_package_name("gfx942:xnack-"),
            "rocm-sdk-device-gfx942",
        )
        # Test base target without suffix
        self.assertEqual(
            device_entry.get_dist_package_name("gfx942"),
            "rocm-sdk-device-gfx942",
        )
        # Verify get_dist_package_require also strips xnack suffix
        self.assertTrue(
            device_entry.get_dist_package_require("gfx942:xnack+").startswith(
                "rocm-sdk-device-gfx942=="
            ),
        )
        # Verify get_py_package_name also strips xnack suffix
        self.assertTrue(
            device_entry.get_py_package_name("gfx942:xnack+").startswith(
                "_rocm_sdk_device_gfx942"
            ),
        )

        dev = PopulatedDistPackage(
            params, logical_name="device", target_family="gfx942"
        )
        dev.populate_device_files(
            params.filter_artifacts(
                lambda an: an.name == "blas"
                and an.component == "lib"
                and an.target_family == "gfx942"
            )
        )

        # Both files should be materialized.
        self.assertTrue(dev.files.has(".kpack/blas_lib_gfx942.kpack"))
        self.assertTrue(dev.files.has("lib/rocblas/library/Foo_gfx942.co"))

        # Files should exist on disk in the platform dir.
        platform_dir = dev._platform_dir
        self.assertTrue((platform_dir / ".kpack" / "blas_lib_gfx942.kpack").exists())
        self.assertTrue(
            (platform_dir / "lib" / "rocblas" / "library" / "Foo_gfx942.co").exists()
        )

    def test_populate_device_files_emits_devel_links_manifest(self):
        """Device wheel must ship a `_devel_links` manifest mapping each device
        file to its relative hardlink target into the libraries overlay dir.

        This manifest is what `rocm-sdk init` consumes to mirror per-ISA device
        files (.kpack/.co/.dat/...) into the generic rocm-sdk-devel tree.
        """
        artifact_dir = self._setup_kpack_split_artifacts()
        params = self._make_params(artifact_dir, kpack_split=True)

        dev = PopulatedDistPackage(
            params, logical_name="device", target_family="gfx942"
        )
        dev.populate_device_files(
            params.filter_artifacts(
                lambda an: an.name == "blas"
                and an.component == "lib"
                and an.target_family == "gfx942"
            )
        )

        libs_name = dev._platform_dir.name
        manifest_path = dev._platform_dir / ".devel_links" / "gfx942.json"
        self.assertTrue(
            manifest_path.is_file(),
            "device wheel must emit a .devel_links/<target>.json manifest",
        )

        data = json.loads(manifest_path.read_text())
        self.assertEqual(data["version"], "0.0.1.test")
        links = {entry["relpath"]: entry["target"] for entry in data["links"]}

        # Every device file must have an entry with a relative target that
        # backtracks out of the devel tree and into the libraries overlay.
        self.assertEqual(
            links[".kpack/blas_lib_gfx942.kpack"],
            f"../../{libs_name}/.kpack/blas_lib_gfx942.kpack",
        )
        self.assertEqual(
            links["lib/rocblas/library/Foo_gfx942.co"],
            f"../../../../{libs_name}/lib/rocblas/library/Foo_gfx942.co",
        )

        # The manifest must not list itself as a device file to link.
        self.assertNotIn(".devel_links/gfx942.json", links)

    def test_device_platform_dir_overlays_libraries(self):
        """Device package platform dir must match libraries package platform dir name."""
        artifact_dir = self._setup_kpack_split_artifacts()
        params = self._make_params(artifact_dir, kpack_split=True)

        lib = PopulatedDistPackage(params, logical_name="libraries", target_family=None)
        dev = PopulatedDistPackage(
            params, logical_name="device", target_family="gfx942"
        )

        # The platform dir names must match for the overlay to work.
        self.assertEqual(lib._platform_dir.name, dev._platform_dir.name)

    def test_device_artifact_filter(self):
        """device_artifact_filter selects only per-ISA lib artifacts."""
        # Import the filter from the build script.
        sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
        from build_python_packages import device_artifact_filter

        from _therock_utils.artifacts import ArtifactName

        # Should match per-ISA lib artifact.
        an_gfx942 = ArtifactName("blas", "lib", "gfx942")
        self.assertTrue(device_artifact_filter("gfx942", an_gfx942))

        # rccl is built TARGET_NEUTRAL but BUILD_TOPOLOGY marks it
        # target-specific so kpack splits produce per-arch rccl_lib_<arch>
        # artifacts that must land in the device wheel.
        an_rccl = ArtifactName("rccl", "lib", "gfx942")
        self.assertTrue(device_artifact_filter("gfx942", an_rccl))

        # hipkernelprovider is target-specific + kpack-split (its rocKE engine ships
        # per-arch AOT bundles), so its per-ISA lib artifact must land in the device
        # wheel.
        an_hkp = ArtifactName("hipkernelprovider", "lib", "gfx942")
        self.assertTrue(device_artifact_filter("gfx942", an_hkp))

        # Should NOT match generic.
        an_generic = ArtifactName("blas", "lib", "generic")
        self.assertFalse(device_artifact_filter("gfx942", an_generic))

        # Should NOT match wrong ISA.
        an_gfx1100 = ArtifactName("blas", "lib", "gfx1100")
        self.assertFalse(device_artifact_filter("gfx942", an_gfx1100))

        # Should NOT match test component.
        an_test = ArtifactName("blas", "test", "gfx942")
        self.assertFalse(device_artifact_filter("gfx942", an_test))

        # Should NOT match non-library artifact name.
        an_core = ArtifactName("core-hip", "lib", "gfx942")
        self.assertFalse(device_artifact_filter("gfx942", an_core))

        # Should match xnack variant of the same base target (merges into one package).
        an_xnack = ArtifactName("blas", "lib", "gfx942:xnack+")
        self.assertTrue(device_artifact_filter("gfx942", an_xnack))

        # Should NOT match xnack variant of a different base target.
        an_xnack_other = ArtifactName("blas", "lib", "gfx950:xnack+")
        self.assertFalse(device_artifact_filter("gfx942", an_xnack_other))

    def test_core_artifact_filter_includes_only_rocjitsu_hotswap(self):
        """The core wheel ships the HSA hotswap hook without the rocjitsu library."""
        sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
        from build_python_packages import core_artifact_filter

        from _therock_utils.artifacts import ArtifactName

        self.assertTrue(
            core_artifact_filter(ArtifactName("rocjitsu-hotswap", "lib", "generic"))
        )
        self.assertFalse(
            core_artifact_filter(ArtifactName("rocjitsu", "lib", "generic"))
        )
        self.assertFalse(
            core_artifact_filter(ArtifactName("rocjitsu", "run", "generic"))
        )

    def test_device_dist_info_has_libraries_py_package_name(self):
        """Device package _dist_info.py must contain LIBRARIES_PY_PACKAGE_NAME."""
        artifact_dir = self._setup_kpack_split_artifacts()
        params = self._make_params(artifact_dir, kpack_split=True)

        dev = PopulatedDistPackage(
            params, logical_name="device", target_family="gfx942"
        )

        dist_info_path = (
            dev.path / "src" / dev.entry.pure_py_package_name / "_dist_info.py"
        )
        content = dist_info_path.read_text()
        self.assertIn("LIBRARIES_PY_PACKAGE_NAME", content)
        self.assertIn("_rocm_sdk_libraries", content)

    def _populate_targets(self, targets: tuple[str, ...]) -> PopulatedDistPackage:
        artifacts = self._setup_kpack_split_artifacts(targets)
        params = self._make_params(artifacts, kpack_split=True)
        device = PopulatedDistPackage(
            params, logical_name="device", target_family="gfx1250"
        )
        return device.populate_device_files(
            params.filter_artifacts(lambda an: an.target_family in targets)
        )

    def test_gfx1250_payload_population(self):
        device = self._populate_targets(("gfx1250",))
        self.assertEqual(
            list((device.platform_dir / ".kpack").iterdir()),
            [device.platform_dir / ".kpack/blas_lib_gfx1250.kpack"],
        )
        self.assertEqual(
            (device.platform_dir / ".kpack/blas_lib_gfx1250.kpack").read_text(),
            "kpack data",
        )

    def test_gfx1250_strict_payload_population(self):
        device = self._populate_targets(("gfx1250-strict",))
        self.assertEqual(
            list((device.platform_dir / ".kpack").iterdir()),
            [device.platform_dir / ".kpack/blas_lib_gfx1250-strict.kpack"],
        )
        self.assertEqual(
            (device.platform_dir / ".kpack/blas_lib_gfx1250-strict.kpack").read_text(),
            "kpack data",
        )

    def test_shared_owner_payload_population(self):
        device = self._populate_targets(("gfx1250", "gfx1250-strict"))
        self.assertEqual(
            {p.name for p in (device.platform_dir / ".kpack").iterdir()},
            {"blas_lib_gfx1250.kpack", "blas_lib_gfx1250-strict.kpack"},
        )
        for target in ("gfx1250", "gfx1250-strict"):
            self.assertEqual(
                (device.platform_dir / f".kpack/blas_lib_{target}.kpack").read_text(),
                "kpack data",
            )

    def test_shared_owner_manifest_preserves_target_paths(self):
        device = self._populate_targets(("gfx1250", "gfx1250-strict"))
        manifest = json.loads(
            (device.platform_dir / ".devel_links/gfx1250.json").read_text()
        )
        links = {entry["relpath"]: entry["target"] for entry in manifest["links"]}
        self.assertEqual(len(manifest["links"]), 4)
        for target in ("gfx1250", "gfx1250-strict"):
            self.assertEqual(
                links[f".kpack/blas_lib_{target}.kpack"],
                f"../../{device.platform_dir.name}/.kpack/blas_lib_{target}.kpack",
            )
            self.assertEqual(
                links[f"lib/rocblas/library/Foo_{target}.co"],
                f"../../../../{device.platform_dir.name}/lib/rocblas/library/Foo_{target}.co",
            )

    def test_split_constructs_one_device_package_per_owner(self):
        artifact_dir = self._setup_kpack_split_artifacts(("gfx1250", "gfx1250-strict"))
        params = self._make_params(artifact_dir, kpack_split=True)
        core = PopulatedDistPackage(params, logical_name="core")
        args = argparse.Namespace(
            build_packages=False,
            dest_dir=params.dest_dir,
        )
        _run_kpack_split(args, params, core, None)
        devices = [p for p in params.populated_packages if p.logical_name == "device"]
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0].target_family, "gfx1250")

    def test_split_batches_device_packages_for_parallel_build(self):
        artifact_dir = self._setup_kpack_split_artifacts(("gfx942", "gfx1100"))
        params = self._make_params(artifact_dir, kpack_split=True)
        core = PopulatedDistPackage(params, logical_name="core")
        args = argparse.Namespace(
            build_packages=True,
            dest_dir=params.dest_dir,
            devel_tarball_compression=False,
            wheel_build_workers=4,
            wheel_compression=True,
        )

        with mock.patch("build_python_packages.build_packages") as build_mock:
            _run_kpack_split(args, params, core, None)

        device_call = build_mock.call_args_list[1]
        device_package_dirs = device_call.kwargs["package_dirs"]
        self.assertEqual(len(device_package_dirs), 2)
        self.assertEqual(device_call.kwargs["max_workers"], 4)

    def test_conflicting_payloads_fail_before_population(self):
        artifact_dir = self.temp_dir / "artifacts"
        for target in ("gfx1100", "gfx1101"):
            self._add_artifact(
                artifact_dir, "blas", "lib", target, {"lib/shared.dat": target}
            )
        params = self._make_params(artifact_dir, kpack_split=True)
        device = PopulatedDistPackage(
            params, logical_name="device", target_family="gfx110X-all"
        )
        with self.assertRaisesRegex(
            ValueError, "Conflicting device path lib/shared.dat"
        ):
            device.populate_device_files(params.artifacts)
        self.assertFalse((device.platform_dir / "lib/shared.dat").exists())


class KpackSplitCompletenessTest(TmpDirTestCase):
    """Tests for validating kpack-split artifact coverage before packaging."""

    def _add_artifact(
        self,
        artifact_dir: Path,
        name: str,
        component: str,
        target_family: str,
    ) -> None:
        subdir = artifact_dir / f"{name}_{component}_{target_family}"
        stage = subdir / "stage"
        stage.mkdir(parents=True, exist_ok=True)
        (stage / "placeholder.txt").write_text("x")
        (subdir / "artifact_manifest.txt").write_text("stage\n")

    def _make_artifact_catalog(self, target_families: list[str]) -> ArtifactCatalog:
        artifact_dir = self.temp_dir / "artifacts"
        for target_family in target_families:
            self._add_artifact(
                artifact_dir=artifact_dir,
                name="blas",
                component="lib",
                target_family=target_family,
            )
        return ArtifactCatalog(artifact_dir)

    def _validate_completeness(
        self,
        *,
        kpack_split: bool,
        artifacts: ArtifactCatalog,
        linux_targets: list[str] | None,
        windows_targets: list[str] | None,
        platform_name: str,
    ) -> None:
        validate_kpack_split_target_completeness(
            kpack_split=kpack_split,
            artifact_dir=self.temp_dir / "artifacts",
            artifacts=artifacts,
            linux_targets=linux_targets,
            windows_targets=windows_targets,
            platform_name=platform_name,
        )

    def test_linux_completeness_passes_when_targets_match(self):
        artifacts = self._make_artifact_catalog(["gfx1100", "gfx1101"])

        self._validate_completeness(
            kpack_split=True,
            artifacts=artifacts,
            linux_targets=["gfx1100", "gfx1101"],
            windows_targets=None,
            platform_name="linux",
        )

    def test_linux_completeness_fails_when_target_is_missing(self):
        artifacts = self._make_artifact_catalog(["gfx1100"])

        with self.assertRaisesRegex(RuntimeError, "gfx1101"):
            self._validate_completeness(
                kpack_split=True,
                artifacts=artifacts,
                linux_targets=["gfx1100", "gfx1101"],
                windows_targets=None,
                platform_name="linux",
            )

    def test_windows_completeness_uses_windows_targets(self):
        artifacts = self._make_artifact_catalog(["gfx1200"])

        self._validate_completeness(
            kpack_split=True,
            artifacts=artifacts,
            linux_targets=["gfx1100"],
            windows_targets=["gfx1200"],
            platform_name="win32",
        )

    def test_completeness_skips_without_platform_target_input(self):
        artifacts = self._make_artifact_catalog(["gfx1100"])

        self._validate_completeness(
            kpack_split=True,
            artifacts=artifacts,
            linux_targets=None,
            windows_targets=["gfx1200"],
            platform_name="linux",
        )

    def test_completeness_skips_when_kpack_split_is_disabled(self):
        artifacts = self._make_artifact_catalog(["gfx1100"])

        self._validate_completeness(
            kpack_split=False,
            artifacts=artifacts,
            linux_targets=["gfx1100", "gfx1101"],
            windows_targets=None,
            platform_name="linux",
        )

    def test_shared_owner_does_not_satisfy_missing_target(self):
        for present, requested in (
            ("gfx1250", "gfx1250-strict"),
            ("gfx1250-strict", "gfx1250"),
        ):
            with self.subTest(present=present):
                self._make_artifact_catalog([present])
                artifacts = ArtifactCatalog(
                    self.temp_dir / "artifacts",
                    filter=lambda an: an.target_family == present,
                )
                with self.assertRaisesRegex(
                    RuntimeError, "missing fetched artifact targets"
                ):
                    self._validate_completeness(
                        kpack_split=True,
                        artifacts=artifacts,
                        linux_targets=[requested],
                        windows_targets=None,
                        platform_name="linux",
                    )


class RequiredDistPackagesTest(TmpDirTestCase):
    """Tests for validating required files in the final dist directory."""

    version = "0.0.1.test"
    wheel_tag = "py3-none-linux_x86_64"

    def _add_artifact(
        self,
        artifact_dir: Path,
        name: str,
        component: str,
        target_family: str,
    ) -> None:
        subdir = artifact_dir / f"{name}_{component}_{target_family}"
        stage = subdir / "stage"
        stage.mkdir(parents=True, exist_ok=True)
        (stage / "placeholder.txt").write_text("x")
        (subdir / "artifact_manifest.txt").write_text("stage\n")

    def _make_artifact_catalog(
        self, artifact_specs: list[tuple[str, str, str]]
    ) -> ArtifactCatalog:
        artifact_dir = self.temp_dir / "artifacts"
        for name, component, target_family in artifact_specs:
            self._add_artifact(
                artifact_dir=artifact_dir,
                name=name,
                component=component,
                target_family=target_family,
            )
        return ArtifactCatalog(artifact_dir)

    def _write_dist_file(self, filename: str) -> None:
        dist_dir = self.temp_dir / "packages" / "dist"
        dist_dir.mkdir(parents=True, exist_ok=True)
        (dist_dir / filename).write_text("package")

    def _write_required_kpack_split_runtime_files(self, target: str) -> None:
        self._write_dist_file(f"rocm-{self.version}.tar.gz")
        self._write_dist_file(f"rocm_sdk_core-{self.version}-{self.wheel_tag}.whl")
        self._write_dist_file(f"rocm_sdk_libraries-{self.version}-{self.wheel_tag}.whl")
        self._write_dist_file(
            f"rocm_sdk_device_{target}-{self.version}-{self.wheel_tag}.whl"
        )

    def _validate_required_dist_packages(
        self,
        *,
        artifacts: ArtifactCatalog,
        kpack_split: bool,
        linux_targets: list[str] | None,
        windows_targets: list[str] | None,
        platform_name: str,
    ) -> None:
        sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
        from build_python_packages import validate_required_dist_packages

        validate_required_dist_packages(
            dest_dir=self.temp_dir / "packages",
            version=self.version,
            artifacts=artifacts,
            kpack_split=kpack_split,
            linux_targets=linux_targets,
            windows_targets=windows_targets,
            platform_name=platform_name,
        )

    def test_required_kpack_split_dist_packages_pass(self):
        artifacts = self._make_artifact_catalog([("blas", "lib", "gfx1100")])
        self._write_required_kpack_split_runtime_files("gfx1100")

        self._validate_required_dist_packages(
            artifacts=artifacts,
            kpack_split=True,
            linux_targets=["gfx1100"],
            windows_targets=None,
            platform_name="linux",
        )

    def test_required_dist_packages_fail_when_rocm_sdist_is_missing(self):
        artifacts = self._make_artifact_catalog([("blas", "lib", "gfx1100")])
        self._write_dist_file(f"rocm_sdk_core-{self.version}-{self.wheel_tag}.whl")
        self._write_dist_file(f"rocm_sdk_libraries-{self.version}-{self.wheel_tag}.whl")
        self._write_dist_file(
            f"rocm_sdk_device_gfx1100-{self.version}-{self.wheel_tag}.whl"
        )

        with self.assertRaisesRegex(RuntimeError, f"rocm-{self.version}.tar.gz"):
            self._validate_required_dist_packages(
                artifacts=artifacts,
                kpack_split=True,
                linux_targets=["gfx1100"],
                windows_targets=None,
                platform_name="linux",
            )

    def test_required_dist_packages_fail_when_device_wheel_is_missing(self):
        artifacts = self._make_artifact_catalog([("blas", "lib", "gfx1100")])
        self._write_dist_file(f"rocm-{self.version}.tar.gz")
        self._write_dist_file(f"rocm_sdk_core-{self.version}-{self.wheel_tag}.whl")
        self._write_dist_file(f"rocm_sdk_libraries-{self.version}-{self.wheel_tag}.whl")

        with self.assertRaisesRegex(RuntimeError, "rocm_sdk_device_gfx1100"):
            self._validate_required_dist_packages(
                artifacts=artifacts,
                kpack_split=True,
                linux_targets=["gfx1100"],
                windows_targets=None,
                platform_name="linux",
            )

    def test_required_dist_packages_require_devel_when_dev_artifacts_exist(self):
        artifacts = self._make_artifact_catalog(
            [
                ("blas", "lib", "gfx1100"),
                ("core-hip", "dev", "generic"),
            ]
        )
        self._write_required_kpack_split_runtime_files("gfx1100")

        with self.assertRaisesRegex(RuntimeError, "rocm_sdk_devel"):
            self._validate_required_dist_packages(
                artifacts=artifacts,
                kpack_split=True,
                linux_targets=["gfx1100"],
                windows_targets=None,
                platform_name="linux",
            )

    def test_required_dist_packages_skip_devel_without_dev_artifacts(self):
        artifacts = self._make_artifact_catalog([("blas", "lib", "gfx1100")])
        self._write_required_kpack_split_runtime_files("gfx1100")

        self._validate_required_dist_packages(
            artifacts=artifacts,
            kpack_split=True,
            linux_targets=["gfx1100"],
            windows_targets=None,
            platform_name="linux",
        )

    def test_required_dist_uses_shared_owner_wheel(self):
        artifacts = self._make_artifact_catalog(
            [("blas", "lib", "gfx1250"), ("blas", "lib", "gfx1250-strict")]
        )
        self._write_required_kpack_split_runtime_files("gfx1250")
        self._validate_required_dist_packages(
            artifacts=artifacts,
            kpack_split=True,
            linux_targets=["gfx1250", "gfx1250-strict"],
            windows_targets=None,
            platform_name="linux",
        )


# ---------------------------------------------------------------------------
# Unit tests for restrict_families (per-family meta package)
# ---------------------------------------------------------------------------


class RestrictFamiliesTest(TmpDirTestCase):
    """Tests for _dist_info.py generation in PopulatedDistPackage.

    These tests verify that per-family meta (rocm) packages bake the correct
    DEFAULT_TARGET_FAMILY and AVAILABLE_TARGET_FAMILIES into _dist_info.py,
    and (SEC-00224) that user-controlled values reaching that generation
    (version_suffix, artifact-derived target_family) can't break out of the
    repr()-quoted source text exec()'d from the on-disk file.
    """

    def _add_artifact(
        self,
        artifact_dir: Path,
        name: str,
        component: str,
        target_family: str,
    ):
        """Create a minimal artifact directory (no files needed)."""
        subdir = artifact_dir / f"{name}_{component}_{target_family}"
        stage = subdir / "stage"
        stage.mkdir(parents=True, exist_ok=True)
        (subdir / "artifact_manifest.txt").write_text("stage\n")

    def _make_params(
        self,
        artifact_dir: Path,
        version: str = "0.0.1.test",
        version_suffix: str = "",
    ) -> Parameters:
        dest_dir = self.temp_dir / "packages"
        dest_dir.mkdir(parents=True, exist_ok=True)
        return Parameters(
            dest_dir=dest_dir,
            version=version,
            version_suffix=version_suffix,
            artifacts=ArtifactCatalog(artifact_dir),
        )

    def _exec_dist_info(
        self, meta: PopulatedDistPackage, ns: dict | None = None
    ) -> dict:
        """Read and exec the generated _dist_info.py; return the namespace."""
        dist_info_path = (
            meta.path / "src" / meta.entry.pure_py_package_name / "_dist_info.py"
        )
        content = dist_info_path.read_text()
        if ns is None:
            ns = {}
        exec(content, ns)  # nosec B102
        return ns

    def _make_two_family_params(self) -> Parameters:
        artifact_dir = self.temp_dir / "artifacts"
        self._add_artifact(artifact_dir, "base", "lib", "gfx120X-all")
        self._add_artifact(artifact_dir, "base", "lib", "gfx94X-dcgpu")
        return self._make_params(artifact_dir)

    def test_restrict_families_gfx120x_only(self):
        """restrict_families=True limits _dist_info.py to the requested family."""
        params = self._make_two_family_params()

        meta = PopulatedDistPackage(
            params,
            logical_name="meta",
            target_family="gfx120X-all",
            restrict_families=True,
        )

        ns = self._exec_dist_info(meta)
        self.assertEqual(ns["DEFAULT_TARGET_FAMILY"], "gfx120X-all")
        self.assertEqual(ns["AVAILABLE_TARGET_FAMILIES"], ["gfx120X-all"])

    def test_restrict_families_gfx94x_only(self):
        """restrict_families=True works for the second family as well."""
        params = self._make_two_family_params()

        meta = PopulatedDistPackage(
            params,
            logical_name="meta",
            target_family="gfx94X-dcgpu",
            restrict_families=True,
        )

        ns = self._exec_dist_info(meta)
        self.assertEqual(ns["DEFAULT_TARGET_FAMILY"], "gfx94X-dcgpu")
        self.assertEqual(ns["AVAILABLE_TARGET_FAMILIES"], ["gfx94X-dcgpu"])

    def test_no_restrict_families_lists_all(self):
        """Without restrict_families, _dist_info.py still lists all built families."""
        params = self._make_two_family_params()

        meta = PopulatedDistPackage(
            params,
            logical_name="meta",
            target_family="gfx120X-all",
            restrict_families=False,
        )

        ns = self._exec_dist_info(meta)
        self.assertIn("gfx120X-all", ns["AVAILABLE_TARGET_FAMILIES"])
        self.assertIn("gfx94X-dcgpu", ns["AVAILABLE_TARGET_FAMILIES"])
        self.assertEqual(len(ns["AVAILABLE_TARGET_FAMILIES"]), 2)

    def test_restrict_families_single_arch_build(self):
        """In a single-arch build restrict_families is a no-op (only one family anyway)."""
        artifact_dir = self.temp_dir / "artifacts"
        self._add_artifact(artifact_dir, "base", "lib", "gfx120X-all")
        params = self._make_params(artifact_dir)

        meta = PopulatedDistPackage(
            params,
            logical_name="meta",
            target_family="gfx120X-all",
            restrict_families=True,
        )

        ns = self._exec_dist_info(meta)
        self.assertEqual(ns["DEFAULT_TARGET_FAMILY"], "gfx120X-all")
        self.assertEqual(ns["AVAILABLE_TARGET_FAMILIES"], ["gfx120X-all"])

    def test_restrict_families_ignored_when_target_family_is_none(self):
        """restrict_families=True with target_family=None must not modify families."""
        params = self._make_two_family_params()

        # This is a degenerate call (meta without a target family) but must not crash
        # and must not restrict families (since there is no specific family to restrict to).
        meta = PopulatedDistPackage(
            params,
            logical_name="meta",
            target_family=None,
            restrict_families=True,
        )

        ns = self._exec_dist_info(meta)
        # Both families must still be present — the guard condition prevented restriction.
        self.assertIn("gfx120X-all", ns["AVAILABLE_TARGET_FAMILIES"])
        self.assertIn("gfx94X-dcgpu", ns["AVAILABLE_TARGET_FAMILIES"])
        self.assertEqual(len(ns["AVAILABLE_TARGET_FAMILIES"]), 2)

    def test_restrict_families_no_dead_writes(self):
        """restrict_families=True must not produce dead writes in _dist_info.py.

        The generated file must contain no AVAILABLE_TARGET_FAMILIES.clear() and
        must not append the non-selected family at all.
        """
        params = self._make_two_family_params()

        meta = PopulatedDistPackage(
            params,
            logical_name="meta",
            target_family="gfx120X-all",
            restrict_families=True,
        )

        dist_info_path = (
            meta.path / "src" / meta.entry.pure_py_package_name / "_dist_info.py"
        )
        content = dist_info_path.read_text()
        self.assertNotIn("AVAILABLE_TARGET_FAMILIES.clear()", content)
        self.assertNotIn("gfx94X-dcgpu", content)

    def test_malicious_version_suffix_is_inert(self):
        """A version_suffix crafted to break out of the repr()-quoted string
        must not execute; it must round-trip as inert string data.
        """
        payload = "'; SENTINEL['pwned'] = True; x = '"
        artifact_dir = self.temp_dir / "artifacts"
        self._add_artifact(artifact_dir, "base", "lib", "gfx942")
        params = self._make_params(
            artifact_dir, version="7.0.0", version_suffix=payload
        )
        meta = PopulatedDistPackage(params, logical_name="meta")

        sentinel = {"pwned": False}
        ns = self._exec_dist_info(meta, {"SENTINEL": sentinel})

        self.assertFalse(
            sentinel["pwned"],
            "Malicious version_suffix executed instead of being treated as data",
        )
        self.assertEqual(ns["__version__"], "7.0.0")
        self.assertEqual(ns["PY_PACKAGE_SUFFIX_NONCE"], payload)

    def test_malicious_artifact_target_family_is_inert(self):
        """A GPU target_family parsed from a real artifact directory name (the
        actually-exploitable, artifact-derived vector — not a workflow_dispatch
        input) must round-trip as inert string data even when crafted to break
        out of the repr()-quoted list literal.

        Directory names here can't contain '_' (ArtifactName's parser splits
        {name}_{component}_{target_family} on it, same as any real artifact
        directory), so the payload avoids it, matching what an attacker could
        actually place in an artifact directory name.
        """
        payload = "gfx942');SENTINEL['pwned']=True;x=('"
        artifact_dir = self.temp_dir / "artifacts"
        self._add_artifact(artifact_dir, "base", "lib", payload)
        params = self._make_params(artifact_dir)
        meta = PopulatedDistPackage(params, logical_name="meta")

        sentinel = {"pwned": False}
        ns = self._exec_dist_info(meta, {"SENTINEL": sentinel})

        self.assertFalse(
            sentinel["pwned"],
            "Malicious target_family executed instead of being treated as data",
        )
        self.assertEqual(ns["AVAILABLE_TARGET_FAMILIES"], [payload])

    def test_dist_info_object_matches_generated_file(self):
        """params.dist_info (in-memory, built via direct attribute assignment
        onto the static template) and the _dist_info.py written to disk (built
        via repr()-encoded source text) must agree on every user-controlled
        field, so the two initialization paths can't silently drift apart the
        way they did when a version bug was previously introduced in only one
        of the two places.
        """
        artifact_dir = self.temp_dir / "artifacts"
        self._add_artifact(artifact_dir, "base", "lib", "gfx942")
        self._add_artifact(artifact_dir, "base", "lib", "gfx1100")
        params = self._make_params(artifact_dir, version="7.0.0", version_suffix="rc1")

        ns: dict = {}
        exec(params.dist_info_contents, ns)  # nosec B102

        self.assertEqual(ns["__version__"], params.dist_info.__version__)
        self.assertEqual(
            ns["PY_PACKAGE_SUFFIX_NONCE"], params.dist_info.PY_PACKAGE_SUFFIX_NONCE
        )
        self.assertEqual(
            ns["DEFAULT_TARGET_FAMILY"], params.dist_info.DEFAULT_TARGET_FAMILY
        )
        self.assertEqual(
            sorted(ns["AVAILABLE_TARGET_FAMILIES"]),
            sorted(params.dist_info.AVAILABLE_TARGET_FAMILIES),
        )

        meta = PopulatedDistPackage(params, logical_name="meta")
        env = os.environ.copy()
        env["ROCM_SDK_TARGET_FAMILY"] = "gfx942"
        subprocess.run(
            [sys.executable, "setup.py", "egg_info"],
            cwd=meta.path,
            env=env,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        pkg_info = (meta.path / "src" / "rocm.egg-info" / "PKG-INFO").read_text()
        self.assertNotIn("Requires-Dist: rocm==7.0.0\n", pkg_info)
        self.assertIn("Requires-Dist: rocm-sdk-core==7.0.0\n", pkg_info)

    def test_generated_metadata_runs_without_build_dependencies(self):
        params = self._make_two_family_params()
        meta = PopulatedDistPackage(params, logical_name="meta")
        metadata_path = meta.path / "src" / "rocm_sdk" / "_dist_info.py"
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                "import runpy, sys\n"
                "metadata = runpy.run_path(sys.argv[1])\n"
                "assert metadata['package_owner']('gfx1250-strict') == 'gfx1250'\n"
                "assert metadata['canonical_target']('gfx1250-strict:xnack+') == 'gfx1250-strict'\n"
                "assert 'rocm_bootstrap' not in sys.modules\n"
                "assert '_therock_utils' not in sys.modules\n",
                str(metadata_path),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


# ---------------------------------------------------------------------------
# Tests for cross-platform family awareness in the rocm sdist
# ---------------------------------------------------------------------------


class CrossPlatformFamiliesTest(TmpDirTestCase):
    """Tests for linux_target_families / windows_target_families kwargs.

    When a multi-arch release pipeline knows the full union of GPU targets
    across both Linux and Windows builds, the rocm sdist must (a) advertise
    that union in AVAILABLE_TARGET_FAMILIES, (b) record each platform's
    contribution separately so setup.py can attach sys_platform markers,
    (c) pick a DEFAULT_TARGET_FAMILY that resolves on either OS, and
    (d) produce identical dist_info_contents on both platforms so the
    metadata that drives the published device extras matches regardless
    of which platform's job uploaded the sdist last.

    Note on naming: the kwargs and the AVAILABLE_TARGET_FAMILIES constant
    use the historical "target_family" label, but in kpack-split mode
    (the only mode that exhibits this bug) the values are GPU **targets**
    like gfx942 / gfx1100, matching the device wheel suffixes the
    artifact catalog produces and the `rocm-sdk-device-*` package names
    published to the index. Tests use realistic target names accordingly.

    The on-disk artifact catalog is irrelevant under these kwargs; tests
    use an empty artifact tree except where the on-disk view is itself
    under test (backward compat + identity-across-disjoint-artifacts).
    """

    def _add_minimal_artifact(self, artifact_dir: Path, target_family: str):
        subdir = artifact_dir / f"base_lib_{target_family}"
        (subdir / "stage").mkdir(parents=True, exist_ok=True)
        (subdir / "artifact_manifest.txt").write_text("stage\n")

    def _make_params(
        self,
        *,
        on_disk_families: list[str] | None = None,
        linux_target_families: list[str] | None = None,
        windows_target_families: list[str] | None = None,
        kpack_split: bool = False,
    ) -> Parameters:
        artifact_dir = self.temp_dir / "artifacts"
        artifact_dir.mkdir(exist_ok=True)
        for tf in on_disk_families or []:
            self._add_minimal_artifact(artifact_dir, tf)
        dest_dir = self.temp_dir / "packages"
        dest_dir.mkdir(parents=True, exist_ok=True)
        return Parameters(
            dest_dir=dest_dir,
            version="0.0.1.test",
            version_suffix="",
            artifacts=ArtifactCatalog(artifact_dir),
            linux_target_families=linux_target_families,
            windows_target_families=windows_target_families,
            kpack_split=kpack_split,
        )

    def _exec_dist_info(self, params: Parameters) -> dict:
        ns: dict = {}
        exec(params.dist_info_contents, ns)  # nosec B102
        return ns

    # ----- Backward compat: no kwargs => on-disk artifact view ------------

    def test_no_kwargs_uses_on_disk_artifact_view(self):
        """Without the new kwargs, available_target_families reflects the
        artifact catalog. Single-platform builds keep their existing
        behavior unchanged.
        """
        params = self._make_params(on_disk_families=["gfx942", "gfx1100"])
        self.assertEqual(
            sorted(params.available_target_families),
            ["gfx1100", "gfx942"],
        )
        self.assertEqual(params.linux_target_families, [])
        self.assertEqual(params.windows_target_families, [])

    def test_dist_info_omits_per_platform_appends_when_kwargs_omitted(self):
        """No LINUX/WINDOWS_TARGET_FAMILIES.append() lines emitted when
        neither kwarg is passed, so the generated _dist_info.py for
        single-platform builds is byte-equivalent to today's.
        """
        params = self._make_params(on_disk_families=["gfx942"])
        ns = self._exec_dist_info(params)
        # Predeclared constants must load as empty lists.
        self.assertEqual(ns["LINUX_TARGET_FAMILIES"], [])
        self.assertEqual(ns["WINDOWS_TARGET_FAMILIES"], [])
        self.assertNotIn("LINUX_TARGET_FAMILIES.append", params.dist_info_contents)
        self.assertNotIn("WINDOWS_TARGET_FAMILIES.append", params.dist_info_contents)

    # ----- Union semantics ------------------------------------------------

    def test_available_target_families_is_sorted_union(self):
        """available_target_families is the sorted union of linux + windows."""
        params = self._make_params(
            linux_target_families=["gfx942", "gfx950", "gfx1100"],
            windows_target_families=["gfx1100", "gfx1102"],
        )
        self.assertEqual(
            params.available_target_families,
            ["gfx1100", "gfx1102", "gfx942", "gfx950"],
        )

    def test_kwargs_override_on_disk_view(self):
        """When kwargs are passed, available_target_families ignores the
        on-disk artifact list. The kwargs are the source of truth.
        """
        params = self._make_params(
            on_disk_families=["gfx942"],
            linux_target_families=["gfx1100"],
            windows_target_families=["gfx1100"],
        )
        self.assertEqual(params.available_target_families, ["gfx1100"])

    def test_per_platform_lists_sorted_and_deduped(self):
        """Each platform's list is sorted and deduped on Parameters."""
        params = self._make_params(
            linux_target_families=["gfx950", "gfx942", "gfx942"],
            windows_target_families=["gfx1100"],
        )
        self.assertEqual(params.linux_target_families, ["gfx942", "gfx950"])
        self.assertEqual(params.windows_target_families, ["gfx1100"])

    def test_only_linux_provided_union_equals_linux(self):
        """When only linux is provided, union equals linux and windows is empty."""
        params = self._make_params(
            linux_target_families=["gfx942", "gfx950"],
        )
        self.assertEqual(params.available_target_families, ["gfx942", "gfx950"])
        self.assertEqual(params.linux_target_families, ["gfx942", "gfx950"])
        self.assertEqual(params.windows_target_families, [])

    # ----- default_target_family must be cross-platform-safe --------------
    # determine_target_family() in _dist_info.py falls back to
    # DEFAULT_TARGET_FAMILY when neither ROCM_SDK_TARGET_FAMILY nor
    # offload-arch resolves. setup.py then plugs that target into every
    # target-specific extras Requires-Dist. If DEFAULT is Linux-only, a
    # Windows user without env var or offload-arch fails to resolve
    # `rocm-sdk-libraries-{DEFAULT}` because no win_amd64 wheel exists
    # for that target. Hence: prefer the intersection.

    def test_default_target_family_prefers_intersection(self):
        """DEFAULT must come from the linux ∩ windows intersection when
        non-empty, so a user without env var / offload-arch gets a target
        that has wheels for their OS.
        """
        params = self._make_params(
            linux_target_families=["gfx942", "gfx1100", "gfx950"],
            windows_target_families=["gfx1100", "gfx1102"],
        )
        # Intersection = {gfx1100}; that must be the DEFAULT.
        self.assertEqual(params.default_target_family, "gfx1100")

    def test_default_target_family_avoids_linux_only_alpha_first(self):
        """Discriminating case: alphabetical-first of the union is a
        Linux-only target but the intersection points elsewhere. The
        intersection must win, not the alphabetical-first.

        Configuration is artificial: gfx900 / gfx942 are Linux-only in
        practice; the test puts gfx942 in the Windows list purely to
        construct a disagreement between sort-order and intersection.
        """
        # Union sorted = [gfx900, gfx942] - alpha-first is gfx900 (Linux-only).
        # Intersection = [gfx942] - DEFAULT must be gfx942.
        params = self._make_params(
            linux_target_families=["gfx900", "gfx942"],
            windows_target_families=["gfx942"],
        )
        self.assertEqual(params.default_target_family, "gfx942")

    def test_default_target_family_intersection_is_sorted(self):
        """When the intersection has multiple targets, DEFAULT is the
        sorted-first of the intersection (deterministic).
        """
        params = self._make_params(
            linux_target_families=["gfx942", "gfx1100", "gfx1200"],
            windows_target_families=["gfx1200", "gfx1100"],
        )
        # Intersection sorted = [gfx1100, gfx1200] => gfx1100.
        self.assertEqual(params.default_target_family, "gfx1100")

    def test_default_target_family_falls_back_to_union_when_disjoint(self):
        """When linux and windows lists are disjoint (no cross-platform
        target possible), DEFAULT falls back to sorted-first-of-union as
        a best-effort. Users on the "wrong" OS for that DEFAULT will need
        ROCM_SDK_TARGET_FAMILY or offload-arch.
        """
        params = self._make_params(
            linux_target_families=["gfx942"],
            windows_target_families=["gfx1100"],
        )
        # No intersection => sorted-union[0] = gfx1100.
        self.assertEqual(params.default_target_family, "gfx1100")

    def test_default_target_family_from_only_linux(self):
        """Only linux provided: DEFAULT is first of sorted linux list."""
        params = self._make_params(
            linux_target_families=["gfx950", "gfx942"],
        )
        self.assertEqual(params.default_target_family, "gfx942")

    def test_default_target_family_from_only_windows(self):
        """Only windows provided: DEFAULT is first of sorted windows list."""
        params = self._make_params(
            windows_target_families=["gfx1200", "gfx1100"],
        )
        self.assertEqual(params.default_target_family, "gfx1100")

    # ----- Generated _dist_info.py shape ----------------------------------

    def test_dist_info_exposes_per_platform_constants(self):
        """LINUX_TARGET_FAMILIES / WINDOWS_TARGET_FAMILIES baked into
        _dist_info.py so setup.py can inspect them at install time.
        """
        params = self._make_params(
            linux_target_families=["gfx942", "gfx950"],
            windows_target_families=["gfx1100"],
        )
        ns = self._exec_dist_info(params)
        self.assertEqual(sorted(ns["LINUX_TARGET_FAMILIES"]), ["gfx942", "gfx950"])
        self.assertEqual(ns["WINDOWS_TARGET_FAMILIES"], ["gfx1100"])
        self.assertEqual(
            sorted(ns["AVAILABLE_TARGET_FAMILIES"]),
            ["gfx1100", "gfx942", "gfx950"],
        )

    def test_dist_info_identical_across_disjoint_artifact_sets(self):
        """Core invariant: same cross-platform inputs produce identical
        dist_info_contents on both Linux and Windows machines, even when
        their on-disk artifact catalogs are disjoint. Without this, the
        last-writer-wins upload of rocm-X.Y.Z.tar.gz silently drops one
        platform's targets from the published device extras.
        """
        # Linux machine has the full Linux target set on disk.
        linux_params = self._make_params(
            on_disk_families=["gfx942", "gfx950", "gfx1100"],
            linux_target_families=["gfx942", "gfx950", "gfx1100"],
            windows_target_families=["gfx1100"],
        )
        # Windows machine only has Windows-supported targets on disk.
        windows_params = self._make_params(
            on_disk_families=["gfx1100"],
            linux_target_families=["gfx942", "gfx950", "gfx1100"],
            windows_target_families=["gfx1100"],
        )
        self.assertEqual(
            linux_params.dist_info_contents,
            windows_params.dist_info_contents,
        )

    def test_shared_owner_does_not_create_target_intersection(self):
        params = self._make_params(
            linux_target_families=["gfx1100", "gfx1250-strict"],
            windows_target_families=["gfx1250"],
            kpack_split=True,
        )
        self.assertEqual(params.default_target_family, "gfx1100")

    def test_linux_only_targets_do_not_override_shared_target(self):
        params = self._make_params(
            linux_target_families=["gfx1250", "gfx1250-strict", "gfx942"],
            windows_target_families=["gfx942"],
            kpack_split=True,
        )
        self.assertEqual(params.default_target_family, "gfx942")

    def test_shared_owner_metadata(self):
        params = self._make_params(
            linux_target_families=["gfx1250-strict", "gfx942"],
            windows_target_families=["gfx1250"],
            kpack_split=True,
        )
        info = params.dist_info
        self.assertEqual(
            info.ALL_PACKAGES["device"].get_dist_package_require("gfx1250-strict"),
            "rocm-sdk-device-gfx1250==0.0.1.test",
        )
        self.assertEqual(info.get_target_family_platform_marker("gfx1250-strict"), "")
        extras = info.build_per_target_extras()
        self.assertIn("device-gfx1250", extras)
        self.assertNotIn("device-gfx1250-strict", extras)

    def test_explicit_selection_retains_target_name(self):
        params = self._make_params(
            linux_target_families=["gfx1250-strict"], kpack_split=True
        )
        with mock.patch.dict(os.environ, {"ROCM_SDK_TARGET_FAMILY": "gfx1250-strict"}):
            self.assertEqual(
                params.dist_info.determine_target_family(), "gfx1250-strict"
            )

    def test_architectural_classification_is_independent_of_build_membership(self):
        info = self._make_params(linux_target_families=["gfx125X-all"]).dist_info
        for target in ("gfx1250", "gfx1250-strict"):
            with self.subTest(target=target), mock.patch.object(
                info.subprocess, "check_output", return_value=target + "\n"
            ):
                self.assertEqual(info.discover_current_target_family(), "gfx125X-all")


# ---------------------------------------------------------------------------
# Tests for platform marker helper
# ---------------------------------------------------------------------------


class PlatformMarkerTest(TmpDirTestCase):
    """Tests for get_target_family_platform_marker() in _dist_info.py.

    Called by the rocm setup.py at install time to decide whether a
    device-gfx* Requires-Dist needs a PEP 508 sys_platform marker.
    Returns the marker string for platform-exclusive families, "" for
    cross-platform families or when the per-platform breakdown is
    unknown (single-platform builds).
    """

    def _make_dist_info(
        self,
        *,
        linux_target_families: list[str] | None,
        windows_target_families: list[str] | None,
    ):
        artifact_dir = self.temp_dir / "artifacts"
        artifact_dir.mkdir(exist_ok=True)
        dest_dir = self.temp_dir / "packages"
        dest_dir.mkdir(parents=True, exist_ok=True)
        params = Parameters(
            dest_dir=dest_dir,
            version="0.0.1.test",
            version_suffix="",
            artifacts=ArtifactCatalog(artifact_dir),
            linux_target_families=linux_target_families,
            windows_target_families=windows_target_families,
        )
        return params.dist_info

    def test_markers_in_mixed_platform_config(self):
        """In a realistic multi-arch config with Linux-only, cross-platform,
        and Windows-only targets, each category gets the right marker.
        Mirrors the production case where Linux and Windows ship
        overlapping but unequal target sets.
        """
        dist_info = self._make_dist_info(
            linux_target_families=["gfx942", "gfx1100"],
            windows_target_families=["gfx1100", "gfx1102"],
        )
        # Linux-only target gets a linux marker.
        self.assertEqual(
            dist_info.get_target_family_platform_marker("gfx942"),
            'sys_platform == "linux"',
        )
        # Windows-only target gets a win32 marker.
        self.assertEqual(
            dist_info.get_target_family_platform_marker("gfx1102"),
            'sys_platform == "win32"',
        )
        # Cross-platform target has no marker.
        self.assertEqual(dist_info.get_target_family_platform_marker("gfx1100"), "")

        # Verify xnack-suffixed targets in platform lists are matched by base target.
        xnack_dist_info = self._make_dist_info(
            linux_target_families=["gfx942:xnack+", "gfx1100"],
            windows_target_families=["gfx1100"],
        )
        self.assertEqual(
            xnack_dist_info.get_target_family_platform_marker("gfx942"),
            'sys_platform == "linux"',
        )

    def test_no_marker_when_per_platform_lists_unknown(self):
        """Single-platform builds don't pass the new kwargs; no markers
        are added, so existing (non-multi-arch) sdists are unchanged.
        """
        dist_info = self._make_dist_info(
            linux_target_families=None, windows_target_families=None
        )
        self.assertEqual(dist_info.get_target_family_platform_marker("gfx942"), "")
        self.assertEqual(dist_info.get_target_family_platform_marker("gfx1100"), "")

    def test_no_marker_when_only_one_platform_participates(self):
        """When only one platform's families are declared (the other side
        is skipped in a multi-arch run, or a Linux-only build flows through
        the cross-platform kwargs), markers are not attached: there is no
        cross-platform variant to disambiguate from.
        """
        # Linux declared, Windows not.
        dist_info = self._make_dist_info(
            linux_target_families=["gfx942", "gfx1100"],
            windows_target_families=None,
        )
        self.assertEqual(dist_info.get_target_family_platform_marker("gfx942"), "")
        self.assertEqual(dist_info.get_target_family_platform_marker("gfx1100"), "")
        # Windows declared, Linux not.
        dist_info = self._make_dist_info(
            linux_target_families=None,
            windows_target_families=["gfx1100", "gfx1102"],
        )
        self.assertEqual(dist_info.get_target_family_platform_marker("gfx1100"), "")
        self.assertEqual(dist_info.get_target_family_platform_marker("gfx1102"), "")


# ---------------------------------------------------------------------------
# Tests for per-target device extras builder
# ---------------------------------------------------------------------------


class PerTargetExtrasTest(TmpDirTestCase):
    """Tests for build_per_target_extras() in _dist_info.py.

    The helper produces the device-gfx* and device-all entries for the
    rocm meta sdist's EXTRAS_REQUIRE. Cross-platform-aware: targets
    listed only in LINUX_TARGET_FAMILIES or only in WINDOWS_TARGET_FAMILIES
    get a sys_platform marker so `pip install rocm[device-all]` resolves
    only to wheels actually published for the user's OS.

    All tests run with kpack_split=True to mirror the multi-arch release
    pipeline (the only mode that exhibits the cross-platform divergence).
    In legacy mode the libraries package is also target-specific and the
    helper would additionally emit libraries-{target} extras; that path
    is not exercised here.
    """

    def _make_dist_info(
        self,
        *,
        linux_target_families: list[str] | None,
        windows_target_families: list[str] | None,
    ):
        artifact_dir = self.temp_dir / "artifacts"
        artifact_dir.mkdir(exist_ok=True)
        dest_dir = self.temp_dir / "packages"
        dest_dir.mkdir(parents=True, exist_ok=True)
        params = Parameters(
            dest_dir=dest_dir,
            version="0.0.1.test",
            version_suffix="",
            artifacts=ArtifactCatalog(artifact_dir),
            kpack_split=True,
            linux_target_families=linux_target_families,
            windows_target_families=windows_target_families,
        )
        return params.dist_info

    def test_empty_when_single_target(self):
        """No per-target extras for distributions with one target (legacy)."""
        dist_info = self._make_dist_info(
            linux_target_families=["gfx942"],
            windows_target_families=["gfx942"],
        )
        self.assertEqual(dist_info.build_per_target_extras(), {})

    def test_extras_emitted_for_mixed_platform_config(self):
        """In a realistic multi-arch config, the helper emits one
        device-{target} entry per available target, plus a device-all
        aggregating them. Linux-only and Windows-only targets carry
        sys_platform markers; cross-platform targets do not.
        """
        dist_info = self._make_dist_info(
            linux_target_families=["gfx942", "gfx1100"],
            windows_target_families=["gfx1100", "gfx1102"],
        )
        extras = dist_info.build_per_target_extras()

        # One entry per target plus the aggregate.
        self.assertEqual(
            sorted(extras.keys()),
            sorted(
                [
                    "device-gfx1100",
                    "device-gfx1102",
                    "device-gfx942",
                    "device-all",
                ]
            ),
        )

        # Linux-only target carries the linux marker.
        self.assertTrue(
            extras["device-gfx942"][0].endswith('; sys_platform == "linux"'),
            f"Expected linux marker on Linux-only target, got: "
            f"{extras['device-gfx942'][0]}",
        )
        # Windows-only target carries the win32 marker.
        self.assertTrue(
            extras["device-gfx1102"][0].endswith('; sys_platform == "win32"'),
            f"Expected win32 marker on Windows-only target, got: "
            f"{extras['device-gfx1102'][0]}",
        )
        # Cross-platform target has no marker.
        self.assertNotIn(";", extras["device-gfx1100"][0])
        self.assertNotIn("sys_platform", extras["device-gfx1100"][0])

        # device-all aggregates every per-target requirement verbatim.
        self.assertEqual(
            sorted(extras["device-all"]),
            sorted(
                extras["device-gfx942"]
                + extras["device-gfx1100"]
                + extras["device-gfx1102"]
            ),
        )

        # Verify xnack-suffixed targets produce valid extra names by stripping
        # the suffix (e.g., 'device-gfx942' not 'device-gfx942:xnack+')
        xnack_dist_info = self._make_dist_info(
            linux_target_families=["gfx942:xnack+", "gfx1100"],
            windows_target_families=["gfx1100"],
        )
        xnack_extras = xnack_dist_info.build_per_target_extras()
        self.assertIn("device-gfx942", xnack_extras)
        self.assertNotIn("device-gfx942:xnack+", xnack_extras)
        xnack_req = xnack_extras["device-gfx942"][0]
        self.assertTrue(
            xnack_req.startswith("rocm-sdk-device-gfx942=="),
            f"Expected stripped package name in requirement, got: {xnack_req}",
        )

    def test_no_markers_when_per_platform_lists_unknown(self):
        """Without per-platform kwargs (single-platform builds), no markers
        attach so existing single-platform sdists stay unchanged.
        """
        # Populate two targets via the artifact catalog so the helper
        # actually emits per-target extras.
        artifact_dir = self.temp_dir / "artifacts"
        for t in ("gfx942", "gfx1100"):
            subdir = artifact_dir / f"base_lib_{t}"
            (subdir / "stage").mkdir(parents=True, exist_ok=True)
            (subdir / "artifact_manifest.txt").write_text("stage\n")
        dest_dir = self.temp_dir / "packages"
        dest_dir.mkdir(parents=True, exist_ok=True)
        params = Parameters(
            dest_dir=dest_dir,
            version="0.0.1.test",
            version_suffix="",
            artifacts=ArtifactCatalog(artifact_dir),
            kpack_split=True,
        )
        extras = params.dist_info.build_per_target_extras()
        for extra_name, requires in extras.items():
            for req in requires:
                self.assertNotIn(
                    "sys_platform",
                    req,
                    f"Single-platform build leaked a marker into {extra_name}: {req}",
                )

    def test_requires_dist_pins_version_and_uses_target_in_name(self):
        """Requires-Dist strings start with 'rocm-sdk-device-{target}==<ver>',
        matching the canonical PackageEntry.get_dist_package_require() shape.
        """
        dist_info = self._make_dist_info(
            linux_target_families=["gfx942", "gfx1100"],
            windows_target_families=["gfx1100"],
        )
        extras = dist_info.build_per_target_extras()
        req = extras["device-gfx942"][0]
        self.assertTrue(
            req.startswith("rocm-sdk-device-gfx942==0.0.1.test"),
            f"Unexpected Requires-Dist shape: {req}",
        )


# ---------------------------------------------------------------------------
# Tests for target family provenance, caching, and generic device extra gating
# ---------------------------------------------------------------------------


class TargetFamilyResolutionTest(TmpDirTestCase):
    """Tests for `resolve_target_family`, `determine_target_family`, and
    `build_extras_require` in `_dist_info.py`.

    Covers ROCm/TheRock#10557: when GPU detection fails and
    `ROCM_SDK_TARGET_FAMILY` is unset, a multi-owner distribution must not
    silently emit a generic `device` extra pointing at `DEFAULT_TARGET_FAMILY`
    (even after an earlier `determine_target_family()` call cached the fallback).
    """

    def _make_dist_info(
        self,
        *,
        linux_target_families: list[str] | None = None,
        windows_target_families: list[str] | None = None,
        on_disk_families: list[str] | None = None,
        kpack_split: bool = True,
        version: str = "10.2.0",
    ):
        artifact_dir = self.temp_dir / "artifacts"
        artifact_dir.mkdir(exist_ok=True)
        for tf in on_disk_families or []:
            subdir = artifact_dir / f"base_lib_{tf}"
            (subdir / "stage").mkdir(parents=True, exist_ok=True)
            (subdir / "artifact_manifest.txt").write_text("stage\n")
        dest_dir = self.temp_dir / "packages"
        dest_dir.mkdir(parents=True, exist_ok=True)
        params = Parameters(
            dest_dir=dest_dir,
            version=version,
            version_suffix="",
            artifacts=ArtifactCatalog(artifact_dir),
            kpack_split=kpack_split,
            linux_target_families=linux_target_families,
            windows_target_families=windows_target_families,
        )
        return params.dist_info

    def _clean_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k != "ROCM_SDK_TARGET_FAMILY"}
        if extra:
            env.update(extra)
        return env

    @contextlib.contextmanager
    def _patch_env_and_offload_arch(
        self,
        dist_info,
        *,
        env_extra: dict[str, str] | None = None,
        check_output_return=None,
        check_output_side_effect=None,
    ):
        patch_kwargs = {}
        if check_output_side_effect is not None:
            patch_kwargs["side_effect"] = check_output_side_effect
        elif check_output_return is not None:
            patch_kwargs["return_value"] = check_output_return
        with mock.patch.dict(os.environ, self._clean_env(env_extra), clear=True):
            with mock.patch.object(
                dist_info.subprocess, "check_output", **patch_kwargs
            ) as check_output_mock:
                yield check_output_mock

    def test_detection_failure_uses_default_provenance_and_drops_generic_device_extra(
        self,
    ):
        """Missing/failing/unmatched `offload-arch` falls back with `default`
        provenance, preserves permissive `determine_target_family()`, rejects
        `allow_default=False`, and drops only the generic `device` extra in a
        multi-owner distribution.
        """
        failure_modes = [
            ("not_found", FileNotFoundError("offload-arch")),
            ("nonzero_exit", subprocess.CalledProcessError(1, ["offload-arch"], "")),
            ("empty_output", ""),
            ("unsupported_gpu", "gfx803\n"),
        ]
        for label, behavior in failure_modes:
            with self.subTest(mode=label):
                dist_info = self._make_dist_info(
                    linux_target_families=["gfx1010", "gfx942"],
                    windows_target_families=["gfx1010", "gfx1100"],
                )
                self.assertEqual(dist_info.DEFAULT_TARGET_FAMILY, "gfx1010")
                patch_args = (
                    {"check_output_side_effect": behavior}
                    if isinstance(behavior, Exception)
                    else {"check_output_return": behavior}
                )
                with self._patch_env_and_offload_arch(dist_info, **patch_args):
                    resolution = dist_info.resolve_target_family()
                    self.assertEqual(
                        resolution,
                        dist_info.TargetFamilyResolution(
                            target_family="gfx1010", source="default"
                        ),
                    )
                    # Existing permissive callers continue getting DEFAULT_TARGET_FAMILY.
                    self.assertEqual(dist_info.determine_target_family(), "gfx1010")
                    # Strict resolution still rejects cached default fallback.
                    with self.assertRaises(LookupError):
                        dist_info.determine_target_family(allow_default=False)

                    extras = dist_info.build_extras_require()
                    self.assertNotIn("device", extras)
                    self.assertEqual(
                        extras["libraries"], ["rocm-sdk-libraries==10.2.0"]
                    )
                    self.assertEqual(extras["devel"], ["rocm-sdk-devel==10.2.0"])
                    self.assertEqual(extras["profiler"], ["rocm-profiler==10.2.0"])
                    self.assertEqual(
                        extras["device-gfx1010"],
                        ["rocm-sdk-device-gfx1010==10.2.0"],
                    )
                    self.assertEqual(
                        extras["device-gfx942"],
                        ['rocm-sdk-device-gfx942==10.2.0; sys_platform == "linux"'],
                    )
                    self.assertEqual(
                        extras["device-gfx1100"],
                        ['rocm-sdk-device-gfx1100==10.2.0; sys_platform == "win32"'],
                    )
                    self.assertIn("device-all", extras)

    def test_cached_fallback_still_enforces_provenance_without_redetecting(self):
        """A prior `determine_target_family()` call that cached the fallback
        must not fool subsequent `resolve_target_family()`,
        `determine_target_family(allow_default=False)`, or
        `build_extras_require()` calls, nor re-invoke `offload-arch`.
        """
        dist_info = self._make_dist_info(
            linux_target_families=["gfx1010", "gfx942"],
            windows_target_families=["gfx1010", "gfx1100"],
        )
        with self._patch_env_and_offload_arch(
            dist_info, check_output_side_effect=FileNotFoundError("offload-arch")
        ) as check_output_mock:
            # Simulate an earlier call (e.g. setup.py or runtime caller)
            # warming CACHED_TARGET_FAMILY with the default fallback.
            self.assertEqual(dist_info.determine_target_family(), "gfx1010")
            self.assertEqual(dist_info.CACHED_TARGET_FAMILY, "gfx1010")
            self.assertEqual(check_output_mock.call_count, 1)

            # Cached resolution retains default provenance without re-running offload-arch.
            self.assertEqual(
                dist_info.resolve_target_family(),
                dist_info.TargetFamilyResolution("gfx1010", "default"),
            )
            with self.assertRaises(LookupError):
                dist_info.determine_target_family(allow_default=False)
            extras = dist_info.build_extras_require()
            self.assertNotIn("device", extras)
            self.assertIn("device-gfx942", extras)
            self.assertIn("device-all", extras)
            self.assertEqual(check_output_mock.call_count, 1)

    def test_uncached_strict_failure_does_not_poison_cache(self):
        """A failing `determine_target_family(allow_default=False)` call on a
        cold cache must not populate `CACHED_TARGET_FAMILY` with the fallback.
        """
        dist_info = self._make_dist_info(
            linux_target_families=["gfx1010", "gfx942"],
        )
        with self._patch_env_and_offload_arch(
            dist_info, check_output_side_effect=FileNotFoundError("offload-arch")
        ):
            with self.assertRaises(LookupError):
                dist_info.determine_target_family(allow_default=False)
            self.assertIsNone(dist_info.CACHED_TARGET_FAMILY)

        with mock.patch.dict(
            os.environ,
            self._clean_env({"ROCM_SDK_TARGET_FAMILY": "gfx942"}),
            clear=True,
        ):
            self.assertEqual(
                dist_info.resolve_target_family(),
                dist_info.TargetFamilyResolution("gfx942", "explicit"),
            )
            self.assertEqual(
                dist_info.determine_target_family(allow_default=False), "gfx942"
            )

    def test_explicit_override_keeps_generic_device_extra_including_default_target(
        self,
    ):
        """Setting `ROCM_SDK_TARGET_FAMILY` gives `explicit` provenance and
        keeps the generic `device` extra, even when the explicitly requested
        target equals `DEFAULT_TARGET_FAMILY`.
        """
        for requested, expected_owner in (
            ("gfx942", "gfx942"),
            ("gfx1010", "gfx1010"),
            ("gfx942:xnack+", "gfx942"),
        ):
            with self.subTest(requested=requested):
                dist_info = self._make_dist_info(
                    linux_target_families=["gfx1010", "gfx942"],
                )
                self.assertEqual(dist_info.DEFAULT_TARGET_FAMILY, "gfx1010")
                with self._patch_env_and_offload_arch(
                    dist_info, env_extra={"ROCM_SDK_TARGET_FAMILY": requested}
                ) as check_output_mock:
                    resolution = dist_info.resolve_target_family()
                    self.assertEqual(
                        resolution,
                        dist_info.TargetFamilyResolution(requested, "explicit"),
                    )
                    self.assertEqual(
                        dist_info.determine_target_family(allow_default=False),
                        requested,
                    )
                    extras = dist_info.build_extras_require()
                    self.assertEqual(
                        extras["device"],
                        [f"rocm-sdk-device-{expected_owner}==10.2.0"],
                    )
                    check_output_mock.assert_not_called()

    def test_detected_gpu_keeps_generic_device_extra_including_default_target(self):
        """Successful `offload-arch` discovery gives `detected` provenance and
        keeps the generic `device` extra, even when the detected GPU happens
        to equal `DEFAULT_TARGET_FAMILY`.
        """
        for detected in ("gfx942", "gfx1010"):
            with self.subTest(detected=detected):
                dist_info = self._make_dist_info(
                    linux_target_families=["gfx1010", "gfx942"],
                )
                self.assertEqual(dist_info.DEFAULT_TARGET_FAMILY, "gfx1010")
                with self._patch_env_and_offload_arch(
                    dist_info, check_output_return=f"{detected}\n"
                ) as check_output_mock:
                    resolution = dist_info.resolve_target_family()
                    self.assertEqual(
                        resolution,
                        dist_info.TargetFamilyResolution(detected, "detected"),
                    )
                    self.assertEqual(
                        dist_info.determine_target_family(allow_default=False),
                        detected,
                    )
                    extras = dist_info.build_extras_require()
                    self.assertEqual(
                        extras["device"],
                        [f"rocm-sdk-device-{detected}==10.2.0"],
                    )
                    # Repeated calls hit cache rather than respawning offload-arch.
                    self.assertEqual(check_output_mock.call_count, 1)

    def test_single_owner_dist_retains_generic_device_extra_on_fallback(self):
        """Single-owner distributions emit no per-target extras (`device-all`
        is absent), so the generic `device` extra must be retained even when
        resolution falls back to `DEFAULT_TARGET_FAMILY`.
        """
        cases = [
            ("single_target", ["gfx942"], "gfx942"),
            ("shared_single_owner", ["gfx1250", "gfx1250-strict"], "gfx1250"),
            (
                "xnack_variants_single_owner",
                ["gfx942:xnack+", "gfx942:xnack-"],
                "gfx942",
            ),
        ]
        for label, families, expected_owner in cases:
            with self.subTest(case=label):
                dist_info = self._make_dist_info(linux_target_families=families)
                with self._patch_env_and_offload_arch(
                    dist_info,
                    check_output_side_effect=FileNotFoundError("offload-arch"),
                ):
                    resolution = dist_info.resolve_target_family()
                    self.assertEqual(resolution.source, "default")
                    extras = dist_info.build_extras_require()
                    self.assertEqual(
                        extras["device"],
                        [f"rocm-sdk-device-{expected_owner}==10.2.0"],
                    )
                    self.assertNotIn("device-all", extras)

    def test_multi_owner_with_shared_owner_drops_generic_device_extra_on_fallback(self):
        """When a shared-owner pair coexists with another distinct owner,
        per-target extras exist and fallback drops the generic `device` extra.
        """
        dist_info = self._make_dist_info(
            linux_target_families=["gfx1250", "gfx1250-strict", "gfx942"],
        )
        with self._patch_env_and_offload_arch(
            dist_info, check_output_side_effect=FileNotFoundError("offload-arch")
        ):
            extras = dist_info.build_extras_require()
            self.assertNotIn("device", extras)
            self.assertIn("device-gfx1250", extras)
            self.assertIn("device-gfx942", extras)
            self.assertIn("device-all", extras)

    def test_legacy_multi_family_fallback_keeps_libraries_extra_and_drops_device(self):
        """In legacy (`kpack_split=False`) multi-family mode, fallback drops
        only the generic `device` extra and preserves `libraries`.
        """
        dist_info = self._make_dist_info(
            on_disk_families=["gfx1010", "gfx942"],
            kpack_split=False,
        )
        with self._patch_env_and_offload_arch(
            dist_info, check_output_side_effect=FileNotFoundError("offload-arch")
        ):
            extras = dist_info.build_extras_require()
            self.assertNotIn("device", extras)
            self.assertEqual(
                extras["libraries"], ["rocm-sdk-libraries-gfx1010==10.2.0"]
            )
            self.assertIn("device-all", extras)

    def test_clearing_cached_target_family_invalidates_provenance(self):
        """Resetting `CACHED_TARGET_FAMILY = None` triggers a fresh resolution
        with updated provenance rather than reusing stale cached provenance.
        """
        dist_info = self._make_dist_info(
            linux_target_families=["gfx1010", "gfx942"],
        )
        with self._patch_env_and_offload_arch(
            dist_info, check_output_side_effect=FileNotFoundError("offload-arch")
        ):
            self.assertEqual(
                dist_info.resolve_target_family(),
                dist_info.TargetFamilyResolution("gfx1010", "default"),
            )

        dist_info.CACHED_TARGET_FAMILY = None
        with mock.patch.dict(
            os.environ,
            self._clean_env({"ROCM_SDK_TARGET_FAMILY": "gfx1010"}),
            clear=True,
        ):
            self.assertEqual(
                dist_info.resolve_target_family(),
                dist_info.TargetFamilyResolution("gfx1010", "explicit"),
            )
            self.assertEqual(
                dist_info.build_extras_require()["device"],
                ["rocm-sdk-device-gfx1010==10.2.0"],
            )

    def test_manual_cached_target_family_override_does_not_bypass_strict_check(self):
        """Manually setting `CACHED_TARGET_FAMILY` keeps permissive
        `determine_target_family()` working, while strict resolution still
        requires verified explicit/detected provenance.
        """
        dist_info = self._make_dist_info(
            linux_target_families=["gfx1010", "gfx942"],
        )
        dist_info.CACHED_TARGET_FAMILY = "gfx942"
        with self._patch_env_and_offload_arch(
            dist_info, check_output_side_effect=FileNotFoundError("offload-arch")
        ):
            self.assertEqual(dist_info.determine_target_family(), "gfx942")
            with self.assertRaises(LookupError):
                dist_info.determine_target_family(allow_default=False)

    def test_invalid_explicit_target_still_raises_value_error(self):
        """Explicitly requesting an unavailable target raises `ValueError`
        without falling back or caching.
        """
        dist_info = self._make_dist_info(
            linux_target_families=["gfx1010", "gfx942"],
        )
        for bad_target in ("gfx9999", ""):
            with self.subTest(bad_target=bad_target):
                with mock.patch.dict(
                    os.environ,
                    self._clean_env({"ROCM_SDK_TARGET_FAMILY": bad_target}),
                    clear=True,
                ):
                    with self.assertRaises(ValueError):
                        dist_info.resolve_target_family()
                    self.assertIsNone(dist_info.CACHED_TARGET_FAMILY)


class RocmMetaSetupMetadataTest(TmpDirTestCase):
    """End-to-end setuptools metadata tests for `templates/rocm/setup.py`.

    Populates a real `rocm` meta package staging tree, runs setuptools
    (`egg_info`, `bdist_wheel`, and `sdist`), and inspects the serialized
    `Provides-Extra` and `Requires-Dist` headers in `PKG-INFO` / `METADATA`.
    """

    def _populate_meta(
        self,
        *,
        linux_target_families: list[str] | None = None,
        windows_target_families: list[str] | None = None,
        on_disk_families: list[str] | None = None,
        kpack_split: bool = True,
        version: str = "10.2.0",
        target_family: str | None = None,
        restrict_families: bool = False,
    ) -> PopulatedDistPackage:
        artifact_dir = self.temp_dir / "artifacts"
        artifact_dir.mkdir(exist_ok=True)
        for tf in on_disk_families or []:
            subdir = artifact_dir / f"base_lib_{tf}"
            (subdir / "stage").mkdir(parents=True, exist_ok=True)
            (subdir / "artifact_manifest.txt").write_text("stage\n")
        dest_dir = self.temp_dir / "packages"
        dest_dir.mkdir(parents=True, exist_ok=True)
        params = Parameters(
            dest_dir=dest_dir,
            version=version,
            version_suffix="",
            artifacts=ArtifactCatalog(artifact_dir),
            kpack_split=kpack_split,
            linux_target_families=linux_target_families,
            windows_target_families=windows_target_families,
        )
        return PopulatedDistPackage(
            params,
            logical_name="meta",
            target_family=target_family,
            restrict_families=restrict_families,
        )

    def _run_setup(
        self,
        meta: PopulatedDistPackage,
        setup_args: list[str],
        *,
        target_env: str | None = None,
        offload_arch_mode: str | None = None,
        offload_arch_output: str = "",
    ) -> subprocess.CompletedProcess[str]:
        env = {k: v for k, v in os.environ.items() if k != "ROCM_SDK_TARGET_FAMILY"}
        if target_env is not None:
            env["ROCM_SDK_TARGET_FAMILY"] = target_env

        if offload_arch_mode is None:
            cmd = [sys.executable, "setup.py", *setup_args]
        else:
            # Intercept only `offload-arch` subprocesses so setuptools' own
            # setup.py execution is tested identically across Linux/Windows
            # hosts regardless of whether offload-arch is installed locally.
            runner = (
                "import runpy, subprocess, sys\n"
                "mode = sys.argv[1]\n"
                "output = sys.argv[2]\n"
                "orig_check_output = subprocess.check_output\n"
                "def fake_check_output(cmd, *args, **kwargs):\n"
                "    if cmd == ['offload-arch']:\n"
                "        if mode == 'missing':\n"
                "            raise FileNotFoundError('offload-arch')\n"
                "        if mode == 'error':\n"
                "            raise subprocess.CalledProcessError(1, cmd, output)\n"
                "        if mode == 'output':\n"
                "            return output\n"
                "    return orig_check_output(cmd, *args, **kwargs)\n"
                "subprocess.check_output = fake_check_output\n"
                "sys.argv = ['setup.py'] + sys.argv[3:]\n"
                "runpy.run_path('setup.py', run_name='__main__')\n"
            )
            cmd = [
                sys.executable,
                "-c",
                runner,
                offload_arch_mode,
                offload_arch_output,
                *setup_args,
            ]

        return subprocess.run(
            cmd,
            cwd=meta.path,
            env=env,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def _parse_metadata(self, metadata_text: str) -> tuple[list[str], list[str]]:
        msg = email.message_from_string(metadata_text)
        provides_extra = msg.get_all("Provides-Extra") or []
        requires_dist = msg.get_all("Requires-Dist") or []
        return provides_extra, requires_dist

    def _device_extra_requires(self, requires_dist: list[str]) -> list[str]:
        return [
            req
            for req in requires_dist
            if 'extra == "device"' in req or "extra == 'device'" in req
        ]

    def test_egg_info_and_wheel_omit_generic_device_extra_when_gpu_undetected(self):
        """Multi-owner kpack-split sdist omits `Provides-Extra: device` and its
        `Requires-Dist` in both `PKG-INFO` and wheel `METADATA` when
        `offload-arch` is missing, while keeping per-target and `device-all`
        extras and platform markers intact.
        """
        meta = self._populate_meta(
            linux_target_families=["gfx1010", "gfx942"],
            windows_target_families=["gfx1010", "gfx1100"],
        )
        result = self._run_setup(meta, ["egg_info"], offload_arch_mode="missing")
        self.assertIn("Omitting generic 'device' extra", result.stdout)

        pkg_info = (meta.path / "src" / "rocm.egg-info" / "PKG-INFO").read_text()
        extras, requires = self._parse_metadata(pkg_info)

        self.assertNotIn("device", extras)
        self.assertEqual(self._device_extra_requires(requires), [])
        self.assertIn("rocm-sdk-core==10.2.0", requires)
        for expected_extra in (
            "libraries",
            "devel",
            "profiler",
            "device-gfx1010",
            "device-gfx1100",
            "device-gfx942",
            "device-all",
        ):
            self.assertIn(expected_extra, extras)
        self.assertTrue(
            any(
                req.startswith("rocm-sdk-device-gfx942==10.2.0;")
                and 'sys_platform == "linux"' in req
                and 'extra == "device-gfx942"' in req
                for req in requires
            ),
            f"Expected linux-marked device-gfx942 requirement in {requires}",
        )
        self.assertTrue(
            any(
                req.startswith("rocm-sdk-device-gfx1100==10.2.0;")
                and 'sys_platform == "win32"' in req
                and 'extra == "device-gfx1100"' in req
                for req in requires
            ),
            f"Expected win32-marked device-gfx1100 requirement in {requires}",
        )

        # Verify built wheel METADATA matches (this is what pip inspects when
        # resolving `pip install "rocm[device]"` from the sdist).
        if importlib.util.find_spec("wheel") is not None:
            wheel_dir = self.temp_dir / "wheels"
            wheel_dir.mkdir()
            self._run_setup(
                meta,
                ["bdist_wheel", "-d", str(wheel_dir)],
                offload_arch_mode="missing",
            )
            wheel_path = next(wheel_dir.glob("rocm-10.2.0-*.whl"))
            with zipfile.ZipFile(wheel_path) as zf:
                metadata_name = next(
                    n for n in zf.namelist() if n.endswith(".dist-info/METADATA")
                )
                whl_extras, whl_requires = self._parse_metadata(
                    zf.read(metadata_name).decode()
                )
            self.assertNotIn("device", whl_extras)
            self.assertEqual(self._device_extra_requires(whl_requires), [])
            self.assertIn("device-gfx942", whl_extras)
            self.assertIn("device-all", whl_extras)

    def test_sdist_pkg_info_omits_generic_device_extra_without_gpu(self):
        """Building the `rocm` sdist on a GPU-less host succeeds and omits the
        generic `device` extra from the archived `PKG-INFO`.
        """
        meta = self._populate_meta(
            linux_target_families=["gfx1010", "gfx942"],
            windows_target_families=["gfx1010", "gfx1100"],
        )
        sdist_dir = self.temp_dir / "sdist"
        sdist_dir.mkdir()
        self._run_setup(
            meta,
            ["sdist", "-d", str(sdist_dir)],
            offload_arch_mode="missing",
        )
        sdist_path = next(sdist_dir.glob("rocm-10.2.0.tar.gz"))
        with tarfile.open(sdist_path, "r:gz") as tf:
            pkg_info_member = tf.getmember("rocm-10.2.0/PKG-INFO")
            pkg_info = tf.extractfile(pkg_info_member).read().decode()
        extras, requires = self._parse_metadata(pkg_info)
        self.assertNotIn("device", extras)
        self.assertEqual(self._device_extra_requires(requires), [])
        self.assertIn("device-gfx942", extras)
        self.assertIn("device-all", extras)

    def test_egg_info_includes_generic_device_extra_with_explicit_env_var(self):
        """Explicit `ROCM_SDK_TARGET_FAMILY` emits `Provides-Extra: device`
        and the requested `Requires-Dist` (both for non-default and default
        targets).
        """
        for requested in ("gfx942", "gfx1010"):
            with self.subTest(requested=requested):
                meta = self._populate_meta(
                    linux_target_families=["gfx1010", "gfx942"],
                    windows_target_families=["gfx1010", "gfx1100"],
                )
                self._run_setup(meta, ["egg_info"], target_env=requested)
                pkg_info = (
                    meta.path / "src" / "rocm.egg-info" / "PKG-INFO"
                ).read_text()
                extras, requires = self._parse_metadata(pkg_info)
                self.assertIn("device", extras)
                self.assertEqual(
                    self._device_extra_requires(requires),
                    [f'rocm-sdk-device-{requested}==10.2.0; extra == "device"'],
                )

    def test_egg_info_includes_generic_device_extra_when_offload_arch_detects_gpu(
        self,
    ):
        """Genuine `offload-arch` GPU detection emits `Provides-Extra: device`
        for the detected target (including when it matches default).
        """
        for detected in ("gfx942", "gfx1010"):
            with self.subTest(detected=detected):
                meta = self._populate_meta(
                    linux_target_families=["gfx1010", "gfx942"],
                    windows_target_families=["gfx1010", "gfx1100"],
                )
                self._run_setup(
                    meta,
                    ["egg_info"],
                    offload_arch_mode="output",
                    offload_arch_output=f"{detected}\n",
                )
                pkg_info = (
                    meta.path / "src" / "rocm.egg-info" / "PKG-INFO"
                ).read_text()
                extras, requires = self._parse_metadata(pkg_info)
                self.assertIn("device", extras)
                self.assertEqual(
                    self._device_extra_requires(requires),
                    [f'rocm-sdk-device-{detected}==10.2.0; extra == "device"'],
                )

    def test_egg_info_omits_generic_device_extra_when_offload_arch_fails_or_mismatches(
        self,
    ):
        """Non-zero `offload-arch` exit or an unsupported detected GPU drops
        the generic `device` extra.
        """
        for mode, output in (("error", "no gpu"), ("output", "gfx803\n")):
            with self.subTest(mode=mode, output=output):
                meta = self._populate_meta(
                    linux_target_families=["gfx1010", "gfx942"],
                )
                self._run_setup(
                    meta,
                    ["egg_info"],
                    offload_arch_mode=mode,
                    offload_arch_output=output,
                )
                pkg_info = (
                    meta.path / "src" / "rocm.egg-info" / "PKG-INFO"
                ).read_text()
                extras, requires = self._parse_metadata(pkg_info)
                self.assertNotIn("device", extras)
                self.assertEqual(self._device_extra_requires(requires), [])

    def test_egg_info_retains_generic_device_extra_for_single_owner_dist(self):
        """Single-owner distributions (single target or shared-owner targets)
        have no per-target alternatives and retain `Provides-Extra: device`
        even when `offload-arch` is missing.
        """
        for label, families, expected_owner in (
            ("single_target", ["gfx942"], "gfx942"),
            ("shared_single_owner", ["gfx1250", "gfx1250-strict"], "gfx1250"),
        ):
            with self.subTest(case=label):
                meta = self._populate_meta(linux_target_families=families)
                self._run_setup(meta, ["egg_info"], offload_arch_mode="missing")
                pkg_info = (
                    meta.path / "src" / "rocm.egg-info" / "PKG-INFO"
                ).read_text()
                extras, requires = self._parse_metadata(pkg_info)
                self.assertIn("device", extras)
                self.assertNotIn("device-all", extras)
                self.assertEqual(
                    self._device_extra_requires(requires),
                    [f'rocm-sdk-device-{expected_owner}==10.2.0; extra == "device"'],
                )

        # Legacy multi-arch per-family sdist (`restrict_families=True`) also
        # has a single owner and must retain both `libraries` and `device`.
        with self.subTest(case="legacy_restrict_families"):
            meta = self._populate_meta(
                on_disk_families=["gfx120X-all", "gfx94X-dcgpu"],
                kpack_split=False,
                target_family="gfx94X-dcgpu",
                restrict_families=True,
            )
            self._run_setup(meta, ["egg_info"], offload_arch_mode="missing")
            pkg_info = (meta.path / "src" / "rocm.egg-info" / "PKG-INFO").read_text()
            extras, requires = self._parse_metadata(pkg_info)
            self.assertIn("device", extras)
            self.assertIn("libraries", extras)
            self.assertNotIn("device-all", extras)
            self.assertEqual(
                self._device_extra_requires(requires),
                ['rocm-sdk-device-gfx94X-dcgpu==10.2.0; extra == "device"'],
            )
            self.assertIn(
                'rocm-sdk-libraries-gfx94X-dcgpu==10.2.0; extra == "libraries"',
                requires,
            )


# ---------------------------------------------------------------------------
# rocm-profiler wheel allowlist. Includes the AIPROFSYST-669 regression,
# where libprofiler-hub.so* was silently dropped.
# ---------------------------------------------------------------------------


class ProfilerWheelIncludesTest(TmpDirTestCase):
    """PROFILER_WHEEL_INCLUDES is a targeted allowlist.

    profiler-hub is a runtime .so dependency of rocprofiler-systems
    (NEEDED libprofiler-hub.so.0). The allowlist once omitted it, so it was
    silently dropped from the rocm-profiler wheel. bin/rocprof-sys-* likewise
    does not match bin/rocsys, so that binary must be listed on its own.
    """

    def _add_artifact(
        self,
        artifact_dir: Path,
        name: str,
        component: str,
        target_family: str,
        files: dict[str, str],
    ):
        subdir = artifact_dir / f"{name}_{component}_{target_family}"
        stage = subdir / "stage"
        for relpath, content in files.items():
            f = stage / relpath
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(content)
        (subdir / "artifact_manifest.txt").write_text("stage\n")

    def _make_params(self, artifact_dir: Path) -> Parameters:
        dest_dir = self.temp_dir / "packages"
        dest_dir.mkdir(parents=True, exist_ok=True)
        return Parameters(
            dest_dir=dest_dir,
            version="0.0.1.test",
            version_suffix="",
            artifacts=ArtifactCatalog(artifact_dir),
        )

    def test_profiler_wheel_includes_allowlisted_files(self):
        """Allowlisted profiler libraries and binaries are copied into the wheel.

        libprofiler-hub.so* arrives from its own artifact and must be selected
        the same way as librocprof-sys*. bin/rocsys must be selected too:
        bin/rocprof-sys-* does not match that name. Each tool's LICENSE.md
        arrives from its doc artifact.
        """
        from build_python_packages import (
            PROFILER_WHEEL_INCLUDES,
            profiler_artifact_filter,
        )

        artifact_dir = self.temp_dir / "artifacts"
        self._add_artifact(
            artifact_dir,
            "rocprofiler-systems",
            "lib",
            "generic",
            {
                "lib/librocprof-sys.so.1": "rocprof-sys runtime",
            },
        )
        self._add_artifact(
            artifact_dir,
            "rocprofiler-systems",
            "run",
            "generic",
            {
                "bin/rocsys": "unified cli",
                "bin/rocprof-sys-run": "existing cli",
            },
        )
        self._add_artifact(
            artifact_dir,
            "profiler-hub",
            "lib",
            "generic",
            {
                "lib/libprofiler-hub.so.0": "profiler-hub runtime dependency",
            },
        )
        for name in ["rocprofiler-compute", "rocprofiler-systems"]:
            self._add_artifact(
                artifact_dir,
                name,
                "doc",
                "generic",
                {f"share/doc/{name}/LICENSE.md": f"{name} license"},
            )

        params = self._make_params(artifact_dir)
        profiler_artifacts = params.filter_artifacts(
            profiler_artifact_filter,
            includes=PROFILER_WHEEL_INCLUDES,
        )
        profiler = PopulatedDistPackage(params, logical_name="profiler")
        profiler.populate_runtime_files(profiler_artifacts)

        self.assertTrue(
            profiler.files.has("lib/libprofiler-hub.so.0"),
            "libprofiler-hub.so.0 was dropped from the profiler wheel "
            "(AIPROFSYST-669 regression)",
        )
        self.assertTrue(profiler.files.has("lib/librocprof-sys.so.1"))
        self.assertTrue(
            profiler.files.has("bin/rocsys"),
            "bin/rocsys was dropped from the profiler wheel",
        )
        self.assertTrue(profiler.files.has("bin/rocprof-sys-run"))
        self.assertTrue(profiler.files.has("share/doc/rocprofiler-compute/LICENSE.md"))
        self.assertTrue(profiler.files.has("share/doc/rocprofiler-systems/LICENSE.md"))

    def test_profiler_wheel_excludes_unrelated_files(self):
        """The allowlist is not a bare lib/** or bin/** catch-all.

        An unrelated library or binary must not enter the profiler wheel,
        including once the profiler-hub library arrives via its own artifact.
        """
        from build_python_packages import (
            PROFILER_WHEEL_INCLUDES,
            profiler_artifact_filter,
        )

        artifact_dir = self.temp_dir / "artifacts"
        self._add_artifact(
            artifact_dir,
            "profiler-hub",
            "lib",
            "generic",
            {
                "lib/libprofiler-hub.so.0": "profiler-hub runtime dependency",
                "lib/libunrelated-dependency.so.1": "should not be selected",
            },
        )
        self._add_artifact(
            artifact_dir,
            "rocprofiler-systems",
            "run",
            "generic",
            {
                "bin/not-a-profiler-tool": "should not be selected",
            },
        )

        params = self._make_params(artifact_dir)
        profiler_artifacts = params.filter_artifacts(
            profiler_artifact_filter,
            includes=PROFILER_WHEEL_INCLUDES,
        )
        profiler = PopulatedDistPackage(params, logical_name="profiler")
        profiler.populate_runtime_files(profiler_artifacts)

        self.assertTrue(profiler.files.has("lib/libprofiler-hub.so.0"))
        self.assertFalse(profiler.files.has("lib/libunrelated-dependency.so.1"))
        self.assertFalse(profiler.files.has("bin/not-a-profiler-tool"))


class EnsureProfilerLibrarySymlinksTest(unittest.TestCase):
    """Unit tests for ensure_profiler_library_symlinks() in isolation - no
    real ELF binaries or ArtifactCatalog machinery needed, since it only
    walks profiler.platform_dir / "lib" by filename pattern.
    """

    def setUp(self):
        self.temp_context = tempfile.TemporaryDirectory()
        self.platform_dir = Path(self.temp_context.name)
        self.lib_dir = self.platform_dir / "lib"
        self.lib_dir.mkdir(parents=True)

    def tearDown(self):
        self.temp_context.cleanup()

    def _fake_profiler(self):
        import types

        return types.SimpleNamespace(platform_dir=self.platform_dir)

    def test_creates_unversioned_symlink_for_libprofiler_hub(self):
        from build_python_packages import ensure_profiler_library_symlinks

        (self.lib_dir / "libprofiler-hub.so.0").write_text("fake soname file")

        ensure_profiler_library_symlinks(self._fake_profiler())

        link = self.lib_dir / "libprofiler-hub.so"
        self.assertTrue(link.is_symlink())
        self.assertEqual(os.readlink(link), "libprofiler-hub.so.0")

    def test_still_creates_unversioned_symlink_for_librocprof_sys(self):
        """Regression guard: extending the glob to cover libprofiler-hub must
        not break the existing librocprof-sys* symlink behavior.
        """
        from build_python_packages import ensure_profiler_library_symlinks

        (self.lib_dir / "librocprof-sys.so.1").write_text("fake soname file")

        ensure_profiler_library_symlinks(self._fake_profiler())

        link = self.lib_dir / "librocprof-sys.so"
        self.assertTrue(link.is_symlink())
        self.assertEqual(os.readlink(link), "librocprof-sys.so.1")

    def test_does_not_overwrite_existing_symlink(self):
        """A prior run (or another mechanism) may have already created the
        unversioned symlink - don't clobber it, even if it happens to point
        at a different (but real) target than we'd have picked.
        """
        from build_python_packages import ensure_profiler_library_symlinks

        (self.lib_dir / "libprofiler-hub.so.0").write_text("fake soname file")
        (self.lib_dir / "libprofiler-hub.so.99").write_text("a different target")
        (self.lib_dir / "libprofiler-hub.so").symlink_to("libprofiler-hub.so.99")

        ensure_profiler_library_symlinks(self._fake_profiler())

        link = self.lib_dir / "libprofiler-hub.so"
        self.assertEqual(os.readlink(link), "libprofiler-hub.so.99")


class MarkAmdsmiRocmSdkCoreTest(TmpDirTestCase):
    def _write_wrapper(self, text: str) -> Path:
        return self.write_file("share/amd_smi/amdsmi/amdsmi_wrapper.py", text)

    def test_flag_is_set(self):
        wrapper = self._write_wrapper("x = 1\n_AMDSMI_ROCM_SDK_CORE = False\n")
        mark_amdsmi_rocm_sdk_core(self.temp_dir)
        self.assertEqual(wrapper.read_text(), "x = 1\n_AMDSMI_ROCM_SDK_CORE = True\n")

    def test_wrapper_without_flag_is_unchanged(self):
        wrapper = self._write_wrapper("x = 1\n")
        mark_amdsmi_rocm_sdk_core(self.temp_dir)
        self.assertEqual(wrapper.read_text(), "x = 1\n")

    def test_missing_module_is_ignored(self):
        mark_amdsmi_rocm_sdk_core(self.temp_dir)

    def test_duplicate_flag_fails(self):
        self._write_wrapper(
            "_AMDSMI_ROCM_SDK_CORE = False\n_AMDSMI_ROCM_SDK_CORE = False\n"
        )
        with self.assertRaises(RuntimeError):
            mark_amdsmi_rocm_sdk_core(self.temp_dir)

    def test_changed_flag_line_fails(self):
        self._write_wrapper("_AMDSMI_ROCM_SDK_CORE: bool = False\n")
        with self.assertRaises(RuntimeError):
            mark_amdsmi_rocm_sdk_core(self.temp_dir)


# ---------------------------------------------------------------------------
# Tests for materialize permission handling
# ---------------------------------------------------------------------------


def _scandir_entry(path: Path) -> os.DirEntry:
    with os.scandir(path.parent) as it:
        for entry in it:
            if entry.name == path.name:
                return entry
    raise FileNotFoundError(path)


class MaterializeReadOnlySourceTest(TmpDirTestCase):
    """Regression test for materializing a read-only upstream file.

    shutil.copy2 preserves the source mode bits, so a read-only source (e.g.
    LLVM's OMPD gdb module, or any file owned by another user in a shared
    build tree) was copied read-only. The subsequent patchelf pass then could
    not open the file for writing. _populate_file must restore the owner-write
    bit on the materialized file regardless of the source permissions.
    """

    def test_readonly_source_becomes_owner_writable(self):
        # Build a package instance without running __init__ (which needs a full
        # dist_info catalog); _populate_file only touches self.files.
        pkg = PopulatedDistPackage.__new__(PopulatedDistPackage)
        pkg.files = PopulatedFiles()

        # Use a .txt source so get_file_type() returns "text" and the ELF
        # rpath path (patchelf) is skipped — we only exercise the copy+chmod.
        src = self.write_file("readonly.txt", "payload")
        # Owner read-only (no write bit); this is the exact condition the fix
        # handles. 0o400 rather than 0o444 keeps the temp file non-world-readable.
        os.chmod(src, 0o400)

        dest_path = self.temp_dir / "dest" / "readonly.txt"
        pkg._populate_file(
            "readonly.txt",
            dest_path,
            _scandir_entry(src),
            resolve_src=False,
        )

        mode = stat.S_IMODE(os.stat(dest_path).st_mode)
        self.assertEqual(dest_path.read_text(), "payload")
        self.assertTrue(
            mode & stat.S_IWUSR,
            f"expected owner-write bit to be set, got mode {oct(mode)}",
        )


if __name__ == "__main__":
    unittest.main()
