#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for ``build_package.py`` using API-driven fixtures and real outputs.

Tests stage artifact trees by walking ``package.json`` via ``get_package_info()`` and
the same ``{Artifact}_{Component}_{suffix}`` layout consumed by
``filter_components_fromartifactory``. Config is built via ``create_package_config()``.
DEB generation runs through real ``create_versioned_deb_package()``; RPM generation
runs through real ``create_versioned_rpm_package()``; only ``package_with_dpkg_build`` /
``package_with_rpmbuild`` and ``move_packages_to_destination`` are mocked.

Run::

    python3.12 build_tools/packaging/linux/tests/build_package_test.py -v

Requires Python 3.10+ (``packaging_utils`` type syntax).
"""

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

THIS_SCRIPT_DIR = Path(__file__).resolve().parent
LINUX_DIR = THIS_SCRIPT_DIR.parent
BUILD_TOOLS_DIR = LINUX_DIR.parent.parent

# Test fixture defaults (avoid unexplained literals in assertions and helpers).
TEST_ROCM_VERSION = "7.1.0"
TEST_VERSION_SUFFIX = "daily"
TEST_INSTALL_PREFIX = "/opt/rocm/core"
TEST_GFX_TARGET = "gfx1100"
TEST_GFX_TARGET_ALT = "gfx942"
TEST_PKG_TYPE_DEB = "deb"
TEST_PKG_TYPE_RPM = "rpm"
TEST_BUILD_ARCH = "x86_64"
EMPTY_GFX_ARCH = ""

PKG_FFT = "amdrocm-fft"
PKG_CORE_SDK = "amdrocm-core-sdk"
PKG_DEVELOPER_TOOLS = "amdrocm-developer-tools"
PKG_RUNTIME = "amdrocm-runtime"
PKG_DEBUGGER = "amdrocm-debugger"
PKG_CK = "amdrocm-ck"
PKG_LLVM = "amdrocm-llvm"
PKG_MATH_COMMON = "amdrocm-math-common"

FFT_HOST_PACKAGE = "amdrocm-fft-host7.1"
FFT_DEVICE_PACKAGE = "amdrocm-fft7.1-gfx1100"
FFT_META_PACKAGE = "amdrocm-fft7.1"
CORE_SDK_DEVICE_PACKAGE = "amdrocm-core-sdk7.1-gfx1100"
DEVELOPER_TOOLS_PACKAGE = "amdrocm-developer-tools7.1"

STAGING_PAYLOAD_NAME = "libdummy.so"
STAGING_PAYLOAD_BYTES = b"\x00"


def _setup_import_path() -> None:
    """Add packaging paths so modules resolve from any working directory."""
    for path in (BUILD_TOOLS_DIR, LINUX_DIR):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def _load_module(name: str, path: Path) -> types.ModuleType:
    """Load a packaging script by path for unit tests, not CLI execution.

    Uses ``importlib`` so ``build_package`` / ``deb_package`` / ``rpm_package``
    resolve from ``LINUX_DIR`` regardless of cwd, without invoking each script's
    ``main()`` or ``if __name__ == \"__main__\"`` entry point.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name!r} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_setup_import_path()
build_package = _load_module("build_package", LINUX_DIR / "build_package.py")
deb_package = _load_module("deb_package", LINUX_DIR / "deb_package.py")
rpm_package = _load_module("rpm_package", LINUX_DIR / "rpm_package.py")

# packaging_utils depends on sys.path setup above.
from packaging_utils import (  # noqa: E402
    GFX_HOST,
    GFX_META,
    PackageConfig,
    filter_components_fromartifactory,
    filter_dependencies_by_artifacts,
    get_package_info,
    has_artifact_for_arch,
    is_gfxarch_package,
    is_key_defined,
    update_package_name,
    version_to_str,
    PackageCollisionError,
    validate_package_roots,
    expand_kpack_meta_dependencies,
    process_versioned_dependencies,
)


class BuildPackageTestCase(unittest.TestCase):
    """Base test case with a per-test temporary directory."""

    def setUp(self) -> None:
        self._temp_context = tempfile.TemporaryDirectory()
        self.temp_dir = Path(self._temp_context.name)

    def tearDown(self) -> None:
        self._temp_context.cleanup()

    def artifacts_dir(self) -> Path:
        """Return the artifact root under the temp directory."""
        artifacts = self.temp_dir / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        return artifacts


def _args(tmp: Path, **overrides: object) -> Namespace:
    """Build an ``argparse.Namespace`` mirroring ``build_package.py`` CLI flags."""
    artifacts = tmp / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    defaults: dict[str, object] = {
        "artifacts_dir": artifacts,
        "dest_dir": tmp / "output",
        "target": [TEST_GFX_TARGET, TEST_GFX_TARGET_ALT],
        "pkg_type": TEST_PKG_TYPE_DEB,
        "rocm_version": TEST_ROCM_VERSION,
        "version_suffix": TEST_VERSION_SUFFIX,
        "install_prefix": TEST_INSTALL_PREFIX,
        "runpath_pkg": False,
        "pkg_names": None,
        "clean_build": False,
        "build_variant": "",
        "deb_compression": "xz",
        "arch": None,
    }
    defaults.update(overrides)
    return Namespace(**defaults)


def _metadata_field(metadata_text: str, field: str) -> str:
    """Return the value of a DEB control or RPM spec field (e.g. ``Package`` / ``Name``)."""
    prefix = f"{field}:"
    for line in metadata_text.splitlines():
        if line.startswith(prefix):
            return line.split(":", 1)[1].strip()
    raise AssertionError(
        f"Field {field!r} not found in metadata file:\n{metadata_text}"
    )


def _control_field(control_text: str, field: str) -> str:
    """Return the value of a ``debian/control`` field (e.g. ``Package``)."""
    return _metadata_field(control_text, field)


def _spec_field(spec_text: str, field: str) -> str:
    """Return the value of an RPM ``specfile`` field (e.g. ``Name``)."""
    return _metadata_field(spec_text, field)


def _artifact_suffix_for_staging(
    pkg_info: dict[str, object],
    artifact: dict[str, object],
    gfx_arch: str,
    *,
    artifacts_dir: Path,
) -> str | None:
    """Compute artifact directory suffix using packaging naming rules.

    Duplicates suffix routing from ``filter_components_fromartifactory`` so staged
    trees use ``{Artifact}_{Component}_{suffix}`` paths production expects. If that
    function's kpack/gfxarch rules change, update this helper in the same change;
    otherwise tests may stage the wrong layout and still pass (false positive).
    ``ArtifactStagingTest`` catches gross mismatches but not every routing edge case.
    """
    if gfx_arch == GFX_META:
        return None
    if gfx_arch == GFX_HOST:
        dir_suffix = "generic"
    elif is_gfxarch_package(pkg_info, artifacts_dir):
        dir_suffix = gfx_arch
    elif is_key_defined(pkg_info, "Gfxarch"):
        # Staging device trees before gfx dirs exist: Gfxarch metadata still
        # implies arch-specific suffixes once kpack splits are in play.
        dir_suffix = gfx_arch
    else:
        dir_suffix = "generic"

    if "Artifact_Gfxarch" in artifact:
        is_artifact_gfx = str(artifact["Artifact_Gfxarch"]).lower() == "true"
        if gfx_arch not in (GFX_HOST, GFX_META) and not is_artifact_gfx:
            return None
        return gfx_arch if is_artifact_gfx else "generic"
    return dir_suffix


def _stage_package_artifacts(
    pkg_name: str,
    artifacts_dir: Path,
    gfx_arch: str,
    *,
    payload_name: str = STAGING_PAYLOAD_NAME,
    dir_suffix_override: str | None = None,
) -> list[Path]:
    """Stage artifacts from ``package.json`` and return their manifest stage roots.

    ``dir_suffix_override``, when given, replaces the computed directory suffix
    (e.g. stage under ``..._gfx942:xnack+`` while still resolving dependencies
    for plain ``gfx_arch="gfx942"``) - used to reproduce components that are
    only ever built with an xnack-suffixed artifact directory.
    """
    pkg_info = get_package_info(pkg_name)
    if gfx_arch == GFX_META:
        return []

    created: list[Path] = []
    artifactory = pkg_info.get("Artifactory", [])
    if not isinstance(artifactory, list):
        return created

    for artifact in artifactory:
        if not isinstance(artifact, dict):
            continue
        suffix = _artifact_suffix_for_staging(
            pkg_info,
            artifact,
            gfx_arch,
            artifacts_dir=artifacts_dir,
        )
        if suffix is None:
            continue
        if dir_suffix_override is not None:
            suffix = dir_suffix_override

        prefix = artifact["Artifact"]
        subdirs = artifact.get("Artifact_Subdir", [])
        if not isinstance(subdirs, list):
            continue

        for subdir in subdirs:
            if not isinstance(subdir, dict):
                continue
            subdir_name = subdir["Name"]
            components = subdir.get("Components", [])
            if not isinstance(components, list):
                continue

            for component in components:
                artifact_dir = artifacts_dir / f"{prefix}_{component}_{suffix}"
                dir_path = f"{subdir_name}/{component}"
                payload = artifact_dir / dir_path / payload_name
                payload.parent.mkdir(parents=True, exist_ok=True)
                payload.write_bytes(STAGING_PAYLOAD_BYTES)
                manifest = artifact_dir / "artifact_manifest.txt"
                # Append to manifest: multiple subdirs may write to the same artifact dir
                # within a single _stage_package_artifacts() call. This is safe because:
                # 1. Each test gets an isolated temp directory (BuildPackageTestCase.setUp)
                # 2. Tests run sequentially (standard unittest behavior)
                # 3. Appends within one call are single-threaded
                with manifest.open("a", encoding="utf-8") as f:
                    f.write(f"{dir_path}\n")
                if not manifest.exists():
                    raise RuntimeError(f"Failed to write artifact manifest: {manifest}")
                created.append(artifact_dir / subdir_name / component)
    return created


def _kpack_config(tmp: Path, **overrides: object) -> PackageConfig:
    """Build kpack ``PackageConfig`` via ``create_package_config`` (not hand-built)."""
    root = Path(tmp)
    args = _args(root, **overrides)
    return build_package.create_package_config(args)


def _control_path(pkg_name: str, config: PackageConfig) -> Path:
    """Return path to generated ``debian/control`` for a versioned DEB build."""
    updated = update_package_name(pkg_name, replace(config, versioned_pkg=True))
    return Path(config.dest_dir) / config.pkg_type / updated / "debian" / "control"


def _read_control_file(pkg_name: str, config: PackageConfig) -> str:
    """Read generated ``debian/control`` after validating it was created."""
    control_path = _control_path(pkg_name=pkg_name, config=config)
    if not control_path.exists():
        raise AssertionError(f"Expected control file was not created: {control_path}")
    return control_path.read_text(encoding="utf-8")


def _rules_path(pkg_name: str, config: PackageConfig) -> Path:
    """Return path to generated ``debian/rules`` for a versioned DEB build."""
    updated = update_package_name(pkg_name, replace(config, versioned_pkg=True))
    return Path(config.dest_dir) / config.pkg_type / updated / "debian" / "rules"


def _read_rules_file(pkg_name: str, config: PackageConfig) -> str:
    """Read generated ``debian/rules`` after validating it was created."""
    rules_path = _rules_path(pkg_name=pkg_name, config=config)
    if not rules_path.exists():
        raise AssertionError(f"Expected rules file was not created: {rules_path}")
    return rules_path.read_text(encoding="utf-8")


def _spec_path(pkg_name: str, config: PackageConfig) -> Path:
    """Return path to generated RPM ``specfile`` for a versioned RPM build."""
    updated = update_package_name(pkg_name, replace(config, versioned_pkg=True))
    return Path(config.dest_dir) / config.pkg_type / updated / "specfile"


def _read_spec_file(pkg_name: str, config: PackageConfig) -> str:
    """Read generated RPM ``specfile`` after validating it was created."""
    spec_path = _spec_path(pkg_name=pkg_name, config=config)
    if not spec_path.exists():
        raise AssertionError(f"Expected spec file was not created: {spec_path}")
    return spec_path.read_text(encoding="utf-8")


def _stage_fft_kpack_tree(artifacts_dir: Path, *, include_host: bool = False) -> None:
    """Stage FFT artifacts for kpack tests; optionally include host/generic tree."""
    _stage_package_artifacts(
        pkg_name=PKG_FFT,
        artifacts_dir=artifacts_dir,
        gfx_arch=TEST_GFX_TARGET,
    )
    if include_host:
        _stage_package_artifacts(
            pkg_name=PKG_FFT,
            artifacts_dir=artifacts_dir,
            gfx_arch=GFX_HOST,
        )


# ---------------------------------------------------------------------------
# Artifact staging — validates production discovery APIs
# ---------------------------------------------------------------------------
class SharedOwnerPackagingTest(BuildPackageTestCase):
    """Keep selected payload identities inside one native package per owner."""

    def _stage_targets(
        self, targets: tuple[str, ...], pkg_type: str = "deb"
    ) -> PackageConfig:
        cfg = _kpack_config(
            self.temp_dir / ";".join(targets) / pkg_type,
            target=list(targets),
            pkg_type=pkg_type,
        )
        # Supply both targets to ensure selection does not implicitly include the other.
        self.stage_roots: dict[str, list[Path]] = {}
        for target in ("gfx1250", "gfx1250-strict"):
            self.stage_roots[target] = _stage_package_artifacts(
                PKG_FFT,
                cfg.artifacts_dir,
                target,
                payload_name=f".kpack/fft_{target}.kpack",
            )
        return replace(cfg, gfx_arch="gfx1250", versioned_pkg=True)

    def _add_absent_manifest_roots(self, cfg: PackageConfig) -> None:
        for target in cfg.gfxarch_list:
            manifest = cfg.artifacts_dir / f"fft_lib_{target}" / "artifact_manifest.txt"
            # A split archive can retain a root with no remaining files.
            with manifest.open("a") as stream:
                stream.write("empty/rocFFT/stage\n")

    @patch.object(deb_package, "move_packages_to_destination", return_value=[])
    @patch.object(deb_package, "package_with_dpkg_build")
    def test_deb_retains_only_selected_payloads(self, mock_build, _mock_move):
        for targets in (
            ("gfx1250",),
            ("gfx1250-strict",),
            ("gfx1250", "gfx1250-strict"),
        ):
            with self.subTest(targets=targets):
                cfg = self._stage_targets(targets)
                deb_package.create_versioned_deb_package(PKG_FFT, cfg)
                control = _read_control_file(PKG_FFT, cfg)
                self.assertEqual(
                    _control_field(control, "Package"), "amdrocm-fft7.1-gfx1250"
                )
                package_dir = mock_build.call_args.args[0]
                payload_dir = package_dir / cfg.install_prefix.lstrip("/") / ".kpack"
                self.assertEqual(
                    {path.name for path in payload_dir.iterdir()},
                    {f"fft_{target}.kpack" for target in targets},
                )
                for target in targets:
                    self.assertEqual(
                        (payload_dir / f"fft_{target}.kpack").read_bytes(),
                        STAGING_PAYLOAD_BYTES,
                    )

    @patch.object(deb_package, "move_packages_to_destination", return_value=[])
    @patch.object(deb_package, "package_with_dpkg_build")
    def test_deb_retains_kpacks_with_absent_manifest_roots(self, mock_build, _move):
        cfg = self._stage_targets(("gfx1250", "gfx1250-strict"))
        self._add_absent_manifest_roots(cfg)
        deb_package.create_versioned_deb_package(PKG_FFT, cfg)
        payload_dir = (
            mock_build.call_args.args[0] / cfg.install_prefix.lstrip("/") / ".kpack"
        )
        self.assertEqual(
            {path.name: path.read_bytes() for path in payload_dir.iterdir()},
            {
                f"fft_{target}.kpack": STAGING_PAYLOAD_BYTES
                for target in cfg.gfxarch_list
            },
        )

    @patch.object(rpm_package, "move_packages_to_destination", return_value=[])
    @patch.object(rpm_package, "package_with_rpmbuild")
    def test_rpm_retains_kpacks_with_absent_manifest_roots(self, external_build, _move):
        cfg = self._stage_targets(("gfx1250", "gfx1250-strict"), "rpm")
        self._add_absent_manifest_roots(cfg)
        rpm_package.create_versioned_rpm_package(PKG_FFT, cfg)
        external_build.assert_called_once()
        spec = _read_spec_file(PKG_FFT, cfg)
        for target in cfg.gfxarch_list:
            root = self.stage_roots[target][0]
            absent_root = cfg.artifacts_dir / f"fft_lib_{target}" / "empty/rocFFT/stage"
            self.assertIn(f'cp -R "{root}"/*', spec)
            self.assertNotIn(str(absent_root), spec)

    @patch.object(rpm_package, "move_packages_to_destination", return_value=[])
    @patch.object(rpm_package, "package_with_rpmbuild")
    def test_rpm_spec_includes_only_selected_roots(self, _mock_build, _mock_move):
        for targets in (
            ("gfx1250",),
            ("gfx1250-strict",),
            ("gfx1250", "gfx1250-strict"),
        ):
            with self.subTest(targets=targets):
                cfg = self._stage_targets(targets, "rpm")
                rpm_package.create_versioned_rpm_package(PKG_FFT, cfg)
                spec = _read_spec_file(PKG_FFT, cfg)
                self.assertEqual(_spec_field(spec, "Name"), "amdrocm-fft7.1-gfx1250")
                for target in ("gfx1250", "gfx1250-strict"):
                    artifact_path = (
                        str(cfg.artifacts_dir / f"fft_lib_{target}") + os.sep
                    )
                    self.assertEqual(artifact_path in spec, target in targets)

    @patch.object(build_package, "build_nonversioned_package", return_value=[])
    @patch.object(build_package, "build_meta_package", return_value=[])
    @patch.object(build_package, "build_host_package", return_value=[])
    @patch.object(build_package, "build_device_package", return_value=[])
    def test_device_package_built_once(self, device, _host, _meta, _nonversioned):
        cfg = self._stage_targets(("gfx1250", "gfx1250-strict"))
        build_package.build_gfxarch_package_variants(PKG_FFT, cfg)
        device.assert_called_once_with(PKG_FFT, cfg, "gfx1250")

    def test_meta_dependency_lists_owner_once(self):
        cfg = self._stage_targets(("gfx1250", "gfx1250-strict"))
        self.assertEqual(
            expand_kpack_meta_dependencies(PKG_FFT, cfg.gfxarch_list, cfg),
            ["amdrocm-fft-host7.1", "amdrocm-fft7.1-gfx1250"],
        )

    def test_device_dependency_uses_selected_member_availability(self):
        cfg = self._stage_targets(("gfx1250-strict",))
        _stage_package_artifacts("amdrocm-rand", cfg.artifacts_dir, "gfx1250-strict")
        _stage_package_artifacts(
            "amdrocm-rocalution", cfg.artifacts_dir, "gfx1250-strict"
        )
        info = get_package_info("amdrocm-rocalution")
        for field in ("DEBDepends", "RPMRequires"):
            with self.subTest(field=field):
                deps = process_versioned_dependencies(info, field, cfg)
                self.assertIn("amdrocm-rand7.1-gfx1250", deps)
                self.assertNotIn("gfx1250-strict", deps)

    @unittest.skipIf(
        sys.platform == "win32",
        "xnack-suffixed artifact dirs use ':', which NTFS reserves and cannot "
        "represent as a real path; this naming only ever occurs on the Linux "
        "packaging path, so Windows coverage is a no-op by construction.",
    )
    def test_has_artifact_for_arch_matches_xnack_suffixed_directory(self):
        """rand/solver/hiptensor/rocalution ship gfx942/gfx950 only as ':xnack+'
        directories - has_artifact_for_arch() must recognize those, not just an
        exact (non-suffixed) directory match."""
        cfg = _kpack_config(self.temp_dir, target=[TEST_GFX_TARGET_ALT])
        _stage_package_artifacts(
            "amdrocm-rand",
            cfg.artifacts_dir,
            TEST_GFX_TARGET_ALT,
            dir_suffix_override=f"{TEST_GFX_TARGET_ALT}:xnack+",
        )
        self.assertTrue(
            has_artifact_for_arch(
                "amdrocm-rand", cfg.artifacts_dir, TEST_GFX_TARGET_ALT
            )
        )

    def test_has_artifact_for_arch_missing_when_not_staged_for_that_arch(self):
        """Artifacts staged for one arch but not another - has_artifact_for_arch()
        must report False for the arch that was never staged, rather than
        (incorrectly) skipping the check because *some* gfx-arch artifacts
        exist elsewhere for this package."""
        cfg = _kpack_config(
            self.temp_dir, target=[TEST_GFX_TARGET, TEST_GFX_TARGET_ALT]
        )
        _stage_package_artifacts("amdrocm-rand", cfg.artifacts_dir, TEST_GFX_TARGET)
        self.assertFalse(
            has_artifact_for_arch(
                "amdrocm-rand", cfg.artifacts_dir, TEST_GFX_TARGET_ALT
            )
        )

    @unittest.skipIf(
        sys.platform == "win32",
        "xnack-suffixed artifact dirs use ':', which NTFS reserves and cannot "
        "represent as a real path; this naming only ever occurs on the Linux "
        "packaging path, so Windows coverage is a no-op by construction.",
    )
    def test_meta_dependency_includes_xnack_only_device_arch(self):
        """Reproduces the original bug end-to-end: a meta package must still
        depend on a device arch whose only artifact directory is xnack-suffixed."""
        cfg = _kpack_config(self.temp_dir, target=[TEST_GFX_TARGET_ALT])
        _stage_package_artifacts(
            "amdrocm-rand",
            cfg.artifacts_dir,
            GFX_HOST,
        )
        _stage_package_artifacts(
            "amdrocm-rand",
            cfg.artifacts_dir,
            TEST_GFX_TARGET_ALT,
            dir_suffix_override=f"{TEST_GFX_TARGET_ALT}:xnack+",
        )
        deps = expand_kpack_meta_dependencies("amdrocm-rand", cfg.gfxarch_list, cfg)
        self.assertEqual(
            deps,
            ["amdrocm-rand-host7.1", f"amdrocm-rand7.1-{TEST_GFX_TARGET_ALT}"],
        )

    def _stage_conflicting_targets(self, pkg_type: str) -> PackageConfig:
        cfg = self._stage_targets(("gfx1250", "gfx1250-strict"), pkg_type)
        for target, roots in self.stage_roots.items():
            for root in roots:
                (root / "shared").write_text(target)
        return cfg

    @patch.object(
        build_package,
        "create_versioned_deb_package",
        deb_package.create_versioned_deb_package,
    )
    @patch.object(deb_package, "package_with_dpkg_build")
    def test_deb_conflict_propagates_before_building(self, external_build):
        cfg = self._stage_conflicting_targets("deb")
        with self.assertRaisesRegex(
            PackageCollisionError, "Conflicting package path shared"
        ):
            build_package.build_device_package(PKG_FFT, cfg, "gfx1250")
        external_build.assert_not_called()

    @patch.object(
        build_package,
        "create_versioned_rpm_package",
        rpm_package.create_versioned_rpm_package,
    )
    @patch.object(rpm_package, "package_with_rpmbuild")
    def test_rpm_conflict_propagates_before_building(self, external_build):
        cfg = self._stage_conflicting_targets("rpm")
        with self.assertRaisesRegex(
            PackageCollisionError, "Conflicting package path shared"
        ):
            build_package.build_device_package(PKG_FFT, cfg, "gfx1250")
        external_build.assert_not_called()

    @patch.object(
        build_package,
        "create_versioned_deb_package",
        side_effect=RuntimeError("Package build failed"),
    )
    def test_device_failure_propagates(self, _build):
        cfg = self._stage_targets(("gfx1250",))
        with self.assertRaisesRegex(RuntimeError, "Package build failed"):
            build_package.build_device_package(PKG_FFT, cfg, "gfx1250")

    @patch.object(build_package, "create_versioned_deb_package", return_value=[])
    def test_empty_device_variant_remains_skippable(self, _build):
        cfg = self._stage_targets(("gfx1250",))
        self.assertEqual(
            build_package.build_device_package(PKG_FFT, cfg, "gfx1250"), []
        )


class PackageFailureExitTest(BuildPackageTestCase):
    def _run_failing_build(self, error: Exception) -> None:
        config = _kpack_config(self.temp_dir)
        _stage_fft_kpack_tree(config.artifacts_dir)
        args = _args(self.temp_dir, runpath_pkg=True, pkg_names=[PKG_FFT], parallel=1)
        # Exercise the real worker and orchestration without external package builds.
        with (
            patch.object(build_package, "create_package_config", return_value=config),
            patch.object(build_package, "cleanup_packaging_environment"),
            patch.object(build_package, "ProcessPoolExecutor", ThreadPoolExecutor),
            patch.object(build_package, "build_package_variants", side_effect=error),
        ):
            build_package.run(args)

    def test_collision_exits_nonzero(self):
        with self.assertRaises(SystemExit) as raised:
            self._run_failing_build(
                PackageCollisionError("Conflicting package path shared")
            )
        self.assertEqual(raised.exception.code, 1)

    def test_other_failure_exits_nonzero(self):
        with self.assertRaises(SystemExit) as raised:
            self._run_failing_build(RuntimeError("Package build failed"))
        self.assertEqual(raised.exception.code, 1)


class PackageRootCollisionTest(BuildPackageTestCase):
    def setUp(self):
        super().setUp()
        self.roots = [self.temp_dir / "first", self.temp_dir / "second"]
        for root in self.roots:
            root.mkdir()

    def test_file_directory_collision_is_rejected(self):
        (self.roots[0] / "shared").write_bytes(b"file")
        (self.roots[1] / "shared").mkdir()
        with self.assertRaisesRegex(
            PackageCollisionError, "Conflicting package path shared"
        ):
            validate_package_roots(self.roots)

    def test_identical_dangling_symlinks_are_accepted(self):
        for root in self.roots:
            (root / "shared").symlink_to("external-target")
        validate_package_roots(self.roots)

    def test_conflicting_symlinks_are_rejected(self):
        (self.roots[0] / "shared").symlink_to("first-target")
        (self.roots[1] / "shared").symlink_to("second-target")
        with self.assertRaisesRegex(
            PackageCollisionError, "Conflicting package path shared"
        ):
            validate_package_roots(self.roots)


class ArtifactStagingTest(BuildPackageTestCase):
    """``_stage_package_artifacts`` produces trees ``filter_components`` accepts."""

    def test_staged_fft_host_artifacts_discovered(self) -> None:
        artifacts = self.artifacts_dir()
        _stage_package_artifacts(
            pkg_name=PKG_FFT,
            artifacts_dir=artifacts,
            gfx_arch=GFX_HOST,
        )
        sourcedirs = filter_components_fromartifactory(
            pkg_name=PKG_FFT,
            artifacts_dir=artifacts,
            gfx_arch=GFX_HOST,
        )
        self.assertTrue(sourcedirs)

    def test_staged_fft_device_artifacts_discovered(self) -> None:
        artifacts = self.artifacts_dir()
        _stage_package_artifacts(
            pkg_name=PKG_FFT,
            artifacts_dir=artifacts,
            gfx_arch=TEST_GFX_TARGET,
        )
        sourcedirs = filter_components_fromartifactory(
            pkg_name=PKG_FFT,
            artifacts_dir=artifacts,
            gfx_arch=TEST_GFX_TARGET,
        )
        self.assertTrue(sourcedirs)
        self.assertTrue(
            is_gfxarch_package(
                pkg_info=get_package_info(PKG_FFT),
                artifacts_dir=artifacts,
            )
        )


# ---------------------------------------------------------------------------
# create_versioned_deb_package — real control file generation
# ---------------------------------------------------------------------------
class CreateVersionedDebPackageTest(BuildPackageTestCase):
    """Real ``create_versioned_deb_package`` with API-staged artifacts."""

    @patch.object(deb_package, "move_packages_to_destination", return_value=[])
    @patch.object(deb_package, "package_with_dpkg_build")
    def test_math_common_depends_on_llvm(
        self, _mock_build: object, _mock_move: object
    ) -> None:
        """Its host OpenBLAS needs libomp.so, which amdrocm-llvm ships."""
        cfg = _kpack_config(self.temp_dir)
        for pkg_name in (PKG_MATH_COMMON, PKG_LLVM):
            _stage_package_artifacts(
                pkg_name=pkg_name,
                artifacts_dir=cfg.artifacts_dir,
                gfx_arch=GFX_HOST,
            )
        host_cfg = replace(cfg, gfx_arch=GFX_HOST)

        deb_package.create_versioned_deb_package(
            pkg_name=PKG_MATH_COMMON, config=host_cfg
        )

        control = _read_control_file(pkg_name=PKG_MATH_COMMON, config=host_cfg)
        self.assertIn("amdrocm-llvm", _control_field(control, "Depends"))

    @patch.object(deb_package.platform, "machine", return_value="x86_64")
    @patch.object(deb_package.subprocess, "run", side_effect=FileNotFoundError)
    def test_deb_host_arch_falls_back_without_dpkg(
        self, _mock_run: object, _mock_machine: object
    ) -> None:
        # On a host without dpkg (e.g. Windows CI), _deb_host_arch derives the
        # Debian name from platform.machine() instead of raising.
        deb_package._deb_host_arch.cache_clear()
        self.addCleanup(deb_package._deb_host_arch.cache_clear)
        self.assertEqual(deb_package._deb_host_arch(), "amd64")

    @patch.object(deb_package, "move_packages_to_destination", return_value=[])
    @patch.object(deb_package, "package_with_dpkg_build")
    @patch.object(deb_package, "_deb_host_arch", return_value="amd64")
    def test_fft_host_arch_override_generates_control_file(
        self, _mock_host_arch: object, _mock_dpkg: object, _mock_move: object
    ) -> None:
        # --arch wins over host detection (mocked amd64) and is mapped to the
        # Debian name (ppc64le -> ppc64el).
        cfg = _kpack_config(self.temp_dir, arch="ppc64le")
        _stage_package_artifacts(
            pkg_name=PKG_FFT,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=GFX_HOST,
        )
        _stage_package_artifacts(
            pkg_name=PKG_FFT,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=TEST_GFX_TARGET,
        )
        _stage_package_artifacts(
            pkg_name=PKG_RUNTIME,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=GFX_HOST,
        )
        host_cfg = replace(cfg, gfx_arch=GFX_HOST)

        deb_package.create_versioned_deb_package(pkg_name=PKG_FFT, config=host_cfg)

        control = _read_control_file(pkg_name=PKG_FFT, config=host_cfg)
        self.assertEqual(_control_field(control, "Architecture"), "ppc64el")

    @patch.object(deb_package, "move_packages_to_destination", return_value=[])
    @patch.object(deb_package, "package_with_dpkg_build")
    @patch.object(deb_package, "_deb_host_arch", return_value="amd64")
    def test_fft_host_generates_control_file(
        self, _mock_host_arch: object, _mock_dpkg: object, _mock_move: object
    ) -> None:
        cfg = _kpack_config(self.temp_dir)
        # Host naming requires gfx dirs on disk (#5874); runtime dep needs artifacts
        # in pkg_list for convert_to_versiondependency.
        _stage_package_artifacts(
            pkg_name=PKG_FFT,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=GFX_HOST,
        )
        _stage_package_artifacts(
            pkg_name=PKG_FFT,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=TEST_GFX_TARGET,
        )
        _stage_package_artifacts(
            pkg_name=PKG_RUNTIME,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=GFX_HOST,
        )
        host_cfg = replace(cfg, gfx_arch=GFX_HOST)

        deb_package.create_versioned_deb_package(pkg_name=PKG_FFT, config=host_cfg)

        control = _read_control_file(pkg_name=PKG_FFT, config=host_cfg)
        self.assertEqual(_control_field(control, "Package"), FFT_HOST_PACKAGE)
        self.assertEqual(_control_field(control, "Architecture"), "amd64")
        self.assertIn("amdrocm-runtime", _control_field(control, "Depends"))

    @patch.object(deb_package, "move_packages_to_destination", return_value=[])
    @patch.object(deb_package, "package_with_dpkg_build")
    def test_fft_device_generates_control_file(
        self, _mock_dpkg: object, _mock_move: object
    ) -> None:
        cfg = _kpack_config(self.temp_dir)
        _stage_package_artifacts(
            pkg_name=PKG_FFT,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=TEST_GFX_TARGET,
        )
        device_cfg = replace(cfg, gfx_arch=TEST_GFX_TARGET)

        deb_package.create_versioned_deb_package(pkg_name=PKG_FFT, config=device_cfg)

        control = _read_control_file(pkg_name=PKG_FFT, config=device_cfg)
        self.assertEqual(_control_field(control, "Package"), FFT_DEVICE_PACKAGE)

    @patch.object(deb_package, "move_packages_to_destination", return_value=[])
    @patch.object(deb_package, "package_with_dpkg_build")
    def test_rules_file_excludes_code_objects_from_makeshlibs(
        self, _mock_dpkg: object, _mock_move: object
    ) -> None:
        """The rendered ``debian/rules`` must override dh_makeshlibs to skip
        ``.co`` GPU code objects. hip-tests ships an intentionally-corrupted ELF
        fixture (elf_bad_shoff.co) that dh_makeshlibs cannot parse; without the
        ``-X.co`` exclusion it aborts dpkg-buildpackage for the whole package.
        """
        cfg = _kpack_config(self.temp_dir)
        _stage_package_artifacts(
            pkg_name=PKG_FFT,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=TEST_GFX_TARGET,
        )
        device_cfg = replace(cfg, gfx_arch=TEST_GFX_TARGET)

        deb_package.create_versioned_deb_package(pkg_name=PKG_FFT, config=device_cfg)

        rules = _read_rules_file(pkg_name=PKG_FFT, config=device_cfg)
        self.assertIn("override_dh_makeshlibs:", rules)
        self.assertIn("dh_makeshlibs -X.co", rules)

        for args in ("-Zxz", "-Zzstd -z9"):
            with self.subTest(deb_compression_args=args):
                cfg = replace(device_cfg, deb_compression_args=args)
                deb_package.create_versioned_deb_package(pkg_name=PKG_FFT, config=cfg)
                rules = _read_rules_file(pkg_name=PKG_FFT, config=cfg)
                self.assertIn(f"dh_builddeb -- {args} --root-owner-group", rules)

    @unittest.skipIf(
        sys.platform == "win32",
        "os.sched_getaffinity is Linux-only and DEB packaging only runs on Linux.",
    )
    def test_deb_compression_args(self) -> None:
        """Explicit choice wins; auto/invalid use zstd at <= 4 CPUs, else xz."""
        for choice, cpus, expected in [
            ("xz", 2, "-Zxz"),
            ("zstd", 64, "-Zzstd -z9"),
            ("auto", 4, "-Zzstd -z9"),
            ("auto", 5, "-Zxz"),
            ("gzip", 2, "-Zzstd -z9"),
        ]:
            with (
                self.subTest(choice=choice, cpus=cpus),
                patch("os.sched_getaffinity", return_value=set(range(cpus))),
            ):
                self.assertEqual(deb_package.get_deb_compression_args(choice), expected)

    @patch.object(deb_package, "move_packages_to_destination", return_value=[])
    @patch.object(deb_package, "package_with_dpkg_build")
    def test_fft_meta_generates_control_file(
        self, _mock_dpkg: object, _mock_move: object
    ) -> None:
        cfg = _kpack_config(self.temp_dir)
        meta_cfg = replace(cfg, gfx_arch=GFX_META)

        deb_package.create_versioned_deb_package(pkg_name=PKG_FFT, config=meta_cfg)

        control = _read_control_file(pkg_name=PKG_FFT, config=meta_cfg)
        self.assertEqual(_control_field(control, "Package"), FFT_META_PACKAGE)

    @patch.object(deb_package, "move_packages_to_destination", return_value=[])
    @patch.object(deb_package, "package_with_dpkg_build")
    def test_core_sdk_device_meta_generates_control_file(
        self, _mock_dpkg: object, _mock_move: object
    ) -> None:
        """Gfx-arch metapackage ``amdrocm-core-sdk`` device variant (#6093)."""
        cfg = _kpack_config(self.temp_dir)
        device_cfg = replace(cfg, gfx_arch=TEST_GFX_TARGET)

        deb_package.create_versioned_deb_package(
            pkg_name=PKG_CORE_SDK, config=device_cfg
        )

        control = _read_control_file(pkg_name=PKG_CORE_SDK, config=device_cfg)
        self.assertEqual(_control_field(control, "Package"), CORE_SDK_DEVICE_PACKAGE)
        # debian_replace_devel_name maps -devel → -dev in DEB Depends.
        self.assertIn("amdrocm-core-dev", _control_field(control, "Depends"))

    @patch.object(deb_package, "move_packages_to_destination", return_value=[])
    @patch.object(deb_package, "package_with_dpkg_build")
    def test_developer_tools_versioned_metapackage_control(
        self, _mock_dpkg: object, _mock_move: object
    ) -> None:
        """Simple kpack metapackage with no Artifactory entries."""
        cfg = _kpack_config(self.temp_dir)
        # convert_to_versiondependency only keeps amdrocm deps present in pkg_list.
        _stage_package_artifacts(
            pkg_name=PKG_DEBUGGER,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=EMPTY_GFX_ARCH,
        )
        versioned_cfg = replace(cfg, gfx_arch=EMPTY_GFX_ARCH)

        deb_package.create_versioned_deb_package(
            pkg_name=PKG_DEVELOPER_TOOLS, config=versioned_cfg
        )

        control = _read_control_file(pkg_name=PKG_DEVELOPER_TOOLS, config=versioned_cfg)
        self.assertEqual(_control_field(control, "Package"), DEVELOPER_TOOLS_PACKAGE)
        self.assertIn("amdrocm-debugger", _control_field(control, "Depends"))


# ---------------------------------------------------------------------------
# create_versioned_rpm_package — real spec file generation
# ---------------------------------------------------------------------------
class CreateVersionedRpmPackageTest(BuildPackageTestCase):
    """Real ``create_versioned_rpm_package`` with API-staged artifacts."""

    @patch.object(rpm_package, "move_packages_to_destination", return_value=[])
    @patch.object(rpm_package, "package_with_rpmbuild")
    def test_math_common_depends_on_llvm(
        self, _mock_build: object, _mock_move: object
    ) -> None:
        """Its host OpenBLAS needs libomp.so, which amdrocm-llvm ships."""
        cfg = _kpack_config(self.temp_dir, pkg_type=TEST_PKG_TYPE_RPM)
        for pkg_name in (PKG_MATH_COMMON, PKG_LLVM):
            _stage_package_artifacts(
                pkg_name=pkg_name,
                artifacts_dir=cfg.artifacts_dir,
                gfx_arch=GFX_HOST,
            )
        host_cfg = replace(cfg, gfx_arch=GFX_HOST)

        rpm_package.create_versioned_rpm_package(
            pkg_name=PKG_MATH_COMMON, config=host_cfg
        )

        spec = _read_spec_file(pkg_name=PKG_MATH_COMMON, config=host_cfg)
        self.assertIn("amdrocm-llvm", _spec_field(spec, "Requires"))

    @patch.object(rpm_package, "move_packages_to_destination", return_value=[])
    @patch.object(rpm_package, "package_with_rpmbuild")
    @patch.object(rpm_package.platform, "machine", return_value="x86_64")
    def test_fft_host_arch_override_generates_spec_file(
        self, _mock_machine: object, _mock_rpmbuild: object, _mock_move: object
    ) -> None:
        # --arch wins over platform.machine() (mocked x86_64); rpm uses the
        # machine name as-is (no Debian mapping).
        cfg = _kpack_config(self.temp_dir, pkg_type=TEST_PKG_TYPE_RPM, arch="ppc64le")
        _stage_package_artifacts(
            pkg_name=PKG_FFT,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=GFX_HOST,
        )
        _stage_package_artifacts(
            pkg_name=PKG_FFT,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=TEST_GFX_TARGET,
        )
        _stage_package_artifacts(
            pkg_name=PKG_RUNTIME,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=GFX_HOST,
        )
        host_cfg = replace(cfg, gfx_arch=GFX_HOST)

        rpm_package.create_versioned_rpm_package(pkg_name=PKG_FFT, config=host_cfg)

        spec = _read_spec_file(pkg_name=PKG_FFT, config=host_cfg)
        self.assertEqual(_spec_field(spec, "BuildArch"), "ppc64le")

    @patch.object(rpm_package, "move_packages_to_destination", return_value=[])
    @patch.object(rpm_package, "package_with_rpmbuild")
    @patch.object(rpm_package.platform, "machine", return_value=TEST_BUILD_ARCH)
    def test_fft_host_generates_spec_file(
        self, _mock_machine: object, _mock_rpmbuild: object, _mock_move: object
    ) -> None:
        cfg = _kpack_config(self.temp_dir, pkg_type=TEST_PKG_TYPE_RPM)
        _stage_package_artifacts(
            pkg_name=PKG_FFT,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=GFX_HOST,
        )
        _stage_package_artifacts(
            pkg_name=PKG_FFT,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=TEST_GFX_TARGET,
        )
        _stage_package_artifacts(
            pkg_name=PKG_RUNTIME,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=GFX_HOST,
        )
        host_cfg = replace(cfg, gfx_arch=GFX_HOST)

        rpm_package.create_versioned_rpm_package(pkg_name=PKG_FFT, config=host_cfg)

        spec = _read_spec_file(pkg_name=PKG_FFT, config=host_cfg)
        self.assertEqual(_spec_field(spec, "Name"), FFT_HOST_PACKAGE)
        self.assertEqual(_spec_field(spec, "BuildArch"), TEST_BUILD_ARCH)
        self.assertIn("amdrocm-runtime", _spec_field(spec, "Requires"))

    @patch.object(rpm_package, "move_packages_to_destination", return_value=[])
    @patch.object(rpm_package, "package_with_rpmbuild")
    def test_fft_device_generates_spec_file(
        self, _mock_rpmbuild: object, _mock_move: object
    ) -> None:
        cfg = _kpack_config(self.temp_dir, pkg_type=TEST_PKG_TYPE_RPM)
        _stage_package_artifacts(
            pkg_name=PKG_FFT,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=TEST_GFX_TARGET,
        )
        device_cfg = replace(cfg, gfx_arch=TEST_GFX_TARGET)

        rpm_package.create_versioned_rpm_package(pkg_name=PKG_FFT, config=device_cfg)

        spec = _read_spec_file(pkg_name=PKG_FFT, config=device_cfg)
        self.assertEqual(_spec_field(spec, "Name"), FFT_DEVICE_PACKAGE)

    @patch.object(rpm_package, "move_packages_to_destination", return_value=[])
    @patch.object(rpm_package, "package_with_rpmbuild")
    def test_fft_meta_generates_spec_file(
        self, _mock_rpmbuild: object, _mock_move: object
    ) -> None:
        cfg = _kpack_config(self.temp_dir, pkg_type=TEST_PKG_TYPE_RPM)
        meta_cfg = replace(cfg, gfx_arch=GFX_META)

        rpm_package.create_versioned_rpm_package(pkg_name=PKG_FFT, config=meta_cfg)

        spec = _read_spec_file(pkg_name=PKG_FFT, config=meta_cfg)
        self.assertEqual(_spec_field(spec, "Name"), FFT_META_PACKAGE)

    @patch.object(rpm_package, "move_packages_to_destination", return_value=[])
    @patch.object(rpm_package, "package_with_rpmbuild")
    def test_core_sdk_device_meta_generates_spec_file(
        self, _mock_rpmbuild: object, _mock_move: object
    ) -> None:
        """Gfx-arch metapackage ``amdrocm-core-sdk`` device variant (#6093)."""
        cfg = _kpack_config(self.temp_dir, pkg_type=TEST_PKG_TYPE_RPM)
        device_cfg = replace(cfg, gfx_arch=TEST_GFX_TARGET)

        rpm_package.create_versioned_rpm_package(
            pkg_name=PKG_CORE_SDK, config=device_cfg
        )

        spec = _read_spec_file(pkg_name=PKG_CORE_SDK, config=device_cfg)
        self.assertEqual(_spec_field(spec, "Name"), CORE_SDK_DEVICE_PACKAGE)
        # RPM keeps -devel naming (no debian_replace_devel_name mapping).
        self.assertIn("amdrocm-core-devel", _spec_field(spec, "Requires"))


# ---------------------------------------------------------------------------
# build_package_variants — routing with real artifact detection (#5874)
# ---------------------------------------------------------------------------
class BuildPackageVariantsRoutingTest(BuildPackageTestCase):
    """Top-level routing using real ``is_gfxarch_package`` / staged artifacts."""

    @patch.object(build_package, "build_gfxarch_package_variants", return_value=[])
    @patch.object(build_package, "build_simple_package_variants")
    def test_fft_with_staged_artifacts_routes_to_gfxarch(
        self, mock_simple: object, mock_gfxarch: object
    ) -> None:
        cfg = _kpack_config(self.temp_dir)
        _stage_fft_kpack_tree(cfg.artifacts_dir)
        build_package.build_package_variants(pkg_name=PKG_FFT, config=cfg)
        mock_gfxarch.assert_called_once_with(PKG_FFT, cfg)
        mock_simple.assert_not_called()

    @patch.object(build_package, "build_gfxarch_package_variants")
    @patch.object(build_package, "build_simple_package_variants", return_value=[])
    def test_fft_without_gfx_artifacts_routes_to_simple(
        self, mock_simple: object, mock_gfxarch: object
    ) -> None:
        """#5874: Gfxarch metadata alone must not trigger gfx splits without artifacts."""
        cfg = _kpack_config(self.temp_dir)
        pkg_info = get_package_info(PKG_FFT)
        self.assertFalse(
            is_gfxarch_package(
                pkg_info=pkg_info,
                artifacts_dir=cfg.artifacts_dir,
            )
        )
        build_package.build_package_variants(pkg_name=PKG_FFT, config=cfg)
        mock_simple.assert_called_once_with(PKG_FFT, cfg)
        mock_gfxarch.assert_not_called()

    @patch.object(build_package, "build_gfxarch_package_variants", return_value=[])
    @patch.object(build_package, "build_simple_package_variants")
    def test_core_sdk_metapackage_routes_to_gfxarch(
        self, mock_simple: object, mock_gfxarch: object
    ) -> None:
        """Gfx-arch metapackage routes to gfxarch builder even without artifacts (#6093)."""
        cfg = _kpack_config(self.temp_dir)
        build_package.build_package_variants(pkg_name=PKG_CORE_SDK, config=cfg)
        mock_gfxarch.assert_called_once_with(PKG_CORE_SDK, cfg)
        mock_simple.assert_not_called()

    @patch.object(build_package, "build_gfxarch_package_variants")
    @patch.object(build_package, "build_simple_package_variants", return_value=[])
    def test_developer_tools_routes_to_simple(
        self, mock_simple: object, mock_gfxarch: object
    ) -> None:
        cfg = _kpack_config(self.temp_dir)
        build_package.build_package_variants(pkg_name=PKG_DEVELOPER_TOOLS, config=cfg)
        mock_simple.assert_called_once_with(PKG_DEVELOPER_TOOLS, cfg)
        mock_gfxarch.assert_not_called()


# ---------------------------------------------------------------------------
# create_package_config — CLI → PackageConfig (real function, no hand-built config)
# ---------------------------------------------------------------------------
class CreatePackageConfigTest(BuildPackageTestCase):
    """``create_package_config`` maps CLI args to ``PackageConfig``."""

    def test_explicit_targets(self) -> None:
        cfg = _kpack_config(
            self.temp_dir,
            target=[TEST_GFX_TARGET, TEST_GFX_TARGET_ALT],
        )
        self.assertEqual(cfg.gfx_arch, EMPTY_GFX_ARCH)
        self.assertEqual(cfg.gfxarch_list, (TEST_GFX_TARGET, TEST_GFX_TARGET_ALT))

    def test_invalid_rocm_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            _kpack_config(self.temp_dir, rocm_version="7")

    def test_asan_family_variants_get_asan_install_prefix(self) -> None:
        """asan, host-asan, and their "-debug" counterparts must all get the
        same "-asan-MAJOR.MINOR" install prefix suffix as full asan."""
        for build_variant in ("asan", "host-asan", "asan-debug", "host-asan-debug"):
            with self.subTest(build_variant=build_variant):
                cfg = _kpack_config(
                    self.temp_dir,
                    build_variant=build_variant,
                    install_prefix=build_package.DEFAULT_INSTALL_PREFIX,
                )
                self.assertTrue(cfg.install_prefix.endswith("-asan-7.1"))

    def test_release_variant_gets_plain_install_prefix(self) -> None:
        cfg = _kpack_config(
            self.temp_dir,
            build_variant="release",
            install_prefix=build_package.DEFAULT_INSTALL_PREFIX,
        )
        self.assertFalse("asan" in cfg.install_prefix)
        self.assertTrue(cfg.install_prefix.endswith("-7.1"))


# ---------------------------------------------------------------------------
# update_package_name
# ---------------------------------------------------------------------------
class UpdatePackageNameAsanSuffixTest(BuildPackageTestCase):
    """``update_package_name`` must add the "-asan" suffix for every ASan-family
    build_variant, including the "-debug" variants."""

    def test_asan_family_variants_get_asan_name_suffix(self) -> None:
        for build_variant in ("asan", "host-asan", "asan-debug", "host-asan-debug"):
            with self.subTest(build_variant=build_variant):
                cfg = _kpack_config(self.temp_dir, build_variant=build_variant)
                updated = update_package_name(
                    "amdrocm-core",
                    replace(cfg, versioned_pkg=True, gfx_arch=TEST_GFX_TARGET),
                )
                self.assertEqual(updated, f"amdrocm-core-asan7.1-{TEST_GFX_TARGET}")

    def test_release_variant_gets_plain_name(self) -> None:
        cfg = _kpack_config(self.temp_dir, build_variant="release")
        updated = update_package_name(
            "amdrocm-core", replace(cfg, versioned_pkg=True, gfx_arch=TEST_GFX_TARGET)
        )
        self.assertEqual(updated, f"amdrocm-core7.1-{TEST_GFX_TARGET}")


class VersionToStrTest(unittest.TestCase):
    """``version_to_str`` must ignore deb/rpm package version suffixes."""

    def test_numeric_versions(self) -> None:
        for version, expected in (
            ("7.10.0", "71000"),
            ("10.1.0", "100100"),
            ("7.1", "70100"),
            ("7.1.1.1", "70101"),
        ):
            with self.subTest(version=version):
                self.assertEqual(version_to_str(version), expected)

    def test_package_version_suffixes_ignored(self) -> None:
        for version in (
            "7.10.0~dev20251203",
            "7.10.0~20251203gf689a8e",
            "7.10.0~pre2",
            "7.10.0~rc2",
            "7.10.0~20251021",
            "7.10.0~20260811.bkc.20260814",
        ):
            with self.subTest(version=version):
                self.assertEqual(version_to_str(version), "71000")

    def test_non_numeric_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            version_to_str("abc.1.0")


# ---------------------------------------------------------------------------
# parse_input_package_list — real package.json names
# ---------------------------------------------------------------------------
class ParseInputPackageListTest(BuildPackageTestCase):
    """``parse_input_package_list`` filters names against ``package.json``."""

    def test_explicit_pkg_names_filter_package_json(self) -> None:
        pkg_list, skipped = build_package.parse_input_package_list(
            pkg_name=[PKG_CORE_SDK, PKG_CK, "no-such-package"],
            artifact_dir=self.artifacts_dir(),
        )
        self.assertEqual(set(pkg_list), {PKG_CORE_SDK, PKG_CK})
        self.assertEqual(skipped, [])


# ---------------------------------------------------------------------------
# copy_package_contents — symlink handling
# ---------------------------------------------------------------------------
class CopyPackageContentsTest(BuildPackageTestCase):
    """``copy_package_contents`` preserves symlinks correctly.

    Regression test: in ROCm 10.1, symlinks pointing to valid directories
    (e.g., llvm -> lib/llvm) were incorrectly expanded via copytree because
    Path.is_dir() follows symlinks and returns True.
    """

    def test_identical_nested_entries_merge(self) -> None:
        destination = self.temp_dir / "dest"
        for name in ("first", "second"):
            source = self.temp_dir / name
            nested = source / ".kpack"
            nested.mkdir(parents=True)
            (nested / "shared").write_bytes(b"shared payload")
            (nested / "shared-link").symlink_to("shared")
            deb_package.copy_package_contents(source, destination)
        self.assertEqual(
            (destination / ".kpack/shared").read_bytes(), b"shared payload"
        )
        self.assertEqual(
            (destination / ".kpack/shared-link").readlink(), Path("shared")
        )

    def test_valid_symlink_to_directory_preserved(self) -> None:
        """Symlink to existing directory must remain a symlink.

        In ROCm 10.1, llvm -> lib/llvm points to a valid directory. Without
        the fix, is_dir() returns True and copytree expands it into a directory.
        """
        source = self.temp_dir / "source"
        dest = self.temp_dir / "dest"
        source.mkdir()

        # Create lib/llvm structure (the real directory)
        lib_llvm = source / "lib" / "llvm"
        lib_llvm.mkdir(parents=True)
        (lib_llvm / "bin").mkdir()
        (lib_llvm / "bin" / "clang").write_bytes(b"\x00")

        # Valid symlink: target exists
        (source / "llvm").symlink_to("lib/llvm")

        deb_package.copy_package_contents(source, dest)

        self.assertTrue(
            (dest / "llvm").is_symlink(),
            "valid symlink should be preserved, not expanded",
        )
        self.assertEqual((dest / "llvm").readlink(), Path("lib/llvm"))

    def test_dangling_symlink_preserved(self) -> None:
        """Dangling symlinks must be preserved.

        In ROCm 10.0, symlinks like amdgcn -> lib/llvm/amdgcn were dangling
        at copy time (target didn't exist yet).
        """
        source = self.temp_dir / "source"
        dest = self.temp_dir / "dest"
        source.mkdir()

        # Dangling symlink: target doesn't exist
        (source / "amdgcn").symlink_to("lib/llvm/amdgcn")

        deb_package.copy_package_contents(source, dest)

        self.assertTrue(
            (dest / "amdgcn").is_symlink(),
            "dangling symlink should be preserved",
        )
        self.assertEqual((dest / "amdgcn").readlink(), Path("lib/llvm/amdgcn"))


# Empty package skipping (#6766)
# ---------------------------------------------------------------------------
class EmptyPackageSkippingTest(BuildPackageTestCase):
    """Packages with no artifacts are skipped in kpack mode."""

    def test_skips_empty_non_meta_package(self) -> None:
        """DEB/RPM generation skips gfxarch packages with no artifacts."""
        test_cases = [
            (
                TEST_PKG_TYPE_DEB,
                deb_package,
                "package_with_dpkg_build",
                "create_versioned_deb_package",
            ),
            (
                TEST_PKG_TYPE_RPM,
                rpm_package,
                "package_with_rpmbuild",
                "create_versioned_rpm_package",
            ),
        ]
        for pkg_type, module, build_func, create_func in test_cases:
            with self.subTest(pkg_type=pkg_type):
                cfg = _kpack_config(self.temp_dir, pkg_type=pkg_type)
                device_cfg = replace(cfg, gfx_arch=TEST_GFX_TARGET)

                with (
                    patch.object(
                        module, "move_packages_to_destination", return_value=[]
                    ),
                    patch.object(module, build_func) as mock_build,
                ):
                    result = getattr(module, create_func)(
                        pkg_name=PKG_FFT, config=device_cfg
                    )

                self.assertEqual(result, [])
                mock_build.assert_not_called()

    def test_builds_meta_package_without_artifacts(self) -> None:
        """DEB/RPM generation builds meta packages (they never have artifacts)."""
        test_cases = [
            (
                TEST_PKG_TYPE_DEB,
                deb_package,
                "package_with_dpkg_build",
                "create_versioned_deb_package",
            ),
            (
                TEST_PKG_TYPE_RPM,
                rpm_package,
                "package_with_rpmbuild",
                "create_versioned_rpm_package",
            ),
        ]
        for pkg_type, module, build_func, create_func in test_cases:
            with self.subTest(pkg_type=pkg_type):
                cfg = _kpack_config(self.temp_dir, pkg_type=pkg_type)
                meta_cfg = replace(cfg, gfx_arch=GFX_META)

                with (
                    patch.object(
                        module, "move_packages_to_destination", return_value=[]
                    ),
                    patch.object(module, build_func) as mock_build,
                ):
                    getattr(module, create_func)(pkg_name=PKG_FFT, config=meta_cfg)

                mock_build.assert_called_once()


# ---------------------------------------------------------------------------
# Host fallback mechanism (#6766)
#
# When a gfx-specific dependency has no artifacts for the target architecture
# but does have host (generic) artifacts, the package should fall back to
# depending on the host version instead of failing or omitting the dependency.
#
# Test scenario:
#   - Building amdrocm-blas for gfx1100
#   - amdrocm-blas depends on amdrocm-solver (both are gfxarch packages)
#   - amdrocm-solver has artifacts for gfx942 but NOT for gfx1100
#   - amdrocm-solver DOES have host (generic) artifacts
#
#   amdrocm-blas (gfx1100)
#       └── depends on amdrocm-solver
#                         ├── gfx1100 artifacts? ❌ NO
#                         └── host artifacts?    ✅ YES → use host fallback
#
# Expected: Generated package should depend on amdrocm-solver-host7.1
#           (not amdrocm-solver7.1-gfx1100 which doesn't exist)
# ---------------------------------------------------------------------------
PKG_BLAS = "amdrocm-blas"
PKG_SOLVER = "amdrocm-solver"


class HostFallbackTest(BuildPackageTestCase):
    """Integration tests for host fallback when gfx-specific artifacts are missing."""

    @patch.object(deb_package, "move_packages_to_destination", return_value=[])
    @patch.object(deb_package, "package_with_dpkg_build")
    def test_deb_device_package_uses_host_fallback_dependency(
        self, _mock_dpkg: object, _mock_move: object
    ) -> None:
        """DEB device package falls back to host dependency when gfx artifacts missing.

        Also verifies host packages include gfxarch dependencies as host-versioned form
        to ensure version-locked dependencies rather than version-ambiguous library deps.
        """
        cfg = _kpack_config(self.temp_dir)

        # Stage BLAS for gfx1100 (the package we're building)
        _stage_package_artifacts(
            pkg_name=PKG_BLAS,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=TEST_GFX_TARGET,
        )
        # Stage BLAS host artifacts (needed for host package test)
        _stage_package_artifacts(
            pkg_name=PKG_BLAS,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=GFX_HOST,
        )
        # Stage SOLVER for gfx942 only (NOT gfx1100) - makes it a gfxarch package
        _stage_package_artifacts(
            pkg_name=PKG_SOLVER,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=TEST_GFX_TARGET_ALT,
        )
        # Stage SOLVER host artifacts - this is what we'll fall back to
        _stage_package_artifacts(
            pkg_name=PKG_SOLVER,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=GFX_HOST,
        )
        # Stage RUNTIME (non-gfxarch dependency needed by BLAS)
        _stage_package_artifacts(
            pkg_name=PKG_RUNTIME,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=GFX_HOST,
        )

        device_cfg = replace(cfg, gfx_arch=TEST_GFX_TARGET)
        deb_package.create_versioned_deb_package(pkg_name=PKG_BLAS, config=device_cfg)

        # Verify: BLAS device depends on SOLVER-host (fallback), not SOLVER-gfx1100
        control = _read_control_file(pkg_name=PKG_BLAS, config=device_cfg)
        depends = _control_field(control, "Depends")
        self.assertIn("amdrocm-solver-host", depends)

        # Also verify: BLAS host includes SOLVER-host (gfxarch dep as host-versioned)
        host_cfg = replace(cfg, gfx_arch=GFX_HOST)
        deb_package.create_versioned_deb_package(pkg_name=PKG_BLAS, config=host_cfg)
        control = _read_control_file(pkg_name=PKG_BLAS, config=host_cfg)
        depends = _control_field(control, "Depends")
        self.assertIn("amdrocm-solver-host", depends)

    @patch.object(rpm_package, "move_packages_to_destination", return_value=[])
    @patch.object(rpm_package, "package_with_rpmbuild")
    def test_rpm_device_package_uses_host_fallback_dependency(
        self, _mock_rpmbuild: object, _mock_move: object
    ) -> None:
        """RPM device package falls back to host dependency when gfx artifacts missing.

        Also verifies host packages include gfxarch dependencies as host-versioned form
        to ensure version-locked dependencies rather than version-ambiguous library deps.
        """
        cfg = _kpack_config(self.temp_dir, pkg_type=TEST_PKG_TYPE_RPM)

        # Stage BLAS for gfx1100 (the package we're building)
        _stage_package_artifacts(
            pkg_name=PKG_BLAS,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=TEST_GFX_TARGET,
        )
        # Stage BLAS host artifacts (needed for host package test)
        _stage_package_artifacts(
            pkg_name=PKG_BLAS,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=GFX_HOST,
        )
        # Stage SOLVER for gfx942 only (NOT gfx1100) - makes it a gfxarch package
        _stage_package_artifacts(
            pkg_name=PKG_SOLVER,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=TEST_GFX_TARGET_ALT,
        )
        # Stage SOLVER host artifacts - this is what we'll fall back to
        _stage_package_artifacts(
            pkg_name=PKG_SOLVER,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=GFX_HOST,
        )
        # Stage RUNTIME (non-gfxarch dependency needed by BLAS)
        _stage_package_artifacts(
            pkg_name=PKG_RUNTIME,
            artifacts_dir=cfg.artifacts_dir,
            gfx_arch=GFX_HOST,
        )

        device_cfg = replace(cfg, gfx_arch=TEST_GFX_TARGET)
        rpm_package.create_versioned_rpm_package(pkg_name=PKG_BLAS, config=device_cfg)

        # Verify: BLAS device requires SOLVER-host (fallback), not SOLVER-gfx1100
        spec = _read_spec_file(pkg_name=PKG_BLAS, config=device_cfg)
        requires = _spec_field(spec, "Requires")
        self.assertIn("amdrocm-solver-host", requires)

        # Also verify: BLAS host includes SOLVER-host (gfxarch dep as host-versioned)
        host_cfg = replace(cfg, gfx_arch=GFX_HOST)
        rpm_package.create_versioned_rpm_package(pkg_name=PKG_BLAS, config=host_cfg)
        spec = _read_spec_file(pkg_name=PKG_BLAS, config=host_cfg)
        requires = _spec_field(spec, "Requires")
        self.assertIn("amdrocm-solver-host", requires)


if __name__ == "__main__":
    unittest.main()
