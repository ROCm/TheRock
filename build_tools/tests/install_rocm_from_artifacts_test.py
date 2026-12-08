#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for install_rocm_from_artifacts.py."""

import argparse
import io
from datetime import datetime
from pathlib import Path
import os
import sys
import tempfile
import tarfile
from typing import Optional
import unittest
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import install_rocm_from_artifacts as mod


class TestRetrieveArtifactsByRunId(unittest.TestCase):
    """Exercises how retrieve_artifacts_by_run_id() builds fetch_artifacts argv."""

    def _run_main(self, extra_args):
        """Run main() with fetch_artifacts mocked, returning the captured argv."""
        captured = {}

        def fake_fetch(argv):
            captured["argv"] = argv

        with mock.patch.object(mod, "fetch_artifacts_main", fake_fetch):
            mod.main(
                [
                    "--run-id",
                    "12345",
                    "--artifact-group",
                    "gfx942",
                    "--amdgpu-targets",
                    "gfx942",
                    "--dry-run",
                ]
                + extra_args
            )
        return captured["argv"]

    def test_core_arguments_forwarded(self):
        argv = self._run_main([])
        self.assertIn("--run-id", argv)
        self.assertIn("12345", argv)
        self.assertIn("--artifact-group", argv)
        self.assertIn("gfx942", argv)
        self.assertIn("--dry-run", argv)

    def test_artifact_flag_adds_lib_pattern_without_test(self):
        argv = self._run_main(["--blas"])
        self.assertIn("blas_lib", argv)
        self.assertNotIn("blas_test", argv)

    def test_tests_flag_adds_test_pattern(self):
        argv = self._run_main(["--blas", "--tests"])
        self.assertIn("blas_lib", argv)
        self.assertIn("blas_test", argv)

    def test_unselected_artifact_is_excluded(self):
        argv = self._run_main(["--blas"])
        self.assertNotIn("mirage_run", argv)

    def test_mirage_flag_includes_mirage_run(self):
        argv = self._run_main(["--mirage"])
        self.assertIn("mirage_run", argv)

    def test_hrr_flag_includes_hrr_run(self):
        argv = self._run_main(["--hrr"])
        self.assertIn("core-hrr_run", argv)
        self.assertNotIn("core-hrr_lib", argv)

    def test_base_only_includes_rocjitsu_hotswap(self):
        argv = self._run_main(["--base-only"])
        self.assertIn("rocjitsu-hotswap_lib", argv)

    def test_libhipcxx_with_prim_includes_prim_dev(self):
        argv = self._run_main(["--libhipcxx", "--prim", "--tests"])
        self.assertIn("prim_dev", argv)
        self.assertIn("prim_lib", argv)
        self.assertIn("prim_test", argv)
        self.assertIn("libhipcxx_test", argv)

    def test_libhipcxx_tests_without_prim_includes_prim_dev(self):
        argv = self._run_main(["--libhipcxx", "--tests"])
        self.assertIn("prim_dev", argv)
        self.assertNotIn("prim_test", argv)
        self.assertIn("libhipcxx_test", argv)

    def test_prim_with_dev_includes_libhipcxx_dev(self):
        argv = self._run_main(["--prim", "--dev"])
        self.assertIn("prim_dev", argv)
        self.assertIn("libhipcxx_dev", argv)

    def test_prim_without_dev_omits_libhipcxx(self):
        argv = self._run_main(["--prim"])
        self.assertIn("prim_lib", argv)
        self.assertNotIn("libhipcxx_dev", argv)
        self.assertNotIn("libhipcxx_test", argv)

    def test_libhipcxx_without_tests_omits_prim_dev(self):
        argv = self._run_main(["--libhipcxx"])
        self.assertNotIn("prim_dev", argv)

    def test_clinfo_is_only_added_for_sanity(self):
        base_argv = self._run_main(["--base-only"])
        sanity_argv = self._run_main(["--sanity"])
        self.assertNotIn("core-ocl_run", base_argv)
        self.assertEqual(sanity_argv, base_argv + ["core-ocl_run", "hipify_run"])
        self.assertNotIn("core-ocl_run", self._run_main(["--blas", "--tests"]))

    def test_base_only_on_wsl_includes_wsl_rocdxg(self):
        """WSL needs the libhsakmt WSL build to reach the GPU via /dev/dxg.

        Without it the bare-metal libhsakmt in core-runtime is used and rocminfo
        exits non-zero with no output, because there is no amdgpu driver in the
        guest. Observed on actions/runs/36035911215.
        """
        with mock.patch(
            "platform.release", return_value="6.6.87.2-microsoft-standard-WSL2"
        ):
            argv = self._run_main(["--base-only"])
        self.assertIn("wsl-rocdxg_lib", argv)
        # The ordinary base set must still be requested.
        self.assertIn("core-runtime_lib", argv)

    def test_base_only_off_wsl_excludes_wsl_rocdxg(self):
        with mock.patch("platform.release", return_value="6.8.0-45-generic"):
            argv = self._run_main(["--base-only"])
        self.assertNotIn("wsl-rocdxg_lib", argv)

    def test_dev_flag_adds_dev_pattern_for_selected_artifact(self):
        argv = self._run_main(["--blas", "--dev"])
        self.assertIn("blas_lib", argv)
        self.assertIn("blas_dev", argv)
        self.assertNotIn("blas_test", argv)

    def test_dev_flag_adds_base_dev_patterns(self):
        # Before --dev existed, a narrowed selection could only reach the base
        # _dev components by naming an unrelated flag (--debug-tools, --rpp,
        # ...) or by overlaying them by hand. See issue #9013.
        plain_argv = self._run_main(["--blas"])
        dev_argv = self._run_main(["--blas", "--dev"])
        for pattern in ("amd-llvm_dev", "base_dev", "core-amdsmi_dev"):
            self.assertNotIn(pattern, plain_argv)
            self.assertIn(pattern, dev_argv)

    def test_dev_flag_alone_selects_base_artifacts(self):
        argv = self._run_main(["--dev"])
        self.assertIn("core-runtime_lib", argv)
        self.assertIn("amd-llvm_dev", argv)

    def test_base_only_with_dev_adds_base_dev_patterns(self):
        argv = self._run_main(["--base-only", "--dev"])
        self.assertIn("core-runtime_lib", argv)
        self.assertIn("amd-llvm_dev", argv)

    def test_hipdnn_integration_tests_includes_rocrand(self):
        # The hipdnn_gpu_ref_tests binary links librocrand for GPU tensor data
        # generation, so the test runners must fetch the rand artifact even
        # though --rand was not requested.
        argv = self._run_main(["--hipdnn-integration-tests"])
        self.assertIn("hipdnn-integration-tests_run", argv)
        self.assertIn("rand_lib", argv)


class TestDevComponentPatterns(unittest.TestCase):
    def test_collapses_components_of_one_artifact_into_single_dev_pattern(self):
        self.assertEqual(
            mod._dev_component_patterns(["amd-llvm_run", "amd-llvm_lib", "base_lib"]),
            ["amd-llvm_dev", "base_dev"],
        )

    def test_skips_artifacts_whose_dev_component_is_already_requested(self):
        self.assertEqual(
            mod._dev_component_patterns(["core-hip_lib", "core-hip_dev"]), []
        )


def _tarball_name(
    platform: str, artifact_group: str, version: str, *, tests: bool = False
) -> str:
    """Return a tarball name matching the platform under test."""
    tests_suffix = "-tests" if tests else ""
    return f"therock-dist-{platform}-{artifact_group}{tests_suffix}-{version}.tar.gz"


def _s3_object(
    platform: str,
    artifact_group: str,
    version: str,
    *,
    last_modified: datetime,
    size: int = 0,
    tests: bool = False,
) -> dict:
    """Return a tarball object in the published multi-arch S3 layout."""
    return {
        "Key": mod._multiarch_tarball_s3_key(
            _tarball_name(platform, artifact_group, version, tests=tests)
        ),
        "LastModified": last_modified,
        "Size": size,
    }


class TestMultiarchTarballNamePattern(unittest.TestCase):
    def test_extracts_named_filename_parts(self) -> None:
        test_cases = [
            ("linux", "gfx94X-dcgpu", "7.15.0a20260722"),
            ("windows", "gfx110X-all", "7.15.0rc20260722"),
            ("linux", "gfx90a", "7.15.0.dev0+deadbeef"),
            ("windows", "multiarch", "7.15.0"),
        ]

        for platform, artifact_group, version in test_cases:
            for tests in (False, True):
                with self.subTest(
                    platform=platform, artifact_group=artifact_group, tests=tests
                ):
                    match = mod.MULTIARCH_TARBALL_NAME_PATTERN.fullmatch(
                        _tarball_name(platform, artifact_group, version, tests=tests)
                    )

                    self.assertIsNotNone(match)
                    self.assertEqual(
                        match.groupdict(),
                        {
                            "platform": platform,
                            "artifact_group": artifact_group,
                            "version": version,
                            "tests": "-tests" if tests else None,
                        },
                    )

    def test_rejects_unversioned_filename(self) -> None:
        self.assertIsNone(
            mod.MULTIARCH_TARBALL_NAME_PATTERN.fullmatch(
                "therock-dist-linux-gfx94X-dcgpu-not-a-version.tar.gz"
            )
        )

    def test_parses_sdk_and_tests_variants_of_one_release(self) -> None:
        # The nightly bucket publishes both variants per family per day. The
        # '-tests' one used to be unparseable, which silently hid the test
        # binaries from --latest-release.
        version = "7.15.0a20260722"
        for tests in (False, True):
            with self.subTest(tests=tests):
                parsed = mod.parse_multiarch_tarball_name(
                    _tarball_name("linux", "gfx94X-dcgpu", version, tests=tests)
                )

                self.assertEqual(
                    parsed,
                    mod.MultiarchTarballName(
                        platform="linux",
                        artifact_group="gfx94X-dcgpu",
                        version=version,
                        tests=tests,
                    ),
                )

    def test_parse_rejects_names_that_are_not_tarballs(self) -> None:
        self.assertIsNone(mod.parse_multiarch_tarball_name("index.html"))

    def test_format_round_trips_through_parse(self) -> None:
        for tests in (False, True):
            with self.subTest(tests=tests):
                asset_name = mod.format_multiarch_tarball_name(
                    "windows", "gfx110X-all", "7.15.0rc20260722", tests=tests
                )

                self.assertEqual(
                    asset_name,
                    _tarball_name(
                        "windows", "gfx110X-all", "7.15.0rc20260722", tests=tests
                    ),
                )
                self.assertEqual(
                    mod.parse_multiarch_tarball_name(asset_name).tests, tests
                )


class TestReleaseDiscovery(unittest.TestCase):
    @staticmethod
    def _paginator(*objects: dict) -> mock.Mock:
        paginator = mock.Mock()
        paginator.paginate.return_value = [{"Contents": objects}]
        return paginator

    def test_latest_release_dry_run_discovers_non_test_tarball(self) -> None:
        platform = mod.PLATFORM
        paginator = self._paginator(
            _s3_object(
                platform,
                "gfx94X-dcgpu",
                "7.15.0a20260723",
                last_modified=datetime(2026, 7, 23),
                tests=True,
            ),
            _s3_object(
                platform,
                "gfx94X-dcgpu",
                "7.15.0a20260722",
                last_modified=datetime(2026, 7, 22),
            ),
            _s3_object(
                platform,
                "gfx110X-all",
                "7.15.0a20260723",
                last_modified=datetime(2026, 7, 23),
            ),
        )
        output = io.StringIO()

        with (
            mock.patch.object(
                mod.s3_client, "get_paginator", return_value=paginator
            ) as get_paginator,
            mock.patch("sys.stdout", output),
        ):
            mod.main(
                [
                    "--latest-release",
                    "--artifact-group",
                    "gfx94X-dcgpu",
                    "--dry-run",
                ]
            )

        asset_name = _tarball_name(platform, "gfx94X-dcgpu", "7.15.0a20260722")
        self.assertIn("Found latest release: 7.15.0a20260722", output.getvalue())
        self.assertIn(f"Would download: {asset_name}", output.getvalue())
        get_paginator.assert_called_once_with("list_objects_v2")
        paginator.paginate.assert_called_once_with(
            Bucket=mod.NIGHTLY_TARBALL_BUCKET.name,
            Prefix=mod._multiarch_tarball_s3_key(f"therock-dist-{platform}-"),
        )

    def _nightly_pair_paginator(
        self, platform: str, *, tests_version: Optional[str] = "7.15.0a20260722"
    ) -> mock.Mock:
        """Paginator for one release, optionally without its '-tests' tarball."""
        objects = [
            _s3_object(
                platform,
                "gfx94X-dcgpu",
                "7.15.0a20260722",
                last_modified=datetime(2026, 7, 22),
            )
        ]
        if tests_version is not None:
            objects.append(
                _s3_object(
                    platform,
                    "gfx94X-dcgpu",
                    tests_version,
                    last_modified=datetime(2026, 7, 22),
                    tests=True,
                )
            )
        return self._paginator(*objects)

    def test_latest_release_with_tests_dry_run_reports_both_tarballs(self) -> None:
        # --latest-release downloads whole tarballs, so the test binaries can
        # only come from the release's '-tests' tarball.
        platform = mod.PLATFORM
        paginator = self._nightly_pair_paginator(platform)
        output = io.StringIO()

        with (
            mock.patch.object(mod.s3_client, "get_paginator", return_value=paginator),
            mock.patch("sys.stdout", output),
        ):
            mod.main(
                [
                    "--latest-release",
                    "--artifact-group",
                    "gfx94X-dcgpu",
                    "--tests",
                    "--dry-run",
                ]
            )

        version = "7.15.0a20260722"
        self.assertIn(
            f"Would download: {_tarball_name(platform, 'gfx94X-dcgpu', version)}",
            output.getvalue(),
        )
        self.assertIn(
            "Would download: "
            f"{_tarball_name(platform, 'gfx94X-dcgpu', version, tests=True)}",
            output.getvalue(),
        )

    def test_latest_release_without_tests_skips_tests_tarball(self) -> None:
        platform = mod.PLATFORM
        paginator = self._nightly_pair_paginator(platform)
        output = io.StringIO()

        with (
            mock.patch.object(mod.s3_client, "get_paginator", return_value=paginator),
            mock.patch("sys.stdout", output),
        ):
            mod.main(
                [
                    "--latest-release",
                    "--artifact-group",
                    "gfx94X-dcgpu",
                    "--dry-run",
                ]
            )

        self.assertNotIn("-tests-", output.getvalue())

    def test_latest_release_with_tests_downloads_both_into_output_dir(self) -> None:
        platform = mod.PLATFORM
        version = "7.15.0a20260722"
        output_dir = Path("/fake/therock-test")
        args = argparse.Namespace(
            artifact_group="gfx94X-dcgpu",
            output_dir=output_dir,
            dry_run=False,
            tests=True,
        )

        with (
            mock.patch.object(
                mod.s3_client,
                "get_paginator",
                return_value=self._nightly_pair_paginator(platform),
            ),
            mock.patch.object(mod, "_retrieve_multiarch_tarball") as retrieve_tarball,
            mock.patch("sys.stdout", io.StringIO()),
        ):
            mod.retrieve_artifacts_by_latest_release(args)

        self.assertEqual(
            retrieve_tarball.call_args_list,
            [
                mock.call(
                    mod.NIGHTLY_TARBALL_BUCKET.name,
                    _tarball_name(platform, "gfx94X-dcgpu", version),
                    output_dir,
                ),
                mock.call(
                    mod.NIGHTLY_TARBALL_BUCKET.name,
                    _tarball_name(platform, "gfx94X-dcgpu", version, tests=True),
                    output_dir,
                ),
            ],
        )

    def test_latest_release_with_tests_fails_when_tests_tarball_missing(self) -> None:
        # Installing the SDK tarball alone would only fail much later, when the
        # test runner cannot find any test binaries.
        platform = mod.PLATFORM
        args = argparse.Namespace(
            artifact_group="gfx94X-dcgpu",
            output_dir=Path("/fake/therock-test"),
            dry_run=True,
            tests=True,
        )
        output = io.StringIO()

        with (
            mock.patch.object(
                mod.s3_client,
                "get_paginator",
                return_value=self._nightly_pair_paginator(platform, tests_version=None),
            ),
            mock.patch("sys.stdout", output),
            self.assertRaises(SystemExit) as raised,
        ):
            mod.retrieve_artifacts_by_latest_release(args)

        self.assertEqual(raised.exception.code, 1)
        self.assertIn("No test tarball published", output.getvalue())

    def test_latest_release_with_tests_pins_tests_tarball_to_sdk_version(self) -> None:
        # A newer '-tests' tarball must not be paired with an older SDK one.
        platform = mod.PLATFORM
        args = argparse.Namespace(
            artifact_group="gfx94X-dcgpu",
            output_dir=Path("/fake/therock-test"),
            dry_run=True,
            tests=True,
        )
        output = io.StringIO()

        with (
            mock.patch.object(
                mod.s3_client,
                "get_paginator",
                return_value=self._nightly_pair_paginator(
                    platform, tests_version="7.15.0a20260723"
                ),
            ),
            mock.patch("sys.stdout", output),
            self.assertRaises(SystemExit),
        ):
            mod.retrieve_artifacts_by_latest_release(args)

        self.assertNotIn("7.15.0a20260723", output.getvalue())

    def test_fetch_and_sort_nightly_releases_selects_requested_variant(self) -> None:
        platform = mod.PLATFORM
        paginator = self._nightly_pair_paginator(platform)

        with mock.patch.object(mod.s3_client, "get_paginator", return_value=paginator):
            sdk_releases = mod._fetch_and_sort_nightly_releases(
                "gfx94X-dcgpu", platform
            )
            tests_releases = mod._fetch_and_sort_nightly_releases(
                "gfx94X-dcgpu", platform, tests=True
            )

        self.assertEqual(
            [release["asset_name"] for release in sdk_releases],
            [_tarball_name(platform, "gfx94X-dcgpu", "7.15.0a20260722")],
        )
        self.assertEqual(
            [release["asset_name"] for release in tests_releases],
            [_tarball_name(platform, "gfx94X-dcgpu", "7.15.0a20260722", tests=True)],
        )
        self.assertTrue(tests_releases[0]["tests"])

    def test_discover_latest_release_can_resolve_tests_tarball(self) -> None:
        platform = mod.PLATFORM
        paginator = self._nightly_pair_paginator(platform)

        with mock.patch.object(mod.s3_client, "get_paginator", return_value=paginator):
            result = mod.discover_latest_release("gfx94X-dcgpu", platform, tests=True)

        self.assertEqual(
            result,
            (
                "7.15.0a20260722",
                _tarball_name(platform, "gfx94X-dcgpu", "7.15.0a20260722", tests=True),
            ),
        )

    def test_has_nightly_release_tests_tarball(self) -> None:
        platform = mod.PLATFORM
        paginator = self._nightly_pair_paginator(platform)

        with mock.patch.object(mod.s3_client, "get_paginator", return_value=paginator):
            self.assertTrue(
                mod.has_nightly_release_tests_tarball(
                    "gfx94X-dcgpu", "7.15.0a20260722", platform
                )
            )
            self.assertFalse(
                mod.has_nightly_release_tests_tarball(
                    "gfx94X-dcgpu", "7.15.0a20260721", platform
                )
            )

    def test_discovery_supports_linux_and_windows_tarballs(self) -> None:
        version = "7.15.0a20260722"
        for platform in ("linux", "windows"):
            asset_name = _tarball_name(platform, "gfx94X-dcgpu", version)
            paginator = self._paginator(
                _s3_object(
                    platform,
                    "gfx94X-dcgpu",
                    version,
                    last_modified=datetime(2026, 7, 22),
                )
            )

            with mock.patch.object(
                mod.s3_client, "get_paginator", return_value=paginator
            ):
                result = mod.discover_latest_release("gfx94X-dcgpu", platform)

            self.assertEqual(result, (version, asset_name))

    def test_nightly_release_dry_run_reports_s3_location_and_asset(self) -> None:
        version = "7.15.0a20260722"
        asset_name = _tarball_name(mod.PLATFORM, "gfx94X-dcgpu", version)
        expected_s3_uri = (
            f"s3://{mod.NIGHTLY_TARBALL_BUCKET.name}/"
            f"{mod._multiarch_tarball_s3_key(asset_name)}"
        )
        output = io.StringIO()

        with mock.patch("sys.stdout", output):
            mod.main(
                [
                    "--release",
                    version,
                    "--artifact-group",
                    "gfx94X-dcgpu",
                    "--dry-run",
                ]
            )

        self.assertIn(f"Would download: {expected_s3_uri}", output.getvalue())
        self.assertIn(f"asset {asset_name}", output.getvalue())

    def test_multiarch_tarball_downloads_selected_s3_object(self) -> None:
        asset_name = _tarball_name(mod.PLATFORM, "gfx94X-dcgpu", "7.15.0a20260722")
        expected_key = mod._multiarch_tarball_s3_key(asset_name)

        def write_tarball(_, __, file) -> None:
            file.write(b"tarball contents")

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            with (
                mock.patch.object(
                    mod.s3_client, "download_fileobj", side_effect=write_tarball
                ) as download_fileobj,
                mock.patch.object(mod, "_untar_files") as untar_files,
            ):
                mod._retrieve_multiarch_tarball(
                    mod.NIGHTLY_TARBALL_BUCKET.name,
                    asset_name,
                    output_dir,
                )

            self.assertEqual(
                (output_dir / asset_name).read_bytes(), b"tarball contents"
            )
            bucket, key, _ = download_fileobj.call_args.args
            self.assertEqual(bucket, mod.NIGHTLY_TARBALL_BUCKET.name)
            self.assertEqual(key, expected_key)
            untar_files.assert_called_once_with(output_dir, output_dir / asset_name)

    def test_dev_release_uses_dev_multiarch_tarball_bucket(self) -> None:
        version = "7.15.0.dev0+deadbeef"
        output_dir = Path("/fake/therock-test")
        asset_name = _tarball_name(mod.PLATFORM, "gfx94X-dcgpu", version)
        args = argparse.Namespace(
            artifact_group="gfx94X-dcgpu",
            output_dir=output_dir,
            release=version,
            dry_run=False,
        )
        output = io.StringIO()

        with (
            mock.patch.object(mod, "_retrieve_multiarch_tarball") as retrieve_tarball,
            mock.patch("sys.stdout", output),
        ):
            mod.retrieve_artifacts_by_release(args)

        retrieve_tarball.assert_called_once_with(
            mod.DEV_TARBALL_BUCKET.name,
            asset_name,
            output_dir,
        )
        self.assertIn(
            f"Retrieving dev multi-arch artifacts from "
            f"s3://{mod.DEV_TARBALL_BUCKET.name}/{mod.MULTIARCH_TARBALL_S3_PREFIX}/",
            output.getvalue(),
        )

    def test_extract_version_reads_both_tarball_variants(self) -> None:
        # Both tarballs of a release carry its version; '-tests' is a variant
        # marker, not part of the artifact group.
        version = "7.15.0a20260723"
        for tests in (False, True):
            with self.subTest(tests=tests):
                self.assertEqual(
                    mod.extract_version_from_asset_name(
                        _tarball_name(
                            mod.PLATFORM, "gfx94X-dcgpu", version, tests=tests
                        ),
                        "gfx94X-dcgpu",
                        mod.PLATFORM,
                    ),
                    version,
                )

    def test_extract_version_rejects_other_artifact_groups(self) -> None:
        self.assertIsNone(
            mod.extract_version_from_asset_name(
                _tarball_name(mod.PLATFORM, "gfx94X-dcgpu", "7.15.0a20260723"),
                "gfx110X-all",
                mod.PLATFORM,
            )
        )
        # '-tests' is stripped from the group, so it never matches a group
        # name that literally ends in '-tests'.
        self.assertIsNone(
            mod.extract_version_from_asset_name(
                _tarball_name(
                    mod.PLATFORM, "gfx94X-dcgpu", "7.15.0a20260723", tests=True
                ),
                "gfx94X-dcgpu-tests",
                mod.PLATFORM,
            )
        )

    def test_list_available_nightly_gpu_families_ignores_test_tarballs(
        self,
    ) -> None:
        for platform in ("linux", "windows"):
            paginator = self._paginator(
                _s3_object(
                    platform,
                    "gfx94X-dcgpu",
                    "7.15.0a20260723",
                    last_modified=datetime(2026, 7, 23),
                ),
                _s3_object(
                    platform,
                    "gfx94X-dcgpu",
                    "7.15.0a20260723",
                    last_modified=datetime(2026, 7, 23),
                    tests=True,
                ),
                _s3_object(
                    platform,
                    "multiarch",
                    "7.15.0a20260723",
                    last_modified=datetime(2026, 7, 23),
                ),
                # A family with only a '-tests' tarball is not installable.
                _s3_object(
                    platform,
                    "gfx110X-all",
                    "7.15.0a20260723",
                    last_modified=datetime(2026, 7, 23),
                    tests=True,
                ),
            )
            with mock.patch.object(
                mod.s3_client, "get_paginator", return_value=paginator
            ):
                families = mod.list_available_nightly_gpu_families(platform)

            self.assertEqual(families, {"gfx94X-dcgpu", "multiarch"})

    def test_stable_release_uses_last_modified_for_ordering(self) -> None:
        paginator = self._paginator(
            _s3_object(
                mod.PLATFORM,
                "gfx94X-dcgpu",
                "7.15.0",
                last_modified=datetime(2026, 7, 22),
            ),
            _s3_object(
                mod.PLATFORM,
                "gfx94X-dcgpu",
                "7.16.0",
                last_modified=datetime(2026, 7, 23),
            ),
        )

        with mock.patch.object(mod.s3_client, "get_paginator", return_value=paginator):
            releases = mod._fetch_and_sort_nightly_releases("gfx94X-dcgpu")

        self.assertEqual(
            [release["version"] for release in releases],
            ["7.16.0", "7.15.0"],
        )
        self.assertEqual(releases[0]["last_modified"], datetime(2026, 7, 23))


def _make_run_id_args(**overrides) -> argparse.Namespace:
    """Return a minimal args namespace suitable for retrieve_artifacts_by_run_id."""
    defaults = dict(
        run_id="12345",
        artifact_group="gfx110X-all",
        output_dir=Path("/fake/therock-test"),
        # Non-empty amdgpu_targets skips the expand_families call.
        amdgpu_targets="gfx1100",
        dry_run=False,
        run_github_repo=None,
        base_only=False,
        sanity=False,
        aqlprofile=False,
        blas=False,
        debug_tools=False,
        fft=False,
        hipdnn=False,
        hipdnn_integration_tests=False,
        hipdnn_samples=False,
        hipfile=False,
        hrr=False,
        miopen=False,
        miopenprovider=False,
        hipkernelprovider=False,
        hiptensor=False,
        hipblasltprovider=False,
        prim=False,
        rand=False,
        rccl=False,
        rocshmem=False,
        mpi=False,
        rocdecode=False,
        rocjpeg=False,
        rocjitsu=False,
        mirage=False,
        rocprofiler_compute=False,
        rocprofiler_sdk=False,
        rocprofiler_systems=False,
        rocprofiler_systems_examples=False,
        rocrtst=False,
        hip_tests=False,
        rocalution=False,
        kfdtest=False,
        rocwmma=False,
        rpp=False,
        solver=False,
        sparse=False,
        libhipcxx=False,
        hipthreads=False,
        dev=False,
        tests=False,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _captured_fetch_argv(args: argparse.Namespace) -> list[str]:
    """Run retrieve_artifacts_by_run_id and return the argv passed to fetch_artifacts_main."""
    with mock.patch.object(mod, "fetch_artifacts_main") as mock_fetch:
        mod.retrieve_artifacts_by_run_id(args)
        (argv,), _ = mock_fetch.call_args
    return argv


class TestDebugToolsAmdLlvmDev(unittest.TestCase):
    """Tests that --debug-tools pulls amd-llvm_dev (required for rocgdb testing)."""

    def test_debug_tools_includes_amd_llvm_dev(self) -> None:
        argv = _captured_fetch_argv(_make_run_id_args(debug_tools=True))
        self.assertIn("amd-llvm_dev", argv)


class TestRocprofilerSystemsHipfile(unittest.TestCase):
    """--rocprofiler-systems fetches hipfile for sample-time dlopen telemetry."""

    def test_rocprofiler_systems_includes_hipfile(self) -> None:
        argv = _captured_fetch_argv(_make_run_id_args(rocprofiler_systems=True))
        self.assertIn("hipfile_lib", argv)
        self.assertIn("sysdeps-util-linux_lib", argv)

    def test_rocprofiler_systems_examples_includes_hipfile(self) -> None:
        argv = _captured_fetch_argv(
            _make_run_id_args(rocprofiler_systems_examples=True)
        )
        self.assertIn("hipfile_lib", argv)
        self.assertIn("sysdeps-util-linux_lib", argv)


class TestUntarFiles(unittest.TestCase):
    def test_rejects_artifact_that_overwrites_file_outside_destination(self):
        # We explicitly use filter="tar" to preserve packaged metadata.
        # It still rejects writes outside the destination, as tested here:
        # https://docs.python.org/3/library/tarfile.html#tarfile.tar_filter
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            outside = root / "outside"
            outside.write_bytes(b"original")
            archive = root / "package.tar"
            with tarfile.open(archive, "w") as tf:
                member = tarfile.TarInfo("../outside")
                member.size = 7
                tf.addfile(member, io.BytesIO(b"changed"))
            with self.assertRaises(tarfile.FilterError):
                mod._untar_files(root / "output", archive)
            self.assertEqual(outside.read_bytes(), b"original")
            self.assertTrue(archive.exists())


if __name__ == "__main__":
    unittest.main()
