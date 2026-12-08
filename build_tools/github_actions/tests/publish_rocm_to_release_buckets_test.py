#!/usr/bin/env python
"""Unit tests for publish_rocm_to_release_buckets.py."""

import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent.parent))
sys.path.insert(0, os.fspath(Path(__file__).parents[2] / "packaging" / "linux"))

import build_repo_setup_package
import compute_rocm_package_version
from get_url_repo_params import nightly_sub_folder, parse_build_date
from github_actions.publish_rocm_to_release_buckets import main
from _therock_utils.storage_backend import LocalStorageBackend
from _therock_utils.storage_location import StorageLocation
from _therock_utils.workflow_outputs import WorkflowOutputRoot


class TestPublishRocmToReleaseBuckets(unittest.TestCase):
    """Tests for the main() CLI entry point."""

    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_directory")
    def test_dev_linux_copies_tarballs_and_python(self, mock_copy):
        mock_copy.return_value = 2
        main(
            [
                "--run-id",
                "123",
                "--platform",
                "linux",
                "--release-type",
                "dev",
                "--skip-native-packages",
                "--dry-run",
            ]
        )

        # Calls: tarballs, python -> v4/whl
        self.assertEqual(mock_copy.call_count, 2)
        # First call: tarballs
        tarball_source, tarball_dest = mock_copy.call_args_list[0].args
        self.assertEqual(tarball_source.bucket, "therock-dev-artifacts")
        self.assertEqual(tarball_source.relative_path, "123-linux/tarballs")
        self.assertEqual(tarball_dest.bucket, "therock-repo-amd-dev-core")
        self.assertEqual(tarball_dest.relative_path, "v5/rocm/core/tarball")
        # Python packages publish directly
        python_source, python_dest = mock_copy.call_args_list[1].args
        self.assertEqual(python_source.bucket, "therock-dev-artifacts")
        self.assertEqual(python_source.relative_path, "123-linux/python")
        self.assertEqual(python_dest.bucket, "therock-dev-python")
        self.assertEqual(python_dest.relative_path, "v4/whl")

    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_directory")
    def test_nightly_windows_copies_to_correct_buckets(self, mock_copy):
        mock_copy.return_value = 1
        main(
            [
                "--run-id",
                "99",
                "--platform",
                "windows",
                "--release-type",
                "nightly",
                "--dry-run",
            ]
        )

        tarball_source, tarball_dest = mock_copy.call_args_list[0].args
        self.assertEqual(tarball_source.bucket, "therock-nightly-artifacts")
        self.assertEqual(tarball_source.relative_path, "99-windows/tarballs")
        self.assertEqual(tarball_dest.bucket, "therock-repo-amd-nightly-core")
        self.assertEqual(tarball_dest.relative_path, "v5/rocm/core/tarball")

        python_source, python_dest = mock_copy.call_args_list[1].args
        self.assertEqual(python_source.bucket, "therock-nightly-artifacts")
        self.assertEqual(python_source.relative_path, "99-windows/python")
        self.assertEqual(python_dest.bucket, "therock-nightly-python")

    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_directory")
    def test_dev_linux_copies_native_packages(self, mock_copy):
        mock_copy.return_value = 2
        main(
            [
                "--run-id",
                "123",
                "--platform",
                "linux",
                "--release-type",
                "dev",
                "--dry-run",
            ]
        )

        # Calls: tarballs, python -> v4/whl, deb, rpm, amd-repo-setup packages
        self.assertEqual(mock_copy.call_count, 5)
        # deb packages
        deb_source, deb_dest = mock_copy.call_args_list[2].args
        self.assertEqual(deb_source.bucket, "therock-dev-artifacts")
        self.assertEqual(deb_source.relative_path, "123-linux/packages/deb")
        self.assertEqual(deb_dest.bucket, "therock-repo-amd-dev-core")
        self.assertRegex(
            deb_dest.relative_path, r"^v5/rocm/core/packages/deb/\d{8}-123$"
        )
        # rpm packages
        rpm_source, rpm_dest = mock_copy.call_args_list[3].args
        self.assertEqual(rpm_source.bucket, "therock-dev-artifacts")
        self.assertEqual(rpm_source.relative_path, "123-linux/packages/rpm")
        self.assertEqual(rpm_dest.bucket, "therock-repo-amd-dev-core")
        self.assertRegex(
            rpm_dest.relative_path, r"^v5/rocm/core/packages/rpm/\d{8}-123$"
        )

    def _native_package_folders(self, mock_copy, *extra_args):
        mock_copy.return_value = 2
        main(
            [
                "--run-id",
                "123",
                "--platform",
                "linux",
                "--release-type",
                "nightly",
                "--dry-run",
                *extra_args,
            ]
        )
        # Calls: tarballs, python, deb, rpm, amd-repo-setup packages
        return [mock_copy.call_args_list[i].args[1].relative_path for i in (2, 3)]

    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_directory")
    def test_build_date_names_the_native_package_folders(self, mock_copy):
        # A run that crosses midnight: the setup package was built with the
        # run's build date, so the repository must be published under the same
        # folder, not under the date at publish time.
        folders = self._native_package_folders(mock_copy, "--build-date", "20200101")

        setup_package_folder = nightly_sub_folder(
            "123", today=parse_build_date("20200101")
        )
        self.assertEqual(
            folders,
            [
                f"v5/rocm/core/packages/deb/{setup_package_folder}",
                f"v5/rocm/core/packages/rpm/{setup_package_folder}",
            ],
        )

    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_directory")
    def test_empty_build_date_means_today(self, mock_copy):
        folders = self._native_package_folders(mock_copy, "--build-date", "")

        for folder in folders:
            self.assertRegex(folder, r"/\d{8}-123$")

    def test_rejects_a_malformed_build_date(self):
        for bad in ("2020010", "20201332", "x"):
            with self.subTest(build_date=bad):
                with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                    main(
                        [
                            "--run-id",
                            "123",
                            "--release-type",
                            "nightly",
                            "--build-date",
                            bad,
                            "--dry-run",
                        ]
                    )

    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_directory")
    def test_repo_setup_packages_go_to_the_stream_core_bucket(self, mock_copy):
        mock_copy.return_value = 2
        cases = [
            ("dev", "therock-dev-artifacts", "therock-repo-amd-dev-core"),
            ("nightly", "therock-nightly-artifacts", "therock-repo-amd-nightly-core"),
            ("prerelease", "therock-prerelease-artifacts", "therock-repo-amd-rc-core"),
        ]
        for release_type, source_bucket, dest_bucket in cases:
            with self.subTest(release_type=release_type):
                mock_copy.reset_mock()
                main(
                    [
                        "--run-id",
                        "123",
                        "--platform",
                        "linux",
                        "--release-type",
                        release_type,
                        "--build-date",
                        "20260102",
                        "--dry-run",
                    ]
                )

                # Last call, after the package repositories.
                source, dest = mock_copy.call_args_list[-1].args
                self.assertEqual(source.bucket, source_bucket)
                self.assertEqual(source.relative_path, "123-linux/amd-repo-setup")
                self.assertEqual(dest.bucket, dest_bucket)
                self.assertEqual(dest.relative_path, "v5/amd-repo-setup")
                # Only the packages are copied (outside prerelease, only those
                # built on the build date), and a published package is never
                # replaced by default.
                include = (
                    ["*.deb", "*.rpm"]
                    if release_type == "prerelease"
                    else ["*~20260102*.deb", "*~dev20260102*.deb", "*~20260102*.rpm"]
                )
                self.assertEqual(
                    mock_copy.call_args_list[-1].kwargs,
                    {"include": include, "skip_existing": True},
                )

    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_directory")
    def test_windows_copies_native_msi_packages(self, mock_copy):
        mock_copy.return_value = 1
        main(
            [
                "--run-id",
                "99",
                "--platform",
                "windows",
                "--release-type",
                "nightly",
                "--dry-run",
            ]
        )
        # Calls: tarballs, python, msi (3 calls)
        self.assertEqual(mock_copy.call_count, 3)
        # msi packages are the last call
        msi_source, msi_dest = mock_copy.call_args_list[2].args
        self.assertEqual(msi_source.bucket, "therock-nightly-artifacts")
        self.assertEqual(msi_source.relative_path, "99-windows/packages/msi")
        self.assertEqual(msi_dest.bucket, "therock-repo-amd-nightly-core")
        self.assertRegex(
            msi_dest.relative_path, r"^v5/rocm/core/windows-installers/win11/\d{8}-99$"
        )

    def test_prerelease_msi_publish_preserves_release_index(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            staging = Path(temp_dir)
            destination = staging / "v5/rocm/core/windows-installers/win11"
            destination.mkdir(parents=True)
            index = destination / "index.html"
            index.write_text("release bucket index", encoding="utf-8")

            for run_id, filename in (("101", "rocm-rc1.msi"), ("102", "rocm-rc2.msi")):
                root = WorkflowOutputRoot("unused", "", run_id, "windows")
                for location, name in (
                    (root.tarballs(), "rocm.tar.gz"),
                    (root.python_packages(), "rocm_sdk_core-10.1.0-py3-none-any.whl"),
                    (root.native_windows_packages("msi"), filename),
                ):
                    source = location.local_path(staging)
                    source.mkdir(parents=True)
                    (source / name).write_bytes(b"package")
                artifact_dir = root.native_windows_packages("msi").local_path(staging)
                (artifact_dir / "index.html").write_text(filename, encoding="utf-8")

                with mock.patch(
                    "github_actions.publish_rocm_to_release_buckets.create_storage_backend",
                    return_value=LocalStorageBackend(staging_dir=staging),
                ):
                    main(
                        [
                            "--run-id",
                            run_id,
                            "--platform",
                            "windows",
                            "--release-type",
                            "prerelease",
                        ]
                    )

            self.assertEqual(index.read_text(encoding="utf-8"), "release bucket index")
            self.assertEqual(
                {path.name for path in destination.iterdir()},
                {"index.html", "rocm-rc1.msi", "rocm-rc2.msi"},
            )

    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_directory")
    def test_raises_when_no_tarballs_found(self, mock_copy):
        mock_copy.return_value = 0
        with self.assertRaises(FileNotFoundError):
            main(
                [
                    "--run-id",
                    "123",
                    "--platform",
                    "linux",
                    "--release-type",
                    "dev",
                    "--dry-run",
                ]
            )

    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_directory")
    def test_asan_skips_python_packages_in_legacy_mode(self, mock_copy):
        mock_copy.return_value = 2
        main(
            [
                "--run-id",
                "123",
                "--platform",
                "linux",
                "--release-type",
                "dev",
                "--build-variant",
                "asan",
                "--skip-native-packages",
                "--dry-run",
            ]
        )

        # Only tarballs copied (python skipped in legacy mode for ASAN isolation)
        self.assertEqual(mock_copy.call_count, 1)
        tarball_source, tarball_dest = mock_copy.call_args_list[0].args
        self.assertEqual(tarball_source.relative_path, "123-linux/tarballs")
        # ASAN tarballs go to separate folder
        self.assertEqual(tarball_dest.bucket, "therock-repo-amd-dev-core")
        self.assertEqual(tarball_dest.relative_path, "v5/rocm/core/tarball-asan")

    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_file")
    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.list_files")
    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_directory")
    def test_structured_places_rocm_packages_in_package_dirs(
        self, mock_copy_dir, mock_list, mock_copy_file
    ):
        # Structured multi-arch: python packages go into per-package dirs via
        # list_files + copy_file, not the flat copy_directory.
        mock_copy_dir.return_value = 2  # tarballs still use copy_directory
        mock_list.return_value = [
            StorageLocation(
                "therock-dev-artifacts",
                "123-linux/python/rocm_sdk_core-7.13.0-py3-none-linux_x86_64.whl",
            ),
            StorageLocation(
                "therock-dev-artifacts", "123-linux/python/rocm-7.13.0.tar.gz"
            ),
            StorageLocation(
                "therock-dev-artifacts",
                "123-linux/python/rocm_sdk_device_gfx1100-7.13.0-py3-none-linux_x86_64.whl",
            ),
            # Non-accepted artifact in the listing must be ignored.
            StorageLocation("therock-dev-artifacts", "123-linux/python/index.html"),
        ]
        main(
            [
                "--run-id",
                "123",
                "--platform",
                "linux",
                "--release-type",
                "dev",
                "--structured",
                "--skip-native-packages",
                "--dry-run",
            ]
        )

        dest_by_src = {
            call.args[0].relative_path: call.args[1].relative_path
            for call in mock_copy_file.call_args_list
        }
        self.assertNotIn("123-linux/python/index.html", dest_by_src)
        self.assertEqual(
            dest_by_src[
                "123-linux/python/rocm_sdk_core-7.13.0-py3-none-linux_x86_64.whl"
            ],
            "v5/rocm/core/whl-next/rocm-sdk-core/"
            "rocm_sdk_core-7.13.0-py3-none-linux_x86_64.whl",
        )
        self.assertEqual(
            dest_by_src["123-linux/python/rocm-7.13.0.tar.gz"],
            "v5/rocm/core/whl-next/rocm/rocm-7.13.0.tar.gz",
        )
        self.assertEqual(
            dest_by_src[
                "123-linux/python/rocm_sdk_device_gfx1100-7.13.0-py3-none-linux_x86_64.whl"
            ],
            "v5/rocm/core/whl-next/rocm-sdk-device-gfx1100/"
            "rocm_sdk_device_gfx1100-7.13.0-py3-none-linux_x86_64.whl",
        )
        # Destination bucket is the Core product bucket.
        for call in mock_copy_file.call_args_list:
            self.assertEqual(call.args[1].bucket, "therock-repo-amd-dev-core")

    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_directory")
    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_file")
    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.list_files")
    def test_structured_python_index(self, mock_list, mock_copy_file, mock_copy_dir):
        # Index is computed from --index-type and --build-variant.
        test_cases = [
            ("release", None, "whl-next"),
            ("release", "whl", "whl"),
            ("asan-debug", None, "whl-next-asan"),
            ("host-asan", None, "whl-next-asan"),
        ]
        for build_variant, index_type, expected_index in test_cases:
            with self.subTest(build_variant=build_variant, index_type=index_type):
                mock_copy_dir.reset_mock()
                mock_copy_file.reset_mock()
                mock_list.reset_mock()
                mock_copy_dir.return_value = 2  # tarballs
                mock_list.return_value = [
                    StorageLocation(
                        "therock-dev-artifacts",
                        "123-linux/python/rocm_sdk_core-7.13.0-py3-none-linux_x86_64.whl",
                    ),
                ]
                args = [
                    "--run-id",
                    "123",
                    "--platform",
                    "linux",
                    "--release-type",
                    "dev",
                    "--structured",
                    "--build-variant",
                    build_variant,
                    "--skip-native-packages",
                    "--dry-run",
                ]
                if index_type:
                    args.extend(["--index-type", index_type])
                main(args)
                _, dest = mock_copy_file.call_args_list[0].args
                self.assertEqual(
                    dest.relative_path,
                    f"v5/rocm/core/{expected_index}/rocm-sdk-core/"
                    "rocm_sdk_core-7.13.0-py3-none-linux_x86_64.whl",
                )

        # Unsupported combinations fail before anything is copied, so the job
        # does not report success: ASAN is only published to whl-next-asan, and
        # variants without release paths yet (e.g. tsan) are not published.
        rejected_cases = [
            (
                ["--build-variant", "asan", "--index-type", "whl"],
                "only published to whl-next",
            ),
            (["--build-variant", "tsan"], "not supported for publishing yet"),
        ]
        for extra_args, message in rejected_cases:
            with self.subTest(extra_args=extra_args):
                mock_copy_dir.reset_mock()
                mock_copy_file.reset_mock()
                with (
                    mock.patch("sys.stderr", new_callable=io.StringIO) as stderr,
                    self.assertRaises(SystemExit) as exit_ctx,
                ):
                    main(
                        [
                            "--run-id",
                            "123",
                            "--platform",
                            "linux",
                            "--release-type",
                            "dev",
                            "--structured",
                            "--dry-run",
                            *extra_args,
                        ]
                    )
                self.assertEqual(exit_ctx.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
                mock_copy_dir.assert_not_called()
                mock_copy_file.assert_not_called()

    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_directory")
    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_file")
    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.list_files")
    def test_structured_raises_when_no_python_packages(
        self, mock_list, mock_copy_file, mock_copy_dir
    ):
        mock_copy_dir.return_value = 2  # tarballs succeed
        mock_list.return_value = []
        with self.assertRaises(FileNotFoundError):
            main(
                [
                    "--run-id",
                    "123",
                    "--platform",
                    "linux",
                    "--release-type",
                    "dev",
                    "--structured",
                    "--skip-native-packages",
                    "--dry-run",
                ]
            )

    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_directory")
    def test_asan_native_packages_use_separate_path(self, mock_copy):
        mock_copy.return_value = 2
        main(
            [
                "--run-id",
                "123",
                "--platform",
                "linux",
                "--release-type",
                "dev",
                "--build-variant",
                "asan",
                "--dry-run",
            ]
        )

        # Calls: tarballs, deb, rpm (python skipped in legacy mode for ASAN)
        self.assertEqual(mock_copy.call_count, 3)
        # deb packages go to packages-asan path
        deb_source, deb_dest = mock_copy.call_args_list[1].args
        self.assertEqual(deb_source.relative_path, "123-linux/packages/deb")
        self.assertEqual(deb_dest.bucket, "therock-repo-amd-dev-core")
        self.assertRegex(
            deb_dest.relative_path,
            r"^v5/rocm/core/packages-asan/deb/\d{8}-123$",
        )
        # rpm packages go to packages-asan path
        rpm_source, rpm_dest = mock_copy.call_args_list[2].args
        self.assertEqual(rpm_source.relative_path, "123-linux/packages/rpm")
        self.assertEqual(rpm_dest.bucket, "therock-repo-amd-dev-core")
        self.assertRegex(
            rpm_dest.relative_path,
            r"^v5/rocm/core/packages-asan/rpm/\d{8}-123$",
        )

    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_directory")
    def test_asan_debug_publishes_same_as_asan(self, mock_copy):
        # 'asan-debug' is a build_variant_suffix alias for 'asan' (see
        # amdgpu_family_matrix.py) — it must publish to the same tarball-asan
        # path and skip python packages in legacy mode, exactly like 'asan'.
        mock_copy.return_value = 2
        main(
            [
                "--run-id",
                "123",
                "--platform",
                "linux",
                "--release-type",
                "dev",
                "--build-variant",
                "asan-debug",
                "--skip-native-packages",
                "--dry-run",
            ]
        )

        # Only tarballs (python skipped in legacy mode for ASAN)
        self.assertEqual(mock_copy.call_count, 1)
        tarball_source, tarball_dest = mock_copy.call_args_list[0].args
        self.assertEqual(tarball_source.relative_path, "123-linux/tarballs")
        self.assertEqual(tarball_dest.bucket, "therock-repo-amd-dev-core")
        self.assertEqual(tarball_dest.relative_path, "v5/rocm/core/tarball-asan")

    @mock.patch("_therock_utils.storage_backend.S3StorageBackend.copy_directory")
    def test_host_asan_variants_publish_same_as_asan(self, mock_copy):
        # host-asan and host-asan-debug are also ASAN-family variants and are
        # assumed to publish to the same "-asan" paths as full ASAN (see the
        # ASSUMPTION note on _is_asan_variant — unverified against a real
        # host-asan publish run, since nothing calls this script with
        # "host-asan" today).
        for build_variant in ("host-asan", "host-asan-debug"):
            with self.subTest(build_variant=build_variant):
                mock_copy.reset_mock()
                mock_copy.return_value = 2
                main(
                    [
                        "--run-id",
                        "123",
                        "--platform",
                        "linux",
                        "--release-type",
                        "dev",
                        "--build-variant",
                        build_variant,
                        "--skip-native-packages",
                        "--dry-run",
                    ]
                )

                # Only tarballs (python skipped in legacy mode for ASAN)
                self.assertEqual(mock_copy.call_count, 1)
                tarball_source, tarball_dest = mock_copy.call_args_list[0].args
                self.assertEqual(tarball_source.relative_path, "123-linux/tarballs")
                self.assertEqual(
                    tarball_dest.relative_path, "v5/rocm/core/tarball-asan"
                )


class TestRepoSetupPackagesArePublished(unittest.TestCase):
    """The amd-repo-setup packages are published to `v5/amd-repo-setup/`.

    These tests drive main() with a real `LocalStorageBackend` and assert the
    files on disk; the rest of this module mocks the copy. The local backend
    ignores the bucket, which `test_repo_setup_packages_go_to_the_stream_core_bucket`
    covers.
    """

    # One package per distro, under the builder's file names.
    NIGHTLY_111 = (
        "ubuntu2404/amd-repo-setup_10.1.0~20260101-111~ubuntu2404_all.deb",
        "rhel10/amd-repo-setup-10.1.0~20260101-111.nightly.el10.noarch.rpm",
    )
    NIGHTLY_222 = (
        "ubuntu2404/amd-repo-setup_10.1.0~20260101-222~ubuntu2404_all.deb",
        "rhel10/amd-repo-setup-10.1.0~20260101-222.nightly.el10.noarch.rpm",
    )
    RC = (
        "ubuntu2404/amd-repo-setup_10.1.0~pre3-1~ubuntu2404_all.deb",
        "rhel10/amd-repo-setup-10.1.0~rc3-1.rc.el10.noarch.rpm",
    )

    def setUp(self):
        self.staging = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.staging, ignore_errors=True)

    def _write(self, rel_path, contents=b"CONTENTS"):
        path = self.staging / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)

    def _publish(
        self,
        release_type,
        run_id,
        packages,
        *extra_args,
        contents=b"X",
        build_date="20260101",
    ):
        """Seed one run's outputs, run the real publish, return what it wrote.

        Returns the published paths below `v5/`, relative to the staging
        root; the local backend maps every bucket onto it.
        """
        root = WorkflowOutputRoot("unused", "", run_id, "linux")
        # main() fails if a run has no tarball or Python package.
        self._write(
            root.tarball("therock-dist-linux-gfx94X-dcgpu-10.1.0.tar.gz").relative_path
        )
        self._write(
            f"{root.python_packages().relative_path}/rocm_sdk_core-10.1.0-py3-none-any.whl"
        )
        self._write(
            f"{root.native_linux_packages('deb').relative_path}/dists/stable/Release"
        )
        self._write(
            f"{root.native_linux_packages('rpm').relative_path}/x86_64/repodata/repomd.xml"
        )
        for package in packages:
            self._write(
                f"{root.repo_setup_packages().relative_path}/{package}", contents
            )
        # The artifacts bucket indexes each run's folders. Those pages list one
        # run's packages, so they must not be published.
        for package in packages:
            distro = package.split("/")[0]
            self._write(
                f"{root.repo_setup_packages().relative_path}/{distro}/index.html"
            )
        if packages:
            self._write(f"{root.repo_setup_packages().relative_path}/index.html")

        with mock.patch(
            "github_actions.publish_rocm_to_release_buckets.create_storage_backend",
            return_value=LocalStorageBackend(staging_dir=self.staging),
        ):
            main(
                [
                    "--run-id",
                    run_id,
                    "--platform",
                    "linux",
                    "--release-type",
                    release_type,
                    "--build-date",
                    build_date,
                    *extra_args,
                ]
            )
        return {
            p.relative_to(self.staging).as_posix()
            for p in (self.staging / "v5").rglob("*")
            if p.is_file()
        }

    @staticmethod
    def _below(written, prefix):
        return {p for p in written if p.startswith(prefix)}

    def test_publishes_the_packages_beside_the_repositories(self):
        cases = {
            "nightly": (self.NIGHTLY_111, "20260101-111/"),
            "prerelease": (self.RC, ""),
        }
        for release_type, (packages, build_folder) in cases.items():
            with self.subTest(release_type=release_type):
                self.setUp()
                written = self._publish(release_type, "111", packages)

                self.assertEqual(
                    self._below(written, "v5/amd-repo-setup/"),
                    {f"v5/amd-repo-setup/{p}" for p in packages},
                )
                self.assertEqual(
                    self._below(written, "v5/rocm/core/packages/"),
                    {
                        f"v5/rocm/core/packages/deb/{build_folder}dists/stable/Release",
                        f"v5/rocm/core/packages/rpm/{build_folder}x86_64/repodata/repomd.xml",
                    },
                )

    def test_each_nightly_build_adds_its_own_package(self):
        self._publish("nightly", "111", self.NIGHTLY_111, contents=b"RUN-1")
        written = self._publish("nightly", "222", self.NIGHTLY_222, contents=b"RUN-2")

        self.assertEqual(
            self._below(written, "v5/amd-repo-setup/"),
            {f"v5/amd-repo-setup/{p}" for p in self.NIGHTLY_111 + self.NIGHTLY_222},
        )
        for package in self.NIGHTLY_111:
            path = self.staging / "v5/amd-repo-setup" / package
            self.assertEqual(path.read_bytes(), b"RUN-1")

    def _republish_the_same_rc(self, *extra_args):
        """Publish an rc, then a rebuild of it with the same names; return bytes."""
        self._publish("prerelease", "111", self.RC, contents=b"RUN-1")
        with self.assertLogs(level="INFO") as logs:
            self._publish("prerelease", "222", self.RC, *extra_args, contents=b"RUN-2")
        published = {
            (self.staging / "v5/amd-repo-setup" / p).read_bytes() for p in self.RC
        }
        return published, "\n".join(logs.output)

    def test_a_published_package_is_not_replaced(self):
        published, logs = self._republish_the_same_rc()

        self.assertEqual(published, {b"RUN-1"})
        self.assertIn("already exists, not replaced", logs)

    def test_overwrite_replaces_a_published_package(self):
        published, _ = self._republish_the_same_rc("--overwrite-repo-setup-packages")

        self.assertEqual(published, {b"RUN-2"})

    @staticmethod
    def _built_names(release_type, run_id, build_date):
        """The file names the builder gives a run's packages built on a date."""
        rocm = {
            pkg: compute_rocm_package_version.compute_version(
                package_type=pkg,
                release_type=release_type,
                override_git_sha="abcdef12",
                version_data={"rocm-version": "10.1.0"},
                build_date=build_date,
            )
            for pkg in ("deb", "rpm")
        }
        deb = build_repo_setup_package.deb_version(rocm["deb"], run_id, "ubuntu2404")
        version, release = build_repo_setup_package.rpm_version_release(
            release_type, rocm["rpm"], run_id, ".el10"
        )
        return (
            f"ubuntu2404/amd-repo-setup_{deb}_all.deb",
            f"rhel10/amd-repo-setup-{version}-{release}.noarch.rpm",
        )

    def test_a_rerun_on_a_later_day_publishes_only_its_own_packages(self):
        # Re-running all jobs the next day leaves the first attempt's packages
        # in the run's upload folder. They point at a build folder that is
        # never published, so only the rerun's packages are. The run id holds
        # the rerun's date too, so only the date in the version tells them apart.
        run_id = "120260102"
        for release_type in ("nightly", "dev"):
            with self.subTest(release_type=release_type):
                self.setUp()
                first = self._built_names(release_type, run_id, "20260101")
                rerun = self._built_names(release_type, run_id, "20260102")
                written = self._publish(
                    release_type, run_id, first + rerun, build_date="20260102"
                )

                self.assertEqual(
                    self._below(written, "v5/amd-repo-setup/"),
                    {f"v5/amd-repo-setup/{p}" for p in rerun},
                )

    def test_publishes_none_when_there_are_none_to_publish(self):
        cases = {
            "the run uploaded none": (),
            "asan": ("--build-variant", "asan"),
            "--skip-native-packages": ("--skip-native-packages",),
        }
        for case, extra_args in cases.items():
            with self.subTest(case=case):
                self.setUp()
                packages = () if case == "the run uploaded none" else self.NIGHTLY_111
                written = self._publish("nightly", "111", packages, *extra_args)

                self.assertEqual(self._below(written, "v5/amd-repo-setup/"), set())

    def _publish_expected(self, *args, **kwargs):
        """Publish as a release run that built the packages."""
        with mock.patch.dict(os.environ, {"REPO_SETUP_PACKAGES_EXPECTED": "true"}):
            return self._publish(*args, **kwargs)

    def test_finding_none_is_an_error_when_the_run_built_them(self):
        cases = {
            "none uploaded": (),
            # Dated 20260101, but this run's build date is 20260102.
            "only a previous day's": self.NIGHTLY_111,
        }
        for case, packages in cases.items():
            with self.subTest(case=case):
                self.setUp()
                with self.assertRaisesRegex(FileNotFoundError, "none are in"):
                    self._publish_expected(
                        "nightly", "111", packages, build_date="20260102"
                    )

    def test_expected_packages_are_published(self):
        cases = {
            "nightly": ("nightly", self.NIGHTLY_111),
            "prerelease": ("prerelease", self.RC),
            "deb only": ("nightly", self.NIGHTLY_111[:1]),
            "rpm only": ("nightly", self.NIGHTLY_111[1:]),
        }
        for case, (release_type, packages) in cases.items():
            with self.subTest(case=case):
                self.setUp()
                written = self._publish_expected(release_type, "111", packages)

                self.assertEqual(
                    self._below(written, "v5/amd-repo-setup/"),
                    {f"v5/amd-repo-setup/{p}" for p in packages},
                )

    def test_a_rerun_of_a_run_that_built_them_passes(self):
        # A rerun copies 0 because its packages are already published, so the
        # check must look at the upload folder, not the copy count.
        self._publish_expected("nightly", "111", self.NIGHTLY_111)
        with self.assertLogs(level="INFO") as logs:
            self._publish_expected("nightly", "111", self.NIGHTLY_111)

        self.assertIn("Copied 0 amd-repo-setup packages", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
