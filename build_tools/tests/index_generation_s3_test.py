# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for build_tools/index_generation_s3.py."""

import os
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import index_generation_s3


class IndexGenerationS3Test(unittest.TestCase):
    bucket_name = "tarball-index-test-bucket"
    prefix = "v5/rocm/extras/rvs/tarball"
    index_key = f"{prefix}/index.html"
    linux_native_package_prefix = "v5/amd-repo-setup/ubuntu2404"
    deb_name = "amd-repo-setup_10.3.0~20261112-123~ubuntu2404_all.deb"
    rpm_name = "amd-repo-setup-10.3.0~20261112-123.nightly.el10.noarch.rpm"

    def setUp(self) -> None:
        self.s3_client = mock.MagicMock()
        self.paginator = self.s3_client.get_paginator.return_value
        self.s3_client.meta.region_name = "us-east-2"
        self._set_contents([])

    def _set_contents(self, contents: list[dict[str, object]]) -> None:
        self.paginator.paginate.return_value = [{"Contents": contents}]

    def _uploaded_html(self, call_index: int = -1) -> str:
        put_call = self.s3_client.put_object.call_args_list[call_index]
        body = put_call.kwargs["Body"]
        self.assertIsInstance(body, bytes)
        return body.decode("utf-8")

    def test_empty_prefix_raises_by_default(self) -> None:
        """Existing callers must continue to reject an empty prefix."""
        with self.assertRaises(FileNotFoundError) as raised:
            index_generation_s3.generate_tarball_index_s3(
                s3_client=self.s3_client,
                bucket_name=self.bucket_name,
                prefix=self.prefix,
                upload=True,
            )
        self.assertEqual(
            str(raised.exception),
            f"No .tar.gz files found in bucket {self.bucket_name} "
            f"under prefix '{self.prefix}'.",
        )
        self.s3_client.put_object.assert_not_called()

    def test_index_offers_multiarch_filter(self) -> None:
        """Combined archives must be selectable separately from GPU archives."""
        self._set_contents(
            [
                {
                    "Key": f"{self.prefix}/therock-dist-linux-{target}-10.1.0.tar.gz",
                    "LastModified": datetime(2026, 8, 7, tzinfo=timezone.utc),
                }
                for target in ("multiarch", "gfx90a", "gfx1100")
            ]
        )
        index_generation_s3.generate_tarball_index_s3(
            s3_client=self.s3_client,
            bucket_name=self.bucket_name,
            prefix=self.prefix,
            upload=True,
        )
        html = self._uploaded_html()
        self.assertIn('<option value="all">All</option>', html)
        self.assertIn('<option value="multiarch">Combined (all GFX)</option>', html)
        self.assertIn('<option value="gfx90a">gfx90a</option>', html)
        self.assertIn('<option value="gfx1100">gfx1100</option>', html)
        self.paginator.paginate.assert_called_once_with(
            Bucket=self.bucket_name,
            Prefix=f"{self.prefix}/",
            Delimiter="/",
        )

    def test_deleting_last_tarball_uploads_empty_index_when_allowed(self) -> None:
        """Removing the last tarball must replace the stale index."""
        tarball_key = f"{self.prefix}/test-rvs.tar.gz"
        # Generate an index while the final tarball still exists.
        self._set_contents(
            [
                {
                    "Key": tarball_key,
                    "LastModified": datetime(
                        2026,
                        7,
                        31,
                        tzinfo=timezone.utc,
                    ),
                }
            ]
        )
        index_generation_s3.generate_tarball_index_s3(
            s3_client=self.s3_client,
            bucket_name=self.bucket_name,
            prefix=self.prefix,
            upload=True,
            allow_empty=True,
        )

        populated_html = self._uploaded_html()
        self.assertIn('"name": "test-rvs.tar.gz"', populated_html)

        # Regenerate the index after that final tarball is deleted.
        self._set_contents([])
        result = index_generation_s3.generate_tarball_index_s3(
            s3_client=self.s3_client,
            bucket_name=self.bucket_name,
            prefix=self.prefix,
            upload=True,
            allow_empty=True,
        )

        self.assertEqual(
            result,
            (
                f"https://{self.bucket_name}.s3.us-east-2.amazonaws.com/"
                f"{self.index_key}"
            ),
        )
        self.assertEqual(self.s3_client.put_object.call_count, 2)
        empty_upload = self.s3_client.put_object.call_args_list[-1]
        self.assertEqual(empty_upload.kwargs["Bucket"], self.bucket_name)
        self.assertEqual(empty_upload.kwargs["Key"], self.index_key)
        self.assertEqual(empty_upload.kwargs["ContentType"], "text/html")

        empty_html = self._uploaded_html()
        self.assertIn("const files = [];", empty_html)
        self.assertIn("No tarballs available.", empty_html)
        self.assertNotIn('"name": "test-rvs.tar.gz"', empty_html)

    def test_index_supports_custom_artifact_options(self) -> None:
        """The Windows installer helper lists .msi files, not tarballs, with no filter."""
        windows_prefix = "v5/rocm/extras/rocoptiq/windows-installers/win11"
        msi_key = f"{windows_prefix}/roc-optiq-1.1.0.0-win64.msi"
        tarball_key = f"{windows_prefix}/ignored.tar.gz"

        self._set_contents(
            [
                {
                    "Key": msi_key,
                    "LastModified": datetime(2026, 9, 29, tzinfo=timezone.utc),
                },
                {
                    "Key": tarball_key,
                    "LastModified": datetime(2026, 9, 29, tzinfo=timezone.utc),
                },
            ]
        )

        index_generation_s3.generate_windows_installer_index_s3(
            s3_client=self.s3_client,
            bucket_name=self.bucket_name,
            prefix=windows_prefix,
            upload=True,
        )

        html = self._uploaded_html()
        self.assertIn(f"<title>Windows Installers: {windows_prefix}/</title>", html)
        self.assertIn(f"<h1>Windows Installers: {windows_prefix}/</h1>", html)
        self.assertIn("roc-optiq-1.1.0.0-win64.msi", html)
        self.assertNotIn("ignored.tar.gz", html)
        self.assertNotIn('id="filter"', html)
        self.assertNotIn("Combined (all GFX)", html)

    def _set_linux_native_package_contents(self) -> None:
        """Lists one .deb and one .rpm alongside files that must not be indexed."""
        self._set_contents(
            [
                {
                    "Key": f"{self.linux_native_package_prefix}/{name}",
                    "LastModified": datetime(2026, 11, 12, tzinfo=timezone.utc),
                }
                for name in (self.deb_name, self.rpm_name, "index.html", "notes.txt")
            ]
        )

    def _assert_linux_native_package_index(self, html: str) -> None:
        self.assertIn(
            f"<title>Package index: {self.linux_native_package_prefix}/</title>", html
        )
        self.assertIn(f'"name": "{self.deb_name}"', html)
        self.assertIn(f'"name": "{self.rpm_name}"', html)
        self.assertNotIn('"name": "index.html"', html)
        self.assertNotIn("notes.txt", html)
        self.assertNotIn('id="filter"', html)

    def test_linux_native_package_index_lists_debs_and_rpms(self) -> None:
        """The native Linux package helper lists both .deb and .rpm files, with no filter."""
        self._set_linux_native_package_contents()

        index_generation_s3.generate_linux_native_package_index_s3(
            s3_client=self.s3_client,
            bucket_name=self.bucket_name,
            prefix=self.linux_native_package_prefix,
            upload=True,
        )

        self._assert_linux_native_package_index(self._uploaded_html())

    def test_cli_linux_native_package_index(self) -> None:
        """--linux-native-package-index lists .deb and .rpm files under --directory."""
        self._set_linux_native_package_contents()

        with mock.patch.object(
            index_generation_s3.boto3, "client", return_value=self.s3_client
        ):
            index_generation_s3.main(
                [
                    "--bucket",
                    self.bucket_name,
                    "--directory",
                    self.linux_native_package_prefix,
                    "--linux-native-package-index",
                    "--upload",
                ]
            )

        self._assert_linux_native_package_index(self._uploaded_html())

    def test_linux_native_package_index_empty_prefix_names_all_suffixes(self) -> None:
        """The empty-prefix error names every suffix that would have matched."""
        with self.assertRaises(FileNotFoundError) as raised:
            index_generation_s3.generate_linux_native_package_index_s3(
                s3_client=self.s3_client,
                bucket_name=self.bucket_name,
                prefix=self.prefix,
                upload=True,
            )
        self.assertIn("No .deb/.rpm files found", str(raised.exception))
        self.s3_client.put_object.assert_not_called()

    def test_index_supports_custom_empty_message(self) -> None:
        """The Windows installer helper accepts a caller-supplied empty_message."""
        windows_prefix = "v5/rocm/extras/rocoptiq/windows-installers/win11"

        index_generation_s3.generate_windows_installer_index_s3(
            s3_client=self.s3_client,
            bucket_name=self.bucket_name,
            prefix=windows_prefix,
            upload=True,
            allow_empty=True,
            empty_message="No Windows installers available.",
        )

        html = self._uploaded_html()
        self.assertIn(
            "No Windows installers available.",
            html,
        )

    def test_directory_index_lists_direct_child_directories(self) -> None:
        """Directory indexes list only direct child directories."""
        windows_prefix = "v5/rocm/extras/rocoptiq/windows-installers"

        self.paginator.paginate.return_value = [
            {
                "CommonPrefixes": [
                    {"Prefix": f"{windows_prefix}/win11/"},
                    {"Prefix": f"{windows_prefix}/win12/"},
                ]
            }
        ]

        result = index_generation_s3.generate_directory_index_s3(
            s3_client=self.s3_client,
            bucket_name=self.bucket_name,
            prefix=windows_prefix,
            upload=True,
        )

        self.assertEqual(
            result,
            (
                f"https://{self.bucket_name}.s3.us-east-2.amazonaws.com/"
                f"{windows_prefix}/index.html"
            ),
        )

        upload = self.s3_client.put_object.call_args
        self.assertEqual(
            upload.kwargs["Bucket"],
            self.bucket_name,
        )
        self.assertEqual(
            upload.kwargs["Key"],
            f"{windows_prefix}/index.html",
        )
        self.assertEqual(
            upload.kwargs["ContentType"],
            "text/html",
        )

        html = self._uploaded_html()
        self.assertIn('href="win11/"', html)
        self.assertIn('href="win12/"', html)
        self.paginator.paginate.assert_called_once_with(
            Bucket=self.bucket_name,
            Prefix=f"{windows_prefix}/",
            Delimiter="/",
        )

    def test_directory_index_top_level_prefix_uses_empty_s3_prefix(self) -> None:
        """An empty (top-level) prefix must not send Prefix='/' to S3."""
        self.paginator.paginate.return_value = [
            {"CommonPrefixes": [{"Prefix": "win11/"}, {"Prefix": "win12/"}]}
        ]

        index_generation_s3.generate_directory_index_s3(
            s3_client=self.s3_client,
            bucket_name=self.bucket_name,
            prefix="",
            upload=True,
        )

        self.paginator.paginate.assert_called_once_with(
            Bucket=self.bucket_name, Prefix="", Delimiter="/"
        )

    def test_directory_index_raises_by_default_when_empty(self) -> None:
        """A bad/misspelled prefix must fail loudly, not publish an empty index."""
        self.paginator.paginate.return_value = [{"CommonPrefixes": []}]

        with self.assertRaises(FileNotFoundError):
            index_generation_s3.generate_directory_index_s3(
                s3_client=self.s3_client,
                bucket_name=self.bucket_name,
                prefix="nonexistent",
                upload=True,
            )
        self.s3_client.put_object.assert_not_called()

    def test_directory_index_allows_empty_when_opted_in(self) -> None:
        """Directory indexes can opt into publishing an empty index."""
        self.paginator.paginate.return_value = [{"CommonPrefixes": []}]

        index_generation_s3.generate_directory_index_s3(
            s3_client=self.s3_client,
            bucket_name=self.bucket_name,
            prefix="nonexistent",
            upload=True,
            allow_empty=True,
        )

        self.assertIn("No directories available.", self._uploaded_html())

    def test_directory_names_are_escaped_and_url_encoded(self) -> None:
        """A bucket-derived directory name must not inject HTML or break its href."""
        windows_prefix = "v5/rocm/extras/rocoptiq/windows-installers"
        malicious_name = '<img onerror=alert(1) src=x> "quoted"/'

        self.paginator.paginate.return_value = [
            {
                "CommonPrefixes": [
                    {"Prefix": f"{windows_prefix}/{malicious_name}"},
                ]
            }
        ]

        index_generation_s3.generate_directory_index_s3(
            s3_client=self.s3_client,
            bucket_name=self.bucket_name,
            prefix=windows_prefix,
            upload=True,
        )

        html = self._uploaded_html()
        self.assertNotIn("<img onerror=alert(1) src=x>", html)
        self.assertIn(
            "&lt;img onerror=alert(1) src=x&gt; &quot;quoted&quot;/",
            html,
        )
        self.assertIn(
            'href="%3Cimg%20onerror%3Dalert%281%29%20src%3Dx%3E%20%22quoted%22/"',
            html,
        )

    def test_page_title_and_empty_message_are_escaped(self) -> None:
        """Apostrophes in caller-supplied text must not break HTML/JS output."""
        index_generation_s3.generate_tarball_index_s3(
            s3_client=self.s3_client,
            bucket_name=self.bucket_name,
            prefix=self.prefix,
            upload=True,
            allow_empty=True,
            page_title="Windows Installer's Index",
            empty_message="No installer's available.",
        )

        html = self._uploaded_html()
        self.assertIn("<title>Windows Installer&#x27;s Index</title>", html)
        self.assertIn('li.textContent = "No installer\'s available.";', html)

    def test_default_page_title_names_the_prefix(self) -> None:
        """Product-local indexes are titled with the path they list."""
        index_generation_s3.generate_tarball_index_s3(
            s3_client=self.s3_client,
            bucket_name=self.bucket_name,
            prefix=f"/{self.prefix}/",
            upload=True,
            allow_empty=True,
        )

        html = self._uploaded_html()
        self.assertIn(f"<title>Tarball index: {self.prefix}/</title>", html)
        self.assertIn(f"<h1>Tarball index: {self.prefix}/</h1>", html)

    def test_default_page_title_at_top_level_has_no_prefix(self) -> None:
        """A top-level index keeps the plain title instead of ending in ': /'."""
        index_generation_s3.generate_tarball_index_s3(
            s3_client=self.s3_client,
            bucket_name=self.bucket_name,
            prefix="",
            upload=True,
            allow_empty=True,
        )

        self.assertIn("<title>Tarball index</title>", self._uploaded_html())

    def test_directory_index_default_page_title_names_the_prefix(self) -> None:
        """Directory indexes are titled with the path they list."""
        windows_prefix = "v5/rocm/extras/rocoptiq/windows-installers"
        self.paginator.paginate.return_value = [
            {"CommonPrefixes": [{"Prefix": f"{windows_prefix}/win11/"}]}
        ]

        index_generation_s3.generate_directory_index_s3(
            s3_client=self.s3_client,
            bucket_name=self.bucket_name,
            prefix=windows_prefix,
            upload=True,
        )

        self.assertIn(
            f"<title>Directory index: {windows_prefix}/</title>",
            self._uploaded_html(),
        )

    def test_explicit_page_title_replaces_default(self) -> None:
        """A caller-supplied title, e.g. a product name, is used as-is."""
        index_generation_s3.generate_tarball_index_s3(
            s3_client=self.s3_client,
            bucket_name=self.bucket_name,
            prefix=self.prefix,
            upload=True,
            allow_empty=True,
            page_title="RVS tarballs",
        )

        html = self._uploaded_html()
        self.assertIn("<title>RVS tarballs</title>", html)
        self.assertNotIn("Tarball index", html)

    def test_cli_page_title_is_passed_through(self) -> None:
        """--page-title sets the title of the generated index."""
        with mock.patch.object(
            index_generation_s3.boto3, "client", return_value=self.s3_client
        ), mock.patch.object(
            index_generation_s3, "generate_tarball_index_s3"
        ) as generate:
            index_generation_s3.main(
                [
                    "--directory",
                    self.prefix,
                    "--page-title",
                    "RVS tarballs",
                    "--upload",
                ]
            )

        generate.assert_called_once_with(
            s3_client=self.s3_client,
            bucket_name="therock-dev-tarball",
            prefix=self.prefix,
            upload=True,
            page_title="RVS tarballs",
        )


if __name__ == "__main__":
    unittest.main()
