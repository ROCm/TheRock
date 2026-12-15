#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests of wheel_promotion/process.py on real wheels built in memory (they run the real repack)."""

import dataclasses
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
sys.path.insert(0, os.fspath(Path(__file__).parent.parent.parent))

from _therock_utils.python_package_paths import package_name_from_filename
from botocore.exceptions import ClientError
from fake_s3 import FakeS3, build_wheel, read_wheel_file
from wheel_promotion import plan as wp
from wheel_promotion.process import (
    download_object,
    process_entry,
    thread_output,
    upload_object,
)
from wheel_promotion.runner import run_entries

TRANSFER_BUCKET = "therock-repo-amd-rc-core"
RC = "10.0.0rc4"
DIST_INFO = 'VERSION = "10.0.0rc4"\n' * 20000


def core_wheel(name="rocm_sdk_core"):
    files = {f"{name}/_dist_info.py": DIST_INFO}
    if name == "rocm_sdk_core":
        files["_rocm_sdk_core/share/therock/therock_manifest.json"] = (
            '{"v": "10.0.0rc4"}\n'
        )
    return build_wheel(
        name,
        RC,
        files=files,
        metadata_extra="Requires-Dist: rocm-sdk-device ==10.0.0rc4\n",
    )


def torch_wheel():
    return build_wheel(
        "torch",
        "2.10.0+rocm10.0.0rc4",
        tag="cp312-cp312-linux_x86_64",
        files={
            "torch/version.py": "__version__ = '2.10.0+rocm10.0.0rc4'\n",
            "torch/_rocm_init.py": "check_version = '10.0.0rc4'\n",
        },
        metadata_extra="Requires-Dist: rocm[libraries] ==10.0.0rc4\n",
    )


def jax_wheel():
    return build_wheel(
        "jax_rocm10_plugin",
        "0.9.2+rocm10.0.0rc4",
        tag="cp312-cp312-manylinux_2_28_x86_64",
        metadata_extra="Requires-Dist: jax_rocm10_pjrt ==0.9.2+rocm10.0.0rc4\n",
    )


def stage(s3, product, wheels):
    """Puts the wheels in the RC bucket and returns the plan entries for them."""
    for filename, data in wheels:
        package = package_name_from_filename(filename)
        s3.put(
            f"therock-repo-amd-rc-{product}",
            f"v5/rocm/{product}/whl-next/{package}/{filename}",
            data,
        )
    return wp.plan_entries(s3, RC, [product], "whl-next", overwrite=False)


def promote(entry, s3):
    with thread_output() as output:
        process_entry(entry, s3, None, output)


class ProcessEntryTest(unittest.TestCase):
    def setUp(self):
        self.s3 = FakeS3()

    def dest(self, entry):
        return self.s3.objects[(entry.dest_bucket, entry.dest_key)]

    def test_core_wheel_is_repacked_with_the_final_version_and_stamped(self):
        (entry,) = stage(self.s3, "core", [core_wheel()])

        promote(entry, self.s3)

        self.assertEqual(
            entry.dest_key.rsplit("/", 1)[-1],
            "rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl",
        )
        data = self.dest(entry)["data"]
        metadata = read_wheel_file(data, "METADATA")
        self.assertIn("Version: 10.0.0\n", metadata)
        self.assertIn("Requires-Dist: rocm-sdk-device ==10.0.0\n", metadata)
        self.assertNotIn("rc4", read_wheel_file(data, "_dist_info.py"))
        self.assertNotIn("rc4", read_wheel_file(data, "therock_manifest.json"))
        self.assertEqual(
            self.dest(entry)["Metadata"],
            wp.promotion_stamp(entry.source, entry.promoted_size),
        )
        self.assertEqual(
            (entry.status, entry.promoted_size, entry.dest_version_id_after),
            ("promoted", len(data), self.dest(entry)["VersionId"]),
        )

    def test_torch_wheel_floats_its_rocm_dependency_to_the_patch_release(self):
        (entry,) = stage(self.s3, "pytorch", [torch_wheel()])

        promote(entry, self.s3)

        data = self.dest(entry)["data"]
        self.assertEqual(
            entry.dest_key.rsplit("/", 1)[-1],
            "torch-2.10.0+rocm10.0.0-cp312-cp312-linux_x86_64.whl",
        )
        self.assertIn(
            "Requires-Dist: rocm[libraries] ~=10.0.0", read_wheel_file(data, "METADATA")
        )
        self.assertIn("10.0.*", read_wheel_file(data, "_rocm_init.py"))
        self.assertIn("2.10.0+rocm10.0.0'", read_wheel_file(data, "version.py"))

    def test_jax_wheel_is_repacked(self):
        (entry,) = stage(self.s3, "jax", [jax_wheel()])

        promote(entry, self.s3)

        self.assertIn(
            "Version: 0.9.2+rocm10.0.0\n",
            read_wheel_file(self.dest(entry)["data"], "METADATA"),
        )

    def test_packages_promoted_at_the_same_time_do_not_corrupt_each_other(self):
        # With fileinput's inplace mode, concurrent repacks would write into each other's files.
        names = [
            "rocm_sdk_core",
            "rocm_sdk_devel",
            "rocm_sdk_libraries",
            "rocm",
            "rocm_profiler",
        ]
        entries = stage(self.s3, "core", [core_wheel(name) for name in names])

        with thread_output() as output:
            run_entries(
                entries,
                lambda entry: process_entry(entry, self.s3, None, output),
                len(names),
                lambda entry: None,
            )

        self.assertEqual([e.status for e in entries], ["promoted"] * len(names))
        for entry in entries:
            self.assertEqual(
                read_wheel_file(self.dest(entry)["data"], "_dist_info.py"),
                'VERSION = "10.0.0"\n' * 20000,
            )

    def test_downloaded_wheel_is_deleted_before_the_upload_starts(self):
        (entry,) = stage(self.s3, "core", [core_wheel()])
        on_disk_during_upload = []

        def record_upload(client, path, entry, transfer_config):
            on_disk_during_upload.extend(os.listdir(path.parent))
            return "v1"

        with mock.patch("wheel_promotion.process.upload_object", record_upload):
            promote(entry, self.s3)

        self.assertEqual(
            on_disk_during_upload, ["rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl"]
        )

    def test_failure_leaves_no_local_files_and_reports_the_output(self):
        (entry,) = stage(self.s3, "core", [core_wheel()])

        def broken_promote(path):
            print("unpacking...")
            raise ValueError("bad metadata")

        with tempfile.TemporaryDirectory() as work_dir, mock.patch.object(
            tempfile, "tempdir", work_dir
        ), mock.patch("wheel_promotion.process.promote_file", broken_promote):
            with self.assertRaises(RuntimeError) as raised:
                promote(entry, self.s3)
            leftovers = os.listdir(work_dir)

        self.assertIn("ValueError: bad metadata", str(raised.exception))
        self.assertIn("unpacking...", str(raised.exception))
        self.assertEqual(leftovers, [])
        self.assertEqual(self.s3.uploads, [])

    def test_package_without_an_rc_marker_is_not_uploaded(self):
        (entry,) = stage(self.s3, "core", [core_wheel()])
        name, final = build_wheel("rocm_sdk_core", "10.0.0")
        key = entry.source.key.rsplit("/", 1)[0] + "/" + name
        etag = self.s3.put(entry.source.bucket, key, final)
        entry.source = dataclasses.replace(
            entry.source, key=key, etag=etag, size=len(final)
        )

        with self.assertRaisesRegex(RuntimeError, "nothing to promote"):
            promote(entry, self.s3)

        self.assertEqual(self.s3.uploads, [])

    def test_wheel_whose_metadata_version_differs_from_its_filename_is_not_uploaded(
        self,
    ):
        (entry,) = stage(self.s3, "core", [core_wheel()])
        _, other = build_wheel("rocm_sdk_core", "10.0.0rc3")
        etag = self.s3.put(entry.source.bucket, entry.source.key, other)
        entry.source = dataclasses.replace(entry.source, etag=etag, size=len(other))

        with self.assertRaisesRegex(RuntimeError, "differs from its filename"):
            promote(entry, self.s3)

        self.assertEqual(self.s3.uploads, [])

    def test_unexpected_output_name_fails_before_the_upload(self):
        (entry,) = stage(self.s3, "core", [core_wheel()])
        entry.dest_key = entry.dest_key.replace("10.0.0-", "10.0.1-")

        with self.assertRaisesRegex(RuntimeError, "Promotion produced"):
            promote(entry, self.s3)

        self.assertEqual(self.s3.uploads, [])


class TransferTest(unittest.TestCase):
    def setUp(self):
        self.s3 = FakeS3()
        self.etag = self.s3.put(TRANSFER_BUCKET, "k/pkg.whl", b"0123456789")
        self.source = wp.ObjectInfo(TRANSFER_BUCKET, "k/pkg.whl", 10, self.etag)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "pkg.whl"

    def entry(self):
        return wp.WheelEntry(
            "core", self.source, "dest-bucket", "dest/key.whl", None, wp.Action.PROMOTE
        )

    def test_download_writes_the_object(self):
        download_object(self.s3, self.source, self.path)

        self.assertEqual(self.path.read_bytes(), b"0123456789")

    def test_download_fails_if_the_object_changed_since_planning(self):
        self.s3.put(TRANSFER_BUCKET, "k/pkg.whl", b"replaced after planning")

        with self.assertRaises(ClientError):
            download_object(self.s3, self.source, self.path)

    def test_download_fails_on_a_short_object(self):
        source = wp.ObjectInfo(TRANSFER_BUCKET, "k/pkg.whl", 11, self.etag)

        with self.assertRaisesRegex(RuntimeError, "expected 11"):
            download_object(self.s3, source, self.path)

    def test_upload_stamps_the_object_and_records_its_version_and_size(self):
        self.path.write_bytes(b"promoted")
        entry = self.entry()

        upload_object(self.s3, self.path, entry, None)

        stored = self.s3.objects[("dest-bucket", "dest/key.whl")]
        self.assertEqual(stored["Metadata"], wp.promotion_stamp(self.source, 8))
        self.assertEqual(
            (entry.dest_version_id_after, entry.promoted_size),
            (stored["VersionId"], 8),
        )

    def test_upload_fails_if_s3_reports_another_size_but_still_records_the_version(
        self,
    ):
        self.path.write_bytes(b"promoted")
        self.s3.corrupt_upload = lambda bucket, key, data: data[:-1]
        entry = self.entry()

        with self.assertRaisesRegex(RuntimeError, "7 bytes, uploaded 8"):
            upload_object(self.s3, self.path, entry, None)

        stored = self.s3.objects[("dest-bucket", "dest/key.whl")]
        self.assertEqual(
            (entry.dest_version_id_after, entry.promoted_size),
            (stored["VersionId"], None),
        )

    def test_upload_fails_if_the_stamp_is_missing(self):
        self.path.write_bytes(b"promoted")
        self.s3.drop_metadata = True

        with self.assertRaisesRegex(RuntimeError, "missing its promotion stamp"):
            upload_object(self.s3, self.path, self.entry(), None)


if __name__ == "__main__":
    unittest.main()
