#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests of worker scheduling and package promotion with wheels built in memory."""

import dataclasses
import json
import os
import sys
import tempfile
import threading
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
    run_entries,
    thread_output,
    upload_object,
)

TRANSFER_BUCKET = "therock-repo-amd-rc-core"
RC = "10.0.0rc4"


def core_wheel(name="rocm_sdk_core", repeats=1):
    files = {
        f"{name}/_dist_info.py": f'PACKAGE = "{name}"\nVERSION = "{RC}"\n' * repeats
    }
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

    def test_devel_wheel_updates_manifest_version_without_changing_links(self):
        manifest = "rocm_sdk_devel/.devel_links/devel.json"
        links = [{"relpath": "lib/libfoo.so", "target": f"libfoo.so.{RC}"}]
        wheel = build_wheel(
            "rocm_sdk_devel",
            RC,
            files={
                "rocm_sdk_devel/_dist_info.py": f'VERSION = "{RC}"\n',
                manifest: json.dumps({"version": RC, "links": links}),
            },
        )
        (entry,) = stage(self.s3, "core", [wheel])

        promote(entry, self.s3)

        data = self.dest(entry)["data"]
        self.assertEqual(
            json.loads(read_wheel_file(data, manifest)),
            {"version": "10.0.0", "links": links},
        )

    def test_gfx_wheel_rewrites_both_distribution_metadata_and_module_version(self):
        module = "rocm_sdk_libraries_gfx94X-dcgpu"
        wheel = build_wheel(
            "rocm_sdk_libraries_gfx94x_dcgpu",
            RC,
            files={f"{module}/_dist_info.py": f'VERSION = "{RC}"\n'},
            metadata_extra=f"Requires-Dist: rocm-sdk-core=={RC}\n",
        )
        (entry,) = stage(self.s3, "core", [wheel])

        promote(entry, self.s3)

        data = self.dest(entry)["data"]
        metadata = read_wheel_file(data, ".dist-info/METADATA")
        self.assertIn("Summary: ROCm 10.0.0\n", metadata)
        self.assertIn("Requires-Dist: rocm-sdk-core==10.0.0\n", metadata)
        self.assertEqual(
            read_wheel_file(data, f"{module}/_dist_info.py").strip(),
            'VERSION = "10.0.0"',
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
        repeats = 10000
        entries = stage(self.s3, "core", [core_wheel(name, repeats) for name in names])

        with thread_output() as output:
            run_entries(
                entries,
                lambda entry: process_entry(entry, self.s3, None, output),
                len(names),
                lambda entry: None,
            )

        self.assertEqual([e.status for e in entries], ["promoted"] * len(names))
        for entry in entries:
            name = Path(entry.dest_key).name.split("-", 1)[0]
            with self.subTest(package=name):
                self.assertEqual(
                    read_wheel_file(self.dest(entry)["data"], f"{name}/_dist_info.py"),
                    f'PACKAGE = "{name}"\nVERSION = "10.0.0"\n' * repeats,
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

    def test_invalid_wheel_versions_are_not_uploaded(self):
        (entry,) = stage(self.s3, "core", [core_wheel()])
        source = entry.source
        for filename_version, metadata_version, reason in (
            ("10.0.0", "10.0.0", "nothing to promote"),
            (RC, "10.0.0rc3", "differs from its filename"),
        ):
            with self.subTest(version=metadata_version):
                _, data = build_wheel("rocm_sdk_core", metadata_version)
                key = source.key.replace(RC, filename_version)
                etag = self.s3.put(source.bucket, key, data)
                entry.source = dataclasses.replace(
                    source, key=key, etag=etag, size=len(data)
                )
                with self.assertRaisesRegex(RuntimeError, reason):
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

    def test_upload_fails_if_the_stamp_is_missing(self):
        self.path.write_bytes(b"promoted")
        self.s3.drop_metadata = True
        entry = wp.WheelEntry(
            "core", self.source, "dest-bucket", "dest/key.whl", None, wp.Action.PROMOTE
        )

        with self.assertRaisesRegex(RuntimeError, "missing its promotion stamp"):
            upload_object(self.s3, self.path, entry, None)


def make_entry(name, action=wp.Action.PROMOTE):
    source = wp.ObjectInfo("src-bucket", f"v5/rocm/core/whl-next/pkg/{name}", 1, '"e"')
    return wp.WheelEntry(
        "core",
        source,
        "dest-bucket",
        f"v5/rocm/core/whl-next/pkg/final-{name}",
        None,
        action,
    )


class RunEntriesTest(unittest.TestCase):
    def test_never_runs_more_than_max_concurrency_at_once(self):
        entries = [make_entry(f"{i}.whl") for i in range(12)]
        lock = threading.Lock()
        running = peak = 0

        def process(entry):
            nonlocal running, peak
            with lock:
                running += 1
                peak = max(peak, running)
            threading.Event().wait(0.02)
            with lock:
                running -= 1
            entry.status = "promoted"

        run_entries(entries, process, 3, lambda entry: None)

        self.assertEqual(peak, 3)
        self.assertTrue(all(e.status == "promoted" for e in entries))

    def test_after_a_failure_nothing_new_starts(self):
        entries = [make_entry(f"{i}.whl") for i in range(4)]
        finished = []

        def process(entry):
            if entry is entries[1]:
                raise RuntimeError("boom")
            entry.status = "promoted"

        run_entries(entries, process, 1, finished.append)

        self.assertEqual(
            [e.status for e in entries], ["promoted", "failed", "planned", "planned"]
        )
        self.assertEqual(entries[1].error, "boom")
        self.assertIsNotNone(entries[1].finished_at)
        self.assertCountEqual(finished, entries[:2])

    def test_packages_in_flight_when_one_fails_finish_and_are_recorded(self):
        entries = [make_entry(f"{i}.whl") for i in range(3)]
        slow_started = threading.Event()
        failed = threading.Event()

        def process(entry):
            if entry is entries[0]:
                slow_started.set()
                self.assertTrue(failed.wait(5))
            elif entry is entries[1]:
                self.assertTrue(slow_started.wait(5))
                raise RuntimeError("boom")
            entry.status = "promoted"

        def on_finished(entry):
            if entry is entries[1]:
                failed.set()

        run_entries(entries, process, 2, on_finished)

        self.assertEqual(entries[0].status, "promoted")
        self.assertEqual(entries[1].status, "failed")
        self.assertEqual(entries[1].error, "boom")
        self.assertEqual(entries[2].status, "planned")

    def test_skipped_and_colliding_packages_are_not_processed(self):
        entries = [
            make_entry("a.whl", wp.Action.SKIP_PROMOTED),
            make_entry("b.whl", wp.Action.COLLISION),
            make_entry("c.whl", wp.Action.OVERWRITE),
        ]
        processed = []

        run_entries(entries, processed.append, 2, lambda entry: None)

        self.assertEqual(processed, [entries[2]])


if __name__ == "__main__":
    unittest.main()
