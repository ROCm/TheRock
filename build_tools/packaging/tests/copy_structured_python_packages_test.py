#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for copy_structured_python_packages.py."""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

from botocore.exceptions import ClientError

import copy_structured_python_packages as copy_tool
from _therock_utils.storage_backend import LocalStorageBackend

VERSION = "10.3.0a20261120"
ROOT = "v5/rocm/core/whl-next"
SOURCE_BUCKET = "therock-repo-amd-nightly-core"
DEST_BUCKET = "therock-repo-amd-dev-core"

CORE_WHEEL = f"{ROOT}/rocm-sdk-core/rocm_sdk_core-{VERSION}-py3-none-linux_x86_64.whl"
DEVICE_WHEEL = (
    f"{ROOT}/rocm-sdk-device-gfx942/"
    f"rocm_sdk_device_gfx942-{VERSION}-py3-none-linux_x86_64.whl"
)
ROCM_SDIST = f"{ROOT}/rocm/rocm-{VERSION}.tar.gz"
OTHER_VERSION_SDIST = f"{ROOT}/rocm/rocm-10.3.0a20261121.tar.gz"


class FakePaginator:
    def __init__(self, objects: dict[str, bytes]):
        self._objects = objects

    def paginate(self, Bucket: str, Prefix: str):
        contents = [
            {"Key": key, "Size": len(data)}
            for key, data in sorted(self._objects.items())
            if key.startswith(Prefix)
        ]
        return [{"Contents": contents}]


class FakeS3Client:
    """Source bucket stand-in: lists and downloads from an in-memory dict."""

    def __init__(self, objects: dict[str, bytes]):
        self._objects = objects

    def get_paginator(self, name: str) -> FakePaginator:
        return FakePaginator(self._objects)

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        if key not in self._objects:
            raise ClientError({"Error": {"Code": "404"}}, "GetObject")
        Path(filename).write_bytes(self._objects[key])


class CopyStructuredPythonPackagesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest_dir = Path(tmp.name) / "dest"
        self.work_dir = Path(tmp.name) / "work"
        self.work_dir.mkdir()
        self.dest_backend = LocalStorageBackend(self.dest_dir)
        self.source_objects = {
            CORE_WHEEL: b"core",
            DEVICE_WHEEL: b"device",
            ROCM_SDIST: b"sdist",
            OTHER_VERSION_SDIST: b"other",
            f"{ROOT}/rocm/index.html": b"<html></html>",
        }

    def _write_dest(self, key: str, data: bytes) -> Path:
        path = self.dest_dir / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def _run_main(self, *extra_args: str) -> str:
        stdout = io.StringIO()
        with mock.patch.object(
            copy_tool.boto3, "Session"
        ) as session, mock.patch.object(
            copy_tool, "create_storage_backend", return_value=self.dest_backend
        ), redirect_stdout(
            stdout
        ):
            session.return_value.client.return_value = FakeS3Client(self.source_objects)
            copy_tool.main(
                ["--version", VERSION, "--work-dir", str(self.work_dir), *extra_args]
            )
        return stdout.getvalue()

    def test_plan_keeps_keys_and_skips_files_already_at_destination(self):
        self._write_dest(CORE_WHEEL, b"published")
        entries = copy_tool.list_packages_structured(
            FakeS3Client(self.source_objects), "nightly", ["core"], "whl-next", VERSION
        )

        plan = copy_tool.build_copy_plan(
            source_entries=entries,
            dest_bucket=DEST_BUCKET,
            index="whl-next",
            dest_backend=self.dest_backend,
        )

        self.assertEqual(
            sorted(p.dest.s3_uri for p in plan.to_copy),
            [f"s3://{DEST_BUCKET}/{DEVICE_WHEEL}", f"s3://{DEST_BUCKET}/{ROCM_SDIST}"],
        )
        self.assertEqual(
            [p.dest.relative_path for p in plan.already_present], [CORE_WHEEL]
        )

    def test_dry_run_by_default_writes_nothing(self):
        output = self._run_main()

        self.assertIn("[DRY RUN] Would copy 3 files", output)
        self.assertFalse(self.dest_dir.exists())

    def test_execute_copies_missing_files_without_replacing_existing(self):
        existing = self._write_dest(CORE_WHEEL, b"published")

        self._run_main("--execute")

        self.assertEqual(existing.read_bytes(), b"published")
        self.assertEqual((self.dest_dir / DEVICE_WHEEL).read_bytes(), b"device")
        self.assertEqual((self.dest_dir / ROCM_SDIST).read_bytes(), b"sdist")
        self.assertFalse((self.dest_dir / OTHER_VERSION_SDIST).exists())
        self.assertEqual(list(self.work_dir.iterdir()), [])

    def test_copy_fails_fast_when_download_fails(self):
        entries = copy_tool.list_packages_structured(
            FakeS3Client(self.source_objects), "nightly", ["core"], "whl-next", VERSION
        )
        plan = copy_tool.build_copy_plan(
            source_entries=entries,
            dest_bucket=DEST_BUCKET,
            index="whl-next",
            dest_backend=self.dest_backend,
        )

        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(
            RuntimeError, "Failed to download"
        ):
            copy_tool.copy_planned_files(
                plans=plan.to_copy,
                source_client=FakeS3Client({}),
                dest_backend=self.dest_backend,
                work_dir=self.work_dir,
            )
        self.assertFalse(self.dest_dir.exists())

    def test_rejects_non_dev_destination(self):
        with redirect_stdout(io.StringIO()), mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                copy_tool.parse_arguments(
                    ["--version", VERSION, "--dest-release-type", "nightly"]
                )


if __name__ == "__main__":
    unittest.main()
