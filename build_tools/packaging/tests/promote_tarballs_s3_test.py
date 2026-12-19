#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for promote_tarballs_s3.py."""

import contextlib
import errno
import io
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qsl

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from botocore.stub import Stubber

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import promote_tarballs_s3 as pts

SRC = pts.SRC_BUCKET
DEST = pts.DEST_BUCKET
TARBALL = "v5/rocm/core/tarball/"
ASAN = "v5/rocm/core/tarball-asan/"
DIST = "therock-dist-linux-gfx110X-all"
SRC_KEY = f"{TARBALL}{DIST}-10.2.0rc2.tar.gz"
DEST_KEY = f"{TARBALL}{DIST}-10.2.0.tar.gz"
ASAN_DEST_KEY = f"{ASAN}{DIST}-10.2.0.tar.gz"
FULL_CRC64 = {"ChecksumCRC64NVME": "AAAA", "ChecksumType": "FULL_OBJECT"}
COMPOSITE_CRC32 = {"ChecksumCRC32": "BBBB-267", "ChecksumType": "COMPOSITE"}
_CONTENT_PROPERTIES = (
    "ContentType",
    "CacheControl",
    "ContentEncoding",
    "ContentDisposition",
    "ContentLanguage",
)


def obj(size=100, etag='"etag-a"', **extra):
    return {"ContentLength": size, "ETag": etag, **extra}


def snapshot(**kwargs) -> pts.ObjectSnapshot:
    return pts.ObjectSnapshot(bucket=SRC, key=SRC_KEY, etag='"e"', size=100, **kwargs)


def not_found(operation):
    return ClientError(
        {"Error": {"Code": "404"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
        operation,
    )


class FakePaginator:
    def __init__(self, client):
        self.client = client

    def paginate(self, Bucket, Prefix):
        keys = sorted(k for b, k in self.client.objects if b == Bucket)
        yield {"Contents": [{"Key": k} for k in keys if k.startswith(Prefix)]}


class FakeS3Client:
    """In-memory objects keyed by (bucket, key); values are head_object fields."""

    def __init__(self, objects=None, versioning="Enabled"):
        self.objects = dict(objects or {})
        self.versioning = versioning
        self.tags = {}
        self.calls = []

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        self.calls.append(name)
        return FakePaginator(self)

    def head_object(self, Bucket, Key, ChecksumMode=None):
        self.calls.append("head_object")
        if (Bucket, Key) not in self.objects:
            raise not_found("HeadObject")
        return dict(self.objects[(Bucket, Key)])

    def get_object_tagging(self, Bucket, Key, VersionId=None):
        self.calls.append("get_object_tagging")
        tags = self.tags.get((Bucket, Key), {})
        return {"TagSet": [{"Key": k, "Value": v} for k, v in tags.items()]}

    def head_bucket(self, Bucket):
        self.calls.append("head_bucket")
        if Bucket == "missing-bucket":
            raise not_found("HeadBucket")

    def get_bucket_versioning(self, Bucket):
        self.calls.append("get_bucket_versioning")
        return {"Status": self.versioning} if self.versioning else {}


class FakeMeta:
    def __init__(self):
        self.size = None
        self.etag = None

    def provide_transfer_size(self, size):
        self.size = size

    def provide_object_etag(self, etag):
        self.etag = etag


class FakeFuture:
    def __init__(self, error=None):
        self.error = error
        self.meta = FakeMeta()

    def result(self):
        if self.error is not None:
            raise self.error


class FakeManager:
    """Applies copies to the fake client immediately, as a multipart copy would."""

    def __init__(self, client, fail_keys=(), mangle_keys=()):
        self.client = client
        self.fail_keys = set(fail_keys)
        self.mangle_keys = set(mangle_keys)
        self.copies = []
        self.provided = {}
        self.shut_down = False

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.shut_down = True

    def copy(self, copy_source, bucket, key, extra_args, subscribers=()):
        """Like TransferManager.copy: on_queued first, on_done once the copy ends."""
        self.copies.append((copy_source, bucket, key, extra_args))
        future = FakeFuture()
        for subscriber in subscribers:
            subscriber.on_queued(future)
        self.provided[key] = (future.meta.size, future.meta.etag)
        try:
            self._apply_copy(copy_source, bucket, key, extra_args)
        except RuntimeError as exc:
            future.error = exc
        for subscriber in subscribers:
            subscriber.on_done(future)
        return future

    def _apply_copy(self, copy_source, bucket, key, extra_args):
        if key in self.fail_keys:
            raise RuntimeError(f"copy failed: {key}")
        source = self.client.objects[(copy_source["Bucket"], copy_source["Key"])]
        dest = {
            "ContentLength": source["ContentLength"] - (key in self.mangle_keys),
            "ETag": '"etag-copy"',
            "VersionId": "v-new",
            "Metadata": dict(extra_args["Metadata"]),
            "StorageClass": extra_args["StorageClass"],
        }
        # Like S3 with the REPLACE directives: content properties and tags come from the args.
        for name in _CONTENT_PROPERTIES:
            if name in extra_args:
                dest[name] = extra_args[name]
        self.client.tags[(bucket, key)] = dict(parse_qsl(extra_args["Tagging"]))
        # The copy keeps full-object checksums only; composite ones are not carried over.
        if source.get("ChecksumType") == "FULL_OBJECT":
            dest.update({k: v for k, v in source.items() if k.startswith("Checksum")})
        self.client.objects[(bucket, key)] = dest


class FakeSession:
    def __init__(
        self,
        client,
        arn="arn:aws:sts::123456789012:assumed-role/ExampleRole/example-session",
    ):
        self.s3 = client
        self.arn = arn

    def client(self, service, config=None):
        if service == "sts":
            return mock.Mock(get_caller_identity=lambda: {"Arn": self.arn})
        return self.s3


def two_tarballs(version="10.2.0rc2", **extra):
    return {
        (SRC, f"{prefix}{DIST}-{version}.tar.gz"): obj(**extra)
        for prefix in (TARBALL, ASAN)
    }


class CliTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.report = Path(tmp.name) / "report.json"

    def run_cli(self, client, *args: str) -> tuple[int, dict | None, str]:
        """Runs the CLI against a fake or stubbed S3 client with a fresh report."""
        self.report.unlink(missing_ok=True)
        out = io.StringIO()
        with (
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(out),
            mock.patch.object(pts.boto3, "Session", lambda: FakeSession(client)),
        ):
            try:
                code = pts.main([*args, f"--report={self.report}"])
            except SystemExit as exc:
                code = exc.code
        data = json.loads(self.report.read_text()) if self.report.exists() else None
        return code, data, out.getvalue()


class VersionTest(unittest.TestCase):
    def test_rc_promotes_to_final_version(self):
        self.assertEqual(pts.parse_source_version("10.2.0rc2"), "10.2.0")
        self.assertEqual(pts.parse_source_version("11.0.1rc10"), "11.0.1")

    def test_rejects_unsupported_versions(self):
        for bad in (
            "10.2.0",
            "10.2.0.1rc2",
            "10.2.0rc",
            "10.2.0rc02",
            "1!10.2.0rc2",
            "10.2.0a20261112",
            "10.2.0.dev1",
            "10.2.0rc2+local",
            "10.2.0rc2.post1",
            "10.2.0b1",
            "7.14.1rc0",
            "not-a-version",
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                pts.parse_source_version(bad)


class IdentityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.source = snapshot(
            checksums={"ChecksumCRC64NVME": "X"}, checksum_type="FULL_OBJECT"
        )
        self.dest = replace(self.source, bucket=DEST, key=DEST_KEY)

    def test_matching_full_object_checksum_is_identical(self):
        dest = replace(self.dest, etag='"other"')
        self.assertEqual(pts.identity_method(self.source, dest), "checksum")

    def test_full_object_checksum_mismatch_overrides_valid_stamp(self):
        stamped = replace(
            self.dest,
            checksums={"ChecksumCRC64NVME": "Y"},
            metadata=pts._promotion_source_metadata(self.source),
        )
        self.assertIsNone(pts.identity_method(self.source, stamped))
        self.assertIn("checksum differs", pts.describe_mismatch(self.source, stamped))

    def test_composite_or_untyped_crc32_mismatch_requires_promotion_source(self):
        for kind in ("COMPOSITE", None):
            with self.subTest(checksum_type=kind):
                source = snapshot(
                    checksums={"ChecksumCRC32": "B-267"}, checksum_type=kind
                )
                dest = replace(
                    self.dest, checksums={"ChecksumCRC32": "B-17"}, checksum_type=kind
                )
                self.assertIsNone(pts.identity_method(source, dest))
                stamped = replace(dest, metadata=pts._promotion_source_metadata(source))
                self.assertEqual(
                    pts.identity_method(source, stamped), "promotion_source"
                )

    def test_describe_mismatch_names_the_actual_difference(self):
        cases = {
            "size 1 != source 100": replace(self.dest, size=1),
            "user metadata differs": replace(self.dest, metadata={"a": "b"}),
            "tags differ": replace(self.dest, tags={"a": "b"}),
            "content_type 'x' != source None": replace(self.dest, content_type="x"),
            "checksum differs: ChecksumCRC64NVME Y != source X": replace(
                self.dest, checksums={"ChecksumCRC64NVME": "Y"}
            ),
            "not comparable": replace(self.dest, checksums={}, checksum_type=None),
        }
        for expected, dest in cases.items():
            with self.subTest(expected):
                self.assertIsNone(pts.identity_method(self.source, dest))
                self.assertIn(expected, pts.describe_mismatch(self.source, dest))

    def test_etag_alone_is_never_identity(self):
        source = snapshot()
        self.assertIsNone(pts.identity_method(source, replace(source, bucket=DEST)))

    def test_every_content_property_must_match(self):
        for field in pts._PROPERTY_FIELDS:
            with self.subTest(field):
                dest = replace(self.dest, **{field: "different"})
                self.assertIsNone(pts.identity_method(self.source, dest))
                self.assertIn(field, pts.describe_mismatch(self.source, dest))

    def test_promotion_source_metadata_is_ignored_in_property_comparison(self):
        dest = replace(self.dest, metadata={pts.PROMOTION_SOURCE_ETAG: "x"})
        self.assertEqual(pts.identity_method(self.source, dest), "checksum")


class CopyArgsTest(unittest.TestCase):
    def test_guards_on_source_etag_and_replaces_metadata(self):
        args = pts.copy_extra_args(snapshot())
        self.assertEqual(args["CopySourceIfMatch"], '"e"')
        self.assertEqual(args["MetadataDirective"], "REPLACE")
        self.assertEqual(args["TaggingDirective"], "REPLACE")

    def test_full_crc64_requests_checksum_without_stamping(self):
        source = snapshot(
            checksums={"ChecksumCRC64NVME": "X"}, checksum_type="FULL_OBJECT"
        )
        args = pts.copy_extra_args(source)
        self.assertEqual(args["ChecksumAlgorithm"], "CRC64NVME")
        self.assertEqual(args["Metadata"], {})

    def test_other_checksums_get_the_promotion_source(self):
        sources = {
            "composite": snapshot(
                checksums={"ChecksumCRC32": "B-267"}, checksum_type="COMPOSITE"
            ),
            "full-object crc32": snapshot(
                checksums={"ChecksumCRC32": "B"}, checksum_type="FULL_OBJECT"
            ),
            "unknown type (old boto3)": snapshot(checksums={"ChecksumCRC32": "B"}),
            "no checksum": snapshot(),
        }
        for name, source in sources.items():
            with self.subTest(name):
                args = pts.copy_extra_args(source)
                self.assertEqual(args["Metadata"][pts.PROMOTION_SOURCE_ETAG], '"e"')
                if source.checksum_type != "FULL_OBJECT":
                    self.assertNotIn("ChecksumAlgorithm", args)

    def test_source_metadata_is_kept_next_to_the_promotion_source(self):
        metadata = pts.copy_extra_args(snapshot(metadata={"build": "1"}))["Metadata"]
        self.assertEqual(metadata["build"], "1")
        self.assertIn(pts.PROMOTION_SOURCE_ETAG, metadata)

    def test_version_id_recorded_only_for_versioned_sources(self):
        meta = pts._promotion_source_metadata(snapshot(version_id="abc"))
        self.assertEqual(meta[pts.PROMOTION_SOURCE_VERSION_ID], "abc")
        self.assertNotIn(
            pts.PROMOTION_SOURCE_VERSION_ID, pts._promotion_source_metadata(snapshot())
        )


class PreflightTest(unittest.TestCase):
    def test_requires_existing_buckets(self):
        with self.assertRaisesRegex(RuntimeError, "not accessible"):
            pts.preflight(FakeS3Client(), "missing-bucket", DEST)


class PlanTest(unittest.TestCase):
    def plan(self, client, folders=("tarball", "tarball-asan"), overwrite=False):
        return pts.plan_entries(
            client, SRC, DEST, folders, "10.2.0rc2", "10.2.0", overwrite
        )

    def test_selects_matching_rc_in_both_folders(self):
        objects = two_tarballs()
        objects[(SRC, f"{TARBALL}{DIST}-10.2.0rc1.tar.gz")] = obj()
        objects[(SRC, f"{TARBALL}index.html")] = obj()
        objects[(SRC, f"{SRC_KEY}.sha256")] = obj()
        objects[(SRC, f"{TARBALL}other-x-10.2.0rc2.tar.gz")] = obj()
        objects[(SRC, f"{TARBALL}unsigned/therock-dist-x-10.2.0rc2.tar.gz")] = obj()
        entries = self.plan(FakeS3Client(objects))
        # Each destination must be paired with the source from its own folder.
        self.assertCountEqual(
            [(e.source.bucket, e.source.key, e.dest_key) for e in entries],
            [
                (SRC, SRC_KEY, DEST_KEY),
                (SRC, f"{ASAN}{DIST}-10.2.0rc2.tar.gz", ASAN_DEST_KEY),
            ],
        )
        self.assertTrue(all(e.action == pts.Action.COPY for e in entries))
        self.assertTrue(all(e.dest_before is None for e in entries))

    def test_folder_filter(self):
        entries = self.plan(FakeS3Client(two_tarballs()), folders=("tarball-asan",))
        self.assertEqual([e.folder for e in entries], ["tarball-asan"])

    def test_identical_destination_is_skipped_with_method(self):
        objects = two_tarballs(**FULL_CRC64)
        objects[(DEST, DEST_KEY)] = obj(etag='"other"', **FULL_CRC64)
        entry = self.plan(FakeS3Client(objects), folders=("tarball",))[0]
        self.assertEqual(entry.action, pts.Action.SKIP_IDENTICAL)
        self.assertIsNotNone(entry.dest_before)
        self.assertEqual(entry.verification, "checksum")

    def test_different_destination_is_collision_or_overwrite(self):
        objects = two_tarballs(**FULL_CRC64)
        objects[(DEST, DEST_KEY)] = obj(**{**FULL_CRC64, "ChecksumCRC64NVME": "ZZZZ"})
        entry = self.plan(FakeS3Client(objects), folders=("tarball",))[0]
        self.assertEqual(entry.action, pts.Action.COLLISION)
        self.assertIsNotNone(entry.dest_before)
        self.assertEqual(entry.status, "collision")
        self.assertIsNone(entry.verification)
        entry = self.plan(FakeS3Client(objects), folders=("tarball",), overwrite=True)[
            0
        ]
        self.assertEqual(entry.action, pts.Action.OVERWRITE)
        self.assertEqual(entry.status, "planned")
        self.assertIsNone(entry.verification)

    def test_stamp_from_an_earlier_rc_is_a_collision(self):
        # 10.2.0 was promoted from rc1; rc2 has the same size and its composite checksum differs.
        rc1 = pts.ObjectSnapshot(
            bucket=SRC,
            key="k",
            etag='"etag-rc1"',
            size=100,
            checksums={"ChecksumCRC32": "BBBB-267"},
            checksum_type="COMPOSITE",
        )
        objects = two_tarballs(etag='"etag-rc2"', **COMPOSITE_CRC32)
        objects[(DEST, DEST_KEY)] = obj(
            etag='"etag-copy"',
            Metadata=pts._promotion_source_metadata(rc1),
            ChecksumCRC32="BBBB-17",
            ChecksumType="COMPOSITE",
        )
        entry = self.plan(FakeS3Client(objects), folders=("tarball",))[0]
        self.assertEqual(entry.action, pts.Action.COLLISION)
        self.assertIsNone(entry.verification)


class RunTest(CliTestCase):
    def promote(
        self, client: FakeS3Client, *flags: str, manager: FakeManager | None = None
    ) -> tuple[int, dict | None, str]:
        with mock.patch.object(
            pts, "TransferManager", return_value=manager or FakeManager(client)
        ):
            return self.run_cli(client, "--source-version=10.2.0rc2", *flags)

    def test_dry_run_copies_nothing_and_writes_report(self):
        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        manager = FakeManager(client)
        code, report, out = self.promote(client, manager=manager)
        self.assertEqual(code, 0)
        self.assertIn("would copy", out)
        self.assertEqual(manager.copies, [])
        self.assertEqual(report["status"], "dry_run")
        self.assertEqual(report["summary"]["objects"], 2)
        self.assertEqual(report["caller"], "ExampleRole/example-session")
        self.assertNotIn("arn:", json.dumps(report))

    def test_execute_preserves_properties_and_records_verified_versions(self):
        objects = two_tarballs(
            ContentType="application/gzip", CacheControl="max-age=60", **FULL_CRC64
        )
        client = FakeS3Client(objects)
        tags = {"team": "a=b&c", "note": "x y"}
        for key in objects:
            client.tags[key] = tags
        manager = FakeManager(client)
        code, report, out = self.promote(client, "--execute", manager=manager)
        self.assertEqual(code, 0)
        self.assertNotIn("would copy", out)
        self.assertIn("copied 2 of 2 objects", out)
        self.assertTrue(manager.shut_down)
        self.assertEqual(len(manager.copies), 2)
        self.assertEqual(set(manager.provided.values()), {(100, '"etag-a"')})
        self.assertEqual(report["status"], "complete")
        self.assertCountEqual(
            [e["dest_key"] for e in report["entries"]], [DEST_KEY, ASAN_DEST_KEY]
        )
        for entry in report["entries"]:
            self.assertEqual(entry["status"], "copied")
            self.assertEqual(entry["verification"], "checksum")
            self.assertEqual(entry["dest_version_id_after"], "v-new")
            self.assertIsNone(entry["dest_before"])
            dest = (DEST, entry["dest_key"])
            self.assertEqual(client.tags[dest], tags)
            self.assertEqual(client.objects[dest]["ContentType"], "application/gzip")
            self.assertEqual(client.objects[dest]["CacheControl"], "max-age=60")

    def test_folder_flag_limits_copies(self):
        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        manager = FakeManager(client)
        self.promote(client, "--folder=tarball", "--execute", manager=manager)
        self.assertEqual([copy[2] for copy in manager.copies], [DEST_KEY])

    def test_partial_failure_continues_reports_and_exits_2(self):
        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        code, report, _ = self.promote(
            client, "--execute", manager=FakeManager(client, fail_keys=[ASAN_DEST_KEY])
        )
        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "partial_failure")
        statuses = {e["dest_key"]: e["status"] for e in report["entries"]}
        self.assertEqual(statuses, {ASAN_DEST_KEY: "failed", DEST_KEY: "copied"})

    def test_verification_failure_is_a_failed_entry(self):
        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        code, report, _ = self.promote(
            client, "--execute", manager=FakeManager(client, mangle_keys=[DEST_KEY])
        )
        self.assertEqual(code, 2)
        failed = [e for e in report["entries"] if e["status"] == "failed"]
        self.assertEqual([e["dest_key"] for e in failed], [DEST_KEY])
        self.assertIn("size", failed[0]["error"])
        # The new version is kept so a rollback can delete the bad copy.
        self.assertEqual(failed[0]["dest_version_id_after"], "v-new")

    def test_tag_read_failure_keeps_copied_version_for_rollback(self):
        class TagFailure(FakeS3Client):
            def get_object_tagging(self, Bucket, Key, VersionId=None):
                if Bucket == DEST and VersionId == "v-new":
                    raise RuntimeError("cannot read destination tags")
                return super().get_object_tagging(Bucket, Key, VersionId)

        code, report, _ = self.promote(
            TagFailure(two_tarballs(**FULL_CRC64)), "--folder=tarball", "--execute"
        )
        self.assertEqual(code, 2)
        (entry,) = report["entries"]
        self.assertEqual(entry["status"], "failed")
        self.assertIn("cannot read destination tags", entry["error"])
        self.assertEqual(entry["dest_version_id_after"], "v-new")

    def test_interrupt_during_submission_records_only_new_versions(self):
        class InterruptSecondCopy(FakeManager):
            def copy(self, **kwargs):
                if self.copies:
                    raise KeyboardInterrupt
                return super().copy(**kwargs)

        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        client.objects[(DEST, ASAN_DEST_KEY)] = obj(size=1, VersionId="v-old")
        manager = InterruptSecondCopy(client)
        with self.assertRaises(KeyboardInterrupt):
            self.promote(client, "--execute", "--overwrite", manager=manager)
        data = json.loads(self.report.read_text())
        self.assertTrue(manager.shut_down)
        copied, interrupted = data["entries"]
        self.assertEqual(copied["dest_version_id_after"], "v-new")
        self.assertEqual(copied["status"], "copied")
        self.assertEqual(interrupted["status"], "failed")
        self.assertEqual(interrupted["dest_before"]["version_id"], "v-old")
        self.assertIsNone(interrupted["dest_version_id_after"])
        self.assertEqual(data["status"], "partial_failure")

    def test_unwritable_report_path_fails_before_any_s3_call(self):
        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        manager = FakeManager(client)
        self.report = self.report.parent / "missing-dir" / "report.json"
        code, report, _ = self.promote(client, "--execute", manager=manager)
        self.assertEqual(code, 1)
        self.assertIsNone(report)
        self.assertEqual(manager.copies, [])
        self.assertEqual(client.calls, [])
        self.assertFalse(any(bucket == DEST for bucket, _ in client.objects))

    def test_disk_full_preserves_last_report_and_exits_2_after_copying(self):
        dump = json.dump

        def limited_dump(data, stream, **kwargs):
            if data["summary"]["by_status"].get("copied") == 2 and (
                fail_during_update or data["status"] == "complete"
            ):
                stream.write("{")
                raise OSError(errno.ENOSPC, "disk full")
            dump(data, stream, **kwargs)

        for fail_during_update, saved_count in ((True, 1), (False, 2)):
            with self.subTest(fail_during_update=fail_during_update):
                client = FakeS3Client(two_tarballs(**FULL_CRC64))
                with mock.patch.object(json, "dump", limited_dump):
                    code, report, out = self.promote(client, "--execute")
                self.assertEqual(code, 2)
                self.assertIn("disk full", out)
                self.assertEqual(sum(b == DEST for b, _ in client.objects), 2)
                ids = [e["dest_version_id_after"] for e in report["entries"]]
                self.assertEqual(ids.count("v-new"), saved_count)

    def test_collision_requires_overwrite_and_preserves_rollback_versions(self):
        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        client.objects[(DEST, DEST_KEY)] = obj(size=1, VersionId="v-old")
        report_path = self.report
        before_copies = []

        class Peeking(FakeManager):
            def copy(self, **kwargs):
                before_copies.append(json.loads(report_path.read_text()))
                return super().copy(**kwargs)

        manager = Peeking(client)
        code, report, _ = self.promote(client, "--execute", manager=manager)
        self.assertEqual(code, 1)
        self.assertEqual(before_copies, [])
        self.assertEqual(manager.copies, [])
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["entries"][0]["dest_before"]["size"], 1)
        self.assertEqual(report["entries"][0]["status"], "collision")

        code, report, _ = self.promote(
            client, "--overwrite", "--execute", manager=manager
        )
        self.assertEqual(code, 0)
        self.assertEqual([r["status"] for r in before_copies], ["executing"] * 2)
        planned = next(
            e for e in before_copies[0]["entries"] if e["dest_key"] == DEST_KEY
        )
        self.assertEqual(planned["dest_before"]["version_id"], "v-old")
        self.assertIsNone(planned["dest_version_id_after"])
        entry = next(e for e in report["entries"] if e["dest_key"] == DEST_KEY)
        self.assertEqual(entry["dest_before"]["version_id"], "v-old")
        self.assertEqual(entry["dest_version_id_after"], "v-new")

    def test_composite_copy_verifies_by_promotion_source_then_skips_on_rerun(self):
        client = FakeS3Client(two_tarballs(**COMPOSITE_CRC32))
        code, report, _ = self.promote(client, "--execute")
        self.assertEqual(code, 0)
        self.assertEqual(
            {e["verification"] for e in report["entries"]}, {"promotion_source"}
        )

        manager = FakeManager(client)
        code, report, _ = self.promote(client, "--execute", manager=manager)
        self.assertEqual(code, 0)
        self.assertEqual(manager.copies, [])
        self.assertEqual({e["action"] for e in report["entries"]}, {"skip_identical"})

    def test_dry_run_and_execute_require_enabled_destination_versioning(self):
        for status, flags in product((None, "Suspended"), ((), ("--execute",))):
            with self.subTest(versioning=status, flags=flags):
                client = FakeS3Client(two_tarballs(), versioning=status)
                manager = FakeManager(client)
                code, report, out = self.promote(client, *flags, manager=manager)
                self.assertEqual(code, 1)
                self.assertEqual(manager.copies, [])
                self.assertIn("versioning", out)
                self.assertEqual(report["status"], "failed")

    def test_no_matching_tarballs_is_an_error(self):
        code, _, out = self.promote(FakeS3Client(two_tarballs("10.2.0rc1")))
        self.assertEqual(code, 1)
        self.assertIn("No 10.2.0rc2 tarballs", out)

    def test_invalid_input_exits_1_without_touching_s3(self):
        for args in (
            ["--source-version=10.2.0"],
            ["--source-version=10.2.0a1"],
            ["--source-version=10.2rc2"],
            ["--source-version=10.2.0RC2"],
            ["--source-version=10.2.0rc1", "--chunk-size-mib=4"],
            ["--source-version=10.2.0rc1", "--chunk-size-mib=5121"],
            [],
        ):
            with self.subTest(args):
                client = FakeS3Client()
                code, report, _ = self.run_cli(client, *args)
                self.assertEqual(code, 1)
                self.assertIsNone(report)
                self.assertEqual(client.calls, [])


class MultipartCopyTest(CliTestCase):
    """Runs the CLI through the real TransferManager against a Stubber-backed client."""

    MIB = 1024 * 1024
    ETAG = '"etag-a"'

    def setUp(self) -> None:
        super().setUp()
        session = boto3.Session(
            aws_access_key_id="test",
            aws_secret_access_key="test",
            region_name="us-east-1",
        )
        self.client = session.client("s3", config=Config(retries={"max_attempts": 0}))
        self.calls = []
        self.client.meta.events.register("provide-client-params.s3.*", self._record)
        self.stubber = Stubber(self.client)
        self.stubber.activate()
        self.addCleanup(self.stubber.deactivate)

    def _record(self, params, model, **kwargs):
        self.calls.append((model.name, dict(params)))

    def calls_to(self, operation):
        return [params for name, params in self.calls if name == operation]

    def stub_plan(self, size: int, **checksums: str) -> None:
        """Stubs preflight and planning for one RC tarball with no destination yet."""
        stub = self.stubber
        for bucket in (SRC, DEST):
            stub.add_response("head_bucket", {}, {"Bucket": bucket})
        stub.add_response("get_bucket_versioning", {"Status": "Enabled"})
        stub.add_response("list_objects_v2", {"Contents": [{"Key": SRC_KEY}]}, None)
        stub.add_response(
            "head_object", {"ContentLength": size, "ETag": self.ETAG, **checksums}, None
        )
        stub.add_response("get_object_tagging", {"TagSet": []}, None)
        stub.add_client_error("head_object", "404", http_status_code=404)
        # No second HeadObject on the source: the subscriber supplies its size and ETag.
        stub.add_response("create_multipart_upload", {"UploadId": "u1"}, None)

    def run_multipart_copy(self) -> tuple[int, dict]:
        code, report, _ = self.run_cli(
            self.client,
            "--source-version=10.2.0rc2",
            "--folder=tarball",
            "--execute",
            "--max-concurrency=1",
            "--chunk-size-mib=5",
        )
        self.stubber.assert_no_pending_responses()
        self.assertIsNotNone(report)
        return code, report

    def test_multipart_copy_guards_each_part_and_omits_untyped_checksum(self):
        size = 12 * self.MIB
        # Older boto3 returns CRC32 without ChecksumType for composite checksums.
        checksums = {"ChecksumCRC32": "BBBB-267"}
        self.stub_plan(size, **checksums)
        for number in (1, 2, 3):
            self.stubber.add_response(
                "upload_part_copy", {"CopyPartResult": {"ETag": f'"p{number}"'}}, None
            )
        self.stubber.add_response("complete_multipart_upload", {}, None)
        source = pts.ObjectSnapshot(
            bucket=SRC, key=SRC_KEY, etag=self.ETAG, size=size, checksums=checksums
        )
        self.stubber.add_response(
            "head_object",
            {
                "ContentLength": size,
                "ETag": '"etag-copy"',
                "VersionId": "v-new",
                "ChecksumCRC32": "CCCC-3",
                "Metadata": pts._promotion_source_metadata(source),
            },
            None,
        )
        self.stubber.add_response("get_object_tagging", {"TagSet": []}, None)

        code, report = self.run_multipart_copy()

        self.assertEqual(code, 0)
        (create,) = self.calls_to("CreateMultipartUpload")
        self.assertEqual(create["Key"], DEST_KEY)
        self.assertNotIn("ChecksumAlgorithm", create)
        self.assertEqual(create["Metadata"], pts._promotion_source_metadata(source))
        # Planning reads source and destination, verification re-reads the destination.
        self.assertEqual(len(self.calls_to("HeadObject")), 3)
        parts = sorted(
            self.calls_to("UploadPartCopy"), key=lambda params: params["PartNumber"]
        )
        self.assertEqual(
            [part["CopySourceRange"] for part in parts],
            [
                f"bytes=0-{5 * self.MIB - 1}",
                f"bytes={5 * self.MIB}-{10 * self.MIB - 1}",
                f"bytes={10 * self.MIB}-{size - 1}",
            ],
        )
        for part in parts:
            self.assertEqual(part["CopySourceIfMatch"], self.ETAG)
        entry = report["entries"][0]
        self.assertEqual(entry["status"], "copied")
        self.assertEqual(entry["verification"], "promotion_source")
        self.assertEqual(entry["dest_version_id_after"], "v-new")

    def test_precondition_failed_part_fails_entry_without_completing_object(self):
        self.stub_plan(5 * self.MIB)
        self.stubber.add_client_error(
            "upload_part_copy",
            "PreconditionFailed",
            "At least one of the pre-conditions you specified did not hold",
            http_status_code=412,
        )
        self.stubber.add_response("abort_multipart_upload", {}, None)

        code, report = self.run_multipart_copy()

        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "partial_failure")
        entry = report["entries"][0]
        self.assertEqual(entry["status"], "failed")
        # Newer s3transfer wraps the 412 as S3CopyFailedError; older ones surface the ClientError.
        self.assertRegex(
            entry["error"], "PreconditionFailed|did not match expected ETag"
        )
        self.assertEqual(self.calls_to("CompleteMultipartUpload"), [])
        self.assertEqual(len(self.calls_to("AbortMultipartUpload")), 1)


if __name__ == "__main__":
    unittest.main()
