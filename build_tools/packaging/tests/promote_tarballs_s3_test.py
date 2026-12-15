#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for promote_tarballs_s3.py."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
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
        (SRC, f"{TARBALL}therock-dist-linux-gfx110X-all-{version}.tar.gz"): obj(
            **extra
        ),
        (SRC, f"{ASAN}therock-dist-linux-gfx110X-all-{version}.tar.gz"): obj(**extra),
    }


def run_main(client, *args, manager=None, report_name="report.json"):
    """Runs main() with fakes; returns (exit code, report dict or None, stdout)."""
    manager = manager or FakeManager(client)
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / report_name
        out = io.StringIO()
        with (
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(out),
            mock.patch.object(pts.boto3, "Session", lambda: FakeSession(client)),
            mock.patch.object(pts, "TransferManager", lambda c, cfg: manager),
        ):
            try:
                code = pts.main([*args, f"--report={report}"])
            except SystemExit as exc:
                code = exc.code
        data = json.loads(report.read_text()) if report.exists() else None
    return code, data, out.getvalue()


class VersionTest(unittest.TestCase):
    def test_rc_promotes_to_final_version(self):
        self.assertEqual(pts.parse_source_version("10.2.0rc2"), "10.2.0")
        self.assertEqual(pts.parse_source_version("11.0.1rc10"), "11.0.1")

    def test_rejects_unsupported_versions(self):
        for bad in (
            "10.2.0",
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


class NameTest(unittest.TestCase):
    def test_renames_to_final_version(self):
        self.assertEqual(
            pts.promoted_tarball_name(
                "therock-dist-linux-gfx110X-all-10.2.0rc2.tar.gz", "10.2.0rc2", "10.2.0"
            ),
            "therock-dist-linux-gfx110X-all-10.2.0.tar.gz",
        )


class IdentityTest(unittest.TestCase):
    def snap(self, bucket="b", size=100, **kwargs):
        defaults = {"key": "k", "etag": '"e"', "size": size}
        return pts.ObjectSnapshot(bucket=bucket, **{**defaults, **kwargs})

    def test_matching_full_object_checksum_is_identical(self):
        a = self.snap(checksums={"ChecksumCRC64NVME": "X"}, checksum_type="FULL_OBJECT")
        b = self.snap(
            "d",
            etag='"other"',
            checksums={"ChecksumCRC64NVME": "X"},
            checksum_type="FULL_OBJECT",
        )
        self.assertEqual(pts.identity_method(a, b), "checksum")

    def test_full_object_checksum_mismatch_is_not_identical(self):
        a = self.snap(checksums={"ChecksumCRC64NVME": "X"}, checksum_type="FULL_OBJECT")
        b = self.snap(checksums={"ChecksumCRC64NVME": "Y"}, checksum_type="FULL_OBJECT")
        self.assertIsNone(pts.identity_method(a, b))
        # A valid promotion-source stamp must not override a real checksum mismatch.
        stamped = self.snap(
            "d",
            checksums={"ChecksumCRC64NVME": "Y"},
            checksum_type="FULL_OBJECT",
            metadata=pts._promotion_source_metadata(a),
        )
        self.assertIsNone(pts.identity_method(a, stamped))
        self.assertIn("checksum differs", pts.describe_mismatch(a, stamped))

    def test_composite_falls_back_to_promotion_source(self):
        source = self.snap(
            checksums={"ChecksumCRC32": "B-267"}, checksum_type="COMPOSITE"
        )
        bare = self.snap(
            "d", checksums={"ChecksumCRC32": "B-17"}, checksum_type="COMPOSITE"
        )
        self.assertIsNone(pts.identity_method(source, bare))
        stamped = self.snap(
            "d",
            checksums={"ChecksumCRC32": "B-17"},
            checksum_type="COMPOSITE",
            metadata=pts._promotion_source_metadata(source),
        )
        self.assertEqual(pts.identity_method(source, stamped), "promotion_source")

    def test_unknown_checksum_type_mismatch_falls_back_to_promotion_source(self):
        # Older boto3 omits ChecksumType, so differing CRC32 values are inconclusive.
        source = self.snap(checksums={"ChecksumCRC32": "B-267"})
        bare = self.snap("d", checksums={"ChecksumCRC32": "B-17"})
        self.assertIsNone(pts.identity_method(source, bare))
        stamped = self.snap(
            "d",
            checksums={"ChecksumCRC32": "B-17"},
            metadata=pts._promotion_source_metadata(source),
        )
        self.assertEqual(pts.identity_method(source, stamped), "promotion_source")

    def test_describe_mismatch_names_the_actual_difference(self):
        full = {"checksums": {"ChecksumCRC64NVME": "X"}, "checksum_type": "FULL_OBJECT"}
        source = self.snap(**full)
        cases = {
            "size 1 != source 100": self.snap("d", size=1, **full),
            "user metadata differs": self.snap("d", metadata={"a": "b"}, **full),
            "tags differ": self.snap("d", tags={"a": "b"}, **full),
            "content_type 'x' != source None": self.snap("d", content_type="x", **full),
            "checksum differs: ChecksumCRC64NVME Y != source X": self.snap(
                "d", checksums={"ChecksumCRC64NVME": "Y"}, checksum_type="FULL_OBJECT"
            ),
            "not comparable": self.snap("d"),
        }
        for expected, dest in cases.items():
            with self.subTest(expected):
                self.assertIsNone(pts.identity_method(source, dest))
                self.assertIn(expected, pts.describe_mismatch(source, dest))

    def test_etag_alone_is_never_identity(self):
        a = self.snap()
        self.assertIsNone(pts.identity_method(a, self.snap("d")))

    def test_size_metadata_and_tags_must_match(self):
        a = self.snap(checksums={"ChecksumCRC64NVME": "X"}, checksum_type="FULL_OBJECT")
        kwargs = {"checksums": a.checksums, "checksum_type": "FULL_OBJECT"}
        self.assertIsNone(pts.identity_method(a, self.snap("d", size=1, **kwargs)))
        self.assertIsNone(
            pts.identity_method(a, self.snap("d", metadata={"x": "1"}, **kwargs))
        )
        self.assertIsNone(
            pts.identity_method(a, self.snap("d", tags={"t": "1"}, **kwargs))
        )

    def test_every_content_property_must_match(self):
        a = self.snap(checksums={"ChecksumCRC64NVME": "X"}, checksum_type="FULL_OBJECT")
        for field in pts._PROPERTY_FIELDS:
            with self.subTest(field):
                b = self.snap(
                    "d",
                    checksums=a.checksums,
                    checksum_type="FULL_OBJECT",
                    **{field: "different"},
                )
                self.assertIsNone(pts.identity_method(a, b))
                self.assertIn(field, pts.describe_mismatch(a, b))

    def test_promotion_source_metadata_is_ignored_in_property_comparison(self):
        a = self.snap(checksums={"ChecksumCRC64NVME": "X"}, checksum_type="FULL_OBJECT")
        b = self.snap(
            "d",
            checksums=a.checksums,
            checksum_type="FULL_OBJECT",
            metadata={pts.PROMOTION_SOURCE_ETAG: "x"},
        )
        self.assertEqual(pts.identity_method(a, b), "checksum")


class CopyArgsTest(unittest.TestCase):
    def snap(self, **kwargs):
        defaults = {"bucket": SRC, "key": "k", "etag": '"e"', "size": 200 * 2**20}
        return pts.ObjectSnapshot(**{**defaults, **kwargs})

    def test_guards_on_source_etag_and_replaces_metadata(self):
        args = pts.copy_extra_args(self.snap())
        self.assertEqual(args["CopySourceIfMatch"], '"e"')
        self.assertEqual(args["MetadataDirective"], "REPLACE")
        self.assertEqual(args["TaggingDirective"], "REPLACE")

    def test_full_crc64_is_provable_by_checksum_and_not_stamped(self):
        source = self.snap(
            checksums={"ChecksumCRC64NVME": "X"}, checksum_type="FULL_OBJECT"
        )
        self.assertEqual(pts.copy_extra_args(source)["Metadata"], {})

    def test_other_checksums_get_the_promotion_source(self):
        sources = {
            "composite": self.snap(
                checksums={"ChecksumCRC32": "B-267"}, checksum_type="COMPOSITE"
            ),
            "full-object crc32": self.snap(
                checksums={"ChecksumCRC32": "B"}, checksum_type="FULL_OBJECT"
            ),
            "unknown type (old boto3)": self.snap(checksums={"ChecksumCRC32": "B"}),
            "no checksum": self.snap(),
        }
        for name, source in sources.items():
            with self.subTest(name):
                metadata = pts.copy_extra_args(source)["Metadata"]
                self.assertEqual(metadata[pts.PROMOTION_SOURCE_ETAG], '"e"')

    def test_full_crc64_requests_checksum_but_composite_cannot(self):
        full = self.snap(
            checksums={"ChecksumCRC64NVME": "X"}, checksum_type="FULL_OBJECT"
        )
        composite = self.snap(
            checksums={"ChecksumCRC32": "B-267"}, checksum_type="COMPOSITE"
        )
        self.assertEqual(pts.copy_extra_args(full)["ChecksumAlgorithm"], "CRC64NVME")
        self.assertNotIn("ChecksumAlgorithm", pts.copy_extra_args(composite))

    def test_source_metadata_is_kept_next_to_the_promotion_source(self):
        metadata = pts.copy_extra_args(self.snap(metadata={"build": "1"}))["Metadata"]
        self.assertEqual(metadata["build"], "1")
        self.assertIn(pts.PROMOTION_SOURCE_ETAG, metadata)

    def test_version_id_recorded_only_for_versioned_sources(self):
        meta = pts._promotion_source_metadata(self.snap(version_id="abc"))
        self.assertEqual(meta[pts.PROMOTION_SOURCE_VERSION_ID], "abc")
        self.assertNotIn(
            pts.PROMOTION_SOURCE_VERSION_ID, pts._promotion_source_metadata(self.snap())
        )


class PreflightTest(unittest.TestCase):
    def test_passes_with_versioned_buckets(self):
        pts.preflight(FakeS3Client(), SRC, DEST)

    def test_requires_destination_versioning(self):
        for status in (None, "Suspended"):
            with self.subTest(status), self.assertRaisesRegex(
                RuntimeError, "versioning"
            ):
                pts.preflight(FakeS3Client(versioning=status), SRC, DEST)

    def test_requires_existing_buckets(self):
        with self.assertRaisesRegex(RuntimeError, "not accessible"):
            pts.preflight(FakeS3Client(), "missing-bucket", DEST)


class PlanTest(unittest.TestCase):
    def plan(
        self,
        client,
        folders=("tarball", "tarball-asan"),
        overwrite=False,
        include=(),
        exclude=(),
    ):
        return pts.plan_entries(
            client,
            SRC,
            DEST,
            folders,
            "10.2.0rc2",
            "10.2.0",
            overwrite,
            include,
            exclude,
        )

    def test_globs_limit_the_tarballs_and_exclude_wins(self):
        objects = two_tarballs()
        windows = f"{TARBALL}therock-dist-windows-gfx110X-all-10.2.0rc2.tar.gz"
        objects[(SRC, windows)] = obj()

        def planned(include, exclude):
            entries = self.plan(FakeS3Client(objects), include=include, exclude=exclude)
            return sorted(e.source.key for e in entries)

        everything = planned([], [])
        self.assertEqual(len(everything), 3)
        self.assertEqual(planned(["*windows*"], []), [windows])
        self.assertEqual(len(planned([], ["*windows*"])), 2)
        self.assertEqual(planned(["*gfx110X*"], ["*linux*"]), [windows])
        self.assertEqual(planned(["nothing*"], []), [])

    def test_selects_matching_rc_in_both_folders(self):
        objects = two_tarballs()
        objects[(SRC, f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0rc1.tar.gz")] = (
            obj()
        )
        objects[(SRC, f"{TARBALL}index.html")] = obj()
        sidecar = f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0rc2.tar.gz.sha256"
        objects[(SRC, sidecar)] = obj()
        objects[(SRC, f"{TARBALL}other-x-10.2.0rc2.tar.gz")] = obj()
        objects[(SRC, f"{TARBALL}unsigned/therock-dist-x-10.2.0rc2.tar.gz")] = obj()
        entries = self.plan(FakeS3Client(objects))
        name = "therock-dist-linux-gfx110X-all"
        # Each destination must be paired with the source from its own folder.
        self.assertEqual(
            sorted((e.source.bucket, e.source.key, e.dest_key) for e in entries),
            [
                (SRC, f"{ASAN}{name}-10.2.0rc2.tar.gz", f"{ASAN}{name}-10.2.0.tar.gz"),
                (
                    SRC,
                    f"{TARBALL}{name}-10.2.0rc2.tar.gz",
                    f"{TARBALL}{name}-10.2.0.tar.gz",
                ),
            ],
        )
        self.assertTrue(all(e.action == pts.Action.COPY for e in entries))
        self.assertTrue(all(e.dest_before is None for e in entries))

    def test_folder_filter(self):
        entries = self.plan(FakeS3Client(two_tarballs()), folders=("tarball-asan",))
        self.assertEqual([e.folder for e in entries], ["tarball-asan"])

    def test_identical_destination_is_skipped_with_method(self):
        objects = two_tarballs(**FULL_CRC64)
        key = f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0.tar.gz"
        objects[(DEST, key)] = obj(etag='"other"', **FULL_CRC64)
        entry = self.plan(FakeS3Client(objects), folders=("tarball",))[0]
        self.assertEqual(entry.action, pts.Action.SKIP_IDENTICAL)
        self.assertIsNotNone(entry.dest_before)
        self.assertEqual(entry.verification, "checksum")

    def test_different_destination_is_collision_or_overwrite(self):
        objects = two_tarballs(**FULL_CRC64)
        key = f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0.tar.gz"
        objects[(DEST, key)] = obj(**{**FULL_CRC64, "ChecksumCRC64NVME": "ZZZZ"})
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
        key = f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0.tar.gz"
        objects[(DEST, key)] = obj(
            etag='"etag-copy"',
            Metadata=pts._promotion_source_metadata(rc1),
            ChecksumCRC32="BBBB-17",
            ChecksumType="COMPOSITE",
        )
        entry = self.plan(FakeS3Client(objects), folders=("tarball",))[0]
        self.assertEqual(entry.action, pts.Action.COLLISION)
        self.assertIsNone(entry.verification)


class RunTest(unittest.TestCase):
    def test_dry_run_copies_nothing_and_writes_report(self):
        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        manager = FakeManager(client)
        code, report, _ = run_main(
            client, "--source-version=10.2.0rc2", manager=manager
        )
        self.assertEqual(code, 0)
        self.assertEqual(manager.copies, [])
        self.assertEqual(report["status"], "dry_run")
        self.assertEqual(report["summary"]["objects"], 2)
        self.assertEqual(report["caller"], "ExampleRole/example-session")
        self.assertNotIn("arn:", json.dumps(report))

    def test_dry_run_says_would_copy_and_execute_does_not(self):
        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        _, _, dry_out = run_main(client, "--source-version=10.2.0rc2")
        self.assertIn("would copy", dry_out)
        _, _, exec_out = run_main(client, "--source-version=10.2.0rc2", "--execute")
        self.assertNotIn("would copy", exec_out)
        self.assertIn("copied 2 of 2 objects", exec_out)

    def test_execute_copies_verifies_and_records_new_version(self):
        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        manager = FakeManager(client)
        code, report, _ = run_main(
            client, "--source-version=10.2.0rc2", "--execute", manager=manager
        )
        self.assertEqual(code, 0)
        self.assertTrue(manager.shut_down)
        self.assertEqual(len(manager.copies), 2)
        self.assertEqual(report["status"], "complete")
        for entry in report["entries"]:
            self.assertEqual(entry["status"], "copied")
            self.assertEqual(entry["verification"], "checksum")
            self.assertEqual(entry["dest_version_id_after"], "v-new")
            self.assertIsNone(entry["dest_before"])
        self.assertIn(
            (DEST, f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0.tar.gz"),
            client.objects,
        )

    def test_composite_source_is_verified_by_promotion_source(self):
        client = FakeS3Client(two_tarballs(**COMPOSITE_CRC32))
        code, report, _ = run_main(client, "--source-version=10.2.0rc2", "--execute")
        self.assertEqual(code, 0)
        self.assertEqual(
            {e["verification"] for e in report["entries"]}, {"promotion_source"}
        )

    def test_tags_and_content_properties_survive_the_copy(self):
        objects = two_tarballs(
            ContentType="application/gzip", CacheControl="max-age=60", **FULL_CRC64
        )
        client = FakeS3Client(objects)
        tags = {"team": "a=b&c", "note": "x y"}
        for bucket, key in objects:
            client.tags[(bucket, key)] = tags
        code, report, _ = run_main(client, "--source-version=10.2.0rc2", "--execute")
        self.assertEqual(code, 0)
        self.assertEqual({e["verification"] for e in report["entries"]}, {"checksum"})
        dest_key = f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0.tar.gz"
        self.assertEqual(client.tags[(DEST, dest_key)], tags)
        self.assertEqual(
            client.objects[(DEST, dest_key)]["ContentType"], "application/gzip"
        )
        self.assertEqual(client.objects[(DEST, dest_key)]["CacheControl"], "max-age=60")

    def test_folder_flag_limits_copies(self):
        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        manager = FakeManager(client)
        run_main(
            client,
            "--source-version=10.2.0rc2",
            "--folder=tarball",
            "--execute",
            manager=manager,
        )
        self.assertEqual(
            [c[2].split("therock-dist")[0] for c in manager.copies], [TARBALL]
        )

    def test_partial_failure_continues_reports_and_exits_2(self):
        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        bad = f"{ASAN}therock-dist-linux-gfx110X-all-10.2.0.tar.gz"
        code, report, _ = run_main(
            client,
            "--source-version=10.2.0rc2",
            "--execute",
            manager=FakeManager(client, fail_keys=[bad]),
        )
        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "partial_failure")
        statuses = {e["dest_key"]: e["status"] for e in report["entries"]}
        self.assertEqual(statuses[bad], "failed")
        self.assertEqual(
            statuses[f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0.tar.gz"], "copied"
        )

    def test_verification_failure_is_a_failed_entry(self):
        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        key = f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0.tar.gz"
        code, report, _ = run_main(
            client,
            "--source-version=10.2.0rc2",
            "--execute",
            manager=FakeManager(client, mangle_keys=[key]),
        )
        self.assertEqual(code, 2)
        failed = [e for e in report["entries"] if e["status"] == "failed"]
        self.assertEqual([e["dest_key"] for e in failed], [key])
        self.assertIn("size", failed[0]["error"])
        # The new version is kept so a rollback can delete the bad copy.
        self.assertEqual(failed[0]["dest_version_id_after"], "v-new")

    def test_copies_are_given_the_planned_size_and_etag(self):
        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        manager = FakeManager(client)
        run_main(client, "--source-version=10.2.0rc2", "--execute", manager=manager)
        self.assertEqual(set(manager.provided.values()), {(100, '"etag-a"')})

    def test_unwritable_report_path_fails_before_any_s3_call(self):
        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        manager = FakeManager(client)
        code, report, _ = run_main(
            client,
            "--source-version=10.2.0rc2",
            "--execute",
            manager=manager,
            report_name="missing-dir/report.json",
        )
        self.assertEqual(code, 1)
        self.assertIsNone(report)
        self.assertEqual(manager.copies, [])
        self.assertEqual(client.calls, [])
        self.assertFalse(any(bucket == DEST for bucket, _ in client.objects))

    def test_report_is_written_before_the_first_copy(self):
        client = FakeS3Client(two_tarballs(**FULL_CRC64))
        seen = []

        class Peeking(FakeManager):
            def copy(self, *args, **kwargs):
                seen.append(json.loads(self.report.read_text())["status"])
                return super().copy(*args, **kwargs)

        manager = Peeking(client)
        with tempfile.TemporaryDirectory() as tmp:
            manager.report = Path(tmp) / "report.json"
            with (
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch.object(pts.boto3, "Session", lambda: FakeSession(client)),
                mock.patch.object(pts, "TransferManager", lambda c, cfg: manager),
            ):
                pts.main(
                    [
                        "--source-version=10.2.0rc2",
                        "--execute",
                        f"--report={manager.report}",
                    ]
                )
        self.assertEqual(seen, ["executing", "executing"])

    def test_collision_aborts_before_copying(self):
        objects = two_tarballs(**FULL_CRC64)
        key = f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0.tar.gz"
        objects[(DEST, key)] = obj(size=1)
        client = FakeS3Client(objects)
        manager = FakeManager(client)
        code, report, _ = run_main(
            client, "--source-version=10.2.0rc2", "--execute", manager=manager
        )
        self.assertEqual(code, 1)
        self.assertEqual(manager.copies, [])
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["entries"][0]["dest_before"]["size"], 1)
        self.assertEqual(report["entries"][0]["status"], "collision")

    def test_overwrite_replaces_and_records_pre_state(self):
        objects = two_tarballs(**FULL_CRC64)
        key = f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0.tar.gz"
        objects[(DEST, key)] = obj(size=1, VersionId="v-old")
        client = FakeS3Client(objects)
        code, report, _ = run_main(
            client, "--source-version=10.2.0rc2", "--overwrite", "--execute"
        )
        self.assertEqual(code, 0)
        entry = next(e for e in report["entries"] if e["dest_key"] == key)
        self.assertEqual(entry["dest_before"]["version_id"], "v-old")
        self.assertEqual(entry["dest_version_id_after"], "v-new")

    def test_rerun_after_success_skips_everything(self):
        client = FakeS3Client(two_tarballs(**COMPOSITE_CRC32))
        run_main(client, "--source-version=10.2.0rc2", "--execute")
        manager = FakeManager(client)
        code, report, _ = run_main(
            client, "--source-version=10.2.0rc2", "--execute", manager=manager
        )
        self.assertEqual(code, 0)
        self.assertEqual(manager.copies, [])
        self.assertEqual({e["action"] for e in report["entries"]}, {"skip_identical"})

    def test_destination_versioning_is_required_even_on_a_dry_run(self):
        for flags in ((), ("--execute",)):
            with self.subTest(flags):
                client = FakeS3Client(two_tarballs(), versioning=None)
                manager = FakeManager(client)
                code, report, out = run_main(
                    client, "--source-version=10.2.0rc2", *flags, manager=manager
                )
                self.assertEqual(code, 1)
                self.assertEqual(manager.copies, [])
                self.assertIn("versioning", out)
                self.assertEqual(report["status"], "failed")

    def test_no_matching_tarballs_is_an_error(self):
        code, _, out = run_main(
            FakeS3Client(two_tarballs("10.2.0rc1")), "--source-version=10.2.0rc2"
        )
        self.assertEqual(code, 1)
        self.assertIn("No 10.2.0rc2 tarballs", out)

    def test_invalid_input_exits_1_without_touching_s3(self):
        for args in (["--source-version=10.2.0"], ["--source-version=10.2.0a1"], []):
            with self.subTest(args):
                client = FakeS3Client()
                code, report, _ = run_main(client, *args)
                self.assertEqual(code, 1)
                self.assertIsNone(report)
                self.assertEqual(client.calls, [])

    def test_chunk_size_must_be_within_s3_part_limits(self):
        for mib in ("4", "5121"):
            with self.subTest(mib):
                client = FakeS3Client()
                code, report, _ = run_main(
                    client, "--source-version=10.2.0rc1", f"--chunk-size-mib={mib}"
                )
                self.assertEqual(code, 1)
                self.assertIsNone(report)
                self.assertEqual(client.calls, [])


class MultipartCopyTest(unittest.TestCase):
    """Runs the CLI through the real TransferManager against a Stubber-backed client."""

    MIB = 1024 * 1024
    ETAG = '"etag-a"'
    SRC_KEY = f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0rc2.tar.gz"
    DEST_KEY = f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0.tar.gz"

    def setUp(self):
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

    def stub_plan(self, size):
        """Stubs preflight and planning for one RC tarball with no destination yet."""
        stub = self.stubber
        for bucket in (SRC, DEST):
            stub.add_response("head_bucket", {}, {"Bucket": bucket})
        stub.add_response("get_bucket_versioning", {"Status": "Enabled"})
        stub.add_response(
            "list_objects_v2", {"Contents": [{"Key": self.SRC_KEY}]}, None
        )
        stub.add_response(
            "head_object", {"ContentLength": size, "ETag": self.ETAG}, None
        )
        stub.add_response("get_object_tagging", {"TagSet": []}, None)
        stub.add_client_error("head_object", "404", http_status_code=404)
        # No second HeadObject on the source: the subscriber supplies its size and ETag.
        stub.add_response("create_multipart_upload", {"UploadId": "u1"}, None)

    def run_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.json"
            out = io.StringIO()
            with (
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(out),
                mock.patch.object(
                    pts.boto3, "Session", lambda: FakeSession(self.client)
                ),
            ):
                code = pts.main(
                    [
                        "--source-version=10.2.0rc2",
                        "--folder=tarball",
                        "--execute",
                        "--max-concurrency=1",
                        "--chunk-size-mib=5",
                        f"--report={report}",
                    ]
                )
            return code, json.loads(report.read_text())

    def test_multipart_copy_sends_etag_guard_on_every_part_and_verifies(self):
        size = 12 * self.MIB
        self.stub_plan(size)
        for number in (1, 2, 3):
            self.stubber.add_response(
                "upload_part_copy", {"CopyPartResult": {"ETag": f'"p{number}"'}}, None
            )
        self.stubber.add_response("complete_multipart_upload", {}, None)
        source = pts.ObjectSnapshot(
            bucket=SRC, key=self.SRC_KEY, etag=self.ETAG, size=size
        )
        self.stubber.add_response(
            "head_object",
            {
                "ContentLength": size,
                "ETag": '"etag-copy"',
                "VersionId": "v-new",
                "Metadata": pts._promotion_source_metadata(source),
            },
            None,
        )
        self.stubber.add_response("get_object_tagging", {"TagSet": []}, None)

        code, report = self.run_cli()

        self.assertEqual(code, 0)
        self.stubber.assert_no_pending_responses()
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

        code, report = self.run_cli()

        self.assertEqual(code, 2)
        self.stubber.assert_no_pending_responses()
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
