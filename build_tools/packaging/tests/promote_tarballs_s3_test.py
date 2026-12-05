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

from botocore.exceptions import ClientError

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import promote_tarballs_s3 as pts

SRC = pts.SRC_BUCKET
DEST = pts.DEST_BUCKET
TARBALL = "v5/rocm/core/tarball/"
ASAN = "v5/rocm/core/tarball-asan/"
THRESHOLD = pts.DEFAULT_MULTIPART_THRESHOLD_BYTES
FULL_CRC64 = {"ChecksumCRC64NVME": "AAAA", "ChecksumType": "FULL_OBJECT"}
COMPOSITE_CRC32 = {"ChecksumCRC32": "BBBB-267", "ChecksumType": "COMPOSITE"}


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

    def __init__(self, objects=None, versioning="Enabled", regions=None):
        self.objects = dict(objects or {})
        self.versioning = versioning
        self.regions = regions or {}
        self.tags = {}

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return FakePaginator(self)

    def head_object(self, Bucket, Key, ChecksumMode=None):
        if (Bucket, Key) not in self.objects:
            raise not_found("HeadObject")
        return dict(self.objects[(Bucket, Key)])

    def get_object_tagging(self, Bucket, Key, VersionId=None):
        tags = self.tags.get((Bucket, Key), {})
        return {"TagSet": [{"Key": k, "Value": v} for k, v in tags.items()]}

    def head_bucket(self, Bucket):
        if Bucket == "missing-bucket":
            raise not_found("HeadBucket")

    def get_bucket_location(self, Bucket):
        return {"LocationConstraint": self.regions.get(Bucket)}

    def get_bucket_versioning(self, Bucket):
        return {"Status": self.versioning} if self.versioning else {}


class FakeFuture:
    def __init__(self, error=None):
        self.error = error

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
        self.shut_down = False

    def copy(self, copy_source, bucket, key, extra_args):
        self.copies.append((copy_source, bucket, key, extra_args))
        if key in self.fail_keys:
            return FakeFuture(RuntimeError(f"copy failed: {key}"))
        source = self.client.objects[(copy_source["Bucket"], copy_source["Key"])]
        dest = {
            "ContentLength": source["ContentLength"] - (key in self.mangle_keys),
            "ETag": '"etag-copy"',
            "VersionId": "v-new",
            "Metadata": dict(extra_args["Metadata"]),
            "StorageClass": extra_args["StorageClass"],
        }
        # The copy keeps full-object checksums only; composite ones are not carried over.
        if source.get("ChecksumType") == "FULL_OBJECT":
            dest.update({k: v for k, v in source.items() if k.startswith("Checksum")})
        self.client.objects[(bucket, key)] = dest
        return FakeFuture()

    def shutdown(self):
        self.shut_down = True


class FakeSession:
    def __init__(
        self, client, arn="arn:aws:sts::1:assumed-role/Admin/jechrist@amd.com"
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


def run_main(client, *args, manager=None):
    """Runs main() with fakes; returns (exit code, report dict or None, stdout)."""
    manager = manager or FakeManager(client)
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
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
        args = pts.copy_extra_args(self.snap(), THRESHOLD)
        self.assertEqual(args["CopySourceIfMatch"], '"e"')
        self.assertEqual(args["MetadataDirective"], "REPLACE")
        self.assertEqual(args["TaggingDirective"], "REPLACE")

    def test_full_crc64_needs_no_promotion_source_and_requests_checksum(self):
        args = pts.copy_extra_args(
            self.snap(
                checksums={"ChecksumCRC64NVME": "X"}, checksum_type="FULL_OBJECT"
            ),
            THRESHOLD,
        )
        self.assertEqual(args["Metadata"], {})
        self.assertEqual(args["ChecksumAlgorithm"], "CRC64NVME")

    def test_composite_gets_promotion_source_and_no_checksum_request(self):
        args = pts.copy_extra_args(
            self.snap(checksums={"ChecksumCRC32": "B-267"}, checksum_type="COMPOSITE"),
            THRESHOLD,
        )
        self.assertIn(pts.PROMOTION_SOURCE_ETAG, args["Metadata"])
        self.assertIn(pts.PROMOTION_SOURCE_CHECKSUM_TYPE, args["Metadata"])
        self.assertNotIn("ChecksumAlgorithm", args)

    def test_no_checksum_gets_promotion_source(self):
        self.assertIn(
            pts.PROMOTION_SOURCE_ETAG,
            pts.copy_extra_args(self.snap(), THRESHOLD)["Metadata"],
        )

    def test_promotion_source_prefix_differs_from_sync_tool(self):
        self.assertFalse(
            pts.PROMOTION_SOURCE_ETAG.startswith("therock-promotion-source-")
        )

    def test_version_id_recorded_only_for_versioned_sources(self):
        meta = pts._promotion_source_metadata(self.snap(version_id="abc"))
        self.assertEqual(meta[pts.PROMOTION_SOURCE_VERSION_ID], "abc")
        self.assertNotIn(
            pts.PROMOTION_SOURCE_VERSION_ID, pts._promotion_source_metadata(self.snap())
        )


class PreflightTest(unittest.TestCase):
    def test_passes_with_versioned_same_region_buckets(self):
        pts.preflight(FakeS3Client(), SRC, DEST)

    def test_requires_destination_versioning(self):
        for status in (None, "Suspended"):
            with self.subTest(status), self.assertRaisesRegex(
                RuntimeError, "versioning"
            ):
                pts.preflight(FakeS3Client(versioning=status), SRC, DEST)

    def test_requires_same_region(self):
        client = FakeS3Client(regions={DEST: "us-west-2"})
        with self.assertRaisesRegex(RuntimeError, "different regions"):
            pts.preflight(client, SRC, DEST)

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
        objects[(SRC, f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0rc1.tar.gz")] = (
            obj()
        )
        objects[(SRC, f"{TARBALL}index.html")] = obj()
        objects[(SRC, f"{TARBALL}other-x-10.2.0rc2.tar.gz")] = obj()
        objects[(SRC, f"{TARBALL}unsigned/therock-dist-x-10.2.0rc2.tar.gz")] = obj()
        entries = self.plan(FakeS3Client(objects))
        self.assertEqual(
            sorted(e.dest_key for e in entries),
            [
                f"{ASAN}therock-dist-linux-gfx110X-all-10.2.0.tar.gz",
                f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0.tar.gz",
            ],
        )
        self.assertTrue(all(e.action == pts.Action.COPY for e in entries))
        self.assertTrue(all(e.dest_state == pts.DestState.ABSENT for e in entries))

    def test_folder_filter(self):
        entries = self.plan(FakeS3Client(two_tarballs()), folders=("tarball-asan",))
        self.assertEqual([e.folder for e in entries], ["tarball-asan"])

    def test_identical_destination_is_skipped_with_method(self):
        objects = two_tarballs(**FULL_CRC64)
        key = f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0.tar.gz"
        objects[(DEST, key)] = obj(etag='"other"', **FULL_CRC64)
        entry = self.plan(FakeS3Client(objects), folders=("tarball",))[0]
        self.assertEqual(entry.action, pts.Action.SKIP_IDENTICAL)
        self.assertEqual(entry.dest_state, pts.DestState.IDENTICAL)
        self.assertEqual(entry.verification, "checksum")

    def test_different_destination_is_collision_or_overwrite(self):
        objects = two_tarballs(**FULL_CRC64)
        key = f"{TARBALL}therock-dist-linux-gfx110X-all-10.2.0.tar.gz"
        objects[(DEST, key)] = obj(**{**FULL_CRC64, "ChecksumCRC64NVME": "ZZZZ"})
        entry = self.plan(FakeS3Client(objects), folders=("tarball",))[0]
        self.assertEqual(entry.action, pts.Action.COLLISION)
        self.assertEqual(entry.dest_state, pts.DestState.DIFFERENT)
        entry = self.plan(FakeS3Client(objects), folders=("tarball",), overwrite=True)[
            0
        ]
        self.assertEqual(entry.action, pts.Action.OVERWRITE)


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
        self.assertEqual(report["caller"], "Admin/jechrist@amd.com")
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
            self.assertEqual(entry["dest_state"], "absent")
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
        self.assertEqual(report["entries"][0]["dest_state"], "different")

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

    def test_execute_requires_destination_versioning(self):
        client = FakeS3Client(two_tarballs(), versioning=None)
        manager = FakeManager(client)
        code, report, out = run_main(
            client, "--source-version=10.2.0rc2", "--execute", manager=manager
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
                code, report, _ = run_main(FakeS3Client(), *args)
                self.assertEqual(code, 1)
                self.assertIsNone(report)


if __name__ == "__main__":
    unittest.main()
