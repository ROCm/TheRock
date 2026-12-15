#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Promote therock-dist tarballs from an RC to a release with a server-side S3 copy.

Promotion only renames therock-dist tarballs, so each one is copied from the RC
bucket to the stable-staging bucket under the final version name without being
downloaded or uploaded. The RC objects are left in place.

  s3://therock-repo-amd-rc-core/v5/rocm/core/{tarball,tarball-asan}/
  -> s3://therock-repo-amd-stable-staging-core/ (same prefixes)

Exit codes: 0 success, 1 plan/validation error (nothing copied), 2 some copies failed.

PREREQUISITES:
  - pip install -r ./build_tools/packaging/requirements.txt
  - AWS credentials configured. Dry run needs read and list access on both buckets,
    --execute also needs write access on the stable-staging bucket
    (see "Promoting RC tarballs with a server-side copy" in how_to_do_release.md for the actions).

TYPICAL USAGE:
  # Show what would be copied for 10.2.0rc2 -> 10.2.0:
  python ./build_tools/packaging/promote_tarballs_s3.py --source-version=10.2.0rc2

  # Perform the copy:
  python ./build_tools/packaging/promote_tarballs_s3.py --source-version=10.2.0rc2 --execute

  # Only the normal tarballs (default is both tarball and tarball-asan):
  python ./build_tools/packaging/promote_tarballs_s3.py --source-version=10.2.0rc2 --folder=tarball --execute

  # Only the asan tarballs:
  python ./build_tools/packaging/promote_tarballs_s3.py --source-version=10.2.0rc2 --folder=tarball-asan --execute

  # Only tarballs whose filename matches (repeatable; --exclude-tarball-glob works the same way and wins):
  python ./build_tools/packaging/promote_tarballs_s3.py --source-version=10.2.0rc2 --include-tarball-glob='*linux*' --execute

  # Replace destination objects that already exist but differ from the RC (old versions are kept):
  python ./build_tools/packaging/promote_tarballs_s3.py --source-version=10.2.0rc2 --overwrite --execute
"""

import argparse
import dataclasses
import enum
import json
import queue
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

try:
    import boto3
    from boto3.s3.transfer import TransferConfig
    from botocore.config import Config
    from botocore.exceptions import BotoCoreError, ClientError
    from s3transfer.futures import TransferFuture
    from s3transfer.manager import TransferManager
    from s3transfer.subscribers import BaseSubscriber
except ImportError:
    print("[ERROR]: boto3 not installed. Please run:")
    print("  pip install -r ./build_tools/packaging/requirements.txt")
    sys.exit(1)

from promotion_common import (
    BYTES_PER_GIB,
    BYTES_PER_MIB,
    UsageParser,
    caller_name,
    is_selected,
    json_value,
    now_utc,
    parse_source_version,
)

SRC_BUCKET = "therock-repo-amd-rc-core"
DEST_BUCKET = "therock-repo-amd-stable-staging-core"
FOLDER_PREFIXES = {
    "tarball": "v5/rocm/core/tarball/",
    "tarball-asan": "v5/rocm/core/tarball-asan/",
}
TARBALL_PREFIX = "therock-dist-"
TARBALL_SUFFIX = ".tar.gz"
# Timed on 75 GiB / 24 objects: 16 threads 62-71s, 64 threads 24-42s, 128 threads 17s; chunk size 128-256 MiB made no difference.
DEFAULT_MAX_CONCURRENCY = 128
DEFAULT_CHUNK_SIZE_MIB = 256
# S3 part size limits (5 MiB - 5 GiB); 5 GiB is also the largest single CopyObject.
MIN_CHUNK_SIZE_MIB = 5
MAX_CHUNK_SIZE_MIB = 5 * 1024
PROMOTION_SOURCE_PREFIX = "therock-rc-promotion-"
PROMOTION_SOURCE_ETAG = PROMOTION_SOURCE_PREFIX + "source-etag"
PROMOTION_SOURCE_CHECKSUMS = PROMOTION_SOURCE_PREFIX + "source-checksums"
PROMOTION_SOURCE_CHECKSUM_TYPE = PROMOTION_SOURCE_PREFIX + "source-checksum-type"
PROMOTION_SOURCE_VERSION_ID = PROMOTION_SOURCE_PREFIX + "source-version-id"

_MISSING_OBJECT_CODES = {"404", "NoSuchKey", "NotFound"}
_CHECKSUM_FIELDS = (
    ("ChecksumCRC64NVME", "CRC64NVME"),
    ("ChecksumSHA256", "SHA256"),
    ("ChecksumSHA1", "SHA1"),
    ("ChecksumCRC32C", "CRC32C"),
    ("ChecksumCRC32", "CRC32"),
)
_PROPERTY_FIELDS = (
    "content_type",
    "cache_control",
    "content_encoding",
    "content_disposition",
    "content_language",
    "expires",
    "storage_class",
)


class Action(str, enum.Enum):
    """What the plan will do with one destination object."""

    COPY = "copy"
    OVERWRITE = "overwrite"
    SKIP_IDENTICAL = "skip_identical"
    COLLISION = "collision"


@dataclasses.dataclass(frozen=True)
class ObjectSnapshot:
    """An S3 object's identity and copyable properties as read from HeadObject and tags.

    Attributes:
        etag: ETag as returned by S3, quotes included, e.g. '"9b2cf535f27731c974343645a3985328-3"'.
        version_id: Version ID on a versioned bucket, else None.
        checksums: HeadObject checksum fields present, e.g. {"ChecksumCRC64NVME": "<base64>"}.
        checksum_type: "FULL_OBJECT" or "COMPOSITE"; None when S3 reports none (old boto3).
        metadata: User metadata, e.g. {"build": "123"}; S3 returns the keys lowercased.
        tags: Object tags, e.g. {"team": "rocm"}.
        expires: Expires header as a datetime, else None.
        storage_class: S3 storage class, e.g. "STANDARD".
    """

    bucket: str
    key: str
    size: int
    etag: str
    version_id: str | None = None
    checksums: dict[str, str] = dataclasses.field(default_factory=dict)
    checksum_type: str | None = None
    metadata: dict[str, str] = dataclasses.field(default_factory=dict)
    tags: dict[str, str] = dataclasses.field(default_factory=dict)
    content_type: str | None = None
    cache_control: str | None = None
    content_encoding: str | None = None
    content_disposition: str | None = None
    content_language: str | None = None
    expires: datetime | None = None
    storage_class: str = "STANDARD"


@dataclasses.dataclass
class TarballEntry:
    """One source tarball, its destination, and the outcome of promoting it.

    Attributes:
        folder: Key of FOLDER_PREFIXES: "tarball" or "tarball-asan".
        dest_key: Destination key with the final version, e.g.
            "v5/rocm/core/tarball/therock-dist-linux-gfx110X-all-10.2.0.tar.gz".
        dest_before: Destination object before the run (kept for rollback), None if absent.
        status: "planned", "skipped", "collision", "copied", or "failed".
        verification: How identity was proven: "checksum" or "promotion_source"; None if not verified.
        dest_version_id_after: Destination version ID after the copy, else None.
        error: "<ExceptionType>: <message>" when status is "failed", else None.
    """

    folder: str
    source: ObjectSnapshot
    dest_key: str
    dest_before: ObjectSnapshot | None
    action: Action
    status: str = "planned"
    verification: str | None = None
    dest_version_id_after: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None


@dataclasses.dataclass
class TarballPlan:
    """A whole promotion run: inputs, entries, and overall status; this is what the report records.

    Attributes:
        caller: Role or user name that ran the promotion, e.g. "ExampleRole/example-session".
        source_version: RC version, e.g. "10.2.0rc2".
        promoted_version: Final version, e.g. "10.2.0".
        folders: Folders in scope, e.g. ["tarball", "tarball-asan"].
        include_globs: Filename patterns a tarball must match to be promoted, e.g. ["*linux*"]; empty means all.
        exclude_globs: Filename patterns that keep a tarball from being promoted, e.g. ["*gfx90X*"].
        status: "planning", "dry_run", "executing", "complete", "partial_failure", or "failed".
        error: Why the run failed when status is "failed", else None.
    """

    started_at: datetime
    caller: str
    source_version: str
    promoted_version: str
    src_bucket: str
    dest_bucket: str
    folders: list[str]
    execute: bool
    overwrite: bool
    include_globs: list[str] = dataclasses.field(default_factory=list)
    exclude_globs: list[str] = dataclasses.field(default_factory=list)
    entries: list[TarballEntry] = dataclasses.field(default_factory=list)
    status: str = "planning"
    error: str | None = None
    completed_at: datetime | None = None


def promoted_tarball_name(name: str, source_version: str, promoted_version: str) -> str:
    """Maps a tarball name to the same name with the final version, e.g.:

    therock-dist-linux-gfx110X-all-10.2.0rc2.tar.gz -> therock-dist-linux-gfx110X-all-10.2.0.tar.gz
    """
    stem = name.removesuffix(f"-{source_version}{TARBALL_SUFFIX}")
    return f"{stem}-{promoted_version}{TARBALL_SUFFIX}"


def list_keys(client, bucket: str, prefix: str) -> list[str]:
    """Returns all keys under a prefix, sorted."""
    keys = []
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=prefix
    ):
        keys.extend(item["Key"] for item in page.get("Contents", []))
    return sorted(keys)


def snapshot_object(client, bucket: str, key: str) -> ObjectSnapshot | None:
    """Returns the object's identity and copyable properties, or None if absent."""
    try:
        response = client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
    except ClientError as exc:
        if str(exc.response.get("Error", {}).get("Code")) in _MISSING_OBJECT_CODES:
            return None
        raise
    version_id = response.get("VersionId")
    tag_args = {"Bucket": bucket, "Key": key}
    if version_id:
        tag_args["VersionId"] = version_id
    tag_set = client.get_object_tagging(**tag_args).get("TagSet", [])
    return ObjectSnapshot(
        bucket=bucket,
        key=key,
        size=int(response["ContentLength"]),
        etag=response["ETag"],
        version_id=version_id,
        checksums={
            field: response[field] for field, _ in _CHECKSUM_FIELDS if field in response
        },
        checksum_type=response.get("ChecksumType"),
        metadata=dict(response.get("Metadata", {})),
        tags={tag["Key"]: tag["Value"] for tag in tag_set},
        content_type=response.get("ContentType"),
        cache_control=response.get("CacheControl"),
        content_encoding=response.get("ContentEncoding"),
        content_disposition=response.get("ContentDisposition"),
        content_language=response.get("ContentLanguage"),
        expires=response.get("Expires"),
        storage_class=response.get("StorageClass", "STANDARD"),
    )


def _checksum_algorithm(snapshot: ObjectSnapshot) -> str | None:
    """Algorithm to request on the copy; composite checksums cannot be requested."""
    if snapshot.checksum_type == "COMPOSITE":
        return None
    for field, algorithm in _CHECKSUM_FIELDS:
        if field in snapshot.checksums:
            return algorithm
    return None


def _needs_promotion_source(source: ObjectSnapshot) -> bool:
    """True unless full-object CRC64NVME, the one checksum a multipart copy reproduces, proves identity."""
    return not (
        source.checksum_type == "FULL_OBJECT"
        and _checksum_algorithm(source) == "CRC64NVME"
    )


def _promotion_source_metadata(source: ObjectSnapshot) -> dict[str, str]:
    """Metadata stamped on a copy so it can later be proven to come from this source."""
    metadata = {
        PROMOTION_SOURCE_ETAG: source.etag,
        PROMOTION_SOURCE_CHECKSUMS: json.dumps(source.checksums, sort_keys=True),
    }
    if source.checksum_type:
        metadata[PROMOTION_SOURCE_CHECKSUM_TYPE] = source.checksum_type
    if source.version_id and source.version_id != "null":
        metadata[PROMOTION_SOURCE_VERSION_ID] = source.version_id
    return metadata


def _without_promotion_source(metadata: dict[str, str]) -> dict[str, str]:
    """Drops our promotion-source keys so they do not count as a property difference."""
    return {
        key: value
        for key, value in metadata.items()
        if not key.lower().startswith(PROMOTION_SOURCE_PREFIX)
    }


def _checksums_equal(source: ObjectSnapshot, dest: ObjectSnapshot) -> bool | None:
    """True/False when comparable; None when checksums cannot prove either way."""
    common = source.checksums.keys() & dest.checksums.keys()
    if not common:
        return None
    if all(source.checksums[name] == dest.checksums[name] for name in common):
        return True
    # Only full-object checksums prove a mismatch; composite or missing ChecksumType (old boto3) is inconclusive.
    if source.checksum_type == dest.checksum_type == "FULL_OBJECT":
        return False
    return None


def _promotion_source_matches(source: ObjectSnapshot, dest: ObjectSnapshot) -> bool:
    """True if dest carries promotion-source metadata naming this exact source object."""
    expected = _promotion_source_metadata(source)
    lowered = {key.lower(): value for key, value in dest.metadata.items()}
    return all(lowered.get(key) == value for key, value in expected.items())


def _property_mismatch(source: ObjectSnapshot, dest: ObjectSnapshot) -> str | None:
    """Names the first non-checksum difference (size, metadata, tags, properties), else None."""
    if source.size != dest.size:
        return f"size {dest.size} != source {source.size}"
    if _without_promotion_source(source.metadata) != _without_promotion_source(
        dest.metadata
    ):
        return "user metadata differs"
    if source.tags != dest.tags:
        return "tags differ"
    for field in _PROPERTY_FIELDS:
        if getattr(source, field) != getattr(dest, field):
            return (
                f"{field} {getattr(dest, field)!r} != source {getattr(source, field)!r}"
            )
    return None


def describe_mismatch(source: ObjectSnapshot, dest: ObjectSnapshot) -> str:
    """Says why identity_method found no proof that dest is a copy of source."""
    reason = _property_mismatch(source, dest)
    if reason:
        return reason
    if _checksums_equal(source, dest) is False:
        differing = [
            f"{name} {dest.checksums[name]} != source {source.checksums[name]}"
            for name in sorted(source.checksums.keys() & dest.checksums.keys())
            if source.checksums[name] != dest.checksums[name]
        ]
        return "checksum differs: " + ", ".join(differing)
    return "checksums are not comparable and dest has no matching promotion-source metadata"


def identity_method(source: ObjectSnapshot, dest: ObjectSnapshot) -> str | None:
    """Returns "checksum" or "promotion_source" if dest is a faithful copy of source, else None."""
    if _property_mismatch(source, dest) is not None:
        return None
    checksums_equal = _checksums_equal(source, dest)
    if checksums_equal is not None:
        return "checksum" if checksums_equal else None
    return "promotion_source" if _promotion_source_matches(source, dest) else None


def plan_entries(
    client,
    src_bucket: str,
    dest_bucket: str,
    folders: Sequence[str],
    source_version: str,
    promoted_version: str,
    overwrite: bool,
    include_globs: Sequence[str] = (),
    exclude_globs: Sequence[str] = (),
) -> list[TarballEntry]:
    """Reads source and destination objects and decides copy/skip/overwrite/collision for each tarball.

    Tarballs are limited by the filename globs, e.g. include_globs=["*linux*"] or exclude_globs=["*gfx90X*"].
    """
    entries = []
    for folder in folders:
        prefix = FOLDER_PREFIXES[folder]
        for key in list_keys(client, src_bucket, prefix):
            name = key.removeprefix(prefix)
            # Only top-level therock-dist tarballs of this RC; unsigned/ etc. are ignored.
            if (
                "/" in name
                or not name.startswith(TARBALL_PREFIX)
                or not name.endswith(f"-{source_version}{TARBALL_SUFFIX}")
                or not is_selected(name, include_globs, exclude_globs)
            ):
                continue
            dest_key = prefix + promoted_tarball_name(
                name, source_version, promoted_version
            )
            source = snapshot_object(client, src_bucket, key)
            if source is None:
                raise RuntimeError(
                    f"s3://{src_bucket}/{key} disappeared while planning"
                )
            dest = snapshot_object(client, dest_bucket, dest_key)
            entry = TarballEntry(
                folder=folder,
                source=source,
                dest_key=dest_key,
                dest_before=dest,
                action=Action.COPY,
            )
            if dest is not None:
                method = identity_method(source, dest)
                if method is not None:
                    entry.action = Action.SKIP_IDENTICAL
                    entry.status = "skipped"
                    entry.verification = method
                else:
                    if overwrite:
                        entry.action = Action.OVERWRITE
                    else:
                        entry.action = Action.COLLISION
                        entry.status = "collision"
            entries.append(entry)
    return entries


def copy_extra_args(source: ObjectSnapshot) -> dict:
    """Builds the S3 copy arguments: ETag guard, source properties, tags, and promotion-source metadata when needed."""
    metadata = dict(source.metadata)
    if _needs_promotion_source(source):
        metadata.update(_promotion_source_metadata(source))
    args = {
        "CopySourceIfMatch": source.etag,
        "Metadata": metadata,
        "MetadataDirective": "REPLACE",
        "Tagging": urlencode(source.tags),
        "TaggingDirective": "REPLACE",
        "StorageClass": source.storage_class,
    }
    for field, name in (
        ("content_type", "ContentType"),
        ("cache_control", "CacheControl"),
        ("content_encoding", "ContentEncoding"),
        ("content_disposition", "ContentDisposition"),
        ("content_language", "ContentLanguage"),
        ("expires", "Expires"),
    ):
        value = getattr(source, field)
        if value is not None:
            args[name] = value
    algorithm = _checksum_algorithm(source)
    if algorithm:
        args["ChecksumAlgorithm"] = algorithm
    return args


def preflight(client, src_bucket: str, dest_bucket: str) -> None:
    """Fails before any copy if the buckets cannot safely take a promotion."""
    for bucket in (src_bucket, dest_bucket):
        try:
            client.head_bucket(Bucket=bucket)
        except ClientError as exc:
            raise RuntimeError(f"Bucket {bucket} is not accessible: {exc}") from exc
    status = client.get_bucket_versioning(Bucket=dest_bucket).get("Status")
    if status != "Enabled":
        raise RuntimeError(
            f"Destination bucket {dest_bucket} must have versioning Enabled "
            f"(is {status or 'not configured'}) so overwrites can be rolled back"
        )


def _record_failure(entry: TarballEntry, exc: Exception) -> None:
    """Marks one entry failed so the run can continue with the rest."""
    entry.status = "failed"
    entry.error = f"{type(exc).__name__}: {exc}"
    entry.finished_at = now_utc()
    print(f"[FAILED] {entry.dest_key}: {entry.error}", file=sys.stderr)


class _PromotionSubscriber(BaseSubscriber):
    """Gives s3transfer the known source size/ETag and hands each finished copy back."""

    def __init__(
        self,
        entry: TarballEntry,
        done: "queue.Queue[tuple[TarballEntry, TransferFuture]]",
    ):
        self._entry = entry
        self._done = done

    def on_queued(self, future, **kwargs):
        # Planning already read both, so s3transfer skips its own HeadObject on the source.
        future.meta.provide_transfer_size(self._entry.source.size)
        # Older s3transfer (boto3 < ~1.40) has no ETag hook and only needs the size.
        if hasattr(future.meta, "provide_object_etag"):
            future.meta.provide_object_etag(self._entry.source.etag)

    def on_done(self, future, **kwargs):
        # Runs on an s3transfer thread that swallows exceptions, so only enqueue here.
        self._done.put((self._entry, future))


def execute_plan(
    client,
    plan: TarballPlan,
    manager: TransferManager,
    report_path: Path,
) -> None:
    """Copies every planned object and verifies each as soon as its copy finishes.

    Failures are recorded on the entry, not raised. The report is rewritten after every
    entry, so an interrupted run keeps its rollback record.
    """
    done: queue.Queue[tuple[TarballEntry, TransferFuture]] = queue.Queue()
    submitted = 0
    for entry in plan.entries:
        if entry.action not in (Action.COPY, Action.OVERWRITE):
            continue
        source = entry.source
        copy_source = {"Bucket": source.bucket, "Key": source.key}
        if source.version_id:
            copy_source["VersionId"] = source.version_id
        entry.started_at = now_utc()
        try:
            manager.copy(
                copy_source=copy_source,
                bucket=plan.dest_bucket,
                key=entry.dest_key,
                extra_args=copy_extra_args(source),
                subscribers=[_PromotionSubscriber(entry, done)],
            )
        except Exception as exc:
            # E.g. s3transfer rejected the extra_args; nothing was queued for this entry.
            _record_failure(entry, exc)
            continue
        submitted += 1

    for _ in range(submitted):
        entry, future = done.get()
        dest_uri = f"s3://{plan.dest_bucket}/{entry.dest_key}"
        try:
            future.result()
            # Re-read the destination: a finished copy is only trusted once it matches the source.
            dest = snapshot_object(client, plan.dest_bucket, entry.dest_key)
            if dest is None:
                raise RuntimeError(f"{dest_uri} missing after copy")
            # Recorded before the identity check so a failed copy can still be rolled back.
            entry.dest_version_id_after = dest.version_id
            method = identity_method(entry.source, dest)
            if method is None:
                reason = describe_mismatch(entry.source, dest)
                raise RuntimeError(f"{dest_uri} does not match its source: {reason}")
        except Exception as exc:
            _record_failure(entry, exc)
        else:
            entry.status = "copied"
            entry.verification = method
            entry.finished_at = now_utc()
            print(f"[OK] {entry.dest_key} (verified by {method})")
        write_report(plan, report_path)


def summarize(plan: TarballPlan) -> dict:
    """Counts and bytes by action, folder and status, plus run duration."""
    by_action = {}
    by_folder = {}
    for entry in plan.entries:
        for totals, name in (
            (by_action, entry.action.value),
            (by_folder, entry.folder),
        ):
            counts = totals.setdefault(name, {"objects": 0, "bytes": 0})
            counts["objects"] += 1
            counts["bytes"] += entry.source.size
    statuses = Counter(entry.status for entry in plan.entries)
    end = plan.completed_at or now_utc()
    return {
        "objects": len(plan.entries),
        "bytes": sum(e.source.size for e in plan.entries),
        "by_action": by_action,
        "by_folder": by_folder,
        "by_status": statuses,
        "duration_seconds": round((end - plan.started_at).total_seconds(), 1),
    }


def write_report(plan: TarballPlan, path: Path) -> None:
    """Writes the plan and results as JSON; called on every run, including failures."""
    report = {
        **dataclasses.asdict(plan),
        "src_prefixes": {f: FOLDER_PREFIXES[f] for f in plan.folders},
        "summary": summarize(plan),
    }
    path.write_text(json.dumps(report, indent=2, default=json_value) + "\n")


def print_plan(plan: TarballPlan) -> None:
    """Prints each planned action and per-folder totals for the operator to compare."""
    mode = "EXECUTE" if plan.execute else "DRY RUN"
    print(
        f"[{mode}] {plan.source_version} -> {plan.promoted_version}: "
        f"s3://{plan.src_bucket} -> s3://{plan.dest_bucket}"
    )
    if plan.include_globs:
        print(f"  only tarballs matching: {', '.join(plan.include_globs)}")
    if plan.exclude_globs:
        print(f"  except tarballs matching: {', '.join(plan.exclude_globs)}")
    for entry in plan.entries:
        size_mib = entry.source.size / BYTES_PER_MIB
        label = entry.action.value
        if not plan.execute and entry.action in (Action.COPY, Action.OVERWRITE):
            label = f"would {label}"
        print(
            f"  {label:<18} {entry.source.key} -> {entry.dest_key} "
            f"({size_mib:,.1f} MiB)"
        )
    summary = summarize(plan)
    for folder, counts in summary["by_folder"].items():
        print(
            f"  {folder}: {counts['objects']} objects, {counts['bytes'] / BYTES_PER_GIB:.2f} GiB"
        )
    for action, counts in summary["by_action"].items():
        print(f"  {action}: {counts['objects']}")


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses CLI arguments; usage errors exit 1 (see UsageParser)."""
    parser = UsageParser(
        # The module docstring (with the usage examples) doubles as the --help text.
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source-version",
        required=True,
        help="RC version to promote, X.Y.ZrcN (e.g. 10.2.0rc2); promoted as X.Y.Z",
    )
    parser.add_argument(
        "--folder",
        choices=["tarball", "tarball-asan", "all"],
        default="all",
        help="Which tarball folder to promote (default: all)",
    )
    parser.add_argument(
        "--include-tarball-glob",
        action="append",
        default=[],
        help="Promote only tarballs whose filename matches this pattern, e.g. '*linux*'; repeatable (default: all)",
    )
    parser.add_argument(
        "--exclude-tarball-glob",
        action="append",
        default=[],
        help="Do not promote tarballs whose filename matches this pattern, e.g. '*gfx90X*'; repeatable, wins over include",
    )
    parser.add_argument(
        "--execute", action="store_true", help="Perform the copies (default: dry run)"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace destination objects that differ (versioning keeps the old one)",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=DEFAULT_MAX_CONCURRENCY,
        help=f"Parallel S3 transfer threads (default: {DEFAULT_MAX_CONCURRENCY})",
    )
    parser.add_argument(
        "--chunk-size-mib",
        type=int,
        default=DEFAULT_CHUNK_SIZE_MIB,
        help=f"Part size in MiB; objects at least this large are copied in parts "
        f"({MIN_CHUNK_SIZE_MIB}-{MAX_CHUNK_SIZE_MIB}, default: {DEFAULT_CHUNK_SIZE_MIB})",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Report path (default: promotion-report-<version>-<timestamp>.json)",
    )
    args = parser.parse_args(argv)
    if args.max_concurrency < 1:
        parser.error("--max-concurrency must be at least 1")
    if not MIN_CHUNK_SIZE_MIB <= args.chunk_size_mib <= MAX_CHUNK_SIZE_MIB:
        parser.error(
            f"--chunk-size-mib must be {MIN_CHUNK_SIZE_MIB}-{MAX_CHUNK_SIZE_MIB} "
            "(S3 part size limits)"
        )
    return args


def run(argv: Sequence[str] | None = None) -> TarballPlan:
    """Preflights, plans, optionally copies, and always writes the report; returns the plan."""
    args = parse_arguments(argv)
    promoted_version = parse_source_version(args.source_version)
    folders = list(FOLDER_PREFIXES) if args.folder == "all" else [args.folder]
    started_at = now_utc()
    report_path = args.report or Path(
        f"promotion-report-{args.source_version}-{started_at:%Y%m%dT%H%M%SZ}.json"
    )

    session = boto3.Session()
    client = session.client(
        "s3",
        config=Config(
            retries={"mode": "adaptive", "max_attempts": 10},
            # One connection per transfer thread, plus one for verification in the main thread.
            max_pool_connections=args.max_concurrency + 1,
        ),
    )
    plan = TarballPlan(
        started_at=started_at,
        caller=caller_name(session),
        source_version=args.source_version,
        promoted_version=promoted_version,
        src_bucket=SRC_BUCKET,
        dest_bucket=DEST_BUCKET,
        folders=folders,
        execute=args.execute,
        overwrite=args.overwrite,
        include_globs=args.include_tarball_glob,
        exclude_globs=args.exclude_tarball_glob,
    )
    # Fails on an unwritable --report path before anything is read or copied.
    write_report(plan, report_path)
    try:
        # Also on a dry run, so a clean dry run means --execute will get past preflight.
        preflight(client, SRC_BUCKET, DEST_BUCKET)
        plan.entries = plan_entries(
            client,
            SRC_BUCKET,
            DEST_BUCKET,
            folders,
            args.source_version,
            promoted_version,
            args.overwrite,
            args.include_tarball_glob,
            args.exclude_tarball_glob,
        )
        print_plan(plan)
        if not plan.entries:
            raise RuntimeError(
                f"No {args.source_version} tarballs found in s3://{SRC_BUCKET}"
            )
        collisions = [e.dest_key for e in plan.entries if e.action == Action.COLLISION]
        if collisions:
            raise RuntimeError(
                "Destination objects differ from the RC (use --overwrite to replace):\n  "
                + "\n  ".join(collisions)
            )
        if not args.execute:
            plan.status = "dry_run"
        else:
            plan.status = "executing"
            # The plan is persisted before any copy, so a crash still leaves the pre-state.
            write_report(plan, report_path)
            chunk_size = args.chunk_size_mib * BYTES_PER_MIB
            transfer_config = TransferConfig(
                max_concurrency=args.max_concurrency,
                multipart_threshold=chunk_size,
                multipart_chunksize=chunk_size,
            )
            # The context manager cancels queued copies on any exception, including Ctrl-C.
            with TransferManager(client, transfer_config) as manager:
                execute_plan(client, plan, manager, report_path)
            failed = any(e.status == "failed" for e in plan.entries)
            plan.status = "partial_failure" if failed else "complete"
    except (ValueError, RuntimeError, BotoCoreError, ClientError) as exc:
        plan.status = "failed"
        plan.error = str(exc)
        raise
    finally:
        plan.completed_at = now_utc()
        write_report(plan, report_path)
        print(f"Report: {report_path}")
    summary = summarize(plan)
    statuses = summary["by_status"]
    counts = ", ".join(
        f"{name} {statuses.get(name, 0)}"
        for name in ("copied", "skipped", "failed", "planned")
        if statuses.get(name)
    )
    print(
        f"{plan.status}: {counts} of {summary['objects']} objects "
        f"({summary['bytes'] / BYTES_PER_GIB:.2f} GiB), {summary['duration_seconds']}s"
    )
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: returns 0 on success, 1 on plan/validation errors, 2 if some copies failed."""
    try:
        plan = run(argv)
    except (ValueError, RuntimeError, OSError, BotoCoreError, ClientError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 2 if plan.status == "partial_failure" else 0


if __name__ == "__main__":
    sys.exit(main())
