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
  - AWS credentials configured (read the RC bucket, write the stable-staging bucket)

TYPICAL USAGE:
  # Show what would be copied for 10.2.0rc2 -> 10.2.0:
  python ./build_tools/packaging/promote_tarballs_s3.py --source-version=10.2.0rc2

  # Perform the copy:
  python ./build_tools/packaging/promote_tarballs_s3.py --source-version=10.2.0rc2 --execute

  # Only the asan tarballs (default is both tarball and tarball-asan):
  python ./build_tools/packaging/promote_tarballs_s3.py --source-version=10.2.0rc2 --folder=tarball-asan --execute

  # Replace destination objects that already exist but differ from the RC (old versions are kept):
  python ./build_tools/packaging/promote_tarballs_s3.py --source-version=10.2.0rc2 --overwrite --execute
"""

import argparse
import dataclasses
import enum
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

from packaging.version import InvalidVersion, Version

try:
    import boto3
    from boto3.s3.transfer import TransferConfig
    from botocore.config import Config
    from botocore.exceptions import BotoCoreError, ClientError
    from s3transfer.manager import TransferManager
except ImportError:
    print("[ERROR]: boto3 not installed. Please run:")
    print("  pip install -r ./build_tools/packaging/requirements.txt")
    sys.exit(1)


SRC_BUCKET = "therock-repo-amd-rc-core"
DEST_BUCKET = "therock-repo-amd-stable-staging-core"
FOLDER_PREFIXES = {
    "tarball": "v5/rocm/core/tarball/",
    "tarball-asan": "v5/rocm/core/tarball-asan/",
}
TARBALL_PREFIX = "therock-dist-"
TARBALL_SUFFIX = ".tar.gz"
FIRST_SUPPORTED_MAJOR = 10
DEFAULT_MAX_CONCURRENCY = 16
DEFAULT_MAX_IN_FLIGHT_OBJECTS = 64
DEFAULT_MULTIPART_THRESHOLD_BYTES = 64 * 1024 * 1024
DEFAULT_MULTIPART_CHUNK_SIZE_BYTES = 128 * 1024 * 1024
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


class DestState(str, enum.Enum):
    """The destination object's state before the run, kept in the report for rollback."""

    ABSENT = "absent"
    IDENTICAL = "identical"
    DIFFERENT = "different"


@dataclasses.dataclass(frozen=True)
class ObjectSnapshot:
    """An S3 object's identity and copyable properties as read from HeadObject and tags."""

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
    """One source tarball, its destination, and the outcome of promoting it."""

    folder: str
    source: ObjectSnapshot
    dest_key: str
    dest_before: ObjectSnapshot | None
    dest_state: DestState
    action: Action
    status: str = "planned"
    verification: str | None = None
    dest_version_id_after: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None


@dataclasses.dataclass
class TarballPlan:
    """A whole promotion run: inputs, entries, and overall status; this is what the report records."""

    started_at: datetime
    caller: str
    source_version: str
    promoted_version: str
    src_bucket: str
    dest_bucket: str
    folders: list[str]
    execute: bool
    overwrite: bool
    entries: list[TarballEntry] = dataclasses.field(default_factory=list)
    status: str = "planning"
    error: str | None = None
    completed_at: datetime | None = None


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def parse_source_version(version: str) -> str:
    """Returns the promoted version, e.g. 10.2.0rc2 -> 10.2.0."""
    try:
        parsed = Version(version)
    except InvalidVersion as exc:
        raise ValueError(f"Invalid version {version!r}: {exc}") from exc
    is_plain_rc = (
        parsed.pre is not None
        and parsed.pre[0] == "rc"
        and not (parsed.local or parsed.dev is not None or parsed.post is not None)
    )
    if not is_plain_rc:
        raise ValueError(f"{version!r} must be exactly X.Y.ZrcN, e.g. 10.2.0rc2")
    if parsed.major < FIRST_SUPPORTED_MAJOR:
        raise ValueError(
            f"{version!r} is not supported; only {FIRST_SUPPORTED_MAJOR}.x and later"
        )
    return parsed.base_version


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


def _optional_string(response: dict, name: str) -> str | None:
    value = response.get(name)
    return value if isinstance(value, str) else None


def snapshot_object(client, bucket: str, key: str) -> ObjectSnapshot | None:
    """Returns the object's identity and copyable properties, or None if absent."""
    try:
        response = client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
    except ClientError as exc:
        if str(exc.response.get("Error", {}).get("Code")) in _MISSING_OBJECT_CODES:
            return None
        raise
    version_id = _optional_string(response, "VersionId")
    tag_args = {"Bucket": bucket, "Key": key}
    if version_id:
        tag_args["VersionId"] = version_id
    tag_set = client.get_object_tagging(**tag_args).get("TagSet", [])
    expires = response.get("Expires")
    return ObjectSnapshot(
        bucket=bucket,
        key=key,
        size=int(response["ContentLength"]),
        etag=response["ETag"],
        version_id=version_id,
        checksums={
            field: response[field]
            for field, _ in _CHECKSUM_FIELDS
            if isinstance(response.get(field), str)
        },
        checksum_type=_optional_string(response, "ChecksumType"),
        metadata=dict(response.get("Metadata", {})),
        tags={tag["Key"]: tag["Value"] for tag in tag_set},
        content_type=_optional_string(response, "ContentType"),
        cache_control=_optional_string(response, "CacheControl"),
        content_encoding=_optional_string(response, "ContentEncoding"),
        content_disposition=_optional_string(response, "ContentDisposition"),
        content_language=_optional_string(response, "ContentLanguage"),
        expires=expires if isinstance(expires, datetime) else None,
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


def copy_requires_promotion_source(
    snapshot: ObjectSnapshot, multipart_threshold: int
) -> bool:
    """True when the copy's S3 checksum will not be comparable to the source's."""
    if not snapshot.checksums or snapshot.checksum_type == "COMPOSITE":
        return True
    if snapshot.size < multipart_threshold:
        return False
    return not (
        snapshot.checksum_type == "FULL_OBJECT"
        and _checksum_algorithm(snapshot) == "CRC64NVME"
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
    # Composite checksums depend on part layout, so a mismatch proves nothing.
    if "COMPOSITE" in (source.checksum_type, dest.checksum_type):
        return None
    return False


def _promotion_source_matches(source: ObjectSnapshot, dest: ObjectSnapshot) -> bool:
    """True if dest carries promotion-source metadata naming this exact source object."""
    expected = _promotion_source_metadata(source)
    lowered = {key.lower(): value for key, value in dest.metadata.items()}
    return all(lowered.get(key) == value for key, value in expected.items())


def identity_method(source: ObjectSnapshot, dest: ObjectSnapshot) -> str | None:
    """Returns "checksum" or "promotion_source" if dest is a faithful copy of source, else None."""
    if source.size != dest.size:
        return None
    if _without_promotion_source(source.metadata) != _without_promotion_source(
        dest.metadata
    ):
        return None
    if source.tags != dest.tags:
        return None
    if any(getattr(source, f) != getattr(dest, f) for f in _PROPERTY_FIELDS):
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
) -> list[TarballEntry]:
    """Reads source and destination objects and decides copy/skip/overwrite/collision for each tarball."""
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
                dest_state=DestState.ABSENT,
                action=Action.COPY,
            )
            if dest is not None:
                method = identity_method(source, dest)
                if method is not None:
                    entry.dest_state = DestState.IDENTICAL
                    entry.action = Action.SKIP_IDENTICAL
                    entry.status = "skipped"
                    entry.verification = method
                else:
                    entry.dest_state = DestState.DIFFERENT
                    entry.action = Action.OVERWRITE if overwrite else Action.COLLISION
            entries.append(entry)
    return entries


def copy_extra_args(source: ObjectSnapshot, multipart_threshold: int) -> dict:
    """Builds the S3 copy arguments: ETag guard, source properties, tags, and promotion-source metadata if needed."""
    metadata = dict(source.metadata)
    if copy_requires_promotion_source(source, multipart_threshold):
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


def verify_copy(
    client, entry: TarballEntry, dest_bucket: str
) -> tuple[ObjectSnapshot, str]:
    """Re-reads the destination after a copy and raises unless it matches the source."""
    dest = snapshot_object(client, dest_bucket, entry.dest_key)
    if dest is None:
        raise RuntimeError(f"s3://{dest_bucket}/{entry.dest_key} missing after copy")
    method = identity_method(entry.source, dest)
    if method is None:
        raise RuntimeError(
            f"s3://{dest_bucket}/{entry.dest_key} does not match its source "
            f"(size {dest.size} vs {entry.source.size})"
        )
    return dest, method


def _bucket_region(client, bucket: str) -> str:
    return client.get_bucket_location(Bucket=bucket).get("LocationConstraint") or (
        "us-east-1"
    )


def preflight(client, src_bucket: str, dest_bucket: str) -> None:
    """Fails before any copy if the buckets cannot safely take a promotion."""
    regions = {}
    for bucket in (src_bucket, dest_bucket):
        try:
            client.head_bucket(Bucket=bucket)
            regions[bucket] = _bucket_region(client, bucket)
        except ClientError as exc:
            raise RuntimeError(f"Bucket {bucket} is not accessible: {exc}") from exc
    if regions[src_bucket] != regions[dest_bucket]:
        raise RuntimeError(
            f"Buckets are in different regions ({src_bucket}: {regions[src_bucket]}, "
            f"{dest_bucket}: {regions[dest_bucket]}); a copy would not be region-local"
        )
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


def execute_plan(
    client,
    plan: TarballPlan,
    manager: TransferManager,
    multipart_threshold: int,
    max_in_flight: int = DEFAULT_MAX_IN_FLIGHT_OBJECTS,
) -> None:
    """Copies every planned object it can; failures are recorded, not raised."""
    pending = [e for e in plan.entries if e.action in (Action.COPY, Action.OVERWRITE)]
    for start in range(0, len(pending), max_in_flight):
        in_flight = []
        for entry in pending[start : start + max_in_flight]:
            entry.started_at = now_utc()
            source = entry.source
            try:
                future = manager.copy(
                    copy_source={
                        "Bucket": source.bucket,
                        "Key": source.key,
                        **(
                            {"VersionId": source.version_id}
                            if source.version_id
                            else {}
                        ),
                    },
                    bucket=plan.dest_bucket,
                    key=entry.dest_key,
                    extra_args=copy_extra_args(source, multipart_threshold),
                )
            except Exception as exc:
                _record_failure(entry, exc)
                continue
            in_flight.append((entry, future))
        for entry, future in in_flight:
            try:
                future.result()
                dest, method = verify_copy(client, entry, plan.dest_bucket)
            except Exception as exc:
                _record_failure(entry, exc)
                continue
            entry.status = "copied"
            entry.verification = method
            entry.dest_version_id_after = dest.version_id
            entry.finished_at = now_utc()
            print(f"[OK] {entry.dest_key} (verified by {method})")


def _json_value(value):
    """JSON encoder fallback for datetimes and enums in the report."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, enum.Enum):
        return value.value
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def summarize(plan: TarballPlan) -> dict:
    """Counts and bytes by action, folder and status, plus run duration."""
    by_action = {}
    by_folder = {}
    for entry in plan.entries:
        for bucket, name in (
            (by_action, entry.action.value),
            (by_folder, entry.folder),
        ):
            counts = bucket.setdefault(name, {"objects": 0, "bytes": 0})
            counts["objects"] += 1
            counts["bytes"] += entry.source.size
    statuses = {}
    for entry in plan.entries:
        statuses[entry.status] = statuses.get(entry.status, 0) + 1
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
    path.write_text(json.dumps(report, indent=2, default=_json_value) + "\n")


def print_plan(plan: TarballPlan) -> None:
    """Prints each planned action and per-folder totals for the operator to compare."""
    mode = "EXECUTE" if plan.execute else "DRY RUN"
    print(
        f"[{mode}] {plan.source_version} -> {plan.promoted_version}: "
        f"s3://{plan.src_bucket} -> s3://{plan.dest_bucket}"
    )
    for entry in plan.entries:
        size_mib = entry.source.size / (1024 * 1024)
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
            f"  {folder}: {counts['objects']} objects, {counts['bytes'] / 2**30:.2f} GiB"
        )
    for action, counts in summary["by_action"].items():
        print(f"  {action}: {counts['objects']}")


def _parse_size(text: str) -> int:
    """Parses a byte count or a KiB/MiB/GiB value such as 128MiB."""
    units = {"kib": 1024, "mib": 1024**2, "gib": 1024**3}
    lowered = text.strip().lower()
    for suffix, factor in units.items():
        if lowered.endswith(suffix):
            return int(float(lowered[: -len(suffix)]) * factor)
    return int(lowered)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # Exit 1 (not argparse's 2), since 2 means "some copies failed".
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses CLI arguments; usage errors exit 1 (see _Parser)."""
    parser = _Parser(
        description="Promote RC therock-dist tarballs to the stable-staging bucket "
        "with a server-side copy. Dry run unless --execute; the source is never modified."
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
        "--multipart-threshold",
        type=_parse_size,
        default=DEFAULT_MULTIPART_THRESHOLD_BYTES,
        help="Objects at least this large use multipart copy (bytes, or e.g. 64MiB)",
    )
    parser.add_argument(
        "--multipart-chunk-size",
        type=_parse_size,
        default=DEFAULT_MULTIPART_CHUNK_SIZE_BYTES,
        help="Part size for multipart copies (bytes, or e.g. 128MiB)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Report path (default: promotion-report-<version>-<timestamp>.json)",
    )
    args = parser.parse_args(argv)
    if args.max_concurrency < 1:
        parser.error("--max-concurrency must be at least 1")
    if args.multipart_threshold < 1 or args.multipart_chunk_size < 5 * 1024 * 1024:
        parser.error("multipart sizes must be positive; chunk size at least 5MiB")
    return args


def _caller_name(session) -> str:
    """Role or user name only, never the full ARN."""
    arn = session.client("sts").get_caller_identity()["Arn"]
    resource = arn.split(":", 5)[-1]
    return "/".join(resource.split("/")[1:]) or resource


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
        "s3", config=Config(retries={"mode": "adaptive", "max_attempts": 10})
    )
    plan = TarballPlan(
        started_at=started_at,
        caller=_caller_name(session),
        source_version=args.source_version,
        promoted_version=promoted_version,
        src_bucket=SRC_BUCKET,
        dest_bucket=DEST_BUCKET,
        folders=folders,
        execute=args.execute,
        overwrite=args.overwrite,
    )
    try:
        if args.execute:
            preflight(client, SRC_BUCKET, DEST_BUCKET)
        plan.entries = plan_entries(
            client,
            SRC_BUCKET,
            DEST_BUCKET,
            folders,
            args.source_version,
            promoted_version,
            args.overwrite,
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
            manager = TransferManager(
                client,
                TransferConfig(
                    max_concurrency=args.max_concurrency,
                    multipart_threshold=args.multipart_threshold,
                    multipart_chunksize=args.multipart_chunk_size,
                ),
            )
            try:
                execute_plan(client, plan, manager, args.multipart_threshold)
            finally:
                manager.shutdown()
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
        f"({summary['bytes'] / 2**30:.2f} GiB), {summary['duration_seconds']}s"
    )
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: returns 0 on success, 1 on plan/validation errors, 2 if some copies failed."""
    try:
        plan = run(argv)
    except (ValueError, RuntimeError, BotoCoreError, ClientError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 2 if plan.status == "partial_failure" else 0


if __name__ == "__main__":
    sys.exit(main())
