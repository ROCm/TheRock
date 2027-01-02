# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Plan for promoting a release candidate's Python packages: what exists, where it goes, what is already there."""

import dataclasses
import enum
import fnmatch
import re
import shutil
from collections import Counter
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from botocore.exceptions import ClientError
from packaging.version import Version

from _therock_utils.python_package_paths import (
    ACCEPTED_FILE_EXTENSIONS,
    REPO_BUCKET_PRODUCT_NAMES,
    infer_structured_product,
    repo_product_bucket,
    structured_key,
)
from promotion_versions import compute_new_version_str, promoted_wheel_version

SRC_STREAM = "rc"
DEST_STREAM = "stable-staging"
PRODUCTS = tuple(REPO_BUCKET_PRODUCT_NAMES)
BYTES_PER_GIB = 1024**3
# Download, unpacked tree and repacked wheel; the unpacked tree is larger than the compressed wheel.
DISK_FACTOR = 4
# Written on every promoted object: proves a destination object came from this exact source, since a repacked wheel cannot be hashed against it.
STAMP_PREFIX = "therock-wheel-promotion-"
STAMP_SOURCE_ETAG = STAMP_PREFIX + "source-etag"
STAMP_SOURCE_KEY = STAMP_PREFIX + "source-key"
# The size the repacked package had, so an object cut short after the stamp was written is not taken for a promoted one.
STAMP_SIZE = STAMP_PREFIX + "size"

_MISSING_OBJECT_CODES = {"404", "NoSuchKey", "NotFound"}


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


class Action(str, enum.Enum):
    """What the plan will do with one package."""

    PROMOTE = "promote"
    OVERWRITE = "overwrite"
    SKIP_PROMOTED = "skip_promoted"
    COLLISION = "collision"


@dataclasses.dataclass(frozen=True)
class ObjectInfo:
    """An S3 object as listed or read from HeadObject.

    Attributes:
        etag: ETag as returned by S3, quotes included, e.g. '"9b2cf535f27731c974343645a3985328-3"'.
        version_id: Version ID on a versioned bucket, else None.
        metadata: User metadata, e.g. {"therock-wheel-promotion-source-etag": '"9b2c..."'}; S3 lowercases the keys.
    """

    bucket: str
    key: str
    size: int
    etag: str
    version_id: str | None = None
    metadata: dict[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class WheelEntry:
    """One source package, its destination, and the outcome of promoting it.

    Attributes:
        product: "core", "pytorch" or "jax".
        dest_key: Destination key with the promoted filename, e.g.
            "v5/rocm/pytorch/whl-next/torch/torch-2.10.0+rocm10.0.0-cp312-cp312-linux_x86_64.whl".
        dest_before: Destination object before the run (kept for rollback), None if absent.
        status: "planned", "skipped", "collision", "promoted" or "failed".
        promoted_size: Size in bytes of the uploaded package, else None.
        dest_version_id_after: Destination version ID after the upload, else None.
        error: "<ExceptionType>: <message>" when status is "failed", else None.
    """

    product: str
    source: ObjectInfo
    dest_bucket: str
    dest_key: str
    dest_before: ObjectInfo | None
    action: Action
    status: str = "planned"
    promoted_size: int | None = None
    dest_version_id_after: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None


@dataclasses.dataclass
class WheelPlan:
    """A whole promotion run: inputs, entries and overall status; this is what the report records.

    Attributes:
        caller: Role or user name that ran the promotion, e.g. "ExampleRole/example-session".
        source_version: RC version, e.g. "10.2.0rc2".
        promoted_version: Final version, e.g. "10.2.0".
        index: Python index promoted, e.g. "whl-next".
        products: Products in scope, e.g. ["core", "pytorch", "jax"].
        include_globs: Filename patterns a package must match to be promoted, e.g. ["torch-2.15*"]; empty means all.
        exclude_globs: Filename patterns that keep a package from being promoted, e.g. ["torch-2.8*"].
        status: "planning", "dry_run", "executing", "complete", "partial_failure" or "failed".
        error: Why the run failed when status is "failed", else None.
    """

    started_at: datetime
    caller: str
    source_version: str
    promoted_version: str
    index: str
    products: list[str]
    execute: bool
    overwrite: bool
    max_concurrency: int
    include_globs: list[str] = dataclasses.field(default_factory=list)
    exclude_globs: list[str] = dataclasses.field(default_factory=list)
    entries: list[WheelEntry] = dataclasses.field(default_factory=list)
    status: str = "planning"
    error: str | None = None
    completed_at: datetime | None = None


def filename_version(filename: str) -> str:
    """Returns the version field of a wheel or sdist filename, e.g. torch-2.10.0+rocm10.2.0rc2-cp312-...whl -> 2.10.0+rocm10.2.0rc2."""
    stem = filename.removesuffix(".whl").removesuffix(".tar.gz").removesuffix(".zip")
    if filename.endswith(".whl"):
        fields = stem.split("-")
        return fields[1] if len(fields) > 1 else ""
    return stem.rpartition("-")[2]


def version_matches(filename: str, version: str) -> bool:
    """True if the version of filename is, or ends in the ROCm part, exactly this version.

    10.2.0rc2 matches rocm_sdk_core-10.2.0rc2-... and torch-2.10.0+rocm10.2.0rc2-..., not 10.2.0rc20 or a build tag.
    """
    found = filename_version(filename)
    return found == version or bool(re.search(rf"[+.]rocm{re.escape(version)}$", found))


def promoted_filename(filename: str) -> str:
    """Returns the filename a package gets when promoted, e.g.:

    torch-2.10.0+rocm10.2.0rc2-cp312-cp312-linux_x86_64.whl -> torch-2.10.0+rocm10.2.0-cp312-cp312-linux_x86_64.whl

    Raises:
        ValueError: if the file type cannot be promoted or has no rc marker.
    """
    if filename.endswith(".whl"):
        distribution, version, *rest = filename.removesuffix(".whl").split("-")
        promoted = promoted_wheel_version(Version(version))
        if promoted is None:
            raise ValueError(f"{filename} has no rc marker, nothing to promote")
        base, local = promoted
        new_version = str(Version(f"{base}+{local}")) if local else base
        # The repacked wheel lists the compressed tags of each tag field sorted.
        tags = [".".join(sorted(tag.split("."))) for tag in rest[-3:]]
        return "-".join([distribution, new_version, *rest[:-3], *tags]) + ".whl"
    if filename.endswith(".tar.gz"):
        name, _, version = filename.removesuffix(".tar.gz").rpartition("-")
        new_version = compute_new_version_str(str(Version(version)), "rc", "release")
        if new_version is None:
            raise ValueError(f"{filename} has no rc marker, nothing to promote")
        return f"{name}-{new_version}.tar.gz"
    raise ValueError(f"{filename} cannot be promoted, only .whl and .tar.gz")


def promotion_stamp(source: ObjectInfo, promoted_size: int) -> dict[str, str]:
    """Metadata written on the promoted object so a rerun can recognise it."""
    return {
        STAMP_SOURCE_ETAG: source.etag,
        STAMP_SOURCE_KEY: f"{source.bucket}/{source.key}",
        STAMP_SIZE: str(promoted_size),
    }


def is_stamped_from(source: ObjectInfo, dest: ObjectInfo) -> bool:
    """True if dest was promoted from source and still has the size it was uploaded with."""
    lowered = {key.lower(): value for key, value in dest.metadata.items()}
    return all(
        lowered.get(key) == value
        for key, value in promotion_stamp(source, dest.size).items()
    )


def list_objects(client, bucket: str, prefix: str) -> list[dict]:
    """Returns all objects (Key, Size, ETag) under a prefix, sorted by key."""
    objects = []
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=prefix
    ):
        objects.extend(page.get("Contents", []))
    return sorted(objects, key=lambda item: item["Key"])


def head_object(client, bucket: str, key: str) -> ObjectInfo | None:
    """Returns the object with its user metadata, or None if absent."""
    try:
        response = client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if str(exc.response.get("Error", {}).get("Code")) in _MISSING_OBJECT_CODES:
            return None
        raise
    return ObjectInfo(
        bucket=bucket,
        key=key,
        size=int(response["ContentLength"]),
        etag=response["ETag"],
        version_id=response.get("VersionId"),
        metadata=dict(response.get("Metadata", {})),
    )


def _is_package_key(root: str, key: str) -> bool:
    """True for <root><package>/<file>, the only depth packages are published at."""
    if not key.startswith(root):
        return False
    parts = key.removeprefix(root).split("/")
    return len(parts) == 2 and all(parts)


def is_selected(
    filename: str, include_globs: Iterable[str], exclude_globs: Iterable[str]
) -> bool:
    """True if filename matches an include glob (or there are none) and no exclude glob."""
    include = list(include_globs)
    if include and not any(fnmatch.fnmatchcase(filename, glob) for glob in include):
        return False
    return not any(fnmatch.fnmatchcase(filename, glob) for glob in exclude_globs)


def plan_entries(
    client,
    source_version: str,
    products: Iterable[str],
    index: str,
    overwrite: bool,
    include_globs: Iterable[str] = (),
    exclude_globs: Iterable[str] = (),
) -> list[WheelEntry]:
    """Lists the RC packages of each product and decides promote/skip/overwrite/collision for each.

    Packages are limited by the filename globs, e.g. include_globs=["torch-2.15*"] or exclude_globs=["torch-2.8*"].

    Raises:
        RuntimeError: listing every package that cannot be planned, so the operator sees them all at once.
    """
    entries = []
    problems = []
    for product in products:
        src_bucket = repo_product_bucket(SRC_STREAM, product)
        dest_bucket = repo_product_bucket(DEST_STREAM, product)
        root = f"v5/rocm/{product}/{index}/"
        existing = {item["Key"] for item in list_objects(client, dest_bucket, root)}
        for item in list_objects(client, src_bucket, root):
            key = item["Key"]
            filename = key.rsplit("/", 1)[-1]
            if not (
                _is_package_key(root, key)
                and filename.endswith(ACCEPTED_FILE_EXTENSIONS)
                and version_matches(filename, source_version)
                and is_selected(filename, include_globs, exclude_globs)
            ):
                continue
            try:
                if infer_structured_product(filename) != product:
                    raise ValueError(
                        f"{filename} is in the {product} bucket but belongs to another product"
                    )
                dest_key = structured_key(product, index, promoted_filename(filename))
            except ValueError as exc:
                problems.append(str(exc))
                continue
            source = ObjectInfo(src_bucket, key, int(item["Size"]), item["ETag"])
            dest = (
                head_object(client, dest_bucket, dest_key)
                if dest_key in existing
                else None
            )
            if dest is None:
                action = Action.PROMOTE
            elif overwrite:
                action = Action.OVERWRITE
            elif is_stamped_from(source, dest):
                action = Action.SKIP_PROMOTED
            else:
                action = Action.COLLISION
            entry = WheelEntry(product, source, dest_bucket, dest_key, dest, action)
            if action is Action.SKIP_PROMOTED:
                entry.status = "skipped"
            elif action is Action.COLLISION:
                entry.status = "collision"
            entries.append(entry)
    written = Counter((e.dest_bucket, e.dest_key) for e in entries)
    problems.extend(
        f"{bucket}/{key} would be written by more than one package"
        for (bucket, key), count in sorted(written.items())
        if count > 1
    )
    if problems:
        raise RuntimeError("Cannot plan:\n  " + "\n  ".join(problems))
    return entries


def preflight(client, products: Iterable[str]) -> None:
    """Fails before anything is uploaded if the buckets cannot safely take a promotion."""
    for product in products:
        for stream in (SRC_STREAM, DEST_STREAM):
            bucket = repo_product_bucket(stream, product)
            try:
                client.head_bucket(Bucket=bucket)
            except ClientError as exc:
                raise RuntimeError(f"Bucket {bucket} is not accessible: {exc}") from exc
        dest_bucket = repo_product_bucket(DEST_STREAM, product)
        status = client.get_bucket_versioning(Bucket=dest_bucket).get("Status")
        if status != "Enabled":
            raise RuntimeError(
                f"Destination bucket {dest_bucket} must have versioning Enabled "
                f"(is {status or 'not configured'}) so overwrites can be rolled back"
            )


def check_disk_space(
    work_dir: Path, entries: Iterable[WheelEntry], max_concurrency: int
) -> None:
    """Fails if work_dir cannot hold the largest packages running at once."""
    sizes = sorted(
        (
            e.source.size
            for e in entries
            if e.action in (Action.PROMOTE, Action.OVERWRITE)
        ),
        reverse=True,
    )
    needed = sum(sizes[:max_concurrency]) * DISK_FACTOR
    free = shutil.disk_usage(work_dir).free
    if free < needed:
        raise RuntimeError(
            f"{work_dir} has {free / BYTES_PER_GIB:.1f} GiB free but {max_concurrency} parallel "
            f"packages can need {needed / BYTES_PER_GIB:.1f} GiB; lower --max-concurrency or use --work-dir"
        )
