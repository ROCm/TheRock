# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Promotes one package: download, repack with the final version, upload, delete the local files."""

import contextlib
import io
import sys
import tempfile
import threading
from pathlib import Path

from promotion_common import BYTES_PER_MIB, now_utc
from wheel_promotion.plan import (
    ObjectInfo,
    WheelEntry,
    head_object,
    is_stamped_from,
    promotion_stamp,
)
from wheel_promotion.repack import promote_targz_sdist, promote_wheel

LOG_TAIL_LINES = 20
DOWNLOAD_CHUNK_BYTES = 8 * BYTES_PER_MIB


def download_object(client, source: ObjectInfo, path: Path) -> None:
    """Streams the source object to path; IfMatch makes S3 refuse it if the object changed since planning."""
    response = client.get_object(
        Bucket=source.bucket, Key=source.key, IfMatch=source.etag
    )
    written = 0
    with path.open("wb") as file:
        for chunk in response["Body"].iter_chunks(DOWNLOAD_CHUNK_BYTES):
            file.write(chunk)
            written += len(chunk)
    if written != source.size:
        raise RuntimeError(
            f"Downloaded {written} bytes of s3://{source.bucket}/{source.key}, expected {source.size}"
        )


def upload_object(client, path: Path, entry: WheelEntry, transfer_config) -> None:
    """Uploads the promoted package with the promotion stamp and records its new version ID on the entry.

    The object is read back afterwards: an upload only counts once S3 reports the same size and the stamp.
    """
    size = path.stat().st_size
    client.upload_file(
        str(path),
        entry.dest_bucket,
        entry.dest_key,
        ExtraArgs={"Metadata": promotion_stamp(entry.source, size)},
        Config=transfer_config,
    )
    dest_uri = f"s3://{entry.dest_bucket}/{entry.dest_key}"
    uploaded = head_object(client, entry.dest_bucket, entry.dest_key)
    if uploaded is None:
        raise RuntimeError(f"{dest_uri} missing after upload")
    # Recorded before the checks, so a failed one still tells which version to roll back.
    entry.dest_version_id_after = uploaded.version_id
    if uploaded.size != size:
        raise RuntimeError(f"{dest_uri} has {uploaded.size} bytes, uploaded {size}")
    if not is_stamped_from(entry.source, uploaded):
        raise RuntimeError(f"{dest_uri} is missing its promotion stamp after upload")
    entry.promoted_size = size


class ThreadOutput(io.TextIOBase):
    """A sys.stdout that gives each thread its own buffer while it has one.

    The promote code prints a lot; per-thread buffers keep that from interleaving, and the tail is attached to a failure.
    """

    def __init__(self, real):
        self.real = real
        self._local = threading.local()

    def capture(self) -> io.StringIO:
        self._local.buffer = io.StringIO()
        return self._local.buffer

    def release(self) -> None:
        self._local.buffer = None

    def write(self, text: str) -> int:
        buffer = getattr(self._local, "buffer", None)
        return (buffer or self.real).write(text)

    def flush(self) -> None:
        self.real.flush()


@contextlib.contextmanager
def thread_output():
    """Installs ThreadOutput as sys.stdout for the duration of the run."""
    output = ThreadOutput(sys.stdout)
    sys.stdout = output
    try:
        yield output
    finally:
        sys.stdout = output.real


def promote_file(path: Path) -> None:
    """Rewrites the package next to itself with the final version; raises if there is nothing to promote."""
    promote = promote_wheel if path.suffix == ".whl" else promote_targz_sdist
    if not promote(path):
        raise RuntimeError(f"{path.name} has no rc marker, nothing to promote")


def process_entry(
    entry: WheelEntry, client, transfer_config, output: ThreadOutput
) -> None:
    """Downloads, promotes and uploads one package and always removes its local files.

    Raises on any failure; on success the entry is marked "promoted".
    """
    entry.started_at = now_utc()
    buffer = output.capture()
    try:
        expected = entry.dest_key.rsplit("/", 1)[-1]
        with tempfile.TemporaryDirectory(prefix="wheel-promotion-") as tmp:
            local = Path(tmp) / entry.source.key.rsplit("/", 1)[-1]
            download_object(client, entry.source, local)
            promote_file(local)
            produced = [path for path in Path(tmp).iterdir() if path != local]
            if [path.name for path in produced] != [expected]:
                raise RuntimeError(
                    f"Promotion produced {sorted(p.name for p in produced)}, expected [{expected!r}]"
                )
            # Only after the promoted file exists, and before the upload so peak disk stays low.
            local.unlink()
            upload_object(client, produced[0], entry, transfer_config)
    except Exception as exc:
        tail = "\n".join(buffer.getvalue().splitlines()[-LOG_TAIL_LINES:])
        detail = f"\n--- last output ---\n{tail}" if tail else ""
        raise RuntimeError(f"{type(exc).__name__}: {exc}{detail}") from exc
    finally:
        output.release()
    entry.status = "promoted"
    entry.finished_at = now_utc()
