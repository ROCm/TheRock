# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Schedules concurrent package promotions and handles each download, repack and upload."""

import contextlib
import io
import sys
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from wheel_promotion.plan import (
    Action,
    ObjectInfo,
    WheelEntry,
    head_object,
    is_stamped_from,
    now_utc,
    promotion_stamp,
)
from wheel_promotion.repack import promote_targz_sdist, promote_wheel

LOG_TAIL_LINES = 20
DOWNLOAD_CHUNK_BYTES = 8 * 1024**2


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


def run_entries(
    entries: list[WheelEntry],
    process: Callable[[WheelEntry], None],
    max_concurrency: int,
    on_finished: Callable[[WheelEntry], None],
) -> None:
    """Runs process on every entry that needs promoting, max_concurrency at a time.

    After the first failure no new entry is started and the ones in flight finish. Failures are recorded
    on the entry, not raised; entries that were never started stay "planned". on_finished runs on the calling
    thread after each entry that ran.
    """
    stop = threading.Event()

    def work(entry: WheelEntry) -> bool:
        if stop.is_set():
            return False
        try:
            process(entry)
        except Exception as exc:
            stop.set()
            entry.status = "failed"
            entry.error = str(exc)
            entry.finished_at = now_utc()
        return True

    todo = [e for e in entries if e.action in (Action.PROMOTE, Action.OVERWRITE)]
    with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
        futures = {}
        try:
            for entry in todo:
                futures[pool.submit(work, entry)] = entry
            for future in as_completed(futures):
                if future.result():
                    on_finished(futures[future])
        except BaseException:
            # Ctrl-C while submitting or collecting, or a bug in on_finished: nothing queued should start.
            stop.set()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
