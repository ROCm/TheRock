# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Runs the per-package promotion on a thread pool and stops at the first failure."""

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

from promotion_common import now_utc
from wheel_promotion.plan import Action, WheelEntry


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
