#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for wheel_promotion/runner.py."""

import os
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
sys.path.insert(0, os.fspath(Path(__file__).parent.parent.parent))

from wheel_promotion import plan as wp
from wheel_promotion.runner import run_entries


def make_entry(name, action=wp.Action.PROMOTE):
    source = wp.ObjectInfo("src-bucket", f"v5/rocm/core/whl-next/pkg/{name}", 1, '"e"')
    return wp.WheelEntry(
        "core",
        source,
        "dest-bucket",
        f"v5/rocm/core/whl-next/pkg/final-{name}",
        None,
        action,
    )


def mark_promoted(entry):
    entry.status = "promoted"


class RunEntriesTest(unittest.TestCase):
    def test_never_runs_more_than_max_concurrency_at_once(self):
        entries = [make_entry(f"{i}.whl") for i in range(12)]
        lock = threading.Lock()
        running = peak = 0

        def process(entry):
            nonlocal running, peak
            with lock:
                running += 1
                peak = max(peak, running)
            threading.Event().wait(0.02)
            with lock:
                running -= 1
            mark_promoted(entry)

        run_entries(entries, process, 3, lambda entry: None)

        self.assertEqual(peak, 3)
        self.assertTrue(all(e.status == "promoted" for e in entries))

    def test_after_a_failure_nothing_new_starts(self):
        entries = [make_entry(f"{i}.whl") for i in range(4)]
        finished = []

        def process(entry):
            if entry is entries[1]:
                raise RuntimeError("boom")
            mark_promoted(entry)

        run_entries(entries, process, 1, finished.append)

        self.assertEqual(
            [e.status for e in entries], ["promoted", "failed", "planned", "planned"]
        )
        self.assertEqual(entries[1].error, "boom")
        self.assertIsNotNone(entries[1].finished_at)
        self.assertEqual(finished, entries[:2])

    def test_packages_in_flight_when_one_fails_finish_and_are_recorded(self):
        entries = [make_entry(f"{i}.whl") for i in range(3)]
        slow_started = threading.Event()
        failed = threading.Event()

        def process(entry):
            if entry is entries[0]:
                slow_started.set()
                failed.wait(5)
                mark_promoted(entry)
            elif entry is entries[1]:
                slow_started.wait(5)
                failed.set()
                raise RuntimeError("boom")
            else:
                mark_promoted(entry)

        run_entries(entries, process, 2, lambda entry: None)

        self.assertEqual(entries[0].status, "promoted")
        self.assertEqual(entries[1].status, "failed")
        self.assertEqual(entries[2].status, "planned")

    def test_skipped_and_colliding_packages_are_not_processed(self):
        entries = [
            make_entry("a.whl", wp.Action.SKIP_PROMOTED),
            make_entry("b.whl", wp.Action.COLLISION),
            make_entry("c.whl", wp.Action.OVERWRITE),
        ]
        processed = []

        def process(entry):
            processed.append(entry)
            mark_promoted(entry)

        run_entries(entries, process, 2, lambda entry: None)

        self.assertEqual(processed, [entries[2]])


if __name__ == "__main__":
    unittest.main()
