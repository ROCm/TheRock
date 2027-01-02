#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for wheel_promotion/plan.py."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
sys.path.insert(0, os.fspath(Path(__file__).parent.parent.parent))

from fake_s3 import FakeS3
from wheel_promotion import plan as wp

RC = "10.0.0rc4"
CORE_RC = "rocm_sdk_core-10.0.0rc4-py3-none-linux_x86_64.whl"
CORE_FINAL = "rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl"
TORCH_RC = "torch-2.10.0+rocm10.0.0rc4-cp312-cp312-linux_x86_64.whl"
TORCH_FINAL = "torch-2.10.0+rocm10.0.0-cp312-cp312-linux_x86_64.whl"
CORE_SRC_BUCKET = "therock-repo-amd-rc-core"
CORE_DEST_BUCKET = "therock-repo-amd-stable-staging-core"
CORE_SRC_KEY = f"v5/rocm/core/whl-next/rocm-sdk-core/{CORE_RC}"
CORE_DEST_KEY = f"v5/rocm/core/whl-next/rocm-sdk-core/{CORE_FINAL}"
TORCH_SRC_KEY = f"v5/rocm/pytorch/whl-next/torch/{TORCH_RC}"


def plan(s3, products=("core", "pytorch", "jax"), overwrite=False):
    return wp.plan_entries(s3, RC, products, "whl-next", overwrite)


class PromotedFilenameTest(unittest.TestCase):
    def test_matching_packages_drop_only_the_rocm_rc_and_sort_platform_tags(self):
        cases = (
            (CORE_RC, CORE_FINAL),
            (TORCH_RC, TORCH_FINAL),
            ("rocm-10.0.0rc4.tar.gz", "rocm-10.0.0.tar.gz"),
            (
                "torch-2.10.0rc1+rocm10.0.0rc4-py3-none-any.whl",
                "torch-2.10.0rc1+rocm10.0.0-py3-none-any.whl",
            ),
            (
                "triton-3.4.0+rocm10.0.0rc4-cp312-cp312-manylinux_2_28_x86_64.manylinux2014_x86_64.whl",
                "triton-3.4.0+rocm10.0.0-cp312-cp312-manylinux2014_x86_64.manylinux_2_28_x86_64.whl",
            ),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertTrue(wp.version_matches(source, RC))
                self.assertEqual(wp.promoted_filename(source), expected)

    def test_invalid_packages_cannot_be_promoted(self):
        cases = {
            CORE_FINAL: "no rc marker",
            TORCH_FINAL: "no rc marker",
            "torch-2.10.0+rocm10.0.0rc4.zip": "only .whl and .tar.gz",
        }
        for filename, reason in cases.items():
            with self.subTest(filename=filename), self.assertRaisesRegex(
                ValueError, reason
            ):
                wp.promoted_filename(filename)

    def test_version_match_ignores_prefix_matches_and_build_tags(self):
        for filename in (
            "rocm_sdk_core-10.0.0rc40-py3-none-any.whl",
            "rocm_sdk_core-10.0.0rc5-10.0.0rc4-py3-none-any.whl",
            "stray.whl",
        ):
            with self.subTest(filename=filename):
                self.assertFalse(wp.version_matches(filename, RC))


class PlanEntriesTest(unittest.TestCase):
    def setUp(self):
        self.s3 = FakeS3()
        self.core_etag = self.s3.put(CORE_SRC_BUCKET, CORE_SRC_KEY, b"core-rc")

    def test_new_package_is_promoted_to_the_stable_staging_bucket(self):
        (entry,) = plan(self.s3, products=["core"])

        self.assertEqual(
            (entry.product, entry.dest_bucket, entry.dest_key, entry.action),
            ("core", CORE_DEST_BUCKET, CORE_DEST_KEY, wp.Action.PROMOTE),
        )
        self.assertEqual(
            (
                entry.source.bucket,
                entry.source.key,
                entry.source.size,
                entry.source.etag,
            ),
            (CORE_SRC_BUCKET, CORE_SRC_KEY, 7, self.core_etag),
        )

    def test_skip_requires_every_field_of_the_promotion_stamp(self):
        data = b"promoted"
        stamp = {
            wp.STAMP_SOURCE_ETAG: self.core_etag,
            wp.STAMP_SOURCE_KEY: f"{CORE_SRC_BUCKET}/{CORE_SRC_KEY}",
            wp.STAMP_SIZE: str(len(data)),
        }
        self.s3.put(CORE_DEST_BUCKET, CORE_DEST_KEY, data, stamp)
        (entry,) = plan(self.s3, products=["core"])
        self.assertEqual(
            (entry.action, entry.status), (wp.Action.SKIP_PROMOTED, "skipped")
        )

        for field, value in (
            (wp.STAMP_SIZE, str(len(data) + 1)),
            (wp.STAMP_SOURCE_KEY, "other/key"),
            (wp.STAMP_SOURCE_ETAG, '"other-etag"'),
        ):
            with self.subTest(field=field):
                self.s3.put(
                    CORE_DEST_BUCKET, CORE_DEST_KEY, data, {**stamp, field: value}
                )
                (entry,) = plan(self.s3, products=["core"])
                self.assertEqual(
                    (entry.action, entry.status), (wp.Action.COLLISION, "collision")
                )

    def test_unstamped_destination_is_a_collision_unless_overwriting(self):
        self.s3.put(CORE_DEST_BUCKET, CORE_DEST_KEY, b"someone else's")

        (collision,) = plan(self.s3, products=["core"])
        (overwrite,) = plan(self.s3, products=["core"], overwrite=True)

        self.assertEqual(collision.action, wp.Action.COLLISION)
        self.assertEqual(overwrite.action, wp.Action.OVERWRITE)
        self.assertEqual(overwrite.dest_before.size, len(b"someone else's"))

    def test_only_packages_of_the_requested_version_directly_in_a_package_directory_are_planned(
        self,
    ):
        root = "v5/rocm/core/whl-next/"
        self.s3.put(CORE_SRC_BUCKET, root + "rocm-sdk-core/index.html", b"<html>")
        self.s3.put(CORE_SRC_BUCKET, root + f"rocm-sdk-core/{CORE_RC}.metadata", b"m")
        self.s3.put(CORE_SRC_BUCKET, root + f"rocm-sdk-core/extra/{CORE_RC}", b"nested")
        self.s3.put(
            CORE_SRC_BUCKET,
            root + "rocm-sdk-core/rocm_sdk_core-10.0.0rc3-py3-none-linux_x86_64.whl",
            b"older rc",
        )

        entries = plan(self.s3, products=["core"])

        self.assertEqual([e.source.key for e in entries], [CORE_SRC_KEY])

    def test_include_globs_limit_the_packages_and_exclude_globs_win(self):
        self.s3.put("therock-repo-amd-rc-pytorch", TORCH_SRC_KEY, b"torch-rc")
        vision_key = "v5/rocm/pytorch/whl-next/torchvision/torchvision-0.25.0+rocm10.0.0rc4-cp312-cp312-linux_x86_64.whl"
        self.s3.put("therock-repo-amd-rc-pytorch", vision_key, b"vision-rc")
        cases = (
            ([], [], [CORE_SRC_KEY, TORCH_SRC_KEY, vision_key]),
            (["torch-*"], [], [TORCH_SRC_KEY]),
            (["torch-*", "rocm_*"], [], [CORE_SRC_KEY, TORCH_SRC_KEY]),
            ([], ["torch*"], [CORE_SRC_KEY]),
            (["torch*"], ["torchvision*"], [TORCH_SRC_KEY]),
            (["Torch-*"], [], []),
            (["orch-*"], [], []),
        )
        for include, exclude, expected in cases:
            with self.subTest(include=include, exclude=exclude):
                entries = wp.plan_entries(
                    self.s3,
                    RC,
                    ["core", "pytorch"],
                    "whl-next",
                    False,
                    include,
                    exclude,
                )
                self.assertCountEqual([e.source.key for e in entries], expected)

    def test_every_product_bucket_is_read(self):
        self.s3.put(CORE_SRC_BUCKET, "v5/rocm/core/whl-next/ignored/readme.txt", b"x")
        self.s3.put("therock-repo-amd-rc-pytorch", TORCH_SRC_KEY, b"torch-rc")

        entries = plan(self.s3)

        self.assertEqual(
            sorted((e.product, e.dest_bucket) for e in entries),
            [
                ("core", CORE_DEST_BUCKET),
                ("pytorch", "therock-repo-amd-stable-staging-pytorch"),
            ],
        )
        self.assertEqual(
            set(self.s3.listed),
            {
                f"therock-repo-amd-{stream}-{product}"
                for product in ("core", "jax", "pytorch")
                for stream in ("rc", "stable-staging")
            },
        )

    def test_all_packages_that_cannot_be_planned_are_reported_together(self):
        root = "v5/rocm/core/whl-next/"
        self.s3.put(
            CORE_SRC_BUCKET, root + "mystery/mystery-10.0.0rc4-py3-none-any.whl", b"1"
        )
        self.s3.put(
            CORE_SRC_BUCKET, root + "rocm-sdk-devel/rocm_sdk_devel-10.0.0rc4.zip", b"2"
        )
        self.s3.put(
            CORE_SRC_BUCKET,
            root + "torch/torch-2.10.0+rocm10.0.0rc4-cp312-cp312-linux_x86_64.whl",
            b"3",
        )

        with self.assertRaises(RuntimeError) as raised:
            plan(self.s3, products=["core"])

        message = str(raised.exception)
        self.assertIn("mystery-10.0.0rc4", message)
        self.assertIn("rocm_sdk_devel-10.0.0rc4.zip cannot be promoted", message)
        self.assertIn("is in the core bucket but belongs to another product", message)

    def test_two_packages_promoted_to_the_same_name_are_an_error(self):
        # The repacked wheel sorts compressed tags, so both end up with the same name.
        root = "v5/rocm/core/whl-next/rocm-sdk-core/rocm_sdk_core-10.0.0rc4-py3-none-"
        self.s3.put(
            CORE_SRC_BUCKET, root + "linux_x86_64.manylinux2014_x86_64.whl", b"x"
        )
        self.s3.put(
            CORE_SRC_BUCKET, root + "manylinux2014_x86_64.linux_x86_64.whl", b"y"
        )

        with self.assertRaisesRegex(RuntimeError, "more than one package"):
            plan(self.s3, products=["core"])


class PreflightTest(unittest.TestCase):
    def test_inaccessible_bucket_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "not accessible"):
            wp.preflight(FakeS3(missing_buckets=[CORE_SRC_BUCKET]), ["core"])


class CheckDiskSpaceTest(unittest.TestCase):
    def entries(self, sizes):
        s3 = FakeS3()
        for i, size in enumerate(sizes):
            s3.put(
                CORE_SRC_BUCKET,
                f"v5/rocm/core/whl-next/rocm-sdk-core/rocm_sdk_core-10.0.0rc4-{i}-py3-none-linux_x86_64.whl",
                b"x" * size,
            )
        return plan(s3, products=["core"])

    def test_needs_room_for_the_largest_packages_running_at_once(self):
        entries = self.entries([10, 30, 20])

        with mock.patch.object(wp.shutil, "disk_usage") as usage:
            usage.return_value.free = (30 + 20) * wp.DISK_FACTOR
            wp.check_disk_space(Path("."), entries, max_concurrency=2)
            usage.return_value.free -= 1
            with self.assertRaisesRegex(RuntimeError, "lower --max-concurrency"):
                wp.check_disk_space(Path("."), entries, max_concurrency=2)


if __name__ == "__main__":
    unittest.main()
