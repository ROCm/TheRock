#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""End-to-end tests of the promote_wheels.py CLI against an in-memory S3."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
sys.path.insert(0, os.fspath(Path(__file__).parent.parent.parent))

import promote_wheels
from fake_s3 import FakeS3, FakeSession
from wheel_promotion_process_test import core_wheel, jax_wheel, stage, torch_wheel

CORE_DEST = "therock-repo-amd-stable-staging-core"


class PromoteWheelsCliTest(unittest.TestCase):
    def setUp(self):
        self.s3 = FakeS3()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.report = self.tmp / "report.json"
        stage(self.s3, "core", [core_wheel()])
        stage(self.s3, "pytorch", [torch_wheel()])
        stage(self.s3, "jax", [jax_wheel()])

    def main(self, *args, version="10.0.0rc4"):
        argv = [
            f"--source-version={version}",
            f"--report={self.report}",
            f"--work-dir={self.tmp}",
            *args,
        ]
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(
            promote_wheels.boto3, "Session", lambda: FakeSession(self.s3)
        ), redirect_stdout(out), redirect_stderr(err):
            code = promote_wheels.main(argv)
        return code, out.getvalue(), err.getvalue()

    def read_report(self):
        return json.loads(self.report.read_text())

    def dest_keys(self):
        return sorted(
            key for bucket, key in self.s3.objects if "stable-staging" in bucket
        )

    def test_dry_run_reports_all_selected_products_without_uploading(self):
        code, out, _ = self.main("--include-package-glob=rocm_sdk_core-*")

        self.assertEqual(code, 0)
        self.assertEqual(self.s3.uploads, [])
        self.assertIn("[DRY RUN] 10.0.0rc4 -> 10.0.0", out)
        self.assertIn("core: 1 package,", out)
        report = self.read_report()
        self.assertEqual(report["status"], "dry_run")
        self.assertEqual(report["summary"]["packages"], 1)
        totals = report["summary"]["by_product"]
        self.assertEqual(totals["core"]["packages"], 1)
        for product in ("pytorch", "jax"):
            self.assertIn(f"{product}: 0 packages, 0.00 GiB", out)
            self.assertEqual(totals[product], {"packages": 0, "bytes": 0})

    def test_execute_promotes_every_product_and_a_rerun_skips_them(self):
        code, out, _ = self.main("--execute")

        self.assertEqual(code, 0)
        self.assertEqual(len(self.s3.uploads), 3)
        self.assertEqual(
            sorted(key.rsplit("/", 1)[-1] for key in self.dest_keys()),
            [
                "jax_rocm10_plugin-0.9.2+rocm10.0.0-cp312-cp312-manylinux_2_28_x86_64.whl",
                "rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl",
                "torch-2.10.0+rocm10.0.0-cp312-cp312-linux_x86_64.whl",
            ],
        )
        report = self.read_report()
        self.assertEqual(report["status"], "complete")
        self.assertEqual({e["status"] for e in report["entries"]}, {"promoted"})
        self.assertIn("[OK] 3/3", out)

        code, _, _ = self.main("--execute")

        self.assertEqual(code, 0)
        self.assertEqual(len(self.s3.uploads), 3)

    def test_only_the_selected_product_and_rc_are_promoted(self):
        self.s3.put(
            "therock-repo-amd-rc-core",
            "v5/rocm/core/whl-next/rocm-sdk-core/rocm_sdk_core-10.0.0rc5-py3-none-linux_x86_64.whl",
            b"next rc",
        )

        code, _, _ = self.main("--execute", "--product=core")

        self.assertEqual(code, 0)
        self.assertEqual(len(self.s3.uploads), 1)
        self.assertEqual(set(self.read_report()["summary"]["by_product"]), {"core"})

    def test_package_globs_limit_what_is_promoted_and_are_recorded_in_the_report(self):
        code, out, _ = self.main(
            "--execute",
            "--include-package-glob=torch-*",
            "--include-package-glob=rocm_sdk_*",
            "--exclude-package-glob=rocm_sdk_core*",
        )

        self.assertEqual(code, 0)
        self.assertEqual(len(self.s3.uploads), 1)
        self.assertTrue(self.dest_keys()[0].rsplit("/", 1)[-1].startswith("torch-"))
        report = self.read_report()
        self.assertEqual(report["include_globs"], ["torch-*", "rocm_sdk_*"])
        self.assertEqual(report["exclude_globs"], ["rocm_sdk_core*"])
        self.assertIn("only packages matching: torch-*, rocm_sdk_*", out)
        self.assertIn("except packages matching: rocm_sdk_core*", out)

    def test_unpromoted_object_at_the_destination_stops_before_any_upload(self):
        self.s3.put(
            CORE_DEST,
            "v5/rocm/core/whl-next/rocm-sdk-core/rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl",
            b"someone else's",
        )

        code, _, err = self.main("--execute")

        self.assertEqual(code, 1)
        self.assertIn("use --overwrite", err)
        self.assertEqual(self.s3.uploads, [])
        self.assertEqual(self.read_report()["status"], "failed")

    def test_reruns_with_the_same_report_preserve_overwrite_version_ids(self):
        key = "v5/rocm/core/whl-next/rocm-sdk-core/rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl"
        self.s3.put(CORE_DEST, key, b"someone else's")
        before = self.s3.objects[(CORE_DEST, key)]["VersionId"]

        code, _, _ = self.main("--execute", "--overwrite", "--product=core")

        self.assertEqual(code, 0)
        after = self.s3.objects[(CORE_DEST, key)]["VersionId"]
        self.assertNotEqual(after, before)
        original = self.report.read_bytes()
        (entry,) = self.read_report()["entries"]
        self.assertEqual(entry["action"], "overwrite")
        self.assertEqual(entry["dest_before"]["version_id"], before)
        self.assertEqual(entry["dest_version_id_after"], after)

        for number in (1, 2):
            code, out, _ = self.main("--execute", "--product=core")
            self.assertEqual(code, 0)
            rerun = self.tmp / f"report-{number}.json"
            self.assertIn(f"Report: {rerun}", out)
            (skipped,) = json.loads(rerun.read_text())["entries"]
            self.assertEqual(skipped["status"], "skipped")
            self.assertEqual(self.report.read_bytes(), original)
        self.assertEqual(self.s3.uploads, [(CORE_DEST, key)])

    def test_overwrite_repacks_only_the_selected_wheel_from_the_same_rc(self):
        code, _, _ = self.main("--execute")
        self.assertEqual(code, 0)
        key = next(key for bucket, key in self.s3.uploads if bucket == CORE_DEST)
        before = self.s3.objects[(CORE_DEST, key)]["VersionId"]
        self.s3.uploads.clear()
        self.report = self.tmp / "repack.json"

        code, _, _ = self.main(
            "--execute",
            "--overwrite",
            "--include-package-glob=rocm_sdk_core-10.0.0rc4-py3-none-linux_x86_64.whl",
        )

        self.assertEqual(code, 0)
        self.assertEqual(self.s3.uploads, [(CORE_DEST, key)])
        (entry,) = self.read_report()["entries"]
        self.assertEqual(entry["action"], "overwrite")
        self.assertEqual(entry["dest_before"]["version_id"], before)
        self.assertNotEqual(entry["dest_version_id_after"], before)

    def test_failed_verification_records_rollback_id_and_blocks_rerun(self):
        self.s3.corrupt_upload = lambda bucket, key, data: data[:-1]

        code, _, err = self.main("--execute", "--max-concurrency=1")

        self.assertEqual(code, 2)
        report = self.read_report()
        self.assertEqual(report["status"], "partial_failure")
        self.assertEqual(
            sorted(e["status"] for e in report["entries"]),
            ["failed", "planned", "planned"],
        )
        self.assertIn("[FAILED]", err)
        (dest,) = self.s3.uploads
        (failed,) = [e for e in report["entries"] if e["status"] == "failed"]
        self.assertEqual(
            failed["dest_version_id_after"], self.s3.objects[dest]["VersionId"]
        )
        self.assertIsNone(failed["promoted_size"])
        self.assertIn("bytes, uploaded", failed["error"])

        self.s3.corrupt_upload = None
        code, _, err = self.main("--execute")

        self.assertEqual(code, 1)
        self.assertIn("--overwrite", err)
        self.assertEqual(self.s3.uploads, [dest])

    def test_report_that_cannot_be_written_after_uploads_exits_2(self):
        real = promote_wheels.write_report

        def failing_after_the_first_upload(plan, path):
            if any(e.status == "promoted" for e in plan.entries):
                raise OSError("disk full")
            real(plan, path)

        with mock.patch.object(
            promote_wheels, "write_report", failing_after_the_first_upload
        ):
            code, _, err = self.main("--execute", "--max-concurrency=1")

        self.assertEqual(code, 2)
        self.assertIn("disk full", err)

    def test_destination_without_versioning_stops_before_planning(self):
        self.s3.versioning = None
        self.s3.listed.clear()

        code, _, err = self.main("--execute")

        self.assertEqual(code, 1)
        self.assertIn("must have versioning Enabled", err)
        self.assertEqual((self.s3.listed, self.s3.uploads), ([], []))

    def test_no_matching_packages_is_an_error(self):
        for version, flags in (
            ("10.0.0rc9", []),
            ("10.0.0rc4", ["--include-package-glob=nothing*"]),
        ):
            with self.subTest(version=version, flags=flags):
                code, _, err = self.main("--execute", *flags, version=version)
                self.assertEqual(code, 1)
                self.assertIn(f"No {version} packages found", err)
                self.assertEqual(self.s3.uploads, [])

    def test_versions_before_10_are_refused(self):
        code, _, err = self.main(version="9.0.0rc1")

        self.assertEqual(code, 1)
        self.assertIn("only 10.x and later", err)

    def test_work_dir_must_exist_and_be_writable(self):
        for path, reason in (
            (self.tmp / "missing", "not a directory"),
            (self.tmp, "not writable"),
        ):
            with self.subTest(path=path), mock.patch("os.access", return_value=False):
                err = io.StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as ex:
                    promote_wheels.parse_arguments(
                        ["--source-version=10.0.0rc4", f"--work-dir={path}"]
                    )
                self.assertEqual(ex.exception.code, 1)
                self.assertIn(reason, err.getvalue())


if __name__ == "__main__":
    unittest.main()
