#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""End-to-end tests of the promote_wheels.py CLI against an in-memory S3."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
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
        ), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = promote_wheels.main(argv)
        return code, out.getvalue(), err.getvalue()

    def read_report(self):
        return json.loads(self.report.read_text())

    def dest_keys(self):
        return sorted(
            key for bucket, key in self.s3.objects if "stable-staging" in bucket
        )

    def test_dry_run_plans_every_product_and_writes_nothing(self):
        code, out, _ = self.main()

        self.assertEqual(code, 0)
        self.assertEqual(self.s3.uploads, [])
        self.assertEqual(self.read_report()["status"], "dry_run")
        self.assertEqual(self.read_report()["summary"]["packages"], 3)
        self.assertIn("[DRY RUN] 10.0.0rc4 -> 10.0.0", out)
        self.assertIn("core: 1 packages", out)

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

        code, _, _ = self.main("--execute", f"--report={self.tmp / 'rerun.json'}")

        self.assertEqual(code, 0)
        self.assertEqual(len(self.s3.uploads), 3)

    def test_product_option_limits_what_is_promoted(self):
        code, _, _ = self.main("--execute", "--product=jax")

        self.assertEqual(code, 0)
        self.assertEqual(len(self.s3.uploads), 1)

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

    def test_globs_that_match_nothing_are_an_error(self):
        code, _, err = self.main("--include-package-glob=nothing*")

        self.assertEqual(code, 1)
        self.assertIn("No 10.0.0rc4 packages found", err)
        self.assertEqual(self.s3.uploads, [])

    def test_other_rcs_are_left_alone(self):
        stage(self.s3, "core", [core_wheel()])
        self.s3.put(
            "therock-repo-amd-rc-core",
            "v5/rocm/core/whl-next/rocm-sdk-core/rocm_sdk_core-10.0.0rc5-py3-none-linux_x86_64.whl",
            b"next rc",
        )

        code, _, _ = self.main("--execute", "--product=core")

        self.assertEqual(code, 0)
        self.assertEqual(len(self.s3.uploads), 1)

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

    def test_overwrite_replaces_it_and_keeps_the_previous_version_id_in_the_report(
        self,
    ):
        key = "v5/rocm/core/whl-next/rocm-sdk-core/rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl"
        self.s3.put(CORE_DEST, key, b"someone else's")
        before = self.s3.objects[(CORE_DEST, key)]["VersionId"]

        code, _, _ = self.main("--execute", "--overwrite", "--product=core")

        self.assertEqual(code, 0)
        (entry,) = self.read_report()["entries"]
        self.assertEqual(entry["action"], "overwrite")
        self.assertEqual(entry["dest_before"]["version_id"], before)
        self.assertNotEqual(entry["dest_version_id_after"], before)

    def test_failing_package_exits_2_and_reports_it(self):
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

    def test_a_package_that_failed_verification_is_not_skipped_by_a_rerun(self):
        self.s3.corrupt_upload = lambda bucket, key, data: data[:-1]
        self.main("--execute", "--product=core")
        self.s3.corrupt_upload = None

        code, _, err = self.main(
            "--execute", "--product=core", f"--report={self.tmp / 'rerun.json'}"
        )

        self.assertEqual(code, 1)
        self.assertIn("--overwrite", err)

    def test_failed_verification_records_the_version_to_roll_back(self):
        self.s3.corrupt_upload = lambda bucket, key, data: data[:-1]

        self.main("--execute", "--product=core")

        (entry,) = self.read_report()["entries"]
        self.assertEqual(entry["status"], "failed")
        self.assertIsNotNone(entry["dest_version_id_after"])

    def test_report_that_cannot_be_written_after_uploads_exits_2(self):
        real = promote_wheels.write_report
        calls = []

        def failing_after_the_first_upload(plan, path):
            calls.append(plan.status)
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
        self.assertIn("versioning", err)
        self.assertEqual((self.s3.listed, self.s3.uploads), ([], []))

    def test_nothing_to_promote_is_an_error(self):
        code, _, err = self.main(version="10.0.0rc9")

        self.assertEqual(code, 1)
        self.assertIn("No 10.0.0rc9 packages found", err)

    def test_versions_before_10_are_refused(self):
        code, _, err = self.main(version="9.0.0rc1")

        self.assertEqual(code, 1)
        self.assertIn("only 10.x and later", err)

    def test_work_dir_must_exist(self):
        with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(
            io.StringIO()
        ):
            promote_wheels.parse_arguments(
                ["--source-version=10.0.0rc4", f"--work-dir={self.tmp / 'missing'}"]
            )

        self.assertEqual(raised.exception.code, 1)

    def test_work_dir_must_be_writable(self):
        with mock.patch.object(
            promote_wheels.os, "access", return_value=False
        ), self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(
            io.StringIO()
        ):
            promote_wheels.parse_arguments(
                ["--source-version=10.0.0rc4", f"--work-dir={self.tmp}"]
            )

        self.assertEqual(raised.exception.code, 1)


class IndependenceTest(unittest.TestCase):
    def imported_after(self, module):
        code = f"import {module}, sys; print(sorted(m for m in sys.modules if m.startswith('promote_')))"
        out = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).parent.parent,
            env={
                **os.environ,
                "PYTHONPATH": os.fspath(Path(__file__).parent.parent.parent),
            },
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return out

    def test_the_wheel_script_does_not_import_the_tarball_script(self):
        self.assertNotIn("promote_tarballs_s3", self.imported_after("promote_wheels"))

    def test_the_wheel_script_does_not_import_the_old_promote_packages_script(self):
        self.assertNotIn("promote_packages", self.imported_after("promote_wheels"))

    def test_the_tarball_script_does_not_import_the_wheel_script(self):
        self.assertNotIn("promote_wheels", self.imported_after("promote_tarballs_s3"))


if __name__ == "__main__":
    unittest.main()
