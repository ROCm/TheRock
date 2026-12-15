#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests of the promote_release.py CLI with both promotion steps replaced by stubs."""

import contextlib
import io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
sys.path.insert(0, os.fspath(Path(__file__).parent.parent.parent))

import promote_release
from botocore.exceptions import ClientError


class PromoteReleaseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.report_dir = Path(tmp.name)
        self.calls = []
        self.outcomes = {}

    def step(self, name):
        def run(argv):
            self.calls.append((name, argv))
            outcome = self.outcomes.get((name, "--execute" in argv), "complete")
            if isinstance(outcome, Exception):
                raise outcome
            return types.SimpleNamespace(status=outcome)

        return run

    def main(self, *args):
        argv = ["--source-version=10.0.0rc4", f"--report-dir={self.report_dir}", *args]
        err = io.StringIO()
        with mock.patch.object(
            promote_release.promote_tarballs_s3, "run", self.step("tarballs")
        ), mock.patch.object(
            promote_release.promote_wheels, "run", self.step("wheels")
        ), contextlib.redirect_stdout(
            io.StringIO()
        ), contextlib.redirect_stderr(
            err
        ):
            return promote_release.main(argv), err.getvalue()

    def order(self):
        return [(name, "--execute" in argv) for name, argv in self.calls]

    def test_without_execute_only_dry_runs_both_steps(self):
        code, _ = self.main()

        self.assertEqual(code, 0)
        self.assertEqual(self.order(), [("tarballs", False), ("wheels", False)])

    def test_execute_dry_runs_both_first_then_promotes_tarballs_before_wheels(self):
        code, _ = self.main("--execute")

        self.assertEqual(code, 0)
        self.assertEqual(
            self.order(),
            [
                ("tarballs", False),
                ("wheels", False),
                ("tarballs", True),
                ("wheels", True),
            ],
        )

    def test_a_wheel_plan_error_stops_before_any_tarball_is_copied(self):
        self.outcomes[("wheels", False)] = RuntimeError("Cannot plan")

        code, err = self.main("--execute")

        self.assertEqual(code, 1)
        self.assertEqual(self.order(), [("tarballs", False), ("wheels", False)])
        self.assertIn("Cannot plan", err)

    def test_a_dry_run_error_in_one_step_still_dry_runs_the_other(self):
        self.outcomes[("tarballs", False)] = RuntimeError("No tarballs found")

        code, err = self.main("--execute")

        self.assertEqual(code, 1)
        self.assertEqual(self.order(), [("tarballs", False), ("wheels", False)])
        self.assertIn("failed for: tarballs", err)

    def test_failed_tarballs_do_not_stop_the_wheels(self):
        self.outcomes[("tarballs", True)] = "partial_failure"

        code, err = self.main("--execute")

        self.assertEqual(code, 2)
        self.assertEqual(self.order()[-2:], [("tarballs", True), ("wheels", True)])
        self.assertIn("failed for: tarballs", err)

    def test_failed_wheels_exit_2(self):
        self.outcomes[("wheels", True)] = "partial_failure"

        code, err = self.main("--execute")

        self.assertEqual(code, 2)
        self.assertIn("failed for: wheels", err)

    def test_worst_exit_code_wins(self):
        self.outcomes[("tarballs", True)] = RuntimeError("boom")
        self.outcomes[("wheels", True)] = "partial_failure"

        code, _ = self.main("--execute")

        self.assertEqual(code, 2)

    def test_s3_errors_exit_1(self):
        error = ClientError({"Error": {"Code": "AccessDenied"}}, "ListObjectsV2")
        self.outcomes[("tarballs", False)] = error

        code, err = self.main()

        self.assertEqual(code, 1)
        self.assertIn("AccessDenied", err)

    def test_options_reach_the_steps_they_belong_to(self):
        self.main(
            "--execute",
            "--overwrite",
            "--tarball-max-concurrency=3",
            "--wheel-max-concurrency=5",
            f"--work-dir={self.report_dir}",
        )

        tarballs = self.execute_argv("tarballs")
        wheels = self.execute_argv("wheels")
        for argv in (tarballs, wheels):
            self.assertIn("--source-version=10.0.0rc4", argv)
            self.assertIn("--overwrite", argv)
        self.assertIn("--max-concurrency=3", tarballs)
        self.assertIn("--max-concurrency=5", wheels)
        self.assertIn(f"--work-dir={self.report_dir}", wheels)
        self.assertNotIn(f"--work-dir={self.report_dir}", tarballs)

    def test_each_glob_reaches_only_its_own_step_under_that_script_s_flag_name(self):
        self.main(
            "--execute",
            "--tarball-include-glob=*linux*",
            "--tarball-include-glob=*win*",
            "--tarball-exclude-glob=*gfx90X*",
            "--wheel-include-glob=torch*",
            "--wheel-exclude-glob=*asan*",
        )

        tarballs = self.execute_argv("tarballs")
        wheels = self.execute_argv("wheels")
        self.assertEqual(
            [a for a in tarballs if "glob" in a],
            [
                "--include-tarball-glob=*linux*",
                "--include-tarball-glob=*win*",
                "--exclude-tarball-glob=*gfx90X*",
            ],
        )
        self.assertEqual(
            [a for a in wheels if "glob" in a],
            [
                "--include-package-glob=torch*",
                "--exclude-package-glob=*asan*",
            ],
        )

    def execute_argv(self, name):
        (argv,) = [a for n, a in self.calls if n == name and "--execute" in a]
        return argv

    def test_every_step_writes_its_own_report(self):
        self.main("--execute")

        reports = [
            a for _, argv in self.calls for a in argv if a.startswith("--report=")
        ]
        self.assertEqual(len(set(reports)), 4)
        self.assertTrue(
            all(r.startswith(f"--report={self.report_dir}") for r in reports)
        )

    def test_report_dir_must_exist(self):
        with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(
            io.StringIO()
        ):
            promote_release.parse_arguments(
                [
                    "--source-version=10.0.0rc4",
                    f"--report-dir={self.report_dir / 'missing'}",
                ]
            )

        self.assertEqual(raised.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
