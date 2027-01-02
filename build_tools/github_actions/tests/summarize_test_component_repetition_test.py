# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import summarize_test_component_repetition as summary


class ComponentRepetitionSummaryTest(unittest.TestCase):
    def setUp(self):
        self.sample = "repeat-linux-gfx120x-1-rocblas"
        self.configuration = dict(test_type="comprehensive", repetitions=1)

    def job(self, test="success", conclusion="success", total=2, **overrides):
        return (
            dict(
                id=123,
                html_url="https://example/job/123",
                name=f"{self.sample} / Test rocblas (shard 1/{total}) (gfx120X-all)",
                conclusion=conclusion,
                runner_name="physical-triage-host",
                labels=["self-hosted", "triage-runner"],
                steps=[] if test is None else [dict(name="Test", conclusion=test)],
            )
            | overrides
        )

    def report(self, jobs):
        return summary.summarize_jobs(self.configuration, jobs)

    def run_cli(self, *, configuration=None, jobs=(), error=None, **environment):
        output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        configuration_path = output / "configuration.json"
        if configuration is not None:
            configuration_path.write_text(json.dumps(configuration))
        argv = [
            "summary",
            "--configuration",
            str(configuration_path),
            "--output-dir",
            str(output),
            "--run-id",
            "123",
        ]
        with patch.object(sys, "argv", argv), patch.dict(
            os.environ,
            dict(
                GITHUB_STEP_SUMMARY=str(output / "step.md"),
                CONFIGURATION_RESULT="success",
            )
            | environment,
        ), patch.object(
            summary,
            "fetch_attempt_jobs",
            return_value=list(jobs),
            side_effect=error,
        ), patch.object(
            summary, "collect_evidence"
        ), patch(
            "builtins.print"
        ):
            status = summary.main()
        return status, json.loads((output / "report.json").read_text()), output

    def test_final_outcomes_include_advisory_failures_and_nonexecution(self):
        for test, conclusion, outcome in (
            ("success", "success", "passed"),
            ("failure", "success", "test_failure"),
            (None, "failure", "infrastructure_failure"),
            ("skipped", "failure", "infrastructure_failure"),
            ("skipped", "success", "test_not_run"),
            (None, "cancelled", "test_not_run"),
            ("cancelled", "cancelled", "test_incomplete"),
            ("success", "failure", "post_test_failure"),
            ("timed_out", "failure", "test_failure"),
        ):
            with self.subTest(test=test, conclusion=conclusion):
                job = self.job(test, conclusion)
                job["name"] += " (xfail)"
                report = self.report([job])
                self.assertEqual(report["counts"], {outcome: 1})
                self.assertTrue(report["results"][0]["expect_failure"])
        report = self.report([self.job()])
        self.assertFalse(report["incomplete"])
        self.assertEqual(
            report["results"][0]["jobs"][0]["runner_name"], "physical-triage-host"
        )

    def test_observed_jobs_use_actual_shards_runners_and_iterations(self):
        report = self.report([])
        self.assertEqual(report["counts"], {})
        self.assertFalse(report["incomplete"])
        jobs = [self.job(), self.job(id=456)]
        report = self.report(jobs)
        self.assertEqual(report["counts"], {"passed": 2})
        self.assertFalse(report["incomplete"])
        for job in (
            self.job(total=3),
            self.job(labels=["production-runner"]),
            self.job(name=self.job()["name"].replace("gfx120x-1", "gfx120x-2")),
        ):
            with self.subTest(job=job):
                report = self.report([job])
                self.assertEqual(report["counts"], {"passed": 1})
                self.assertFalse(report["incomplete"])
        report = self.report([self.job(total=3)])
        self.assertEqual(report["results"][0]["total_shards"], 3)
        report = self.report([self.job(id=456, name=f"{self.sample} / Test malformed")])
        self.assertEqual(len(report["unexpected_jobs"]), 1)
        self.assertTrue(report["incomplete"])

    def test_placeholder_filter_ignores_caller_jobs_and_preserves_executions(self):
        placeholder = self.job(
            test=None,
            conclusion="skipped",
            id=456,
            name="repeat-windows-gfx120x-${{ matrix.iteration }}-${{ matrix.component.job_name }}",
        )
        report = self.report([self.job(), placeholder])
        self.assertEqual(report["counts"], {"passed": 1})
        self.assertEqual(report["unexpected_jobs"], [])
        report = self.report([placeholder])
        self.assertEqual(report["counts"], {})
        self.assertFalse(report["incomplete"])
        report = self.report([self.job(test="skipped", conclusion="skipped")])
        self.assertEqual(report["counts"], {"test_not_run": 1})
        self.assertTrue(report["incomplete"])

    def test_windows_hip_variants_are_reported_separately(self):
        jobs = []
        for backend in ("PAL", "ROCR"):
            component = f"hip-tests ({backend})"
            for iteration in (1, 2):
                sample = f"repeat-windows-gfx120x-{iteration}-{component}"
                for shard in (1, 2):
                    jobs.append(
                        self.job(
                            test="failure" if backend == "ROCR" else "success",
                            id=len(jobs) + 1,
                            name=f"windows gfx120X-all / {component} / {sample}"
                            f" / Test {component} (shard {shard}/2) (gfx120X-all)",
                        )
                    )
        report = self.report(jobs)
        self.assertEqual(report["counts"], {"passed": 4, "test_failure": 4})
        self.assertEqual(report["unexpected_jobs"], [])
        self.assertFalse(report["incomplete"])

    def test_pagination_reads_all_pages_of_current_attempt(self):
        pages = [{"jobs": [{"id": p * 100 + i} for i in range(100)]} for p in range(11)]
        pages.append({"jobs": [{"id": 1100}]})
        with patch.object(summary, "gha_send_request", side_effect=pages) as api:
            jobs = summary.fetch_attempt_jobs("ROCm/TheRock", "123", 2)
        self.assertEqual((len(jobs), api.call_count), (1101, 12))
        self.assertIn("/attempts/2/jobs?per_page=100&page=12", api.call_args.args[0])

    def test_summary_reads_json_job_output_without_configuration_download(self):
        for payload in (json.dumps(self.configuration), "", " "):
            with self.subTest(payload=payload):
                status, report, _ = self.run_cli(
                    jobs=[self.job()], REPETITION_CONFIG=payload
                )
                if not payload.strip():
                    self.assertEqual(status, 1)
                    self.assertTrue(report["incomplete"])
                    self.assertIn("run configuration", report["errors"][0])
                    continue
                self.assertEqual(status, 0)
                self.assertEqual(report["counts"], {"passed": 1})
                self.assertEqual(report["test_type"], "comprehensive")
                self.assertEqual(report["errors"], [])

    def test_cli_errors_write_incomplete_reports_and_step_summary(self):
        for missing in (False, True):
            with self.subTest(missing=missing):
                error = None if missing else RuntimeError("API unavailable")
                status, report, output = self.run_cli(
                    configuration=None if missing else self.configuration,
                    error=error,
                    CONFIGURATION_RESULT="failure" if missing else "success",
                )
                self.assertEqual(status, 1)
                self.assertTrue(report["incomplete"])
                self.assertTrue(report["errors"])
                self.assertTrue((output / "step.md").is_file())
                if error:
                    self.assertEqual(report["counts"], {})
                    self.assertIn("API unavailable", report["errors"][0])


if __name__ == "__main__":
    unittest.main()
