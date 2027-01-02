# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import json
from io import BytesIO
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import component_repetition_evidence as evidence
import component_test_parsing as parsing
import summarize_test_component_repetition as summary


class RepetitionEvidenceTest(unittest.TestCase):
    def parse(self, text):
        return evidence.parse_test_evidence(list(enumerate(text.splitlines(), 1)))

    def execution(self, iteration, text, outcome="test_failure", **changes):
        return (
            dict(
                sample_id=f"repeat-linux-gfx120x-{iteration}-hip-tests",
                platform="linux",
                family="gfx120X-all",
                component="hip-tests",
                shard=1,
                outcome=outcome,
                jobs=[
                    dict(
                        id=iteration,
                        url=f"https://example/jobs/{iteration}",
                        runner_name="host-a",
                    )
                ],
                evidence=self.parse(text) | dict(status="collected"),
            )
            | changes
        )

    def failed(self, name="Suite.Test", message="Expected: 1 Actual: 2"):
        return f"[ RUN      ] {name}\nfile.cpp:10: Failure\n{message}\n[  FAILED  ] {name} (5 ms)"

    def passed(self, name="Suite.Test"):
        return f"[ RUN      ] {name}\n[       OK ] {name} (8 ms)"

    def output_directory(self):
        return Path(self.enterContext(tempfile.TemporaryDirectory()))

    def make_test_step(self, conclusion="failure"):
        return dict(
            name="Test",
            conclusion=conclusion,
            started_at="2026-11-26T15:38:30Z",
            completed_at="2026-11-26T15:38:39Z",
        )

    def write_log(self, output, iteration, text):
        (output / f"{iteration}.log").write_text(
            "\n".join("2026-11-26T15:38:35Z " + line for line in text.splitlines())
        )

    def collect_log(
        self, text=None, *, outcome="test_failure", step=None, job_conclusion="failure"
    ):
        output = self.output_directory()
        execution = self.execution(
            1,
            "",
            outcome,
            jobs=[
                dict(
                    id=1,
                    url="https://example/job/1",
                    conclusion=job_conclusion,
                    steps=[self.make_test_step() if step is None else step],
                )
            ],
        )
        report = dict(
            results=[execution],
            errors=[],
            incomplete=False,
            run_attempt=1,
            unexpected_jobs=[],
            test_type="quick",
            counts={},
        )
        if text is not None:
            self.write_log(output, 1, text)
        evidence.collect_evidence(report, "ROCm/TheRock", output / "report", output)
        return report, execution, output

    def test_consistent_requires_same_error_two_samples_and_no_gaps(self):
        first = self.execution(1, self.failed(message="Actual: pointer 0x1234"))
        second = self.execution(2, self.failed(message="Actual: pointer 0xabcd"))
        self.assertEqual(
            evidence.classify_repetitions([first, second])[0]["classification"],
            "Consistent test failure",
        )
        for other in (
            self.execution(2, "", "passed"),
            self.execution(2, "", "missing"),
            self.execution(2, "[ RUN ] Suite.Test\n[ FAILED ] Suite.Test (1 ms)"),
            self.execution(
                2, "[ RUN      ] Suite.Test\n[  SKIPPED ] Suite.Test (1 ms)", "passed"
            ),
        ):
            with self.subTest(other=other["outcome"]):
                self.assertEqual(
                    evidence.classify_repetitions([first, other])[0]["classification"],
                    "Inconclusive",
                )
        self.assertEqual(
            evidence.classify_repetitions([first])[0]["classification"], "Inconclusive"
        )
        interrupted = dict(second, outcome="test_incomplete")
        self.assertEqual(
            evidence.classify_repetitions([first, interrupted])[0]["classification"],
            "Inconclusive",
        )

    def test_different_errors_and_different_tests_are_mixed(self):
        items = evidence.classify_repetitions(
            [
                self.execution(1, self.failed()),
                self.execution(2, self.failed(message="Expected: 1 Actual: 3")),
            ]
        )
        self.assertEqual(items[0]["classification"], "Mixed failures")
        items = evidence.classify_repetitions(
            [
                self.execution(1, self.failed("Suite.A")),
                self.execution(2, self.failed("Suite.B")),
            ]
        )
        component = next(item for item in items if item["subject"] == "Component/shard")
        self.assertEqual(component["classification"], "Mixed failures")
        self.assertTrue(
            all(
                item["classification"] == "Inconclusive"
                for item in items
                if item["subject"] != "Component/shard"
            )
        )

    def test_internal_retry_does_not_inflate_independent_execution_count(self):
        text = (
            self.failed()
            + "\n[ FAILED ] 1 test, listed below:\n[ FAILED ] Suite.Test\n"
            + self.passed()
        )
        item = evidence.classify_repetitions([self.execution(1, text, "passed")])[0]
        self.assertEqual(
            item["classification"], "Intermittent test outcome / flake candidate"
        )
        self.assertEqual(
            (item["observed"], item["failures"], item["passes"]), (1, 1, 1)
        )
        state = parsing.TestParserState()
        gtest_results = [
            result
            for number, line in enumerate(text.splitlines(), 1)
            if (result := parsing.parse_gtest_line(line, number, state))
        ]
        self.assertEqual(
            [result["outcome"] for result in gtest_results], ["failed", "passed"]
        )
        self.assertIn("Actual: 2", gtest_results[0]["signature"])

        pytest_text = (
            "test_gpu.py::test_retry FAILED\n"
            "FAILED test_gpu.py::test_retry - AssertionError: expected 1, got 2\n"
            "test_gpu.py::test_retry PASSED"
        )
        pytest_results = []
        for number, line in enumerate(pytest_text.splitlines(), 1):
            if result := parsing.parse_pytest_line(line, number, pytest_results):
                pytest_results.append(result)
        self.assertEqual(
            [result["outcome"] for result in pytest_results], ["failed", "passed"]
        )
        self.assertEqual(
            pytest_results[0]["signature"], "AssertionError: expected 1, got 2"
        )
        item = evidence.classify_repetitions(
            [self.execution(1, pytest_text, "passed")]
        )[0]
        self.assertEqual(
            (item["observed"], item["failures"], item["passes"]), (1, 1, 1)
        )

    def test_ctest_timeout_has_unknown_cause_and_not_a_pass(self):
        text = "Start 1: hip_timeout\n1/2 Test #1: hip_timeout ............. ***Timeout 5.0 sec\n2/2 Test #2: hip_pass ................ Passed 0.1 sec"
        parsed = self.parse(text)
        self.assertEqual(
            [test["outcome"] for test in parsed["tests"]], ["timeout", "passed"]
        )
        state = parsing.TestParserState()
        ctest_results = [
            result
            for number, line in enumerate(text.splitlines(), 1)
            if (result := parsing.parse_ctest_line(line, number, state))
        ]
        self.assertEqual(ctest_results, parsed["tests"])
        nested = self.parse(
            "Start 1: hip_wrapper\n"
            + self.failed()
            + "\n1/1 Test #1: hip_wrapper ............. ***Failed 0.1 sec"
        )
        self.assertEqual(
            [result["name"] for result in nested["tests"]],
            ["gtest:Suite.Test", "ctest:hip_wrapper"],
        )
        for result in nested["tests"]:
            self.assertEqual(result["outcome"], "failed")
            self.assertIn("Actual: 2", result["signature"])
        items = evidence.classify_repetitions(
            [self.execution(1, text), self.execution(2, text)]
        )
        self.assertEqual(items[0]["classification"], "Timeout, cause unknown")

    def test_groups_do_not_mix_shards_or_backends(self):
        items = evidence.classify_repetitions(
            [
                self.execution(1, self.failed()),
                self.execution(2, self.passed(), "passed", shard=2),
                self.execution(3, self.passed(), "passed", component="hip-tests (PAL)"),
            ]
        )
        self.assertEqual(items[0]["classification"], "Inconclusive")
        self.assertEqual(items[0]["expected"], 1)

    def test_infrastructure_recurrence_and_missing_evidence(self):
        failed = self.execution(
            1,
            "##[error]Executing the custom container implementation failed.",
            "infrastructure_failure",
        )
        passed = self.execution(2, self.passed(), "passed")
        item = evidence.classify_repetitions([failed, passed])[0]
        self.assertEqual(
            item["classification"],
            "Infrastructure evidence; assess recurrence separately",
        )
        self.assertEqual(item["recurrence"], "intermittent")
        second = dict(failed, sample_id="repeat-linux-gfx120x-2-hip-tests")
        self.assertEqual(
            evidence.classify_repetitions([failed, second])[0]["recurrence"],
            "consistent in observed executions",
        )
        missing = self.execution(2, "", "missing", evidence=dict(status="unavailable"))
        self.assertEqual(
            evidence.classify_repetitions([failed, missing])[0]["recurrence"],
            "inconclusive",
        )

    def test_successful_job_diagnostics_do_not_invent_infrastructure_failure(self):
        execution = self.execution(
            1, self.passed() + "\namdgpu: GPU reset succeeded", "passed"
        )
        self.assertTrue(execution["evidence"]["infrastructure"])
        self.assertEqual(evidence.classify_repetitions([execution]), [])

    def test_scoping_excludes_cleanup_and_setup_errors(self):
        step = dict(
            started_at="2026-11-26T15:38:30Z", completed_at="2026-11-26T15:38:39Z"
        )
        log = (
            "2026-11-26T15:38:29.123Z No space left on device\n"
            "2026-11-26T15:38:38.4851087Z ##[error]Executing the custom container implementation failed. Please contact your self hosted runner administrator.\n"
            "2026-11-26T15:38:41.982Z No space left on device\n"
        )
        parsed = evidence.parse_test_evidence(
            evidence.scoped_lines(log.splitlines(), step)
        )
        self.assertEqual(
            [item["kind"] for item in parsed["infrastructure"]], ["container_hook"]
        )
        self.assertEqual(parsed["infrastructure"][0]["line"], 2)
        self.assertEqual(parsed["tests"], [])

    def test_hook_reclassification_preserves_named_test_failures(self):
        for tests, outcome in (
            ("", "infrastructure_failure"),
            (self.failed(), "test_failure"),
        ):
            with self.subTest(outcome=outcome):
                report, execution, _ = self.collect_log(
                    tests + "\nExecuting the custom container implementation failed."
                )
                self.assertEqual(report["counts"], {outcome: 1})
                self.assertEqual(
                    execution.get("status_outcome", execution["outcome"]),
                    "test_failure",
                )
                self.assertTrue(
                    any(
                        item["subject"] == "container_hook" for item in report["triage"]
                    )
                )

    def test_missing_log_is_collection_error_and_preserves_status(self):
        report, _, _ = self.collect_log()
        self.assertTrue(report["incomplete"])
        self.assertEqual(report["counts"], {"test_failure": 1})
        self.assertEqual(report["triage"][0]["classification"], "Inconclusive")

    def test_redirect_drops_token_on_storage_host(self):
        handler = evidence.LogRedirectHandler()
        request = Request(
            "https://api.github.com/repos/ROCm/TheRock/actions/jobs/1/logs",
            headers={"Authorization": "Bearer test-token"},
        )
        redirected = handler.redirect_request(
            request, None, 302, "Found", {}, "https://storage.example/logs"
        )
        self.assertIsNone(redirected.get_header("Authorization"))
        with self.assertRaises(ValueError):
            handler.redirect_request(
                request, None, 302, "Found", {}, "http://storage.example/logs"
            )

    def test_timeout_status_survives_missing_log_and_missing_interval(self):
        for step in (
            dict(name="Test", conclusion="timed_out"),
            self.make_test_step("cancelled"),
        ):
            with self.subTest(step=step):
                report, _, _ = self.collect_log(step=step, job_conclusion="timed_out")
                self.assertEqual(
                    report["triage"][0]["classification"], "Timeout, cause unknown"
                )

    def test_cli_collects_two_logs_and_writes_classification_to_step_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            jobs = []
            for iteration, text in ((1, self.failed()), (2, self.passed())):
                name = f"repeat-linux-gfx120x-{iteration}-hip-tests"
                jobs.append(
                    dict(
                        id=iteration,
                        html_url=f"https://example/job/{iteration}",
                        name=f"{name} / Test hip-tests (shard 1/1)",
                        labels=["triage"],
                        conclusion="failure" if iteration == 1 else "success",
                        steps=[
                            self.make_test_step(
                                "failure" if iteration == 1 else "success"
                            )
                        ],
                    )
                )
                self.write_log(output, iteration, text)
            manifest = output / "configuration.json"
            manifest.write_text(json.dumps(dict(test_type="quick", repetitions=2)))
            report_output = output / "output"
            argv = [
                "summary",
                "--configuration",
                str(manifest),
                "--run-id",
                "123",
                "--output-dir",
                str(report_output),
            ]
            # Logs span multiple chunks, with test outcomes at the start.
            payloads = [
                (output / f"{iteration}.log").read_bytes()
                + b"\n"
                + b"2026-11-26T15:38:40Z cleanup output\n" * 32768
                for iteration in (1, 2)
            ]
            responses = []
            for payload in payloads:
                response = BytesIO(payload)
                response.status = 200
                response.headers = {"Content-Length": str(len(payload))}
                response.read = Mock(wraps=response.read)
                responses.append(response)
            with patch.object(sys, "argv", argv), patch.object(
                summary, "fetch_attempt_jobs", return_value=jobs
            ), patch.dict(
                os.environ,
                GITHUB_TOKEN="test-token",
                GITHUB_STEP_SUMMARY=str(output / "step.md"),
                CONFIGURATION_RESULT="success",
            ), patch.object(
                evidence, "build_opener"
            ) as opener, patch(
                "builtins.print"
            ):
                opener.return_value.open.side_effect = responses
                self.assertEqual(summary.main(), 0)
            report = json.loads((report_output / "report.json").read_text())
            self.assertEqual(report["schema_version"], 3)
            item = report["triage"][0]
            self.assertEqual(
                (item["failures"], item["passes"], item["observed"]), (1, 1, 2)
            )
            self.assertEqual(
                item["classification"],
                "Intermittent test outcome / flake candidate",
            )
            self.assertIn(
                "Intermittent test outcome / flake candidate",
                (output / "step.md").read_text(),
            )
            table = (output / "step.md").read_text().split("### Error evidence")[0]
            self.assertIn("| gtest:Suite.Test | 1 | 1 | 2 |", table)
            # A missing assertion signature must not hide the failing test name.
            report["triage"][0]["signatures"] = []
            table = summary.render_report(report).split("### Error evidence")[0]
            self.assertIn("| gtest:Suite.Test | 1 | 1 | 2 |", table)
            self.assertEqual(opener.return_value.open.call_count, 2)
            for call in opener.return_value.open.call_args_list:
                self.assertFalse(call.args[0].has_header("Range"))
            for iteration, (payload, response) in enumerate(
                zip(payloads, responses), 1
            ):
                self.assertEqual(
                    (report_output / f"logs/{iteration}.log").read_bytes(), payload
                )
                self.assertGreater(response.read.call_count, 2)
                for call in response.read.call_args_list:
                    self.assertEqual(call.args, (evidence.LOG_CHUNK_BYTES,))
                self.assertFalse(
                    (report_output / f"logs/{iteration}.log.part").exists()
                )

    def test_timeout_after_successful_test_does_not_become_test_timeout(self):
        report, execution, _ = self.collect_log(
            self.passed(),
            outcome="post_test_failure",
            step=self.make_test_step("success"),
            job_conclusion="timed_out",
        )
        self.assertEqual(execution["evidence"]["timeouts"], [])
        self.assertEqual(report["triage"][0]["classification"], "Inconclusive")


if __name__ == "__main__":
    unittest.main()
