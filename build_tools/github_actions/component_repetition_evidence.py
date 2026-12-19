# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Collect scoped job logs and classify observed repetition evidence.

Test identities are recognized from GoogleTest, CTest, and verbose pytest output.
Absence of a test in a log is never a pass. Internal retries remain observations
within one execution, rather than additional independent repetition samples.
"""

from collections import Counter, defaultdict
from itertools import groupby
from operator import itemgetter
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_LOG_BYTES = 32 * 1024 * 1024
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
TIMESTAMP = re.compile(r"^\ufeff?(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.\d+)?Z\s*")
INFRASTRUCTURE = {
    kind: re.compile(pattern, re.I)
    for kind, pattern in {
        "container_hook": r"Executing the custom container implementation failed",
        "runner_lost": r"The runner has lost communication with the server",
        "gpu_reset": r"(?:amdgpu.*GPU reset (?:begin|succeeded)|GPU reset failed|GPU has fallen off the bus)",
        "oom_kill": r"(?:oom-kill:|Out of memory: Killed process|Memory cgroup out of memory: Killed process)",
        "disk_full": r"No space left on device",
    }.items()
}
TIMEOUT = re.compile(
    r"(?:exceeded the maximum execution time|The action .* has timed out|\*\*\*Timeout|TimeoutExpired|no.output.timeout.*(?:exceeded|terminat|kill))",
    re.I,
)
ERROR = re.compile(
    r"(?:\bError\b|\bFAILED\b|AssertionError|Expected:|Actual:|Which is:|Failure|Traceback|Exception)"
)
FAILED_TEST_OUTCOMES = {"failed", "timeout"}
MATCHING_ERRORS = {"missing", "duplicate", "shard_mismatch", "runner_mismatch"}
INCOMPLETE_OUTCOMES = MATCHING_ERRORS | {"test_not_run", "test_incomplete"}


def test_observation(name: str, outcome: str, line: int, signature: str = "") -> dict:
    return dict(
        name=name,
        outcome=outcome,
        line=line,
        signature=(
            normalize_signature(signature) if outcome in FAILED_TEST_OUTCOMES else ""
        ),
    )


class LogRedirectHandler(HTTPRedirectHandler):
    def redirect_request(
        self,
        request: Request,
        fp: object,
        code: int,
        message: str,
        headers: dict,
        new_url: str,
    ) -> Request | None:
        redirected = super().redirect_request(
            request, fp, code, message, headers, new_url
        )
        if urlsplit(new_url).scheme != "https":
            raise ValueError("Refusing a non-HTTPS log redirect")
        if (
            redirected is not None
            and urlsplit(request.full_url).netloc != urlsplit(new_url).netloc
        ):
            redirected.remove_header("Authorization")
        return redirected


def fetch_job_log(repository: str, job_id: int) -> str:
    """Download one job's plain-text log without forwarding tokens to storage."""
    endpoint = f"repos/{repository}/actions/jobs/{job_id}/logs"
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        request = Request(
            f"https://api.github.com/{endpoint}",
            headers={
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with build_opener(LogRedirectHandler()).open(request, timeout=30) as response:
            content = response.read(MAX_LOG_BYTES + 1)
    else:
        response = subprocess.run(
            ["gh", "api", "--method", "GET", endpoint],
            check=True,
            capture_output=True,
            timeout=30,
        )
        content = response.stdout
    if len(content) > MAX_LOG_BYTES:
        raise ValueError("Job log exceeds the 32 MiB analysis limit")
    return content.decode("utf-8-sig")


def normalize_signature(value: str) -> str:
    value = ANSI.sub("", value)
    value = re.sub(r"0x[0-9a-fA-F]+", "<address>", value)
    value = re.sub(r"\b\d{4}-\d\d-\d\dT[\d:.]+Z\b", "<timestamp>", value)
    return " ".join(value.split())[:1200]


def scoped_lines(log: str, step: dict) -> list[tuple[int, str]]:
    """Keep diagnostics within the selected step, excluding setup and cleanup."""
    start, end = step.get("started_at"), step.get("completed_at")
    if not start or not end:
        raise ValueError("Selected step has no complete timestamp interval")
    # Jobs API timestamps have second precision; logs include fractional seconds.
    start, end = start[:19], end[:19]
    lines = []
    for number, raw in enumerate(log.splitlines(), 1):
        raw = ANSI.sub("", raw)
        timestamp = TIMESTAMP.match(raw)
        if timestamp and start <= timestamp[1] <= end:
            lines.append((number, raw[timestamp.end() :]))
    return lines


def parse_test_evidence(lines: list[tuple[int, str]]) -> dict:
    tests = []
    infrastructure = []
    timeouts = []
    active = None
    context = []
    for number, raw in lines:
        # CTest verbose output prefixes test-process lines with a numeric ID.
        line = re.sub(r"^\s*\d+:\s*", "", raw).strip()
        for kind, pattern in INFRASTRUCTURE.items():
            if pattern.search(line):
                infrastructure.append(
                    dict(kind=kind, signature=normalize_signature(line), line=number)
                )
        if TIMEOUT.search(line):
            timeouts.append(dict(signature=normalize_signature(line), line=number))
        start = re.match(r"\[\s*RUN\s*\]\s+(.+)$|Start\s+\d+:\s+(.+)$", line)
        if start:
            active = "gtest:" + start[1] if start[1] else "ctest:" + start[2]
            context = []
            continue
        finish = re.match(
            r"\[\s*(OK|FAILED|SKIPPED)\s*\]\s+(.+?)(?:\s+\(\d+\s+ms\))?$", line
        )
        if finish and active == "gtest:" + finish[2]:
            outcome = {"OK": "passed", "FAILED": "failed", "SKIPPED": "skipped"}[
                finish[1]
            ]
            tests.append(test_observation(active, outcome, number, "\n".join(context)))
            active, context = None, []
            continue
        ctest = re.search(
            r"Test\s+#\d+:\s+(.+?)\s+\.{2,}\s+(Passed|\*\*\*Failed|\*\*\*Timeout|\*\*\*Exception[^\d]*|\*\*\*Not Run)",
            line,
        )
        if ctest:
            status = ctest[2]
            outcome = (
                "passed"
                if status == "Passed"
                else (
                    "timeout"
                    if "Timeout" in status
                    else "skipped" if "Not Run" in status else "failed"
                )
            )
            name = "ctest:" + ctest[1]
            signature = "\n".join(context) if active == name else ""
            tests.append(test_observation(name, outcome, number, signature))
            active, context = None, []
            continue
        pytest = re.match(
            r"(\S+::\S+)\s+(PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)(?:\s|$)", line
        )
        failed_summary = re.match(r"(FAILED|ERROR)\s+(\S+::\S+)(?:\s+-\s+(.*))?$", line)
        if pytest:
            outcome = {
                "PASSED": "passed",
                "XPASS": "passed",
                "FAILED": "failed",
                "ERROR": "failed",
            }.get(pytest[2], "skipped")
            tests.append(test_observation("pytest:" + pytest[1], outcome, number))
        elif failed_summary:
            name = "pytest:" + failed_summary[2]
            signature = normalize_signature(failed_summary[3] or "")
            for previous in reversed(tests):
                if (
                    previous["name"] == name
                    and previous["outcome"] == "failed"
                    and not previous["signature"]
                ):
                    previous["signature"] = signature
                    break
            else:
                tests.append(test_observation(name, "failed", number, signature))
        if active and len(context) < 20 and (ERROR.search(line) or context):
            # Retain assertion values as well as the initiating error line.
            context.append(line)
    return dict(tests=tests, infrastructure=infrastructure, timeouts=timeouts)


def collect_evidence(
    report: dict, repository: str, output_dir: Path, logs_dir: Path | None = None
) -> None:
    """Analyze matched jobs only, preserving collection failures explicitly."""
    deadline = time.monotonic() + 15 * 60
    log_output = output_dir / "logs"
    log_output.mkdir(parents=True, exist_ok=True)
    for result in report["results"]:
        evidence = dict(tests=[], infrastructure=[], timeouts=[], status="unavailable")
        result["evidence"] = evidence
        if result["outcome"] in MATCHING_ERRORS:
            continue
        job = result["jobs"][0]
        test = next((step for step in job["steps"] if step["name"] == "Test"), None)
        failed = next(
            (
                step
                for step in job["steps"]
                if step.get("conclusion") in ("failure", "timed_out")
            ),
            None,
        )
        status_timeout = []
        if (test and test.get("conclusion") == "timed_out") or (
            job.get("conclusion") == "timed_out"
            and (not test or test.get("conclusion") != "success")
        ):
            status_timeout.append(dict(signature="GitHub execution timeout", line=None))
        evidence["timeouts"] = status_timeout
        step = test if test and test.get("conclusion") != "skipped" else failed
        if not step or not step.get("started_at") or not step.get("completed_at"):
            continue
        try:
            if time.monotonic() >= deadline:
                raise TimeoutError("Log collection exceeded the 15 minute budget")
            log = (
                (logs_dir / f"{job['id']}.log").read_text(encoding="utf-8-sig")
                if logs_dir
                else fetch_job_log(repository, job["id"])
            )
            if len(log.encode("utf-8")) > MAX_LOG_BYTES:
                raise ValueError("Job log exceeds the 32 MiB analysis limit")
            (log_output / f"{job['id']}.log").write_text(log, encoding="utf-8")
            lines = scoped_lines(log, step)
            if not lines:
                raise ValueError(
                    "No timestamped log lines in the selected step interval"
                )
            evidence = parse_test_evidence(lines)
            if step is not test:
                evidence["tests"] = []
            evidence.update(
                status="collected",
                step=step["name"],
                log=f"logs/{job['id']}.log",
            )
            evidence["timeouts"].extend(status_timeout)
            result["evidence"] = evidence
            # Preserve the original status classification for auditability.
            if (
                result["outcome"] in ("test_failure", "test_incomplete")
                and evidence["infrastructure"]
                and not any(
                    test["outcome"] in FAILED_TEST_OUTCOMES
                    for test in evidence["tests"]
                )
            ):
                result["status_outcome"] = result["outcome"]
                result["outcome"] = "infrastructure_failure"
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            result["evidence"][
                "error"
            ] = f"{type(error).__name__}: log collection failed"
            # Avoid emitting credential-bearing signed URLs from HTTP errors.
            report["errors"].append(
                f"Cannot analyze job {job['id']}: {type(error).__name__}"
            )
    report["counts"] = dict(Counter(result["outcome"] for result in report["results"]))
    report["incomplete"] |= bool(report["errors"])
    report["triage"] = classify_repetitions(report["results"])


def append_triage_row(
    rows: list[dict],
    base: dict,
    subject: str,
    classification: str,
    references: list[dict],
    **fields: object,
) -> None:
    """Use the same report fields for test, infrastructure and incomplete evidence."""
    row = base | dict(
        subject=subject,
        classification=classification,
        failures=None,
        passes=None,
        observed=0,
        signatures=sorted(set(fields.pop("signatures", ())) - {""}),
        evidence=references,
    )
    row.update(fields)
    rows.append(row)


def classify_repetitions(results: list[dict]) -> list[dict]:
    group_fields = ("platform", "family", "component", "shard")
    group_key = itemgetter(*group_fields)
    triage = []
    for key, group in groupby(sorted(results, key=group_key), key=group_key):
        executions = list(group)
        base = dict(zip(group_fields, key), expected=len(executions))
        by_name = defaultdict(list)
        by_infrastructure = defaultdict(list)
        collected = []
        for execution in executions:
            evidence = execution.get("evidence", {})
            if evidence.get("status") == "collected":
                collected.append(execution)
            tests_by_name = defaultdict(list)
            for test in evidence.get("tests", []):
                if test["outcome"] in FAILED_TEST_OUTCOMES | {"passed"}:
                    tests_by_name[test["name"]].append(test)
            for name, tests in tests_by_name.items():
                by_name[name].append((execution, tests))
            if execution["outcome"] != "passed":
                for kind in {
                    item["kind"] for item in evidence.get("infrastructure", [])
                }:
                    by_infrastructure[kind].append(execution)

        for name, observations in sorted(by_name.items()):
            outcomes = [
                {test["outcome"] for test in tests} for _, tests in observations
            ]
            failures = sum(bool(outcome & FAILED_TEST_OUTCOMES) for outcome in outcomes)
            passes = sum("passed" in outcome for outcome in outcomes)
            if not failures:
                continue
            failed_tests = [
                test
                for _, tests in observations
                for test in tests
                if test["outcome"] in FAILED_TEST_OUTCOMES
            ]
            signatures = {test["signature"] for test in failed_tests}
            complete = len(observations) == len(executions) and all(
                execution["outcome"] in ("passed", "test_failure", "post_test_failure")
                and execution.get("evidence", {}).get("status") == "collected"
                for execution in executions
            )
            if passes:
                classification = "Intermittent test outcome / flake candidate"
            elif any(test["outcome"] == "timeout" for test in failed_tests):
                classification = "Timeout, cause unknown"
            elif complete and failures >= 2 and "" not in signatures:
                classification = (
                    "Consistent test failure"
                    if len(signatures) == 1
                    else "Mixed failures"
                )
            else:
                classification = "Inconclusive"
            append_triage_row(
                triage,
                base,
                name,
                classification,
                [
                    execution_reference(execution) | dict(tests=tests)
                    for execution, tests in observations
                ],
                failures=failures,
                passes=passes,
                observed=len(observations),
                signatures=signatures,
            )

        successes = [
            execution for execution in collected if execution["outcome"] == "passed"
        ]
        for kind, affected in sorted(by_infrastructure.items()):
            if successes:
                recurrence = "intermittent"
            elif (
                len(collected) == len(affected) == len(executions)
                and len(affected) >= 2
            ):
                recurrence = "consistent in observed executions"
            else:
                recurrence = "inconclusive"
            append_triage_row(
                triage,
                base,
                kind,
                "Infrastructure evidence; assess recurrence separately",
                [
                    execution_reference(execution)
                    | dict(diagnostics=execution["evidence"]["infrastructure"])
                    for execution in affected
                ],
                failures=len(affected),
                passes=len(successes),
                observed=len(collected),
                signatures={
                    item["signature"]
                    for execution in affected
                    for item in execution["evidence"]["infrastructure"]
                    if item["kind"] == kind
                },
                recurrence=recurrence,
            )

        failure_sets = [
            frozenset(
                (test["name"], test["signature"])
                for test in execution.get("evidence", {}).get("tests", [])
                if test["outcome"] == "failed"
            )
            for execution in executions
            if execution["outcome"] == "test_failure"
        ]
        if (
            len(failure_sets) == len(executions)
            and all(failure_sets)
            and len(set(failure_sets)) > 1
        ):
            append_triage_row(
                triage,
                base,
                "Component/shard",
                "Mixed failures",
                [execution_reference(execution) for execution in executions],
                failures=len(executions),
                passes=0,
                observed=len(executions),
            )
        for execution in executions:
            evidence = execution.get("evidence", {})
            unknown_failure = execution["outcome"] in (
                "test_failure",
                "infrastructure_failure",
                "post_test_failure",
            ) and not any(
                test["outcome"] in FAILED_TEST_OUTCOMES
                for test in evidence.get("tests", [])
            )
            if (
                not evidence.get("infrastructure")
                and (evidence.get("timeouts") or unknown_failure)
                or execution["outcome"] in INCOMPLETE_OUTCOMES
            ):
                append_triage_row(
                    triage,
                    base,
                    execution["sample_id"],
                    (
                        "Timeout, cause unknown"
                        if evidence.get("timeouts")
                        else "Inconclusive"
                    ),
                    [execution_reference(execution)],
                    signatures=[
                        item["signature"] for item in evidence.get("timeouts", [])
                    ],
                )
    return triage


def execution_reference(execution: dict) -> dict:
    """Link to source evidence without duplicating every job step per test."""
    return dict(
        sample_id=execution["sample_id"],
        log=execution.get("evidence", {}).get("log"),
        jobs=[
            {key: job[key] for key in ("id", "url", "runner_name") if key in job}
            for job in execution["jobs"]
        ],
    )
