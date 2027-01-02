# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Collect scoped job logs and classify observed repetition evidence.

Test identities are recognized from GoogleTest, CTest, and verbose pytest output.
Absence of a test in a log is never a pass. Internal retries remain observations
within one execution, rather than additional independent repetition samples.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from itertools import chain, groupby
from operator import itemgetter
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from component_test_parsing import (
    ANSI,
    FAILED_TEST_OUTCOMES,
    TestParserState,
    normalize_signature,
    parse_ctest_line,
    parse_gtest_line,
    parse_pytest_line,
)

LOG_CHUNK_BYTES = 1024 * 1024
# Bound disk usage while allowing logs larger than the previous memory limit.
MAX_LOG_BYTES = 256 * 1024 * 1024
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
MATCHING_ERRORS = {"missing", "duplicate", "shard_mismatch", "runner_mismatch"}
INCOMPLETE_OUTCOMES = MATCHING_ERRORS | {"test_not_run", "test_incomplete"}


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


def fetch_job_log(
    repository: str, job_id: int, destination: Path, deadline: float
) -> None:
    """Stream the full job log to disk in bounded chunks."""
    endpoint = f"repos/{repository}/actions/jobs/{job_id}/logs"
    token = (
        os.environ.get("GITHUB_TOKEN")
        or subprocess.check_output(
            ["gh", "auth", "token"], text=True, timeout=30
        ).strip()
    )
    temporary = destination.with_suffix(".log.part")
    deadline = min(deadline, time.monotonic() + 30)

    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Job log download timed out")
        request = Request(
            f"https://api.github.com/{endpoint}",
            headers={
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with build_opener(LogRedirectHandler()).open(
            request, timeout=remaining
        ) as response:
            if response.status != 200:
                raise ValueError("Expected a complete job log response")
            expected = int(response.headers.get("Content-Length", "0"))
            if expected > MAX_LOG_BYTES:
                raise ValueError("Job log exceeds the 256 MiB storage limit")
            size = 0
            with temporary.open("wb") as output:
                while chunk := response.read(LOG_CHUNK_BYTES):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Job log download timed out")
                    size += len(chunk)
                    if size > MAX_LOG_BYTES:
                        raise ValueError("Job log exceeds the 256 MiB storage limit")
                    output.write(chunk)
            if expected and size != expected:
                raise ValueError("Incomplete job log download")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def scoped_lines(log: Iterable[str], step: dict) -> Iterator[tuple[int, str]]:
    """Keep diagnostics within the selected step, excluding setup and cleanup."""
    start, end = step.get("started_at"), step.get("completed_at")
    if not start or not end:
        raise ValueError("Selected step has no complete timestamp interval")
    # Jobs API timestamps have second precision; logs include fractional seconds.
    start, end = start[:19], end[:19]
    for number, raw in enumerate(log, 1):
        raw = ANSI.sub("", raw.rstrip("\r\n"))
        timestamp = TIMESTAMP.match(raw)
        if timestamp and start <= timestamp[1] <= end:
            yield number, raw[timestamp.end() :]


def parse_test_evidence(lines: Iterable[tuple[int, str]]) -> dict:
    """Feed each line to independent framework parsers and diagnostic checks."""
    tests = []
    infrastructure = []
    timeouts = []
    gtest_state = TestParserState()
    ctest_state = TestParserState()
    pytest_tests = []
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
        for parser, state in (
            (parse_gtest_line, gtest_state),
            (parse_ctest_line, ctest_state),
        ):
            if observation := parser(line, number, state):
                tests.append(observation)
        if observation := parse_pytest_line(line, number, pytest_tests):
            pytest_tests.append(observation)
            tests.append(observation)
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
            log_path = log_output / f"{job['id']}.log"
            if logs_dir:
                source = logs_dir / f"{job['id']}.log"
                if source.stat().st_size > MAX_LOG_BYTES:
                    raise ValueError("Job log exceeds the 256 MiB storage limit")
                if source.resolve() != log_path.resolve():
                    shutil.copyfile(source, log_path)
            else:
                fetch_job_log(repository, job["id"], log_path, deadline)
            with log_path.open(encoding="utf-8-sig") as stream:
                lines = scoped_lines(stream, step)
                first = next(lines, None)
                if first is None:
                    raise ValueError(
                        "No timestamped log lines in the selected step interval"
                    )
                evidence = parse_test_evidence(chain([first], lines))
            if step is not test:
                evidence["tests"] = []
            evidence.update(
                status="collected",
                step=step["name"],
                log=f"logs/{job['id']}.log",
                log_selection="full",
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
