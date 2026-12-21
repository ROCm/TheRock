# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Parse component test output independently of workflows and log collection.

Feed normalized lines to the framework-specific functions in log order. Each
GoogleTest or CTest parser needs its own TestParserState; the pytest parser uses
its previously collected observations to enrich failures from summary lines.
"""

from dataclasses import dataclass, field
import re

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
ERROR = re.compile(
    r"(?:\bError\b|\bFAILED\b|AssertionError|Expected:|Actual:|Which is:|Failure|Traceback|Exception)"
)
FAILED_TEST_OUTCOMES = {"failed", "timeout"}


def normalize_signature(value: str) -> str:
    value = ANSI.sub("", value)
    value = re.sub(r"0x[0-9a-fA-F]+", "<address>", value)
    value = re.sub(r"\b\d{4}-\d\d-\d\dT[\d:.]+Z\b", "<timestamp>", value)
    return " ".join(value.split())[:1200]


def test_observation(name: str, outcome: str, line: int, signature: str = "") -> dict:
    return dict(
        name=name,
        outcome=outcome,
        line=line,
        signature=(
            normalize_signature(signature) if outcome in FAILED_TEST_OUTCOMES else ""
        ),
    )


@dataclass
class TestParserState:
    """Track the active test and bounded diagnostic context for one framework."""

    active: str | None = None
    context: list[str] = field(default_factory=list)

    def record_context(self, line: str) -> None:
        if (
            self.active
            and len(self.context) < 20
            and (ERROR.search(line) or self.context)
        ):
            # Retain assertion values as well as the initiating error line.
            self.context.append(line)


def parse_gtest_line(line: str, number: int, state: TestParserState) -> dict | None:
    """Parse one GoogleTest line, preserving context across streamed lines."""
    start = re.match(r"\[\s*RUN\s*\]\s+(.+)$", line)
    if start:
        state.active = start[1]
        state.context.clear()
        return None
    finish = re.match(
        r"\[\s*(OK|FAILED|SKIPPED)\s*\]\s+(.+?)(?:\s+\(\d+\s+ms\))?$", line
    )
    if finish and state.active == finish[2]:
        outcome = {"OK": "passed", "FAILED": "failed", "SKIPPED": "skipped"}[finish[1]]
        observation = test_observation(
            "gtest:" + state.active, outcome, number, "\n".join(state.context)
        )
        state.active = None
        state.context.clear()
        return observation
    state.record_context(line)
    return None


def parse_ctest_line(line: str, number: int, state: TestParserState) -> dict | None:
    """Parse one CTest line independently of any nested framework output."""
    start = re.match(r"Start\s+\d+:\s+(.+)$", line)
    if start:
        state.active = start[1]
        state.context.clear()
        return None
    finish = re.search(
        r"Test\s+#\d+:\s+(.+?)\s+\.{2,}\s+(Passed|\*\*\*Failed|\*\*\*Timeout|\*\*\*Exception[^\d]*|\*\*\*Not Run)",
        line,
    )
    if finish:
        status = finish[2]
        outcome = (
            "passed"
            if status == "Passed"
            else (
                "timeout"
                if "Timeout" in status
                else "skipped" if "Not Run" in status else "failed"
            )
        )
        signature = "\n".join(state.context) if state.active == finish[1] else ""
        observation = test_observation("ctest:" + finish[1], outcome, number, signature)
        state.active = None
        state.context.clear()
        return observation
    state.record_context(line)
    return None


def parse_pytest_line(line: str, number: int, tests: list[dict]) -> dict | None:
    """Parse pytest outcomes and enrich previous failures from summary lines."""
    result = re.match(
        r"(\S+::\S+)\s+(PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)(?:\s|$)", line
    )
    if result:
        outcome = {
            "PASSED": "passed",
            "XPASS": "passed",
            "FAILED": "failed",
            "ERROR": "failed",
        }.get(result[2], "skipped")
        return test_observation("pytest:" + result[1], outcome, number)
    summary = re.match(r"(FAILED|ERROR)\s+(\S+::\S+)(?:\s+-\s+(.*))?$", line)
    if summary:
        name = "pytest:" + summary[2]
        signature = normalize_signature(summary[3] or "")
        for previous in reversed(tests):
            if (
                previous["name"] == name
                and previous["outcome"] == "failed"
                and not previous["signature"]
            ):
                previous["signature"] = signature
                return None
        return test_observation(name, "failed", number, signature)
    return None
