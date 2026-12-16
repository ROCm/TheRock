# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compare component/shard repetition jobs with the expected manifest.

Only the requested workflow attempt is read. Job and Test-step outcomes are
reported separately: setup failures, advisory failures, and missing executions
must not be counted as passing tests. Internal ProLense attempts are not exposed
by the jobs API, so a successful Test step is not proof of an initially clean pass.
Scoped logs supplement those statuses with named test and diagnostic evidence.
"""

import argparse
from base64 import b64decode
from collections import Counter, defaultdict
from collections.abc import Iterable
import json
import os
from pathlib import Path
import re
import zlib

from github_actions_api import gha_send_request
from component_repetition_evidence import INCOMPLETE_OUTCOMES, collect_evidence


def fetch_attempt_jobs(repository: str, run_id: str, run_attempt: int) -> list[dict]:
    """Read every page rather than imposing a cap on large repetition runs."""
    jobs = []
    page = 1
    while True:
        response = gha_send_request(
            f"https://api.github.com/repos/{repository}/actions/runs/{run_id}"
            f"/attempts/{run_attempt}/jobs?per_page=100&page={page}"
        )
        batch = response.get("jobs")
        if not isinstance(batch, list):
            raise ValueError("Jobs API response is missing a valid jobs list")
        jobs.extend(batch)
        if len(batch) < 100:
            return jobs
        page += 1


def classify_job(job: dict) -> str:
    test = next(
        (step for step in job.get("steps") or [] if step.get("name") == "Test"), None
    )
    if not test or test.get("conclusion") == "skipped":
        if job.get("conclusion") in ("failure", "timed_out"):
            return "infrastructure_failure"
        return "test_not_run"
    if test.get("conclusion") in ("failure", "timed_out"):
        return "test_failure"
    if test.get("conclusion") != "success":
        return "test_incomplete"
    if job.get("conclusion") != "success":
        return "post_test_failure"
    return "passed"


def summarize_jobs(manifest: dict, jobs: list[dict]) -> dict:
    expected = manifest["expected"]
    observed = defaultdict(list)
    unexpected = []
    errors = []
    for index, job in enumerate(jobs, 1):
        if (
            not isinstance(job, dict)
            or not job.get("id")
            or not isinstance(job.get("name"), str)
            or not job["name"].strip()
        ):
            errors.append(f"Job record {index} is missing a valid id or name")
            continue
        steps = job.get("steps") or []
        labels = job.get("labels") or []
        if (
            not isinstance(steps, list)
            or any(
                not isinstance(step, dict)
                or not isinstance(step.get("name"), str)
                or not step["name"].strip()
                for step in steps
            )
            or not isinstance(labels, list)
        ):
            errors.append(
                f"Job {job['id']} has invalid steps, step names, or runner labels"
            )
            continue
        job = job | {"steps": steps, "labels": labels}
        # GitHub may list an unused platform/family caller as skipped, with no
        # steps and literal matrix expressions in its name. Ignore it only if
        # its target was not requested in the manifest: "skipped" alone could
        # also describe a requested execution that must appear in the summary.
        placeholder = re.fullmatch(
            r"(repeat-(?:linux|windows)-[A-Za-z0-9_-]+)"
            r"-\$\{\{ matrix\.iteration \}\}-\$\{\{ matrix\.component\.job_name \}\}",
            job["name"],
        )
        if (
            placeholder
            and job.get("conclusion") == "skipped"
            and job.get("steps") == []
            and not any(
                execution["sample_id"].startswith(placeholder[1] + "-")
                for execution in expected
            )
        ):
            continue
        # Reusable-workflow jobs are named "<caller name> / <child job name>".
        # The caller name contains the target, iteration, and component identity.
        # Component names can include spaces and parentheses (Windows HIP
        # backends); the workflow separator delimits the complete sample ID.
        match = re.search(
            r"(?:^| / )(repeat-(?:linux|windows)-[A-Za-z0-9_-]+"
            r"-\d+-[^/\r\n]+) / Test .*?\(shard (\d+)/(\d+)\)",
            job["name"],
        )
        if match:
            observed[(match[1], int(match[2]))].append((job, int(match[3])))
        elif "repeat-" in job["name"]:
            unexpected.append(job)
    results = []
    for execution in expected:
        matches = observed.pop((execution["sample_id"], execution["shard"]), [])
        result = dict(execution)
        result["jobs"] = [
            {
                "id": job["id"],
                "url": job.get("html_url") or "",
                "name": job["name"],
                "conclusion": job.get("conclusion"),
                "runner_name": job.get("runner_name") or "",
                "runner_id": job.get("runner_id"),
                "labels": job.get("labels", []),
                "steps": job.get("steps", []),
                "started_at": job.get("started_at"),
                "completed_at": job.get("completed_at"),
            }
            for job, _ in matches
        ]
        if not matches:
            result["outcome"] = "missing"
        elif len(matches) > 1:
            result["outcome"] = "duplicate"
        elif matches[0][1] != execution["total_shards"]:
            result["outcome"] = "shard_mismatch"
        elif execution["runner_label"] not in matches[0][0].get("labels", []):
            result["outcome"] = "runner_mismatch"
        else:
            result["outcome"] = classify_job(matches[0][0])
        results.append(result)
    unexpected.extend(job for matches in observed.values() for job, _ in matches)
    return {
        "schema_version": 2,
        "baseline": manifest.get("baseline"),
        "therock_sha": manifest.get("therock_sha"),
        "ci_config_sha": manifest.get("ci_config_sha"),
        "test_type": manifest.get("test_type"),
        "settings_source": manifest.get("settings_source"),
        "inputs": manifest.get("inputs", {}),
        "omitted_platforms": manifest.get("omitted_platforms", []),
        "omitted_targets": manifest.get("omitted_targets", []),
        "repetitions": manifest.get("repetitions"),
        "counts": dict(Counter(result["outcome"] for result in results)),
        "results": results,
        "unexpected_jobs": unexpected,
        "incomplete": bool(unexpected or errors)
        or any(result["outcome"] in INCOMPLETE_OUTCOMES for result in results),
        "errors": errors,
    }


def job_links(jobs: Iterable[dict], empty: str = "No matching job") -> str:
    return (
        ", ".join(
            (
                f"[job {job.get('id', 'unavailable')}]({job.get('url')})"
                if job.get("url")
                else f"job {job.get('id', 'unavailable')}"
            )
            for job in jobs
        )
        or empty
    )


def render_report(report: dict, *, include_details: bool = True) -> str:
    lines = ["# Component test repetition", ""]
    lines.append(
        "Report incomplete."
        if report["incomplete"]
        else "All expected shard jobs accounted for."
    )
    lines.extend(
        ["", f"Workflow attempt: {report.get('run_attempt', 'unavailable')}", ""]
    )
    if report.get("inputs"):
        lines.extend(
            [
                f"Settings source: {report.get('settings_source') or 'unavailable'}.",
                "",
                "Effective inputs:",
                "",
                "```json",
                json.dumps(report["inputs"], indent=2),
                "```",
                "",
            ]
        )
    if report.get("baseline"):
        baseline = report["baseline"]
        baseline_id = baseline.get("run_id") or "unavailable"
        baseline_link = (
            f"[{baseline_id}]({baseline.get('url')})"
            if baseline.get("url")
            else baseline_id
        )
        lines.extend(
            [
                f"Baseline: {baseline_link}",
                f"TheRock SHA: `{report.get('therock_sha') or 'unavailable'}`",
                f"CI-config SHA: `{report.get('ci_config_sha') or 'unavailable'}`",
                "",
            ]
        )
    if report.get("omitted_platforms"):
        lines.extend(
            [
                "Platforms omitted because the selected tests have no configured tests there: "
                + ", ".join(report["omitted_platforms"])
                + ".",
                "",
            ]
        )
    if report.get("omitted_targets"):
        lines.extend(
            [
                "Omitted family/platform combinations: "
                + ", ".join(
                    f"{target['family_key']}/{target['platform']} "
                    f"({target.get('reason', 'GPU family is not configured there')})"
                    for target in report["omitted_targets"]
                )
                + ".",
                "",
            ]
        )
    lines.extend(
        [
            f"Tier: {report.get('test_type') or 'unavailable'}. Each sample is one component/shard job execution.",
            "The existing reusable workflow retains its internal retries and expected-failure handling. "
            "Passed counts reflect the final Test-step outcome; individual tests and initial retry attempts are not measured by those counts. "
            "The failure classification below uses explicit outcomes in the logs where available.",
            "",
            "## Outcomes",
            "",
            "| Platform | Family | Component | Expected shards | Passed | Test failures | Infrastructure failures | Other outcomes |",
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    groups = defaultdict(Counter)
    for result in report["results"]:
        groups[(result["platform"], result["family"], result["component"])][
            result["outcome"]
        ] += 1
    for (platform, family, component), counts in sorted(groups.items()):
        other = (
            ", ".join(
                f"{key}: {count}"
                for key, count in sorted(counts.items())
                if key not in ("passed", "test_failure", "infrastructure_failure")
            )
            or "—"
        )
        lines.append(
            f"| {platform} | {family} | {component} | {sum(counts.values())} | "
            f"{counts['passed']} | {counts['test_failure']} | {counts['infrastructure_failure']} | {other} |"
        )
    if "triage" in report:
        lines.extend(
            [
                "",
                "## Failure classification",
                "",
                "Classification uses explicit test outcomes and diagnostics within the Test or failed setup step. "
                "Missing test names are not passes. Internal retries count within one execution. "
                "Consistent means every planned repetition has the same observed test failure and error, with at least two executions. "
                "Infrastructure diagnostics are evidence, not proof of root cause. Pre-test infrastructure counts without diagnostics remain status-based inferences.",
                "",
            ]
        )
        if not report["triage"]:
            lines.append(
                "No classifiable failures observed. Unsupported or absent test output cannot establish individual-test stability."
            )
        elif not include_details:
            for classification, count in sorted(
                Counter(item["classification"] for item in report["triage"]).items()
            ):
                lines.append(f"- {classification}: {count}.")
        else:
            lines.extend(
                [
                    "| Platform / family | Component / shard | Classification | Evidence |",
                    "|---|---|---|---|",
                ]
            )

            def cell(value: object) -> str:
                return (
                    str(value)
                    .replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace("|", "&#124;")
                    .replace("\n", " ")
                    .replace("\r", " ")
                )

            for item in report["triage"]:
                classification = item["classification"]
                if item.get("recurrence"):
                    classification += f" ({item['recurrence']})"
                jobs = {
                    job["id"]: job
                    for evidence in item["evidence"]
                    for job in evidence["jobs"]
                }
                links = job_links(jobs.values())
                lines.append(
                    f"| {cell(item['platform'])} / {cell(item['family'])} | {cell(item['component'])} / {item['shard']} | "
                    f"{cell(classification)} | {links} |"
                )
            lines.extend(["", "### Error evidence", ""])
            for item in report["triage"]:
                for signature in item["signatures"]:
                    lines.append(
                        f"- {cell(item['component'])}, shard {item['shard']}, {cell(item['subject'])}: {cell(signature)}"
                    )
    failures = [result for result in report["results"] if result["outcome"] != "passed"]
    if failures and include_details:
        lines.extend(["", "## Execution details", ""])
        for result in failures:
            links = job_links(result["jobs"], empty="no matching job")
            advisory = " (expected failure)" if result.get("expect_failure") else ""
            lines.append(
                f"- `{result['sample_id']}`, shard {result['shard']}: "
                f"{result['outcome']}{advisory}; {links}."
            )
    if report["errors"]:
        lines.extend(["", "## Collection errors", ""])
        lines.extend(f"- {error}" for error in report["errors"])
    if report["unexpected_jobs"]:
        lines.extend(
            [
                "",
                f"Unexpected repetition jobs: {len(report['unexpected_jobs'])}. See report.json.",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("component-repetition/manifest.json")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("component-repetition"))
    parser.add_argument(
        "--logs-dir",
        type=Path,
        help="Analyze saved <job-id>.log files instead of downloading job logs.",
    )
    parser.add_argument(
        "--repository", default=os.environ.get("GITHUB_REPOSITORY", "ROCm/TheRock")
    )
    parser.add_argument(
        "--run-id",
        default=os.environ.get("GITHUB_RUN_ID"),
        required=not os.environ.get("GITHUB_RUN_ID"),
    )
    parser.add_argument(
        "--run-attempt",
        type=int,
        default=int(os.environ.get("GITHUB_RUN_ATTEMPT", "1")),
    )
    options = parser.parse_args()
    errors = []
    manifest = {"expected": []}
    try:
        if "EXPECTED_MANIFEST" in os.environ:
            raw = os.environ["EXPECTED_MANIFEST"]
            if not raw.strip():
                raise ValueError("Expected execution manifest is empty")
            candidate = json.loads(
                raw
                if raw.lstrip().startswith(("{", "["))
                else zlib.decompress(b64decode(raw))
            )
        else:
            candidate = json.loads(options.manifest.read_text())
        if not isinstance(candidate, dict) or not isinstance(
            candidate.get("expected"), list
        ):
            raise ValueError("Invalid expected execution manifest")
        if not candidate["expected"]:
            raise ValueError("Expected execution manifest is empty")
        required_fields = {
            "sample_id",
            "shard",
            "total_shards",
            "runner_label",
            "platform",
            "family",
            "component",
        }
        if any(
            not isinstance(row, dict) or not required_fields.issubset(row)
            for row in candidate["expected"]
        ):
            raise ValueError("Expected execution manifest contains invalid rows")
        manifest = candidate
    except (OSError, ValueError, KeyError, zlib.error) as error:
        errors.append(f"Cannot read expected execution manifest: {error}")
    if os.environ.get("CONFIGURATION_RESULT", "success") != "success":
        errors.append(f"Configuration job result: {os.environ['CONFIGURATION_RESULT']}")
    jobs = []
    try:
        jobs = fetch_attempt_jobs(
            options.repository, options.run_id, options.run_attempt
        )
    except Exception as error:
        errors.append(f"Cannot collect workflow jobs: {error}")
    report = summarize_jobs(manifest, jobs)
    report.update(
        repository=options.repository,
        run_id=options.run_id,
        run_attempt=options.run_attempt,
    )
    report["errors"].extend(errors)
    report["incomplete"] |= bool(errors)
    options.output_dir.mkdir(parents=True, exist_ok=True)
    collect_evidence(report, options.repository, options.output_dir, options.logs_dir)
    markdown = render_report(report)
    (options.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (options.output_dir / "report.md").write_text(markdown)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        # GitHub limits each step summary to 1 MiB. Full details remain in this
        # step's console output when a condensed summary is needed.
        step_markdown = markdown
        if len(step_markdown.encode("utf-8")) > 900_000:
            step_markdown = render_report(report, include_details=False)
            step_markdown += (
                "\nFull execution details are in this step's console output.\n"
            )
        with open(summary, "a") as stream:
            stream.write(step_markdown)
    print(markdown)
    return int(report["incomplete"])


if __name__ == "__main__":
    raise SystemExit(main())
