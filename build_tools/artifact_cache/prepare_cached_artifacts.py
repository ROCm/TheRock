#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

r"""Copy the cached artifacts a CI build can reuse into the current run.

Runs before the stage builds of a CI run, after the stage was configured so
CMake wrote its artifact fingerprints (build/artifacts/*.fprint):

1. `artifact_cache.py lookup` compares the fingerprints with the index.
2. `artifact_cache.py populate` copies the hits into this run's artifact
   location.
3. The artifacts that were copied, and their fingerprints, are written as
   GitHub outputs, so the stage build can restore them as prebuilt
   (restore_cached_artifacts.py), and a table goes to the job summary.

Misses and failed copies are normal results: those artifacts are built. Errors
reading the index, the plan, or the fingerprints exit with 2.

Example (after configuring compiler-runtime into build/):
    python build_tools/artifact_cache/prepare_cached_artifacts.py \
        --fingerprints-dir build/artifacts \
        --platform linux \
        --run-id 12345 \
        --work-dir build/artifact-cache \
        amd-llvm
"""

import argparse
import json
import os
from pathlib import Path
import sys

import artifact_cache
from artifact_cache import (
    DEFAULT_INDEX,
    ArtifactId,
    ArtifactMatch,
    LookupPlan,
    PopulateGroup,
    PopulateResult,
)


def load_result(path: Path) -> PopulateResult:
    """Read the result file written by `artifact_cache.py populate`."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return PopulateResult(
        result_version=data["result_version"],
        platform=data["platform"],
        destination=data["destination"],
        status=data["status"],
        groups=[PopulateGroup(**group) for group in data["groups"]],
    )


def plan_stem(match: ArtifactMatch) -> str:
    """Return the archive stem of a plan entry, e.g. `amd-llvm_lib_generic`."""
    return ArtifactId(
        name=match.name, component=match.component, target=match.target
    ).stem


def reused_fingerprints(plan: LookupPlan, result: PopulateResult) -> dict[str, str]:
    """Return {archive stem: fingerprint} for every artifact that was copied."""
    reused_stems = {
        stem
        for group in result.groups
        if group.status == "reused"
        for stem in group.artifacts
    }
    return {
        plan_stem(match): match.fingerprint
        for match in plan.artifacts
        if plan_stem(match) in reused_stems
    }


def reused_artifact_names(result: PopulateResult) -> list[str]:
    """Return the artifact names (e.g. `amd-llvm`) of the copied groups."""
    return sorted({group.name for group in result.groups if group.status == "reused"})


def source_runs(index_path: Path, plan: LookupPlan) -> dict[str, str]:
    """Return {archive stem: run ID} of the index entries that the plan hit."""
    index = artifact_cache.load_index(index_path)
    runs = {
        (entry.artifact.stem, entry.fingerprint): entry.provenance.run_id
        for entry in index.entries
        if entry.platform == plan.platform
    }
    return {
        plan_stem(match): runs.get((plan_stem(match), match.fingerprint), "")
        for match in plan.artifacts
    }


def summary_markdown(
    plan: LookupPlan, result: PopulateResult, runs: dict[str, str], repository: str
) -> str:
    """Describe the lookup and the copy of every artifact as Markdown."""
    group_outcome = {
        stem: (group.status, group.reason)
        for group in result.groups
        for stem in group.artifacts
    }
    names = reused_artifact_names(result)
    lines = [
        f"### Artifact cache ({plan.platform})",
        "",
        (
            f"Reused: {', '.join(f'`{name}`' for name in names)}; "
            "the stage build restores them instead of building them."
            if names
            else "Nothing reused; the stage builds everything."
        ),
        "",
        # Collapsed by default: the line above is the result, the table the detail.
        "<details>",
        f"<summary>Lookup and copy of {len(plan.artifacts)} artifacts</summary>",
        "",
        "| Artifact | Lookup | Copy | Source run |",
        "| --- | --- | --- | --- |",
    ]
    for match in plan.artifacts:
        stem = plan_stem(match)
        status, reason = group_outcome.get(stem, ("–", ""))
        copy = f"{status} ({reason})" if reason else status
        run = runs.get(stem, "")
        run_link = (
            f"[{run}](https://github.com/{repository}/actions/runs/{run})"
            if run
            else ""
        )
        lines.append(
            f"| `{stem}` | {match.status} ({match.reason}) | {copy} | {run_link} |"
        )
    lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def write_github_output(path: Path, values: dict[str, str]) -> None:
    with open(path, "a", encoding="utf-8") as output:
        for key, value in values.items():
            output.write(f"{key}={value}\n")


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "include",
        nargs="*",
        default=["amd-llvm"],
        help="Regular expressions of artifacts to look up (default: amd-llvm)",
    )
    parser.add_argument(
        "--fingerprints-dir",
        type=Path,
        required=True,
        help="Directory with the build's .fprint files, e.g. build/artifacts",
    )
    parser.add_argument("--platform", choices=["linux", "windows"], required=True)
    parser.add_argument(
        "--run-id", required=True, help="This CI run; hits are copied into it"
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Directory for the plan and the populate result",
    )
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument(
        "--github-output",
        type=Path,
        default=os.getenv("GITHUB_OUTPUT") or None,
        help="File to append the outputs to (default: GITHUB_OUTPUT)",
    )
    parser.add_argument(
        "--summary-file",
        type=Path,
        default=os.getenv("GITHUB_STEP_SUMMARY") or None,
        help="Markdown file to append the report to (default: GITHUB_STEP_SUMMARY)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    plan_path = args.work_dir / "plan.json"
    result_path = args.work_dir / "result.json"
    args.work_dir.mkdir(parents=True, exist_ok=True)

    code = artifact_cache.main(
        [
            "lookup",
            "--fingerprints-dir", os.fspath(args.fingerprints_dir),
            "--platform", args.platform,
            "--index", os.fspath(args.index),
            "--output", os.fspath(plan_path),
            *args.include,
        ]
    )  # fmt: skip
    if code != 0:
        return code
    code = artifact_cache.main(
        [
            "populate",
            "--plan", os.fspath(plan_path),
            "--index", os.fspath(args.index),
            "--output", os.fspath(result_path),
            "--run-id", args.run_id,
        ]
    )  # fmt: skip
    if code != 0:
        return code

    plan = artifact_cache.load_plan(plan_path)
    result = load_result(result_path)
    outputs = {
        "reused_artifacts": ",".join(reused_artifact_names(result)),
        "reused_fingerprints": json.dumps(
            reused_fingerprints(plan, result), sort_keys=True
        ),
    }
    for key, value in outputs.items():
        artifact_cache.log(f"{key}: {value}")
    if args.github_output:
        write_github_output(args.github_output, outputs)
    if args.summary_file:
        repository = os.getenv("GITHUB_REPOSITORY", "ROCm/TheRock")
        report = summary_markdown(
            plan=plan,
            result=result,
            runs=source_runs(args.index, plan),
            repository=repository,
        )
        with open(args.summary_file, "a", encoding="utf-8") as summary:
            summary.write(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
