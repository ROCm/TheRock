#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

r"""Look up a build's artifacts in the artifact cache and copy the hits into a run.

Experimental (https://github.com/ROCm/TheRock/issues/8651). This is the logic of
.github/workflows/multi_arch_setup_artifact_cache.yml, which configures each
build stage and then runs this script for it.

1. Compare the configured build's fingerprints (build/artifacts/*.fprint) with
   the cache index, as `artifact_cache.py lookup` does, and write the plan.
2. Check every hit in the CI run that produced it: each archive must still
   exist and its .sha256sum must match the digest in the index. A group with
   any failed check is not reused, because a group is reused as a whole.
3. With --copy-to-run-id, copy the checked archives (and their .sha256sum
   files) into that run. Hits may come from different source runs; each one
   is copied from its own run.
4. Report every artifact (copied, hit, miss, or unverified) on stdout and in
   the GitHub step summary.

With --stage, the script decides for a whole build stage instead: the stage
can be skipped only if every artifact it builds was found, checked, and copied.
The stage's artifacts are the ones BUILD_TOPOLOGY.toml assigns to it that the
configured build provides (artifact_subprojects.json next to the fingerprints
directory). An artifact without a fingerprint, a miss, or a failed check means
the stage is built, and then nothing is copied for it. A stage that can be
skipped is appended to --cached-stages-file.

With --stage and --reuse-artifacts, the stage is built anyway, inside its own
job, and every artifact that hit is copied, even if others missed. The copied
artifacts are written to --reused-artifacts-file, for the build to restore as
prebuilt; the others are built. A failed copy then only means that artifact is
built.

Missing fingerprints and cache misses are normal results. Errors reading the
index or the fingerprints, and failed copies, exit with an error.

Example (from the repository root, after configuring build/):

    python build_tools/artifact_cache/setup_artifact_cache.py \
        --fingerprints-dir build/artifacts \
        --platform linux \
        --plan build/artifact-cache-plan.json

For a stage (after configuring build/ for it):

    python build_tools/artifact_cache/setup_artifact_cache.py \
        --fingerprints-dir build/artifacts \
        --platform linux \
        --plan build/artifact-cache-plan.json \
        --stage emulation \
        --copy-to-run-id "${GITHUB_RUN_ID}" \
        --cached-stages-file cached_stages.txt

Set THEROCK_LOCAL_STAGING_DIR to read and write runs in a local directory
instead of S3, as for artifact_cache.py and artifact_manager.py.
"""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import tempfile

# Add this directory (artifact_cache) and build_tools to the path.
sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))
sys.path.insert(0, os.fspath(Path(__file__).resolve().parent.parent))

from artifact_cache import (
    DEFAULT_INCLUDES,
    DEFAULT_INDEX,
    ArtifactId,
    ArtifactMatch,
    CacheError,
    LookupPlan,
    create_source_backend,
    load_index,
    lookup_artifacts_by_fingerprint,
    read_checksum,
    write_json,
)
from artifact_manager import CopyRequest, copy_single_artifact
from _therock_utils.artifact_backend import ArtifactBackend, create_backend_from_env
from _therock_utils.build_topology import get_topology


@dataclass
class Result:
    """What happened to one artifact of the plan."""

    match: ArtifactMatch
    status: str  # "copied", "hit", "miss", or "unverified"
    reason: str

    @property
    def stem(self) -> str:
        m = self.match
        return ArtifactId(name=m.name, component=m.component, target=m.target).stem


@dataclass
class StageResult:
    """Whether a build stage can be skipped, and why not."""

    name: str
    # Artifact name -> "copied", "hit", or why it cannot be reused.
    artifacts: dict[str, str]
    # Artifacts are reused one by one, and the stage is built (--reuse-artifacts).
    partial: bool = False

    @property
    def copied(self) -> list[str]:
        return [name for name, state in self.artifacts.items() if state == "copied"]

    @property
    def unusable(self) -> dict[str, str]:
        return {
            name: state
            for name, state in self.artifacts.items()
            if state not in ("copied", "hit")
        }

    @property
    def reusable(self) -> bool:
        """Every artifact of the stage was found and checked."""
        return bool(self.artifacts) and not self.unusable

    @property
    def cached(self) -> bool:
        """Every artifact of the stage was copied: the stage can be skipped."""
        return bool(self.artifacts) and all(
            state == "copied" for state in self.artifacts.values()
        )


def stage_artifacts(stage: str, manifest_path: Path, topology_path: Path | None):
    """Return the stage's artifacts that the configured build provides."""
    topology = get_topology(topology_path)
    if stage not in topology.build_stages:
        raise CacheError(f"Unknown build stage {stage!r}")
    if not manifest_path.is_file():
        raise CacheError(f"No {manifest_path}; configure the build first")
    provided = set(json.loads(manifest_path.read_text(encoding="utf-8")))
    return topology.get_produced_artifacts(stage) & provided


def decide_stage(
    stage: str,
    artifacts: set[str],
    results: list[Result],
    copy_requested: bool,
    partial: bool = False,
) -> StageResult:
    """Combine the per-archive results into one result per artifact."""
    states: dict[str, str] = {}
    for name in sorted(artifacts):
        matches = [r for r in results if r.match.name == name]
        if not matches:
            states[name] = "no_fingerprint"
            continue
        problems = [r for r in matches if r.status not in ("hit", "copied")]
        if problems:
            states[name] = f"{problems[0].status}: {problems[0].reason}"
        elif all(r.status == "copied" for r in matches):
            states[name] = "copied"
        elif copy_requested:
            states[name] = "copy_failed"
        else:
            states[name] = "hit"
    return StageResult(stage, states, partial)


def check_hit(match: ArtifactMatch, backend: ArtifactBackend) -> str | None:
    """Return why a hit cannot be reused from its source run, or None if it can."""
    with tempfile.TemporaryDirectory() as temp:
        for output in match.outputs or []:
            if not backend.artifact_exists(output.key):
                return "archive_missing_in_source_run"
            checksum_key = output.key + ".sha256sum"
            if not backend.artifact_exists(checksum_key):
                return "checksum_missing_in_source_run"
            checksum_path = Path(temp) / checksum_key
            backend.download_artifact(checksum_key, checksum_path)
            if read_checksum(checksum_path, output.key) != output.digest:
                return "checksum_differs_from_index"
    return None


def check_hits(plan: LookupPlan, platform: str) -> list[Result]:
    """Check every hit in its source run; a failed check rejects its group."""
    results = [Result(m, m.status, m.reason) for m in plan.artifacts]
    backends: dict[tuple[str, str], ArtifactBackend] = {}
    rejected: dict[tuple[str, str], str] = {}  # (name, target) -> reason
    for result in results:
        match = result.match
        if result.status != "hit" or (match.name, match.target) in rejected:
            continue
        source = (match.provenance.repository, match.provenance.run_id)
        if source not in backends:
            backends[source] = create_source_backend(
                run_id=source[1], platform=platform, repository=source[0]
            )
        reason = check_hit(match, backends[source])
        if reason is not None:
            rejected[(match.name, match.target)] = reason
    for result in results:
        reason = rejected.get((result.match.name, result.match.target))
        if result.status == "hit" and reason is not None:
            result.status, result.reason = "unverified", reason
    return results


def copy_hits(results: list[Result], platform: str, dest_run_id: str) -> list[str]:
    """Copy the checked hits into dest_run_id; return the archives that failed."""
    dest = create_backend_from_env(run_id=dest_run_id, platform=platform)
    backends: dict[tuple[str, str], ArtifactBackend] = {}
    failed: list[str] = []
    for result in results:
        if result.status != "hit":
            continue
        provenance = result.match.provenance
        source = (provenance.repository, provenance.run_id)
        if source not in backends:
            backends[source] = create_source_backend(
                run_id=source[1], platform=platform, repository=source[0]
            )
        copied = True
        for output in result.match.outputs or []:
            request = CopyRequest(
                artifact_key=output.key,
                source_backend=backends[source],
                dest_backend=dest,
            )
            if not copy_single_artifact(request):
                failed.append(output.key)
                copied = False
        if copied:
            result.status = "copied"
    return failed


def format_stage(stage: StageResult) -> str:
    """One line saying whether the stage is skipped, and why not."""
    total = len(stage.artifacts)
    if not total:
        return f"**{stage.name}:** the build provides none of its artifacts; built."
    if stage.partial:
        copied = len(stage.copied)
        unusable = stage.unusable
        line = f"**{stage.name}:** {copied} of {total} artifacts reused"
        if unusable:
            names = ", ".join(f"`{name}` ({state})" for name, state in unusable.items())
            line += f"; built: {names}"
        elif copied < total:
            line += " (report only)"
        return line + "."
    if stage.cached:
        return f"**{stage.name}:** all {total} artifacts copied; **skipped**."
    if stage.reusable:
        return f"**{stage.name}:** all {total} artifacts hit, but report only; built."
    unusable = stage.unusable
    names = ", ".join(f"`{name}` ({state})" for name, state in unusable.items())
    return (
        f"**{stage.name}:** {total - len(unusable)} of {total} artifacts can be "
        f"reused; built because of {names}."
    )


def format_report(
    plan: LookupPlan,
    results: list[Result],
    dest_run_id: str | None,
    stage: StageResult | None = None,
) -> str:
    """Render the results as GitHub-flavored Markdown."""
    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    lines = ["## Artifact cache (experimental)", ""]
    if stage is not None:
        lines += [format_stage(stage), ""]
    if not results:
        lines.append(f"No artifacts to look up ({plan.reason}).")
        return "\n".join(lines) + "\n"
    totals = ", ".join(f"{count} {status}" for status, count in sorted(counts.items()))
    lines.append(f"{len(results)} archives: {totals}.")
    if not dest_run_id:
        lines.append("Report only: hits were checked but not copied.")
    elif stage is not None and stage.partial:
        lines.append(f"Reused artifacts are copied into run {dest_run_id}.")
    elif stage is not None and not stage.cached:
        if any(result.status == "copied" for result in results):
            lines.append(f"Some copies into run {dest_run_id} failed; built.")
        else:
            lines.append("Nothing copied: the stage is built.")
    else:
        lines.append(f"Hits are copied into run {dest_run_id}.")
    lines.append("")
    if stage is not None:
        lines += ["<details><summary>Artifacts</summary>", ""]
    lines += [
        "| Artifact | Result | Reason | Source run |",
        "| --- | --- | --- | --- |",
    ]
    for result in sorted(results, key=lambda r: r.stem):
        provenance = result.match.provenance
        source = ""
        if provenance is not None:
            url = (
                f"https://github.com/{provenance.repository}"
                f"/actions/runs/{provenance.run_id}"
            )
            source = f"[{provenance.run_id}]({url})"
        lines.append(
            f"| `{result.stem}` | {result.status} | {result.reason} | {source} |"
        )
    if stage is not None:
        for name, state in stage.artifacts.items():
            if state == "no_fingerprint":
                lines.append(f"| `{name}_*` | miss | no_fingerprint | |")
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "include",
        nargs="*",
        help="Regular expressions of artifacts to include "
        f"(default: {' '.join(DEFAULT_INCLUDES)}; use '.' for all artifacts)",
    )
    parser.add_argument(
        "--exclude", nargs="*", help="Regular expressions of artifacts to exclude"
    )
    parser.add_argument(
        "--fingerprints-dir",
        type=Path,
        required=True,
        help="Directory with the build's .fprint files, e.g. build/artifacts",
    )
    parser.add_argument(
        "--platform", choices=["linux", "windows"], required=True, help="Platform"
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX,
        help="Index file to use (default: the prototype_artifact_cache_index.json)",
    )
    parser.add_argument(
        "--plan", type=Path, required=True, help="Where to write the plan (JSON)"
    )
    parser.add_argument(
        "--copy-to-run-id",
        help="Copy the checked hits into this CI run; if empty or omitted, only report",
    )
    parser.add_argument(
        "--stage",
        help="Decide for this whole build stage; include patterns are then ignored",
    )
    parser.add_argument(
        "--topology",
        type=Path,
        help="BUILD_TOPOLOGY.toml to use (default: the one in the repository)",
    )
    parser.add_argument(
        "--cached-stages-file",
        type=Path,
        help="With --stage: append the stage name to this file if it can be skipped",
    )
    parser.add_argument(
        "--reuse-artifacts",
        action="store_true",
        help="With --stage: copy every artifact that hit, even if the stage is built",
    )
    parser.add_argument(
        "--reused-artifacts-file",
        type=Path,
        help="With --reuse-artifacts: write the copied artifacts here, comma-separated",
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
    try:
        if not args.fingerprints_dir.is_dir():
            raise CacheError(
                f"No fingerprints directory {args.fingerprints_dir}; "
                "configure the build first"
            )
        args.plan.unlink(missing_ok=True)
        artifacts: set[str] | None = None
        includes = args.include or list(DEFAULT_INCLUDES)
        if args.stage:
            artifacts = stage_artifacts(
                args.stage,
                args.fingerprints_dir.parent / "artifact_subprojects.json",
                args.topology,
            )
            includes = ["."]
        plan = lookup_artifacts_by_fingerprint(
            index=load_index(args.index),
            fingerprints_dir=args.fingerprints_dir,
            platform=args.platform,
            includes=includes,
            excludes=args.exclude or [],
        )
        write_json(args.plan, plan)
        results = check_hits(plan, args.platform)
    except (CacheError, json.JSONDecodeError, OSError, UnicodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    partial = bool(args.stage and args.reuse_artifacts)
    stage: StageResult | None = None
    if artifacts is not None:
        # Only the stage's own artifacts count. Unless they are reused one by
        # one, they are copied only if the whole stage can be skipped: a stage
        # that is built uploads them itself.
        results = [r for r in results if r.match.name in artifacts]
        stage = decide_stage(args.stage, artifacts, results, False, partial)

    failed: list[str] = []
    if args.copy_to_run_id and (stage is None or stage.reusable or partial):
        failed = copy_hits(results, args.platform, args.copy_to_run_id)
        if stage is not None:
            stage = decide_stage(args.stage, artifacts, results, True, partial)

    if partial and args.reused_artifacts_file:
        args.reused_artifacts_file.write_text(",".join(stage.copied) + "\n")

    if stage is not None and stage.cached and args.cached_stages_file:
        with open(args.cached_stages_file, "a", encoding="utf-8") as stages_file:
            stages_file.write(f"{stage.name}\n")

    summary = format_report(plan, results, args.copy_to_run_id, stage)
    print(summary)
    if args.summary_file:
        with open(args.summary_file, "a", encoding="utf-8") as summary_file:
            summary_file.write(summary)
    if failed and partial:
        # Those artifacts are not reused, so the build makes them.
        print(f"WARNING: failed to copy {', '.join(failed)}", file=sys.stderr)
    elif failed:
        print(f"ERROR: failed to copy {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
