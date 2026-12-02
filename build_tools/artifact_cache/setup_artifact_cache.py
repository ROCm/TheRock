#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

r"""Look up a build's artifacts in the artifact cache and copy the hits into a run.

Experimental (https://github.com/ROCm/TheRock/issues/8651). This is the logic of
.github/workflows/multi_arch_setup_artifact_cache.yml, which configures one
build stage and then runs this script.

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

Missing fingerprints and cache misses are normal results. Errors reading the
index or the fingerprints, and failed copies, exit with an error.

Example (from the repository root, after configuring build/):

    python build_tools/artifact_cache/setup_artifact_cache.py \
        --fingerprints-dir build/artifacts \
        --platform linux \
        --plan build/artifact-cache-plan.json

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


def format_report(
    plan: LookupPlan, results: list[Result], dest_run_id: str | None
) -> str:
    """Render the results as GitHub-flavored Markdown."""
    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    lines = ["## Artifact cache (experimental)", ""]
    if not results:
        lines.append(f"No artifacts to look up ({plan.reason}).")
        return "\n".join(lines) + "\n"
    totals = ", ".join(f"{count} {status}" for status, count in sorted(counts.items()))
    lines.append(f"{len(results)} artifacts: {totals}.")
    if not dest_run_id:
        lines.append("Report only: hits were checked but not copied.")
    else:
        lines.append(f"Hits are copied into run {dest_run_id}.")
    lines += [
        "",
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
        plan = lookup_artifacts_by_fingerprint(
            index=load_index(args.index),
            fingerprints_dir=args.fingerprints_dir,
            platform=args.platform,
            includes=args.include or list(DEFAULT_INCLUDES),
            excludes=args.exclude or [],
        )
        write_json(args.plan, plan)
        results = check_hits(plan, args.platform)
    except (CacheError, json.JSONDecodeError, OSError, UnicodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    failed: list[str] = []
    if args.copy_to_run_id:
        failed = copy_hits(results, args.platform, args.copy_to_run_id)

    summary = format_report(plan, results, args.copy_to_run_id)
    print(summary)
    if args.summary_file:
        with open(args.summary_file, "a", encoding="utf-8") as summary_file:
            summary_file.write(summary)
    if failed:
        print(f"ERROR: failed to copy {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
