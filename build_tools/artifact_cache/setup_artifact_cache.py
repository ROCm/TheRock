#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

r"""Look up a build's artifacts in the artifact cache.

Experimental (https://github.com/ROCm/TheRock/issues/8651). This is the logic of
.github/workflows/multi_arch_setup_artifact_cache.yml, which configures one
build stage and then runs this script.

It compares the configured build's fingerprints (build/artifacts/*.fprint) with
the cache index, as `artifact_cache.py lookup` does, writes the plan, and
reports every artifact (hit or miss) on stdout.

Missing fingerprints and cache misses are normal results. Errors reading the
index or the fingerprints exit with an error.

Example (from the repository root, after configuring build/):

    python build_tools/artifact_cache/setup_artifact_cache.py \
        --fingerprints-dir build/artifacts \
        --platform linux \
        --plan build/artifact-cache-plan.json
"""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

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
    load_index,
    lookup_artifacts_by_fingerprint,
    write_json,
)


@dataclass
class Result:
    """What happened to one artifact of the plan."""

    match: ArtifactMatch
    status: str  # "hit" or "miss"
    reason: str

    @property
    def stem(self) -> str:
        m = self.match
        return ArtifactId(name=m.name, component=m.component, target=m.target).stem


def format_report(plan: LookupPlan, results: list[Result]) -> str:
    """Render the results as GitHub-flavored Markdown."""
    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    if not results:
        return f"No artifacts to look up ({plan.reason}).\n"
    totals = ", ".join(f"{count} {status}" for status, count in sorted(counts.items()))
    lines = [f"{len(results)} artifacts: {totals}."]
    lines += ["", "| Artifact | Result | Reason |", "| --- | --- | --- |"]
    for result in sorted(results, key=lambda r: r.stem):
        lines.append(f"| `{result.stem}` | {result.status} | {result.reason} |")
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
    except (CacheError, json.JSONDecodeError, OSError, UnicodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    results = [Result(m, m.status, m.reason) for m in plan.artifacts]
    print(format_report(plan, results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
