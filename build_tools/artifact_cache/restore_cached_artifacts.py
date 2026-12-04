#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

r"""Restore a stage's cached artifacts into its build directory, then build the rest.

Experimental (https://github.com/ROCm/TheRock/issues/8651). A stage build job
runs this after configuring, before building:

1. Look up the stage's artifacts in the artifact cache and copy every artifact
   that hit into this run (setup_artifact_cache.py --reuse-artifacts).
2. Fetch the copied artifacts into the build directory as prebuilt
   (artifact_manager.py fetch --bootstrap), which writes .prebuilt markers.
3. Configure again, so CMake skips building the restored subprojects.
4. Check that every fingerprint is unchanged. If any changed, the restored
   state is not trusted: remove the markers this script added and configure
   again, so the stage builds from source.

Cache misses and failed copies are not errors; those artifacts are built.

Example (from the repository root, after configuring build/):

    python build_tools/artifact_cache/restore_cached_artifacts.py \
        --build-dir build --stage compiler-runtime --platform linux \
        --run-id "${GITHUB_RUN_ID}"
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

# Add this directory (artifact_cache) and build_tools to the path.
sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))
sys.path.insert(0, os.fspath(Path(__file__).resolve().parent.parent))

import setup_artifact_cache
import artifact_manager

REPO_ROOT = Path(__file__).resolve().parents[2]


def read_fingerprints(build_dir: Path) -> dict[str, str]:
    """Return {archive stem: fingerprint} for every .fprint file."""
    return {
        path.stem: path.read_text(encoding="utf-8").strip()
        for path in sorted((build_dir / "artifacts").glob("*.fprint"))
    }


def prebuilt_markers(build_dir: Path) -> set[Path]:
    return set(build_dir.rglob("*.prebuilt"))


def configure(build_dir: Path) -> str:
    """Configure the existing build directory again; return its output."""
    result = subprocess.run(
        ["cmake", "-S", os.fspath(REPO_ROOT), "-B", os.fspath(build_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout + result.stderr


def changed_fingerprints(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Archives whose fingerprint changed or disappeared after restoring."""
    return sorted(stem for stem, value in before.items() if after.get(stem) != value)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--platform", choices=["linux", "windows"], required=True)
    parser.add_argument(
        "--run-id", required=True, help="This CI run; hits are copied into it"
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
    build_dir = args.build_dir
    reused_file = build_dir / "reused_artifacts.txt"
    lookup_argv = [
        "--fingerprints-dir", os.fspath(build_dir / "artifacts"),
        "--platform", args.platform,
        "--stage", args.stage,
        "--plan", os.fspath(build_dir / "artifact-cache-plan.json"),
        "--copy-to-run-id", args.run_id,
        "--reuse-artifacts",
        "--reused-artifacts-file", os.fspath(reused_file),
    ]  # fmt: skip
    if args.summary_file:
        lookup_argv += ["--summary-file", os.fspath(args.summary_file)]
    code = setup_artifact_cache.main(lookup_argv)
    if code != 0:
        return code
    reused = reused_file.read_text(encoding="utf-8").strip()
    if not reused:
        print("Nothing to restore; the stage builds everything.")
        return 0

    before = read_fingerprints(build_dir)
    markers_before = prebuilt_markers(build_dir)
    problem = None
    try:
        artifact_manager.main(
            [
                "fetch",
                "--run-id", args.run_id,
                "--platform", args.platform,
                "--artifacts", reused,
                "--output-dir", os.fspath(build_dir),
                "--bootstrap",
            ]
        )  # fmt: skip
        output = configure(build_dir)
    except (Exception, SystemExit) as error:  # Any failure: build from source.
        problem = f"restoring failed ({error})"
    else:
        changed = changed_fingerprints(before, read_fingerprints(build_dir))
        if changed:
            problem = f"fingerprints changed after restoring ({', '.join(changed)})"

    if problem:
        # Restoring is all or nothing: drop the restored prebuilt markers, so
        # the stage builds from source.
        for marker in prebuilt_markers(build_dir) - markers_before:
            marker.unlink(missing_ok=True)
        configure(build_dir)
        report = f"Not reused: {problem}. The stage builds from source.\n"
    else:
        prebuilt = sum("Marked as pre-built" in line for line in output.splitlines())
        report = f"Restored {reused} ({prebuilt} subprojects marked as prebuilt).\n"
    print(report)
    if args.summary_file:
        with open(args.summary_file, "a", encoding="utf-8") as summary_file:
            summary_file.write("\n" + report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
