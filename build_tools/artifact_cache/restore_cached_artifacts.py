#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

r"""Restore artifacts copied from the artifact cache into a configured stage build.

Runs in a stage build job after Configure, with the artifacts that
prepare_cached_artifacts.py copied into this run and their fingerprints:

1. The configured build must have the same fingerprints for those artifacts as
   the cache lookup saw; otherwise nothing is restored.
2. `artifact_manager.py fetch --artifacts-file ... --bootstrap` unpacks them
   and writes `.prebuilt` markers, so CMake skips building them.
3. The build is configured again, and every fingerprint must be unchanged.

If the fetch fails or adds no markers, the configure fails, or a fingerprint
changed, the markers added in step 2 are removed and the build is configured
again, so the stage builds from source. That is a normal result (exit 0). Other
errors stop the step.

Example:
    python build_tools/artifact_cache/restore_cached_artifacts.py \
        --build-dir build --platform linux --run-id 12345 \
        --artifacts amd-llvm \
        --fingerprints '{"amd-llvm_lib_generic": "<sha256>", ...}'
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from boto3.exceptions import Boto3Error
from botocore.exceptions import BotoCoreError, ClientError

# Add build_tools to the path for sibling imports.
sys.path.insert(0, os.fspath(Path(__file__).resolve().parent.parent))

import artifact_manager
from artifact_cache import log

REPO_ROOT = Path(__file__).resolve().parents[2]


def read_fingerprints(build_dir: Path) -> dict[str, str]:
    """Return {archive stem: fingerprint} for every .fprint file of the build."""
    return {
        path.name.removesuffix(".fprint"): path.read_text(encoding="utf-8").strip()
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


def differing(expected: dict[str, str], actual: dict[str, str]) -> list[str]:
    """Archive stems whose fingerprint is missing or differs from `expected`."""
    return sorted(stem for stem, value in expected.items() if actual.get(stem) != value)


def fetch_as_prebuilt(
    build_dir: Path, platform: str, run_id: str, artifacts: str
) -> str | None:
    """Fetch the artifacts into the build as prebuilt; return why it failed."""
    with tempfile.TemporaryDirectory(prefix="therock-cache-restore-") as temp:
        # One name per line, so the list never goes on a command line.
        names_file = Path(temp) / "artifacts.txt"
        names_file.write_text(
            "".join(f"{name.strip()}\n" for name in artifacts.split(",")),
            encoding="utf-8",
        )
        # artifact_manager.py lines are not tagged; these two lines show
        # where its output starts and ends.
        log(f"Fetching {artifacts} from run {run_id}")
        try:
            artifact_manager.main(
                [
                    "fetch",
                    "--run-id", run_id,
                    "--platform", platform,
                    "--artifacts-file", os.fspath(names_file),
                    "--output-dir", os.fspath(build_dir),
                    "--bootstrap",
                ]
            )  # fmt: skip
        except SystemExit as error:
            # fetch exits with 1 when a download or an extraction fails; any
            # other exit, such as 2 for invalid arguments, is a bug.
            # TODO(#9533): Catch an error from fetch instead, once do_fetch
            # raises one rather than calling sys.exit(1).
            if error.code != 1:
                raise
            return "fetch failed (exited with 1)"
        except RuntimeError as error:
            # fetch found none of the copied artifacts in this run.
            return f"fetch failed ({error})"
        except (BotoCoreError, ClientError, Boto3Error) as error:
            return f"fetch failed (S3 unavailable: {error})"
    log(f"Fetched {artifacts}; configuring {build_dir} again")
    return None


def restore(
    build_dir: Path,
    platform: str,
    run_id: str,
    artifacts: str,
    expected: dict[str, str],
) -> str:
    """Restore the artifacts as prebuilt, or fall back to building them.

    Returns a one-line report.
    """
    before = read_fingerprints(build_dir)
    mismatched = differing(expected, before)
    if mismatched:
        return (
            "Not reused: the configured build has other fingerprints than the "
            f"cache lookup ({', '.join(mismatched)}). The stage builds from source."
        )

    markers_before = prebuilt_markers(build_dir)
    problem = fetch_as_prebuilt(
        build_dir=build_dir, platform=platform, run_id=run_id, artifacts=artifacts
    )
    if problem is None and not prebuilt_markers(build_dir) - markers_before:
        problem = "fetch added no prebuilt markers"
    if problem is None:
        try:
            output = configure(build_dir)
        except subprocess.CalledProcessError as error:
            # A configure that is broken anyway fails again below.
            problem = f"configure failed ({error})"
        else:
            changed = differing(before, read_fingerprints(build_dir))
            if changed:
                problem = f"fingerprints changed after restoring ({', '.join(changed)})"

    if problem:
        # All or nothing: drop the markers added here, so the stage builds
        # every artifact from source.
        for marker in prebuilt_markers(build_dir) - markers_before:
            marker.unlink(missing_ok=True)
        configure(build_dir)
        return f"Not reused: {problem}. The stage builds from source."
    prebuilt = sum("Marked as pre-built" in line for line in output.splitlines())
    return f"Restored {artifacts} ({prebuilt} subprojects marked as prebuilt)."


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--platform", choices=["linux", "windows"], required=True)
    parser.add_argument(
        "--run-id", required=True, help="This CI run, which holds the copies"
    )
    parser.add_argument(
        "--artifacts",
        required=True,
        help="Comma-separated artifact names to restore, e.g. amd-llvm",
    )
    parser.add_argument(
        "--fingerprints",
        required=True,
        help="JSON object {archive stem: fingerprint} from the cache lookup",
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
        expected = json.loads(args.fingerprints)
    except json.JSONDecodeError as error:
        log(f"ERROR: invalid --fingerprints: {error}", file=sys.stderr)
        return 2
    if not isinstance(expected, dict) or not expected:
        log("ERROR: --fingerprints must be a non-empty JSON object", file=sys.stderr)
        return 2
    report = restore(
        build_dir=args.build_dir,
        platform=args.platform,
        run_id=args.run_id,
        artifacts=args.artifacts,
        expected=expected,
    )
    log(report)
    if args.summary_file:
        with open(args.summary_file, "a", encoding="utf-8") as summary:
            summary.write(f"\n### Artifact cache restore\n\n{report}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
