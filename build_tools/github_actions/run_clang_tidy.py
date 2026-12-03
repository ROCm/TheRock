#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Runs clang-tidy over entries in a compile_commands.json database.

TheRock's superbuild emits one compile_commands.json fragment per subproject
and merges them into a single database (see
`therock_subproject_merge_compile_commands` in cmake/therock_subproject.cmake).
That merged database covers every enabled subproject, including third-party
code, so this script filters it down to the sources actually under review
before invoking clang-tidy.

Usage:
    python build_tools/github_actions/run_clang_tidy.py \
        --compile-commands build/compile_commands_merged.json \
        --source-dir . \
        --include-regex '^math-libs/' \
        --output report.txt

Exits non-zero when findings are present unless --no-fail-on-findings is passed.
"""

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def find_clang_tidy(explicit: str | None, search_roots: list[Path]) -> Path:
    """Locates a clang-tidy binary.

    Prefers an explicit path, then a binary inside the fetched artifacts (so the
    version matches the toolchain the code is built with), then PATH.
    """
    if explicit:
        candidate = Path(explicit)
        if not candidate.is_file():
            raise FileNotFoundError(f"--clang-tidy does not exist: {candidate}")
        return candidate

    for root in search_roots:
        if not root.is_dir():
            continue
        # The amd-llvm artifact installs under lib/llvm/bin. Glob rather than
        # hardcode, since the exact prefix depends on how artifacts were laid down.
        for match in sorted(root.glob("**/llvm/bin/clang-tidy")):
            if os.access(match, os.X_OK):
                return match

    found = shutil.which("clang-tidy")
    if found:
        return Path(found)

    raise FileNotFoundError(
        "Could not locate clang-tidy. Pass --clang-tidy, or ensure the compiler "
        "artifacts were fetched, or install clang-tidy on PATH."
    )


def load_entries(db_path: Path, source_dir: Path) -> list[dict]:
    """Loads the compile database and normalizes each entry's file path."""
    with open(db_path, "rb") as f:
        raw = json.load(f)

    entries = []
    seen: set[str] = set()
    for entry in raw:
        file_field = entry.get("file")
        if not file_field:
            continue
        # Entries may carry absolute or directory-relative paths.
        path = Path(file_field)
        if not path.is_absolute():
            path = Path(entry.get("directory", "")) / path
        try:
            resolved = path.resolve()
        except OSError:
            continue

        # Deduplicate: a header-only or multi-target source can appear repeatedly.
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)

        try:
            rel = resolved.relative_to(source_dir)
        except ValueError:
            # Outside the source tree (generated into the build dir). Keep the
            # absolute path so filters can still match on it if desired.
            rel = resolved

        entries.append({"abs": resolved, "rel": str(rel).replace(os.sep, "/")})

    return entries


def filter_entries(
    entries: list[dict], include_regex: str | None, exclude_regex: str | None
) -> list[dict]:
    include = re.compile(include_regex) if include_regex else None
    exclude = re.compile(exclude_regex) if exclude_regex else None

    kept = []
    for entry in entries:
        rel = entry["rel"]
        if include and not include.search(rel):
            continue
        if exclude and exclude.search(rel):
            continue
        if not entry["abs"].is_file():
            # Generated sources may not survive a configure-only build.
            continue
        kept.append(entry)
    return kept


def run_one(
    clang_tidy: Path, db_dir: Path, entry: dict, extra_args: list[str]
) -> tuple[dict, int, str]:
    cmd = [str(clang_tidy), "-p", str(db_dir), *extra_args, str(entry["abs"])]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=600,
        )
        return entry, proc.returncode, proc.stdout
    except subprocess.TimeoutExpired:
        return entry, 1, f"clang-tidy timed out after 600s on {entry['rel']}\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compile-commands",
        type=Path,
        required=True,
        help="Path to the merged compile_commands.json",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("."),
        help="Repository root, used to relativize paths for filtering",
    )
    parser.add_argument(
        "--clang-tidy",
        type=str,
        default=None,
        help="Explicit path to clang-tidy. Auto-discovered when omitted.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("build"),
        help="Directory of fetched artifacts, searched for a clang-tidy binary",
    )
    parser.add_argument(
        "--include-regex",
        type=str,
        default=None,
        help="Only lint files whose repo-relative path matches this regex",
    )
    parser.add_argument(
        "--exclude-regex",
        type=str,
        default=r"(^|/)(third-party|third_party)/",
        help="Skip files whose repo-relative path matches this regex",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="Parallel clang-tidy processes (default: CPU count)",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Lint at most this many files. 0 means no limit. Useful for smoke tests.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the full clang-tidy output to this file",
    )
    parser.add_argument(
        "--no-fail-on-findings",
        action="store_true",
        help="Always exit 0, even when clang-tidy reports findings",
    )
    parser.add_argument(
        "--clang-tidy-arg",
        action="append",
        default=[],
        dest="clang_tidy_args",
        help="Extra argument forwarded to clang-tidy. Repeatable.",
    )
    args = parser.parse_args(argv)

    source_dir = args.source_dir.resolve()

    if not args.compile_commands.is_file():
        log(f"ERROR: compile database not found: {args.compile_commands}")
        log(
            "The configure step must run with CMAKE_EXPORT_COMPILE_COMMANDS=ON "
            "and the therock_merged_compile_commands target must have been built."
        )
        return 2

    clang_tidy = find_clang_tidy(args.clang_tidy, [args.artifacts_dir.resolve()])
    version = subprocess.run(
        [str(clang_tidy), "--version"], capture_output=True, text=True
    ).stdout.strip()
    log(f"Using clang-tidy: {clang_tidy}")
    log(version)

    entries = load_entries(args.compile_commands, source_dir)
    log(f"Compile database contains {len(entries)} unique source files")

    selected = filter_entries(entries, args.include_regex, args.exclude_regex)
    log(f"{len(selected)} files selected after filtering")

    if args.max_files and len(selected) > args.max_files:
        selected = selected[: args.max_files]
        log(f"Truncated to {len(selected)} files by --max-files")

    if not selected:
        log("No files to analyze. Check --include-regex against the database.")
        return 0

    # clang-tidy's -p wants a directory holding a file literally named
    # compile_commands.json, but our merged database is named differently.
    with tempfile.TemporaryDirectory() as tmp:
        db_dir = Path(tmp)
        shutil.copyfile(args.compile_commands, db_dir / "compile_commands.json")

        jobs = args.jobs or os.cpu_count() or 4
        log(f"Running clang-tidy with {jobs} parallel jobs")

        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = [
                pool.submit(run_one, clang_tidy, db_dir, entry, args.clang_tidy_args)
                for entry in selected
            ]
            for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                entry, rc, output = future.result()
                results.append((entry, rc, output))
                if i % 50 == 0 or i == len(futures):
                    log(f"  progress: {i}/{len(futures)}")

    # clang-tidy returns non-zero for findings and for hard errors alike, so key
    # off whether it actually printed diagnostics.
    diagnostic_re = re.compile(r": (warning|error): ")
    files_with_findings = []
    report_lines = []
    for entry, rc, output in sorted(results, key=lambda r: r[0]["rel"]):
        if not output.strip():
            continue
        if diagnostic_re.search(output):
            files_with_findings.append(entry["rel"])
        report_lines.append(f"===== {entry['rel']} (exit {rc}) =====")
        report_lines.append(output.rstrip())

    report = "\n".join(report_lines)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        log(f"Wrote report to {args.output}")

    if report:
        print(report)

    log("")
    log(f"Analyzed {len(selected)} files")
    log(f"Files with findings: {len(files_with_findings)}")

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write("## clang-tidy\n\n")
            f.write(f"- clang-tidy: `{clang_tidy}`\n")
            f.write(f"- Files analyzed: **{len(selected)}**\n")
            f.write(f"- Files with findings: **{len(files_with_findings)}**\n")
            if files_with_findings:
                shown = files_with_findings[:50]
                f.write("\n<details><summary>Files with findings</summary>\n\n")
                for name in shown:
                    f.write(f"- `{name}`\n")
                if len(files_with_findings) > len(shown):
                    f.write(f"- ... and {len(files_with_findings) - len(shown)} more\n")
                f.write("\n</details>\n")

    if files_with_findings and not args.no_fail_on_findings:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
