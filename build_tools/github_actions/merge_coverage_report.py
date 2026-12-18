# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Turns the profraw files produced by a coverage test run into an lcov report.

Instrumented binaries emit one `.profraw` per process, so a sharded test job
produces many of them spread across downloaded artifact directories. This
merges them into a single `.profdata` index and exports lcov for the
instrumented objects.

Two renderings come out of the same index:
1. lcov (`--lcov-output`), which is what Codecov consumes.
2. A per-file text table (`--summary-output`, optional), for when the question
   is just "what is the number".

Pass --artifact-only when the sources at the paths embedded in the binaries
are not available. This disables LCOV exclusion-marker scanning on llvm-cov
versions that support it. Source-backed runs retain llvm-cov's defaults.

The script fails instead of writing a report that would hide missing coverage:
1. An object glob matches nothing, so that binary is missing from the install.
2. A matched object has no coverage mapping. llvm-cov would leave it out of
   the report without an error.
3. The report covers no lines, because the profiles hold no counts for the
   objects.

Preconditions:
1. The instrumented build is installed at `--rocm-dir`, for example with
   `build_tools/install_rocm_from_artifacts.py --output-dir build`.
2. The tests ran with `LLVM_PROFILE_FILE` set, so that each process wrote its
   own profile into one directory:
       export LLVM_PROFILE_FILE="$PWD/coverage-report/profraw/%p-%m.profraw"

Typical usage:
    python build_tools/github_actions/merge_coverage_report.py \\
        --profraw-dir coverage-report/profraw \\
        --rocm-dir build \\
        --object-globs "lib/libhiprand.so*" \\
        --summary-output coverage-report/coverage_summary.txt

Outputs, for the command above:
    coverage-report/coverage.profdata     merged profile index
    coverage-report/coverage.info         lcov report
    coverage-report/coverage_summary.txt  per-file text table
The first two paths are the defaults of --profdata-output and --lcov-output.

The `llvm-profdata` and `llvm-cov` binaries must come from the same compiler
that built the instrumented objects; a version mismatch produces an
unhelpfully generic "malformed instrumentation profile data" error. Both live
under `lib/llvm/bin` of an installed ROCm distribution.
"""

import argparse
import logging
import shlex
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")

EXCLUSION_MARKERS_OPTION = "--respect-coverage-exclusion-markers"
COVERAGE_MAPPING_SECTION = "__llvm_covmap"


def run_command(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    logging.info(f"++ Exec: {shlex.join(command)}")
    return subprocess.run(command, check=True, **kwargs)


def artifact_only_options(llvm_cov: Path, subcommand: str) -> list[str]:
    """Disable source reads for exclusion markers when the tool supports it."""
    help_output = run_command(
        [str(llvm_cov), subcommand, "--help"], capture_output=True, text=True
    )
    if EXCLUSION_MARKERS_OPTION in help_output.stdout:
        return [f"{EXCLUSION_MARKERS_OPTION}=false"]
    # Older versions do not scan sources for exclusion markers.
    return []


def find_profraw_files(profraw_dir: Path) -> list[Path]:
    return sorted(profraw_dir.rglob("*.profraw"))


def resolve_objects(rocm_dir: Path, object_globs: list[str]) -> list[Path]:
    """Expands the per-project object globs into concrete instrumented files.

    Globs typically match a versioned family of symlinks (libfoo.so,
    libfoo.so.1, ...) that all resolve to one file, so results are deduplicated
    by real path to avoid handing llvm-cov the same object several times.

    Raises ValueError for a glob that matches nothing, so a missing binary
    can't drop out of the report unnoticed.
    """
    objects: dict[Path, Path] = {}
    for pattern in object_globs:
        matches = sorted(rocm_dir.glob(pattern))
        if not matches:
            raise ValueError(
                f"No files matched object glob '{pattern}' under '{rocm_dir}'"
            )
        for match in matches:
            if match.is_dir():
                continue
            objects.setdefault(match.resolve(), match)
    return sorted(objects.values())


def find_uninstrumented(llvm_readelf: Path, objects: list[Path]) -> list[Path]:
    """Returns the objects that were built without coverage mapping.

    llvm-cov leaves such an object out of a multi-object report without an
    error, and fails with a generic message when it is the only object.
    """
    uninstrumented = []
    for obj in objects:
        sections = run_command(
            [str(llvm_readelf), "--section-headers", str(obj)],
            capture_output=True,
            text=True,
        ).stdout
        if COVERAGE_MAPPING_SECTION not in sections:
            uninstrumented.append(obj)
    return uninstrumented


def merge_profraw(llvm_profdata: Path, profraw_files: list[Path], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(llvm_profdata),
        "merge",
        "-sparse",
        "-o",
        str(output),
        *[str(f) for f in profraw_files],
    ]
    logging.info(f"Merging {len(profraw_files)} profraw file(s) into '{output}'")
    run_command(command)


def build_cov_command(
    llvm_cov: Path,
    subcommand: str,
    profdata: Path,
    objects: list[Path],
) -> list[str]:
    """Assembles the part of an llvm-cov command line both outputs share."""
    # llvm-cov takes the first object positionally and the rest via -object.
    command = [str(llvm_cov), subcommand, str(objects[0])]
    for obj in objects[1:]:
        command.extend(["-object", str(obj)])
    command.append(f"-instr-profile={profdata}")
    return command


def export_lcov(
    llvm_cov: Path,
    profdata: Path,
    objects: list[Path],
    output: Path,
    *,
    artifact_only: bool = False,
) -> None:
    command = build_cov_command(llvm_cov, "export", profdata, objects)
    command.append("--format=lcov")
    if artifact_only:
        command.extend(artifact_only_options(llvm_cov, "export"))

    output.parent.mkdir(parents=True, exist_ok=True)
    logging.info(f"Exporting lcov for {len(objects)} object(s) to '{output}'")
    with open(output, "w") as lcov_file:
        run_command(command, stdout=lcov_file)


def count_covered_lines(lcov: Path) -> tuple[int, int]:
    """Returns the number of source files and of covered lines in lcov."""
    files = covered = 0
    with open(lcov) as lcov_file:
        for line in lcov_file:
            if line.startswith("SF:"):
                files += 1
            elif line.startswith("LH:"):
                covered += int(line[3:])
    return files, covered


def write_summary(
    llvm_cov: Path,
    profdata: Path,
    objects: list[Path],
    output: Path,
    *,
    artifact_only: bool = False,
) -> None:
    """Writes the per-file coverage table, and echoes the totals to the log."""
    command = build_cov_command(llvm_cov, "report", profdata, objects)

    if artifact_only:
        command.extend(artifact_only_options(llvm_cov, "report"))

    output.parent.mkdir(parents=True, exist_ok=True)
    logging.info(f"Writing coverage summary to '{output}'")
    result = run_command(command, capture_output=True, text=True)
    output.write_text(result.stdout)

    for line in result.stdout.splitlines():
        if line.startswith("TOTAL"):
            logging.info(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--profraw-dir",
        type=Path,
        required=True,
        help="Directory searched recursively for .profraw files",
    )
    parser.add_argument(
        "--rocm-dir",
        type=Path,
        required=True,
        help="Directory holding the installed ROCm artifacts under test",
    )
    parser.add_argument(
        "--object-globs",
        type=str,
        required=True,
        help="Comma-separated globs, relative to --rocm-dir, matching the "
        "instrumented binaries to report on (e.g. 'lib/libhiprand.so*')",
    )
    parser.add_argument(
        "--llvm-bin-dir",
        type=Path,
        default=None,
        help="Directory holding llvm-profdata, llvm-cov and llvm-readelf "
        "(default: <rocm-dir>/lib/llvm/bin)",
    )
    parser.add_argument(
        "--profdata-output",
        type=Path,
        default=Path("coverage-report/coverage.profdata"),
        help="Path for the merged profdata index",
    )
    parser.add_argument(
        "--lcov-output",
        type=Path,
        default=Path("coverage-report/coverage.info"),
        help="Path for the generated lcov report",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="Path for the plain text per-file coverage table",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Exit successfully when no profraw files were collected",
    )
    parser.add_argument(
        "--artifact-only",
        action="store_true",
        help="Generate reports without scanning mapped sources for exclusion markers",
    )
    args = parser.parse_args(argv)

    profraw_files = find_profraw_files(args.profraw_dir)
    if not profraw_files:
        message = f"No .profraw files found under '{args.profraw_dir}'"
        if args.allow_empty:
            logging.warning(f"{message}, skipping report generation")
            return 0
        logging.error(
            f"{message}. The tests either never ran or the instrumented libraries "
            "were not the ones loaded at runtime."
        )
        return 1

    llvm_bin_dir = args.llvm_bin_dir or (args.rocm_dir / "lib" / "llvm" / "bin")
    llvm_profdata = llvm_bin_dir / "llvm-profdata"
    llvm_cov = llvm_bin_dir / "llvm-cov"
    llvm_readelf = llvm_bin_dir / "llvm-readelf"

    object_globs = [g.strip() for g in args.object_globs.split(",") if g.strip()]
    try:
        objects = resolve_objects(args.rocm_dir, object_globs)
    except ValueError as e:
        logging.error(e)
        return 1
    if not objects:
        logging.error(
            f"None of the object globs ({', '.join(object_globs)}) matched "
            f"anything under '{args.rocm_dir}'"
        )
        return 1

    uninstrumented = find_uninstrumented(llvm_readelf, objects)
    if uninstrumented:
        logging.error(
            f"Built without coverage: {', '.join(map(str, uninstrumented))}. "
            "Check that the project reads <PROJECT>_ENABLE_COVERAGE and that "
            "object_globs match its instrumented binaries."
        )
        return 1

    merge_profraw(llvm_profdata, profraw_files, args.profdata_output)
    export_lcov(
        llvm_cov,
        args.profdata_output,
        objects,
        args.lcov_output,
        artifact_only=args.artifact_only,
    )
    files, covered_lines = count_covered_lines(args.lcov_output)
    if not covered_lines:
        logging.error(
            f"'{args.lcov_output}' covers no lines in {files} source file(s). "
            "The profiles hold no counts for these objects: the tests loaded "
            "other copies of them, or never called into them."
        )
        return 1
    logging.info(f"Wrote coverage report to '{args.lcov_output}'")

    if args.summary_output:
        write_summary(
            llvm_cov,
            args.profdata_output,
            objects,
            args.summary_output,
            artifact_only=args.artifact_only,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
