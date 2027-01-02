# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Turns the profraw files produced by a coverage test run into an lcov report.

Every process that loads an instrumented library writes a `.profraw` file when
it exits (that is how LLVM source-based coverage works), so a test run
produces many of them spread across downloaded artifact directories. This
merges them into a single `.profdata` index and exports lcov for the
instrumented objects.

Three renderings come out of the same index:
1. lcov (`--lcov-output`), which is what Codecov consumes.
2. A per-file text table (`--summary-output`, optional), for when the question
   is just "what is the number".
3. A browsable HTML tree (`--html-output`, optional), the annotated
   line-by-line view.
Only the HTML report reads the source files; the other two report from the
coverage mappings alone.

Pass --artifact-only when the sources at the paths embedded in the binaries
are not available. This disables LCOV exclusion-marker scanning on llvm-cov
versions that support it. Source-backed runs retain llvm-cov's defaults.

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

A report that measured nothing fails rather than publishing 0%. Most ways the
pipeline can break upstream of here still leave profraw files behind: an
uninstrumented library writes profiles with no counters, and a process that
crashes before its exit handler writes empty ones.
"""

import argparse
import logging
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")

EXCLUSION_MARKERS_OPTION = "--respect-coverage-exclusion-markers"
EXECUTABLE_SUFFIX = ".exe" if sys.platform == "win32" else ""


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


def find_llvm_tool(llvm_bin_dir: Path, tool_name: str) -> Path:
    """Locates an LLVM tool, preferring the ROCm distribution's own copy."""
    candidate = llvm_bin_dir / f"{tool_name}{EXECUTABLE_SUFFIX}"
    if candidate.is_file():
        return candidate

    fallback = shutil.which(tool_name)
    if fallback:
        logging.warning(
            f"{tool_name} not found in '{llvm_bin_dir}', falling back to "
            f"'{fallback}'. A version mismatch with the compiler that produced "
            "the profiles may cause failures."
        )
        return Path(fallback)

    raise FileNotFoundError(
        f"Could not find '{tool_name}' in '{llvm_bin_dir}' or on PATH."
    )


def find_profraw_files(profraw_dir: Path) -> list[Path]:
    return sorted(profraw_dir.rglob("*.profraw"))


def resolve_objects(rocm_dir: Path, object_globs: list[str]) -> list[Path]:
    """Expands the per-project object globs into concrete instrumented files.

    Globs typically match a versioned family of symlinks (libfoo.so,
    libfoo.so.1, ...) that all resolve to one file, so results are deduplicated
    by real path to avoid handing llvm-cov the same object several times.

    A glob starting with '!' takes its matches back out. Header-only projects
    report against their test binaries, and those can share a directory with
    a sibling project's (rocPRIM's bin/test_* also matches hipCUB's tests).
    """
    excluded = {
        match
        for pattern in object_globs
        if pattern.startswith("!")
        for match in rocm_dir.glob(pattern[1:])
    }
    objects: dict[Path, Path] = {}
    for pattern in object_globs:
        if pattern.startswith("!"):
            continue
        matches = sorted(m for m in rocm_dir.glob(pattern) if m not in excluded)
        if not matches:
            logging.warning(
                f"No files matched object glob '{pattern}' under '{rocm_dir}'"
            )
        for match in matches:
            if match.is_dir():
                continue
            objects.setdefault(match.resolve(), match)
    return sorted(objects.values())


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


def count_profiled_functions(llvm_profdata: Path, profdata: Path) -> int | None:
    """Returns how many functions the merged profile holds counters for.

    None if llvm-profdata's summary has no such line, so an unexpected format
    skips the check rather than failing a good report.
    """
    result = run_command(
        [str(llvm_profdata), "show", str(profdata)],
        capture_output=True,
        text=True,
    )
    match = re.search(r"^Total functions: (\d+)$", result.stdout, re.MULTILINE)
    return int(match.group(1)) if match else None


def strip_lcov_prefix(lcov: Path, prefix: str) -> None:
    """Rewrites the lcov's SF: paths to drop a build-time prefix.

    llvm-cov records absolute paths from the build container, but Codecov
    matches a report against the repository tree and needs repo-relative paths.
    Its -path-equivalence can't map a prefix to an empty string (it rejects a
    missing 'to'), so the leading repo root is stripped here instead.
    """
    lines = lcov.read_text().splitlines(keepends=True)
    rewritten = []
    for line in lines:
        if line.startswith("SF:") and line[3:].startswith(prefix):
            line = "SF:" + line[3 + len(prefix) :]
        rewritten.append(line)
    lcov.write_text("".join(rewritten))


def count_lcov_lines(lcov: Path) -> tuple[int, int]:
    """Returns (lines found, lines hit) summed over every file in an lcov report."""
    found = hit = 0
    with open(lcov) as lcov_file:
        for line in lcov_file:
            if line.startswith("LF:"):
                found += int(line[3:])
            elif line.startswith("LH:"):
                hit += int(line[3:])
    return found, hit


def build_cov_command(
    llvm_cov: Path,
    subcommand: str,
    profdata: Path,
    objects: list[Path],
    path_equivalence: str | None = None,
) -> list[str]:
    """Assembles the part of an llvm-cov command line all outputs share."""
    # llvm-cov takes the first object positionally and the rest via -object.
    command = [str(llvm_cov), subcommand, str(objects[0])]
    for obj in objects[1:]:
        command.extend(["-object", str(obj)])
    command.append(f"-instr-profile={profdata}")
    if path_equivalence:
        command.append(f"-path-equivalence={path_equivalence}")
    return command


def export_lcov(
    llvm_cov: Path,
    profdata: Path,
    objects: list[Path],
    output: Path,
    path_equivalence: str | None = None,
    ignore_filename_regex: str | None = None,
    *,
    artifact_only: bool = False,
) -> None:
    command = build_cov_command(llvm_cov, "export", profdata, objects, path_equivalence)
    command.append("--format=lcov")
    if ignore_filename_regex:
        command.append(f"-ignore-filename-regex={ignore_filename_regex}")
    if artifact_only:
        command.extend(artifact_only_options(llvm_cov, "export"))

    output.parent.mkdir(parents=True, exist_ok=True)
    logging.info(f"Exporting lcov for {len(objects)} object(s) to '{output}'")
    with open(output, "w") as lcov_file:
        run_command(command, stdout=lcov_file)


def write_summary(
    llvm_cov: Path,
    profdata: Path,
    objects: list[Path],
    output: Path,
    path_equivalence: str | None = None,
    *,
    artifact_only: bool = False,
) -> None:
    """Writes the per-file coverage table, and echoes the totals to the log.

    This reads nothing but the coverage mappings, so it is complete even when
    the sources are not on the machine.
    """
    command = build_cov_command(llvm_cov, "report", profdata, objects, path_equivalence)

    if artifact_only:
        command.extend(artifact_only_options(llvm_cov, "report"))

    output.parent.mkdir(parents=True, exist_ok=True)
    logging.info(f"Writing coverage summary to '{output}'")
    result = run_command(command, capture_output=True, text=True)
    output.write_text(result.stdout)

    for line in result.stdout.splitlines():
        if line.startswith("TOTAL"):
            logging.info(line)


def write_html(
    llvm_cov: Path,
    profdata: Path,
    objects: list[Path],
    output_dir: Path,
    path_equivalence: str | None = None,
    project_title: str | None = None,
    ignore_filename_regex: str | None = None,
) -> None:
    """Renders the browsable report into output_dir, entry point index.html.

    Unlike the other two this opens the source files, so anything not on the
    machine is reported by llvm-cov as uncovered rather than annotated. Files
    generated into the build tree are never in a source checkout, so a few
    misses here are expected; ignore_filename_regex drops them from this view so
    they don't log an error per file. They stay in the text summary, which
    counts the mappings without opening the sources.

    Each file is shown once, its counts summed over every template
    instantiation as in the lcov. llvm-cov's default also repeats a header's
    source for each instantiation, which made rocWMMA's report 3.3GB with
    single pages near 1GB. Without those views no function name is printed,
    so the report skips demangling, which llvm-cov does for every name up
    front and which cost rocWMMA 3GB of the 16GB a hosted runner has.
    """
    command = build_cov_command(llvm_cov, "show", profdata, objects, path_equivalence)
    command.extend(
        [
            "--format=html",
            f"-output-dir={output_dir}",
            "-show-instantiations=false",
            # Every file rendered in parallel holds its own coverage on top of
            # the mappings of all the objects, which are most of the memory.
            "-num-threads=1",
        ]
    )
    if project_title:
        command.append(f"--project-title={project_title}")
    if ignore_filename_regex:
        command.append(f"-ignore-filename-regex={ignore_filename_regex}")

    output_dir.mkdir(parents=True, exist_ok=True)
    logging.info(f"Writing HTML report to '{output_dir / 'index.html'}'")
    run_command(command)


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
        "instrumented binaries to report on (e.g. 'lib/libhiprand.so*'). A "
        "glob starting with '!' excludes its matches",
    )
    parser.add_argument(
        "--llvm-bin-dir",
        type=Path,
        default=None,
        help="Directory holding llvm-profdata and llvm-cov "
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
        help="Path for the plain text per-file coverage table. Needs no "
        "sources, so it is complete wherever it runs",
    )
    parser.add_argument(
        "--html-output",
        type=Path,
        default=None,
        help="Directory for the browsable HTML report, entry point "
        "index.html. Renders source, so the sources must be present and "
        "--path-equivalence set if they moved since the build",
    )
    parser.add_argument(
        "--path-equivalence",
        type=str,
        default=None,
        help="'<from>,<to>' remapping for source paths recorded at build "
        "time, e.g. '/__w/TheRock/TheRock,${GITHUB_WORKSPACE}'. Used by the "
        "HTML and text renderings, which need to reach the sources on disk",
    )
    parser.add_argument(
        "--lcov-strip-prefix",
        type=str,
        default=None,
        help="Prefix to drop from every SF: path in the lcov export so the "
        "emitted paths are repo-relative and Codecov can match them against "
        "the repository tree, e.g. "
        "'/__w/rocm-libraries/rocm-libraries/rocm-libraries/'. llvm-cov's "
        "-path-equivalence can't map a prefix to an empty string, so the strip "
        "is a post-process step on the lcov instead",
    )
    parser.add_argument(
        "--project-title",
        type=str,
        default=None,
        help="Heading for the HTML report's index page",
    )
    parser.add_argument(
        "--ignore-filename-regex",
        type=str,
        default=None,
        help="Regex of source paths to drop from the lcov export and the HTML "
        "report, e.g. '.*/build/.*' to skip build-tree generated files that "
        "aren't on the report machine and that Codecov can't map to the "
        "repository. The text summary still counts them",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Exit successfully when no profraw files were collected, or "
        "none of them hold any counters",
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
    llvm_profdata = find_llvm_tool(llvm_bin_dir, "llvm-profdata")
    llvm_cov = find_llvm_tool(llvm_bin_dir, "llvm-cov")

    object_globs = [g.strip() for g in args.object_globs.split(",") if g.strip()]
    objects = resolve_objects(args.rocm_dir, object_globs)
    if not objects:
        logging.error(
            f"None of the object globs ({', '.join(object_globs)}) matched "
            f"anything under '{args.rocm_dir}'"
        )
        return 1

    merge_profraw(llvm_profdata, profraw_files, args.profdata_output)
    if count_profiled_functions(llvm_profdata, args.profdata_output) == 0:
        message = f"None of the {len(profraw_files)} profraw file(s) hold any counters"
        if args.allow_empty:
            logging.warning(f"{message}, skipping report generation")
            return 0
        logging.error(
            f"{message}. The processes that wrote them loaded no instrumented "
            "code: either the coverage flags never reached the compiler, or "
            "every process died before writing its profile."
        )
        return 1

    try:
        # The lcov keeps the build-time paths; --lcov-strip-prefix makes them
        # repo-relative afterwards, so no --path-equivalence here.
        export_lcov(
            llvm_cov,
            args.profdata_output,
            objects,
            args.lcov_output,
            ignore_filename_regex=args.ignore_filename_regex,
            artifact_only=args.artifact_only,
        )
    except subprocess.CalledProcessError:
        logging.error(
            f"llvm-cov could not export the {len(objects)} object(s). If it "
            "found no coverage data, they carry no coverage mapping: the "
            "project's coverage option did not take effect in its build."
        )
        return 1
    if args.lcov_strip_prefix:
        strip_lcov_prefix(args.lcov_output, args.lcov_strip_prefix)
    logging.info(f"Wrote coverage report to '{args.lcov_output}'")
    lines_found, lines_hit = count_lcov_lines(args.lcov_output)

    if args.summary_output:
        write_summary(
            llvm_cov,
            args.profdata_output,
            objects,
            args.summary_output,
            args.path_equivalence,
            artifact_only=args.artifact_only,
        )

    if args.html_output:
        write_html(
            llvm_cov,
            args.profdata_output,
            objects,
            args.html_output,
            args.path_equivalence,
            args.project_title,
            args.ignore_filename_regex,
        )

    # Checked after the other renderings so the report still shows what was
    # measured.
    if lines_found and not lines_hit:
        logging.error(
            f"None of the {lines_found} instrumented line(s) in the reported "
            "objects ran. The counters came from other binaries: the tests "
            "loaded a different copy of the project, or never reached it."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
