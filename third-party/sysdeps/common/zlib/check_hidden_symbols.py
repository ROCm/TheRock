#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Check that a bundled library is linked into the sysdeps only as a hidden copy.

    check_hidden_symbols.py LIB_DIR... --library NAME --symbols SYMBOL...

On Linux TheRock builds zlib as a static archive with hidden symbols, so each
library that uses it links a private copy. A shared librocm_sysdeps_z that
exported gzgets under a default symbol version captured the unversioned gzgets
references of system libraries, while their versioned gzopen64@ZLIB_1.2.3.3
references still went to the system zlib, and one gzFile was used by two zlib
builds (#10488).

The checked symbols are every global symbol that lib<NAME>.a or
librocm_sysdeps_<NAME>.a defines, plus the SYMBOLs, which must be among them.
Across all LIB_DIRs, the check fails if:

- an ELF file needs lib<NAME>.so* or librocm_sysdeps_<NAME>.so*,
- an ELF file exports or imports a checked symbol in its dynamic symbol table,
- a static archive defines a checked symbol without hidden visibility, or
- no static archive defines a checked symbol with hidden visibility.
"""

import argparse
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

# A symbol line of `readelf -sW`: Num: Value Size Type Bind Vis Ndx Name.
SYMBOL_LINE = re.compile(
    r"^\s*\d+:\s+\S+\s+\S+\s+\S+\s+(?P<bind>\S+)\s+(?P<vis>\S+)\s+"
    r"(?:\[[^\]]*\]\s+)?(?P<ndx>\S+)\s+(?P<name>\S+)"
)
# The member header of `readelf -sW` on an archive: File: lib.a(member.o).
FILE_LINE = re.compile(r"^File: (?P<file>.+)$")
NEEDED_LINE = re.compile(r"\(NEEDED\)\s+Shared library: \[(?P<name>[^\]]+)\]")


class Symbol(NamedTuple):
    """A global or weak symbol of `readelf -s` output."""

    member: str  # The archive member, or "" for an ELF file.
    visibility: str  # DEFAULT, PROTECTED, HIDDEN or INTERNAL.
    ndx: str  # Section index; UND for an undefined symbol.
    name: str  # Without the symbol version.


def readelf(tool: str, path: Path, *args: str) -> str:
    try:
        return subprocess.run(
            [tool, "-W", *args, str(path)], check=True, capture_output=True, text=True
        ).stdout
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"readelf failed on {path}: {e.stderr}") from e


def global_symbols(output: str) -> Iterator[Symbol]:
    member = ""
    for line in output.splitlines():
        if match := FILE_LINE.match(line):
            member = match["file"]
        elif match := SYMBOL_LINE.match(line):
            if match["bind"] in ("GLOBAL", "WEAK", "UNIQUE"):
                # Dynamic symbols carry their version: gzgets@ZLIB_1.2.0.
                name = match["name"].split("@")[0]
                yield Symbol(member, match["vis"], match["ndx"], name)


def check(
    tool: str, lib_dirs: list[Path], library: str, required: list[str]
) -> tuple[set[str], list[str]]:
    """The checked symbols, and a failure message for every way one of them is
    visible outside the library that links it."""
    ar_magic = b"!<arch>\n"
    failures = []
    elf_files = []
    archives = {}
    for lib_dir in lib_dirs:
        if not lib_dir.is_dir():
            failures.append(f"{lib_dir}: not a directory")
            continue
        for path in sorted(lib_dir.iterdir()):
            if path.is_symlink() or not path.is_file():
                continue
            with path.open("rb") as f:
                magic = f.read(len(ar_magic))
            if magic.startswith(b"\x7fELF"):
                elf_files.append(path)
            elif magic == ar_magic:
                archives[path] = list(global_symbols(readelf(tool, path, "-s")))

    library_archives = (f"lib{library}.a", f"librocm_sysdeps_{library}.a")
    wanted = set(required)
    for path, symbols in archives.items():
        if path.name in library_archives:
            wanted.update(s.name for s in symbols if s.ndx != "UND")

    hidden = set()
    for symbols in archives.values():
        for s in symbols:
            if s.name not in wanted or s.ndx == "UND":
                continue
            if s.visibility in ("HIDDEN", "INTERNAL"):
                hidden.add(s.name)
            else:
                failures.append(
                    f"{s.member}: defines {s.name} with {s.visibility} visibility"
                )

    needed_prefixes = (f"lib{library}.so", f"librocm_sysdeps_{library}.so")
    for path in elf_files:
        for match in NEEDED_LINE.finditer(readelf(tool, path, "-d")):
            if match["name"].startswith(needed_prefixes):
                failures.append(f"{path}: needs {match['name']}")
        for s in global_symbols(readelf(tool, path, "--dyn-syms")):
            if s.name in wanted:
                action = "imports" if s.ndx == "UND" else "exports"
                failures.append(f"{path}: {action} {s.name}")

    for name in sorted(wanted - hidden):
        failures.append(f"{name}: not defined hidden in any static archive")
    return wanted, failures


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("lib_dirs", nargs="+", type=Path, help="Library directories")
    parser.add_argument("--library", required=True, help="Library name, such as z")
    parser.add_argument(
        "--symbols",
        nargs="+",
        required=True,
        help="Symbols that must be checked, at least",
    )
    parser.add_argument("--readelf", default="readelf", help="readelf to use")
    args = parser.parse_args(argv)

    wanted, failures = check(args.readelf, args.lib_dirs, args.library, args.symbols)
    for failure in failures:
        print(failure, file=sys.stderr)
    if not failures:
        print(
            f"{len(wanted)} {args.library} symbols hidden, none exported, "
            f"imported or loaded in {len(args.lib_dirs)} directories"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
