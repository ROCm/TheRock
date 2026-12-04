#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Check whether a shared library's dynamic symbols carry a symbol version.

    check_symbol_versions.py --unversioned LIB SYMBOL...
    check_symbol_versions.py --versioned LIB SYMBOL...

The lttng-ust LD_PRELOAD helpers must define their libc replacements
unversioned: an application's reference such as fork@GLIBC_2.2.5 binds only to
a definition with that version or none, so an AMDROCM_SYSDEPS_1.0 definition is
never called. The libraries applications link against keep their version.
"""

import argparse
import sys

from elftools.elf.elffile import ELFFile
from elftools.elf.gnuversions import GNUVerDefSection, GNUVerSymSection


def defined_versions(path):
    """{symbol: version name or None} for the symbols the library defines."""
    with open(path, "rb") as f:
        elf = ELFFile(f)
        dynsym = elf.get_section_by_name(".dynsym")
        versym = None
        names = {}
        for section in elf.iter_sections():
            if isinstance(section, GNUVerSymSection):
                versym = section
            elif isinstance(section, GNUVerDefSection):
                for verdef, aux in section.iter_versions():
                    names[verdef["vd_ndx"]] = next(aux).name
        result = {}
        for index, symbol in enumerate(dynsym.iter_symbols()):
            if symbol["st_shndx"] == "SHN_UNDEF" or not symbol.name:
                continue
            version = None
            if versym is not None:
                ndx = versym.get_symbol(index)["ndx"]
                if isinstance(ndx, int):
                    # Bit 15 marks a hidden (non-default) version.
                    version = names.get(ndx & 0x7FFF)
            result[symbol.name] = version
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--unversioned", action="store_true")
    mode.add_argument("--versioned", action="store_true")
    parser.add_argument("library")
    parser.add_argument("symbols", nargs="+")
    args = parser.parse_args()

    versions = defined_versions(args.library)
    failures = []
    for name in args.symbols:
        if name not in versions:
            failures.append(f"{name}: not defined")
        elif args.unversioned and versions[name] is not None:
            failures.append(f"{name}: versioned {versions[name]}, expected none")
        elif args.versioned and versions[name] is None:
            failures.append(f"{name}: unversioned, expected a version")
    for failure in failures:
        print(f"{args.library}: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
