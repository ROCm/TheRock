#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check the rocddi runtime option against a generated TheRock Ninja build."""

import argparse
import re
import subprocess
from pathlib import Path

_RUNTIME_TARGET = "rocm-runtimes+build"


def ninja_output(build_dir: Path, *arguments: str) -> str:
    return subprocess.check_output(
        ["ninja", "-C", str(build_dir), "-t", *arguments], text=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--expect", choices=("on", "off"), required=True)
    args = parser.parse_args()

    cache_entry = f"THEROCK_ENABLE_ROCDDI_RUNTIMES:BOOL={args.expect.upper()}"
    if cache_entry not in (args.build_dir / "CMakeCache.txt").read_text().splitlines():
        raise SystemExit(f"{args.build_dir}: expected {cache_entry}")

    targets = {
        line.partition(": ")[0]
        for line in ninja_output(args.build_dir, "targets", "all").splitlines()
    }
    enabled = args.expect == "on"
    if (_RUNTIME_TARGET in targets) != enabled:
        expected = "present" if enabled else "absent"
        raise SystemExit(
            f"{args.build_dir}: expected {_RUNTIME_TARGET} to be {expected}"
        )

    if enabled:
        # Implicitly enabled features need not update the CMake cache.
        missing = {"rocm-cmake+dist", "amd-llvm+dist"} - targets
        if missing:
            raise SystemExit(
                f"Missing runtime prerequisites: {', '.join(sorted(missing))}"
            )

        graph = ninja_output(args.build_dir, "graph", "all", "dist")
        if re.search(r'label="(?:core/)?rocm-runtimes[+/"]', graph):
            raise SystemExit("rocm-runtimes is reachable from all or dist")

    print(f"{args.build_dir}: rocddi runtime option is {args.expect} as expected.")


if __name__ == "__main__":
    main()
