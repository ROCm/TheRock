#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

r"""Build, check and upload the amd-repo-setup package for several OS profiles.

Runs the per-package scripts once per OS profile, in `<out-dir>/<os_profile>/`:
`build` runs the builder then the inspector, and `upload` runs the uploader.
Options this script does not know are passed on to the builder or uploader.
A failing profile is reported and the rest still run; the exit code is 1 if
any failed.

Usage:
  python build_tools/packaging/linux/stage_repo_setup_packages.py build \
      --os-profiles '["rhel8", "rhel9"]' --out-dir repo-setup-package-out \
      --stream nightly --repo-base-url ... --rocm-version ... --verify-repo-url
  python build_tools/packaging/linux/stage_repo_setup_packages.py upload \
      --os-profiles '["rhel8", "rhel9"]' --out-dir repo-setup-package-out \
      --run-id 12345 --pkg-type rpm
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent

# An OS profile names a directory under --out-dir. The leading alphanumeric
# rejects "." and "..", and \Z (not $) rejects a trailing newline.
_OS_PROFILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def parse_os_profiles(value: str) -> list[str]:
    """Parse `--os-profiles`: a non-empty JSON list of OS profile names."""
    try:
        profiles = json.loads(value)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"not valid JSON: {e}") from e
    if (
        not isinstance(profiles, list)
        or not profiles
        or not all(isinstance(p, str) and _OS_PROFILE_RE.match(p) for p in profiles)
    ):
        raise argparse.ArgumentTypeError(
            f"expected a non-empty JSON list of OS profile names, got {value!r}"
        )
    return profiles


def parse_args(
    argv: list[str] | None = None,
) -> tuple[argparse.Namespace, list[str]]:
    """Return the parsed options and the options to pass on."""
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("build", "Build and inspect each profile's package"),
        ("upload", "Upload each profile's package"),
    ):
        # No abbreviations: a passed-on --os-profile must not match --os-profiles.
        s = sub.add_parser(name, help=help_text, allow_abbrev=False)
        s.add_argument(
            "--os-profiles",
            required=True,
            type=parse_os_profiles,
            help='JSON list of OS profiles, e.g. \'["rhel8", "rhel9"]\'',
        )
        s.add_argument(
            "--out-dir",
            required=True,
            type=Path,
            help="Directory holding one subdirectory per OS profile",
        )
    sub.choices["build"].add_argument(
        "--stream", required=True, help="Repository stream (builder and inspector)"
    )
    return p.parse_known_args(argv)


def commands_for(
    args: argparse.Namespace, passthrough: list[str], profile: str
) -> list[list[str]]:
    """Return the commands to run, in order, for one profile."""
    dest = str(args.out_dir / profile)
    if args.command == "upload":
        uploader = _THIS_DIR / "upload_repo_setup_package.py"
        return [
            [sys.executable, str(uploader), "--os-profile", profile]
            + ["--dest-dir", dest, *passthrough]
        ]
    common = ["--os-profile", profile, "--stream", args.stream]
    builder = _THIS_DIR / "build_repo_setup_package.py"
    inspector = _THIS_DIR / "inspect_repo_setup_package.py"
    return [
        [sys.executable, str(builder), *common, "--dest-dir", dest, *passthrough],
        [sys.executable, str(inspector), *common, "--package-dir", dest],
    ]


def main(argv: list[str] | None = None) -> int:
    args, passthrough = parse_args(argv)
    failed = False
    for profile in args.os_profiles:
        print(f"::group::amd-repo-setup {profile}", flush=True)
        returncode = 0
        for cmd in commands_for(args, passthrough, profile):
            returncode = subprocess.run(cmd).returncode
            if returncode != 0:
                break
        print("::endgroup::", flush=True)
        if returncode != 0:
            failed = True
            print(
                f"::error title=amd-repo-setup {profile}::{args.command} failed "
                f"for {profile} (exit {returncode}); see its group in the log",
                flush=True,
            )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
