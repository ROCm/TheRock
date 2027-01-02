#!/usr/bin/env python

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Computes a ROCm package version with an appropriate suffix for a given release type.

For usage from other Python scripts, call the `compute_version()` function
directly. When used from GitHub Actions, this writes all version outputs to
GITHUB_OUTPUT:
  - 'rocm_package_version' for wheel packages
  - 'rocm_deb_package_version' for deb packages
  - 'rocm_rpm_package_version' for rpm packages
  - 'rocm_msi_package_version' for Windows MSI packages

Sample usage:

  python compute_rocm_package_version.py --release-type=dev
  # rocm_package_version=7.10.0.dev0+f689a8ea40232f3f6be1ec958354b108349023ff
  # rocm_deb_package_version=7.10.0~dev20251203
  # rocm_rpm_package_version=7.10.0~20251203gf689a8e
  # rocm_msi_package_version=7.10.3929.0   (major.minor.<days-since-2016-04-01>.0)

  python compute_rocm_package_version.py --release-type=prerelease --prerelease-version=2
  # rocm_package_version=7.10.0rc2
  # rocm_deb_package_version=7.10.0~pre2
  # rocm_rpm_package_version=7.10.0~rc2

  python compute_rocm_package_version.py --release-type=nightly
  # rocm_package_version=7.10.0a20251021
  # rocm_deb_package_version=7.10.0~20251021
  # rocm_rpm_package_version=7.10.0~20251021

  python compute_rocm_package_version.py --release-type=nightly-bkc
  # rocm_package_version=10.1.0a20260811+bkc.20260814
  # rocm_deb_package_version=10.1.0~20260811.bkc.20260814
  # rocm_rpm_package_version=10.1.0~20260811.bkc.20260814

  python compute_rocm_package_version.py --custom-version-suffix=.dev0
  # 7.10.0.dev0

  python compute_rocm_package_version.py --release-type=nightly --override-base-version=7.99.0
  # 7.99.0a20251021

  python compute_rocm_package_version.py --release-type=nightly --build-variant=asan
  # rocm_package_version=7.10.0a20251021+asan

  python compute_rocm_package_version.py --release-type=dev --build-variant=asan
  # rocm_package_version=7.10.0.dev0+sha.asan

  python compute_rocm_package_version.py --release-type=nightly --build-variant=asan-debug
  # rocm_package_version=7.10.0a20251021+asan.debug  (separators normalized to ".")

  python compute_rocm_package_version.py --release-type=nightly --build-variant=host-asan
  # rocm_package_version=7.10.0a20251021+host.asan

  python compute_rocm_package_version.py --release-type=nightly --build-variant=tsan
  # rocm_package_version=7.10.0a20251021+tsan

  python compute_rocm_package_version.py --release-type=nightly-bkc --build-variant=asan
  # rocm_package_version=10.1.0a20260811+bkc.20260814.asan

  python compute_rocm_package_version.py --release-type=prerelease --prerelease-version=2 --build-variant=asan
  # rocm_package_version=7.10.0rc2+asan
"""

import argparse
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
import json
import os
import re
import subprocess
import sys
from typing import Any

from github_actions.github_actions_api import *

THIS_SCRIPT_DIR = Path(__file__).resolve().parent
THEROCK_DIR = THIS_SCRIPT_DIR.parent

# Epoch for the MSI ProductVersion build field: the first ROCm release (ROCm 1.0,
# April 2016). The MSI version's third field is the number of days since this
# date, giving a strictly increasing, WiX-legal integer. See compute_msi_build_field.
MSI_EPOCH = date(2016, 4, 1)

# Windows Installer compares only the first three ProductVersion fields and caps
# the third (build) field at 65535. days-since-MSI_EPOCH stays under this until
# ~year 2195, after which a build would raise rather than silently wrap.
MSI_BUILD_FIELD_MAX = 65535

_LOCAL_LABEL_SEPARATORS = re.compile(r"[-_.]+")


def normalize_build_variant(build_variant: str) -> str:
    """Normalize a build variant into a PEP 440 local version label segment.

    PEP 440 normalizes '-', '_' and '.' to '.' within local version labels, and
    lowercases the label, so we emit the already-normalized form directly:
    https://packaging.python.org/en/latest/specifications/version-specifiers/#local-version-segments

        "asan"        -> "asan"
        "asan-debug"  -> "asan.debug"
        "host-asan"   -> "host.asan"
        "host_asan"   -> "host.asan"
        "host-asan-debug" -> "host.asan.debug"
    """
    normalized = _LOCAL_LABEL_SEPARATORS.sub(".", build_variant.strip().lower())
    return normalized.strip(".")


def _log(*args, **kwargs):
    print(*args, **kwargs)
    sys.stdout.flush()


def load_version_file(
    version_file: Path = THEROCK_DIR / "version.json",
) -> dict[str, Any]:
    """Loads the repository's version.json file."""
    _log(f"Loading version data from file '{version_file.resolve()}'")
    with open(version_file, "rt") as f:
        version_data = json.load(f)
    if not isinstance(version_data, dict):
        raise ValueError("version.json must contain an object")

    release_metadata = version_data.get("release-metadata", {})
    if not isinstance(release_metadata, Mapping):
        raise ValueError("release-metadata in version.json must be an object")

    base_date = release_metadata.get("base-date", "")
    if not isinstance(base_date, str):
        raise ValueError(
            "release-metadata.base-date must be a valid date in YYYYMMDD format"
        )
    if base_date:
        if len(base_date) != 8 or not base_date.isdigit():
            raise ValueError(
                "release-metadata.base-date must be a valid date in YYYYMMDD format"
            )
        try:
            datetime.strptime(base_date, "%Y%m%d")
        except ValueError as e:
            raise ValueError(
                "release-metadata.base-date must be a valid date in YYYYMMDD format"
            ) from e

    return version_data


def get_git_sha(short: bool = False, override_git_sha: str | None = None):
    """Gets the git SHA to embed in version strings.

    Resolution order:
      1. ``override_git_sha`` (explicit caller override)
      2. ``GITHUB_SHA`` environment variable
      3. ``git rev-parse HEAD`` in the repo checkout

    When the workflow is triggered cross-repo (e.g. rockrel calling TheRock),
    GITHUB_SHA refers to the *caller's* commit.  Pass ``override_git_sha``
    from the checkout step to get the correct TheRock SHA.
    """

    if override_git_sha:
        git_sha = override_git_sha
    else:
        # Default GitHub environment variable, info:
        # https://docs.github.com/en/actions/reference/workflows-and-actions/variables
        github_sha = os.getenv("GITHUB_SHA")

        if github_sha:
            git_sha = github_sha
        else:
            git_sha = subprocess.check_output(
                ["git", "rev-parse", "--verify", "HEAD"],
                cwd=THEROCK_DIR,
                text=True,
            ).strip()

    # Shorten the sha to 8 characters if requested
    if short:
        git_sha = git_sha[:8]

    return git_sha


def get_current_date():
    """Gets the current date as YYYYMMDD."""
    return datetime.today().strftime("%Y%m%d")


def compute_msi_build_field(today: date | None = None) -> int:
    """Return the MSI ProductVersion build field: days since MSI_EPOCH.

    This is the third field of the four-field MSI version. It increases by one
    per day, so a later build always outranks an earlier one within its
    major.minor line (Windows Installer compares only the first three fields).
    Raises if it would exceed the installer's 65535 limit.
    """
    if today is None:
        today = date.today()
    days = (today - MSI_EPOCH).days
    if days < 0:
        raise ValueError(f"build date {today} precedes the MSI epoch {MSI_EPOCH}")
    if days > MSI_BUILD_FIELD_MAX:
        raise ValueError(
            f"MSI build field {days} exceeds the Windows Installer limit of "
            f"{MSI_BUILD_FIELD_MAX} (third ProductVersion field)"
        )
    return days


def compute_version(
    package_type: str = "wheel",
    release_type: str | None = None,
    build_variant: str | None = None,
    custom_version_suffix: str | None = None,
    prerelease_version: str | None = None,
    override_base_version: str | None = None,
    override_git_sha: str | None = None,
    version_data: Mapping[str, Any] | None = None,
    build_date: str | None = None,
) -> str:
    """Compute package version based on package type and release type.

    Args:
        package_type: Type of package ("wheel", "deb", "rpm", or "msi")
        release_type: Release type ("ci", "dev", "dev-bkc", "nightly",
            "nightly-bkc", "prerelease", or "release")
        build_variant: Build variant (e.g., "release", "asan", "asan-debug",
            "host-asan", "tsan"). Empty or "release" uses default behavior.
            Other variants add a normalized suffix (separators normalized to
            "." per PEP 440 local version labels) to wheel packages.
        custom_version_suffix: Custom suffix to override automatic suffix
        prerelease_version: Prerelease version number
        override_base_version: Override the base version from version.json
        override_git_sha: Explicit git SHA override, forwarded to get_git_sha().
            See get_git_sha() for details on when this is needed.
        version_data: Contents of version.json. Loaded automatically when required.
        build_date: Build date as YYYYMMDD. Defaults to today.

    Returns:
        Computed version string appropriate for the package type
    """
    if version_data is None:
        version_data = load_version_file()

    if override_base_version:
        base_version = override_base_version
    else:
        base_version = version_data.get("rocm-version")
        if not isinstance(base_version, str) or not base_version:
            raise ValueError("rocm-version must be set in version.json")
    _log(f"Base version  : '{base_version}'")
    _log(f"Package type  : '{package_type}'")
    current_date = build_date or get_current_date()

    if release_type in ("dev-bkc", "nightly-bkc"):
        release_metadata = version_data.get("release-metadata", {})
        if not release_metadata.get("base-date"):
            raise ValueError(
                "release-metadata.base-date must be set in version.json "
                f"for release type '{release_type}'"
            )

    # Handle wheel packages (Python packaging standards)
    # Build version using parts: base_version + pre_release_tag + local_parts
    # Appended directly; either a pre-release segment ("a20261007", "rc2") or a
    # developmental release segment (".dev0"). Note that the PEP 440 "release
    # segment" is the base version itself (7.99.0), not this suffix:
    # https://packaging.python.org/en/latest/specifications/version-specifiers/
    # Local parts are joined: first with "+", rest with "."
    if package_type == "wheel":
        if custom_version_suffix:
            # Trust the custom suffix to satisfy the general rules:
            # https://packaging.python.org/en/latest/specifications/version-specifiers/
            # Return early since custom suffix overrides all other logic
            rocm_package_version = base_version + custom_version_suffix
            _log(f"Custom suffix : '{custom_version_suffix}'")
            _log(f"Full version  : '{rocm_package_version}'")
            return rocm_package_version

        pre_release_tag = ""
        local_parts: list[str] = []

        if release_type == "release":
            pass  # No release segment or local parts for a final release
        elif release_type in ("ci", "dev", "dev-bkc"):
            # Development release (".devN"), not a pre-release:
            # https://packaging.python.org/en/latest/specifications/version-specifiers/#developmental-releases
            git_sha = get_git_sha(override_git_sha=override_git_sha)
            pre_release_tag = ".dev0"
            local_parts.append(git_sha)
        elif release_type == "nightly":
            # Pre-release, alpha segment ("aN"):
            # https://packaging.python.org/en/latest/specifications/version-specifiers/#pre-releases
            pre_release_tag = f"a{current_date}"
        elif release_type == "nightly-bkc":
            # Pre-release, alpha segment pinned to the BKC base date.
            pre_release_tag = f"a{release_metadata['base-date']}"
            local_parts.append(f"bkc.{current_date}")
        elif release_type == "prerelease":
            # Pre-release, release candidate segment ("rcN"):
            # https://packaging.python.org/en/latest/specifications/version-specifiers/#pre-releases
            pre_release_tag = f"rc{prerelease_version}"
        else:
            raise ValueError(
                f"Unhandled release type '{release_type}' for wheel packages"
            )

        # Add build variant suffix for non-release builds (e.g., asan, tsan)
        # Normalize variant to a PEP 440 local label (host-asan -> host.asan)
        if build_variant and build_variant != "release":
            normalized_variant = normalize_build_variant(build_variant)
            if normalized_variant:
                local_parts.append(normalized_variant)
                _log(f"Build variant : '{build_variant}' -> '{normalized_variant}'")

        # Compose final version: base + pre_release_tag + local_parts
        rocm_package_version = base_version + pre_release_tag
        if local_parts:
            rocm_package_version += "+" + ".".join(local_parts)

        _log(f"Full version  : '{rocm_package_version}'")

        return rocm_package_version

    # Handle native Linux packages (deb/rpm)
    elif package_type in ("deb", "rpm"):
        if custom_version_suffix:
            # Custom suffix uses the provided value
            version_suffix_str = f"{custom_version_suffix}"
        elif release_type == "release":
            # Final release version - no suffix
            # Format: <rocm-version>
            version_suffix_str = ""
        elif release_type in ("ci", "dev", "dev-bkc"):
            # Construct a dev release version with date and optionally git SHA
            # deb format: <rocm-version>~dev<YYYYMMDD>
            # rpm format: <rocm-version>~<YYYYMMDD>g<short-git-sha>
            if package_type == "deb":
                version_suffix_str = f"~dev{current_date}"
            else:  # rpm
                git_sha = get_git_sha(short=True, override_git_sha=override_git_sha)
                version_suffix_str = f"~{current_date}g{git_sha}"
        elif release_type == "nightly":
            # Construct a nightly version with date
            # Format: <rocm-version>~<YYYYMMDD>
            version_suffix_str = f"~{current_date}"
        elif release_type == "nightly-bkc":
            version_suffix_str = f"~{release_metadata['base-date']}.bkc.{current_date}"
        elif release_type == "prerelease":
            # Construct a prerelease version
            # deb format: <rocm-version>~pre<N>
            # rpm format: <rocm-version>~rc<N>
            if package_type == "deb":
                version_suffix_str = f"~pre{prerelease_version}"
            else:  # rpm
                version_suffix_str = f"~rc{prerelease_version}"
        else:
            raise ValueError(
                f"Unhandled release type '{release_type}' for {package_type} packages"
            )
        _log(f"Version suffix: '{version_suffix_str}'")

        rocm_package_version = base_version + version_suffix_str
        _log(f"Full version  : '{rocm_package_version}'")

        return rocm_package_version

    # Handle native Windows packages (MSI; WiX ProductVersion: numeric
    # major.minor.build.0).
    #
    # Unlike the other package types, the MSI version does NOT carry a dev/nightly
    # suffix: Windows Installer versions must be numeric #.#.#.# and it compares
    # only the first three fields. We keep major.minor from version.json visible
    # and put the build DATE (days since the ROCm 1.0 epoch) in the third field,
    # so every build outranks the previous one within its major.minor line. The
    # marketing patch (e.g. 10.2.0) is surfaced separately via the MSI's
    # ARPDISPLAYVERSION property, not here. Cross-line coexistence (10.2 vs 10.3)
    # is handled by a per-major.minor UpgradeCode in the generator, so this field
    # never has to order across lines. All release types share one shape; a
    # release simply has the highest build field in its line because it is built
    # last (no further nightlies follow a major.minor's release).
    elif package_type == "msi":
        parts = base_version.split(".")
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise ValueError(
                f"base version must be at least major.minor for msi (got "
                f"{base_version!r})"
            )
        major, minor = parts[0], parts[1]
        build_field = compute_msi_build_field(
            datetime.strptime(current_date, "%Y%m%d").date()
        )
        rocm_package_version = f"{major}.{minor}.{build_field}.0"
        _log(f"Full version  : '{rocm_package_version}'")
        return rocm_package_version

    else:
        raise AssertionError(f"Unexpected package type: {package_type}")


def main(argv):
    parser = argparse.ArgumentParser(prog="compute_rocm_package_version")

    release_type_group = parser.add_mutually_exclusive_group()
    release_type_group.add_argument(
        "--release-type",
        type=str,
        choices=[
            "ci",
            "dev",
            "dev-bkc",
            "nightly",
            "nightly-bkc",
            "prerelease",
            "release",
        ],
        help="The type of package version to produce. 'ci' uses dev-style versions.",
    )
    release_type_group.add_argument(
        "--custom-version-suffix",
        type=str,
        help="Custom version suffix to use instead of an automatic suffix",
    )

    parser.add_argument(
        "--prerelease-version",
        type=str,
        help="Prerelease version (typically a build number)",
    )

    parser.add_argument(
        "--override-base-version",
        type=str,
        help="Override the base version from version.json with this value",
    )

    parser.add_argument(
        "--override-git-sha",
        type=str,
        help="Explicit git SHA to embed in the version instead of auto-detecting",
    )

    parser.add_argument(
        "--build-variant",
        type=str,
        help="Build variant (e.g., 'release', 'asan', 'asan-debug', 'host-asan', 'tsan'). "
        "Empty or 'release' uses default behavior. Other variants add a "
        "normalized suffix (separators normalized to '.' per PEP 440 "
        "local version labels) to wheel packages.",
    )

    args = parser.parse_args(argv)

    # Validation
    if args.release_type != "prerelease" and args.prerelease_version:
        parser.error("release type must be 'prerelease' if --prerelease-version is set")
    elif args.release_type == "prerelease" and not args.prerelease_version:
        parser.error(
            "--prerelease-version is required when release type is 'prerelease'"
        )

    # Warn if --custom-version-suffix is used with --build-variant
    # (custom suffix takes precedence and build variant is ignored)
    if args.custom_version_suffix and args.build_variant:
        _log("Warning: --build-variant is ignored when --custom-version-suffix is set")

    version_data = load_version_file()
    # Read the date once, so every version and rocm_build_date agree even if
    # the clock passes midnight while this runs.
    build_date = get_current_date()

    # Compute versions for all package types: wheel, deb, rpm, and msi.
    outputs = {}
    for pkg_type in ["wheel", "deb", "rpm", "msi"]:
        version = compute_version(
            package_type=pkg_type,
            release_type=args.release_type,
            build_variant=args.build_variant,
            custom_version_suffix=args.custom_version_suffix,
            prerelease_version=args.prerelease_version,
            override_base_version=args.override_base_version,
            override_git_sha=args.override_git_sha,
            version_data=version_data,
            build_date=build_date,
        )

        # Set appropriate output variable based on package type
        if pkg_type == "wheel":
            outputs["rocm_package_version"] = version
        else:  # deb, rpm, or msi
            outputs[f"rocm_{pkg_type}_package_version"] = version

    # The run's build date, so later jobs can share one date (e.g. the dated
    # nightly package folders) instead of each reading the clock.
    outputs["rocm_build_date"] = build_date
    gha_set_output(outputs)


if __name__ == "__main__":
    main(sys.argv[1:])
