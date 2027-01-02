# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Artifact version conversion shared by local and S3 package promotion."""

import re

from packaging.version import Version

# Markers that `dev` promotion strips, on top of any rc.
DEV_VERSION_RE = re.compile(
    r"""
    (?P<git>(?<=\+)git[0-9a-f]+\.)  # torch-family: 2.12.0+git1a2b3c4d.rocm10.0.0 (build_prod_wheels.py)
    | (?<=[+.])dev(?=rocm)          # torch-family local: +devrocm10.2.0...
    | \.dev\d+[.+-][0-9a-f]{7,40}   # ROCm: 10.2.0.dev0+<sha>, .dev0.<sha> (local), .dev0-<sha> (version.py)
    | (?P<rocm>rocm\d+\.\d+\.\d+)a\d+  # nightly ROCm: +rocm10.2.0a20261006 -> +rocm10.2.0
    | (?<=\d)a\d+(?=\+)             # base-version alpha: 1.2.3a0+... -> 1.2.3+...
    """,
    re.VERBOSE,
)

SRC_VERSION_PATTERNS = {
    "rc": r"rc\d*",
    "a": r"a\d*",
    "dev": r"rc\d*",
}


def strip_dev_markers(text: str, keep_git: bool = False) -> str:
    """Strip dev build markers (`DEV_VERSION_RE`) from a version string or file line.

    e.g. `2.12.0+git1a2b3c4d.devrocm10.2.0.dev0.<sha>` -> `2.12.0+rocm10.2.0`,
         `rocm[libraries]==10.2.0.dev0+<sha>` -> `rocm[libraries]==10.2.0`

    `keep_git` keeps `+git<sha>.` for triton, whose released versions carry the sha
    (`triton-3.8.0+git669b31ac.rocm10.1.0`). `rc` is stripped separately by
    `compute_new_version_str`, because `rc\\d*` is unsafe on raw file lines.
    """
    return DEV_VERSION_RE.sub(
        lambda m: m["rocm"] or ((m["git"] or "") if keep_git else ""), text
    )


def compute_new_version_str(
    version_str: str, src_version_type: str, dest_version: str, keep_git: bool = False
) -> str | None:
    """Return the new version string after applying `dest_version` to `version_str`.

    Returns None when nothing in `version_str` matches `src_version_type`, so there is
    nothing to promote, e.g. `7.13.0` with `"rc"`, or `apex-1.12.0+rocm10.0.0` and
    triton's `3.8.0+git669b31ac.rocm10.0.0` with `"dev"`. Callers then skip the
    package and leave it as is rather than raising an error.

    The source prerelease segment (`src_version_type` plus any trailing digits) is
    either stripped or replaced:
      - `dest_version == "release"`: strip it
        (`7.13.0a20260430` -> `7.13.0`, `2.10.0+rocm7.13.0a20260430` -> `2.10.0+rocm7.13.0`).
      - otherwise: replace it with `dest_version`
        (`7.13.0a20260430` -> `7.13.0rc1` when called with src='a', dest='rc1').

    `src_version_type == "dev"` is applied to the full version and also strips
    `DEV_VERSION_RE` markers (keeping `+git<sha>.` when `keep_git`)
    (`2.12.0+git1a2b3c4d.devrocm10.2.0.dev0.<sha>` -> `2.12.0+rocm10.2.0`,
    `10.2.0.dev0+<sha>` -> `10.2.0`).
    """
    new_version_str = version_str
    if src_version_type == "dev":
        new_version_str = strip_dev_markers(new_version_str, keep_git)
    replacement = "" if dest_version == "release" else dest_version
    new_version_str = re.sub(
        SRC_VERSION_PATTERNS[src_version_type], replacement, new_version_str
    )
    return None if new_version_str == version_str else new_version_str


def promoted_wheel_version(version: Version) -> tuple[str, str | None] | None:
    """Return the promoted (base, local) version, or None if there is no RC marker."""
    if version.local:
        local = compute_new_version_str(version.local, "rc", "release")
        return (version.public, local) if local is not None else None
    promoted = compute_new_version_str(str(version), "rc", "release")
    if promoted is None:
        return None
    final = Version(promoted)
    return final.public, final.local
