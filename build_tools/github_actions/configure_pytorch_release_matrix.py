#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Generate PyTorch build matrices for CI and release workflows."""

import argparse
import json
import platform as platform_module
import sys
from pathlib import Path

_BUILD_TOOLS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BUILD_TOOLS_DIR))

from github_actions.github_actions_api import gha_append_step_summary, gha_set_output

# Build matrix configuration.
RELEASE_TYPES = [
    "ci",
    "dev",
    "dev-bkc",
    "nightly",
    "nightly-bkc",
    "prerelease",
]

# TODO: add opt-ins for CI runs to use python versions and pytorch refs normally
#       only included in release runs

# Release matrices start with this shared version range, then omit unsupported
# ref/version combinations below.
RELEASE_PYTHON_VERSIONS = ["3.11", "3.12", "3.13", "3.14", "3.15"]
CI_PYTHON_VERSIONS = {
    "linux": ["3.12"],
    "windows": ["3.12"],
}

# Refs for the "prerelease" release type. The "nightly" release type extends
# this set with additional refs (see RELEASE_PYTORCH_REFS).
RELEASE_STABLE_PYTORCH_REFS = {
    "linux": [
        "release/2.13",
        "release/2.14",
        "release/2.15",
    ],
    "windows": [
        "release/2.13",
        "release/2.14",
        "release/2.15",
    ],
}

# Refs for release types: stable refs + "nightly" branch.
RELEASE_PYTORCH_REFS = {
    platform: [*refs, "nightly"]
    for platform, refs in RELEASE_STABLE_PYTORCH_REFS.items()
}

CI_PYTORCH_REFS = {
    "linux": ["release/2.13"],
    "windows": ["release/2.13"],
}

# Unknown explicit refs are left unfiltered so bring-up branches can opt into
# new GPU families before the default PyTorch refs support them.
UNSUPPORTED_AMDGPU_FAMILIES = {
    "linux": {
        "release/2.13": {"gfx90c"},
        "release/2.14": {"gfx90c"},
        "release/2.15": {"gfx90c"},
        "nightly": set(),
    },
    "windows": {
        "release/2.13": {"gfx90c"},
        "release/2.14": {"gfx90c"},
        "release/2.15": {"gfx90c"},
        "nightly": set(),
    },
}

# Targets excluded from family expansion for PyTorch refs that do not support
# them yet. Direct target selections remain available.
EXCLUDED_IMPLICIT_TARGETS = {
    "linux": {
        "nightly": {"gfx1250-strict"},
    },
    "windows": {},
}

# Test coverage configuration.
#
# PyTorch test levels are additive:
#
# * none schedules no self-hosted GPU tests. The wheel build job still runs
#   its build-time wheel validation.
# * reduced runs test_pytorch_wheels.yml on each selected AMDGPU family with
#   the smaller pull request module set.
# * standard runs the same jobs with the full nightly/release module set.
#
# Module membership per level lives in WHEEL_TEST_LEVELS in
# external-builds/pytorch/run_pytorch_tests_full.py.
PYTORCH_TEST_LEVELS = ["none", "reduced", "standard"]

# Release workflows limit standard GPU testing to one primary Python version
# per PyTorch ref. Use Python 3.11 to align with upstream's ROCm trunk testing.
# Revisit each ref's selection as upstream's test and support versions change:
# https://github.com/pytorch/pytorch/blob/main/.github/workflows/trunk.yml
# https://github.com/pytorch/pytorch/blob/main/RELEASE.md#python
PYTORCH_PRIMARY_TEST_PYTHON_VERSIONS = {
    "release/2.13": "3.11",
    "release/2.14": "3.11",
    "release/2.15": "3.11",
    "nightly": "3.11",
}

# Pull requests run the 'reduced' level; this label asks for the same level the
# nightly and release flows run.
TEST_PYTORCH_STANDARD_LABEL = "ci:test-pytorch-standard"
DEFAULT_PYTORCH_TEST_LEVEL = "reduced"
STANDARD_PYTORCH_TEST_LEVEL = "standard"

# A PyTorch wheel targets every built family, but each tested family costs its
# own GPU runner for the ~3h suite. Default to the reference family instead, so
# "build everything, test gfx942" does not require narrowing the build. This
# label widens testing to every built family.
TEST_PYTORCH_ALL_LABEL = "ci:test-pytorch-all"
DEFAULT_PYTORCH_TEST_FAMILIES = ("gfx94X-dcgpu",)


def _split_values(raw: str) -> list[str]:
    """Split comma, semicolon, or whitespace-separated workflow input values."""
    return [
        value.strip()
        for value in raw.replace(",", " ").replace(";", " ").split()
        if value.strip()
    ]


def _split_families(raw: str) -> list[str]:
    return [family.strip() for family in raw.split(";") if family.strip()]


def _default_python_versions(*, release_type: str, platform: str) -> list[str]:
    if release_type == "ci":
        return list(CI_PYTHON_VERSIONS[platform])
    return list(RELEASE_PYTHON_VERSIONS)


def _default_pytorch_git_refs(*, release_type: str, platform: str) -> list[str]:
    if release_type == "ci":
        return list(CI_PYTORCH_REFS[platform])
    if release_type == "prerelease":
        return list(RELEASE_STABLE_PYTORCH_REFS[platform])
    return list(RELEASE_PYTORCH_REFS[platform])


def _resolve_cli_pytorch_git_refs(
    raw: str, *, release_type: str, platform: str
) -> list[str] | None:
    """Resolve the --pytorch-git-refs CLI value for release matrix generation.

    Returns None (meaning "use the release-type/platform defaults") when the
    value is empty or contains the "all" keyword. Otherwise returns the explicit
    refs. For "dev" builds (the developer bring-up path) arbitrary refs pass
    through so a custom branch/tag/SHA can opt into new GPU families early. For
    every other release type the refs must be a subset of the available refs so
    a production release cannot build a typo'd or unsupported ref. Validation is
    confined to this CLI entry point: the generator stays permissive.
    """
    values = _split_values(raw)
    if not values or any(value.lower() == "all" for value in values):
        return None
    if release_type == "dev":
        return values
    available = _default_pytorch_git_refs(release_type=release_type, platform=platform)
    invalid = [ref for ref in values if ref not in set(available)]
    if invalid:
        raise ValueError(
            f"Unknown pytorch_git_refs {invalid} for release_type "
            f"{release_type!r} on {platform!r}. Use 'all' or a subset of: "
            f"{available}"
        )
    return values


def _filter_families(families_str: str, exclude: set[str]) -> str:
    """Remove excluded canonical family names from a semicolon-separated list."""
    if not exclude:
        return ";".join(_split_families(families_str))

    exclude_lower = {family.lower() for family in exclude}
    return ";".join(
        family
        for family in _split_families(families_str)
        if family.lower() not in exclude_lower
    )


def resolve_excluded_implicit_targets(*, platform: str, pytorch_git_ref: str) -> str:
    targets = EXCLUDED_IMPLICIT_TARGETS[platform].get(pytorch_git_ref, set())
    return ";".join(sorted(targets))


def _primary_test_python_version(pytorch_git_ref: str) -> str:
    """Return the primary test version for a PyTorch ref.

    Unknown explicit refs use the nightly policy because bring-up branches
    generally track upstream main.
    """
    return PYTORCH_PRIMARY_TEST_PYTHON_VERSIONS.get(
        pytorch_git_ref, PYTORCH_PRIMARY_TEST_PYTHON_VERSIONS["nightly"]
    )


def _select_test_level(
    *,
    release_type: str,
    python_version: str,
    pytorch_git_ref: str,
    test_pytorch: bool,
    pr_labels: list[str],
) -> str:
    # CI rows stay at 'none' unless the run opted in; the labels then pick how
    # much of the suite to run.
    if release_type == "ci":
        if not test_pytorch:
            return "none"
        if TEST_PYTORCH_STANDARD_LABEL in pr_labels:
            return STANDARD_PYTORCH_TEST_LEVEL
        return DEFAULT_PYTORCH_TEST_LEVEL
    if python_version == _primary_test_python_version(pytorch_git_ref):
        return "standard"
    return "none"


def _select_test_families(
    *,
    release_type: str,
    built_families: str,
    test_pytorch: bool,
    pr_labels: list[str],
) -> str:
    """AMDGPU families to run GPU tests on, out of the families a row builds.

    Release flows test the whole wheel's target set ('auto'); CI narrows to a
    reference family so an opt-in costs one GPU runner rather than one per
    built family.
    """
    if release_type != "ci" or not test_pytorch:
        return "auto"
    if TEST_PYTORCH_ALL_LABEL in pr_labels:
        return built_families

    built_by_lower = {
        family.lower(): family for family in _split_families(built_families)
    }
    preferred = [
        built_by_lower[family.lower()]
        for family in DEFAULT_PYTORCH_TEST_FAMILIES
        if family.lower() in built_by_lower
    ]
    # The opt-in must not resolve to nothing: a run that does not build a
    # default family tests whatever it did build.
    return ";".join(preferred) if preferred else built_families


def generate_pytorch_matrix_for_release_type(
    *,
    release_type: str,
    amdgpu_families: str,
    platform: str,
    python_versions: list[str] | None = None,
    pytorch_git_refs: list[str] | None = None,
    test_pytorch: bool = False,
    pr_labels: list[str] | None = None,
) -> list[dict[str, str]]:
    if release_type not in RELEASE_TYPES:
        raise ValueError(f"Unknown release_type: {release_type!r}")
    if platform not in ["linux", "windows"]:
        raise ValueError(f"Unknown platform: {platform!r}")

    labels = pr_labels or []
    versions = python_versions or _default_python_versions(
        release_type=release_type, platform=platform
    )
    refs = pytorch_git_refs or _default_pytorch_git_refs(
        release_type=release_type, platform=platform
    )

    # Build one matrix row per requested Python version and PyTorch ref. Each
    # row carries the AMDGPU families that the child build workflow should use
    # for that ref after filtering out families that are not supported yet.
    # Rows also carry the per-ref implicit target exclusion policy.
    #
    # Example Linux output for release_type="dev" and
    # amdgpu_families="gfx94X-dcgpu;gfx125X-dcgpu":
    #
    # [
    #   {
    #     "python_version": "3.11",
    #     "pytorch_git_ref": "release/2.13",
    #     "amdgpu_families": "gfx94X-dcgpu",
    #     "exclude_implicit_targets": "",
    #     "test_level": "standard"
    #   },
    #   ...
    #   {
    #     "python_version": "3.15",
    #     "pytorch_git_ref": "nightly",
    #     "amdgpu_families": "gfx94X-dcgpu",
    #     "exclude_implicit_targets": "gfx1250-strict",
    #     "test_level": "none"
    #   }
    # ]
    matrix: list[dict[str, str]] = []
    for py in versions:
        for ref in refs:
            exclude = UNSUPPORTED_AMDGPU_FAMILIES[platform].get(ref, set())
            families = _filter_families(amdgpu_families, exclude)
            if not families:
                continue
            # These row keys are the contract with workflow files which use them
            # via matrix.<key> expressions. Empty values are allowed when the
            # workflow handles them explicitly, but undefined keys are not.
            row: dict[str, str] = {
                "python_version": py,
                "pytorch_git_ref": ref,
                "amdgpu_families": families,
                "exclude_implicit_targets": resolve_excluded_implicit_targets(
                    platform=platform,
                    pytorch_git_ref=ref,
                ),
                "test_level": _select_test_level(
                    release_type=release_type,
                    python_version=py,
                    pytorch_git_ref=ref,
                    test_pytorch=test_pytorch,
                    pr_labels=labels,
                ),
                "test_amdgpu_families": _select_test_families(
                    release_type=release_type,
                    built_families=families,
                    test_pytorch=test_pytorch,
                    pr_labels=labels,
                ),
            }
            matrix.append(row)
    return matrix


def format_matrix_summary(
    *,
    release_type: str,
    platform: str,
    python_versions: list[str] | None,
    pytorch_git_refs: list[str] | None,
    amdgpu_families: str,
    matrix: list[dict[str, str]],
) -> str:
    """Format the resolved release matrix for logs and the job summary."""

    level_counts = {
        level: sum(row["test_level"] == level for row in matrix)
        for level in PYTORCH_TEST_LEVELS
    }
    count_summary = (
        ", ".join(
            f"`{level}`: {count}" for level, count in level_counts.items() if count
        )
        or "none"
    )
    selected_refs = list(dict.fromkeys(row["pytorch_git_ref"] for row in matrix))
    primary_versions = (
        ", ".join(
            f"`{ref}`: `{_primary_test_python_version(ref)}`" for ref in selected_refs
        )
        or "none"
    )
    lines = [
        "## PyTorch Release Matrix",
        "",
        "| Setting | Value |",
        "| --- | --- |",
        f"| Release type | `{release_type}` |",
        f"| Platform | `{platform}` |",
        "| Python selection | "
        + (
            ", ".join(f"`{version}`" for version in python_versions)
            if python_versions
            else "default"
        )
        + " |",
        "| PyTorch ref selection | "
        + (
            ", ".join(f"`{ref}`" for ref in pytorch_git_refs)
            if pytorch_git_refs
            else "default"
        )
        + " |",
        f"| Requested AMDGPU families | `{amdgpu_families or 'none'}` |",
        f"| Generated rows | {len(matrix)} ({count_summary}) |",
    ]

    if not matrix:
        lines.extend(
            [
                "",
                "**Decision:** No build rows remain after applying the "
                "PyTorch-ref AMDGPU-family support filters.",
            ]
        )
    elif release_type == "ci":
        lines.extend(
            [
                "",
                "CI rows start at `none`; `ci:test-pytorch` raises the level "
                "for pull requests that opt in.",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "Standard GPU testing is assigned only to each PyTorch ref's "
                f"primary Python version: {primary_versions}. Other versions "
                "use `none`.",
            ]
        )

    if release_type != "ci" and matrix and level_counts["none"] == len(matrix):
        lines.extend(
            [
                "",
                "All generated rows use `none` because none uses its "
                "PyTorch ref's primary test Python version.",
            ]
        )

    lines.extend(
        [
            "",
            "| Python | PyTorch ref | AMDGPU families | Test level |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in matrix:
        families = ", ".join(
            f"`{family}`" for family in _split_families(row["amdgpu_families"])
        )
        lines.append(
            f"| `{row['python_version']}` | `{row['pytorch_git_ref']}` | "
            f"{families} | `{row['test_level']}` |"
        )
    if not matrix:
        lines.append("| none | none | none | none |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate PyTorch release build matrix"
    )
    parser.add_argument(
        "--python-versions",
        type=str,
        default="",
        help=(
            "Comma, semicolon, or whitespace separated list of Python versions "
            "(default depends on --release-type)"
        ),
    )
    parser.add_argument(
        "--pytorch-git-refs",
        type=str,
        default="",
        help=(
            "Comma, semicolon, or whitespace separated list of PyTorch refs. "
            "Use 'all' (or leave empty) for the full default set, or pass a "
            "subset of the refs available for the --release-type/--platform "
            "(e.g. 'release/2.13, release/2.14'). For --release-type=dev any "
            "ref (custom branch/tag/SHA) passes through; other release types "
            "reject refs outside the available set."
        ),
    )
    parser.add_argument(
        "--platform",
        type=str,
        default=platform_module.system().lower(),
        choices=["linux", "windows"],
        help="Platform to generate matrix for (default: current system)",
    )
    parser.add_argument(
        "--release-type",
        type=str,
        default="dev",
        choices=RELEASE_TYPES,
        help="Release type selecting default PyTorch/Python matrix (default: dev)",
    )
    parser.add_argument(
        "--amdgpu-families",
        type=str,
        default="",
        help=(
            "Semicolon-separated AMD GPU families to build PyTorch for. "
            "Families that are not supported for a given PyTorch ref will be "
            "filtered out of this list for that ref's matrix entry."
        ),
    )
    parser.add_argument(
        "--resolve-excluded-implicit-targets",
        metavar="PYTORCH_GIT_REF",
        help="Print the implicit target exclusions for a PyTorch ref and exit.",
    )
    args = parser.parse_args(argv)

    if args.resolve_excluded_implicit_targets is not None:
        print(
            resolve_excluded_implicit_targets(
                platform=args.platform,
                pytorch_git_ref=args.resolve_excluded_implicit_targets,
            )
        )
        return 0

    python_versions = _split_values(args.python_versions) or None
    pytorch_git_refs = _resolve_cli_pytorch_git_refs(
        args.pytorch_git_refs,
        release_type=args.release_type,
        platform=args.platform,
    )

    matrix = generate_pytorch_matrix_for_release_type(
        release_type=args.release_type,
        python_versions=python_versions,
        pytorch_git_refs=pytorch_git_refs,
        amdgpu_families=args.amdgpu_families,
        platform=args.platform,
    )
    gha_append_step_summary(
        format_matrix_summary(
            release_type=args.release_type,
            platform=args.platform,
            python_versions=python_versions,
            pytorch_git_refs=pytorch_git_refs,
            amdgpu_families=args.amdgpu_families,
            matrix=matrix,
        )
    )
    gha_set_output({"pytorch_matrix": json.dumps(matrix)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
