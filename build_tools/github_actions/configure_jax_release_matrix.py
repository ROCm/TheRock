#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Generate JAX build matrices for CI and release workflows."""

import argparse
import json
import sys
from pathlib import Path

_BUILD_TOOLS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BUILD_TOOLS_DIR))

from _therock_utils.python_package_publishing import (
    ASAN_BUILD_VARIANTS,
    is_asan_variant,
)
from github_actions.github_actions_api import gha_set_output

RELEASE_TYPES = [
    "ci",
    "dev",
    "dev-bkc",
    "nightly",
    "nightly-bkc",
    "prerelease",
]

# TODO: add opt-ins for CI runs to use python versions and JAX refs normally
#       only included in release runs.
RELEASE_PYTHON_VERSIONS = ["3.11", "3.12", "3.13", "3.14"]
CI_PYTHON_VERSIONS = {
    "linux": ["3.12"],
}

# Every ref builds in this image; the build installs the run's ROCm into it.
# Upstream main's hermetic clang needs glibc >= 2.34 and GLIBCXX_3.4.30 to run,
# which the existing manylinux_2_28 image cannot satisfy. The wheels still
# target the hermetic toolchain's linux_glibc_2_27 sysroot, not the image's glibc.
JAX_BUILD_IMAGE = "ghcr.io/rocm/jax-build-ubu24.rocmless@sha256:fe966c6f77ad7dcd279bad02833d4cd70f72a9cd87640912ae37b20b3de7edea"

JAX_REF_CONFIGS = {
    "rocm-jaxlib-v0.10.2": {
        "jax_ref": "rocm-jaxlib-v0.10.2",
        "jax_repository": "ROCm/jax",
        "gfx_arch": "device-all",
    },
    "rocm-jaxlib-v0.11.0": {
        "jax_ref": "rocm-jaxlib-v0.11.0",
        "jax_repository": "ROCm/jax",
        "gfx_arch": "device-all",
        # JAX dropped Python 3.11 support in 0.11.0.
        "exclude_python_versions": ["3.11"],
    },
    "rocm-jaxlib-v0.11.1": {
        "jax_ref": "rocm-jaxlib-v0.11.1",
        "jax_repository": "ROCm/jax",
        "gfx_arch": "device-all",
        # JAX dropped Python 3.11 support in 0.11.0.
        "exclude_python_versions": ["3.11"],
    },
    "rocm-jaxlib-v0.11.2": {
        "jax_ref": "rocm-jaxlib-v0.11.2",
        "jax_repository": "ROCm/jax",
        "gfx_arch": "device-all",
        # JAX dropped Python 3.11 support in 0.11.0.
        "exclude_python_versions": ["3.11"],
    },
    "rocm-jaxlib-v0.12.0": {
        "jax_ref": "rocm-jaxlib-v0.12.0",
        "jax_repository": "ROCm/jax",
        "gfx_arch": "device-all",
        # JAX dropped Python 3.11 support in 0.11.0.
        "exclude_python_versions": ["3.11"],
    },
    "rocm-jaxlib-v0.12.1": {
        "jax_ref": "rocm-jaxlib-v0.12.1",
        "jax_repository": "ROCm/jax",
        "gfx_arch": "device-all",
        # JAX dropped Python 3.11 support in 0.11.0.
        "exclude_python_versions": ["3.11"],
    },
    "rocm-jaxlib-v0.12.2": {
        "jax_ref": "rocm-jaxlib-v0.12.2",
        "jax_repository": "ROCm/jax",
        "gfx_arch": "device-all",
        # JAX dropped Python 3.11 support in 0.11.0.
        "exclude_python_versions": ["3.11"],
    },
    "jax-v0.12.2-alpha": {
        "jax_ref": "jax-v0.12.2-alpha",
        "jax_repository": "ROCm/jax",
        "gfx_arch": "device-all",
        "exclude_python_versions": ["3.11"],
        "wheel_type": "nightly",
        "publish_release_types": [],
    },
    # Upstream JAX at its moving tip, built against the ROCm of the same run
    # (tip vs tip), the way PyTorch's "nightly" ref is a row of its release
    # matrix.
    # The tests check out rocm-jax at its default branch, since rocm-jax has no
    # ref named "main".
    "jax-main": {
        "jax_ref": "main",
        "jax_repository": "jax-ml/jax",
        "rocm_jax_ref": "rocm-jax-infra",
        "gfx_arch": "device-all",
        "jax_label": "tip",
        # main has no release on PyPI, so jax and jaxlib are built from the same
        # checkout and dated from its HEAD commit (see resolve_jax_version.py).
        "wheel_type": "nightly",
        # Published to rocm/jax/whl-next for these alone: publication to the
        # bkc stream fails for every JAX row today.
        "publish_release_types": ["dev", "nightly"],
        # The tests install jax and jaxlib from the aggregate whl-next, which
        # does not route them yet (rocm_whl_next_ownership.yaml).
        "run_tests": False,
        # JAX dropped Python 3.11 support in 0.11.0.
        "exclude_python_versions": ["3.11"],
    },
}

# Refs for the "prerelease" release type: versions we support, and nothing
# whose content can change under us on the way to a release.
RELEASE_STABLE_JAX_REFS = {
    "linux": [
        "rocm-jaxlib-v0.10.2",
        "rocm-jaxlib-v0.11.0",
        "rocm-jaxlib-v0.11.1",
        "rocm-jaxlib-v0.11.2",
        "rocm-jaxlib-v0.12.0",
        "rocm-jaxlib-v0.12.1",
        "rocm-jaxlib-v0.12.2",
    ],
}

# Refs for "dev" and "nightly" releases: stable refs + upstream tip.
RELEASE_JAX_REFS = {
    platform: [*refs, "jax-main"] for platform, refs in RELEASE_STABLE_JAX_REFS.items()
}

# CI builds a single JAX ref to keep the CI runner load low; the base
# CI configuration favors breadth across GPU targets/platforms/frameworks
# rather than every release version. Additional refs can be opted in as needed.
CI_JAX_REFS = {
    "linux": [
        "jax-v0.12.2-alpha",
    ],
}

# TheRock build variants a JAX release accepts. An ASAN release builds only
# the CI ref and Python, untested, against its own ASAN ROCm packages.
BUILD_VARIANTS = ("release", *ASAN_BUILD_VARIANTS)


def _split_values(raw: str) -> list[str]:
    """Split comma, semicolon, or whitespace-separated workflow input values."""
    return [
        value.strip()
        for value in raw.replace(",", " ").replace(";", " ").split()
        if value.strip()
    ]


def _default_python_versions(*, release_type: str, platform: str) -> list[str]:
    if release_type == "ci":
        return list(CI_PYTHON_VERSIONS[platform])
    return list(RELEASE_PYTHON_VERSIONS)


def _default_jax_refs(*, release_type: str, platform: str) -> list[str]:
    if release_type == "ci":
        return list(CI_JAX_REFS[platform])
    if release_type == "prerelease":
        return list(RELEASE_STABLE_JAX_REFS[platform])
    return list(RELEASE_JAX_REFS[platform])


def generate_jax_matrix(
    *,
    release_type: str,
    jax_refs: list[str],
    python_versions: list[str],
) -> list[dict[str, str | bool]]:
    matrix: list[dict[str, str | bool]] = []
    for py in python_versions:
        for ref in jax_refs:
            ref_cfg = JAX_REF_CONFIGS[ref]
            # Skip Python versions a ref explicitly excludes (declared in
            # JAX_REF_CONFIGS, e.g. JAX 0.11.0 dropped Python 3.11).
            if py in ref_cfg.get("exclude_python_versions", ()):
                continue
            # These row keys are the contract with workflow files which use them
            # via matrix.<key> expressions. Empty values are allowed when the
            # workflow handles them explicitly, but undefined keys are not.
            matrix.append(
                {
                    "python_version": py,
                    "jax_ref": ref_cfg["jax_ref"],
                    # The ref without its prefix, for job names, unless the
                    # config names a label (a branch has no version to show).
                    "jax_label": ref_cfg.get(
                        "jax_label", ref_cfg["jax_ref"].removeprefix("rocm-jaxlib-v")
                    ),
                    "jax_repository": ref_cfg["jax_repository"],
                    # The ROCm/rocm-jax ref the tests check out. A release tag
                    # exists under the same name in both repositories, so this
                    # defaults to jax_ref.
                    "rocm_jax_ref": ref_cfg.get("rocm_jax_ref", ref_cfg["jax_ref"]),
                    "build_image": JAX_BUILD_IMAGE,
                    # gfx_arch selects the ROCm device package for the JAX
                    # build (e.g. device-all). This direct lookup raises
                    # KeyError if JAX_REF_CONFIGS omits the key.
                    "gfx_arch": ref_cfg["gfx_arch"],
                    # "release" builds the plugin for a ref on PyPI; "nightly"
                    # also builds jax and jaxlib, for refs with no release.
                    "wheel_type": ref_cfg.get("wheel_type", "release"),
                    # Whether the release build uploads the wheels; testing is
                    # run_tests. CI uploads to run-scoped artifacts either way.
                    "publish": release_type
                    in ref_cfg.get("publish_release_types", RELEASE_TYPES),
                    # Whether the release build tests what it published.
                    "run_tests": ref_cfg.get("run_tests", True),
                }
            )

    return matrix


def generate_jax_matrix_for_release_type(
    *,
    release_type: str,
    platform: str,
    python_versions: list[str] | None = None,
    jax_refs: list[str] | None = None,
    build_variant: str = "release",
) -> list[dict[str, str | bool]]:
    if release_type not in RELEASE_TYPES:
        raise ValueError(f"Unknown release_type: {release_type!r}")
    if platform not in ["linux"]:
        raise ValueError(f"Unknown platform: {platform!r}")
    if build_variant not in BUILD_VARIANTS:
        raise ValueError(f"Unknown build_variant: {build_variant!r}")

    # JAX is not supported for BKC releases today, so return an empty matrix.
    # See https://github.com/ROCm/rockrel/issues/88 for context.
    if release_type in ("dev-bkc", "nightly-bkc"):
        return []

    defaults_type = "ci" if is_asan_variant(build_variant) else release_type
    versions = python_versions or _default_python_versions(
        release_type=defaults_type,
        platform=platform,
    )
    refs = jax_refs or _default_jax_refs(
        release_type=defaults_type,
        platform=platform,
    )

    unknown_refs = sorted(set(refs) - set(JAX_REF_CONFIGS))
    if unknown_refs:
        raise ValueError(f"Unknown JAX refs: {unknown_refs!r}")

    return generate_jax_matrix(
        release_type=release_type,
        jax_refs=refs,
        python_versions=versions,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate JAX build matrix")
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
        "--jax-refs",
        type=str,
        default="",
        help=(
            "Comma, semicolon, or whitespace separated list of JAX refs "
            "(default depends on --release-type and --platform)"
        ),
    )
    parser.add_argument(
        "--platform",
        type=str,
        default="linux",
        choices=["linux"],
        help="Platform to generate matrix for (default: linux)",
    )
    parser.add_argument(
        "--release-type",
        type=str,
        default="dev",
        choices=RELEASE_TYPES,
        help="Release type selecting default JAX/Python matrix (default: dev)",
    )
    parser.add_argument(
        "--build-variant",
        default="release",
        choices=BUILD_VARIANTS,
        help="TheRock build variant of the release (default: release)",
    )
    args = parser.parse_args(argv)

    python_versions = _split_values(args.python_versions) or None
    jax_refs = _split_values(args.jax_refs) or None

    matrix = generate_jax_matrix_for_release_type(
        release_type=args.release_type,
        platform=args.platform,
        python_versions=python_versions,
        jax_refs=jax_refs,
        build_variant=args.build_variant,
    )
    gha_set_output({"jax_matrix": json.dumps(matrix)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
