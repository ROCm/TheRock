# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Builds the job matrix for multi_arch_ci_coverage_linux.yml.

COVERAGE_PROJECTS lists the projects coverage CI reports on. A report normally
uses the matching TheRock subproject's coverage option and test matrix entry,
but nested projects can name their build owner and test jobs explicitly.

Environment variables:
  - PROJECTS_TO_TEST: comma-separated project names, case-insensitive. Empty
    selects every project in COVERAGE_PROJECTS.
  - AMDGPU_FAMILIES: comma-separated GPU families to collect coverage on.
  - ROCM_LIBRARIES_SHA: optional full commit SHA for the math-libs build.
  - COVERAGE_ROCM_LIBRARIES_ALL, COVERAGE_ROCM_SYSTEMS_ALL, COVERAGE_ALL: when
    true, add the matching option from GROUP_CMAKE_OPTIONS, and turn hipCCL
    back off for the groups that include it. Report jobs are still generated
    only for the selected projects.

Outputs (written to GITHUB_OUTPUT):
  - coverage_matrix: JSON array with one report job per (project, GPU family).
    Each job's keys are inputs of multi_arch_ci_coverage_report.yml.
  - dist_amdgpu_families: the families, semicolon-separated.
  - families_matrix_json: JSON array of {"amdgpu_family": ...} objects, one
    math-libs build per family.
  - coverage_cmake_options: space-separated CMake options that instrument the
    selected projects and any selected groups, for the math-libs build's
    extra_cmake_options input.
  - external_repo_config: source override for the math-libs build, or empty
    to use TheRock's pinned submodule commit.
"""

import argparse
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

import fetch_test_configurations
from detect_external_repo_config import build_external_repo_config
from github_actions_api import gha_set_output, str2bool

DEFAULT_AMDGPU_FAMILIES = "gfx94X-dcgpu"

# The group options declared in the top-level CMakeLists.txt, keyed by the
# environment variable that turns each one on.
GROUP_CMAKE_OPTIONS = {
    "COVERAGE_ROCM_LIBRARIES_ALL": "-DTHEROCK_COVERAGE_ROCM_LIBRARIES_ALL=ON",
    "COVERAGE_ROCM_SYSTEMS_ALL": "-DTHEROCK_COVERAGE_ROCM_SYSTEMS_ALL=ON",
    "COVERAGE_ALL": "-DTHEROCK_COVERAGE_ALL=ON",
}

# hipCCL is in THEROCK_COVERAGE_ROCM_LIBRARIES_PROJECTS, but its instrumented
# build doesn't link on the CI build image yet. The groups that include it turn
# it back off; an explicit OFF wins over a group option.
HIPCCL_GROUPS = ("COVERAGE_ROCM_LIBRARIES_ALL", "COVERAGE_ALL")
HIPCCL_COVERAGE_OFF = "-DHIPCCL_ENABLE_COVERAGE=OFF"


@dataclass(frozen=True)
class CoverageProject:
    object_globs: tuple[str, ...]
    build_project: str = ""
    test_components: tuple[str, ...] = ()
    include_test_artifacts: bool = False
    ignore_filename_regex: str = ""
    amdgpu_families: tuple[str, ...] = ()


# multi_arch_ci_coverage_linux.yml only builds compiler-runtime and math-libs,
# so every report's objects must be built by the math-libs stage.
COVERAGE_PROJECTS: dict[str, CoverageProject] = {
    "hipBLASLt": CoverageProject(
        ("lib/libhipblaslt.so*",),
        ignore_filename_regex=r"(^|/)projects/hipblaslt/tensilelite/",
    ),
    "hipDNN": CoverageProject(("lib/libhipdnn_backend.so*",)),
    "stinkytofu": CoverageProject(
        (
            # Each executable or extension links its own copy of the static archive.
            "bin/stinkytofu/unit_tests",
            "bin/stinkytofu/stinkytofu-opt",
            "bin/stinkytofu/stinkytofu/_stinkytofu*.so",
            "share/hipblaslt/tensilelite/rocisa/_rocisa*.so",
        ),
        build_project="hipBLASLt",
        include_test_artifacts=True,
        # Report checked-in sources, not StinkyTofu's generated build-tree files.
        ignore_filename_regex=(
            r"(^|/)shared/stinkytofu/(tests|examples)/|(^|/)_deps/"
            r"|(^|/)hipBLASLt/build/tensilelite/rocisa/stinkytofu/"
        ),
        amdgpu_families=("gfx94X-dcgpu",),
    ),
    "tensilelite": CoverageProject(
        (
            "lib/libtensilelite-host.so*",
            # The client-common archive is linked into these installed executables.
            "libexec/hipblaslt/tensilelite/tensilelite-client",
            "bin/hipblaslt-tensilelite/cpu-gemm-driver",
            "bin/hipblaslt-tensilelite/tensilelite-tests",
        ),
        build_project="hipBLASLt",
        test_components=("tensilelite", "tensilelite-common"),
        include_test_artifacts=True,
        # Quick needs the common job because the unit job skips CTest at that tier.
        amdgpu_families=("gfx94X-dcgpu",),
    ),
}


def parse_projects(projects_to_test: str) -> list[str]:
    """Returns the selected COVERAGE_PROJECTS keys, in the order given."""
    keys = {name.lower(): name for name in COVERAGE_PROJECTS}
    names = [name.strip().lower() for name in projects_to_test.split(",")]
    names = list(dict.fromkeys(name for name in names if name))
    if not names:
        return list(COVERAGE_PROJECTS)
    unknown = [name for name in names if name not in keys]
    if unknown:
        raise ValueError(
            f"Unknown coverage project(s): {', '.join(unknown)}. "
            f"Available: {', '.join(COVERAGE_PROJECTS)}."
        )
    return [keys[name] for name in names]


def parse_amdgpu_families(amdgpu_families: str) -> list[str]:
    families = [family.strip() for family in amdgpu_families.split(",")]
    return [family for family in families if family] or [DEFAULT_AMDGPU_FAMILIES]


def parse_group_cmake_options(env: Mapping[str, str]) -> list[str]:
    """Returns the group options whose environment variable is true."""
    options = [
        option
        for env_var, option in GROUP_CMAKE_OPTIONS.items()
        if str2bool(env.get(env_var))
    ]
    if any(str2bool(env.get(env_var)) for env_var in HIPCCL_GROUPS):
        options.append(HIPCCL_COVERAGE_OFF)
    return options


def rocm_libraries_override(sha: str) -> str:
    if not sha:
        return ""
    if not re.fullmatch(r"[0-9a-fA-F]{40}", sha):
        raise ValueError("ROCM_LIBRARIES_SHA must be a full Git commit SHA.")
    return json.dumps(asdict(build_external_repo_config("rocm-libraries", ref=sha)))


def build_outputs(
    projects: list[str],
    amdgpu_families: list[str],
    group_cmake_options: Sequence[str] = (),
) -> dict[str, str]:
    matrix = []
    cmake_options: dict[str, None] = {}
    scheduled_families: set[str] = set()
    for name in projects:
        project = COVERAGE_PROJECTS[name]
        families = []
        for family in amdgpu_families:
            if project.amdgpu_families and family not in project.amdgpu_families:
                supported = ", ".join(project.amdgpu_families)
                print(
                    f"Skipping {name} coverage on {family}; supported: {supported}.",
                    file=sys.stderr,
                )
            else:
                families.append(family)
        if not families:
            continue
        build_project = project.build_project or name
        cmake_options[f"-D{build_project.upper()}_ENABLE_COVERAGE=ON"] = None
        test_components = project.test_components or (name.lower(),)
        test_install_args = dict.fromkeys(
            arg
            for component in test_components
            for arg in fetch_test_configurations.test_matrix[component][
                "fetch_artifact_args"
            ].split()
            if project.include_test_artifacts or arg != "--tests"
        )
        for family in families:
            scheduled_families.add(family)
            matrix.append(
                {
                    "project_name": name.lower(),
                    "test_component": ",".join(test_components),
                    "object_globs": ",".join(project.object_globs),
                    "ignore_filename_regex": project.ignore_filename_regex,
                    "fetch_artifact_args": " ".join(test_install_args),
                    "amdgpu_families": family,
                }
            )
    if not matrix:
        raise ValueError("No coverage projects support the requested GPU families.")
    build_families = [
        family for family in amdgpu_families if family in scheduled_families
    ]
    return {
        "coverage_matrix": json.dumps(matrix),
        "dist_amdgpu_families": ";".join(build_families),
        "families_matrix_json": json.dumps(
            [{"amdgpu_family": family} for family in build_families]
        ),
        "coverage_cmake_options": " ".join((*cmake_options, *group_cmake_options)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--print",
        action="store_true",
        dest="print_outputs",
        help="Print the outputs instead of writing them to GITHUB_OUTPUT",
    )
    args = parser.parse_args(argv)

    try:
        projects = parse_projects(os.getenv("PROJECTS_TO_TEST", ""))
        external_repo_config = rocm_libraries_override(
            os.getenv("ROCM_LIBRARIES_SHA", "")
        )
        outputs = build_outputs(
            projects,
            parse_amdgpu_families(os.getenv("AMDGPU_FAMILIES", "")),
            parse_group_cmake_options(os.environ),
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    outputs["external_repo_config"] = external_repo_config
    if args.print_outputs:
        print(json.dumps(outputs, indent=2))
    else:
        gha_set_output(outputs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
