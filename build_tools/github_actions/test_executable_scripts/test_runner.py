#!/usr/bin/env python3
"""
This is a generic test runner that can test multiple components.
This works on components in rocm-libraries/rocm-systems which use test_categories.yml for test categorization.

Environment variables used:
TEST_COMPONENT: Job name of the component to test (e.g., "miopen", "rocrand", "hiprand")
    This is automatically set by the GitHub Actions workflow from the job_name field.
    The script maps these job names to actual test directory names (e.g., "miopen" -> "MIOpen")
    Defaults to "miopen" if not set.
TEST_TYPE: Standard test category, lowercased and validated before use.
    Defaults to "quick" when unset or empty. Invalid values retain the existing
    error and fallback to "quick". Also selects any component-specific directory.
CTEST_LABELS: Optional comma-separated exact, case-sensitive labels. Match any
    requested label within TEST_TYPE and the existing architecture filters.
    Unset or whitespace-only means no additional filter.
CTEST_LABEL_INCLUDE_REGEX: Optional CTest -L regex selecting a component-manifest
    group within TEST_TYPE and architecture filters. Mutually exclusive with
    CTEST_LABELS.
CTEST_LABEL_EXCLUDE_REGEX: Optional CTest -LE regex ORed into label exclusions
    (used by a component-manifest remainder job to exclude every group's labels).
CTEST_LABEL_DISJOINT_REGEX: Optional regex checked against selected tests' labels
    before running; fails with exit 2 if any selected test carries a matching label.
CTEST_ALLOW_EMPTY: Set to 1/true/yes to exit 0 instead of failing when zero tests
    match the selection (omits --no-tests=error).
TEST_SHARD_MODE: "auto" (existing component behavior), "ctest" (whole CTest entries),
    or "gtest" (cases within every selected entry). Explicit modes use one layer only.
SHARD_INDEX / TOTAL_SHARDS: One-based shard index and positive count; both default to 1.
AMDGPU_FAMILIES: Parsed to extract GPU architecture (e.g., "gfx1151")

The script discovers GPU-specific labels via ctest --print-labels and runs the appropriate tests for the current GPU architecture.
"""

import json
import sys
import subprocess
import re
import os
import platform

import logging
import shlex
from pathlib import Path

THEROCK_BIN_DIR = os.getenv("THEROCK_BIN_DIR")
SCRIPT_DIR = Path(__file__).resolve().parent
THEROCK_DIR = SCRIPT_DIR.parent.parent.parent
VALID_TEST_CATEGORIES = {
    "quick",
    "standard",
    "comprehensive",
    "full",
    # ffm-specific categories
    "ffm-quick",
    "ffm-standard",
    "ffm-comprehensive",
    "ffm-full",
    # emulation categories (AM/rocjitsu)
    "emu-fast",
    "emu-full",
}
# Normalize + validate TEST_TYPE once at module load so all downstream
# consumers (apply_component_overrides at import time, main() at run
# time) see the same lower-cased, validated value. `or "quick"` covers
# both unset env var and explicitly-empty env var (which is what
# GitHub Actions inputs default to when the workflow input is left
# blank). Invalid values fall back to "quick" with an error.
_raw_test_type = os.getenv("TEST_TYPE") or "quick"
TEST_TYPE = _raw_test_type.lower()
if TEST_TYPE not in VALID_TEST_CATEGORIES:
    print(
        f"ERROR: Invalid TEST_TYPE '{_raw_test_type}'. "
        f"Must be one of: {', '.join(sorted(VALID_TEST_CATEGORIES))}. "
        f"Falling back to 'quick'.",
        file=sys.stderr,
    )
    TEST_TYPE = "quick"
# Optional workflow inputs may be empty; trim before applying the default.
TEST_SHARD_MODE = (os.getenv("TEST_SHARD_MODE") or "").strip() or "auto"
AMDGPU_FAMILIES = os.getenv("AMDGPU_FAMILIES")

# Map job names to actual test directory names
# The job names come from TEST_COMPONENT env var (set by GitHub Actions workflow)
# and need to be mapped to the actual directory names in THEROCK_BIN_DIR
COMPONENT_DIR_MAPPING = {
    "miopen": "MIOpen",
    "rocblas": "rocblas",
    "rocsolver": "rocsolver",
    "rocrand": "rocRAND",
    "hiprand": "hipRAND",
    "rocthrust": "rocthrust",
    "rocprim": "rocprim",
    "rocwmma": "rocwmma",
    "hipcub": "hipcub",
    "hipdnn": "hipdnn",
    "hipdnn-samples": "hipdnn_samples",
    "hipdnn-integration-tests": "hipdnn_integration_tests_ctest",
    "miopen_plugin": "miopen_legacy_plugin",
    "miopenprovider": "miopen_plugin",
    "rocsparse": "rocsparse",
    "rocalution": "rocalution",
    "hipsparse": "hipsparse",
    "hipsparselt": "hipsparselt",
    "hipblaslt": "hipblaslt",
    "rocroller": "rocroller",
    "hipblas": "hipblas",
    "hipblasltprovider": "hipblaslt_plugin",
    "hipkernelprovider": "hip_kernel_provider",
    "hiptensor": "hiptensor",
    # Multi-GPU split jobs reuse the single-GPU component's test directory/binary.
    "hipfft-multi-gpu": "hipfft",
    "rocfft-multi-gpu": "rocfft",
    "rocblas-multi-gpu": "rocblas",
    # Add more mappings as needed
}

# Job names (TEST_COMPONENT values) that run the multi-GPU only subset of a
# component's tests. For these, the ctest label queried is "multigpu_<category>"
# (e.g. multigpu_full) instead of the base "<category>" label, so the job selects
# only the multi-GPU tests defined in the component's test_categories.yaml.
MULTI_GPU_COMPONENTS = {"hipfft-multi-gpu", "rocfft-multi-gpu", "rocblas-multi-gpu"}

# Get the test component from environment (required - no default)
test_component_job_name = os.getenv("TEST_COMPONENT")
if not test_component_job_name:
    print(
        "ERROR: TEST_COMPONENT environment variable is required but not set.",
        file=sys.stderr,
    )
    sys.exit(1)

TEST_COMPONENT = COMPONENT_DIR_MAPPING.get(
    test_component_job_name, test_component_job_name
)

# GTest sharding
SHARD_INDEX = os.getenv("SHARD_INDEX", 1)
TOTAL_SHARDS = os.getenv("TOTAL_SHARDS", 1)

# Components whose category label matches MULTIPLE ctest entries (e.g. rocsparse
# registers both *_full_suite and *_ffm-full_suite under the same label). For
# these we must NOT combine the ctest `--tests-information` stride with the
# gtest GTEST_TOTAL_SHARDS sharding: the two axes compound and silently drop
# ~(1 - 1/N) of the suite (only one (entry x gtest-sub-shard) pair runs per
# shard). Instead, shard purely at the gtest case level -- every shard runs all
# ctest entries and gtest splits the cases -- which yields complete, disjoint
# coverage for any number of (gtest-binary) entries. Single-entry components are
# unaffected either way, so this is safe to keep narrowly scoped.
GTEST_ONLY_SHARDING_COMPONENTS = {
    "rocfft",
    # rocRoller's Catch2 suite runs in full on each shard alongside the GTest partition.
    "rocroller",
    "rocsparse",
    "hipsparse",
    "hipsparselt",
    "hipkernelprovider",
    "miopenprovider",
    "miopen",
    "hipdnn-integration-tests",
    "rocwmma",
}

# Per-component, per-GPU-family ctest exclusions (ctest --exclude-regex patterns).
# Structure: { "component": { "gpu_family": ["test_pattern1", "test_pattern2"] } }
COMPONENT_CTEST_EXCLUSIONS = {
    "rocprofiler-systems": {
        "gfx125X-dcgpu": [
            # Known failure of test
            "openmp-fortran-offload-sys-run",
        ],
    },
    "rocprofiler-compute": {
        "gfx125X-dcgpu": [
            # HANG: test_l1_cache_counters hangs on gfx125X-dcgpu, causing other GPU jobs to stall
            # https://github.com/ROCm/TheRock/actions/runs/35898004321/job/107306879895
            "test_l1_cache_counters",
        ],
    },
}

use_gtest_only_sharding = test_component_job_name in GTEST_ONLY_SHARDING_COMPONENTS

# CTest runs serially by default; per-GPU overrides can be added below.
# Example: if AMDGPU_FAMILIES and "gfx1153" in AMDGPU_FAMILIES: ctest_parallel_count = 4
ctest_parallel_count = 1

# CTest per-test timeout (default 2 hours, in seconds)
# There should be a timeout set from component level, but this can be used as an override
ctest_timeout_seconds = 7200

environ_vars = os.environ.copy()

# When THEROCK_CI_DEBUG is on, force enable individual debug options
if environ_vars.get("THEROCK_CI_DEBUG") == "1":
    environ_vars["ROCM_KPACK_DEBUG"] = "1"


def configure_sharding(
    env: dict[str, str],
    *,
    mode: str,
    shard_index: int,
    total_shards: int,
    gtest_only: bool,
) -> bool:
    """Configure child GTest sharding and return whether CTest should shard."""
    if mode not in {"auto", "ctest", "gtest"}:
        raise ValueError("TEST_SHARD_MODE must be auto, ctest, or gtest")
    if not 1 <= shard_index <= total_shards:
        raise ValueError("Require 1 <= SHARD_INDEX <= TOTAL_SHARDS")
    if mode == "ctest":
        # Clear inherited sharding too: these variables otherwise silently
        # discard cases within entries already assigned to a CTest shard.
        for key in (
            "GTEST_SHARD_INDEX",
            "GTEST_TOTAL_SHARDS",
            "GTEST_SHARD_STATUS_FILE",
        ):
            env.pop(key, None)
    else:
        env["GTEST_SHARD_INDEX"] = str(shard_index - 1)
        env["GTEST_TOTAL_SHARDS"] = str(total_shards)
    return mode == "ctest" or (mode == "auto" and not gtest_only)


try:
    SHARD_INDEX = int(SHARD_INDEX)
    TOTAL_SHARDS = int(TOTAL_SHARDS)
    use_ctest_sharding = configure_sharding(
        environ_vars,
        mode=TEST_SHARD_MODE,
        shard_index=SHARD_INDEX,
        total_shards=TOTAL_SHARDS,
        gtest_only=use_gtest_only_sharding,
    )
except ValueError as e:
    print(f"ERROR: Invalid sharding configuration: {e}", file=sys.stderr)
    sys.exit(2)


# Set ROCM_PATH for tests that rely on it
ROCM_PATH = Path(THEROCK_BIN_DIR).resolve().parent
environ_vars["ROCM_PATH"] = str(ROCM_PATH)

# Component-specific ENV VARs/PATHs applied on top of defaults.
#
# - test_dir: The default TEST_DIR for ctest is THEROCK_BIN_DIR/TEST_COMPONENT.
#   If any component needs to override the default TEST_DIR, it can use test_dir
#   by specifying the path parts relative to ROCM_PATH.
#
# - test_dir_by_type: Optional dict mapping TEST_TYPE (test category)
#   -> path components relative to ROCM_PATH. When the
#   current TEST_TYPE matches a key here, this takes precedence over the
#   plain test_dir above. Used when a component installs its ctest
#   fragments under multiple subdirectories and the routing depends on
#   the test tier (e.g. rocwmma: quick/regression run from bin/rocwmma/
#   regression to preserve the per-target emulation regression entries
#   that legacy test_rocwmma.py used).
#
# - additional_env_paths: Additional paths to prepend to the existing PATH,
#   LD_LIBRARY_PATH, etc. The path parts are relative to ROCM_PATH.
#
# - env_prepend_from_therock: Same shape as additional_env_paths, but the path
#   parts are interpreted relative to THEROCK_DIR (the source/build tree
#   checkout root) rather than ROCM_PATH (the install prefix). Use this for
#   components whose tests need to load libraries straight out of the build
#   tree, e.g. rocroller.
#
# - env: Literal environment variables to set (overwriting any inherited value).
#   Values are formatted with str.format() and currently support the placeholder
#   "{rocm_path}", which expands to the absolute ROCM_PATH.
#
# - env_linux: Same shape as env, applied only when RUNNER_OS is Linux.
#   Windows jobs and a local run with RUNNER_OS unset leave these unset.
#
# - ctest_parallel_count: Int. Overrides the module-level ctest_parallel_count
#   default for this component. Use 0 to drop the "--parallel N" flag entirely
#   (i.e. run ctest serially) for components whose tests can't share GPU/host
#   resources safely (e.g. rocprofiler-systems, whose pytest-driven CTests
#   attach to the same profiling backend).
#
# - ctest_verbose: Bool (default True). Controls the ctest "-V" flag. Set to
#   False to drop "-V" for components whose tests emit very large per-test
#   output (e.g. rocprofiler-systems, whose pytest-driven CTests dump
#   instrumented-function listings). "--output-on-failure" is always passed, so
#   failing tests still show their full output; only passing-test noise is
#   suppressed.
COMPONENT_OVERRIDES = {
    # ctest fragments live under libexec, not bin.
    # ctest_parallel pinned to 1: tests are pytest runs that parallelize
    # internally (-n), so concurrent ctest jobs over-subscribe.
    "rocprofiler-compute": {
        "test_dir": ["libexec", "rocprofiler-compute"],
        "additional_env_paths": {
            "PATH": [["bin"]],
            "LD_LIBRARY_PATH": [["lib"]],
        },
        "ctest_parallel": 1,
    },
    # rocprofiler-systems tests are pytest-driven CTests living under
    # share/rocprofiler-systems/tests. They need the rocm bin on PATH so the
    # `rocprofv3` / `rocprof-sys-*` wrappers resolve, plus the example shared
    # libraries on LD_LIBRARY_PATH so instrumented binaries can run.
    # ROCPROFSYS_INSTALL_DIR points the generated test scripts at the install
    # tree.
    "rocprofiler-systems": {
        "test_dir": ["share", "rocprofiler-systems", "tests"],
        "additional_env_paths": {
            "PATH": [["bin"]],
            "LD_LIBRARY_PATH": [
                [
                    "lib",
                    "rocprofiler-systems",
                ],  # Prioritize the bundled Dyninst runtime
                ["share", "rocprofiler-systems", "examples", "lib"],
            ],
        },
        "env": {
            "ROCPROFSYS_INSTALL_DIR": "{rocm_path}",
            # Open MPI bakes its build-time install prefix (the manylinux
            # container path) into its binaries, so plugin/help-file discovery
            # fails outside the container. Override it with the ROCm install
            # tree so MPI-based tests run.
            "OPAL_PREFIX": "{rocm_path}",
            "PRTE_PREFIX": "{rocm_path}",
            "PMIX_PREFIX": "{rocm_path}",
        },
        # rocprofiler-systems tests instrument processes and attach to a shared
        # profiling backend; running them concurrently causes flaky failures.
        # 0 = drop the --parallel flag (ctest runs serially).
        "ctest_parallel_count": 0,
        # pytest-driven CTests dump very large per-test output (instrumented
        # function listings, etc). Drop -V to keep CI logs readable;
        # --output-on-failure still surfaces output for any failing test.
        "ctest_verbose": False,
    },
    # rocwmma installs three independent CTestTestfile.cmake fragments:
    #   bin/rocwmma/             - per-target plain runs + regression_tests
    #   bin/rocwmma/smoke/       - per-target "<target> smoke" emulation
    #   bin/rocwmma/regression/  - per-target "<target> regression" emulation
    #                              + regression_tests
    # Legacy test_rocwmma.py routed TEST_TYPE=quick (and the alias
    # TEST_TYPE=regression, which the module-level validator now folds
    # back to "quick") to the regression fragment so the per-target
    # emulation regression runs (gemm/unit/dlrm) were exercised. Mirror
    # that here so swapping to test_runner.py preserves coverage. Pairs
    # with the rocm-libraries PR that tags the "<target> regression"
    # entries with the `quick` label in bin/rocwmma/regression/
    # CTestTestfile.cmake.
    # Other TEST_TYPEs (standard/comprehensive/full) fall through to the
    # default bin/rocwmma/ fragment, matching legacy behaviour.
    "rocwmma": {
        "test_dir_by_type": {
            "quick": ["bin", "rocwmma", "regression"],
        },
    },
    # rocroller's gtests link against shared libraries that live in the
    # build tree (under THEROCK_DIR/build/...), not in the install prefix,
    # so prepend those build-tree paths to LD_LIBRARY_PATH.
    "rocroller": {
        "env_prepend_from_therock": {
            "LD_LIBRARY_PATH": [
                ["build", "core", "clr", "dist", "lib"],
                ["build", "core", "clr", "dist", "lib", "llvm", "lib"],
                ["build", "math-libs", "BLAS", "rocRoller", "dist", "lib"],
                [
                    "build",
                    "math-libs",
                    "BLAS",
                    "rocRoller",
                    "dist",
                    "lib",
                    "host-math",
                    "lib",
                ],
            ],
        },
    },
    # rocshmem's functional/unit test wrappers run rocshmem_info to auto-detect
    # the backend. rocshmem_info is installed via install(PROGRAMS ...) (not as a
    # target), so it keeps its build-tree RPATH and can't find its shared libs
    # (libamdhip64.so.7, librocm_sysdeps_numa.so.1, ...) in the relocated test
    # artifact. Prepend the install lib dir and the bundled sysdeps lib dir to
    # LD_LIBRARY_PATH so the probe resolves the ROCm runtime + sysdeps libs.
    # (The test binaries themselves install to bin/ as targets and resolve libs
    # via their relocatable RPATH, so this only fixes the backend-detection probe.)
    "rocshmem": {
        "additional_env_paths": {
            "LD_LIBRARY_PATH": [
                ["lib"],
                ["lib", "rocm_sysdeps", "lib"],
            ],
        },
    },
    # Temporary workaround for a known Linux in-tree amdgpu bug. HIP's
    # stream-ordered pool remaps a virtual address and the GPU keeps the old
    # pages. env_linux is applied for every Linux test tier, including the
    # comprehensive suite the nightly runs. Windows is unchanged.
    # Remove these entries once the Linux runners have an amdgpu with the
    # GEM_VA TLB flush fix (fixed in-tree kernel or DKMS).
    # https://github.com/ROCm/rocm-libraries/issues/14873
    # https://github.com/ROCm/rocm-libraries/issues/15600
    "rocsparse": {
        "env_linux": {
            "HIP_MEM_POOL_USE_VM": "0",
        },
    },
    "hipsparse": {
        "env_linux": {
            "HIP_MEM_POOL_USE_VM": "0",
        },
    },
    "rocalution": {
        "env_linux": {
            "HIP_MEM_POOL_USE_VM": "0",
        },
    },
}


def _prepend_env_paths(env, base_path, additional_paths_dict):
    """Prepend paths (relative to base_path) to environment variables."""
    for env_key, path_parts_list in additional_paths_dict.items():
        new_paths = [str(base_path.joinpath(*parts)) for parts in path_parts_list]
        existing_path = env.get(env_key, "")
        env[env_key] = ":".join(filter(None, new_paths + [existing_path]))


def apply_component_overrides(
    job_name,
    test_type,
    rocm_path,
    therock_dir,
    default_test_dir,
    env,
    default_parallel_count,
):
    """Apply component-specific overrides; returns (test_dir, ctest_parallel).

    Precedence for test_dir resolution (highest -> lowest):
      1. test_dir_by_type[test_type] - TEST_TYPE-aware route (e.g. rocwmma
         quick/regression -> bin/rocwmma/regression).
      2. test_dir - fixed override (path parts relative to rocm_path),
         applied regardless of TEST_TYPE (e.g. rocprofiler-compute ->
         libexec/rocprofiler-compute).
      3. default_test_dir - THEROCK_BIN_DIR/TEST_COMPONENT.

    Environment paths:
    - 'additional_env_paths' prepends rocm_path-relative paths to env vars.
    - 'env_prepend_from_therock' prepends therock_dir-relative (build tree)
      paths to env vars. Used by components like rocroller that load shared
      libraries straight out of the build tree.
    - 'env' sets literal environment variables (str.format() with the
      "{rocm_path}" placeholder).
    - 'env_linux' is the same, and is applied only when RUNNER_OS is Linux.

    ctest_parallel: per-component ctest -j override; falls back to
    default_parallel_count when the component does not pin one.
    """
    overrides = COMPONENT_OVERRIDES.get(job_name)
    if not overrides:
        return default_test_dir, default_parallel_count

    test_dir = default_test_dir
    by_type = overrides.get("test_dir_by_type") or {}
    if test_type and test_type in by_type:
        test_dir = str(rocm_path.joinpath(*by_type[test_type]))
    elif "test_dir" in overrides:
        test_dir = str(rocm_path.joinpath(*overrides["test_dir"]))

    _prepend_env_paths(env, rocm_path, overrides.get("additional_env_paths", {}))
    _prepend_env_paths(env, therock_dir, overrides.get("env_prepend_from_therock", {}))
    _apply_literal_env(env, overrides.get("env", {}), rocm_path)
    if os.environ.get("RUNNER_OS", "").lower() == "linux":
        _apply_literal_env(env, overrides.get("env_linux", {}), rocm_path)
    return test_dir, overrides.get("ctest_parallel", default_parallel_count)


def _apply_literal_env(env, mapping, rocm_path):
    """Set literal environment variables. Values may contain {rocm_path}."""
    for env_key, value_template in mapping.items():
        env[env_key] = value_template.format(rocm_path=str(rocm_path))


TEST_DIR = str(Path(THEROCK_BIN_DIR) / TEST_COMPONENT)
TEST_DIR, ctest_parallel_count = apply_component_overrides(
    test_component_job_name,
    TEST_TYPE,
    ROCM_PATH,
    THEROCK_DIR,
    TEST_DIR,
    environ_vars,
    ctest_parallel_count,
)

logging.basicConfig(level=logging.INFO)
##############################################


def find_matching_gpu_arch(gpu_arch: str, available_gpu_archs: set[str]) -> str | None:
    """
    Find the most specific GPU architecture in the set that matches the given GPU.

    Tries in order from most specific to least specific:
    # Example:
    # find_matching_gpu_arch('gfx1151', {'gfx1151', 'gfx115X', 'gfx11X'}) gives 'gfx1151'
    # find_matching_gpu_arch('gfx1151', {'gfx1150', 'gfx94X', 'gfx11X'}) gives 'gfx11X'
    - Wildcard matches (gfx115X, gfx11X, etc.)

    Returns the matching architecture string or None if no match found.
    """
    if gpu_arch in available_gpu_archs:
        return gpu_arch

    # Start matching from the end (gfx115X) and go back till the 5th character (gfx11X)
    # Return the top matching pattern
    for i in range(len(gpu_arch) - 1, 4, -1):
        pattern = gpu_arch[:i] + "X"
        if pattern in available_gpu_archs:
            return pattern

    return None


def parse_ctest_labels(value: str) -> list[str]:
    """Parse a comma-separated list of literal labels, preserving their case."""
    if not value.strip():
        return []
    labels = [label.strip() for label in value.split(",")]
    if any(not label for label in labels):
        raise ValueError("CTEST_LABELS must not contain empty comma-separated entries")
    return list(dict.fromkeys(labels))


def parse_label_regex(value: str, env_name: str) -> str | None:
    """Validate and return a trimmed regex env var, or None when unset/blank."""
    trimmed = value.strip()
    if not trimmed:
        return None
    try:
        re.compile(trimmed)
    except re.error as e:
        raise ValueError(f"Invalid {env_name} regex {trimmed!r}: {e}") from e
    return trimmed


def parse_bool_env(value: str) -> bool:
    """Parse an optional boolean environment variable (1/true/yes)."""
    return value.strip().lower() in {"1", "true", "yes"}


def _entry_labels(entry: dict) -> list[str]:
    """Return the LABELS list from a ctest --show-only=json-v1 test entry."""
    for prop in entry.get("properties", []):
        if prop.get("name") == "LABELS":
            value = prop.get("value")
            if isinstance(value, list):
                return [str(v) for v in value]
            if isinstance(value, str):
                return [v for v in value.split(";") if v]
    return []


def inspect_ctest_inventory(cmd: list[str]) -> list[dict]:
    """Query CTest's unsharded JSON inventory for the given ctest command."""
    inventory_cmd = cmd.copy()
    if "--tests-information" in inventory_cmd:
        stride_pos = inventory_cmd.index("--tests-information")
        del inventory_cmd[stride_pos : stride_pos + 2]
    if "--no-tests=error" in inventory_cmd:
        inventory_cmd.remove("--no-tests=error")
    inventory = subprocess.run(
        inventory_cmd + ["--show-only=json-v1"],
        cwd=THEROCK_DIR,
        env=environ_vars,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(inventory.stdout).get("tests", [])


def check_disjoint_labels(entries: list[dict], disjoint_regex: str) -> None:
    """Raise ValueError if any selected CTest entry carries a label matching disjoint_regex."""
    pattern = re.compile(disjoint_regex)
    overlaps = []
    for entry in entries:
        matched = [label for label in _entry_labels(entry) if pattern.search(label)]
        if matched:
            overlaps.append(f"{entry.get('name', '<unknown>')} ({', '.join(matched)})")
    if overlaps:
        sample = "; ".join(overlaps[:10])
        suffix = f" ... (+{len(overlaps) - 10} more)" if len(overlaps) > 10 else ""
        raise ValueError(
            f"Disjoint group violation: {len(overlaps)} selected test(s) also match "
            f"CTEST_LABEL_DISJOINT_REGEX={disjoint_regex!r}: {sample}{suffix}"
        )


def check_gtest_shard_safety(entries: list[dict]) -> None:
    """Raise ValueError if a gtest-sharded manifest job selects a non-gtest CTest entry."""
    non_gtest = [
        entry.get("name", "<unknown>")
        for entry in entries
        if not any(
            str(arg).startswith("--gtest") for arg in (entry.get("command") or [])
        )
    ]
    if non_gtest:
        sample = ", ".join(non_gtest[:10])
        suffix = f" ... (+{len(non_gtest) - 10} more)" if len(non_gtest) > 10 else ""
        raise ValueError(
            f"GTest-sharded job (TOTAL_SHARDS={TOTAL_SHARDS}) selected {len(non_gtest)} "
            f"non-gtest CTest entry/entries that ignore GTEST_SHARD_INDEX and would run "
            f"in full on every shard: {sample}{suffix}. Set shards = 1 or "
            f"shard_mode = 'ctest' for this job."
        )


def check_available_labels(requested_labels: list[str] | None = None):
    """
    Discover GPU/category labels and validate requested labels in the test directory.

    Parses labels of the form:
    - ex_gpu_{gpu_arch} (e.g. ex_gpu_gfx110X, ex_gpu_gfx950)
    - {category}_exclude, incl. {category}_therock_ci_exclude
      (e.g. quick_exclude, quick_therock_ci_exclude)

    Returns (gpu_archs, exclude_labels) where:
    - gpu_archs is a set of gpu_arch strings (e.g., 'gfx110X', 'gfx115X', 'gfx950')
    - exclude_labels is a set of exclude label strings (e.g., 'quick_exclude', 'standard_exclude')
    """
    test_dir = Path(TEST_DIR)
    if not test_dir.exists() or not test_dir.is_dir():
        print(f"Error: Test directory does not exist: {test_dir}", file=sys.stderr)
        sys.exit(1)

    try:
        list_result = subprocess.run(
            ["ctest", "-N", "--test-dir", str(test_dir)],
            capture_output=True,
            text=True,
            check=True,
        )
        total_tests = sum(
            1
            for line in list_result.stdout.splitlines()
            if re.search(r"Test\s+#\d+:", line)
        )
        if total_tests == 0:
            print(
                f"Error: No tests found in {test_dir}. Cannot run test suite.",
                file=sys.stderr,
            )
            sys.exit(1)

        result = subprocess.run(
            ["ctest", "--print-labels", "--test-dir", str(test_dir)],
            capture_output=True,
            text=True,
            check=True,
        )

        # CTest prints one indented label per line beneath its heading.
        # Do not mistake the heading or test-directory banner for a label.
        available_labels = {
            line.strip()
            for line in result.stdout.splitlines()
            if line.startswith("  ") and line.strip()
        }
        unknown_labels = set(requested_labels or []) - available_labels
        if unknown_labels:
            raise ValueError(
                f"Unknown CTEST_LABELS in {test_dir}: {', '.join(sorted(unknown_labels))}"
            )

        gpu_archs = set()
        exclude_labels = set()
        gpu_prefix = "ex_gpu_"
        exclude_suffix = "_exclude"
        for line in result.stdout.splitlines():
            label = line.strip()
            if label.startswith(gpu_prefix):
                gpu_arch = label[len(gpu_prefix) :]
                if gpu_arch.startswith("gfx"):
                    gpu_archs.add(gpu_arch)
            elif label.endswith(exclude_suffix):
                exclude_labels.add(label)

        return gpu_archs, exclude_labels
    except subprocess.CalledProcessError as e:
        print(f"Error running ctest --print-labels: {e}", file=sys.stderr)
        sys.exit(1)
    except FileNotFoundError:
        print(
            "Error: ctest not found. Make sure CMake/CTest is installed.",
            file=sys.stderr,
        )
        sys.exit(1)


def generate_resource_spec():
    """Generate a CTest resource-spec file for components that ship the
    `generate_resource_spec` helper (currently hipcub, rocthrust, rocprim).

    These components pin each test to a GPU slot via the RESOURCE_GROUPS test
    property, which CTest only honors when a resource spec file is supplied.
    Returns the resource-spec filename to pass to ctest via --resource-spec-file.
    """
    exe_dir = Path(TEST_DIR).resolve()
    exe_name = (
        "generate_resource_spec.exe"
        if platform.system() == "Windows"
        else "generate_resource_spec"
    )
    gen_exe = exe_dir / exe_name
    if not gen_exe.is_file():
        # Component does not use CTest resource allocation; nothing to do.
        return None

    # generate_resource_spec links against the HIP runtime; prepend the ROCm
    # bin/lib dirs so it resolves on every platform (Windows via PATH, Linux
    # via LD_LIBRARY_PATH / RPATH).
    gen_env = environ_vars.copy()
    gen_env["PATH"] = os.pathsep.join(
        filter(None, [str(Path(THEROCK_BIN_DIR).resolve()), gen_env.get("PATH", "")])
    )
    gen_env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, [str(ROCM_PATH / "lib"), gen_env.get("LD_LIBRARY_PATH", "")])
    )

    # Write resources.json into the test dir and pass it to ctest as a bare
    # name; ctest changes into --test-dir, so it resolves to the same file.
    resource_spec_file = "resources.json"
    gen_cmd = [str(gen_exe), str(exe_dir / resource_spec_file)]
    logging.info(f"++ Exec [{THEROCK_DIR}]$ {shlex.join(gen_cmd)}")
    try:
        subprocess.run(gen_cmd, cwd=THEROCK_DIR, check=True, env=gen_env)
    except subprocess.CalledProcessError as e:
        print(
            f"Error generating CTest resource spec via {gen_exe}: {e}",
            file=sys.stderr,
        )
        sys.exit(1)
    return resource_spec_file


def build_ctest_command(
    category,
    gpu_arch,
    available_gpu_archs,
    exclude_labels,
    resource_spec_file=None,
    amdgpu_families=None,
    *,
    ctest_labels: list[str] | None = None,
    label_include_regex: str | None = None,
    label_exclude_regex: str | None = None,
    allow_empty: bool = False,
):
    """
    Build the appropriate ctest command based on the category and GPU architecture.

    Returns a list of command arguments suitable for subprocess.run()
    """
    cmd = ["ctest"]

    # Collect all exclude patterns into a list so they can be combined into
    # a single -LE regex.  Multiple -LE flags are ANDed by ctest, which would
    # only exclude tests matching ALL patterns.  We need OR semantics instead.
    le_patterns = []
    # Multi-GPU split components select the namespaced "multigpu_<category>" label
    # (e.g. multigpu_full) so they run only the multi-GPU subset defined in the
    # component's test_categories.yaml. Single-GPU jobs use the base "<category>"
    # label, which (thanks to ^...$ anchoring below) never matches multigpu_* tests.
    if test_component_job_name in MULTI_GPU_COMPONENTS:
        primary_label = f"multigpu_{category}"
    else:
        primary_label = category
    include_labels = [primary_label]

    # Exclude {primary_label}_exclude and {primary_label}_therock_ci_exclude when present.
    for category_exclude_label in (
        f"{primary_label}_exclude",
        f"{primary_label}_therock_ci_exclude",
    ):
        if category_exclude_label in exclude_labels:
            le_patterns.append(re.escape(category_exclude_label))
            print(f"# Excluding tests with label: {category_exclude_label}")

    if gpu_arch.lower() in ["generic", "none", ""]:
        le_patterns.append("ex_gpu")
    else:
        # Find the appropriate GPU suite
        matching_arch = find_matching_gpu_arch(gpu_arch, available_gpu_archs)

        if matching_arch:
            gpu_label = f"ex_gpu_{matching_arch}"
            include_labels.append(gpu_label)
            print(f"# Using GPU suite label: {gpu_label}")
        else:
            le_patterns.append("ex_gpu")
            print(f"# No GPU suite found for {gpu_arch}, excluding all ex_gpu tests")

    # Add label options together for readability: -L ... -LE ...
    # Anchor each include label with ^...$ so ctest matches it exactly. ctest's
    # -L uses partial regex matching, so an unanchored "-L full" also matches
    # labels that merely contain "full" (e.g. "multigpu_full", "ffm-full"),
    # which would wrongly pull those suites into the run.
    for label in include_labels:
        cmd.extend(["-L", f"^{re.escape(label)}$"])
    if ctest_labels and label_include_regex:
        raise ValueError("Cannot combine CTEST_LABELS and CTEST_LABEL_INCLUDE_REGEX")
    if ctest_labels:
        # OR the bundle labels in one expression. Separate -L arguments AND
        # this selection with the category and GPU labels above.
        label_pattern = "|".join(re.escape(label) for label in ctest_labels)
        cmd.extend(["-L", f"^({label_pattern})$"])
    elif label_include_regex:
        cmd.extend(["-L", label_include_regex])
    if label_exclude_regex:
        le_patterns.append(label_exclude_regex)
    if le_patterns:
        cmd.extend(["-LE", "|".join(le_patterns)])

    # Add common ctest parameters
    cmd.append("--output-on-failure")
    # Validate the final selection after labels, exclusions, and sharding
    # unless the caller explicitly allows an empty match.
    if not allow_empty:
        cmd.append("--no-tests=error")

    # ctest_parallel_count is the module-level default (arch-tuned). Components
    # can override it via COMPONENT_OVERRIDES[...]["ctest_parallel_count"];
    # a value of 0 means "drop --parallel entirely" (serial execution).
    component_parallel_count = COMPONENT_OVERRIDES.get(test_component_job_name, {}).get(
        "ctest_parallel_count", ctest_parallel_count
    )
    if component_parallel_count > 0:
        cmd.extend(["--parallel", f"{component_parallel_count}"])

    cmd.extend(
        [
            "--timeout",
            str(ctest_timeout_seconds),
            "--test-dir",
            TEST_DIR,
        ]
    )

    # -V prints full stdout for every test (pass or fail). Components can opt
    # out via COMPONENT_OVERRIDES[...]["ctest_verbose"] = False when their
    # per-test output is too large for readable CI logs; --output-on-failure
    # (added above) still surfaces output for failing tests.
    component_verbose = COMPONENT_OVERRIDES.get(test_component_job_name, {}).get(
        "ctest_verbose", True
    )
    if component_verbose:
        cmd.append("-V")

    # Explicit modes shard at only one layer. Auto retains the component's
    # existing behavior until its caller opts into an explicit mode.
    if use_ctest_sharding:
        cmd.extend(["--tests-information", f"{SHARD_INDEX},,{TOTAL_SHARDS}"])

    # Constrain GPU tests to the available GPU slots when the component
    # provides a resource spec. Without this, RESOURCE_GROUPS properties are
    # ignored and GPU tests run unconstrained under --parallel.
    if resource_spec_file:
        cmd.extend(["--resource-spec-file", resource_spec_file])

    # Apply per-component, per-GPU-family ctest exclusions via --exclude-regex.
    ctest_exclusions = COMPONENT_CTEST_EXCLUSIONS.get(test_component_job_name, {})
    if amdgpu_families and amdgpu_families in ctest_exclusions:
        exclude_patterns = ctest_exclusions[amdgpu_families]
        if exclude_patterns:
            cmd.extend(["--exclude-regex", "|".join(exclude_patterns)])
            print(f"# Excluding ctest tests by regex: {exclude_patterns}")

    return cmd


def main():
    # TEST_TYPE was normalized + validated at module load.
    category = TEST_TYPE
    try:
        ctest_labels = parse_ctest_labels(os.getenv("CTEST_LABELS", ""))
        label_include_regex = parse_label_regex(
            os.getenv("CTEST_LABEL_INCLUDE_REGEX", ""), "CTEST_LABEL_INCLUDE_REGEX"
        )
        label_exclude_regex = parse_label_regex(
            os.getenv("CTEST_LABEL_EXCLUDE_REGEX", ""), "CTEST_LABEL_EXCLUDE_REGEX"
        )
        label_disjoint_regex = parse_label_regex(
            os.getenv("CTEST_LABEL_DISJOINT_REGEX", ""), "CTEST_LABEL_DISJOINT_REGEX"
        )
        if ctest_labels and label_include_regex:
            raise ValueError(
                "Cannot combine CTEST_LABELS and CTEST_LABEL_INCLUDE_REGEX"
            )
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    allow_empty = parse_bool_env(os.getenv("CTEST_ALLOW_EMPTY", ""))

    # Use AMDGPU_FAMILIES from environment variable, extract gfx<xxx> part
    gpu_arch = ""
    if AMDGPU_FAMILIES:
        # Extract gfx<xxx> pattern from AMDGPU_FAMILIES string
        # Pattern matches: gfx followed by alphanumeric characters (e.g., gfx1151, gfx950, gfx11X)
        match = re.search(r"gfx[0-9a-zA-Z]+", AMDGPU_FAMILIES)
        if match:
            gpu_arch = match.group(0)
        else:
            print(
                f"# Warning: Could not extract GPU architecture from AMDGPU_FAMILIES='{AMDGPU_FAMILIES}', using default '{gpu_arch}'"
            )

    print(f"# TEST_COMPONENT: {test_component_job_name} -> Test Directory: {TEST_DIR}")
    print(f"# TEST_TYPE: {TEST_TYPE}")
    print(f"# CTEST_LABELS: {', '.join(ctest_labels) if ctest_labels else '(all)'}")
    if label_include_regex:
        print(f"# CTEST_LABEL_INCLUDE_REGEX: {label_include_regex}")
    if label_exclude_regex:
        print(f"# CTEST_LABEL_EXCLUDE_REGEX: {label_exclude_regex}")
    if label_disjoint_regex:
        print(f"# CTEST_LABEL_DISJOINT_REGEX: {label_disjoint_regex}")
    if allow_empty:
        print("# CTEST_ALLOW_EMPTY: 1")
    print(f"# TEST_SHARD_MODE: {TEST_SHARD_MODE} ({SHARD_INDEX}/{TOTAL_SHARDS})")
    print(f"# AMDGPU_FAMILIES: {AMDGPU_FAMILIES} -> GPU Architecture: {gpu_arch}")
    print()

    # Discover available labels from ctest
    print("# Discovering available test labels...")
    try:
        available_gpu_archs, exclude_labels = check_available_labels(ctest_labels)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    if available_gpu_archs:
        print(f"# Found {len(available_gpu_archs)} GPU suite test(s)")
        print(f"# Available GPU architectures: {sorted(available_gpu_archs)}")
    else:
        print("# Warning: No GPU specific test suites available")
    if exclude_labels:
        print(f"# Found exclude labels: {sorted(exclude_labels)}")
    print()

    # Generate a CTest resource-spec file when the component provides the
    # generate_resource_spec helper. Without a spec, CTest ignores each test's
    # RESOURCE_GROUPS property and would run GPU tests unconstrained.
    resource_spec_file = generate_resource_spec()

    # Build the ctest command
    cmd = build_ctest_command(
        category,
        gpu_arch,
        available_gpu_archs,
        exclude_labels,
        resource_spec_file,
        AMDGPU_FAMILIES,
        ctest_labels=ctest_labels,
        label_include_regex=label_include_regex,
        label_exclude_regex=label_exclude_regex,
        allow_empty=allow_empty,
    )

    # Execute the command
    manifest_filtered = bool(label_include_regex or label_exclude_regex)
    need_gtest_safety_check = (
        manifest_filtered and TOTAL_SHARDS > 1 and not use_ctest_sharding
    )
    need_ctest_shard_check = use_ctest_sharding and TOTAL_SHARDS > 1
    need_inventory = (
        need_ctest_shard_check
        or bool(label_disjoint_regex)
        or allow_empty
        or need_gtest_safety_check
    )
    try:
        if need_inventory:
            entries = inspect_ctest_inventory(cmd)
            entry_count = len(entries)
            if entry_count == 0 and allow_empty:
                print(
                    "# No tests matched selection; exiting 0 because CTEST_ALLOW_EMPTY is set."
                )
                return 0
            if label_disjoint_regex:
                try:
                    check_disjoint_labels(entries, label_disjoint_regex)
                except ValueError as e:
                    print(f"::error::{e}", file=sys.stderr)
                    return 2
            if need_gtest_safety_check:
                try:
                    check_gtest_shard_safety(entries)
                except ValueError as e:
                    print(f"::error::{e}", file=sys.stderr)
                    return 2
            if need_ctest_shard_check:
                stride_pos = cmd.index("--tests-information")
                if TEST_SHARD_MODE == "auto" and entry_count == 1:
                    # Legacy single-entry jobs (such as rocBLAS) rely on GTest
                    # partitioning the entry on every shard, including later ones.
                    del cmd[stride_pos : stride_pos + 2]
                elif SHARD_INDEX > entry_count:
                    raise ValueError(
                        f"No tests were found for shard {SHARD_INDEX}/{TOTAL_SHARDS}: "
                        f"only {entry_count} CTest entries match the selection"
                    )
        print(f"# Running: {' '.join(cmd)}")
        print()
        logging.info(f"++ Exec [{THEROCK_DIR}]$ {shlex.join(cmd)}")
        result = subprocess.run(cmd, cwd=THEROCK_DIR, env=environ_vars, check=False)
        return result.returncode
    except Exception as e:
        print(f"Error running ctest: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
