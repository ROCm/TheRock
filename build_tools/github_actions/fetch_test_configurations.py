# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
This script determines what test configurations to run.

Outputs (written to $GITHUB_OUTPUT):
  - sanity_component: JSON object for sanity, or null when excluded. When
    selected, sanity must pass before other components run. Its ``test_runner``
    field is non-empty only on GPU runners.
  - components: JSON array of component configs for the regular test matrix
    (excludes sanity, which is output separately above).
  - platform: lowercase OS name derived from RUNNER_OS.

Required environment variables:
  - RUNNER_OS (https://docs.github.com/en/actions/how-tos/writing-workflows/choosing-what-your-workflow-does/store-information-in-variables#detecting-the-operating-system)
"""

import argparse
import ast
import json
import logging
import os
import platform as platform_module
import shlex
import sys
from collections.abc import Collection
from functools import cache
from pathlib import Path

# build_tools/, for _therock_utils.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _therock_utils.build_topology import get_topology

from github_actions_api import *
from amdgpu_family_matrix import (
    APPTAINER_POOL_KEYS,
    MULTI_GPU_POOL_NAMES,
    MULTI_GPU_RUNNER_KEYS,
    ROCJITSU_DEFAULT_TIMEOUT_MULTIPLIER,
    get_all_families_for_trigger_types,
    get_cpu_test_runner,
    get_rocjitsu_test_runner,
    pool_with_apptainer,
    select_weighted_label,
)

logging.basicConfig(level=logging.INFO)

# Note: these paths are relative to the repository root. We could make that
# more explicit, or use absolute paths.
SCRIPT_DIR = Path("./build_tools/github_actions/test_executable_scripts")
OUTPUT_ARTIFACTS_DIR = Path(os.environ.get("OUTPUT_ARTIFACTS_DIR", "build"))


def _get_script_path(script_name: str) -> str:
    # Convert to posix (using `/` instead of `\\`) so test workflows can use
    # 'bash' as the shell on Linux and Windows.
    return (SCRIPT_DIR / script_name).as_posix()


def _get_artifact_path(artifact_path: str) -> str:
    # Convert to posix (using `/` instead of `\\`) so test workflows can use
    # 'bash' as the shell on Linux and Windows.
    return (OUTPUT_ARTIFACTS_DIR / artifact_path).as_posix()


# Maps a group label (the part after "test:") to the individual test matrix
# keys it expands to. Use this when a single label should select multiple
# related jobs without relying on name-prefix inference.
TEST_LABEL_GROUPS: dict[str, list[str]] = {
    "rocgdb": ["rocgdb-cpu", "rocgdb-gpu"],
    "tensilelite": ["tensilelite", "tensilelite-common"],
}


# Test targets the build topology cannot place by name: ctest targets, split
# jobs, and suites named after the thing under test rather than the artifact
# carrying it. Everything else has its stage derived, so this is the only
# hand-maintained half. A target missing from both halves drops out of every
# partial build, so the mapping is required to be total.
TEST_ONLY_TARGET_STAGES: dict[str, str] = {
    "rocgdb-cpu": "debug-tools",  # split job
    "rocgdb-gpu": "debug-tools",  # split job
    "hipthreads_examples": "math-libs",  # ctest target
    "miopen-dbsync": "math-libs",  # ctest target
    "tensilelite": "math-libs",  # ships inside hipBLASLt
    "tensilelite-common": "math-libs",  # ships inside hipBLASLt
    "libhipcxx_amdclang": "math-libs",  # libhipcxx test mode
    "libhipcxx_hiprtc": "math-libs",  # libhipcxx test mode
    "hipdnn_install": "math-libs",  # consumes the hipdnn artifact
    "hipdnn-cudnn-samples": "math-libs",  # consumes the hipdnn artifact
}

# Exempt from that totality: sanity is gated on no one stage, and the
# availability check skips it.
UNATTRIBUTED_TEST_SELECTORS: frozenset[str] = frozenset({"sanity"})


@cache
def _stage_test_components() -> dict[str, tuple[str, ...]]:
    """Map each build stage to the test components it can run.

    Derived from the build topology rather than hand-maintained, so it cannot
    name a stage that does not exist or miss one that does. Keyed the way the
    selector matches: a job's base_project when it declares one, else its own
    name.
    """
    topology = get_topology()
    aliases = topology.get_alias_to_artifact_map()
    result: dict[str, set[str]] = {}
    for key, entry in test_matrix.items():
        for target in {key, entry.get("base_project", key)}:
            stage = TEST_ONLY_TARGET_STAGES.get(target)
            if stage is None:
                artifact = aliases.get(target.lower())
                stage = topology.get_stage_for_artifact(artifact) if artifact else None
            if stage:
                result.setdefault(stage, set()).add(target)
    return {stage: tuple(sorted(targets)) for stage, targets in result.items()}


def components_for_stages(build_stages: Collection[str]) -> list[str]:
    """The test components the given build stages can run, sorted."""
    allowed: set[str] = set()
    for stage in build_stages:
        allowed.update(_stage_test_components().get(stage, ()))
    return sorted(allowed)


def testable_components(skip_stages: Collection[str]) -> list[str]:
    """The components this run has artifacts for, or [] when nothing is missing.

    skip_stages names the stages that were neither built nor copied from a
    baseline, so the complement is what exists. Deriving the ceiling from it
    keeps the build and the tests reading the same signal instead of a second
    input that could disagree with it.
    """
    skipped = {s for s in skip_stages if s}
    if not skipped:
        return []
    return components_for_stages(
        [s for s in get_topology().build_stages if s not in skipped]
    )


# Keys on a test_matrix entry that only drive the filtering in
# compute_test_configurations(). Nothing downstream reads them, and they are
# repeated for every component, so they are dropped before the configs are
# handed back to the workflows. "platform" is deliberately kept: it is cheap
# and makes a serialized config self-describing when debugging a run.
_INTERNAL_ONLY_KEYS = frozenset(
    {
        "exclude_family",
        "include_family",
        "multi_gpu",
        "skip_build_variant",
        "skip_stages",
        "test_types",
        "total_shards_dict",
    }
)


def _strip_internal_keys(component: dict) -> dict:
    return {k: v for k, v in component.items() if k not in _INTERNAL_ONLY_KEYS}


def _parse_test_labels(raw: str) -> list[str]:
    """Parse the TEST_LABELS environment variable into a list of strings.

    Accepts either Python list literal syntax (e.g. '["test:rocblas"]') or a
    plain comma-separated string (e.g. 'test:rocblas,test:hipblas').  The
    latter is friendlier for manual workflow_dispatch runs where users are
    unlikely to type valid Python list syntax.
    """
    raw = raw.strip()
    if not raw or raw == "[]":
        return []

    # If it looks like a Python list literal, try ast.literal_eval first.
    if raw.startswith("["):
        try:
            result = ast.literal_eval(raw)
            if isinstance(result, list):
                return [str(item) for item in result]
        except (ValueError, SyntaxError) as exc:
            raise ValueError(
                f"TEST_LABELS looks like a Python list but could not be parsed: {raw!r}. "
                f'Expected format: \'["test:rocblas", "test:hipblas"]\' (Python list literal) '
                f"or 'test:rocblas,test:hipblas' (comma-separated string). "
                f"Original error: {exc}"
            ) from exc

    # Fall back to comma-separated string parsing.
    return [item.strip() for item in raw.split(",") if item.strip()]


# Base container options applied to all Linux containers
# --user 0:0 - Running as root, by recommendation of GitHub: https://docs.github.com/en/actions/reference/workflows-and-actions/dockerfile-support#user
# --ulimit memlock=-1:-1 - Prevents memory allocation issues with ROCm inside container
# --ulimit nofile=1048576:1048576 - Increase open file limit for RCCL
_BASE_CONTAINER_OPTIONS = [
    "--user 0:0",
    "--ulimit memlock=-1:-1",
    "--ulimit nofile=1048576:1048576",
]

# GPU-specific container options per platform (only applied when linux_cpu_runner != True)
# linux:
#   --security-opt seccomp=unconfined - enables memory mapping and device ioctls needed by ROCm/HPC GPU workloads
#   --group-add video - Grants access to GPU video group
#   --device /dev/kfd - AMD KFD device for GPU compute
#   --device /dev/dri - Direct Rendering Infrastructure devices
#   --group-add 993,992,110 - Additional GPU-related groups
#   --env-file /etc/podinfo/gha-gpu-isolation-settings - Required for GPU isolation on OSSCI MIXXX runners
#   -e ROCR_VISIBLE_DEVICES - Pass host's GPU isolation env var to container (used on ARC runners)
# wsl: the GPU is only /dev/dxg (no /dev/kfd or /dev/dri), with its driver
#   libraries in /usr/lib/wsl on the host.
_GPU_CONTAINER_OPTIONS = {
    "linux": [
        "--security-opt seccomp=unconfined",
        "--group-add video",
        "--device /dev/kfd",
        "--device /dev/dri",
        "--group-add 993",
        "--group-add 992",
        "--group-add 110",
        "--env-file /etc/podinfo/gha-gpu-isolation-settings",
        "-e ROCR_VISIBLE_DEVICES",
        "-e KUBE_CPU_REQUEST",
    ],
    "wsl": [
        "--device /dev/dxg",
        "-v /usr/lib/wsl:/usr/lib/wsl",
        "-e LD_LIBRARY_PATH=/usr/lib/wsl/lib",
    ],
}

# Emulated jobs ("<component> (rocjitsu)") run a component's tests on the Linux
# build under the rocjitsu GPU emulator on a CPU runner, many times slower than
# a GPU. Per-test timeouts stretch by the family's timeout multiplier, but each
# job keeps the component's step timeout so nothing runs forever: the work is
# split over more shards instead (see _rocjitsu_total_shards).
#
# run_under_rocjitsu.py gets the step timeout less this margin, so it can stop a
# slow batch and report the rest before the step itself times out.
_ROCJITSU_BUDGET_MARGIN_MINUTES = 5


_TEST_TIERS = ["quick", "standard", "comprehensive", "full"]


def _rocjitsu_test_type(block: dict, run_test_type: str, job_name: str) -> str | None:
    """The tier an emulated job runs: the run's tier, capped by the block's test_types.

    Returns the deepest tier the component allows under emulation that is no
    deeper than the run's tier, or None if the component allows none of them
    (so no emulated job is scheduled). test_types defaults to ["quick"].
    """
    allowed = block.get("test_types", ["quick"])
    unknown = set(allowed) - set(_TEST_TIERS)
    if unknown:
        raise ValueError(f"{job_name}: unknown rocjitsu test_types {sorted(unknown)}")
    depth = _TEST_TIERS.index(run_test_type) if run_test_type in _TEST_TIERS else 0
    eligible = [tier for tier in _TEST_TIERS[: depth + 1] if tier in allowed]
    return eligible[-1] if eligible else None


def _rocjitsu_total_shards(block: dict, test_type: str, job_name: str) -> int:
    """Shards for an emulated job: the block's total_shards for this tier.

    total_shards is a count, or a map from tier to count when deeper tiers need
    more shards. Unlike hardware jobs, quick may use several: emulated shards
    run on elastic CPU runners, not scarce GPUs, and each still fits the quick
    time budget. There is no derived default: a test script that ignores
    SHARD_INDEX and TOTAL_SHARDS would run its whole suite in every shard. See
    "Opting in a component" in docs/development/rocjitsu_emulated_tests.md.
    """
    shards = block.get("total_shards")
    if isinstance(shards, dict):
        shards = shards.get(test_type)
    if shards is None:
        raise ValueError(
            f"{job_name} has a rocjitsu block but no total_shards for the "
            f"{test_type} tier"
        )
    return shards


def _rocjitsu_test_script(
    test_script: str,
    rocjitsu_config: str,
    batches: int = 1,
    timeout_multiplier: int = 1,
    time_budget_minutes: int | None = None,
    parallel: int = 1,
) -> str:
    """Run test_script, and every process it starts, on the emulated GPU.

    See run_under_rocjitsu.py, which also explains `batches`, `parallel`,
    `timeout_multiplier`, and `time_budget_minutes`.
    """
    budget = (
        f"--time-budget-minutes {time_budget_minutes} "
        if time_budget_minutes is not None
        else ""
    )
    parallel_arg = f"--parallel {parallel} " if parallel > 1 else ""
    return (
        f"python {_get_script_path('run_under_rocjitsu.py')} "
        f"--config {shlex.quote(rocjitsu_config)} --batches {batches} "
        f"{parallel_arg}--timeout-multiplier {timeout_multiplier} {budget}"
        f"--script {shlex.quote(test_script)}"
    )


def _derive_rocjitsu_job(
    component: dict,
    *,
    family_info: dict,
    run_test_type: str,
    build_variant: str,
) -> dict | None:
    """The "<component> (rocjitsu)" CPU-runner job for one component, or None.

    component is a test_matrix entry with a "rocjitsu" block, and family_info
    the family's Linux entry in the family matrix (with its rocjitsu-config).
    Returns None when no block tier fits the run's tier or the build variant
    has no emulation runner (ASAN).
    """
    block = component["rocjitsu"]
    job_name = component["job_name"]
    runner = get_rocjitsu_test_runner(
        family_info,
        build_variant=build_variant,
        pool=block.get("cpu_runner_pool", "sanitizer"),
    )
    tier = _rocjitsu_test_type(block, run_test_type, job_name)
    if not runner or tier is None:
        return None
    config = family_info["rocjitsu-config"]
    multiplier = family_info.get(
        "rocjitsu-timeout-multiplier", ROCJITSU_DEFAULT_TIMEOUT_MULTIPLIER
    )
    timeout_minutes = block.get("timeout_minutes", component["timeout_minutes"])
    total_shards = _rocjitsu_total_shards(block, tier, job_name)
    job = {
        **_common_settings,
        "job_name": f"{job_name} (rocjitsu)",
        # test_component.yml runs this component's tests under its own name.
        "test_component": job_name,
        "fetch_artifact_args": f"{component['fetch_artifact_args']} --rocjitsu",
        "timeout_minutes": timeout_minutes,
        "test_script": _rocjitsu_test_script(
            block.get("test_script", component["test_script"]),
            config,
            batches=block.get("batches", 1),
            parallel=block.get("parallel", 1),
            timeout_multiplier=multiplier,
            time_budget_minutes=max(
                timeout_minutes - _ROCJITSU_BUDGET_MARGIN_MINUTES, 1
            ),
        ),
        "platform": ["linux"],
        "linux_cpu_runner": True,
        "test_runner": runner,
        # The test category, e.g. "rocjitsu-standard" once a component defines
        # emulation-tuned categories; the tier itself until then.
        "test_type": block.get("test_categories", {}).get(tier, tier),
        "total_shards": total_shards,
        "shard_arr": [i + 1 for i in range(total_shards)],
        "rocjitsu_config": config,
        # Advisory until the component's block sets gating, so emulating a
        # family never turns its emulated tests into a blocking check.
        "expect_failure": not block.get("gating", False),
    }
    for key in (
        "additional_requirements_files",
        "container_image",
        "container_options",
    ):
        if key in component:
            job[key] = component[key]
    return job


# Options that Apptainer-backed runners do not support: they always run as the
# invoking user and cannot grant capabilities, so requesting them fails the job.
_APPTAINER_FAMILIES = ["gfx125X-dcgpu"]
# Only use: container options. A job whose runner is one of these labels drops
# --user 0:0 and --cap-add. This list does not choose the runner; the draw pool
# is read from the config file. gfx950 also has OSSCI Docker runners, so those
# options stay for an OSSCI Docker runner.
_APPTAINER_RUNNER_LABELS = [
    "linux-gfx950-1gpu-crusoe-rocm",
    "linux-gfx950-8gpu-crusoe-rocm",
]
_APPTAINER_UNSUPPORTED_OPTIONS = [
    "--user 0:0",  # _BASE_CONTAINER_OPTIONS: root inside the container
    "--cap-add SYS_MODULE",  # sanity: amd-smi reads kernel modules
    "--cap-add=SYS_PTRACE",  # rocgdb, rocprofiler-sdk: ptrace other processes
    "--cap-add=PERFMON",  # rocprofiler-systems: perf_event sampling
]
# A 1-GPU job on these labels cannot see the node's other GPUs, so components
# that need them run on the same cluster's whole-node label instead.
_APPTAINER_WHOLE_NODE_LABELS = {
    "linux-gfx950-1gpu-crusoe-rocm": "linux-gfx950-8gpu-crusoe-rocm",
}
# Extra options per job on _APPTAINER_RUNNER_LABELS. Crusoe nodes are VMs: the
# kernel-replay pageable copy runs ~3 GB/s there (hipMemcpy itself 42-57 GB/s).
_APPTAINER_JOB_OPTIONS = {
    "rocprofiler-sdk": ["-e ROCPROFILER_KR_MIN_SNAP_GBPS=2"],
}
# Labels that pool draws skip for these jobs (single-GPU draws only; a manual run
# can still pick them). Every entry is temporary: its TODO names the issue that
# decides when it can be removed.
# Same strings as _APPTAINER_RUNNER_LABELS, but a separate list used only here.
_CRUSOE_LABELS = ["linux-gfx950-1gpu-crusoe-rocm", "linux-gfx950-8gpu-crusoe-rocm"]
_POOL_EXCLUDED_LABELS = {
    # Managed-memory / KFD SVM tests: SVM is off on Crusoe (amdgpu 6.16.13;
    # OSSCI 6.19.14 passes).
    # TODO(#10157, ITAISE-3492): remove once the tests pass on Crusoe.
    "hip-tests": _CRUSOE_LABELS,
    "libhipcxx_amdclang": _CRUSOE_LABELS,
    "rocprofiler-systems": _CRUSOE_LABELS,
    # GetGpuCpuLinks* cannot read other GPUs' KFD topology under the per-GPU
    # device cgroup. TODO(ROCm/rocm-systems#16410): remove once amdsmi is fixed.
    "amdsmi": _CRUSOE_LABELS,
}


def _build_container_options(
    job_config: dict,
    platform: str,
    amdgpu_families: str = "",
    apptainer_labels: Collection[str] = _APPTAINER_RUNNER_LABELS,
) -> dict:
    """
    Build the final container_options string by concatenating base, GPU, and job-specific options.

    Args:
        job_config: The job configuration dictionary. Its multi_gpu_runner or
            test_runner label also decides whether Apptainer options apply.
        platform: The platform (e.g., "linux", "windows", "wsl")
        amdgpu_families: The AMDGPU family string being tested
            (e.g. "gfx950-dcgpu", "gfx125X-dcgpu")
        apptainer_labels: Runner labels backed by Apptainer
            (e.g. "linux-gfx950-1gpu-crusoe-rocm",
            "linux-gfx950-8gpu-crusoe-rocm")

    Returns:
        The modified job_config with updated container_options
    """
    # Containers are Linux-only, including WSL (test_component.yml gates
    # container.image on platform != 'windows'). On Windows, collapse
    # container_options to an empty string so
    # `options: ${{ fromJSON(...).container_options }}` doesn't evaluate to a
    # YAML sequence and fail template parsing.
    if platform not in _GPU_CONTAINER_OPTIONS:
        job_config["container_options"] = ""
        return job_config

    # Start with base options (always applied on Linux)
    options_parts = _BASE_CONTAINER_OPTIONS.copy()

    # Add GPU-specific options unless this is a CPU-only runner
    if not job_config.get("linux_cpu_runner", False):
        options_parts.extend(_GPU_CONTAINER_OPTIONS[platform])

    # Add any job-specific container options
    if "container_options" in job_config:
        options_parts.extend(job_config["container_options"])

    # Same runner choice as test_runs_on in test_artifacts.yml
    runner = job_config.get("multi_gpu_runner") or job_config.get("test_runner")

    # Drop options the Apptainer runners for this family or label do not support.
    # CPU-only jobs run on docker runners whatever the family, so keep theirs.
    if (
        not job_config.get("linux_cpu_runner", False)
        and any(family in amdgpu_families for family in _APPTAINER_FAMILIES)
    ) or runner in apptainer_labels:
        options_parts = [
            opt for opt in options_parts if opt not in _APPTAINER_UNSUPPORTED_OPTIONS
        ]
    if runner in apptainer_labels:
        options_parts.extend(_APPTAINER_JOB_OPTIONS.get(job_config.get("job_name"), []))

    # Concatenate all parts with a space separator
    job_config["container_options"] = " ".join(options_parts)

    return job_config


def _family_matches(
    family_list: list[str], amdgpu_families: str, family_gfx_targets: list[str]
) -> bool:
    """Returns True if the current AMDGPU family matches any entry in family_list.

    CI may pass either the family group string (e.g. "gfx120X-all") via
    AMDGPU_FAMILIES or refer to the individual gfx targets within that family
    (e.g. "gfx1200", "gfx1201"). Both forms are checked using exact membership.
    """
    return amdgpu_families in family_list or any(
        t in family_list for t in family_gfx_targets
    )


def _manual_test_runs_on(
    *,
    event_name: str | None,
    actor: str | None,
    test_runs_on: str | None,
    sanity: bool = False,
) -> str:
    """The runner test_artifacts.yml forces on a GPU job of a manual run, or "".

    Mirrors its test_runs_on rules: a user's workflow_dispatch with test_runs_on
    set runs every GPU job there (the sanity job even for bot actors), whatever
    this script picked. Container options and whole-node routing must follow it.

    `event_name` and `actor` are the GitHub Actions context (GITHUB_EVENT_NAME /
    GITHUB_ACTOR), passed in rather than read here so that the result depends
    only on arguments. A caller outside Actions leaves them None, which reads as
    "not a manual dispatch".
    """
    # pull_request, push, schedule, workflow_call: not a manual dispatch.
    if event_name != "workflow_dispatch":
        return ""
    # Bot dispatch (actor contains "github-actions", e.g. rockrel). A bot's
    # sanity job skips this and still returns test_runs_on below.
    if not sanity and "github-actions" in (actor or ""):
        return ""
    return test_runs_on or ""


def _select_multi_gpu_runner(
    *, job_name: str, pool: str | None, pools: dict, is_asan_build: bool = False
) -> str:
    """Pick the runner label for a multi-GPU component, or "" if none is configured.

    `pools` holds the family's multi-GPU runner pools keyed by config key (see
    MULTI_GPU_RUNNER_KEYS). `pool` is the component's "multi_gpu_pool" (e.g.
    "2gpu"), or None for the default 8-GPU pool. On ASan builds the "2gpu" tier
    prefers "test-runs-on-multi-gpu-sandbox", whose machines are the only
    multi-GPU ones sized for it.
    """
    if pool is not None and pool not in MULTI_GPU_POOL_NAMES:
        # Catch typos here: an unknown pool would otherwise match nothing and
        # silently drop the component from every family.
        raise ValueError(
            f"{job_name}: unknown multi_gpu_pool {pool!r}. "
            f"Known pools: {sorted(MULTI_GPU_POOL_NAMES)}"
        )
    key = f"test-runs-on-{pool}" if pool else "test-runs-on-multi-gpu"

    # e.g. "rccl-2gpu", "rocshmem-multi-gpu"
    context_name = f"{job_name}-{pool or 'multi-gpu'}"
    if is_asan_build and pool == "2gpu":
        sandbox_runner = pools.get("test-runs-on-multi-gpu-sandbox")
        if sandbox_runner:
            print(f"  {context_name}: selected ASAN sandbox runner: {sandbox_runner}")
            return sandbox_runner
    labels = pools.get(f"{key}-labels")
    if labels:
        return select_weighted_label(labels, context_name)
    default = pools.get(key)
    if default:
        print(f"  {context_name}: selected runner: {default}")
        return default
    return ""


# Common settings applied to all jobs
_common_settings = {
    "additional_requirements_files": [],
}

# Common settings for rocgdb jobs
_rocgdb_common = {
    "fetch_artifact_args": "--debug-tools --tests",
    "timeout_minutes": 30,
    "platform": ["linux"],
    "total_shards": 1,
    "container_image": "ghcr.io/rocm/no_rocm_image_ubuntu24_04_rocgdb@sha256:e89ba4458be7add8ee1f8e398da9f3fd8816a0ad56d521054543916d4133184a",
    "container_options": ["--cap-add=SYS_PTRACE"],
}


# Runner assignment for test components
# =====================================
# Most components have their runner selected at runtime by the per-component loop
# below, which draws from the AMDGPU-family runner pool configured in
# amdgpu_family_matrix.py / therock-ci-config.
#
# A component may instead pre-pin its runner by setting "test_runner" directly in
# its test_matrix entry. The loop will detect this and leave the value untouched.
# Use this when a component must run on a specific machine class regardless of the
# GPU family being tested. For example, rocgdb-corefile requires runners that have
# GPU core-dump support enabled, identified by the label
# "linux-gfx942-gpu-rocm-mathlib", which is registered separately in the runner pool.
#
# Similarly, "linux_cpu_runner: True" routes a component to a CPU-only machine
# (currently aws-linux-scale-rocm-prod) via the test_artifacts.yml routing
# expression. "multi_gpu_runner" routes to multi-GPU machines.
#
# "whole_node" is set by the loop below, not in test_matrix: on a 1-GPU
# Apptainer label (see _APPTAINER_WHOLE_NODE_LABELS), multi-GPU components move
# to the same cluster's whole-node label, and
# test_artifacts.yml keeps them there even when a manual test_runs_on is set.
#
# A multi-GPU component ("multi_gpu" in its entry) draws from the family's 8-GPU
# pool by default. Add "multi_gpu_pool": "2gpu" to use the family's 2-GPU pool
# instead; families without that pool skip the component rather than falling back.
#
# A component may also restrict which GPU families it runs on via "include_family"
# (opt-in) and "exclude_family" (opt-out). Each is a map keyed by platform
# ("linux" and/or "windows") whose value is a list of family entries. A job runs
# only when it matches an include (if any are listed for that platform) and
# matches no exclude.
#
# The two filters are evaluated per platform and independently: a list under
# "linux" only affects Linux runs and a list under "windows" only affects Windows
# runs, so a platform with no list (or the empty list) is left unfiltered. This
# means an include scoped to one platform does not gate the other. To gate both,
# list the families under both keys, for example:
#   "include_family": {"linux": ["gfx942"], "windows": ["gfx942"]}
#
# Each entry matches either the family group string passed via AMDGPU_FAMILIES
# (e.g. "gfx120X-all", "gfx950-dcgpu") or one of the individual gfx targets within
# that family (e.g. "gfx1200", "gfx1201"). Some families expose no individual
# targets, so those must be matched by the group string (e.g. "gfx1150",
# "gfx125X-dcgpu"). Targets = AMDGPU_TARGETS if set, else the static fetch-gfx-targets.
# Examples:
#   "exclude_family": {"linux": ["gfx1030"]}                # skip a single target
#   "include_family": {"linux": ["gfx908", "gfx90a", "gfx942"]}  # opt in to a set
#
# A component may restrict which test tiers it runs on via "test_types", a list of
# allowed TEST_TYPE values (any of "quick", "standard", "comprehensive", "full").
# When set, the component is skipped entirely -- no job is scheduled -- for any tier
# not in the list; omit the field to run on every tier (the default). For example, a
# component whose suite is too slow for the quick sanity tier opts out of it with:
#   "test_types": ["standard", "comprehensive", "full"]
#
# A component may mark itself advisory (non-blocking) on specific GPU families via
# "expect_failure", a map keyed by platform whose value is a list of family entries,
# matched exactly like include_family/exclude_family (so either the family group
# string or an individual gfx target works). It is resolved to a single boolean per
# job before the matrix is emitted, which test_component.yml maps to
# continue-on-error plus an "(xfail)" job-name suffix. The job is still scheduled and
# still reports; it just cannot fail the run. Use it to land coverage for an arch
# that is still being qualified without blocking everyone else. For example:
#   "expect_failure": {"linux": ["gfx950"]}
#
# A component's "skip_stages" lists build stages whose absence excludes the test.
# If any listed stage is in SKIP_STAGES, the component is skipped. Reused stages
# still supply artifacts and do not exclude tests. Omit the field for no stage gate.
#
# A component's "skip_build_variant" lists BUILD_VARIANT values (exact match) on which
# it is not scheduled, e.g. ["asan", "host-asan", "asan-debug", "host-asan-debug"] for a
# test that cannot work under ASAN. Omit the field to run on every build variant.
#
# A component opts in to emulated jobs with a "rocjitsu" block. When a family is
# emulated (ci:rocjitsu:<family>, ci:run-rocjitsu, or rocjitsu-tests-on-trigger in
# the family matrix), each such component also gets a "<component> (rocjitsu)" job
# on a CPU runner, beside any real-hardware job. Block keys:
#   "total_shards": required; a count, or a map from tier to count. Quick may
#       use several shards here, since they run on CPU runners.
#   "test_types": tiers allowed under emulation (default ["quick"]). The job runs
#       the run's tier capped to these, so a deeper tier runs only once listed.
#   "test_categories": optional map from tier to the test category to run, e.g.
#       {"standard": "rocjitsu-standard"} once the component defines one.
#   "batches": run each shard as that many fresh processes (emulated device
#       memory is host RAM); "parallel": run that many at once, each with its own
#       emulator.
#   "gating": True makes the job blocking; it is advisory until then.
#   "cpu_runner_pool": the Linux CPU runner pool (default "sanitizer", the
#       many-core runners ASAN tests use).
#   "include_family"/"exclude_family": lists of emulated families. The
#       component's "linux" family lists do not apply: hipBLASLt excludes gfx1250
#       on Linux hardware but runs under gfx1250 emulation, which models the
#       shipping revision.
#   "test_script", "timeout_minutes": optional overrides for the emulated job.
# See docs/development/rocjitsu_emulated_tests.md.

test_matrix = {
    # Sanity runs first when compiler-runtime artifacts are available.
    "sanity": {
        "job_name": "sanity",
        "skip_stages": ["compiler-runtime"],
        "fetch_artifact_args": "--sanity",
        "timeout_minutes": 5,
        "test_script": f"python {_get_script_path('test_sanity.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
        # Supply the system OpenCL ICD loader for clinfo (Linux only).
        "container_image": "ghcr.io/rocm/no_rocm_image_ubuntu24_04_ocl_rt@sha256:f7f293a91b8bcf68d7a4afa715578eb252e0455e56e2df3dfab6921bcc5dbd80",
        # Running docker with cap-add and -v /lib/modules, by recommendation of GitHub:
        # https://rocm.docs.amd.com/projects/amdsmi/en/amd-staging/how-to/setup-docker-container.html
        "container_options": ["--cap-add SYS_MODULE", "-v /lib/modules:/lib/modules"],
    },
    # hip-tests
    "hip-tests": {
        "job_name": "hip-tests",
        "fetch_artifact_args": "--hip-tests --tests",
        "timeout_minutes": 120,
        "test_script": f"python {_get_script_path('test_hiptests.py')}",
        # "wsl": the Linux build on a WSL-hosted runner (ci:run-wsl).
        "platform": ["linux", "windows", "wsl"],
        # Advisory on WSL until its results are stable.
        "expect_failure": {"wsl": ["gfx110X-all"]},
        "total_shards_dict": {
            "linux": 4,
            "windows": 4,
            "wsl": 4,
        },
    },
    # hip-tests multi-GPU subset, on the family's 2-GPU pool. Shares artifacts
    # with the single-GPU "hip-tests" job and is selected alongside it.
    "hip-tests-multi-gpu": {
        "job_name": "hip-tests-multi-gpu",
        "base_project": "hip-tests",
        "fetch_artifact_args": "--hip-tests --tests",
        "timeout_minutes": 60,
        "test_script": f"python {_get_script_path('test_hiptests.py')} --multi-gpu",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 1,
        },
        "test_types": ["standard", "comprehensive", "full"],
        "multi_gpu": {"linux": ["gfx94X-dcgpu", "gfx950-dcgpu"]},
        "multi_gpu_pool": "2gpu",
    },
    # hipFile (storage-libs) unit tests. CPU-only (mocked), so they run quickly
    # and do not require a GPU runner.
    "hipfile": {
        "job_name": "hipfile",
        "fetch_artifact_args": "--hipfile --tests",
        "timeout_minutes": 15,
        "test_script": f"python {_get_script_path('test_hipfile.py')}",
        "platform": ["linux"],
        "linux_cpu_runner": True,
        "total_shards_dict": {
            "linux": 1,
        },
    },
    # BLAS tests
    "rocblas": {
        "job_name": "rocblas",
        "fetch_artifact_args": "--blas --tests",
        # Suppress per-test kpack debug logging (test_component.yml defaults it to
        # "1" for diagnostics, which floods this suite's -V ctest output).
        "rocm_kpack_debug": "0",
        # GHA step timeout: max category timeout in rocBLAS should be 24 hours / 6 shards = 4 hours per shard
        # 240 min + 20% margin = 288 min
        "timeout_minutes": 288,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 6,
            "windows": 6,
        },
        "exclude_family": {
            "linux": [
                # KNOWN FAILURE (rocblas-test_quick_suite crash/no gtest output, cannot filter individual tests)
                # https://github.com/ROCm/TheRock/actions/runs/35820932302/job/107052684531
                "gfx125X-dcgpu",
            ],
        },
    },
    # rocBLAS multi-GPU subset: only the *multi_gpu* rocblas tests, scheduled on
    # 8-GPU runners. Shares the rocblas-test binary/artifacts with the single-GPU
    # "rocblas" job above. test_runner.py rewrites the ctest label to
    # "multigpu_<category>" for this job (see MULTI_GPU_COMPONENTS), so it selects
    # only the multigpu_* labelled tests from rocblas's test_categories.yaml.
    # gfx94X only, the one family math-ci runs these tests on (8x gfx942).
    "rocblas-multi-gpu": {
        "job_name": "rocblas-multi-gpu",
        # Selected whenever the base rocblas component is (test:rocblas /
        # PROJECTS_TO_TEST=rocblas), since this variant has no label of its own.
        "base_project": "rocblas",
        "fetch_artifact_args": "--blas --tests",
        "rocm_kpack_debug": "0",
        "timeout_minutes": 30,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 1,
        },
        # standard too, so submodule bumps run it (about 4 min of tests).
        "test_types": ["standard", "comprehensive", "full"],
        "multi_gpu": {"linux": ["gfx94X-dcgpu"]},
        # The tests use up to 4 GPUs and run on as many as are visible.
        "multi_gpu_pool": "2gpu",
    },
    "rocroller": {
        "job_name": "rocroller",
        "fetch_artifact_args": "--blas --tests",
        "timeout_minutes": 60,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 5,
            "windows": 5,
        },
        "exclude_family": {
            # rocroller does not support gfx110X architectures (see TheRock#6693)
            # rocroller does not plan to support Linux and Windows gfx115X architectures
            # rocroller has no gfx117X arch definition (only target names, rocm-libraries#13322)
            "linux": [
                "gfx1100",
                "gfx1101",
                "gfx1102",
                "gfx1103",
                "gfx1150",
                "gfx1151",
                "gfx1152",
                "gfx1153",
                "gfx117X-all",
            ],
            "windows": [
                "gfx1100",
                "gfx1101",
                "gfx1102",
                "gfx1103",
                "gfx1150",
                "gfx1151",
                "gfx1152",
                "gfx1153",
                "gfx117X-all",
            ],
        },
    },
    "tensilelite": {
        "job_name": "tensilelite",
        "fetch_artifact_args": "--blas --tests",
        "timeout_minutes": 15,
        "additional_requirements_files": [
            _get_artifact_path("share/hipblaslt/tensilelite/requirements-test.txt"),
        ],
        # Python/pytest suite only (rocisa + TensileLite unit). The C++ gtest
        # suite (tensilelite/tests) is appended below for TEST_TYPE != quick;
        # see the "tensilelite" special-case in the component loop
        # (AIHPBLAS-4410).
        "test_script": f"python {_get_script_path('pytest_runner.py')}",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 1,
        },
        "exclude_family": {
            "linux": [
                # CRITICAL FAILURE (hang): test causes hang during execution
                # https://github.com/ROCm/TheRock/actions/runs/36185080189/job/108239321671
                # gfx1250 only; gfx1250-strict runs.
                "gfx1250",
            ],
        },
    },
    # TensileLite common GEMM tests (Tensile/Tests/common) on real hardware,
    # matching Math CI's `preliminary` `-m common` stage. A separate job rather
    # than another stage chained onto "tensilelite", so a unit-test failure
    # cannot hide the GEMM result.
    #
    # include_family is opt-in on purpose: selection inside the suite works by
    # each config declaring skip-gfxNNNN, and that list only covers the
    # architectures registered in tensilelite's pytest.ini. A family with no
    # declarations (e.g. gfx1103, gfx115X) would try to run all ~417 configs.
    #
    # In Math CI (4 xdist workers) this suite takes up to 2h03 on gfx950 and
    # 64 min on gfx942. Only gfx942 is on the PR path (gfx950 and gfx90a are
    # postsubmit, gfx120X-all is nightly), so it runs unsharded; the timeout is
    # sized for gfx950.
    #
    # Until the pinned rocm-libraries ships the hw-common category,
    # pytest_runner.py skips this job with a warning instead of failing.
    "tensilelite-common": {
        "job_name": "tensilelite-common",
        "fetch_artifact_args": "--blas --tests",
        "timeout_minutes": 180,
        "additional_requirements_files": [
            _get_artifact_path("share/hipblaslt/tensilelite/requirements-test.txt"),
        ],
        "test_script": f"TEST_CATEGORY=hw-common python {_get_script_path('pytest_runner.py')}",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 1,
        },
        "include_family": {
            "linux": [
                "gfx90a",
                "gfx94X-dcgpu",
                "gfx950-dcgpu",
                "gfx120X-all",
                "gfx1250-strict",
            ],
        },
    },
    "origami": {
        "job_name": "origami",
        "fetch_artifact_args": "--blas --tests",
        "timeout_minutes": 5,
        "test_script": f"python {_get_script_path('test_origami.py')}",
        "platform": ["linux", "windows"],
        "total_shards": 1,
    },
    "hipblas": {
        "job_name": "hipblas",
        "fetch_artifact_args": "--blas --solver --tests",
        # Suppress per-test kpack debug logging (test_component.yml defaults it to
        # "1" for diagnostics, which floods this suite's -V ctest output).
        "rocm_kpack_debug": "0",
        "timeout_minutes": 30,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        # TODO(#2616): Enable full tests once known machine issues are resolved
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
    },
    "amdsmi": {
        "job_name": "amdsmi",
        "fetch_artifact_args": "--base-only",
        "timeout_minutes": 10,
        "test_script": f"python {_get_script_path('test_amdsmi.py')}",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 1,
        },
    },
    "hipblaslt": {
        "job_name": "hipblaslt",
        "fetch_artifact_args": "--blas --tests",
        "timeout_minutes": 180,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 6,
            "windows": 1,
        },
        "rocjitsu": {
            # With 8 batches at once, the ~3900-case quick set ran as 3 shards
            # of about 5 minutes each on 128-core CI runners under gfx1250
            # emulation.
            "total_shards": {"quick": 3},
            # Under emulation each test holds ~1-1.5 GB of host RAM (more for
            # large fp8 cases) until its process exits, so each shard runs as
            # 130 processes of ~10 cases. Batches of ~20 cases peaked above 30 GB.
            "batches": 130,
            # One emulator keeps only a few cores busy, so run 8 batches at once
            # (~17 GB peak each); that kept ~95 of 128 cores busy in CI.
            "parallel": 8,
        },
        "exclude_family": {
            "linux": [
                # hipBLASLt does not support gfx103X (see TheRock#1062)
                "gfx1030",
                # FAILURE (3275+ gtest failures - too many to filter individually)
                # https://github.com/ROCm/TheRock/actions/runs/35816223373/job/107038470972
                # gfx1250 only; gfx1250-strict runs.
                "gfx1250",
            ],
        },
    },
    # SOLVER tests
    "hipsolver": {
        "job_name": "hipsolver",
        "fetch_artifact_args": "--solver --blas --sparse --tests",
        "timeout_minutes": 5,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
        "exclude_family": {
            # known failure
            "linux": ["gfx125X-dcgpu"],
        },
    },
    "rocsolver": {
        "job_name": "rocsolver",
        "fetch_artifact_args": "--solver --blas --tests",
        # test_runner.py drives ctest category labels, so it runs a filtered
        # subset rather than the full ~5 hr extended suite.
        # 68350(approx) tests needs 48 mins, so 48 mins / 2 shards = 24 mins per shard
        # 24 mins + 20% margin = 30 mins => ~40 mins (considering gpu delays and lags)
        "timeout_minutes": 60,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        # Issue for adding windows tests: https://github.com/ROCm/TheRock/issues/1770
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 3,
            "windows": 2,
        },
    },
    # PRIM tests
    "rocprim": {
        "job_name": "rocprim",
        "fetch_artifact_args": "--prim --tests",
        "timeout_minutes": 45,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 2,
            "windows": 2,
        },
    },
    "hipcub": {
        "job_name": "hipcub",
        "fetch_artifact_args": "--prim --tests",
        "timeout_minutes": 45,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
    },
    "rocgdb-cpu": {
        **_rocgdb_common,
        "job_name": "rocgdb-cpu",
        "test_script": "python ./build/tests/rocgdb/test_rocgdb.py --parallel -f 0.25 --tests gdb.dwarf2",
        "linux_cpu_runner": True,
    },
    "rocgdb-gpu": {
        **_rocgdb_common,
        "job_name": "rocgdb-gpu",
        "test_script": "python ./build/tests/rocgdb/test_rocgdb.py --parallel -f 0.25 --toolchain llvm --tests gdb.rocm",
        "exclude_family": {
            "linux": [
                # GPU tests do not honor ROCR_VISIBLE_DEVICES and utilizes other gpus during test runs. excluding
                "gfx125X-dcgpu",
            ],
        },
    },
    "rocr-debug-agent": {
        "job_name": "rocr-debug-agent",
        "fetch_artifact_args": "--debug-tools --tests",
        "timeout_minutes": 10,
        "test_script": "python ./build/tests/rocm-debug-agent/test_rocr-debug-agent.py",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
        "exclude_family": {
            "linux": [
                # FAILURE (15 test failures, custom test framework doesn't support GTEST_FILTER)
                # https://github.com/ROCm/TheRock/actions/runs/35803014951/job/106997748160
                "gfx125X-dcgpu",
            ],
        },
    },
    "rocthrust": {
        "job_name": "rocthrust",
        "fetch_artifact_args": "--prim --tests",
        "timeout_minutes": 45,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
        "exclude_family": {
            "linux": [
                # CRITICAL FAILURE (amd-smi hangs): rocthrust test hangs during amd-smi GPU detection
                # https://github.com/ROCm/TheRock/actions/runs/35798263253/job/106982866530
                "gfx125X-dcgpu",
            ],
        },
    },
    # SPARSE tests
    "hipsparse": {
        "job_name": "hipsparse",
        "fetch_artifact_args": "--sparse --blas --tests",
        "timeout_minutes": 30,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 3,
            "windows": 3,
        },
        "exclude_family": {
            "linux": [
                # CRITICAL FAILURE (hang): test causes hang during execution
                # https://github.com/ROCm/TheRock/actions/runs/36174684654/job/108202860306
                "gfx125X-dcgpu",
            ],
        },
    },
    "rocsparse": {
        "job_name": "rocsparse",
        "fetch_artifact_args": "--sparse --blas --tests",
        # rocsparse now uses 3-way gtest sharding, enabled once the tolerance fix
        # in ROCm/rocm-libraries#8713 landed in TheRock. The full suite is ~240 min
        # single-shard; split across 3 shards that is ~80 min per shard, and 90 min
        # leaves headroom.
        "timeout_minutes": 90,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 3,
            "windows": 3,
        },
        "exclude_family": {
            "linux": [
                # KNOWN FAILURE: sddmm f16 compute tests fail with tolerance issues
                # individual tests fail but GTEST_FILTER plumbing not available (ctest overrides env var)
                # https://github.com/ROCm/TheRock/actions/runs/35914840519/job/107363781930
                "gfx125X-dcgpu",
            ],
        },
    },
    "hipsparselt": {
        "job_name": "hipsparselt",
        "fetch_artifact_args": "--sparse --blas --tests",
        # GHA step timeout: max category timeout in hipsparselt should be 6 hours / 6 shards = 60 min per shard
        # 60 min + 20% margin = 72 min
        "timeout_minutes": 72,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 6,
            "windows": 1,
        },
        "exclude_family": {
            # hipsparselt does not support gfx908, gfx90a (see TheRock#2042)
            # hipsparselt does not support gfx110X architectures (TensileLibrary missing)
            # hipsparselt does not plan to support Linux and Windows gfx115X architectures
            # hipsparselt does not support gfx117X architectures
            # hipsparselt does not support gfx120X (see TheRock#6473)
            "linux": [
                "gfx908",
                "gfx90a",
                "gfx1030",
                "gfx1100",
                "gfx1101",
                "gfx1102",
                "gfx1103",
                "gfx1150",
                "gfx1151",
                "gfx1152",
                "gfx1153",
                "gfx117X-all",
                "gfx1200",
                "gfx1201",
                # KNOWN FAILURE (timeout): Quick suite exceeds 900s on FP16 strided-batched clipped-ReLU
                # Related: ROCM-28013
                "gfx125X-dcgpu",
            ],
            "windows": [
                "gfx908",
                "gfx90a",
                "gfx1030",
                "gfx1100",
                "gfx1101",
                "gfx1102",
                "gfx1103",
                "gfx1150",
                "gfx1151",
                "gfx1152",
                "gfx1153",
                "gfx117X-all",
                "gfx1200",
                "gfx1201",
            ],
        },
    },
    # RAND tests
    "rocrand": {
        "job_name": "rocrand",
        "fetch_artifact_args": "--rand --tests",
        "timeout_minutes": 15,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
    },
    "hiprand": {
        "job_name": "hiprand",
        "fetch_artifact_args": "--rand --tests",
        "timeout_minutes": 5,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
    },
    # FFT tests
    "rocfft": {
        "job_name": "rocfft",
        "fetch_artifact_args": "--fft --rand --tests",
        "timeout_minutes": 60,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 2,
            "windows": 2,
        },
        "exclude_family": {
            "linux": [
                # CRITICAL FAILURE (hang): test causes hang during execution
                "gfx125X-dcgpu",
            ],
        },
    },
    "hipfft": {
        "job_name": "hipfft",
        "fetch_artifact_args": "--fft --rand --tests",
        "timeout_minutes": 60,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 2,
            "windows": 2,
        },
        "exclude_family": {
            "linux": [
                # CRITICAL FAILURE (hang): test causes hang during execution
                "gfx125X-dcgpu",
            ],
        },
    },
    # hipFFT multi-GPU subset: only the *multi_gpu* hipfft tests, scheduled on
    # 8-GPU runners. Shares the hipfft-test binary/artifacts with the single-GPU
    # "hipfft" job above. test_runner.py rewrites the ctest label to
    # "multigpu_<category>" for this job (see MULTI_GPU_COMPONENTS), so it selects
    # only the multigpu_* labelled tests from hipfft's test_categories.yaml.
    "hipfft-multi-gpu": {
        "job_name": "hipfft-multi-gpu",
        # Selected whenever the base hipfft component is (test:hipfft /
        # PROJECTS_TO_TEST=hipfft), since this variant has no label of its own.
        "base_project": "hipfft",
        "fetch_artifact_args": "--fft --rand --tests",
        "timeout_minutes": 30,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 1,
        },
        "test_types": ["comprehensive", "full"],
        "multi_gpu": {"linux": ["gfx94X-dcgpu", "gfx950-dcgpu"]},
    },
    # rocFFT multi-GPU subset: mirror of hipfft-multi-gpu for rocFFT. Selects only
    # the multigpu_* labelled tests from rocfft's test_categories.yaml on 8-GPU
    # runners, sharing the rocfft-test binary/artifacts with the single-GPU
    # "rocfft" job above.
    "rocfft-multi-gpu": {
        "job_name": "rocfft-multi-gpu",
        "base_project": "rocfft",
        "fetch_artifact_args": "--fft --rand --tests",
        "timeout_minutes": 30,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 1,
        },
        "test_types": ["comprehensive", "full"],
        "multi_gpu": {"linux": ["gfx94X-dcgpu", "gfx950-dcgpu"]},
    },
    # MIOpen tests
    "miopen": {
        "job_name": "miopen",
        # --hipkernelprovider: some ops the MIOpen shim tests forward to hipDNN are served only
        # by hip-kernel-provider's engines (e.g. resample backward). Without it, hipDNN finds
        # no engine for those graphs and the tests fail with "No engine configurations".
        "fetch_artifact_args": "--blas --miopen --hipdnn --miopenprovider --hipkernelprovider --rand --tests",
        # GHA step timeout: sized to allow nightly comprehensive runs (~2 hr).
        # Per-test CTest TIMEOUT in rocm-libraries/projects/miopen/test/gtest/
        # test_categories.yaml bounds individual tests (quick: 10 min,
        # standard: 60 min, etc).
        "timeout_minutes": 120,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 4,
            "windows": 4,
        },
        "exclude_family": {
            "linux": [
                # KNOWN FAILURE: Gemm solver FP16 tests fail on gfx125X
                # individual tests fail but GTEST_FILTER plumbing not available (ctest overrides env var)
                # https://github.com/ROCm/TheRock/actions/runs/35914840519/job/107363782290
                "gfx125X-dcgpu",
            ],
        },
    },
    # MIOpen dbsync (StaticFDBSync) -- GPU-free under the rocjitsu KMD interposer on a CPU runner.
    # The runner ships in the MIOpen dist (share/miopen/bin/run_dbsync_rocjitsu.py, pulled via
    # --miopen; defined in rocm-libraries projects/miopen/test/gtest/dbsync/): it resolves arch + CU
    # list from AMDGPU_FAMILIES, sparse-builds the pinned rocjitsu KMD, and runs StaticFDBSync once
    # per CU with a CU-corrected config. include_family restricts it to the arches rocjitsu has a
    # KMD config for: gfx942, whose FAMILY_MAP entry covers both CU variants -- MI300X (304 CU) and
    # MI300A (228 CU) -- in a single job, gfx950 (MI355X, 256 CU), and gfx90a (MI210, 104 CU).
    # linux_cpu_runner: no scarce GPU test runner needed; uses the default no_rocm Ubuntu container
    # (the runner sudo-apt-installs cmake/build-essential/libdrm-dev to build rocjitsu).
    "miopen-dbsync": {
        "job_name": "miopen-dbsync",
        # --rocjitsu/--mirage ship the emulator so the runner can use it from the dist instead
        # of building rocjitsu itself. Until the runner script switches over it still builds its
        # own copy and ignores these.
        "fetch_artifact_args": "--blas --miopen --rand --tests --rocjitsu --mirage",
        # Standard/comprehensive/full only: "test_types" makes the framework skip this
        # job entirely on the `quick` tier -- no job is scheduled, so no artifact fetch
        # or rocjitsu build is paid for on quick (the runner script also self-skips on
        # TEST_TYPE=quick as a backstop). Runs serially (MIOPEN_DBSYNC_MAX_THREADS=1)
        # under rocjitsu; full set (gfx942 304+228, gfx950 256) + artifact fetch + rocjitsu
        # build measures ~15 min, so 30 gives margin and fails a hung interposer faster.
        "timeout_minutes": 30,
        "test_script": "python ./build/share/miopen/bin/run_dbsync_rocjitsu.py",
        "platform": ["linux"],
        "linux_cpu_runner": True,
        "test_types": ["standard", "comprehensive", "full"],
        # StaticFDBSync skips itself at runtime under ASAN.
        "skip_build_variant": ["asan", "host-asan", "asan-debug", "host-asan-debug"],
        "include_family": {
            "linux": ["gfx942", "gfx950", "gfx90a"],
        },
        "total_shards_dict": {
            "linux": 1,
        },
    },
    # RCCL tests
    "rccl": {
        "job_name": "rccl",
        "fetch_artifact_args": "--rccl --tests",
        # Suppress per-test kpack debug logging (test_component.yml defaults it to
        # "1" for diagnostics, which floods rccl-UnitTests output and slows the
        # job down).
        "rocm_kpack_debug": "0",
        # rccl-UnitTests takes ~14 min on 2-GPU runners and is ~1.7x slower on
        # the 8-GPU nightly runners (ROCM-35753).
        "timeout_minutes": 30,
        "test_script": f"pytest {_get_script_path('test_rccl.py')} -v -s --log-cli-level=info",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
        # Architectures that we have multi GPU setup for testing
        "multi_gpu": {"linux": ["gfx94X-dcgpu", "gfx950-dcgpu"]},
        "multi_gpu_pool": "2gpu",
        # RCCL collective ops use cross-process shared memory via /dev/shm
        "container_options": ["--ipc host"],
    },
    # rocSHMEM tests
    "rocshmem": {
        "job_name": "rocshmem",
        "fetch_artifact_args": "--rocshmem --tests",
        "timeout_minutes": 30,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 1,
        },
        # rocSHMEM functional/unit tests launch via mpirun with RANKS 2..64, so
        # they need a multi-GPU runner (same setup as rccl).
        "multi_gpu": {"linux": ["gfx94X-dcgpu", "gfx950-dcgpu"]},
    },
    # rocprofiler-sdk tests
    "rocprofiler-sdk": {
        "job_name": "rocprofiler-sdk",
        "fetch_artifact_args": "--tests",
        "timeout_minutes": 20,
        "additional_requirements_files": [
            _get_artifact_path("share/rocprofiler-sdk/tests/requirements.txt"),
            _get_script_path("requirements-test-ninja.txt"),
        ],
        "test_script": f"python {_get_script_path('test_rocprofiler_sdk.py')} --enable-cdash",
        "platform": ["linux"],
        "container_options": ["--cap-add=SYS_PTRACE"],
        "total_shards_dict": {
            "linux": 1,
        },
        # rocprofv3 mpi-ranks tests gate on find_package(MPI) and launch under
        # mpiexec. OpenMPI is not bundled in TheRock artifacts and is provided via
        # the specialized openmpi image.
        "container_image": "ghcr.io/rocm/no_rocm_image_ubuntu24_04_openmpi@sha256:64f8d6e3e6dfd46e2b1b9321b99aa72fd09140025638e27e5a0d50acb0e69e89",
        "exclude_family": {
            "linux": [
                # CRITICAL FAILURE (pytest hangs): rocprofiler-sdk test hangs during pytest collection
                # https://github.com/ROCm/TheRock/actions/runs/35820932302/job/107052684462
                "gfx125X-dcgpu",
            ],
        },
    },
    # hipDNN tests
    "hipdnn": {
        "job_name": "hipdnn",
        "fetch_artifact_args": "--hipdnn --tests",
        "timeout_minutes": 30,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
        "exclude_family": {
            "linux": [
                # CRITICAL FAILURE (MES hang): TestGpuLayernormBwdRefValidation.AcceptsValidParamsNormalizeDimThree5D
                # causes MES queue hang. Related: ROCM-31227
                "gfx125X-dcgpu",
            ],
        },
    },
    # hipDNN install/consumption tests
    "hipdnn_install": {
        "job_name": "hipdnn_install",
        "timeout_minutes": 30,
        "additional_requirements_files": [
            _get_script_path("requirements-test-ninja.txt"),
        ],
        "test_script": f"python {_get_script_path('test_hipdnn_install.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
    },
    # hipDNN integration tests (unit tests for the integration test harness)
    "hipdnn-integration-tests": {
        "job_name": "hipdnn-integration-tests",
        "fetch_artifact_args": "--hipdnn --hipdnn-integration-tests --tests",
        "timeout_minutes": 30,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 2,
            "windows": 2,
        },
        "exclude_family": {
            "linux": [
                # GPU tests do not honor ROCR_VISIBLE_DEVICES and utilizes other gpus during test runs. excluding
                "gfx125X-dcgpu",
            ],
        },
    },
    # hipDNN samples tests. Every provider is fetched so that samples whose
    # operations only hipBLASLt (matmul) or hip-kernel-provider (layer norm,
    # resample) implement find an engine instead of skipping.
    "hipdnn-samples": {
        "job_name": "hipdnn-samples",
        "fetch_artifact_args": "--blas --miopen --hipdnn --miopenprovider --hipblasltprovider --hipkernelprovider --hipdnn-samples --tests",
        "timeout_minutes": 30,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
        "exclude_family": {
            # CRITICAL FAILURE on gfx125X-dcgpu: hipdnn_sample_conv_fprop hangs and
            # becomes a zombie process, blocking the test job indefinitely.
            # See: https://github.com/ROCm/TheRock/actions/runs/15831078820/job/107341707111
            "linux": ["gfx125X-dcgpu"],
        },
    },
    # NVIDIA cuDNN sample corpus built against hipDNN's cuDNN compatibility
    # shim. Distinct from "hipdnn-samples" above, which is hipDNN's own sample
    # suite; these two are easy to confuse and test entirely different things.
    "hipdnn-cudnn-samples": {
        "job_name": "hipdnn-cudnn-samples",
        # No "fetch_artifact_args" on purpose: this job calls
        # find_package(hipdnn_frontend), whose config file and headers live in
        # the "dev" component, and install_rocm_from_artifacts.py expands each
        # selected artifact to <name>_lib plus <name>_test only -- never
        # <name>_dev. Omitting the key takes the fetch-everything branch, which
        # is why "hipdnn_install" omits it too. Do not "fix" this by adding the
        # enumerated artifact flags back; find_package would fail.
        "timeout_minutes": 30,
        "additional_requirements_files": [
            _get_script_path("requirements-test-ninja.txt"),
        ],
        "test_script": f"python {_get_script_path('test_hipdnn_cudnn_samples.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
    },
    # profiler-hub install/consumption tests
    "profiler-hub": {
        "job_name": "profiler-hub",
        "timeout_minutes": 5,
        "test_script": f"python {_get_script_path('test_profiler_hub_install.py')}",
        "platform": ["linux"],
        "linux_cpu_runner": True,
        "total_shards_dict": {"linux": 1},
        "exclude_family": {
            # known failure
            "linux": ["gfx125X-dcgpu"],
        },
    },
    # MIOpen provider tests
    "miopenprovider": {
        "job_name": "miopenprovider",
        "fetch_artifact_args": "--blas --miopen --hipdnn --miopenprovider --hipdnn-integration-tests --tests",
        "timeout_minutes": 30,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 2,
            "windows": 2,
        },
        "exclude_family": {
            "linux": [
                # CRITICAL FAILURE (amd-smi hangs): miopenprovider test hangs during amd-smi GPU detection
                # https://github.com/ROCm/TheRock/actions/runs/35803014951/job/106997748208
                "gfx125X-dcgpu",
            ],
        },
    },
    # hipBLASLt provider tests
    "hipblasltprovider": {
        "job_name": "hipblasltprovider",
        "fetch_artifact_args": "--blas --hipdnn --hipblasltprovider --hipdnn-integration-tests --tests",
        "timeout_minutes": 30,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
        "exclude_family": {
            "linux": [
                # KNOWN FAILURE: TestGpuMatmulPlan and TestHipblasltMatmulPlanBuilder tests fail
                # individual tests fail but GTEST_FILTER plumbing not available (ctest overrides env var)
                # https://github.com/ROCm/TheRock/actions/runs/35914840519/job/107363782678
                "gfx125X-dcgpu",
            ],
        },
    },
    # hip-kernel-provider tests. test_hipkernelprovider.py installs the staged
    # rocKE wheels, then delegates to test_runner.py.
    "hipkernelprovider": {
        "job_name": "hipkernelprovider",
        "fetch_artifact_args": "--hipdnn --hipkernelprovider --hipdnn-integration-tests --tests",
        "timeout_minutes": 30,
        # TODO: Use the copy in the hipkernelprovider test artifact after rocKE
        # installs its component-owned requirements file.
        "additional_requirements_files": [
            "build_tools/github_actions/test_executable_scripts/requirements-test-hipkernelprovider.txt",
        ],
        "test_script": f"python {_get_script_path('test_hipkernelprovider.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 4,
            "windows": 4,
        },
        "exclude_family": {
            "linux": [
                # CRITICAL FAILURE (hang): test hangs during execution
                "gfx125X-dcgpu",
            ],
        },
    },
    # rocWMMA tests
    "rocwmma": {
        "job_name": "rocwmma",
        "fetch_artifact_args": "--rocwmma --tests --blas",
        # Headroom above typical shard runtime; per-test CTest timeouts fail fast on hangs (ROCM-24171).
        "timeout_minutes": 90,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 5,
            "windows": 2,
        },
        "exclude_family": {
            "linux": [
                # rocWMMA does not support gfx103X (see TheRock#1944)
                "gfx1030",
                # CRITICAL FAILURE (GPU hang): rocwmma test causes GPU hang during parallel test execution
                # https://github.com/ROCm/TheRock/actions/runs/36077293577
                "gfx125X-dcgpu",
            ],
        },
    },
    # rocALUTION tests
    "rocalution": {
        "job_name": "rocalution",
        "fetch_artifact_args": "--rocalution --tests --blas --sparse --rand",
        "timeout_minutes": 30,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
        "exclude_family": {
            # CRITICAL FAILURE (GPU hang): rocalution test causes MES queue hang during parallel test execution
            # https://github.com/ROCm/TheRock/actions/runs/36077293577
            "linux": ["gfx125X-dcgpu"],
        },
    },
    # profiler tests
    "rocprofiler-compute": {
        "job_name": "rocprofiler-compute",
        "fetch_artifact_args": "--rocprofiler-compute --rocprofiler-sdk --tests",
        "timeout_minutes": 60,
        "additional_requirements_files": [
            _get_artifact_path("libexec/rocprofiler-compute/requirements.txt"),
            _get_artifact_path("libexec/rocprofiler-compute/requirements-test.txt"),
        ],
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux"],
        "total_shards_dict": {"linux": 1},
        "exclude_family": {
            # rocprofiler-compute supports gfx908, gfx90a, gfx942, gfx950,
            # gfx115X, gfx120X and gfx1250 (see TheRock#2892)
            "linux": [
                "gfx1030",
                "gfx1100",
                "gfx1101",
                "gfx1102",
                "gfx1103",
                # GPU tests do not honor ROCR_VISIBLE_DEVICES and utilizes other gpus during test runs. excluding
                "gfx125X-dcgpu",
            ],
        },
    },
    "rocprofiler-systems": {
        "job_name": "rocprofiler-systems",
        "fetch_artifact_args": "--rocprofiler-systems --rocprofiler-systems-examples --rocprofiler-sdk --tests",
        "timeout_minutes": 60,
        "additional_requirements_files": [
            _get_artifact_path("share/rocprofiler-systems/tests/requirements.txt"),
        ],
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 1,
        },
        "container_options": ["--cap-add=SYS_PTRACE", "--cap-add=PERFMON"],
        "exclude_family": {
            "linux": [
                # CRITICAL FAILURE (amd-smi hangs): rocprofiler-systems test hangs during amd-smi GPU detection
                # https://github.com/ROCm/TheRock/actions/runs/35820932302/job/107052684535
                "gfx125X-dcgpu",
            ],
        },
    },
    # libhipcxx amdclang++ tests (formerly libhipcxx_hipcc)
    "libhipcxx_amdclang": {
        "job_name": "libhipcxx_amdclang",
        # --libhipcxx --tests also pulls prim_dev (rocThrust/hipCUB/rocPRIM
        # headers and configs) for the c2h tests.
        "fetch_artifact_args": "--libhipcxx --tests",
        "timeout_minutes": 30,
        "additional_requirements_files": [
            _get_artifact_path("libhipcxx/requirements-test.txt"),
            _get_script_path("requirements-test-ninja.txt"),
        ],
        "test_script": f"python {_get_script_path('test_libhipcxx_amdclang.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
        "exclude_family": {
            "linux": [
                # GPU tests do not honor ROCR_VISIBLE_DEVICES and utilizes other gpus during test runs. excluding
                "gfx125X-dcgpu",
            ],
        },
    },
    # libhipcxx hiprtc tests
    "libhipcxx_hiprtc": {
        "job_name": "libhipcxx_hiprtc",
        "fetch_artifact_args": "--libhipcxx --tests",
        "timeout_minutes": 20,
        "additional_requirements_files": [
            _get_artifact_path("libhipcxx/requirements-test.txt"),
            _get_script_path("requirements-test-ninja.txt"),
        ],
        "test_script": f"python {_get_script_path('test_libhipcxx_hiprtc.py')}",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
        "exclude_family": {
            "linux": [
                # GPU tests do not honor ROCR_VISIBLE_DEVICES and utilizes other gpus during test runs. excluding
                "gfx125X-dcgpu",
            ],
        },
    },
    # hipthreads lit tests
    "hipthreads": {
        "job_name": "hipthreads",
        "fetch_artifact_args": "--hipthreads --tests",
        "timeout_minutes": 30,
        "additional_requirements_files": [
            _get_artifact_path("hipthreads/test/requirements-test.txt"),
        ],
        "test_script": f"python {_get_script_path('test_hipthreads.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
        "exclude_family": {
            "linux": [
                # KNOWN FAILURE (hipErrorNoBinaryForGpu/hsa-hotswap errors - fundamental gfx1250 arch issue)
                # https://github.com/ROCm/TheRock/actions/runs/35881596668/job/107251861504
                "gfx125X-dcgpu",
            ],
            "windows": [
                "gfx117X-all",
            ],
        },
    },
    # hipthreads example apps (build + run consumer samples against the artifact).
    "hipthreads_examples": {
        "job_name": "hipthreads_examples",
        # --prim pulls rocThrust/rocPrim (roc::rocthrust); --rand pulls hipRAND
        # (the InOneWeekend example includes <hiprand/hiprand.hpp>).
        "fetch_artifact_args": "--hipthreads --prim --rand --tests",
        "timeout_minutes": 30,
        "additional_requirements_files": [
            _get_script_path("requirements-test-ninja.txt"),
        ],
        "test_script": f"python {_get_script_path('test_hipthreads_examples.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
    },
    "rocdecode": {
        "job_name": "rocdecode",
        "fetch_artifact_args": "--rocdecode --tests",
        "timeout_minutes": 10,
        "additional_requirements_files": [
            _get_script_path("requirements-test-ninja.txt"),
        ],
        "test_script": f"python {_get_script_path('test_rocdecode.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
        # rocdecode requires FFmpeg dev libraries (libavcodec-dev, libavformat-dev,
        # libavutil-dev) for the extended (FFmpeg-demux) test builds, which run only
        # on Linux via the specialized media image below. Windows runs the always-on
        # tests (raw decode, caps, negative API) with ENABLE_EXTENDED_TESTS=OFF via
        # the vaon12 backend, so it needs no FFmpeg and no container image.
        "container_image": "ghcr.io/rocm/no_rocm_image_ubuntu24_04_media@sha256:7853bb7fc56e8ddd768e849b5594d0b7f2e89aad9618e29943888ee9d916c6d2",
    },
    "rocjpeg": {
        "job_name": "rocjpeg",
        "fetch_artifact_args": "--rocjpeg --tests",
        "timeout_minutes": 10,
        "additional_requirements_files": [
            _get_script_path("requirements-test-ninja.txt"),
        ],
        "test_script": f"python {_get_script_path('test_rocjpeg.py')}",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 1,
        },
        # rocjpeg requires FFmpeg dev libraries (libavcodec-dev, libavformat-dev,
        # libavutil-dev) and pkg-config for its MD5 tests, which check the decoded
        # images against reference digests and are left out when FFmpeg is not found.
        "container_image": "ghcr.io/rocm/no_rocm_image_ubuntu24_04_media@sha256:7853bb7fc56e8ddd768e849b5594d0b7f2e89aad9618e29943888ee9d916c6d2",
    },
    "rpp": {
        "job_name": "rpp",
        "fetch_artifact_args": "--rpp --tests",
        "timeout_minutes": 30,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 1,
        },
    },
    # aqlprofile tests
    "aqlprofile": {
        "job_name": "aqlprofile",
        "fetch_artifact_args": "--aqlprofile --tests",
        "timeout_minutes": 5,
        "test_script": f"python {_get_script_path('test_aqlprofile.py')}",
        "platform": ["linux"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
    },
    # rocrtst tests
    "rocrtst": {
        "job_name": "rocrtst",
        "fetch_artifact_args": "--rocrtst --tests",
        "timeout_minutes": 15,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "wsl"],
        # Advisory on WSL until its results are stable.
        "expect_failure": {"wsl": ["gfx110X-all"]},
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
            "wsl": 1,
        },
    },
    # hipTensor tests
    "hiptensor": {
        "job_name": "hiptensor",
        "fetch_artifact_args": "--hiptensor --tests",
        # Suppress per-test kpack debug logging (test_component.yml defaults it to
        # "1" for diagnostics, which floods this suite's -V ctest output).
        "rocm_kpack_debug": "0",
        # Github Actions step timeout, applied to every tier (it does not vary by test_type).
        # Must be sized for the largest tier the nightly runs (comprehensive),
        # not quick/standard -- otherwise the step is killed mid-suite well
        # before ctest's own per-test --timeout 7200 can take effect. See
        # rocm-libraries/projects/hiptensor/test_categories.yaml
        # execution_settings.category_timeouts (full: 7200s = 2h).
        "timeout_minutes": 120,
        "test_script": f"python {_get_script_path('test_runner.py')}",
        "platform": ["linux", "windows"],
        "total_shards_dict": {
            "linux": 1,
            "windows": 1,
        },
        "exclude_family": {
            # hipTensor requires composable_kernel, which is filtered out on some platforms,
            # so no hipTensor test artifact is produced for that family (see TheRock#2074).
            "linux": [
                "gfx900",
                "gfx90c",
                "gfx906",
                "gfx101X-all",
                "gfx103X-all",
                # CRITICAL FAILURE (test hangs): hiptensor test hangs during execution
                # https://github.com/ROCm/TheRock/actions/runs/35816223373/job/107038471042
                "gfx125X-dcgpu",
            ],
            "windows": ["gfx900", "gfx90c", "gfx906", "gfx101X-all", "gfx103X-all"],
        },
    },
}


def _rocjitsu_jobs(
    *,
    platform: str,
    amdgpu_families: str | None,
    amdgpu_targets: list[str],
    run_test_type: str,
    test_labels: list[str],
    project_array: list[str],
    skip_stages: list[str],
    build_variant: str,
) -> list[dict]:
    """The emulated "<component> (rocjitsu)" jobs for one family's Linux build.

    Selects components with a "rocjitsu" block as the main loop does (project
    and test-label selection, skip_stages, skip_build_variant), but with the
    block's own family lists in place of the component's hardware ones.
    """
    family_key = (amdgpu_families or "").split("-")[0].lower()
    all_families = get_all_families_for_trigger_types(
        ["presubmit", "postsubmit", "nightly"]
    )
    family_info = all_families.get(family_key, {}).get("linux", {})
    if platform != "linux" or not family_info.get("rocjitsu-config"):
        logging.info(
            f"No emulated jobs: {amdgpu_families} has no Linux rocjitsu-config"
        )
        return []
    gfx_targets = amdgpu_targets or family_info.get("fetch-gfx-targets", [])
    expanded_test_labels = [
        member
        for label in test_labels
        if not label.startswith("ci:")
        for member in TEST_LABEL_GROUPS.get(
            label.split("test:")[-1], [label.split("test:")[-1]]
        )
    ]

    jobs = []
    for key, component in test_matrix.items():
        block = component.get("rocjitsu")
        if block is None:
            continue
        job_name = f"{component['job_name']} (rocjitsu)"
        selection_key = component.get("base_project", key)
        if not (selection_key in project_array or "*" in project_array):
            continue
        if expanded_test_labels and selection_key not in expanded_test_labels:
            logging.info(f"Excluding job {job_name} since it's not in the test labels")
            continue
        if set(skip_stages).intersection(component.get("skip_stages", [])):
            logging.info(f"Excluding job {job_name}: its stages are skipped")
            continue
        if build_variant in component.get("skip_build_variant", []):
            logging.info(
                f"Excluding job {job_name}: skip_build_variant lists {build_variant}"
            )
            continue
        include = block.get("include_family", [])
        if include and not _family_matches(include, amdgpu_families, gfx_targets):
            logging.info(f"Excluding job {job_name}: not in its include_family")
            continue
        exclude = block.get("exclude_family", [])
        if exclude and _family_matches(exclude, amdgpu_families, gfx_targets):
            logging.info(f"Excluding job {job_name}: in its exclude_family")
            continue
        job = _derive_rocjitsu_job(
            component,
            family_info=family_info,
            run_test_type=run_test_type,
            build_variant=build_variant,
        )
        if job is None:
            logging.info(
                f"Excluding job {job_name}: no emulated tier at or below "
                f"{run_test_type}, or no emulation runner for {build_variant}"
            )
            continue
        logging.info(
            f"Requesting job {job_name} with test_type {job['test_type']} on "
            f"{job['test_runner']}"
        )
        jobs.append(job)
    return jobs


def compute_test_configurations(
    *,
    platform: str,
    amdgpu_families: str | None = None,
    amdgpu_targets: list[str] | None = None,
    test_type: str = "standard",
    test_labels: list[str] | None = None,
    projects_to_test: str = "*",
    skip_stages: list[str] | None = None,
    build_variant: str = "release",
    test_runs_on: str | None = None,
    test_runs_on_cpu: str | None = None,
    event_name: str | None = None,
    actor: str | None = None,
    rocjitsu_emulate: bool = False,
) -> dict:
    """Compute the test configurations for one GPU family on one platform.

    This is the library entry point, taking everything it needs as arguments so
    callers other than the CI step can reach it. run() wraps it for the
    standalone script path used by test_artifacts.yml, reading each argument
    from the environment there.

    ``test_runs_on`` distinguishes None (not supplied, so fall back to the
    static family matrix) from "" (supplied but gated, so GPU tests are
    suppressed and only CPU-only components run).

    ``event_name`` and ``actor`` are the GitHub Actions context
    (GITHUB_EVENT_NAME / GITHUB_ACTOR), used only to detect the manual dispatch
    that pins every GPU job to ``test_runs_on``. Omitting them reads as "not a
    manual dispatch", which is what a caller outside Actions wants.

    ``rocjitsu_emulate`` adds a "<component> (rocjitsu)" CPU-runner job for each
    selected component with a "rocjitsu" block (Linux, families with a
    rocjitsu-config). See the block reference above test_matrix.

    Returns a dict with "sanity_component", "components" and "platform".
    """
    amdgpu_targets = amdgpu_targets or []
    test_labels = test_labels or []
    skip_stages = skip_stages or []
    # The run's tier, before any test_type_for_family override for the hardware.
    run_test_type = test_type
    # What this run has artifacts for. Empty means nothing was skipped.
    available = testable_components(skip_stages)

    # Check for ci:run-multi-gpu label to force multi-GPU tests
    enable_multi_gpu_by_label = "ci:run-multi-gpu" in test_labels
    if enable_multi_gpu_by_label:
        logging.info("Multi-GPU tests forced via ci:run-multi-gpu label")

    # Get runner config for per-component runner selection
    # This enables better load distribution across runner pools
    test_runs_on_labels = None
    test_runs_on_default = None
    # Multi-GPU runner pools for this family, keyed by their config key
    # (e.g. "test-runs-on-multi-gpu-labels", "test-runs-on-2gpu").
    multi_gpu_pools = {}
    # For ASAN builds, use the sandbox runner if available
    test_runs_on_sandbox = None
    # Labels whose jobs get Apptainer container options: the known ones plus
    # every label in the family's Apptainer pools.
    apptainer_labels = set(_APPTAINER_RUNNER_LABELS)

    # The caller's GPU runner carries the policy decision (e.g., trigger gating).
    # When set to empty, GPU tests are gated but CPU-only tests
    # (linux_cpu_runner: True) can still run.
    test_runs_on_from_workflow = test_runs_on
    # CPU runner: prefer the caller's value, fall back to get_cpu_test_runner()
    test_runs_on_cpu = test_runs_on_cpu or get_cpu_test_runner(platform)
    gpu_tests_gated = test_runs_on_from_workflow == ""
    if gpu_tests_gated:
        logging.info(
            "GPU tests gated (TEST_RUNS_ON is empty), only CPU-only components will run"
        )

    # Resolved once, since the dispatch context cannot change mid-run. The
    # sanity job gets its own value because it honors a bot's dispatch too.
    manual_runs_on = _manual_test_runs_on(
        event_name=event_name, actor=actor, test_runs_on=test_runs_on
    )
    manual_runs_on_sanity = _manual_test_runs_on(
        event_name=event_name, actor=actor, test_runs_on=test_runs_on, sanity=True
    )

    if amdgpu_families:
        shortened_family = amdgpu_families.split("-")[0].lower()
        all_families = get_all_families_for_trigger_types(
            ["presubmit", "postsubmit", "nightly"]
        )
        if shortened_family in all_families:
            # wsl has no entry of its own here; its runner is TEST_RUNS_ON.
            platform_info = all_families[shortened_family].get(platform, {})
            # Use policy-gated value from workflow if available, otherwise use static matrix
            if gpu_tests_gated:
                # GPU tests are gated - don't use runner labels or defaults for GPU
                # This includes multi-GPU runners since they are also GPU tests
                test_runs_on_labels = None
                test_runs_on_default = ""
            else:
                if test_runs_on_from_workflow is not None:
                    # Open the weighted pool only when TEST_RUNS_ON is the family
                    # default, and not a manual dispatch. PR/push/nightly spread
                    # by count. A manual dispatch, kernel/test label, or one pool
                    # entry was chosen on purpose; spreading would ignore it.
                    if (
                        test_runs_on_from_workflow == platform_info.get("test-runs-on")
                        and not manual_runs_on
                    ):
                        test_runs_on_labels = pool_with_apptainer(
                            platform_info, "test-runs-on-labels"
                        )
                    # Pool stays empty: every GPU job uses TEST_RUNS_ON.
                    test_runs_on_default = test_runs_on_from_workflow
                else:
                    # Fallback to static matrix (backward compatibility)
                    test_runs_on_labels = pool_with_apptainer(
                        platform_info, "test-runs-on-labels"
                    )
                    test_runs_on_default = platform_info.get("test-runs-on", "")
                multi_gpu_pools = {
                    key: (
                        pool_with_apptainer(platform_info, key)
                        if key in APPTAINER_POOL_KEYS
                        else platform_info[key]
                    )
                    for key in MULTI_GPU_RUNNER_KEYS
                    if key in platform_info
                }
                # Union of the hardcoded set (linux-gfx950-{1,8}gpu-crusoe-rocm)
                # and labels read from the config file
                # (test-runs-on-apptainer-labels, test-runs-on-multi-gpu-apptainer-labels).
                # A label in both stays one entry. Hardcoded labels still drop
                # "--user 0:0" on a manual linux-gfx950-1gpu-crusoe-rocm pin when
                # the config file has no Apptainer pools. A config-only label,
                # e.g. linux-gfx950-1gpu-newcsp-rocm, must be added here, or its
                # job keeps using the Docker options (--user 0:0, --cap-add)
                # instead of the Apptainer ones and fails on that runner.
                apptainer_labels |= {
                    entry["label"]
                    for key in APPTAINER_POOL_KEYS.values()
                    for entry in platform_info.get(key, [])
                }
            test_runs_on_sandbox = platform_info.get("test-runs-on-sandbox", "")

            # Enforce test_type_for_family if set in the family matrix.
            # This is a strict override - families with limited hardware (e.g., MI455)
            # should always run quick tests regardless of what's passed in TEST_TYPE.
            # Emulated jobs are not limited by the family's hardware (run_test_type).
            test_type_for_family = platform_info.get("test_type_for_family")
            if test_type_for_family and test_type_for_family != test_type:
                logging.info(
                    f"Overriding test_type from '{test_type}' to '{test_type_for_family}' "
                    f"(test_type_for_family for {amdgpu_families})"
                )
                test_type = test_type_for_family

    logging.info(f"Selecting projects: {projects_to_test}")

    logging.info(f"Using test_matrix ({len(test_matrix)} test(s))")

    # This string -> array conversion ensures no partial strings are detected during test selection (ex: "hipblas" in ["hipblaslt", "rocblas"] = false)
    project_array = [item.strip() for item in projects_to_test.split(",")]

    # Component selectors named by test:* labels. ci:* are control labels, not
    # selectors, and must be dropped *before* "test:" is stripped: stripping
    # first turns ci:test:gfx94x into the apparent component "gfx94x", which
    # matches no job and (with no scope) empties the matrix. Group labels
    # expand last (test:rocgdb -> the two rocgdb jobs).
    expanded_test_labels = [
        member
        for label in (
            c.removeprefix("test:") for c in test_labels if not c.startswith("ci:")
        )
        for member in TEST_LABEL_GROUPS.get(label, [label])
    ]

    # test:* labels and projects_to_test combine as a union, not an
    # intersection: a label requests an extra component, it does not narrow the
    # components the changed files already selected.
    #
    # The exception is projects_to_test == "*", which means no scope was
    # computed at all. There is nothing to add to, and a union would select
    # every component, so the labels become the entire selection instead.
    scope_is_known = "*" not in project_array
    labels_are_the_scope = bool(expanded_test_labels) and not scope_is_known
    if expanded_test_labels and not labels_are_the_scope:
        logging.info(
            f"Test labels {sorted(set(expanded_test_labels))} are added to the "
            f"project scope {sorted(project_array)}"
        )

    all_components = []
    for key in test_matrix:
        job_name = test_matrix[key]["job_name"]

        excluded_stages = set(skip_stages).intersection(
            test_matrix[key].get("skip_stages", [])
        )
        if excluded_stages:
            logging.info(
                f"Excluding {job_name}: stages {sorted(excluded_stages)} are skipped"
            )
            continue

        if build_variant in test_matrix[key].get("skip_build_variant", []):
            logging.info(
                f"Excluding job {job_name}: skip_build_variant lists {build_variant}"
            )
            continue

        # Resolve the individual gfx targets for the current family once, so both
        # include_family and exclude_family can match either the family group
        # string (e.g. "gfx120X-all") passed via AMDGPU_FAMILIES or the individual
        # gfx targets within that family (e.g. "gfx1200", "gfx1201"). AMDGPU_TARGETS
        # (fetch-gfx-targets after the caller's family overrides) wins over the matrix.
        _family_gfx_targets = amdgpu_targets
        if (
            not _family_gfx_targets
            and amdgpu_families
            and shortened_family
            and shortened_family in all_families
        ):
            _family_gfx_targets = (
                all_families[shortened_family]
                .get(platform, {})
                .get("fetch-gfx-targets", [])
            )

        # include_family (opt-in) and exclude_family (opt-out) together decide
        # whether a job runs: it runs only when it matches an include (if any are
        # listed for this platform) and matches no exclude. Matching is exact
        # membership.
        _include_list = test_matrix[key].get("include_family", {}).get(platform, [])
        if _include_list and not _family_matches(
            _include_list, amdgpu_families, _family_gfx_targets
        ):
            logging.info(
                f"Excluding job {job_name} for platform {platform} and family "
                f"{amdgpu_families}: not listed in include_family"
            )
            continue

        _exclude_list = test_matrix[key].get("exclude_family", {}).get(platform, [])
        if _exclude_list and _family_matches(
            _exclude_list, amdgpu_families, _family_gfx_targets
        ):
            logging.info(
                f"Excluding job {job_name} for platform {platform} and family {amdgpu_families}"
            )
            continue

        # Key used for test-label / project selection. Split jobs (e.g. the
        # multi-GPU variants) declare a "base_project" so that selecting the base
        # component (via `test:hipfft` label or PROJECTS_TO_TEST=hipfft) also picks
        # up the variant, which otherwise has no matching label of its own.
        selection_key = test_matrix[key].get("base_project", key)

        # When there is no projects_to_test scope, the labels are the whole
        # selection, so drop anything they do not name. Benchmarks never use
        # test_labels (always empty list).
        if (
            key != "sanity"
            and labels_are_the_scope
            and selection_key not in expanded_test_labels
        ):
            logging.info(f"Excluding job {job_name} since it's not in the test labels")
            continue

        # Each test needs artifacts from some build stage, but build jobs may be
        # excluded for a number of reasons. Exclude test jobs whose build
        # requirements are not available.
        if key != "sanity" and available and selection_key not in available:
            logging.info(f"Excluding job {job_name}: not built by this run's stages")
            continue

        # Tier gate: a component may declare which test tiers it runs on via
        # "test_types". Skip it entirely (schedule no job) for any TEST_TYPE not in
        # the list -- e.g. miopen-dbsync runs standard/comprehensive/full only, never
        # quick, and the hipfft/rocfft multi-GPU split jobs run comprehensive/full
        # only. Omit the field to run on every tier.
        component_test_type = test_type
        allowed_test_types = test_matrix[key].get("test_types")
        if allowed_test_types and component_test_type not in allowed_test_types:
            logging.info(
                f"Excluding job {job_name}: test_type {component_test_type} not in {allowed_test_types}"
            )
            continue

        # If the test is enabled for a particular platform and a particular (or all) projects are selected.
        # Note: Sanity goes through the same all_components loop as other components, but is separated
        # into its own sanity_component GHA output after the loop (see gha_set_output below).
        # Split jobs match via selection_key (base_project) so PROJECTS_TO_TEST=hipfft
        # also selects hipfft-multi-gpu.
        # A test:* label also selects a job on its own, in addition to whatever
        # projects_to_test selected, so requesting an extra component never
        # costs the run the components the changed files selected. The
        # availability check above still applies: a label cannot schedule a test
        # whose artifacts this run did not build.
        if platform in test_matrix[key]["platform"] and (
            key == "sanity"
            or selection_key in project_array
            or "*" in project_array
            or selection_key in expanded_test_labels
        ):
            logging.info(
                f"Requesting job {job_name} with test_type {component_test_type}"
            )

            # Hip-tests on Windows run with both PAL and ROCR backends.
            # See: https://github.com/ROCm/TheRock/issues/3587
            if key == "hip-tests" and platform == "windows":
                base = test_matrix[key]
                total_shards = base.get("total_shards_dict", {}).get(platform, 1)
                if test_type == "quick":
                    total_shards = 1

                shard_arr = list(range(1, total_shards + 1))

                pal_entry = {
                    **_common_settings,
                    "job_name": "hip-tests (PAL)",
                    "fetch_artifact_args": base["fetch_artifact_args"],
                    "timeout_minutes": base["timeout_minutes"],
                    "test_script": base["test_script"],
                    "platform": base["platform"],
                    "total_shards": total_shards,
                    "test_type": test_type,
                    "shard_arr": shard_arr,
                    "gpu_enable_pal": "1",
                }
                all_components.append(pal_entry)

                rocr_entry = {
                    **_common_settings,
                    "job_name": "hip-tests (ROCR)",
                    "fetch_artifact_args": base["fetch_artifact_args"],
                    "timeout_minutes": base["timeout_minutes"],
                    "test_script": base["test_script"],
                    "platform": base["platform"],
                    "total_shards": total_shards,
                    "test_type": test_type,
                    "shard_arr": shard_arr,
                    "gpu_enable_pal": "0",
                }
                all_components.append(rocr_entry)
                continue

            job_config_data = {**_common_settings, **test_matrix[key]}
            job_config_data["test_type"] = component_test_type

            # A component declares the families it is advisory on via
            # "expect_failure" (see the key reference above). Resolve that
            # declaration down to the single boolean the workflows read --
            # test_component.yml compares it with `== true` to set
            # continue-on-error, so the emitted value must never stay a map.
            _xfail = job_config_data.get("expect_failure")
            if _xfail:
                job_config_data["expect_failure"] = _family_matches(
                    _xfail.get(platform, []), amdgpu_families, _family_gfx_targets
                )

            # tensilelite: append the tensilelite/tests C++ gtest suite (run via
            # ctest -L <test_type>, driven by the shared test_runner.py) after
            # the existing pytest stage, for every tier except quick -- that
            # component's test_categories.yaml only defines standard/
            # comprehensive/full so far (promote to quick once the standard
            # tier proves stable). See AIHPBLAS-4410.
            #
            # TODO(#7851): this is a temporary special-case. test_runner.py
            # only knows how to run the C++/ctest suite today, so the pytest
            # and ctest stages have to be chained here instead. Fold both
            # into test_runner.py's own dual-mode support and drop this
            # branch once that lands.
            if key == "tensilelite" and test_type != "quick":
                job_config_data["test_script"] = (
                    job_config_data["test_script"]
                    + f" && TEST_COMPONENT=hipblaslt-tensilelite python {_get_script_path('test_runner.py')}"
                )
                # +15 min over the pytest-only baseline for the added ctest
                # stage; re-measure once CI timing is observed and adjust.
                job_config_data["timeout_minutes"] = (
                    job_config_data["timeout_minutes"] + 15
                )

            # For CI testing, we construct a shard array based on "total_shards" from "fetch_test_configurations.py"
            # This way, the test jobs will be split up into X shards. (ex: [1, 2, 3, 4] = 4 test shards)
            # For display purposes, we add "i + 1" for the job name (ex: 1 of 4). During the actual test sharding in the test executable, this array will become 0th index
            total_shards = job_config_data.get("total_shards_dict", {}).get(platform, 1)
            # If the test type is quick tests, we only need one shard for the test job
            if test_type == "quick":
                total_shards = 1
            job_config_data["shard_arr"] = [i + 1 for i in range(total_shards)]
            job_config_data["total_shards"] = total_shards

            # If the test requires multi GPU testing, we use a multi-GPU test runner for this specific test
            # Inside the "multi_gpu" field, we have a mapping of amdgpu_family -> bool (if multi GPU testing is enabled for that family)
            # If the multi GPU test runner is not enabled, we will skip the test
            if "multi_gpu" in test_matrix[key]:
                # Skip multi-GPU tests for quick runs unless enable_multi_gpu_by_label is set.
                # Jobs that require multi-GPU runners (defined via "multi_gpu" in their config)
                # only run on standard, comprehensive, or full tiers by default.
                if test_type == "quick" and not enable_multi_gpu_by_label:
                    logging.info(
                        f"Excluding job {job_name}: multi-GPU tests skipped for quick runs (capacity constraint)"
                    )
                    continue

                # Check if this family has multi-GPU runner support, OR if enable_multi_gpu_by_label is set
                family_has_multi_gpu = (
                    platform in test_matrix[key]["multi_gpu"]
                    and amdgpu_families in test_matrix[key]["multi_gpu"][platform]
                )

                if family_has_multi_gpu or enable_multi_gpu_by_label:
                    # Mark this component as needing a multi-GPU runner.
                    # The actual runner selection is done in the per-component loop below.
                    job_config_data["multi_gpu_runner"] = True
                    logging.info(f"Including job {job_name} for multi-GPU testing")
                else:
                    # If the architecture is not available for multi GPU testing, we skip the test requiring multi GPU
                    logging.info(
                        f"Excluding job {job_name} since multi GPU testing is not available for family {amdgpu_families}"
                    )
                    continue

            all_components.append(job_config_data)

    # Per-component runner selection for better load distribution
    # Each component gets its own independent random draw based on configured weights
    # For ASan builds, use the sandbox runner to isolate potentially failing tests.
    # This matches multiple build variants, including "asan", "host-asan",
    # "asan-debug", and "host-asan-debug".
    logging.info("")
    logging.info("Assigning runners to requested jobs...")
    is_asan_build = "asan" in build_variant
    components_with_runners = []
    for component in all_components:
        job_name = component.get("job_name", "unknown")
        if "multi_gpu_runner" in component:
            # Multi-GPU components use multi-GPU runner labels, from the tier
            # matching their "gpu_count" when the family configures one.
            pool = component.get("multi_gpu_pool")
            runner = _select_multi_gpu_runner(
                job_name=job_name,
                pool=pool,
                pools=multi_gpu_pools,
                is_asan_build=is_asan_build,
            )
            if not runner:
                # No matching runner for this family; skip the component rather
                # than moving it onto a pool with a different GPU count.
                logging.info(
                    f"  Excluding {job_name}: multi-GPU required but no "
                    f"{pool or 'multi-gpu'} runner configured"
                )
                continue
            component["multi_gpu_runner"] = runner
        elif "test_runner" not in component:
            # Regular components use standard runner labels.
            # Skip if test_runner is already pre-pinned (e.g. rocgdb-corefile).
            is_cpu_only = component.get("linux_cpu_runner", False)
            if is_cpu_only:
                if test_runs_on_cpu:
                    component["test_runner"] = test_runs_on_cpu
                    logging.info(
                        f"  {job_name}: CPU-only, using runner: {test_runs_on_cpu}"
                    )
                else:
                    logging.info(
                        f"  Excluding {job_name}: CPU runner required but none configured"
                    )
                    continue
            elif is_asan_build and test_runs_on_sandbox:
                # For ASAN builds, use the sandbox runner if available
                component["test_runner"] = test_runs_on_sandbox
                logging.info(
                    f"  {job_name}: using ASAN sandbox runner: {test_runs_on_sandbox}"
                )
            elif test_runs_on_labels:
                excluded = _POOL_EXCLUDED_LABELS.get(job_name, [])
                pool = [e for e in test_runs_on_labels if e["label"] not in excluded]
                component["test_runner"] = (
                    select_weighted_label(pool, job_name)
                    if pool
                    else test_runs_on_default
                )
            elif test_runs_on_default:
                component["test_runner"] = test_runs_on_default
            else:
                # No GPU runner available and component requires GPU - skip it
                logging.info(
                    f"  Excluding {job_name}: GPU runner required but none configured"
                )
                continue

        # Follow the runner the job really gets: a manual pin, then whole node.
        manual_runner = (
            ""
            if component.get("linux_cpu_runner")
            else (manual_runs_on_sanity if job_name == "sanity" else manual_runs_on)
        )
        if manual_runner:
            # test_artifacts.yml will run the job on the label typed in the
            # dispatch form, so replace the machine picked above with that one.
            runner_key = (
                "multi_gpu_runner" if "multi_gpu_runner" in component else "test_runner"
            )
            component[runner_key] = manual_runner
            logging.info(f"  {job_name}: manual run, using runner: {manual_runner}")
        # 1-GPU Crusoe hides the other GPUs. Map
        # linux-gfx950-1gpu-crusoe-rocm to linux-gfx950-8gpu-crusoe-rocm
        # from the label this job got: manual pin, else drawn test_runner
        # (a pool pick counts), else the family default. OSSCI is absent
        # from the map, so those jobs stay put.
        whole_node_runner = _APPTAINER_WHOLE_NODE_LABELS.get(
            manual_runner or component.get("test_runner") or test_runs_on_default
        )
        if whole_node_runner and "multi_gpu_runner" in component:
            component["multi_gpu_runner"] = whole_node_runner
            # Tells test_artifacts.yml not to replace it with the test_runs_on input.
            component["whole_node"] = True
            logging.info(f"  {job_name}: whole node, using runner: {whole_node_runner}")
        components_with_runners.append(component)

    if rocjitsu_emulate:
        components_with_runners.extend(
            _rocjitsu_jobs(
                platform=platform,
                amdgpu_families=amdgpu_families,
                amdgpu_targets=amdgpu_targets,
                run_test_type=run_test_type,
                test_labels=test_labels,
                project_array=project_array,
                skip_stages=skip_stages,
                build_variant=build_variant,
            )
        )

    # Build container options for all components (concatenates base, GPU, and job-specific options)
    all_components = [
        _build_container_options(c, platform, amdgpu_families, apptainer_labels)
        for c in components_with_runners
    ]

    all_components = [_strip_internal_keys(c) for c in all_components]

    # Separate sanity from the regular component matrix.
    sanity_component = next(
        (c for c in all_components if c.get("job_name") == "sanity"), None
    )
    output_matrix = [c for c in all_components if c.get("job_name") != "sanity"]

    return {
        "sanity_component": sanity_component,
        "components": output_matrix,
        "platform": platform,
    }


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--platform",
        type=str,
        choices=["linux", "windows", "wsl"],
        default=platform_module.system().lower(),
        help=(
            "Platform to configure tests for: linux, windows, or wsl (the Linux"
            " build on a WSL-hosted runner, passed as TEST_RUNS_ON)"
        ),
    )
    args, _ = parser.parse_known_args()
    result = compute_test_configurations(
        platform=args.platform,
        amdgpu_families=os.getenv("AMDGPU_FAMILIES"),
        # configure_multi_arch_ci.py passes ",".join(fetch-gfx-targets): no spaces to strip.
        amdgpu_targets=[t for t in os.getenv("AMDGPU_TARGETS", "").split(",") if t],
        test_type=os.getenv("TEST_TYPE", "standard"),
        test_labels=_parse_test_labels(os.getenv("TEST_LABELS") or "[]"),
        projects_to_test=os.getenv("PROJECTS_TO_TEST", "*"),
        skip_stages=os.getenv("SKIP_STAGES", "").split(","),
        build_variant=os.getenv("BUILD_VARIANT", "release"),
        test_runs_on=os.getenv("TEST_RUNS_ON"),
        test_runs_on_cpu=os.getenv("TEST_RUNS_ON_CPU"),
        event_name=os.getenv("GITHUB_EVENT_NAME"),
        actor=os.getenv("GITHUB_ACTOR"),
        rocjitsu_emulate=os.getenv("ROCJITSU_EMULATE", "false") == "true",
    )
    gha_set_output(
        {
            "sanity_component": json.dumps(result["sanity_component"]),
            "components": json.dumps(result["components"]),
            "platform": result["platform"],
        }
    )


if __name__ == "__main__":
    run()
