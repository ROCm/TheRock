# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
AMD GPU Family Matrix and runner selection utilities for GitHub workflows.

Architecture:
- SUPPORTED BUILD ARCHITECTURES are defined locally in this file (TheRock repo).
  This is the source of truth for what GPU families can be built.
- CI RUNNER CONFIGURATION is loaded from external config when available
  (https://github.com/ROCm/therock-ci-config). This only provides runner labels
  (test-runs-on, etc.) for where tests can actually be executed.

The external config overlays runner labels onto the local architecture definitions.
A family can exist for building even without CI runners configured for testing.

Trigger-based build and test selection:
- Each family specifies `builds_on_trigger` and `tests_on_trigger` lists
- Trigger types: presubmit, postsubmit, submodule_bump, nightly
- workflow_dispatch (on_demand) implicitly allows all families
- Families are included in builds when any active trigger is in builds_on_trigger
- Tests run when any active trigger is in tests_on_trigger

TODO(#2200): clarify AMD GPU family selection
"""

import copy
import os
import random
import sys
from pathlib import Path

# Valid trigger types for builds_on_trigger and tests_on_trigger fields.
# Note: "on_demand" (workflow_dispatch) is implicit - all families are allowed
# when manually triggered, so it's not included in the explicit trigger lists.
VALID_TRIGGERS = frozenset(["presubmit", "postsubmit", "submodule_bump", "nightly"])

# Pool names a component may request via "multi_gpu_pool" in
# fetch_test_configurations.py. Omitting the field requests the default 8-GPU
# pool, which has no name here because it is not opt-in.
MULTI_GPU_POOL_NAMES = frozenset(["2gpu", "4gpu"])

# Family keys holding a multi-GPU runner pool: the default pool
# ("test-runs-on-multi-gpu") and each named pool above, each with an optional
# "-labels" weighted list variant, plus "test-runs-on-multi-gpu-sandbox", the
# ASan counterpart of "test-runs-on-sandbox". The config publishes one sandbox
# pool per family rather than one per GPU-count tier, and its machines hold two
# GPUs, so only the "2gpu" pool draws it (see _select_multi_gpu_runner());
# larger tiers would not fit and keep their regular runners. When adding a
# pool, add it to both this list and MULTI_GPU_POOL_NAMES or its key will not
# be forwarded to the test matrix.
MULTI_GPU_RUNNER_KEYS = [
    "test-runs-on-multi-gpu",
    "test-runs-on-multi-gpu-labels",
    "test-runs-on-multi-gpu-sandbox",
    "test-runs-on-2gpu",
    "test-runs-on-2gpu-labels",
    "test-runs-on-4gpu",
    "test-runs-on-4gpu-labels",
]

# Apptainer runner pools (e.g. Crusoe), joined to the pool on the left only by
# component tests (fetch_test_configurations.py), which set Apptainer container
# options. Older TheRock checkouts read the same config file and do not read
# these keys.
APPTAINER_POOL_KEYS = {
    "test-runs-on-labels": "test-runs-on-apptainer-labels",
    "test-runs-on-multi-gpu-labels": "test-runs-on-multi-gpu-apptainer-labels",
}
# Optional {"labels": [...], "repositories": [...]}: runners still being
# onboarded (e.g. a new CSP), drawn only by jobs of these repositories, where
# their runner manager watches for jobs. Absent means no restriction.
ONBOARDING_RUNNERS_KEY = "onboarding-runners"


def _log(*args, **kwargs):
    print(*args, **kwargs)
    sys.stdout.flush()


def load_external_runner_config() -> dict | None:
    """Load external CI runner config from CI_CONFIG_PATH if set.

    The CI config API lives in therock-ci-config repo, which is checked out
    to CI_CONFIG_PATH. Returns None if CI_CONFIG_PATH is not set or config
    doesn't exist.

    The external config only provides runner labels (test-runs-on, etc.),
    not the full family definitions. Build architecture support is defined
    locally in this file.
    """
    ci_config_path = os.environ.get("CI_CONFIG_PATH", "").strip()
    if not ci_config_path:
        _log("CI_CONFIG_PATH not set, using local runner definitions")
        return None
    config_path = Path(ci_config_path)
    sys.path.insert(0, str(config_path))
    try:
        from ci_config_api import load_config
    except ImportError:
        _log(f"CI config API not found at {ci_config_path}, using local fallback")
        return None
    try:
        config = load_config(version=2, config_path=config_path)
    except Exception as e:
        _log(f"Failed to load CI config from {ci_config_path}: {e}")
        return None
    _log(f"Loaded external runner config from {ci_config_path}")
    result = {
        "runner_labels": config.get_gpu_runner_labels(),
        "build_runners": config.build_runners,
    }
    # Load CPU test runners if explicitly configured (optional, falls back to build_runners)
    if hasattr(config, "_raw") and "cpu_test_runners" in config._raw:
        result["cpu_test_runners"] = config._raw["cpu_test_runners"]
    return result


def is_asan():
    """Determines if this is an ASAN-family build using BUILD_VARIANT env var.

    Matches "asan", "host-asan" and their "-debug" forms, like the check in
    fetch_test_configurations.py. An exact match on "asan" leaves host-asan test
    jobs without the ASAN handling their callers apply -- most visibly the
    LD_PRELOAD in test_hiptests.py, without which Catch2 cannot load the
    instrumented binaries to enumerate tests.
    """
    return "asan" in os.getenv("BUILD_VARIANT", "")


def select_weighted_label(labels_config: list[dict], context_name: str) -> str:
    """Select a runner label via weighted random pick.

    Supports both 'count' (preferred) and 'weight' fields for backwards compatibility.
    Solo entries are returned as-is regardless of weight; weights are relative
    and need not sum to 1.0.
    """
    if len(labels_config) == 1:
        selected = labels_config[0]
        print(f"  {context_name}: selected runner: {selected['label']}")
        return selected["label"]

    # Use count if available, otherwise weight
    weight_key = "count" if "count" in labels_config[0] else "weight"
    weights = [config[weight_key] for config in labels_config]
    selected = random.SystemRandom().choices(labels_config, weights=weights, k=1)[0]
    print(
        f"  {context_name}: selected runner ({weight_key}={selected[weight_key]}): "
        f"{selected['label']}"
    )
    return selected["label"]


# Build runner configuration for Linux builds
# Uses weight-based distribution (0.0-1.0 probability)
# Sanitizer builds (asan/tsan) use large runners with ramdisk support
BUILD_RUNNER_LABELS = {
    "linux": {
        "default": [
            {"label": "aws-linux-scale-rocm-prod", "weight": 1.0},
        ],
        "small": [
            {"label": "aws-linux-scale-rocm-small", "weight": 1.0},
        ],
        "medium": [
            {"label": "aws-linux-scale-rocm-medium", "weight": 1.0},
        ],
        "sanitizer": [
            {"label": "aws-linux-scale-rocm-large", "weight": 1.0},
        ],
    },
    "windows": {
        "default": [
            {"label": "aws-windows-scale-rocm-prod-mix", "weight": 1.0},
        ],
    },
}


def select_build_runner(
    platform: str,
    build_variant: str,
    size: str = "large",
    triggers: set[str] | None = None,
) -> str:
    """Select a build runner label based on platform, build variant, and size.

    Args:
        platform: "linux" or "windows"
        build_variant: build variant string (e.g. "release", "asan", "tsan")
        size: runner pool size — "small", "medium", or "large" (default).
              Sanitizer variants always use the sanitizer (large) pool regardless
              of size. Platforms without a size-specific pool fall back to default.
        triggers: set of active CI trigger names (e.g. {"presubmit", "submodule_bump"}).
                  When "submodule_bump" is present, uses the "bump" runner pool if
                  configured, to isolate bump PRs from the weighted Azure/AWS split.
    """
    build_runner_labels = get_build_runner_labels()
    if platform not in build_runner_labels:
        print(f"  No build runner config for platform {platform}, using default")
        return ""

    platform_config = build_runner_labels[platform]

    # Sanitizer builds are memory-intensive; large stages use a dedicated
    # sanitizer runner pool. Small/medium stages use their normal pools since
    # they don't require the extra memory headroom.
    if "san" in build_variant and size not in ("small", "medium", "native_package"):
        labels_config = platform_config.get("sanitizer", platform_config["default"])
        context_name = f"build-runner ({platform}, {build_variant})"
    elif triggers and "submodule_bump" in triggers and "bump" in platform_config:
        labels_config = platform_config["bump"]
        context_name = f"build-runner-bump ({platform})"
    elif size == "native_package":
        # Native package jobs (deb/rpm) need medium runners for sanitizer builds
        # due to artifact extraction disk pressure (see TheRock#10095). All other
        # variants use small.
        resolved = "medium" if "san" in build_variant else "small"
        labels_config = platform_config.get(resolved, platform_config["default"])
        context_name = f"build-runner-native-package ({platform}, →{resolved})"
    elif size in ("small", "medium"):
        labels_config = platform_config.get(size, platform_config["default"])
        context_name = f"build-runner-{size} ({platform})"
    else:
        labels_config = platform_config["default"]
        context_name = f"build-runner ({platform})"

    return select_weighted_label(labels_config, context_name)


all_build_variants = {
    "linux": {
        "release": {
            "build_variant_label": "release",
            "build_variant_suffix": "",
            # TODO: Enable linux-release-package once capacity and rccl link
            # issues are resolved. https://github.com/ROCm/TheRock/issues/1781
            # "build_variant_cmake_preset": "linux-release-package",
            "build_variant_cmake_preset": "",
        },
        # full ASAN builds are run on nightly
        "asan": {
            "build_variant_label": "asan",
            "build_variant_suffix": "asan",
            "build_variant_cmake_preset": "linux-release-asan",
        },
        # host ASAN builds are run on nightly, with intent to run on presubmit and postsubmit
        # host ASAN detects memory errors on host code (excluding kernel binaries), while ASAN sanitizes everything
        "host-asan": {
            "build_variant_label": "host-asan",
            "build_variant_suffix": "host-asan",
            "build_variant_cmake_preset": "linux-release-host-asan",
        },
        # Debug variants: same as asan/host-asan but with RelWithDebInfo + -g1 -gdwarf-4.
        # Used for nightly and release ASAN builds where stack traces need source line info.
        "asan-debug": {
            "build_variant_label": "asan-debug",
            "build_variant_suffix": "asan",
            "build_variant_cmake_preset": "linux-release-asan-debug",
        },
        "host-asan-debug": {
            "build_variant_label": "host-asan-debug",
            "build_variant_suffix": "host-asan",
            "build_variant_cmake_preset": "linux-release-host-asan-debug",
        },
        "tsan": {
            "build_variant_label": "tsan",
            "build_variant_suffix": "tsan",
            "build_variant_cmake_preset": "linux-release-tsan",
        },
    },
    "windows": {
        "release": {
            "build_variant_label": "release",
            "build_variant_suffix": "",
            "build_variant_cmake_preset": "windows-release",
        },
    },
}

"""
amdgpu_family_info_matrix dictionary fields:
- test-runs-on: (required) GitHub runner label for this architecture
- test-runs-on-labels: (optional) List of runner label configs for load balancing across pools.
    Each entry is a dict with "label" and "count" (number of available runners).
    When present, overrides test-runs-on for runner selection.
- test-runs-on-multi-gpu: (optional) GitHub runner label for multi-GPU tests for this architecture.
    This is the default (8-GPU) multi-GPU pool.
- test-runs-on-multi-gpu-labels: (optional) List of runner label configs for multi-GPU load balancing.
    Same format as test-runs-on-labels.
- test-runs-on-<N>gpu / test-runs-on-<N>gpu-labels: (optional) pool for multi-GPU components that
    only need N GPUs, e.g. "test-runs-on-2gpu" for rccl. A component opts in with
    "multi_gpu_pool" in fetch_test_configurations.py. Pools never fall back to one another: a
    family without the named pool skips those components, so 2-GPU-capable jobs stay off the
    scarce 8-GPU nodes and jobs needing 8 GPUs never land on a 2-GPU node.
- test-runs-on-multi-gpu-sandbox: (optional) ASan sandbox runner shared by multi-GPU jobs, the
    counterpart of test-runs-on-sandbox. These machines hold 2 GPUs, so only the "2gpu" pool
    draws them; ASan builds prefer it over test-runs-on-2gpu, and absent or blank they fall back
    to that regular pool.
- test-runs-on-apptainer-labels / test-runs-on-multi-gpu-apptainer-labels: (optional) Apptainer
    runner pools (e.g. Crusoe), same format as test-runs-on-labels. Only component tests draw
    them, joined to test-runs-on-labels / test-runs-on-multi-gpu-labels; they get Apptainer
    container options. Python and package tests, and older TheRock, ignore them.
- onboarding-runners: (optional) {"labels": [...], "repositories": [...]}: runners still being
    onboarded. For jobs of other repositories, those labels are removed from every *-labels pool.
    Delete it to open the runners to every repository.
- test-runs-on-kernel: (optional) dict of kernel-specific runner labels, keyed by kernel type (e.g. "oem")
- test-runs-on-wsl: (optional, linux only) GitHub runner label for WSL-hosted GPU runners. With the
    ci:run-wsl label, the Linux build is also tested there, for components listing "wsl" in their platform.
- rocjitsu-config: (optional, linux only) rocjitsu emulator config (a file in share/rocjitsu/configs)
    that emulates this family's GPU. Its presence makes the family emulatable: a generated
    ci:rocjitsu:<family> label (or the family's triggers below) adds "<component> (rocjitsu)"
    CPU-runner test jobs for components with a "rocjitsu" block, independently of the family's
    real-hardware tests.
- rocjitsu-default: (optional, linux only) True to include the family in the ci:run-rocjitsu
    shorthand.
- rocjitsu-tests-on-trigger: (optional, linux only) triggers (as in tests_on_trigger) on which the
    family's emulated tests run without a label. Empty or absent means on request only.
- rocjitsu-timeout-multiplier: (optional, linux only) how many times longer tests take under
    emulation than on the family's GPU (default ROCJITSU_DEFAULT_TIMEOUT_MULTIPLIER). Emulated jobs
    export it to tests as ROCM_TEST_TIMEOUT_MULTIPLIER. It does not change shard counts or the
    component's step timeout.
- family: (required) AMD GPU family name, used for test selection and artifact fetching
- fetch-gfx-targets: (required) list of gfx targets to fetch split test artifacts for (e.g. ["gfx942", "gfx942:xnack+"])
- build_variants: (optional) list of build variants to build for this architecture (e.g. ["release", "asan"])
- builds_on_trigger: (required) list of triggers when this family should BUILD
    Valid triggers: presubmit, postsubmit, submodule_bump, nightly
    Note: workflow_dispatch (on_demand) implicitly allows all families.
- tests_on_trigger: (required) list of triggers when this family should TEST
    Valid triggers: presubmit, postsubmit, submodule_bump, nightly
    Empty list means no tests run for this family.
    Note: workflow_dispatch (on_demand) implicitly allows all families.
- bypass_tests_for_releases: (optional) if enabled, bypass tests for release builds (e.g. by skipping test steps in the workflow, or by not running tests on release builds in test scripts)
- sanity_check_only_for_family: (optional) if enabled, only run sanity check tests for this architecture
- run-full-tests-only: (optional) if enabled, only run full tests for this architecture
- test_type_for_family (optional): forces the test type for this family (e.g., "quick"), overriding the global test_type. Useful for families with limited hardware that should always run quick tests.
- test_labels_for_family (optional): list of test labels to filter which tests run for this family
- disabled_framework_tests (optional): list of ML framework tests to skip on architecture
    Valid values: "pytorch", "jax"
"""
# Unified family matrix with explicit trigger-based build/test configuration.
# Each family specifies exactly when it should build and test via trigger lists.
amdgpu_family_info_matrix = {
    # Primary CI family - builds and tests on all triggers
    "gfx94x": {
        "linux": {
            # TODO: Remove multi-label config once we get dedicated set of machines
            # As we are bringing up mi325, we are using a multi-label configuration to distribute load
            "test-runs-on": "linux-gfx942-1gpu-ccs-csp-ossci-rocm",
            "test-runs-on-labels": [
                {"label": "linux-gfx942-1gpu-ccs-ossci-rocm", "count": 5},  # ccs
                {
                    "label": "linux-gfx942-1gpu-ccs-csp-ossci-rocm",
                    "count": 28,
                },  # ccs-csp
            ],
            # Sandbox runner for ASAN test jobs. Blank or absent falls back to
            # the regular runner.
            "test-runs-on-sandbox": "linux-gfx942-1gpu-asan-sandbox-rocm",
            "test-runs-on-multi-gpu": "linux-gfx942-8gpu-ossci-rocm",
            "test-runs-on-multi-gpu-labels": [
                {"label": "linux-gfx942-8gpu-ossci-rocm", "count": 10},
            ],
            # 2-GPU and 4-GPU slices of the 8-GPU hosts (ROCm/TheRock#5623).
            "test-runs-on-2gpu": "linux-gfx942-2gpu-ossci-rocm",
            "test-runs-on-2gpu-labels": [
                {"label": "linux-gfx942-2gpu-ossci-rocm", "count": 2},
            ],
            "test-runs-on-4gpu": "linux-gfx942-4gpu-ossci-rocm",
            "test-runs-on-4gpu-labels": [
                {"label": "linux-gfx942-4gpu-ossci-rocm", "count": 2},
            ],
            "family": "gfx94X-dcgpu",
            # Individual GPU target(s) on the test runner, for fetching split artifacts.
            # TODO(#3444): ASAN variants may need xnack suffix expansion (e.g. gfx942:xnack+).
            "fetch-gfx-targets": ["gfx942"],
            "build_variants": [
                "release",
                "asan",
                "asan-debug",
                "host-asan",
                "host-asan-debug",
                "tsan",
            ],
            "builds_on_trigger": [
                "presubmit",
                "postsubmit",
                "submodule_bump",
                "nightly",
            ],
            "tests_on_trigger": [
                "presubmit",
                "postsubmit",
                "submodule_bump",
                "nightly",
            ],
        }
    },
    # Builds on presubmit, tests only on nightly
    "gfx110x": {
        "linux": {
            "test-runs-on": "linux-gfx110X-gpu-rocm",
            # WSL-hosted V710 runners (TheRock-Infra wsl-* pools): Linux jobs on a
            # Windows host whose runner lives in WSL2. Used by ci:run-wsl.
            "test-runs-on-wsl": "wsl-gfx1101-gpu-rocm",
            "family": "gfx110X-all",
            "fetch-gfx-targets": ["gfx1100", "gfx1101", "gfx1102", "gfx1103"],
            "bypass_tests_for_releases": True,
            "build_variants": ["release"],
            "builds_on_trigger": [
                "presubmit",
                "postsubmit",
                "submodule_bump",
                "nightly",
            ],
            "tests_on_trigger": ["nightly"],
        },
        "windows": {
            "test-runs-on": "windows-gfx110X-gpu-rocm",
            "family": "gfx110X-all",
            "fetch-gfx-targets": ["gfx1100", "gfx1101", "gfx1102", "gfx1103"],
            "bypass_tests_for_releases": True,
            "build_variants": ["release"],
            "builds_on_trigger": [
                "presubmit",
                "postsubmit",
                "submodule_bump",
                "nightly",
            ],
            "tests_on_trigger": [
                "presubmit",
                "postsubmit",
                "submodule_bump",
                "nightly",
            ],
        },
    },
    # Builds on presubmit, tests only on nightly
    "gfx1151": {
        "linux": {
            "test-runs-on": "linux-gfx1151-gpu-rocm",
            "test-runs-on-kernel": {
                "oem": "linux-strix-halo-gpu-rocm-oem",
            },
            "family": "gfx1151",
            "fetch-gfx-targets": ["gfx1151"],
            "bypass_tests_for_releases": True,
            "build_variants": ["release"],
            "builds_on_trigger": [
                "presubmit",
                "postsubmit",
                "submodule_bump",
                "nightly",
            ],
            "tests_on_trigger": ["nightly"],
        },
        "windows": {
            "test-runs-on": "windows-gfx1151-gpu-rocm",
            "family": "gfx1151",
            "fetch-gfx-targets": ["gfx1151"],
            "build_variants": ["release"],
            "builds_on_trigger": [
                "presubmit",
                "postsubmit",
                "submodule_bump",
                "nightly",
            ],
            # TODO(#3299): Re-enable quick tests once capacity is available for Windows gfx1151
            "tests_on_trigger": ["nightly"],
        },
    },
    # Builds on presubmit, tests only on nightly
    "gfx120x": {
        "linux": {
            "test-runs-on": "linux-gfx120X-gpu-rocm",
            "family": "gfx120X-all",
            "fetch-gfx-targets": ["gfx1200", "gfx1201"],
            "bypass_tests_for_releases": True,
            "build_variants": ["release"],
            "builds_on_trigger": [
                "presubmit",
                "postsubmit",
                "submodule_bump",
                "nightly",
            ],
            "tests_on_trigger": ["nightly"],
        },
        "windows": {
            "test-runs-on": "windows-gfx120X-gpu-rocm",
            "family": "gfx120X-all",
            "fetch-gfx-targets": ["gfx1200", "gfx1201"],
            "bypass_tests_for_releases": True,
            "build_variants": ["release"],
            "builds_on_trigger": [
                "presubmit",
                "postsubmit",
                "submodule_bump",
                "nightly",
            ],
            "tests_on_trigger": ["nightly"],
        },
    },
    # Limited hardware - builds on presubmit, tests only on nightly
    "gfx125x": {
        "linux": {
            # NOTE: MI455 runner supply is very limited.
            "test-runs-on": "linux-mi455-gpu-rocm",
            # Must emulate the shipping gfx1250 revision (nonzero revision_id);
            # amdgpu_family_matrix_test.py checks the config.
            "rocjitsu-config": "gfx1250_mi455x.json",
            "rocjitsu-default": True,
            "rocjitsu-tests-on-trigger": [],
            "family": "gfx125X-dcgpu",
            "fetch-gfx-targets": ["gfx1250"],
            # gfx1250 has xnack enabled by default and is not in the
            # gfx942/gfx950 xnack+ munging list in therock_sanitizers.cmake,
            # so GPU_TARGETS stays plain "gfx1250" for these variants.
            "build_variants": [
                "release",
                "host-asan",
                "host-asan-debug",
            ],
            "builds_on_trigger": [
                "presubmit",
                "postsubmit",
                "submodule_bump",
                "nightly",
            ],
            # Tests only on nightly due to limited hardware
            "tests_on_trigger": ["nightly"],
            # Force quick tests for MI455 hardware
            "test_type_for_family": "quick",
            # PyTorch tests have known failures on MI455 - skip until resolved
            "disabled_framework_tests": ["pytorch"],
        },
    },
    # Postsubmit family - builds on postsubmit, tests only on nightly
    "gfx90a": {
        "linux": {
            "test-runs-on": "linux-gfx90a-1gpu-ossci-rocm",
            "family": "gfx90a",
            "fetch-gfx-targets": ["gfx90a"],
            "build_variants": ["release", "asan-debug", "host-asan"],
            "builds_on_trigger": [
                "postsubmit",
                "submodule_bump",
                "nightly",
            ],
            "tests_on_trigger": ["nightly"],
            # Only run tests when gfx90a label is present on PR
            "trigger_test_label_only": True,
        },
        "windows": {
            "test-runs-on": "",
            "family": "gfx90a",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": [
                "postsubmit",
                "submodule_bump",
                "nightly",
            ],
            "tests_on_trigger": [],
        },
    },
    # Limited hardware - builds on postsubmit, tests only on submodule_bump
    "gfx950": {
        "linux": {
            "test-runs-on": "linux-gfx950-1gpu-ccs-ossci-rocm",
            "test-runs-on-sandbox": "linux-gfx950-1gpu-asan-sandbox-rocm",
            "test-runs-on-multi-gpu": "linux-gfx950-8gpu-ccs-ossci-rocm",
            # No 2-GPU pool yet, so components asking for one (rccl) are skipped
            # on this family rather than taking an 8-GPU node.
            "family": "gfx950-dcgpu",
            "fetch-gfx-targets": ["gfx950"],
            "build_variants": [
                "release",
                "asan",
                "asan-debug",
                "host-asan",
                "host-asan-debug",
                "tsan",
            ],
            "builds_on_trigger": [
                "postsubmit",
                "submodule_bump",
                "nightly",
            ],
            # Tests only on submodule changes due to limited hardware
            "tests_on_trigger": ["submodule_bump"],
        }
    },
    # Nightly-only build, no tests (no hardware available)
    "gfx900": {
        "linux": {
            # Disabled due to hardware availability
            "test-runs-on": "",
            "family": "gfx900",
            "fetch-gfx-targets": [],
            "sanity_check_only_for_family": True,
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": [],
        },
        "windows": {
            "test-runs-on": "",
            "family": "gfx900",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": [],
        },
    },
    # Nightly-only build, no tests (sanity check only)
    "gfx90c": {
        "linux": {
            "test-runs-on": "",
            "family": "gfx90c",
            "fetch-gfx-targets": [],
            "sanity_check_only_for_family": True,
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": [],
        },
        "windows": {
            "test-runs-on": "",
            "family": "gfx90c",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": [],
        },
    },
    # Nightly-only build, no tests (no hardware available)
    # gfx906/908/90a split into separate families - each has different instruction
    # support (e.g., fp8 variants, WMMA) so CK/MIOpen need to build/test individually.
    "gfx906": {
        "linux": {
            # Disabled due to hardware availability
            "test-runs-on": "",
            "family": "gfx906",
            "fetch-gfx-targets": [],
            "sanity_check_only_for_family": True,
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": [],
        },
        # TODO(#1927): Resolve error generating file `torch_hip_generated_int4mm.hip.obj`, to enable PyTorch builds
        "windows": {
            "test-runs-on": "",
            "family": "gfx906",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": [],
        },
    },
    # Nightly-only build, no tests (no hardware available)
    "gfx908": {
        "linux": {
            # Disabled due to hardware availability
            "test-runs-on": "",
            "family": "gfx908",
            "fetch-gfx-targets": [],
            "sanity_check_only_for_family": True,
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": [],
        },
        "windows": {
            "test-runs-on": "",
            "family": "gfx908",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": [],
        },
    },
    # Nightly-only build, no tests
    "gfx101x": {
        "linux": {
            "test-runs-on": "",
            "family": "gfx101X-dgpu",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": [],
        },
        "windows": {
            "test-runs-on": "",
            "family": "gfx101X-dgpu",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": [],
        },
    },
    # Nightly-only family, tests only on nightly
    "gfx103x": {
        "linux": {
            "test-runs-on": "linux-gfx1030-gpu-rocm",
            "family": "gfx103X-all",
            "fetch-gfx-targets": ["gfx1030"],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": ["nightly"],
        },
        "windows": {
            "test-runs-on": "windows-gfx1030-gpu-rocm",
            "family": "gfx103X-all",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": ["nightly"],
        },
    },
    # Nightly-only family, tests only on nightly
    "gfx1150": {
        "linux": {
            "test-runs-on": "linux-gfx1150-gpu-rocm",
            "family": "gfx1150",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": ["nightly"],
        },
        "windows": {
            "test-runs-on": "",
            "family": "gfx1150",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": [],
        },
    },
    # Nightly-only build, no tests
    "gfx1152": {
        "linux": {
            "test-runs-on": "",
            "family": "gfx1152",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": [],
        },
        "windows": {
            "test-runs-on": "",
            "family": "gfx1152",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": [],
        },
    },
    # Nightly-only family, tests only on nightly
    "gfx1153": {
        "linux": {
            "test-runs-on": "linux-gfx1153-gpu-rocm",
            "family": "gfx1153",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": ["nightly"],
        },
        "windows": {
            "test-runs-on": "",
            "family": "gfx1153",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly"],
            "tests_on_trigger": [],
        },
    },
    # Nightly and submodule_bump only builds, no postsubmit. Tests only on nightly
    "gfx117x": {
        "linux": {
            "test-runs-on": "linux-gfx117x-gpu-rocm",
            "family": "gfx117X-all",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly", "submodule_bump"],
            "bypass_tests_for_releases": True,
            "tests_on_trigger": ["nightly"],
            # due to limited resources for gfx117X, we are forcing quick
            "test_type_for_family": "quick",
            "disabled_framework_tests": ["jax"],
        },
        "windows": {
            "test-runs-on": "windows-gfx117x-gpu-rocm",
            "family": "gfx117X-all",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "builds_on_trigger": ["nightly", "submodule_bump"],
            "bypass_tests_for_releases": True,
            "tests_on_trigger": ["nightly"],
            # due to limited resources for gfx117X, we are forcing quick
            "test_type_for_family": "quick",
            "disabled_framework_tests": ["jax"],
        },
    },
}


# Targets must be named explicitly; excluded from all and default CI selections.
# These families are only included when explicitly requested via workflow_dispatch
# or when "explicit_only" is passed as a trigger type.
amdgpu_family_info_matrix_explicit_only = {
    "gfx1250-strict": {
        "linux": {
            "family": "gfx1250-strict",
            "test-runs-on": "",
            "fetch-gfx-targets": [],
            "build_variants": ["release"],
            "bypass_tests_for_releases": True,
            "builds_on_trigger": [],  # Never auto-included, explicit only
            "tests_on_trigger": [],
        },
    },
}


def _get_local_families_for_trigger_types(trigger_types: list[str]) -> dict:
    """Returns family matrix filtered by builds_on_trigger field.

    A family is included if any of the requested trigger_types appears
    in its builds_on_trigger list for any platform.

    Pass an empty list to get ALL families (used for workflow_dispatch where
    all families are implicitly allowed).
    """
    # Empty trigger list means return all families (workflow_dispatch case)
    if not trigger_types:
        return dict(amdgpu_family_info_matrix)

    trigger_set = set(trigger_types)
    result = {}

    for family_name, family_config in amdgpu_family_info_matrix.items():
        # Check if any platform has a matching trigger
        for platform in ("linux", "windows"):
            if platform not in family_config:
                continue
            platform_info = family_config[platform]
            builds_on_trigger = set(platform_info.get("builds_on_trigger", []))
            if builds_on_trigger & trigger_set:
                # Include the entire family (all platforms)
                result[family_name] = family_config
                break

    # Handle explicit_only families - only included when explicitly requested
    if "explicit_only" in trigger_set:
        for (
            family_name,
            family_config,
        ) in amdgpu_family_info_matrix_explicit_only.items():
            result[family_name] = family_config

    return result


def _extract_runner_labels_from_v1(external_config: dict) -> dict:
    """Extract runner labels from V1 gpu_families format for backward compatibility."""
    runner_labels: dict = {}
    gpu_families = external_config.get("gpu_families", {})

    # V1 gpu_families mixes build config (family, build_variants, etc.) with runner
    # config. We must filter to only extract runner keys, otherwise we'd overwrite
    # local build definitions. This filter is only needed for V1 backward compat.
    runner_keys = {
        "test-runs-on",
        "test-runs-on-labels",
        "test-runs-on-sandbox",
        *MULTI_GPU_RUNNER_KEYS,
        "test-runs-on-kernel",
        "test-runs-on-wsl",
    }

    for _trigger, families in gpu_families.items():
        for family_name, family_config in families.items():
            if family_name not in runner_labels:
                runner_labels[family_name] = {}
            for platform, platform_config in family_config.items():
                if platform not in runner_labels[family_name]:
                    runner_labels[family_name][platform] = {}
                for key, value in platform_config.items():
                    if key in runner_keys and value:
                        runner_labels[family_name][platform][key] = value

    return runner_labels


def _overlay_runner_config(families: dict, external_config: dict) -> dict:
    """Overlay external runner configuration onto local family definitions.

    Merges runner labels from external config onto local build definitions.
    Only runner-related keys (test-runs-on, build-runs-on) are overlaid;
    build architecture support (amdgpu_targets, build_variants) stays local.

    Example transformation for gfx94X:
        Before (local):
            "gfx94X": {"linux": {"test-runs-on": "", "amdgpu_targets": "gfx942"}}
        After (with external config):
            "gfx94X": {"linux": {"test-runs-on": "linux-mi300-gpu", "amdgpu_targets": "gfx942"}}
    """
    # V2 format: runner_labels directly available
    # V1 format: extract from gpu_families
    runner_labels = external_config.get("runner_labels", {})
    if not runner_labels:
        runner_labels = _extract_runner_labels_from_v1(external_config)

    if not runner_labels:
        return families

    result = copy.deepcopy(families)
    _log("Overlaying runner labels from external config:")

    for family_name, family_config in result.items():
        if family_name not in runner_labels:
            continue

        external_family = runner_labels[family_name]
        for platform in ["linux", "windows"]:
            if platform not in family_config:
                continue
            if platform not in external_family:
                continue

            # Overlay all keys from runner_labels onto local definitions
            external_platform = external_family[platform]
            for key, value in external_platform.items():
                old_value = family_config[platform].get(key)
                family_config[platform][key] = value
                if old_value != value:
                    _log(f"  {family_name}/{platform}: {key} = {value}")

    return result


def get_all_families_for_trigger_types(trigger_types: list[str]) -> dict:
    """Returns combined family matrix for the specified trigger types.

    Local definitions (this file) are the source of truth for build architecture
    support. External config (therock-ci-config) provides runner labels which
    are overlaid onto local definitions when available.

    Families are included if any of the trigger_types appears in their
    builds_on_trigger list. Pass an empty list to get ALL families (used for
    workflow_dispatch where all families are implicitly allowed).
    """
    # Always start with local definitions - source of truth for build support
    result = copy.deepcopy(_get_local_families_for_trigger_types(trigger_types))

    # Overlay external runner config if available
    external_config = load_external_runner_config()
    if external_config is not None:
        result = _overlay_runner_config(result, external_config)

    # These sandbox pools are reserved for rocm-systems PR testing. Apply the
    # policy to both setup and component selection, including local fallbacks.
    # TODO(#6624): Move sandbox repository/trigger restrictions into each
    # family's dictionary so the policy is explicit and can vary by family.
    if (
        os.environ.get("GITHUB_REPOSITORY") != "ROCm/rocm-systems"
        or os.environ.get("GITHUB_EVENT_NAME") != "pull_request"
    ):
        for family in ("gfx94x", "gfx950"):
            runners = result.get(family, {}).get("linux", {})
            for key in ("test-runs-on-sandbox", "test-runs-on-multi-gpu-sandbox"):
                if key in runners:
                    runners[key] = ""
                    runners[f"{key}-labels"] = []

    _withhold_onboarding_runners(result, os.environ.get("GITHUB_REPOSITORY"))
    return result


def _withhold_onboarding_runners(families: dict, repository: str | None) -> None:
    """Drop each platform's onboarding-runners labels from its pools, in place,
    unless `repository` is one that may use them."""
    for family_config in families.values():
        for runners in family_config.values():
            if not isinstance(runners, dict):
                continue
            onboarding = runners.get(ONBOARDING_RUNNERS_KEY)
            if not onboarding or repository in onboarding.get("repositories", []):
                continue
            withheld = set(onboarding.get("labels", []))
            for key, pool in list(runners.items()):
                if key.endswith("-labels") and isinstance(pool, list):
                    kept = [e for e in pool if e.get("label") not in withheld]
                    if kept:
                        runners[key] = kept
                    else:
                        del runners[key]


def pool_with_apptainer(runners: dict, pool_key: str) -> list[dict] | None:
    """The `pool_key` label pool, widened by its Apptainer pool when present.

    Only an existing pool is widened: an Apptainer pool alone would replace the
    family's default runner.

    `pool` is the Docker list for `pool_key`, not yet joined with Apptainer.
    For gfx950 Linux and pool_key "test-runs-on-labels" it is:

        [{"label": "linux-gfx950-1gpu-ccs-ossci-rocm", "weight": 1.0, "count": 9}]

    `extra` is the matching Apptainer list (see APPTAINER_POOL_KEYS), e.g.:

        [{"label": "linux-gfx950-1gpu-crusoe-rocm", "weight": 1.0, "count": 3}]

    Both present returns pool + extra. "test-runs-on-multi-gpu-labels" is the
    same shape: OSSCI count 2, then Crusoe count 4. A missing key is None.
    """
    pool = runners.get(pool_key)
    extra = runners.get(APPTAINER_POOL_KEYS.get(pool_key, ""))
    if pool and extra:
        return [*pool, *extra]
    return pool


def get_build_runner_labels():
    """Returns build runner label configuration.

    Attempts to load external config from CI_CONFIG_PATH. Falls back to local
    definitions if external config is unavailable.
    """
    external_config = load_external_runner_config()

    if external_config is not None:
        return external_config.get("build_runners", {})

    return BUILD_RUNNER_LABELS


def get_cpu_test_runner(platform: str) -> str:
    """Returns the CPU test runner label for components with linux_cpu_runner: True.

    Prefers an explicit cpu_test_runners config, then draws from the "medium" build
    runner pool. These tests need no GPU, so this keeps them off the default pool
    that real builds compete for.

    Args:
        platform: "linux" or "windows"

    Returns:
        Runner label string, or empty string if not configured.
    """
    # First check for explicit cpu_test_runners in external config
    external_config = load_external_runner_config()
    if external_config is not None:
        cpu_runners = external_config.get("cpu_test_runners", {})
        if platform in cpu_runners:
            return cpu_runners[platform]

    # Otherwise draw from the build runner pools (CPU-only, no GPU). Prefer the
    # "medium" pool, falling back to "small" then "default" for platforms without
    # one. These are weighted lists, so select the same way builds do rather than
    # taking the first entry -- that honors the provider split and skips
    # zero-weight pools.
    build_runners = get_build_runner_labels()
    platform_config = build_runners.get(platform)
    if not platform_config:
        return ""
    labels_config = (
        platform_config.get("medium")
        or platform_config.get("small")
        or platform_config.get("default")
    )
    if not labels_config:
        return ""
    return select_weighted_label(labels_config, f"cpu-test-runner ({platform})")


# Valid ML framework tests that can be disabled per-family
VALID_DISABLED_FRAMEWORK_TESTS = frozenset(["pytorch", "jax"])

# Opt-in label for also testing a family's Linux build on its test-runs-on-wsl runner.
WSL_RUN_LABEL = "ci:run-wsl"

# Artifacts that CI control labels need beyond the components' own artifacts.
# Tests on WSL also install the WSL libhsakmt (see install_rocm_from_artifacts),
# so a narrowed build adds the stage that produces it.
CI_LABEL_REQUIRED_ARTIFACTS: dict[str, list[str]] = {
    WSL_RUN_LABEL: ["wsl-rocdxg"],
}

# Per-family opt-in label prefix for testing a family's Linux build under the
# rocjitsu GPU emulator, e.g. ci:rocjitsu:gfx125x. The family part is trimmed
# like the other arch labels (ci:rocjitsu:gfx125X-dcgpu -> gfx125x). One label is
# generated per family with a rocjitsu-config (see configure_ci_labels.py).
ROCJITSU_LABEL_PREFIX = "ci:rocjitsu:"

# Shorthand for the families marked rocjitsu-default.
ROCJITSU_RUN_LABEL = "ci:run-rocjitsu"

# Emulated test jobs install and run the emulator from these artifacts.
ROCJITSU_REQUIRED_ARTIFACTS = ["rocjitsu"]

# How much to stretch test timeouts under rocjitsu emulation, for families
# without their own rocjitsu-timeout-multiplier. One emulator runs a test about
# 18x slower than gfx942 hardware, but batching runs only a small slice of a
# suite per ctest call: hipBLASLt's slowest quick batch took 1014 s against a
# 600 s ctest timeout. 5x (3000 s) covers that about 3 times over without letting
# a hung test hold a runner for long.
ROCJITSU_DEFAULT_TIMEOUT_MULTIPLIER = 5


def family_from_label(label: str, prefix: str) -> str | None:
    """Family key named by a <prefix><family> label (e.g. ci:build:gfx94x), or None.

    The family part is lower-cased and trimmed at the first "-", the way the
    ci:gfx*, ci:build:gfx* and ci:test:gfx* labels are read.
    """
    lowered = label.lower()
    if not lowered.startswith(prefix + "gfx"):
        return None
    return lowered.removeprefix(prefix).split("-")[0]


def get_ci_label_required_artifacts(labels: list[str]) -> list[str]:
    """Artifacts that the CI control labels need beyond the components' own."""
    required = {
        a for label in labels for a in CI_LABEL_REQUIRED_ARTIFACTS.get(label, [])
    }
    if ROCJITSU_RUN_LABEL in labels or any(
        family_from_label(label, ROCJITSU_LABEL_PREFIX) for label in labels
    ):
        required.update(ROCJITSU_REQUIRED_ARTIFACTS)
    return sorted(required)


def get_rocjitsu_test_runner(
    platform_info: dict, *, build_variant: str, pool: str = "sanitizer"
) -> str:
    """CPU runner for a family's emulated (rocjitsu) test jobs, or "" for none.

    platform_info is the family's "linux" entry. A family needs a rocjitsu-config
    to be emulated, and ASAN builds are not tested under the emulator. The runner
    comes from the named Linux CPU pool, by default "sanitizer" (the large-memory,
    many-core runners ASAN tests use), else the default pool.
    """
    if not platform_info.get("rocjitsu-config") or "asan" in build_variant:
        return ""
    linux_runners = get_build_runner_labels().get("linux", {})
    labels_config = linux_runners.get(pool) or linux_runners.get("default")
    if not labels_config:
        return ""
    return select_weighted_label(labels_config, "rocjitsu-test-runner (linux)")


def get_wsl_test_runner(
    platform_info: dict, *, labels: list[str], test_runs_on: str, build_variant: str
) -> str:
    """WSL runner that also tests a family's Linux build, or "" for none.

    platform_info is the family's "linux" entry, with runners from the CI config.
    WSL reuses the Linux artifacts, so it follows the family's Linux GPU test
    decision (test_runs_on) and needs ci:run-wsl. ASAN builds are not tested on WSL.
    """
    if WSL_RUN_LABEL not in labels or not test_runs_on or "asan" in build_variant:
        return ""
    return platform_info.get("test-runs-on-wsl", "")


def is_framework_test_disabled_for_family(
    *, amdgpu_family: str, platform: str, framework: str
) -> bool:
    """Return True if framework is in disabled_framework_tests for the family."""
    if framework not in VALID_DISABLED_FRAMEWORK_TESTS:
        raise ValueError(
            f"Invalid framework {framework!r}. "
            f"Valid values: {sorted(VALID_DISABLED_FRAMEWORK_TESTS)}"
        )

    # Empty list returns all families
    matrix = get_all_families_for_trigger_types([])
    for info_for_key in matrix.values():
        platform_info = info_for_key.get(platform)
        if not platform_info:
            continue

        family = platform_info.get("family", "")
        if amdgpu_family.lower() == family.lower():
            disabled = platform_info.get("disabled_framework_tests", [])
            return framework in disabled

    return False
