# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Resolves the component test plan for a Multi-Arch CI run.

Historically every family's test matrix was computed inside `test_artifacts.yml`
by a `configure_test_matrix` job, which only ran after the builds it depends on
had finished. That put the "what tests will actually run" decision downstream of
the build, so the job summary written at the start of the run could not describe
it.

The per-family metadata `configure_multi_arch_ci.py` produces during its build
config step is everything `fetch_test_configurations` needs, so the matrix is
resolved here instead, once, during CI setup. The heavy lifting stays in
`fetch_test_configurations.compute_test_configurations()`; this module is the
glue that maps `family_info` fields onto its parameters and keys the results by
platform and family.

See https://github.com/ROCm/TheRock/issues/9319.
"""

from fetch_test_configurations import compute_test_configurations
from multi_arch_ci_data import (
    BuildConfig,
    BuildConfigs,
    CIInputs,
    JobAction,
    JobDecisions,
    parse_comma_list,
)


def _test_config_for_family(
    family_info: dict,
    *,
    platform: str,
    build_config: BuildConfig,
    projects_to_test: str,
    default_test_type: str,
    default_test_labels: list[str],
) -> dict:
    """Resolve the test matrix for a single family on a single platform."""
    # Per-family overrides win over the platform-wide defaults, matching the
    # precedence test_artifacts.yml used when it passed these as inputs.
    family_labels = family_info.get("test_labels_for_family")
    return compute_test_configurations(
        platform=platform,
        amdgpu_families=family_info["amdgpu_family"],
        amdgpu_targets=parse_comma_list(family_info.get("amdgpu_targets", "")),
        test_type=family_info.get("test_type") or default_test_type,
        test_labels=list(family_labels) if family_labels else list(default_test_labels),
        projects_to_test=projects_to_test,
        skip_stages=list(build_config.skip_stages),
        build_variant=build_config.build_variant_label,
        # "" means GPU tests are gated for this family; None would instead fall
        # back to the static family matrix, so pass the value through as-is.
        test_runs_on=family_info.get("test-runs-on"),
        test_runs_on_cpu=family_info.get("test-runs-on-cpu"),
    )


def build_test_configs(
    builds: BuildConfigs,
    ci_inputs: CIInputs,
    jobs: JobDecisions,
) -> dict[str, dict[str, dict]]:
    """Precompute every per-family test matrix, keyed by platform then family.

    WSL reuses the Linux build but runs on a WSL-hosted runner, so it gets its
    own platform key rather than overwriting the Linux entry for that family.
    """
    if jobs.test_rocm.action != JobAction.RUN:
        return {}

    default_test_type = jobs.test_rocm.test_type
    configs: dict[str, dict[str, dict]] = {}
    for platform, build_config, labels in (
        ("linux", builds.linux, ci_inputs.linux_test_labels),
        ("windows", builds.windows, ci_inputs.windows_test_labels),
    ):
        if build_config is None:
            continue
        for key, families in (
            (platform, build_config.per_family_info),
            ("wsl", build_config.wsl_per_family_info),
        ):
            for family_info in families:
                # Every family in per_family_info gets an entry, even when its
                # runners are gated, so the workflows can look up a family
                # unconditionally. A gated family simply resolves to no
                # components.
                configs.setdefault(key, {})[family_info["amdgpu_family"]] = (
                    _test_config_for_family(
                        family_info,
                        platform=key,
                        build_config=build_config,
                        projects_to_test=ci_inputs.projects_to_test,
                        default_test_type=default_test_type,
                        default_test_labels=labels,
                    )
                )
    return configs


def log_test_configs(test_configs: dict[str, dict[str, dict]]) -> None:
    """Print the resolved plan, so a run's log shows it before any build starts."""
    for platform, families in sorted(test_configs.items()):
        for family, config in sorted(families.items()):
            print(f"  {platform}/{family}: {len(config['components'])} component(s)")
    if not test_configs:
        print("  none (test-rocm is not running)")
