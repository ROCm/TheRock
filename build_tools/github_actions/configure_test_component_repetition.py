# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Configure component test repetition matrices and a shared artifact baseline."""

import argparse
from dataclasses import dataclass
from enum import StrEnum
from html import escape
import json
import os
from pathlib import Path
import re
import subprocess

from amdgpu_family_matrix import (
    get_all_families_for_trigger_types,
    load_external_runner_config,
)
from github_actions_api import gha_set_output

SCHEDULED_INPUTS = {
    "amdgpu_families": "gfx120x,gfx110x,gfx1151",
    "platform": "linux,windows",
    "test_labels": (
        "test:amdsmi,test:hip-tests,test:rocprofiler-systems,"
        "test:rocprofiler-compute,test:rocprofiler-sdk,test:rocrtst"
    ),
    "ci_config_ref": "main",
    "repetitions": "20",
    "dry_run": "false",
    "test_type": "standard",
}


class Platform(StrEnum):
    LINUX = "linux"
    WINDOWS = "windows"


class TestTier(StrEnum):
    QUICK = "quick"
    STANDARD = "standard"
    COMPREHENSIVE = "comprehensive"
    FULL = "full"


@dataclass(frozen=True)
class RepetitionInputs:
    """Resolved repetition inputs; an empty platform tuple selects automatically."""

    families: tuple[str, ...]
    platforms: tuple[Platform, ...]
    test_labels: tuple[str, ...]
    test_type: TestTier
    repetitions: int
    dry_run: bool
    ci_config_ref: str

    def to_workflow_outputs(self) -> dict[str, str]:
        """Serialize inputs for GitHub Actions outputs and the run configuration."""
        return {
            "amdgpu_families": ",".join(self.families),
            "platform": ",".join(platform.value for platform in self.platforms),
            "test_labels": ",".join(self.test_labels),
            "test_type": self.test_type.value,
            "repetitions": str(self.repetitions),
            "dry_run": str(self.dry_run).lower(),
            "ci_config_ref": self.ci_config_ref,
        }


def resolve_workflow_inputs(environment: dict[str, str]) -> RepetitionInputs:
    """Resolve scheduled defaults or manual inputs before planning the campaign."""
    event = environment.get("GITHUB_EVENT_NAME", "workflow_dispatch")
    if event == "schedule":
        inputs = dict(SCHEDULED_INPUTS)
    elif event == "workflow_dispatch":
        defaults = {
            "platform": "",
            "ci_config_ref": "main",
            "repetitions": "20",
            "dry_run": "false",
            "test_type": "quick",
        }
        inputs = {
            name: environment.get(name, defaults.get(name, ""))
            for name in SCHEDULED_INPUTS
        }
    else:
        raise ValueError(f"Unsupported repetition trigger: {event}")
    inputs = {name: value.strip() for name, value in inputs.items()}
    inputs["dry_run"] = inputs["dry_run"].lower() or "false"
    if inputs["dry_run"] not in ("true", "false"):
        raise ValueError("dry_run must be true or false")
    test_type = TestTier(inputs["test_type"])
    platforms = tuple(Platform(value) for value in _csv_values(inputs["platform"]))

    from fetch_test_configurations import _parse_test_labels

    families = tuple(_csv_values(inputs["amdgpu_families"]))
    test_labels = tuple(_parse_test_labels(inputs["test_labels"]))
    repetitions = int(inputs["repetitions"])
    for name, value in (
        ("amdgpu_families", families),
        ("test_labels", test_labels),
        ("ci_config_ref", inputs["ci_config_ref"]),
    ):
        if not value:
            raise ValueError(f"{name} must not be empty")
    if "\n" in inputs["ci_config_ref"] or "\r" in inputs["ci_config_ref"]:
        raise ValueError("ci_config_ref must be a single line")
    if not 1 <= repetitions <= 100:
        raise ValueError("repetitions must be between 1 and 100")
    return RepetitionInputs(
        families=families,
        platforms=platforms,
        test_labels=test_labels,
        test_type=test_type,
        repetitions=repetitions,
        dry_run=inputs["dry_run"] == "true",
        ci_config_ref=inputs["ci_config_ref"],
    )


def _csv_values(value: str) -> list[str]:
    return list(dict.fromkeys(v.strip() for v in value.split(",") if v.strip()))


def fetch_repetition_components(
    *,
    inputs: RepetitionInputs,
    family: str,
    platform: Platform,
    environment: dict[str, str],
) -> list[dict]:
    """Resolve components through the shared test configuration library."""
    from fetch_test_configurations import compute_test_configurations

    result = compute_test_configurations(
        platform=platform.value,
        amdgpu_families=family,
        amdgpu_targets=[
            target
            for target in environment.get("AMDGPU_TARGETS", "").split(",")
            if target
        ],
        test_type=inputs.test_type.value,
        test_labels=list(inputs.test_labels),
        projects_to_test="*",
        skip_stages=environment.get("SKIP_STAGES", "").split(","),
        build_variant=environment.get("BUILD_VARIANT", "release"),
        test_runs_on=environment.get("TEST_RUNS_ON"),
        test_runs_on_cpu=environment.get("TEST_RUNS_ON_CPU"),
        event_name=environment.get("GITHUB_EVENT_NAME"),
        actor=environment.get("GITHUB_ACTOR"),
    )
    components = list(result["components"])
    # Sanity is normally a separate prerequisite. Include it only when
    # explicitly selected, rather than adding it to every component sample.
    if "test:sanity" in inputs.test_labels and result["sanity_component"]:
        components.insert(0, result["sanity_component"])
    return components


def resolve_repetition_families(inputs: RepetitionInputs) -> dict:
    """Resolve requested keys and canonical family names from shared definitions."""
    all_families = get_all_families_for_trigger_types([])
    all_families.update(get_all_families_for_trigger_types(["explicit_only"]))
    aliases = {}
    for key, family_config in all_families.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError(f"Invalid configured AMDGPU family key: {key}")
        aliases[key.lower()] = key
        for platform in Platform:
            if info := family_config.get(platform):
                aliases[info["family"].lower()] = key
    selected = {}
    for family in inputs.families:
        key = aliases.get(family.lower())
        if key is None:
            raise ValueError(f"Unknown AMDGPU family: {family}")
        selected[key] = all_families[key]
    return selected


def configure_repetition_target(
    inputs: RepetitionInputs,
    environment: dict[str, str],
    external: dict,
    family_key: str,
    family_config: dict,
    platform: Platform,
) -> list[dict]:
    """Resolve and validate components for one family/platform combination."""
    family_info = family_config.get(platform)
    if not family_info:
        return []
    family = family_info["family"]
    components = fetch_repetition_components(
        inputs=inputs, family=family, platform=platform, environment=environment
    )
    if not components:
        return []
    pools = external.get("runner_labels", {}).get(family_key, {}).get(platform, {})
    allowed = set()
    for name, pool in pools.items():
        if not name.startswith("test-runs-on"):
            continue
        if isinstance(pool, str):
            allowed.add(pool)
        elif isinstance(pool, list):
            allowed.update(
                entry["label"]
                for entry in pool
                if entry.get("label") and entry.get("count", entry.get("weight", 1)) > 0
            )
    allowed.discard("")
    if not allowed:
        if inputs.platforms:
            reason = (
                "No explicit custom GPU runner mapping"
                if family_info.get("fetch-gfx-targets")
                else "No configured GPU artifact targets"
            )
            raise ValueError(f"{reason} for {family}/{platform}")
        return []
    cpu_label = external.get("cpu_test_runners", {}).get(platform, "")
    entries = []
    for original in components:
        component = dict(original)
        # Test artifacts are fetched from rockrel; the harness comes from TheRock.
        component["fetch_artifact_args"] += " --run-github-repo ROCm/rockrel"
        name = component["job_name"]
        if not name.strip() or not re.fullmatch(r"[^/\r\n]+", name):
            raise ValueError(f"Unsupported component job name: {name}")
        runner = component.get("multi_gpu_runner") or component.get("test_runner")
        permitted = {cpu_label} if component.get("linux_cpu_runner") else allowed
        if not runner or runner not in permitted:
            raise ValueError(
                f"{family}/{platform}/{name}: runner {runner!r} is not explicitly mapped in custom CI config"
            )
        if component.get("test_type") != inputs.test_type.value:
            raise ValueError(
                f"{family}/{platform}/{name}: effective tier must be {inputs.test_type.value}"
            )
        total_shards = component["total_shards"]
        if component.get("shard_arr") != list(range(1, total_shards + 1)):
            raise ValueError("shard_arr must cover every configured shard")
        entries.append(
            dict(
                family=family,
                family_key=family_key,
                platform=platform,
                component=name,
                repetition_matrix=dict(
                    iteration=list(range(1, inputs.repetitions + 1)),
                    component=[component],
                ),
            )
        )
    return entries


def create_repetition_plan(
    inputs: RepetitionInputs, environment: dict[str, str]
) -> tuple[dict, dict]:
    """Build repetition matrices and run metadata using shared configuration."""
    families = resolve_repetition_families(inputs)
    platforms = list(inputs.platforms or Platform)
    external = load_external_runner_config()
    if external is None:
        raise ValueError(
            "Custom CI config could not be loaded; refusing local runner fallback"
        )
    sha = subprocess.check_output(
        ["git", "-C", environment["CI_CONFIG_PATH"], "rev-parse", "HEAD"], text=True
    ).strip()
    entries = []
    for platform in platforms:
        for key, family_config in families.items():
            entries.extend(
                configure_repetition_target(
                    inputs, environment, external, key, family_config, platform
                )
            )
            if len(entries) > 256:
                raise ValueError(
                    "Selected family/platform/component combinations exceed 256"
                )
    configured_keys = {entry["family_key"] for entry in entries}
    if missing := [key for key in families if key not in configured_keys]:
        raise ValueError(
            f"No selected components for requested families/platforms: {', '.join(missing)}"
        )
    configuration = {
        "schema_version": 2,
        "repository": environment.get("GITHUB_REPOSITORY", ""),
        "therock_sha": environment.get("GITHUB_SHA", ""),
        "ci_config_sha": sha,
        "test_type": inputs.test_type.value,
        "build_variant": "release",
        "settings_source": environment.get("GITHUB_EVENT_NAME", "environment"),
        "inputs": inputs.to_workflow_outputs(),
        "repetitions": inputs.repetitions,
    }
    return {"include": entries}, configuration


def write_repetition_outputs(
    inputs: RepetitionInputs, environment: dict[str, str], configuration_path: Path
) -> None:
    from baseline_runs import select_successful_nightly_run

    matrix, configuration = create_repetition_plan(inputs, environment)
    baseline = select_successful_nightly_run(
        github_repository="ROCm/rockrel",
        workflow_name="multi_arch_release.yml",
        branch="main",
        max_runs=10,
    )
    if baseline is None:
        raise ValueError(
            "No successful scheduled rockrel nightly found in the latest 10 successful runs"
        )
    configuration["baseline"] = {
        "repository": "ROCm/rockrel",
        "run_id": str(baseline["id"]),
        "head_sha": baseline["head_sha"],
        "url": baseline["html_url"],
        "created_at": baseline["created_at"],
    }
    configuration_path.parent.mkdir(parents=True, exist_ok=True)
    configuration_path.write_text(json.dumps(configuration, indent=2) + "\n")
    outputs = {
        "target_matrix": json.dumps(matrix, separators=(",", ":")),
        "repetition_config": json.dumps(configuration, separators=(",", ":")),
        "artifact_run_id": str(baseline["id"]),
    }
    gha_set_output(outputs)
    if inputs.dry_run:
        preview = render_repetition_preview(matrix, configuration)
        print(preview)
        print("Resolved target matrix:")
        print(json.dumps(matrix, indent=2))
        print("Resolved run configuration:")
        print(json.dumps(configuration, indent=2))
        if summary := environment.get("GITHUB_STEP_SUMMARY"):
            with Path(summary).open("a") as stream:
                stream.write(preview)


def render_repetition_preview(matrix: dict, configuration: dict) -> str:
    """Describe the resolved campaign without classifying unexecuted tests."""

    def cell(value: object) -> str:
        return (
            escape(str(value))
            .replace("|", "&#124;")
            .replace("\n", " ")
            .replace("\r", " ")
        )

    baseline = configuration["baseline"]
    repetitions = configuration["repetitions"]
    shard_jobs = (
        sum(
            entry["repetition_matrix"]["component"][0]["total_shards"]
            for entry in matrix["include"]
        )
        * repetitions
    )
    lines = [
        "# Component test repetition dry run",
        "",
        "Configuration preview only. Test repetitions and execution analysis are skipped.",
        "",
        f"Baseline: [{baseline['run_id']}]({baseline['url']})",
        f"Baseline SHA: `{baseline['head_sha']}`",
        f"TheRock SHA: `{configuration['therock_sha']}`",
        f"CI-config SHA: `{configuration['ci_config_sha']}`",
        f"Test tier: {cell(configuration['test_type'])}",
        "",
        f"Component/target combinations: {len(matrix['include'])}",
        f"Repetitions per combination: {configuration['repetitions']}",
        f"Planned component executions: {len(matrix['include']) * repetitions}",
        f"Planned shard jobs: {shard_jobs}",
        "",
        "| Platform | Family | Component | Runner | Shards per repetition |",
        "|---|---|---|---|---:|",
    ]
    for target in matrix["include"]:
        component = target["repetition_matrix"]["component"][0]
        runner = component.get("multi_gpu_runner") or component.get("test_runner")
        lines.append(
            f"| {cell(target['platform'])} | {cell(target['family'])} | "
            f"{cell(target['component'])} | {cell(runner)} | {component['total_shards']} |"
        )
    lines.extend(
        [
            "",
            "Effective inputs:",
            "",
            "<pre>",
            escape(json.dumps(configuration["inputs"], indent=2)),
            "</pre>",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("component-repetition/configuration.json"),
        help="Path to write the resolved run configuration",
    )
    options = parser.parse_args()
    environment = dict(os.environ)
    inputs = resolve_workflow_inputs(environment)
    gha_set_output(inputs.to_workflow_outputs())
    write_repetition_outputs(inputs, environment, options.output)


if __name__ == "__main__":
    main()
