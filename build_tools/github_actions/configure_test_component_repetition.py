# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Configure component test repetition matrices and a shared artifact baseline."""

import argparse
from base64 import b64encode
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zlib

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
    "test_type": "standard",
}

def resolve_workflow_inputs(environment: dict[str, str]) -> dict[str, str]:
    """Resolve scheduled defaults or manual inputs before checking out CI config."""
    event = environment.get("GITHUB_EVENT_NAME", "workflow_dispatch")
    if event == "schedule":
        inputs = dict(SCHEDULED_INPUTS)
    elif event == "workflow_dispatch":
        defaults = {
            "platform": "",
            "ci_config_ref": "main",
            "repetitions": "20",
            "test_type": "quick",
        }
        inputs = {
            name: environment.get(name, defaults.get(name, ""))
            for name in SCHEDULED_INPUTS
        }
    else:
        raise ValueError(f"Unsupported repetition trigger: {event}")
    inputs = {name: value.strip() for name, value in inputs.items()}
    for name in ("amdgpu_families", "test_labels", "ci_config_ref"):
        if not inputs[name]:
            raise ValueError(f"{name} must not be empty")
    if "\n" in inputs["ci_config_ref"] or "\r" in inputs["ci_config_ref"]:
        raise ValueError("ci_config_ref must be a single line")
    repetitions = int(inputs["repetitions"])
    if not 1 <= repetitions <= 100:
        raise ValueError("repetitions must be between 1 and 100")
    inputs["repetitions"] = str(repetitions)
    if inputs["test_type"] not in ("quick", "standard", "comprehensive", "full"):
        raise ValueError("test_type must be quick, standard, comprehensive, or full")
    if any(
        platform not in ("linux", "windows")
        for platform in _csv_values(inputs["platform"])
    ):
        raise ValueError("platform must contain linux and/or windows")
    return inputs

def _csv_values(value: str) -> list[str]:
    return list(dict.fromkeys(v.strip() for v in value.split(",") if v.strip()))

def fetch_repetition_components(
    *, family: str, platform: str, environment: dict[str, str]
) -> list[dict]:
    """Run the existing configuration CLI with isolated workflow outputs."""
    script = Path(__file__).with_name("fetch_test_configurations.py")
    with tempfile.TemporaryDirectory(prefix="component-repetition-") as directory:
        output = Path(directory) / "outputs"
        env = dict(environment)
        env.update(
            AMDGPU_FAMILIES=family,
            TEST_TYPE=environment.get("test_type"),
            TEST_LABELS=environment.get("test_labels"),
            PROJECTS_TO_TEST="*",
            GITHUB_OUTPUT=str(output),
        )
        subprocess.run(
            [sys.executable, str(script), "--platform", platform],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            check=True,
        )
        outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
        components = json.loads(outputs["components"])
        # Sanity is normally a separate prerequisite. Include it only when
        # explicitly selected, rather than adding it to every component sample.
        from fetch_test_configurations import _parse_test_labels

        if "test:sanity" in _parse_test_labels(environment.get("test_labels", "")):
            sanity = json.loads(outputs["sanity_component"])
            if sanity:
                components.insert(0, sanity)
        return components

def create_repetition_plan(environment: dict[str, str]) -> tuple[dict, dict]:
    """Resolve selected GPU families using the shared family and test configuration."""
    from fetch_test_configurations import (
        _parse_test_labels,
        test_matrix,
        TEST_LABEL_GROUPS,
    )

    repetitions = int(environment.get("repetitions", "20"))
    if not 1 <= repetitions <= 100:
        raise ValueError("repetitions must be between 1 and 100")
    test_type = environment.get("test_type", "comprehensive")
    families = _csv_values(environment.get("amdgpu_families", ""))
    if not families:
        raise ValueError("Select at least one AMDGPU family")
    all_families = get_all_families_for_trigger_types([])
    all_families.update(get_all_families_for_trigger_types(["explicit_only"]))
    aliases = {}
    for key, family_config in all_families.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError(f"Invalid configured AMDGPU family key: {key}")
        aliases[key.lower()] = key
        for platform in ("linux", "windows"):
            if info := family_config.get(platform):
                aliases[info["family"].lower()] = key
    keys = []
    for family in families:
        key = aliases.get(family.lower())
        if key is None:
            raise ValueError(f"Unknown AMDGPU family: {family}")
        if key not in keys:
            keys.append(key)
    requested_platforms = _csv_values(environment.get("platform", ""))
    platforms = requested_platforms or ["linux", "windows"]
    labels = _parse_test_labels(environment.get("test_labels", ""))
    known_labels = set(test_matrix) | set(TEST_LABEL_GROUPS)
    invalid_labels = set(labels) - {f"test:{name}" for name in known_labels}
    if not labels or invalid_labels:
        raise ValueError(
            f"test_labels must select known test: component labels; invalid: {', '.join(sorted(invalid_labels)) or '(empty)'}"
        )

    selected_components = {
        member
        for label in labels
        for member in TEST_LABEL_GROUPS.get(label[5:], [label[5:]])
    }
    supported_platforms = {
        platform
        for name, component in test_matrix.items()
        if component.get("base_project", name) in selected_components
        for platform in component["platform"]
    }
    omitted_platforms = [p for p in platforms if p not in supported_platforms]
    # Skip unsupported test platforms even when explicitly requested.
    platforms = [p for p in platforms if p in supported_platforms]
    if not platforms:
        raise ValueError(
            f"Selected tests ({', '.join(labels)}) have no configured tests "
            "on the supported platforms (linux, windows)"
        )

    config_path = Path(environment.get("CI_CONFIG_PATH", ""))
    if (
        not environment.get("CI_CONFIG_PATH")
        or not (config_path / "ci_config_api.py").is_file()
    ):
        raise ValueError("CI_CONFIG_PATH must contain the custom CI config API")
    external = load_external_runner_config()
    if external is None:
        raise ValueError(
            "Custom CI config could not be loaded; refusing local runner fallback"
        )
    sha = subprocess.check_output(
        ["git", "-C", str(config_path), "rev-parse", "HEAD"], text=True
    ).strip()
    matrix = {"include": []}
    targets = []
    expected = []
    omitted_targets = []
    for platform in platforms:
        for key in keys:
            family_info = all_families[key].get(platform)
            if not family_info:
                if requested_platforms:
                    raise ValueError(
                        f"AMDGPU family {key} is not configured for {platform}"
                    )
                omitted_targets.append({"family_key": key, "platform": platform})
                continue
            family = family_info["family"]
            # Some shared platform entries are placeholders (e.g. gfx90a on
            # Windows). Test-suite support alone does not make them runnable.
            configured = (
                external.get("runner_labels", {}).get(key, {}).get(platform, {})
            )
            allowed = set()
            for name, pool in configured.items():
                if not name.startswith("test-runs-on"):
                    continue
                if isinstance(pool, str):
                    allowed.add(pool)
                elif isinstance(pool, list):
                    allowed.update(
                        entry["label"]
                        for entry in pool
                        if entry.get("label") and entry.get("count", 1) > 0
                    )
            allowed.discard("")
            cpu_label = external.get("cpu_test_runners", {}).get(platform, "")
            reason = None
            if not family_info.get("fetch-gfx-targets"):
                reason = "No configured GPU artifact targets"
            elif not allowed:
                reason = "No explicit custom GPU runner mapping"
            if reason:
                if requested_platforms:
                    raise ValueError(f"{reason} for {family}/{platform}")
                omitted_targets.append(
                    {"family_key": key, "platform": platform, "reason": reason}
                )
                continue
            components = [
                dict(component)
                for component in fetch_repetition_components(
                    family=family, platform=platform, environment=environment
                )
            ]
            if not components:
                raise ValueError(f"No selected components for {family}/{platform}")
            target = dict(family=family, family_key=key, platform=platform)
            targets.append(target | dict(components=components))
            # Each component gets its own outer matrix entry. Repetitions run
            # in a separate inner matrix (at most 100 entries per component).
            if len(matrix["include"]) + len(components) > 256:
                raise ValueError(
                    "Selected family/platform/component combinations exceed 256"
                )
            for component in components:
                # Artifacts belong to rockrel, while the test harness checkout
                # belongs to TheRock. The installer otherwise queries TheRock
                # for the foreign run ID and fails before tests can execute.
                component["fetch_artifact_args"] += " --run-github-repo ROCm/rockrel"
                name = component["job_name"]
                # Preserve configured names such as `hip-tests (PAL)`. Slashes
                # and newlines would break reusable-workflow job-name parsing.
                if not name.strip() or not re.fullmatch(r"[^/\r\n]+", name):
                    raise ValueError(f"Unsupported component job name: {name}")
                runner = component.get("multi_gpu_runner") or component.get(
                    "test_runner"
                )
                permitted = (
                    {cpu_label} if component.get("linux_cpu_runner") else allowed
                )
                if not runner or runner not in permitted:
                    raise ValueError(
                        f"{family}/{platform}/{name}: runner {runner!r} is not explicitly mapped in custom CI config"
                    )
                if component.get("test_type") != test_type:
                    raise ValueError(
                        f"{family}/{platform}/{name}: effective tier must be {test_type}"
                    )
                total_shards = component["total_shards"]
                if not isinstance(total_shards, int) or not 1 <= total_shards <= 256:
                    raise ValueError("Invalid expected shard count")
                if component.get("shard_arr") != list(range(1, total_shards + 1)):
                    raise ValueError("shard_arr must cover every configured shard")
                expected.extend(
                    dict(
                        platform=platform,
                        family=family,
                        component=name,
                        total_shards=total_shards,
                        runner_label=runner,
                        expect_failure=component.get("expect_failure", False),
                        sample_id=f"repeat-{platform}-{key}-{iteration}-{name}",
                        iteration=iteration,
                        shard=shard,
                    )
                    for iteration, shard in product(
                        range(1, repetitions + 1), range(1, total_shards + 1)
                    )
                )
                matrix["include"].append(
                    target
                    | dict(
                        component=name,
                        repetition_matrix=dict(
                            iteration=list(range(1, repetitions + 1)),
                            component=[component],
                        ),
                    )
                )
    configured_keys = {target["family_key"] for target in targets}
    if missing := [key for key in keys if key not in configured_keys]:
        raise ValueError(
            f"No supported family/platform selection for: {', '.join(missing)}"
        )
    manifest = {
        "schema_version": 1,
        "repository": environment.get("GITHUB_REPOSITORY", ""),
        "therock_sha": environment.get("GITHUB_SHA", ""),
        "ci_config_sha": sha,
        "test_type": test_type,
        "build_variant": "release",
        "settings_source": environment.get("GITHUB_EVENT_NAME", "environment"),
        "inputs": {name: environment.get(name, "") for name in SCHEDULED_INPUTS},
        "test_labels": labels,
        "omitted_platforms": omitted_platforms,
        "omitted_targets": omitted_targets,
        "repetitions": repetitions,
        "targets": targets,
        "expected": expected,
    }
    return matrix, manifest

def write_repetition_outputs(environment: dict[str, str], manifest_path: Path) -> None:
    from baseline_runs import query_successful_workflow_runs, is_successful_workflow_run

    matrix, manifest = create_repetition_plan(environment)
    runs = query_successful_workflow_runs(
        github_repository="ROCm/rockrel",
        workflow_name="multi_arch_release.yml",
        branch="main",
        max_runs=10,
    )
    baseline = next(
        (
            run
            for run in runs
            if run.get("event") == "schedule" and is_successful_workflow_run(run)
        ),
        None,
    )
    if baseline is None:
        raise ValueError(
            "No successful scheduled rockrel nightly found in the latest 100 successful runs"
        )
    manifest["baseline"] = {
        "repository": "ROCm/rockrel",
        "run_id": str(baseline["id"]),
        "head_sha": baseline["head_sha"],
        "url": baseline["html_url"],
        "created_at": baseline["created_at"],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    outputs = {
        "target_matrix": json.dumps(matrix, separators=(",", ":")),
        # Compress the same JSON written locally to stay within job-output limits.
        "expected_manifest": b64encode(
            zlib.compress(json.dumps(manifest, separators=(",", ":")).encode("utf-8"))
        ).decode("ascii"),
        "artifact_run_id": str(baseline["id"]),
    }
    gha_set_output(outputs)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("component-repetition/manifest.json"),
        help="Path to write the resolved repetition manifest",
    )
    options = parser.parse_args()
    environment = dict(os.environ)
    inputs = resolve_workflow_inputs(environment)
    environment.update(inputs)
    gha_set_output(inputs)
    # Before the custom configuration checkout, only the resolved inputs are needed.
    if environment.get("CI_CONFIG_PATH"):
        write_repetition_outputs(environment, options.manifest)

if __name__ == "__main__":
    main()
