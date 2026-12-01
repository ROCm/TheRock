# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import argparse
import json
import os
from pathlib import Path
import shlex
from string import Template
import subprocess
import sys

import pytest

from workflow_utils import WORKFLOWS_DIR, load_workflow

SOURCE_ROOT = WORKFLOWS_DIR.parents[1]
sys.path.insert(0, str(SOURCE_ROOT / "build_tools"))

from fetch_artifacts import S3Backend, WorkflowOutputRoot
import install_rocm_from_artifacts as installer


def _run_configure_script(
    source: Path, output: Path, scope: str, **env: str
) -> subprocess.CompletedProcess[str]:
    script_env = {
        **os.environ,
        "AMDGPU_FAMILIES": "",
        "AMDGPU_TARGETS": "",
        "BUILD_VARIANT": "release",
        "CI_CONFIG_PATH": "",
        "GENERIC_TEST_LABEL_OVERRIDES": "",
        "GITHUB_OUTPUT": str(output),
        "GITHUB_WORKSPACE": str(source),
        "PROJECTS_TO_TEST": "rocgdb-cpu",
        "SANITY_CHECK_ONLY_FOR_FAMILY": "false",
        "SKIP_STAGES": "",
        "TEST_LABELS": "[]",
        "TEST_RUNS_ON": "",
        "TEST_RUNS_ON_CPU": "linux-cpu",
        "TEST_SCOPE": scope,
        "TEST_TYPE": "standard",
        **env,
    }
    steps = load_workflow(WORKFLOWS_DIR / "test_artifacts.yml")["jobs"][
        "configure_test_matrix"
    ]["steps"]
    configure = next(step for step in steps if step.get("id") == "configure")
    command = shlex.split(configure["run"].replace("\\\n", " "))
    # The workflow quotes each variable. Expand after splitting to preserve each
    # value as one argument, including empty values and labels starting with '-'.
    arguments = [Template(argument).substitute(script_env) for argument in command[2:]]
    return subprocess.run(
        [
            sys.executable,
            str(SOURCE_ROOT / "build_tools/github_actions/configure_test_artifacts.py"),
            *arguments,
        ],
        cwd=source,
        env=script_env,
        text=True,
        capture_output=True,
        timeout=30,
    )


def test_workflow_checks_out_helper_from_its_own_revision() -> None:
    steps = load_workflow(WORKFLOWS_DIR / "test_artifacts.yml")["jobs"][
        "configure_test_matrix"
    ]["steps"]
    source_checkouts = [
        step
        for step in steps
        if step.get("uses", "").startswith("actions/checkout@")
        and step.get("with", {}).get("path", ".") == "."
    ]
    (source_checkout,) = source_checkouts
    assert source_checkout["with"]["repository"] == (
        "${{ inputs.repository || github.repository }}"
    )
    assert source_checkout["with"]["ref"] == "${{ inputs.ref }}"

    helper_checkout = next(
        step for step in steps if step.get("with", {}).get("path") == ".workflow-tools"
    )
    assert helper_checkout["uses"].startswith("actions/checkout@")
    assert helper_checkout["with"]["repository"] == "${{ job.workflow_repository }}"
    assert helper_checkout["with"]["ref"] == "${{ job.workflow_sha }}"
    assert helper_checkout["with"]["persist-credentials"] is False
    assert helper_checkout["with"]["sparse-checkout"] == (
        "build_tools/github_actions/configure_test_artifacts.py"
    )
    assert helper_checkout["with"]["sparse-checkout-cone-mode"] is False

    configure = next(step for step in steps if step.get("id") == "configure")
    assert steps.index(source_checkout) < steps.index(helper_checkout)
    assert steps.index(helper_checkout) < steps.index(configure)


def test_workflow_passes_inputs_to_configure_script() -> None:
    steps = load_workflow(WORKFLOWS_DIR / "test_artifacts.yml")["jobs"][
        "configure_test_matrix"
    ]["steps"]
    configure = next(step for step in steps if step.get("id") == "configure")
    expected_env = {
        "TEST_SCOPE": "${{ inputs.test_scope }}",
        "TEST_RUNS_ON": "${{ inputs.test_runs_on }}",
        "TEST_RUNS_ON_CPU": "${{ inputs.test_runs_on_cpu }}",
        "SANITY_CHECK_ONLY_FOR_FAMILY": "${{ inputs.sanity_check_only_for_family }}",
        "GENERIC_TEST_LABEL_OVERRIDES": "${{ inputs.generic_test_label_overrides }}",
    }
    for name, value in expected_env.items():
        assert configure["env"][name] == value
    assert "TEST_PLATFORM" not in configure["env"]

    command = shlex.split(configure["run"].replace("\\\n", " "))
    assert command[0] == "python"
    assert Path(command[1]).as_posix() == (
        ".workflow-tools/build_tools/github_actions/configure_test_artifacts.py"
    )
    parser = argparse.ArgumentParser()
    for name in (
        "source-dir",
        "test-scope",
        "test-runs-on",
        "test-runs-on-cpu",
        "sanity-check-only-for-family",
    ):
        parser.add_argument(f"--{name}", required=True)
    assert vars(parser.parse_args(command[2:])) == {
        "source_dir": "$GITHUB_WORKSPACE",
        "test_scope": "$TEST_SCOPE",
        "test_runs_on": "$TEST_RUNS_ON",
        "test_runs_on_cpu": "$TEST_RUNS_ON_CPU",
        "sanity_check_only_for_family": "$SANITY_CHECK_ONLY_FOR_FAMILY",
    }


@pytest.mark.parametrize(
    "gpu_runner, cpu_runner, project, expected_runner",
    [
        ("-linux-gpu", "", "rocblas", "-linux-gpu"),
        ("", "-linux-cpu", "rocgdb-cpu", "-linux-cpu"),
    ],
    ids=["gpu-label", "cpu-label"],
)
def test_workflow_preserves_runner_labels_starting_with_dash(
    tmp_path: Path,
    gpu_runner: str,
    cpu_runner: str,
    project: str,
    expected_runner: str,
) -> None:
    output = tmp_path / "output"
    result = _run_configure_script(
        SOURCE_ROOT,
        output,
        "all",
        AMDGPU_FAMILIES="gfx94X-dcgpu",
        GITHUB_EVENT_NAME="workflow_dispatch",
        GITHUB_ACTOR="test-user",
        PROJECTS_TO_TEST=project,
        TEST_RUNS_ON=gpu_runner,
        TEST_RUNS_ON_CPU=cpu_runner,
    )
    assert result.returncode == 0, result.stderr
    outputs = dict(
        line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines()
    )
    (component,) = json.loads(outputs["components"])
    assert component["job_name"] == project
    assert component["test_runner"] == expected_runner


@pytest.mark.parametrize(
    "family, error",
    [
        (" ", "requires a non-empty AMDGPU_FAMILIES"),
        ("generic", "cannot use AMDGPU_FAMILIES=generic"),
    ],
    ids=["blank", "generic"],
)
def test_workflow_rejects_invalid_family_before_emitting_matrix(
    tmp_path: Path, family: str, error: str
) -> None:
    output = tmp_path / "output"
    result = _run_configure_script(
        SOURCE_ROOT,
        output,
        "family",
        AMDGPU_FAMILIES=family,
        PROJECTS_TO_TEST="*",
        TEST_LABELS='["test:miopen-dbsync"]',
    )
    assert result.returncode != 0
    assert error in result.stderr
    assert not output.exists()


def test_workflow_rejects_generic_sanity_only_before_emitting_matrix(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    result = _run_configure_script(
        SOURCE_ROOT, output, "generic", SANITY_CHECK_ONLY_FOR_FAMILY="true"
    )
    assert result.returncode != 0
    assert (
        "test_scope=generic cannot be combined with sanity_check_only_for_family"
        in result.stderr
    )
    assert not output.exists()


@pytest.mark.parametrize(
    "skip_stages", ["debug-tools,storage-libs", "debug-tools, storage-libs"]
)
def test_generic_workflow_trims_skipped_stage_names(
    tmp_path: Path, skip_stages: str
) -> None:
    output = tmp_path / "output"
    result = _run_configure_script(
        SOURCE_ROOT,
        output,
        "generic",
        PROJECTS_TO_TEST="rocgdb-cpu,hipfile",
        SKIP_STAGES=skip_stages,
    )
    assert result.returncode == 0, result.stderr
    outputs = dict(
        line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines()
    )
    assert json.loads(outputs["components"]) == []


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ([["test:rocgdb-cpu"]], {"rocgdb-cpu"}),
        ([None], {"hipfile"}),
        ([None, ["test:rocgdb-cpu"]], {"hipfile", "rocgdb-cpu"}),
        ([[], ["test:rocgdb-cpu"]], {"hipfile", "rocgdb-cpu"}),
    ],
    ids=["family-override", "inherit-global", "union-families", "unfiltered-family"],
)
def test_generic_workflow_selects_effective_family_labels(
    tmp_path: Path, overrides: list[list[str] | None], expected: set[str]
) -> None:
    output = tmp_path / "output"
    result = _run_configure_script(
        SOURCE_ROOT,
        output,
        "generic",
        PROJECTS_TO_TEST="rocgdb-cpu,hipfile",
        TEST_LABELS='["test:hipfile"]',
        GENERIC_TEST_LABEL_OVERRIDES=json.dumps(overrides),
    )
    assert result.returncode == 0, result.stderr
    outputs = dict(
        line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines()
    )
    components = json.loads(outputs["components"])
    assert {component["job_name"] for component in components} == expected


@pytest.mark.parametrize(
    "overrides, error",
    [
        ("[", "Invalid GENERIC_TEST_LABEL_OVERRIDES JSON"),
        ("{}", "must be a list of label lists or nulls"),
        ('["test:hipfile"]', "must be a list of label lists or nulls"),
        ("[[1]]", "must be a list of label lists or nulls"),
    ],
    ids=["invalid-json", "not-a-list", "not-a-label-list", "non-string-label"],
)
def test_generic_workflow_rejects_invalid_overrides_before_emitting_matrix(
    tmp_path: Path, overrides: str, error: str
) -> None:
    output = tmp_path / "output"
    result = _run_configure_script(
        SOURCE_ROOT,
        output,
        "generic",
        GENERIC_TEST_LABEL_OVERRIDES=overrides,
    )
    assert result.returncode != 0
    assert error in result.stderr
    assert not output.exists()


def test_workflow_forwards_artifact_family_and_targets() -> None:
    jobs = load_workflow(WORKFLOWS_DIR / "test_artifacts.yml")["jobs"]
    assert jobs["configure_test_matrix"]["outputs"]["artifact_family"] == (
        "${{ steps.configure.outputs.artifact_family }}"
    )
    assert jobs["test_components"]["with"]["amdgpu_families"] == (
        "${{ needs.configure_test_matrix.outputs.artifact_family || inputs.amdgpu_families }}"
    )
    assert (
        jobs["test_components"]["with"]["amdgpu_targets"]
        == "${{ inputs.amdgpu_targets }}"
    )
    assert (
        jobs["test_components"]["with"]["artifact_group"]
        == "${{ inputs.artifact_group }}"
    )
    test = load_workflow(WORKFLOWS_DIR / "test_component.yml")["jobs"]["test_component"]
    setup = next(
        step
        for step in test["steps"]
        if step.get("uses") == "./.github/actions/setup_test_environment"
    )
    assert setup["with"]["ARTIFACT_GROUP"] == "${{ inputs.amdgpu_families }}"
    assert setup["with"]["AMDGPU_TARGETS"] == "${{ inputs.amdgpu_targets }}"
    action = load_workflow(
        SOURCE_ROOT / ".github/actions/setup_test_environment/action.yml"
    )
    download = next(
        step
        for step in action["runs"]["steps"]
        if step["name"] == "Download and Unpack Artifacts"
    )
    assert download["env"]["ARTIFACT_GROUP"] == "${{ inputs.ARTIFACT_GROUP }}"
    assert download["env"]["AMDGPU_TARGETS"] == "${{ inputs.AMDGPU_TARGETS }}"
    assert "--artifact-group=${ARTIFACT_GROUP}" in download["run"]
    assert "--amdgpu-targets=${AMDGPU_TARGETS}" in download["run"]


@pytest.mark.parametrize(
    "project, expected, build_variant",
    [
        (
            "rocgdb-cpu",
            {
                "rocgdb_run",
                "rocgdb_test",
                "amd-llvm_dev",
                "amd-dbgapi_lib",
                "sysdeps-gmp_lib",
            },
            "release",
        ),
        (
            "hipfile",
            {
                "hipfile_lib",
                "hipfile_test",
                "amd-llvm_run",
                "core-hip_lib",
                "sysdeps-util-linux_lib",
            },
            "asan",
        ),
    ],
)
def test_generic_workflow_passes_effective_artifact_family_to_installer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    project: str,
    expected: set[str],
    build_variant: str,
) -> None:
    output_path = tmp_path / "output"
    result = _run_configure_script(
        SOURCE_ROOT,
        output_path,
        "generic",
        PROJECTS_TO_TEST=project,
        BUILD_VARIANT=build_variant,
    )
    assert result.returncode == 0, result.stderr
    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    assert outputs["artifact_family"] == "generic"
    assert json.loads(outputs["sanity_component"]) is None
    (component,) = json.loads(outputs["components"])
    assert component["job_name"] == project

    expected_archives = {f"{artifact}_generic.tar.zst" for artifact in expected}
    available = (
        expected_archives
        | {
            f"{artifact}_{target}.tar.zst"
            for artifact in expected
            for target in ("gfx94X-dcgpu", "gfx942")
        }
        | {"blas_test_generic.tar.zst"}
    )
    monkeypatch.setattr(
        S3Backend, "list_artifacts", lambda self, *args, **kwargs: available
    )
    root = WorkflowOutputRoot.for_local(run_id="12345", platform="linux")
    monkeypatch.setattr(WorkflowOutputRoot, "from_workflow_run", lambda **kwargs: root)
    installer.main(
        [
            "--run-id=12345",
            f"--artifact-group={outputs['artifact_family']}",
            "--amdgpu-targets=",
            *shlex.split(component["fetch_artifact_args"]),
            "--dry-run",
        ]
    )
    stdout = capsys.readouterr().out
    assert {
        name for name in available if f"/12345-linux/{name}" in stdout
    } == expected_archives
