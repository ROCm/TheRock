"""Formats the GITHUB_STEP_SUMMARY markdown for configure_multi_arch_ci.py.

Produces human-readable markdown explaining what CI will do and why.
"""

from configure_multi_arch_ci import (
    CIInputs,
    CIOutputs,
    RUN_ON_DRAFT_LABEL,
)
import json
from pathlib import Path
import sys

THIS_SCRIPT_DIR = Path(__file__).resolve().parent
THEROCK_DIR = THIS_SCRIPT_DIR.parent.parent

sys.path.insert(0, str(THEROCK_DIR / "build_tools"))
from _therock_utils.workflow_outputs import WorkflowOutputRoot

# Hardcoded for now — prebuilt artifacts are always fetched from ROCm/TheRock
# workflow runs. TODO(#3399): when baseline_run_id carries a repo qualifier,
# pass the repo slug through from CIInputs instead of hardcoding.
_REPO_SLUG = "ROCm/TheRock"


def format_summary(
    ci_inputs: CIInputs,
    outputs: CIOutputs,
) -> str:
    """Generate the full step summary markdown."""
    lines = []
    lines.append(
        "## Multi-Arch CI Configuration (tips: [ci_behavior_manipulation.md](https://github.com/ROCm/TheRock/blob/main/docs/development/ci_behavior_manipulation.md))"
    )
    lines.append("")

    if not outputs.is_ci_enabled:
        return _format_skipped_ci(lines, ci_inputs, outputs)

    if not outputs.jobs:
        return "\n".join(lines)

    lines.append(
        f"Trigger: `{ci_inputs.event_name}` on `{ci_inputs.commit_ref}`, "
        f"`{ci_inputs.build_variant}` variant."
    )
    lines.append("")
    source = "Source: TheRock"
    if ci_inputs.checkout_commit:
        commit = ci_inputs.checkout_commit
        source = (
            f"Source: [ROCm/TheRock@{commit[:7]}]"
            f"(https://github.com/ROCm/TheRock/commit/{commit})"
        )
    if ci_inputs.external_repo:
        external_repo = json.loads(ci_inputs.external_repo)
        repository = external_repo["repository"]
        commit = external_repo["ref"]
        source += (
            f" with submodule override [{repository}@{commit[:7]}]"
            f"(https://github.com/{repository}/commit/{commit})"
        )
    lines.append(f"{source}.")
    lines.append("")

    # Nothing to build (e.g. workflow_dispatch with no families selected)
    if outputs.builds.linux is None and outputs.builds.windows is None:
        lines.append("No GPU families selected — nothing to build or test.")
        return "\n".join(lines)

    # Highlight noteworthy non-default settings ahead of the standard output.
    highlights = _non_default_highlights(ci_inputs)
    if highlights:
        lines.append("> [!NOTE]")
        lines.append("> **Non-default configuration:**")
        for callout in highlights:
            lines.append(f"> - {callout}")
        lines.append("")

    lines.append("### build-rocm")
    lines.append("")
    _append_build_rocm(lines, ci_inputs, outputs)

    lines.append("### test-rocm")
    lines.append("")
    _append_test_rocm(lines, outputs)

    lines.append("### build-pytorch")
    lines.append("")
    _append_build_pytorch(lines, outputs)

    lines.append("### build-jax")
    lines.append("")
    _append_build_jax(lines, outputs)

    return "\n".join(lines)


def _format_skipped_ci(
    lines: list[str], ci_inputs: CIInputs, outputs: CIOutputs
) -> str:
    # Determine skip reason. 'ci:skip' wins over the draft state, as in
    # configure(). A draft is named even when it would also skip once ready.
    if "ci:skip" in ci_inputs.pr_labels:
        reason = "`ci:skip` PR label"
    elif ci_inputs.is_draft_pr and RUN_ON_DRAFT_LABEL not in ci_inputs.pr_labels:
        reason = (
            "this pull request is a draft. Add the "
            f"`{RUN_ON_DRAFT_LABEL}` label or mark the pull request ready for "
            "review to run builds and tests"
        )
    else:
        reason = "no CI-relevant files changed"

    lines.append(f"CI was **skipped**: {reason}. See logs for details.")
    if outputs.summary_failure_reason:
        lines.append("")
        lines.append(
            "The workflow's summary check **fails** on purpose, so a run that "
            "built and tested nothing never passes a required check. It clears "
            "once a run builds and tests."
        )
    return "\n".join(lines)


def _non_default_highlights(ci_inputs: CIInputs) -> list[str]:
    highlights: list[str] = []

    if ci_inputs.release_type:
        highlights.append(f"Release type: {ci_inputs.release_type}")

    # Explicit family selection (workflow_dispatch)
    if ci_inputs.is_workflow_dispatch:
        parts = []
        if ci_inputs.linux_amdgpu_families:
            families = ", ".join(ci_inputs.linux_amdgpu_families)
            parts.append(f"Linux: `[{families}]`")
        if ci_inputs.windows_amdgpu_families:
            families = ", ".join(ci_inputs.windows_amdgpu_families)
            parts.append(f"Windows: `[{families}]`")
        if parts:
            highlights.append(f"Explicit family selection — {', '.join(parts)}")

    if not ci_inputs.run_rocm_tests:
        highlights.append("ROCm tests disabled by the `run_rocm_tests` input")

    # PR labels that affect behavior
    for label in ci_inputs.pr_labels:
        if label.startswith("gfx"):
            highlights.append(
                f"Label `{label}`: added family `{label}` "
                f"(not in default presubmit set)"
            )
        elif label.startswith("test_filter:"):
            filter_type = label.split(":")[1]
            highlights.append(
                f"Label `{label}`: overrode test level to `{filter_type}`"
            )
        elif label.startswith("test_runner:"):
            kernel = label.split(":")[1]
            highlights.append(
                f"Label `{label}`: using `{kernel}` kernel-specific test runners"
            )
        elif label.startswith("test:"):
            highlights.append(f"Label `{label}`: requested component tests")
        elif label.startswith("ci:"):
            highlights.append(f"Label `{label}`")

    # Explicit test labels (workflow_dispatch)
    if ci_inputs.is_workflow_dispatch:
        if ci_inputs.linux_test_labels:
            highlights.append(
                f"Explicit Linux test labels: `{ci_inputs.linux_test_labels}`"
            )
        if ci_inputs.windows_test_labels:
            highlights.append(
                f"Explicit Windows test labels: `{ci_inputs.windows_test_labels}`"
            )

    return highlights


def _append_build_rocm(
    lines: list[str], ci_inputs: CIInputs, outputs: CIOutputs
) -> None:
    jobs = outputs.jobs
    if jobs.build_rocm.action.value == "skip":
        lines.append("ROCm builds, artifact copying, and Python packaging are skipped.")
        lines.append("")
        return

    # Prebuilt info
    prebuilt = jobs.build_rocm.prebuilt_stages
    if prebuilt:
        stage_list = ", ".join(prebuilt)
        run_id = jobs.build_rocm.baseline_run_id
        repo = _REPO_SLUG
        lines.append(
            f"Using prebuilt artifacts for stages: `[{stage_list}]` "
            f"from run [{run_id}]"
            f"(https://github.com/{repo}/actions/runs/{run_id}). "
            f"Remaining stages build from source."
        )
    else:
        lines.append("Building all stages from source.")
    lines.append("")

    # Platform table
    lines.append("| Platform | Families | Artifact Group |")
    lines.append("|----------|----------|----------------|")
    for platform, config in [
        ("Linux", outputs.builds.linux),
        ("Windows", outputs.builds.windows),
    ]:
        if config is None:
            lines.append(f"| {platform} | — | — |")
        else:
            families = ", ".join(
                f"`{f}`" for f in config.dist_amdgpu_families.split(";")
            )
            lines.append(f"| {platform} | {families} | `{config.artifact_group}` |")
    lines.append("")

    # Link to log, artifact, and manifest index pages
    lines.extend(
        [
            "## Build outputs",
            "",
            "Platform | 📋 Logs | 📦 Artifacts | 📄 Manifests",
            "-- | -- | -- | --",
        ]
    )
    for platform_name, config in [
        ("linux", outputs.builds.linux),
        ("windows", outputs.builds.windows),
    ]:
        if config is None:
            continue
        output_root = WorkflowOutputRoot.from_workflow_run(
            run_id=ci_inputs.run_id, platform=platform_name
        )
        log_url = output_root.log_root_index().https_url
        artifact_url = output_root.artifact_index().https_url
        manifest_url = output_root.manifests_index().https_url
        lines.append(
            f"{platform_name.capitalize()} | {log_url} | {artifact_url} | {manifest_url}"
        )
    # The workflow-level manifest diff uses Linux storage even without a Linux build.
    linux_output_root = WorkflowOutputRoot.from_workflow_run(
        run_id=ci_inputs.run_id, platform="linux"
    )
    manifest_diff_url = linux_output_root.log_file(
        "manifest-diff", "index.html"
    ).https_url
    lines.append(f"Manifest diff *(if produced)* | {manifest_diff_url} | — | —")
    lines.append("")
    lines.append(
        "> The manifest-diff report compares submodules across the CI commit range. "
        "Expect no changes when this run does not advance any submodule pointers. "
        "The report is generated after the setup job completes and the link may be "
        "unavailable until then; it is not produced on ASAN workflows."
    )


def _append_build_pytorch(lines: list[str], outputs: CIOutputs) -> None:
    # TODO(#7731): Show each row's test level once multi_arch_ci consumes it to
    # schedule PyTorch tests. Today these CI jobs stop after build-time wheel
    # validation even though the generated matrix carries a test level.
    lines.append("| Platform | Python | PyTorch ref | Families |")
    lines.append("|----------|--------|-------------|----------|")

    rows = 0
    package_index_url = ""
    for platform, config in [
        ("Linux", outputs.builds.linux),
        ("Windows", outputs.builds.windows),
    ]:
        if config is None:
            continue
        if config.pytorch_build_matrix:
            package_index_url = config.rocm_package_index_url
        for row in config.pytorch_build_matrix:
            families = ", ".join(
                f"`{family}`" for family in row["amdgpu_families"].split(";")
            )
            lines.append(
                f"| {platform} | `{row['python_version']}` | "
                f"`{row['pytorch_git_ref']}` | {families} |"
            )
            rows += 1

    if rows == 0:
        lines.append("| — | — | — | — |")
    lines.append("")
    if package_index_url:
        lines.append(f"Building PyTorch using ROCm packages from {package_index_url}.")
        lines.append("")


def _append_build_jax(lines: list[str], outputs: CIOutputs) -> None:
    lines.append("| Platform | Python | JAX ref | Repository | GFX arch |")
    lines.append("|----------|--------|---------|------------|----------|")

    rows = 0
    package_index_url = ""
    for platform, config in [
        ("Linux", outputs.builds.linux),
        ("Windows", outputs.builds.windows),
    ]:
        if config is None:
            continue
        if config.jax_build_matrix:
            package_index_url = config.rocm_package_index_url
        for row in config.jax_build_matrix:
            gfx_arch = row["gfx_arch"] or "—"
            lines.append(
                f"| {platform} | `{row['python_version']}` | "
                f"`{row['jax_ref']}` | `{row['jax_repository']}` | {gfx_arch} |"
            )
            rows += 1

    if rows == 0:
        lines.append("| — | — | — | — | — |")
    lines.append("")
    if package_index_url:
        lines.append(f"Building JAX using ROCm packages from {package_index_url}.")
        lines.append("")


def _append_test_rocm(lines: list[str], outputs: CIOutputs) -> None:
    jobs = outputs.jobs
    test_rocm = jobs.test_rocm
    if test_rocm.action.value == "skip":
        lines.append("ROCm tests are skipped.")
        lines.append("")
        return

    lines.append(
        f"Test level: **{test_rocm.test_type}** ({test_rocm.test_type_reason})"
    )

    # Component test labels (per platform)
    if outputs.linux_test_labels:
        lines.append(f"Component tests (Linux): `{outputs.linux_test_labels}`")
    if outputs.windows_test_labels:
        lines.append(f"Component tests (Windows): `{outputs.windows_test_labels}`")
    lines.append("")

    # Per-family test runner table
    lines.append(
        "| Platform | Family | GPU Runner | Multi-GPU Runner | CPU Runner | Scope |"
    )
    lines.append(
        "|----------|--------|------------|------------------|------------|-------|"
    )
    for platform, config in [
        ("Linux", outputs.builds.linux),
        ("Windows", outputs.builds.windows),
    ]:
        if config is None:
            continue
        per_family = config.per_family_info
        for entry in per_family:
            family = f"`{entry['amdgpu_family']}`"
            runner = f"`{entry['test-runs-on']}`" if entry["test-runs-on"] else "—"
            multi_gpu_runner = (
                f"`{entry['test-runs-on-multi-gpu']}`"
                if entry.get("test-runs-on-multi-gpu")
                else "—"
            )
            cpu_runner = (
                f"`{entry['test-runs-on-cpu']}`"
                if entry.get("test-runs-on-cpu")
                else "—"
            )
            if entry.get("sanity_check_only_for_family"):
                scope = "sanity check only"
            else:
                scope = test_rocm.test_type
            lines.append(
                f"| {platform} | {family} | {runner} | {multi_gpu_runner} | {cpu_runner} | {scope} |"
            )
    lines.append("")
