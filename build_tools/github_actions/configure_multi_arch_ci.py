#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Configures CI matrix and job decisions for multi-arch workflows.

This script is a pipeline of data transformations:

    1. Parse Inputs    — read GitHub event context → CIInputs, GitContext
    2. Check Skip CI   — gate: should we skip CI entirely?
    3. Select Targets  — trigger type + labels → per-platform GPU families
    4. Decide Jobs     — changed files + topology + targets → per-job-group
                         decisions
    5. Build Configs   — families × variant → per-platform build configs
    6. Write Outputs   — JSON → GITHUB_OUTPUT + GITHUB_STEP_SUMMARY

Most steps are pure functions operating on typed dataclasses, independently
testable without environment variables or filesystem access. Some exceptions are
where version resolution queries remote package indexes when published packages
are needed.

The usual source-build dependencies form a DAG of job groups:

    build-rocm → test-rocm
               → build-rocm-python → build-pytorch → test-pytorch
                                   → build-jax     → test-jax (future)
               → build-native-linux   → test-native-linux
               → build-native-windows → test-native-windows (future)

The "decide jobs" step determines which of the available job groups to run,
skip, or satisfy with prebuilt outputs.

    * Existing outputs can remove the need for upstream producers. For example,
      when frameworks use published ROCm Python packages, build-rocm is SKIP and
      build-rocm-python is PREBUILT.
    * Within build-rocm, per-stage rebuild/prebuilt granularity is available.
    * Test details (which tests to run, test filter level) are decided per test
      job group.

Inputs:
    GITHUB_EVENT_NAME   : push, pull_request, schedule, workflow_dispatch
    GITHUB_EVENT_PATH   : JSON file with event payload (inputs, PR number, etc.)
    GITHUB_REF_NAME     : Branch name
    GITHUB_OUTPUT       : Path to write workflow output variables
    GITHUB_STEP_SUMMARY : Path to write workflow summary
    BUILD_VARIANT       : Build variant (workflow_call input, not in event payload)

Outputs (written to GITHUB_OUTPUT):
    linux_build_config    : JSON object with build config, or "" if skipped
    windows_build_config  : JSON object with build config, or "" if skipped
    enable_build_jobs     : "true" or "false"
    test_type             : "quick", "standard", "comprehensive", or "full"
    changed_projects      : Comma-separated project scope, or "" for every project
    summary_failure_reason: Message that fails the workflow summary job (set
                            for draft skips), or "" otherwise
"""

import enum
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field, fields, replace
from functools import cache
from pathlib import Path

# Add build tools and Python packaging utilities to path.
_BUILD_TOOLS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_BUILD_TOOLS_DIR))
sys.path.insert(0, str(_BUILD_TOOLS_DIR / "packaging" / "python"))
from _therock_utils.build_topology import get_topology
from _therock_utils.external_repo_config import (
    EXTERNAL_MONOREPO_ROOTS,
    REPOS_CONFIG_PATH,
    load_repos_config,
    parse_external_repo,
    subtree_prefixes,
)
from _therock_utils.workflow_outputs import WorkflowOutputRoot

from amdgpu_family_matrix import (
    CI_LABEL_REQUIRED_ARTIFACTS,
    MULTI_GPU_RUNNER_KEYS,
    all_build_variants,
    get_all_families_for_trigger_types,
    get_cpu_test_runner,
    get_wsl_test_runner,
    select_build_runner,
)
from fetch_test_configurations import TEST_LABEL_GROUPS, components_for_stages
from configure_ci_path_filters import (
    EXTERNAL_REPO_CONFIG_DIR,
    determine_changed_projects,
    get_changed_files_for_external_repo,
    get_jobs_for_changes,
    get_git_commit_hash,
    get_git_modified_paths,
    get_git_submodule_paths,
    is_ci_run_required,
    is_external_repo_ci_only_change,
    load_skip_ci_patterns_for_external_repo,
)
from configure_jax_release_matrix import generate_jax_matrix_for_release_type
from configure_pytorch_release_matrix import (
    generate_pytorch_matrix_for_release_type,
    TEST_PYTORCH_ALL_LABEL,
    TEST_PYTORCH_STANDARD_LABEL,
)
from configure_rocm_python_test_matrix import build_rocm_python_test_matrix
from github_actions_api import (
    GitHubAPIError,
    gha_append_step_summary,
    gha_load_github_event,
    gha_query_pull_request,
    gha_set_output,
    str2bool,
)
from get_latest_python_package_version import get_latest_python_package_version
from stage_impact import stages_affected_by_subprojects
from stage_reuse_decision import (
    AutoStageReuse,
    StageReuseMode,
    compute_auto_stage_reuse,
    render_step_summary,
)

_NULL_GIT_SHA = "0" * 40


# ---------------------------------------------------------------------------
# Input parsing helpers
# ---------------------------------------------------------------------------


def _get_all_build_stages() -> list[str]:
    """Get all build stage names from BUILD_TOPOLOGY.toml.

    Returns:
        List of stage names in the order they appear in the TOML file
    """
    topology = get_topology()
    return list(topology.build_stages.keys())


def _parse_comma_list(raw: str) -> list[str]:
    """Parse a comma-separated string into a list of stripped, lowercased, non-empty names.

    Example: "gfx94X, gfx120X" → ["gfx94x", "gfx120x"]
    """
    return [name.strip().lower() for name in raw.split(",") if name.strip()]


def _label_names(pr_obj: dict) -> list[str]:
    """Extract label name strings from a pull request object's label objects.

    Sample input:  {"labels": [{"name": "ci:skip", "color": "fff", ...}, ...]}
    Sample output: ["ci:skip", ...]
    """
    return [label["name"] for label in pr_obj.get("labels", [])]


def _resolve_pull_request_state(event: dict) -> tuple[bool, list[str]]:
    """Return the pull request's (is_draft, labels), read live when possible.

    The event payload is a snapshot from when the event fired, and GitHub does
    not guarantee the order in which runs start. A `synchronize` run for a
    push made while the pull request was a draft can start after the
    `ready_for_review` run that followed it, still carrying `draft: true`,
    and cancel that run through the concurrency group. Labels added right
    after a push have the same problem. Both decide whether CI runs at all, so
    read them from the API and fall back to the payload only when the lookup
    is not possible.
    """
    pr_obj = event.get("pull_request", {})
    payload_draft = bool(pr_obj.get("draft", False))
    payload_labels = _label_names(pr_obj)

    # GITHUB_REPOSITORY is the repository whose event started the run, which
    # is the caller (e.g. ROCm/rocm-libraries) when another repository calls
    # these workflows.
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    pr_number = pr_obj.get("number") or event.get("number")
    if not repository or not pr_number:
        print(
            "  Pull request state: from the event payload (no repository or pull "
            "request number to look up)"
        )
        return payload_draft, payload_labels

    try:
        live_pr = gha_query_pull_request(repository, pr_number)
    except GitHubAPIError as e:
        print(
            f"  Pull request state: from the event payload (live lookup of "
            f"{repository}#{pr_number} failed: {e})"
        )
        return payload_draft, payload_labels

    is_draft = bool(live_pr.get("draft", False))
    labels = _label_names(live_pr)
    print(f"  Pull request state: read live from {repository}#{pr_number}")
    if is_draft != payload_draft:
        print(
            f"  Draft state changed after the event fired: draft={payload_draft} "
            f"in the event payload, draft={is_draft} now. Using the live value."
        )
    if sorted(labels) != sorted(payload_labels):
        print(
            f"  Labels changed after the event fired: {sorted(payload_labels)} in "
            f"the event payload, {sorted(labels)} now. Using the live labels."
        )
    return is_draft, labels


def _parse_prebuilt_stages(raw: str) -> list[str]:
    """Parse prebuilt_stages input, expanding 'all' to all available stages.

    Reads stage names from BUILD_TOPOLOGY.toml when 'all' is specified.

    Example:
        "compiler-runtime,runtime-tests" → ["compiler-runtime", "runtime-tests"]
        "all" → ["compiler-runtime", "runtime-tests", "math-libs", ...]
    """
    stages = _parse_comma_list(raw)
    if "all" in stages:
        return _get_all_build_stages()
    return stages


def _drop_stages_affected_by_changed_projects(
    prebuilt_stages: list[str],
    changed_projects: list[str],
    repo_projects: list[str],
) -> list[str]:
    """Remove prebuilt stages that a changed subproject compiles into.

    A caller's prebuilt_stages list names the stages its repository never
    affects, so copying them from a baseline is safe. That premise breaks for a
    monorepo whose subprojects span several stages: rocm-libraries holds RPP in
    cv-libs and everything else in math-libs/ml-libs, so a run that changes RPP
    must not copy cv-libs or it ships an RPP that does not match the run.

    An empty changed_projects means the scope could not be narrowed, not that
    nothing changed, so it cannot be read as "no stage was invalidated" -- a
    diff touching RPP and one unattributable path lands here, and honoring the
    caller's list would copy cv-libs and ship the wrong RPP. repo_projects, the
    full registry of subprojects in the calling repository, is the sound upper
    bound on what such a run may have changed, so it stands in for the scope.

    TODO(#8651): a caller should not have to name its prebuilt stages at all.
    The dynamic job graph already records which stages a run affects, so under
    a generalized artifact cache this filtering stops being a correction
    applied to a static caller-supplied list and becomes a property of the
    cache lookup itself.
    """
    # A bare monorepo name is a test-selection scope, not a subproject, so it
    # resolves to no stage. Dropping it here keeps that from reading as "no
    # stage was invalidated" and falls back to the repo_projects upper bound.
    narrowed = [p for p in changed_projects if p not in EXTERNAL_MONOREPO_ROOTS]
    affected = stages_affected_by_subprojects(narrowed or repo_projects)
    dropped = [stage for stage in prebuilt_stages if stage in affected]
    if dropped:
        logging.info(
            "[STAGE-REUSE] rebuilding %s: affected by %s",
            ", ".join(dropped),
            (
                f"changed projects {', '.join(narrowed)}"
                if narrowed
                else "the calling repo, whose scope could not be narrowed"
            ),
        )
    return [stage for stage in prebuilt_stages if stage not in affected]


def _resolve_skipped_stages(build_stages: list[str]) -> list[str]:
    """Convert an allowlist of build stages into the complement to skip.

    Callers declare the stages they *want* (``build_stages``), which is the
    stable way to express a narrow build: adding a new stage to
    BUILD_TOPOLOGY.toml must not silently widen an existing caller's scope.
    The build workflows consume the complement, so the translation happens
    here where the full stage list is known.

    Raises:
        ValueError: if a requested stage is not defined in BUILD_TOPOLOGY.toml.
    """
    if not build_stages:
        return []
    all_stages = _get_all_build_stages()
    unknown = [stage for stage in build_stages if stage not in all_stages]
    if unknown:
        raise ValueError(
            f"Unknown build stages: {unknown}. Known stages: {sorted(all_stages)}"
        )
    return [stage for stage in all_stages if stage not in build_stages]


def _resolve_effective_build_stages(
    requested_stages: list[str], labels: list[str]
) -> list[str]:
    """Add to the requested build stages the stages the requested tests need.

    Labels can require artifacts beyond the components' own (for example a
    test platform's runtime pieces). The topology resolves those artifacts to
    their producing stages and the stages those depend on. A full build
    (``requested_stages`` empty) already includes every stage.
    """
    if not requested_stages:
        return []
    required_artifacts = sorted(
        {a for label in labels for a in CI_LABEL_REQUIRED_ARTIFACTS.get(label, [])}
    )
    if not required_artifacts:
        return list(requested_stages)
    required_stages = get_topology().get_stages_for_artifacts(required_artifacts)
    return list(requested_stages) + sorted(required_stages - set(requested_stages))


def _get_allowed_test_labels_for_stages(build_stages: list[str]) -> list[str] | None:
    """Components a partial build can test, or None when nothing is narrowed."""
    return components_for_stages(build_stages) if build_stages else None


# ci:exactly makes the attached arch labels the complete family selection: the
# families the trigger or the workflow inputs would otherwise select are
# dropped so that only the labeled archs build and test. Packaging jobs are
# unaffected.
EXACTLY_LABEL = "ci:exactly"

# Draft pull requests skip builds and tests by default: a draft is usually not
# ready for review. This label opts a draft back in to the normal CI behavior.
RUN_ON_DRAFT_LABEL = "ci:run-on-draft"
# Experimental (#8651): look up amd-llvm in the static artifact cache index and
# restore it in compiler-runtime instead of building it.
ARTIFACT_CACHE_LABEL = "ci:artifact-cache"

# A draft skip fails the summary job (when the pull request would otherwise run
# CI) so a run that built and tested nothing can never satisfy a required
# check. Callers splice the summary_failure_reason output into single-quoted
# shell strings via toJSON(needs), so this message must not contain single
# quotes or apostrophes.
DRAFT_SKIP_SUMMARY_FAILURE = (
    "Builds and tests were skipped because the pull request is a draft, so this "
    "run tested nothing. Mark the pull request ready for review, or add the "
    f"{RUN_ON_DRAFT_LABEL} label, to start a run that builds and tests. "
    "After the pull request is ready, Re-run all jobs on this run also works. "
    "Re-run failed jobs does not, because it keeps the setup result that skipped."
)

# Testing PyTorch wheels costs a GPU runner on top of the build, so it stays
# opt-in for changes that do not touch external-builds/pytorch. Use it when a
# change is expected to reach PyTorch, so breakage surfaces here instead of in
# a later bump PR. Implies ci:build-pytorch. The labels that widen an opt-in
# (TEST_PYTORCH_ALL_LABEL, TEST_PYTORCH_STANDARD_LABEL) belong to the matrix
# policy and live in configure_pytorch_release_matrix.py.
TEST_PYTORCH_LABEL = "ci:test-pytorch"


def _expand_test_label(label: str) -> list[str]:
    """Expand a test label into the matrix jobs it selects, as the matrix does.

    A group label names no job of its own, so checking the bare name against a
    stage's jobs would reject a label the matrix goes on to expand and run.
    """
    component = label.replace("test:", "")
    return TEST_LABEL_GROUPS.get(component, [component])


def _apply_stage_test_labels(
    platform: str,
    labels: list[str],
    build_stages: list[str],
    allowed_labels: list[str],
) -> list[str]:
    """Validate explicit test labels against a partial build (build_stages set).

    Only component labels (test:*) are checked; ci:* control labels pass through
    untouched. Asking for a component the build cannot produce is a mistake
    worth failing on, so it raises. A label is satisfiable once any job it
    expands to was built, matching how the matrix drops the rest.

    Bounding a partial build is a separate concern, derived downstream from
    skip_stages: a label means someone asked for a test, and nothing downstream
    could tell an invented one from a real request.
    """
    component_labels = [lbl for lbl in labels if not lbl.startswith("ci:")]
    invalid = [
        lbl
        for lbl in component_labels
        if not any(member in allowed_labels for member in _expand_test_label(lbl))
    ]
    if invalid:
        raise ValueError(
            f"{platform} test labels {invalid} require stages not in "
            f"build_stages {build_stages}. Allowed: {allowed_labels}"
        )
    return labels


# ---------------------------------------------------------------------------
# Dataclasses — the typed interfaces between pipeline steps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CIInputs:
    """All external inputs to the CI configuration pipeline.

    Constructed once from the GitHub Actions environment. Every downstream
    function takes this (or a subset) as a plain argument — no environment
    access needed.
    """

    run_id: str  # GITHUB_RUN_ID value
    event_name: str  # GITHUB_EVENT_NAME value (e.g. "push", "pull_request", "schedule", "workflow_dispatch")
    commit_ref: str  # GITHUB_REF_NAME value
    base_ref: str | None  # Git ref used for diffing, or None to skip path filters
    build_variant: str  # Build variant label, e.g. "release", "asan", "tsan"
    release_type: str = "ci"  # "ci", or one of the supported release types
    built_rocm_version: str = ""  # ROCM_PACKAGE_VERSION computed during setup
    run_rocm_tests: bool = True
    build_python_packages: bool = True
    build_pytorch: bool = True
    build_jax: bool = False
    build_native_linux: bool = True
    build_native_windows: bool = True
    python_versions: list[str] = field(default_factory=list)

    # Labels from the pull request (read live, falling back to the event
    # payload) or the workflow_dispatch pr_labels input.
    pr_labels: list[str] = field(default_factory=list)
    pull_request_opt_in_label: str = ""  # Skip PRs lacking this label; "" disables
    pull_request_opt_out_label: str = ""  # Skip PRs with this label; "" disables
    pr_base_ref: str = ""  # PR target branch, distinct from the git diff base_ref
    checkout_ref: str = ""  # Source ref used for TheRock (CI code and scripts)
    checkout_commit: str = ""  # Resolved TheRock commit from actions/checkout
    is_draft_pr: bool = False  # Live pull request draft state (payload fallback)

    # Per-platform GPU family selections parsed from reusable workflow inputs.
    linux_amdgpu_families: list[str] = field(default_factory=list)
    windows_amdgpu_families: list[str] = field(default_factory=list)
    # Families allowed to run tests; empty means no restriction.
    linux_test_amdgpu_families: list[str] = field(default_factory=list)
    windows_test_amdgpu_families: list[str] = field(default_factory=list)
    linux_test_labels: list[str] = field(default_factory=list)
    windows_test_labels: list[str] = field(default_factory=list)

    # Prebuilt configuration (from workflow_dispatch)
    prebuilt_stages: str = ""
    baseline_run_id: str = ""

    # Build stages the caller requested. Empty means every stage, which is the
    # default for all existing callers. decide_jobs() adds the stages that
    # produce artifacts the requested tests need.
    build_stages: list[str] = field(default_factory=list)
    # Repository to query for baseline runs (for cross-repo artifact reuse)
    baseline_repository: str = ""
    # Changed projects from external repos (e.g., "projects/rocprim,projects/hipcub")
    changed_projects: list[str] = field(default_factory=list)

    # External repo JSON (e.g., '{"repository":"ROCm/rocm-libraries","ref":"..."}')
    # Non-empty when an external repo calls TheRock workflows
    external_repo: str = ""

    def log(self) -> None:
        """Log parsed inputs for CI diagnostics."""
        print("CIInputs:")
        for f in fields(self):
            print(f"  {f.name}: {getattr(self, f.name)!r}")

    def validate(self) -> None:
        """Validate inputs for consistency (fail-fast behavior).

        Raises ValueError for conflicting build selections, ci:exactly without an
        arch label, or test labels requiring stages not in build_stages.
        """
        # ci:exactly drops the default families, so the arch labels become the
        # whole selection. Without one, nothing would build and CI would report
        # a green run that did no work.
        if self.contains_ci_exactly_label and not any(
            label.lower().startswith(("ci:gfx", "ci:build:gfx"))
            or label == "ci:run-all-archs"
            for label in self.pr_labels
        ):
            raise ValueError(
                f"{EXACTLY_LABEL} requires at least one arch label "
                f"(ci:gfx* or ci:build:gfx*), otherwise nothing would build. "
                f"Add an arch label or remove {EXACTLY_LABEL}."
            )

        for job in (
            "native-linux",
            "native-windows",
            "python-packages",
            "pytorch",
            "jax",
        ):
            build_label = f"ci:build-{job}"
            skip_label = f"ci:skip-{job}"
            if build_label in self.pr_labels and skip_label in self.pr_labels:
                raise ValueError(f"{build_label} conflicts with {skip_label}")

        # ci:test-pytorch implies the build, so it conflicts with the skip.
        if TEST_PYTORCH_LABEL in self.pr_labels and "ci:skip-pytorch" in self.pr_labels:
            raise ValueError(f"{TEST_PYTORCH_LABEL} conflicts with ci:skip-pytorch")

        # These only widen an existing opt-in; alone they would silently do nothing.
        for widening_label in (TEST_PYTORCH_ALL_LABEL, TEST_PYTORCH_STANDARD_LABEL):
            if widening_label in self.pr_labels and (
                TEST_PYTORCH_LABEL not in self.pr_labels
            ):
                raise ValueError(f"{widening_label} requires {TEST_PYTORCH_LABEL}")

        if "ci:skip-rocm" in self.pr_labels:
            conflicts = {
                "ci:build-python-packages",
                "ci:build-native-linux",
                "ci:build-native-windows",
            }.intersection(self.pr_labels)
            if conflicts:
                raise ValueError(
                    f"ci:skip-rocm conflicts with {sorted(conflicts)}: "
                    "ROCm packaging jobs require ROCm artifacts, but ci:skip-rocm "
                    "disables both source builds and copying prebuilt artifacts. "
                    "Remove ci:skip-rocm to build ROCm packages."
                )

            # When skipping ROCm builds/tests the stage reuse inputs are not
            # meaningful, so we reject them. Note that this mode is primarily
            # used for faster builds of frameworks (PyTorch/JAX) and external
            # ROCm repositories such as rocm-libraries, which may supply stage
            # reuse inputs by default, should not skip ROCm builds/tests.
            if self.build_stages or self.prebuilt_stages or self.baseline_run_id:
                raise ValueError(
                    "ci:skip-rocm cannot be combined with build_stages, "
                    "prebuilt_stages, or baseline_run_id"
                )

        allowed_labels = _get_allowed_test_labels_for_stages(self.build_stages)
        if allowed_labels is not None:
            for platform, labels in [
                ("Linux", self.linux_test_labels),
                ("Windows", self.windows_test_labels),
            ]:
                _apply_stage_test_labels(
                    platform, labels, self.build_stages, allowed_labels
                )

    @property
    def is_pull_request(self) -> bool:
        return self.event_name == "pull_request"

    @property
    def is_push(self) -> bool:
        return self.event_name == "push"

    @property
    def is_schedule(self) -> bool:
        return self.event_name == "schedule"

    @property
    def is_workflow_dispatch(self) -> bool:
        return self.event_name == "workflow_dispatch"

    @property
    def contains_ci_exactly_label(self) -> bool:
        """True when ci:exactly should suppress the default GPU families."""
        return EXACTLY_LABEL in self.pr_labels

    @staticmethod
    def from_environ() -> "CIInputs":
        """Parse from GitHub Actions environment."""
        run_id = os.environ["GITHUB_RUN_ID"]
        event_name = os.environ["GITHUB_EVENT_NAME"]
        commit_ref = os.environ["GITHUB_REF_NAME"]

        # Read the full event webhook payload (common to all event triggers).
        event = gha_load_github_event()

        # Workflow inputs are passed as environment variables by
        # setup_multi_arch.yml. GitHub-specific context (PR base ref, push
        # before-commit) comes from the event payload. PR draft state and
        # labels are read live (see _resolve_pull_request_state).
        build_variant = os.environ.get("BUILD_VARIANT", "release")
        release_type = os.environ.get("RELEASE_TYPE", "ci")
        # str2bool("") is False, so an unset variable must default to "true".
        run_rocm_tests = str2bool(os.environ.get("RUN_ROCM_TESTS", "true"))
        build_python_packages = (
            os.environ.get("BUILD_PYTHON_PACKAGES", "true").lower() != "false"
        )
        build_pytorch = os.environ.get("BUILD_PYTORCH", "true").lower() != "false"
        build_jax = os.environ.get("BUILD_JAX", "false").lower() != "false"
        build_native_linux = (
            os.environ.get("BUILD_NATIVE_LINUX", "true").lower() != "false"
        )
        build_native_windows = (
            os.environ.get("BUILD_NATIVE_WINDOWS", "true").lower() != "false"
        )
        python_version = os.environ.get("PYTHON_VERSION", "").strip()

        pr_labels: list[str] = []
        pr_base_ref = ""
        is_draft_pr = False
        base_ref: str | None = "HEAD^1"
        if event_name == "pull_request":
            pr_obj = event.get("pull_request", {})
            pr_base_ref = pr_obj.get("base", {}).get("ref", "")
            is_draft_pr, pr_labels = _resolve_pull_request_state(event)

            # The merge commit's first parent is the PR base.
            base_ref = "HEAD^"
        elif event_name == "workflow_dispatch":
            pr_labels = _parse_comma_list(os.environ.get("PR_LABELS", ""))
        elif event_name == "push":
            before_ref = event.get("before")
            # GitHub uses the null SHA when a push creates a new ref. That
            # is not a real object, and this workflow only fetches HEAD and
            # its parent for path filtering.
            if before_ref and before_ref != _NULL_GIT_SHA:
                base_ref = before_ref
            elif before_ref == _NULL_GIT_SHA:
                # Branch creation pushes do not have a prior branch tip to
                # diff against. HEAD^1 would only diff the final pushed commit
                # against its parent, missing earlier commits in the push.
                base_ref = None

        # Derive component and CI control labels from the PR or dispatch labels.
        pr_test_labels = [label for label in pr_labels if label.startswith("test:")]
        pr_ci_labels = [label for label in pr_labels if label.startswith("ci:")]
        linux_test_labels = pr_test_labels + pr_ci_labels
        windows_test_labels = pr_test_labels + pr_ci_labels

        # When build_stages limits the build, validate or auto-select test labels.
        # - If test:* labels provided: fail-fast if they require stages not in build_stages
        # - If none (only ci:* control labels, or nothing): auto-select compatible labels
        build_stages = _parse_comma_list(os.environ.get("BUILD_STAGES", ""))
        allowed_labels = _get_allowed_test_labels_for_stages(build_stages)
        if allowed_labels is not None:
            linux_test_labels = _apply_stage_test_labels(
                "Linux", linux_test_labels, build_stages, allowed_labels
            )
            windows_test_labels = _apply_stage_test_labels(
                "Windows", windows_test_labels, build_stages, allowed_labels
            )

        inputs = CIInputs(
            run_id=run_id,
            event_name=event_name,
            commit_ref=commit_ref,
            base_ref=base_ref,
            build_variant=build_variant,
            release_type=release_type,
            built_rocm_version=os.environ.get("ROCM_PACKAGE_VERSION", ""),
            run_rocm_tests=run_rocm_tests,
            build_python_packages=build_python_packages,
            build_pytorch=build_pytorch,
            build_jax=build_jax,
            build_native_linux=build_native_linux,
            build_native_windows=build_native_windows,
            python_versions=[python_version] if python_version else [],
            pr_labels=pr_labels,
            pull_request_opt_in_label=os.environ.get("PULL_REQUEST_OPT_IN_LABEL", ""),
            pull_request_opt_out_label=os.environ.get("PULL_REQUEST_OPT_OUT_LABEL", ""),
            pr_base_ref=pr_base_ref,
            checkout_ref=os.environ.get("THEROCK_CHECKOUT_REF", ""),
            checkout_commit=os.environ.get("THEROCK_CHECKOUT_COMMIT", ""),
            is_draft_pr=is_draft_pr,
            linux_amdgpu_families=_parse_comma_list(
                os.environ.get("LINUX_AMDGPU_FAMILIES", "")
            ),
            windows_amdgpu_families=_parse_comma_list(
                os.environ.get("WINDOWS_AMDGPU_FAMILIES", "")
            ),
            linux_test_amdgpu_families=_parse_comma_list(
                os.environ.get("LINUX_TEST_AMDGPU_FAMILIES", "")
            ),
            windows_test_amdgpu_families=_parse_comma_list(
                os.environ.get("WINDOWS_TEST_AMDGPU_FAMILIES", "")
            ),
            linux_test_labels=linux_test_labels,
            windows_test_labels=windows_test_labels,
            prebuilt_stages=os.environ.get("PREBUILT_STAGES", ""),
            build_stages=build_stages,
            baseline_run_id=os.environ.get("BASELINE_RUN_ID", ""),
            # Which repo to query for baseline_run_id. Defaults to THEROCK_REPOSITORY.
            baseline_repository=os.environ.get("BASELINE_REPOSITORY")
            or os.environ.get("THEROCK_REPOSITORY", ""),
            changed_projects=_parse_comma_list(os.environ.get("CHANGED_PROJECTS", "")),
            external_repo=os.environ.get("EXTERNAL_REPO", ""),
        )
        inputs.validate()
        return inputs


@dataclass(frozen=True)
class GitContext:
    """Git-derived data for the current commit/PR.

    Separated from CIInputs because these require git operations to compute,
    while CIInputs is parsed from the GitHub Actions environment. Tests
    construct GitContext directly without touching git.
    """

    # Resolved commit range used for changed_files.
    diff_head_commit: str | None = None
    diff_base_ref: str | None = None
    diff_base_commit: str | None = None

    # List of relative file paths modified relative to a base ref
    changed_files: list[str] | None = None

    # List of paths of all git submodules in the repo
    submodule_paths: list[str] | None = None

    # Paths changed in the *calling* repository, for external repo runs. Kept
    # separate from changed_files, which for those runs holds just the repo
    # name so stage reuse can treat the repo as a single unit. None means the
    # diff could not be determined.
    external_changed_files: list[str] | None = None

    @staticmethod
    def from_repo(base_ref: str) -> "GitContext":
        """Compute from the actual repo. Only called from main()."""
        print(f"Computing GitContext using base ref {base_ref!r}")
        diff_head_commit = get_git_commit_hash("HEAD")
        diff_base_commit = get_git_commit_hash(base_ref)
        print(f"Diff commit range: {diff_base_commit} -> {diff_head_commit}")
        changed_files = get_git_modified_paths(base_ref)
        submodule_paths = list(get_git_submodule_paths() or [])
        return GitContext(
            changed_files=changed_files,
            submodule_paths=submodule_paths,
            diff_base_ref=base_ref,
            diff_base_commit=diff_base_commit,
            diff_head_commit=diff_head_commit,
        )

    @staticmethod
    def empty() -> "GitContext":
        """Empty context with no git data.

        This should typically be used for schedule/workflow_dispatch events
        where we don't want to diff against a prior commit.
        """
        return GitContext()

    @staticmethod
    def from_external_repo(
        external_repo_name: str,
        external_changed_files: list[str] | None = None,
    ) -> "GitContext":
        """Create context for external repo builds (e.g., rocm-libraries).

        For external repos, we treat the repo name as both a changed file and
        a submodule path so that stage reuse analysis can determine which
        TheRock stages are affected. The calling repo's own diff is carried
        separately, in external_changed_files, and drives skip-CI and test
        depth decisions.

        Note: has_submodule_changes will be True, but _get_current_triggers()
        ignores this for external repos since submodule_bump only applies to
        TheRock itself (when its submodule pointers are updated).
        """
        print(f"External repo detected: {external_repo_name}")
        return GitContext(
            changed_files=[external_repo_name],
            submodule_paths=[external_repo_name],
            external_changed_files=external_changed_files,
        )

    @property
    def has_submodule_changes(self) -> bool | None:
        """Check if any submodules were modified in the changed files.

        Returns:
            True if submodule changes detected, False if no submodule changes,
            None if git context is unavailable (changed_files or submodule_paths missing).
        """
        if self.changed_files is None or self.submodule_paths is None:
            return None
        return bool(set(self.submodule_paths) & set(self.changed_files))

    @property
    def bumped_monorepos(self) -> list[str]:
        """The monorepo submodules this diff bumped, and nothing else.

        Empty when the diff moved anything beyond such bumps: a loose file, or
        a submodule that is not one of the monorepos (amd-llvm), carries no
        attribution to scope by, so the run cannot be read as a bump at all.
        """
        if self.changed_files is None or self.submodule_paths is None:
            return []
        bumped = set(self.changed_files)
        scopeable = set(self.submodule_paths) & set(EXTERNAL_MONOREPO_ROOTS)
        return sorted(bumped) if bumped and bumped <= scopeable else []

    def log(self) -> None:
        """Log git context for CI diagnostics."""
        if self.changed_files is None:
            print("GitContext: no changed files computed")
            return
        print(f"GitContext: {len(self.changed_files)} changed file(s)")
        for path in self.changed_files[:20]:
            print(f"  {path}")
        if len(self.changed_files) > 20:
            print(f"  ... and {len(self.changed_files) - 20} more")


@dataclass(frozen=True)
class TargetSelection:
    """Which GPU families to build/test, per platform.

    Supports fine-grained control over build vs test selection:
    - linux_families/windows_families: families to build (always)
    - build_only_families: families where tests should be skipped even if hardware
      is available (useful for verifying compilation without running tests)
    - test_only_families: families where tests should be force-enabled
      (requires the family to be in the build list)
    """

    linux_families: list[str] = field(default_factory=list)
    windows_families: list[str] = field(default_factory=list)
    # Build-only families: build but skip tests (per-platform)
    linux_build_only_families: list[str] = field(default_factory=list)
    windows_build_only_families: list[str] = field(default_factory=list)
    # Test-only families: force-enable tests (requires family in build list)
    linux_test_only_families: list[str] = field(default_factory=list)
    windows_test_only_families: list[str] = field(default_factory=list)

    def log(self) -> None:
        """Log selected targets for CI diagnostics."""
        print("TargetSelection:")
        print(f"  linux: {self.linux_families}")
        print(f"  windows: {self.windows_families}")
        if self.linux_build_only_families or self.windows_build_only_families:
            print(f"  linux_build_only: {self.linux_build_only_families}")
            print(f"  windows_build_only: {self.windows_build_only_families}")
        if self.linux_test_only_families or self.windows_test_only_families:
            print(f"  linux_test_only: {self.linux_test_only_families}")
            print(f"  windows_test_only: {self.windows_test_only_families}")


# ---------------------------------------------------------------------------
# Job decisions — the CI pipeline as a DAG of job groups
#
# The CI pipeline forms a DAG where each node is a job group:
#
#   build-rocm ──> test-rocm
#              └─> build-rocm-python ──> build-pytorch ──> test-pytorch
#
# Each node gets a JobAction: RUN, PREBUILT, or SKIP.
#   - RUN:      Build from source (or run tests).
#   - PREBUILT: Satisfy consumers with existing outputs instead of running the
#               producer. For example, prior-run artifacts for build-rocm, or
#               published packages for build-rocm-python.
#               Only valid for build job groups (build-rocm, build-rocm-python).
#   - SKIP:     Omit this group, including copying/reusing its outputs.
#               Consumers may have their dependencies satisfied by a different
#               PREBUILT node.
#
# The following examples are aspirational; selection and reuse
# for these cases may not be fully implemented yet.
#
# Example 1: a commit that only changes ROCm python packaging code:
#
#   [PREBUILT] build-rocm          (ROCm itself unchanged, reuse artifacts)
#       │
#       ├──> [SKIP] test-rocm      (ROCm unchanged, no need to re-test)
#       │
#       └──> [RUN] build-rocm-python ──> [RUN] build-pytorch
#              (packaging changed)            │
#                                             └──> [RUN] test-pytorch
#
# Example 2: a commit that only changes PyTorch related code:
#
#   [SKIP] build-rocm              (ROCm itself unaffected, skip entirely)
#       │
#       ├──> [SKIP] test-rocm      (ROCm unaffected, no need to re-test)
#       │
#       └──> [PREBUILT] build-rocm-python ──> [RUN] build-pytorch
#              (use from index)               │
#                                             └──> [RUN] test-pytorch
#
# Subclasses of JobGroupDecision add group-specific details:
#   - BuildRocmDecision: per-stage rebuild/prebuilt granularity
#   - TestRocmDecision: test type (quick/standard/comprehensive/full)
# ---------------------------------------------------------------------------


class JobAction(enum.Enum):
    """Action for a node in the CI job graph or a build stage."""

    RUN = "run"
    PREBUILT = "prebuilt"
    SKIP = "skip"


@dataclass(frozen=True)
class JobGroupDecision:
    """Decision for one node in the CI job graph.

    Nodes may inherit from this base class to add additional options."""

    action: JobAction


@dataclass(frozen=True)
class BuildRocmDecision(JobGroupDecision):
    """Build-rocm job group with per-stage granularity."""

    stage_decisions: dict[str, JobAction] = field(default_factory=dict)
    # Run ID to fetch prebuilt stage artifacts from. Currently passed through
    # from workflow_dispatch input; TODO(#3399): derive automatically from
    # the current commit's parent workflow run.
    baseline_run_id: str = ""
    # Repository to query for baseline runs (for cross-repo artifact reuse).
    # When set (e.g., "ROCm/TheRock"), external repos can copy artifacts from
    # TheRock's baseline runs instead of their own.
    baseline_repository: str = ""
    # Granular artifact-level reuse within stages
    rebuild_artifacts: list[str] = field(default_factory=list)
    reusable_artifacts: list[str] = field(default_factory=list)

    @property
    def prebuilt_stages(self) -> list[str]:
        return [
            name
            for name, action in self.stage_decisions.items()
            if action == JobAction.PREBUILT
        ]

    @property
    def rebuild_stages(self) -> list[str]:
        return [
            name
            for name, action in self.stage_decisions.items()
            if action == JobAction.RUN
        ]

    @property
    def skipped_stages(self) -> list[str]:
        """Stages that are neither built nor fetched from a baseline run."""
        return [
            name
            for name, action in self.stage_decisions.items()
            if action == JobAction.SKIP
        ]


@dataclass(frozen=True)
class TestRocmDecision(JobGroupDecision):
    """Test-rocm job group with test filtering details.

    test_type levels (from least to most testing):
    - "quick"         — default for PRs and push
    - "standard"      — via test_filter:standard PR label
    - "comprehensive" — schedule/nightly
    - "full"          — submodule changes, test:* labels, or test_filter:full
    """

    test_type: str = "quick"
    test_type_reason: str = "default"
    # TODO: Consolidate test_type, test labels, and run_functional_tests
    # (from the single-arch pipeline) into a per-platform test config object
    # (e.g. linux_test_config JSON) instead of separate top-level outputs.


@dataclass(frozen=True)
class JobDecisions:
    """Decisions for the entire CI job graph.

    Each field corresponds to a node in the job DAG. The field types show
    which groups have extra decision logic beyond run/skip/prebuilt.
    """

    build_rocm: BuildRocmDecision
    test_rocm: TestRocmDecision
    build_rocm_python: JobGroupDecision
    build_pytorch: JobGroupDecision
    test_pytorch: JobGroupDecision
    build_jax: JobGroupDecision
    # Automatic stage-reuse analysis, carried so its report can be appended to
    # the step summary after the main CI summary.
    auto_stage_reuse: AutoStageReuse | None = None

    def log(self) -> None:
        """Log job decisions for CI diagnostics."""
        print("JobDecisions:")
        print(
            f"  test_type: {self.test_rocm.test_type} "
            f"({self.test_rocm.test_type_reason})"
        )
        print(f"  build_rocm: {self.build_rocm.action.value}")
        print(f"  test_rocm: {self.test_rocm.action.value}")
        print(f"  build_rocm_python: {self.build_rocm_python.action.value}")
        print(f"  build_pytorch: {self.build_pytorch.action.value}")
        print(f"  test_pytorch: {self.test_pytorch.action.value}")
        print(f"  build_jax: {self.build_jax.action.value}")


@dataclass(frozen=True)
class BuildConfig:
    """Build configuration for one platform.

    Produced by expand_matrices, one per platform. Contains per-family info
    for downstream per-architecture job expansion and variant metadata.
    """

    per_family_info: list[dict]  # Per-family metadata for test/artifact jobs
    dist_amdgpu_families: str  # Semicolon-separated
    artifact_group: str
    build_variant_label: str
    build_variant_suffix: str
    build_variant_cmake_preset: str
    build_rocm: bool
    build_native_linux: bool
    build_native_windows: bool
    build_python_packages: bool
    build_pytorch: bool
    build_jax: bool
    # ROCm Python packages used by Python framework builds: use --find-links
    # for packages built by this run, or --index-url for published packages when
    # skipping package builds in this workflow run.
    # Both URLs are empty when Python builds are all disabled.
    rocm_package_find_links_url: str = ""
    rocm_package_index_url: str = ""
    # Selected during CI setup and pinned for framework builds and tests.
    framework_rocm_version: str = ""
    test_python_packages_matrix: list[dict[str, str]] = field(default_factory=list)
    pytorch_build_matrix: list[dict[str, str]] = field(default_factory=list)
    jax_build_matrix: list[dict[str, str]] = field(default_factory=list)
    # Build runner labels for this platform/variant combination
    build_runs_on_large: str = ""
    build_runs_on_small: str = ""
    build_runs_on_medium: str = ""
    build_runs_on_native_package: str = ""
    # Release tarballs use a Linux container, including for Windows artifacts.
    build_runs_on_tarballs: str = ""
    # Prebuilt stage configuration — set by configure() from JobDecisions.
    prebuilt_stages: list[str] = field(default_factory=list)
    # Stages excluded from the build graph entirely (no build, no artifact copy).
    skip_stages: list[str] = field(default_factory=list)
    baseline_run_id: str = ""
    baseline_repository: str = ""  # For cross-repo artifact reuse
    # Granular artifact-level reuse within stages, from baseline_run_id
    rebuild_artifacts: list[str] = field(default_factory=list)
    reusable_artifacts: list[str] = field(default_factory=list)
    # Fingerprint-based artifact cache (ci:artifact-cache), still in
    # development: reuses matching artifacts from any run in its index.
    artifact_cache: bool = False
    # Cross-platform pair, populated identically in linux and windows configs.
    linux_amdgpu_families: str = ""  # Semicolon-separated
    windows_amdgpu_families: str = ""  # Semicolon-separated
    # Families whose Linux build is also tested on WSL (ci:run-wsl). Same shape
    # as per_family_info, with the WSL runner as test-runs-on.
    wsl_per_family_info: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["prebuilt_stages"] = ",".join(self.prebuilt_stages)
        d["rebuild_artifacts"] = ",".join(self.rebuild_artifacts)
        d["reusable_artifacts"] = ",".join(self.reusable_artifacts)
        d["skip_stages"] = ",".join(self.skip_stages)
        return d


@dataclass(frozen=True)
class BuildConfigs:
    """Build configurations for both platforms, produced by expand_build_configs."""

    linux: BuildConfig | None = None
    windows: BuildConfig | None = None

    def _log_platform(self, name: str, config: BuildConfig | None) -> None:
        if config is None:
            print(f"  {name}: skipped")
        else:
            print(
                f"  {name}: {config.artifact_group} "
                f"families={config.dist_amdgpu_families}"
            )

    def log(self) -> None:
        """Log build configs for CI diagnostics."""
        print("BuildConfigs:")
        self._log_platform("linux", self.linux)
        self._log_platform("windows", self.windows)


@dataclass(frozen=True)
class CIOutputs:
    """All outputs from the CI configuration pipeline."""

    is_ci_enabled: bool = True
    builds: BuildConfigs = field(default_factory=BuildConfigs)
    jobs: JobDecisions | None = None
    # Test labels for downstream workflows. Merged from workflow_dispatch inputs
    # and PR test:* labels.
    linux_test_labels: list[str] = field(default_factory=list)
    windows_test_labels: list[str] = field(default_factory=list)
    # Project paths this run is scoped to, for external repo runs. Empty means
    # downstream test selection covers every project.
    # TODO: this should not be limited to external repo runs. Per RFC0013, a
    # submodule-bump PR in TheRock that only moves rocm-libraries should scope
    # to the projects that submodule contributes, ideally to the individual
    # subprojects the bump touches rather than the whole repository.
    changed_projects: list[str] = field(default_factory=list)
    # Non-empty when the workflow's summary job must fail even though every job
    # passed or was skipped. Read by workflow_summary.py.
    summary_failure_reason: str = ""

    @staticmethod
    def skipped() -> "CIOutputs":
        """Produce empty outputs when CI is skipped."""
        return CIOutputs(is_ci_enabled=False)

    @staticmethod
    def skipped_for_draft() -> "CIOutputs":
        """Produce empty outputs that fail the summary for a draft skip."""
        return CIOutputs(
            is_ci_enabled=False, summary_failure_reason=DRAFT_SKIP_SUMMARY_FAILURE
        )


# ---------------------------------------------------------------------------
# Step 2: Check Skip CI
# ---------------------------------------------------------------------------


def load_external_repo_skip_patterns(ci_inputs: CIInputs) -> list[str] | None:
    """Skip-CI patterns from the calling repo's TOML config, if any.

    Resolved once per run and shared by skip-CI evaluation, test-depth selection
    and project scoping, all of which must agree on which paths are docs-only
    noise.
    """
    if not ci_inputs.external_repo:
        return None
    skip_ci_config = parse_external_repo(ci_inputs.external_repo).skip_ci_config
    if not skip_ci_config:
        return None
    return load_skip_ci_patterns_for_external_repo(skip_ci_config)


def resolve_repo_projects(ci_inputs: CIInputs) -> list[str]:
    """Every subproject the calling repository contains.

    The upper bound on what one of its runs can change, so it stands in for
    changed_projects wherever a run could not be narrowed. setup_multi_arch.yml
    sparse-checks out the caller's .github directory, which carries this subtree
    registry alongside the skip-CI config.

    TODO(#7782): stop reading this registry, and delete the repo config files
    from the component repositories. The build system already knows which paths
    belong to which subprojects and which artifacts those subprojects feed, so
    this second source of truth only adds a way for the two to disagree.
    """
    if not ci_inputs.external_repo:
        return []
    return sorted(
        subtree_prefixes(
            load_repos_config(Path(EXTERNAL_REPO_CONFIG_DIR) / REPOS_CONFIG_PATH)
        )
    )


def resolve_monorepo_scope(ci_inputs: CIInputs, git_context: GitContext) -> list[str]:
    """The monorepos this run could have changed. Empty means *unknown*.

    A run is confined to a monorepo for one of two reasons, and neither is a
    property of its diff:

      * an external repo run belongs to its calling repository, whatever that
        run's diff touches and even when there is no diff at all, as on a
        schedule;
      * a TheRock run that only bumps monorepo submodules is confined to the
        ones it bumped.

    Coarse, but sound, and far tighter than "every project": rocm-systems is
    upstream of rocm-libraries, so a rocm-libraries-only run cannot reach a
    single rocm-systems component. determine_rocm_test_dependencies.py proves
    that from the consumer graph rather than hardcoding it.
    """
    if ci_inputs.external_repo:
        repo = parse_external_repo(ci_inputs.external_repo).repo_name
        return [repo] if repo in EXTERNAL_MONOREPO_ROOTS else []
    return git_context.bumped_monorepos


def resolve_changed_projects(
    ci_inputs: CIInputs,
    git_context: GitContext,
    external_skip_patterns: list[str] | None,
    repo_projects: list[str],
) -> list[str]:
    """Project scope for this run, derived from the calling repo's diff.

    Deciding breadth here keeps it on the same diff and the same skip-CI
    patterns that depth selection reads, both already resolved for this run. An
    explicitly supplied changed_projects input still wins, so a caller can pin
    the scope. This is the sole owner of that precedence: callers pass their
    input in and read the output back rather than choosing between the two.

    Falling back to the monorepo the run belongs to matters as much as the
    project scope itself. Project scope goes empty whenever the diff cannot be
    attributed -- a caller-workflow edit, test-selection plumbing, a scheduled
    run with no diff at all -- and empty otherwise means "test every project",
    including every component of a monorepo this run provably cannot affect.
    """
    if ci_inputs.changed_projects:
        return ci_inputs.changed_projects

    if ci_inputs.external_repo:
        scoped = determine_changed_projects(
            git_context.external_changed_files,
            set(repo_projects),
            external_skip_patterns,
        )
        if scoped:
            return scoped

    return resolve_monorepo_scope(ci_inputs, git_context)


def should_skip_ci(
    ci_inputs: CIInputs,
    git_context: GitContext,
    external_skip_patterns: list[str] | None = None,
) -> bool:
    """Determine whether CI should be skipped entirely.

    Returns True for:
    - 'ci:skip' PR label
    - Pull requests missing the workflow's opt-in label, or carrying its
      opt-out label (pull_request_opt_in_label / pull_request_opt_out_label)
    - ASAN builds on PRs without ci:asan or ci:host-asan labels
    - Only skippable files changed (docs, .md, etc.)
    - No files changed

    Does not check the draft state: configure() checks it afterwards, so a
    draft skip is only reported for a pull request that would otherwise run.

    For external repo builds, path filtering uses changed_files and
    skip_ci_patterns from the external_repo JSON (both must be provided).
    Schedule and workflow_dispatch runs always run CI.
    """
    # 1. Common skip behavior
    if "ci:skip" in ci_inputs.pr_labels:
        print("  Skipping: 'ci:skip' PR label")
        return True

    # 1b. Per-workflow label policy (pull_request events only). Checked before
    #     the path filters so a label skip never needs the changed-file lookup.
    #     The opt-out label wins when the PR has both labels.
    if ci_inputs.is_pull_request:
        opt_in = ci_inputs.pull_request_opt_in_label
        if opt_in and opt_in not in ci_inputs.pr_labels:
            print(f"  Skipping: pull request lacks the opt-in label '{opt_in}'")
            return True
        opt_out = ci_inputs.pull_request_opt_out_label
        if opt_out and opt_out in ci_inputs.pr_labels:
            print(f"  Skipping: pull request has the opt-out label '{opt_out}'")
            return True

    # 1c. ASAN skip, also a label check, so it too comes before the path filters.
    has_asan_label = (
        "ci:asan" in ci_inputs.pr_labels or "ci:host-asan" in ci_inputs.pr_labels
    )
    if (
        ci_inputs.is_pull_request
        and ci_inputs.build_variant == "asan"
        and not has_asan_label
    ):
        print(
            "  Skipping: ASAN PR without enabling label (add 'ci:asan' or 'ci:host-asan' to enable)"
        )
        return True

    # 2. Path filter skipping - check before printing "Running: ASAN CI
    #    triggered by PR label" so we don't print it when CI will be skipped.

    # 2a. External repo builds: evaluate the calling repo's diff (fetched once
    # in main()) against the skip patterns from its TOML config. This allows
    # external repos to skip TheRock CI when only docs/metadata files changed.
    if ci_inputs.external_repo:
        repo_name = parse_external_repo(ci_inputs.external_repo).repo_name
        if external_skip_patterns is None:
            external_skip_patterns = load_external_repo_skip_patterns(ci_inputs)

        # Evaluate skip logic
        if not is_ci_run_required(
            git_context.external_changed_files, external_skip_patterns, repo_name
        ):
            print("  External repo build: CI can be skipped")
            return True

    # 2b. Local repo (TheRock): check changed files against built-in skip patterns.
    if not ci_inputs.external_repo and git_context.changed_files is not None:
        print(f"  Checking {len(git_context.changed_files)} changed file(s)...")
        if not is_ci_run_required(git_context.changed_files):
            print("  TheRock: CI can be skipped")
            return True

    if has_asan_label and ci_inputs.build_variant == "asan":
        print("  Running: ASAN CI triggered by PR label")

    return False


# ---------------------------------------------------------------------------
# Step 3: Select Targets
# ---------------------------------------------------------------------------


def _validate_family_names(
    names: list[str],
    known: dict[str, dict],
) -> None:
    """Raise ValueError if any family name is not in the known matrix."""
    unknown = [name for name in names if name not in known]
    if unknown:
        raise ValueError(
            f"Unknown GPU families: {unknown}. "
            f"Known families: {sorted(known.keys())}"
        )


def _filter_families_by_platform(
    family_names: list[str],
    platform: str,
    all_families: dict[str, dict],
) -> list[str]:
    """Return only the family names that have an entry for the given platform."""
    return [
        name
        for name in family_names
        if name in all_families and platform in all_families[name]
    ]


def _apply_arch_labels(
    ci_inputs: CIInputs,
    all_families: dict,
    linux_names: list[str],
    windows_names: list[str],
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Apply PR arch labels (ci:gfx*, ci:build:gfx*, ci:test:gfx*) to family lists.

    Labels are classified into batches and applied in priority order so that
    behavior is deterministic regardless of label iteration order:

      0. ci:exactly — drops the default families so only labeled families run
      1. ci:run-all-archs — overrides both platform lists to all families
      2. ci:gfx* — adds family to builds AND tests (bypasses trigger gating)
      3. ci:build:gfx* — adds family to builds only
      4. ci:test:gfx* — adds family to tests only (requires build label)

    Mutates linux_names/windows_names in place and returns the build_only /
    test_only lists.
    """
    linux_build_only: list[str] = []
    windows_build_only: list[str] = []
    linux_test_only: list[str] = []
    windows_test_only: list[str] = []

    # Arch labels come from the PR payload or the workflow_dispatch pr_labels
    # input; push/schedule have no labels to apply.
    if not (ci_inputs.is_pull_request or ci_inputs.is_workflow_dispatch):
        return linux_build_only, windows_build_only, linux_test_only, windows_test_only

    # Classify labels into batches first, then apply in priority order.
    has_run_all = False
    gfx_targets: list[tuple[str, str]] = []  # (label, normalized_target)
    build_targets: list[tuple[str, str]] = []
    test_targets: list[tuple[str, str]] = []

    for label in ci_inputs.pr_labels:
        if label == "ci:run-all-archs":
            has_run_all = True
        elif label.lower().startswith("ci:build:gfx"):
            target = label.lower().removeprefix("ci:build:").split("-")[0]
            build_targets.append((label, target))
        elif label.lower().startswith("ci:test:gfx"):
            target = label.lower().removeprefix("ci:test:").split("-")[0]
            test_targets.append((label, target))
        elif label.lower().startswith("ci:gfx"):
            # Trim suffixes: ci:gfx94X-dcgpu -> gfx94x
            target = label.lower().removeprefix("ci:").split("-")[0]
            gfx_targets.append((label, target))

    # 0. ci:exactly drops the default families so the labels below are the only
    # thing that selects families. CIInputs.validate() guarantees at least one
    # such label is present.
    if ci_inputs.contains_ci_exactly_label:
        linux_names.clear()
        windows_names.clear()
        print(f"  Label '{EXACTLY_LABEL}' -> dropping default families")

    # 1. ci:run-all-archs overrides to all families.
    if has_run_all:
        linux_names[:] = list(all_families.keys())
        windows_names[:] = list(all_families.keys())
        print("  Label 'ci:run-all-archs' -> all families")

    # 2. ci:gfx* — build AND test, bypassing trigger-based test gating.
    for label, target in gfx_targets:
        linux_names.append(target)
        windows_names.append(target)
        linux_test_only.append(target)
        windows_test_only.append(target)
        print(f"  Label '{label}' -> adding target {target} (build + test)")

    # 3. ci:build:gfx* — build only.
    for label, target in build_targets:
        linux_names.append(target)
        windows_names.append(target)
        linux_build_only.append(target)
        windows_build_only.append(target)
        print(f"  Label '{label}' -> adding build-only target {target}")

    # 4. ci:test:gfx* — test only (validated later to require a build label).
    for label, target in test_targets:
        linux_test_only.append(target)
        windows_test_only.append(target)
        print(f"  Label '{label}' -> adding test-only target {target}")

    return linux_build_only, windows_build_only, linux_test_only, windows_test_only


def _apply_platform_labels(
    ci_inputs: CIInputs,
    linux_names: list[str],
    windows_names: list[str],
    linux_build_only: list[str],
    windows_build_only: list[str],
    linux_test_only: list[str],
    windows_test_only: list[str],
) -> tuple[list[str], list[str], list[str], list[str], list[str], list[str]]:
    """Apply ci:platform:* labels, clearing all lists for excluded platforms."""
    has_platform_linux = "ci:platform:linux" in ci_inputs.pr_labels
    has_platform_windows = "ci:platform:windows" in ci_inputs.pr_labels
    if has_platform_linux or has_platform_windows:
        if has_platform_linux:
            print("  Label 'ci:platform:linux' -> including Linux builds/tests")
        else:
            linux_names = []
            linux_build_only = []
            linux_test_only = []
        if has_platform_windows:
            print("  Label 'ci:platform:windows' -> including Windows builds/tests")
        else:
            windows_names = []
            windows_build_only = []
            windows_test_only = []
    return (
        linux_names,
        windows_names,
        linux_build_only,
        windows_build_only,
        linux_test_only,
        windows_test_only,
    )


def select_targets(ci_inputs: CIInputs) -> TargetSelection:
    """Determine GPU families per platform based on trigger type and inputs.

    Trigger types run progressively larger sets of builds and tests:

    - pull_request: Smallest default set (presubmit families). Designed for
      fast feedback on proposed changes. PR labels can opt in to additional
      families (ci:gfx* labels) or the full set (ci:run-all-archs).
    - push: Broader coverage (presubmit + postsubmit families). Runs on
      code that has landed, so we want more thorough validation than PRs
      without paying the full nightly cost.
    - schedule: Full coverage (all families including nightly-only). Catches
      regressions on targets that are too slow or expensive for every push.
    - workflow_dispatch: Full manual control. Per-platform family inputs are
      taken directly from the workflow inputs, giving the caller the ability
      to either replicate what CI does on PRs/push or build/test a narrow
      set of targets for investigation.
    - pull requests and pushes with explicit per-platform family inputs: The
      caller-supplied families take precedence over trigger defaults. PR labels
      can still extend this caller-selected set.

    Returns per-platform family lists, filtered to only include families
    that have a platform entry in amdgpu_family_matrix.py.
    """
    # All families for validation and "all" keyword expansion.
    # Empty trigger list returns all families (workflow_dispatch/schedule case).
    all_families = get_all_families_for_trigger_types([])
    # Default families excludes explicit_only targets (used for "all" keyword)
    default_family_names = list(all_families)
    # For workflow_dispatch, also include explicit_only families for lookup
    if ci_inputs.is_workflow_dispatch:
        all_families.update(get_all_families_for_trigger_types(["explicit_only"]))

    # Select family names per platform based on trigger type.
    # Ordered from most-specific (workflow_dispatch) to broadest (schedule).
    if ci_inputs.is_workflow_dispatch:
        # Manual trigger: all families are implicitly allowed.
        # Caller specifies exact families per platform.
        # "all" = all known families. "none" or empty = skip platform.
        linux_names = list(ci_inputs.linux_amdgpu_families)
        windows_names = list(ci_inputs.windows_amdgpu_families)
        if linux_names == ["all"]:
            linux_names = default_family_names
            print("  linux_amdgpu_families='all' -> all Linux families")
        elif linux_names == ["none"]:
            linux_names = []
        if windows_names == ["all"]:
            windows_names = default_family_names
            print("  windows_amdgpu_families='all' -> all Windows families")
        elif windows_names == ["none"]:
            windows_names = []
    elif (ci_inputs.is_pull_request or ci_inputs.is_push) and (
        ci_inputs.linux_amdgpu_families or ci_inputs.windows_amdgpu_families
    ):
        # Callers can define their intended build coverage through the reusable
        # workflow inputs. When either platform is explicit, an empty input for
        # the other platform skips it; trigger defaults apply only when both
        # inputs are empty.
        linux_names = list(ci_inputs.linux_amdgpu_families)
        windows_names = list(ci_inputs.windows_amdgpu_families)
        if linux_names == ["all"]:
            linux_names = default_family_names
            print("  linux_amdgpu_families='all' -> all Linux families")
        elif linux_names == ["none"]:
            linux_names = []
        if windows_names == ["all"]:
            windows_names = default_family_names
            print("  windows_amdgpu_families='all' -> all Windows families")
        elif windows_names == ["none"]:
            windows_names = []
        print("  Using caller-supplied GPU families")
    elif ci_inputs.is_pull_request:
        # Smallest default set for fast PR feedback. PR labels can extend
        # the set below (ci:gfx* for individual families, ci:run-all-archs
        # for everything).
        defaults = list(get_all_families_for_trigger_types(["presubmit"]).keys())
        linux_names = list(defaults)
        windows_names = list(defaults)
    elif ci_inputs.is_push:
        # Broader than PR: presubmit + postsubmit. Code has landed, so
        # we validate on more targets (e.g. gfx950) without paying full
        # nightly cost.
        defaults = list(
            get_all_families_for_trigger_types(["presubmit", "postsubmit"]).keys()
        )
        linux_names = list(defaults)
        windows_names = list(defaults)
    elif ci_inputs.is_schedule:
        # Schedule trigger: all families implicitly allowed (like workflow_dispatch).
        # Use explicit inputs if provided, else all families.
        # "all" or empty = all known families. "none" = skip platform.
        linux_names = list(ci_inputs.linux_amdgpu_families)
        windows_names = list(ci_inputs.windows_amdgpu_families)
        if linux_names == ["all"]:
            linux_names = list(all_families.keys())
            print("  linux_amdgpu_families='all' -> all Linux families")
        elif not linux_names:
            linux_names = list(all_families.keys())
        elif linux_names == ["none"]:
            linux_names = []

        if windows_names == ["all"]:
            windows_names = list(all_families.keys())
            print("  windows_amdgpu_families='all' -> all Windows families")
        elif not windows_names:
            windows_names = list(all_families.keys())
        elif windows_names == ["none"]:
            windows_names = []
    else:
        raise ValueError(f"Unsupported event type: {ci_inputs.event_name!r}")

    # Apply PR label overrides to the trigger-selected family lists.
    # Labels are processed in priority order (not iteration order) to ensure
    # deterministic behavior regardless of label ordering on the PR.
    linux_build_only, windows_build_only, linux_test_only, windows_test_only = (
        _apply_arch_labels(
            ci_inputs,
            all_families,
            linux_names,
            windows_names,
        )
    )

    # Platform-specific labels: if any ci:platform:* label is set, clear all
    # lists for platforms NOT requested. This includes families, build_only,
    # and test_only lists to prevent validation errors and stale data.
    (
        linux_names,
        windows_names,
        linux_build_only,
        windows_build_only,
        linux_test_only,
        windows_test_only,
    ) = _apply_platform_labels(
        ci_inputs,
        linux_names,
        windows_names,
        linux_build_only,
        windows_build_only,
        linux_test_only,
        windows_test_only,
    )

    # De-dup, validate, then filter by platform availability.
    linux_names = list(dict.fromkeys(linux_names))
    windows_names = list(dict.fromkeys(windows_names))
    linux_build_only = list(dict.fromkeys(linux_build_only))
    windows_build_only = list(dict.fromkeys(windows_build_only))
    linux_test_only = list(dict.fromkeys(linux_test_only))
    windows_test_only = list(dict.fromkeys(windows_test_only))

    _validate_family_names(linux_names, all_families)
    _validate_family_names(windows_names, all_families)
    _validate_family_names(ci_inputs.linux_test_amdgpu_families, all_families)
    _validate_family_names(ci_inputs.windows_test_amdgpu_families, all_families)

    # Validate that test-only families have corresponding build labels.
    # Tests depend on build artifacts, so ci:test:gfx* requires ci:gfx* or ci:build:gfx*.
    for target in linux_test_only:
        if target not in linux_names and target not in linux_build_only:
            raise ValueError(
                f"ci:test:{target} label requires a corresponding build label "
                f"(ci:{target} or ci:build:{target}). Tests depend on build artifacts."
            )
    for target in windows_test_only:
        if target not in windows_names and target not in windows_build_only:
            raise ValueError(
                f"ci:test:{target} label requires a corresponding build label "
                f"(ci:{target} or ci:build:{target}). Tests depend on build artifacts."
            )
    # Likewise, *_test_amdgpu_families can only list families that are built.
    for platform, test_families, names in (
        ("linux", ci_inputs.linux_test_amdgpu_families, linux_names),
        ("windows", ci_inputs.windows_test_amdgpu_families, windows_names),
    ):
        missing = [f for f in test_families if f not in names]
        if missing:
            raise ValueError(
                f"{platform}_test_amdgpu_families lists families that are not "
                f"built on {platform}: {missing}. Tests depend on build artifacts."
            )

    # TODO: For workflow_dispatch, a family requested for a specific platform
    # but not available there (e.g. gfx94x on windows) is silently dropped.
    # Consider validating per-platform and reporting the mismatch.
    # We could also filter per-platform in get_all_families_for_trigger_types.
    linux_names = _filter_families_by_platform(linux_names, "linux", all_families)
    windows_names = _filter_families_by_platform(windows_names, "windows", all_families)
    linux_build_only = _filter_families_by_platform(
        linux_build_only, "linux", all_families
    )
    windows_build_only = _filter_families_by_platform(
        windows_build_only, "windows", all_families
    )
    linux_test_only = _filter_families_by_platform(
        linux_test_only, "linux", all_families
    )
    windows_test_only = _filter_families_by_platform(
        windows_test_only, "windows", all_families
    )

    # The labels survived validation but the platform filters above emptied the
    # selection, e.g. ci:exactly + ci:gfx94x + ci:platform:windows (gfx94x has
    # no Windows entry). Fail instead of reporting a green run that built
    # nothing.
    if ci_inputs.contains_ci_exactly_label and not linux_names and not windows_names:
        raise ValueError(
            f"{EXACTLY_LABEL} selected no architectures to build. The labeled "
            f"families are not available on the platforms left after applying "
            f"ci:platform:* labels."
        )

    return TargetSelection(
        linux_families=linux_names,
        windows_families=windows_names,
        linux_build_only_families=linux_build_only,
        windows_build_only_families=windows_build_only,
        linux_test_only_families=linux_test_only,
        windows_test_only_families=windows_test_only,
    )


# ---------------------------------------------------------------------------
# Step 4: Decide Jobs
# ---------------------------------------------------------------------------


_VALID_TEST_FILTER_TYPES = {"quick", "standard", "comprehensive", "full"}


def _determine_test_type(
    ci_inputs: CIInputs,
    git_context: GitContext,
    external_skip_patterns: list[str] | None = None,
) -> tuple[str, str]:
    """Determine test_type and reason based on trigger, labels, and changed files.

    This code implements the policies from docs/development/test_filtering.md
    and docs/development/ci_behavior_manipulation.md:

    * Available filter types: ["quick", "standard", "comprehensive", "full"]
    * Workflow runs choose a filter type automatically but PRs can override
      with labels like `test_filter:comprehensive`

    Returns (test_type, reason).
    """

    # Check in priority order - highest priority returns early.

    # Priority 1: test_filter: label is an explicit manual override.
    # This is the escape hatch: run comprehensive on a PR before merge,
    # or downgrade to quick if you know the change is safe.
    # Check both PR labels and workflow_dispatch test labels.
    all_labels = (
        ci_inputs.pr_labels
        + ci_inputs.linux_test_labels
        + ci_inputs.windows_test_labels
    )
    for label in all_labels:
        if not label.startswith("test_filter:"):
            continue
        filter_type = label.split(":")[1]
        if filter_type not in _VALID_TEST_FILTER_TYPES:
            raise ValueError(
                f"Unrecognized test_filter value: {filter_type!r}. "
                f"Valid values: {sorted(_VALID_TEST_FILTER_TYPES)}"
            )
        return filter_type, f"test_filter label: {label}"

    # Priority 2: release builds run deeper test suites than regular CI.
    # * 'nightly' and 'nightly-bkc' get comprehensive (deeper than standard,
    #   on a daily cadence)
    # * 'prerelease' gets full (exhaustive pre-release validation)
    # * 'dev' falls through to later priorities so changes can be tested quickly
    if ci_inputs.release_type in ("nightly", "nightly-bkc"):
        return "comprehensive", "release build (nightly)"
    if ci_inputs.release_type == "prerelease":
        return "full", "release build (prerelease)"

    # Priority 3: schedule runs the full nightly suite — comprehensive
    # coverage on a cadence, catching regressions that quick tests miss.
    if ci_inputs.is_schedule:
        return "comprehensive", "scheduled run"

    # Priority 4: an external repo diff confined to TheRock CI plumbing (the
    # workflow calling TheRock, project discovery scripts, shared CTest logic)
    # builds no new library code, so it runs at quick depth, mirroring
    # TheRock's own CI-workflow changes.
    #
    # Confined is the operative word. A diff that edits CI plumbing *and*
    # library source is not eligible: it falls through to Priority 5 and keeps
    # "standard" depth, because the source change still needs real testing.
    # determine_changed_projects() reads the same diff and narrows such a run to
    # the projects that source belongs to, so the two decisions compose into
    # "every project, quick" or "the changed projects, standard" -- never the
    # prohibitive "every project, standard".
    #
    # This check must precede the submodule check below because
    # from_external_repo() synthesizes changed_files=[repo_name] and
    # submodule_paths=[repo_name] so that stage reuse can treat the repo as a
    # single unit.  That synthesis makes has_submodule_changes True for *every*
    # external repo run, so without this early return a CI-plumbing-only change
    # would incorrectly fall through to Priority 5 and get "standard" depth.
    if is_external_repo_ci_only_change(
        git_context.external_changed_files, external_skip_patterns
    ):
        return "quick", "external repo change confined to TheRock CI plumbing"

    # Priority 5: a submodule change means actual library code changed
    # (e.g. rocBLAS, MIOpen). These need standard testing since the change
    # could affect any downstream consumer.
    if git_context.has_submodule_changes is True:
        matching = set(git_context.submodule_paths) & set(git_context.changed_files)
        return "standard", f"submodule(s) changed: {sorted(matching)}"

    # Default: quick tests for fast CI feedback.
    return "quick", "default"


def _should_use_published_rocm_for_changes(
    ci_inputs: CIInputs, affected_jobs: set[str]
) -> bool:
    """Decide whether path selection can use published ROCm dependencies.

    Explicit ci:skip-rocm requests are handled separately by decide_jobs().
    """
    if ci_inputs.build_variant != "release":
        print(
            f"[JOB-SELECTION] Keeping the full ROCm graph: published packages do not yet cover "
            f"build variant '{ci_inputs.build_variant}'"
        )
        return False

    if ci_inputs.build_stages or ci_inputs.prebuilt_stages or ci_inputs.baseline_run_id:
        print(
            "[JOB-SELECTION] Keeping the full ROCm graph to honor explicit stage build/reuse "
            "requests: "
            f"build_stages={ci_inputs.build_stages!r}, "
            f"prebuilt_stages={ci_inputs.prebuilt_stages!r}, "
            f"baseline_run_id={ci_inputs.baseline_run_id!r}"
        )
        return False

    if {
        "ci:build-python-packages",
        "ci:build-native-linux",
        "ci:build-native-windows",
    }.intersection(ci_inputs.pr_labels):
        print(
            "[JOB-SELECTION] Keeping the full ROCm graph: published packages cannot replace "
            "explicitly requested packaging jobs"
        )
        return False

    # ROCm build/test/packaging jobs always need ROCm artifacts and can't use
    # published packages.
    needs_rocm_artifacts = any(
        job in affected_jobs
        for job in ("rocm", "rocm_python", "rocm_native_linux", "rocm_native_windows")
    )
    return not needs_rocm_artifacts


def decide_jobs(
    ci_inputs: CIInputs,
    git_context: GitContext,
    targets: TargetSelection,
    external_skip_patterns: list[str] | None = None,
    changed_projects: list[str] | None = None,
    repo_projects: list[str] | None = None,
) -> JobDecisions:
    """Determine which job groups to run, skip, or satisfy with prebuilt files.
    ``targets`` (the per-platform family selection from ``select_targets()``)
    scopes automatic stage reuse to the platforms and families actually being
    built, so a stage is only reused when its artifacts exist for every one of
    those platforms.
    ``changed_projects`` is the resolved project scope from
    ``resolve_changed_projects()``, and ``repo_projects`` the calling repo's
    full subproject registry that stands in for it when it is empty.
    """

    pr_labels = ci_inputs.pr_labels
    build_pytorch_action = JobAction.RUN if ci_inputs.build_pytorch else JobAction.SKIP
    build_jax_action = JobAction.RUN if ci_inputs.build_jax else JobAction.SKIP

    # Determine which jobs are directly affected by the changed files.
    # Examples:
    #   * {"rocm"}               for infra or ROCm component changes
    #   * {"pytorch"} or {"jax"} for framework-only changes
    #   * {"pytorch", "rocm"}    for mixed framework/infra changes
    #   * {"rocm_python"}        for Python packaging changes
    # An unavailable diff includes all groups and "no CI-relevant changes"
    # produces an empty set.
    if ci_inputs.external_repo:
        affected_jobs = {"rocm"}
    else:
        affected_jobs = get_jobs_for_changes(git_context.changed_files)
    print(
        f"[JOB-SELECTION] Affected job groups: {', '.join(sorted(affected_jobs)) or '(none)'}"
    )

    use_published_rocm_for_changes = _should_use_published_rocm_for_changes(
        ci_inputs, affected_jobs
    )

    if use_published_rocm_for_changes:
        if "pytorch" not in affected_jobs:
            build_pytorch_action = JobAction.SKIP
        if "jax" not in affected_jobs:
            build_jax_action = JobAction.SKIP

    # Explicit labels override the inputs and implicit path selection.
    # ci:test-pytorch implies the build: the tests install this run's wheels.
    if "ci:build-pytorch" in pr_labels or TEST_PYTORCH_LABEL in pr_labels:
        build_pytorch_action = JobAction.RUN
    elif "ci:skip-pytorch" in pr_labels:
        build_pytorch_action = JobAction.SKIP
    if "ci:build-jax" in pr_labels:
        build_jax_action = JobAction.RUN
    elif "ci:skip-jax" in pr_labels:
        build_jax_action = JobAction.SKIP

    # Changes to external-builds/pytorch test themselves. For everything else
    # the tests are opt-in, since they cost a GPU runner on top of the build.
    # Either way there must be wheels to test, so ci:skip-pytorch still wins.
    test_pytorch_action = (
        JobAction.RUN
        if build_pytorch_action == JobAction.RUN
        and (TEST_PYTORCH_LABEL in pr_labels or "pytorch" in affected_jobs)
        else JobAction.SKIP
    )

    if use_published_rocm_for_changes or "ci:skip-rocm" in pr_labels:
        if ci_inputs.build_variant != "release":
            raise ValueError(
                "ci:skip-rocm requires build_variant='release'; nightly ROCm "
                "packages are not published for other variants"
            )
        # Published packages satisfy the framework dependency. No ROCm stages
        # are built or copied, and there is no need to look up baseline runs.
        return JobDecisions(
            build_rocm=BuildRocmDecision(action=JobAction.SKIP),
            test_rocm=TestRocmDecision(action=JobAction.SKIP),
            build_rocm_python=JobGroupDecision(action=JobAction.PREBUILT),
            build_pytorch=JobGroupDecision(action=build_pytorch_action),
            test_pytorch=JobGroupDecision(action=test_pytorch_action),
            build_jax=JobGroupDecision(action=build_jax_action),
        )

    if ci_inputs.build_variant == "windows-driver":
        # Driver binaries use different build settings from standard stage
        # artifacts. Always rebuild them and leave distribution jobs off.
        print("  Windows driver build: compiler-runtime only, without stage reuse")
        return JobDecisions(
            build_rocm=BuildRocmDecision(
                action=JobAction.RUN,
                stage_decisions={
                    stage: (
                        JobAction.RUN if stage == "compiler-runtime" else JobAction.SKIP
                    )
                    for stage in _get_all_build_stages()
                },
            ),
            test_rocm=TestRocmDecision(
                action=JobAction.SKIP,
                test_type_reason="Windows driver artifacts are validated by the build",
            ),
            build_rocm_python=JobGroupDecision(action=JobAction.SKIP),
            build_pytorch=JobGroupDecision(action=JobAction.SKIP),
            test_pytorch=JobGroupDecision(action=JobAction.SKIP),
            build_jax=JobGroupDecision(action=JobAction.SKIP),
        )

    # Build ROCm.
    stage_reuse_mode = StageReuseMode.from_environ()

    # Force stage reuse off when running on a release branch.
    # Release branches may use floating repository references instead of exact
    # pins and the impact of building with stale artifacts is too high to risk.
    target_branch = (
        ci_inputs.pr_base_ref if ci_inputs.is_pull_request else ci_inputs.commit_ref
    )
    if any(
        ref.removeprefix("refs/heads/").startswith("release/")
        for ref in (target_branch, ci_inputs.checkout_ref)
    ):
        logging.info(
            "[STAGE-REUSE] requested=%s effective=off: release branch "
            "(target=%s, checkout=%s)",
            stage_reuse_mode.value,
            target_branch,
            ci_inputs.checkout_ref,
        )
        stage_reuse_mode = StageReuseMode.OFF

    if stage_reuse_mode is StageReuseMode.OFF:
        # Strong off is authoritative: do not parse or honor explicit
        # prebuilt_stages, do not retain a baseline, and do not invoke automatic
        # stage-reuse analysis.
        if ci_inputs.prebuilt_stages or ci_inputs.baseline_run_id:
            logging.info(
                "[STAGE-REUSE] mode=off: ignoring prebuilt_stages and "
                "baseline_run_id; all in-scope stages will rebuild"
            )
        else:
            logging.info(
                "[STAGE-REUSE] mode=off: artifact reuse disabled; "
                "all in-scope stages will rebuild"
            )

        stage_decisions: dict[str, JobAction] = {}
        baseline_run_id = ""
        baseline_repository = ""
        auto_stage_reuse = None

    else:
        # Explicit prebuilt stages are honored in dry-run and reuse-stage modes.
        stage_decisions = {}
        explicit_prebuilt_stages: list[str] = []
        if ci_inputs.prebuilt_stages:
            requested_prebuilt_stages = _parse_prebuilt_stages(
                ci_inputs.prebuilt_stages
            )
            explicit_prebuilt_stages = _drop_stages_affected_by_changed_projects(
                requested_prebuilt_stages,
                changed_projects or [],
                repo_projects or [],
            )
            for stage in explicit_prebuilt_stages:
                stage_decisions[stage] = JobAction.PREBUILT

        # Log explicit baseline configuration when provided.
        if ci_inputs.baseline_run_id and explicit_prebuilt_stages:
            baseline_repo_info = (
                f" from {ci_inputs.baseline_repository}"
                if ci_inputs.baseline_repository
                else ""
            )
            logging.info(
                "[STAGE-REUSE] using explicit baseline_run_id=%s%s for "
                "prebuilt_stages: %s",
                ci_inputs.baseline_run_id,
                baseline_repo_info,
                ", ".join(explicit_prebuilt_stages),
            )

        # In dry-run, automatic reuse is analyzed but not applied. In
        # reuse-stage, eligible stages are added to stage_decisions.
        auto_stage_reuse = compute_auto_stage_reuse(
            changed_files=git_context.changed_files,
            mode=stage_reuse_mode,
            linux_amdgpu_families=targets.linux_families,
            windows_amdgpu_families=targets.windows_families,
            explicit_prebuilt_stages=explicit_prebuilt_stages,
        )

        baseline_repository = ci_inputs.baseline_repository
        baseline_run_id = ci_inputs.baseline_run_id

        for stage in auto_stage_reuse.applied_reuse_stages:
            stage_decisions.setdefault(stage, JobAction.PREBUILT)

        if auto_stage_reuse.applied_reuse_stages and auto_stage_reuse.baseline_run_id:
            baseline_run_id = auto_stage_reuse.baseline_run_id

    # The requested build_stages narrow the build graph to those stages plus
    # the ones the requested tests need (the effective stages). Everything else
    # is skipped outright, with no artifacts built or copied. This takes
    # precedence over prebuilt/reuse decisions, which only matter for stages
    # that are part of the build in the first place.
    effective_stages = _resolve_effective_build_stages(
        ci_inputs.build_stages, ci_inputs.pr_labels
    )
    skipped_stages = _resolve_skipped_stages(effective_stages)
    if skipped_stages:
        print(f"  Requested build stages: {ci_inputs.build_stages}")
        added_stages = [s for s in effective_stages if s not in ci_inputs.build_stages]
        if added_stages:
            print(f"  Added for the requested tests: {added_stages}")
        print(f"  Skipping stages outside the effective stages: {skipped_stages}")
        for stage in skipped_stages:
            stage_decisions[stage] = JobAction.SKIP

    # Artifact reuse is a build decision (RFC0013 step 3), so it comes solely
    # from compute_auto_stage_reuse(), which derives it from the changed files
    # and the build graph that relates artifacts to their consumers.
    # changed_projects answers the separate question of which projects this run
    # tests (RFC0013 step 2) and carries no consumer information, so it is not
    # an input here.
    # TODO(#3399): make reuse artifact-granular rather than stage-granular.
    rebuild_artifacts: list[str] = (
        list(auto_stage_reuse.rebuild_artifacts) if auto_stage_reuse else []
    )
    reusable_artifacts: list[str] = (
        list(auto_stage_reuse.reusable_artifacts) if auto_stage_reuse else []
    )

    build_rocm = BuildRocmDecision(
        action=JobAction.RUN,
        stage_decisions=stage_decisions,
        baseline_run_id=baseline_run_id,
        baseline_repository=baseline_repository,
        rebuild_artifacts=rebuild_artifacts,
        reusable_artifacts=reusable_artifacts,
    )
    # Test ROCm.
    test_type, test_type_reason = _determine_test_type(
        ci_inputs=ci_inputs,
        git_context=git_context,
        external_skip_patterns=external_skip_patterns,
    )
    if ci_inputs.run_rocm_tests:
        test_rocm = TestRocmDecision(
            action=JobAction.RUN,
            test_type=test_type,
            test_type_reason=test_type_reason,
        )
    else:
        test_rocm = TestRocmDecision(
            action=JobAction.SKIP,
            test_type=test_type,
            test_type_reason="run_rocm_tests is false",
        )

    return JobDecisions(
        build_rocm=build_rocm,
        test_rocm=test_rocm,
        build_rocm_python=JobGroupDecision(action=JobAction.RUN),
        build_pytorch=JobGroupDecision(action=build_pytorch_action),
        test_pytorch=JobGroupDecision(action=test_pytorch_action),
        build_jax=JobGroupDecision(action=build_jax_action),
        auto_stage_reuse=auto_stage_reuse,
    )


# ---------------------------------------------------------------------------
# Step 5: Build Configs
# ---------------------------------------------------------------------------


def _get_current_triggers(ci_inputs: CIInputs, git_context: GitContext) -> set[str]:
    """Determine which triggers are active for current CI context.

    Triggers are cumulative - multiple can be active at once. For example,
    a push to main with submodule changes activates both "postsubmit" and
    "submodule_bump" triggers.

    Note: workflow_dispatch (on_demand) is handled separately - it implicitly
    allows all families, so it's not returned as a trigger here.

    Returns:
        Set of active trigger names from: presubmit, postsubmit, submodule_bump,
        nightly.
    """
    triggers: set[str] = set()

    # Event-based triggers (mutually exclusive)
    # Note: workflow_dispatch handled separately in _should_run_tests_for_family
    if ci_inputs.is_schedule:
        triggers.add("nightly")
    if ci_inputs.is_push:
        triggers.add("postsubmit")
    if ci_inputs.is_pull_request:
        triggers.add("presubmit")

    # Context-based triggers (can stack on top of event triggers)
    # submodule_bump only applies to TheRock, not external repos.
    if git_context.has_submodule_changes is True and not ci_inputs.external_repo:
        triggers.add("submodule_bump")

    return triggers


def _should_run_tests_for_family(
    platform_info: dict,
    ci_inputs: CIInputs,
    git_context: GitContext,
) -> tuple[bool, str]:
    """Determine if tests should run based on tests_on_trigger field.

    This function replaces the old flag-based logic (nightly_check_only_for_family,
    submodule_bump_tests_only, trigger_test_label_only) with a unified trigger-based
    approach.

    workflow_dispatch (on_demand) and ci:run-all-archs label implicitly allow
    all families to run tests, since both represent explicit user intent to
    run the full matrix.

    Returns:
        Tuple of (should_run, reason_string) for logging.
    """
    # workflow_dispatch implicitly allows all families
    if ci_inputs.is_workflow_dispatch:
        return True, "workflow_dispatch (on_demand)"

    # ci:run-all-archs label means build AND test all families
    # TODO(ROCm/rocm-systems#11374): Remove once gfx125x can run in ROCm/TheRock.
    # gfx1103 is nightly-only; bump PRs carry this label too.
    _RUN_ALL_ARCHS_TEST_EXCLUDE = {"gfx125X-dcgpu", "gfx117X-all", "gfx1103"}
    if "ci:run-all-archs" in ci_inputs.pr_labels:
        family = platform_info.get("family", "")
        if family in _RUN_ALL_ARCHS_TEST_EXCLUDE:
            return False, f"ci:run-all-archs excludes tests for {family}"
        return True, "ci:run-all-archs label"

    tests_on_trigger = set(platform_info.get("tests_on_trigger", []))

    # If no test triggers configured, tests should not run
    if not tests_on_trigger:
        return False, "no tests_on_trigger configured"

    current_triggers = _get_current_triggers(ci_inputs, git_context)

    # Check if any current trigger matches the allowed test triggers
    matching = tests_on_trigger & current_triggers

    if matching:
        return True, f"trigger match: {matching}"

    return (
        False,
        f"no trigger match (current={current_triggers}, allowed={tests_on_trigger})",
    )


@cache
def _get_published_rocm_version(index_url: str) -> str:
    """Resolve once per index so all framework builds use the same version."""
    return get_latest_python_package_version("rocm", index_url)


def _expand_build_config_for_platform(
    families: list[str],
    platform: str,
    all_families: dict[str, dict],
    variant_config: dict,
    ci_inputs: CIInputs,
    jobs: JobDecisions,
    git_context: GitContext,
    build_only_families: list[str] | None = None,
    test_only_families: list[str] | None = None,
) -> BuildConfig | None:
    """Build a BuildConfig for one platform, or None if no families match.

    Collects per-family info for all families that support the requested
    build variant on this platform, then bundles them into a BuildConfig.

    Per-family info fields:
    - amdgpu_family: family name for THEROCK_AMDGPU_FAMILIES
    - amdgpu_targets: comma-separated gfx targets for split artifact fetching
    - test-runs-on: runner label for testing (empty = no test runner available)
    - sanity_check_only_for_family: whether to limit test scope

    Families with a WSL runner (ci:run-wsl, or a nightly or dev release) are also
    listed in wsl_per_family_info.

    Args:
        build_only_families: Families where tests should be skipped even if
            hardware is available (from ci:build:gfx* labels).
        test_only_families: Families where tests should be force-enabled
            (from ci:test:gfx* labels).
    """
    if build_only_families is None:
        build_only_families = []
    if test_only_families is None:
        test_only_families = []
    # *_test_amdgpu_families narrows which families run tests. Families that a
    # ci:gfx* or ci:test:gfx* label asked to test (test_only_families) stay in.
    test_families = (
        ci_inputs.linux_test_amdgpu_families
        if platform == "linux"
        else ci_inputs.windows_test_amdgpu_families
    )
    if test_families:
        # The listed families plus the label-requested ones. This list also
        # decides which families get a CPU test runner below.
        test_families = list(dict.fromkeys([*test_families, *test_only_families]))
        # Families a ci:build:gfx* label (without ci:test:gfx*) made build-only.
        label_build_only = [
            f for f in build_only_families if f not in test_only_families
        ]
        # Test them like ci:test:gfx*, unless a label above made them build-only.
        test_only_families = [f for f in test_families if f not in label_build_only]
        # All other families are build-only, even with ci:run-all-archs.
        build_only_families = [f for f in families if f not in test_only_families]
    build_variant = variant_config["build_variant_label"]

    # Extract kernel type from test_runner:<kernel> PR label (e.g. "oem").
    # Selects kernel-specific test runners for families that support them.
    test_runner_kernel = ""
    for label in ci_inputs.pr_labels:
        if label.startswith("test_runner:"):
            test_runner_kernel = label.split(":")[1]
            break

    per_family_info: list[dict] = []
    wsl_per_family_info: list[dict] = []
    for family_name in families:
        # select_targets already validates family names and filters by
        # platform availability. Family name uniqueness is validated by
        # amdgpu_family_matrix_test.py. We can index directly here.
        platform_info = all_families[family_name][platform]

        # Filter out families missing the build variant (e.g. 'asan').
        if build_variant not in platform_info["build_variants"]:
            print(
                f"  Family {family_name} does not support variant "
                f"{build_variant} on {platform}, skipping"
            )
            continue

        # Determine test runner label.
        # Note: Per-component weighted runner selection is handled in
        # fetch_test_configurations.py for better load distribution.
        # Here we just use the default fallback label.
        test_runs_on = platform_info["test-runs-on"]

        # When a test_runner:<kernel> label is set, use the
        # kernel-specific runner if available, otherwise disable testing for
        # this family (the default runner may not have the right kernel).
        if test_runner_kernel:
            kernel_runners = platform_info.get("test-runs-on-kernel", {})
            if test_runner_kernel in kernel_runners:
                test_runs_on = kernel_runners[test_runner_kernel]
                print(
                    f"  {family_name}: using {test_runner_kernel} kernel "
                    f"runner: {test_runs_on}"
                )
            else:
                test_runs_on = ""
                print(
                    f"  {family_name}: no {test_runner_kernel} kernel "
                    f"runner available, disabling tests"
                )

        # asan-family variants use the sandbox runner when one is configured
        # (it is blanked to "" outside rocm-systems PRs, so check truthiness),
        # otherwise the family's regular runner.
        if "asan" in build_variant:
            sandbox_runner = platform_info.get("test-runs-on-sandbox")
            if sandbox_runner:
                test_runs_on = sandbox_runner
                print(f"  {family_name}: using ASAN sandbox runner: {test_runs_on}")

        # run_rocm_tests=false (test_rocm SKIP) disables all test jobs.
        if jobs.test_rocm.action == JobAction.SKIP:
            test_runs_on = ""

        # If run-full-tests-only is set and test_type is "quick", disable testing
        if (
            platform_info.get("run-full-tests-only", False)
            and jobs.test_rocm.test_type == "quick"
        ):
            test_runs_on = ""
            print(
                f"  {family_name}: run-full-tests-only flag set, "
                f"disabling tests for quick test run"
            )

        # Handle build-only labels (ci:build:gfx*).
        # These allow verifying compilation without running tests.
        # Note: if ci:test:gfx* is also present, test-only wins (user wants tests).
        if family_name in build_only_families and family_name not in test_only_families:
            if test_runs_on:
                print(f"  {family_name}: tests disabled (ci:build:{family_name} label)")
            test_runs_on = ""
        # Use trigger-based test gating (replaces nightly_check_only_for_family,
        # submodule_bump_tests_only, and trigger_test_label_only flags).
        # Each family specifies tests_on_trigger list; tests run if any current
        # trigger matches.
        # Skip trigger-based gating for test-only families (ci:test:gfx*) - they
        # explicitly request tests regardless of trigger type.
        elif test_runs_on and family_name not in test_only_families:
            should_run, reason = _should_run_tests_for_family(
                platform_info, ci_inputs, git_context
            )
            if not should_run:
                test_runs_on = ""
                print(f"  {family_name}: tests disabled ({reason})")

        # If test_type_for_family is set, force the test type for this family.
        # This overrides the global test_type, allowing families with limited
        # hardware to always run quick tests regardless of trigger type.
        test_type_for_family = platform_info.get("test_type_for_family", "")
        family_test_type = None
        if test_type_for_family and test_runs_on:
            family_test_type = test_type_for_family
            if family_test_type != jobs.test_rocm.test_type:
                print(
                    f"  {family_name}: forcing test_type={family_test_type} "
                    f"(global={jobs.test_rocm.test_type})"
                )

        # ci:cpu-test-only label: disable GPU tests, only run CPU-only tests.
        # This is useful for changes that don't require GPU testing (e.g., docs,
        # build scripts, CPU-only components).
        if "ci:cpu-test-only" in ci_inputs.pr_labels and test_runs_on:
            test_runs_on = ""
            print(f"  {family_name}: GPU tests disabled by 'ci:cpu-test-only' label")

        # CPU test runner for components that don't need GPU access (e.g.,
        # components with linux_cpu_runner: True). This allows CPU-only tests
        # to run even when GPU testing is gated (e.g., trigger_test_label_only).
        test_runs_on_cpu = (
            ""
            if jobs.test_rocm.action == JobAction.SKIP
            or (test_families and family_name not in test_families)
            else get_cpu_test_runner(platform)
        )

        # tests_enabled is true when any test runner (GPU or CPU) is available.
        # This provides a single flag for workflows to gate test jobs.
        tests_enabled = bool(test_runs_on or test_runs_on_cpu)

        family_info = {
            "amdgpu_family": platform_info["family"],
            "amdgpu_targets": ",".join(platform_info["fetch-gfx-targets"]),
            "test-runs-on": test_runs_on,
            "test-runs-on-cpu": test_runs_on_cpu,
            "tests_enabled": tests_enabled,
            "sanity_check_only_for_family": platform_info.get(
                "sanity_check_only_for_family", False
            ),
        }
        if family_test_type:
            family_info["test_type"] = family_test_type
        if test_runs_on and "test-runs-on-labels" in platform_info:
            family_info["test-runs-on-labels"] = platform_info["test-runs-on-labels"]
        # Include multi-GPU runner info only when GPU tests are enabled.
        # When test_runs_on is empty (tests gated by trigger), multi-GPU tests
        # should also be gated to respect the same trigger policy.
        if test_runs_on:
            for key in MULTI_GPU_RUNNER_KEYS:
                if key in platform_info:
                    family_info[key] = platform_info[key]
        # Per-family test labels allow limiting which tests run for specific architectures
        if "test_labels_for_family" in platform_info:
            family_info["test_labels_for_family"] = platform_info[
                "test_labels_for_family"
            ]
        per_family_info.append(family_info)

        test_runs_on_wsl = get_wsl_test_runner(
            platform_info,
            labels=ci_inputs.pr_labels,
            test_runs_on=test_runs_on,
            build_variant=build_variant,
            release_type=ci_inputs.release_type,
        )
        if test_runs_on_wsl:
            wsl_family_info = {
                k: v for k, v in family_info.items() if not k.startswith("test-runs-on")
            }
            wsl_family_info["test-runs-on"] = test_runs_on_wsl
            wsl_per_family_info.append(wsl_family_info)

    if not per_family_info:
        return None

    family_names = [f["amdgpu_family"] for f in per_family_info]
    dist_amdgpu_families = ";".join(family_names)
    suffix = variant_config.get("build_variant_suffix", "")

    # Select build runner using weighted distribution.
    # Pass active triggers so submodule_bump PRs route to the bump runner pool.
    triggers = _get_current_triggers(ci_inputs, git_context)
    build_runs_on_large = select_build_runner(
        platform, build_variant, size="large", triggers=triggers
    )
    build_runs_on_small = select_build_runner(
        platform, build_variant, size="small", triggers=triggers
    )
    build_runs_on_medium = select_build_runner(
        platform, build_variant, size="medium", triggers=triggers
    )
    build_runs_on_native_package = select_build_runner(
        platform, build_variant, size="native_package", triggers=triggers
    )
    build_runs_on_tarballs = select_build_runner(
        "linux", build_variant, size="large", triggers=triggers
    )

    pytorch_build_matrix: list[dict[str, str]] = []
    build_pytorch = jobs.build_pytorch.action == JobAction.RUN
    if build_pytorch:
        # The test policy rides on the build matrix rows that schedule the
        # builds it tests, so every path that empties the matrix also drops
        # the tests.
        pytorch_build_matrix = generate_pytorch_matrix_for_release_type(
            release_type=ci_inputs.release_type,
            amdgpu_families=dist_amdgpu_families,
            platform=platform,
            python_versions=ci_inputs.python_versions or None,
            test_pytorch=jobs.test_pytorch.action == JobAction.RUN,
            pr_labels=ci_inputs.pr_labels,
        )
        # Flip back to False if the generated matrix is empty.
        build_pytorch = bool(pytorch_build_matrix)

    jax_build_matrix: list[dict[str, str]] = []
    build_jax = jobs.build_jax.action == JobAction.RUN and platform == "linux"
    if build_jax:
        jax_build_matrix = generate_jax_matrix_for_release_type(
            release_type=ci_inputs.release_type,
            platform=platform,
            python_versions=ci_inputs.python_versions or None,
        )

        # Flip back to False if the generated matrix is empty.
        build_jax = bool(jax_build_matrix)

    # ASAN builds native Linux packages (deb/rpm) but not Python packages.
    # The build_python_packages input allows callers to disable Python packages.
    is_asan = suffix in ("asan", "host-asan")
    build_python_packages = ci_inputs.build_python_packages and not is_asan
    test_python_packages_matrix = (
        build_rocm_python_test_matrix(
            per_family_info=per_family_info,
            platform=platform,
        )
        if build_python_packages
        else []
    )
    build_native_linux = ci_inputs.build_native_linux and platform == "linux"
    build_native_windows = ci_inputs.build_native_windows and platform == "windows"

    # PR labels can override packaging build decisions.
    pr_labels = ci_inputs.pr_labels
    if platform == "linux":
        if "ci:build-native-linux" in pr_labels:
            build_native_linux = True
        elif "ci:skip-native-linux" in pr_labels:
            build_native_linux = False

    if platform == "windows":
        if "ci:build-native-windows" in pr_labels:
            build_native_windows = True
        elif "ci:skip-native-windows" in pr_labels:
            build_native_windows = False

    if "ci:build-python-packages" in pr_labels:
        build_python_packages = True
    elif "ci:skip-python-packages" in pr_labels:
        build_python_packages = False

    # Ensure python packages are built if pytorch or jax are enabled,
    # since they depend on rocm python packages.
    use_published_packages = jobs.build_rocm_python.action == JobAction.PREBUILT
    if (build_pytorch or build_jax) and not use_published_packages:
        if not build_python_packages:
            print("  Enabling python packages (required by pytorch/jax)")
        build_python_packages = True

    # When stages are skipped (partial build), disable package builds since
    # they require a complete artifact set. Prebuilt/reused stages are OK
    # because their artifacts are copied from a baseline run.
    has_skipped_stages = bool(jobs.build_rocm.skipped_stages)
    if has_skipped_stages:
        print(
            f"  Disabling package builds due to skipped stages: "
            f"{jobs.build_rocm.skipped_stages}"
        )
        build_python_packages = False
        build_pytorch = False
        build_jax = False
        build_native_linux = False
        build_native_windows = False
        pytorch_build_matrix = []
        jax_build_matrix = []
        test_python_packages_matrix = []

    # Apply whole-job dependency constraints after the input/label overrides
    # and partial-stage checks above. These constraints must take precedence:
    # native packages need ROCm artifacts, while framework builds can instead
    # consume published ROCm Python packages.
    #
    # Skipping the whole ROCm job group also skips artifact copying. This is
    # different from reusing individual stages, which still supplies a complete
    # artifact set for this run's packaging jobs.
    build_rocm = jobs.build_rocm.action != JobAction.SKIP
    if not build_rocm:
        build_native_linux = False
        build_native_windows = False
    if use_published_packages:
        # Published packages satisfy framework dependencies without building or
        # testing ROCm Python packages here. Keep framework selections unchanged.
        build_python_packages = False
        test_python_packages_matrix = []

    # Select URLs only after the build flags are final. A disabled producer must
    # not advertise this run's package folder, and published packages need a
    # framework consumer. Leave both URLs empty when no package builds remain.
    rocm_package_find_links_url = ""
    rocm_package_index_url = ""
    framework_rocm_version = ""
    if build_python_packages:
        packages_loc = WorkflowOutputRoot.from_workflow_run(
            run_id=ci_inputs.run_id,
            platform=platform,
            release_type=ci_inputs.release_type,
        ).python_packages()
        rocm_package_find_links_url = f"{packages_loc.https_url}/index.html"
    elif use_published_packages and (build_pytorch or build_jax):
        rocm_package_index_url = "https://nightly.repo.amd.com/rocm/whl-next/"

    if build_pytorch or build_jax:
        framework_rocm_version = (
            _get_published_rocm_version(rocm_package_index_url)
            if rocm_package_index_url
            else ci_inputs.built_rocm_version
        )
        if not framework_rocm_version:
            raise ValueError(
                f"No ROCm package version selected for {platform} frameworks"
            )
        print(f"  {platform} framework ROCm package version: {framework_rocm_version}")

    # The artifact cache restores into the compiler-runtime build, so it needs
    # that stage to run here. CI runs only: release builds always build.
    artifact_cache = (
        ARTIFACT_CACHE_LABEL in ci_inputs.pr_labels
        and ci_inputs.release_type == "ci"
        and build_rocm
        and "compiler-runtime" not in jobs.build_rocm.prebuilt_stages
        and "compiler-runtime" not in jobs.build_rocm.skipped_stages
    )

    return BuildConfig(
        per_family_info=per_family_info,
        wsl_per_family_info=wsl_per_family_info,
        dist_amdgpu_families=dist_amdgpu_families,
        artifact_group=f"multi-arch-{suffix or 'release'}",
        build_variant_label=variant_config["build_variant_label"],
        build_variant_suffix=suffix,
        build_variant_cmake_preset=variant_config["build_variant_cmake_preset"],
        build_rocm=build_rocm,
        build_native_linux=build_native_linux,
        build_native_windows=build_native_windows,
        build_python_packages=build_python_packages,
        build_pytorch=build_pytorch,
        build_jax=build_jax,
        rocm_package_find_links_url=rocm_package_find_links_url,
        rocm_package_index_url=rocm_package_index_url,
        framework_rocm_version=framework_rocm_version,
        pytorch_build_matrix=pytorch_build_matrix,
        jax_build_matrix=jax_build_matrix,
        build_runs_on_large=build_runs_on_large,
        build_runs_on_small=build_runs_on_small,
        build_runs_on_medium=build_runs_on_medium,
        build_runs_on_native_package=build_runs_on_native_package,
        build_runs_on_tarballs=build_runs_on_tarballs,
        test_python_packages_matrix=test_python_packages_matrix,
        prebuilt_stages=jobs.build_rocm.prebuilt_stages,
        skip_stages=jobs.build_rocm.skipped_stages,
        baseline_run_id=jobs.build_rocm.baseline_run_id,
        baseline_repository=jobs.build_rocm.baseline_repository,
        rebuild_artifacts=jobs.build_rocm.rebuild_artifacts,
        reusable_artifacts=jobs.build_rocm.reusable_artifacts,
        artifact_cache=artifact_cache,
    )


def _apply_external_family_overrides(all_families: dict) -> dict:
    """Apply external family overrides from EXTERNAL_FAMILY_OVERRIDES env var.

    TEMPORARY: This function supports MI455 bringup in rocm-systems by allowing
    external repos to specify per-family config overrides (test runners, test labels).

    To revert: Delete this function and its call in expand_build_configs().
    """
    external_overrides_json = os.environ.get("EXTERNAL_FAMILY_OVERRIDES", "")
    if not external_overrides_json:
        return all_families

    try:
        import json

        external_overrides = json.loads(external_overrides_json)
        # Handle null/None (when external_repo JSON doesn't have family_overrides key)
        if not external_overrides:
            return all_families
        for family_name, family_config in external_overrides.items():
            if family_name in all_families:
                # Merge overrides into existing family config
                for platform, platform_config in family_config.items():
                    if platform in all_families[family_name]:
                        all_families[family_name][platform].update(platform_config)
                    else:
                        all_families[family_name][platform] = platform_config
            else:
                # Add new family
                all_families[family_name] = family_config
            print(f"  Applied external family override for {family_name}")
    except json.JSONDecodeError as e:
        print(f"  Warning: Failed to parse EXTERNAL_FAMILY_OVERRIDES: {e}")

    return all_families


def expand_build_configs(
    ci_inputs: CIInputs,
    git_context: GitContext,
    targets: TargetSelection,
    jobs: JobDecisions,
) -> BuildConfigs:
    """Build a BuildConfig for each platform that supports the variant.

    Returns BuildConfigs with a BuildConfig per platform, or None for
    platforms where the variant isn't available, no families match, or no
    artifacts will be built or reused.
    """
    all_families = get_all_families_for_trigger_types(
        ["presubmit", "postsubmit", "nightly"]
        + (["explicit_only"] if ci_inputs.is_workflow_dispatch else [])
    )

    # =========================================================================
    # TEMPORARY: External family overrides for MI455 bringup in rocm-systems
    # TODO(geomin12): Remove this block once MI455 is fully enabled in
    #                 therock-ci-config or this bringup phase is complete.
    # To revert: delete this block and the corresponding EXTERNAL_FAMILY_OVERRIDES
    #            env var in setup_multi_arch.yml
    # =========================================================================
    all_families = _apply_external_family_overrides(all_families)
    build_variant = ci_inputs.build_variant
    # ASAN variant selection:
    # 1. ci:asan label -> asan (explicit full ASAN, highest priority)
    # 2. ci:host-asan label -> host-asan (explicit)
    # 3. push/pull_request events -> host-asan (default for pre/postsubmit)
    # 4. schedule/workflow_dispatch -> asan (nightly/manual get full ASAN)
    if build_variant == "asan":
        if "ci:asan" in ci_inputs.pr_labels:
            print("  Using full asan variant (ci:asan label)")
        elif "ci:host-asan" in ci_inputs.pr_labels:
            build_variant = "host-asan"
            print("  Using host-asan variant (ci:host-asan label)")
        elif ci_inputs.is_push or ci_inputs.is_pull_request:
            build_variant = "host-asan"
            print("  Using host-asan variant (push/pull_request default)")

    linux_config: BuildConfig | None = None
    windows_config: BuildConfig | None = None

    # Prebuilt stages still supply artifacts; only SKIP removes a stage's work.
    topology = get_topology()
    active_artifacts = [
        topology.artifacts[name]
        for stage in topology.get_build_stages()
        if jobs.build_rocm.stage_decisions.get(stage.name) != JobAction.SKIP
        for name in topology.get_produced_artifacts(stage.name)
    ]

    for platform, families, build_only, test_only in [
        (
            "linux",
            targets.linux_families,
            targets.linux_build_only_families,
            targets.linux_test_only_families,
        ),
        (
            "windows",
            targets.windows_families,
            targets.windows_build_only_families,
            targets.windows_test_only_families,
        ),
    ]:
        if not any(
            artifact.platform in (None, platform)
            and platform not in artifact.disable_platforms
            for artifact in active_artifacts
        ):
            print(f"  Platform {platform} has no artifacts to build or reuse, skipping")
            continue
        variant_config = all_build_variants.get(platform, {}).get(build_variant)
        if not variant_config:
            print(
                f"  Platform {platform} has no config for build variant "
                f"{build_variant}, skipping"
            )
            continue
        config = _expand_build_config_for_platform(
            families=families,
            platform=platform,
            all_families=all_families,
            variant_config=variant_config,
            ci_inputs=ci_inputs,
            jobs=jobs,
            git_context=git_context,
            build_only_families=build_only,
            test_only_families=test_only,
        )
        if platform == "linux":
            linux_config = config
        else:
            windows_config = config

    # Stamp the cross-platform pair into both configs so each platform's
    # build_python_packages step can produce a rocm sdist whose device
    # extras advertise the union.
    linux_families = linux_config.dist_amdgpu_families if linux_config else ""
    windows_families = windows_config.dist_amdgpu_families if windows_config else ""
    if linux_config is not None:
        linux_config = replace(
            linux_config,
            linux_amdgpu_families=linux_families,
            windows_amdgpu_families=windows_families,
        )
    if windows_config is not None:
        windows_config = replace(
            windows_config,
            linux_amdgpu_families=linux_families,
            windows_amdgpu_families=windows_families,
        )

    return BuildConfigs(
        linux=linux_config,
        windows=windows_config,
    )


# ---------------------------------------------------------------------------
# Step 6: Format and Write Outputs
# ---------------------------------------------------------------------------


def write_outputs(
    ci_inputs: CIInputs,
    outputs: CIOutputs,
) -> None:
    """Write results to GITHUB_OUTPUT and GITHUB_STEP_SUMMARY.

    This is the only function with side effects (besides from_environ).
    """
    linux = outputs.builds.linux
    windows = outputs.builds.windows
    test_type = outputs.jobs.test_rocm.test_type if outputs.is_ci_enabled else ""
    output_vars = {
        # Workflow YAML references this as 'enable_build_jobs'
        "enable_build_jobs": json.dumps(outputs.is_ci_enabled),
        "linux_build_config": json.dumps(linux.to_dict()) if linux else "",
        "windows_build_config": json.dumps(windows.to_dict()) if windows else "",
        "test_type": test_type,
        "linux_test_labels": outputs.linux_test_labels,
        "windows_test_labels": outputs.windows_test_labels,
        "changed_projects": ",".join(outputs.changed_projects),
        "summary_failure_reason": outputs.summary_failure_reason,
    }
    gha_set_output(output_vars)

    # Lazy import: configure_multi_arch_ci_summary imports types from this
    # module, so importing it at the top level would create a circular import.
    from configure_multi_arch_ci_summary import format_summary

    gha_append_step_summary(
        format_summary(
            ci_inputs=ci_inputs,
            outputs=outputs,
        )
    )

    # Append the automatic stage-reuse analysis after the main summary so the
    # two read top-to-bottom in the job step summary.
    if outputs.jobs is not None and outputs.jobs.auto_stage_reuse is not None:
        gha_append_step_summary(render_step_summary(outputs.jobs.auto_stage_reuse))


# ---------------------------------------------------------------------------
# Pipeline orchestration
# ---------------------------------------------------------------------------


def configure(ci_inputs: CIInputs, git_context: GitContext) -> CIOutputs:
    """Main pipeline. Each step feeds the next.

    This function is the primary entry point for testing — construct
    CIInputs and GitContext directly and assert on the returned CIOutputs.
    Published-package tests mock the index lookup.
    """
    print("=== Inputs ===")
    ci_inputs.log()
    git_context.log()

    # Read the calling repo's skip-CI config once; skip-CI evaluation and test
    # depth selection both need it to tell docs-only noise from real changes.
    external_skip_patterns = load_external_repo_skip_patterns(ci_inputs)

    print("\n=== Checking if CI should run ===")
    # Checks ci:skip, workflow opt-in/out, ASAN labels, and changed files.
    # Does not check draft state.
    if should_skip_ci(
        ci_inputs=ci_inputs,
        git_context=git_context,
        external_skip_patterns=external_skip_patterns,
    ):
        return CIOutputs.skipped()

    # Draft PRs are usually not ready for review, so builds and tests are
    # skipped by default. Marking the PR ready for review re-triggers CI, and
    # the opt-in label runs CI on the draft as-is. Only a draft that would
    # otherwise run reaches this check, so only that skip fails the summary.
    if ci_inputs.is_draft_pr and RUN_ON_DRAFT_LABEL not in ci_inputs.pr_labels:
        print(
            f"  Skipping: pull request is a draft (add '{RUN_ON_DRAFT_LABEL}' or mark "
            "the pull request ready for review to run CI)"
        )
        return CIOutputs.skipped_for_draft()
    print("Result: CI will run")

    print("\n=== Scoping the run to changed projects ===")
    # The caller's full subproject registry backs both the narrowing itself and
    # the prebuilt-stage fallback for when narrowing fails.
    repo_projects = resolve_repo_projects(ci_inputs)
    changed_projects = resolve_changed_projects(
        ci_inputs, git_context, external_skip_patterns, repo_projects
    )

    print("\n=== Selecting GPU target families ===")
    targets = select_targets(ci_inputs)
    targets.log()

    print("\n=== Deciding job configuration ===")
    # Target selection runs first so automatic stage reuse can scope its
    # prebuilt artifact checks to those targets.
    jobs = decide_jobs(
        ci_inputs=ci_inputs,
        git_context=git_context,
        targets=targets,
        external_skip_patterns=external_skip_patterns,
        changed_projects=changed_projects,
        repo_projects=repo_projects,
    )
    jobs.log()

    print("\n=== Building per-platform configs ===")
    builds = expand_build_configs(
        ci_inputs=ci_inputs,
        git_context=git_context,
        targets=targets,
        jobs=jobs,
    )
    builds.log()

    return CIOutputs(
        is_ci_enabled=True,
        builds=builds,
        jobs=jobs,
        linux_test_labels=ci_inputs.linux_test_labels,
        windows_test_labels=ci_inputs.windows_test_labels,
        changed_projects=changed_projects,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
    )
    ci_inputs = CIInputs.from_environ()

    # Check if this is an external repo build (e.g., rocm-libraries calling TheRock workflows)
    if ci_inputs.external_repo:
        # External repo: use repo name for stage reuse analysis.
        external_repo = parse_external_repo(ci_inputs.external_repo)

        # Fetch the calling repo's diff once here; both skip-CI and test depth
        # read it off the context.
        git_context = GitContext.from_external_repo(
            external_repo.repo_name,
            external_changed_files=get_changed_files_for_external_repo(
                asdict(external_repo)
            ),
        )
    elif (ci_inputs.is_pull_request or ci_inputs.is_push) and ci_inputs.base_ref:
        # 'pull_request' and 'push' events can use the list of changed files
        # compared to the "prior commit" to affect job selections/options.
        print("=== Git Diff ===")
        git_context = GitContext.from_repo(base_ref=ci_inputs.base_ref)
        print()
    elif ci_inputs.is_pull_request or ci_inputs.is_push:
        # Some push events, such as branch creation, do not have a reliable
        # base ref for changed-file filtering. Run without path filters.
        print("=== Git Diff ===")
        print("No diff base is available; running without changed-file filtering")
        print()
        git_context = GitContext.empty()
    else:
        # 'workflow_dispatch' and 'schedule' events don't have as natural
        # a "prior commit" to compare against.
        git_context = GitContext.empty()

    outputs = configure(ci_inputs, git_context)
    write_outputs(ci_inputs=ci_inputs, outputs=outputs)


if __name__ == "__main__":
    main()
