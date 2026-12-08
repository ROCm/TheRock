# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Typed interfaces between the steps of the Multi-Arch CI configuration pipeline.

`configure_multi_arch_ci.py` is a pipeline of data transformations. This module
holds the dataclasses those steps pass between each other, so that the steps
themselves — and the modules that render or extend them, such as
`configure_multi_arch_ci_summary.py` — can depend on the shapes without
depending on the pipeline.

    CIInputs, GitContext   inputs parsed from the GitHub event context
    TargetSelection        per-platform GPU families chosen for this run
    JobDecisions           per-job-group run / skip / prebuilt decisions
    BuildConfigs           per-platform build configs handed to the workflows
    CIOutputs              everything written to GITHUB_OUTPUT

Nothing here reaches back into the pipeline, so importing this module is cheap
and cycle-free.
"""

import enum
import os
import sys
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

# Add build tools to path (_therock_utils lives one level up).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _therock_utils.external_repo_config import EXTERNAL_MONOREPO_ROOTS

from configure_ci_path_filters import (
    get_git_commit_hash,
    get_git_modified_paths,
    get_git_submodule_paths,
)
from fetch_test_configurations import TEST_LABEL_GROUPS, components_for_stages
from github_actions_api import (
    GitHubAPIError,
    gha_load_github_event,
    gha_query_pull_request,
    str2bool,
)
from stage_reuse_decision import AutoStageReuse

_NULL_GIT_SHA = "0" * 40


# ---------------------------------------------------------------------------
# Input parsing helpers
# ---------------------------------------------------------------------------


def parse_comma_list(raw: str) -> list[str]:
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
    # Test components reachable from changed_projects, as computed by
    # test_tools/determine_rocm_test_dependencies.py in the setup workflow.
    # "*" (the default) selects every component.
    projects_to_test: str = "*"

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
            pr_labels = parse_comma_list(os.environ.get("PR_LABELS", ""))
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
        build_stages = parse_comma_list(os.environ.get("BUILD_STAGES", ""))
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
            linux_amdgpu_families=parse_comma_list(
                os.environ.get("LINUX_AMDGPU_FAMILIES", "")
            ),
            windows_amdgpu_families=parse_comma_list(
                os.environ.get("WINDOWS_AMDGPU_FAMILIES", "")
            ),
            linux_test_amdgpu_families=parse_comma_list(
                os.environ.get("LINUX_TEST_AMDGPU_FAMILIES", "")
            ),
            windows_test_amdgpu_families=parse_comma_list(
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
            changed_projects=parse_comma_list(os.environ.get("CHANGED_PROJECTS", "")),
            projects_to_test=os.environ.get("PROJECTS_TO_TEST") or "*",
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
    # Granular artifact-level reuse within stages
    rebuild_artifacts: list[str] = field(default_factory=list)
    reusable_artifacts: list[str] = field(default_factory=list)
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
    # Precomputed test matrices, keyed by "<platform>" -> "<family>" -> config,
    # so test_artifacts.yml does not need its own configure job. Emitted as one
    # output per platform to keep them out of the build config payload.
    test_configs: dict[str, dict[str, dict]] = field(default_factory=dict)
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
