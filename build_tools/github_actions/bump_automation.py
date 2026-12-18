#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Create submodule bump PRs and update upstream references to TheRock.

Bump PRs use a filtered, no-checkout clone of the target TheRock branch. See
_commit_gitlink_bump for how the gitlink commit is built and verified.

Upstream reference updates use a filtered sparse checkout of the target branch,
including .github and configured-file parent directories. This preserves
recursive workflow discovery while limiting the files checked out.

See .github/workflows/bump_submodule_automation.yml for scheduled/manual submodule
bumps and post-merge events, and
bump_therock_into_repository.yml for manual TheRock ref updates.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from contextlib import chdir
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

THEROCK_REPO = "ROCm/TheRock"
THEROCK_MAIN_BRANCH = "main"

BOT_NAME = "therockbot"
BOT_EMAIL = "therockbot@amd.com"

COMMON_CI_LABELS = ["ci:run-all-archs"]
# BKC bumps only need Linux gfx125X coverage, without ASAN or JAX.
BKC_CI_LABELS = ["ci:platform:linux", "ci:exactly", "ci:gfx125X", "ci:skip-jax"]

ROCM_LIBRARIES_CI_ENV_FILE = ".github/actions/ci-env/action.yml"

# Title convention we generate below; not tied to any one downstream repo, so
# it stays a shared constant even though the PR author does not (see
# SUBMODULE_CONFIG["bot_author"]).
THEROCK_REF_PR_TITLE_PREFIX = "Update TheRock reference to ("
GITHUB_SEARCH_PAGE_SIZE = 100
# The GitHub search API refuses to serve matches past the first 1000.
GITHUB_SEARCH_RESULT_LIMIT = 1000
# Leave recent bot pin PRs open so their CI can finish before they are closed.
STALE_THEROCK_REF_PR_AGE = timedelta(days=2)

SUBMODULE_CONFIG = {
    "rocm-systems": {
        "repo": "ROCm/rocm-systems",
        "files": [],
        "updater": "ref",
        # Selects an entry in the tokens dictionary, not a literal credential.
        "token_key": "systems",  # nosec B105
        # See the "rocm-libraries" entry below for why this is per-repo.
        "bot_author": "systems-assistant[bot]",
        # Changes to rocm-systems should run the full matrix of CI jobs:
        #   * Build for all gfx archs
        #   * Build for all variants (host-asan)
        #   * All builds and tests (including downstream rocm-libraries jobs)
        #   * gfx950-dcgpu/gfx125X-dcgpu tests (limited hardware, label-gated)
        "labels": [*COMMON_CI_LABELS, "ci:host-asan", "gfx950-dcgpu", "gfx125X-dcgpu"],
    },
    "rocm-libraries": {
        "repo": "ROCm/rocm-libraries",
        "files": [ROCM_LIBRARIES_CI_ENV_FILE],
        "updater": "ci-env",
        # Selects an entry in the tokens dictionary, not a literal credential.
        "token_key": "libraries",  # nosec B105
        # GitHub App bot identity that opens "Update TheRock reference to
        # (...)" PRs on this repo; only used by the "ci-env" updater's stale
        # pin-PR cleanup. Each downstream repo has its own GitHub App (see
        # ROCM_LIBRARIES_APP_ID / ROCM_SYSTEMS_APP_ID in the bump workflows),
        # so this must not be hardcoded as a single module-wide constant.
        "bot_author": "assistant-librarian[bot]",
        # Changes to rocm-libraries should run the full matrix of CI jobs:
        #   * Build for all gfx archs
        #   * Build for all variants (host-asan)
        #   * All rocm-libraries tests
        #   * gfx950-dcgpu/gfx125X-dcgpu tests (limited hardware, label-gated)
        "labels": [*COMMON_CI_LABELS, "ci:host-asan", "gfx950-dcgpu", "gfx125X-dcgpu"],
    },
    "debug-tools/rocgdb/source": {
        "repo": "ROCm/rocgdb",
        "files": [],
        "updater": "submodule-only",
        # We will reuse the rocm-systems token for now.
        # Selects an entry in the tokens dictionary, not a literal credential.
        "token_key": "systems",  # nosec B105
        "branch": "amd-staging-rocgdb-18",
        # Changes to rocgdb can run a limited matrix of CI jobs:
        #   * Build for all gfx archs
        #   * rocgdb tests only (no impact on other project builds/tests)
        "labels": [*COMMON_CI_LABELS, "test:rocgdb"],
    },
    "third-party/sysdeps/common/mesa-fork": {
        "repo": "ROCm/mesa-fork",
        "files": [],
        "updater": "submodule-only",
        # We will reuse the rocm-systems token for now.
        # Selects an entry in the tokens dictionary, not a literal credential.
        "token_key": "systems",  # nosec B105
        # Changes to mesa-fork can run a limited matrix of CI jobs:
        #   * Build for all gfx archs
        #   * mesa-fork tests only (no impact on other project builds/tests)
        "labels": [*COMMON_CI_LABELS, "test:rocdecode", "test:rocjpeg"],
    },
}


def _clone_url(repo: str, token: str) -> str:
    return f"https://x-access-token:{token}@github.com/{repo}.git"


def log(*args: object, **kwargs: Any) -> None:
    print(*args, **kwargs)
    sys.stdout.flush()


def run(cmd: list[str]) -> str:
    """Run a command with live stderr and return stdout, raising on failure."""
    result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    log(result.stdout, end="")
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")
    return result.stdout.strip()


def get_submodule_sha(commit: str, path: str) -> str:
    """Return SHA of submodule at path in given commit."""
    out = run(["git", "ls-tree", "-z", commit, "--", path])
    entries = out.split("\0")
    if len(entries) != 2 or entries[1]:
        raise RuntimeError(f"Expected one gitlink at {path} in {commit}")
    metadata, _, entry_path = entries[0].partition("\t")
    fields = metadata.split()
    if len(fields) != 3 or fields[:2] != ["160000", "commit"] or entry_path != path:
        raise RuntimeError(f"Expected a mode 160000 gitlink at {path} in {commit}")
    return fields[2]


def submodule_changed(before: str, after: str, path: str) -> bool:
    """Return True if the submodule at path differs between two commits."""
    diff = run(["git", "diff", before, after, "--", path])
    return bool(diff.strip())


_GH_API_RETRYABLE_STATUSES = {502, 503, 504}
_GH_API_MAX_RETRIES = 4
_GH_API_RETRY_BACKOFF_BASE = 2  # seconds; doubles each attempt


def gh_api(
    token: str, endpoint: str, method: str = "GET", data: dict | None = None
) -> Any:
    """Make a GitHub API request and return the parsed JSON response.

    GET requests are retried on transient server errors (502/503/504) with
    exponential backoff.  The run-jobs endpoint on large Multi-Arch CI runs
    (~900 jobs) frequently returns 502 on individual pages; retrying lets
    ``_list_run_jobs`` paginate through them reliably.
    """
    url = f"https://api.github.com/{endpoint}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }

    last_response = None
    attempts = _GH_API_MAX_RETRIES if method == "GET" else 1
    for attempt in range(attempts):
        response = requests.request(method, url, headers=headers, json=data)
        if response.ok:
            if response.status_code == 204 or not response.text:
                return None
            return response.json()

        last_response = response
        if (
            response.status_code in _GH_API_RETRYABLE_STATUSES
            and attempt < attempts - 1
        ):
            delay = _GH_API_RETRY_BACKOFF_BASE * (2**attempt)
            log(
                f"[WARN] GitHub API returned {response.status_code} for "
                f"{method} {endpoint}; retrying in {delay}s "
                f"(attempt {attempt + 1}/{attempts})"
            )
            time.sleep(delay)
            continue

        break

    raise RuntimeError(
        f"GitHub API failed: {last_response.status_code} {last_response.text}"
    )


LIBRARIES_BASELINE_GATE_JOB_NAME = "Libraries Baseline Ready"
# A Multi-Arch CI run has ~900 jobs, and the run-jobs endpoint reliably
# answers 502 for those runs at the API maximum of 100 per page. 50 serves.
RUN_JOBS_PAGE_SIZE = 50


def _list_run_jobs(repo: str, token: str, run_id: str | int) -> list[dict[str, Any]]:
    """Return every job in a workflow run, following pagination."""
    jobs: list[dict[str, Any]] = []
    page = 1

    while True:
        result = gh_api(
            token,
            f"repos/{repo}/actions/runs/{run_id}/jobs"
            f"?per_page={RUN_JOBS_PAGE_SIZE}&page={page}",
        )
        page_jobs = result.get("jobs", [])
        jobs.extend(page_jobs)

        if len(page_jobs) < RUN_JOBS_PAGE_SIZE or len(jobs) >= result.get(
            "total_count", 0
        ):
            return jobs

        page += 1


def _baseline_gate_jobs_succeeded(repo: str, token: str, run_id: str | int) -> bool:
    """Return whether every "Libraries Baseline Ready" job in this run succeeded.

    That job (defined in multi_arch_build_portable_linux.yml and
    multi_arch_build_windows.yml) depends on exactly the stages rocm-libraries
    reuses via `baseline_run_id`. Checking it instead of the whole run's
    `conclusion` means an unrelated math-libs/compiler-runtime failure
    elsewhere in the matrix does not block a baseline that is otherwise fine
    to reuse. If no such job is found at all, treat the run as unsafe to use;
    that should only happen for a run that predates this gate.
    """
    gate_jobs = [
        job
        for job in _list_run_jobs(repo, token, run_id)
        if job["name"].endswith(LIBRARIES_BASELINE_GATE_JOB_NAME)
    ]
    if not gate_jobs:
        log(f"[WARN] Run {run_id} has no '{LIBRARIES_BASELINE_GATE_JOB_NAME}' job")
        return False
    return all(job.get("conclusion") == "success" for job in gate_jobs)


def gh_api_paginate(token: str, endpoint: str) -> list:
    """Fetch all pages of a GitHub list endpoint and return the combined results."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    results = []
    url = f"https://api.github.com/{endpoint}"
    while url:
        response = requests.get(url, headers=headers, timeout=60)
        if not response.ok:
            raise RuntimeError(
                f"GitHub API failed: {response.status_code} {response.text}"
            )
        results.extend(response.json())
        url = response.links.get("next", {}).get("url")
    return results


def get_baseline_run_id_from_merged_pr(
    repo: str, token: str, merge_commit_sha: str, workflow_name: str = "Multi-Arch CI"
) -> str | None:
    """Get the baseline run ID from the PR that was just merged.

    Downstream repos reuse this run's build-stage artifacts directly (via
    ``baseline_run_id``), so only a run where those specific stages actually
    succeeded is safe to hand out. We check the "Libraries Baseline Ready"
    gate job rather than the whole run's ``conclusion``: an unrelated
    math-libs/compiler-runtime failure elsewhere in the matrix makes the
    overall run "failure" even when every stage rocm-libraries needs
    succeeded.

    We filter by ``event=pull_request`` to target the PR-triggered runs, but
    deliberately not by run status. The gate job finishes with the build
    stages, hours before the test matrix behind it, so a bump PR is routinely
    merged while its run is still ``in_progress`` (or re-running a failed
    job); filtering on ``status=completed`` hid exactly those runs and left
    only the cancelled duplicates GitHub creates on the same head SHA, which
    have no gate job (see #9402). Those duplicates can also come back first
    in the list, so the gate job, not list order, decides which run is used.

    Returns ``None`` when no matching run's gate job succeeded; the caller
    preserves the existing ``baseline-run-id`` in that case.
    """
    # Find the PR that produced this merge commit
    prs = gh_api(token, f"repos/{repo}/commits/{merge_commit_sha}/pulls")
    pr = next(
        (
            p
            for p in prs
            if p.get("merged_at") and p.get("merge_commit_sha") == merge_commit_sha
        ),
        None,
    )
    if not pr:
        log(f"[WARN] No merged PR found for commit {merge_commit_sha[:7]}")
        return None

    # Find the PR-triggered workflow runs for this PR's head commit,
    # finished or not.
    pr_head_sha = pr["head"]["sha"]
    runs = gh_api(
        token,
        f"repos/{repo}/actions/runs?head_sha={pr_head_sha}&event=pull_request",
    )
    matching_runs = [
        r for r in runs.get("workflow_runs", []) if r["name"] == workflow_name
    ]

    if not matching_runs:
        log(f"[WARN] No {workflow_name} PR run found for PR #{pr['number']}")
        return None

    for run in matching_runs:
        try:
            gate_succeeded = _baseline_gate_jobs_succeeded(repo, token, run["id"])
        except RuntimeError as e:
            # The jobs endpoint is flaky on runs this large. Skipping the run
            # costs a baseline refresh; letting the error escape would abort
            # the whole pin PR.
            log(f"[WARN] Could not read jobs for run {run['id']}: {e}")
            continue
        if gate_succeeded:
            log(
                f"[INFO] Using {workflow_name} PR run {run['id']} for "
                f"PR #{pr['number']} (status={run.get('status')}, "
                f"conclusion={run.get('conclusion')})"
            )
            return str(run["id"])
        log(
            f"[WARN] Run {run['id']} (status={run.get('status')}, "
            f"conclusion={run.get('conclusion')}) does not have all reused "
            f"stages succeeded; skipping"
        )

    log(
        f"[WARN] No {workflow_name} run with all reused stages succeeded "
        f"found for PR #{pr['number']}"
    )
    return None


def latest_commit(repo: str, token: str, branch: str | None = None) -> str:
    """Return the SHA of the latest commit on the given branch, or the default branch."""
    url = f"repos/{repo}/commits"
    if branch:
        url += f"?sha={quote(branch, safe='')}"
    try:
        data = gh_api(token, url)
    except (RuntimeError, requests.RequestException) as error:
        source = f"branch {branch!r}" if branch else "the default branch"
        raise RuntimeError(f"Could not resolve {source} in {repo}: {error}") from error
    return data[0]["sha"]


def generate_pr_body(repo: str, base: str, head: str) -> str:
    base_url = f"https://github.com/{repo}/commit/{base}"
    head_url = f"https://github.com/{repo}/commit/{head}"
    compare_url = f"https://github.com/{repo}/compare/{base}...{head}"
    return f"""
Bumps [{repo}](https://github.com/{repo}) from {base_url} to {head_url}.

See full comparison here: {compare_url}
"""


def _format_bump_pr_title(title: str, target_branch: str) -> str:
    """Identify release PRs by their exact destination branch."""
    if target_branch.startswith("release/"):
        return f"[{target_branch}] {title}"
    return title


def _update_ref_date_comment(line: str, new_ref: str) -> str:
    """Refresh SHA dates or remove floating-ref dates, preserving other notes."""
    # Match an inline comment beginning with a YYYY-MM-DD date. Capture the
    # whitespace and '#' prefix separately from any trailing explanatory note
    # so the date can be refreshed or removed without discarding that note.
    # Examples (matched text -> prefix, note):
    #   ' # 2026-12-10' -> ' # ', ''
    #   ' # 2026-12-10 compatible caller' -> ' # ', ' compatible caller'
    #   ' # compatible caller' -> no match (no leading date)
    date_comment = re.search(
        r"(?P<prefix>[ \t]+#[ \t]*)\d{4}-\d{2}-\d{2}\b(?P<note>[^\r\n]*)", line
    )
    if not date_comment:
        return line
    prefix = date_comment.group("prefix")
    note = date_comment.group("note")
    if re.fullmatch(r"[0-9a-fA-F]{40}", new_ref):
        date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        comment = f"{prefix}{date}{note}"
    else:
        comment = f"{prefix}{note.lstrip()}" if note.strip() else ""
    return line[: date_comment.start()] + comment + line[date_comment.end() :]


def update_ci_env_file(
    file_path: str, new_ref: str, baseline_run_id: str | None = None
) -> None:
    """Update therock-ref and baseline-run-id in a ci-env composite action file."""
    with open(file_path, "r") as f:
        lines = f.readlines()

    updated_lines = []
    in_therock_ref = False
    in_baseline_run_id = False

    for line in lines:
        stripped = line.strip()

        # Handle therock-ref updates
        if stripped == "therock-ref:":
            in_therock_ref = True
            updated_lines.append(line)
            continue

        if in_therock_ref and stripped.startswith("value:"):
            indent = line[: line.find("value:")]
            date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            current_ref = (
                stripped.removeprefix("value:").split("#", 1)[0].strip().strip("\"'")
            )
            if current_ref != new_ref:
                line = f'{indent}value: "{new_ref}" # {date}\n'
            if not re.fullmatch(r"[0-9a-fA-F]{40}", new_ref):
                line = _update_ref_date_comment(line, new_ref)
            updated_lines.append(line)
            in_therock_ref = False
            continue

        if in_therock_ref and stripped and not stripped.startswith("description:"):
            in_therock_ref = False

        # Handle baseline-run-id updates
        if stripped == "baseline-run-id:":
            in_baseline_run_id = True
            updated_lines.append(line)
            continue

        if in_baseline_run_id and stripped.startswith("value:"):
            if baseline_run_id:
                indent = line[: line.find("value:")]
                updated_lines.append(
                    f'{indent}value: "{baseline_run_id}" # Updated by assistant-librarian[bot] on submodule bumps\n'
                )
            else:
                # Preserve the existing baseline-run-id when no successful run
                # is found.  A stale-but-valid baseline is better than none:
                # blanking the field disables stage reuse and forces a full
                # rebuild in rocm-libraries CI.
                updated_lines.append(line)
            in_baseline_run_id = False
            continue

        if in_baseline_run_id and stripped and not stripped.startswith("description:"):
            in_baseline_run_id = False

        updated_lines.append(line)

    with open(file_path, "w") as f:
        f.writelines(updated_lines)

    log(f"[INFO] Updated {file_path}")
    if baseline_run_id:
        log(f"[INFO] Set baseline-run-id to {baseline_run_id}")


def _therock_workflow_ref_matches(content: str) -> list[re.Match[str]]:
    """Locate literal TheRock refs without changing expressions or other repos.

    Match literal ref tokens, not dynamic GitHub expressions. New literal refs
    are validated separately as YAML-safe Git names.
    Match repository boundaries so TheRock-PR-Bot is not treated as TheRock.
    Keep match positions so a shared SHA in another repository is left alone.
    """
    ref_value = r"""[A-Za-z0-9_./-][^\s'"{}]*"""
    workflow_ref = re.compile(
        rf"""(?<![\w.-])ROCm/TheRock(?:/[^@\s'\"]+)?@(?P<ref>{ref_value})"""
    )
    checkout_ref = re.compile(rf"""\bref:\s*["']?(?P<ref>{ref_value})""")
    override_ref = re.compile(
        rf"""therock_ref_override\s*(?::\s*["']?|\|\|\s*["'])(?P<ref>{ref_value})"""
    )
    comment_ref = re.compile(
        r"ROCm/TheRock[ \t]+(?P<kind>commit|ref)[ \t]+"
        r"(?P<ref>[A-Za-z0-9_./-]+?)(?=\.?(?:\s|$))"
    )
    matches = []
    therock_checkout_indent = None
    offset = 0

    for line in content.splitlines(keepends=True):
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())

        if therock_checkout_indent is not None:
            if stripped and indent < therock_checkout_indent:
                therock_checkout_indent = None
            elif stripped.startswith("ref:"):
                matches.extend(
                    checkout_ref.finditer(content, offset, offset + len(line))
                )
                therock_checkout_indent = None

        if re.fullmatch(r"""repository:\s*["']?ROCm/TheRock["']?""", stripped):
            therock_checkout_indent = indent

        if stripped.startswith("#"):
            therock_repo_match = re.search(r"(?<![\w.-])ROCm/TheRock(?![\w.-])", line)
            if therock_repo_match:
                matches.extend(
                    comment_ref.finditer(content, offset, offset + len(line))
                )
        else:
            matches.extend(workflow_ref.finditer(content, offset, offset + len(line)))
            matches.extend(override_ref.finditer(content, offset, offset + len(line)))
        offset += len(line)

    return matches


def _find_therock_workflow_refs(content: str) -> set[str]:
    """Find pinned TheRock commit, branch, or tag refs."""
    return {match.group("ref") for match in _therock_workflow_ref_matches(content)}


def update_therock_workflow_file(file_path: str, new_ref: str) -> None:
    """Update pinned TheRock workflow/source refs, preserving unrelated refs."""
    path = Path(file_path)
    content = path.read_text(encoding="utf-8")
    matches = _therock_workflow_ref_matches(content)
    if not matches:
        raise RuntimeError(f"No pinned TheRock refs found in {file_path}")
    refs_changed = any(match.group("ref") != new_ref for match in matches)
    ref_lines = {content.count("\n", 0, match.start("ref")) for match in matches}

    updated_content = content
    for match in sorted(matches, key=lambda match: match.start("ref"), reverse=True):
        updated_content = (
            updated_content[: match.start("ref")]
            + new_ref
            + updated_content[match.end("ref") :]
        )
        if "kind" in match.groupdict():
            updated_content = (
                updated_content[: match.start("kind")]
                + "ref"
                + updated_content[match.end("kind") :]
            )

    if refs_changed or not re.fullmatch(r"[0-9a-fA-F]{40}", new_ref):
        updated_content = "".join(
            _update_ref_date_comment(line, new_ref) if index in ref_lines else line
            for index, line in enumerate(updated_content.splitlines(keepends=True))
        )

    remaining_refs = _find_therock_workflow_refs(updated_content) - {new_ref}
    if remaining_refs:
        raise RuntimeError(
            f"Stale TheRock refs remain in {file_path}: {sorted(remaining_refs)}"
        )

    if updated_content == content:
        return
    path.write_text(updated_content, encoding="utf-8")
    log(f"[INFO] Updated {file_path}")


def find_therock_workflow_files(root: Path = Path(".github")) -> list[str]:
    """Find YAML files under root that contain pinned TheRock refs."""
    candidates = sorted([*root.rglob("*.yml"), *root.rglob("*.yaml")])
    files = [
        path.as_posix()
        for path in candidates
        if _find_therock_workflow_refs(path.read_text(encoding="utf-8"))
    ]
    if not files:
        raise RuntimeError(f"No pinned TheRock workflow files found under {root}")
    return files


def _list_workflow_runs_for_head(
    token: str, branch: str, head_sha: str
) -> list[dict[str, Any]]:
    """Return workflow runs for one branch and SHA, following pagination."""
    runs: list[dict[str, Any]] = []
    page = 1

    while True:
        result = gh_api(
            token,
            (
                f"repos/{THEROCK_REPO}/actions/runs"
                f"?branch={quote(branch, safe='')}"
                f"&head_sha={quote(head_sha, safe='')}"
                f"&per_page=100&page={page}"
            ),
        )
        page_runs = (result or {}).get("workflow_runs", [])
        runs.extend(page_runs)

        if len(page_runs) < 100 or len(runs) >= (result or {}).get("total_count", 0):
            return runs

        page += 1


def cancel_pr_workflow_runs(pr: dict[str, Any], actions_token: str) -> list[str]:
    """Cancel non-completed runs for this PR head. Returns failure messages.

    Matches head SHA and branch exactly. Completed runs are left alone. Callers
    finish the rest of the push before raising, so a cancel failure does not
    skip closing PRs or opening the next bump.
    """
    errors: list[str] = []
    number = pr["number"]
    head = pr.get("head") or {}
    branch = head.get("ref")
    head_sha = head.get("sha")
    if not branch or not head_sha:
        message = f"PR #{number} is missing head ref or sha"
        log(f"[WARN] {message}; skipping cancel")
        errors.append(message)
        return errors

    try:
        runs = _list_workflow_runs_for_head(actions_token, branch, head_sha)
    except RuntimeError as e:
        message = f"Could not list runs for PR #{number}: {e}"
        log(f"[WARN] {message}")
        errors.append(message)
        return errors

    for run in runs:
        if run.get("head_sha") != head_sha or run.get("head_branch") != branch:
            continue
        # waiting, requested, and pending can still start after the PR is closed.
        if run.get("status") == "completed":
            continue
        run_id = run["id"]
        try:
            gh_api(
                actions_token,
                f"repos/{THEROCK_REPO}/actions/runs/{run_id}/cancel",
                method="POST",
            )
            log(f"[INFO] Cancelled workflow run {run_id} for PR #{number}")
        except RuntimeError as e:
            message = f"Could not cancel workflow run {run_id} for PR #{number}: {e}"
            log(f"[WARN] {message}")
            errors.append(message)
    return errors


def _fail_if_cancel_errors(errors: list[str]) -> None:
    """Raise after the rest of the push so the bump workflow is not left green."""
    if not errors:
        return
    raise RuntimeError(
        "Failed to cancel workflow runs for stale bump PRs:\n" + "\n".join(errors)
    )


def close_stale_prs(
    submodule: str, old_sha: str, token: str, actions_token: str | None = None
) -> list[str]:
    """Close all open PRs on TheRock that originated from old submodule SHA.

    Returns cancel failures. Does not raise, so the caller can finish ref
    updates and the next bump PR before failing the step.
    """
    errors: list[str] = []
    old_short = old_sha[:7]
    prs = gh_api_paginate(
        token,
        f"repos/{THEROCK_REPO}/pulls?state=open&base={THEROCK_MAIN_BRANCH}&per_page=100",
    )
    for pr in prs:
        title = pr["title"].lower()
        if f"bump {submodule}" in title and f"from {old_short}" in title:
            number = pr["number"]
            log(f"[INFO] Closing stale PR #{number}")

            # Cancel before close: GitHub keeps Actions running after the PR closes.
            if actions_token:
                errors.extend(cancel_pr_workflow_runs(pr, actions_token))
            else:
                message = f"No actions token; leaving workflow runs for PR #{number}"
                log(f"[WARN] {message}")
                errors.append(message)

            # Add a comment to the PR being closed
            gh_api(
                token,
                f"repos/{THEROCK_REPO}/issues/{number}/comments",
                method="POST",
                data={"body": "Closing stale PR."},
            )

            # Close the PR
            gh_api(
                token,
                f"repos/{THEROCK_REPO}/pulls/{number}",
                method="PATCH",
                data={"state": "closed"},
            )

            # Delete the head branch
            branch_ref = pr["head"]["ref"]
            try:
                gh_api(
                    token,
                    f"repos/{THEROCK_REPO}/git/refs/heads/{branch_ref}",
                    method="DELETE",
                )
                log(f"[INFO] Deleted branch {branch_ref}")
            except Exception as e:
                log(f"[WARN] Could not delete branch {branch_ref}: {e}")
    return errors


def _parse_github_datetime(value: str) -> datetime:
    """Parse a GitHub API timestamp into an aware UTC datetime."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def search_issues(token: str, query: str) -> list[dict[str, Any]]:
    """Return every issue/PR matching a search query, following pagination."""
    items: list[dict[str, Any]] = []
    page = 1

    while True:
        result = gh_api(
            token,
            f"search/issues?q={quote(query)}"
            f"&per_page={GITHUB_SEARCH_PAGE_SIZE}&page={page}",
        )
        page_items = result.get("items", [])
        items.extend(page_items)

        if len(page_items) < GITHUB_SEARCH_PAGE_SIZE:
            return items
        if len(items) >= result.get("total_count", 0):
            return items
        if len(items) >= GITHUB_SEARCH_RESULT_LIMIT:
            log(
                f"[WARN] Search hit the {GITHUB_SEARCH_RESULT_LIMIT}-result API "
                f"limit; some matches were not retrieved"
            )
            return items

        page += 1


def close_stale_therock_ref_prs(
    repo: str,
    current_pr_number: int,
    token: str,
    bot_author: str,
    *,
    target_branch: str = "develop",
    now: datetime | None = None,
) -> None:
    """Close older automated TheRock reference PRs in an upstream repository.

    `bot_author` is the GitHub App bot identity that opens these PRs on
    `repo` (SUBMODULE_CONFIG["bot_author"] for the relevant entry); it is not
    a single global value because each downstream repo has its own GitHub
    App, and matching the wrong one would silently close nothing (or, if
    reused carelessly, PRs that were never ours to close).

    PRs younger than STALE_THEROCK_REF_PR_AGE are left open so their CI can
    finish before they are superseded. Cleanup is restricted to target_branch
    so release and personal branch updates do not supersede develop PRs.
    """
    items = search_issues(
        token,
        f"repo:{repo} is:pr is:open base:{target_branch} "
        f'in:title "{THEROCK_REF_PR_TITLE_PREFIX}"',
    )
    now = now or datetime.now(timezone.utc)

    for item in items:
        number = item["number"]
        if number == current_pr_number:
            continue
        if item["user"]["login"] != bot_author:
            continue
        if not item["title"].startswith(
            (
                THEROCK_REF_PR_TITLE_PREFIX,
                _format_bump_pr_title(THEROCK_REF_PR_TITLE_PREFIX, target_branch),
            )
        ):
            continue

        created_at = item.get("created_at")
        if not created_at:
            log(f"[WARN] Skipping PR #{number}: missing created_at")
            continue
        age = now - _parse_github_datetime(created_at)
        if age < STALE_THEROCK_REF_PR_AGE:
            age_hours = int(age.total_seconds() // 3600)
            log(
                f"[INFO] Leaving TheRock reference PR #{number} open "
                f"({age_hours}h old; close after {STALE_THEROCK_REF_PR_AGE.days}d)"
            )
            continue

        pr = gh_api(token, f"repos/{repo}/pulls/{number}")
        if pr["base"]["ref"] != target_branch:
            continue

        log(f"[INFO] Closing stale TheRock reference PR #{number}")
        gh_api(
            token,
            f"repos/{repo}/issues/{number}/comments",
            method="POST",
            data={
                "body": (
                    f"Closing stale PR superseded by automated update "
                    f"#{current_pr_number}."
                )
            },
        )
        gh_api(
            token,
            f"repos/{repo}/pulls/{number}",
            method="PATCH",
            data={"state": "closed"},
        )


def _git_commit(title: str) -> None:
    """Create a git commit as the bot identity with the given title."""
    run(
        [
            "git",
            "-c",
            f"user.name={BOT_NAME}",
            "-c",
            f"user.email={BOT_EMAIL}",
            "commit",
            "-m",
            title,
        ]
    )


def _tree_entries(revision: str) -> list[bytes]:
    """Read NUL-delimited tree records while preserving arbitrary path bytes."""
    return subprocess.check_output(["git", "ls-tree", "-r", "-z", revision]).split(
        b"\0"
    )


def _commit_gitlink_bump(
    *, submodule: str, old_sha: str, new_sha: str, branch: str, title: str
) -> None:
    """Commit the gitlink update without fetching blobs or submodule commits.

    A gitlink is a mode 160000 tree entry that stores a submodule commit SHA.
    Updating it requires neither the submodule's files nor its commit object.

    Run inside the filtered, no-checkout clone prepared by create_therock_bump.
    HEAD is the base commit; the caller has checked that submodule is a gitlink
    at old_sha and that new_sha differs. The upstream API supplies new_sha, so
    the target commit need not exist in this clone's object store.

    read-tree populates the complete index from HEAD before update-index
    replaces the one mode 160000 entry. Starting with the full index is
    essential: building a tree from just the replacement would delete every
    unrelated entry.

    write-tree --missing-ok permits blobs deliberately omitted by the partial
    clone to remain absent. Since this disables object-existence checks, retain
    all base entries and verify the resulting tree below. commit-tree creates
    the commit with the bot identity and HEAD as its sole parent. Ordinary
    git commit can trigger lazy blob downloads even without a checkout.

    update-ref attaches the commit to branch without checking it out or moving
    HEAD. Verify that branch has exactly the expected parent and that its full
    recursive tree listing differs only in the selected gitlink SHA. Use
    rev-parse and ls-tree for this: even patch-free show or diff-tree commands
    can fetch .gitmodules. A mismatch raises before the caller pushes branch.
    """
    parent = run(["git", "rev-parse", "HEAD"])
    run(["git", "read-tree", "HEAD"])
    run(["git", "update-index", "--cacheinfo", f"160000,{new_sha},{submodule}"])
    tree = run(["git", "write-tree", "--missing-ok"])
    commit = run(
        [
            "git",
            "-c",
            f"user.name={BOT_NAME}",
            "-c",
            f"user.email={BOT_EMAIL}",
            "commit-tree",
            tree,
            "-p",
            parent,
            "-m",
            title,
        ]
    )
    ref = f"refs/heads/{branch}"
    run(["git", "update-ref", ref, commit])
    parents = run(["git", "rev-parse", f"{ref}^@"])
    expected = _tree_entries(parent)
    old_entry = os.fsencode(f"160000 commit {old_sha}\t{submodule}")
    if old_entry not in expected:
        raise RuntimeError(f"Expected {submodule} at {old_sha} in {parent}")
    expected[expected.index(old_entry)] = os.fsencode(
        f"160000 commit {new_sha}\t{submodule}"
    )
    if parents != parent or _tree_entries(ref) != expected:
        raise RuntimeError(f"Bump commit must change only the {submodule} gitlink")


def create_therock_bump(
    submodule: str,
    token: str,
    target_branch: str = THEROCK_MAIN_BRANCH,
    *,
    dry_run: bool = False,
) -> None:
    """Create a bump PR for the given submodule in TheRock."""
    config = SUBMODULE_CONFIG[submodule]
    repo = config["repo"]
    branch = config.get("branch")
    if target_branch != THEROCK_MAIN_BRANCH:
        branch = target_branch

    # Get latest SHA from upstream submodule repo
    latest = latest_commit(repo, token, branch)

    # Flatten the submodule path in the bump branch name.
    branch_name = f"bump-{submodule.replace('/', '-')}-{latest[:7]}"
    if target_branch != THEROCK_MAIN_BRANCH:
        # Preserve target-branch slashes to keep distinct release names distinct.
        branch_name = f"bump-{submodule.replace('/', '-')}-{target_branch}-{latest[:7]}"

    # Use a temp directory for safe cloning
    with tempfile.TemporaryDirectory() as tmpdir:
        clone_dir = os.path.join(tmpdir, "TheRock")
        log(f"[INFO] Cloning TheRock into {clone_dir}")
        run(
            [
                "git",
                "clone",
                "--branch",
                target_branch,
                "--depth",
                "1",
                "--filter=blob:none",
                "--no-checkout",
                _clone_url(THEROCK_REPO, token),
                clone_dir,
            ]
        )
        with chdir(clone_dir):
            current_sha = get_submodule_sha("HEAD", submodule)

            if current_sha == latest:
                log(f"[INFO] {submodule} is already at {latest[:7]}, nothing to bump")
                return

            log(
                f"diff --git a/{submodule} b/{submodule}\n"
                f"index {current_sha[:7]}..{latest[:7]} 160000\n"
                f"--- a/{submodule}\n"
                f"+++ b/{submodule}\n"
                "@@ -1 +1 @@\n"
                f"-Subproject commit {current_sha}\n"
                f"+Subproject commit {latest}"
            )
            if dry_run:
                log(
                    f"[DRY RUN] Forward bump prepared for {THEROCK_REPO} "
                    f"(target_branch={target_branch}, submodule={submodule}): "
                    f"{current_sha} -> {latest}. "
                    "No commit, push, or PR created."
                )
                return
            open_prs = gh_api(
                token,
                f"repos/{THEROCK_REPO}/pulls?state=open&head=ROCm:{quote(branch_name, safe='')}"
                f"&base={quote(target_branch, safe='')}",
            )
            if open_prs:
                log(
                    f"[INFO] Bump PR for {branch_name} already open"
                    f" (#{open_prs[0]['number']}), skipping publication"
                )
                return

            # Commit and push
            title = f"Bump {submodule} from {current_sha[:7]} to {latest[:7]}"
            body = generate_pr_body(repo, current_sha, latest)
            _commit_gitlink_bump(
                submodule=submodule,
                old_sha=current_sha,
                new_sha=latest,
                branch=branch_name,
                title=title,
            )
            run(["git", "-c", "push.negotiate=true", "push", "origin", branch_name])

            # Create PR
            pr = gh_api(
                token,
                f"repos/{THEROCK_REPO}/pulls",
                method="POST",
                data={
                    "title": _format_bump_pr_title(title, target_branch),
                    "head": branch_name,
                    "base": target_branch,
                    "body": body,
                },
            )

            labels = list(config["labels"])
            if target_branch.startswith("release/bkc/"):
                labels = [*BKC_CI_LABELS, "bump-pr:bkc"]
            elif target_branch.startswith("release/"):
                labels.append("bump-pr:release")

            try:
                # Add CI labels and identify release bumps in the PR overview.
                log(
                    f"[INFO] Applying labels to PR #{pr['number']} "
                    f"targeting {target_branch}: {', '.join(labels)}"
                )
                gh_api(
                    token,
                    f"repos/{THEROCK_REPO}/issues/{pr['number']}/labels",
                    method="POST",
                    data={"labels": labels},
                )
            except RuntimeError as e:
                log(f"[WARN] Failed to apply labels to PR #{pr['number']}: {e}")
            log(f"[INFO] Created bump PR for {submodule}")


def handle_schedule(
    tokens: dict[str, str],
    submodule: str = "all",
    target_branch: str = THEROCK_MAIN_BRANCH,
    *,
    dry_run: bool = False,
) -> None:
    """Create bump PRs for the specified submodule(s)."""
    paths = {
        "rocm-systems": "rocm-systems",
        "rocm-libraries": "rocm-libraries",
        "rocgdb": "debug-tools/rocgdb/source",
        "mesa-fork": "third-party/sysdeps/common/mesa-fork",
    }
    token_keys = {"rocm-systems": "systems", "rocm-libraries": "libraries"}
    if submodule != "all":
        selected = [submodule]
    elif target_branch != THEROCK_MAIN_BRANCH:
        selected = ["rocm-systems", "rocm-libraries"]
    else:
        selected = list(paths)
    for name in selected:
        create_therock_bump(
            paths[name],
            tokens[token_keys.get(name, name)],
            target_branch,
            dry_run=dry_run,
        )


def create_reverse_bump(
    submodule: str,
    therock_sha: str | None,
    token: str,
    *,
    dry_run: bool = False,
    target_branch: str = "develop",
    therock_ref: str | None = None,
) -> None:
    """Update a downstream repository's TheRock pins, or preview its diff."""
    config = SUBMODULE_CONFIG[submodule]
    pinned_ref = therock_ref or therock_sha
    if not pinned_ref:
        raise ValueError("A TheRock commit SHA or literal ref is required")
    if config.get("updater") == "submodule-only":
        raise ValueError(f"{submodule} does not support reverse bumps")

    # For ci-env updater, get baseline run ID from the merged PR
    baseline_run_id = None
    if config.get("updater") == "ci-env" and therock_ref is None:
        baseline_run_id = get_baseline_run_id_from_merged_pr(
            THEROCK_REPO, token, pinned_ref, workflow_name="Multi-Arch CI"
        )
        if baseline_run_id:
            log(f"[INFO] Using baseline run ID {baseline_run_id} from merged PR")
        else:
            log(
                f"[WARN] Could not find baseline run ID from merged PR; "
                f"keeping existing baseline-run-id in ci-env"
            )

    # Update workflow YAML
    repo_name = config["repo"]
    branch = f"update-therock-{submodule}-{pinned_ref[:7]}"
    if target_branch != "develop" or therock_ref is not None:
        branch = f"update-therock-{submodule}/{target_branch}/{pinned_ref}"

    with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
        run(
            [
                "git",
                "clone",
                "--branch",
                target_branch,
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                _clone_url(repo_name, token),
                tmp,
            ]
        )
        directories = {".github"}
        directories.update(
            Path(filename).parent.as_posix()
            for filename in config["files"]
            if Path(filename).parent != Path(".")
        )
        run(["git", "sparse-checkout", "set", *sorted(directories)])

        # Verify that the file exists before accessing
        for f in config["files"]:
            if not os.path.exists(f):
                raise FileNotFoundError(f"File not found: {f}")

        run(["git", "checkout", "-b", branch])

        updater = config.get("updater")
        files_to_update = list(config["files"])
        if updater == "ci-env":
            update_ci_env_file(ROCM_LIBRARIES_CI_ENV_FILE, pinned_ref, baseline_run_id)
        workflow_files = find_therock_workflow_files()
        for f in workflow_files:
            update_therock_workflow_file(f, pinned_ref)
        files_to_update.extend(workflow_files)

        diff = run(["git", "diff", "--", *files_to_update])
        if not diff:
            log("[INFO] TheRock refs are already up to date")
            return
        if dry_run:
            log(
                f"[DRY RUN] Reverse bump prepared for {repo_name} "
                f"(target_branch={target_branch}, therock_ref={pinned_ref}): "
                f"updated pins in {len(files_to_update)} files. "
                "No commit, push, or PR created; no stale PRs closed."
            )
            return

        run(["git", "add"] + files_to_update)

        commit_msg = f"Update TheRock ref to {pinned_ref}"
        if baseline_run_id:
            commit_msg += f" (baseline: {baseline_run_id})"
        _git_commit(commit_msg)

        run(["git", "-c", "push.negotiate=true", "push", "origin", branch])

        pr_body = (
            f"Updated all pinned TheRock workflow and source refs to "
            f"`{pinned_ref}`."
        )
        if therock_ref is not None:
            pr_body += "\n\nThis literal ref was not checked for existence in TheRock."
        if therock_ref is not None and updater == "ci-env":
            pr_body += (
                "\n\nThe existing `baseline-run-id` is preserved when pinning a "
                "literal ref. Review its compatibility before relying on stage reuse."
            )
        elif baseline_run_id:
            pr_body += f"\n\nBaseline run ID: [{baseline_run_id}](https://github.com/{THEROCK_REPO}/actions/runs/{baseline_run_id})"
        else:
            pr_body += (
                "\n\n**Note:** No successful baseline run was found for the "
                "merged PR. The existing `baseline-run-id` in ci-env was "
                "preserved (not cleared)."
            )

        pr = gh_api(
            token,
            f"repos/{repo_name}/pulls",
            method="POST",
            data={
                "title": _format_bump_pr_title(
                    f"Update TheRock reference to ({therock_ref or pinned_ref[:7]})",
                    target_branch,
                ),
                "head": branch,
                "base": target_branch,
                "body": pr_body,
            },
        )
        close_stale_therock_ref_prs(
            repo_name,
            pr["number"],
            token,
            config["bot_author"],
            target_branch=target_branch,
        )


def handle_push(
    before: str,
    after: str,
    tokens: dict[str, str],
    actions_token: str | None = None,
) -> None:
    """Push event: update TheRock refs, close stale PRs, create next bump PR."""
    changed = None
    for path in SUBMODULE_CONFIG:
        if submodule_changed(before, after, path):
            changed = path
            break
    if not changed:
        log("[INFO] No monitored submodule changed")
        return

    config = SUBMODULE_CONFIG[changed]
    token = tokens[config["token_key"]]
    old_sha = get_submodule_sha(before, changed)
    log(f"[INFO] Detected {changed} change: {old_sha[:7]} -> {after[:7]}")
    cancel_errors = close_stale_prs(
        changed, old_sha, token, actions_token=actions_token or None
    )
    if config.get("updater") == "submodule-only":
        log(f"[INFO] {changed} uses submodule-only bumping, skipping ref update")
        _fail_if_cancel_errors(cancel_errors)
        return

    create_reverse_bump(changed, after, token)

    # Immediately queue the next bump PR so the cycle continues without
    # waiting for the next scheduled run.
    log(f"[INFO] Creating next bump PR for {changed} after merge")
    try:
        create_therock_bump(changed, token)
    except Exception as e:
        log(f"[WARN] create_therock_bump failed: {e}")

    _fail_if_cancel_errors(cancel_errors)


def parse_branch(value: str) -> str:
    """Validate a branch or literal pin ref that can safely appear in YAML."""
    if (
        not re.fullmatch(r"[A-Za-z0-9_./-]+", value)
        or subprocess.run(
            ["git", "check-ref-format", "--branch", value],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
    ):
        raise argparse.ArgumentTypeError(f"Invalid branch or literal ref: {value!r}")
    return value


def parse_target_branch(value: str) -> str:
    """Accept supported targets that are also valid Git branch names."""
    if value == THEROCK_MAIN_BRANCH:
        return value
    if not (
        value.startswith("release/therock-") or value.startswith("release/bkc/therock-")
    ):
        raise argparse.ArgumentTypeError(
            "target branch must be main, release/therock-*, or release/bkc/therock-*"
        )
    if (
        value in ("release/therock-", "release/bkc/therock-")
        or subprocess.run(
            ["git", "check-ref-format", "--branch", value],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
    ):
        raise argparse.ArgumentTypeError(f"Invalid target branch: {value!r}")
    return value


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--event_type", required=True, choices=["schedule", "workflow_dispatch", "push"]
    )
    parser.add_argument(
        "--target_branch",
        default=THEROCK_MAIN_BRANCH,
        type=parse_target_branch,
        help=(
            "TheRock PR base: main (default), release/therock-*, or "
            "release/bkc/therock-*; main keeps its existing upstream branch "
            "selection, while release targets use the matching upstream branch."
        ),
    )
    parser.add_argument(
        "--submodule",
        default="all",
        choices=["all", "rocm-systems", "rocm-libraries", "rocgdb", "mesa-fork"],
    )
    parser.add_argument("--before")
    parser.add_argument("--after")
    parser.add_argument(
        "--operation", choices=["forward-bump", "reverse-bump"], default="forward-bump"
    )
    parser.add_argument("--therock_ref", default="")
    parser.add_argument("--downstream_branch", type=parse_branch, default="develop")
    parser.add_argument("--pin_mode", choices=["commit", "ref"], default="commit")
    parser.add_argument("--dry_run", choices=["true", "false"], default="false")
    parser.add_argument("--systems_token", required=True)
    parser.add_argument("--libraries_token", required=True)
    parser.add_argument("--rocgdb_token", required=True)
    parser.add_argument("--mesa_token", required=True)
    parser.add_argument(
        "--actions_token",
        default="",
        help="TheRock GITHUB_TOKEN used to cancel runs on stale bump PRs.",
    )
    args = parser.parse_args(argv)
    args.dry_run = args.dry_run == "true"
    if args.operation == "reverse-bump":
        if args.event_type != "workflow_dispatch":
            parser.error("reverse-bump requires workflow_dispatch")
        if args.submodule not in ("rocm-systems", "rocm-libraries"):
            parser.error("reverse-bump requires rocm-systems or rocm-libraries")
        args.therock_ref = args.therock_ref.strip() or THEROCK_MAIN_BRANCH
        if args.pin_mode == "ref":
            try:
                parse_branch(args.therock_ref)
            except argparse.ArgumentTypeError as error:
                parser.error(str(error))
        if args.target_branch != THEROCK_MAIN_BRANCH:
            parser.error("--target_branch only applies to forward bumps")
    elif args.therock_ref:
        parser.error("--therock_ref requires reverse-bump")
    elif args.downstream_branch != "develop" or args.pin_mode != "commit":
        parser.error("--downstream_branch and --pin_mode require reverse-bump")
    if args.dry_run:
        if args.event_type != "workflow_dispatch":
            parser.error("--dry_run requires workflow_dispatch")
    if args.target_branch != THEROCK_MAIN_BRANCH:
        if args.event_type != "workflow_dispatch":
            parser.error("release targets require --event_type workflow_dispatch")
    if args.event_type == "push" and not args.actions_token:
        parser.error("--actions_token is required when --event_type is push")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_arguments(argv)

    if args.event_type == "workflow_dispatch":
        selected_ref = (
            f"therock_ref={args.therock_ref}, downstream_branch={args.downstream_branch}, "
            f"pin_mode={args.pin_mode}"
            if args.operation == "reverse-bump"
            else f"target_branch={args.target_branch}"
        )
        log(
            f"[INFO] Starting {args.operation}: submodule={args.submodule}, "
            f"{selected_ref}, dry_run={str(args.dry_run).lower()}"
        )

    if not args.dry_run:
        run(["git", "config", "--global", "user.name", BOT_NAME])
        run(["git", "config", "--global", "user.email", BOT_EMAIL])

    tokens = {
        "systems": args.systems_token,
        "libraries": args.libraries_token,
        "rocgdb": args.rocgdb_token,
        "mesa-fork": args.mesa_token,
    }

    if args.operation == "reverse-bump":
        config = SUBMODULE_CONFIG[args.submodule]
        token = tokens[config["token_key"]]
        therock_sha = None
        if args.pin_mode == "commit":
            therock_sha = latest_commit(THEROCK_REPO, token, args.therock_ref)
            log(f"[INFO] Resolved {THEROCK_REPO}@{args.therock_ref} to {therock_sha}")
        else:
            log(
                f"[INFO] Pinning literal ref {args.therock_ref!r} "
                "without checking its existence in TheRock"
            )
        create_reverse_bump(
            args.submodule,
            therock_sha,
            token,
            dry_run=args.dry_run,
            target_branch=args.downstream_branch,
            therock_ref=args.therock_ref if args.pin_mode == "ref" else None,
        )
    elif args.event_type == "schedule":
        handle_schedule(tokens, args.submodule)
    elif args.event_type == "workflow_dispatch":
        handle_schedule(
            tokens,
            args.submodule,
            args.target_branch,
            dry_run=args.dry_run,
        )
    elif args.event_type == "push":
        handle_push(
            args.before,
            args.after,
            tokens,
            actions_token=args.actions_token,
        )


if __name__ == "__main__":
    main()
