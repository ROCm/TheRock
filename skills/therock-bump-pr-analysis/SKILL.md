---
name: therock-bump-pr-analysis
description: Investigate CI failures on TheRock submodule bump pull requests, identify tested revisions, connect failure signatures to upstream commits, and report existing issue coverage. Use with a bump PR, workflow run, or failed job URL.
allowed-tools: Bash, Read, Grep, Glob, WebFetch
---

# TheRock bump PR analysis

Given a TheRock bump PR or its CI run, explain what failed, whether the bumped code caused it,
and which failures already have tracking. This skill stands alone; it does not require the
PR-quality overlays. For CI label selection or label-history analysis, use
[`pr-ci-labels`](../pr-ci-labels/SKILL.md).

## Inputs and tools

Start from a PR number or URL, workflow run URL, or failed job URL. Discover the associated PR,
run attempt, and old/new submodule revisions rather than requiring the user to supply them all.
Use authenticated `gh` for GitHub evidence and `git` for source history. Local component clones
are useful but optional; use GitHub commit, compare, and contents APIs when a clone is unavailable.
Ask only for identifiers that cannot be discovered. State any access or expired-log limitations.

## Operating principles

- Anchor findings to the run attempt and revisions actually tested. A PR's current head or a
  component's current branch may have advanced since that run.
- Separate source regressions, test defects, infrastructure/setup failures, and unresolved causes.
  A matching test name or a nearby commit alone does not establish causality.
- Analyze every failed build or component job in the selected run. Report cancelled, skipped,
  pending, and summary jobs separately so the coverage limits remain visible.
- Analysis and local drafts do not authorize posting comments or issues, changing labels,
  rerunning CI, or modifying source. Perform external actions only when explicitly requested.

## Workflow

### 1. Establish the tested context

Resolve the repository explicitly in `gh` commands, using `-R ROCm/TheRock` for TheRock PRs/runs.
For example:

```bash
gh pr view <pr-number> -R ROCm/TheRock --json title,url,headRefOid,baseRefOid,baseRefName
gh run view <run-id> -R ROCm/TheRock --attempt <attempt> --json url,headSha,event,status,conclusion,jobs
gh api repos/ROCm/TheRock/actions/runs/<run-id>/attempts/<attempt>
```

Record run ID, attempt, UTC timestamps, workflow, PR head/base, and the run's `head_sha`.
Inspect checkout logs to distinguish a PR head from a tested merge commit. For each bumped
repository, derive the old/new gitlink SHAs from the PR diff at that revision; inspect patch-set
changes too. Use checkout/build logs and artifact metadata to establish the component revisions
actually built and consumed by tests. Follow producer-run links when tests use artifacts from
another run. If those revisions cannot be verified, report the gap before attributing a failure
to the bump.

### 2. Collect and classify failures

Enumerate all jobs for the selected attempt, following API pagination when needed:

```bash
gh api --paginate repos/ROCm/TheRock/actions/runs/<run-id>/attempts/<attempt>/jobs
gh run view <run-id> -R ROCm/TheRock --attempt <attempt> --log --job <job-id>
```

Save useful evidence under `analysis-<run-id>/attempt-<attempt>/` in the working directory.
For each failed job, capture platform, GPU family/device, component/shard, runner, failed step,
counts, and concrete diagnostic excerpts. Find the causal failure before the final nonzero exit.
Distinguish first execution from automatic retries, failed tests from dependent `Not Run` cases,
and individual test timeouts from outer job timeouts. Replayed output is not a retry.
Do not classify a timeout as infrastructure solely because the job timed out; inspect test
progress, host/device state, and runner diagnostics. Explain independent summary/check failures
in prose; exclude CI Summary from the failure table.

### 3. Connect failures to the bump

Enumerate each upstream range with `git -C <component-repo> log --oneline <old-sha>..<new-sha>`
and inspect relevant diffs at those SHAs. Use the GitHub compare API if local objects are missing;
account for truncated/paginated results. Inspect tests, fixtures, build configuration, runtime
code, and downstream consumers relevant to each signature. For non-ancestor pointer changes,
describe the divergence rather than treating the range as a linear advance.

Link commits and source lines supporting a causal explanation. Label a commit as confirmed,
suspected, or unrelated based on the evidence. If no commit explains a signature, say so.

### 4. Check historical behavior

Compare earlier attempts and comparable earlier runs, including the previous successful run
for the same component, platform, GPU, and test selection. Record that baseline's artifact
revisions to establish whether it tested the old bump pointer or different code. Verify the job
actually executed the affected tests; a green rollup or skipped job is not a baseline.
Separate persistent failures, pre-existing failures, and failures cleared by retries. A passing
retry does not prove the underlying defect is fixed. State when no comparable baseline exists.

### 5. Check tracking and fixes

Search existing local analysis notes when available, then GitHub issues in TheRock and the
relevant upstream repositories. Search both open and closed issues using distinctive diagnostics
and test names; for example:

```bash
gh issue list -R ROCm/TheRock --state all --search '"<distinctive diagnostic>"'
gh issue list -R ROCm/rocm-systems --state all --search '"<test name>"'
gh issue view <issue-number> -R <owner/repo> --comments
```

Read candidate issues, discussion, and linked fix PRs before claiming coverage. Match each
signature separately and distinguish exact, partial, and related-only tracking. Verify issue
state and fix PR status; check whether a fix is included in the tested revisions. A closed issue
or merged fix alone does not prove this run contains the fix. For an unsuccessful search, say
**No exact issue found** and record the repositories/signatures searched.

## Report

Read [`references/report-table.md`](references/report-table.md) before writing failure tables
in the response and saved report. Use exactly **Failed job | What failed | Tracking**, one row
per failed build or component job, with multiple signatures grouped within its row.

Save `bump-pr-report-<run-id>.md` in the working directory. When comparing or preserving multiple
attempts, use `bump-pr-report-<run-id>-attempt<attempt>.md` to avoid overwriting earlier evidence.
Include:

- **Summary:** PR/run links, attempt and status, analysis timestamp (UTC), failed-job count,
  coverage limits, and tested TheRock/component revisions and bump ranges.
- **Failure Table:** linked job labels, concrete symptoms and counts, retries, and signature-specific
  issue coverage and status.
- **Commits of Interest:** evidence and confidence for candidate commits; keep cause classification
  and historical comparisons outside the three-column table.
- **Tracking Gaps:** uncovered signatures and next actions supported by the evidence, such as
  reproduction, a healthy-host comparison, or a bisect. Recommend reruns without starting them.

## Issue drafts

When asked to draft an issue or provide filing details, read
[`references/issue-draft.md`](references/issue-draft.md). Save the suggested title and body as
`issue-<component>-<signature>-pr<pr-number>.md` in the working directory. Use the reference's
Context, Summary, Failing Job, Failed Tests, and Failure Detail structure. Keep drafts focused
on a shared mechanism and prefer an update draft when an exact issue already exists.
