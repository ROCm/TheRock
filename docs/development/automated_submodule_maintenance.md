# Automated submodule maintenance

Maintainers can use the
[Bump Submodule automation](https://github.com/ROCm/TheRock/actions/workflows/bump_submodules.yml)
workflow to keep TheRock and its upstream repositories working together. It
creates two kinds of pull request:

| Direction        | Pull request destination           | Change                                                                                                                                          |
| ---------------- | ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| **Bump**         | TheRock                            | Advance a submodule pin to an upstream commit.                                                                                                  |
| **Reverse bump** | `rocm-systems` or `rocm-libraries` | Update the TheRock refs used by that repository's CI, with a matching libraries baseline for commit pins or an empty baseline for literal refs. |

Bumps are attempted regularly on `main` and on demand for `main`,
`release/therock-*`, and `release/bkc/therock-*`. Reverse bumps are triggered by
systems or libraries pin changes merged into TheRock's `main`, or manually to
update component CI ahead of the next forward bump. Neither direction merges
automatically.

The workflow manages `rocm-systems`, `rocm-libraries`, `rocgdb`, and `mesa-fork`.
For other submodules, a specific commit, or a change to a tracked branch, see
[manual Git maintenance](git_chores.md).

Choose the procedure for your task:

- [Routine development cycle](#routine-development-cycle)
- [Manual forward bumps](#manual-forward-bumps)
- [Manual reverse bumps](#manual-reverse-bumps)
- [Release branch setup with floating refs](#release-branch-setup-with-floating-refs)

## Routine development cycle

1. Developers merge component changes into the upstream repository, normally
   `develop` in systems and libraries.
1. A scheduled or manually requested forward bump opens a PR advancing that
   repository's submodule pin in TheRock. Maintainers review its integration
   builds and tests, resolve new failures, and merge the bump.
1. The resulting push to TheRock's `main` attempts a reverse bump into that
   repository's `develop`, pinning its CI to the TheRock commit just merged.
   A libraries commit pin requires a validated CI baseline from the merged PR.
1. Component CI maintainers review the reverse bump and merge it after checking
   workflow compatibility and test results. Later component PRs use that
   TheRock revision; a subsequent forward bump picks up the reverse-bump commit.

After a successful reverse-bump attempt, the merge-triggered path attempts the
next forward bump without waiting for the next schedule. Reverse bumps have
no separate cron schedule. A TheRock-only CI change does not trigger one by
itself; use a [manual reverse bump](#manual-reverse-bumps) to pull it upstream.
Rocgdb and mesa participate in forward bumping but do not have reverse bumps.

## Scheduled updates on main

The workflow attempts updates to `main` on this schedule:

| Time (UTC, daily) | Submodules                       |
| ----------------- | -------------------------------- |
| 00:00 and 12:00   | `rocgdb`, `mesa-fork`            |
| 07:00             | `rocm-systems`, `rocm-libraries` |
| 16:00             | `rocm-systems`                   |
| 19:00             | `rocm-libraries`                 |

These are scheduled start times; GitHub may start runs later. UTC times stay
fixed through daylight saving changes.

For `main`, the workflow selects the latest commit on each upstream repository's
default branch, except `rocgdb`, which uses `amd-staging-rocgdb-18`. This selection
is configured in
[`bump_automation.py`](../../build_tools/github_actions/bump_automation.py),
independently of the branch entries in [`.gitmodules`](../../.gitmodules).

Each update opens a separate pull request containing a submodule pin change and
links to the upstream commits and comparison. Maintainers review the changes
and CI results and merge the pull request. The workflow does not merge it.

Creation cadence is different from merge cadence: multiple scheduled attempts
can accumulate while a maintainer investigates CI. A successful main-branch
follow-up also attempts the next bump immediately. A reverse bump merged
upstream becomes part of a later forward bump, continuing the cycle.

## Who reviews the pull requests

The maintainer taking an update through review checks its diff and CI evidence,
coordinates fixes with component owners, and records unresolved failures before
recommending merge. The GitHub App opening a PR does not perform this review.

Use the destination repository's current `CODEOWNERS` for review requests. The
starting points for systems and libraries updates are:

| Pull request                         | Review owners                                                                                                                                              |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Systems or libraries bump in TheRock | [`TheRock-infra-write`](https://github.com/ROCm/TheRock/blob/main/.github/CODEOWNERS)                                                                      |
| Systems reverse bump                 | [`therock-infra-write` and `rocm-systems-reviewers`](https://github.com/ROCm/rocm-systems/blob/develop/.github/CODEOWNERS) for TheRock workflow files      |
| Libraries reverse bump               | [`therock-infra-write` and `rocm-math-lib-build-infra`](https://github.com/ROCm/rocm-libraries/blob/develop/.github/CODEOWNERS) for TheRock workflow files |

Other changed workflow files can have different owners. Involve the affected
component maintainers when a failure needs source-level investigation. Release
maintainers also check that release updates contain the intended cherry-picks.

## Reviewing forward bumps

1. Check the destination branch and upstream comparison. Review all intervening
   changes, including build configuration and workflow changes, rather than
   assuming a one-line pin change has a small effect.
1. Check the CI labels and resulting matrix against the intended coverage.
   Systems changes can affect downstream libraries and framework builds;
   libraries changes need integration testing in TheRock in addition to their
   upstream tests. Release and BKC updates can have different CI selections.
1. Inspect build and test results for the expected platforms, GPU families, and
   variants. Confirm that tests were discovered and executed: a skipped job,
   empty test selection, or timeout is not evidence of passing tests.
1. Account for remaining failures in the PR. Link the run and failed jobs,
   summarize the test or infrastructure failure, and link tracking issues or
   fixes. Compare the exact failure with results at the old pin before calling
   it pre-existing. Investigate new failures and arrange fixes or upstream
   reverts before recommending merge.
1. For a libraries bump, check the `Libraries Baseline Ready` jobs before
   expecting its reverse bump to refresh the baseline. These jobs establish
   build-stage availability, not that the entire bump passed testing.

For examples of failure accounting, see
[TheRock PR #10605](https://github.com/ROCm/TheRock/pull/10605) for systems and
[PR #10565](https://github.com/ROCm/TheRock/pull/10565) for libraries. Their review
comments distinguish known failures, affected components, retries, and results
at the old pin. These are examples of review evidence, not blanket permission
to ignore a failing check.

## Manual forward bumps

Triggering the workflow requires write access to TheRock. The workflow publishes
using GitHub App credentials: `systems-assistant` for systems, rocgdb, and mesa,
and `assistant-librarian` for libraries.

1. Open the workflow and select **Run workflow**.
1. Choose `main` in GitHub's **Use workflow from** selector, or the branch
   containing the automation when testing unmerged changes. This selects the
   workflow code, independently of the branches and refs it will update.
1. Select `operation: forward-bump` (the default).
1. Set `target_branch` to the desired TheRock pull request base. This input is
   separate from the workflow branch selector.
1. Select a `submodule`, or leave it as `all` using the table below.
1. Optionally enable `dry_run` to inspect the proposed diff without creating a
   commit, pushing, or opening a PR. Leave it disabled for a live update.
1. Select **Run workflow**, then inspect the run and, for a live update, the
   generated pull requests.

Leave reverse-only inputs at their defaults: `therock_ref` empty,
`downstream_branch: develop`, and `pin_mode: commit`.

| `target_branch`         | Upstream branch                                 | Meaning of `submodule: all` |
| ----------------------- | ----------------------------------------------- | --------------------------- |
| `main`                  | Default branch, with the rocgdb exception above | All four managed submodules |
| `release/therock-*`     | Same name as `target_branch`                    | Systems and libraries only  |
| `release/bkc/therock-*` | Same name as `target_branch`                    | Systems and libraries only  |

Use `target_branch: main` to request an update before the next scheduled run.
For example, to preview a libraries update with the GitHub CLI:

```bash
gh workflow run bump_submodules.yml --repo ROCm/TheRock --ref main \
  -f operation=forward-bump -f submodule=rocm-libraries \
  -f target_branch=main -f dry_run=true
```

Rerun with `dry_run=false` to publish. The default is `false`, so omitting it
also requests a live run. In these examples, replace `--ref main` with the
automation branch when testing unmerged workflow changes.

## Manual reverse bumps

Use this operation to bring a TheRock CI fix into a component repository
without waiting for another submodule bump to merge. Open the same workflow,
choose the workflow-code branch as above, and select `operation: reverse-bump`.

| Input               | Selection                                                                                               |
| ------------------- | ------------------------------------------------------------------------------------------------------- |
| `submodule`         | Exactly `rocm-systems` or `rocm-libraries`; `all`, `rocgdb`, and `mesa-fork` are unsupported.           |
| `therock_ref`       | TheRock commit, branch, or tag to use; empty defaults to latest `main`.                                 |
| `downstream_branch` | Existing destination branch in the component repository; defaults to `develop`.                         |
| `pin_mode`          | `commit` resolves the requested ref to a fixed SHA; `ref` writes the literal ref. Defaults to `commit`. |
| `target_branch`     | Leave as `main`; this input is for forward bumps and does not select the reverse bump's destination.    |
| `dry_run`           | `true` previews the diff; `false` (default) publishes a PR.                                             |

For routine development, use `pin_mode: commit` and target `develop`. For
example, preview a systems reverse bump to the current TheRock `main`:

```bash
gh workflow run bump_submodules.yml --repo ROCm/TheRock --ref main \
  -f operation=reverse-bump -f submodule=rocm-systems \
  -f therock_ref=main -f downstream_branch=develop \
  -f pin_mode=commit -f dry_run=true
```

Review the resolved SHA and diff in the logs, then rerun with `dry_run=false`
to publish. Run separately for each component repository. A moving branch such
as `main` can resolve to a newer commit between preview and publication; use
the previewed SHA as `therock_ref` to publish that exact revision.

Libraries commit pins must pass the [baseline validation](#libraries-baseline-selection)
even during a dry run. If latest `main` has no eligible baseline, choose a
reviewed TheRock merge commit whose PR has successful Linux and Windows
baseline gates, or wait for those gates. A missing baseline fails the attempt;
it does not preserve the old baseline alongside a new TheRock commit.

A reverse-bump dispatch updates component CI refs only. It does not advance
TheRock's submodule pins or queue the next forward bump. A dry run performs
validation and logs the diff without committing, pushing, creating a PR, or
closing stale PRs. Review a live PR using the
[reverse-bump checklist](#reviewing-reverse-bumps).

## Release branch setup with floating refs

After creating release branches, use reverse bumps to make component CI follow
the matching TheRock release branch. This implements the
[rockrel release setup procedure](https://github.com/ROCm/rockrel/blob/main/docs/release_branches.md#pin-workflow-files-in-component-repositories).
The branch names remain in the workflow files, so later TheRock release fixes
take effect without another PR changing each workflow's SHA.

1. Create and verify the release branches in TheRock and the component
   repositories using the rockrel playbook.
1. Dispatch a reverse bump separately for systems and libraries, using the
   release branch as both `therock_ref` and `downstream_branch`.
1. Set `pin_mode: ref` to keep the branch name literal. Leave `target_branch`
   at `main` and select the workflow-code branch containing the automation.
1. Preview with `dry_run: true`, inspect all workflow and source refs, then
   publish with `dry_run: false` and send the PR for release-maintainer review.

For example, preview libraries CI setup for a BKC release:

```bash
gh workflow run bump_submodules.yml --repo ROCm/TheRock --ref main \
  -f operation=reverse-bump -f submodule=rocm-libraries \
  -f therock_ref=release/bkc/therock-10.3-20261117 \
  -f downstream_branch=release/bkc/therock-10.3-20261117 \
  -f pin_mode=ref -f dry_run=true
```

Repeat for `rocm-systems`. A regular release uses `release/therock-X.Y` in
place of the BKC branch. For each repository, the destination branch must
already exist. Literal ref mode validates the ref's syntax but does not check
whether it exists in TheRock, so verify the spelling and repository yourself
before merging.

Libraries literal ref pins clear `baseline-run-id` and skip baseline lookup:
a fixed run cannot follow a moving branch. Check that the workflows use the
literal ref in both reusable workflow calls and TheRock source checkouts,
preserve other repositories' refs, and run the intended release CI. See the
[release stage-reuse policy](stage_reuse.md#modes) for fresh-build validation.
This sets up workflow refs; it does not create release branches or update
TheRock's submodule pins. Use forward bumps below for later cherry-picks.

## Updating a release branch

Release updates are manually dispatched. Both TheRock and each selected
upstream repository must already contain the target release branch with exactly
the same name. A release update selects that upstream branch's latest commit,
including all changes since TheRock's current pin.

To bring cherry-picks from systems or libraries into a TheRock release:

1. Use the [cherry-picking playbook](cherry_picking_to_release_branches.md) to
   create the upstream release pull requests, or resolve conflicts manually.
1. Review and merge those pull requests into the upstream release branch.
1. Dispatch `operation: forward-bump` from the workflow-code branch, setting
   `target_branch` to the matching TheRock release branch and selecting the
   updated submodule. Use `dry_run` to preview if desired.
1. Review the generated bump pull request's base branch, upstream comparison,
   and CI results, then merge it into TheRock's release branch.

For example, after merging systems cherry-picks into
`release/bkc/therock-10.3-20261117`, request the corresponding TheRock update:

```bash
gh workflow run bump_submodules.yml --repo ROCm/TheRock --ref main \
  -f operation=forward-bump \
  -f target_branch=release/bkc/therock-10.3-20261117 \
  -f submodule=rocm-systems -f dry_run=true
```

Rerun with `dry_run=false` to publish the bump.

Choose `all` when both systems and libraries need updates. Selecting `rocgdb`
or `mesa-fork` explicitly also works for a release, provided that repository
contains the matching release branch.

Release bump branches include the target branch name to keep updates to
different releases separate. The labels `bump-pr:release` and `bump-pr:bkc`
identify the release type. Check the CI labels against the intended release
coverage rather than assuming they match a main-branch bump.

Release merges do not trigger this workflow's main-branch follow-up actions
described below. Close superseded release bump pull requests manually and
cancel their unneeded CI runs.

## Reviewing results and failures

A forward-bump run can report that the pin is already current or that a pull
request for the same target commit is already open. Both are expected outcomes.
When upstream advances again, another run can open another bump pull request.

The workflow applies CI labels for the selected submodule. Check that they were
applied before relying on the PR's test coverage: label failures are logged as
warnings and can leave a successfully created PR without its intended labels.

For a failed run, inspect the scheduled or manually dispatched automation step:

- **Missing branch:** For forward release bumps, check that `target_branch`
  exists in TheRock and every selected upstream repository, including both
  repositories when using `all`. For reverse bumps, check that
  `downstream_branch` exists in the selected component repository.
- **Missing libraries baseline:** Commit pinning requires successful Linux
  and Windows baseline gates. Wait for an eligible run or select a reviewed
  merge commit with those gates, then request a manual reverse bump. Literal
  ref mode has different semantics; use it when the workflow should follow
  that literal ref, not to bypass validation of a commit pin.
- **GitHub API or network failure:** Check for pull requests already created
  before retrying. Updates run sequentially, so earlier updates can succeed
  before a later update fails.
- **Push or PR creation failure:** Inspect the reported bump branch and open
  pull requests before retrying. A branch can remain after PR creation fails;
  duplicate detection only skips an existing open PR.
- **Build or test failure on the bump PR:** Inspect the upstream comparison
  and CI logs. Prefer fixing or reverting the upstream change, then requesting
  another bump. See [patch policy](../../patches/README.md#prefer-upstream-fixes).

## After a main-branch bump merges

A push to `main` changing a monitored submodule triggers follow-up automation.
It closes stale main-targeted bump pull requests based on the previous pin,
cancels their pending or running Actions runs, and deletes their bump branches.

For systems and libraries, it also attempts a reverse bump and, if that
succeeds, attempts the next bump without waiting for the schedule. Rocgdb and mesa updates
only perform stale bump cleanup in this step. Keep manual updates to one
monitored submodule per PR: the push handler processes the first changed
submodule in its configured order.

A separate best-effort step posts breadcrumb comments linking upstream systems,
libraries, and rocgdb pull requests to their integration into TheRock.

## Reverse bumps

Each systems or libraries pin change on TheRock's `main` triggers an attempt to
open an `Update TheRock reference to (<sha>)` pull request in that upstream
repository, targeting `develop`. The selected SHA is the TheRock commit that
changed the pin. An unrelated TheRock commit does not trigger a reverse bump,
and release-branch merges do not trigger this path.

The updater changes pinned TheRock reusable workflows, source checkouts, and
other recognized refs under `.github/`. For libraries it also updates
`therock-ref` in `.github/actions/ci-env/action.yml` and selects a
`baseline-run-id` for [stage reuse](stage_reuse.md).

Automatic reverse bumps use commit pins. Manual reverse bumps can instead use
a different TheRock ref and destination branch, including the literal release
refs described above.

When a new live reverse bump is created, the automation closes older matching
bot PRs targeting the same destination branch that are at least two days old.
Younger PRs remain open to let CI finish. This cleanup happens during creation
of another reverse bump, not on a timer; an older PR can remain open when no
replacement is created. Release-targeted reverse bumps do not close `develop`
PRs.

### Libraries baseline selection

The baseline ID identifies a workflow run in `ROCm/TheRock`, not a job or a run
in `rocm-libraries`. The updater finds the merged forward bump's PR, looks up
`Multi-Arch CI` runs for that PR's head commit, and requires these two checks
from the same run's check suite to have succeeded:

- `Linux::release / Build Multi-Arch Stages / Libraries Baseline Ready`
- `Windows::release / Build Multi-Arch Stages / Libraries Baseline Ready`

Those jobs cover the build stages libraries CI reuses. The run can still be in
progress, or have unrelated test failures, when its reusable build stages are
ready. This is separate from the review of those failures before merge.

If either platform gate is missing or unsuccessful, that run is ineligible.
If no eligible run is found, the libraries reverse bump fails before preparing
or publishing a change, including in dry-run mode. The automation does not
carry forward a potentially incompatible baseline. Systems commit pins need
no libraries baseline; literal ref pins skip lookup and clear the libraries
baseline instead.

A selected TheRock SHA must correspond to a merged PR for this lookup. A
workflow run on an arbitrary branch or a direct push is not a substitute for
that PR's baseline evidence.

### Reviewing reverse bumps

1. Compare the old and new TheRock commits for changes to workflow inputs,
   outputs, permissions, source fetching, containers, and required tool versions.
   Check that the upstream callers remain compatible. Edit callers when a ref
   change alone is insufficient.
1. Inspect every changed ref. Keep reusable workflow pins and TheRock checkout
   refs consistent, including scheduled and ASAN workflows. Verify that each
   commit or literal ref belongs to the repository named on that line. Preserve
   refs for other repositories, even when their names contain `TheRock`.
1. Check that upstream CI exercises the PR's updated workflows and source refs.
   A green check using the base branch's workflow does not validate a changed
   workflow on the PR branch. Run the affected workflow against the PR branch
   when its normal trigger does not test that version.
1. In systems, check the affected TheRock CI and component workflows, including
   container/tool compatibility. In libraries, check the shared CI environment,
   the baseline run, and logs showing which stages were reused or rebuilt.
   Confirm that libraries builds and tests still run. Validate ASAN separately;
   a release build's reusable artifacts do not establish ASAN coverage.
1. Account for failed, cancelled, or unexpectedly skipped jobs as for forward
   bumps. After editing callers or correcting refs, rerun the affected checks
   against the updated PR head before recommending merge.

Two examples show why review must go beyond accepting the generated diff:

- [Systems PR #17815](https://github.com/ROCm/rocm-systems/pull/17815) included
  a container update because the newer LLVM required a newer CMake than the
  existing media build image provided.
- [Libraries PR #17513](https://github.com/ROCm/rocm-libraries/pull/17513)
  received review feedback about a TheRock SHA incorrectly substituted into a
  `TheRock-PR-Bot` ref, even though the bot check was green. The incorrect
  replacement was reported in
  [TheRock issue #10609](https://github.com/ROCm/TheRock/issues/10609).
  Its review also distinguished successful stage reuse from outstanding ASAN
  testing and a timeout observed at the old pin.

For an example of a merged libraries reverse bump updating both refs and the
baseline, see [PR #16855](https://github.com/ROCm/rocm-libraries/pull/16855).

For a failed automatic attempt, inspect the originating TheRock push run and
any branch or PR it already created before rerunning. The push handler can have
completed some actions before failing, and replaying it is not a reverse-only
operation.

The implementation is in
[`bump_submodules.yml`](../../.github/workflows/bump_submodules.yml) and
[`bump_automation.py`](../../build_tools/github_actions/bump_automation.py).
Release dispatch support was added in
[PR #9708](https://github.com/ROCm/TheRock/pull/9708) following
[issue #9596](https://github.com/ROCm/TheRock/issues/9596).

<!-- Generated with Codex -->
