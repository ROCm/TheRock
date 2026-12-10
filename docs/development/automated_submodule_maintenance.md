# Automated submodule maintenance

Maintainers can use the
[Bump Submodule automation](https://github.com/ROCm/TheRock/actions/workflows/bump_submodules.yml)
workflow to open pull requests updating TheRock's submodule pins. It attempts
regular updates on `main` and supports on-demand updates to `main`,
`release/therock-*`, and `release/bkc/therock-*`.

The workflow manages `rocm-systems`, `rocm-libraries`, `rocgdb`, and `mesa-fork`.
For other submodules, a specific commit, or a change to a tracked branch, see
[manual Git maintenance](git_chores.md).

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

## Running the workflow on demand

Triggering the workflow requires write access to TheRock. The workflow publishes
using GitHub App credentials: `systems-assistant` for systems, rocgdb, and mesa,
and `assistant-librarian` for libraries.

1. Open the workflow and select **Run workflow**.
1. Leave GitHub's **Use workflow from** branch selector on `main` to use the
   current automation code.
1. Set `target_branch` to the desired TheRock pull request base. This input is
   separate from the workflow branch selector.
1. Select a `submodule`, or leave it as `all` using the table below.
1. Select **Run workflow**, then inspect the run and generated pull requests.
   A dispatch publishes changes immediately; there is no dry-run input.

| `target_branch`         | Upstream branch                                 | Meaning of `submodule: all` |
| ----------------------- | ----------------------------------------------- | --------------------------- |
| `main`                  | Default branch, with the rocgdb exception above | All four managed submodules |
| `release/therock-*`     | Same name as `target_branch`                    | Systems and libraries only  |
| `release/bkc/therock-*` | Same name as `target_branch`                    | Systems and libraries only  |

Use `target_branch: main` to request an update before the next scheduled run.
For example, to request a libraries update with the GitHub CLI:

```bash
gh workflow run bump_submodules.yml --repo ROCm/TheRock --ref main \
  -f target_branch=main -f submodule=rocm-libraries
```

## Updating a release branch

Release updates are manually dispatched. Both TheRock and each selected
upstream repository must already contain the target release branch with exactly
the same name. A release update selects that upstream branch's latest commit,
including all changes since TheRock's current pin.

To bring cherry-picks from systems or libraries into a TheRock release:

1. Use the [cherry-picking playbook](cherry_picking_to_release_branches.md) to
   create the upstream release pull requests, or resolve conflicts manually.
1. Review and merge those pull requests into the upstream release branch.
1. Dispatch the bump workflow from `main`, setting `target_branch` to the
   matching TheRock release branch and selecting the updated submodule.
1. Review the generated bump pull request's base branch, upstream comparison,
   and CI results, then merge it into TheRock's release branch.

For example, after merging systems cherry-picks into
`release/bkc/therock-10.3-20261117`, request the corresponding TheRock update:

```bash
gh workflow run bump_submodules.yml --repo ROCm/TheRock --ref main \
  -f target_branch=release/bkc/therock-10.3-20261117 \
  -f submodule=rocm-systems
```

Choose `all` when both systems and libraries need updates. Selecting `rocgdb`
or `mesa-fork` explicitly also works for a release, provided that repository
contains the matching release branch.

Release bump branches include the target branch name to keep updates to
different releases separate. Pull requests receive `bump-pr:release` or
`bump-pr:bkc` alongside the configured CI labels.

Release merges do not trigger this workflow's main-branch follow-up actions
described below. Close superseded release bump pull requests manually and
cancel their unneeded CI runs.

## Reviewing results and failures

A successful run can report that the pin is already current or that a pull
request for the same target commit is already open. Both are expected outcomes.
When upstream advances again, another run can open another bump pull request.

The workflow applies CI labels for the selected submodule. Check that they were
applied before relying on the PR's test coverage: label failures are logged as
warnings and can leave a successfully created PR without its intended labels.

For a failed run, inspect the scheduled or manually dispatched automation step:

- **Missing branch:** Check that `target_branch` exists in TheRock and every
  selected upstream repository, including both repositories when using `all`.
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

For systems and libraries, it also opens an upstream pull request updating
references to TheRock and attempts to create the next bump without waiting for
the schedule. Libraries reference updates can include a CI baseline run for
[stage reuse](stage_reuse.md). If no suitable run is found, the existing
baseline value is preserved. Rocgdb and mesa updates only perform stale bump
cleanup in this step.

A separate best-effort step posts breadcrumb comments linking upstream systems,
libraries, and rocgdb pull requests to their integration into TheRock.

The implementation is in
[`bump_submodules.yml`](../../.github/workflows/bump_submodules.yml) and
[`bump_automation.py`](../../build_tools/github_actions/bump_automation.py).
Release dispatch support was added in
[PR #9708](https://github.com/ROCm/TheRock/pull/9708) following
[issue #9596](https://github.com/ROCm/TheRock/issues/9596).

<!-- Generated with Codex -->
