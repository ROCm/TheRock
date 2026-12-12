# Contributing to TheRock

We are enthusiastic about contributions to our code and documentation. Please
feel free to file issues where documentation or functionality is lacking or,
even better, volunteer to contribute to help close these gaps!

## Developer policies

These policies apply to all forms of activity and engagement in this project.

> [!IMPORTANT]
> AMD employees must also follow the ROCm open source software
> contributing policies at http://u.amd.com/rocm-oss-policies.

### Project governance

See
[ROCm Project Governance](GOVERNANCE.md),
which also defines the code of conduct.

### Licensing

Code contributions to this project are covered under the terms of the
[LICENSE](LICENSE) file.

### Communication channels

TheRock uses **GitHub** as the source of truth for all issue tracking, project
planning, and code contributions. This makes it easy for developers across
companies to observe the project and contribute. We also leverage an open source
stack for our development tools and infrastructure so that forks and downstream
projects can benefit too.

We are also active on the
[AMD Developer Community Discord Server](https://discord.com/invite/amd-dev)
in channels like `#therock-contributors` and `#rocm-build-install-help`.

<!-- - TODO: link to AMD internal comms channels via a u.amd.com link -->

### AI tool use policy

We allow the use of AI tools to help author issues, pull requests, reviews,
comments, and more.

While we don't have a formal AI tool use policy in the ROCm GitHub organization
at the moment, we are actively monitoring contribution patterns and take
inspiration from policies in neighboring ecosystem projects:

- https://llvm.org/docs/AIToolPolicy.html
- https://github.com/pytorch/pytorch/blob/main/AI_POLICY.md

Of particular note, from the LLVM AI Tool Use Policy:

> The contributor is always the author and is fully accountable for their
> contributions. Contributors should be sufficiently confident that the
> contribution is high enough quality that asking for a review is a good use of
> scarce maintainer time, and they should be able to answer questions about
> their work during review.

When posting significant portions of AI-generated content on issues or pull
requests, we also encourage contributors to clearly disclose which sections
of a comment are human or AI-generated (e.g. using a code or quote block, or
by posting the output to https://gist.github.com/) along with accompanying
human commentary explaining the relevance and accuracy of the content.

> [!TIP]
> If you use an AI coding assistant, this repository includes several PR-quality
> "skills" that help you author and review changes. See
> [`skills/`](/skills/) for the full index:
>
> - [`skills/rocm-pr-quality/`](/skills/rocm-pr-quality/): the ROCm-wide base
>   (start here).
> - [`skills/therock-pr-quality/`](/skills/therock-pr-quality/): TheRock overlay
>   for changes to this specific repository.

### Branch creation policy

Most contributions from AMD employees should be made via branches in the shared
repository and not personal forks according to the
http://u.amd.com/rocm-oss-contributing policy. Branches in the shared repository
benefit from code security scanning, code quality tooling, and easier
collaboration.

<!-- TODO: u.amd.com shortlink to a page explaining how to get write access -->

For external contributors, PRs from forks are of course accepted and most
workflows are compatible with this contribution model.

> [!NOTE]
> One notable exception is that GitHub Actions workflows using our self-hosted
> runners can only be triggered using
> [workflow_dispatch](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow)
> from branches in the shared repository, so if a change requires more extensive
> testing than what our standard CI workflows provide then a branch in the
> shared repository may need to be created.

### Branch naming policy

Branches in personal forks can use any name.

Branches created in the shared repository should match one of these patterns so
branches are easily sortable and can be audited by repository maintainers:

| Branch name pattern                      | Example                          |
| ---------------------------------------- | -------------------------------- |
| `users/[USERNAME]/[feature-or-bug-name]` | `users/cooldeveloper/my-feature` |
| `shared/[feature-or-bug-name]`           | `shared/kpack-integration`       |

A few exceptions are granted for automation and some subproject-specific branch
naming conventions:

- `bump-*`
- `revert-*`
- `dependabot/**/*`
- `copilot/**/*`
- `compiler-*`
- `amd-compiler-*`
- `amd/dev/**/*`
- `amd/staging/**/*`

Additionally, a few long-lived branches exist using other patterns:

- [`main`](https://github.com/ROCm/TheRock/tree/main)
- [`release/*`](https://github.com/ROCm/TheRock/branches/all?query=release%2F)
- [`compiler/amd-staging`](https://github.com/ROCm/TheRock/tree/compiler/amd-staging)

Branch naming is enforced via a
[branch protection ruleset](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/about-rulesets)
that restricts branch creation (specifically [this ruleset](https://github.com/ROCm/TheRock/settings/rules/18327486)
for maintainers).

## Development workflows and contributing guide

### Finding an issue to work on

If you want to contribute but don't have a specific problem in mind, the
[issue tracker](https://github.com/ROCm/TheRock/issues) is the best place to
start. These two labels mark work we hope someone outside the core team will
pick up:

| Label                                                                                                                 | What it means                                                                                                        |
| --------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| [`help wanted`](https://github.com/ROCm/TheRock/issues?q=is%3Aissue+state%3Aopen+label%3A%22help+wanted%22)           | Understood well enough for someone outside the core team to pick up, and no maintainer is working on it. Start here. |
| [`good first issue`](https://github.com/ROCm/TheRock/issues?q=is%3Aissue+state%3Aopen+label%3A%22good+first+issue%22) | Small in scope and unlikely to need wide-ranging changes across the build. Usually also carries `help wanted`.       |

Triaged issues carry other labels you can combine with those two to find
something in an area you already know:

- `status: *` shows how far along an issue is. `status: assessed` means the root
  cause is already known.
- `project: *`, `gfx*`, `platform: *`, and `ecosystem: *` identify the affected
  component, GPU family, host platform, and downstream project.
- `build issue`, `CICD`, `documentation`, and `test-debt` are good places to look
  for contributions that don't need specific GPU hardware.

> [!TIP]
> Don't have the hardware to reproduce an issue? A precise reproduction, a
> narrowed-down regression range, or better diagnostics are valuable
> contributions on their own.

If an issue is missing information you need, or you think it deserves one of the
labels above, say so in the thread and a maintainer will take another look.

#### Do I need to ask before working on an issue?

No, but please comment on the issue to say you are picking it up so others don't
duplicate your effort. We don't lock issues to one person, and an existing
assignee doesn't stop you from opening a pull request. If multiple pull requests
address the same issue, we take the highest quality one (or the first one, if
they are comparable).

> [!NOTE]
> Issues without `help wanted` are still fair game, but they may already be in
> progress internally or blocked on an upstream change, so ask first. Some
> issues filed here are ultimately bugs in a component that TheRock builds from
> a submodule, in which case the fix belongs in that repository instead.

When your change is ready, follow
[Creating pull requests](#creating-pull-requests).

### Using GitHub Issues for bug reporting

Before filing a new issue, please search through
[existing issues](https://github.com/ROCm/TheRock/issues) to make sure your issue hasn't
already been reported.

General issue guidelines:

- Use your best judgement for new issue creation. If you find a similar open (or
  closed) issue already reported, upvote the issue and leave a comment with
  any new details, such as how you reproduced it.
- When filing an issue, be sure to provide as much information as possible,
  including reproduction steps and complete script output so we can triage
  efficiently.
- Check your issue regularly, as we may require additional information to
  resolve the issue.

### Using GitHub Issues for feature development

Discussion about new features is welcome via

- Filing a [GitHub issue](https://github.com/ROCm/TheRock/issues)
- Posting a [GitHub discussion](https://github.com/ROCm/TheRock/discussions)
- Reaching out [on Discord](https://discord.com/invite/amd-dev)

> [!TIP]
> When planning complex changes, please solicit feedback and announce your
> intent to work on a pull request early in development, as this gives other
> contributors time to offer advice and avoid duplicating effort.

### Contributing via GitHub pull requests

To keep code quality high across the project, we hold pull requests to the
following standards:

| Check description                     | Enforced via                                                                                                                                     | Details                                                                                                                                                                                                   |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ✅ Code style guidelines              | <ul><li>Manual code review</li></ul>                                                                                                             | <ul><li>[Coding style guides](#coding-style-guides)</li></ul>                                                                                                                                             |
| ✅ Branch naming patterns             | <ul><li>Repository ruleset</li></ul>                                                                                                             | <ul><li>[Branch naming policy](#branch-naming-policy)<br>(`users/USERNAME/feature-name`)</li></ul>                                                                                                        |
| ✅ Pull requests should link an issue | <ul><li>[`rocm-pr-bot-scan.yml`](/.github/workflows/rocm-pr-bot-scan.yml)</li></ul>                                                              | <ul><li>[`pull_request_template.md`](/.github/pull_request_template.md)</li><li>Policy Bot [`FAQ.md`](https://github.com/ROCm/TheRock-PR-Bot/tree/main/docs/ROCM_PR_BOT_FAQ.md#-pr-description)</li></ul> |
| ✅ Lint pre-commit checks             | <ul><li>[`pre-commit.yml`](.github/workflows/pre-commit.yml)</li></ul>                                                                           | <ul><li>[pre-commit checks](#pre-commit-checks)</li></ul>                                                                                                                                                 |
| ✅ Changes should be tested           | <ul><li>[`unit_tests.yml`](.github/workflows/unit_tests.yml)</li><li>[`rocm-pr-bot-scan.yml`](/.github/workflows/rocm-pr-bot-scan.yml)</li></ul> | <ul><li>[`TESTING.md`](/TESTING.md)</li><li>[`docs/development/adding_tests.md`](docs/development/adding_tests.md)</li></ul>                                                                              |
| ✅ Security scans                     | <ul><li>[`security_scan_pr.yml`](/.github/workflows/security_scan_pr.yml)</li></ul>                                                              | <ul><li>[Security scanners](#security-scanners)</li></ul>                                                                                                                                                 |

> [!NOTE]
> The PR Policy Bot is now centralized in
> [`ROCm/TheRock-PR-Bot`](https://github.com/ROCm/TheRock-PR-Bot) and called
> via [`rocm-pr-bot-scan.yml`](/.github/workflows/rocm-pr-bot-scan.yml). For
> more information see the
> [ROCm PR Bot FAQ](https://github.com/ROCm/TheRock-PR-Bot/tree/main/docs/ROCM_PR_BOT_FAQ.md).

#### Testing practices

Project testing practices are documented in [TESTING.md](/TESTING.md).

#### Coding style guides

We have project-wide style guides with recommendations to follow at
[`docs/development/style_guides/`](/docs/development/style_guides/):

- [Bash Style Guide](/docs/development/style_guides/bash_style_guide.md)
- [CMake Style Guide](/docs/development/style_guides/cmake_style_guide.md)
- [GitHub Actions Style Guide](/docs/development/style_guides/github_actions_style_guide.md)
- [Python Style Guide](/docs/development/style_guides/python_style_guide.md)

Improvements to the style guides are welcome, particularly for common patterns
observed across multiple commits.

> [!TIP]
> These style guides are intended for both human developers _and_ AI agents.
>
> The repository's [`AGENTS.md`](/AGENTS.md) references them, as do the
> PR-quality skills for AI agents under [`skills/`](/skills/). Following these
> guides during agent-driven development can help produce higher-quality
> contributions that are easier for maintainers to review.

#### Linking pull requests to GitHub issues

All pull requests should be associated with at least one GitHub issue.

This lets reviewers see the context for contributions, helps link bugs and their
fixes together, and helps with release planning. See also the
[Using GitHub Issues for bug reporting](#using-github-issues-for-bug-reporting)
and
[Using GitHub Issues for feature development](#using-github-issues-for-feature-development)
sections above.

- The repository [`pull_request_template.md`](/.github/pull_request_template.md)
  has a section for this.
- Our PR Policy Bot enforces this by checking for references in the pull request
  description such as:
  ```markdown
  Fixes https://github.com/ROCm/TheRock/issues/123
  ```
  See the ["PR Description" section of the ROCm PR Bot FAQ](https://github.com/ROCm/TheRock-PR-Bot/tree/main/docs/ROCM_PR_BOT_FAQ.md#-pr-description) for full details.
- Contributions by AMD employees may also/instead reference a JIRA ID, though
  GitHub issues are preferred for open source development.
- Exceptions may be granted on a case-by-case basis via the PR Policy Bot.

#### pre-commit checks

We use [pre-commit](https://pre-commit.com/) to run automated "hooks" like lint
checks and formatters on each commit. See the list of hooks we currently
run at [`.pre-commit-config.yaml`](.pre-commit-config.yaml). Contributors are
encouraged to download pre-commit and run it on their commits before sending
pull requests for review.

> [!TIP]
> The pre-commit tool can also be "installed" as a git hook to run automatically
> on every `git commit`.

For example:

```bash
# Download (note: this is already included in requirements.txt).
pip install pre-commit

# Run locally on staged files.
pre-commit run

# Run locally on all files.
pre-commit run --all-files

# Install the git hook.
pre-commit install

# Run the markdown link checker (manual stage, not run on commit).
pre-commit run --hook-stage manual --all-files lychee
```

The `lychee` hook checks that repo-relative markdown links resolve to files that
exist. It is confined to the `manual` stage because it downloads a `lychee`
binary on first run, which the other hooks do not need.

#### Security scanners

Separately from the correctness checks above, we scan the repository for
secrets, unsafe Python, workflow vulnerabilities, and image
misconfigurations. These run in CI via
[`security_scan_pr.yml`](/.github/workflows/security_scan_pr.yml), which calls
the shared [`ROCm/rocm-security-gh`](https://github.com/ROCm/rocm-security-gh)
reusable workflow. See
[the security scanning section in `TESTING.md`](/TESTING.md#therock-feature-area-security-scanning)
for how the two security workflows fit together.

Each scanner is runnable locally against the same configuration CI uses, which
is faster than pushing a commit to see what CI says. The configurations live in
[`build_tools/scan_tools/`](/build_tools/scan_tools/):

```bash
# Secrets, over the full git history (installed separately, see gitleaks docs).
gitleaks detect --source . --config build_tools/scan_tools/gitleaks.toml \
  --redact --verbose --no-banner

# Secrets, working tree only. Much faster, and usually what you want locally.
gitleaks detect --source . --config build_tools/scan_tools/gitleaks.toml \
  --redact --no-banner --no-git

# Unsafe patterns in Python (pip install bandit).
bandit --ini build_tools/scan_tools/bandit.ini \
  --configfile build_tools/scan_tools/bandit.yml --severity-level low \
  --recursive .

# GitHub Actions workflow vulnerabilities (pip install zizmor).
zizmor --persona regular --config build_tools/scan_tools/zizmor.yml .

# Dockerfile misconfigurations and dependency vulnerabilities (see trivy docs).
trivy fs --config build_tools/scan_tools/trivy.yml \
  --severity LOW,MEDIUM,HIGH,CRITICAL --scanners misconfig,vuln .
```

> [!NOTE]
> These commands report every severity, while CI only fails on `HIGH` (and
> `CRITICAL` for trivy). Expect more output locally than a red CI check implies.
>
> The commands also scan the whole repository, while pull request runs default
> to scanning only what the pull request changed. A full-history `gitleaks` run
> in particular reports pre-existing findings that the pull request check does
> not.

CodeQL is not in the list above because it needs the CodeQL CLI and a built
database; it runs in CI only, configured by
[`build_tools/scan_tools/codeql.yml`](/build_tools/scan_tools/codeql.yml).

#### Using draft pull requests

If you are not looking for a review on a pull request yet, please mark that pull
request as a draft:

- GitHub Docs: [Creating a pull request](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request)

  ![create_pr_as_draft](docs/assets/github_pr_create_as_draft.png)

- GitHub Docs: [Changing the stage of a pull request](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/changing-the-stage-of-a-pull-request)

> [!WARNING]
> Reviews from CODEOWNERS are automatically requested
> for non-draft pull requests, see
> [About code owners](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-code-owners).
>
> If a pull request modifies files covered under
> [`CODEOWNERS`](/.github/CODEOWNERS), such as the `rocm-libraries` submodule,
> maintainers will be asked to review the changes. If a pull request is only
> intended to be used for testing, please mark it as a draft to limit
> review request notifications.

Multi-Arch CI skips builds and tests on draft pull requests, and its summary
check fails on purpose so a run that tested nothing never passes a required
check. Marking a pull request ready for review starts a full run, and adding the
`ci:run-on-draft` label runs CI while the pull request stays a draft. See
[Draft pull requests](docs/development/ci_behavior_manipulation.md#draft-pull-requests).

#### Requesting a code review

When you are ready for a review, please:

1. Mark the PR as "ready for review" if it was a draft:

   ![mark_pr_as_ready](docs/assets/github_pr_mark_as_ready.png)

1. Request a review from a reviewer or maintainer (GitHub Docs:
   [Requesting a pull request review](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/requesting-a-pull-request-review))

   ![request_reviewers](docs/assets/github_pr_request_reviewers.png)

   You can check the git history to see who recently authored or approved PRs in
   the same files or folders:

   - CODEOWNERS
     - GitHub Docs: [About code owners](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-code-owners)
     - [`.github/CODEOWNERS`](/.github/CODEOWNERS)
   - Checking history
     - GitHub Docs: [Viewing and understanding files](https://docs.github.com/en/repositories/working-with-files/using-files/viewing-and-understanding-files)
     - GitHub Docs: [Differences between commit views](https://docs.github.com/en/pull-requests/committing-changes-to-your-project/viewing-and-comparing-commits/differences-between-commit-views)

#### Responding to review feedback and re-requesting review

After addressing review feedback, please
[re-request review](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/requesting-a-pull-request-review#requesting-reviews-from-collaborators-and-organization-members)
to ensure that your pull request shows up for reviewers on dashboards such
as <https://github.com/pulls/reviews>:

![rerequest_review](docs/assets/github_pr_rerequest_review.png)

#### Merging approved changes

Once a pull request has been approved, pull request authors with write access
can merge their own changes, typically using the "squash and merge" strategy
(see
[Pull request merges](https://docs.github.com/en/pull-requests/reference/pull-request-merges))
with the pull request description as the commit message. Contributors without
write access can request that a maintainer merge on their behalf.
