# Skills

This directory holds reusable "skills" — structured guidance and tooling that an AI coding
assistant can load on demand, and that humans can read directly. The
skills here cover **pull-request quality and CI failure analysis**: helping PRs land traceable,
tested, and safe to merge, and explaining failures in the runs that test them.

These skills are **advisory**. They help you author, review, and pre-merge gate a PR, but they do not
approve or block on their own and never post to GitHub or Jira without your explicit approval.

## PR-quality skills

| Skill                                        | Use it when                                                                                                                                                                                                                                                                                                                                                                                 |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`rocm-pr-quality/`](rocm-pr-quality/)       | Authoring, reviewing, or pre-merge gating **any** ROCm-library PR. This is the library-agnostic base — always start here. See [`SKILL.md`](rocm-pr-quality/SKILL.md) and the detailed rubric in [`reference.md`](rocm-pr-quality/reference.md).                                                                                                                                             |
| [`therock-pr-quality/`](therock-pr-quality/) | A PR touches **TheRock build repo**: the superbuild / `cmake/` / `THEROCK_ENABLE_*` options, submodules and patches, `artifact-*.toml` / `BUILD_TOPOLOGY.toml`, or reusable CI workflows. Extends the base — read the base first. See [`SKILL.md`](therock-pr-quality/SKILL.md). For reviewing any TheRock PR, including self-review, also see [`review.md`](therock-pr-quality/review.md). |

Each skill exposes four actions you invoke in one sentence:

- **Author assist** — "help me write a PR worth reviewing."
- **Review assist** — "help me review this PR well."
- **Pre-merge gate** — "is it actually safe to press merge right now?"
- **Check attestation** — "has this PR been reviewed by the skill?"

Component repositories add their own thin overlays on top (for example, `hipblaslt-pr-quality` in
`rocm-libraries`). Overlays may tighten but never weaken the base rules.

The base skill also carries a writing guide,
[`prose-style-context.md`](rocm-pr-quality/prose-style-context.md), for PR descriptions, review
comments, and handoffs. The author and review actions apply it when they draft or critique a
description.

## PR labeling skills

| Skill                            | Use it when                                                                                                                                                                                                                                                                                                       |
| -------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`pr-ci-labels/`](pr-ci-labels/) | Choosing the CI labels a PR should carry (the smallest set that safely tests the change), or checking a PR's labels and which labels its CI runs used. Standalone; the PR-quality skills can call it. See [`SKILL.md`](pr-ci-labels/SKILL.md) and the label rules in [`reference.md`](pr-ci-labels/reference.md). |

The label list itself stays in TheRock's
[`ci_behavior_manipulation.md`](../docs/development/ci_behavior_manipulation.md); the skill reads it
rather than keeping a copy.

## CI failure analysis skills

| Skill                                                    | Use it when                                                                                                                                                                                                                                          |
| -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`therock-bump-pr-analysis/`](therock-bump-pr-analysis/) | Investigating failed CI on a TheRock submodule bump PR. Identifies tested revisions, maps failure signatures to upstream commits, checks history and issue coverage, and saves a linked report. See [`SKILL.md`](therock-bump-pr-analysis/SKILL.md). |

This skill stands alone. Its [report template](therock-bump-pr-analysis/references/report-table.md)
uses **Failed job | What failed | Tracking**. Its
[issue-draft guide](therock-bump-pr-analysis/references/issue-draft.md) applies when filing details
are requested.

For example: "Use `skills/therock-bump-pr-analysis/SKILL.md` to analyze the failures on TheRock
bump PR #12345" (replace the example number with the actual PR). You can also supply a workflow
run or job URL. The skill discovers the remaining context and saves the report locally.

## Related automated check

[`therock_pr_bot/`](therock_pr_bot/) is the **enforcement** counterpart to the advisory skills: an
automated policy check (branch-name convention, Conventional Commits PR title, and similar) defined in
[`policy.yml`](therock_pr_bot/policy.yml). [`FAQ.md`](therock_pr_bot/FAQ.md) explains what each check
means and how to fix a failure.

## See also

- [`CONTRIBUTING.md`](../CONTRIBUTING.md) — contribution workflow and PR process.
- [`docs/development/style_guides/`](../docs/development/style_guides/) — the canonical Bash, CMake,
  GitHub Actions, and Python style guides the skills defer to.
