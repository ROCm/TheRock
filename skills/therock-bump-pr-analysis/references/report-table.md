# Bump PR Failure Report Table Template

Always use this three-column format in responses and saved Markdown reports, matching [TheRock PR #10229's reference comment](https://github.com/ROCm/TheRock/pull/10229#issuecomment-7124592899). Replace placeholders with observed evidence.

| Failed job                                                                                          | What failed                                                                                                                                                                            | Tracking                                                                                                                                    |
| --------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| [Linux gfx110X-all rocprofiler-sdk](https://github.com/ROCm/TheRock/actions/runs/RUN_ID/job/JOB_ID) | First CTest pass: FAILED_COUNT of TEST_COUNT failed. Name the primary failed tests and quote their causal diagnostics. Describe dependent Not Run cases and retry outcomes separately. | Counters: [TheRock #ISSUE_NUMBER](https://github.com/ROCm/TheRock/issues/ISSUE_NUMBER) **OPEN**. Other signature: **No exact issue found**. |

- Use one row per failed build or component job, even when that job has several distinct failure groups. Link the job label and include platform, GPU and component when applicable; include shard when useful.
- In **What failed**, distinguish first pass from retry, actual test failures from dependent Not Run cases, and individual test timeouts from outer job timeouts. Include short UTC evidence when useful; keep long log excerpts in the supporting analysis.
- In **Tracking**, label each issue's covered signature and show **OPEN**, **CLOSED**, or a linked fix PR's verified status. Identify partial coverage and related-only issues explicitly. Use **No exact issue found** for uncovered signatures; never imply that one issue explains the entire job merely because some test names overlap.
- Never include CI Summary in a failure table, even when it fails. Describe any relevant summary-job status or independent failure in prose outside the table.
- Keep suspected commits, infrastructure/product classification, uncertainty and next actions outside the table, in the surrounding analysis and the **Commits of Interest** and **Tracking Gaps** sections required by `SKILL.md`.

## Row grouping and cell content

- **Group rows by root cause.** Many jobs often fail for one reason, for example 7 jobs on one broken host. Prefix each **What failed** cell with a bold cause tag such as `**[A: <short label>]**` or `**[B: <short label>]**`. Put failures caused by the bump first and mark them in the tag, for example `**[A: MIOpen exit hang, BUMP]**`. Order the remaining groups from largest to smallest. Do not add a column for the group.
- **Explain the grouping above the table** in one or two sentences, and name which groups are attributed to the bump and which are host, pool, or pre-existing test issues.
- **Keep cells short.** One or two sentences per cell: the root symptom, the host, and whether it repeated across attempts. Refer to attempts as a1, a2, a3 and give the host per attempt, for example "`DT144` (a1, a2), `DT142` (a3)". Put long evidence (test lists, log excerpts, per-host and timing tables) in the group details sections of the report or in the issue draft.
- **State the source repository** of every failing component that is not built from the bumped repository, for example "Source: rocm-systems (`projects/hip-tests`)" or "Source: ROCm/libhipcxx (TheRock submodule `math-libs/libhipcxx`)", and say "**source not changed by this bump**" when its revision is unchanged. Take the source from `EXTERNAL_SOURCE_DIR` in TheRock's CMake or from `.gitmodules`. Inspect bumped dependencies and runtime interactions before concluding that the component is unaffected; unchanged source can still consume changed code.
- **Name broken machines by host name** (for example `SHARK64-CI`), not by runner pool or ephemeral runner instance. Use full runner instance names only where a specific job is meant.
- **Tracking cells:** cite only issues that match the observed signature, never loosely related ones. When an issue links a fix PR, including a draft, list it, for example "proposed fix rocm-systems #17623 **DRAFT PR**". While the user is filing an issue, write **Issue in progress** and replace it with the link once it is filed. Keep **Tracking Gaps** in sync with the table and move filed issues to a **Filed** list.

## Runner health table

Add this optional section when reruns cleared many failures or several jobs share a broken host. Start with one sentence on how many failed jobs across which attempts were classified, and by what (host, failing step, signature). Then use these parts:

- **Broken single hosts:** one row per host in the table below. Add platform and GPU family to the host cell. Start the **Jobs** cell with the job count, then link the jobs grouped by attempt. In **Signature**, give the evidence that the host is at fault, for example that the same binary passed on other hosts, and the failure times when a host fix was reported.
- **Lost runners (no log):** hosts and jobs with "The self-hosted runner lost communication with the server".
- **Pool-wide, not tied to one host:** clusters by pool and UTC time window, with the number of distinct hosts and whether the jobs passed on rerun. A pool row may also go in the table when its jobs share one signature.
- **Test-level, not runner:** flakes that hit several unrelated hosts, each with its tracking. Name the most likely real intermittent test issue among the cleared failures.

List broken hosts without an issue under **Tracking Gaps**.

| Host                          | Jobs                                                                                                                                                              | Signature                                       | Tracking                 |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- | ------------------------ |
| `HOST_NAME` (Windows gfx120X) | 2. a1: [miopen 3/4](https://github.com/ROCm/TheRock/actions/runs/RUN_ID/job/JOB_ID); a2: [hipfft](https://github.com/ROCm/TheRock/actions/runs/RUN_ID/job/JOB_ID) | Driver/GPU sanity step fails; no GPU enumerated | **No exact issue found** |
