# GitHub issue draft format

Use [ROCm/TheRock #6476](https://github.com/ROCm/TheRock/issues/6476) as the reference structure for issue drafts. Preserve its core headings; adapt the detail to the failure rather than copying its counter-specific content.

- Start with a suggested title identifying the component and concrete symptom.
- **Context:** link the run and bump PR; identify attempt, platform, GPU families, component/shard, exact tested revisions and bump range.
- **Summary:** state the observed failure, scope and impact. Distinguish a confirmed source/test regression from an unresolved product or infrastructure hypothesis.
- **Failing Job:** use `### Job — <component/platform/GPU/shard>` with URL, runner and exit result when known. For one shared signature across many jobs, show one representative job in detail and link the others with per-job counts and retry outcomes.
- **Failed Tests:** use the issue's `Test Name | Status` table. This is distinct from the analysis report's required `Failed job | What failed | Tracking` table.
- **Failure Detail — \<test/signature>:** quote short, actual causal excerpts in fenced code blocks; include UTC timestamps and source locations where useful. Remove ANSI escapes and clearly mark omitted context. Separate first execution, automatic retry, fixture Not Run results and outer timeouts; replayed diagnostic output is not a retry.
- Add **Cause / Commit Evidence**, **Historical Behavior**, and **Proposed Fix / Expected Behavior** when evidence supports them. Link exact commits and source paths, label suspected causes, and identify whether existing tracking is exact or related and OPEN/CLOSED. Supply reproduction steps only when supported; mark commands not run locally.

Keep each draft focused on a shared failure mechanism. Use an existing exact issue for an update draft when appropriate; do not conflate unrelated signatures or automatically create duplicates. Save Markdown locally when drafting is requested; publishing requires an explicit user instruction to publish.
