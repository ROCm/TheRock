# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests validating how workflows call the Quartz `notify_quartz` action.

Quartz (https://github.com/ROCm/Quartz) classifies each notification by its
`reporting_workflow` and expects one `started` and one `completed` call per
workflow file. Therefore, a workflow either does not call `notify_quartz` at
all, or calls it exactly twice:

- once with `run_phase: started`
- once with `run_phase: completed`

Both calls must pass the workflow's own filename as `reporting_workflow`.

Like Quartz, this test counts the call sites in each workflow file, not the
notifications sent at runtime (e.g. a matrix job sends a pair per matrix entry).

Quartz checks the same rules, but only against a snapshot of this repository
that is refreshed manually, so a mistake can go unnoticed for weeks. The
extraction and these rules mirror the Quartz counterparts, so keep them in sync:

- `notify_quartz_calls` in
  `scripts/receive_therock/tests/therock_data/refresh_rock_workflow_inventory.py`
- `_notify_quartz_offenders` in
  `scripts/receive_therock/tests/therock_workflow_registry_test.py`

In addition, and not checked by Quartz, the `completed` call must run even when
a job fails or the run is cancelled, or Quartz never learns that the run ended.
Therefore, it needs `always()` in its step `if:`, or it must be the first step of a job with
`always()` in its `if:`.

If you are unsure whether or how a workflow should report to Quartz, contact
the Quartz admins: https://github.com/orgs/ROCm/teams/quartz-admins
"""

from dataclasses import dataclass
import re
import unittest

from workflow_utils import WORKFLOWS_DIR, load_workflow

_NOTIFY_QUARTZ_ACTION = "actions/notify_quartz"
# Matches `${{ env.NAME }}` (spaces optional) and captures `NAME`.
_ENV_REFERENCE_RE = re.compile(r"\$\{\{\s*env\.([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_CONTACT = (
    "If you are unsure whether or how a workflow should report to Quartz, "
    "contact the Quartz admins: https://github.com/orgs/ROCm/teams/quartz-admins"
)


@dataclass
class NotifyQuartzCall:
    """A single step calling the `notify_quartz` action."""

    job_name: str
    run_phase: str
    reporting_workflow: str
    # The `if:` conditions of the job and of the step, empty if not set.
    job_condition: str
    step_condition: str
    # Position of the step within its job, starting at 0.
    step_index: int


def _resolve_env_references(value: str, env: dict[str, object]) -> str:
    """Substitutes `${{ env.NAME }}` references using `env`.

    Workflows pass e.g. `reporting_workflow: ${{ env.QUARTZ_REPORTING_WORKFLOW }}`
    with the filename set in the job's `env:` block. Unknown names and names
    with a null value are kept as-is, so the checks report them.
    """

    def replace(match: re.Match[str]) -> str:
        value = env.get(match.group(1))
        return str(value) if value is not None else match.group(0)

    return _ENV_REFERENCE_RE.sub(replace, value)


def get_notify_quartz_calls(workflow: dict) -> list[NotifyQuartzCall]:
    """Returns all steps in a workflow that call the `notify_quartz` action.

    For a workflow with:
        env:
          QUARTZ_REPORTING_WORKFLOW: build.yml
        jobs:
          build:
            steps:
              - uses: ROCm/Quartz/.github/actions/notify_quartz@<sha>
                with:
                  run_phase: started
                  reporting_workflow: ${{ env.QUARTZ_REPORTING_WORKFLOW }}

    Returns: [NotifyQuartzCall(job_name="build", run_phase="started",
                               reporting_workflow="build.yml", job_condition="",
                               step_condition="", step_index=0)]
    """
    workflow_env = workflow.get("env") or {}
    calls = []
    for job_name, job in (workflow.get("jobs") or {}).items():
        job_env = job.get("env") or {}
        for step_index, step in enumerate(job.get("steps") or []):
            if _NOTIFY_QUARTZ_ACTION not in step.get("uses", ""):
                continue
            env = {**workflow_env, **job_env, **(step.get("env") or {})}
            with_block = {
                str(key): _resolve_env_references(str(value), env)
                for key, value in (step.get("with") or {}).items()
            }
            calls.append(
                NotifyQuartzCall(
                    job_name=job_name,
                    run_phase=with_block.get("run_phase", ""),
                    reporting_workflow=with_block.get("reporting_workflow", ""),
                    job_condition=str(job.get("if", "")),
                    step_condition=str(step.get("if", "")),
                    step_index=step_index,
                )
            )
    return calls


class WorkflowNotifyQuartzTest(unittest.TestCase):
    """Verifies the `notify_quartz` wiring of all workflows."""

    @classmethod
    def setUpClass(cls):
        cls.calls_by_workflow = {}
        for workflow_path in sorted(WORKFLOWS_DIR.glob("*.yml")):
            calls = get_notify_quartz_calls(load_workflow(workflow_path))
            if calls:
                cls.calls_by_workflow[workflow_path.name] = calls

    def test_notify_quartz_calls_are_found(self):
        """The action matcher must find calls, or the other tests check nothing."""
        self.assertTrue(
            self.calls_by_workflow,
            f"No workflow in {WORKFLOWS_DIR} calls {_NOTIFY_QUARTZ_ACTION!r}. "
            "Did the action move? Update _NOTIFY_QUARTZ_ACTION.",
        )

    def test_one_started_and_one_completed_call(self):
        """Workflows calling notify_quartz must call it once per phase."""
        # Maps each broken workflow to the calls found in it.
        errors: dict[str, str] = {}
        for workflow_name, calls in self.calls_by_workflow.items():
            phases = sorted(call.run_phase for call in calls)
            if phases != ["completed", "started"]:
                errors[workflow_name] = ", ".join(
                    f"{c.run_phase!r} (job {c.job_name})" for c in calls
                )

        if errors:
            # The first line is all that pytest's short test summary shows.
            self.fail(
                "Expected one 'started' and one 'completed' notify_quartz call in: "
                + ", ".join(errors)
                + "\n"
                + "\n".join(
                    f"  - {name}: found {found}" for name, found in errors.items()
                )
                + "\n\nUse one notify pair per workflow. Steps in a matrix job run "
                "once per matrix entry, and jobs that call a reusable workflow "
                "cannot have steps:\n"
                "  - Single non-matrix job: 'started' as its first step and "
                "'completed' as its last step with `if: always()`.\n"
                "  - Otherwise: 'started' as the first step of a non-matrix job "
                "without `needs:`, or in a dedicated job without `needs:` if "
                "there is no such job; 'completed' in a dedicated job with "
                "`needs:` on all other jobs and `if: always()`.\n\n"
                f"{_CONTACT}"
            )

    def test_reporting_workflow_is_own_filename(self):
        """Every notify_quartz call must report the workflow's own filename."""
        broken_workflows = []
        errors = []
        for workflow_name, calls in self.calls_by_workflow.items():
            for call in calls:
                if call.reporting_workflow != workflow_name:
                    if workflow_name not in broken_workflows:
                        broken_workflows.append(workflow_name)
                    errors.append(
                        f"{workflow_name} (job {call.job_name}, {call.run_phase!r}): "
                        f"reporting_workflow is {call.reporting_workflow!r}, "
                        f"expected {workflow_name!r}"
                    )

        if errors:
            # The first line is all that pytest's short test summary shows.
            self.fail(
                "notify_quartz `reporting_workflow` is not the own filename in: "
                + ", ".join(broken_workflows)
                + "\n"
                + "\n".join(f"  - {e}" for e in errors)
                + f"\n\n{_CONTACT}"
            )

    def test_completed_call_always_runs(self):
        """The completed call must also run after failures and cancellations."""
        errors = []
        for workflow_name, calls in self.calls_by_workflow.items():
            for call in calls:
                if call.run_phase != "completed":
                    continue
                # Steps after a failed step are skipped unless they have
                # `always()` themselves, so a job-level `always()` only covers
                # the first step.
                step_always = "always()" in call.step_condition
                job_always = "always()" in call.job_condition and call.step_index == 0
                if not (step_always or job_always):
                    errors.append(f"{workflow_name} (job {call.job_name})")

        if errors:
            # The first line is all that pytest's short test summary shows.
            self.fail(
                "notify_quartz 'completed' call does not always run in: "
                + ", ".join(errors)
                + "\n\nAdd `always()` to the step `if:`, e.g. "
                "`if: ${{ always() && vars.NOTIFY_QUARTZ_ENABLED == 'true' }}`, "
                "or make it the first step of a dedicated job with `always()` in "
                "its `if:`.\n\n"
                f"{_CONTACT}"
            )


if __name__ == "__main__":
    unittest.main()
