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
Therefore, its job needs `always()` in its `if:` when it has `needs:`, and the
step needs `always()` in its own `if:` unless it is the first step and has no
`if:`. These guards must be one of `_ALLOWED_GUARDS` exactly. Any other term
can skip `completed` while `started` still runs: a term such as
`needs.build.result == 'success'` skips it after a failed build, and a term such
as `inputs.notify` skips it whenever it does not also gate the `started` call.
Extend `_ALLOWED_GUARDS` only after checking that the new guard cannot do that.

If you are unsure whether or how a workflow should report to Quartz, contact
the Quartz admins: https://github.com/orgs/ROCm/teams/quartz-admins
"""

from dataclasses import dataclass
import re
import unittest

from workflow_utils import WORKFLOWS_DIR, load_workflow

_NOTIFY_QUARTZ_ACTION = "actions/notify_quartz"
# The `if:` guards accepted on the 'completed' call's job and step, compared
# after normalization by _normalize_guard().
_ALLOWED_GUARDS = frozenset(
    [
        "always()",
        "always() && vars.NOTIFY_QUARTZ_ENABLED == 'true'",
        "vars.NOTIFY_QUARTZ_ENABLED == 'true' && always()",
    ]
)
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
    job_has_needs: bool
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
                               step_condition="", job_has_needs=False,
                               step_index=0)]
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
                    job_has_needs=bool(job.get("needs")),
                    step_index=step_index,
                )
            )
    return calls


def _normalize_guard(condition: str) -> str:
    """Strips the optional `${{ }}` wrapper and all whitespace from an `if:`."""
    condition = re.sub(r"\s+", "", condition)
    if condition.startswith("${{") and condition.endswith("}}"):
        condition = condition[3:-2]
    return condition


def _is_allowed_guard(condition: str) -> bool:
    """Returns whether an `if:` condition is one of `_ALLOWED_GUARDS`."""
    return _normalize_guard(condition) in {
        _normalize_guard(guard) for guard in _ALLOWED_GUARDS
    }


def completed_call_has_allowed_guards(call: NotifyQuartzCall) -> bool:
    """Returns whether a `completed` call's job and step guards are allowed.

    GitHub skips a job with `needs:` when a needed job fails, unless the job's
    `if:` has `always()`. Within a job, it skips every step after a failed step,
    unless the step's `if:` has `always()`. A first step without `if:` cannot
    follow a failed step.

    The job guard is not checked when the job has no `needs:`. In the
    supported patterns, such a job also holds the `started` call, so its guard
    skips both calls together.
    """
    job_runs = not call.job_has_needs or _is_allowed_guard(call.job_condition)
    step_runs = _is_allowed_guard(call.step_condition) or (
        call.step_index == 0 and not call.step_condition
    )
    return job_runs and step_runs


# ---------------------------------------------------------------------------
# Live tests: check the real workflows in .github/workflows/.
# ---------------------------------------------------------------------------


class WorkflowNotifyQuartzTest(unittest.TestCase):
    """Verifies the `notify_quartz` wiring of all workflows."""

    @classmethod
    def setUpClass(cls):
        cls.calls_by_workflow = {}
        # GitHub accepts both extensions, even though TheRock only uses `.yml`.
        workflow_paths = [*WORKFLOWS_DIR.glob("*.yml"), *WORKFLOWS_DIR.glob("*.yaml")]
        for workflow_path in sorted(workflow_paths):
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

    def test_completed_call_has_allowed_guards(self):
        """The completed call's job and step guards must be allowed guards."""
        errors = []
        for workflow_name, calls in self.calls_by_workflow.items():
            for call in calls:
                if (
                    call.run_phase == "completed"
                    and not completed_call_has_allowed_guards(call)
                ):
                    errors.append(f"{workflow_name} (job {call.job_name})")

        if errors:
            # The first line is all that pytest's short test summary shows.
            self.fail(
                "notify_quartz 'completed' call may be skipped while 'started' "
                "runs in: " + ", ".join(errors) + "\n\nUse one of these patterns:\n"
                "  - Single job without `needs:`: 'completed' as its last step with "
                "`if: ${{ always() && vars.NOTIFY_QUARTZ_ENABLED == 'true' }}`.\n"
                "  - Dedicated job with `needs:`: the same `if:` on the job, and "
                "'completed' as its first step without `if:`.\n"
                "Other conditions are rejected, because they can skip 'completed' "
                "after a failure, or without also skipping 'started'. Allowed "
                "guards are listed in _ALLOWED_GUARDS.\n\n"
                f"{_CONTACT}"
            )


# ---------------------------------------------------------------------------
# Synthetic tests: prove that the helpers above catch the failures the live
# tests rely on, using small hand-written workflows.
# ---------------------------------------------------------------------------

# `uses:` of a notify_quartz step in the synthetic workflows below.
_TEST_NOTIFY_USES = "ROCm/Quartz/.github/actions/notify_quartz@0"


def _notify_step(**fields: object) -> dict:
    """Returns a synthetic notify_quartz step with the given `with:` fields."""
    return {"uses": _TEST_NOTIFY_USES, "with": fields}


class GetNotifyQuartzCallsTest(unittest.TestCase):
    """Verifies get_notify_quartz_calls() on synthetic workflows."""

    def test_env_reference_precedence(self):
        """Step env overrides job env, which overrides workflow env."""
        step = _notify_step(reporting_workflow="${{ env.WORKFLOW }}")
        cases = {
            "workflow.yml": {"env": {"WORKFLOW": "workflow.yml"}, "job_env": {}},
            "job.yml": {
                "env": {"WORKFLOW": "workflow.yml"},
                "job_env": {"WORKFLOW": "job.yml"},
            },
            "step.yml": {
                "env": {"WORKFLOW": "workflow.yml"},
                "job_env": {"WORKFLOW": "job.yml"},
                "step_env": {"WORKFLOW": "step.yml"},
            },
        }
        for expected, envs in cases.items():
            with self.subTest(expected=expected):
                workflow = {
                    "env": envs["env"],
                    "jobs": {
                        "build": {
                            "env": envs["job_env"],
                            "steps": [{**step, "env": envs.get("step_env")}],
                        }
                    },
                }
                (call,) = get_notify_quartz_calls(workflow)
                self.assertEqual(call.reporting_workflow, expected)

    def test_unresolved_env_reference_is_kept(self):
        """Unknown and null names stay as-is, so the filename check reports them."""
        for env in ({}, {"WORKFLOW": None}):
            with self.subTest(env=env):
                workflow = {
                    "env": env,
                    "jobs": {
                        "build": {
                            "steps": [
                                _notify_step(reporting_workflow="${{ env.WORKFLOW }}")
                            ]
                        }
                    },
                }
                (call,) = get_notify_quartz_calls(workflow)
                self.assertEqual(call.reporting_workflow, "${{ env.WORKFLOW }}")

    def test_only_notify_quartz_steps_are_returned(self):
        """Other steps and jobs calling a reusable workflow are skipped."""
        workflow = {
            "jobs": {
                "call_reusable": {"uses": "./.github/workflows/build.yml"},
                "build": {
                    "steps": [
                        {"uses": "actions/checkout@0"},
                        {"run": "true"},
                        _notify_step(run_phase="started"),
                    ]
                },
            }
        }
        (call,) = get_notify_quartz_calls(workflow)
        self.assertEqual(call.job_name, "build")
        self.assertEqual(call.run_phase, "started")
        self.assertEqual(call.step_index, 2)

    def test_job_fields(self):
        """Conditions and `needs:` are taken from the job and the step."""
        workflow = {
            "jobs": {
                "build": {"steps": [{"run": "true"}]},
                "notify": {
                    "needs": ["build"],
                    "if": "${{ always() }}",
                    "steps": [_notify_step(run_phase="completed")],
                },
            }
        }
        (call,) = get_notify_quartz_calls(workflow)
        self.assertEqual(call.job_condition, "${{ always() }}")
        self.assertEqual(call.step_condition, "")
        self.assertTrue(call.job_has_needs)


class IsAllowedGuardTest(unittest.TestCase):
    """Verifies _is_allowed_guard() for different spellings of a guard."""

    def test_allowed(self):
        conditions = [
            "always()",
            "${{ always() }}",
            "${{always()}}",
            "always() && vars.NOTIFY_QUARTZ_ENABLED == 'true'",
            "${{ always() && vars.NOTIFY_QUARTZ_ENABLED == 'true' }}",
            "${{\n  always()\n  && vars.NOTIFY_QUARTZ_ENABLED == 'true'\n}}",
            "${{ vars.NOTIFY_QUARTZ_ENABLED == 'true' && always() }}",
        ]
        for condition in conditions:
            with self.subTest(condition=condition):
                self.assertTrue(_is_allowed_guard(condition))

    def test_not_allowed(self):
        conditions = [
            "",
            "${{ vars.NOTIFY_QUARTZ_ENABLED == 'true' }}",
            "${{ success() }}",
            "${{ inputs.always_notify }}",
            "${{ !always() }}",
            "${{ ! always() }}",
            # Skips 'completed' after a failed build.
            "${{ always() && needs.build.result == 'success' }}",
            "${{ always() && !cancelled() }}",
            # Skips 'completed' unless the same term also gates 'started'.
            "${{ always() && inputs.notify }}",
            "${{ always() && vars.NOTIFY_QUARTZ_ENABLED == 'true' && inputs.x }}",
        ]
        for condition in conditions:
            with self.subTest(condition=condition):
                self.assertFalse(_is_allowed_guard(condition))


class CompletedCallHasAllowedGuardsTest(unittest.TestCase):
    """Verifies completed_call_has_allowed_guards() on synthetic workflows."""

    def _has_guards(
        self,
        job_if: str = "",
        step_if: str = "",
        needs: bool = True,
        step_index: int = 0,
    ) -> bool:
        job = {
            "steps": [{"run": "true"}] * step_index
            + [_notify_step(run_phase="completed")]
        }
        if needs:
            job["needs"] = ["build"]
        if job_if:
            job["if"] = job_if
        if step_if:
            job["steps"][-1]["if"] = step_if
        (call,) = get_notify_quartz_calls({"jobs": {"notify": job}})
        return completed_call_has_allowed_guards(call)

    def test_dedicated_job(self):
        self.assertTrue(self._has_guards(job_if="${{ always() }}"))

    def test_last_step_of_single_job(self):
        self.assertTrue(
            self._has_guards(step_if="${{ always() }}", needs=False, step_index=3)
        )

    def test_later_step_of_dependent_job(self):
        # Both levels can be blocked, so both need `always()`.
        self.assertTrue(
            self._has_guards(
                job_if="${{ always() }}", step_if="${{ always() }}", step_index=1
            )
        )

    def test_last_step_of_single_job_without_always(self):
        # GitHub skips the step when an earlier step in the job fails.
        self.assertFalse(self._has_guards(needs=False, step_index=3))

    def test_always_only_on_step_of_dependent_job(self):
        # GitHub skips the whole job when a needed job fails.
        self.assertFalse(self._has_guards(step_if="${{ always() }}"))

    def test_first_step_with_own_condition(self):
        # The job runs, but the step's own `if:` skips it when build failed.
        # Any step `if:` must therefore be an allowed guard itself.
        self.assertFalse(
            self._has_guards(
                job_if="${{ always() }}", step_if="needs.build.result == 'success'"
            )
        )

    def test_later_step_relying_on_job_always(self):
        self.assertFalse(self._has_guards(job_if="${{ always() }}", step_index=1))

    def test_negated_always(self):
        self.assertFalse(self._has_guards(job_if="${{ !always() }}"))
        self.assertFalse(self._has_guards(job_if="${{ ! always() }}"))

    def test_extra_terms_on_job(self):
        # GitHub skips this job after a failed build, despite `always()`.
        self.assertFalse(
            self._has_guards(
                job_if="${{ always() && needs.build.result == 'success' }}"
            )
        )
        # Skips 'completed' while 'started' in another job still runs.
        self.assertFalse(self._has_guards(job_if="${{ always() && inputs.notify }}"))

    def test_extra_terms_on_step(self):
        # 'started' shares the job, but not the step's `if:`.
        self.assertFalse(
            self._has_guards(
                step_if="${{ always() && inputs.notify }}", needs=False, step_index=3
            )
        )

    def test_job_guard_without_needs_is_not_checked(self):
        # The job's `if:` also skips the 'started' call in the same job.
        self.assertTrue(
            self._has_guards(
                job_if="${{ inputs.notify }}",
                step_if="${{ always() }}",
                needs=False,
                step_index=3,
            )
        )


if __name__ == "__main__":
    unittest.main()
