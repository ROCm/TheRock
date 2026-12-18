# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import argparse
import os
import subprocess
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest
from urllib.parse import quote
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
from bump_automation import (
    BOT_NAME,
    BOT_EMAIL,
    SUBMODULE_CONFIG,
    run,
    _baseline_gate_jobs_succeeded,
    _clone_url,
    _GH_API_MAX_RETRIES,
    _list_workflow_runs_for_head,
    close_stale_prs,
    close_stale_therock_ref_prs,
    create_therock_bump,
    create_reverse_bump,
    find_therock_workflow_files,
    generate_pr_body,
    get_baseline_run_id_from_merged_pr,
    gh_api,
    GITHUB_SEARCH_PAGE_SIZE,
    GITHUB_SEARCH_RESULT_LIMIT,
    get_submodule_sha,
    handle_push,
    handle_schedule,
    latest_commit,
    main,
    LIBRARIES_BASELINE_GATE_JOB_NAMES,
    parse_target_branch,
    parse_arguments,
    search_issues,
    submodule_changed,
    update_ci_env_file,
    update_therock_workflow_file,
)


@dataclass
class AutomationRun:
    pushes: list[list[str]]
    pull_requests: list[dict[str, object]]
    reads: list[tuple[str, str]]
    commands: list[list[str]]
    files: dict[str, str]


def run_automation(
    *,
    operation: str,
    submodule: str = "rocm-libraries",
    therock_ref: str = "",
    dry_run: bool = False,
    downstream_branch: str = "develop",
    pin_mode: str = "commit",
) -> AutomationRun:
    result = AutomationRun(pushes=[], pull_requests=[], reads=[], commands=[], files={})
    old_sha = "1" * 40

    def git_command(command: list[str]) -> str:
        result.commands.append(command)
        if command[1] == "clone":
            checkout = Path(command[-1])
            checkout.mkdir(parents=True, exist_ok=True)
            workflow = checkout / ".github/workflows/ci.yml"
            workflow.parent.mkdir(parents=True)
            workflow.write_text(
                f"uses: ROCm/TheRock/.github/workflows/ci.yml@{old_sha}\n",
                encoding="utf-8",
            )
            ci_env = checkout / ".github/actions/ci-env/action.yml"
            ci_env.parent.mkdir(parents=True)
            ci_env.write_text(
                f'outputs:\n  therock-ref:\n    value: "{old_sha}"\n'
                '  baseline-run-id:\n    value: "123456789"\n',
                encoding="utf-8",
            )
        if command[1] == "ls-tree":
            return f"160000 commit {old_sha}\t{submodule}\0"
        if command[1] == "diff":
            result.files = {
                path.as_posix(): path.read_text(encoding="utf-8")
                for path in Path(".github").rglob("*.yml")
            }
            return "diff --git a/pin b/pin"
        if "push" in command:
            result.pushes.append(command)
        return ""

    def api_request(
        credential: str,
        endpoint: str,
        method: str = "GET",
        data: dict[str, object] | None = None,
    ) -> object:
        if method == "GET":
            result.reads.append((credential, endpoint))
            if endpoint.endswith("/pulls"):
                return [
                    {
                        "number": 1,
                        "merged_at": "2026-12-10T00:00:00Z",
                        "merge_commit_sha": "2" * 40,
                        "head": {"sha": "3" * 40},
                    }
                ]
            if "/actions/runs?" in endpoint:
                return {
                    "workflow_runs": [
                        {
                            "id": 98765,
                            "name": "Multi-Arch CI",
                            "check_suite_id": 123,
                        }
                    ]
                }
            if "/check-suites/" in endpoint:
                return _checks_page([_gate_job("success")])
            if "/commits" in endpoint and not endpoint.endswith("/pulls"):
                return [{"sha": "2" * 40}]
            if endpoint.startswith("search/issues"):
                return {"items": []}
            return []
        if method == "POST" and endpoint.endswith("/pulls"):
            result.pull_requests.append(data or {})
            return {"number": 1}
        return {}

    with (
        patch("bump_automation.run", side_effect=git_command),
        patch("bump_automation.gh_api", side_effect=api_request),
    ):
        main(
            [
                "--event_type",
                "workflow_dispatch",
                "--operation",
                operation,
                "--submodule",
                submodule,
                "--therock_ref",
                therock_ref,
                "--downstream_branch",
                downstream_branch,
                "--pin_mode",
                pin_mode,
                "--dry_run",
                str(dry_run).lower(),
                "--systems_token",
                "systems-token",
                "--libraries_token",
                "libraries-token",
                "--rocgdb_token",
                "rocgdb-token",
                "--mesa_token",
                "mesa-token",
            ]
        )
    return result


class CloneUrlTest(unittest.TestCase):
    def test_formats_url_with_token(self):
        url = _clone_url("ROCm/TheRock", "mytoken")
        self.assertEqual(
            url, "https://x-access-token:mytoken@github.com/ROCm/TheRock.git"
        )

    def test_formats_url_with_different_repo(self):
        url = _clone_url("ROCm/rocgdb", "tok123")
        self.assertEqual(
            url, "https://x-access-token:tok123@github.com/ROCm/rocgdb.git"
        )


class GeneratePrBodyTest(unittest.TestCase):
    def test_contains_repo_links(self):
        body = generate_pr_body("ROCm/rocgdb", "aabbcc1", "ddeeff2")
        self.assertIn("ROCm/rocgdb", body)
        self.assertIn("aabbcc1", body)
        self.assertIn("ddeeff2", body)

    def test_contains_compare_url(self):
        body = generate_pr_body("ROCm/rocgdb", "aabbcc1", "ddeeff2")
        self.assertIn("compare/aabbcc1...ddeeff2", body)


class GetSubmoduleShaTest(unittest.TestCase):
    def test_parses_sha_from_ls_tree_output(self):
        ls_tree_output = "160000 commit abc123def456\tdebug-tools/rocgdb/source\0"
        with patch("bump_automation.run", return_value=ls_tree_output):
            sha = get_submodule_sha("HEAD", "debug-tools/rocgdb/source")
        self.assertEqual(sha, "abc123def456")


class LatestCommitTest(unittest.TestCase):
    def test_queries_default_branch_when_no_branch(self):
        with patch(
            "bump_automation.gh_api", return_value=[{"sha": "deadbeef"}]
        ) as mock_api:
            sha = latest_commit("ROCm/rocm-systems", "token")
        self.assertEqual(sha, "deadbeef")
        self.assertEqual(mock_api.call_args.args[1], "repos/ROCm/rocm-systems/commits")

    def test_queries_specific_branch_when_provided(self):
        with patch(
            "bump_automation.gh_api", return_value=[{"sha": "cafef00d"}]
        ) as mock_api:
            sha = latest_commit("ROCm/rocgdb", "token", "amd-staging-rocgdb-18")
        self.assertEqual(sha, "cafef00d")
        self.assertEqual(
            mock_api.call_args.args[1],
            "repos/ROCm/rocgdb/commits?sha=amd-staging-rocgdb-18",
        )


def _mock_response(status_code: int, json_data=None, text: str = ""):
    resp = MagicMock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 400
    resp.text = text or (str(json_data) if json_data else "")
    resp.json.return_value = json_data
    return resp


class GhApiRetryTest(unittest.TestCase):
    @patch("bump_automation.time.sleep")
    @patch("bump_automation.requests.request")
    def test_get_retries_on_502(self, mock_request, mock_sleep):
        mock_request.side_effect = [
            _mock_response(502, text="Bad Gateway"),
            _mock_response(200, json_data={"ok": True}),
        ]
        result = gh_api("token", "repos/ROCm/TheRock/actions/runs")
        self.assertEqual(result, {"ok": True})
        self.assertEqual(mock_request.call_count, 2)
        mock_sleep.assert_called_once_with(2)

    @patch("bump_automation.time.sleep")
    @patch("bump_automation.requests.request")
    def test_get_retries_on_503_and_504(self, mock_request, mock_sleep):
        mock_request.side_effect = [
            _mock_response(503, text="Service Unavailable"),
            _mock_response(504, text="Gateway Timeout"),
            _mock_response(200, json_data={"data": 1}),
        ]
        result = gh_api("token", "repos/ROCm/TheRock/something")
        self.assertEqual(result, {"data": 1})
        self.assertEqual(mock_request.call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)

    @patch("bump_automation.time.sleep")
    @patch("bump_automation.requests.request")
    def test_get_raises_after_max_retries(self, mock_request, mock_sleep):
        mock_request.return_value = _mock_response(502, text="Bad Gateway")
        with self.assertRaises(RuntimeError) as ctx:
            gh_api("token", "repos/ROCm/TheRock/actions/runs/123/jobs")
        self.assertIn("502", str(ctx.exception))
        self.assertEqual(mock_request.call_count, _GH_API_MAX_RETRIES)

    @patch("bump_automation.time.sleep")
    @patch("bump_automation.requests.request")
    def test_post_does_not_retry_on_502(self, mock_request, mock_sleep):
        mock_request.return_value = _mock_response(502, text="Bad Gateway")
        with self.assertRaises(RuntimeError):
            gh_api("token", "repos/ROCm/TheRock/issues/1/comments", method="POST")
        mock_request.assert_called_once()
        mock_sleep.assert_not_called()

    @patch("bump_automation.time.sleep")
    @patch("bump_automation.requests.request")
    def test_get_does_not_retry_on_404(self, mock_request, mock_sleep):
        mock_request.return_value = _mock_response(404, text="Not Found")
        with self.assertRaises(RuntimeError):
            gh_api("token", "repos/ROCm/TheRock/nonexistent")
        mock_request.assert_called_once()
        mock_sleep.assert_not_called()

    @patch("bump_automation.requests.request")
    def test_returns_none_on_204(self, mock_request):
        mock_request.return_value = _mock_response(204)
        result = gh_api("token", "repos/ROCm/TheRock/something", method="POST")
        self.assertIsNone(result)


def _gate_job(conclusion: str | None, name: str = LIBRARIES_BASELINE_GATE_JOB_NAMES[0]):
    return {"name": name, "conclusion": conclusion}


def _checks_page(checks: list[dict]) -> dict:
    return {"check_runs": checks, "total_count": len(checks)}


class BaselineGateJobsSucceededTest(unittest.TestCase):
    def test_true_only_when_every_platform_gate_job_succeeded(self):
        for conclusion in ("success", "failure", "skipped", None):
            with (
                self.subTest(windows_conclusion=conclusion),
                patch(
                    "bump_automation.gh_api",
                    side_effect=[
                        _checks_page([_gate_job("success")]),
                        _checks_page(
                            [
                                _gate_job(
                                    conclusion, LIBRARIES_BASELINE_GATE_JOB_NAMES[1]
                                )
                            ]
                        ),
                    ],
                ) as api,
            ):
                self.assertEqual(
                    _baseline_gate_jobs_succeeded("ROCm/TheRock", "token", 111),
                    conclusion == "success",
                )
            self.assertEqual(
                [call.args[1] for call in api.call_args_list],
                [
                    f"repos/ROCm/TheRock/check-suites/111/check-runs"
                    f"?check_name={quote(name, safe='')}&filter=latest&per_page=100"
                    for name in LIBRARIES_BASELINE_GATE_JOB_NAMES
                ],
            )

    def test_false_when_gate_job_is_missing(self):
        for pages in (
            [_checks_page([])],
            [_checks_page([_gate_job("success")]), _checks_page([])],
        ):
            with (
                self.subTest(pages=pages),
                patch("bump_automation.gh_api", side_effect=pages),
            ):
                self.assertFalse(
                    _baseline_gate_jobs_succeeded("ROCm/TheRock", "token", 111)
                )


class GetBaselineRunIdFromMergedPrTest(unittest.TestCase):
    MERGE_SHA = "df3d451a3c054e14705ddf94e58498e1208df8d5"
    HEAD_SHA = "23bc501d4b826695062a657d0b582076c354dd77"

    def _pr(self, number: int = 7999) -> dict:
        return {
            "number": number,
            "merged_at": "2026-09-08T20:33:17Z",
            "merge_commit_sha": self.MERGE_SHA,
            "head": {"sha": self.HEAD_SHA},
        }

    def _run(
        self,
        run_id: int,
        conclusion: str | None,
        name: str = "Multi-Arch CI",
        status: str = "completed",
    ):
        return {
            "id": run_id,
            "check_suite_id": run_id + 1000,
            "name": name,
            "conclusion": conclusion,
            "status": status,
        }

    def test_returns_the_run_id_when_its_gate_job_succeeded(self):
        with patch(
            "bump_automation.gh_api",
            side_effect=[
                [self._pr()],
                {"workflow_runs": [self._run(111, "success")]},
                _checks_page([_gate_job("success")]),
                _checks_page(
                    [_gate_job("success", LIBRARIES_BASELINE_GATE_JOB_NAMES[1])]
                ),
            ],
        ) as mock_api:
            run_id = get_baseline_run_id_from_merged_pr(
                "ROCm/TheRock", "token", self.MERGE_SHA
            )
        self.assertEqual(run_id, "111")
        # The run lookup must key off the PR's pre-merge head SHA, not the
        # merge commit itself.
        self.assertIn(self.HEAD_SHA, mock_api.call_args_list[1].args[1])
        self.assertIn("event=pull_request", mock_api.call_args_list[1].args[1])

    def test_skips_cancelled_duplicates_listed_before_the_real_run(self):
        # GitHub creates several Multi-Arch CI runs per head SHA and cancels
        # all but one within seconds. They share a created_at, so the real
        # run can come back anywhere in the list (fourth of five on #9032).
        with patch(
            "bump_automation.gh_api",
            side_effect=[
                [self._pr()],
                {
                    "workflow_runs": [
                        self._run(111, "cancelled"),
                        self._run(112, "cancelled"),
                        self._run(113, None, status="in_progress"),
                    ]
                },
                _checks_page([]),
                _checks_page([]),
                _checks_page([_gate_job("success")]),
                _checks_page(
                    [_gate_job("success", LIBRARIES_BASELINE_GATE_JOB_NAMES[1])]
                ),
            ],
        ):
            run_id = get_baseline_run_id_from_merged_pr(
                "ROCm/TheRock", "token", self.MERGE_SHA
            )
        self.assertEqual(run_id, "113")

    def test_accepts_a_run_that_has_not_finished_yet(self):
        # The gate job finishes with the build stages, long before the tests
        # behind it, so bump PRs routinely merge while their run is still
        # going. Filtering those runs out is what blanked the baseline in
        # #9402, so the query must not constrain run status.
        with patch(
            "bump_automation.gh_api",
            side_effect=[
                [self._pr()],
                {
                    "workflow_runs": [
                        self._run(111, None, status="in_progress"),
                    ]
                },
                _checks_page([_gate_job("success")]),
                _checks_page(
                    [_gate_job("success", LIBRARIES_BASELINE_GATE_JOB_NAMES[1])]
                ),
            ],
        ) as mock_api:
            run_id = get_baseline_run_id_from_merged_pr(
                "ROCm/TheRock", "token", self.MERGE_SHA
            )
        self.assertEqual(run_id, "111")
        self.assertNotIn("status=", mock_api.call_args_list[1].args[1])

    def test_skips_a_run_whose_checks_cannot_be_listed(self):
        # Try the next candidate when a check-suite query fails.
        with patch(
            "bump_automation.gh_api",
            side_effect=[
                [self._pr()],
                {
                    "workflow_runs": [
                        self._run(111, "success"),
                        self._run(112, "success"),
                    ]
                },
                RuntimeError("GitHub API failed: 502"),
                _checks_page([_gate_job("success")]),
                _checks_page(
                    [_gate_job("success", LIBRARIES_BASELINE_GATE_JOB_NAMES[1])]
                ),
            ],
        ):
            run_id = get_baseline_run_id_from_merged_pr(
                "ROCm/TheRock", "token", self.MERGE_SHA
            )
        self.assertEqual(run_id, "112")

    def test_returns_the_run_id_even_when_overall_run_conclusion_is_failure(self):
        # This is the real scenario that motivated the gate-job check: an
        # unrelated math-libs/compiler-runtime failure elsewhere in the
        # matrix makes the whole run "failure" even though every stage
        # rocm-libraries reuses succeeded.
        with patch(
            "bump_automation.gh_api",
            side_effect=[
                [self._pr()],
                {"workflow_runs": [self._run(111, "failure")]},
                _checks_page([_gate_job("success")]),
                _checks_page(
                    [_gate_job("success", LIBRARIES_BASELINE_GATE_JOB_NAMES[1])]
                ),
            ],
        ):
            run_id = get_baseline_run_id_from_merged_pr(
                "ROCm/TheRock", "token", self.MERGE_SHA
            )
        self.assertEqual(run_id, "111")

    def test_skips_runs_whose_gate_job_did_not_succeed(self):
        with patch(
            "bump_automation.gh_api",
            side_effect=[
                [self._pr()],
                {
                    "workflow_runs": [
                        self._run(111, "success"),
                        self._run(112, "success"),
                    ]
                },
                _checks_page([_gate_job("failure")]),  # run 111's gate job
                _checks_page([_gate_job("success")]),
                _checks_page(
                    [_gate_job("success", LIBRARIES_BASELINE_GATE_JOB_NAMES[1])]
                ),  # run 112's gate job
            ],
        ):
            run_id = get_baseline_run_id_from_merged_pr(
                "ROCm/TheRock", "token", self.MERGE_SHA
            )
        self.assertEqual(run_id, "112")

    def test_returns_none_when_no_run_gate_job_succeeded(self):
        with patch(
            "bump_automation.gh_api",
            side_effect=[
                [self._pr()],
                {
                    "workflow_runs": [
                        self._run(111, "failure"),
                        self._run(112, "cancelled"),
                    ]
                },
                _checks_page([_gate_job("failure")]),
                _checks_page([_gate_job("cancelled")]),
            ],
        ):
            run_id = get_baseline_run_id_from_merged_pr(
                "ROCm/TheRock", "token", self.MERGE_SHA
            )
        self.assertIsNone(run_id)

    def test_returns_none_when_gate_job_is_missing(self):
        # A run that predates the gate job (or is otherwise structurally
        # different) must not be treated as a usable baseline.
        with patch(
            "bump_automation.gh_api",
            side_effect=[
                [self._pr()],
                {"workflow_runs": [self._run(111, "success")]},
                _checks_page([]),
            ],
        ):
            run_id = get_baseline_run_id_from_merged_pr(
                "ROCm/TheRock", "token", self.MERGE_SHA
            )
        self.assertIsNone(run_id)

    def test_returns_none_when_no_matching_workflow_name(self):
        with patch(
            "bump_automation.gh_api",
            side_effect=[
                [self._pr()],
                {"workflow_runs": [self._run(111, "success", name="pre-commit")]},
            ],
        ):
            run_id = get_baseline_run_id_from_merged_pr(
                "ROCm/TheRock", "token", self.MERGE_SHA
            )
        self.assertIsNone(run_id)

    def test_returns_none_when_no_merged_pr_found(self):
        with patch("bump_automation.gh_api", return_value=[]) as mock_api:
            run_id = get_baseline_run_id_from_merged_pr(
                "ROCm/TheRock", "token", self.MERGE_SHA
            )
        self.assertIsNone(run_id)
        mock_api.assert_called_once()


class SubmoduleChangedTest(unittest.TestCase):
    def test_returns_true_when_diff_nonempty(self):
        with patch("bump_automation.run", return_value="some diff output"):
            self.assertTrue(submodule_changed("abc", "def", "rocm-systems"))

    def test_returns_false_when_diff_empty(self):
        with patch("bump_automation.run", return_value=""):
            self.assertFalse(submodule_changed("abc", "def", "rocm-systems"))

    def test_returns_false_when_diff_whitespace_only(self):
        with patch("bump_automation.run", return_value="   \n  "):
            self.assertFalse(submodule_changed("abc", "def", "rocm-systems"))


class UpdateCiEnvFileTest(unittest.TestCase):
    def _run(self, content: str, new_ref: str = "newsha1234567") -> str:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            update_ci_env_file(path, new_ref)
            return Path(path).read_text()
        finally:
            os.unlink(path)

    def test_updates_value_under_therock_ref(self):
        content = textwrap.dedent(
            """\
            outputs:
              therock-ref:
                description: "TheRock commit ref"
                value: "oldsha1234567" # 2024-01-01 commit
        """
        )
        for new_ref in ("a" * 40, "users/test/reverse-bump"):
            with self.subTest(new_ref=new_ref):
                result = self._run(content, new_ref)
                self.assertIn(f'"{new_ref}"', result)
                self.assertNotIn("oldsha1234567", result)
                if new_ref == "a" * 40:
                    self.assertRegex(result, r"# \d{4}-\d{2}-\d{2}")
                else:
                    self.assertNotIn("#", result)
                    dated_branch = result.replace(
                        f'"{new_ref}"', f'"{new_ref}" # 2024-01-01'
                    )
                    self.assertEqual(self._run(dated_branch, new_ref), result)
                self.assertEqual(self._run(result, new_ref), result)

    def test_preserves_description_line(self):
        content = textwrap.dedent(
            """\
            outputs:
              therock-ref:
                description: "TheRock commit ref"
                value: "oldsha1234567"
        """
        )
        result = self._run(content)
        self.assertIn('description: "TheRock commit ref"', result)

    def test_preserves_other_outputs(self):
        content = textwrap.dedent(
            """\
            outputs:
              therock-ref:
                description: "TheRock commit ref"
                value: "oldsha1234567"
              other-output:
                value: "unchanged"
        """
        )
        result = self._run(content)
        self.assertIn('"newsha1234567"', result)
        self.assertIn('"unchanged"', result)

    def test_no_change_when_no_therock_ref(self):
        content = textwrap.dedent(
            """\
            outputs:
              some-other-ref:
                value: "oldsha1234567"
        """
        )
        result = self._run(content)
        self.assertIn("oldsha1234567", result)

    def _run_with_baseline(self, content: str, baseline_run_id: str | None) -> str:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            update_ci_env_file(path, "newsha1234567", baseline_run_id=baseline_run_id)
            return Path(path).read_text()
        finally:
            os.unlink(path)

    def test_updates_baseline_run_id_when_provided(self):
        content = textwrap.dedent(
            """\
            outputs:
              therock-ref:
                description: "TheRock commit ref"
                value: "oldsha1234567"
              baseline-run-id:
                description: "Baseline run ID"
                value: "11111111111"
        """
        )
        result = self._run_with_baseline(content, "99999999999")
        self.assertIn('"99999999999"', result)
        self.assertNotIn("11111111111", result)

    def test_clears_baseline_run_id_when_none(self):
        content = textwrap.dedent(
            """\
            outputs:
              therock-ref:
                description: "TheRock commit ref"
                value: "oldsha1234567"
              baseline-run-id:
                description: "Baseline run ID"
                value: "11111111111" # some old comment
        """
        )
        result = self._run_with_baseline(content, None)
        self.assertNotIn("11111111111", result)
        self.assertNotIn("# some old comment", result)
        self.assertIn('value: ""', result)

    def test_preserves_empty_baseline_run_id_when_none(self):
        content = textwrap.dedent(
            """\
            outputs:
              therock-ref:
                description: "TheRock commit ref"
                value: "oldsha1234567"
              baseline-run-id:
                description: "Baseline run ID"
                value: ""
        """
        )
        result = self._run_with_baseline(content, None)
        self.assertIn('value: ""', result)


class UpdateTheRockWorkflowFileTest(unittest.TestCase):
    OLD_SHA = "1" * 40
    OTHER_SHA = "2" * 40
    NEW_SHA = "3" * 40
    STALE_COMMENT_SHA = "4" * 40

    def _run(self, content: str, new_ref: str | None = None) -> str:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            update_therock_workflow_file(path, new_ref or self.NEW_SHA)
            return Path(path).read_text()
        finally:
            os.unlink(path)

    def test_updates_reusable_workflow_and_matching_source_refs(self):
        content = textwrap.dedent(
            f"""\
            # TheRock ref: pinned to ROCm/TheRock commit {self.STALE_COMMENT_SHA}.
            jobs:
              setup:
                uses: ROCm/TheRock/.github/workflows/setup_multi_arch.yml@{self.OLD_SHA} # 2026-01-02
                with:
                  repository: ROCm/TheRock
                  ref: {self.OLD_SHA} # 2026-01-02
            """
        )
        result = self._run(content)
        self.assertEqual(result.count(self.NEW_SHA), 3)
        self.assertNotIn(self.OLD_SHA, result)
        self.assertNotIn(self.STALE_COMMENT_SHA, result)
        self.assertNotIn("2026-01-02", result)
        self.assertIn(f"ROCm/TheRock ref {self.NEW_SHA}.", result)
        self.assertRegex(result, r"# \d{4}-\d{2}-\d{2}")

    def test_updates_therock_checkout_without_reusable_workflow(self):
        content = textwrap.dedent(
            f"""\
            steps:
              - uses: actions/checkout@{self.OTHER_SHA}
                with:
                  repository: "ROCm/TheRock"
                  ref: {self.OLD_SHA} # 2026-01-02
            """
        )
        result = self._run(content)
        self.assertIn(f"actions/checkout@{self.OTHER_SHA}", result)
        self.assertIn(f"ref: {self.NEW_SHA}", result)
        self.assertNotIn(self.OLD_SHA, result)

    def test_preserves_therock_pr_bot_refs(self):
        content = textwrap.dedent(
            f"""\
            jobs:
              setup:
                uses: ROCm/TheRock/.github/workflows/setup_multi_arch.yml@{self.OLD_SHA}
              bot:
                uses: ROCm/TheRock-PR-Bot/.github/workflows/pr_bot.yml@{self.OTHER_SHA} # 2026-01-02
            """
        )
        result = self._run(content)
        expected = textwrap.dedent(
            f"""\
            jobs:
              setup:
                uses: ROCm/TheRock/.github/workflows/setup_multi_arch.yml@{self.NEW_SHA}
              bot:
                uses: ROCm/TheRock-PR-Bot/.github/workflows/pr_bot.yml@{self.OTHER_SHA} # 2026-01-02
            """
        )
        self.assertEqual(result, expected)

    def test_updates_therock_ref_override_default(self):
        content = textwrap.dedent(
            f"""\
            steps:
              - uses: actions/checkout@{self.OTHER_SHA}
                with:
                  repository: "ROCm/TheRock"
                  ref: ${{{{ inputs.therock_ref_override || '{self.OLD_SHA}' }}}}
            """
        )
        result = self._run(content)
        self.assertIn(self.NEW_SHA, result)
        self.assertNotIn(self.OLD_SHA, result)

    def test_fails_when_workflow_has_no_pinned_therock_ref(self):
        with self.assertRaisesRegex(RuntimeError, "No pinned TheRock refs"):
            self._run("name: unrelated workflow\n")

    def test_updates_branch_pins_without_changing_other_repositories(self):
        content = textwrap.dedent(
            """\
            # TheRock ref: pinned to ROCm/TheRock commit main.
            jobs:
              setup:
                uses: ROCm/TheRock/.github/workflows/setup.yml@main # 2026-01-02 compatible caller
              bot:
                uses: ROCm/TheRock-PR-Bot@main # 2026-01-02
              checkout:
                steps:
                  - uses: actions/checkout@main
                    with:
                      repository: ROCm/TheRock
                      ref: main # 2026-01-02
                  - uses: actions/checkout@main
                    with:
                      repository: ROCm/other
                      ref: main # 2026-01-02
                  - run: echo main
                    env:
                      REF: ${{ inputs.therock_ref_override || 'main' }} # 2026-01-02
            """
        )
        for new_ref in (
            "main",
            "users/test/reverse-bump",
            "release/bkc/therock-10.3",
            self.NEW_SHA,
        ):
            with self.subTest(new_ref=new_ref):
                content = self._run(content, new_ref)
                self.assertIn(f"ROCm/TheRock ref {new_ref}.", content)
                self.assertIn(f"setup.yml@{new_ref} # compatible caller\n", content)
                self.assertIn(f"ref: {new_ref}\n", content)
                self.assertIn(f"therock_ref_override || '{new_ref}' }}}}\n", content)
                self.assertIn("TheRock-PR-Bot@main # 2026-01-02", content)
                self.assertIn(
                    "repository: ROCm/other\n          ref: main # 2026-01-02", content
                )
                self.assertIn("run: echo main", content)
                self.assertEqual(self._run(content, new_ref), content)


class FindTheRockWorkflowFilesTest(unittest.TestCase):
    def test_discovers_all_yaml_extensions_with_pinned_refs(self):
        old_sha = "1" * 40
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workflows = root / "workflows"
            actions = root / "actions"
            workflows.mkdir()
            actions.mkdir()
            (workflows / "reusable.yml").write_text(
                f"uses: ROCm/TheRock/.github/workflows/ci.yml@{old_sha}\n",
                encoding="utf-8",
            )
            (actions / "checkout.yaml").write_text(
                textwrap.dedent(
                    f"""\
                    repository: ROCm/TheRock
                    ref: main
                    """
                ),
                encoding="utf-8",
            )
            (workflows / "unrelated.yml").write_text(
                "uses: actions/checkout@v4\n", encoding="utf-8"
            )

            result = find_therock_workflow_files(root)

        self.assertEqual(
            result,
            [
                (actions / "checkout.yaml").as_posix(),
                (workflows / "reusable.yml").as_posix(),
            ],
        )

    def test_fails_when_no_pinned_workflows_are_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "unrelated.yml").write_text(
                "uses: actions/checkout@v4\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(
                RuntimeError, "No pinned TheRock workflow files"
            ):
                find_therock_workflow_files(root)

    def test_ignores_workflow_with_only_therock_pr_bot_refs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bot.yml").write_text(
                f"uses: ROCm/TheRock-PR-Bot/.github/workflows/pr_bot.yml@{'1' * 40}\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                RuntimeError, "No pinned TheRock workflow files"
            ):
                find_therock_workflow_files(root)


class CloseStalePrsTest(unittest.TestCase):
    def _make_pr(self, number: int, title: str, branch: str = "bump-branch") -> dict:
        return {"number": number, "title": title, "head": {"ref": branch}}

    def test_closes_matching_pr(self):
        prs = [
            self._make_pr(
                42,
                "Bump rocm-systems from abc1234 to xyz5678",
                "bump-rocm-systems-xyz5678",
            )
        ]
        with patch("bump_automation.gh_api_paginate", return_value=prs) as list_prs:
            with patch("bump_automation.gh_api") as mock_api:
                close_stale_prs("rocm-systems", "abc1234567890", "token")

        self.assertIn("&base=main&", list_prs.call_args.args[1])
        patch_calls = [
            c for c in mock_api.call_args_list if c.kwargs.get("method") == "PATCH"
        ]
        self.assertEqual(len(patch_calls), 1)
        self.assertIn("pulls/42", patch_calls[0].args[1])
        self.assertEqual(patch_calls[0].kwargs["data"]["state"], "closed")

    def test_skips_non_matching_pr(self):
        prs = [self._make_pr(99, "Bump rocm-libraries from def9876 to uvw5432")]
        with patch("bump_automation.gh_api_paginate", return_value=prs):
            with patch("bump_automation.gh_api") as mock_api:
                close_stale_prs("rocm-systems", "abc1234567890", "token")

        patch_calls = [
            c for c in mock_api.call_args_list if c.kwargs.get("method") == "PATCH"
        ]
        self.assertEqual(len(patch_calls), 0)

    def test_posts_comment_before_closing(self):
        prs = [
            self._make_pr(
                42,
                "Bump rocm-systems from abc1234 to xyz5678",
                "bump-rocm-systems-xyz5678",
            )
        ]
        with patch("bump_automation.gh_api_paginate", return_value=prs):
            with patch("bump_automation.gh_api") as mock_api:
                close_stale_prs("rocm-systems", "abc1234567890", "token")

        post_calls = [
            c for c in mock_api.call_args_list if c.kwargs.get("method") == "POST"
        ]
        self.assertTrue(any("comments" in c.args[1] for c in post_calls))

    def test_deletes_branch_after_closing(self):
        prs = [
            self._make_pr(
                42,
                "Bump rocm-systems from abc1234 to xyz5678",
                "bump-rocm-systems-xyz5678",
            )
        ]
        with patch("bump_automation.gh_api_paginate", return_value=prs):
            with patch("bump_automation.gh_api") as mock_api:
                close_stale_prs("rocm-systems", "abc1234567890", "token")

        delete_calls = [
            c for c in mock_api.call_args_list if c.kwargs.get("method") == "DELETE"
        ]
        self.assertEqual(len(delete_calls), 1)
        self.assertIn(
            "git/refs/heads/bump-rocm-systems-xyz5678", delete_calls[0].args[1]
        )

    def test_paginates_all_open_prs(self):
        page1 = [
            self._make_pr(i, f"Bump other from aaa to bbb{i}", f"branch-{i}")
            for i in range(1, 31)
        ]
        page2 = [
            self._make_pr(
                99,
                "Bump rocm-systems from abc1234 to xyz5678",
                "bump-rocm-systems-xyz5678",
            )
        ]
        with patch("bump_automation.gh_api_paginate", return_value=page1 + page2):
            with patch("bump_automation.gh_api") as mock_api:
                close_stale_prs("rocm-systems", "abc1234567890", "token")

        patch_calls = [
            c for c in mock_api.call_args_list if c.kwargs.get("method") == "PATCH"
        ]
        self.assertEqual(len(patch_calls), 1)
        self.assertIn("pulls/99", patch_calls[0].args[1])

    def _stale_pr(self, head_sha: str) -> dict:
        return {
            "number": 42,
            "title": "Bump rocm-systems from abc1234 to xyz5678",
            "head": {"ref": "bump-rocm-systems-xyz5678", "sha": head_sha},
        }

    def test_cancels_non_completed_runs_before_closing(self):
        head_sha = "a" * 40
        other_sha = "b" * 40
        branch = "bump-rocm-systems-xyz5678"
        listed = {
            "total_count": 8,
            "workflow_runs": [
                {
                    "id": run_id,
                    "status": status,
                    "head_sha": head_sha,
                    "head_branch": branch,
                }
                for run_id, status in (
                    (111, "queued"),
                    (222, "in_progress"),
                    (666, "waiting"),
                    (667, "requested"),
                    (668, "pending"),
                )
            ]
            + [
                {
                    "id": 333,
                    "status": "in_progress",
                    "head_sha": other_sha,
                    "head_branch": branch,
                },
                {
                    "id": 444,
                    "status": "completed",
                    "head_sha": head_sha,
                    "head_branch": branch,
                },
                {
                    "id": 555,
                    "status": "queued",
                    "head_sha": head_sha,
                    "head_branch": "other-branch",
                },
            ],
        }

        def fake_api(token, endpoint, method="GET", data=None):
            if method == "GET" and "actions/runs?" in endpoint:
                return listed
            return None

        with patch(
            "bump_automation.gh_api_paginate", return_value=[self._stale_pr(head_sha)]
        ):
            with patch("bump_automation.gh_api", side_effect=fake_api) as mock_api:
                errors = close_stale_prs(
                    "rocm-systems",
                    "abc1234567890",
                    "app-token",
                    actions_token="actions-token",  # nosec B106 # Fake credential for API mocks.
                )

        self.assertEqual(errors, [])
        cancel_calls = [
            c
            for c in mock_api.call_args_list
            if c.kwargs.get("method") == "POST" and c.args[1].endswith("/cancel")
        ]
        self.assertEqual(
            [c.args[1] for c in cancel_calls],
            [
                "repos/ROCm/TheRock/actions/runs/111/cancel",
                "repos/ROCm/TheRock/actions/runs/222/cancel",
                "repos/ROCm/TheRock/actions/runs/666/cancel",
                "repos/ROCm/TheRock/actions/runs/667/cancel",
                "repos/ROCm/TheRock/actions/runs/668/cancel",
            ],
        )
        self.assertTrue(all(c.args[0] == "actions-token" for c in cancel_calls))
        list_calls = [
            c for c in mock_api.call_args_list if "actions/runs?" in c.args[1]
        ]
        self.assertEqual(len(list_calls), 1)
        self.assertNotIn("status=", list_calls[0].args[1])
        self.assertIn(f"head_sha={head_sha}", list_calls[0].args[1])
        close_index = next(
            i
            for i, c in enumerate(mock_api.call_args_list)
            if c.kwargs.get("method") == "PATCH"
        )
        cancel_indexes = [
            i
            for i, c in enumerate(mock_api.call_args_list)
            if c.kwargs.get("method") == "POST" and c.args[1].endswith("/cancel")
        ]
        self.assertLess(max(cancel_indexes), close_index)

    def test_cancel_failure_still_closes_pr_and_reports_the_error(self):
        head_sha = "c" * 40

        def fake_api(token, endpoint, method="GET", data=None):
            if method == "GET" and "actions/runs?" in endpoint:
                return {
                    "total_count": 1,
                    "workflow_runs": [
                        {
                            "id": 777,
                            "status": "queued",
                            "head_sha": head_sha,
                            "head_branch": "bump-rocm-systems-xyz5678",
                        }
                    ],
                }
            if method == "POST" and endpoint.endswith("/cancel"):
                raise RuntimeError("409")
            return None

        with patch(
            "bump_automation.gh_api_paginate", return_value=[self._stale_pr(head_sha)]
        ):
            with patch("bump_automation.gh_api", side_effect=fake_api) as mock_api:
                errors = close_stale_prs(
                    "rocm-systems",
                    "abc1234567890",
                    "app-token",
                    actions_token="actions-token",  # nosec B106 # Fake credential for API mocks.
                )

        self.assertEqual(len(errors), 1)
        self.assertIn("777", errors[0])
        patch_calls = [
            c for c in mock_api.call_args_list if c.kwargs.get("method") == "PATCH"
        ]
        self.assertEqual(len(patch_calls), 1)
        self.assertIn("pulls/42", patch_calls[0].args[1])

    def test_list_failure_still_closes_and_reports_the_error(self):
        head_sha = "d" * 40

        def fake_api(token, endpoint, method="GET", data=None):
            if method == "GET" and "actions/runs?" in endpoint:
                raise RuntimeError("list failed")
            return None

        with patch(
            "bump_automation.gh_api_paginate", return_value=[self._stale_pr(head_sha)]
        ):
            with patch("bump_automation.gh_api", side_effect=fake_api) as mock_api:
                errors = close_stale_prs(
                    "rocm-systems",
                    "abc1234567890",
                    "app-token",
                    actions_token="actions-token",  # nosec B106 # Fake credential for API mocks.
                )

        self.assertEqual(errors, ["Could not list runs for PR #42: list failed"])
        patch_calls = [
            c for c in mock_api.call_args_list if c.kwargs.get("method") == "PATCH"
        ]
        self.assertEqual(len(patch_calls), 1)

    def test_missing_head_sha_still_closes_without_cancel(self):
        pr = self._make_pr(42, "Bump rocm-systems from abc1234 to xyz5678")
        with patch("bump_automation.gh_api_paginate", return_value=[pr]):
            with patch("bump_automation.gh_api") as mock_api:
                errors = close_stale_prs(
                    "rocm-systems",
                    "abc1234567890",
                    "app-token",
                    actions_token="actions-token",  # nosec B106 # Fake credential for API mocks.
                )

        self.assertEqual(errors, ["PR #42 is missing head ref or sha"])
        cancel_calls = [
            c for c in mock_api.call_args_list if "actions/runs" in c.args[1]
        ]
        self.assertEqual(cancel_calls, [])
        patch_calls = [
            c for c in mock_api.call_args_list if c.kwargs.get("method") == "PATCH"
        ]
        self.assertEqual(len(patch_calls), 1)

    def test_lists_workflow_runs_across_pages(self):
        first = {
            "total_count": 101,
            "workflow_runs": [{"id": i} for i in range(100)],
        }
        second = {"total_count": 101, "workflow_runs": [{"id": 100}]}
        with patch("bump_automation.gh_api", side_effect=[first, second]) as mock_api:
            runs = _list_workflow_runs_for_head(
                "actions-token", "bump-branch", "a" * 40
            )

        self.assertEqual([run["id"] for run in runs], list(range(101)))
        self.assertIn("page=1", mock_api.call_args_list[0].args[1])
        self.assertIn("page=2", mock_api.call_args_list[1].args[1])
        self.assertNotIn("status=", mock_api.call_args_list[0].args[1])


def _search_page(numbers: range, total_count: int) -> dict:
    return {
        "total_count": total_count,
        "items": [{"number": n} for n in numbers],
    }


class SearchIssuesTest(unittest.TestCase):
    def test_returns_single_page_without_further_requests(self):
        page = _search_page(range(3), total_count=3)
        with patch("bump_automation.gh_api", return_value=page) as mock_api:
            items = search_issues("token", "repo:ROCm/rocm-libraries is:pr")

        self.assertEqual(len(items), 3)
        mock_api.assert_called_once()
        self.assertIn("page=1", mock_api.call_args.args[1])

    def test_follows_pagination_until_all_matches_are_retrieved(self):
        total = GITHUB_SEARCH_PAGE_SIZE + 5
        pages = [
            _search_page(range(GITHUB_SEARCH_PAGE_SIZE), total_count=total),
            _search_page(range(GITHUB_SEARCH_PAGE_SIZE, total), total_count=total),
        ]
        with patch("bump_automation.gh_api", side_effect=pages) as mock_api:
            items = search_issues("token", "repo:ROCm/rocm-libraries is:pr")

        self.assertEqual([item["number"] for item in items], list(range(total)))
        requested_pages = [call.args[1] for call in mock_api.call_args_list]
        self.assertEqual(len(requested_pages), 2)
        self.assertIn("page=1", requested_pages[0])
        self.assertIn("page=2", requested_pages[1])

    def test_stops_at_the_search_api_result_limit(self):
        full_page = _search_page(range(GITHUB_SEARCH_PAGE_SIZE), total_count=10**6)
        with patch("bump_automation.gh_api", return_value=full_page) as mock_api:
            items = search_issues("token", "repo:ROCm/rocm-libraries is:pr")

        self.assertEqual(len(items), GITHUB_SEARCH_RESULT_LIMIT)
        self.assertEqual(
            mock_api.call_count, GITHUB_SEARCH_RESULT_LIMIT // GITHUB_SEARCH_PAGE_SIZE
        )

    def test_quotes_the_query(self):
        with patch(
            "bump_automation.gh_api", return_value=_search_page(range(0), 0)
        ) as mock_api:
            search_issues("token", 'repo:ROCm/rocm-libraries in:title "Update"')

        endpoint = mock_api.call_args.args[1]
        self.assertTrue(endpoint.startswith("search/issues?q="))
        self.assertNotIn(" ", endpoint)
        self.assertNotIn('"', endpoint)


class CloseStaleTheRockRefPrsTest(unittest.TestCase):
    NOW = datetime(2026, 9, 8, 12, 0, tzinfo=timezone.utc)

    def _make_pr(self, number: int, title: str, author: str, *, age: timedelta) -> dict:
        created = self.NOW - age
        return {
            "number": number,
            "title": title,
            "user": {"login": author},
            "created_at": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    def test_closes_older_bot_reference_prs_only(self):
        search_result = {
            "items": [
                self._make_pr(
                    10,
                    "Update TheRock reference to (1111111)",
                    "assistant-librarian[bot]",
                    age=timedelta(days=3),
                ),
                self._make_pr(
                    20,
                    "Update TheRock reference to (2222222)",
                    "assistant-librarian[bot]",
                    age=timedelta(days=3),
                ),
                self._make_pr(
                    30,
                    "Update TheRock reference to (3333333)",
                    "human-author",
                    age=timedelta(days=3),
                ),
                self._make_pr(
                    40,
                    "Update TheRock reference to (4444444)",
                    "assistant-librarian[bot]",
                    age=timedelta(days=3),
                ),
            ]
        }
        with patch(
            "bump_automation.gh_api",
            side_effect=[
                search_result,
                {"base": {"ref": "develop"}},
                {},
                {},
                {"base": {"ref": "release/therock-10.3"}},
            ],
        ) as mock_api:
            close_stale_therock_ref_prs(
                "ROCm/rocm-libraries",
                current_pr_number=20,
                token="token",  # nosec B106
                bot_author="assistant-librarian[bot]",
                now=self.NOW,
            )

        closed_endpoints = [
            call.args[1]
            for call in mock_api.call_args_list
            if call.kwargs.get("method") == "PATCH"
        ]
        self.assertEqual(closed_endpoints, ["repos/ROCm/rocm-libraries/pulls/10"])

    def test_leaves_recent_bot_reference_prs_open(self):
        search_result = {
            "items": [
                self._make_pr(
                    10,
                    "Update TheRock reference to (1111111)",
                    "assistant-librarian[bot]",
                    age=timedelta(days=1, hours=23),
                ),
                self._make_pr(
                    11,
                    "Update TheRock reference to (aaaaaaa)",
                    "assistant-librarian[bot]",
                    age=timedelta(days=2),
                ),
            ]
        }
        with patch(
            "bump_automation.gh_api",
            side_effect=[search_result, {"base": {"ref": "develop"}}, {}, {}],
        ) as mock_api:
            close_stale_therock_ref_prs(
                "ROCm/rocm-libraries",
                current_pr_number=20,
                token="token",  # nosec B106
                bot_author="assistant-librarian[bot]",
                now=self.NOW,
            )

        closed_endpoints = [
            call.args[1]
            for call in mock_api.call_args_list
            if call.kwargs.get("method") == "PATCH"
        ]
        self.assertEqual(closed_endpoints, ["repos/ROCm/rocm-libraries/pulls/11"])

    def test_searches_reference_prs_on_selected_branch(self):
        with patch("bump_automation.gh_api", return_value={"items": []}) as mock_api:
            close_stale_therock_ref_prs(
                "ROCm/rocm-libraries",
                current_pr_number=20,
                token="token",  # nosec B106
                bot_author="assistant-librarian[bot]",
                target_branch="users/test/reverse-bump",
            )

        endpoint = mock_api.call_args.args[1]
        self.assertTrue(endpoint.startswith("search/issues?q="))
        self.assertIn("per_page=100", endpoint)
        self.assertIn("base%3Ausers/test/reverse-bump", endpoint)

    def test_closes_stale_prs_found_beyond_the_first_search_page(self):
        # A full first page of unrelated PRs must not hide stale bot PRs that
        # only appear on a later page.
        first_page = {
            "total_count": GITHUB_SEARCH_PAGE_SIZE + 1,
            "items": [
                self._make_pr(
                    number,
                    "Update TheRock reference to (1111111)",
                    "human-author",
                    age=timedelta(days=3),
                )
                for number in range(GITHUB_SEARCH_PAGE_SIZE)
            ],
        }
        second_page = {
            "total_count": GITHUB_SEARCH_PAGE_SIZE + 1,
            "items": [
                self._make_pr(
                    2000,
                    "[release/therock-10.3] Update TheRock reference to (2222222)",
                    "assistant-librarian[bot]",
                    age=timedelta(days=3),
                )
            ],
        }
        with patch(
            "bump_automation.gh_api",
            side_effect=[
                first_page,
                second_page,
                {"base": {"ref": "release/therock-10.3"}},
                {},
                {},
            ],
        ) as mock_api:
            close_stale_therock_ref_prs(
                "ROCm/rocm-libraries",
                current_pr_number=20,
                token="token",  # nosec B106
                bot_author="assistant-librarian[bot]",
                target_branch="release/therock-10.3",
                now=self.NOW,
            )

        closed_endpoints = [
            call.args[1]
            for call in mock_api.call_args_list
            if call.kwargs.get("method") == "PATCH"
        ]
        self.assertEqual(closed_endpoints, ["repos/ROCm/rocm-libraries/pulls/2000"])


class HandlePushTest(unittest.TestCase):
    def test_noop_when_no_submodule_changed(self):
        with patch("bump_automation.submodule_changed", return_value=False):
            with patch("bump_automation.get_submodule_sha") as mock_sha:
                handle_push("before", "after", {"systems": "t"})
        mock_sha.assert_not_called()

    def test_submodule_only_closes_stale_prs_then_returns(self):
        def changed(before, after, path):
            return path == "debug-tools/rocgdb/source"

        with patch("bump_automation.submodule_changed", side_effect=changed):
            with patch(
                "bump_automation.get_submodule_sha", return_value="oldsha1234567"
            ):
                with patch(
                    "bump_automation.close_stale_prs", return_value=[]
                ) as mock_close:
                    with patch(
                        "bump_automation.tempfile.TemporaryDirectory"
                    ) as mock_tmp:
                        handle_push(
                            "before",
                            "after",
                            {
                                "systems": "systems-token",
                                "libraries": "libraries-token",
                                "rocgdb": "rocgdb-token",
                            },
                            actions_token="gha-token",  # nosec B106 # Fake credential for API mocks.
                        )

        mock_close.assert_called_once()
        # rocgdb reuses the systems token, so close_stale_prs must receive it.
        self.assertEqual(mock_close.call_args.args[2], "systems-token")
        self.assertEqual(mock_close.call_args.kwargs["actions_token"], "gha-token")
        # submodule-only entries have no upstream ref files, so the handler must
        # bail out before cloning the upstream repo.
        mock_tmp.assert_not_called()

    def test_mesa_fork_submodule_only_closes_stale_prs_then_returns(self):
        """mesa-fork is submodule-only: handle_push must close stale PRs using
        the systems token and skip cloning the upstream repo."""

        def changed(before, after, path):
            return path == "third-party/sysdeps/common/mesa-fork"

        with patch("bump_automation.submodule_changed", side_effect=changed):
            with patch(
                "bump_automation.get_submodule_sha", return_value="oldsha1234567"
            ):
                with patch(
                    "bump_automation.close_stale_prs", return_value=[]
                ) as mock_close:
                    with patch(
                        "bump_automation.tempfile.TemporaryDirectory"
                    ) as mock_tmp:
                        handle_push(
                            "before",
                            "after",
                            {
                                "systems": "systems-token",
                                "libraries": "libraries-token",
                                "rocgdb": "rocgdb-token",
                                "mesa-fork": "systems-token",
                            },
                        )

        mock_close.assert_called_once()
        # mesa-fork reuses the systems token.
        self.assertEqual(mock_close.call_args.args[2], "systems-token")
        # submodule-only: must not clone any upstream repo.
        mock_tmp.assert_not_called()

    def test_ref_updater_rewrites_discovered_workflows_and_closes_stale_prs(self):
        """rocm-systems' bump PRs are opened by "systems-assistant[bot]", a
        different GitHub App than rocm-libraries' "assistant-librarian[bot]".
        handle_push must update every discovered workflow and pass the repo's
        bot identity through to close_stale_therock_ref_prs."""

        def changed(before, after, path):
            return path == "rocm-systems"

        with patch("bump_automation.submodule_changed", side_effect=changed):
            with patch(
                "bump_automation.get_submodule_sha", return_value="oldsha1234567"
            ):
                with patch("bump_automation.close_stale_prs", return_value=[]):
                    with patch("bump_automation.run") as mock_run:
                        with patch("bump_automation.os.chdir"):
                            with patch(
                                "bump_automation.os.path.exists", return_value=True
                            ):
                                with patch(
                                    "bump_automation.find_therock_workflow_files",
                                    return_value=[
                                        ".github/workflows/therock-multi-arch-ci.yml"
                                    ],
                                ) as mock_find_workflows:
                                    with patch(
                                        "bump_automation.update_therock_workflow_file"
                                    ) as mock_update_workflow:
                                        with patch(
                                            "bump_automation.gh_api",
                                            return_value={"number": 1},
                                        ):
                                            with patch(
                                                "bump_automation.close_stale_therock_ref_prs"
                                            ) as mock_close_ref:
                                                with patch(
                                                    "bump_automation.create_therock_bump"
                                                ) as mock_create:
                                                    handle_push(
                                                        "before",
                                                        "after",
                                                        {
                                                            "systems": "systems-token",
                                                            "libraries": "libraries-token",
                                                        },
                                                    )

        mock_find_workflows.assert_called_once_with()
        mock_create.assert_called_once_with("rocm-systems", "systems-token")
        mock_update_workflow.assert_called_once_with(
            ".github/workflows/therock-multi-arch-ci.yml", "after"
        )
        mock_run.assert_any_call(
            ["git", "add", ".github/workflows/therock-multi-arch-ci.yml"]
        )
        mock_close_ref.assert_called_once()
        self.assertEqual(mock_close_ref.call_args.args[0], "ROCm/rocm-systems")
        self.assertEqual(mock_close_ref.call_args.args[3], "systems-assistant[bot]")

    def test_cancel_failure_is_raised_after_the_next_bump(self):
        def changed(before, after, path):
            return path == "rocm-systems"

        with patch("bump_automation.submodule_changed", side_effect=changed):
            with patch(
                "bump_automation.get_submodule_sha", return_value="oldsha1234567"
            ):
                with patch(
                    "bump_automation.close_stale_prs",
                    return_value=["Could not cancel workflow run 777"],
                ) as mock_close:
                    with patch("bump_automation.run"):
                        with patch("bump_automation.os.chdir"):
                            with patch(
                                "bump_automation.os.path.exists", return_value=True
                            ):
                                with patch(
                                    "bump_automation.find_therock_workflow_files",
                                    return_value=[],
                                ):
                                    with patch(
                                        "bump_automation.gh_api",
                                        return_value={"number": 1},
                                    ):
                                        with patch(
                                            "bump_automation.close_stale_therock_ref_prs"
                                        ) as mock_close_ref:
                                            with patch(
                                                "bump_automation.create_therock_bump"
                                            ) as mock_create:
                                                with self.assertRaisesRegex(
                                                    RuntimeError,
                                                    "Could not cancel workflow run 777",
                                                ):
                                                    handle_push(
                                                        "before",
                                                        "after",
                                                        {
                                                            "systems": "systems-token",
                                                            "libraries": "libraries-token",
                                                        },
                                                        actions_token="gha-token",  # nosec B106 # Fake credential for API mocks.
                                                    )

        mock_close.assert_called_once()
        mock_close_ref.assert_called_once()
        mock_create.assert_called_once()

    def test_ci_env_updater_closes_stale_prs_with_its_own_bot_author(self):
        """rocm-libraries must keep using its own "assistant-librarian[bot]"
        identity, not rocm-systems'."""

        def changed(before, after, path):
            return path == "rocm-libraries"

        with patch("bump_automation.submodule_changed", side_effect=changed):
            with patch(
                "bump_automation.get_submodule_sha", return_value="oldsha1234567"
            ):
                with patch("bump_automation.close_stale_prs", return_value=[]):
                    with patch(
                        "bump_automation.get_baseline_run_id_from_merged_pr",
                        return_value="67890",
                    ):
                        with patch("bump_automation.run"):
                            with patch("bump_automation.os.chdir"):
                                with patch(
                                    "bump_automation.os.path.exists",
                                    return_value=True,
                                ):
                                    with patch("bump_automation.update_ci_env_file"):
                                        with patch(
                                            "bump_automation.find_therock_workflow_files",
                                            return_value=[],
                                        ):
                                            with patch(
                                                "bump_automation.gh_api",
                                                return_value={"number": 1},
                                            ):
                                                with patch(
                                                    "bump_automation.close_stale_therock_ref_prs"
                                                ) as mock_close_ref:
                                                    with patch(
                                                        "bump_automation.create_therock_bump"
                                                    ):
                                                        handle_push(
                                                            "before",
                                                            "after",
                                                            {
                                                                "systems": "systems-token",
                                                                "libraries": "libraries-token",
                                                            },
                                                        )

        mock_close_ref.assert_called_once()
        self.assertEqual(mock_close_ref.call_args.args[0], "ROCm/rocm-libraries")
        self.assertEqual(mock_close_ref.call_args.args[3], "assistant-librarian[bot]")


class CreateTheRockBumpTest(unittest.TestCase):

    def test_reports_patch_but_skips_publication_when_pr_already_open(self):
        for submodule in ("rocm-systems", "rocm-libraries"):
            with self.subTest(submodule=submodule):

                def git_output(cmd: list[str]) -> str:
                    if cmd[1] == "clone":
                        Path(cmd[-1]).mkdir()
                    if cmd[1] == "ls-tree":
                        return f"160000 commit {'b' * 40}\t{submodule}\0"
                    return ""

                with (
                    patch(
                        "bump_automation.gh_api",
                        side_effect=[[{"sha": "a" * 40}], [{"number": 99}]],
                    ) as api,
                    patch("bump_automation.run", side_effect=git_output) as git,
                ):
                    create_therock_bump(submodule, "token")

                self.assertFalse(
                    any(
                        "commit" in call.args[0] or "push" in call.args[0]
                        for call in git.call_args_list
                    )
                )
                self.assertEqual(api.call_count, 2)
                endpoint = api.call_args.args[1]
                self.assertIn("pulls?state=open", endpoint)
                self.assertIn(f"bump-{submodule}-aaaaaaa", endpoint)
                self.assertIn("&base=main", endpoint)

    def test_dry_run_does_not_publish(self):
        result = run_automation(operation="forward-bump", dry_run=True)

        self.assertEqual(result.pushes, [])
        self.assertEqual(result.pull_requests, [])


class HandleScheduleTest(unittest.TestCase):
    def test_rocgdb_maps_to_correct_submodule_and_token(self):
        """handle_schedule('rocgdb') must call create_therock_bump with
        'debug-tools/rocgdb/source' and tokens['rocgdb'], not any other key."""
        tokens = {
            "systems": "systems-token",
            "libraries": "libraries-token",
            "rocgdb": "rocgdb-token",
        }
        with patch("bump_automation.create_therock_bump") as mock_bump:
            from bump_automation import handle_schedule

            handle_schedule(tokens, "rocgdb")

        mock_bump.assert_called_once_with(
            "debug-tools/rocgdb/source",
            "rocgdb-token",
            "main",
            dry_run=False,
        )

    def test_mesa_fork_maps_to_correct_submodule_and_token(self):
        """handle_schedule('mesa-fork') must call create_therock_bump with
        'third-party/sysdeps/common/mesa-fork' and tokens['mesa-fork']."""
        tokens = {
            "systems": "systems-token",
            "libraries": "libraries-token",
            "rocgdb": "rocgdb-token",
            "mesa-fork": "mesa-fork-token",
        }
        with patch("bump_automation.create_therock_bump") as mock_bump:
            from bump_automation import handle_schedule

            handle_schedule(tokens, "mesa-fork")

        mock_bump.assert_called_once_with(
            "third-party/sysdeps/common/mesa-fork",
            "mesa-fork-token",
            "main",
            dry_run=False,
        )


class CreateTheRockBumpRocgdbConfigTest(unittest.TestCase):
    def test_reads_repo_and_branch_from_submodule_config(self):
        """create_therock_bump('debug-tools/rocgdb/source') must derive repo and
        branch from SUBMODULE_CONFIG, not hard-code them."""
        api_responses = [[], {"number": 1}, {}]

        def _gh_api_side_effect(*args, **kwargs):
            return api_responses.pop(0) if api_responses else {}

        with patch(
            "bump_automation.latest_commit", return_value="abc1234567890"
        ) as mock_latest:
            with patch("bump_automation.gh_api", side_effect=_gh_api_side_effect):
                with patch("bump_automation.run"):
                    with patch("bump_automation.os.chdir"):
                        with patch("bump_automation.os.path.exists", return_value=True):
                            with patch(
                                "bump_automation.get_submodule_sha",
                                return_value="old1234",
                            ):
                                with patch(
                                    "bump_automation.generate_pr_body",
                                    return_value="body",
                                ):
                                    with patch("bump_automation._commit_gitlink_bump"):
                                        create_therock_bump(
                                            "debug-tools/rocgdb/source", "token"
                                        )

        mock_latest.assert_called_once_with(
            "ROCm/rocgdb", "token", "amd-staging-rocgdb-18"
        )


class LocalGitTestCase(unittest.TestCase):
    """Test filtered clones over file:// without network access or shared objects."""

    OLD_SHA = "1" * 40
    NEW_SHA = "2" * 40

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.trace = self.root / "git.trace"
        environment = patch.dict(
            os.environ,
            {
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_TRACE": str(self.trace),
                "GIT_ALLOW_PROTOCOL": "file",
            },
        )
        environment.start()
        self.addCleanup(environment.stop)
        # Let the bot's git config set the identity for commits under test.
        for key in (
            "GIT_AUTHOR_NAME",
            "GIT_AUTHOR_EMAIL",
            "GIT_COMMITTER_NAME",
            "GIT_COMMITTER_EMAIL",
        ):
            os.environ.pop(key, None)
        self.seed = self.root / "seed"
        self.remote = self.root / "remote.git"
        self.git(self.root, "init", "--initial-branch=main", str(self.seed))
        self.git(self.seed, "config", "user.name", "Fixture author")
        self.git(self.seed, "config", "user.email", "fixture@example.com")
        contents = {
            "README.md": "Root file included by cone mode\n",
            ".gitmodules": "".join(
                f'[submodule "{path}"]\n  path = {path}\n  url = {self.remote.as_uri()}\n'
                for path in SUBMODULE_CONFIG
            ),
            ".github/workflows/build.yml": (
                f"uses: ROCm/TheRock/.github/workflows/build.yml@{self.OLD_SHA}\n"
            ),
            ".github/actions/nested/action.yaml": (
                f"uses: ROCm/TheRock/.github/actions/build@{self.OLD_SHA}\n"
            ),
            ".github/actions/ci-env/action.yml": (
                "outputs:\n  therock-ref:\n"
                f'    value: "{self.OLD_SHA}"\n'
                '  baseline-run-id:\n    value: "12345"\n'
            ),
            "ci/ancestor.txt": "Ancestor file included by cone mode\n",
            "ci/config/ancestor.txt": "Another ancestor file\n",
            "ci/config/nested/pin.yml": "Configured outside .github\n",
            "src/excluded.txt": "Excluded content must stay in the commit\n",
        }
        for path, content in contents.items():
            destination = self.seed / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")
        self.git(self.seed, "add", ".")
        for path in SUBMODULE_CONFIG:
            self.git(
                self.seed,
                "update-index",
                "--add",
                "--cacheinfo",
                f"160000,{self.OLD_SHA},{path}",
            )
        self.git(self.seed, "commit", "-m", "Fixture main")
        self.main = self.git(self.seed, "rev-parse", "HEAD")
        self.git(self.root, "init", "--bare", "--initial-branch=main", str(self.remote))
        self.git(self.remote, "config", "uploadpack.allowFilter", "true")
        self.git(self.seed, "remote", "add", "origin", self.remote.as_uri())
        self.git(self.seed, "push", "origin", "main")
        self.git(self.seed, "checkout", "-b", "develop")
        (self.seed / "README.md").write_text("Develop branch root file\n")
        self.git(self.seed, "commit", "-m", "Fixture develop", "--", "README.md")
        self.develop = self.git(self.seed, "rev-parse", "HEAD")
        self.git(self.seed, "push", "origin", "develop")
        self.commands: list[list[str]] = []
        self.pack_snapshot: dict[str, int] = {}
        self.trace_boundary = 0
        self.advance_before_push: str | None = None

    @staticmethod
    def git(cwd: Path, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
        ).stdout.strip()

    @staticmethod
    def packs(clone: Path) -> dict[str, int]:
        return {
            p.name: p.stat().st_size
            for p in (clone / ".git/objects/pack").glob("*.pack")
        }

    def tree(self, revision: str) -> dict[str, str]:
        records = self.git(self.remote, "ls-tree", "-r", "-z", revision).split("\0")
        return {
            path: metadata
            for record in records
            if record
            for metadata, path in [record.split("\t")]
        }

    def assert_commit(self, branch: str, parent: str, expected: dict[str, str]) -> None:
        self.assertEqual(
            self.git(self.remote, "show", "--no-patch", "--format=%P", branch), parent
        )
        self.assertEqual(self.tree(branch), expected)
        identity = self.git(
            self.remote, "show", "--no-patch", "--format=%an <%ae>%n%cn <%ce>", branch
        )
        self.assertEqual(identity.splitlines(), [f"{BOT_NAME} <{BOT_EMAIL}>"] * 2)

    def record_run(self, cmd: list[str]) -> str:
        self.commands.append(cmd)
        # Reject submodule commands before they can download any contents.
        self.assertNotIn("submodule", cmd)
        if "push" in cmd and self.advance_before_push:
            branch = self.advance_before_push
            self.git(self.seed, "switch", branch)
            self.git(self.seed, "commit", "--allow-empty", "-m", "Advance base branch")
            self.git(self.seed, "push", "origin", branch)
        result = run(cmd)
        if "clone" in cmd:
            self.clone = Path(cmd[-1])
        if "clone" in cmd or "sparse-checkout" in cmd:
            self.pack_snapshot = self.packs(self.clone)
            self.trace_boundary = len(self.trace.read_text())
        return result

    def assert_no_fetch_after_preparation(self) -> None:
        self.assertTrue(self.pack_snapshot)
        self.assertEqual(self.packs(self.clone), self.pack_snapshot)
        trace = self.trace.read_text()[self.trace_boundary :]
        # Push negotiation can contact upload-pack without downloading objects.
        for line in trace.splitlines():
            if "git fetch " in line:
                self.assertIn("--negotiate-only", line)
        self.assertEqual(
            self.git(self.clone, "config", "remote.origin.promisor"), "true"
        )
        self.assertEqual(
            self.git(self.clone, "config", "remote.origin.partialclonefilter"),
            "blob:none",
        )
        self.assertFalse((self.clone / ".git/objects/info/alternates").exists())
        excluded = self.git(self.remote, "rev-parse", "main:src/excluded.txt")
        # --batch-all-objects lists local objects without fetching missing ones.
        available = self.git(
            self.clone, "cat-file", "--batch-all-objects", "--batch-check=%(objectname)"
        )
        self.assertNotIn(excluded, available.splitlines())

    def temporary_clone(self) -> AbstractContextManager[MagicMock]:
        destination = self.root / f"clone-{len(self.commands)}"
        destination.mkdir()
        return patch(
            "bump_automation.tempfile.TemporaryDirectory",
            return_value=nullcontext(str(destination)),
        )


class GitlinkBumpIntegrationTest(LocalGitTestCase):
    def bump(
        self,
        submodule: str,
        target: str,
        target_branch: str = "main",
        *,
        dry_run: bool = False,
    ) -> MagicMock:
        with (
            self.temporary_clone(),
            patch("bump_automation._clone_url", return_value=self.remote.as_uri()),
            patch("bump_automation.run", side_effect=self.record_run),
            patch(
                "bump_automation.gh_api",
                side_effect=[[{"sha": target}], [], {"number": 7}, {}],
            ) as api,
        ):
            create_therock_bump(submodule, "token", target_branch, dry_run=dry_run)
        return api

    def test_exact_gitlink_commits_and_local_push_without_blob_fetches(self) -> None:
        # Set the default branch to develop to check that bumps still use main.
        self.git(self.remote, "symbolic-ref", "HEAD", "refs/heads/develop")
        for submodule, config in SUBMODULE_CONFIG.items():
            with self.subTest(submodule=submodule):
                api = self.bump(submodule, self.NEW_SHA)
                branch = f"bump-{submodule.replace('/', '-')}-{self.NEW_SHA[:7]}"
                expected = self.tree(self.main)
                expected[submodule] = f"160000 commit {self.NEW_SHA}"
                self.assert_commit(branch, self.main, expected)
                self.assert_no_fetch_after_preparation()
                self.assertEqual(list(self.clone.iterdir()), [self.clone / ".git"])
                self.assertFalse((self.clone / ".git/modules").exists())
                types = self.git(
                    self.clone,
                    "cat-file",
                    "--batch-all-objects",
                    "--batch-check=%(objecttype)",
                )
                self.assertNotIn("blob", types.splitlines())
                pr = api.call_args_list[2].kwargs["data"]
                self.assertEqual(pr["head"], branch)
                self.assertEqual(pr["base"], "main")
                self.assertEqual(
                    pr["title"],
                    f"Bump {submodule} from {self.OLD_SHA[:7]} to {self.NEW_SHA[:7]}",
                )
                self.assertEqual(
                    api.call_args_list[3].kwargs["data"], {"labels": config["labels"]}
                )

    @unittest.skipUnless(
        sys.platform.startswith("linux"), "requires raw filename bytes"
    )
    def test_bump_preserves_non_utf8_filename(self) -> None:
        self.git(self.seed, "switch", "main")
        filename = os.fsdecode(b"src/file-\xff")
        (self.seed / filename).write_bytes(b"fixture content")
        self.git(self.seed, "add", "--", "src")
        self.git(self.seed, "commit", "-m", "Add non-UTF-8 filename")
        self.git(self.seed, "push", "origin", "main")

        api = self.bump("rocm-systems", self.NEW_SHA)
        self.assert_no_fetch_after_preparation()
        branch = api.call_args_list[2].kwargs["data"]["head"]
        self.assertEqual(
            self.git(self.remote, "rev-parse", f"{branch}:{filename}"),
            self.git(self.remote, "rev-parse", f"main:{filename}"),
        )
        self.assertEqual(
            self.git(self.remote, "rev-parse", f"{branch}:rocm-systems"), self.NEW_SHA
        )

    def test_bump_after_main_advances(self) -> None:
        self.advance_before_push = "main"
        api = self.bump("rocm-systems", self.NEW_SHA)
        branch = api.call_args_list[2].kwargs["data"]["head"]
        expected = self.tree(self.main)
        expected["rocm-systems"] = f"160000 commit {self.NEW_SHA}"
        self.assert_commit(branch, self.main, expected)
        self.assert_no_fetch_after_preparation()

    def test_release_bump_uses_matching_source_and_pr_base(self) -> None:
        target = "release/therock-10.2"
        # Give the release branch a different tip from main.
        self.git(self.remote, "branch", target, self.develop)
        api = self.bump("rocm-libraries", self.NEW_SHA, target)

        self.assertEqual(
            api.call_args_list[0].args[1],
            "repos/ROCm/rocm-libraries/commits?sha=release%2Ftherock-10.2",
        )
        branch = f"bump-rocm-libraries-{target}-{self.NEW_SHA[:7]}"
        endpoint = api.call_args_list[1].args[1]
        self.assertIn("&base=release%2Ftherock-10.2", endpoint)
        self.assertIn(
            f"bump-rocm-libraries-release%2Ftherock-10.2-{self.NEW_SHA[:7]}", endpoint
        )
        pr = api.call_args_list[2].kwargs["data"]
        self.assertEqual(pr["head"], branch)
        self.assertEqual(pr["base"], target)
        self.assertEqual(
            pr["title"],
            f"[{target}] Bump rocm-libraries from {self.OLD_SHA[:7]} to {self.NEW_SHA[:7]}",
        )
        self.assertCountEqual(
            api.call_args_list[3].kwargs["data"]["labels"],
            [
                "ci:run-all-archs",
                "ci:host-asan",
                "gfx950-dcgpu",
                "gfx125X-dcgpu",
                "bump-pr:release",
            ],
        )
        expected = self.tree(target)
        expected["rocm-libraries"] = f"160000 commit {self.NEW_SHA}"
        self.assert_commit(branch, self.develop, expected)
        self.assert_no_fetch_after_preparation()

    def test_bkc_bump_labels_select_only_linux_gfx125x(self) -> None:
        target = "release/bkc/therock-10.3-20261117"
        self.git(self.remote, "branch", target, self.develop)
        for submodule in ("rocm-libraries", "rocm-systems"):
            with self.subTest(submodule=submodule):
                api = self.bump(submodule, self.NEW_SHA, target)
                self.assertEqual(
                    api.call_args_list[2].kwargs["data"]["title"],
                    f"[{target}] Bump {submodule} from {self.OLD_SHA[:7]} to {self.NEW_SHA[:7]}",
                )
                self.assertCountEqual(
                    api.call_args_list[3].kwargs["data"]["labels"],
                    [
                        "bump-pr:bkc",
                        "ci:platform:linux",
                        "ci:exactly",
                        "ci:gfx125X",
                        "ci:skip-jax",
                    ],
                )

    def test_noop_and_dry_run_leave_base_and_remote_unchanged(self) -> None:
        refs = self.git(self.remote, "show-ref")
        cwd = Path.cwd()
        for target, dry_run in ((self.OLD_SHA, False), (self.NEW_SHA, True)):
            with self.subTest(target=target, dry_run=dry_run):
                api = self.bump("rocm-systems", target, dry_run=dry_run)
                self.assertEqual(Path.cwd(), cwd)
                self.assertEqual(self.git(self.remote, "show-ref"), refs)
                self.assertEqual(api.call_count, 1)
                self.assertFalse(
                    any(
                        "read-tree" in cmd or "push" in cmd or "commit-tree" in cmd
                        for cmd in self.commands
                    )
                )
                self.assert_no_fetch_after_preparation()

    def test_missing_and_wrong_mode_paths_fail_before_commit_or_push(self) -> None:
        for path in ("missing", "README.md", "src"):
            with (
                self.subTest(path=path),
                patch.dict(SUBMODULE_CONFIG, {path: SUBMODULE_CONFIG["rocm-systems"]}),
            ):
                refs = self.git(self.remote, "show-ref")
                cwd = Path.cwd()
                with self.assertRaisesRegex(RuntimeError, "gitlink"):
                    self.bump(path, self.NEW_SHA)
                self.assertEqual(Path.cwd(), cwd)
                self.assertEqual(self.git(self.remote, "show-ref"), refs)
                self.assertFalse(
                    any("read-tree" in cmd or "push" in cmd for cmd in self.commands)
                )
                self.assert_no_fetch_after_preparation()

    def test_verification_rejects_extra_changes_before_push(self) -> None:
        def inject_change(cmd: list[str]) -> str:
            if "update-index" in cmd:
                run(["git", "update-index", "--force-remove", "README.md"])
            return self.record_run(cmd)

        with (
            self.temporary_clone(),
            patch("bump_automation._clone_url", return_value=self.remote.as_uri()),
            patch("bump_automation.run", side_effect=inject_change),
            patch("bump_automation.gh_api", side_effect=[[{"sha": self.NEW_SHA}], []]),
            self.assertRaisesRegex(RuntimeError, "must change only"),
        ):
            create_therock_bump("rocm-systems", "token")
        self.assertFalse(any("push" in cmd for cmd in self.commands))
        self.assert_no_fetch_after_preparation()


class SparseRefUpdateIntegrationTest(LocalGitTestCase):
    def test_systems_ref_update(self) -> None:
        for literal_ref in (None, "users/test/reverse-bump"):
            with self.subTest(literal_ref=literal_ref):
                self.assert_sparse_update("rocm-systems", literal_ref=literal_ref)

    def test_ref_update_after_develop_advances(self) -> None:
        self.advance_before_push = "develop"
        self.assert_sparse_update("rocm-systems")

    def test_libraries_ref_update(self) -> None:
        for literal_ref in (None, "release/therock-test"):
            with self.subTest(literal_ref=literal_ref):
                self.assert_sparse_update("rocm-libraries", literal_ref=literal_ref)

    def test_systems_ref_update_with_configured_files(self) -> None:
        self.assert_sparse_update("rocm-systems", include_extra_files=True)

    def test_libraries_ref_update_with_configured_files(self) -> None:
        self.assert_sparse_update("rocm-libraries", include_extra_files=True)

    def assert_sparse_update(
        self,
        submodule: str,
        *,
        include_extra_files: bool = False,
        literal_ref: str | None = None,
    ) -> None:
        config = dict(SUBMODULE_CONFIG[submodule])
        target_branch = literal_ref or "develop"
        pinned_ref = literal_ref or self.NEW_SHA
        if literal_ref:
            self.git(self.remote, "branch", target_branch, self.develop)
        if include_extra_files:
            config["files"] = [
                *config["files"],
                "README.md",
                "ci/config/nested/pin.yml",
            ]
        cwd = Path.cwd()
        with (
            self.temporary_clone(),
            patch.dict(SUBMODULE_CONFIG, {submodule: config}),
            patch(
                "bump_automation.submodule_changed",
                side_effect=lambda before, after, path: path == submodule,
            ),
            patch("bump_automation.get_submodule_sha", return_value=self.OLD_SHA),
            patch("bump_automation.close_stale_prs", return_value=[]),
            patch(
                "bump_automation.get_baseline_run_id_from_merged_pr",
                return_value="67890",
            ) as baseline_lookup,
            patch("bump_automation.close_stale_therock_ref_prs"),
            patch("bump_automation.create_therock_bump") as next_bump,
            patch("bump_automation._clone_url", return_value=self.remote.as_uri()),
            patch("bump_automation.run", side_effect=self.record_run),
            patch("bump_automation.gh_api", return_value={"number": 7}) as api,
        ):
            if literal_ref:
                create_reverse_bump(
                    submodule,
                    None,
                    "token",
                    target_branch=target_branch,
                    therock_ref=literal_ref,
                )
            else:
                handle_push(
                    self.OLD_SHA,
                    self.NEW_SHA,
                    {config["token_key"]: "token"},
                )
        self.assertEqual(Path.cwd(), cwd)
        if literal_ref:
            baseline_lookup.assert_not_called()
            next_bump.assert_not_called()
            branch = f"update-therock-{submodule}/{target_branch}/{literal_ref}"
        else:
            next_bump.assert_called_once_with(submodule, "token")
            branch = f"update-therock-{submodule}-{self.NEW_SHA[:7]}"
        expected = self.tree(self.develop)
        changed = [
            ".github/workflows/build.yml",
            ".github/actions/nested/action.yaml",
        ]
        if config["updater"] == "ci-env":
            changed.append(".github/actions/ci-env/action.yml")
            action = (self.clone / ".github/actions/ci-env/action.yml").read_text()
            self.assertIn(pinned_ref, action)
            baseline = "" if literal_ref else "67890"
            self.assertIn(f'value: "{baseline}"', action)
        for path in changed:
            content = (self.clone / path).read_text()
            self.assertIn(pinned_ref, content)
            self.assertNotIn(self.OLD_SHA, content)
            expected[path] = f"100644 blob {self.git(self.clone, 'hash-object', path)}"
        self.assert_commit(branch, self.develop, expected)
        self.assertTrue((self.clone / "README.md").is_file())
        if include_extra_files:
            for path in (
                "ci/ancestor.txt",
                "ci/config/ancestor.txt",
                "ci/config/nested/pin.yml",
            ):
                self.assertTrue((self.clone / path).is_file(), path)
        else:
            self.assertFalse((self.clone / "ci").exists())
        self.assertFalse((self.clone / "src").exists())
        self.assert_no_fetch_after_preparation()
        self.assertEqual(api.call_args.kwargs["data"]["base"], target_branch)


class ReleaseBumpTest(unittest.TestCase):
    def test_release_submodule_selection(self):
        tokens = {"systems": "s", "libraries": "l", "rocgdb": "r", "mesa-fork": "m"}
        systems = ("rocm-systems", "s")
        libraries = ("rocm-libraries", "l")
        rocgdb = ("debug-tools/rocgdb/source", "r")
        mesa = ("third-party/sysdeps/common/mesa-fork", "m")
        for target in ("main", "release/bkc/therock-10.2"):
            all_submodules = (
                [systems, libraries, rocgdb, mesa]
                if target == "main"
                else [systems, libraries]
            )
            for selection, expected in (
                ("all", all_submodules),
                ("rocm-systems", [systems]),
                ("rocm-libraries", [libraries]),
                ("rocgdb", [rocgdb]),
                ("mesa-fork", [mesa]),
            ):
                for dry_run in (False, True):
                    with (
                        self.subTest(
                            target=target, selection=selection, dry_run=dry_run
                        ),
                        patch("bump_automation.create_therock_bump") as bump,
                    ):
                        handle_schedule(tokens, selection, target, dry_run=dry_run)
                    self.assertEqual(
                        [call.args for call in bump.call_args_list],
                        [(path, credential, target) for path, credential in expected],
                    )
                    self.assertEqual(
                        [call.kwargs for call in bump.call_args_list],
                        [{"dry_run": dry_run}] * len(expected),
                    )


class ReverseBumpDispatchTest(unittest.TestCase):
    TOKENS = [
        "--systems_token",
        "systems-token",
        "--libraries_token",
        "libraries-token",
        "--rocgdb_token",
        "systems-token",
        "--mesa_token",
        "systems-token",
    ]
    REVERSE_ARGS = [
        "--event_type",
        "workflow_dispatch",
        "--operation",
        "reverse-bump",
        "--submodule",
        "rocm-libraries",
    ]

    def test_forward_dispatch_remains_the_default(self):
        args = parse_arguments(["--event_type", "workflow_dispatch", *self.TOKENS])
        self.assertEqual(args.operation, "forward-bump")
        self.assertFalse(args.dry_run)
        self.assertEqual(args.downstream_branch, "develop")
        self.assertEqual(args.pin_mode, "commit")

    def test_manual_forward_preview_dispatch(self):
        with (
            patch("bump_automation.run") as git,
            patch("bump_automation.handle_schedule") as schedule,
            patch("bump_automation.create_reverse_bump") as reverse,
        ):
            main(
                [
                    "--event_type",
                    "workflow_dispatch",
                    *self.TOKENS,
                    "--dry_run",
                    "true",
                ]
            )
        git.assert_not_called()
        reverse.assert_not_called()
        self.assertTrue(schedule.call_args.kwargs["dry_run"])
        self.assertEqual(schedule.call_args.args[1:], ("all", "main"))

    def test_rejects_invalid_reverse_dispatch_inputs(self):
        for overrides in (
            ["--event_type", "push"],
            ["--submodule", "all"],
            ["--submodule", "rocgdb"],
            ["--submodule", "mesa-fork"],
            ["--target_branch", "release/therock-10.2"],
            ["--operation", "forward-bump", "--therock_ref", "main"],
            [
                "--operation",
                "forward-bump",
                "--downstream_branch",
                "users/test/reverse-bump",
            ],
            ["--operation", "forward-bump", "--pin_mode", "ref"],
            ["--downstream_branch", "--bad"],
            ["--downstream_branch", "users/../test"],
            ["--pin_mode", "unknown"],
            ["--pin_mode", "ref", "--therock_ref", "${{ inputs.ref }}"],
            ["--pin_mode", "ref", "--therock_ref", 'bad"ref'],
        ):
            with self.subTest(overrides=overrides), self.assertRaises(SystemExit):
                parse_arguments([*self.REVERSE_ARGS, *self.TOKENS, *overrides])

    def test_omitted_reverse_ref_defaults_to_main(self):
        args = parse_arguments([*self.REVERSE_ARGS, *self.TOKENS])

        self.assertEqual(args.therock_ref, "main")

    def test_empty_reverse_ref_defaults_to_main(self):
        args = parse_arguments([*self.REVERSE_ARGS, *self.TOKENS, "--therock_ref", ""])

        self.assertEqual(args.therock_ref, "main")

    def test_reverse_ref_resolves_with_selected_repository_credentials(self):
        result = run_automation(
            operation="reverse-bump",
            submodule="rocm-systems",
            therock_ref="release/example",
            dry_run=True,
            downstream_branch="users/test/reverse-bump",
        )

        self.assertEqual(
            result.reads[0],
            ("systems-token", "repos/ROCm/TheRock/commits?sha=release%2Fexample"),
        )
        self.assertIn("ci.yml@" + "2" * 40, result.files[".github/workflows/ci.yml"])
        clone = next(command for command in result.commands if command[1] == "clone")
        self.assertEqual(clone[clone.index("--branch") + 1], "users/test/reverse-bump")

    def test_unknown_ref_stops_before_reverse_bump(self):
        with (
            patch("bump_automation.gh_api", side_effect=RuntimeError("bad ref")),
            patch("bump_automation.create_reverse_bump") as reverse,
            self.assertRaisesRegex(RuntimeError, "bad ref"),
        ):
            main(
                [
                    *self.REVERSE_ARGS,
                    *self.TOKENS,
                    "--dry_run",
                    "true",
                ]
            )
        reverse.assert_not_called()


class CreateReverseBumpTest(unittest.TestCase):
    def test_commit_pin_requires_baseline_before_checkout(self):
        for dry_run in (False, True):
            with (
                self.subTest(dry_run=dry_run),
                patch("bump_automation.gh_api", return_value=[]),
                patch("bump_automation.run") as git,
                self.assertRaisesRegex(
                    RuntimeError, "No compatible rocm-libraries baseline"
                ),
            ):
                create_reverse_bump(
                    "rocm-libraries", "2" * 40, "token", dry_run=dry_run
                )
            git.assert_not_called()

    def test_live_reverse_dispatch_publishes(self):
        result = run_automation(operation="reverse-bump")

        self.assertEqual(len(result.pushes), 1)
        self.assertEqual(len(result.pull_requests), 1)
        self.assertEqual(result.pull_requests[0]["base"], "develop")
        self.assertEqual(
            result.pull_requests[0]["title"], "Update TheRock reference to (2222222)"
        )
        clone = next(command for command in result.commands if command[1] == "clone")
        self.assertEqual(clone[clone.index("--branch") + 1], "develop")

    def test_dry_run_does_not_publish(self):
        result = run_automation(operation="reverse-bump", dry_run=True)

        self.assertEqual(result.pushes, [])
        self.assertEqual(result.pull_requests, [])

    def test_literal_pins_target_personal_and_release_branches(self):
        for submodule, branch in (
            ("rocm-systems", "users/test/reverse-bump"),
            ("rocm-libraries", "release/bkc/therock-10.3"),
            ("rocm-libraries", "users/test/reverse-bump"),
        ):
            with self.subTest(submodule=submodule, branch=branch):
                result = run_automation(
                    operation="reverse-bump",
                    submodule=submodule,
                    therock_ref=branch,
                    downstream_branch=branch,
                    pin_mode="ref",
                )

                clone = next(
                    command for command in result.commands if command[1] == "clone"
                )
                self.assertEqual(clone[clone.index("--branch") + 1], branch)
                self.assertEqual(result.pull_requests[0]["base"], branch)
                expected_title = f"Update TheRock reference to ({branch})"
                if branch.startswith("release/"):
                    expected_title = f"[{branch}] {expected_title}"
                self.assertEqual(result.pull_requests[0]["title"], expected_title)
                self.assertEqual(result.pushes[0][-1], result.pull_requests[0]["head"])
                self.assertIn(f"/{branch}/", result.pull_requests[0]["head"])
                self.assertIn(
                    f"ci.yml@{branch}", result.files[".github/workflows/ci.yml"]
                )
                if submodule == "rocm-libraries":
                    self.assertIn(
                        f'value: "{branch}"',
                        result.files[".github/actions/ci-env/action.yml"],
                    )
                    self.assertIn(
                        'value: ""',
                        result.files[".github/actions/ci-env/action.yml"],
                    )
                self.assertFalse(
                    any(endpoint.endswith("/pulls") for _, endpoint in result.reads)
                )
                self.assertFalse(
                    any("/commits" in endpoint for _, endpoint in result.reads)
                )
                self.assertFalse(
                    any(
                        "/actions/runs" in endpoint or "/check-suites/" in endpoint
                        for _, endpoint in result.reads
                    )
                )


class TargetBranchTest(unittest.TestCase):
    def test_valid_targets(self):
        for target in ("main", "release/therock-10.2", "release/bkc/therock-10.2"):
            with self.subTest(target=target):
                self.assertEqual(parse_target_branch(target), target)

    def test_invalid_targets(self):
        for target in (
            "release/therock-",
            "release/bkc/10.2",
            "release/bkc/therock-",
            "release/bkc/therock-foo..bar",
        ):
            with (
                self.subTest(target=target),
                self.assertRaises(argparse.ArgumentTypeError),
            ):
                parse_target_branch(target)


if __name__ == "__main__":
    unittest.main()
