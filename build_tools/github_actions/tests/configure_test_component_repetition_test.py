# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
import amdgpu_family_matrix
import baseline_runs
import configure_test_component_repetition as config


class ComponentRepetitionPlanTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.path / "ci_config_api.py").touch()
        self.env = dict(
            os.environ,
            amdgpu_families="gfx120X-all",
            platform="linux",
            test_labels="test:rocblas",
            repetitions="2",
            test_type="comprehensive",
            GITHUB_EVENT_NAME="workflow_dispatch",
            CI_CONFIG_PATH=str(self.path),
        )
        self.env.pop("AMDGPU_TARGETS", None)
        self.families = {
            "gfx120x": "gfx120X-all",
            "gfx110x": "gfx110X-all",
            "gfx1151": "gfx1151",
        }
        self.runners = {
            key: {
                p: {"test-runs-on": f"triage-{p}-{key}"} for p in ("linux", "windows")
            }
            for key in self.families
        }
        self.external = {"runner_labels": self.runners}
        self.component = dict(
            job_name="rocblas",
            test_type="comprehensive",
            test_runner="triage-linux-gfx120x",
            shard_arr=[1, 2],
            total_shards=2,
            test_script="python test.py",
            fetch_artifact_args="--blas",
        )
        self.real_fetch = config.fetch_repetition_components
        self.components = self.mock(
            config, "fetch_repetition_components", [self.component]
        )
        self.external_mock = self.mock(
            config, "load_external_runner_config", self.external
        )
        self.mock(amdgpu_family_matrix, "load_external_runner_config", self.external)
        self.mock(config.subprocess, "check_output", "a" * 40)

        self.baseline = dict(
            id=123,
            event="schedule",
            status="completed",
            conclusion="success",
            head_sha="b" * 40,
            html_url="https://example/run/123",
            created_at="2026-11-26T00:00:00Z",
        )

    def mock(self, module, name, value):
        return self.enterContext(patch.object(module, name, return_value=value))

    def plan(self, **overrides):
        environment = dict(self.env, **overrides)
        return config.create_repetition_plan(
            config.resolve_workflow_inputs(environment), environment
        )

    def assert_column(self, rows, field, expected):
        self.assertEqual({row[field] for row in rows}, expected)

    def assert_plan_error(self, message, **inputs):
        self.assertRaisesRegex(ValueError, message, self.plan, **inputs)

    def real_plan(self, **overrides):
        self.components.side_effect = self.real_fetch
        return self.plan(**overrides)

    def run_main(self, **overrides):
        with patch.object(config.os, "environ", self.env | overrides), patch.object(
            sys, "argv", ["configure"]
        ), patch.object(config, "gha_set_output") as output, patch.object(
            config, "write_repetition_outputs"
        ) as write:
            config.main()
        return output.call_args.args[0], write

    def write_outputs(self, **overrides):
        outputs = self.mock(config, "gha_set_output", None)
        path = self.path / "configuration.json"
        environment = self.env | overrides
        config.write_repetition_outputs(
            config.resolve_workflow_inputs(environment), environment, path
        )
        return json.loads(path.read_text()), outputs.call_args.args[0]

    def test_resolved_inputs_reject_invalid_values_before_planning(self):
        for name, value in (
            ("ci_config_ref", ""),
            ("ci_config_ref", "main\nother"),
            ("repetitions", "101"),
            ("repetitions", "0"),
            ("repetitions", "2.5"),
            ("test_type", "invalid"),
            ("amdgpu_families", ""),
            ("test_labels", ""),
            ("platform", "wsl"),
            ("dry_run", "invalid"),
            ("GITHUB_EVENT_NAME", "push"),
        ):
            with self.subTest(name=name):
                self.assertRaises(
                    ValueError,
                    config.resolve_workflow_inputs,
                    dict(self.env, GITHUB_EVENT_NAME="workflow_dispatch")
                    | {name: value},
                )

    def test_main_resolves_inputs_and_writes_campaign_in_one_call(self):
        runs = self.mock(
            baseline_runs, "query_successful_workflow_runs", [self.baseline]
        )
        path = self.path / "configuration.json"
        with patch.object(
            config.os, "environ", self.env | {"dry_run": "false"}
        ), patch.object(
            sys, "argv", ["configure", "--output", str(path)]
        ), patch.object(
            config, "gha_set_output"
        ) as output:
            config.main()
        manifest = json.loads(path.read_text())
        self.assertEqual(manifest["baseline"]["run_id"], "123")
        self.assertNotIn("expected", manifest)
        self.assertEqual(output.call_args_list[0].args[0], manifest["inputs"])
        transferred = json.loads(output.call_args.args[0]["repetition_config"])
        self.assertEqual(transferred, manifest)
        self.assertEqual(output.call_args.args[0]["artifact_run_id"], "123")
        runs.assert_called_once()

    def test_main_requires_ci_config_instead_of_only_resolving_inputs(self):
        runs = self.mock(
            baseline_runs, "query_successful_workflow_runs", [self.baseline]
        )
        self.external_mock.return_value = None
        with patch.object(
            config.os, "environ", self.env | {"CI_CONFIG_PATH": ""}
        ), patch.object(sys, "argv", ["configure"]), patch.object(
            config, "gha_set_output"
        ):
            self.assertRaisesRegex(ValueError, "could not be loaded", config.main)
        runs.assert_not_called()

    def test_scheduled_main_passes_effective_settings_to_plan(self):
        output, write = self.run_main(
            GITHUB_EVENT_NAME="schedule",
            dry_run="true",
            repetitions="100",
            test_type="",
            ci_config_ref="manual-branch",
            test_labels="",
        )
        inputs, environment, _ = write.call_args.args
        self.assertEqual(inputs.to_workflow_outputs(), config.SCHEDULED_INPUTS)
        self.assertEqual(
            (inputs.ci_config_ref, inputs.repetitions, inputs.dry_run),
            ("main", 20, False),
        )
        self.components.side_effect = self.real_fetch
        _, manifest = config.create_repetition_plan(inputs, environment)
        self.assertEqual(manifest["settings_source"], "schedule")
        self.assertEqual(manifest["inputs"], config.SCHEDULED_INPUTS)
        output["ci_config_ref"] = "changed"
        self.assertEqual(config.SCHEDULED_INPUTS["ci_config_ref"], "main")

    def test_dry_run_resolves_baseline_and_publishes_preview(self):
        self.mock(baseline_runs, "query_successful_workflow_runs", [self.baseline])
        summary = self.path / "summary.md"
        with patch("sys.stdout", new_callable=StringIO) as console:
            manifest, outputs = self.write_outputs(
                dry_run="true", GITHUB_STEP_SUMMARY=str(summary)
            )
        preview = summary.read_text()
        self.assertIn("Component test repetition dry run", preview)
        self.assertIn("[123](https://example/run/123)", preview)
        self.assertIn("Component/target combinations: 1", preview)
        self.assertIn("Planned component executions: 2", preview)
        self.assertIn("Planned shard jobs: 4", preview)
        self.assertIn(
            "| linux | gfx120X-all | rocblas | triage-linux-gfx120x | 2 |", preview
        )
        self.assertIn(preview, console.getvalue())
        self.assertIn('"iteration": [', console.getvalue())
        self.assertNotIn("expected", manifest)
        self.assertEqual(manifest["inputs"]["dry_run"], "true")
        self.assertEqual(outputs["artifact_run_id"], "123")

    def test_plan_preserves_components_iterations_shards_and_pinned_config(self):
        matrix, manifest = self.plan()
        repetition = matrix["include"][0]["repetition_matrix"]
        expected_component = dict(self.component)
        expected_component["fetch_artifact_args"] += " --run-github-repo ROCm/rockrel"
        self.assertEqual(
            repetition, {"iteration": [1, 2], "component": [expected_component]}
        )
        self.assertEqual(repetition["iteration"], [1, 2])
        self.assertEqual(repetition["component"][0]["shard_arr"], [1, 2])
        self.assertNotIn("expected", manifest)
        self.assertEqual(manifest["ci_config_sha"], "a" * 40)
        self.assertTrue(
            all(entry["platform"] == "linux" for entry in matrix["include"])
        )

    def test_component_matrix_limit_is_across_all_targets(self):
        self.components.side_effect = lambda **args: [
            dict(
                self.component,
                job_name=f"component{i}",
                test_runner=f"triage-{args['platform']}-gfx120x",
            )
            for i in range(129)
        ]
        matrix, manifest = self.plan(repetitions="100")
        self.assertEqual(len(matrix["include"]), 129)
        self.assertEqual(
            len(matrix["include"][0]["repetition_matrix"]["iteration"]), 100
        )
        self.assertNotIn("expected", manifest)
        self.assert_plan_error(
            "combinations exceed 256", platform="", repetitions="100"
        )

    def test_custom_routing_and_missing_configuration(self):
        for overrides, runner in (
            (dict(linux_cpu_runner=True, test_runner="triage-cpu"), "triage-cpu"),
            (dict(multi_gpu_runner="triage-multi-gpu"), "triage-multi-gpu"),
        ):
            with self.subTest(runner=runner):
                self.components.return_value = [dict(self.component, **overrides)]
                self.assert_plan_error("not explicitly mapped")
                self.external["cpu_test_runners"] = {"linux": runner}
                self.runners["gfx120x"]["linux"]["test-runs-on-multi-gpu"] = runner
                matrix, _ = self.plan()
                component = matrix["include"][0]["repetition_matrix"]["component"][0]
                self.assertEqual(
                    component.get("multi_gpu_runner") or component["test_runner"],
                    runner,
                )
        for external, components, error in (
            (None, [self.component], "refusing local runner fallback"),
            ({"runner_labels": {}}, [self.component], "No explicit custom GPU runner"),
            (self.external, [], "No selected components"),
        ):
            with self.subTest(error=error):
                self.external_mock.return_value = external
                self.components.return_value = components
                self.assert_plan_error(error)

    def test_baseline_selection_and_missing_baseline(self):
        runs = self.mock(
            baseline_runs,
            "select_successful_nightly_run",
            self.baseline,
        )
        manifest, values = self.write_outputs()
        self.assertEqual(
            (manifest["baseline"]["run_id"], values["artifact_run_id"]), ("123", "123")
        )
        runs.assert_called_once_with(
            github_repository="ROCm/rockrel",
            workflow_name="multi_arch_release.yml",
            branch="main",
            max_runs=10,
        )
        runs.return_value = None
        self.assertRaisesRegex(
            ValueError,
            "No successful scheduled",
            config.write_repetition_outputs,
            config.resolve_workflow_inputs(self.env),
            self.env,
            self.path / "configuration.json",
        )

    def test_explicit_platforms_skip_unsupported_tests(self):
        matrix, manifest = self.real_plan(
            amdgpu_families="gfx120x,gfx110x",
            test_labels="test:rocrtst,test:rocprofiler-sdk,test:amdsmi",
            platform="linux,windows",
            repetitions="2",
            test_type="standard",
        )
        self.assertEqual(len(matrix["include"]), 6)
        self.assert_column(matrix["include"], "platform", {"linux"})
        self.assertNotIn("omitted_platforms", manifest)
        self.assertNotIn("omitted_targets", manifest)
        self.assertNotIn("expected", manifest)
        self.components.reset_mock()
        self.assert_plan_error(
            "No selected components", test_labels="test:amdsmi", platform="windows"
        )
        self.components.assert_called_once()


if __name__ == "__main__":
    unittest.main()
