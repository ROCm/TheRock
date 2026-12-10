# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from base64 import b64decode
from itertools import product
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import zlib
from unittest.mock import patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
import amdgpu_family_matrix
import baseline_runs
import configure_test_component_repetition as config
import fetch_test_configurations as test_config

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
            CI_CONFIG_PATH=str(self.path),
        )
        self.env.pop("test_type", None)
        self.env.pop("AMDGPU_TARGETS", None)
        self.env["BUILD_VARIANT"] = "release"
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
        return config.create_repetition_plan(dict(self.env, **overrides))

    def assert_column(self, rows, field, expected):
        self.assertEqual({row[field] for row in rows}, expected)

    def assert_plan_error(self, message, **inputs):
        self.assertRaisesRegex(ValueError, message, self.plan, **inputs)

    def real_plan(self, **overrides):
        self.write_custom_config()
        self.components.side_effect = self.real_fetch
        return self.plan(**overrides)

    def run_main(self, **overrides):
        with patch.dict(os.environ, self.env | overrides, clear=True), patch.object(
            sys, "argv", ["configure"]
        ), patch.object(config, "gha_set_output") as output, patch.object(
            config, "write_repetition_outputs"
        ) as write:
            config.main()
        return output.call_args.args[0], write

    def write_outputs(self, **overrides):
        outputs = self.mock(config, "gha_set_output", None)
        path = self.path / "manifest.json"
        config.write_repetition_outputs(self.env | overrides, path)
        return json.loads(path.read_text()), outputs.call_args.args[0]

    def test_resolved_inputs_reject_invalid_values_before_checkout(self):
        for name, value in (
            ("ci_config_ref", ""),
            ("ci_config_ref", "main\nother"),
            ("repetitions", "101"),
            ("test_type", "invalid"),
            ("amdgpu_families", ""),
            ("test_labels", ""),
            ("platform", "wsl"),
            ("GITHUB_EVENT_NAME", "push"),
        ):
            with self.subTest(name=name):
                self.assertRaises(
                    ValueError,
                    config.resolve_workflow_inputs,
                    dict(self.env, GITHUB_EVENT_NAME="workflow_dispatch")
                    | {name: value},
                )

    def test_input_resolution_cli_does_not_fetch_baseline_or_load_ci_config(self):
        environment = dict(GITHUB_EVENT_NAME="schedule")
        with patch.dict(os.environ, environment, clear=True), patch.object(
            sys, "argv", ["configure"]
        ), patch.object(config, "gha_set_output") as output:
            config.main()
        self.assertEqual(output.call_args.args[0], config.SCHEDULED_INPUTS)
        self.external_mock.assert_not_called()
        self.components.assert_not_called()

    def test_manual_main_always_resolves_inputs_before_planning(self):
        output, write = self.run_main(
            ci_config_ref=" triage-config ",
            test_type="full",
            repetitions="100",
            platform="",
        )
        environment = write.call_args.args[0]
        self.assertEqual(environment["ci_config_ref"], "triage-config")
        self.assertEqual(environment["test_type"], "full")
        self.assertEqual(
            output,
            dict(
                amdgpu_families="gfx120X-all",
                test_labels="test:rocblas",
                ci_config_ref="triage-config",
                test_type="full",
                repetitions="100",
                platform="",
            ),
        )
        self.assertEqual(output, {name: environment[name] for name in output})

    def test_scheduled_main_passes_effective_settings_to_plan(self):
        output, write = self.run_main(
            GITHUB_EVENT_NAME="schedule",
            repetitions="100",
            test_type="",
            ci_config_ref="manual-branch",
            test_labels="",
        )
        environment = write.call_args.args[0]
        for name, value in config.SCHEDULED_INPUTS.items():
            self.assertEqual(environment[name], value)
        self.assertEqual(
            (environment["ci_config_ref"], environment["repetitions"]), ("main", "20")
        )
        _, manifest = self.real_plan(**environment)
        self.assertEqual(manifest["settings_source"], "schedule")
        self.assertEqual(manifest["inputs"], config.SCHEDULED_INPUTS)
        output["ci_config_ref"] = "changed"
        self.assertEqual(config.SCHEDULED_INPUTS["ci_config_ref"], "main")

    def test_plan_preserves_components_iterations_shards_and_pinned_config(self):
        matrix, manifest = self.plan()
        repetition = matrix["include"][0]["repetition_matrix"]
        expected_component = dict(self.component)
        expected_component["fetch_artifact_args"] += " --run-github-repo ROCm/rockrel"
        self.assertEqual(
            repetition, {"iteration": [1, 2], "component": [expected_component]}
        )
        rows = manifest["expected"]
        self.assertEqual(
            [(e["iteration"], e["shard"]) for e in rows],
            [(1, 1), (1, 2), (2, 1), (2, 2)],
        )
        self.assertEqual(len({e["sample_id"] for e in rows}), 2)
        self.assertEqual(manifest["ci_config_sha"], "a" * 40)
        self.assertTrue(
            all(entry["platform"] == "linux" for entry in matrix["include"])
        )

    def test_manifest_preserves_one_hundred_repetitions_and_shards(self):
        self.components.return_value = [
            dict(self.component, job_name="hip-tests (PAL)", expect_failure=True)
        ]
        _, manifest = self.plan(repetitions="100")
        self.assertEqual(len(manifest["expected"]), 200)
        self.assert_column(manifest["expected"], "iteration", set(range(1, 101)))
        self.assertTrue(all(row["expect_failure"] for row in manifest["expected"]))

    def test_rejects_invalid_inputs_and_component_configuration(self):
        invalid = dict(
            repetitions=("0", "101", "2.5"),
            amdgpu_families=("", "gfx942", "gfx120X-wrong"),
            platform=("wsl",),
            test_labels=("", "test:typo", "ci:run-all-archs"),
            BUILD_VARIANT=("asan",),
            test_type=("invalid",),
        )
        for name, values in invalid.items():
            for value in values:
                with self.subTest(input=name, value=value):
                    self.assertRaises(ValueError, self.plan, **{name: value})
        for name, value in (
            ("test_runner", "production-runner"),
            ("test_type", "quick"),
            ("shard_arr", []),
            ("shard_arr", [2]),
        ):
            with self.subTest(component_field=name, value=value):
                self.components.return_value = [dict(self.component, **{name: value})]
                self.assertRaises(ValueError, self.plan)

    def test_component_matrix_limit_is_across_all_targets(self):
        self.components.side_effect = lambda **args: [
            dict(
                self.component,
                job_name=f"component{i}",
                test_runner=f"triage-{args['platform']}-gfx120x",
            )
            for i in range(129)
        ]
        _, manifest = self.plan(repetitions="100")
        self.assertEqual(len(manifest["expected"]), 25800)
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
                _, manifest = self.plan()
                self.assert_column(manifest["expected"], "runner_label", {runner})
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
            "query_successful_workflow_runs",
            [dict(self.baseline, id=456, event="workflow_dispatch"), self.baseline],
        )
        manifest, values = self.write_outputs()
        transferred = json.loads(
            zlib.decompress(b64decode(values["expected_manifest"]))
        )
        self.assertEqual(transferred, manifest)
        self.assertEqual(
            (manifest["baseline"]["run_id"], values["artifact_run_id"]), ("123", "123")
        )
        targets = json.loads(values["target_matrix"])["include"]
        self.assertEqual(len(targets), 1)
        self.assertEqual(
            (targets[0]["platform"], targets[0]["family"], targets[0]["family_key"]),
            ("linux", "gfx120X-all", "gfx120x"),
        )
        self.assertEqual(targets[0]["repetition_matrix"]["iteration"], [1, 2])
        self.assertEqual(
            targets[0]["repetition_matrix"]["component"][0]["test_runner"],
            "triage-linux-gfx120x",
        )
        runs.return_value = []
        self.assertRaisesRegex(
            ValueError,
            "No successful scheduled",
            config.write_repetition_outputs,
            self.env,
            self.path / "manifest.json",
        )

    def write_custom_config(self):
        # The subprocess reads this minimal custom CI API.
        (self.path / "ci_config_api.py").write_text(
            f"""from types import SimpleNamespace
def load_config(version, config_path):
    return SimpleNamespace(build_runners={{}}, _raw={{}},
        get_gpu_runner_labels=lambda: {self.runners!r})
"""
        )

    def test_real_windows_hip_variants_preserve_backends_and_sample_identity(self):
        matrix, manifest = self.real_plan(
            test_labels="test:hip-tests,test:amdsmi",
            platform="linux,windows",
            test_type="quick",
        )
        components = next(
            target["components"]
            for target in manifest["targets"]
            if target["platform"] == "windows"
        )
        self.assertEqual(
            [(c["job_name"], c["gpu_enable_pal"]) for c in components],
            [("hip-tests (PAL)", "1"), ("hip-tests (ROCR)", "0")],
        )
        for component in components:
            self.assertEqual(component["shard_arr"], [1])
            self.assertEqual(component["test_runner"], "triage-windows-gfx120x")
        self.assert_column(
            manifest["expected"],
            "sample_id",
            {
                f"repeat-{platform}-gfx120x-{iteration}-{component}"
                for platform, component in (
                    ("linux", "hip-tests"),
                    ("linux", "amdsmi"),
                    ("windows", "hip-tests (PAL)"),
                    ("windows", "hip-tests (ROCR)"),
                )
                for iteration in (1, 2)
            },
        )

    def test_component_names_cannot_contain_workflow_separators(self):
        for name in ("", " ", "hip / tests", "hip\ntests", "hip\rtests"):
            with self.subTest(name=name):
                self.components.return_value = [dict(self.component, job_name=name)]
                self.assert_plan_error("Unsupported component job name")

    def test_real_configuration_helper_preserves_selected_tier_runner_and_shards(self):
        self.write_custom_config()
        self.components.side_effect = self.real_fetch
        for tier in (None, "quick", "standard", "full"):
            with self.subTest(tier=tier):
                matrix, manifest = self.plan(**({"test_type": tier} if tier else {}))
                component = manifest["targets"][0]["components"][0]
                self.assertEqual(component["job_name"], "rocblas")
                self.assertEqual(component["test_runner"], "triage-linux-gfx120x")
                self.assertEqual(
                    component["shard_arr"],
                    [1] if tier == "quick" else [1, 2, 3, 4, 5, 6],
                )
                self.assertEqual(
                    (component["test_type"], manifest["test_type"]),
                    (tier or "comprehensive",) * 2,
                )

    def test_empty_platform_selects_only_linux_for_real_amdsmi_configuration(self):
        for runners in self.runners.values():
            runners.pop("windows")
        matrix, manifest = self.real_plan(
            amdgpu_families="gfx120x,gfx110x",
            test_labels="test:amdsmi",
            platform="",
            repetitions="20",
            test_type="comprehensive",
        )
        self.assertEqual(
            {(t["platform"], t["family"]) for t in manifest["targets"]},
            {("linux", "gfx120X-all"), ("linux", "gfx110X-all")},
        )
        self.assertEqual(len(manifest["expected"]), 40)
        self.assert_column(manifest["expected"], "platform", {"linux"})
        self.assert_column(manifest["expected"], "component", {"amdsmi"})
        self.assertEqual(manifest["omitted_platforms"], ["windows"])
        self.assertTrue(
            all(entry["platform"] == "linux" for entry in matrix["include"])
        )
        self.assertEqual(
            [call.kwargs["platform"] for call in self.components.call_args_list],
            ["linux", "linux"],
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
        self.assertEqual(len(manifest["expected"]), 12)
        for rows in (matrix["include"], manifest["targets"], manifest["expected"]):
            self.assert_column(rows, "platform", {"linux"})
        self.assertEqual(manifest["omitted_platforms"], ["windows"])
        self.components.reset_mock()
        self.assert_plan_error(
            "no configured tests", test_labels="test:amdsmi", platform="windows"
        )
        self.components.assert_not_called()

    def test_empty_platform_expands_label_groups_and_mixed_component_support(self):
        self.components.side_effect = lambda **args: [
            dict(
                self.component,
                test_runner=f"triage-{args['platform']}-{args['family'].lower().split('-')[0]}",
            )
        ]
        for labels, platforms, omitted in (
            ("test:tensilelite", {"linux"}, ["windows"]),
            ("test:amdsmi,test:rocblas", {"linux", "windows"}, []),
        ):
            with self.subTest(labels=labels):
                _, manifest = self.plan(test_labels=labels, platform="")
                self.assert_column(manifest["targets"], "platform", platforms)
                self.assertEqual(manifest["omitted_platforms"], omitted)

    def test_shared_gfx94x_family_and_canonical_alias_select_linux(self):
        self.runners["gfx94x"] = {
            "linux": {
                "test-runs-on": "triage-linux-gfx94x",
                "test-runs-on-labels": [{"label": "triage-linux-gfx94x", "count": 1}],
            }
        }
        matrix, manifest = self.real_plan(
            amdgpu_families="gfx94x,GFX94X-DCGPU",
            test_labels="test:amdsmi",
            platform="",
        )
        self.assertEqual(len(manifest["targets"]), 1)
        target = manifest["targets"][0]
        self.assertEqual(
            (target["family_key"], target["family"], target["platform"]),
            ("gfx94x", "gfx94X-dcgpu", "linux"),
        )
        self.assertEqual(
            target["components"][0]["test_runner"],
            "triage-linux-gfx94x",
        )
        self.assert_column(
            manifest["expected"],
            "sample_id",
            {"repeat-linux-gfx94x-1-amdsmi", "repeat-linux-gfx94x-2-amdsmi"},
        )

        self.components.side_effect = None
        self.assert_plan_error(
            "AMDGPU family gfx94x is not configured for windows",
            amdgpu_families="gfx94x",
            platform="windows",
        )

    def test_automatic_platforms_skip_gfx90a_windows_placeholder(self):
        self.runners["gfx90a"] = {"linux": {"test-runs-on": "triage-linux-gfx90a"}}
        matrix, manifest = self.real_plan(
            amdgpu_families="gfx120x,gfx110x,gfx1151,gfx90a",
            test_labels="test:hip-tests,test:amdsmi",
            platform="",
            test_type="quick",
        )
        self.assertEqual(len(manifest["targets"]), 7)
        self.assertFalse(
            any(
                entry["platform"] == "windows" and entry["family_key"] == "gfx90a"
                for entry in matrix["include"]
            )
        )
        self.assertEqual(
            manifest["omitted_targets"],
            [
                dict(
                    family_key="gfx90a",
                    platform="windows",
                    reason="No configured GPU artifact targets",
                )
            ],
        )
        self.assertFalse(
            any(
                row["family"] == "gfx90a" and row["platform"] == "windows"
                for row in manifest["expected"]
            )
        )
        self.assert_plan_error(
            "No configured GPU artifact targets for gfx90a/windows",
            amdgpu_families="gfx90a",
            test_labels="test:hip-tests",
            platform="linux,windows",
        )

    def test_automatic_platforms_skip_inactive_runner_pools(self):
        for pool in (
            {},
            {"test-runs-on": ""},
            {"test-runs-on-labels": [{"label": "disabled", "count": 0}]},
        ):
            with self.subTest(pool=pool):
                self.runners["gfx120x"]["windows"] = pool
                _, manifest = self.plan(platform="")
                self.assertEqual(len(manifest["targets"]), 1)
                self.assertEqual(
                    manifest["omitted_targets"],
                    [
                        dict(
                            family_key="gfx120x",
                            platform="windows",
                            reason="No explicit custom GPU runner mapping",
                        )
                    ],
                )
                self.assert_plan_error(
                    "No explicit custom GPU runner mapping", platform="linux,windows"
                )
        self.runners["gfx120x"]["linux"] = {}
        self.assert_plan_error("No supported family/platform selection", platform="")

    def test_unknown_family_and_unusable_family_selection_fail(self):
        self.assert_plan_error("Unknown AMDGPU family", amdgpu_families="gfx999999")
        self.components.assert_not_called()
        with patch.dict(
            test_config.test_matrix,
            rocblas=dict(test_config.test_matrix["rocblas"], platform=["windows"]),
        ):
            self.assert_plan_error(
                "No supported family/platform selection for: gfx94x",
                amdgpu_families="gfx94x",
                platform="",
            )

    def test_selected_target_output_preserves_each_nested_matrix(self):
        def components(*, family, platform, environment):
            key = family.lower().split("-")[0]
            runner = f"triage-{platform}-{key}"
            names = ("hip-tests", "amdsmi", "rocprofiler-systems")
            if platform == "windows":
                names = ("hip-tests (PAL)", "hip-tests (ROCR)")
            entries = [
                dict(self.component, job_name=name, test_runner=runner)
                for name in names
            ]
            if platform == "windows":
                for entry, pal in zip(entries, ("1", "0")):
                    entry["gpu_enable_pal"] = pal
            return entries

        self.components.side_effect = components
        self.mock(baseline_runs, "query_successful_workflow_runs", [self.baseline])
        manifest, outputs = self.write_outputs(
            amdgpu_families="gfx120X-all,gfx110X-all,gfx1151", platform=""
        )
        targets = json.loads(outputs["target_matrix"])["include"]
        self.assertEqual(len(targets), 15)
        self.assertEqual(
            {(target["platform"], target["family_key"]) for target in targets},
            set(product(("linux", "windows"), self.families)),
        )
        samples = set()
        for target in targets:
            matrix = target["repetition_matrix"]
            self.assertEqual(matrix["iteration"], [1, 2])
            self.assertEqual(len(matrix["component"]), 1)
            component = matrix["component"][0]
            self.assertEqual(target["component"], component["job_name"])
            if target["platform"] == "windows":
                self.assertEqual(
                    component["gpu_enable_pal"],
                    "1" if component["job_name"] == "hip-tests (PAL)" else "0",
                )
            self.assertEqual(component["shard_arr"], [1, 2])
            self.assertEqual(
                component["test_runner"],
                f"triage-{target['platform']}-{target['family_key']}",
            )
            self.assertEqual(target["family"], self.families[target["family_key"]])
            for iteration in matrix["iteration"]:
                samples.add(
                    f"repeat-{target['platform']}-{target['family_key']}"
                    f"-{iteration}-{component['job_name']}"
                )
        self.assertEqual(samples, {row["sample_id"] for row in manifest["expected"]})
        self.assertEqual(len(samples), 30)
        self.assertEqual(len(manifest["expected"]), 60)
        self.assertEqual(
            len({(t["platform"], t["family_key"], t["component"]) for t in targets}),
            len(targets),
        )

if __name__ == "__main__":
    unittest.main()
