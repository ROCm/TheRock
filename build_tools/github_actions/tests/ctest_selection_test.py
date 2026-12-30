# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise the generic runner through real CTest and CPU-only child processes."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


RUNNER = (
    Path(__file__).resolve().parents[1] / "test_executable_scripts" / "test_runner.py"
)
QUICK_ENTRIES = {"basic", "edges", "numerical", "literal"}


@unittest.skipUnless(shutil.which("ctest"), "CTest is required")
class CtestSelectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.bin_dir = self.root / "bin"
        self.test_dir = self.bin_dir / "example"
        self.test_dir.mkdir(parents=True)
        self.records = self.root / "records"
        self.records.mkdir()
        self.child = self.root / "child.py"
        self.child.write_text(
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "Path(sys.argv[1]).write_text(json.dumps({k: v for k, v in os.environ.items() "
            "if k.startswith('GTEST_SHARD') or k == 'GTEST_TOTAL_SHARDS'}))\n"
            "sys.exit(int(sys.argv[2]))\n",
            encoding="utf-8",
        )
        for name, labels, exit_code in (
            ("basic", "quick;bundles;api", 0),
            ("edges", "quick;bundles;api", 0),
            ("numerical", "quick;bundles;numerics", 1),
            ("literal", "quick;bundles;bundle.api+basic", 0),
            ("excluded", "quick;suppressed;quick_exclude", 0),
            ("ci_excluded", "quick;suppressed;quick_therock_ci_exclude", 0),
            ("other_tier", "standard;api;other-tier", 0),
        ):
            self.add_entry(name, labels, exit_code)

    def add_entry(self, name: str, labels: str, exit_code: int = 0) -> None:
        with (self.test_dir / "CTestTestfile.cmake").open("a", encoding="utf-8") as f:
            f.write(
                f'add_test({name} "{Path(sys.executable).as_posix()}" '
                f'"{self.child.as_posix()}" "{(self.records / name).as_posix()}" {exit_code})\n'
                f'set_tests_properties({name} PROPERTIES LABELS "{labels}")\n'
            )

    def run_runner(self, **overrides: str) -> subprocess.CompletedProcess[str]:
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("GTEST_", "CTEST_"))
        }
        for key in ("TEST_TYPE", "TEST_SHARD_MODE", "SHARD_INDEX", "TOTAL_SHARDS"):
            env.pop(key, None)
        env.update(
            THEROCK_BIN_DIR=str(self.bin_dir),
            TEST_COMPONENT="example",
            AMDGPU_FAMILIES="generic",
        )
        env.update(overrides)
        return subprocess.run(
            [sys.executable, str(RUNNER)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def read_records(self) -> dict[str, dict[str, str]]:
        return {
            path.name: json.loads(path.read_text(encoding="utf-8"))
            for path in self.records.iterdir()
        }

    def clear_records(self) -> None:
        for path in self.records.iterdir():
            path.unlink()

    def test_labels_select_independently_and_preserve_failure(self) -> None:
        # These near matches catch missing anchors or missing regex escaping.
        self.add_entry("prefix_decoy", "quick;api-extra")
        self.add_entry("regex_decoy", "quick;bundleXapibasic")
        for labels, names, succeeds in (
            ("api", {"basic", "edges"}, True),
            ("numerics", {"numerical"}, False),
            ("bundle.api+basic", {"literal"}, True),
        ):
            with self.subTest(labels=labels):
                self.clear_records()
                result = self.run_runner(
                    CTEST_LABELS=labels,
                    TEST_SHARD_MODE="ctest",
                    GTEST_SHARD_INDEX="3",
                    GTEST_TOTAL_SHARDS="4",
                    GTEST_SHARD_STATUS_FILE=str(self.root / "inherited-status"),
                )
                self.assertEqual(
                    result.returncode == 0, succeeds, result.stdout + result.stderr
                )
                records = self.read_records()
                self.assertEqual(set(records), names)
                self.assertTrue(all(not record for record in records.values()), records)

    def test_multiple_labels_union_within_tier(self) -> None:
        for tier, expected in (
            ("quick", {"basic", "edges", "numerical"}),
            ("standard", {"other_tier"}),
        ):
            with self.subTest(tier=tier):
                self.clear_records()
                result = self.run_runner(
                    TEST_TYPE=tier,
                    CTEST_LABELS=" api, numerics,api ",
                    TEST_SHARD_MODE="ctest",
                )
                self.assertEqual(set(self.read_records()), expected)
                self.assertEqual(result.returncode != 0, "numerical" in expected)
                self.assertIn("# CTEST_LABELS: api, numerics\n", result.stdout)

    def test_unknown_labels_fail_even_with_valid_labels(self) -> None:
        for labels in ("typo", "api,typo", "api,API", "api.*", "All Labels:"):
            with self.subTest(labels=labels):
                result = self.run_runner(CTEST_LABELS=labels)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("Unknown CTEST_LABELS", result.stderr)
                self.assertEqual(self.read_records(), {})

    def test_empty_final_selection_fails(self) -> None:
        # Labels exist, but the tier or its exclusions remove every entry.
        for mode in ("auto", "ctest", "gtest"):
            for label in ("other-tier", "suppressed"):
                with self.subTest(mode=mode, label=label):
                    result = self.run_runner(TEST_SHARD_MODE=mode, CTEST_LABELS=label)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("No tests were found", result.stdout + result.stderr)
                    self.assertEqual(self.read_records(), {})

    def test_ctest_shards_cover_each_bundle_once(self) -> None:
        shards = []
        for index in (1, 2):
            self.clear_records()
            result = self.run_runner(
                CTEST_LABELS="api,numerics,bundle.api+basic",
                TEST_SHARD_MODE="ctest",
                SHARD_INDEX=str(index),
                TOTAL_SHARDS="2",
            )
            records = self.read_records()
            self.assertTrue(records, result.stdout + result.stderr)
            self.assertTrue(all(not record for record in records.values()), records)
            self.assertEqual(result.returncode != 0, "numerical" in records)
            shards.append(set(records))
        self.assertFalse(shards[0] & shards[1])
        self.assertEqual(shards[0] | shards[1], QUICK_ENTRIES)

    def test_gtest_mode_visits_every_entry_on_every_shard(self) -> None:
        for index in (1, 2):
            with self.subTest(index=index):
                self.clear_records()
                result = self.run_runner(
                    CTEST_LABELS="api",
                    TEST_SHARD_MODE="gtest",
                    SHARD_INDEX=str(index),
                    TOTAL_SHARDS="2",
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                records = self.read_records()
                self.assertEqual(set(records), {"basic", "edges"})
                self.assertTrue(
                    all(
                        record
                        == {
                            "GTEST_SHARD_INDEX": str(index - 1),
                            "GTEST_TOTAL_SHARDS": "2",
                        }
                        for record in records.values()
                    ),
                    records,
                )

    def test_auto_preserves_component_sharding_defaults(self) -> None:
        fixture = (self.test_dir / "CTestTestfile.cmake").read_text(encoding="utf-8")
        for component, directory, expected in (
            ("hipblaslt", "hipblaslt", {"basic"}),
            ("miopen", "MIOpen", {"basic", "edges"}),
        ):
            with self.subTest(component=component):
                self.clear_records()
                component_dir = self.bin_dir / directory
                component_dir.mkdir()
                (component_dir / "CTestTestfile.cmake").write_text(
                    fixture, encoding="utf-8"
                )
                result = self.run_runner(
                    TEST_COMPONENT=component,
                    CTEST_LABELS="api",
                    SHARD_INDEX="1",
                    TOTAL_SHARDS="2",
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                records = self.read_records()
                self.assertEqual(set(records), expected)
                self.assertTrue(
                    all(
                        record == {"GTEST_SHARD_INDEX": "0", "GTEST_TOTAL_SHARDS": "2"}
                        for record in records.values()
                    ),
                    records,
                )

    def test_auto_single_entry_runs_on_every_gtest_shard(self) -> None:
        # rocBLAS schedules six shards of a single quick-suite CTest entry.
        component_dir = self.bin_dir / "rocblas"
        component_dir.mkdir()
        fixture = (self.test_dir / "CTestTestfile.cmake").read_text(encoding="utf-8")
        (component_dir / "CTestTestfile.cmake").write_text(fixture, encoding="utf-8")
        for index in range(1, 7):
            with self.subTest(index=index):
                self.clear_records()
                result = self.run_runner(
                    TEST_COMPONENT="rocblas",
                    CTEST_LABELS="bundle.api+basic",
                    SHARD_INDEX=str(index),
                    TOTAL_SHARDS="6",
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(
                    self.read_records(),
                    {
                        "literal": {
                            "GTEST_SHARD_INDEX": str(index - 1),
                            "GTEST_TOTAL_SHARDS": "6",
                        }
                    },
                )

    def test_explicit_ctest_single_entry_later_shard_fails(self) -> None:
        result = self.run_runner(
            CTEST_LABELS="bundle.api+basic",
            TEST_SHARD_MODE="ctest",
            SHARD_INDEX="2",
            TOTAL_SHARDS="6",
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("only 1 CTest entries", result.stderr)
        self.assertEqual(self.read_records(), {})

    def test_out_of_range_ctest_shard_fails(self) -> None:
        for mode in ("auto", "ctest"):
            with self.subTest(mode=mode):
                result = self.run_runner(
                    CTEST_LABELS="api",
                    TEST_SHARD_MODE=mode,
                    SHARD_INDEX="9",
                    TOTAL_SHARDS="9",
                )
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("only 2 CTest entries", result.stderr)
                self.assertEqual(self.read_records(), {})

    def test_component_directory_routes_by_tier_with_label_filter(self) -> None:
        component_dir = self.bin_dir / "rocwmma"
        regression_dir = component_dir / "regression"
        regression_dir.mkdir(parents=True)
        fixture = (self.test_dir / "CTestTestfile.cmake").read_text(encoding="utf-8")
        (component_dir / "CTestTestfile.cmake").write_text(fixture, encoding="utf-8")
        (regression_dir / "CTestTestfile.cmake").write_text(
            fixture.replace("basic", "regression_basic"), encoding="utf-8"
        )
        for tier, expected_names in (
            ("quick", {"regression_basic", "edges"}),
            ("standard", {"other_tier"}),
        ):
            with self.subTest(tier=tier):
                self.clear_records()
                result = self.run_runner(
                    TEST_COMPONENT="rocwmma",
                    TEST_TYPE=tier,
                    CTEST_LABELS="api",
                    TEST_SHARD_MODE="ctest",
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(set(self.read_records()), expected_names)

    def test_multi_gpu_prefix_applies_only_to_tier(self) -> None:
        component_dir = self.bin_dir / "hipfft"
        component_dir.mkdir()
        fixture = (self.test_dir / "CTestTestfile.cmake").read_text(encoding="utf-8")
        # Leave the other api entries unchanged to detect over-selection.
        fixture = fixture.replace(
            'LABELS "quick;bundles;api"', 'LABELS "multigpu_quick;api"', 1
        )
        (component_dir / "CTestTestfile.cmake").write_text(fixture, encoding="utf-8")
        result = self.run_runner(
            TEST_COMPONENT="hipfft-multi-gpu",
            CTEST_LABELS="api",
            TEST_SHARD_MODE="ctest",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(set(self.read_records()), {"basic"})

    def test_architecture_and_tier_exclusions_still_apply(self) -> None:
        self.add_entry("gpu", "quick;api;ex_gpu_gfx950")
        self.add_entry("wrong_gpu", "quick;api;ex_gpu_gfx90a")
        self.add_entry("gpu_excluded", "quick;api;ex_gpu_gfx950;quick_exclude")
        self.add_entry(
            "gpu_ci_excluded", "quick;api;ex_gpu_gfx950;quick_therock_ci_exclude"
        )
        result = self.run_runner(
            AMDGPU_FAMILIES="gfx950", CTEST_LABELS="api", TEST_SHARD_MODE="ctest"
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(set(self.read_records()), {"gpu"})

    def test_case_sensitive_existing_label(self) -> None:
        self.add_entry("upper", "quick;API")
        result = self.run_runner(CTEST_LABELS="API", TEST_SHARD_MODE="ctest")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(set(self.read_records()), {"upper"})

    def test_shard_mode_trims_surrounding_whitespace(self) -> None:
        for mode in ("auto", "ctest", "gtest"):
            with self.subTest(mode=mode):
                options = {
                    "CTEST_LABELS": "api",
                    "SHARD_INDEX": "2",
                    "TOTAL_SHARDS": "2",
                }
                self.clear_records()
                baseline = self.run_runner(TEST_SHARD_MODE=mode, **options)
                self.assertEqual(
                    baseline.returncode, 0, baseline.stdout + baseline.stderr
                )
                expected_records = self.read_records()
                self.assertTrue(expected_records)
                self.clear_records()
                result = self.run_runner(TEST_SHARD_MODE=f" \t{mode}\t ", **options)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.read_records(), expected_records)

    def test_invalid_configuration_never_launches_tests(self) -> None:
        for options in (
            {"TEST_SHARD_MODE": "typo"},
            {"TEST_SHARD_MODE": " typo "},
            {"SHARD_INDEX": "0"},
            {"TOTAL_SHARDS": "0"},
            {"SHARD_INDEX": "2", "TOTAL_SHARDS": "1"},
            {"SHARD_INDEX": "invalid"},
            {"CTEST_LABELS": "api,,numerics"},
            {"CTEST_LABELS": ",api"},
            {"CTEST_LABELS": "api,"},
            {"CTEST_LABELS": " , "},
        ):
            with self.subTest(options=options):
                result = self.run_runner(**options)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("ERROR:", result.stderr)
                self.assertEqual(self.read_records(), {})

    def test_defaults_and_category_case_normalization(self) -> None:
        for options in (
            {},
            {"TEST_TYPE": ""},
            {"TEST_TYPE": "QUICK"},
            {"TEST_SHARD_MODE": ""},
            {"TEST_SHARD_MODE": " \t "},
            {"CTEST_LABELS": ""},
            {"CTEST_LABELS": "  "},
        ):
            with self.subTest(options=options):
                self.clear_records()
                result = self.run_runner(**options)
                self.assertNotEqual(result.returncode, 0)  # The numerical child fails.
                records = self.read_records()
                self.assertEqual(set(records), QUICK_ENTRIES)
                self.assertTrue(
                    all(
                        record == {"GTEST_SHARD_INDEX": "0", "GTEST_TOTAL_SHARDS": "1"}
                        for record in records.values()
                    ),
                    records,
                )

    def test_custom_label_is_not_accepted_as_test_type(self) -> None:
        # Preserve the existing error/fallback behavior even if the label exists.
        result = self.run_runner(TEST_TYPE="api", TEST_SHARD_MODE="ctest")
        self.assertIn("Invalid TEST_TYPE 'api'", result.stderr)
        self.assertIn("Falling back to 'quick'", result.stderr)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(set(self.read_records()), QUICK_ENTRIES)

    def test_label_include_and_exclude_regex_partition(self) -> None:
        # Remainder excludes api + numerics; group includes api only.
        group_result = self.run_runner(
            CTEST_LABEL_INCLUDE_REGEX="^api$",
            CTEST_LABEL_DISJOINT_REGEX="^numerics$",
            TEST_SHARD_MODE="ctest",
        )
        self.assertEqual(
            group_result.returncode, 0, group_result.stdout + group_result.stderr
        )
        self.assertEqual(set(self.read_records()), {"basic", "edges"})

        self.clear_records()
        rem_result = self.run_runner(
            CTEST_LABEL_EXCLUDE_REGEX="^api$|^numerics$",
            TEST_SHARD_MODE="ctest",
        )
        self.assertEqual(
            rem_result.returncode, 0, rem_result.stdout + rem_result.stderr
        )
        self.assertEqual(set(self.read_records()), {"literal"})

    def test_label_disjoint_violation_fails_before_running(self) -> None:
        self.add_entry("overlap", "quick;api;numerics")
        result = self.run_runner(
            CTEST_LABEL_INCLUDE_REGEX="^api$",
            CTEST_LABEL_DISJOINT_REGEX="^numerics$",
            TEST_SHARD_MODE="ctest",
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("Disjoint group violation", result.stderr)
        self.assertEqual(self.read_records(), {})

    def test_allow_empty_exits_zero_when_nothing_matches(self) -> None:
        result = self.run_runner(
            CTEST_LABEL_INCLUDE_REGEX="^does_not_exist$",
            CTEST_ALLOW_EMPTY="1",
            TEST_SHARD_MODE="ctest",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("CTEST_ALLOW_EMPTY", result.stdout)
        self.assertEqual(self.read_records(), {})

    def test_combining_ctest_labels_and_include_regex_fails(self) -> None:
        result = self.run_runner(
            CTEST_LABELS="api",
            CTEST_LABEL_INCLUDE_REGEX="^api$",
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("Cannot combine", result.stderr)
        self.assertEqual(self.read_records(), {})

    def test_gtest_sharded_manifest_job_rejects_non_gtest_entry(self) -> None:
        result = self.run_runner(
            CTEST_LABEL_INCLUDE_REGEX="^api$",
            TEST_SHARD_MODE="gtest",
            SHARD_INDEX="1",
            TOTAL_SHARDS="2",
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("non-gtest", result.stderr)
        self.assertEqual(self.read_records(), {})

    def test_gtest_sharded_manifest_job_allows_gtest_entries(self) -> None:
        with (self.test_dir / "CTestTestfile.cmake").open("a", encoding="utf-8") as f:
            f.write(
                f'add_test(gtest_ok "{Path(sys.executable).as_posix()}" '
                f'"{self.child.as_posix()}" "{(self.records / "gtest_ok").as_posix()}" '
                f"0 --gtest_filter=*)\n"
                f'set_tests_properties(gtest_ok PROPERTIES LABELS "quick;gtest_group")\n'
            )
        result = self.run_runner(
            CTEST_LABEL_INCLUDE_REGEX="^gtest_group$",
            TEST_SHARD_MODE="gtest",
            SHARD_INDEX="2",
            TOTAL_SHARDS="2",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            self.read_records(),
            {"gtest_ok": {"GTEST_SHARD_INDEX": "1", "GTEST_TOTAL_SHARDS": "2"}},
        )


if __name__ == "__main__":
    unittest.main()
