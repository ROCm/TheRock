# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the hipBLASLt solution-index sweep wrapper and target wiring."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
sys.path.insert(0, os.fspath(Path(__file__).parent.parent / "test_executable_scripts"))

import fetch_test_configurations
import test_hipblaslt_solution_indices
from workflow_utils import WORKFLOWS_DIR, get_workflow_job, load_workflow

WRAPPER_PATH = (
    Path(__file__).parent.parent
    / "test_executable_scripts"
    / "test_hipblaslt_solution_indices.py"
)

_STUB_DRIVER = """\
import json
import sys
from pathlib import Path

argv = sys.argv[1:]
out = Path(argv[argv.index("--out") + 1])
out.mkdir(parents=True, exist_ok=True)
(out / "argv.json").write_text(json.dumps(argv))
(out / "results.json").write_text(
    json.dumps(
        {
            "10": {"outcome": "FAILED", "reason": "race", "kernel": "k_race"},
            "2": {"outcome": "EXCLUDED", "reason": "size", "kernel": "k_big"},
            "5": {"outcome": "PASSED", "kernel": "k_ok"},
        }
    )
)
"""


def _arg_value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


class HipblasltSolutionIndicesTest(unittest.TestCase):
    def test_test_artifacts_workflow_forwards_resolved_amdgpu_targets(self):
        test_artifacts = load_workflow(WORKFLOWS_DIR / "test_artifacts.yml")
        expected_expr = (
            "${{ fromJSON(needs.configure_test_matrix.outputs.test_config)"
            ".amdgpu_targets }}"
        )
        for job_name in ("test_sanity_check", "test_components"):
            with self.subTest(job=job_name):
                job = get_workflow_job(test_artifacts, job_name)
                self.assertEqual(job["with"]["amdgpu_targets"], expected_expr)

        test_component = load_workflow(WORKFLOWS_DIR / "test_component.yml")
        component_job = get_workflow_job(test_component, "test_component")
        self.assertEqual(
            component_job["env"]["AMDGPU_TARGETS"], "${{ inputs.amdgpu_targets }}"
        )

    def test_blank_amdgpu_targets_passes_resolved_target_and_library_to_driver(self):
        for families, expected_target in (
            ("gfx950-dcgpu", "gfx950"),
            ("gfx94X-dcgpu", "gfx942"),
        ):
            with self.subTest(families=families), tempfile.TemporaryDirectory() as tmp:
                test_config = fetch_test_configurations.compute_test_configurations(
                    platform="linux",
                    amdgpu_families=families,
                    amdgpu_targets=[],
                    test_type="comprehensive",
                    test_runs_on="",
                    test_runs_on_cpu="linux-cpu-test-runner",
                )
                self.assertEqual(test_config["amdgpu_targets"], expected_target)
                jobs = [
                    job
                    for job in test_config["components"]
                    if job["job_name"] == "hipblaslt-solution-indices"
                ]
                self.assertEqual(len(jobs), 1)
                self.assertEqual(jobs[0]["total_shards"], 4)

                prefix = Path(tmp).resolve()
                bin_dir = prefix / "bin"
                bin_dir.mkdir()
                driver = (
                    prefix
                    / "share"
                    / "hipblaslt"
                    / "rocjitsu"
                    / "run_solution_indices.py"
                )
                driver.parent.mkdir(parents=True)
                driver.write_text(_STUB_DRIVER)

                env = dict(
                    os.environ,
                    THEROCK_BIN_DIR=str(bin_dir),
                    AMDGPU_FAMILIES=families,
                    AMDGPU_TARGETS=test_config["amdgpu_targets"],
                    SHARD_INDEX="2",
                    TOTAL_SHARDS=str(jobs[0]["total_shards"]),
                )
                proc = subprocess.run(
                    [sys.executable, str(WRAPPER_PATH)],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)

                expected_out = (
                    prefix / "solution-index-results" / f"{expected_target}-shard2of4"
                )
                argv = json.loads((expected_out / "argv.json").read_text())
                self.assertEqual(_arg_value(argv, "--target"), expected_target)
                self.assertEqual(
                    Path(_arg_value(argv, "--library")),
                    prefix / "lib" / "hipblaslt" / "library" / expected_target,
                )
                self.assertEqual(
                    Path(_arg_value(argv, "--rocjitsu")), bin_dir / "rocjitsu"
                )
                self.assertEqual(
                    Path(_arg_value(argv, "--client")), bin_dir / "hipblaslt-test"
                )
                self.assertEqual(_arg_value(argv, "--shard"), "1/4")
                self.assertEqual(
                    _arg_value(argv, "--max-multiply-adds"),
                    str(test_hipblaslt_solution_indices.MAX_MULTIPLY_ADDS),
                )
                self.assertEqual(Path(_arg_value(argv, "--out")), expected_out)

                # Non-passing indices are logged in numeric order; PASSED is omitted.
                self.assertIn("index 2 EXCLUDED (size): k_big", proc.stderr)
                self.assertIn("index 10 FAILED (race): k_race", proc.stderr)
                self.assertLess(
                    proc.stderr.index("index 2 EXCLUDED"),
                    proc.stderr.index("index 10 FAILED"),
                )
                self.assertNotIn("index 5 PASSED", proc.stderr)

    def test_wrapper_rejects_blank_or_multiple_amdgpu_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / "bin"
            bin_dir.mkdir()
            for raw in ("", "   ", "gfx942,gfx950", "gfx950,", ","):
                with self.subTest(raw=raw):
                    with patch.object(
                        test_hipblaslt_solution_indices.subprocess, "run"
                    ) as mock_run:
                        with self.assertRaises(ValueError):
                            test_hipblaslt_solution_indices.main(
                                {
                                    "THEROCK_BIN_DIR": str(bin_dir),
                                    "AMDGPU_TARGETS": raw,
                                }
                            )
                        mock_run.assert_not_called()

    def test_wrapper_cli_exits_nonzero_on_blank_amdgpu_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / "bin"
            bin_dir.mkdir()
            env = dict(
                os.environ,
                THEROCK_BIN_DIR=str(bin_dir),
                AMDGPU_TARGETS="",
            )
            proc = subprocess.run(
                [sys.executable, str(WRAPPER_PATH)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Expected one gfx target in AMDGPU_TARGETS", proc.stderr)

    def test_worker_count_falls_back_to_cpu_count_without_sched_getaffinity(self):
        with (
            patch.object(
                test_hipblaslt_solution_indices.os,
                "sched_getaffinity",
                None,
                create=True,
            ),
            patch.object(
                test_hipblaslt_solution_indices.os, "cpu_count", return_value=8
            ),
        ):
            self.assertEqual(test_hipblaslt_solution_indices.worker_count(), 4)

    def test_wrapper_rejects_invalid_shard_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / "bin"
            bin_dir.mkdir()
            for shard_index, total_shards in (("0", "4"), ("5", "4"), ("1", "0")):
                with self.subTest(shard_index=shard_index, total_shards=total_shards):
                    with self.assertRaises(ValueError):
                        test_hipblaslt_solution_indices.main(
                            {
                                "THEROCK_BIN_DIR": str(bin_dir),
                                "AMDGPU_TARGETS": "gfx950",
                                "SHARD_INDEX": shard_index,
                                "TOTAL_SHARDS": total_shards,
                            }
                        )

    def test_wrapper_warns_and_propagates_exit_code_when_report_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / "bin"
            bin_dir.mkdir()
            fake_result = subprocess.CompletedProcess(args=[], returncode=2)
            with (
                patch.object(
                    test_hipblaslt_solution_indices.subprocess,
                    "run",
                    return_value=fake_result,
                ),
                self.assertLogs(level="WARNING") as logs,
            ):
                rc = test_hipblaslt_solution_indices.main(
                    {
                        "THEROCK_BIN_DIR": str(bin_dir),
                        "AMDGPU_TARGETS": "gfx950",
                    }
                )
            self.assertEqual(rc, 2)
            self.assertTrue(
                any("No results report found" in entry for entry in logs.output)
            )


if __name__ == "__main__":
    unittest.main()
