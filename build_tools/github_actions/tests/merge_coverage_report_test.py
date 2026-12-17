# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

# Add repo root to PYTHONPATH
sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import merge_coverage_report


class TempDirTestBase(unittest.TestCase):
    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp_dir.cleanup)
        self.root = Path(self._temp_dir.name)

    def touch(self, relative_path: str) -> Path:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path


class RunCommandTest(unittest.TestCase):
    def test_logs_the_command_before_running_it(self):
        command = ["/llvm/llvm-cov", "export", "/build dir/libhiprand.so"]

        with mock.patch("subprocess.run") as run, self.assertLogs() as logs:
            merge_coverage_report.run_command(command)

        self.assertEqual(
            logs.output,
            ["INFO:root:++ Exec: /llvm/llvm-cov export '/build dir/libhiprand.so'"],
        )
        run.assert_called_once_with(command, check=True)


class FindProfrawFilesTest(TempDirTestBase):
    def test_searches_recursively_and_ignores_other_files(self):
        self.touch("shard0/a-1234.profraw")
        self.touch("shard1/nested/b-5678.profraw")
        self.touch("shard1/test-output.xml")

        found = merge_coverage_report.find_profraw_files(self.root)

        self.assertEqual([f.name for f in found], ["a-1234.profraw", "b-5678.profraw"])

    def test_empty_directory_yields_nothing(self):
        self.assertEqual(merge_coverage_report.find_profraw_files(self.root), [])


class ResolveObjectsTest(TempDirTestBase):
    def test_versioned_symlinks_collapse_to_one_object(self):
        real = self.touch("lib/libhiprand.so.1.0")
        (self.root / "lib" / "libhiprand.so").symlink_to(real)
        (self.root / "lib" / "libhiprand.so.1").symlink_to(real)

        objects = merge_coverage_report.resolve_objects(
            self.root, ["lib/libhiprand.so*"]
        )

        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0].resolve(), real.resolve())

    def test_multiple_globs_are_combined(self):
        self.touch("lib/libhiprand.so")
        self.touch("bin/hiprand_tool")

        objects = merge_coverage_report.resolve_objects(
            self.root, ["lib/libhiprand.so*", "bin/hiprand_*"]
        )

        self.assertEqual(
            sorted(o.name for o in objects), ["hiprand_tool", "libhiprand.so"]
        )

    def test_directories_are_not_treated_as_objects(self):
        (self.root / "lib" / "libhiprand.so.d").mkdir(parents=True)

        self.assertEqual(
            merge_coverage_report.resolve_objects(self.root, ["lib/libhiprand.so*"]), []
        )

    def test_unmatched_glob_yields_nothing(self):
        self.assertEqual(
            merge_coverage_report.resolve_objects(self.root, ["lib/nothing*"]), []
        )


class CommandConstructionTest(TempDirTestBase):
    def test_merge_passes_every_profraw_file(self):
        profraw_files = [self.touch("a.profraw"), self.touch("b.profraw")]
        output = self.root / "out" / "coverage.profdata"
        llvm_profdata = Path("/llvm/llvm-profdata")

        with mock.patch("subprocess.run") as run:
            merge_coverage_report.merge_profraw(llvm_profdata, profraw_files, output)

        command = run.call_args.args[0]
        self.assertEqual(command[:3], [str(llvm_profdata), "merge", "-sparse"])
        self.assertEqual(command[-2:], [str(profraw_files[0]), str(profraw_files[1])])
        self.assertTrue(output.parent.is_dir())

    def test_export_passes_the_first_object_positionally(self):
        objects = [self.touch("lib/a.so"), self.touch("lib/b.so")]
        output = self.root / "out" / "coverage.info"
        llvm_cov = Path("/llvm/llvm-cov")
        profdata = Path("/tmp/coverage.profdata")

        with mock.patch("subprocess.run") as run:
            merge_coverage_report.export_lcov(llvm_cov, profdata, objects, output)

        command = run.call_args.args[0]
        self.assertEqual(command[:3], [str(llvm_cov), "export", str(objects[0])])
        self.assertIn("-object", command)
        self.assertEqual(command[-2:], [f"-instr-profile={profdata}", "--format=lcov"])

    def test_summary_reports_and_captures_the_table(self):
        objects = [self.touch("lib/a.so")]
        output = self.root / "out" / "coverage_summary.txt"
        table = "Filename  Cover\nTOTAL     77.78%\n"

        with mock.patch("subprocess.run", return_value=mock.Mock(stdout=table)) as run:
            merge_coverage_report.write_summary(
                Path("/llvm/llvm-cov"), Path("/tmp/c.profdata"), objects, output
            )

        self.assertEqual(run.call_args.args[0][1], "report")
        self.assertEqual(output.read_text(), table)


class MainTest(TempDirTestBase):
    def _argv(self, *extra: str) -> list[str]:
        return [
            "--profraw-dir",
            os.fspath(self.root / "profraw"),
            "--rocm-dir",
            os.fspath(self.root / "rocm"),
            "--object-globs",
            "lib/libhiprand.so*",
            *extra,
        ]

    def test_missing_profiles_fail_by_default(self):
        (self.root / "profraw").mkdir()

        self.assertEqual(merge_coverage_report.main(self._argv()), 1)

    def test_artifact_only_detects_working_options_for_both_outputs(self):
        self.touch("profraw/a.profraw")
        self.touch("rocm/lib/libhiprand.so")
        argv = self._argv(
            "--artifact-only",
            "--profdata-output",
            os.fspath(self.root / "coverage.profdata"),
            "--lcov-output",
            os.fspath(self.root / "coverage.info"),
            "--summary-output",
            os.fspath(self.root / "coverage_summary.txt"),
        )
        option = "--respect-coverage-exclusion-markers"
        for help_text in (f"  {option}    Scan sources\n", "Older LLVM help\n"):
            with self.subTest(help_text=help_text), mock.patch(
                "subprocess.run",
                side_effect=[
                    mock.Mock(),  # merge
                    mock.Mock(stdout=help_text),  # export --help
                    mock.Mock(),  # export
                    mock.Mock(stdout=help_text),  # report --help
                    mock.Mock(stdout="TOTAL 77.78%\n"),  # report
                ],
            ) as run:
                self.assertEqual(merge_coverage_report.main(argv), 0)

            commands = [call.args[0][1:] for call in run.call_args_list]
            self.assertEqual(
                [cmd[0] for cmd in commands],
                ["merge", "export", "export", "report", "report"],
            )
            self.assertEqual(commands[1], ["export", "--help"])
            self.assertEqual(commands[3], ["report", "--help"])
            for command in (commands[2], commands[4]):
                self.assertEqual(f"{option}=false" in command, option in help_text)
            self.assertEqual(
                (self.root / "coverage_summary.txt").read_text(), "TOTAL 77.78%\n"
            )

    def test_missing_profiles_are_tolerated_with_allow_empty(self):
        (self.root / "profraw").mkdir()

        self.assertEqual(merge_coverage_report.main(self._argv("--allow-empty")), 0)

    def test_unmatched_object_globs_fail(self):
        self.touch("profraw/a.profraw")

        self.assertEqual(merge_coverage_report.main(self._argv()), 1)

    def test_happy_path_invokes_both_llvm_tools(self):
        self.touch("profraw/shard0/a.profraw")
        self.touch("rocm/lib/libhiprand.so")

        with mock.patch("subprocess.run") as run:
            exit_code = merge_coverage_report.main(
                self._argv(
                    "--profdata-output",
                    os.fspath(self.root / "out" / "coverage.profdata"),
                    "--lcov-output",
                    os.fspath(self.root / "out" / "coverage.info"),
                )
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(run.call_count, 2)
        llvm_bin_dir = self.root / "rocm" / "lib" / "llvm" / "bin"
        invoked = [call.args[0][0] for call in run.call_args_list]
        self.assertEqual(
            invoked,
            [str(llvm_bin_dir / "llvm-profdata"), str(llvm_bin_dir / "llvm-cov")],
        )

    def test_source_filter_applies_to_both_reports(self):
        self.touch("profraw/shard0/a.profraw")
        self.touch("rocm/lib/libhiprand.so")
        source_filter = r"(^|/)projects/hipblaslt/tensilelite/"

        with mock.patch("subprocess.run", return_value=mock.Mock(stdout="")) as run:
            exit_code = merge_coverage_report.main(
                self._argv(
                    "--profdata-output",
                    os.fspath(self.root / "out" / "coverage.profdata"),
                    "--lcov-output",
                    os.fspath(self.root / "out" / "coverage.info"),
                    "--summary-output",
                    os.fspath(self.root / "out" / "coverage_summary.txt"),
                    "--ignore-filename-regex",
                    source_filter,
                )
            )

        self.assertEqual(exit_code, 0)
        # merge, then export and report off the one index.
        subcommands = [call.args[0][1] for call in run.call_args_list]
        self.assertEqual(subcommands, ["merge", "export", "report"])
        for call in run.call_args_list[1:]:
            self.assertIn(f"--ignore-filename-regex={source_filter}", call.args[0])


if __name__ == "__main__":
    unittest.main()
