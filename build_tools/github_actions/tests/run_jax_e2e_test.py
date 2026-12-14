# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for external-builds/jax/run_jax_e2e.py."""

import contextlib
import io
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
SELECTION_DIR = REPO_ROOT / "external-builds" / "jax" / "test_selection"

sys.path.insert(0, os.fspath(REPO_ROOT / "external-builds" / "jax"))

import run_jax_e2e as e2e

STACK = {
    "jax": "0.11.2",
    "jaxlib": "0.11.2",
    "jax-rocm10-plugin": "0.11.2+rocm10.2.0a20261016",
    "jax-rocm10-pjrt": "0.11.2+rocm10.2.0a20261016",
}


class WorkloadListTest(unittest.TestCase):
    def read(self, text: str) -> list[e2e.Workload]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "list.txt"
            path.write_text(text)
            return e2e.read_workload_list(path)

    def test_lines_comments_and_blanks(self):
        workloads = self.read(
            "# header\n\nmaxtext_release llama3_1_8b 8  # dense\nflax_release resnet 4\n"
        )

        self.assertEqual(
            workloads,
            [
                e2e.Workload("maxtext_release", "llama3_1_8b", 8),
                e2e.Workload("flax_release", "resnet", 4),
            ],
        )

    def test_a_malformed_line_names_its_place(self):
        for line in ["maxtext_release llama3_1_8b", "a b eight", "a b 0", "a b 1 c"]:
            with self.subTest(line=line), self.assertRaisesRegex(ValueError, ":1:"):
                self.read(line + "\n")

    def test_a_list_naming_nothing_is_an_error(self):
        with self.assertRaises(ValueError):
            self.read("# nothing here\n")


class CheckedInListsTest(unittest.TestCase):
    def test_large_covers_medium(self):
        medium = e2e.read_workload_list(SELECTION_DIR / "e2e_medium.txt")
        large = e2e.read_workload_list(SELECTION_DIR / "e2e_large.txt")

        self.assertLessEqual(set(medium), set(large))

    def test_gpu_counts_are_ones_jax_lab_ci_uses(self):
        for name in ["e2e_medium.txt", "e2e_large.txt"]:
            with self.subTest(name=name):
                workloads = e2e.read_workload_list(SELECTION_DIR / name)
                self.assertLessEqual({w.gpus for w in workloads}, {1, 4, 8})


class VisibleDevicesTest(unittest.TestCase):
    def test_without_a_restriction_takes_the_first_ones(self):
        self.assertEqual(e2e.visible_devices({}, 4), "0,1,2,3")

    def test_stays_inside_an_existing_restriction(self):
        env = {"HIP_VISIBLE_DEVICES": "4,5,6,7"}

        self.assertEqual(e2e.visible_devices(env, 2), "4,5")
        self.assertEqual(e2e.visible_devices(env, 4), "4,5,6,7")

    def test_too_few_visible_is_an_error(self):
        with self.assertRaises(ValueError):
            e2e.visible_devices({"HIP_VISIBLE_DEVICES": "0,1"}, 8)


class StackTest(unittest.TestCase):
    def test_constraints_pin_every_wheel_under_test(self):
        self.assertEqual(
            e2e.constraints(STACK).splitlines(),
            [
                "jax==0.11.2",
                "jax-rocm10-pjrt==0.11.2+rocm10.2.0a20261016",
                "jax-rocm10-plugin==0.11.2+rocm10.2.0a20261016",
                "jaxlib==0.11.2",
            ],
        )

    def install(self, names: list[str]) -> list[str]:
        """A site directory holding a dist-info for each name, at version 1."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in names:
            info = Path(tmp.name) / f"{name}-1.dist-info"
            info.mkdir()
            (info / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {name}\nVersion: 1\n"
            )
        return [tmp.name]

    def test_a_missing_plugin_is_an_error(self):
        site = self.install(["jax", "jaxlib"])

        with self.assertRaisesRegex(RuntimeError, "plugin"):
            e2e.installed_jax_stack(site)

    def test_names_are_normalized(self):
        site = self.install(
            ["jax", "jaxlib", "jax_rocm10_plugin", "jax_rocm10_pjrt", "numpy"]
        )

        self.assertEqual(
            set(e2e.installed_jax_stack(site)),
            {"jax", "jaxlib", "jax-rocm10-plugin", "jax-rocm10-pjrt"},
        )


@unittest.skipIf(os.name == "nt", "jax-lab runs on Linux only")
class WorkloadEnvTest(unittest.TestCase):
    def setUp(self):
        self.env = e2e.workload_env(
            {"PATH": "/usr/bin", "HIP_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"},
            e2e.Workload("flax_release", "resnet", 4),
            runner="linux-gfx942-8gpu-ossci-rocm",
            rocm_version="10.2.0a20261016",
            constraint_file=Path("/tmp/constraints.txt"),
        )

    def test_runs_the_wheels_under_test(self):
        self.assertEqual(self.env["JAXLIB_VERSION"], "preinstalled")
        self.assertEqual(self.env["PIP_CONSTRAINT"], "/tmp/constraints.txt")
        self.assertEqual(self.env["PYTHON"], sys.executable)

    def test_names_the_run_as_jax_lab_ci_does(self):
        python = f"{sys.version_info.major}.{sys.version_info.minor}"
        self.assertEqual(self.env["COMBO"], f"4gpu-resnet-flax_release-py{python}")
        self.assertEqual(self.env["RUNNER"], "linux-gfx942-8gpu-ossci-rocm")
        self.assertEqual(self.env["ROCM_VERSION"], "10.2.0a20261016")
        self.assertEqual(self.env["ROCM_TAG"], "therock-10.2.0a20261016")

    def test_takes_the_workloads_gpu_count(self):
        self.assertEqual(self.env["HIP_VISIBLE_DEVICES"], "0,1,2,3")

    def test_keeps_the_callers_environment(self):
        self.assertEqual(self.env["PATH"], "/usr/bin")

    def test_keeps_transformers_off_tensorflow(self):
        self.assertEqual(self.env["USE_TF"], "0")


def running(pid: int) -> bool:
    """Whether pid still runs. A killed orphan stays a zombie where PID 1 does
    not reap, as in a container started with `sleep infinity`."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return False
    return stat.rpartition(")")[2].split()[0] != "Z"


@unittest.skipIf(os.name == "nt", "jax-lab runs on Linux only")
class RunWorkloadTest(unittest.TestCase):
    def run_script(self, script: str, timeout_minutes: float) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            lab = Path(tmp)
            (lab / "targets" / "t").mkdir(parents=True)
            (lab / "targets" / "t" / "run.sh").write_text(script)
            return e2e.run_workload(
                lab, e2e.Workload("t", "w", 1), dict(os.environ), timeout_minutes
            )

    def test_exit_codes(self):
        self.assertEqual(self.run_script('[ "$1" = w ]\n', 1), "passed")
        self.assertEqual(self.run_script("exit 3\n", 1), "failed")

    def test_a_hang_is_killed_with_its_children(self):
        # 0.02 minutes is about a second.
        self.assertEqual(self.run_script("sleep 60 &\nwait\n", 0.02), "timed out")

    def test_a_child_left_after_a_clean_exit_is_killed(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "child.pid"
            script = f"sleep 60 &\necho $! > {pid_file}\n"

            self.assertEqual(self.run_script(script, 1), "passed")

            pid = int(pid_file.read_text())
            deadline = time.monotonic() + 5
            while running(pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(running(pid))


@unittest.skipIf(os.name == "nt", "jax-lab runs on Linux only")
class MainTest(unittest.TestCase):
    # A stand-in for jax-lab's run.sh: notes that it ran, hangs for the workload
    # named in HANG, writes result.json unless told not to, and fails for the
    # workload named in FAIL.
    RUN_SH = (
        'touch "ran-$1"\n'
        '[ "$1" != "$HANG" ] || sleep 60\n'
        '[ -n "$NO_RESULT" ] || {\n'
        '  mkdir -p "targets/maxtext_release/run_artifacts/$1"\n'
        "  echo '{}' > \"targets/maxtext_release/run_artifacts/$1/result.json\"\n"
        "}\n"
        '[ "$1" != "$FAIL" ]\n'
    )

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.lab = self.tmp / "jax-lab"
        (self.lab / "targets" / "maxtext_release").mkdir(parents=True)
        (self.lab / "targets" / "maxtext_release" / "run.sh").write_text(self.RUN_SH)
        self.list = self.tmp / "list.txt"
        self.list.write_text("maxtext_release llama3_1_8b 8\n")
        patch = mock.patch.object(e2e, "installed_jax_stack", lambda: STACK)
        patch.start()
        self.addCleanup(patch.stop)
        # Each test sets FAIL, HANG or NO_RESULT for the run.sh above.
        for name in ["FAIL", "HANG", "NO_RESULT"]:
            env = mock.patch.dict(os.environ, {name: ""})
            env.start()
            self.addCleanup(env.stop)

    def ran(self) -> set[str]:
        return {p.name.removeprefix("ran-") for p in self.lab.glob("ran-*")}

    def argv(self, *extra: str) -> list[str]:
        return [
            "--jax-lab-dir",
            os.fspath(self.lab),
            "--workload-list",
            os.fspath(self.list),
            "--results-dir",
            os.fspath(self.tmp / "results"),
            "--runner",
            "local",
            "--rocm-version",
            "10.2.0a20261016",
            *extra,
        ]

    def test_dry_run_prints_without_running(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(e2e.main(self.argv("--dry-run")), 0)

        self.assertEqual(self.ran(), set())
        self.assertIn("targets/maxtext_release/run.sh llama3_1_8b", out.getvalue())

    def test_dry_run_still_writes_the_constraints(self):
        with contextlib.redirect_stdout(io.StringIO()):
            e2e.main(self.argv("--dry-run"))

        self.assertEqual(
            (self.tmp / "results" / "constraints.txt").read_text(),
            e2e.constraints(STACK),
        )

    def test_a_target_jax_lab_lacks_fails_before_running_anything(self):
        self.list.write_text("maxtext_release llama3_1_8b 8\nno_such_target x 1\n")

        with self.assertRaises(FileNotFoundError):
            e2e.main(self.argv())
        self.assertEqual(self.ran(), set())

    def test_every_workload_runs_and_one_failure_fails_the_run(self):
        self.list.write_text(
            "maxtext_release llama3_1_8b 8\nmaxtext_release gemma3_4b 8\n"
        )
        os.environ["FAIL"] = "llama3_1_8b"

        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(e2e.main(self.argv()), 1)

        self.assertEqual(self.ran(), {"llama3_1_8b", "gemma3_4b"})
        self.assertIn("1 of 2 workloads did not pass", out.getvalue())

    def test_a_timeout_stops_the_run(self):
        self.list.write_text(
            "maxtext_release llama3_1_8b 8\nmaxtext_release gemma3_4b 8\n"
        )
        os.environ["HANG"] = "llama3_1_8b"

        # 0.02 minutes is about a second.
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(e2e.main(self.argv("--timeout-minutes", "0.02")), 1)

        self.assertEqual(self.ran(), {"llama3_1_8b"})
        self.assertIn("timed out  maxtext_release/llama3_1_8b", out.getvalue())
        self.assertIn("not run  maxtext_release/gemma3_4b", out.getvalue())

    def test_each_result_is_collected(self):
        self.list.write_text(
            "maxtext_release llama3_1_8b 8\nmaxtext_release gemma3_4b 8\n"
        )

        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(e2e.main(self.argv()), 0)

        results = self.tmp / "results" / "maxtext_release"
        for name in ["llama3_1_8b", "gemma3_4b"]:
            with self.subTest(name=name):
                self.assertTrue((results / name / "result.json").is_file())

    def test_a_pass_without_a_result_is_a_failure(self):
        os.environ["NO_RESULT"] = "1"

        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(e2e.main(self.argv()), 1)

        self.assertIn("passed but wrote no result.json", out.getvalue())

    def test_replacing_the_wheels_under_test_stops_the_run(self):
        stacks = iter([STACK, {**STACK, "jax": "0.12.0"}])

        with mock.patch.object(e2e, "installed_jax_stack", lambda: next(stacks)):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                with self.assertRaisesRegex(RuntimeError, "replaced"):
                    e2e.main(self.argv())

        # The workloads that ran are still reported.
        self.assertIn("passed  maxtext_release/llama3_1_8b", out.getvalue())


if __name__ == "__main__":
    unittest.main()
