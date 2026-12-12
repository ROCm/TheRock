# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# test_runner has module-level code that reads env vars and calls sys.exit
# if TEST_COMPONENT is missing. Set required env vars before importing.
_tmpdir = tempfile.mkdtemp()
os.environ.setdefault("THEROCK_BIN_DIR", _tmpdir)
os.environ.setdefault("TEST_COMPONENT", "miopen")

sys.path.insert(0, os.fspath(Path(__file__).parent.parent / "test_executable_scripts"))

import test_runner


class FindMatchingGpuArchTest(unittest.TestCase):
    """Tests for find_matching_gpu_arch()."""

    def test_exact_match(self):
        available = {"gfx1151", "gfx115X", "gfx11X"}
        self.assertEqual(
            test_runner.find_matching_gpu_arch("gfx1151", available), "gfx1151"
        )

    def test_wildcard_one_char(self):
        available = {"gfx1150", "gfx115X", "gfx11X"}
        self.assertEqual(
            test_runner.find_matching_gpu_arch("gfx1151", available), "gfx115X"
        )

    def test_wildcard_two_chars(self):
        available = {"gfx1150", "gfx94X", "gfx11X"}
        self.assertEqual(
            test_runner.find_matching_gpu_arch("gfx1151", available), "gfx11X"
        )

    def test_most_specific_wildcard_wins(self):
        available = {"gfx115X", "gfx11X"}
        self.assertEqual(
            test_runner.find_matching_gpu_arch("gfx1151", available), "gfx115X"
        )

    def test_no_match_returns_none(self):
        available = {"gfx94X", "gfx90a"}
        self.assertIsNone(test_runner.find_matching_gpu_arch("gfx1151", available))

    def test_empty_available_returns_none(self):
        self.assertIsNone(test_runner.find_matching_gpu_arch("gfx1151", set()))

    def test_short_arch_exact_match(self):
        available = {"gfx950"}
        self.assertEqual(
            test_runner.find_matching_gpu_arch("gfx950", available), "gfx950"
        )

    def test_short_arch_wildcard_reaches_minimum(self):
        # "gfx90a" (6 chars): only "gfx90X" is tried (loop stops before 5-char patterns)
        available = {"gfx90X"}
        self.assertEqual(
            test_runner.find_matching_gpu_arch("gfx90a", available), "gfx90X"
        )

    def test_wildcard_too_short_not_tried(self):
        # "gfx9X" (5 chars) is never generated for "gfx90a" — loop doesn't go that far
        available = {"gfx9X"}
        self.assertIsNone(test_runner.find_matching_gpu_arch("gfx90a", available))


class BuildCtestCommandTest(unittest.TestCase):
    """Tests for build_ctest_command()."""

    def _build(self, category, gpu_arch, available_gpu_archs, exclude_labels=None):
        if exclude_labels is None:
            exclude_labels = set()
        return test_runner.build_ctest_command(
            category, gpu_arch, available_gpu_archs, exclude_labels
        )

    def test_category_is_first_label(self):
        cmd = self._build("quick", "", set())
        self.assertEqual(cmd[0], "ctest")
        idx = cmd.index("-L")
        # Include labels are anchored (^...$) for exact ctest -L matching.
        self.assertEqual(cmd[idx + 1], "^quick$")

    def test_generic_gpu_excludes_ex_gpu(self):
        cmd = self._build("quick", "generic", set())
        self.assertIn("-LE", cmd)
        le_idx = cmd.index("-LE")
        self.assertEqual(cmd[le_idx + 1], "ex_gpu")

    def test_empty_gpu_excludes_ex_gpu(self):
        cmd = self._build("standard", "", set())
        self.assertIn("-LE", cmd)
        le_idx = cmd.index("-LE")
        self.assertEqual(cmd[le_idx + 1], "ex_gpu")

    def test_matching_gpu_adds_gpu_label(self):
        available = {"gfx115X", "gfx11X"}
        cmd = self._build("quick", "gfx1151", available)
        label_indices = [i for i, v in enumerate(cmd) if v == "-L"]
        # Should have category label and GPU label, both anchored (^...$).
        labels = [cmd[i + 1] for i in label_indices]
        self.assertIn("^quick$", labels)
        self.assertIn("^ex_gpu_gfx115X$", labels)

    def test_no_matching_gpu_excludes_ex_gpu(self):
        available = {"gfx94X"}
        cmd = self._build("quick", "gfx1151", available)
        self.assertIn("-LE", cmd)
        le_idx = cmd.index("-LE")
        self.assertEqual(cmd[le_idx + 1], "ex_gpu")

    def test_common_params_present(self):
        with patch.object(test_runner, "use_gtest_only_sharding", False):
            cmd = self._build("quick", "", set())
        self.assertIn("--output-on-failure", cmd)
        self.assertIn("--parallel", cmd)
        self.assertIn("--timeout", cmd)
        # Imported as miopen, which sets no per-component timeout.
        timeout_idx = cmd.index("--timeout")
        self.assertEqual(cmd[timeout_idx + 1], str(test_runner.ctest_timeout_seconds))
        self.assertIn("--test-dir", cmd)
        self.assertIn("-V", cmd)
        self.assertIn("--tests-information", cmd)

    def test_gtest_only_sharding_runs_every_entry(self):
        """GTEST_ONLY_SHARDING_COMPONENTS shard by gtest case, not by ctest entry."""
        with patch.object(test_runner, "use_gtest_only_sharding", True):
            cmd = self._build("comprehensive", "", set())
        self.assertNotIn("--tests-information", cmd)

    def test_category_exclude_label_applied(self):
        exclude_labels = {"quick_exclude", "standard_exclude"}
        cmd = self._build("quick", "", set(), exclude_labels)
        # build_ctest_command emits a single -LE flag with all exclude
        # patterns joined by "|" (ctest regex OR). Split the value back
        # into its component patterns so the assertion matches logical
        # excludes rather than the emitted -LE arg string.
        le_indices = [i for i, v in enumerate(cmd) if v == "-LE"]
        le_patterns = [p for i in le_indices for p in cmd[i + 1].split("|")]
        self.assertIn("quick_exclude", le_patterns)

    def test_category_exclude_label_not_applied_when_absent(self):
        exclude_labels = {"standard_exclude"}
        cmd = self._build("quick", "generic", set(), exclude_labels)
        le_indices = [i for i, v in enumerate(cmd) if v == "-LE"]
        le_patterns = [p for i in le_indices for p in cmd[i + 1].split("|")]
        self.assertNotIn("quick_exclude", le_patterns)

    def test_verbose_flag_default(self):
        # Components without a ctest_verbose override keep -V.
        original = test_runner.test_component_job_name
        try:
            test_runner.test_component_job_name = "some-other-component"
            cmd = self._build("quick", "", set())
            self.assertIn("-V", cmd)
        finally:
            test_runner.test_component_job_name = original

    def test_verbose_flag_dropped_for_rocprofiler_systems(self):
        # rocprofiler-systems opts out of -V via COMPONENT_OVERRIDES.
        original = test_runner.test_component_job_name
        try:
            test_runner.test_component_job_name = "rocprofiler-systems"
            cmd = self._build("quick", "", set())
            self.assertNotIn("-V", cmd)
            # --output-on-failure must still be present so failures show output.
            self.assertIn("--output-on-failure", cmd)
        finally:
            test_runner.test_component_job_name = original

    def test_therock_ci_exclude_label_applied(self):
        exclude_labels = {"quick_therock_ci_exclude"}
        cmd = self._build("quick", "", set(), exclude_labels)
        le_indices = [i for i, v in enumerate(cmd) if v == "-LE"]
        le_patterns = [p for i in le_indices for p in cmd[i + 1].split("|")]
        self.assertIn("quick_therock_ci_exclude", le_patterns)

    def test_category_and_therock_ci_exclude_combined(self):
        exclude_labels = {"quick_exclude", "quick_therock_ci_exclude"}
        cmd = self._build("quick", "", set(), exclude_labels)
        le_indices = [i for i, v in enumerate(cmd) if v == "-LE"]
        le_patterns = [p for i in le_indices for p in cmd[i + 1].split("|")]
        self.assertIn("quick_exclude", le_patterns)
        self.assertIn("quick_therock_ci_exclude", le_patterns)

    def test_comprehensive_category(self):
        cmd = self._build("comprehensive", "", set())
        idx = cmd.index("-L")
        self.assertEqual(cmd[idx + 1], "^comprehensive$")

    def test_full_category(self):
        cmd = self._build("full", "", set())
        idx = cmd.index("-L")
        self.assertEqual(cmd[idx + 1], "^full$")

    def test_multi_gpu_component_uses_namespaced_label(self):
        # Multi-GPU split jobs must query the "multigpu_<category>" label so they
        # run only the multi-GPU subset defined in the component's yaml.
        original = test_runner.test_component_job_name
        try:
            for component in (
                "hipfft-multi-gpu",
                "rocfft-multi-gpu",
                "rocblas-multi-gpu",
            ):
                test_runner.test_component_job_name = component
                cmd = self._build("full", "", set())
                idx = cmd.index("-L")
                self.assertEqual(
                    cmd[idx + 1], "^multigpu_full$", f"failed for {component}"
                )
        finally:
            test_runner.test_component_job_name = original

    def test_multi_gpu_component_namespaces_exclude_labels(self):
        # Exclude labels are derived from the namespaced primary label too.
        original = test_runner.test_component_job_name
        try:
            test_runner.test_component_job_name = "hipfft-multi-gpu"
            cmd = self._build("full", "", set(), {"multigpu_full_exclude"})
            le_indices = [i for i, v in enumerate(cmd) if v == "-LE"]
            le_patterns = [p for i in le_indices for p in cmd[i + 1].split("|")]
            self.assertIn("multigpu_full_exclude", le_patterns)
        finally:
            test_runner.test_component_job_name = original

    def test_single_gpu_component_uses_base_label(self):
        # Non multi-GPU components keep the base "<category>" label.
        original = test_runner.test_component_job_name
        try:
            test_runner.test_component_job_name = "hipfft"
            cmd = self._build("full", "", set())
            idx = cmd.index("-L")
            self.assertEqual(cmd[idx + 1], "^full$")
        finally:
            test_runner.test_component_job_name = original

    def test_include_labels_are_anchored(self):
        # ctest -L is a partial regex match, so include labels must be anchored
        # (^...$) to avoid e.g. "full" matching "multigpu_full" or "ffm-full".
        cmd = self._build("full", "gfx1151", {"gfx115X"})
        label_values = [cmd[i + 1] for i, v in enumerate(cmd) if v == "-L"]
        self.assertTrue(label_values)
        for value in label_values:
            self.assertTrue(
                value.startswith("^") and value.endswith("$"),
                f"include label not anchored: {value}",
            )


class ApplyComponentOverridesTest(unittest.TestCase):
    """Tests for apply_component_overrides()."""

    def _apply(self, job_name, default_parallel_count):
        return test_runner.apply_component_overrides(
            job_name,
            "quick",
            Path("/rocm"),
            Path("/therock"),
            "/rocm/bin/default",
            {},
            default_parallel_count,
        )

    def test_rocprofiler_compute_pins_serial_ctest(self):
        _, parallel = self._apply("rocprofiler-compute", 8)
        self.assertEqual(parallel, 1)

    def test_unknown_component_uses_default_parallel(self):
        test_dir, parallel = self._apply("some-unknown-component", 4)
        self.assertEqual(parallel, 4)
        self.assertEqual(test_dir, "/rocm/bin/default")

    def test_component_without_parallel_override_uses_default(self):
        _, parallel = self._apply("rocwmma", 4)
        self.assertEqual(parallel, 4)

    def _apply_env(self, job_name, runner_os):
        env = {}
        runner_env = {}
        if runner_os is not None:
            runner_env["RUNNER_OS"] = runner_os
        with patch.dict(os.environ, runner_env, clear=False):
            if runner_os is None:
                os.environ.pop("RUNNER_OS", None)
            test_runner.apply_component_overrides(
                job_name,
                "quick",
                Path("/rocm"),
                Path("/therock"),
                "/rocm/bin/default",
                env,
                1,
            )
        return env

    def test_sparse_solver_pool_workaround_is_linux_only(self):
        for job_name in ("rocsparse", "hipsparse", "rocalution"):
            self.assertEqual(
                self._apply_env(job_name, "Linux")["HIP_MEM_POOL_USE_VM"], "0"
            )
            self.assertNotIn(
                "HIP_MEM_POOL_USE_VM", self._apply_env(job_name, "Windows")
            )
            self.assertNotIn("HIP_MEM_POOL_USE_VM", self._apply_env(job_name, None))

    def test_literal_env_still_applies_on_windows(self):
        env = self._apply_env("rocprofiler-systems", "Windows")
        self.assertEqual(env["OPAL_PREFIX"], "/rocm")
        self.assertNotIn("HIP_MEM_POOL_USE_VM", env)

    def test_hip_tests_sets_level_and_runtime_paths(self):
        # HIP_TEST_LEVEL must follow TEST_TYPE, and discovery needs the HIP
        # runtime on PATH (Windows DLLs) and LD_LIBRARY_PATH (Linux .so).
        env = {}
        test_dir, _ = test_runner.apply_component_overrides(
            "hip-tests",
            "quick",
            Path("/rocm"),
            Path("/therock"),
            "/rocm/bin/default",
            env,
            1,
        )
        self.assertEqual(test_dir, os.path.join("/rocm", "share", "hip", "catch_tests"))
        self.assertEqual(env["HIP_TEST_LEVEL"], "quick")
        self.assertEqual(
            env["PATH"].split(os.pathsep)[:2],
            [os.path.join("/rocm", "bin"), os.path.join("/rocm", "lib")],
        )
        self.assertEqual(
            env["LD_LIBRARY_PATH"],
            os.path.join("/rocm", "lib"),
        )

    def test_prepend_env_paths_uses_os_pathsep(self):
        # A hardcoded ":" splits Windows PATH entries on the drive-letter colon.
        existing = f"C:{os.sep}Windows{os.sep}System32"
        env = {"PATH": existing}
        test_runner._prepend_env_paths(env, Path("/rocm"), {"PATH": [["bin"]]})
        self.assertEqual(
            env["PATH"],
            os.pathsep.join([os.path.join("/rocm", "bin"), existing]),
        )


class CtestTimeoutTest(unittest.TestCase):
    """Per-component ctest --timeout, including the hip-tests legacy limit."""

    def _timeout(self, job_name, build_variant=""):
        with patch.dict(os.environ, {"BUILD_VARIANT": build_variant}):
            return test_runner.ctest_timeout_for_component(job_name)

    def test_hip_tests_matches_legacy_script(self):
        # test_hiptests.py uses 600s, and 1500s when BUILD_VARIANT contains asan.
        self.assertEqual(self._timeout("hip-tests"), 600)
        self.assertEqual(self._timeout("hip-tests", "asan"), 1500)
        self.assertEqual(self._timeout("hip-tests (PAL)", "host-asan"), 1500)

    def test_windows_backend_suffix_shares_the_hip_tests_limit(self):
        self.assertEqual(self._timeout("hip-tests (PAL)"), 600)
        self.assertEqual(self._timeout("hip-tests (ROCR)"), 600)

    def test_component_without_override_keeps_module_default(self):
        self.assertEqual(self._timeout("miopen"), test_runner.ctest_timeout_seconds)
        self.assertEqual(self._timeout("rocblas"), 7200)

    def test_build_ctest_command_emits_hip_tests_timeout(self):
        original = test_runner.test_component_job_name
        try:
            test_runner.test_component_job_name = "hip-tests (ROCR)"
            with patch.dict(os.environ, {"BUILD_VARIANT": ""}):
                cmd = test_runner.build_ctest_command("standard", "", set(), set())
            timeout_idx = cmd.index("--timeout")
            self.assertEqual(cmd[timeout_idx + 1], "600")
        finally:
            test_runner.test_component_job_name = original


class CopyWindowsDllsTest(unittest.TestCase):
    """Tests for copy_windows_dlls_to_test_dir (Windows DLL placement)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.rocm = Path(self._tmp.name) / "rocm"
        self.test_dir = self.rocm / "share" / "hip" / "catch_tests"
        (self.rocm / "bin").mkdir(parents=True)
        self.test_dir.mkdir(parents=True)
        for name in (
            "amdhip64_7.dll",
            "amd_comgr_3.dll",
            "hiprtc0718.dll",
            "rocm_kpack_1.dll",
            "unrelated.dll",
        ):
            (self.rocm / "bin" / name).write_text("x")

    def _copied(self):
        return sorted(p.name for p in self.test_dir.iterdir())

    def test_windows_copies_hip_runtime_dlls_next_to_exes(self):
        with patch("test_runner.platform.system", return_value="Windows"):
            test_runner.copy_windows_dlls_to_test_dir(
                "hip-tests", self.rocm, self.test_dir
            )
        self.assertEqual(
            self._copied(),
            ["amd_comgr_3.dll", "amdhip64_7.dll", "hiprtc0718.dll", "rocm_kpack_1.dll"],
        )

    def test_linux_copies_nothing(self):
        with patch("test_runner.platform.system", return_value="Linux"):
            test_runner.copy_windows_dlls_to_test_dir(
                "hip-tests", self.rocm, self.test_dir
            )
        self.assertEqual(self._copied(), [])

    def test_component_without_key_copies_nothing(self):
        with patch("test_runner.platform.system", return_value="Windows"):
            test_runner.copy_windows_dlls_to_test_dir(
                "hipfft", self.rocm, self.test_dir
            )
        self.assertEqual(self._copied(), [])

    def test_missing_test_dir_is_not_an_error(self):
        # check_available_labels() reports a missing test dir with its own message.
        with patch("test_runner.platform.system", return_value="Windows"):
            test_runner.copy_windows_dlls_to_test_dir(
                "hip-tests", self.rocm, self.rocm / "does_not_exist"
            )


class ValidTestCategoriesTest(unittest.TestCase):
    """Tests for VALID_TEST_CATEGORIES and category validation."""

    def test_all_expected_categories_present(self):
        self.assertEqual(
            test_runner.VALID_TEST_CATEGORIES,
            {
                "quick",
                "standard",
                "comprehensive",
                "full",
                "ffm-quick",
                "ffm-standard",
                "ffm-comprehensive",
                "ffm-full",
                "emu-fast",
                "emu-full",
            },
        )

    def test_valid_category_accepted(self):
        for cat in ("quick", "standard", "comprehensive", "full"):
            self.assertIn(cat, test_runner.VALID_TEST_CATEGORIES)

    def test_invalid_category_not_accepted(self):
        self.assertNotIn("smoke", test_runner.VALID_TEST_CATEGORIES)
        self.assertNotIn("", test_runner.VALID_TEST_CATEGORIES)


class CiDebugEnvTest(unittest.TestCase):
    """Tests for the THEROCK_CI_DEBUG -> ROCM_KPACK_DEBUG force-on behavior.

    This runs at module import time, so each case re-imports test_runner with a
    controlled environment and inspects the resulting environ_vars.
    """

    def _reload_environ(self, env):
        base = {"THEROCK_BIN_DIR": _tmpdir, "TEST_COMPONENT": "rocblas"}
        with patch.dict(os.environ, {**base, **env}, clear=True):
            return importlib.reload(test_runner).environ_vars

    def test_ci_debug_forces_kpack_debug_on(self):
        # THEROCK_CI_DEBUG=1 overrides a component's ROCM_KPACK_DEBUG=0 opt-out.
        environ_vars = self._reload_environ(
            {"THEROCK_CI_DEBUG": "1", "ROCM_KPACK_DEBUG": "0"}
        )
        self.assertEqual(environ_vars["ROCM_KPACK_DEBUG"], "1")

    def test_ci_debug_off_preserves_kpack_opt_out(self):
        # Without THEROCK_CI_DEBUG the component's opt-out is left untouched.
        environ_vars = self._reload_environ(
            {"THEROCK_CI_DEBUG": "0", "ROCM_KPACK_DEBUG": "0"}
        )
        self.assertEqual(environ_vars["ROCM_KPACK_DEBUG"], "0")

    def test_ci_debug_absent_preserves_kpack_opt_out(self):
        # THEROCK_CI_DEBUG unset behaves the same as "0".
        environ_vars = self._reload_environ({"ROCM_KPACK_DEBUG": "0"})
        self.assertEqual(environ_vars["ROCM_KPACK_DEBUG"], "0")


def tearDownModule():
    # Restore the module to the import-time environment so other test modules
    # in the same process see the original test_runner state.
    importlib.reload(test_runner)


if __name__ == "__main__":
    unittest.main()
