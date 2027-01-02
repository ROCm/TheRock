# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

# pytest_runner.py lives under github_actions/test_executable_scripts/.
sys.path.insert(
    0,
    os.fspath(Path(__file__).parent.parent / "test_executable_scripts"),
)

import pytest_runner


class ExtractGpuArchTest(unittest.TestCase):
    def test_none_and_empty(self):
        self.assertIsNone(pytest_runner.extract_gpu_arch(None))
        self.assertIsNone(pytest_runner.extract_gpu_arch(""))

    def test_simple_arch(self):
        self.assertEqual(pytest_runner.extract_gpu_arch("gfx942"), "gfx942")

    def test_family_suffix(self):
        # First gfx token is returned, suffixes/families included in the token.
        self.assertEqual(pytest_runner.extract_gpu_arch("gfx94X-dcgpu"), "gfx94X")

    def test_strict_stepping_kept(self):
        self.assertEqual(
            pytest_runner.extract_gpu_arch("gfx1250-strict"), "gfx1250-strict"
        )

    def test_first_of_multiple(self):
        self.assertEqual(pytest_runner.extract_gpu_arch("gfx1250,gfx942"), "gfx1250")

    def test_unparseable(self):
        self.assertIsNone(pytest_runner.extract_gpu_arch("no-arch-here"))


class ResolveSkipArchTest(unittest.TestCase):
    def test_single_target_keeps_stepping(self):
        # Strict configs carry skip-gfx1250.
        self.assertEqual(
            pytest_runner.resolve_skip_arch("gfx1250", "gfx1250-strict"),
            "gfx1250-strict",
        )

    def test_single_target_over_family(self):
        self.assertEqual(
            pytest_runner.resolve_skip_arch("gfx125X", "gfx1250"), "gfx1250"
        )

    def test_multiple_targets_keep_family(self):
        # The runner may be any listed target.
        self.assertEqual(
            pytest_runner.resolve_skip_arch("gfx120X", "gfx1200,gfx1201"), "gfx120X"
        )

    def test_no_targets_keeps_family(self):
        self.assertEqual(pytest_runner.resolve_skip_arch("gfx942", None), "gfx942")
        self.assertEqual(pytest_runner.resolve_skip_arch("gfx942", ""), "gfx942")

    def test_no_family_emits_nothing(self):
        self.assertIsNone(pytest_runner.resolve_skip_arch(None, "gfx1250"))


class FamilyToSkipArchTest(unittest.TestCase):
    """AMDGPU_FAMILIES and AMDGPU_TARGETS as CI sets them -> the skip-<arch> arch."""

    def _skip_arch(self, families, targets):
        return pytest_runner.resolve_skip_arch(
            pytest_runner.extract_gpu_arch(families), targets
        )

    def test_gfx94x_dcgpu(self):
        self.assertEqual(self._skip_arch("gfx94X-dcgpu", "gfx942"), "gfx942")

    def test_gfx1151(self):
        self.assertEqual(self._skip_arch("gfx1151", "gfx1151"), "gfx1151")

    def test_gfx120x_all_keeps_family(self):
        self.assertEqual(self._skip_arch("gfx120X-all", "gfx1200,gfx1201"), "gfx120X")

    def test_gfx125x_dcgpu(self):
        self.assertEqual(self._skip_arch("gfx125X-dcgpu", "gfx1250"), "gfx1250")

    def test_gfx1250_strict(self):
        self.assertEqual(
            self._skip_arch("gfx125X-dcgpu", "gfx1250-strict"), "gfx1250-strict"
        )


class BuildMarkerExpressionTest(unittest.TestCase):
    def test_empty_config_no_arch(self):
        self.assertEqual(pytest_runner.build_marker_expression({}, None), "")

    def test_include_only(self):
        cfg = {"pytest_markers": ["gfx1250"]}
        self.assertEqual(pytest_runner.build_marker_expression(cfg, None), "(gfx1250)")

    def test_include_multiple_ored(self):
        cfg = {"pytest_markers": ["gfx1250", "gfx12"]}
        self.assertEqual(
            pytest_runner.build_marker_expression(cfg, None),
            "(gfx1250 or gfx12)",
        )

    def test_exclude_only(self):
        cfg = {"exclude_markers": ["gpu"]}
        self.assertEqual(pytest_runner.build_marker_expression(cfg, None), "not gpu")

    def test_skip_marker_appended_for_arch(self):
        cfg = {"exclude_markers": ["gpu"]}
        self.assertEqual(
            pytest_runner.build_marker_expression(cfg, "gfx942"),
            "not gpu and not skip-gfx942",
        )

    def test_include_exclude_and_arch_combined(self):
        cfg = {"pytest_markers": ["gfx1250"], "exclude_markers": ["slow"]}
        self.assertEqual(
            pytest_runner.build_marker_expression(cfg, "gfx1250"),
            "(gfx1250) and not slow and not skip-gfx1250",
        )

    def test_none_values_treated_as_empty(self):
        cfg = {"pytest_markers": None, "exclude_markers": None}
        self.assertEqual(pytest_runner.build_marker_expression(cfg, None), "")

    def test_amdgpu_targets_substitution_in_include(self):
        cfg = {"pytest_markers": ["{AMDGPU_TARGETS} and emu_fast"]}
        self.assertEqual(
            pytest_runner.build_marker_expression(cfg, "gfx1250", "gfx1250"),
            "(gfx1250 and emu_fast) and not skip-gfx1250",
        )

    def test_amdgpu_targets_substitution_in_exclude(self):
        cfg = {"exclude_markers": ["{AMDGPU_TARGETS}_slow"]}
        self.assertEqual(
            pytest_runner.build_marker_expression(cfg, None, "gfx1250"),
            "not gfx1250_slow",
        )

    def test_amdgpu_targets_empty_drops_markers_with_token(self):
        cfg = {"pytest_markers": ["{AMDGPU_TARGETS} and emu_fast"]}
        self.assertEqual(
            pytest_runner.build_marker_expression(cfg, None, ""),
            "",
        )

    def test_amdgpu_targets_empty_keeps_markers_without_token(self):
        cfg = {"pytest_markers": ["emu_fast", "{AMDGPU_TARGETS} and gfx1250"]}
        self.assertEqual(
            pytest_runner.build_marker_expression(cfg, None, ""),
            "(emu_fast)",
        )

    def test_amdgpu_targets_no_token_is_noop(self):
        cfg = {"pytest_markers": ["gfx1250"]}
        self.assertEqual(
            pytest_runner.build_marker_expression(cfg, "gfx1250", "gfx1250"),
            "(gfx1250) and not skip-gfx1250",
        )


class ResolveComponentPathTest(unittest.TestCase):
    def test_known_component(self):
        rocm = Path("/opt/rocm")
        result = pytest_runner.resolve_component_path("tensilelite", rocm)
        self.assertEqual(result, (rocm / "share/hipblaslt/tensilelite").resolve())

    def test_unknown_component_exits(self):
        with self.assertRaises(SystemExit):
            pytest_runner.resolve_component_path("bogus", Path("/opt/rocm"))

    def test_tensilelite_common_shares_tensilelite_install_tree(self):
        rocm = Path("/opt/rocm")
        self.assertEqual(
            pytest_runner.resolve_component_path("tensilelite-common", rocm),
            pytest_runner.resolve_component_path("tensilelite", rocm),
        )


class ResolveTestCategoryTest(unittest.TestCase):
    def test_test_category_overrides_test_type(self):
        env = {"TEST_CATEGORY": "hw-common", "TEST_TYPE": "standard"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(pytest_runner.resolve_test_category(), "hw-common")

    def test_falls_back_to_test_type(self):
        with mock.patch.dict(os.environ, {"TEST_TYPE": "standard"}, clear=True):
            self.assertEqual(pytest_runner.resolve_test_category(), "standard")

    def test_blank_test_category_falls_back_to_test_type(self):
        env = {"TEST_CATEGORY": "", "TEST_TYPE": "comprehensive"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(pytest_runner.resolve_test_category(), "comprehensive")

    def test_defaults_to_quick(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(pytest_runner.resolve_test_category(), "quick")


class LookupCategoryTest(unittest.TestCase):
    CATEGORIES = {"quick": {"test_paths": ["unit"]}}

    def test_returns_defined_category(self):
        with mock.patch.dict(os.environ, {"TEST_TYPE": "quick"}, clear=True):
            self.assertEqual(
                pytest_runner.lookup_category(self.CATEGORIES, "quick"),
                {"test_paths": ["unit"]},
            )

    def test_pinned_category_missing_skips_with_warning(self):
        env = {"TEST_CATEGORY": "hw-common", "TEST_TYPE": "standard"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch(
            "builtins.print"
        ) as fake_print:
            with self.assertRaises(SystemExit) as ctx:
                pytest_runner.lookup_category(self.CATEGORIES, "hw-common")
        self.assertEqual(ctx.exception.code, 0)
        printed = " ".join(str(c.args[0]) for c in fake_print.call_args_list)
        self.assertIn("::warning", printed)
        self.assertIn("hw-common", printed)

    def test_missing_tier_still_fails(self):
        with mock.patch.dict(os.environ, {"TEST_TYPE": "standard"}, clear=True):
            with self.assertRaises(SystemExit) as ctx:
                pytest_runner.lookup_category(self.CATEGORIES, "standard")
        self.assertNotEqual(ctx.exception.code, 0)


class GetEnvIntOverrideTest(unittest.TestCase):
    def test_unset_returns_zero(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(pytest_runner.get_env_int_override("PYTEST_X"), 0)

    def test_blank_returns_zero(self):
        with mock.patch.dict(os.environ, {"PYTEST_X": ""}, clear=True):
            self.assertEqual(pytest_runner.get_env_int_override("PYTEST_X"), 0)

    def test_positive_value(self):
        with mock.patch.dict(os.environ, {"PYTEST_X": "42"}, clear=True):
            self.assertEqual(pytest_runner.get_env_int_override("PYTEST_X"), 42)

    def test_non_integer_returns_zero(self):
        with mock.patch.dict(os.environ, {"PYTEST_X": "abc"}, clear=True):
            self.assertEqual(pytest_runner.get_env_int_override("PYTEST_X"), 0)

    def test_negative_returns_zero(self):
        with mock.patch.dict(os.environ, {"PYTEST_X": "-5"}, clear=True):
            self.assertEqual(pytest_runner.get_env_int_override("PYTEST_X"), 0)


class LoadTestCategoriesYamlTest(unittest.TestCase):
    def setUp(self):
        temporary_dir = tempfile.TemporaryDirectory(
            dir=os.environ.get("PYTEST_RUNNER_TMP"), ignore_cleanup_errors=True
        )
        self.addCleanup(temporary_dir.cleanup)
        self._tmp = Path(temporary_dir.name)

    def test_valid_yaml(self):
        path = self._tmp / "ok.yaml"
        path.write_text("test_categories:\n  quick:\n    test_paths: ['a']\n")
        cfg = pytest_runner.load_test_categories_yaml(path)
        self.assertIn("test_categories", cfg)
        self.assertEqual(cfg["test_categories"]["quick"]["test_paths"], ["a"])

    def test_missing_file_exits(self):
        with self.assertRaises(SystemExit):
            pytest_runner.load_test_categories_yaml(self._tmp / "nope.yaml")

    def test_invalid_yaml_exits(self):
        path = self._tmp / "bad.yaml"
        path.write_text("test_categories: [unclosed\n")
        with self.assertRaises(SystemExit):
            pytest_runner.load_test_categories_yaml(path)


class BuildEnvironmentTest(unittest.TestCase):
    def setUp(self):
        self._orig_env = os.environ.copy()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._orig_env)

    def test_paths_and_ld_library_path(self):
        # Clear inherited values so assertions are deterministic.
        for var in ("PYTHONPATH", "LD_LIBRARY_PATH", "PATH"):
            os.environ.pop(var, None)
        rocm = Path("/opt/rocm")

        env = pytest_runner.build_environment(rocm, "tensilelite")

        component_root = (rocm / "share/hipblaslt/tensilelite").resolve()
        self.assertEqual(env["PYTHONPATH"], str(component_root))
        self.assertEqual(env["ROCM_PATH"], str(rocm))

        # Both lib/ and lib/llvm/lib/ must be present (libomp for the client).
        ld = env["LD_LIBRARY_PATH"].split(os.pathsep)
        self.assertIn(str(rocm / "lib"), ld)
        self.assertIn(str(rocm / "lib" / "llvm" / "lib"), ld)

        # bin/ and llvm/bin/ prepended to PATH.
        path_entries = env["PATH"].split(os.pathsep)
        self.assertEqual(path_entries[0], str(rocm / "bin"))
        self.assertEqual(path_entries[1], str(rocm / "lib" / "llvm" / "bin"))

    def test_prepends_to_existing_values(self):
        os.environ["PYTHONPATH"] = "/pre/existing"
        os.environ["LD_LIBRARY_PATH"] = "/pre/ld"
        os.environ["LD_PRELOAD"] = "/pre/preload"
        rocm = Path("/opt/rocm")

        with (
            mock.patch.object(pytest_runner, "is_asan", return_value=True),
            mock.patch.object(
                pytest_runner, "get_asan_runtime_path", return_value=Path("/asan.so")
            ),
        ):
            env = pytest_runner.build_environment(rocm, "tensilelite")

        self.assertTrue(env["PYTHONPATH"].endswith("/pre/existing"))
        self.assertIn("/pre/ld", env["LD_LIBRARY_PATH"].split(os.pathsep))
        self.assertEqual(env["LD_PRELOAD"], f"{Path('/asan.so')}:/pre/preload")
        self.assertEqual(os.environ["LD_PRELOAD"], "/pre/preload")

    def test_ld_library_path_includes_all_llvm_triple_dirs(self):
        # All triple subdirs must be on LD_LIBRARY_PATH in a deterministic order —
        # not an arbitrary glob[0] that breaks when a new triple is added.
        for var in ("PYTHONPATH", "LD_LIBRARY_PATH", "PATH"):
            os.environ.pop(var, None)
        with tempfile.TemporaryDirectory() as tmp:
            rocm = Path(tmp)
            llvm_lib = rocm / "lib" / "llvm" / "lib"
            triple_aarch64 = llvm_lib / "aarch64-unknown-linux-gnu"
            triple_x86 = llvm_lib / "x86_64-unknown-linux-gnu"
            sysdeps = rocm / "lib" / "rocm_sysdeps" / "lib"
            for d in (triple_aarch64, triple_x86, sysdeps):
                d.mkdir(parents=True)

            env = pytest_runner.build_environment(rocm, "tensilelite")
            ld = env["LD_LIBRARY_PATH"].split(os.pathsep)

            # All triple dirs present (not just one), in sorted order regardless
            # of filesystem glob order.
            self.assertIn(str(triple_aarch64), ld)
            self.assertIn(str(triple_x86), ld)
            self.assertLess(ld.index(str(triple_aarch64)), ld.index(str(triple_x86)))
            # rocm_sysdeps and the base lib dirs are included too.
            self.assertIn(str(sysdeps), ld)
            self.assertIn(str(rocm / "lib"), ld)
            self.assertIn(str(llvm_lib), ld)


class RunPytestTest(unittest.TestCase):
    def setUp(self):
        # A cwd with one existing and one missing test path.
        temporary_dir = tempfile.TemporaryDirectory(
            dir=os.environ.get("PYTEST_RUNNER_TMP"), ignore_cleanup_errors=True
        )
        self.addCleanup(temporary_dir.cleanup)
        self._cwd = Path(temporary_dir.name)
        (self._cwd / "exists").mkdir()

    def _run(self, **kwargs):
        """Invoke run_pytest with subprocess.run mocked; return (rc, cmd)."""
        captured = {}
        returncode = kwargs.pop("returncode", 0)

        def fake_run(cmd, cwd, env, check):
            captured["cmd"] = cmd
            captured["cwd"] = cwd
            return mock.Mock(returncode=returncode)

        defaults = dict(
            test_paths=["exists"],
            marker_expr="",
            extra_args=[],
            junit_xml=None,
            timeout=None,
            num_workers=1,
            cwd=self._cwd,
            env={},
        )
        defaults.update(kwargs)
        # No optional plugins -> no --timeout / --numprocesses noise.
        with mock.patch.object(
            pytest_runner.subprocess, "run", fake_run
        ), mock.patch.object(pytest_runner, "find_spec", return_value=None):
            rc = pytest_runner.run_pytest(**defaults)
        return rc, captured["cmd"]

    def test_basic_command(self):
        rc, cmd = self._run()
        self.assertEqual(rc, 0)
        self.assertEqual(cmd[:4], ["pytest", "exists", "-v", "--color=yes"])

    def test_returncode_propagates(self):
        rc, _ = self._run(returncode=7)
        self.assertEqual(rc, 7)

    def test_missing_paths_filtered(self):
        _, cmd = self._run(test_paths=["exists", "missing"])
        self.assertIn("exists", cmd)
        self.assertNotIn("missing", cmd)

    def test_all_paths_missing_exits(self):
        with self.assertRaises(SystemExit):
            self._run(test_paths=["missing"])

    def test_marker_junit_and_extra_args_order(self):
        _, cmd = self._run(
            marker_expr="(gfx1250) and not skip-gfx1250",
            junit_xml="/out/tensilelite.xml",
            extra_args=["--prebuilt-client=/x", "-k", "foo"],
        )
        # marker, then junit, then extra args.
        self.assertIn("-m", cmd)
        self.assertEqual(cmd[cmd.index("-m") + 1], "(gfx1250) and not skip-gfx1250")
        self.assertIn("--junit-xml=/out/tensilelite.xml", cmd)
        self.assertIn("--prebuilt-client=/x", cmd)
        self.assertLess(
            cmd.index("--junit-xml=/out/tensilelite.xml"),
            cmd.index("--prebuilt-client=/x"),
        )

    def test_timeout_flag_present_when_plugin_available(self):
        captured = {}

        def fake_run(cmd, cwd, env, check):
            captured["cmd"] = cmd
            return mock.Mock(returncode=0)

        # pytest_timeout importable -> --timeout appended.
        with mock.patch.object(
            pytest_runner.subprocess, "run", fake_run
        ), mock.patch.object(pytest_runner, "find_spec", return_value=object()):
            pytest_runner.run_pytest(
                test_paths=["exists"],
                marker_expr="",
                extra_args=[],
                junit_xml=None,
                timeout=300,
                num_workers=16,
                cwd=self._cwd,
                env={},
            )
        self.assertIn("--timeout=300", captured["cmd"])
        self.assertIn("--numprocesses=16", captured["cmd"])

    def test_timeout_flag_absent_when_plugin_missing(self):
        _, cmd = self._run(timeout=300, num_workers=16)
        self.assertNotIn("--timeout=300", cmd)
        self.assertNotIn("--numprocesses=16", cmd)


class MinExecutedTestsTest(unittest.TestCase):
    """`min_executed_tests`, per GPU family, checked on a real pytest JUnit report."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._dir = Path(self._tmp.name)

    def _junit_for(self, test_source):
        """Run pytest on `test_source` and return the JUnit report it wrote."""
        (self._dir / "test_sample.py").write_text(test_source)
        junit_xml = self._dir / "report.xml"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                f"--junit-xml={junit_xml}",
                str(self._dir / "test_sample.py"),
            ],
            cwd=self._dir,
            capture_output=True,
            text=True,
            check=False,
        )
        # 0: no test failed; 1: some failed, as the mixed sample intends. Anything
        # else (usage error, internal error) means the sample itself did not run.
        self.assertIn(result.returncode, (0, 1), result.stdout + result.stderr)
        return junit_xml

    def test_skips_and_xfails_do_not_count(self):
        junit_xml = self._junit_for(
            "import pytest\n"
            "def test_passes(): pass\n"
            "def test_fails(): assert False\n"
            "@pytest.mark.skip(reason='not this GPU')\n"
            "def test_skipped(): pass\n"
            "@pytest.mark.xfail(reason='known bug')\n"
            "def test_expected_failure(): assert False\n"
        )
        self.assertEqual(pytest_runner.count_executed_tests(junit_xml), 2)

    def test_all_skipped_run_is_below_the_floor(self):
        # The case the floor exists for: pytest exits 0 with every test skipped.
        junit_xml = self._junit_for(
            "import pytest\n"
            "pytestmark = pytest.mark.skip(reason='needs gfx950')\n"
            "def test_a(): pass\n"
            "def test_b(): pass\n"
        )
        with self.assertRaises(SystemExit):
            pytest_runner.check_min_executed_tests(
                junit_xml, 1, "standard", "gfx94X-dcgpu"
            )

    def test_floor_met(self):
        junit_xml = self._junit_for("def test_a(): pass\ndef test_b(): pass\n")
        self.assertIsNone(
            pytest_runner.check_min_executed_tests(
                junit_xml, 2, "standard", "gfx94X-dcgpu"
            )
        )

    def test_missing_report_is_an_error(self):
        with self.assertRaises(SystemExit):
            pytest_runner.check_min_executed_tests(
                self._dir / "absent.xml", 1, "standard", "gfx94X-dcgpu"
            )

    def _floor(self, value, amdgpu_families):
        """The floor for `amdgpu_families` (None: AMDGPU_FAMILIES is unset)."""
        config = {} if value is None else {"min_executed_tests": value}
        return pytest_runner.read_min_executed_tests(
            config, "standard", amdgpu_families
        )

    def test_floor_is_optional(self):
        self.assertIsNone(self._floor(None, "gfx94X-dcgpu"))

    def test_integer_applies_to_every_family(self):
        self.assertEqual(self._floor(3, "gfx110X-all"), 3)
        self.assertEqual(self._floor(3, None), 3)

    def test_family_table(self):
        # gfx1151 is both a target and the name of its own family.
        table = {
            "gfx94X-dcgpu": 1,
            "gfx950-dcgpu": 250,
            "gfx1151": 2,
            "gfx1250-strict": 50,
        }
        self.assertEqual(self._floor(table, "gfx950-dcgpu"), 250)
        self.assertEqual(self._floor(table, "gfx1151"), 2)
        self.assertEqual(self._floor(table, "gfx1250-strict"), 50)
        # Without `default`, a family the table does not list gets no floor.
        self.assertIsNone(self._floor(table, "gfx110X-all"))
        self.assertIsNone(self._floor(table, "gfx120X-all"))

    def test_default_covers_unlisted_families(self):
        table = {"gfx950-dcgpu": 250, "default": 1}
        self.assertEqual(self._floor(table, "gfx110X-all"), 1)
        self.assertEqual(self._floor(table, "gfx950-dcgpu"), 250)

    def test_bad_values_and_keys_are_rejected(self):
        bad_values = [True, -1, "3", 1.5, {"gfx950-dcgpu": True}]
        # A misspelled family, and a target (gfx942, whose family is gfx94X-dcgpu)
        # where a family belongs.
        bad_keys = [{"gfx94x-dcgpu": 1}, {"gfx942": 1}]
        for value in bad_values + bad_keys:
            # Rejected on every runner, not only on the family it names.
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self._floor(value, "gfx110X-all")
        # `min_executed_tests:` with nothing after it, as when its table is
        # indented one level too little.
        with self.assertRaises(SystemExit):
            pytest_runner.read_min_executed_tests(
                {"min_executed_tests": None}, "standard", "gfx110X-all"
            )

    def test_every_category_is_validated(self):
        categories = {
            "quick": None,
            "standard": {"min_executed_tests": {"gfx950-dcgpu": 250}},
            "full": {"min_executed_tests": {"gfx950-dgpu": 250}},
        }
        # The misspelled family is in `full`, which a PR run does not run.
        with self.assertRaises(SystemExit):
            pytest_runner.validate_min_executed_tests(categories)
        del categories["full"]
        self.assertIsNone(pytest_runner.validate_min_executed_tests(categories))

    def test_unlisted_family_is_logged(self):
        # A bare target in AMDGPU_FAMILIES never equals a family key either.
        with self.assertLogs(level="INFO") as logs:
            self.assertIsNone(self._floor({"gfx950-dcgpu": 250}, "gfx1250"))
        self.assertIn(
            "no min_executed_tests floor for AMDGPU_FAMILIES=gfx1250", logs.output[-1]
        )

    def test_env_override_replaces_the_floor(self):
        table = {"gfx950-dcgpu": 250}
        override = "PYTEST_MIN_EXECUTED_TESTS"
        with mock.patch.dict(os.environ, {override: "3"}, clear=True):
            self.assertEqual(self._floor(table, "gfx950-dcgpu"), 3)
            self.assertEqual(self._floor(None, "gfx950-dcgpu"), 3)
        # 0 turns the floor off, as for a local run narrowed with PYTEST_ADDOPTS=-k.
        with mock.patch.dict(os.environ, {override: "0"}, clear=True):
            self.assertIsNone(self._floor(table, "gfx950-dcgpu"))
        with mock.patch.dict(os.environ, {override: ""}, clear=True):
            self.assertEqual(self._floor(table, "gfx950-dcgpu"), 250)
        for bad in ["-1", "1.5", "off"]:
            with self.subTest(bad=bad), mock.patch.dict(
                os.environ, {override: bad}, clear=True
            ), self.assertRaises(SystemExit):
                self._floor(table, "gfx950-dcgpu")


class GroupMarkerFilterTest(unittest.TestCase):
    def test_parse_marker_list_valid_and_invalid(self):
        self.assertEqual(pytest_runner.parse_marker_list("", "X"), [])
        self.assertEqual(
            pytest_runner.parse_marker_list(" gemm, batched, gemm ", "X"),
            ["gemm", "batched"],
        )
        for bad in ("gemm,,conv", "gemm or conv", "^gemm$"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pytest_runner.parse_marker_list(bad, "X")

    def test_build_marker_expression_with_group_filters(self):
        cfg = {"pytest_markers": ["quick"]}
        self.assertEqual(
            pytest_runner.build_marker_expression(
                cfg,
                "gfx942",
                group_include_markers=["gemm", "batched"],
            ),
            "(quick) and not skip-gfx942 and (gemm or batched)",
        )
        self.assertEqual(
            pytest_runner.build_marker_expression(
                cfg,
                "gfx942",
                group_exclude_markers=["gemm", "conv"],
            ),
            "(quick) and not skip-gfx942 and not (gemm or conv)",
        )

    def test_check_disjoint_markers_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tests").mkdir()
            # Exit 5 (no tests collected) -> disjoint, succeeds.
            with mock.patch.object(
                subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 5, stdout="", stderr=""),
            ) as run_mock:
                pytest_runner.check_disjoint_markers(
                    ["tests"], "(quick) and (gemm)", ["conv"], [], root, {}
                )
            cmd = run_mock.call_args[0][0]
            self.assertIn("--collect-only", cmd)
            self.assertIn("((quick) and (gemm)) and (conv)", cmd)

            # Exit 0 (tests collected) -> overlap violation, exits 2.
            with mock.patch.object(
                subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 0, stdout="tests/test_a.py::test_both\n", stderr=""
                ),
            ), self.assertRaises(SystemExit) as ctx:
                pytest_runner.check_disjoint_markers(
                    ["tests"], "(quick) and (gemm)", ["conv"], [], root, {}
                )
            self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
