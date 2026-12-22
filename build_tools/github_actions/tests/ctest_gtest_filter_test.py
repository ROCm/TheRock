# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for test_executable_scripts/ctest_gtest_filter.py."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(
    0,
    os.fspath(Path(__file__).parent.parent / "test_executable_scripts"),
)

import ctest_gtest_filter  # noqa: E402
from ctest_gtest_filter import FilterError, apply_gtest_filter  # noqa: E402

SAMPLE = """\
# Generated file. A comment with unbalanced ( parens must not confuse the parser.
add_test([=[quick_BatchnormInference_Default]=] "/bin/hipdnn_tests" "--gtest_filter=quick_BatchnormInference_*-*DISABLED*")
set_tests_properties([=[quick_BatchnormInference_Default]=] PROPERTIES LABELS "quick" TIMEOUT 600)
add_test([=[quick_Other]=] "/bin/hipdnn_tests" "--gtest_filter=quick_Other*")
set_tests_properties([=[quick_Other]=] PROPERTIES LABELS "quick")
add_test([=[quick_script]=] "python3" "/tests/run.py")
set_tests_properties([=[quick_script]=] PROPERTIES LABELS "quick")
add_test(NAME [=[quick_named]=] COMMAND "/bin/x" "--gtest_filter=quick_Named.*")
set_tests_properties([=[quick_named]=] PROPERTIES LABELS "quick")
if(WIN32)
  add_test([=[windows_only]=] "/bin/win" "--gtest_filter=Win.*")
endif()
subdirs(sub)
"""


class ApplyGtestFilterTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "CTestTestfile.cmake").write_text(SAMPLE, encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _rewritten(self) -> str:
        return (self.root / "CTestTestfile.cmake").read_text(encoding="utf-8")

    def test_keeps_gtest_entries_and_drops_the_rest(self) -> None:
        kept = apply_gtest_filter(self.root, "quick_Named.*")

        self.assertEqual(kept, 3)
        text = self._rewritten()
        self.assertIn(
            'add_test([=[quick_BatchnormInference_Default]=] "/bin/hipdnn_tests" '
            '"--gtest_filter=quick_Named.*-*DISABLED*")',
            text,
        )
        self.assertIn(
            'set_tests_properties([=[quick_BatchnormInference_Default]=] PROPERTIES LABELS "quick" TIMEOUT 600)',
            text,
        )
        self.assertIn(
            'add_test(NAME [=[quick_named]=] COMMAND "/bin/x" "--gtest_filter=quick_Named.*")',
            text,
        )
        self.assertIn("subdirs(sub)", text)
        self.assertNotIn("quick_script", text)
        self.assertNotIn("run.py", text)

    def test_block_commands_are_dropped(self) -> None:
        apply_gtest_filter(self.root, "quick_Named.*")

        text = self._rewritten()
        self.assertNotIn("windows_only", text)
        self.assertNotIn("if(WIN32)", text)
        self.assertNotIn("endif()", text)

    def test_negative_patterns_are_merged(self) -> None:
        apply_gtest_filter(self.root, "quick_Named.*-*SLOW*")

        text = self._rewritten()
        self.assertIn('"--gtest_filter=quick_Named.*-*DISABLED*:*SLOW*"', text)

    def test_comments_are_ignored(self) -> None:
        # The comment's unbalanced parenthesis does not stop the parse.
        self.assertGreater(apply_gtest_filter(self.root, "quick_Named.*"), 0)

    def test_partial_set_tests_properties_is_narrowed(self) -> None:
        (self.root / "CTestTestfile.cmake").write_text(
            "\n".join(
                [
                    'add_test([=[a]=] "/bin/a" "--gtest_filter=A.*")',
                    'add_test([=[b]=] "python3" "/tests/b.py")',
                    'set_tests_properties([=[a]=] [=[b]=] PROPERTIES LABELS "quick")',
                ]
            ),
            encoding="utf-8",
        )

        apply_gtest_filter(self.root, "A.*")

        text = self._rewritten()
        self.assertIn('set_tests_properties([=[a]=] PROPERTIES LABELS "quick")', text)
        self.assertNotIn("[=[b]=]", text)

    def test_subdirectory_files_are_rewritten(self) -> None:
        (self.root / "CTestTestfile.cmake").write_text(
            "subdirs(sub)\n", encoding="utf-8"
        )
        sub = self.root / "sub"
        sub.mkdir()
        (sub / "CTestTestfile.cmake").write_text(
            'add_test([=[s]=] "/bin/s" "--gtest_filter=S.*")\n', encoding="utf-8"
        )

        self.assertEqual(apply_gtest_filter(self.root, "S.Case"), 1)
        self.assertIn(
            '"--gtest_filter=S.Case"', (sub / "CTestTestfile.cmake").read_text()
        )

    def test_no_gtest_entries_is_an_error(self) -> None:
        (self.root / "CTestTestfile.cmake").write_text(
            'add_test([=[py]=] "python3" "/tests/py.py")\n', encoding="utf-8"
        )

        with self.assertRaisesRegex(FilterError, "left no gtest entries"):
            apply_gtest_filter(self.root, "Foo.*")

    def test_missing_ctest_file_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaisesRegex(FilterError, "no CTestTestfile.cmake"):
                apply_gtest_filter(Path(empty), "Foo.*")

    def test_missing_directory_is_an_error(self) -> None:
        with self.assertRaisesRegex(FilterError, "does not exist"):
            apply_gtest_filter(self.root / "nope", "Foo.*")

    def test_filter_with_cmake_metacharacters_is_rejected(self) -> None:
        for bad in ['Foo.*"; evil()', "Foo Bar", "Foo$(x)", ""]:
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(FilterError, "invalid gtest filter"):
                    apply_gtest_filter(self.root, bad)

    def test_unterminated_quote_is_an_error(self) -> None:
        (self.root / "CTestTestfile.cmake").write_text(
            'add_test([=[a]=] "/bin/a "--gtest_filter=A.*")\n', encoding="utf-8"
        )

        with self.assertRaises(FilterError):
            apply_gtest_filter(self.root, "A.*")

    def test_split_and_merge_helpers(self) -> None:
        self.assertEqual(
            ctest_gtest_filter.split_filter("A.*:B.*-*X*"), (["A.*", "B.*"], ["*X*"])
        )
        self.assertEqual(ctest_gtest_filter.split_filter("-*X*"), (["*"], ["*X*"]))
        self.assertEqual(
            ctest_gtest_filter.merged_filter("A.*-*X*", ["B.*"], ["*X*", "*Y*"]),
            "B.*-*X*:*Y*",
        )


def _provider_entries(engine: str) -> str:
    """CTest entries shaped like the ones HipdnnIntegrationTestHelpers.cmake installs.

    Quoted positional names, relative paths, ``\\;`` escapes in ENVIRONMENT, and the
    ``--benchmark-reference`` smoke entry whose pass or fail is a regular expression.
    """
    base = f"{engine}_integration"
    smoke = f"{base}-benchmark-reference-smoke"
    return (
        f'add_test("{base}" "../hipdnn_integration_tests" "--test-article" '
        f'"../plugins/lib{engine}_plugin.so" "--test-engine" "{engine}_ENGINE" '
        '"--gtest_filter=quick_*:standard_*-*DISABLED*")\n'
        f'set_tests_properties("{base}" PROPERTIES LABELS '
        f'"integration_test;external_integration_test;{engine}" '
        'ENVIRONMENT "HIP_VISIBLE_DEVICES=0\\;X=1")\n'
        f'add_test("{smoke}" "../hipdnn_integration_tests" "--test-article" '
        f'"../plugins/lib{engine}_plugin.so" "--test-engine" "{engine}_ENGINE" '
        '"--gtest_filter=quick_Smoke*" "--benchmark-reference")\n'
        f'set_tests_properties("{smoke}" PROPERTIES LABELS "integration_test" '
        'PASS_REGULAR_EXPRESSION "[[] REFERENCE BENCHMARK SUMMARY []] '
        'reference=[a-z]+ measured=[1-9]|No HIP devices available" '
        'FAIL_REGULAR_EXPRESSION "[[]  FAILED  []]|FATAL:|Error: zero tests ran")\n'
        f'add_test("{engine}-plugin-abi-check" "python3" "../abi_check.py")\n'
        f'set_tests_properties("{engine}-plugin-abi-check" PROPERTIES LABELS "quick")\n'
    )


class ProviderEntriesTest(unittest.TestCase):
    """The miopen and hip-kernel providers register tests the same way."""

    PROVIDERS = ("miopenprovider", "hipkernelprovider")

    def _apply(self, engine: str, gtest_filter: str):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        path = root / "CTestTestfile.cmake"
        path.write_text(_provider_entries(engine), encoding="utf-8")
        kept = apply_gtest_filter(root, gtest_filter)
        return kept, path.read_text(encoding="utf-8")

    def test_provider_integration_entry_is_filtered_for_both_providers(self) -> None:
        for engine in self.PROVIDERS:
            with self.subTest(engine=engine):
                kept, text = self._apply(engine, "quick_BatchnormInference*")

                self.assertEqual(kept, 1)
                self.assertIn(
                    '"--gtest_filter=quick_BatchnormInference*-*DISABLED*"', text
                )
                # The entry's own properties come through byte for byte.
                self.assertIn(
                    'ENVIRONMENT "HIP_VISIBLE_DEVICES=0\\;X=1")',
                    text,
                )
                self.assertIn('"--test-engine" "%s_ENGINE"' % engine, text)

    def test_benchmark_reference_smoke_entry_is_dropped(self) -> None:
        for engine in self.PROVIDERS:
            with self.subTest(engine=engine):
                _, text = self._apply(engine, "quick_BatchnormInference*")

                self.assertNotIn("benchmark-reference", text)
                self.assertNotIn("PASS_REGULAR_EXPRESSION", text)
                self.assertNotIn("FAIL_REGULAR_EXPRESSION", text)

    def test_non_gtest_entry_is_dropped(self) -> None:
        for engine in self.PROVIDERS:
            with self.subTest(engine=engine):
                _, text = self._apply(engine, "quick_BatchnormInference*")

                self.assertNotIn("abi_check", text)

    def test_pass_regex_entry_without_the_flag_is_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "CTestTestfile.cmake").write_text(
                'add_test("a" "/bin/a" "--gtest_filter=A.*")\n'
                'add_test("b" "/bin/b" "--gtest_filter=B.*")\n'
                'set_tests_properties("b" PROPERTIES PASS_REGULAR_EXPRESSION "ok")\n',
                encoding="utf-8",
            )

            self.assertEqual(apply_gtest_filter(root, "A.*"), 1)

            text = (root / "CTestTestfile.cmake").read_text(encoding="utf-8")
            self.assertIn('add_test("a"', text)
            self.assertNotIn('"b"', text)


class FailureLeavesTreeUntouchedTest(unittest.TestCase):
    def test_no_gtest_entry_left_changes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = (
                'add_test("py" "python3" "/t/py.py")\n'
                'set_tests_properties("py" PROPERTIES LABELS "quick")\n'
            )
            (root / "CTestTestfile.cmake").write_text(original, encoding="utf-8")

            with self.assertRaises(FilterError):
                apply_gtest_filter(root, "Foo.*")

            self.assertEqual(
                (root / "CTestTestfile.cmake").read_text(encoding="utf-8"), original
            )

    def test_parse_error_in_a_later_file_changes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = 'add_test("a" "/bin/a" "--gtest_filter=A.*")\n'
            (root / "CTestTestfile.cmake").write_text(good, encoding="utf-8")
            (root / "sub").mkdir()
            (root / "sub" / "CTestTestfile.cmake").write_text(
                'add_test("b" "/bin/b "--gtest_filter=B.*")\n', encoding="utf-8"
            )

            with self.assertRaises(FilterError):
                apply_gtest_filter(root, "A.*")

            self.assertEqual(
                (root / "CTestTestfile.cmake").read_text(encoding="utf-8"), good
            )

    def test_invalid_filter_changes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = 'add_test("a" "/bin/a" "--gtest_filter=A.*")\n'
            (root / "CTestTestfile.cmake").write_text(original, encoding="utf-8")

            with self.assertRaises(FilterError):
                apply_gtest_filter(root, 'A.*"; evil()')

            self.assertEqual(
                (root / "CTestTestfile.cmake").read_text(encoding="utf-8"), original
            )


class NoImpactWithoutFilterTest(unittest.TestCase):
    def test_test_runner_does_not_import_the_module_at_load(self) -> None:
        """A run without a filter must not even load the new module."""
        import ast

        runner = (
            Path(__file__).parent.parent / "test_executable_scripts" / "test_runner.py"
        )
        tree = ast.parse(runner.read_text(encoding="utf-8"))
        module_level_imports = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                module_level_imports += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module_level_imports.append(node.module or "")

        self.assertNotIn("ctest_gtest_filter", module_level_imports)


if __name__ == "__main__":
    unittest.main()
