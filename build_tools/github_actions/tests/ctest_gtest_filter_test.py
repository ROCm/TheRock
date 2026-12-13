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


if __name__ == "__main__":
    unittest.main()
