# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest

import fileset_tool
from _therock_utils.pattern_match import PatternMatcher


@pytest.fixture
def fileset(tmp_path: Path) -> Path:
    for name in [
        "lib.so",
        "liba.so",
        "libab.so",
        "nested/lib.so",
        "nested/libb.so",
        "nested/libab.so",
        "nested/deeper/libc.so",
    ]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return tmp_path


@pytest.mark.parametrize(
    "pattern,expected",
    [
        ("lib?.so", ["liba.so"]),
        ("nested?lib.so", []),
        ("lib??.so", ["libab.so"]),
        ("lib?*.so", ["liba.so", "libab.so"]),
        ("lib*.so", ["lib.so", "liba.so", "libab.so"]),
        (
            "**/lib?.so",
            ["liba.so", "nested/deeper/libc.so", "nested/libb.so"],
        ),
        (
            "**/lib*.so",
            [
                "lib.so",
                "liba.so",
                "libab.so",
                "nested/deeper/libc.so",
                "nested/lib.so",
                "nested/libab.so",
                "nested/libb.so",
            ],
        ),
    ],
)
def test_glob_component_cardinality(
    fileset: Path, pattern: str, expected: list[str]
) -> None:
    matcher = PatternMatcher(includes=[pattern])
    matcher.add_basedir(fileset)

    assert sorted(path for path, _ in matcher.matches()) == expected


def test_question_mark_excludes_only_one_character(fileset: Path) -> None:
    matcher = PatternMatcher(includes=["*.so"], excludes=["lib?.so"])
    matcher.add_basedir(fileset)

    assert sorted(path for path, _ in matcher.matches()) == ["lib.so", "libab.so"]


def test_force_include_question_mark_keeps_its_cardinality(fileset: Path) -> None:
    matcher = PatternMatcher(excludes=["**/*"], force_includes=["lib?.so"])
    matcher.add_basedir(fileset)

    assert sorted(path for path, _ in matcher.matches()) == ["liba.so"]


def test_fileset_list_question_mark(
    fileset: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fileset_tool.main(["list", str(fileset), "--include", "lib?.so"])

    assert capsys.readouterr().out.splitlines() == ["liba.so"]
