# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Narrow a component's CTest entries to a gtest filter before they run.

Gtest CTest entries carry a fixed ``--gtest_filter=`` argument, so ``ctest`` cannot be
given a filter from the environment. ``apply_gtest_filter`` rewrites the generated
``CTestTestfile.cmake`` files under a test directory so that:

* every ``add_test`` entry with a ``--gtest_filter=`` argument keeps its name, labels,
  timeout and other properties, and gets the requested positive patterns. Its own
  negative patterns (such as ``-*DISABLED*``) are kept as well, so the entry's exclusions
  still apply;
* every other ``add_test`` entry is removed, together with its ``set_tests_properties``.
  Those tests cannot be filtered, so they must not run as if they had been;
* a gtest entry whose pass or fail depends on its own filter is removed as well: one
  with ``--benchmark-reference``, or with a ``PASS_REGULAR_EXPRESSION`` property. Such
  an entry decides pass or fail from the text it prints, so a different filter would
  make it fail even though its tests pass;
* commands inside a block (``foreach``, ``if``, ...) are removed, because they cannot be
  rewritten safely. Generated test files use top-level commands only;
* other top-level commands, such as ``subdirs``, are kept.

``test_runner.py`` calls this before ``ctest``, which then runs the remaining entries
with the usual labels, sharding and environment. A gtest binary whose tests all miss the
filter still exits 0, so narrow filters should be checked against the binary's test list.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

GTEST_FILTER_FLAG = "--gtest_filter="
CTEST_FILE_NAME = "CTestTestfile.cmake"

# Only these characters may appear in a requested filter. Anything else could break the
# quoting of the rewritten CMake command.
FILTER_VALUE_RE = re.compile(r"^[A-Za-z0-9_.*?:/+-]+$")
BLOCK_OPEN = frozenset({"foreach", "if", "while", "function", "macro", "block"})
BLOCK_CLOSE = frozenset(
    {"endforeach", "endif", "endwhile", "endfunction", "endmacro", "endblock"}
)
NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
BRACKET_OPEN_RE = re.compile(r"\[(=*)\[")

# An entry carrying one of these arguments or properties judges its result by its own
# output and filter, so it cannot be given another filter. It is removed instead.
UNFILTERABLE_ARGS = frozenset({"--benchmark-reference"})
UNFILTERABLE_PROPERTIES = frozenset({"PASS_REGULAR_EXPRESSION"})


class FilterError(Exception):
    """The filter cannot be applied. The message says why, for the job log."""


# --------------------------------------------------------------------------------------
# Filter helpers
# --------------------------------------------------------------------------------------


def split_filter(value: str) -> tuple[list[str], list[str]]:
    """Split a gtest filter into positive and negative patterns, as gtest does."""
    positive, dash, negative = value.partition("-")
    positives = [p for p in positive.split(":") if p] or ["*"]
    negatives = [n for n in negative.split(":") if n] if dash else []
    return positives, negatives


def _join_filter(positive: list[str], negative: list[str]) -> str:
    text = ":".join(positive)
    if negative:
        text += "-" + ":".join(negative)
    return text


def merged_filter(entry_value: str, positive: list[str], negative: list[str]) -> str:
    """The requested positive patterns, with the entry's own negative patterns kept."""
    _, entry_negative = split_filter(entry_value)
    merged_negative = list(dict.fromkeys(entry_negative + negative))
    return _join_filter(positive, merged_negative)


# --------------------------------------------------------------------------------------
# A small CMake command parser, enough for generated CTestTestfile.cmake files
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Arg:
    raw: str
    value: str


@dataclass(frozen=True)
class _Command:
    name: str  # lower-case command name
    args: tuple[_Arg, ...]
    text: str  # the command exactly as written
    depth: int  # block nesting level; 0 means top level


def _bracket(text: str, pos: int) -> tuple[int, str] | None:
    """If ``text[pos:]`` opens a bracket argument, return (end offset, inner text)."""
    match = BRACKET_OPEN_RE.match(text, pos)
    if match is None:
        return None
    closer = "]" + match.group(1) + "]"
    end = text.find(closer, match.end())
    if end < 0:
        raise FilterError("unterminated CMake bracket argument")
    return end + len(closer), text[match.end() : end]


def _skip_comment(text: str, pos: int) -> int:
    """Return the offset just past the comment that starts at ``text[pos]``."""
    bracket = _bracket(text, pos + 1)
    if bracket is not None:
        return bracket[0]
    newline = text.find("\n", pos)
    return len(text) if newline < 0 else newline + 1


def _parse_args(text: str, pos: int) -> tuple[list[_Arg], int]:
    """Parse arguments up to the closing parenthesis. Returns (args, offset after it)."""
    args: list[_Arg] = []
    parens = 0
    while pos < len(text):
        char = text[pos]
        if char.isspace():
            pos += 1
        elif char == "#":
            pos = _skip_comment(text, pos)
        elif char == ")" and parens == 0:
            return args, pos + 1
        elif char in "()":
            parens += 1 if char == "(" else -1
            args.append(_Arg(char, char))
            pos += 1
        elif char == '"':
            end = pos + 1
            while end < len(text) and text[end] != '"':
                end += 2 if text[end] == "\\" else 1
            if end >= len(text):
                raise FilterError("unterminated quoted CMake argument")
            args.append(_Arg(text[pos : end + 1], text[pos + 1 : end]))
            pos = end + 1
        else:
            bracket = _bracket(text, pos) if char == "[" else None
            if bracket is not None:
                end, inner = bracket
                args.append(_Arg(text[pos:end], inner))
            else:
                end = pos
                while (
                    end < len(text)
                    and not text[end].isspace()
                    and text[end] not in '()#"'
                ):
                    end += 1
                args.append(_Arg(text[pos:end], text[pos:end]))
            pos = end
    raise FilterError("unterminated CMake command")


def _parse_commands(text: str) -> list[_Command]:
    commands: list[_Command] = []
    depth = 0
    pos = 0
    while pos < len(text):
        char = text[pos]
        if char.isspace():
            pos += 1
            continue
        if char == "#":
            pos = _skip_comment(text, pos)
            continue
        match = NAME_RE.match(text, pos)
        if match is None:
            raise FilterError(
                f"unexpected CMake text at offset {pos}: {text[pos : pos + 40]!r}"
            )
        cursor = match.end()
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text) or text[cursor] != "(":
            raise FilterError(f"expected '(' after {match.group(0)!r}")
        args, end = _parse_args(text, cursor + 1)
        name = match.group(0).lower()
        if name in BLOCK_CLOSE:
            depth = max(0, depth - 1)
        commands.append(_Command(name, tuple(args), text[pos:end], depth))
        if name in BLOCK_OPEN:
            depth += 1
        pos = end
    return commands


# --------------------------------------------------------------------------------------
# CTest entries
# --------------------------------------------------------------------------------------


def _test_name(args: tuple[_Arg, ...]) -> str | None:
    """The test name of an add_test call, in either its positional or NAME form."""
    if not args:
        return None
    if args[0].value.upper() == "NAME":
        return args[1].value if len(args) > 1 else None
    return args[0].value


def _unfilterable_names(commands: list[_Command], is_top: list[bool]) -> set[str]:
    """Names of tests whose set_tests_properties tie them to their own filter."""
    names: set[str] = set()
    for index, command in enumerate(commands):
        if not is_top[index] or command.name != "set_tests_properties":
            continue
        args = command.args
        split = next(
            (i for i, arg in enumerate(args) if arg.value.upper() == "PROPERTIES"),
            None,
        )
        if split is None:
            continue
        if any(arg.value.upper() in UNFILTERABLE_PROPERTIES for arg in args[split:]):
            names.update(arg.value for arg in args[:split])
    return names


def _rewrite_add_test(command: _Command, positive, negative) -> tuple[str, str] | None:
    """Return (test name, rewritten command) for a gtest entry, or None for other entries."""
    name = _test_name(command.args)
    if name is None:
        return None
    if any(arg.value in UNFILTERABLE_ARGS for arg in command.args):
        return None
    flag_index = next(
        (
            i
            for i, arg in enumerate(command.args)
            if arg.value.startswith(GTEST_FILTER_FLAG)
        ),
        None,
    )
    if flag_index is None:
        return None
    entry_value = command.args[flag_index].value[len(GTEST_FILTER_FLAG) :]
    raws = [arg.raw for arg in command.args]
    new_value = merged_filter(entry_value, positive, negative)
    raws[flag_index] = f'"{GTEST_FILTER_FLAG}{new_value}"'
    return name, "add_test(" + " ".join(raws) + ")"


def _restrict_properties(command: _Command, kept_names: set[str]) -> str | None:
    """Keep only the kept tests in a set_tests_properties call, or None if none remain."""
    args = command.args
    split = next(
        (i for i, arg in enumerate(args) if arg.value.upper() == "PROPERTIES"), None
    )
    if split is None:
        return None
    names = args[:split]
    kept = [arg for arg in names if arg.value in kept_names]
    if not kept:
        return None
    if len(kept) == len(names):
        return command.text
    return (
        "set_tests_properties("
        + " ".join(arg.raw for arg in kept + list(args[split:]))
        + ")"
    )


def _rewrite_text(
    text: str, positive: list[str], negative: list[str]
) -> tuple[int, str]:
    """Return (number of gtest entries kept, rewritten file text) for one CTest file."""
    commands = _parse_commands(text)
    # Block commands and everything inside a block are dropped as a whole.
    is_top = [c.depth == 0 and c.name not in BLOCK_OPEN | BLOCK_CLOSE for c in commands]
    unfilterable = _unfilterable_names(commands, is_top)

    kept_names: set[str] = set()
    rewritten: dict[int, str] = {}
    for index, command in enumerate(commands):
        if not is_top[index] or command.name != "add_test":
            continue
        result = _rewrite_add_test(command, positive, negative)
        if result is not None and result[0] not in unfilterable:
            name, new_text = result
            kept_names.add(name)
            rewritten[index] = new_text

    pieces: list[str] = []
    for index, command in enumerate(commands):
        if not is_top[index]:
            continue
        if command.name == "add_test":
            if index in rewritten:
                pieces.append(rewritten[index])
        elif command.name == "set_tests_properties":
            restricted = _restrict_properties(command, kept_names)
            if restricted is not None:
                pieces.append(restricted)
        else:
            pieces.append(command.text)

    return len(rewritten), "\n".join(pieces) + "\n"


def apply_gtest_filter(test_dir: Path, gtest_filter: str) -> int:
    """Narrow every CTest entry under ``test_dir`` to ``gtest_filter``.

    Returns the number of gtest entries kept. Raises ``FilterError`` if the filter is
    malformed, if there is nothing to rewrite, or if no gtest entry is left, since a run
    with no tests would pass without testing anything. Every file is parsed and rewritten
    in memory first, and none is written unless the whole run succeeds, so a failure
    leaves the test directory exactly as it was.
    """
    if not FILTER_VALUE_RE.fullmatch(gtest_filter):
        raise FilterError(
            f"invalid gtest filter {gtest_filter!r}: use letters, digits, '_', '.', "
            "'*', '?', ':', '/', '+' and '-' only"
        )
    if not test_dir.is_dir():
        raise FilterError(f"test directory does not exist: {test_dir}")
    files = sorted(test_dir.rglob(CTEST_FILE_NAME))
    if not files:
        raise FilterError(f"no {CTEST_FILE_NAME} under {test_dir}")

    positive, negative = split_filter(gtest_filter)
    rewritten: dict[Path, str] = {}
    kept = 0
    for path in files:
        try:
            count, text = _rewrite_text(
                path.read_text(encoding="utf-8"), positive, negative
            )
        except FilterError as error:
            raise FilterError(f"{path}: {error}") from error
        kept += count
        rewritten[path] = text
    if kept == 0:
        raise FilterError(
            f"gtest filter {gtest_filter!r} left no gtest entries under {test_dir}"
        )
    for path, text in rewritten.items():
        path.write_text(text, encoding="utf-8")
    return kept
