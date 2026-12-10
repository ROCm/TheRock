#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Applies 2-ID and 4-ID (subsystem) overrides to libdrm's amdgpu.ids.

Upstream libdrm releases periodically add their own 2-ID (device_id,
revision_id) entries for devices we've already listed here, sometimes with a
stale or differently-cased name, so each 2-ID override is applied by key:
any existing top-level line for that key is replaced in place (its indented
children, if any, travel with it), or a new entry is appended if none exists.

A 4-ID override is an indented child line that must sit immediately after
its parent 2-ID line -- libdrm's real parser (amdgpu_asic_id.c) only looks
at the line directly following the 2-ID entry it just matched, and only
when the board's live subsystem_vendor_id/subsystem_device_id match. Each
4-ID override replaces any existing child line under that parent with the
same (subsystem_vendor_id, subsystem_device_id) key, or adds a new one, and
the parent 2-ID entry must already exist.

The override lists themselves are owned by the caller (patch_source.sh) and
passed in via --two-id/--four-id flags; this script only holds the parsing/
mutation logic.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TwoIdOverride:
    device_id: str
    revision_id: str
    name: str

    @property
    def key(self) -> tuple[str, str]:
        return (self.device_id.upper(), self.revision_id.upper())


@dataclass(frozen=True)
class SubsystemOverride:
    device_id: str
    revision_id: str
    subsystem_vendor_id: str
    subsystem_device_id: str
    name: str

    @property
    def parent_key(self) -> tuple[str, str]:
        return (self.device_id.upper(), self.revision_id.upper())

    @property
    def child_key(self) -> tuple[str, str]:
        return (self.subsystem_vendor_id.upper(), self.subsystem_device_id.upper())


@dataclass
class Block:
    parent_line: str
    parent_key: tuple[str, str] | None
    children: list[str] = field(default_factory=list)


def _is_indented(line: str) -> bool:
    content = line.rstrip("\n")
    return bool(content) and content[0] in " \t"


def _parent_key(line: str) -> tuple[str, str] | None:
    fields = [f.strip() for f in line.rstrip("\n").split(",")]
    if len(fields) < 2:
        return None
    return (fields[0].upper(), fields[1].upper())


def _child_key(line: str) -> tuple[str, str] | None:
    fields = [f.strip() for f in line.strip().split(",")]
    if len(fields) < 2:
        return None
    return (fields[0].upper(), fields[1].upper())


def parse_blocks(text: str) -> tuple[list[str], list[Block]]:
    """Splits amdgpu.ids into a leading preamble (header comments, the file
    version line) and the list of 2-ID blocks (parent line + its indented/
    comment children) that follow."""
    preamble: list[str] = []
    blocks: list[Block] = []

    for line in text.splitlines(keepends=True):
        if _is_indented(line):
            if not blocks:
                raise RuntimeError(
                    "amdgpu.ids has an indented line before any 2-ID entry"
                )
            blocks[-1].children.append(line)
            continue

        key = _parent_key(line)
        if key is None:
            # Comment, blank line, or the file-version line.
            (blocks[-1].children if blocks else preamble).append(line)
            continue

        blocks.append(Block(parent_line=line, parent_key=key))

    return preamble, blocks


def _find_duplicate_keys(keys: list[tuple[str, str]]) -> set[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    duplicates: set[tuple[str, str]] = set()
    for key in keys:
        if key in seen:
            duplicates.add(key)
        seen.add(key)
    return duplicates


def apply_two_id_overrides(blocks: list[Block], overrides: list[TwoIdOverride]) -> None:
    duplicates = _find_duplicate_keys([o.key for o in overrides])
    if duplicates:
        raise RuntimeError(
            f"Duplicate --two-id device/revision keys: {sorted(duplicates)}"
        )

    by_key = {o.key: o for o in overrides}
    seen: set[tuple[str, str]] = set()

    for block in blocks:
        override = by_key.get(block.parent_key) if block.parent_key else None
        if override is not None:
            block.parent_line = (
                f"{override.device_id},\t{override.revision_id},\t{override.name}\n"
            )
            seen.add(override.key)

    for override in overrides:
        if override.key not in seen:
            blocks.append(
                Block(
                    parent_line=f"{override.device_id},\t{override.revision_id},\t{override.name}\n",
                    parent_key=override.key,
                )
            )


def apply_subsystem_overrides(
    blocks: list[Block], overrides: list[SubsystemOverride]
) -> None:
    by_parent: dict[tuple[str, str], list[SubsystemOverride]] = {}
    for override in overrides:
        by_parent.setdefault(override.parent_key, []).append(override)

    for parent_key, parent_overrides in by_parent.items():
        duplicates = _find_duplicate_keys([o.child_key for o in parent_overrides])
        if duplicates:
            raise RuntimeError(
                f"Duplicate --four-id subsystem keys under parent {parent_key}: "
                f"{sorted(duplicates)}"
            )

    by_block_key = {block.parent_key: block for block in blocks if block.parent_key}
    applied: set[tuple[str, str, str, str]] = set()

    for parent_key, parent_overrides in by_parent.items():
        block = by_block_key.get(parent_key)
        if block is None:
            continue  # reported as missing below

        child_overrides = {o.child_key: o for o in parent_overrides}
        block.children = [
            line for line in block.children if _child_key(line) not in child_overrides
        ]
        for override in parent_overrides:
            block.children.append(
                f"\t{override.subsystem_vendor_id},\t{override.subsystem_device_id},\t{override.name}\n"
            )
            applied.add((*override.parent_key, *override.child_key))

    missing = {(*o.parent_key, *o.child_key) for o in overrides} - applied
    if missing:
        raise RuntimeError(
            f"amdgpu.ids has no parent 2-ID entry for 4-ID overrides: {sorted(missing)}"
        )


def render(preamble: list[str], blocks: list[Block]) -> str:
    parts = list(preamble)
    for block in blocks:
        parts.append(block.parent_line)
        parts.extend(block.children)
    return "".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("amdgpu_ids", type=Path, help="Path to data/amdgpu.ids")
    parser.add_argument(
        "--two-id",
        action="append",
        default=[],
        nargs=3,
        metavar=("DEVICE_ID", "REVISION_ID", "NAME"),
        help="2-ID override; replaces/appends a top-level amdgpu.ids entry",
    )
    parser.add_argument(
        "--four-id",
        action="append",
        default=[],
        nargs=5,
        metavar=(
            "DEVICE_ID",
            "REVISION_ID",
            "SUBSYSTEM_VENDOR_ID",
            "SUBSYSTEM_DEVICE_ID",
            "NAME",
        ),
        help="4-ID (subsystem) override; parent 2-ID entry must already exist",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    two_id_overrides = [TwoIdOverride(*fields) for fields in args.two_id]
    subsystem_overrides = [SubsystemOverride(*fields) for fields in args.four_id]

    preamble, blocks = parse_blocks(args.amdgpu_ids.read_text())
    apply_two_id_overrides(blocks, two_id_overrides)
    apply_subsystem_overrides(blocks, subsystem_overrides)
    args.amdgpu_ids.write_text(render(preamble, blocks))


if __name__ == "__main__":
    main()
