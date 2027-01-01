# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Select the opt-in Origami binding jobs using the native build's branch flag."""

from pathlib import Path
import json
import shlex

from _therock_utils.branch_config import load_branch_config

FLAG = "ORIGAMI_PYTHON_BINDINGS"
BUILD_PYTHON_VERSIONS = ("3.11", "3.12")
# Exercise the regular ABI, the stable ABI minimum, and the latest supported runtime.
PYTHON_VERSIONS = ("3.11", "3.12", "3.15")


def select_origami_jobs(
    repo_root: Path,
    release_type: str,
    changed_files: list[str] | None,
    external_changed_files: list[str] | None = None,
    external_repository: str = "",
) -> bool:
    value = (
        load_branch_config(repo_root / "BRANCH_CONFIG.json")
        .flags.get(FLAG, "OFF")
        .upper()
    )
    if external_repository.startswith("{"):
        config = json.loads(external_repository)
        external_repository = config["repository"]
        options = shlex.split(config.get("extra_cmake_options", ""))
        pending_define = False
        for option in options:
            if option == "-D":
                pending_define = True
                continue
            definition = (
                option
                if pending_define
                else option.removeprefix("-D") if option.startswith("-D") else ""
            )
            pending_define = False
            name, _, override = definition.partition("=")
            if name.split(":")[0] == f"THEROCK_FLAG_{FLAG}":
                value = override.upper()
    if value not in {"ON", "OFF", "TRUE", "FALSE", "YES", "NO", "Y", "N", "1", "0"}:
        raise ValueError(f"{FLAG} requires a BOOL value")
    if value in {"OFF", "FALSE", "NO", "N", "0"}:
        return False
    if release_type != "ci":
        return True
    if external_repository:
        if external_repository != "ROCm/rocm-libraries":
            return False
        return external_changed_files is None or any(
            path.startswith(("shared/origami/", "bindings/python/rocm-origami/"))
            for path in external_changed_files
        )
    return changed_files is None or any(
        path in {"FLAGS.cmake", "BRANCH_CONFIG.json", "rocm-libraries"}
        or path.startswith(
            (
                "build_tools/",
                ".github/workflows/",
                "patches/amd-mainline/rocm-libraries/",
            )
        )
        for path in changed_files
    )
