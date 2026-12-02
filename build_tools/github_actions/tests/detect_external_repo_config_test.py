#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Source identity resolution and caller-option forwarding for component CI."""

from pathlib import Path
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from detect_external_repo_config import main, resolve_external_repo_config


@pytest.mark.parametrize(
    "source_input",
    [
        {"repository": "ROCm/rocm-systems", "ref": "a" * 40},
        {"repositories": [{"repository": "ROCm/rocm-systems", "ref": "a" * 40}]},
    ],
)
def test_single_repository_forms_emit_the_same_config(source_input: dict) -> None:
    assert resolve_external_repo_config(json.dumps(source_input)) == {
        "repositories": [{"repository": "ROCm/rocm-systems", "ref": "a" * 40}],
        "extra_cmake_options": "",
        "projects": "",
        "family_overrides": {},
    }


def test_combines_sources_and_preserves_caller_build_options() -> None:
    config = resolve_external_repo_config(
        json.dumps(
            {
                "repository": "ROCm/rocm-systems",
                "ref": "a" * 40,
                "repositories": [
                    {"repository": "ROCm/llvm-project", "ref": "b" * 40},
                    {"repository": "ROCm/HIPIFY", "ref": ""},
                ],
                "extra_cmake_options": '-DFOO=ON -DBAR="two words"',
                "projects": "rccl",
                "family_overrides": {"gfx110x": {}},
            }
        )
    )
    assert config == {
        "repositories": [
            {"repository": "ROCm/rocm-systems", "ref": "a" * 40},
            {"repository": "ROCm/llvm-project", "ref": "b" * 40},
        ],
        "extra_cmake_options": '-DFOO=ON -DBAR="two words"',
        "projects": "rccl",
        "family_overrides": {"gfx110x": {}},
    }


def test_empty_workflow_inputs_emit_no_overrides() -> None:
    config = resolve_external_repo_config(
        json.dumps(
            {
                "repositories": [{"repository": "ROCm/HIPIFY", "ref": ""}],
            }
        )
    )
    assert config["repositories"] == []


@pytest.mark.parametrize("repository", ["", "ROCm/unknown-component"])
def test_unknown_repository_is_rejected(repository: str) -> None:
    with pytest.raises(
        ValueError, match="non-empty|required|Unknown external repository"
    ):
        resolve_external_repo_config(
            json.dumps(
                {
                    "repositories": [{"repository": repository, "ref": "a" * 40}],
                }
            )
        )


@pytest.mark.parametrize("ref", ["main", "abc123", " "])
def test_active_refs_require_full_commit_shas(ref: str) -> None:
    with pytest.raises(ValueError, match="ref"):
        resolve_external_repo_config(
            json.dumps(
                {
                    "repositories": [{"repository": "ROCm/HIPIFY", "ref": ref}],
                }
            )
        )


def test_repository_inspection_reports_its_declared_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outputs = {}
    monkeypatch.setattr("detect_external_repo_config.gha_set_output", outputs.update)
    main(["--repository", "HIPIFY"])
    assert json.loads(outputs["config_json"]) == {
        "repository": "ROCm/hipify",
        "ref": "",
        "submodule_path": "compiler/hipify",
    }
