# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Source override routing through mocked Git commands and local repositories."""

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import fetch_sources
from _therock_utils.external_repo_config import parse_and_validate_external_repo_config
from generate_therock_manifest import build_manifest_schema


TEST_COMMIT = "0123456789abcdef0123456789abcdef01234567"
SUBMODULE_PATHS = {
    "rocm-systems": "rocm-systems",
    "rocm-libraries": "rocm-libraries",
    "rocgdb": "debug-tools/rocgdb/source",
}


@pytest.fixture
def args() -> SimpleNamespace:
    return SimpleNamespace(
        remote=False,
        update_submodules=True,
        depth=None,
        progress=False,
        jobs=None,
        dvc_projects=[],
        apply_patches=False,
        external_repo_config=None,
    )


@pytest.fixture
def git_commands(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Stub Git I/O; keep the override and ordinary update logic under test."""
    monkeypatch.setattr(fetch_sources, "THEROCK_DIR", Path("unused"))
    monkeypatch.setattr(fetch_sources, "ALWAYS_SUBMODULE_PATHS", [])
    monkeypatch.setattr(
        fetch_sources,
        "get_enabled_sources",
        Mock(return_value=(list(SUBMODULE_PATHS), [])),
    )
    monkeypatch.setattr(
        fetch_sources, "get_submodule_path", SUBMODULE_PATHS.__getitem__
    )
    monkeypatch.setattr(fetch_sources, "resolve_reference_dir", Mock(return_value=None))
    gitmodules = "\n".join(
        f"submodule.{name}.path {path}" for name, path in SUBMODULE_PATHS.items()
    )

    def read_git_output(command: list[str], *, cwd: Path, text: bool) -> str:
        if command[:2] == ["git", "config"]:
            return gitmodules
        if command == ["git", "rev-parse", "HEAD"]:
            return TEST_COMMIT
        pytest.fail(f"Unexpected Git read: {command}")

    monkeypatch.setattr(fetch_sources.subprocess, "check_output", read_git_output)
    commands = Mock()
    monkeypatch.setattr(fetch_sources, "run_command", commands)
    return commands


def test_no_config_uses_normal_submodule_update(
    args: SimpleNamespace, git_commands: Mock
) -> None:
    fetch_sources.run(args)

    # All submodules should be initialized normally.
    git_commands.assert_any_call(
        ["git", "submodule", "update", "--init", "--"] + list(SUBMODULE_PATHS.values()),
        cwd=fetch_sources.THEROCK_DIR,
    )
    # No fancy cache/config commands to change submodule pins.
    commands = [invocation.args[0] for invocation in git_commands.call_args_list]
    assert not any("--cacheinfo" in command for command in commands)
    assert not any(command[:2] == ["git", "config"] for command in commands)


def test_empty_overrides_allow_normal_fetch_options(
    args: SimpleNamespace, git_commands: Mock
) -> None:
    args.external_repo_config = {"repositories": []}
    args.remote = True
    fetch_sources.run(args)
    commands = [invocation.args[0] for invocation in git_commands.call_args_list]
    assert not any("--cacheinfo" in command for command in commands)


def test_only_configured_submodule_gets_new_pin(
    args: SimpleNamespace, git_commands: Mock
) -> None:
    args.external_repo_config = parse_and_validate_external_repo_config(
        json.dumps(
            {
                "repository": "ROCm/rocm-systems",
                "ref": TEST_COMMIT,
                "submodule_path": "rocm-systems",
            }
        )
    )

    fetch_sources.run(args)

    # Only the configured submodule gets a new pin; all remotes stay unchanged.
    pin_updates = [
        invocation.args[0]
        for invocation in git_commands.call_args_list
        if "--cacheinfo" in invocation.args[0]
    ]
    assert pin_updates == [
        ["git", "update-index", "--cacheinfo", f"160000,{TEST_COMMIT},rocm-systems"]
    ]
    commands = [invocation.args[0] for invocation in git_commands.call_args_list]
    assert not any(command[:2] == ["git", "config"] for command in commands)
    assert not any(command[:2] == ["git", "remote"] for command in commands)

    # All selected submodules then use `git submodule update --init` with indexed pins.
    git_commands.assert_any_call(
        ["git", "submodule", "update", "--init", "--"] + list(SUBMODULE_PATHS.values()),
        cwd=fetch_sources.THEROCK_DIR,
    )

    # The pin override must take effect before the checkout.
    update_index = next(
        i
        for i, command in enumerate(commands)
        if command[:3] == ["git", "submodule", "update"]
    )
    assert commands.index(pin_updates[0]) < update_index


def test_unselected_override_does_not_add_a_checkout(
    args: SimpleNamespace,
    git_commands: Mock,
) -> None:
    fetch_sources.get_enabled_sources.return_value = (["rocm-libraries"], [])

    args.external_repo_config = parse_and_validate_external_repo_config(
        json.dumps(
            {
                "repository": "ROCm/rocm-systems",
                "ref": TEST_COMMIT,
                "submodule_path": "rocm-systems",
            }
        )
    )
    fetch_sources.run(args)

    # Stage the systems pin without adding systems to the selected checkouts.
    commands = [invocation.args[0] for invocation in git_commands.call_args_list]
    checkouts = [command for command in commands if command[:2] == ["git", "submodule"]]
    assert checkouts == [
        ["git", "submodule", "update", "--init", "--", "rocm-libraries"]
    ]
    assert not any(command[:2] == ["git", "config"] for command in commands)
    git_commands.assert_any_call(
        ["git", "update-index", "--cacheinfo", f"160000,{TEST_COMMIT},rocm-systems"],
        cwd=fetch_sources.THEROCK_DIR,
    )


def test_multiple_overrides_are_verified_and_skip_only_their_patches(
    args: SimpleNamespace, git_commands: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    args.external_repo_config = {
        "repositories": [
            {"submodule_path": "rocm-systems", "ref": TEST_COMMIT},
            {"submodule_path": "debug-tools/rocgdb/source", "ref": TEST_COMMIT},
        ]
    }
    args.apply_patches = True
    apply_patches = Mock()
    monkeypatch.setattr(fetch_sources, "apply_patches", apply_patches)
    fetch_sources.run(args)
    pins = [
        invocation.args[0][-1]
        for invocation in git_commands.call_args_list
        if "--cacheinfo" in invocation.args[0]
    ]
    assert pins == [
        f"160000,{TEST_COMMIT},rocm-systems",
        f"160000,{TEST_COMMIT},debug-tools/rocgdb/source",
    ]
    apply_patches.assert_called_once_with(args, ["rocm-libraries"])


def test_each_selected_override_is_verified(
    args: SimpleNamespace, git_commands: Mock
) -> None:
    args.external_repo_config = {
        "repositories": [
            {"submodule_path": "rocm-systems", "ref": TEST_COMMIT},
            {"submodule_path": "debug-tools/rocgdb/source", "ref": "f" * 40},
        ]
    }
    with pytest.raises(RuntimeError, match="checkout mismatch"):
        fetch_sources.run(args)


@pytest.mark.parametrize(
    "field,value", [("ref", "main"), ("submodule_path", "missing")]
)
def test_invalid_override_does_not_change_sources(
    git_commands: Mock, field: str, value: str
) -> None:
    config = {
        "ref": TEST_COMMIT,
        "submodule_path": "rocm-systems",
    }
    config[field] = value

    with pytest.raises(ValueError):
        fetch_sources.apply_external_repo_override(config)

    git_commands.assert_not_called()


def test_multiple_overrides_with_local_git_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: SimpleNamespace
) -> None:
    def git(directory: Path, *arguments: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(directory), *arguments], text=True
        ).strip()

    root = tmp_path / "therock"
    root.mkdir()
    git(root, "init")
    sources = []
    declarations = []
    paths = {"HIPIFY": "compiler/hipify", "llvm-project": "compiler/amd-llvm"}
    for name, path in paths.items():
        origin = tmp_path / name
        origin.mkdir()
        git(origin, "init")
        (origin / "source.txt").write_text("initial", encoding="utf-8")
        git(origin, "add", "source.txt")
        git(origin, "commit", "-m", "Initial source")
        initial = git(origin, "rev-parse", "HEAD")
        (origin / "source.txt").write_text("updated", encoding="utf-8")
        git(origin, "commit", "-am", "Updated source")
        updated = git(origin, "rev-parse", "HEAD")
        declarations.append(
            f'[submodule "{name}"]\n\tpath = {path}\n\turl = {origin.as_posix()}\n'
        )
        git(root, "update-index", "--add", "--cacheinfo", f"160000,{initial},{path}")
        sources.append({"repository": f"ROCm/{name}", "ref": updated})
    (root / ".gitmodules").write_text("".join(declarations), encoding="utf-8")
    git(root, "add", ".gitmodules")
    git(root, "commit", "-m", "Pin original sources")
    original_head = git(root, "rev-parse", "HEAD")

    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setattr(fetch_sources, "THEROCK_DIR", root)
    monkeypatch.setattr(
        fetch_sources, "get_enabled_sources", lambda args: (["HIPIFY"], [])
    )
    monkeypatch.setattr(fetch_sources, "get_submodule_path", paths.__getitem__)
    args.external_repo_config = parse_and_validate_external_repo_config(
        json.dumps({"repositories": sources})
    )
    args.reference_dir = None
    fetch_sources.run(args)

    assert git(root / "compiler/hipify", "rev-parse", "HEAD") == sources[0]["ref"]
    assert not (root / "compiler/amd-llvm/.git").exists()
    assert git(root, "rev-parse", "HEAD") == original_head
    for source in sources:
        name = source["repository"].split("/")[-1]
        assert source["ref"] in git(root, "ls-files", "--stage", paths[name])
    manifest = build_manifest_schema(
        root, original_head, external_repo_config=args.external_repo_config
    )
    assert {
        row["submodule_path"]: row["pin_sha"] for row in manifest["submodules"]
    } == {
        paths[source["repository"].split("/")[-1]]: source["ref"] for source in sources
    }


@pytest.mark.parametrize("explicit_config", [False, True])
def test_cli_passes_decoded_config_through_args(
    explicit_config: bool,
) -> None:
    config = {
        "ref": TEST_COMMIT,
        "submodule_path": "rocm-systems",
    }
    requested = {**config, "ref": "a" * 40}
    argv = ["--external-repo-config", json.dumps(requested)] if explicit_config else []
    with (
        patch("fetch_sources.os.getenv", return_value=json.dumps(config)) as getenv,
        patch("fetch_sources.run") as run,
    ):
        fetch_sources.main(argv)

    getenv.assert_called_once_with("EXTERNAL_REPO_CONFIG")
    assert run.call_args.args[0].external_repo_config == {
        "repositories": [requested if explicit_config else config]
    }
