# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for stage_repo_setup_packages.py.

The per-package scripts are replaced by copies of a small script, under the same
names, run as real subprocesses. It records its arguments and fails when a test
asks it to.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "linux"))

import stage_repo_setup_packages as srp  # noqa: E402

# Appends its name and arguments to $FAKE_LOG, then exits 1 if
# "<script>:<os_profile>" is listed in $FAKE_FAIL.
FAKE_SCRIPT = """\
import json, os, sys
from pathlib import Path

name = Path(sys.argv[0]).name
profile = sys.argv[sys.argv.index("--os-profile") + 1]
with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as f:
    f.write(json.dumps([name] + sys.argv[1:]) + "\\n")
sys.exit(1 if f"{name}:{profile}" in os.environ.get("FAKE_FAIL", "").split(",") else 0)
"""

BUILDER = "build_repo_setup_package.py"
INSPECTOR = "inspect_repo_setup_package.py"
UPLOADER = "upload_repo_setup_package.py"


@pytest.fixture
def calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Install the fake scripts; return the log of what they ran."""
    for name in (BUILDER, INSPECTOR, UPLOADER):
        (tmp_path / name).write_text(FAKE_SCRIPT)
    monkeypatch.setattr(srp, "_THIS_DIR", tmp_path)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.delenv("FAKE_FAIL", raising=False)
    return log


def _ran(log: Path) -> list[list[str]]:
    """Return each run as `[script, arg, ...]`, in order."""
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()]


def _profiles(log: Path, script: str) -> list[str]:
    return [c[c.index("--os-profile") + 1] for c in _ran(log) if c[0] == script]


def _main(command: str, tmp_path: Path, *extra: str) -> int:
    argv = [command, "--os-profiles", '["rhel8", "rhel9", "sles15"]']
    argv += ["--out-dir", str(tmp_path / "out"), *extra]
    return srp.main(argv)


def _errors(capsys: pytest.CaptureFixture[str]) -> list[str]:
    out = capsys.readouterr().out
    return [line for line in out.splitlines() if line.startswith("::error")]


def test_build_runs_builder_then_inspector_per_profile(calls, tmp_path):
    # --os-p would be read as --os-profiles if abbreviations were allowed.
    extra = ["--stream", "nightly", "--rocm-version", "10.3.0", "--os-p", "x"]
    assert _main("build", tmp_path, *extra) == 0

    ran = _ran(calls)
    assert [c[0] for c in ran] == [BUILDER, INSPECTOR] * 3
    builder, inspector = ran[0], ran[1]
    dest = str(tmp_path / "out" / "rhel8")
    assert builder[builder.index("--dest-dir") + 1] == dest
    assert builder[builder.index("--stream") + 1] == "nightly"
    assert builder[-4:] == ["--rocm-version", "10.3.0", "--os-p", "x"]
    assert inspector[inspector.index("--package-dir") + 1] == dest
    assert inspector[inspector.index("--stream") + 1] == "nightly"
    assert "--rocm-version" not in inspector


def test_build_failure_is_reported_and_the_rest_still_build(
    calls, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("FAKE_FAIL", f"{BUILDER}:rhel9")
    assert _main("build", tmp_path, "--stream", "nightly") == 1

    assert _profiles(calls, BUILDER) == ["rhel8", "rhel9", "sles15"]
    assert _profiles(calls, INSPECTOR) == ["rhel8", "sles15"]
    errors = _errors(capsys)
    assert len(errors) == 1
    assert errors[0].startswith("::error title=amd-repo-setup rhel9::build failed")


def test_a_failed_inspection_fails_the_build(calls, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_FAIL", f"{INSPECTOR}:sles15")
    assert _main("build", tmp_path, "--stream", "nightly") == 1
    errors = _errors(capsys)
    assert len(errors) == 1
    assert errors[0].startswith("::error title=amd-repo-setup sles15::build failed")


def test_upload_runs_the_uploader_per_profile_and_reports_failures(
    calls, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("FAKE_FAIL", f"{UPLOADER}:rhel8")
    assert _main("upload", tmp_path, "--run-id", "12345", "--pkg-type", "rpm") == 1

    ran = _ran(calls)
    assert _profiles(calls, UPLOADER) == ["rhel8", "rhel9", "sles15"]
    for cmd, profile in zip(ran, ("rhel8", "rhel9", "sles15")):
        assert cmd[cmd.index("--dest-dir") + 1] == str(tmp_path / "out" / profile)
        assert cmd[-4:] == ["--run-id", "12345", "--pkg-type", "rpm"]
    errors = _errors(capsys)
    assert len(errors) == 1
    assert errors[0].startswith("::error title=amd-repo-setup rhel8::upload failed")


@pytest.mark.parametrize(
    "value", ["", "not json", "[]", '"rhel8"', "[1]", '["../x"]', '["rhel8\\n"]']
)
def test_bad_os_profiles_are_rejected(calls, value):
    argv = ["build", "--os-profiles", value, "--out-dir", "o", "--stream", "x"]
    with pytest.raises(SystemExit) as e:
        srp.main(argv)
    assert e.value.code == 2
    assert _ran(calls) == []
