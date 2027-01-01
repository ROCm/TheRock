# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise job handoff with the real local storage backend."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python_workflow_artifacts import download_outputs, output_location, upload_outputs
from _therock_utils.storage_backend import create_storage_backend
from _therock_utils.workflow_outputs import WorkflowOutputRoot


@pytest.mark.parametrize("python_version", [None, "3.11", "3.12", "3.15"])
def test_consumer_fetches_matching_abi_with_its_provenance(
    tmp_path, monkeypatch, python_version
):
    import origami_python_packages
    import python_workflow_artifacts

    root = WorkflowOutputRoot.for_local(run_id="123", platform="linux")
    staging = tmp_path / "bucket"
    backend = create_storage_backend(staging_dir=staging)
    for minor in ("3.11", "3.12"):
        source = tmp_path / minor
        source.mkdir()
        (source / f"binding-{minor}.whl").write_bytes(minor.encode())
        (source / "build-provenance.json").write_text(minor)
        upload_outputs(root, f"origami-build-{minor}", source, backend)

    monkeypatch.setattr(WorkflowOutputRoot, "from_workflow_run", lambda **kwargs: root)
    monkeypatch.setattr(
        python_workflow_artifacts,
        "download_outputs",
        lambda root, group, directory: download_outputs(
            root, group, directory, staging_dir=staging
        ),
    )
    destination = tmp_path / "consumer"
    argv = [
        "origami_python_packages.py",
        "fetch-wheels",
        "--run-id",
        "123",
        "--wheel-dir",
        str(destination),
    ]
    if python_version:
        argv.extend(["--python-version", python_version])
    monkeypatch.setattr(sys, "argv", argv)
    origami_python_packages.main()
    expected = (
        ("3.11", "3.12")
        if python_version is None
        else ("3.11" if python_version == "3.11" else "3.12",)
    )
    assert len(list(destination.rglob("*.whl"))) == len(expected)
    for minor in expected:
        directory = destination / minor if python_version is None else destination
        assert (directory / f"binding-{minor}.whl").read_bytes() == minor.encode()
        assert (directory / "build-provenance.json").read_text() == minor


def test_wheel_and_provenance_round_trip(tmp_path):
    source = tmp_path / "build"
    source.mkdir()
    (source / "binding.whl").write_bytes(b"wheel payload")
    (source / "build-provenance.json").write_text('{"wheel_sha256": "fixture"}')
    root = WorkflowOutputRoot.for_local(run_id="123", platform="linux")
    staging = tmp_path / "bucket"
    location = upload_outputs(
        root, "origami-build-3.12", source, create_storage_backend(staging_dir=staging)
    )
    assert "/logs/python-packages/origami-build-3.12" in location.relative_path
    destination = tmp_path / "consumer"
    download_outputs(root, "origami-build-3.12", destination, staging_dir=staging)
    assert {p.name: p.read_bytes() for p in destination.iterdir()} == {
        p.name: p.read_bytes() for p in source.iterdir()
    }
    (location.local_path(staging) / "binding.whl").write_bytes(b"substituted wheel")
    with pytest.raises(RuntimeError, match="differs from transfer manifest"):
        download_outputs(
            root, "origami-build-3.12", tmp_path / "substituted", staging_dir=staging
        )


def test_empty_failed_report_cannot_satisfy_a_consumer(tmp_path):
    root = WorkflowOutputRoot.for_local(run_id="123", platform="linux")
    staging = tmp_path / "bucket"
    backend = create_storage_backend(staging_dir=staging)
    with pytest.raises(RuntimeError, match="No job outputs"):
        upload_outputs(root, "origami-cpu-3.12", tmp_path / "missing", backend)
    upload_outputs(
        root, "origami-cpu-3.12", tmp_path / "missing", backend, allow_empty=True
    )
    with pytest.raises(RuntimeError, match="No job outputs"):
        download_outputs(
            root, "origami-cpu-3.12", tmp_path / "consumer", staging_dir=staging
        )


def test_manifest_cannot_write_outside_download_directory(tmp_path):
    root = WorkflowOutputRoot.for_local(run_id="123", platform="linux")
    staging = tmp_path / "bucket"
    location = output_location(root, "origami-cpu-3.12").local_path(staging)
    location.mkdir(parents=True)
    (location / "files.json").write_text(
        json.dumps([{"name": "../outside.json", "sha256": "invalid"}])
    )
    with pytest.raises(ValueError, match="invalid output path"):
        download_outputs(
            root, "origami-cpu-3.12", tmp_path / "consumer", staging_dir=staging
        )
    assert not (tmp_path / "outside.json").exists()
