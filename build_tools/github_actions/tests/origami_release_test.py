# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The binding release path rejects stale, incomplete and failed evidence."""

import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile
import yaml

import pytest

TOOLS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TOOLS))
from github_actions.origami_jobs import select_origami_jobs
from github_actions.origami_jobs import PYTHON_VERSIONS
from github_actions.origami_release import (
    gpu_families,
    install,
    verify_release_receipts,
    verify_promoted_binding,
)
from _therock_utils.python_package_paths import infer_structured_product


@pytest.fixture
def wheel(tmp_path):
    version = "0.1.0+rocm10.1.0rc1"
    wheel = tmp_path / f"rocm_origami-{version}-cp312-abi3-linux_x86_64.whl"
    info = f"rocm_origami-{version}.dist-info"
    files = {
        f"{info}/METADATA": f'Metadata-Version: 2.1\nName: rocm-origami\nVersion: {version}\nRequires-Python: >=3.11\nRequires-Dist: rocm[libraries]==10.1.0rc1\nProvides-Extra: device-gfx942\nRequires-Dist: rocm[device-gfx942]==10.1.0rc1; extra == "device-gfx942"\n',
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: false\nTag: cp312-abi3-linux_x86_64\n",
        "origami/_rocm_init.py": "SDK_VERSION = '10.1.0rc1'\n",
        "origami/__init__.py": '__version__ = "0.1.0"\n',
        "origami/_pyorigami.abi3.so": "fixture extension",
    }
    records = []
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, text in files.items():
            data = text.encode()
            archive.writestr(name, data)
            digest = (
                base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                .rstrip(b"=")
                .decode()
            )
            records.append(f"{name},sha256={digest},{len(data)}\n")
        archive.writestr(f"{info}/RECORD", "".join(records) + f"{info}/RECORD,,\n")
    return wheel


def reports(wheel, directory):
    directory.mkdir()
    base = {
        "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "binding_version": "0.1.0+rocm10.1.0rc1",
        "sdk_version": "10.1.0rc1",
    }
    for minor in set(PYTHON_VERSIONS) - {"3.11"}:
        (directory / f"{minor}.json").write_text(
            json.dumps(dict(base, python=minor + ".0", cpu_tests={"exit_code": 0}))
        )
    (directory / "gpu.json").write_text(
        json.dumps(
            dict(
                base,
                python="3.12.0",
                cpu_tests="skipped",
                gpu_family="gfx94X-dcgpu",
                gpu_tests={"exit_code": 0, "passed": 4},
            )
        )
    )


def test_flag_default_and_changed_component_selection(tmp_path):
    assert not select_origami_jobs(tmp_path, "nightly", None)
    (tmp_path / "BRANCH_CONFIG.json").write_text(
        json.dumps({"flags": {"ORIGAMI_PYTHON_BINDINGS": True}})
    )
    assert select_origami_jobs(tmp_path, "nightly", ["docs/foo.md"])
    assert select_origami_jobs(
        tmp_path,
        "ci",
        [],
        ["bindings/python/rocm-origami/csrc/bindings.cpp"],
        "ROCm/rocm-libraries",
    )
    assert not select_origami_jobs(
        tmp_path, "ci", [], ["projects/rocblas/foo.cpp"], "ROCm/rocm-libraries"
    )
    assert not select_origami_jobs(tmp_path, "ci", [], None, "ROCm/rocm-systems")


def test_gpu_matrix_preserves_release_bypasses():
    assert any(r["family"] == "gfx94X-dcgpu" for r in gpu_families({"gfx942"}))
    assert (
        next(
            r
            for r in gpu_families({"gfx90a", "gfx942"})
            if r["family"] == "gfx94X-dcgpu"
        )["sdk_target"]
        == "gfx942"
    )
    assert gpu_families({"gfx1100"}) == []


def test_install_uses_requested_device_extra(wheel, monkeypatch):
    import origami_python_packages as release

    monkeypatch.setattr(release, "wheel_targets", lambda _: {"gfx90a", "gfx942"})
    commands = []
    monkeypatch.setattr(
        release.subprocess, "run", lambda cmd, **kwargs: commands.append(cmd)
    )
    install(wheel, "https://example.com/sdk", "", False, "gfx942")
    assert commands[0][-1].endswith("[test,device-gfx942]")
    with pytest.raises(RuntimeError, match="does not declare"):
        install(wheel, "https://example.com/sdk", "", False, "gfx950")


def test_external_flag_override_matches_native_cmake(tmp_path):
    config = json.dumps(
        {
            "repository": "ROCm/rocm-libraries",
            "extra_cmake_options": "-D THEROCK_FLAG_ORIGAMI_PYTHON_BINDINGS:BOOL=ON",
        }
    )
    assert select_origami_jobs(
        tmp_path, "ci", [], ["shared/origami/src/origami.cpp"], config
    )
    assert not select_origami_jobs(
        tmp_path, "ci", [], ["projects/rocblas/src/rocblas.cpp"], config
    )


def test_workflow_orders_sdk_binding_publication_and_gpu_validation(monkeypatch):
    workflows = TOOLS.parent / ".github/workflows"
    build = yaml.safe_load(
        (workflows / "build_python_origami_packages.yml").read_text()
    )["jobs"]
    import origami_python_packages as origami_release

    outputs = {}
    monkeypatch.setattr(sys, "argv", ["origami_release.py", "python-matrix"])
    monkeypatch.setattr(origami_release, "gha_set_output", outputs.update)
    origami_release.main()
    assert json.loads(outputs["test_matrix"])["python-version"] == list(PYTHON_VERSIONS)
    assert json.loads(outputs["build_matrix"])["python-version"] == ["3.11", "3.12"]
    assert "needs.setup.outputs.test_matrix" in build["validate"]["strategy"]["matrix"]
    assert "needs.setup.outputs.build_matrix" in build["build"]["strategy"]["matrix"]
    assert set(build["validate"]["needs"]) == {"setup", "build"}
    assert build["setup"]["runs-on"] == "ubuntu-26.04"
    for name in ("build", "validate", "upload"):
        assert build[name]["runs-on"] == (
            "${{ github.repository_owner == 'ROCm' && inputs.build_runs_on || 'ubuntu-26.04' }}"
        )
    assert not any(
        "actions/upload-artifact" in step.get("uses", "")
        or "actions/download-artifact" in step.get("uses", "")
        for job in build.values()
        for step in job["steps"]
    )
    assert "validate" in build["upload"]["needs"]
    release = yaml.safe_load((workflows / "multi_arch_release_linux.yml").read_text())[
        "jobs"
    ]
    assert release["build_origami"]["needs"] == ["build_python_packages"]
    assert "build_origami" in release["publish_to_release_buckets"]["needs"]
    assert "publish_to_release_buckets" in release["test_origami_gpu"]["needs"]
    assert "release_pytorch_for_origami" in release["test_origami_gpu"]["needs"]
    torch = release["release_pytorch_for_origami"]
    assert torch["uses"].endswith("multi_arch_release_linux_pytorch_wheels.yml")
    assert torch["with"]["python_version"] == ""
    assert "publish_to_release_buckets" in torch["needs"]
    assert "build_origami != true" in release["trigger_release_pytorch_wheels"]["if"]


@pytest.mark.parametrize(
    "invalid",
    ["missing-python", "failed-gpu", "skipped-gpu", "wrong-sdk", "wrong-wheel"],
)
def test_invalid_reports_prevent_stable_promotion(wheel, tmp_path, invalid):
    directory = tmp_path / "reports"
    reports(wheel, directory)
    if invalid == "missing-python":
        (directory / "3.15.json").unlink()
    elif invalid in {"failed-gpu", "skipped-gpu"}:
        path = directory / "gpu.json"
        data = json.loads(path.read_text())
        data["gpu_tests"] = {
            "exit_code": 1 if invalid == "failed-gpu" else 0,
            "passed": 0,
        }
        path.write_text(json.dumps(data))
    elif invalid == "wrong-sdk":
        for path in directory.glob("*.json"):
            data = json.loads(path.read_text())
            data["sdk_version"] = "10.2.0"
            path.write_text(json.dumps(data))
    else:
        with wheel.open("ab") as f:
            f.write(b"changed")
    with pytest.raises(RuntimeError, match="Missing passing"):
        verify_release_receipts(wheel, directory)


def test_real_binding_promotion_rewrites_extras_and_initializer(wheel, tmp_path):
    sys.path.insert(0, str(TOOLS / "packaging"))
    from download_python_packages import categorize_package

    assert categorize_package(wheel.name) == "promote"
    spec = importlib.util.spec_from_file_location(
        "promote_origami_test", TOOLS / "packaging/promote_packages.py"
    )
    promotion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(promotion)
    directory = tmp_path / "reports"
    reports(wheel, directory)
    with pytest.raises(RuntimeError, match="requires CPU and GPU"):
        promotion.promote_wheel(wheel, "rc")
    assert promotion.promote_wheel(wheel, "rc", binding_validation_dir=directory)
    promoted = tmp_path / wheel.name.replace("rc1", "")
    record = verify_promoted_binding(promoted)
    assert record["validated_sha256"] == hashlib.sha256(wheel.read_bytes()).hexdigest()
    with zipfile.ZipFile(promoted) as archive:
        metadata = archive.read(
            next(n for n in archive.namelist() if n.endswith("/METADATA"))
        ).decode()
        assert "rocm[libraries]~=10.1.0" in metadata
        assert "rocm[device-gfx942]~=10.1.0" in metadata
        assert (
            "SDK_VERSION = '10.1.*'" in archive.read("origami/_rocm_init.py").decode()
        )
    assert infer_structured_product(promoted.name) == "core"
    with promoted.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(RuntimeError, match="differs from its promotion record"):
        verify_promoted_binding(promoted)


@pytest.mark.parametrize(
    "case,exit_code,passed",
    [
        ("<testcase name='passed'/>", 0, 1),
        ("<testcase name='skipped'><skipped/></testcase>", 0, 0),
        ("<testcase name='failed'><failure/></testcase>", 1, 0),
    ],
)
def test_gpu_receipt_records_run_and_requires_passing_tests(
    wheel, tmp_path, monkeypatch, case, exit_code, passed
):
    # Exercise report generation on a CPU host; device access and the external
    # test command supply controlled inputs to the real receipt writer.
    from github_actions import origami_release
    import validate_origami_wheel

    report = tmp_path / "gpu.json"
    build_report = tmp_path / "build.json"
    build_report.write_text(json.dumps({"sdk_version": "10.1.0rc1"}))
    family = gpu_families({"gfx942"})[0]["family"]

    def validate(wheel, source, sdk_version, path, cpu_tests, provenance):
        assert not cpu_tests
        assert provenance == build_report
        path.write_text(json.dumps({"sdk_version": sdk_version}))

    def run(command, *, check):
        assert not check
        assert "integration" in command
        report.with_suffix(".xml").write_text(f"<testsuite>{case}</testsuite>")
        return SimpleNamespace(returncode=exit_code)

    monkeypatch.setattr(validate_origami_wheel, "validate", validate)
    monkeypatch.setattr(origami_release.subprocess, "run", run)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            version=SimpleNamespace(hip="fixture"),
            cuda=SimpleNamespace(
                is_available=lambda: True,
                get_device_properties=lambda index: SimpleNamespace(
                    gcnArchName="gfx942:sramecc+:xnack-", name="fixture GPU"
                ),
            ),
        ),
    )
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    if passed:
        origami_release.gpu_test(wheel, tmp_path, report, family, build_report)
    else:
        with pytest.raises(RuntimeError, match="failed or ran no passing tests"):
            origami_release.gpu_test(wheel, tmp_path, report, family, build_report)
    evidence = json.loads(report.read_text())
    assert evidence["run_id"] == "123"
    assert evidence["gpu_family"] == family
    assert evidence["gpu_target"] == "gfx942"
    assert evidence["gpu_tests"] == {"exit_code": exit_code, "passed": passed}
