#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Install and test the exact binding artifacts that publication and promotion use."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging/python"))
from github_actions.github_actions_api import gha_set_output
from github_actions.origami_jobs import PYTHON_VERSIONS
from github_actions.amdgpu_family_matrix import amdgpu_family_info_matrix
from packaging.utils import parse_wheel_filename
from packaging.requirements import Requirement


from origami_python_packages import install, wheel_metadata, wheel_targets


def gpu_families(targets: set[str]) -> list[dict]:
    return [
        {
            "family": info["family"],
            "test_runs_on": info["test-runs-on"],
            "sdk_target": sorted(targets.intersection(info["fetch-gfx-targets"]))[0],
        }
        for config in amdgpu_family_info_matrix.values()
        if (info := config.get("linux"))
        and not info.get("bypass_tests_for_releases", False)
        and info.get("test-runs-on")
        and targets.intersection(info["fetch-gfx-targets"])
    ]


def verify_release_receipts(wheel: Path, report_dir: Path | None) -> list[dict]:
    if report_dir is None:
        raise RuntimeError(
            "Stable binding promotion requires CPU and GPU validation reports"
        )
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    reports = [json.loads(p.read_text()) for p in report_dir.rglob("*.json")]
    reports = [r for r in reports if r.get("wheel_sha256") == digest]
    version = wheel_metadata(wheel)["Version"]
    sdk_requirement = next(
        Requirement(r)
        for r in wheel_metadata(wheel).get_all("Requires-Dist", [])
        if Requirement(r).name == "rocm" and "libraries" in Requirement(r).extras
    )
    sdk_version = next(
        s.version for s in sdk_requirement.specifier if s.operator == "=="
    )
    reports = [
        r
        for r in reports
        if r.get("binding_version") == version and r.get("sdk_version") == sdk_version
    ]
    required_python = (
        {"3.11"}
        if any(t.interpreter == "cp311" for t in parse_wheel_filename(wheel.name)[3])
        else set(PYTHON_VERSIONS) - {"3.11"}
    )
    passed_python = {
        ".".join(r.get("python", "").split()[0].split(".")[:2])
        for r in reports
        if r.get("python")
        and isinstance(r.get("cpu_tests"), dict)
        and r["cpu_tests"].get("exit_code") == 0
    }
    if not required_python.issubset(passed_python):
        raise RuntimeError(
            f"Missing passing CPU reports: {required_python - passed_python}"
        )
    required_families = {r["family"] for r in gpu_families(wheel_targets(wheel))}
    passed_families = {
        r.get("gpu_family")
        for r in reports
        if r.get("gpu_tests", {}).get("exit_code") == 0
        and r["gpu_tests"].get("passed", 0) > 0
    }
    if not required_families.issubset(passed_families):
        raise RuntimeError(
            f"Missing passing GPU reports: {required_families - passed_families}"
        )
    return reports


def verify_promoted_binding(wheel: Path) -> dict:
    record = json.loads(wheel.with_suffix(".promotion.json").read_text())
    if record.get("promoted_sha256") != hashlib.sha256(wheel.read_bytes()).hexdigest():
        raise RuntimeError("Promoted binding differs from its promotion record")
    source_digest = record["validated_sha256"]
    source_reports = record["validation_reports"]
    required_python = (
        {"3.11"} if "cp311-cp311" in wheel.name else set(PYTHON_VERSIONS) - {"3.11"}
    )
    passed_python = {
        ".".join(r["python"].split()[0].split(".")[:2])
        for r in source_reports
        if r.get("wheel_sha256") == source_digest
        and isinstance(r.get("cpu_tests"), dict)
        and r["cpu_tests"].get("exit_code") == 0
    }
    required_families = {r["family"] for r in gpu_families(wheel_targets(wheel))}
    passed_families = {
        r.get("gpu_family")
        for r in source_reports
        if r.get("wheel_sha256") == source_digest
        and r.get("gpu_tests", {}).get("exit_code") == 0
        and r["gpu_tests"].get("passed", 0) > 0
    }
    if not required_python.issubset(passed_python) or not required_families.issubset(
        passed_families
    ):
        raise RuntimeError("Promoted binding has incomplete validation evidence")
    return record


def gpu_test(
    wheel: Path, source: Path, report: Path, family: str, build_report: Path
) -> None:
    from validate_origami_wheel import validate

    sdk_version = json.loads(build_report.read_text())["sdk_version"]
    validate(wheel, source, sdk_version, report, False, build_report)
    import torch

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("GPU validation requires a usable ROCm PyTorch device")
    info = next(
        c["linux"]
        for c in amdgpu_family_info_matrix.values()
        if c.get("linux", {}).get("family") == family
    )
    device = torch.cuda.get_device_properties(0)
    target = device.gcnArchName.split(":")[0]
    if target not in info["fetch-gfx-targets"]:
        raise RuntimeError("Runner GPU does not match the requested release family")
    xml = report.with_suffix(".xml")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-m",
            "integration",
            "--junitxml=" + str(xml),
            str(source / "tests"),
        ],
        check=False,
    )
    cases = ET.parse(xml).findall(".//testcase")
    passed = sum(
        c.find("skipped") is None
        and c.find("failure") is None
        and c.find("error") is None
        for c in cases
    )
    evidence = json.loads(report.read_text())
    evidence.update(
        gpu_family=family,
        gpu_target=target,
        gpu_name=device.name,
        run_id=os.environ.get("GITHUB_RUN_ID"),
        gpu_tests={"exit_code": result.returncode, "passed": passed},
        gpu_test_inputs={"path": "tests", "arguments": ["-q", "-m", "integration"]},
    )
    report.write_text(json.dumps(evidence, indent=2) + "\n")
    if result.returncode or not passed:
        raise RuntimeError("GPU tests failed or ran no passing tests")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["gpu-matrix", "gpu-test"])
    parser.add_argument("--wheel-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--family")
    args = parser.parse_args()
    wheels = sorted(args.wheel_dir.rglob("*.whl"))
    if not wheels:
        raise RuntimeError("No binding wheels found")
    if args.command == "gpu-matrix":
        matrix = []
        for wheel in wheels:
            minor = (
                "3.11"
                if any(
                    t.interpreter == "cp311"
                    for t in parse_wheel_filename(wheel.name)[3]
                )
                else "3.12"
            )
            matrix.extend(
                dict(row, python_version=minor)
                for row in gpu_families(wheel_targets(wheel))
            )
        gha_set_output(
            {
                "matrix": json.dumps({"include": matrix}),
                "has_tests": str(bool(matrix)).lower(),
            }
        )
    else:
        if len(wheels) != 1:
            raise RuntimeError("GPU test requires one ABI wheel")
        gpu_test(
            wheels[0],
            args.source_dir,
            args.report,
            args.family,
            wheels[0].parent / "build-provenance.json",
        )


if __name__ == "__main__":
    main()
