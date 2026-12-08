#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Install and test the exact binding artifacts that publication and promotion use."""

import argparse
from email import message_from_bytes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from github_actions.github_actions_api import gha_set_output
from github_actions.amdgpu_family_matrix import amdgpu_family_info_matrix
from packaging.utils import parse_wheel_filename
from packaging.requirements import Requirement


def wheel_metadata(wheel: Path):
    with zipfile.ZipFile(wheel) as archive:
        return message_from_bytes(
            archive.read(
                next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
            )
        )


def wheel_targets(wheel: Path) -> set[str]:
    return {
        extra.removeprefix("device-")
        for extra in wheel_metadata(wheel).get_all("Provides-Extra", [])
        if extra.startswith("device-gfx")
    }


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
        else {"3.12", "3.13", "3.14", "3.15"}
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
        {"3.11"} if "cp311-cp311" in wheel.name else {"3.12", "3.13", "3.14", "3.15"}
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


def install(
    wheel: Path, find_links: str, index_url: str, published: bool, sdk_target: str = ""
) -> None:
    targets = sorted(wheel_targets(wheel))
    if not targets:
        raise RuntimeError("SDK binding must declare device extras")
    target = sdk_target or targets[0]
    if target not in targets:
        raise RuntimeError(f"Binding does not declare device-{target}")
    index = ["--index-url", index_url] if index_url else ["--find-links", find_links]
    with tempfile.TemporaryDirectory(prefix="origami-consumer-") as tmp:
        selected = wheel
        if published:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "download",
                    *index,
                    "--no-deps",
                    "--only-binary=:all:",
                    "--dest",
                    tmp,
                    "rocm-origami==" + wheel_metadata(wheel)["Version"],
                ],
                check=True,
            )
            selected = next(Path(tmp).glob("*.whl"))
            if (
                hashlib.sha256(selected.read_bytes()).digest()
                != hashlib.sha256(wheel.read_bytes()).digest()
            ):
                raise RuntimeError(
                    "Published wheel differs from the validated artifact"
                )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                *index,
                str(selected) + f"[test,device-{target}]",
            ],
            check=True,
        )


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
    parser.add_argument(
        "command", choices=["version", "install", "upload", "gpu-matrix", "gpu-test"]
    )
    parser.add_argument("--wheel-dir", type=Path, required=True)
    parser.add_argument("--find-links", default="")
    parser.add_argument("--index-url", default="")
    parser.add_argument("--published", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--family")
    parser.add_argument("--sdk-target", default="")
    args = parser.parse_args()
    wheels = sorted(args.wheel_dir.rglob("*.whl"))
    if not wheels:
        raise RuntimeError("No binding wheels found")
    if args.command == "version":
        versions = {wheel_metadata(w)["Version"] for w in wheels}
        if len(versions) != 1:
            raise RuntimeError("Binding ABI wheels have different versions")
        gha_set_output({"binding_version": versions.pop()})
    elif args.command == "install":
        if len(wheels) != 1 or not (args.find_links or args.index_url):
            raise RuntimeError("Consumer install requires one wheel and an SDK index")
        install(
            wheels[0], args.find_links, args.index_url, args.published, args.sdk_target
        )
    elif args.command == "upload":
        with tempfile.TemporaryDirectory(prefix="origami-upload-") as tmp:
            for wheel in wheels:
                shutil.copy2(wheel, tmp)
            # Use the shared uploader CLI, including its storage credentials.
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("upload_python_packages.py")),
                    "--input-packages-dir",
                    tmp,
                    "--run-id",
                    args.run_id,
                ],
                check=True,
            )
    elif args.command == "gpu-matrix":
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
