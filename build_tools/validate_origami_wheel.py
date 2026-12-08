#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Validate an installed SDK binding wheel on Linux and record CPU evidence."""

import argparse
from email import message_from_bytes
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import zipfile

from origami_wheel_provenance import verify_build_report
from packaging.utils import parse_wheel_filename
from packaging.tags import sys_tags


def validate(
    wheel: Path,
    source_dir: Path,
    sdk_version: str,
    report: Path,
    tests: bool,
    build_report: Path | None = None,
) -> None:
    if "LD_LIBRARY_PATH" in os.environ or "LD_PRELOAD" in os.environ:
        raise RuntimeError("Start validation with LD_LIBRARY_PATH and LD_PRELOAD unset")
    provenance = (
        verify_build_report(build_report, wheel, source_dir, sdk_version)
        if build_report is not None
        else None
    )
    with zipfile.ZipFile(wheel) as archive:
        entries = archive.namelist()
        if any(
            not (
                name.startswith("origami/") or name.split("/")[0].endswith(".dist-info")
            )
            for name in entries
        ):
            raise RuntimeError("Wheel contains files outside the binding package")
        extensions = [name for name in entries if name.endswith(".so")]
        if len(extensions) != 1 or not re.fullmatch(
            r"origami/_pyorigami\.(?:abi3|cpython-311-[a-z0-9_-]+)\.so", extensions[0]
        ):
            raise RuntimeError("Wheel must contain only the Origami Python extension")
        tags = parse_wheel_filename(wheel.name)[3]
        if not tags.intersection(sys_tags()):
            raise RuntimeError("Wheel tags are incompatible with this interpreter")
        metadata = message_from_bytes(
            archive.read(next(n for n in entries if n.endswith(".dist-info/METADATA")))
        )
        if f"rocm[libraries]=={sdk_version}" not in metadata.get_all(
            "Requires-Dist", []
        ):
            raise RuntimeError("Wheel does not pin the selected SDK")
    import origami
    import rocm_sdk

    for distribution in importlib.metadata.distributions():
        if distribution.metadata["Name"] == "rocm-origami":
            continue
        if any(str(path).startswith("origami/") for path in distribution.files or []):
            raise RuntimeError("Another distribution owns files in the Origami package")
    if importlib.metadata.version("rocm") != sdk_version:
        raise RuntimeError("Installed SDK differs from the selected SDK")
    expected = {
        path.resolve() for path in rocm_sdk.find_libraries("amdhip64", "origami")
    }
    mapped = {
        Path(line.split()[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "liborigami.so" in line or "libamdhip64.so" in line
    }
    if mapped != expected:
        raise RuntimeError(f"Loaded native libraries differ from the SDK: {mapped}")
    native = next(path for path in expected if "liborigami.so" in path.name)
    native_elf = subprocess.check_output(["readelf", "-d", str(native)], text=True)
    soname = re.search(r"\(SONAME\).*\[([^]]+)\]", native_elf)[1]
    extension_elf = subprocess.check_output(
        ["readelf", "-d", str(origami._pyorigami.__file__)], text=True
    )
    if f"Shared library: [{soname}]" not in extension_elf:
        raise RuntimeError("Extension does not link the SDK's shared Origami library")
    for paths in re.findall(r"\((?:RPATH|RUNPATH)\).*\[([^]]*)\]", extension_elf):
        if any(not path.startswith("$ORIGIN") for path in paths.split(":")):
            raise RuntimeError("Extension contains an absolute runtime library path")
    if origami.datatype_to_bits(origami.data_type_t.Float) != 32:
        raise RuntimeError("Origami CPU smoke check failed")
    revision = subprocess.run(
        ["git", "-C", str(source_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    evidence = {
        "sdk_version": sdk_version,
        "binding_version": importlib.metadata.version("rocm-origami"),
        "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "libraries_revision": (
            revision.stdout.strip() if revision.returncode == 0 else None
        ),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.node(),
        "loaded_libraries": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in expected
        },
        "cpu_tests": "pending" if tests else "skipped",
        "build_provenance": provenance,
        "test_inputs": {"path": "tests", "arguments": ["-q"]} if tests else None,
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    if tests:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(source_dir / "tests")],
            check=False,
        )
        evidence["cpu_tests"] = {"exit_code": result.returncode}
    report.write_text(json.dumps(evidence, indent=2) + "\n")
    if tests and result.returncode:
        raise subprocess.CalledProcessError(result.returncode, result.args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--sdk-version", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--build-report", type=Path)
    parser.add_argument(
        "--skip-tests", action="store_true", help="Run only CPU import checks"
    )
    args = parser.parse_args()
    validate(
        args.wheel,
        args.source_dir,
        args.sdk_version,
        args.report,
        not args.skip_tests,
        args.build_report,
    )


if __name__ == "__main__":
    main()
