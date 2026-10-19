# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Build the standalone rocjitsu Python project against installed Linux SDK wheels."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from packaging.version import Version


def systems_revision(manifest):
    """Require a reproducible checkout of the component used for the SDK."""
    for repo in manifest["submodules"]:
        if repo["submodule_path"] == "rocm-systems":
            sha = repo["pin_sha"]
            if sha and re.fullmatch("[0-9a-f]{40}", sha) and not repo["patches"]:
                return sha
    raise ValueError("The rocjitsu pilot requires an unpatched rocm-systems SHA")


def configure_project(project, version):
    if project["name"] != "rocjitsu":
        raise ValueError("Expected the standalone rocjitsu Python project")
    # An SDK development version may itself carry a local git revision.
    label = version.replace("+", ".")
    project["version"] = str(Version(f"{project['version']}+rocm{label}"))
    project["dependencies"].append(f"rocm[libraries]=={version}")


def build(source: Path, dest: Path, sdk_version: str):
    import tomli_w
    import rocm_sdk
    from rocm_sdk_libraries import _dist_info as runtime

    if sdk_version != rocm_sdk.__version__ or sdk_version != runtime.__version__:
        raise ValueError(f"Install rocm and rocm-sdk-libraries for {sdk_version}")
    native = runtime.THIS_PACKAGE_ENTRY.get_py_package()
    if not native or not (Path(native.origin).parent / "bin/rocjitsu").is_file():
        raise ValueError("Rebuild rocm-sdk-libraries with --rocjitsu-runtime")

    # Leave the source project usable with a system ROCm installation.
    with tempfile.TemporaryDirectory() as tmp:
        work = shutil.copytree(
            source,
            Path(tmp) / "project",
            ignore=shutil.ignore_patterns(
                "build", "dist", "*.egg-info", "__pycache__", ".venv"
            ),
        )
        metadata = work / "pyproject.toml"
        config = tomllib.loads(metadata.read_text())
        configure_project(config["project"], sdk_version)
        metadata.write_text(tomli_w.dumps(config))

        # The launcher uses THIS_PACKAGE_ENTRY to find the suffixed platform
        # directory. Only the worker should load rocjitsu's interception library.
        package = work / "rocjitsu"
        (package / "_dist_info.py").write_text(
            "from rocm_sdk_libraries._dist_info import THIS_PACKAGE_ENTRY\n"
        )
        (package / "_rocm_init.py").write_text(
            "import rocm_sdk\n"
            "import rocm_sdk_libraries\n"
            f"version = {sdk_version!r}\n"
            "rocm_sdk.initialize_process(check_version=version, "
            "fail_on_version_mismatch=True, env_override=False)\n"
            "if rocm_sdk_libraries.__version__ != version:\n"
            "    raise RuntimeError(f'rocjitsu requires rocm-sdk-libraries=={version}')\n"
        )
        with (package / "__init__.py").open("a") as init:
            init.write("\nfrom . import _rocm_init\n")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "build",
                "--wheel",
                "--no-isolation",
                "--outdir",
                str(dest.resolve()),
            ],
            cwd=work,
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir", required=True, type=Path, help="Python project directory"
    )
    parser.add_argument("--dest-dir", required=True, type=Path)
    args = parser.parse_args()
    version = os.getenv("ROCM_SDK_VERSION")
    if not version:
        parser.error("Set ROCM_SDK_VERSION to the output of rocm-sdk version")
    build(args.source_dir, args.dest_dir, version)
