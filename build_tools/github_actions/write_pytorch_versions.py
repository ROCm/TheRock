# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Writes torch_version, torchaudio_version, torchvision_version, triton_version, and apex_version to GITHUB_OUTPUT.

Fails if any wheels that were expected for the platform were not set.

Currently,
* Windows expects torch, torchaudio, and torchvision
* Linux expects torch, torchaudio, torchvision, triton, and apex

A build variant that does not build every companion names the ones to skip with
--skip-wheels. --torch-only skips all four.
"""

import argparse
from collections.abc import Collection
import os
import glob
import platform
from github_actions_api import *


def _log(*args, **kwargs):
    print(*args, **kwargs)
    sys.stdout.flush()


def parse_version_from_wheel(wheel_path: Path) -> str:
    return wheel_path.split("-")[1]


def get_wheel_version(package_dist_dir: Path, wheel_name: str) -> str | None:
    _log(f"Looking for '{wheel_name} in '{package_dist_dir}'")
    wheel_glob_pattern = f"{wheel_name}-*.whl"
    wheel_paths = glob.glob(wheel_glob_pattern, root_dir=package_dist_dir)

    if len(wheel_paths) == 0:
        _log(
            f"  WARNING: Found no '{wheel_name}' wheels matching '{wheel_glob_pattern}'"
        )
        return None
    elif len(wheel_paths) != 1:
        _log(
            f"  WARNING: Found multiple '{wheel_name}' wheels matching '{wheel_glob_pattern}', using the first from {wheel_paths}"
        )
    wheel_path = wheel_paths[0]
    _log(f"  Found wheel at '{wheel_path}'")
    wheel_version = parse_version_from_wheel(wheel_path)
    _log(f"  Parsed version '{wheel_version}'")
    return wheel_version


COMPANION_WHEELS = ("torchaudio", "torchvision", "triton", "apex")


def get_all_wheel_versions(
    package_dist_dir: Path,
    os: str = platform.system(),
    torch_only: bool = False,
    skip_wheels: Collection[str] = (),
) -> Mapping[str, str | Path]:
    _log(f"Looking for wheels in '{package_dist_dir}'")
    all_files = list(package_dist_dir.glob("*"))
    _log("Found files in that directory:")
    for file in all_files:
        _log(f"  {file}")

    _log("")
    all_versions = {}
    torch_version = get_wheel_version(package_dist_dir, "torch")
    torchaudio_version = get_wheel_version(package_dist_dir, "torchaudio")
    torchvision_version = get_wheel_version(package_dist_dir, "torchvision")
    triton_version = get_wheel_version(package_dist_dir, "triton")
    apex_version = get_wheel_version(package_dist_dir, "apex")
    _log("")

    if torch_version:
        all_versions = all_versions | {"torch_version": torch_version}
    else:
        raise FileNotFoundError("Did not find torch wheel")

    skipped = set(COMPANION_WHEELS) if torch_only else set(skip_wheels)
    unknown = skipped - set(COMPANION_WHEELS)
    if unknown:
        raise ValueError(f"Unknown companion wheels to skip: {sorted(unknown)}")

    if "torchaudio" in skipped:
        _log("Skipping torchaudio (not built by this build variant)")
    elif torchaudio_version:
        all_versions = all_versions | {"torchaudio_version": torchaudio_version}
    else:
        raise FileNotFoundError("Did not find torchaudio wheel")

    if "torchvision" in skipped:
        _log("Skipping torchvision (not built by this build variant)")
    elif torchvision_version:
        all_versions = all_versions | {"torchvision_version": torchvision_version}
    else:
        raise FileNotFoundError("Did not find torchvision wheel")

    if "triton" in skipped:
        _log("Skipping triton (not built by this build variant)")
    elif triton_version:
        all_versions = all_versions | {"triton_version": triton_version}
    elif os.lower() == "windows":
        _log("Did not find triton (that's okay, is not currently built on Windows)")
    else:
        raise FileNotFoundError("Did not find triton wheel")

    if "apex" in skipped:
        _log("Skipping apex (not built by this build variant)")
    elif apex_version:
        all_versions = all_versions | {"apex_version": apex_version}
    elif os.lower() == "windows":
        _log("Did not find apex (that's okay, is not currently built on Windows)")
    else:
        raise FileNotFoundError("Did not find apex wheel")

    return all_versions


def main(argv: list[str]):
    env_dist_dir = os.getenv("PACKAGE_DIST_DIR")
    p = argparse.ArgumentParser(prog="write_pytorch_versions.py")
    p.add_argument(
        "--dist-dir",
        type=Path,
        default=Path(env_dist_dir if not env_dist_dir == None else "<no-valid-dir>"),
        help="Path where wheels are located",
    )
    p.add_argument(
        "--torch-only",
        action="store_true",
        default=False,
        help="Require only the torch wheel. Same as --skip-wheels with every "
        "companion.",
    )
    p.add_argument(
        "--skip-wheels",
        nargs="+",
        choices=COMPANION_WHEELS,
        default=[],
        help="Companion wheels this build variant does not produce. Used by "
        "ASAN builds, which build only some companions.",
    )

    args = p.parse_args(argv)
    if args.dist_dir == Path("<no-valid-dir>"):
        print(
            f"""[ERROR] No path given where to find the wheels!
        Either set environment variable 'PACKAGE_DIST_DIR' or run the command with --dist-dir=<path-to-wheels>""",
            file=sys.stderr,
        )
        sys.exit(1)

    if not args.dist_dir.exists():
        raise FileNotFoundError(f"Dist dir '{args.dist_dir}' does not exist")
    all_versions = get_all_wheel_versions(
        args.dist_dir, torch_only=args.torch_only, skip_wheels=args.skip_wheels
    )
    _log("")
    gha_set_output(all_versions)


if __name__ == "__main__":
    main(sys.argv[1:])
