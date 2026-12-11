#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PyTorch depends on a pinned build of Triton.

This script runs after `pytorch_torch_repo.py` and checks out the proper triton
repository based on pins in the torch repo.

On Windows, uses triton-windows (https://github.com/triton-lang/triton-windows)
with the pins in the torch repo's `.github/ci_commit_pins/`.

This procedure is adapted from `pytorch/.github/scripts/build_triton_wheel.py`
"""
import argparse
import json
import platform
from pathlib import Path
import sys

import repo_management

THIS_MAIN_REPO_NAME = "triton"
THIS_DIR = Path(__file__).resolve().parent

# Platform detection
IS_WINDOWS = platform.system() == "Windows"

# Repository URLs
ROCM_TRITON_ORIGIN = "https://github.com/ROCm/triton.git"
TRITON_WINDOWS_ORIGIN = "https://github.com/triton-lang/triton-windows.git"


def get_triton_pin(torch_dir: Path) -> str:
    pin_file = torch_dir / ".ci" / "docker" / "ci_commit_pins" / "triton.txt"
    return pin_file.read_text().strip()


def get_triton_version(torch_dir: Path) -> str:
    version_file = torch_dir / ".ci" / "docker" / "triton_version.txt"
    return version_file.read_text().strip()


def get_triton_windows_pin(torch_dir: Path) -> str:
    # Upstream keeps the Windows pins outside `.ci/docker` (no CI docker image
    # uses them). See `read_triton_pin` in pytorch's
    # `.github/scripts/build_triton_wheel.py`.
    pin_file = torch_dir / ".github" / "ci_commit_pins" / "triton-windows.txt"
    return pin_file.read_text().strip()


def get_triton_windows_version(torch_dir: Path) -> str:
    version_file = (
        torch_dir / ".github" / "ci_commit_pins" / "triton_windows_version.txt"
    )
    return version_file.read_text().strip()


def do_checkout(args: argparse.Namespace):
    repo_dir: Path = args.checkout_dir
    torch_dir: Path = args.torch_dir

    build_env = {}
    checkout_pin_branch = False

    if IS_WINDOWS:
        print("Using triton-windows repository (Windows build)")

        if args.gitrepo_origin == ROCM_TRITON_ORIGIN:
            args.gitrepo_origin = TRITON_WINDOWS_ORIGIN

        args.hipify = False
    else:
        print("Using ROCm/triton repository (Linux build)")

    if args.repo_hashtag is None:
        if not torch_dir.exists():
            raise ValueError(
                f"Could not find torch dir: {torch_dir} "
                "(did you check out torch first)"
            )

        if args.release:
            # Derive the commit pin based on --release.
            if IS_WINDOWS:
                pin_version = get_triton_windows_version(torch_dir)
                branch_suffix = "-windows"
            else:
                pin_version = get_triton_version(torch_dir)
                branch_suffix = ""
            pin_major, pin_minor, *_ = pin_version.split(".")
            args.repo_hashtag = f"release/{pin_major}.{pin_minor}.x{branch_suffix}"
            print(f"Triton version pin: {pin_version} -> {args.repo_hashtag}")
        else:
            # Derive the commit pin base on ci commit.
            if IS_WINDOWS:
                args.repo_hashtag = get_triton_windows_pin(torch_dir)
                checkout_pin_branch = True
            else:
                args.repo_hashtag = get_triton_pin(torch_dir)
            # Latest triton calculates its own git hash and TRITON_WHEEL_VERSION_SUFFIX
            # goes after the "+". Older versions must supply their own "+". We just
            # leave it out entirely to avoid version errors.
            build_env["TRITON_WHEEL_VERSION_SUFFIX"] = ""
            print(f"Triton CI commit pin: {args.repo_hashtag}")

    def _do_hipify(args: argparse.Namespace):
        print("Applying local modifications...")
        with open(repo_dir / "build_env.json", "w") as f:
            json.dump(build_env, f, indent=2)

    repo_management.do_checkout(args, custom_hipify=_do_hipify)

    if checkout_pin_branch:
        # triton-windows' setup.py drops the +git<sha> version suffix when the
        # first ref containing HEAD is a release branch, e.g. a remote-tracking
        # ref left in a reused checkout by an earlier --release checkout. Local
        # branches are listed first, so a local branch keeps the suffix.
        # Upstream's build_triton_wheel.py uses the same branch name.
        repo_management.run_command(
            ["git", "checkout", "-B", "pytorch-pin"], cwd=repo_dir
        )


def main(cl_args: list[str]):
    if IS_WINDOWS:
        default_origin = TRITON_WINDOWS_ORIGIN
        default_hipify = False
    else:
        default_origin = ROCM_TRITON_ORIGIN
        default_hipify = True

    def add_common(command_parser: argparse.ArgumentParser):
        command_parser.add_argument(
            "--checkout-dir",
            type=Path,
            default=THIS_DIR / THIS_MAIN_REPO_NAME,
            help=f"Directory path where the git repo is cloned into. Default is {THIS_DIR / THIS_MAIN_REPO_NAME}",
        )
        command_parser.add_argument(
            "--repo-name",
            type=Path,
            default=THIS_MAIN_REPO_NAME,
            help="Subdirectory name in which to checkout repo",
        )
        command_parser.add_argument(
            "--repo-hashtag",
            help="Git repository ref/tag to checkout",
        )

    p = argparse.ArgumentParser("pytorch_triton_repo.py")
    sub_p = p.add_subparsers(required=True)
    checkout_p = sub_p.add_parser("checkout", help="Clone Triton locally and checkout")
    add_common(checkout_p)
    checkout_p.add_argument(
        "--torch-dir",
        type=Path,
        default=THIS_DIR / "pytorch",
        help="Directory of the torch checkout",
    )
    checkout_p.add_argument(
        "--gitrepo-origin",
        default=default_origin,
        help=f"git repository url (default: {default_origin})",
    )
    checkout_p.add_argument(
        "--release",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Build a release Triton (vs nightly pin)",
    )
    repo_management.add_checkout_options(checkout_p, default_hipify=default_hipify)
    checkout_p.set_defaults(func=do_checkout)

    args = p.parse_args(cl_args)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
