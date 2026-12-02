#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
Detects external repository configuration for TheRock CI workflows.

Callers select one source with top-level "repository", "submodule_path", and
"ref" fields, or multiple sources with a "repositories" list of those objects.
"submodule_path" is optional when "repository" is supplied; TheRock obtains the
path from .gitmodules. "extra_cmake_options", "projects", and "family_overrides"
apply to the build and stay alongside the source selections.

The config_json GitHub Actions output describes the selected repositories and
caller build options. Build workflows pass it as EXTERNAL_REPO_CONFIG to
fetch_sources.py and generate_therock_manifest.py so checkout and manifests use
the requested commits. Checkout paths and remotes come from TheRock's
.gitmodules; "repository" identifies a submodule and does not change its remote.

Usage:
    python build_tools/github_actions/detect_external_repo_config.py --repository <repository_name>

Examples:
    # Inspect configuration for rocm-libraries:
    python build_tools/github_actions/detect_external_repo_config.py --repository rocm-libraries

    # Configure a rocm-systems CI build with its exact tested commit:
    python build_tools/github_actions/detect_external_repo_config.py \\
        --external-repo-json '{"repository": "ROCm/rocm-systems", "ref": "0123456789abcdef0123456789abcdef01234567"}'

    # Override multiple source pins, omitting entries with empty refs:
    python build_tools/github_actions/detect_external_repo_config.py \\
        --external-repo-json '{"repositories": [{"repository": "ROCm/llvm-project", "ref": "0123456789abcdef0123456789abcdef01234567"}, {"repository": "ROCm/HIPIFY", "ref": ""}]}'

    # List supported external repositories:
    python build_tools/github_actions/detect_external_repo_config.py --list

Output (GitHub Actions format; emitted as one line):
    config_json={"repositories": [{"repository": "ROCm/rocm-systems", "ref": "0123456789abcdef0123456789abcdef01234567"}], "extra_cmake_options": "", "projects": "", "family_overrides": {}}

The --repository form leaves ref empty for inspecting configuration. CI callers
use --external-repo-json with repository/ref or a repositories list of those
objects. Both forms may be combined. Empty refs in the list are ignored;
active entries require full commit SHAs. Optional extra_cmake_options,
projects, and family_overrides fields are forwarded from that input unchanged.
"""

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _therock_utils.external_repo_config import (
    parse_external_repo,
    repository_paths,
    resolve_repository_path,
    resolve_repositories,
)
from github_actions_api import gha_set_output


def resolve_external_repo_config(raw: str) -> dict:
    """Return the source commits and build options requested by a CI caller.

    For example, {"repository": "ROCm/HIPIFY", "ref": "bbbbbbb..."} becomes
    {"repositories": [{"repository": "ROCm/HIPIFY", "ref": "bbbbbbb..."}], ...}.
    SHAs are abbreviated here; active inputs require full commit SHAs.
    The output also carries extra_cmake_options, projects, and family_overrides,
    defaulting to "", "", and {}. Consumers obtain source paths from .gitmodules.
    """
    parsed = parse_external_repo(raw)
    sources = resolve_repositories({"repositories": parsed.repositories})
    for source in sources:
        if not re.fullmatch(r"[0-9a-fA-F]{40}", source["ref"]):
            raise ValueError("External repository 'ref' must be a full commit SHA")
    options = json.loads(raw)
    return {
        "repositories": [
            {"repository": source["repository"], "ref": source["ref"]}
            for source in sources
        ],
        "extra_cmake_options": options.get("extra_cmake_options", ""),
        "projects": options.get("projects", ""),
        "family_overrides": options.get("family_overrides") or {},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Resolve external source identity and build options for TheRock CI."
    )
    parser.add_argument(
        "--external-repo-json",
        type=str,
        help="JSON object with repository/ref, a repositories list, or both.",
    )
    parser.add_argument(
        "--repository",
        help="Repository name (e.g., rocm-libraries, rocm-systems). "
        "Alternative to --external-repo-json for direct invocation.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all known repository configurations",
    )

    args = parser.parse_args(argv)

    if args.list:
        print("Known external repositories:")
        for repo_name in repository_paths():
            print(f"  - {repo_name}")
        return

    if args.external_repo_json:
        config_json = resolve_external_repo_config(args.external_repo_json)
    else:
        repository = args.repository or ""
        path = resolve_repository_path(repository)
        config_json = {
            "repository": (
                repository if "/" in repository else f"ROCm/{repository.lower()}"
            ),
            "ref": "",
            "submodule_path": path,
        }
    print(
        f"Generated config_json:\n{json.dumps(config_json, indent=2)}", file=sys.stderr
    )
    gha_set_output({"config_json": json.dumps(config_json)})


if __name__ == "__main__":
    main(sys.argv[1:])
