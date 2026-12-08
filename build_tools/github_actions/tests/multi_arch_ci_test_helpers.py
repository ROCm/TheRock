# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fixtures shared by the Multi-Arch CI configuration test modules."""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
import multi_arch_ci_data as cd


def run_from_environ(
    event_name: str,
    event_payload: dict,
    *,
    commit_ref: str = "main",
    build_variant: str = "release",
    extra_env: dict[str, str] | None = None,
) -> cd.CIInputs:
    """Call CIInputs.from_environ() with a synthetic event payload.

    GitHub Actions sets GITHUB_EVENT_PATH to a JSON file containing the full
    webhook event payload. This helper writes a temporary JSON file and patches
    the environment to simulate that.

    Workflow inputs (families, labels, prebuilt config) are passed via env vars,
    matching how setup_multi_arch.yml passes them to the script.

    See: https://docs.github.com/en/actions/writing-workflows/choosing-what-your-workflow-does/store-information-in-environment-variables#default-environment-variables
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(event_payload, f)
        event_path = f.name

    try:
        env = {
            "GITHUB_RUN_ID": "12345",
            "GITHUB_EVENT_NAME": event_name,
            "GITHUB_EVENT_PATH": event_path,
            "GITHUB_REF_NAME": commit_ref,
            "BUILD_VARIANT": build_variant,
        }
        if extra_env:
            env.update(extra_env)
        with patch.dict(os.environ, env, clear=False):
            return cd.CIInputs.from_environ()
    finally:
        os.unlink(event_path)
