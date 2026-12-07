# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise the portable build entrypoint's writable helper-cache selection."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = (
    Path(__file__).resolve().parents[1] / "detail/linux_portable_build_in_container.sh"
)


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux container entrypoint")
class LinuxPortableCacheTest(unittest.TestCase):
    def run_entrypoint(self, custom_cache: bool):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tools = root / "bin"
            tools.mkdir()
            for name in ["pip", "python"]:
                stub = tools / name
                stub.write_text("#!/bin/sh\nexit 0\n")
                stub.chmod(0o755)
            cmake = tools / "cmake"
            cmake.write_text(
                f"#!{sys.executable}\n"
                "import json,os\nfrom pathlib import Path\n"
                "p=Path(os.environ['TENSILE_HELPER_CACHE_DIR'])\n"
                "Path(os.environ['CACHE_RESULT']).write_text(json.dumps({'cache': str(p), 'exists': p.is_dir()}))\n"
            )
            cmake.chmod(0o755)
            environment = os.environ.copy()
            environment.pop("TENSILE_HELPER_CACHE_DIR", None)
            environment.update(
                PATH=str(tools) + os.pathsep + environment["PATH"],
                THEROCK_OUTPUT_DIR=str(root / "output with spaces"),
                CACHE_RESULT=str(root / "result.json"),
            )
            expected = root / "output with spaces/caches/container/tensile-helper"
            if custom_cache:
                expected = root / "custom cache"
                environment["TENSILE_HELPER_CACHE_DIR"] = str(expected)
            result = subprocess.run(
                ["bash", str(SCRIPT)], env=environment, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                json.loads((root / "result.json").read_text()),
                {"cache": str(expected), "exists": True},
            )

    def test_default_cache_is_in_build_output(self):
        self.run_entrypoint(False)

    def test_explicit_cache_is_preserved(self):
        self.run_entrypoint(True)
