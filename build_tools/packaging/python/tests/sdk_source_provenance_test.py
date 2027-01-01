# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Reject mismatched SDK sources and substituted binding artifacts."""

import hashlib
import json
from pathlib import Path, PureWindowsPath
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdk_source_provenance import (
    sdk_manifest,
    verify_build_report,
    verify_sdk_source,
)


class SDKSourceProvenanceTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "libraries"
        self.source.mkdir()
        for args in [
            ["init", "-q"],
            [
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "fixture",
            ],
        ]:
            subprocess.run(["git", "-C", str(self.source), *args], check=True)
        self.revision = subprocess.check_output(
            ["git", "-C", str(self.source), "rev-parse", "HEAD"], text=True
        ).strip()
        self.manifest = {
            "the_rock_commit": "b" * 40,
            "submodules": [
                {
                    "submodule_path": "rocm-libraries",
                    "pin_sha": self.revision,
                    "patches": [],
                }
            ],
        }
        self.version = patch(
            "sdk_source_provenance.importlib.metadata.version", return_value="0.0.0"
        )
        self.version.start()
        self.addCleanup(self.version.stop)
        self.sdk = patch(
            "sdk_source_provenance.sdk_manifest",
            return_value=(self.manifest, "digest"),
        )
        self.sdk.start()
        self.addCleanup(self.sdk.stop)

    def test_matching_source_records_native_manifest(self):
        evidence = verify_sdk_source(self.source, "0.0.0")
        self.assertEqual(evidence["source_revision"], self.revision)
        self.assertEqual(evidence["sdk_manifest"], self.manifest)

    def test_other_sdk_submodule_can_use_the_same_verification(self):
        self.manifest["submodules"][0]["submodule_path"] = "rocm-systems"
        evidence = verify_sdk_source(self.source, "0.0.0", "rocm-systems")
        self.assertEqual(evidence["source_revision"], self.revision)
        self.assertEqual(evidence["source_submodule"], "rocm-systems")
        with self.assertRaises(RuntimeError):
            verify_sdk_source(self.source, "0.0.0")

    def test_reads_manifest_shipped_by_sdk_core(self):
        manifest = self.root / "therock_manifest.json"
        manifest.write_text(json.dumps(self.manifest))
        with patch(
            "sdk_source_provenance.importlib.metadata.distribution"
        ) as distribution:
            distribution.return_value.files = [
                Path("_rocm_sdk_core/share/therock/therock_manifest.json")
            ]
            distribution.return_value.locate_file.return_value = manifest
            recorded, digest = sdk_manifest()
        self.assertEqual(recorded, self.manifest)
        self.assertEqual(digest, hashlib.sha256(manifest.read_bytes()).hexdigest())

    def test_windows_manifest_path_is_recognized(self):
        manifest = self.root / "therock_manifest.json"
        manifest.write_text(json.dumps(self.manifest))
        self.sdk.stop()
        with patch(
            "sdk_source_provenance.importlib.metadata.distribution"
        ) as distribution:
            distribution.return_value.files = [
                PureWindowsPath("_rocm_sdk_core/share/therock/therock_manifest.json")
            ]
            distribution.return_value.locate_file.return_value = manifest
            recorded, _ = sdk_manifest()
        self.assertEqual(recorded, self.manifest)

    def test_missing_sdk_manifest_is_rejected(self):
        with patch(
            "sdk_source_provenance.importlib.metadata.distribution"
        ) as distribution:
            distribution.return_value.files = []
            with self.assertRaisesRegex(RuntimeError, "exactly one TheRock"):
                sdk_manifest()

    def test_other_sdk_version_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "requested build version"):
            verify_sdk_source(self.source, "0.0.1")

    def test_other_libraries_revision_is_rejected(self):
        self.manifest["submodules"][0]["pin_sha"] = "a" * 40
        with self.assertRaisesRegex(RuntimeError, "source revision"):
            verify_sdk_source(self.source, "0.0.0")

    def test_unverified_native_patches_are_rejected(self):
        self.manifest["submodules"][0]["patches"] = ["native.patch"]
        with self.assertRaisesRegex(RuntimeError, "unpatched source"):
            verify_sdk_source(self.source, "0.0.0")

    def test_untracked_source_is_rejected(self):
        (self.source / "binding.cpp").write_text("changed binding")
        with self.assertRaisesRegex(RuntimeError, "clean source checkout"):
            verify_sdk_source(self.source, "0.0.0")

    def test_downloaded_wheel_must_match_build(self):
        wheel = self.root / "binding.whl"
        wheel.write_bytes(b"original")
        evidence = verify_sdk_source(self.source, "0.0.0")
        evidence["wheel_sha256"] = hashlib.sha256(wheel.read_bytes()).hexdigest()
        report = self.root / "build.json"
        report.write_text(json.dumps(evidence))
        self.assertEqual(
            verify_build_report(report, wheel, self.source, "0.0.0"), evidence
        )
        wheel.write_bytes(b"substituted")
        with self.assertRaisesRegex(RuntimeError, "recorded build"):
            verify_build_report(report, wheel, self.source, "0.0.0")

    def test_validation_sdk_must_match_build_manifest(self):
        wheel = self.root / "binding.whl"
        wheel.write_bytes(b"original")
        evidence = verify_sdk_source(self.source, "0.0.0")
        evidence["wheel_sha256"] = hashlib.sha256(wheel.read_bytes()).hexdigest()
        evidence["sdk_manifest_sha256"] = "other-sdk"
        report = self.root / "build.json"
        report.write_text(json.dumps(evidence))
        with self.assertRaisesRegex(RuntimeError, "sdk_manifest_sha256"):
            verify_build_report(report, wheel, self.source, "0.0.0")
