"""Tests for generate_therock_manifest.py."""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

from generate_therock_manifest import (
    build_manifest_schema,
    build_partial_manifest_schema,
)
from _therock_utils.external_repo_config import parse_and_validate_external_repo_config


class ManifestSchemaTest(unittest.TestCase):
    def test_no_override_uses_committed_source_identity(self):
        repo_root = Path("unused")
        therock_commit = "a" * 40
        submodule_commit = "b" * 40
        entries = [
            {
                "name": "rocgdb",
                "path": "debug-tools/rocgdb/source",
                "url": "https://github.com/ROCm/rocgdb.git",
            }
        ]
        with (
            patch(
                "generate_therock_manifest.list_submodules_from_gitmodules_at_commit",
                return_value=entries,
            ),
            patch(
                "generate_therock_manifest.submodule_pin",
                return_value=submodule_commit,
            ) as submodule_pin,
            patch(
                "generate_therock_manifest.patches_for_submodule_by_name",
                return_value=["local.patch"],
            ),
        ):
            manifest = build_manifest_schema(repo_root, therock_commit)

        submodule_pin.assert_called_once_with(
            repo_root, therock_commit, "debug-tools/rocgdb/source"
        )
        self.assertEqual(
            manifest,
            {
                "the_rock_commit": therock_commit,
                "submodules": [
                    {
                        "submodule_name": "rocgdb",
                        "submodule_path": "debug-tools/rocgdb/source",
                        "submodule_url": "https://github.com/ROCm/rocgdb.git",
                        "pin_sha": submodule_commit,
                        "patches": ["local.patch"],
                    }
                ],
            },
        )

    def test_only_external_source_replaces_committed_identity(self):
        entries = [
            {"name": name, "path": name, "url": f"https://github.com/ROCm/{name}.git"}
            for name in ("rocm-libraries", "rocm-systems")
        ]
        default_pin = "a" * 40
        external_pin = "b" * 40
        # If we provide an external_repo_config, that data should be used in the
        # manifest instead of the original values.
        external_repo_config = {
            "repository": "ROCm/rocm-systems",
            "ref": external_pin,
            "submodule_path": "rocm-systems",
        }
        with (
            patch(
                "generate_therock_manifest.list_submodules_from_gitmodules_at_commit",
                return_value=entries,
            ),
            patch("generate_therock_manifest.submodule_pin", return_value=default_pin),
            patch(
                "generate_therock_manifest.patches_for_submodule_by_name",
                return_value=["local.patch"],
            ),
        ):
            manifest = build_manifest_schema(
                Path("unused"),
                "therock-commit",
                external_repo_config=parse_and_validate_external_repo_config(
                    json.dumps(external_repo_config)
                ),
            )

        rows = {row["submodule_name"]: row for row in manifest["submodules"]}
        self.assertEqual(rows["rocm-systems"]["pin_sha"], external_pin)
        self.assertEqual(
            rows["rocm-systems"]["submodule_url"],
            "https://github.com/ROCm/rocm-systems.git",
        )
        self.assertEqual(rows["rocm-systems"]["patches"], ["local.patch"])
        self.assertEqual(rows["rocm-libraries"]["pin_sha"], default_pin)
        self.assertEqual(
            rows["rocm-libraries"]["submodule_url"],
            "https://github.com/ROCm/rocm-libraries.git",
        )
        self.assertEqual(rows["rocm-libraries"]["patches"], ["local.patch"])

    def _build_manifest(self, config: dict, *, partial: bool) -> dict:
        entries = [
            {"name": name, "path": path, "url": f"https://github.com/ROCm/{name}.git"}
            for name, path in (
                ("rocm-libraries", "rocm-libraries"),
                ("rocm-systems", "rocm-systems"),
                ("rocgdb", "debug-tools/rocgdb/source"),
            )
        ]
        with (
            patch(
                "generate_therock_manifest.list_submodules_from_gitmodules_at_commit",
                return_value=entries,
            ),
            patch(
                "generate_therock_manifest.list_submodules_from_gitmodules_file",
                return_value=entries,
            ),
            patch("generate_therock_manifest.submodule_pin", return_value="c" * 40),
            patch(
                "generate_therock_manifest.patches_for_submodule_by_name",
                return_value=[],
            ),
        ):
            if partial:
                return build_partial_manifest_schema(
                    Path("unused"), external_repo_config=config
                )
            return build_manifest_schema(
                Path("unused"), "therock-commit", external_repo_config=config
            )

    def test_multiple_overrides_replace_only_the_selected_pins(self) -> None:
        config = {
            "repositories": [
                {"submodule_path": "rocm-libraries", "ref": "a" * 40},
                {"submodule_path": "rocm-systems", "ref": "b" * 40},
            ]
        }
        for partial in (False, True):
            with self.subTest(partial=partial):
                manifest = self._build_manifest(config, partial=partial)
                self.assertEqual(
                    {
                        row["submodule_path"]: row["pin_sha"]
                        for row in manifest["submodules"]
                    },
                    {
                        "rocm-libraries": "a" * 40,
                        "rocm-systems": "b" * 40,
                        "debug-tools/rocgdb/source": None if partial else "c" * 40,
                    },
                )

    def test_rejects_any_override_missing_from_gitmodules(self) -> None:
        config = {
            "repositories": [
                {"submodule_path": "rocm-systems", "ref": "a" * 40},
                {"submodule_path": "missing", "ref": "b" * 40},
            ]
        }
        for partial in (False, True):
            with (
                self.subTest(partial=partial),
                self.assertRaisesRegex(ValueError, "missing"),
            ):
                self._build_manifest(config, partial=partial)


if __name__ == "__main__":
    unittest.main()
