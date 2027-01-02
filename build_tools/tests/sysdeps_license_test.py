# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Bundled sysdeps libraries must ship with their license texts.

The Python wheels and native packages take the `lib` component of the `sysdeps`
artifact, so that is the component that has to carry the licenses (issue #10555).
The libraries are read from the descriptor, so a sysdep added to it is checked
without editing this test.
"""

import tempfile
import unittest
from pathlib import Path

from _therock_utils.artifact_builder import ArtifactDescriptor, ComponentScanner

REPO_ROOT = Path(__file__).resolve().parents[2]
SYSDEPS_DIR = REPO_ROOT / "third-party" / "sysdeps"

# SQLite is in the public domain and its amalgamation has no license file.
NO_LICENSE_FILE = {"sqlite3"}


def _licensed_basedirs(descriptor: ArtifactDescriptor) -> dict[str, str]:
    """Maps library name to stage directory for each library that is shipped."""
    basedirs = {}
    for basedir in descriptor.components["lib"].basedirs:
        # third-party/sysdeps/linux/<name>/build/stage
        name = basedir.split("/")[3]
        if name not in NO_LICENSE_FILE:
            basedirs[name] = basedir
    return basedirs


class SysdepsLicenseTest(unittest.TestCase):
    def setUp(self):
        self.descriptor = ArtifactDescriptor.load_toml_file(
            SYSDEPS_DIR / "linux" / "artifact.toml", artifact_name="sysdeps"
        )
        self.basedirs = _licensed_basedirs(self.descriptor)
        self.assertGreater(len(self.basedirs), 0)

    def test_lib_component_takes_license_texts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for name, basedir in self.basedirs.items():
                license_file = (
                    root / basedir / f"lib/rocm_sysdeps/share/doc/{name}/LICENSE"
                )
                license_file.parent.mkdir(parents=True)
                license_file.write_text(name)

            scanner = ComponentScanner(root, self.descriptor)
            lib = scanner.components["lib"].basedir_contents
            missing = [
                name
                for name, basedir in self.basedirs.items()
                if f"lib/rocm_sysdeps/share/doc/{name}/LICENSE" not in lib[basedir].all
            ]

        self.assertEqual(missing, [])

    def test_recipes_install_license_texts(self):
        missing = []
        for name in self.basedirs:
            # A recipe lives in linux/, or in common/ when Windows shares it.
            recipe = SYSDEPS_DIR / "linux" / name / "CMakeLists.txt"
            if not recipe.exists():
                recipe = SYSDEPS_DIR / "common" / name / "CMakeLists.txt"
            if f"DESTINATION share/doc/{name}\n" not in recipe.read_text():
                missing.append(name)

        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
