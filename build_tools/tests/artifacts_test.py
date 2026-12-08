# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from pathlib import Path
import os
import platform
import tempfile
import textwrap
import unittest
import sys

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

from _therock_utils.artifacts import (
    ArtifactCatalog,
    ArtifactName,
    prebuilt_marker_relpath,
)
import _therock_utils.artifact_builder as builder


class TmpDirTestCase(unittest.TestCase):
    def setUp(self):
        override_temp = os.getenv("TEST_TMPDIR")
        if override_temp is not None:
            self.temp_context = None
            self.temp_dir = Path(override_temp)
            self.temp_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.temp_context = tempfile.TemporaryDirectory()
            self.temp_dir = Path(self.temp_context.name)

    def tearDown(self):
        if self.temp_context:
            self.temp_context.cleanup()

    def write_indented(self, relpath: Path, contents: str):
        contents = textwrap.dedent(contents)
        p = self.temp_dir / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(contents)

    def touch(self, relpath: Path):
        p = self.temp_dir / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()


class ArtifactCatalogValidationTest(TmpDirTestCase):
    def setUp(self):
        super().setUp()
        self.artifacts = self.temp_dir / "artifacts"
        self.sources = []
        for target in ("gfx1100", "gfx1101"):
            root = self.artifacts / f"blas_lib_{target}"
            stage = root / "stage"
            stage.mkdir(parents=True)
            (root / "artifact_manifest.txt").write_text("stage\n")
            (stage / "data").write_text("identical")
            self.sources.append(stage)

    def test_identical_files_are_deduplicated(self):
        matches = ArtifactCatalog(self.artifacts).validated_matches()
        self.assertEqual(list(matches), ["data"])

    def test_conflicting_contents_are_rejected(self):
        (self.sources[1] / "data").write_text("different")
        with self.assertRaisesRegex(ValueError, "Conflicting device path data"):
            ArtifactCatalog(self.artifacts).validated_matches()

    def test_file_directory_overlap_is_rejected(self):
        (self.sources[1] / "data").unlink()
        (self.sources[1] / "data").mkdir()
        with self.assertRaisesRegex(ValueError, "Conflicting device path data"):
            ArtifactCatalog(self.artifacts).validated_matches()

    def test_file_symlink_overlap_is_rejected(self):
        (self.sources[0] / "link").symlink_to("data")
        (self.sources[1] / "link").write_text("identical")
        with self.assertRaisesRegex(ValueError, "Conflicting device path link"):
            ArtifactCatalog(self.artifacts).validated_matches()

    def test_identical_symlinks_are_accepted(self):
        for source in self.sources:
            (source / "link").symlink_to("data")
        self.assertIn("link", ArtifactCatalog(self.artifacts).validated_matches())


class ArtifactNameTest(TmpDirTestCase):
    def testFromPath(self):
        p1 = Path(self.temp_dir / "dir" / "name_component_generic")
        p1.mkdir(parents=True, exist_ok=True)
        p2 = Path(self.temp_dir / "other" / "name_component_generic.tar.xz")
        p2.parent.mkdir(parents=True, exist_ok=True)
        p2.touch()

        an1 = ArtifactName.from_path(p1)
        an2 = ArtifactName.from_path(p2)
        self.assertEqual(an1.name, "name")
        self.assertEqual(an1.component, "component")
        self.assertEqual(an2.target_family, "generic")
        self.assertEqual(an1, an2)
        self.assertEqual(hash(an1), hash(an2))

    def testFromFilename(self):
        f1 = "name_component_generic.tar.xz"
        an1 = ArtifactName.from_filename(f1)
        self.assertEqual(an1.name, "name")
        self.assertEqual(an1.component, "component")
        self.assertEqual(an1.target_family, "generic")

        f_invalid1 = "invalid_name.zip"
        an_invalid1 = ArtifactName.from_filename(f_invalid1)
        self.assertIsNone(an_invalid1)

        # Component names containing one underscore could be misinterpretted
        # as [name]_[component]_[target family]_suffix with each group shifted
        # over one. See https://github.com/ROCm/TheRock/issues/935.
        f_invalid2 = "underscore_name_component_generic.tar.xz"
        an_invalid2 = ArtifactName.from_filename(f_invalid2)
        self.assertIsNone(an_invalid2)


class ArtifactDescriptorTomlValidationTest(TmpDirTestCase):
    def testTopLevel(self):
        self.write_indented(
            "descriptor.toml",
            r"""
        foobar = 1
        """,
        )
        with self.assertRaisesRegex(ValueError, "illegal key: 'foobar'"):
            builder.ArtifactDescriptor.load_toml_file(
                self.temp_dir / "descriptor.toml", artifact_name="test"
            )

    def testComponentExtendsDefault(self):
        self.write_indented(
            "descriptor.toml",
            r"""
        [components.run]
        """,
        )
        d = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        self.assertListEqual(d.components["run"].extends, ["lib"])

    def testComponentExtends(self):
        self.write_indented(
            "descriptor.toml",
            r"""
        [components.lib]
        extends = ["extras"]
        """,
        )
        d = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        self.assertListEqual(d.components["lib"].extends, ["extras"])

    def testComponentExtendsStr(self):
        self.write_indented(
            "descriptor.toml",
            r"""
        [components.lib]
        extends = "extras"
        """,
        )
        d = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        self.assertListEqual(d.components["lib"].extends, ["extras"])

    def testBasedirUnrecognized(self):
        self.write_indented(
            "descriptor.toml",
            r"""
        [components.lib."stage/somedir"]
        foobar = 1
        """,
        )
        with self.assertRaisesRegex(ValueError, "illegal key: 'foobar'"):
            builder.ArtifactDescriptor.load_toml_file(
                self.temp_dir / "descriptor.toml", artifact_name="test"
            )

    def testBasedirDefaults(self):
        self.write_indented(
            "descriptor.toml",
            r"""
        [components.lib."stage/somedir"]
        """,
        )
        d = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        bd = d.components["lib"].basedirs["stage/somedir"]
        # Includes should have lib defaults only
        self.assertEqual(
            [pattern.glob for pattern in bd.predicate.includes],
            builder.ComponentDefaults.ALL["lib"].includes,
        )
        self.assertEqual(
            [pattern.glob for pattern in bd.predicate.excludes],
            builder.ComponentDefaults.ALL["lib"].excludes
            + [builder.DEBUG_INFO_RESERVED_PATTERN],
        )
        # Kpack patterns should be in force_includes
        self.assertEqual(
            [pattern.glob for pattern in bd.predicate.force_includes],
            [".kpack/test_lib.kpm", ".kpack/test_lib_*.kpack"],
        )
        self.assertFalse(bd.optional)

    def testBasedirPlatformOptional(self):
        self.write_indented(
            "descriptor.toml",
            rf"""
        [components.lib."stage/somedir"]
        optional = "{platform.system().upper()}"
        """,
        )
        d = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        bd = d.components["lib"].basedirs["stage/somedir"]
        self.assertTrue(bd.optional)

    def testBasedirPlatformNotOptional(self):
        self.write_indented(
            "descriptor.toml",
            rf"""
        [components.lib."stage/somedir"]
        optional = "not{platform.system().upper()}"
        """,
        )
        d = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        bd = d.components["lib"].basedirs["stage/somedir"]
        self.assertFalse(bd.optional)

    def testBasedirNoDefaults(self):
        self.write_indented(
            "descriptor.toml",
            r"""
        [components.lib."stage/somedir"]
        default_patterns = false
        """,
        )
        d = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        bd = d.components["lib"].basedirs["stage/somedir"]
        # With default_patterns=false, includes should be empty
        self.assertEqual(
            [pattern.glob for pattern in bd.predicate.includes],
            [],
        )
        # The split debug info reservation is applied regardless of
        # default_patterns, so that a catch-all cannot starve 'dbg'.
        self.assertEqual(
            [pattern.glob for pattern in bd.predicate.excludes],
            [builder.DEBUG_INFO_RESERVED_PATTERN],
        )
        # Kpack patterns should still be in force_includes
        self.assertEqual(
            [pattern.glob for pattern in bd.predicate.force_includes],
            [".kpack/test_lib.kpm", ".kpack/test_lib_*.kpack"],
        )

    def testBasedirExplicitLists(self):
        self.write_indented(
            "descriptor.toml",
            r"""
        [components.lib."stage/somedir"]
        include = ["**/abc"]
        exclude = ["**/def"]
        force_include = ["**/xyz"]
        optional = true
        """,
        )
        d = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        bd = d.components["lib"].basedirs["stage/somedir"]
        lib_defaults = builder.ComponentDefaults.ALL["lib"]
        self.assertEqual(
            [pattern.glob for pattern in bd.predicate.includes],
            ["**/abc"] + lib_defaults.includes,
        )
        # The split debug info tree is reserved for 'dbg' on every other
        # component, so it is always appended to the excludes.
        self.assertEqual(
            [pattern.glob for pattern in bd.predicate.excludes],
            ["**/def"] + lib_defaults.excludes + [builder.DEBUG_INFO_RESERVED_PATTERN],
        )
        # Kpack patterns added to force_includes along with explicit ones
        self.assertEqual(
            [pattern.glob for pattern in bd.predicate.force_includes],
            ["**/xyz", ".kpack/test_lib.kpm", ".kpack/test_lib_*.kpack"],
        )
        self.assertTrue(bd.optional)

    def testBasedirExplicitStrs(self):
        self.write_indented(
            "descriptor.toml",
            r"""
        [components.lib."stage/somedir"]
        include = "**/abc"
        exclude = "**/def"
        force_include = "**/xyz"
        """,
        )
        d = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        bd = d.components["lib"].basedirs["stage/somedir"]
        lib_defaults = builder.ComponentDefaults.ALL["lib"]
        self.assertEqual(
            [pattern.glob for pattern in bd.predicate.includes],
            ["**/abc"] + lib_defaults.includes,
        )
        # The split debug info tree is reserved for 'dbg' on every other
        # component, so it is always appended to the excludes.
        self.assertEqual(
            [pattern.glob for pattern in bd.predicate.excludes],
            ["**/def"] + lib_defaults.excludes + [builder.DEBUG_INFO_RESERVED_PATTERN],
        )
        # Kpack patterns added to force_includes along with explicit ones
        self.assertEqual(
            [pattern.glob for pattern in bd.predicate.force_includes],
            ["**/xyz", ".kpack/test_lib.kpm", ".kpack/test_lib_*.kpack"],
        )

    def testEmptyComponentMatchesEverything(self):
        """Regression test: empty includes (no patterns) should match all files.

        This is a critical invariant - when a component has no include patterns
        (and default_patterns=false), it should match everything. Previously,
        adding kpack patterns to 'includes' broke this because non-empty includes
        require files to match at least one pattern. Kpack patterns are now in
        force_includes to preserve this behavior.
        """
        self.write_indented(
            "descriptor.toml",
            r"""
        [components.lib."stage/somedir"]
        default_patterns = false
        """,
        )
        d = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        bd = d.components["lib"].basedirs["stage/somedir"]

        # Verify includes is empty (the critical invariant)
        self.assertEqual([pattern.glob for pattern in bd.predicate.includes], [])

        # Create test files of various types
        stage_dir = self.temp_dir / "src" / "stage" / "somedir"
        stage_dir.mkdir(parents=True)
        (stage_dir / "bin").mkdir()
        (stage_dir / "bin" / "executable").write_text("exe")
        (stage_dir / "lib").mkdir()
        (stage_dir / "lib" / "libfoo.so").write_text("lib")
        (stage_dir / "random.txt").write_text("text")

        # Use PatternMatcher to verify all files match
        from _therock_utils.pattern_match import PatternMatcher

        pm = PatternMatcher(
            includes=[p.glob for p in bd.predicate.includes],
            excludes=[p.glob for p in bd.predicate.excludes],
            force_includes=[p.glob for p in bd.predicate.force_includes],
        )
        pm.add_basedir(stage_dir)

        matched_files = set(relpath for relpath, _ in pm.matches())
        # All files should match when includes is empty
        self.assertIn("bin/executable", matched_files)
        self.assertIn("lib/libfoo.so", matched_files)
        self.assertIn("random.txt", matched_files)


class ComponentScannerTest(TmpDirTestCase):
    def testNoRootDirNoop(self):
        self.write_indented(
            "descriptor.toml",
            # Note: in reverse extends order, this ensures that the worklist traverses
            # properly.
            r"""
        [components.doc."a/stage"]
        [components.dev."a/stage"]
        [components.dbg."a/stage"]
        [components.lib."a/stage"]
        [components.run."a/stage"]
        """,
        )
        ad = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        scanner = builder.ComponentScanner(self.temp_dir / "src", ad)
        self.assertSetEqual(scanner.matched_relpaths, set())

    def testNoMatches(self):
        self.write_indented(
            "descriptor.toml",
            # Note: in reverse extends order, this ensures that the worklist traverses
            # properly.
            r"""
        [components.doc."a/stage"]
        [components.dev."a/stage"]
        [components.dbg."a/stage"]
        [components.lib."a/stage"]
        [components.run."a/stage"]
        """,
        )
        (self.temp_dir / "src").mkdir()
        ad = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        scanner = builder.ComponentScanner(self.temp_dir / "src", ad)
        self.assertSetEqual(scanner.matched_relpaths, set())

    def testHappyPath(self):
        self.write_indented(
            "descriptor.toml",
            # Note: in reverse extends order, this ensures that the worklist traverses
            # properly.
            r"""
        [options]
        unmatched_exclude = ["bin/xyz.exe"]

        [components.doc."a/stage"]
        include = [
            "share/doc/README.md",
            # Should not match because it will already have been consumed by lib
            "lib/libfoo*",
            # Should match because lib excluded it and it won't have been consumed
            # yet.
            "bin/def.exe",
        ]
        [components.sys."a/stage"]
        [components.dev."a/stage"]
        [components.dbg."a/stage"]
        [components.lib."a/stage"]
        exclude = "etc/**"
        [components.run."a/stage"]
        include = "bin/*.exe"
        exclude = [
            "bin/def.exe",
            "bin/xyz.exe",
        ]
        [components.lib."b/stage"]
        """,
        )
        ad = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        self.touch("src/a/stage/lib/libfoo.so.1")
        self.touch("src/a/stage/lib/libfoo.a")
        self.touch("src/a/stage/bin/abc.exe")
        self.touch("src/a/stage/bin/def.exe")
        self.touch("src/a/stage/bin/xyz.exe")
        self.touch("src/a/stage/.build-id/999999999/88888.debug")
        self.touch("src/a/stage/share/doc/README.md")
        self.touch("src/a/stage/etc/ld.so.conf.d/10-rocm-opencl.conf")
        self.touch("src/a/stage/usr/lib/systemd/system/amdcuid_daemon.service")
        self.touch("src/a/stage/usr/share/doc/foo/README")
        self.touch("src/b/stage/lib/libbar.so.1")

        # System config files (and their parent dirs) go to 'sys'; documentation
        # under usr/ stays with 'doc'.
        sys_relpaths = {
            "etc",
            "etc/ld.so.conf.d",
            "etc/ld.so.conf.d/10-rocm-opencl.conf",
            "usr",
            "usr/lib",
            "usr/lib/systemd",
            "usr/lib/systemd/system",
            "usr/lib/systemd/system/amdcuid_daemon.service",
            "usr/share",
        }
        usr_doc_relpaths = {
            "usr/share/doc",
            "usr/share/doc/foo",
            "usr/share/doc/foo/README",
        }

        scanner = builder.ComponentScanner(self.temp_dir / "src", ad)
        scanner.verify()
        # Ensure aggregate contents are correct.
        self.assertSetEqual(
            scanner.matched_relpaths,
            set(
                [
                    ("a/stage", "bin/abc.exe"),
                    ("a/stage", "bin/def.exe"),
                    ("a/stage", "lib/libfoo.a"),
                    ("a/stage", "lib/libfoo.so.1"),
                    ("a/stage", "share/doc"),
                    ("a/stage", "share/doc/README.md"),
                    ("a/stage", ".build-id/999999999/88888.debug"),
                    ("b/stage", "lib/libbar.so.1"),
                ]
            )
            | {("a/stage", relpath) for relpath in sys_relpaths | usr_doc_relpaths},
        )
        self.assertSetEqual(
            set(relpath for relpath, _ in scanner.unmatched_files),
            set(
                [
                    "bin/xyz.exe",
                ]
            ),
        )

        # Ensure component contents are correct.
        lib_comp = scanner.components["lib"]
        pm_a = lib_comp.basedir_contents["a/stage"]
        pm_b = lib_comp.basedir_contents["b/stage"]
        self.assertSetEqual(set(pm_a.all.keys()), set(["lib/libfoo.so.1"]))
        self.assertSetEqual(set(pm_b.all.keys()), set(["lib/libbar.so.1"]))
        self.assertSetEqual(
            set(scanner.components["sys"].basedir_contents["a/stage"].all.keys()),
            sys_relpaths,
        )
        self.assertSetEqual(
            set(scanner.components["doc"].basedir_contents["a/stage"].all.keys()),
            {"bin/def.exe", "share/doc", "share/doc/README.md"} | usr_doc_relpaths,
        )

        # Write the artifact and verify.
        lib_comp.write_artifact(self.temp_dir / "out")
        manifest = (self.temp_dir / "out" / "artifact_manifest.txt").read_text()
        self.assertSetEqual(set(manifest.splitlines()), set(["a/stage", "b/stage"]))
        self.assertTrue(
            (self.temp_dir / "out" / "a" / "stage" / "lib" / "libfoo.so.1").exists()
        )
        self.assertTrue(
            (self.temp_dir / "out" / "b" / "stage" / "lib" / "libbar.so.1").exists()
        )
        # Artifact files must be copies, not hardlinks to the source.
        # Hardlinks cause race conditions when the split pipeline modifies
        # files still referenced by stage/dist (#3447).
        self.assertFalse(
            os.path.samefile(
                self.temp_dir / "src" / "a" / "stage" / "lib" / "libfoo.so.1",
                self.temp_dir / "out" / "a" / "stage" / "lib" / "libfoo.so.1",
            ),
            "artifact should be a copy, not a hardlink",
        )

    def testSameRelpathKeptInEachStage(self):
        # Identical files at the same relative path are kept in both stages.
        # A file claimed by lib stays out of that stage's dev output.
        self.write_indented(
            "descriptor.toml",
            # Note: in reverse extends order, this ensures that the worklist traverses
            # properly.
            r"""
        [components.dev."a/stage"]
        [components.dev."b/stage"]
        [components.lib."a/stage"]
        [components.lib."b/stage"]
        """,
        )
        ad = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        self.touch("src/a/stage/include/header.h")
        self.touch("src/b/stage/include/header.h")
        (self.temp_dir / "src/a/stage/include/header.h").write_text("shared")
        (self.temp_dir / "src/b/stage/include/header.h").write_text("shared")
        self.touch("src/a/stage/lib/libfoo.so")
        self.touch("src/b/stage/lib/libbar.so")

        scanner = builder.ComponentScanner(self.temp_dir / "src", ad)
        scanner.verify()

        lib_comp = scanner.components["lib"]
        pm_a = lib_comp.basedir_contents["a/stage"]
        pm_b = lib_comp.basedir_contents["b/stage"]
        self.assertSetEqual(set(pm_a.all.keys()), set(["lib/libfoo.so"]))
        self.assertSetEqual(set(pm_b.all.keys()), set(["lib/libbar.so"]))

        dev_comp = scanner.components["dev"]
        dev_a = dev_comp.basedir_contents["a/stage"]
        dev_b = dev_comp.basedir_contents["b/stage"]
        self.assertSetEqual(set(dev_a.all.keys()), set(["include", "include/header.h"]))
        self.assertSetEqual(set(dev_b.all.keys()), set(["include", "include/header.h"]))

        dev_comp.write_artifact(self.temp_dir / "out")
        out_a = self.temp_dir / "out" / "a" / "stage" / "include" / "header.h"
        out_b = self.temp_dir / "out" / "b" / "stage" / "include" / "header.h"
        self.assertEqual(out_a.read_text(), "shared")
        self.assertEqual(out_b.read_text(), "shared")
        self.assertFalse(
            (self.temp_dir / "out" / "a" / "stage" / "lib" / "libfoo.so").exists()
        )
        self.assertFalse(
            (self.temp_dir / "out" / "b" / "stage" / "lib" / "libbar.so").exists()
        )

    def testUnmatchedSharedRelpathDetectedPerStage(self):
        self.write_indented(
            "descriptor.toml",
            # The header is matched in one stage but not the other. Both stages
            # must still be checked independently for unmatched files.
            r"""
        [components.dev."a/stage"]
        include = "include/**"
        [components.lib."b/stage"]
        include = "lib/**"
        """,
        )
        ad = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        self.touch("src/a/stage/include/header.h")
        self.touch("src/b/stage/include/header.h")

        scanner = builder.ComponentScanner(self.temp_dir / "src", ad)
        with self.assertRaisesRegex(ValueError, "Unmatched artifact files"):
            scanner.verify()

    def testSharedRelpathOwnedByOneComponent(self):
        self.write_indented(
            "descriptor.toml",
            """
            [components.lib."a/stage"]
            include = "include/**"
            [components.dev."a/stage"]
            [components.dev."b/stage"]
            """,
        )
        for stage in ("a", "b"):
            self.write_indented(f"src/{stage}/stage/include/header.h", "shared")
        ad = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        scanner = builder.ComponentScanner(self.temp_dir / "src", ad)
        scanner.verify()
        self.assertIn(
            "include/header.h",
            scanner.components["lib"].basedir_contents["a/stage"].all,
        )
        for matcher in scanner.components["dev"].basedir_contents.values():
            self.assertNotIn("include/header.h", matcher.all)

    def testConflictingSharedRelpathRejected(self):
        self.write_indented(
            "descriptor.toml",
            """
            [components.dev."a/stage"]
            [components.dev."b/stage"]
            """,
        )
        ad = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        self.write_indented("src/a/stage/include/header.h", "a")
        other = "src/b/stage/include/header.h"
        for kind in ("file", "directory", "symlink"):
            with self.subTest(kind=kind):
                path = self.temp_dir / other
                path.parent.mkdir(parents=True, exist_ok=True)
                if kind == "file":
                    path.write_text("b")
                elif kind == "directory":
                    path.mkdir()
                else:
                    path.symlink_to("../../../a/stage/include/header.h")
                with self.assertRaisesRegex(
                    ValueError, "Conflicting artifact path include/header.h"
                ) as error:
                    builder.ComponentScanner(self.temp_dir / "src", ad)
                self.assertIn(
                    str(self.temp_dir / "src/a/stage/include/header.h"),
                    str(error.exception),
                )
                self.assertIn(str(path), str(error.exception))
                if kind == "directory":
                    path.rmdir()
                else:
                    path.unlink()

    def testNonOptionalNotExists(self):
        self.write_indented(
            "descriptor.toml",
            # Note: in reverse extends order, this ensures that the worklist traverses
            # properly.
            r"""
        [components.doc."a/stage"]
        """,
        )
        ad = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )

        scanner = builder.ComponentScanner(self.temp_dir / "src", ad)
        with self.assertRaisesRegex(
            ValueError,
            "Directory a/stage of doc: marked non-optional but does not exist",
        ):
            scanner.verify()

    def testOptionalNotExists(self):
        self.write_indented(
            "descriptor.toml",
            # Note: in reverse extends order, this ensures that the worklist traverses
            # properly.
            r"""
        [components.doc."a/stage"]
        optional = true
        """,
        )
        ad = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )

        scanner = builder.ComponentScanner(self.temp_dir / "src", ad)
        scanner.verify()

    def testUnmatchedUndeclared(self):
        self.write_indented(
            "descriptor.toml",
            # Note: in reverse extends order, this ensures that the worklist traverses
            # properly.
            r"""
        [components.doc."a/stage"]
        """,
        )
        ad = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        self.touch("src/a/stage/not/default/dir/README.md")

        scanner = builder.ComponentScanner(self.temp_dir / "src", ad)
        with self.assertRaisesRegex(ValueError, "Unmatched artifact files"):
            scanner.verify()

    def testKpackFileInclusion(self):
        """Test that kpack files are automatically included based on artifact/component naming."""
        # Create directory structure with .kpack files
        stage_dir = self.temp_dir / "src" / "myproject" / "stage"
        kpack_dir = stage_dir / ".kpack"
        kpack_dir.mkdir(parents=True)

        # Create kpack files matching artifact "myartifact" components "lib" and "test"
        (kpack_dir / "myartifact_lib.kpm").write_text("manifest")
        (kpack_dir / "myartifact_lib_gfx1100.kpack").write_text("lib code")
        (kpack_dir / "myartifact_lib_gfx1101.kpack").write_text("lib code")
        (kpack_dir / "myartifact_test.kpm").write_text("test manifest")
        (kpack_dir / "myartifact_test_gfx1100.kpack").write_text("test code")
        # Also create a kpack file for different artifact (should NOT be included)
        (kpack_dir / "other_lib.kpm").write_text("other manifest")

        # Create a regular file for lib component
        (stage_dir / "lib").mkdir()
        (stage_dir / "lib" / "libfoo.so").write_text("library")

        # Write descriptor
        self.write_indented(
            "descriptor.toml",
            r"""
        [options]
        unmatched_exclude = [".kpack/other_lib.kpm", ".kpack/myartifact_test*"]
        [components.lib."myproject/stage"]
        """,
        )

        # Load descriptor with artifact_name (patterns added at descriptor level)
        descriptor = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="myartifact"
        )
        scanner = builder.ComponentScanner(self.temp_dir / "src", descriptor)

        # Verify lib component has lib kpack files
        lib_contents = scanner.components["lib"]
        lib_files = set()
        for bd, pm in lib_contents.basedir_contents.items():
            for relpath, _ in pm.matches():
                lib_files.add(relpath)

        self.assertIn(".kpack/myartifact_lib.kpm", lib_files)
        self.assertIn(".kpack/myartifact_lib_gfx1100.kpack", lib_files)
        self.assertIn(".kpack/myartifact_lib_gfx1101.kpack", lib_files)
        self.assertNotIn(
            ".kpack/myartifact_test.kpm", lib_files
        )  # test files not in lib
        self.assertNotIn(".kpack/other_lib.kpm", lib_files)  # different artifact

    def testKpackNoMatchingFiles(self):
        """Test that scanner works when .kpack dir exists but has no matching files."""
        stage_dir = self.temp_dir / "src" / "myproject" / "stage"
        kpack_dir = stage_dir / ".kpack"
        kpack_dir.mkdir(parents=True)

        # Only create kpack files for a different artifact
        (kpack_dir / "other_lib.kpm").write_text("other manifest")

        self.write_indented(
            "descriptor.toml",
            r"""
        [options]
        unmatched_exclude = [".kpack/other_lib.kpm"]
        [components.lib."myproject/stage"]
        """,
        )

        descriptor = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="myartifact"
        )
        scanner = builder.ComponentScanner(self.temp_dir / "src", descriptor)

        # Should not fail, just have no kpack files
        lib_contents = scanner.components["lib"]
        lib_files = set()
        for bd, pm in lib_contents.basedir_contents.items():
            for relpath, _ in pm.matches():
                lib_files.add(relpath)

        self.assertNotIn(".kpack/other_lib.kpm", lib_files)

    def testArtifactNameRequired(self):
        """Test that artifact_name is required."""
        self.write_indented(
            "descriptor.toml",
            r"""
        [components.lib."myproject/stage"]
        """,
        )

        # Test that load_toml_file requires artifact_name
        with self.assertRaises(TypeError):
            builder.ArtifactDescriptor.load_toml_file(self.temp_dir / "descriptor.toml")

        # Test that empty artifact_name raises error
        with self.assertRaisesRegex(ValueError, "artifact_name is required"):
            builder.ArtifactDescriptor.load_toml_file(
                self.temp_dir / "descriptor.toml", artifact_name=""
            )


class SplitDebugInfoTest(TmpDirTestCase):
    """Tests that THEROCK_SPLIT_DEBUG_INFO output always lands in 'dbg'.

    When THEROCK_SPLIT_DEBUG_INFO is ON, every subproject that links a shared
    library or executable emits .build-id/**/*.debug into its stage dir. Two
    failure modes have to stay fixed:

      * A descriptor that declares no 'dbg' component leaves those files
        unclaimed, which verify() rejects outright (#1537).
      * A bare `[components.run."x/stage"]` catch-all claims them before 'dbg'
        is reached, which raises no error but ships debug sections inside the
        runtime artifact and leaves 'dbg' empty.
    """

    DEBUG_RELPATH = ".build-id/8d/302d1d74e4d81a0bbef90c48054e4cb55380b7.debug"

    def _scan(self, descriptor: str) -> builder.ComponentScanner:
        self.write_indented("descriptor.toml", descriptor)
        ad = builder.ArtifactDescriptor.load_toml_file(
            self.temp_dir / "descriptor.toml", artifact_name="test"
        )
        return builder.ComponentScanner(self.temp_dir / "src", ad)

    def _relpaths(self, scanner: builder.ComponentScanner, component: str) -> set[str]:
        contents = scanner.components[component].basedir_contents
        return {relpath for pm in contents.values() for relpath in pm.all.keys()}

    def testUndeclaredDbgComponentStillClaimsDebugFiles(self):
        # Scenario A: the descriptor never mentions 'dbg'. Before the fix this
        # raised "Unmatched artifact files" for every .debug file.
        self.touch("src/a/stage/lib/libfoo.so")
        self.touch(f"src/a/stage/{self.DEBUG_RELPATH}")
        scanner = self._scan(
            r"""
        [components.lib."a/stage"]
        [components.dev."a/stage"]
        """
        )
        scanner.verify()
        self.assertIn(self.DEBUG_RELPATH, self._relpaths(scanner, "dbg"))
        self.assertEqual(self._relpaths(scanner, "lib"), {"lib/libfoo.so"})

    def testRunCatchAllDoesNotStarveDbg(self):
        # Scenario B: a bare 'run' entry is a catch-all for everything 'lib'
        # did not take. It must not swallow the debug tree.
        self.touch("src/a/stage/lib/libfoo.so")
        self.touch("src/a/stage/bin/tool")
        self.touch(f"src/a/stage/{self.DEBUG_RELPATH}")
        scanner = self._scan(
            r"""
        [components.lib."a/stage"]
        [components.run."a/stage"]
        [components.dbg."a/stage"]
        """
        )
        scanner.verify()
        self.assertIn(self.DEBUG_RELPATH, self._relpaths(scanner, "dbg"))
        run_relpaths = self._relpaths(scanner, "run")
        self.assertIn("bin/tool", run_relpaths)
        self.assertNotIn(self.DEBUG_RELPATH, run_relpaths)
        # The intermediate .build-id directories must not be shipped in 'run'
        # either, or the runtime artifact carries an empty debug tree.
        self.assertFalse({r for r in run_relpaths if r.startswith(".build-id")})

    def testExplicitDbgComponentIsPreserved(self):
        # Scenario C: an explicitly declared 'dbg' basedir keeps its own
        # settings; injection must not overwrite it.
        self.touch("src/a/stage/lib/libfoo.so")
        self.touch(f"src/a/stage/{self.DEBUG_RELPATH}")
        self.touch("src/a/stage/extra.debuginfo")
        scanner = self._scan(
            r"""
        [components.lib."a/stage"]
        [components.dbg."a/stage"]
        include = "extra.debuginfo"
        """
        )
        scanner.verify()
        self.assertEqual(
            self._relpaths(scanner, "dbg"),
            {self.DEBUG_RELPATH, "extra.debuginfo"},
        )

    def testDefaultPatternsFalseStillReservesDebugFiles(self):
        # A descriptor that opts out of default patterns and sweeps up the
        # whole stage dir (base/aux-overlay does exactly this) must still not
        # take the debug tree away from 'dbg'.
        self.touch("src/a/stage/lib/libfoo.so")
        self.touch(f"src/a/stage/{self.DEBUG_RELPATH}")
        scanner = self._scan(
            r"""
        [components.lib."a/stage"]
        default_patterns = false
        include = ["**/*"]
        """
        )
        scanner.verify()
        self.assertIn(self.DEBUG_RELPATH, self._relpaths(scanner, "dbg"))
        self.assertFalse(
            {r for r in self._relpaths(scanner, "lib") if r.startswith(".build-id")}
        )

    def testForceIncludeCanOverrideReservation(self):
        # The reservation is an exclude, so force_include remains an escape
        # hatch for a descriptor that genuinely needs these files elsewhere.
        self.touch(f"src/a/stage/{self.DEBUG_RELPATH}")
        scanner = self._scan(
            rf"""
        [components.lib."a/stage"]
        force_include = ["{self.DEBUG_RELPATH}"]
        """
        )
        scanner.verify()
        self.assertIn(self.DEBUG_RELPATH, self._relpaths(scanner, "lib"))

    def testNoBinaryBasedirsInjectsNothing(self):
        # Scenario D: a header-only descriptor has no lib/run basedirs, so
        # there is nothing to mirror and 'dbg' stays empty.
        self.touch("src/a/stage/include/header.h")
        scanner = self._scan(
            r"""
        [components.dev."a/stage"]
        """
        )
        scanner.verify()
        self.assertEqual(scanner.artifact.components["dbg"].basedirs, {})
        self.assertEqual(self._relpaths(scanner, "dbg"), set())

    def testInjectedDbgBasedirInheritsOptional(self):
        # An optional lib basedir must stay optional once mirrored into 'dbg',
        # otherwise verify() fails on platforms where the stage is not built.
        self.touch("src/a/stage/lib/libfoo.so")
        scanner = self._scan(
            r"""
        [components.lib."a/stage"]
        [components.lib."missing/stage"]
        optional = true
        """
        )
        scanner.verify()
        self.assertTrue(
            scanner.artifact.components["dbg"].basedirs["missing/stage"].optional
        )


class PrebuiltMarkerRelpathTest(unittest.TestCase):
    """Tests for prebuilt_marker_relpath.

    therock_subproject.cmake looks for the bootstrap marker at
    "${_stage_dir}.prebuilt", so the marker must be named after the subproject
    stage directory, not after the artifact basedir (which may be nested below
    it).
    """

    def testStageBasedirUnchanged(self):
        # The common case: the basedir is the stage dir itself.
        self.assertEqual(
            prebuilt_marker_relpath("core/ROCR-Runtime/stage"),
            "core/ROCR-Runtime/stage.prebuilt",
        )
        self.assertEqual(
            prebuilt_marker_relpath("math-libs/BLAS/hipBLASLt/stage"),
            "math-libs/BLAS/hipBLASLt/stage.prebuilt",
        )
        # A stage dir may itself be nested below a build dir.
        self.assertEqual(
            prebuilt_marker_relpath("third-party/openmpi/build/stage"),
            "third-party/openmpi/build/stage.prebuilt",
        )

    def testBasedirWithoutStageComponentUnchanged(self):
        # Some descriptors declare a build dir as a basedir. There is no stage
        # dir to attribute it to, so the behavior must be unchanged.
        self.assertEqual(
            prebuilt_marker_relpath("math-libs/hipthreads/build"),
            "math-libs/hipthreads/build.prebuilt",
        )

    def testBasedirNestedBelowStageTruncates(self):
        # A basedir below the stage dir must still mark the enclosing stage dir.
        self.assertEqual(
            prebuilt_marker_relpath("dctools/rdc/stage/portable-rdc"),
            "dctools/rdc/stage.prebuilt",
        )

    def testInnermostStageComponentWins(self):
        self.assertEqual(
            prebuilt_marker_relpath("a/stage/b/stage/c/d"),
            "a/stage/b/stage.prebuilt",
        )


if __name__ == "__main__":
    unittest.main()
