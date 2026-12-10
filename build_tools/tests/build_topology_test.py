#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
Unit tests for build_topology module.
"""

import os
import re
import sys
import tempfile
import textwrap
import unittest
from io import StringIO
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

from configure_stage import get_stage_features
from _therock_utils.build_topology import (
    BuildStage,
    ArtifactGroup,
    Artifact,
    BuildTopology,
    get_topology,
)
from topology_to_cmake import generate_feature_declarations

REPO_ROOT = Path(__file__).parent.parent.parent


class BuildTopologyTest(unittest.TestCase):
    """Test cases for BuildTopology class."""

    def setUp(self):
        """Set up test fixtures."""
        # Create a temporary file and close it immediately to avoid file locking on Windows
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".toml", delete=False
        ) as temp_file:
            self.topology_path = temp_file.name

    def tearDown(self):
        """Clean up test fixtures."""
        if os.path.exists(self.topology_path):
            os.unlink(self.topology_path)

    def write_topology(self, content: str):
        """Write topology content to temp file."""
        with open(self.topology_path, "w") as f:
            f.write(textwrap.dedent(content))

    def test_empty_topology(self):
        """Test parsing an empty topology file."""
        self.write_topology(
            """
            [metadata]
            version = "1.0"
        """
        )

        topology = BuildTopology(self.topology_path)
        self.assertEqual(len(topology.get_build_stages()), 0)
        self.assertEqual(len(topology.get_artifact_groups()), 0)
        self.assertEqual(len(topology.get_artifacts()), 0)

    def test_parse_build_stages(self):
        """Test parsing build stages."""
        self.write_topology(
            """
            [build_stages.foundation]
            description = "Foundation stage"
            artifact_groups = ["base", "sysdeps"]

            [build_stages.compiler]
            description = "Compiler stage"
            artifact_groups = ["llvm"]
            type = "per-arch"
        """
        )

        topology = BuildTopology(self.topology_path)
        stages = topology.get_build_stages()

        self.assertEqual(len(stages), 2)

        foundation = topology.build_stages["foundation"]
        self.assertEqual(foundation.name, "foundation")
        self.assertEqual(foundation.description, "Foundation stage")
        self.assertEqual(foundation.artifact_groups, ["base", "sysdeps"])
        self.assertEqual(foundation.type, "generic")

        compiler = topology.build_stages["compiler"]
        self.assertEqual(compiler.type, "per-arch")

    def test_parse_external_git_sources(self):
        """Test parsing external git sources in source sets."""
        self.write_topology(
            """
            [source_sets.optional-hrx]
            description = "Optional HRX"
            external_git_sources = [
              { name = "hrx", origin = "https://github.com/ROCm/hrx.git", commit = "e642a13425f46bcf909078459dd4e07df0723a0d", path = "optional-sources/hrx" },
            ]
        """
        )

        topology = BuildTopology(self.topology_path)
        source_set = topology.source_sets["optional-hrx"]

        self.assertEqual(source_set.description, "Optional HRX")
        self.assertEqual(len(source_set.external_git_sources), 1)
        hrx = source_set.external_git_sources[0]
        self.assertEqual(hrx.name, "hrx")
        self.assertEqual(hrx.origin, "https://github.com/ROCm/hrx.git")
        self.assertEqual(hrx.commit, "e642a13425f46bcf909078459dd4e07df0723a0d")
        self.assertEqual(hrx.path, "optional-sources/hrx")

    def test_get_source_set_for_submodule(self):
        """Test looking up the owning source set for a submodule."""
        self.write_topology(
            """
            [source_sets.compilers]
            description = "Compiler toolchain submodules"
            submodules = ["llvm-project", "HIPIFY", "spirv-llvm-translator"]

            [source_sets.rocm-libraries]
            description = "ROCm libraries"
            submodules = ["rocm-libraries"]
        """
        )

        topology = BuildTopology(self.topology_path)

        self.assertEqual(
            topology.get_source_set_for_submodule("llvm-project").name,
            "compilers",
        )
        self.assertEqual(
            topology.get_source_set_for_submodule("rocm-libraries").name,
            "rocm-libraries",
        )
        self.assertIsNone(topology.get_source_set_for_submodule("unknown-submodule"))

    def test_get_source_sets_for_submodules(self):
        """Test batch lookup of source sets from submodule names."""
        self.write_topology(
            """
            [source_sets.compilers]
            description = "Compiler toolchain submodules"
            submodules = ["llvm-project", "HIPIFY"]

            [source_sets.rocm-libraries]
            description = "ROCm libraries"
            submodules = ["rocm-libraries"]

            [source_sets.tests]
            description = "Tests"
            submodules = ["tests"]
        """
        )

        topology = BuildTopology(self.topology_path)

        source_sets = topology.get_source_sets_for_submodules(
            ["rocm-libraries", "llvm-project", "llvm-project"]
        )

        self.assertEqual(
            sorted(source_set.name for source_set in source_sets),
            ["compilers", "rocm-libraries"],
        )

    def test_validate_external_git_source_path(self):
        """Test validation rejects external sources outside optional-sources."""
        self.write_topology(
            """
            [source_sets.optional-hrx]
            description = "Optional HRX"
            external_git_sources = [
              { name = "hrx", origin = "https://github.com/ROCm/hrx.git", commit = "e642a13425f46bcf909078459dd4e07df0723a0d", path = "rocm-systems/hrx" },
            ]
        """
        )

        topology = BuildTopology(self.topology_path)
        errors = topology.validate_topology()

        self.assertTrue(any("must be under optional-sources" in e for e in errors))

    def test_validate_conflicting_submodule_ownership(self):
        """Test validation rejects submodules owned by multiple source sets."""
        self.write_topology(
            """
            [source_sets.set1]
            description = "Set 1"
            submodules = ["shared-submodule"]

            [source_sets.set2]
            description = "Set 2"
            submodules = ["shared-submodule"]
        """
        )

        topology = BuildTopology(self.topology_path)
        errors = topology.validate_topology()

        self.assertTrue(
            any("Submodule 'shared-submodule' is used by both" in e for e in errors)
        )

    def test_parse_artifact_groups(self):
        """Test parsing artifact groups."""
        self.write_topology(
            """
            [artifact_groups.base]
            description = "Base infrastructure"
            type = "generic"

            [artifact_groups.runtime]
            description = "Runtime components"
            type = "generic"
            artifact_group_deps = ["base"]
        """
        )

        topology = BuildTopology(self.topology_path)
        groups = topology.get_artifact_groups()

        self.assertEqual(len(groups), 2)

        base = topology.artifact_groups["base"]
        self.assertEqual(base.name, "base")
        self.assertEqual(base.description, "Base infrastructure")
        self.assertEqual(base.type, "generic")
        self.assertEqual(base.artifact_group_deps, [])

        runtime = topology.artifact_groups["runtime"]
        self.assertEqual(runtime.artifact_group_deps, ["base"])

    def test_parse_artifacts(self):
        """Test parsing artifacts."""
        self.write_topology(
            """
            [artifacts.rocm-core]
            artifact_group = "base"
            type = "target-neutral"

            [artifacts.hip]
            artifact_group = "runtime"
            type = "target-specific"
            artifact_deps = ["rocm-core"]
            platform = "linux"
        """
        )

        topology = BuildTopology(self.topology_path)
        artifacts = topology.get_artifacts()

        self.assertEqual(len(artifacts), 2)

        rocm_core = topology.artifacts["rocm-core"]
        self.assertEqual(rocm_core.name, "rocm-core")
        self.assertEqual(rocm_core.artifact_group, "base")
        self.assertEqual(rocm_core.type, "target-neutral")
        self.assertEqual(rocm_core.artifact_deps, [])
        self.assertIsNone(rocm_core.platform)

        hip = topology.artifacts["hip"]
        self.assertEqual(hip.artifact_group, "runtime")
        self.assertEqual(hip.type, "target-specific")
        self.assertEqual(hip.artifact_deps, ["rocm-core"])
        self.assertEqual(hip.platform, "linux")

    def test_parse_platform_disables_guarded_by_flags(self):
        """Test parsing platform disables guarded by build flags."""
        self.write_topology(
            """
            [artifacts.core-runtime]
            artifact_group = "runtime"
            type = "target-neutral"
            disable_platforms_if_flags_not_set = { windows = "HSA_WINDOWS_SHARED_RUNTIME" }
        """
        )

        topology = BuildTopology(self.topology_path)
        artifact = topology.artifacts["core-runtime"]

        self.assertEqual(
            artifact.disable_platforms_if_flags_not_set,
            {"windows": "HSA_WINDOWS_SHARED_RUNTIME"},
        )
        self.assertTrue(topology.is_artifact_disabled_on_platform(artifact, "windows"))
        self.assertFalse(
            topology.is_artifact_disabled_on_platform(
                artifact,
                "windows",
                enabled_flags={"HSA_WINDOWS_SHARED_RUNTIME"},
            )
        )
        self.assertFalse(topology.is_artifact_disabled_on_platform(artifact, "linux"))

    def test_stage_features_skip_platform_disables_guarded_by_flags(self):
        """Test stage features skip artifacts disabled by unset flags."""
        self.write_topology(
            """
            [build_stages.runtime]
            description = "Runtime"
            artifact_groups = ["runtime"]

            [artifact_groups.runtime]
            description = "Runtime"
            type = "generic"

            [artifacts.core-runtime]
            artifact_group = "runtime"
            type = "target-neutral"
            feature_name = "CORE_RUNTIME"
            feature_group = "CORE"
            disable_platforms_if_flags_not_set = { windows = "HSA_WINDOWS_SHARED_RUNTIME" }
        """
        )

        topology = BuildTopology(self.topology_path)

        self.assertNotIn(
            "CORE_RUNTIME",
            get_stage_features(topology, "runtime", platform_name="windows"),
        )
        self.assertIn(
            "CORE_RUNTIME",
            get_stage_features(
                topology,
                "runtime",
                platform_name="windows",
                enabled_flags={"HSA_WINDOWS_SHARED_RUNTIME"},
            ),
        )

    def test_generates_conditional_disabled_platform_feature(self):
        """Test generated CMake for platform disables guarded by flags."""
        self.write_topology(
            """
            [build_stages.runtime]
            description = "Runtime"
            artifact_groups = ["runtime"]

            [artifact_groups.runtime]
            description = "Runtime"
            type = "generic"

            [artifacts.core-runtime]
            artifact_group = "runtime"
            type = "target-neutral"
            feature_name = "CORE_RUNTIME"
            feature_group = "CORE"
            disable_platforms_if_flags_not_set = { windows = "HSA_WINDOWS_SHARED_RUNTIME" }
        """
        )

        topology = BuildTopology(self.topology_path)
        output = StringIO()
        generate_feature_declarations(topology, output)
        cmake = output.getvalue()

        self.assertIn("if(NOT THEROCK_FLAG_HSA_WINDOWS_SHARED_RUNTIME)", cmake)
        self.assertIn(
            "list(APPEND _THEROCK_CORE_RUNTIME_DISABLE_PLATFORMS windows)",
            cmake,
        )
        self.assertIn("else()", cmake)
        self.assertIn(
            "DISABLE_PLATFORMS ${_THEROCK_CORE_RUNTIME_DISABLE_PLATFORMS}",
            cmake,
        )
        self.assertIn(
            "CORE_RUNTIME can be built on ${CMAKE_SYSTEM_NAME} only with "
            "-DTHEROCK_FLAG_HSA_WINDOWS_SHARED_RUNTIME=ON",
            cmake,
        )

    def test_get_artifacts_in_group(self):
        """Test getting artifacts belonging to a group."""
        self.write_topology(
            """
            [artifacts.artifact1]
            artifact_group = "group1"
            type = "target-neutral"

            [artifacts.artifact2]
            artifact_group = "group1"
            type = "target-neutral"

            [artifacts.artifact3]
            artifact_group = "group2"
            type = "target-neutral"
        """
        )

        topology = BuildTopology(self.topology_path)

        group1_artifacts = topology.get_artifacts_in_group("group1")
        self.assertEqual(len(group1_artifacts), 2)
        self.assertIn("artifact1", [a.name for a in group1_artifacts])
        self.assertIn("artifact2", [a.name for a in group1_artifacts])

        group2_artifacts = topology.get_artifacts_in_group("group2")
        self.assertEqual(len(group2_artifacts), 1)
        self.assertEqual(group2_artifacts[0].name, "artifact3")

    def test_get_produced_artifacts(self):
        """Test getting artifacts produced by a build stage."""
        self.write_topology(
            """
            [build_stages.stage1]
            description = "Stage 1"
            artifact_groups = ["group1", "group2"]

            [artifact_groups.group1]
            description = "Group 1"
            type = "generic"

            [artifact_groups.group2]
            description = "Group 2"
            type = "generic"

            [artifacts.artifact1]
            artifact_group = "group1"
            type = "target-neutral"

            [artifacts.artifact2]
            artifact_group = "group1"
            type = "target-neutral"

            [artifacts.artifact3]
            artifact_group = "group2"
            type = "target-neutral"

            [artifacts.artifact4]
            artifact_group = "group3"
            type = "target-neutral"
        """
        )

        topology = BuildTopology(self.topology_path)
        produced = topology.get_produced_artifacts("stage1")

        self.assertEqual(len(produced), 3)
        self.assertIn("artifact1", produced)
        self.assertIn("artifact2", produced)
        self.assertIn("artifact3", produced)
        self.assertNotIn("artifact4", produced)

    def test_get_inbound_artifacts(self):
        """Test getting inbound artifacts for a build stage."""
        self.write_topology(
            """
            [build_stages.stage1]
            description = "Stage 1"
            artifact_groups = ["group1"]

            [build_stages.stage2]
            description = "Stage 2"
            artifact_groups = ["group2"]

            [artifact_groups.group1]
            description = "Group 1"
            type = "generic"

            [artifact_groups.group2]
            description = "Group 2"
            type = "generic"
            artifact_group_deps = ["group1"]

            [artifacts.artifact1]
            artifact_group = "group1"
            type = "target-neutral"

            [artifacts.artifact2]
            artifact_group = "group2"
            type = "target-neutral"
            artifact_deps = ["artifact1"]
        """
        )

        topology = BuildTopology(self.topology_path)

        # Stage1 has no inbound artifacts
        stage1_inbound = topology.get_inbound_artifacts("stage1")
        self.assertEqual(len(stage1_inbound), 0)

        # Stage2 depends on artifacts from stage1
        stage2_inbound = topology.get_inbound_artifacts("stage2")
        self.assertEqual(len(stage2_inbound), 1)
        self.assertIn("artifact1", stage2_inbound)

    def test_validate_missing_references(self):
        """Test validation catches missing references."""
        self.write_topology(
            """
            [build_stages.stage1]
            description = "Stage with missing group"
            artifact_groups = ["missing_group"]

            [artifact_groups.group1]
            description = "Group with missing dependency"
            type = "generic"
            artifact_group_deps = ["missing_dep"]

            [artifacts.artifact1]
            artifact_group = "missing_artifact_group"
            type = "target-neutral"
            artifact_deps = ["missing_artifact"]
        """
        )

        topology = BuildTopology(self.topology_path)
        errors = topology.validate_topology()

        self.assertGreater(len(errors), 0)
        self.assertTrue(any("missing_group" in e for e in errors))
        self.assertTrue(any("missing_dep" in e for e in errors))
        self.assertTrue(any("missing_artifact_group" in e for e in errors))
        self.assertTrue(any("missing_artifact" in e for e in errors))

    def test_validate_circular_dependencies(self):
        """Test validation catches circular dependencies."""
        self.write_topology(
            """
            [artifact_groups.group1]
            description = "Group 1"
            type = "generic"
            artifact_group_deps = ["group2"]

            [artifact_groups.group2]
            description = "Group 2"
            type = "generic"
            artifact_group_deps = ["group3"]

            [artifact_groups.group3]
            description = "Group 3"
            type = "generic"
            artifact_group_deps = ["group1"]
        """
        )

        topology = BuildTopology(self.topology_path)
        errors = topology.validate_topology()

        self.assertGreater(len(errors), 0)
        self.assertTrue(any("Circular dependency" in e for e in errors))

    def test_get_build_order(self):
        """Test getting the build order based on dependencies."""
        self.write_topology(
            """
            [build_stages.foundation]
            description = "Foundation"
            artifact_groups = ["base"]

            [build_stages.compiler]
            description = "Compiler"
            artifact_groups = ["llvm"]

            [build_stages.runtime]
            description = "Runtime"
            artifact_groups = ["hip"]

            [artifact_groups.base]
            description = "Base"
            type = "generic"

            [artifact_groups.llvm]
            description = "LLVM"
            type = "generic"
            artifact_group_deps = ["base"]

            [artifact_groups.hip]
            description = "HIP"
            type = "generic"
            artifact_group_deps = ["llvm"]
        """
        )

        topology = BuildTopology(self.topology_path)
        build_order = topology.get_build_order()

        # Foundation should come before compiler
        foundation_idx = build_order.index("foundation")
        compiler_idx = build_order.index("compiler")
        self.assertLess(foundation_idx, compiler_idx)

        # Compiler should come before runtime
        runtime_idx = build_order.index("runtime")
        self.assertLess(compiler_idx, runtime_idx)

    def test_topology_reverse_indexes(self):
        """Test reverse indexes across source sets, groups, artifacts, and stages."""
        self.write_topology(
            """
            [source_sets.base]
            description = "Base"
            submodules = ["base"]

            [source_sets.runtime]
            description = "Runtime"
            submodules = ["runtime"]

            [source_sets.tests]
            description = "Tests"
            submodules = ["tests"]

            [source_sets.unused]
            description = "Unused"
            submodules = ["unused"]

            [build_stages.foundation]
            description = "Foundation"
            artifact_groups = ["base"]

            [build_stages.runtime]
            description = "Runtime"
            artifact_groups = ["hip", "rocrtst"]

            [artifact_groups.base]
            description = "Base"
            type = "generic"
            source_sets = ["base"]

            [artifact_groups.hip]
            description = "HIP"
            type = "generic"
            source_sets = ["runtime"]

            [artifact_groups.rocrtst]
            description = "Runtime tests"
            type = "generic"
            source_sets = ["runtime", "tests"]

            [artifact_groups.future]
            description = "Future group"
            type = "generic"
            source_sets = ["base"]

            [artifacts.base-artifact]
            artifact_group = "base"
            type = "target-neutral"

            [artifacts.hip-artifact]
            artifact_group = "hip"
            type = "target-neutral"

            [artifacts.rocrtst-artifact]
            artifact_group = "rocrtst"
            type = "target-neutral"

            [artifacts.future-artifact]
            artifact_group = "future"
            type = "target-neutral"
        """
        )

        topology = BuildTopology(self.topology_path)

        self.assertEqual(
            topology.get_source_set_to_artifact_groups(),
            {
                "base": ["base", "future"],
                "runtime": ["hip", "rocrtst"],
                "tests": ["rocrtst"],
                "unused": [],
            },
        )
        self.assertEqual(
            topology.get_artifact_group_to_artifacts(),
            {
                "base": ["base-artifact"],
                "hip": ["hip-artifact"],
                "rocrtst": ["rocrtst-artifact"],
                "future": ["future-artifact"],
            },
        )
        self.assertEqual(
            topology.get_artifact_group_to_build_stages(),
            {
                "base": ["foundation"],
                "hip": ["runtime"],
                "rocrtst": ["runtime"],
                "future": [],
            },
        )
        self.assertEqual(
            topology.get_artifact_to_producer_stages(),
            {
                "base-artifact": ["foundation"],
                "hip-artifact": ["runtime"],
                "rocrtst-artifact": ["runtime"],
                "future-artifact": [],
            },
        )
        self.assertEqual(
            topology.get_stage_to_source_sets(),
            {
                "foundation": ["base"],
                "runtime": ["runtime", "tests"],
            },
        )
        self.assertEqual(
            topology.get_source_set_to_stages(),
            {
                "base": ["foundation"],
                "runtime": ["runtime"],
                "tests": ["runtime"],
                "unused": [],
            },
        )
        self.assertEqual(
            topology.get_submodule_to_source_set(),
            {
                "base": "base",
                "runtime": "runtime",
                "tests": "tests",
                "unused": "unused",
            },
        )

    def test_stage_source_set_indexes_filter_disabled_platforms(self):
        """Test stage/source set indexes respect platform disabled source sets."""
        self.write_topology(
            """
            [source_sets.common]
            description = "Common"
            submodules = ["common"]

            [source_sets.windows-only]
            description = "Windows-only"
            submodules = ["windows-only"]
            disable_platforms = ["linux"]

            [build_stages.runtime]
            description = "Runtime"
            artifact_groups = ["runtime"]

            [artifact_groups.runtime]
            description = "Runtime"
            type = "generic"
            source_sets = ["common", "windows-only"]

            [artifacts.runtime-artifact]
            artifact_group = "runtime"
            type = "target-neutral"
        """
        )

        topology = BuildTopology(self.topology_path)

        self.assertEqual(
            topology.get_stage_to_source_sets(),
            {"runtime": ["common", "windows-only"]},
        )
        self.assertEqual(
            topology.get_stage_to_source_sets(platform="linux"),
            {"runtime": ["common"]},
        )
        self.assertEqual(
            topology.get_source_set_to_stages(platform="linux"),
            {
                "common": ["runtime"],
                "windows-only": [],
            },
        )

    def test_get_dependency_graph(self):
        """Test generating dependency graph."""
        self.write_topology(
            """
            [build_stages.stage1]
            description = "Stage 1"
            artifact_groups = ["group1"]

            [artifact_groups.group1]
            description = "Group 1"
            type = "generic"

            [artifacts.artifact1]
            artifact_group = "group1"
            type = "target-neutral"
        """
        )

        topology = BuildTopology(self.topology_path)
        graph = topology.get_dependency_graph()

        self.assertIn("build_stages", graph)
        self.assertIn("artifact_groups", graph)
        self.assertIn("artifacts", graph)

        self.assertIn("stage1", graph["build_stages"])
        self.assertIn("group1", graph["artifact_groups"])
        self.assertIn("artifact1", graph["artifacts"])

        # Check stage details
        stage1_data = graph["build_stages"]["stage1"]
        self.assertEqual(stage1_data["type"], "generic")
        self.assertEqual(stage1_data["artifact_groups"], ["group1"])
        self.assertIn("produced_artifacts", stage1_data)
        self.assertIn("artifact1", stage1_data["produced_artifacts"])

    def test_invalid_stage_name(self):
        """Test handling of invalid stage name."""
        self.write_topology(
            """
            [build_stages.stage1]
            description = "Stage 1"
            artifact_groups = []
        """
        )

        topology = BuildTopology(self.topology_path)

        with self.assertRaises(ValueError) as context:
            topology.get_inbound_artifacts("nonexistent_stage")

        self.assertIn("not found", str(context.exception))

    def test_diamond_dependency_pattern(self):
        """Test diamond dependency pattern doesn't cause redundant processing."""
        self.write_topology(
            """
            [build_stages.stage1]
            description = "Stage 1"
            artifact_groups = ["group1"]

            [build_stages.stage2]
            description = "Stage 2"
            artifact_groups = ["group2"]

            [artifact_groups.group1]
            description = "Group 1"
            type = "generic"

            [artifact_groups.group2]
            description = "Group 2"
            type = "generic"
            artifact_group_deps = ["group1"]

            # Diamond pattern:
            #     A
            #    / \\
            #   B   C
            #    \\ /
            #     D
            [artifacts.D]
            artifact_group = "group1"
            type = "target-neutral"

            [artifacts.B]
            artifact_group = "group1"
            type = "target-neutral"
            artifact_deps = ["D"]

            [artifacts.C]
            artifact_group = "group1"
            type = "target-neutral"
            artifact_deps = ["D"]

            [artifacts.A]
            artifact_group = "group2"
            type = "target-neutral"
            artifact_deps = ["B", "C"]
        """
        )

        topology = BuildTopology(self.topology_path)

        # Stage2 should get D only once, not twice
        stage2_inbound = topology.get_inbound_artifacts("stage2")

        # Count how many times D appears (should be exactly once)
        d_count = list(stage2_inbound).count("D")
        self.assertEqual(d_count, 1, "D should appear exactly once in dependencies")

        # Should have all three dependencies B, C, D
        self.assertEqual(len(stage2_inbound), 3)
        self.assertIn("B", stage2_inbound)
        self.assertIn("C", stage2_inbound)
        self.assertIn("D", stage2_inbound)

    def test_group_dependencies_include_transitive_artifact_dependencies(self):
        """Test group deps include the artifact deps of artifacts they pull in."""
        self.write_topology(
            """
            [build_stages.producer]
            description = "Producer"
            artifact_groups = ["base"]

            [build_stages.consumer]
            description = "Consumer"
            artifact_groups = ["leaf"]

            [artifact_groups.base]
            description = "Base"
            type = "generic"

            [artifact_groups.leaf]
            description = "Leaf"
            type = "generic"
            artifact_group_deps = ["base"]

            [artifacts.toolchain-runtime]
            artifact_group = "base"
            type = "target-neutral"
            artifact_deps = ["toolchain-frontend"]

            [artifacts.toolchain-frontend]
            artifact_group = "base"
            type = "target-neutral"
            artifact_deps = ["toolchain-base"]

            [artifacts.toolchain-base]
            artifact_group = "base"
            type = "target-neutral"

            [artifacts.leaf-artifact]
            artifact_group = "leaf"
            type = "target-neutral"
        """
        )

        topology = BuildTopology(self.topology_path)

        consumer_inbound = topology.get_inbound_artifacts("consumer")
        self.assertIn("toolchain-runtime", consumer_inbound)
        self.assertIn("toolchain-frontend", consumer_inbound)
        self.assertIn("toolchain-base", consumer_inbound)

    def test_complex_dependency_chain(self):
        """Test complex dependency chain resolution."""
        self.write_topology(
            """
            [build_stages.foundation]
            artifact_groups = ["base"]
            description = "Foundation"

            [build_stages.compiler]
            artifact_groups = ["llvm"]
            description = "Compiler"

            [build_stages.runtime]
            artifact_groups = ["hip"]
            description = "Runtime"

            [build_stages.libraries]
            artifact_groups = ["math"]
            description = "Libraries"

            [artifact_groups.base]
            type = "generic"
            description = "Base"

            [artifact_groups.llvm]
            type = "generic"
            artifact_group_deps = ["base"]
            description = "LLVM"

            [artifact_groups.hip]
            type = "generic"
            artifact_group_deps = ["base", "llvm"]
            description = "HIP"

            [artifact_groups.math]
            type = "generic"
            artifact_group_deps = ["hip"]
            description = "Math"

            [artifacts.base-artifact]
            artifact_group = "base"
            type = "target-neutral"

            [artifacts.llvm-artifact]
            artifact_group = "llvm"
            type = "target-neutral"
            artifact_deps = ["base-artifact"]

            [artifacts.hip-artifact]
            artifact_group = "hip"
            type = "target-neutral"
            artifact_deps = ["base-artifact", "llvm-artifact"]

            [artifacts.math-artifact]
            artifact_group = "math"
            type = "target-neutral"
            artifact_deps = ["hip-artifact"]
        """
        )

        topology = BuildTopology(self.topology_path)

        # Libraries stage should need all upstream artifacts
        libs_inbound = topology.get_inbound_artifacts("libraries")
        self.assertIn("hip-artifact", libs_inbound)
        self.assertIn("llvm-artifact", libs_inbound)
        self.assertIn("base-artifact", libs_inbound)

        # Foundation stage should need nothing
        foundation_inbound = topology.get_inbound_artifacts("foundation")
        self.assertEqual(len(foundation_inbound), 0)

    def test_parse_disable_processors(self):
        """Test parsing disable_processors from TOML."""
        self.write_topology(
            """
            [artifacts.profiler]
            artifact_group = "profiler"
            type = "target-neutral"
            disable_processors = ["aarch64"]
        """
        )

        topology = BuildTopology(self.topology_path)
        artifact = topology.artifacts["profiler"]

        self.assertEqual(artifact.disable_processors, ["aarch64"])

    def test_is_artifact_disabled_on_processor(self):
        """Test is_artifact_disabled_on_processor method."""
        self.write_topology(
            """
            [artifacts.profiler]
            artifact_group = "profiler"
            type = "target-neutral"
            disable_processors = ["aarch64"]
        """
        )

        topology = BuildTopology(self.topology_path)
        artifact = topology.artifacts["profiler"]

        self.assertTrue(topology.is_artifact_disabled_on_processor(artifact, "aarch64"))
        self.assertFalse(topology.is_artifact_disabled_on_processor(artifact, "x86_64"))
        self.assertFalse(topology.is_artifact_disabled_on_processor(artifact, ""))

    def test_validate_invalid_disable_processor(self):
        """Test validation catches invalid processor names."""
        self.write_topology(
            """
            [artifacts.profiler]
            artifact_group = "profiler"
            type = "target-neutral"
            disable_processors = ["invalid_arch"]
        """
        )

        topology = BuildTopology(self.topology_path)
        errors = topology.validate_topology()

        self.assertTrue(
            any("invalid disable_processor" in e for e in errors),
            f"Expected processor validation error, got: {errors}",
        )

    def test_stage_features_skip_processor_disabled_artifacts(self):
        """Test get_stage_features excludes artifacts disabled on a processor."""
        self.write_topology(
            """
            [build_stages.profiler]
            description = "Profiler"
            artifact_groups = ["profiler"]

            [artifact_groups.profiler]
            description = "Profiler"
            type = "generic"

            [artifacts.profiler-sdk]
            artifact_group = "profiler"
            type = "target-neutral"
            feature_name = "PROFILER_SDK"
            feature_group = "PROFILER"

            [artifacts.rocprofiler-systems]
            artifact_group = "profiler"
            type = "target-neutral"
            feature_name = "ROCPROFSYS"
            feature_group = "PROFILER"
            disable_processors = ["aarch64"]
        """
        )

        topology = BuildTopology(self.topology_path)

        features = get_stage_features(topology, "profiler", processor_name="aarch64")
        self.assertNotIn("ROCPROFSYS", features)
        self.assertIn("PROFILER_SDK", features)

        features = get_stage_features(topology, "profiler", processor_name="x86_64")
        self.assertIn("ROCPROFSYS", features)
        self.assertIn("PROFILER_SDK", features)

    def test_generates_disable_processors_feature(self):
        """Test generated CMake includes DISABLE_PROCESSORS."""
        self.write_topology(
            """
            [build_stages.profiler]
            description = "Profiler"
            artifact_groups = ["profiler"]

            [artifact_groups.profiler]
            description = "Profiler"
            type = "generic"

            [artifacts.rocprofiler-systems]
            artifact_group = "profiler"
            type = "target-neutral"
            feature_name = "ROCPROFSYS"
            feature_group = "PROFILER"
            disable_processors = ["aarch64"]
        """
        )

        topology = BuildTopology(self.topology_path)
        output = StringIO()
        generate_feature_declarations(topology, output)
        cmake = output.getvalue()

        self.assertIn("DISABLE_PROCESSORS aarch64", cmake)


class ExtractSourcePathFromPathTest(unittest.TestCase):
    """Tests for source_path extraction from file paths."""

    def test_projects_path(self):
        self.assertEqual(
            BuildTopology.extract_source_path_from_path("projects/rocblas/src/foo.cpp"),
            "rocblas",
        )

    def test_shared_path(self):
        self.assertEqual(
            BuildTopology.extract_source_path_from_path(
                "shared/rocroller/include/bar.hpp"
            ),
            "rocroller",
        )

    def test_dnn_providers_path(self):
        self.assertEqual(
            BuildTopology.extract_source_path_from_path(
                "dnn-providers/miopen-provider/src/baz.cpp"
            ),
            "miopen-provider",
        )

    def test_bindings_path(self):
        self.assertEqual(
            BuildTopology.extract_source_path_from_path("bindings/fortran/hip/hip.F90"),
            "fortran",
        )

    def test_root_file_returns_none(self):
        self.assertIsNone(BuildTopology.extract_source_path_from_path("CMakeLists.txt"))


class GetArtifactsForSourcePathTest(unittest.TestCase):
    """Tests for artifact lookup by source_path."""

    def setUp(self):
        self.topology = get_topology()

    def test_rocblas_maps_to_blas(self):
        self.assertEqual(
            self.topology.get_artifacts_for_source_path("rocblas"), ["blas"]
        )

    def test_hipblas_maps_to_blas(self):
        self.assertEqual(
            self.topology.get_artifacts_for_source_path("hipblas"), ["blas"]
        )

    def test_rocrand_maps_to_rand(self):
        self.assertEqual(
            self.topology.get_artifacts_for_source_path("rocrand"), ["rand"]
        )

    def test_unknown_source_path_returns_empty(self):
        self.assertEqual(
            self.topology.get_artifacts_for_source_path("unknown-source-path"), []
        )

    def test_shared_source_path_multiple_artifacts(self):
        # primbench is used by both rand and prim
        artifacts = self.topology.get_artifacts_for_source_path("primbench")
        self.assertIn("rand", artifacts)
        self.assertIn("prim", artifacts)


class GetArtifactsForPathTest(unittest.TestCase):
    """Tests for artifact lookup by full file path."""

    def setUp(self):
        self.topology = get_topology()

    def test_rocblas_maps_to_blas(self):
        self.assertEqual(
            self.topology.get_artifacts_for_path("projects/rocblas/src/foo.cpp"),
            ["blas"],
        )

    def test_rocfft_maps_to_fft(self):
        self.assertEqual(
            self.topology.get_artifacts_for_path("projects/rocfft/src/kernel.cpp"),
            ["fft"],
        )

    def test_shared_rocroller_maps_to_blas(self):
        self.assertEqual(
            self.topology.get_artifacts_for_path("shared/rocroller/src/foo.cpp"),
            ["blas"],
        )

    def test_shared_primbench_maps_to_multiple(self):
        artifacts = self.topology.get_artifacts_for_path("shared/primbench/bench.hpp")
        self.assertIn("rand", artifacts)
        self.assertIn("prim", artifacts)

    def test_runtime_fortran_bindings_map_to_runtime_fortran(self):
        for path in (
            "bindings/fortran/hip/hip.F90",
            "bindings/fortran/roctx/CMakeLists.txt",
        ):
            with self.subTest(path=path):
                self.assertEqual(
                    self.topology.get_artifacts_for_path(path), ["runtime-fortran"]
                )

    def test_unknown_path_returns_empty(self):
        self.assertEqual(
            self.topology.get_artifacts_for_path("cmake/FindHIP.cmake"), []
        )


class ParseChangedPathTest(unittest.TestCase):
    """Tests for parsing changed paths into submodule and subpath."""

    def test_simple_path(self):
        submodule, subpath = BuildTopology.parse_changed_path(
            "rocm-libraries/projects/rocblas/foo.cpp"
        )
        self.assertEqual(submodule, "rocm-libraries")
        self.assertEqual(subpath, "projects/rocblas/foo.cpp")

    def test_single_component(self):
        submodule, subpath = BuildTopology.parse_changed_path("rocm-libraries")
        self.assertEqual(submodule, "rocm-libraries")
        self.assertEqual(subpath, "")


class SourceSetsWithSourcePathsTest(unittest.TestCase):
    """Tests for source sets containing source_paths."""

    def setUp(self):
        self.topology = get_topology()

    def test_returns_rocm_libraries(self):
        self.assertIn(
            "rocm-libraries", self.topology.get_source_sets_with_source_paths()
        )

    def test_returns_rocm_systems(self):
        self.assertIn("rocm-systems", self.topology.get_source_sets_with_source_paths())


class SourcePathsInSyncTest(unittest.TestCase):
    """Verify BUILD_TOPOLOGY.toml source_paths match CMakeLists.txt."""

    def test_cmake_source_paths_in_topology(self):
        topology = get_topology()
        topology_source_paths = set()
        for artifact in topology.artifacts.values():
            topology_source_paths.update(artifact.source_paths)

        cmake_source_paths = self._extract_cmake_source_paths()
        missing = cmake_source_paths - topology_source_paths
        self.assertEqual(
            missing,
            set(),
            f"Source paths in CMakeLists.txt but not BUILD_TOPOLOGY.toml: {sorted(missing)}",
        )

    def _extract_cmake_source_paths(self) -> set[str]:
        source_paths: set[str] = set()
        patterns = [
            re.compile(
                r'EXTERNAL_SOURCE_DIR\s+"?\$\{THEROCK_ROCM_LIBRARIES_SOURCE_DIR\}'
                r"/(?:projects|shared|dnn-providers)/([a-zA-Z0-9_-]+)"
            ),
            re.compile(
                r'EXTERNAL_SOURCE_DIR\s+"?\$\{THEROCK_ROCM_SYSTEMS_SOURCE_DIR\}'
                r"/(?:projects|shared|bindings)/([a-zA-Z0-9_-]+)"
            ),
        ]
        for cmake_file in REPO_ROOT.rglob("CMakeLists.txt"):
            rel_path = cmake_file.relative_to(REPO_ROOT)
            if any(
                part in ("rocm-libraries", "rocm-systems", "build", ".git")
                for part in rel_path.parts
            ):
                continue
            try:
                content = cmake_file.read_text()
            except (OSError, UnicodeError):
                continue
            for pattern in patterns:
                for match in pattern.finditer(content):
                    source_paths.add(match.group(1))
        return source_paths


class RealTopologyTest(unittest.TestCase):
    """Assertions against the repo's actual BUILD_TOPOLOGY.toml."""

    def test_cv_libs_has_a_dedicated_build_stage(self):
        topology = get_topology()

        compiler_artifacts = topology.get_produced_artifacts("compiler-runtime")
        self.assertNotIn("rpp", compiler_artifacts)

        cv_libs_artifacts = topology.get_produced_artifacts("cv-libs")
        self.assertEqual(cv_libs_artifacts, {"rpp"})
        cv_libs_inbound = topology.get_inbound_artifacts("cv-libs")
        self.assertIn("base", cv_libs_inbound)
        self.assertIn("sysdeps", cv_libs_inbound)

    def test_comm_libs_inbound_includes_emulation_artifacts(self):
        topology = get_topology()
        comm_libs_inbound = topology.get_inbound_artifacts("comm-libs")
        self.assertIn("rocjitsu", comm_libs_inbound)
        self.assertIn("rocjitsu-hotswap", comm_libs_inbound)

    def test_cv_libs_artifacts_declare_foundation_stage_deps(self):
        # Stage selection must include the producers of inbound artifacts.
        # Regression for https://github.com/ROCm/rocm-systems/issues/11198.
        topology = get_topology()
        cv_libs_inbound = topology.get_inbound_artifacts("cv-libs")
        self.assertIn("base", cv_libs_inbound)
        self.assertIn("sysdeps", cv_libs_inbound)

        self.assertEqual(topology.get_stage_for_artifact("base"), "compiler-runtime")
        self.assertEqual(topology.get_stage_for_artifact("sysdeps"), "compiler-runtime")

        stages = topology.get_stages_for_artifacts(["rpp"])
        self.assertIn("compiler-runtime", stages)
        self.assertIn("cv-libs", stages)

    def test_hipkernelprovider_is_split_per_arch(self):
        # rocKE ships per-arch AOT bundles under engines/arch_content/rocke/<arch>,
        # so hipkernelprovider must stay target-specific and kpack-split; reverting
        # either drops the per-arch bundles from the device artifacts.
        topology = get_topology()
        hkp = topology.artifacts["hipkernelprovider"]
        self.assertEqual(hkp.type, "target-specific")
        self.assertIn("hipkernelprovider", hkp.split_databases)


class GetArtifactsConsumingTest(unittest.TestCase):
    """The reverse of artifact_deps, against the real BUILD_TOPOLOGY.toml."""

    def setUp(self):
        self.topology = get_topology()

    def test_a_leaf_artifact_reaches_only_itself(self):
        """Seeds are always included; nothing declares rdc as a dependency."""
        self.assertEqual(self.topology.get_artifacts_consuming(["rdc"]), {"rdc"})

    def test_consumers_are_reached_transitively(self):
        """Consumers of consumers count too, so the closure is strictly larger
        than core-hip plus its direct dependents."""
        direct = {
            name
            for name, artifact in self.topology.artifacts.items()
            if "core-hip" in artifact.artifact_deps
        }
        reached = self.topology.get_artifacts_consuming(["core-hip"])
        self.assertTrue(reached.issuperset(direct | {"core-hip"}))
        self.assertGreater(len(reached), len(direct) + 1)

    def test_no_artifacts_reaches_nothing(self):
        self.assertEqual(self.topology.get_artifacts_consuming([]), set())


class GetStagesRequiredForSubprojectsTest(unittest.TestCase):
    """The build scope of a change, against the real BUILD_TOPOLOGY.toml."""

    def setUp(self):
        self.topology = get_topology()

    def _stages(self, *projects):
        return self.topology.get_stages_required_for_subprojects(list(projects)).stages

    def test_scope_is_the_consumer_closure_plus_its_dependencies(self):
        for project, expected in {
            # Nothing consumes rdc, so the scope stops at its dependencies.
            "projects/rdc": {"compiler-runtime", "dctools-core"},
            # Why this method exists: core-hip's consumers are every stage.
            "projects/hip": self.topology.get_all_stage_names(),
        }.items():
            with self.subTest(project=project):
                self.assertEqual(self._stages(project), expected)

    def test_partial_fan_out_is_neither_a_leaf_nor_everything(self):
        """The scope a hardcoded "build everything" list cannot express."""
        self.assertTrue(
            self._stages("projects/rdc")
            < self._stages("projects/amdsmi")
            < self.topology.get_all_stage_names()
        )

    def test_unresolvable_subprojects_are_reported_not_dropped(self):
        """Else a narrow scope is indistinguishable from a misread diff."""
        scope = self.topology.get_stages_required_for_subprojects(
            ["projects/rdc", "projects/nope"]
        )
        self.assertEqual(scope.unresolved, ("projects/nope",))
        self.assertEqual(scope.stages, {"compiler-runtime", "dctools-core"})

    def test_an_empty_scope_when_nothing_resolves(self):
        for projects, unresolved in [(["projects/nope"], ("projects/nope",)), ([], ())]:
            with self.subTest(projects=projects):
                scope = self.topology.get_stages_required_for_subprojects(projects)
                self.assertEqual(scope.stages, frozenset())
                self.assertEqual(scope.artifacts, frozenset())
                self.assertEqual(scope.unresolved, unresolved)

    def test_several_subprojects_union_their_scopes(self):
        self.assertEqual(
            self._stages("projects/rdc", "projects/rpp"),
            self._stages("projects/rdc") | self._stages("projects/rpp"),
        )

    def test_a_shared_source_path_seeds_every_artifact_it_builds(self):
        """The 1:1 alias map keeps only the first artifact and drops the rest."""
        for source_path in ["amdgpu-windows-interop", "primbench"]:
            with self.subTest(source_path=source_path):
                artifacts = self.topology.get_artifacts_for_source_path(source_path)
                self.assertGreater(len(artifacts), 1, "not a shared source path")
                scope = self.topology.get_stages_required_for_subprojects([source_path])
                self.assertTrue(set(artifacts) <= scope.artifacts)

    def test_cuid_is_scoped_to_amdsmi(self):
        """core/CMakeLists.txt builds amdsmi from shared/cuid.

        SourcePathsInSyncTest only checks EXTERNAL_SOURCE_DIR against the
        CMakeLists.txt files, so an ADDITIONAL_SOURCE_INPUTS path like this one
        has to be kept in source_paths deliberately. Without it shared/cuid
        resolves to nothing, and a caller that reads an unresolved scope as
        "build everything" silently loses the narrowing.
        """
        scope = self.topology.get_stages_required_for_subprojects(["shared/cuid"])
        self.assertEqual(scope.unresolved, ())
        self.assertIn("core-amdsmi", scope.artifacts)
        self.assertEqual(scope.stages, self._stages("projects/amdsmi"))


class IsAnySubprojectEnabledOnPlatformTest(unittest.TestCase):
    """Platform gating, against the real BUILD_TOPOLOGY.toml."""

    def setUp(self):
        self.topology = get_topology()

    def test_windows_gating(self):
        for projects, expected in [
            (["projects/rdc"], False),  # linux-only
            (["projects/hip"], True),  # cross-platform
            (["projects/rdc", "projects/hip"], True),  # one enabled is enough
            (["projects/nope"], True),  # unknown: never skip on a guess
            ([], False),
            # Shared source path: core-runtime is windows-gated behind a flag
            # but core-hip is not, so windows cannot be skipped.
            (["amdgpu-windows-interop"], True),
            # Not a source path, so this exercises the alias-map fallback.
            (["core-amdsmi"], False),
            # shared/cuid builds amdsmi, which is linux-only.
            (["shared/cuid"], False),
        ]:
            with self.subTest(projects=projects):
                self.assertIs(
                    self.topology.is_any_subproject_enabled_on_platform(
                        projects, "windows"
                    ),
                    expected,
                )

    def test_a_flag_gated_artifact_alone_does_not_skip_the_platform(self):
        """disable_platforms_if_flags_not_set is not a decision this can make.

        core-runtime carries { windows = "HSA_WINDOWS_SHARED_RUNTIME" } and is
        the only artifact rocr-runtime and rocminfo resolve to. Reading that
        gate as "disabled" would skip Windows for every change to either, which
        is a silent loss of Windows coverage on two core projects.
        """
        for project in ["projects/rocr-runtime", "projects/rocminfo"]:
            with self.subTest(project=project):
                artifacts, _ = self.topology._resolve_subprojects_to_artifacts(
                    [project]
                )
                self.assertEqual(artifacts, {"core-runtime"})
                self.assertTrue(
                    self.topology.is_artifact_disabled_on_platform(
                        self.topology.artifacts["core-runtime"], "windows"
                    ),
                    "expected core-runtime to be flag-gated on windows",
                )
                self.assertIs(
                    self.topology.is_any_subproject_enabled_on_platform(
                        [project], "windows"
                    ),
                    True,
                )

    def test_a_shared_source_path_is_skippable_only_if_all_artifacts_are(self):
        """Resolving to one arbitrary artifact would skip a platform too eagerly."""
        for source_path in ["amdgpu-windows-interop", "primbench"]:
            for platform in ["windows", "linux"]:
                with self.subTest(source_path=source_path, platform=platform):
                    artifacts = self.topology.get_artifacts_for_source_path(source_path)
                    self.assertGreater(len(artifacts), 1, "not a shared source path")
                    self.assertIs(
                        self.topology.is_any_subproject_enabled_on_platform(
                            [source_path], platform
                        ),
                        any(
                            platform
                            not in self.topology.artifacts[name].disable_platforms
                            for name in artifacts
                        ),
                    )


if __name__ == "__main__":
    unittest.main()
