#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for stage impact analysis."""

import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

# build_tools/github_actions/tests -> build_tools
sys.path.insert(0, os.fspath(Path(__file__).parent.parent.parent))

from _therock_utils.build_topology import BuildTopology, get_topology
from github_actions.stage_impact import (
    analyze_stage_impact,
    artifacts_consuming,
    stages_affected_by_subprojects,
    stages_required_for_subprojects,
    subprojects_enabled_on_platform,
)


class StageImpactTest(unittest.TestCase):
    """Test cases for stage impact analysis."""

    def setUp(self):
        """Set up test fixtures."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".toml", delete=False
        ) as temp_file:
            self.topology_path = temp_file.name

    def tearDown(self):
        """Clean up test fixtures."""
        if os.path.exists(self.topology_path):
            os.unlink(self.topology_path)

    def write_topology(self, content: str) -> None:
        """Write topology content to temp file."""
        with open(self.topology_path, "w", encoding="utf-8") as f:
            f.write(textwrap.dedent(content))

    def test_rocm_libraries_maps_to_math_libs(self):
        """A rocm-libraries submodule change should impact math-libs."""
        self.write_topology(
            """
            [source_sets.rocm-libraries]
            description = "ROCm libraries"
            submodules = ["rocm-libraries"]

            [artifact_groups.math-libs]
            description = "Math libs"
            type = "per-arch"
            source_sets = ["rocm-libraries"]

            [build_stages.math-libs]
            description = "Math libs stage"
            artifact_groups = ["math-libs"]
            type = "per-arch"

            [artifacts.prim]
            artifact_group = "math-libs"
            type = "target-specific"
            """
        )

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(["rocm-libraries"], topology=topology)

        self.assertEqual(result.changed_inputs, ("rocm-libraries",))
        self.assertIn("rocm-libraries", result.matched_source_sets)
        self.assertIn("math-libs", result.impacted_artifact_groups)
        self.assertIn("math-libs", result.rebuild_stages)
        self.assertFalse(result.full_rebuild_required)
        self.assertEqual(result.unmatched_inputs, ())

    def test_llvm_project_maps_to_compiler_runtime(self):
        """An llvm-project submodule change should impact compiler-runtime."""
        self.write_topology(
            """
            [source_sets.compilers]
            description = "Compiler toolchain submodules"
            submodules = ["llvm-project", "HIPIFY", "spirv-llvm-translator"]

            [artifact_groups.compiler]
            description = "Compiler"
            type = "generic"
            source_sets = ["compilers"]

            [build_stages.compiler-runtime]
            description = "Compiler runtime"
            artifact_groups = ["compiler"]

            [artifacts.amd-llvm]
            artifact_group = "compiler"
            type = "target-neutral"
            """
        )

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(["llvm-project"], topology=topology)

        self.assertEqual(result.changed_inputs, ("llvm-project",))
        self.assertIn("compilers", result.matched_source_sets)
        self.assertIn("compiler", result.impacted_artifact_groups)
        self.assertIn("compiler-runtime", result.rebuild_stages)
        self.assertFalse(result.full_rebuild_required)
        self.assertEqual(result.unmatched_inputs, ())

    def write_narrow_topology(self) -> None:
        """Topology with several independent stages for narrow-impact tests."""
        self.write_topology(
            """
            [source_sets.compilers]
            description = "Compiler toolchain submodules"
            submodules = ["llvm-project"]

            [source_sets.rocm-libraries]
            description = "ROCm libraries"
            submodules = ["rocm-libraries"]

            [source_sets.amd-mesa]
            description = "ROCm media submodules"
            submodules = ["amd-mesa"]
            disable_platforms = ["windows"]

            [source_sets.debug-tools]
            description = "ROCm debug tools"
            submodules = ["rocgdb"]

            [artifact_groups.compiler]
            description = "Compiler"
            type = "generic"
            source_sets = ["compilers"]

            [artifact_groups.math-libs]
            description = "Math libs"
            type = "per-arch"
            source_sets = ["rocm-libraries"]

            [artifact_groups.media-libs]
            description = "Media libs"
            type = "generic"
            source_sets = ["amd-mesa"]

            [artifact_groups.debug-tools]
            description = "Debug tools"
            type = "generic"
            source_sets = ["debug-tools"]

            [build_stages.compiler-runtime]
            description = "Compiler runtime"
            artifact_groups = ["compiler"]

            [build_stages.math-libs]
            description = "Math libs"
            artifact_groups = ["math-libs"]
            type = "per-arch"

            [build_stages.media-libs]
            description = "Media libs"
            artifact_groups = ["media-libs"]

            [build_stages.debug-tools]
            description = "Debug tools"
            artifact_groups = ["debug-tools"]

            [artifacts.amd-llvm]
            artifact_group = "compiler"
            type = "target-neutral"

            [artifacts.prim]
            artifact_group = "math-libs"
            type = "target-specific"

            [artifacts.rocdecode]
            artifact_group = "media-libs"
            type = "target-neutral"

            [artifacts.rocgdb]
            artifact_group = "debug-tools"
            type = "target-neutral"
            """
        )

    def test_rocm_libraries_is_narrow(self):
        """rocm-libraries should only rebuild math-libs, not every stage."""
        self.write_narrow_topology()

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(["rocm-libraries"], topology=topology)

        self.assertFalse(result.full_rebuild_required)
        self.assertEqual(result.matched_source_sets, ("rocm-libraries",))
        self.assertEqual(result.impacted_artifact_groups, ("math-libs",))
        self.assertEqual(result.rebuild_stages, ("math-libs",))
        self.assertEqual(
            result.copy_stages,
            ("compiler-runtime", "debug-tools", "media-libs"),
        )
        self.assertEqual(result.unmatched_inputs, ())

    def test_amd_mesa_is_narrow(self):
        """amd-mesa should only rebuild media-libs, not every stage."""
        self.write_narrow_topology()

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(["amd-mesa"], topology=topology, platform="linux")

        self.assertFalse(result.full_rebuild_required)
        self.assertEqual(result.matched_source_sets, ("amd-mesa",))
        self.assertEqual(result.impacted_artifact_groups, ("media-libs",))
        self.assertEqual(result.rebuild_stages, ("media-libs",))
        self.assertEqual(
            result.copy_stages,
            ("compiler-runtime", "debug-tools", "math-libs"),
        )
        self.assertEqual(result.unmatched_inputs, ())

    def test_rocgdb_is_narrow(self):
        """rocgdb should only rebuild debug-tools, not every stage."""
        self.write_narrow_topology()

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(["rocgdb"], topology=topology)

        self.assertFalse(result.full_rebuild_required)
        self.assertEqual(result.matched_source_sets, ("debug-tools",))
        self.assertEqual(result.impacted_artifact_groups, ("debug-tools",))
        self.assertEqual(result.rebuild_stages, ("debug-tools",))
        self.assertEqual(
            result.copy_stages,
            ("compiler-runtime", "math-libs", "media-libs"),
        )
        self.assertEqual(result.unmatched_inputs, ())

    def test_unknown_input_forces_full_fallback(self):
        """Unknown input should force a conservative full-CI fallback."""
        self.write_topology(
            """
            [source_sets.rocm-libraries]
            description = "ROCm libraries"
            submodules = ["rocm-libraries"]
            """
        )

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(["some-random-dir"], topology=topology)

        self.assertEqual(result.changed_inputs, ("some-random-dir",))
        self.assertTrue(result.full_rebuild_required)
        self.assertIn("some-random-dir", result.unmatched_inputs)
        self.assertGreaterEqual(len(result.rebuild_stages), 0)

    def test_topology_file_change_forces_full_fallback(self):
        """A BUILD_TOPOLOGY.toml change should force full CI fallback."""
        self.write_topology(
            """
            [source_sets.rocm-libraries]
            description = "ROCm libraries"
            submodules = ["rocm-libraries"]
            """
        )

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(["BUILD_TOPOLOGY.toml"], topology=topology)

        self.assertEqual(result.changed_inputs, ("BUILD_TOPOLOGY.toml",))
        self.assertTrue(result.full_rebuild_required)
        self.assertIn("BUILD_TOPOLOGY.toml", result.reasons[0])

    def test_build_tools_change_forces_full_fallback(self):
        """A build_tools change should force full CI fallback."""
        self.write_topology(
            """
            [source_sets.rocm-libraries]
            description = "ROCm libraries"
            submodules = ["rocm-libraries"]
            """
        )

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(
            ["build_tools/github_actions/foo.py"], topology=topology
        )

        self.assertEqual(result.changed_inputs, ("build_tools/github_actions/foo.py",))
        self.assertTrue(result.full_rebuild_required)
        self.assertIn("build_tools/github_actions/foo.py", result.reasons[0])

    def test_multiple_inputs_deduplicate_impacted_stages(self):
        """Multiple changed inputs should union their impacted stages without duplicates."""
        self.write_topology(
            """
            [source_sets.compilers]
            description = "Compiler toolchain submodules"
            submodules = ["llvm-project"]

            [source_sets.rocm-libraries]
            description = "ROCm libraries"
            submodules = ["rocm-libraries"]

            [artifact_groups.compiler]
            description = "Compiler"
            type = "generic"
            source_sets = ["compilers"]

            [artifact_groups.math-libs]
            description = "Math libs"
            type = "per-arch"
            source_sets = ["rocm-libraries"]

            [build_stages.compiler-runtime]
            description = "Compiler runtime"
            artifact_groups = ["compiler"]

            [build_stages.math-libs]
            description = "Math libs"
            artifact_groups = ["math-libs"]
            type = "per-arch"

            [artifacts.amd-llvm]
            artifact_group = "compiler"
            type = "target-neutral"

            [artifacts.prim]
            artifact_group = "math-libs"
            type = "target-specific"
            """
        )

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(
            ["rocm-libraries", "llvm-project"], topology=topology
        )

        self.assertFalse(result.full_rebuild_required)
        self.assertEqual(
            set(result.matched_source_sets), {"compilers", "rocm-libraries"}
        )
        self.assertEqual(set(result.rebuild_stages), {"compiler-runtime", "math-libs"})
        self.assertEqual(len(result.rebuild_stages), 2)

    def test_platform_disabled_source_set_is_ignored(self):
        """Source sets disabled for the target platform should not contribute."""
        self.write_topology(
            """
            [source_sets.common]
            description = "Common"
            submodules = ["common"]

            [source_sets.windows-only]
            description = "Windows-only"
            submodules = ["windows-only"]
            disable_platforms = ["linux"]

            [artifact_groups.runtime]
            description = "Runtime"
            type = "generic"
            source_sets = ["common", "windows-only"]

            [build_stages.runtime]
            description = "Runtime"
            artifact_groups = ["runtime"]

            [artifacts.runtime-artifact]
            artifact_group = "runtime"
            type = "target-neutral"
            """
        )

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(
            ["windows-only"], topology=topology, platform="linux"
        )

        self.assertTrue(result.full_rebuild_required)
        self.assertEqual(result.matched_source_sets, ())
        self.assertIn("windows-only", result.unmatched_inputs)

    def write_nested_path_topology(self) -> None:
        self.write_topology(
            """
            [source_sets.compilers]
            description = "Compiler toolchain submodules"
            submodules = ["llvm-project", "HIPIFY"]
            path_prefixes = ["compiler/amd-llvm", "compiler/hipify"]

            [source_sets.math-libs]
            description = "Math libraries"
            submodules = ["libhipcxx"]
            path_prefixes = ["math-libs/libhipcxx"]

            [artifact_groups.compiler]
            description = "Compiler"
            type = "generic"
            source_sets = ["compilers"]

            [artifact_groups.math-libs]
            description = "Math libs"
            type = "per-arch"
            source_sets = ["math-libs"]

            [build_stages.compiler-runtime]
            description = "Compiler runtime"
            artifact_groups = ["compiler"]

            [build_stages.math-libs]
            description = "Math libs"
            artifact_groups = ["math-libs"]
            type = "per-arch"

            [artifacts.amd-llvm]
            artifact_group = "compiler"
            type = "target-neutral"

            [artifacts.prim]
            artifact_group = "math-libs"
            type = "target-specific"
            """
        )

    def test_nested_math_libs_path_maps_to_math_libs(self):
        self.write_nested_path_topology()

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(
            ["math-libs/libhipcxx/include/foo.hpp"],
            topology=topology,
        )

        self.assertFalse(result.full_rebuild_required)
        self.assertIn("math-libs", result.matched_source_sets)
        self.assertIn("math-libs", result.impacted_artifact_groups)
        self.assertIn("math-libs", result.rebuild_stages)

    def test_nested_hipify_path_maps_to_compiler_runtime(self):
        self.write_nested_path_topology()

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(
            ["compiler/hipify/src/foo.cpp"],
            topology=topology,
        )

        self.assertFalse(result.full_rebuild_required)
        self.assertIn("compilers", result.matched_source_sets)
        self.assertIn("compiler-runtime", result.rebuild_stages)

    def test_nested_compiler_path_maps_to_compiler_runtime(self):
        self.write_nested_path_topology()

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(
            ["compiler/amd-llvm/lib/Target/AMDGPU/foo.cpp"],
            topology=topology,
        )

        self.assertFalse(result.full_rebuild_required)
        self.assertIn("compilers", result.matched_source_sets)
        self.assertIn("compiler", result.impacted_artifact_groups)
        self.assertIn("compiler-runtime", result.rebuild_stages)

    def test_stage_impact_result_shape(self):
        self.write_topology(
            """
            [source_sets.rocm-libraries]
            description = "ROCm libraries"
            submodules = ["rocm-libraries"]

            [artifact_groups.math-libs]
            description = "Math libs"
            type = "per-arch"
            source_sets = ["rocm-libraries"]

            [build_stages.math-libs]
            description = "Math libs stage"
            artifact_groups = ["math-libs"]
            type = "per-arch"

            [artifacts.prim]
            artifact_group = "math-libs"
            type = "target-specific"
            """
        )

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(["rocm-libraries"], topology=topology)

        payload = result.to_dict()
        self.assertEqual(
            set(payload.keys()),
            {
                "changed_inputs",
                "matched_source_sets",
                "impacted_artifact_groups",
                "rebuild_stages",
                "copy_stages",
                "full_rebuild_required",
                "reasons",
                "unmatched_inputs",
                "impacted_artifacts",
                "reusable_artifacts",
                "artifact_level_analysis",
            },
        )
        self.assertEqual(payload["changed_inputs"], ("rocm-libraries",))
        self.assertEqual(payload["reasons"], ())
        self.assertEqual(payload["unmatched_inputs"], ())
        self.assertEqual(payload["matched_source_sets"], ("rocm-libraries",))
        self.assertFalse(payload["full_rebuild_required"])


class ArtifactLevelAnalysisTest(unittest.TestCase):
    """Test cases for granular artifact-level analysis."""

    def setUp(self):
        """Set up test fixtures."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".toml", delete=False
        ) as temp_file:
            self.topology_path = temp_file.name

    def tearDown(self):
        """Clean up test fixtures."""
        if os.path.exists(self.topology_path):
            os.unlink(self.topology_path)

    def write_topology(self, content: str) -> None:
        """Write topology content to temp file."""
        with open(self.topology_path, "w", encoding="utf-8") as f:
            f.write(textwrap.dedent(content))

    def write_math_libs_topology(self) -> None:
        """Write a topology with multiple math-libs artifacts."""
        self.write_topology(
            """
            [source_sets.rocm-libraries]
            description = "ROCm libraries"
            submodules = ["rocm-libraries"]

            [artifact_groups.math-libs]
            description = "Math libs"
            type = "per-arch"
            source_sets = ["rocm-libraries"]

            [build_stages.math-libs]
            description = "Math libs stage"
            artifact_groups = ["math-libs"]
            type = "per-arch"

            [artifacts.blas]
            artifact_group = "math-libs"
            type = "target-specific"
            source_paths = ["rocblas", "hipblas"]

            [artifacts.fft]
            artifact_group = "math-libs"
            type = "target-specific"
            source_paths = ["rocfft", "hipfft"]

            [artifacts.prim]
            artifact_group = "math-libs"
            type = "target-specific"
            source_paths = ["rocprim", "hipcub", "rocthrust"]

            [artifacts.rand]
            artifact_group = "math-libs"
            type = "target-specific"
            source_paths = ["rocrand", "hiprand"]
            """
        )

    def test_rocblas_change_identifies_blas_artifact(self):
        """A rocblas change should identify blas as impacted artifact."""
        self.write_math_libs_topology()

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(
            ["rocm-libraries/projects/rocblas/src/foo.cpp"],
            topology=topology,
        )

        self.assertFalse(result.full_rebuild_required)
        self.assertTrue(result.artifact_level_analysis)
        self.assertIn("blas", result.impacted_artifacts)
        # Other artifacts should be reusable
        self.assertIn("fft", result.reusable_artifacts)
        self.assertIn("prim", result.reusable_artifacts)
        self.assertIn("rand", result.reusable_artifacts)

    def test_multiple_project_changes(self):
        """Multiple project changes should identify multiple impacted artifacts."""
        self.write_math_libs_topology()

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(
            [
                "rocm-libraries/projects/rocblas/src/foo.cpp",
                "rocm-libraries/projects/rocfft/src/bar.cpp",
            ],
            topology=topology,
        )

        self.assertFalse(result.full_rebuild_required)
        self.assertTrue(result.artifact_level_analysis)
        self.assertIn("blas", result.impacted_artifacts)
        self.assertIn("fft", result.impacted_artifacts)
        # prim and rand should still be reusable
        self.assertIn("prim", result.reusable_artifacts)
        self.assertIn("rand", result.reusable_artifacts)

    def test_shared_change_disables_artifact_analysis(self):
        """A shared/ change should disable artifact-level analysis."""
        self.write_math_libs_topology()

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(
            ["rocm-libraries/shared/common.hpp"],
            topology=topology,
        )

        self.assertFalse(result.full_rebuild_required)
        # Artifact-level analysis should NOT be enabled due to conservative fallback
        self.assertFalse(result.artifact_level_analysis)
        self.assertEqual(result.impacted_artifacts, ())
        self.assertEqual(result.reusable_artifacts, ())

    def test_submodule_root_disables_artifact_analysis(self):
        """A submodule root (no subpath) should not enable artifact analysis."""
        self.write_math_libs_topology()

        topology = BuildTopology(self.topology_path)
        # Just the submodule name, no specific file path
        result = analyze_stage_impact(
            ["rocm-libraries"],
            topology=topology,
        )

        self.assertFalse(result.full_rebuild_required)
        # Cannot do artifact-level analysis without specific file paths
        self.assertFalse(result.artifact_level_analysis)

    def test_non_rocm_libraries_no_artifact_analysis(self):
        """Non-rocm-libraries changes should not enable artifact analysis."""
        self.write_topology(
            """
            [source_sets.compilers]
            description = "Compilers"
            submodules = ["llvm-project"]

            [artifact_groups.compiler]
            description = "Compiler"
            type = "generic"
            source_sets = ["compilers"]

            [build_stages.compiler-runtime]
            description = "Compiler runtime"
            artifact_groups = ["compiler"]

            [artifacts.amd-llvm]
            artifact_group = "compiler"
            type = "target-neutral"
            """
        )

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(
            ["llvm-project/llvm/lib/Target/AMDGPU/foo.cpp"],
            topology=topology,
        )

        self.assertFalse(result.full_rebuild_required)
        # No artifact-level analysis for non-rocm-libraries
        self.assertFalse(result.artifact_level_analysis)


class SharedSourcePathsAnalysisTest(unittest.TestCase):
    """Test cases for shared/ paths in source_paths artifact-level analysis."""

    def setUp(self):
        """Set up test fixtures."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".toml", delete=False
        ) as temp_file:
            self.topology_path = temp_file.name

    def tearDown(self):
        """Clean up test fixtures."""
        if os.path.exists(self.topology_path):
            os.unlink(self.topology_path)

    def write_topology(self, content: str) -> None:
        """Write topology content to temp file."""
        with open(self.topology_path, "w", encoding="utf-8") as f:
            f.write(textwrap.dedent(content))

    def write_shared_source_paths_topology(self) -> None:
        """Write a topology with shared paths in source_paths."""
        self.write_topology(
            """
            [source_sets.rocm-libraries]
            description = "ROCm libraries"
            submodules = ["rocm-libraries"]

            [artifact_groups.math-libs]
            description = "Math libs"
            type = "per-arch"
            source_sets = ["rocm-libraries"]

            [build_stages.math-libs]
            description = "Math libs stage"
            artifact_groups = ["math-libs"]
            type = "per-arch"

            [artifacts.blas]
            artifact_group = "math-libs"
            type = "target-specific"
            source_paths = ["rocblas", "hipblas", "origami", "blas-common"]

            [artifacts.fft]
            artifact_group = "math-libs"
            type = "target-specific"
            source_paths = ["rocfft", "hipfft"]

            [artifacts.prim]
            artifact_group = "math-libs"
            type = "target-specific"
            source_paths = ["rocprim", "hipcub", "rocthrust"]

            [artifacts.rand]
            artifact_group = "math-libs"
            type = "target-specific"
            source_paths = ["rocrand", "hiprand"]
            """
        )

    def test_shared_path_maps_to_artifact(self):
        """A shared/ change with source_paths mapping should identify the artifact."""
        self.write_shared_source_paths_topology()

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(
            ["rocm-libraries/shared/origami/foo.hpp"],
            topology=topology,
        )

        self.assertFalse(result.full_rebuild_required)
        self.assertTrue(result.artifact_level_analysis)
        self.assertIn("blas", result.impacted_artifacts)
        # Other artifacts should be reusable
        self.assertIn("fft", result.reusable_artifacts)
        self.assertIn("prim", result.reusable_artifacts)
        self.assertIn("rand", result.reusable_artifacts)

    def test_unmapped_shared_disables_artifact_analysis(self):
        """A shared/ change without source_paths mapping should be conservative."""
        self.write_shared_source_paths_topology()

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(
            ["rocm-libraries/shared/unknown-shared/foo.hpp"],
            topology=topology,
        )

        self.assertFalse(result.full_rebuild_required)
        # Artifact-level analysis should NOT be enabled due to conservative fallback
        self.assertFalse(result.artifact_level_analysis)
        self.assertEqual(result.impacted_artifacts, ())
        self.assertEqual(result.reusable_artifacts, ())

    def test_shared_source_path_with_multiple_artifacts(self):
        """A source_path used by multiple artifacts should impact all of them."""
        self.write_topology(
            """
            [source_sets.rocm-libraries]
            description = "ROCm libraries"
            submodules = ["rocm-libraries"]

            [artifact_groups.math-libs]
            description = "Math libs"
            type = "per-arch"
            source_sets = ["rocm-libraries"]

            [build_stages.math-libs]
            description = "Math libs stage"
            artifact_groups = ["math-libs"]
            type = "per-arch"

            [artifacts.blas]
            artifact_group = "math-libs"
            type = "target-specific"
            source_paths = ["rocblas", "common-utils"]

            [artifacts.fft]
            artifact_group = "math-libs"
            type = "target-specific"
            source_paths = ["rocfft", "common-utils"]

            [artifacts.rand]
            artifact_group = "math-libs"
            type = "target-specific"
            source_paths = ["rocrand"]
            """
        )

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(
            ["rocm-libraries/shared/common-utils/helper.hpp"],
            topology=topology,
        )

        self.assertFalse(result.full_rebuild_required)
        self.assertTrue(result.artifact_level_analysis)
        # Both blas and fft should be impacted
        self.assertIn("blas", result.impacted_artifacts)
        self.assertIn("fft", result.impacted_artifacts)
        # Only rand should be reusable
        self.assertIn("rand", result.reusable_artifacts)
        self.assertEqual(len(result.reusable_artifacts), 1)

    def test_mixed_project_and_shared_changes(self):
        """Mixed project and shared changes should union impacted artifacts."""
        self.write_shared_source_paths_topology()

        topology = BuildTopology(self.topology_path)
        result = analyze_stage_impact(
            [
                "rocm-libraries/projects/rocfft/src/foo.cpp",
                "rocm-libraries/shared/origami/bar.hpp",
            ],
            topology=topology,
        )

        self.assertFalse(result.full_rebuild_required)
        self.assertTrue(result.artifact_level_analysis)
        # fft from project path, blas from source_paths
        self.assertIn("fft", result.impacted_artifacts)
        self.assertIn("blas", result.impacted_artifacts)
        # prim and rand should be reusable
        self.assertIn("prim", result.reusable_artifacts)
        self.assertIn("rand", result.reusable_artifacts)


class StagesAffectedBySubprojectsTest(unittest.TestCase):
    """Subproject paths resolved to the stages that compile them."""

    def test_each_stage_is_reachable_from_a_subproject_that_builds_into_it(self):
        """Against the real BUILD_TOPOLOGY.toml, not a fixture.

        Callers use this to decide which prebuilt stages a run invalidates, so
        the mapping has to hold for every stage a caller may list, not just the
        math-libs ones a monorepo usually touches.
        """
        for project, stage in {
            "projects/hip-tests": "runtime-tests",
            "projects/rccl": "comm-libs",
            "projects/rpp": "cv-libs",
            "projects/hipfile": "storage-libs",
            "projects/rocgdb": "debug-tools",
            "projects/rdc": "dctools-core",
            "projects/rocprofiler-compute": "profiler-apps",
            "projects/rocdecode": "media-libs",
            "projects/wsl-rocdxg": "wsl-rocdxg",
            "projects/rocblas": "math-libs",
        }.items():
            with self.subTest(project=project):
                self.assertEqual(stages_affected_by_subprojects([project]), {stage})

    def test_only_the_compiling_stage_is_returned_not_its_dependencies(self):
        """RPP needs compiler-runtime but does not invalidate it, so a baseline
        copy of that stage stays valid for an RPP-only change."""
        self.assertNotIn(
            "compiler-runtime", stages_affected_by_subprojects(["projects/rpp"])
        )

    def test_subprojects_without_an_artifact_resolve_to_nothing(self):
        """An empty result means "no stage is known to be invalidated", which
        callers must not read as "no stage is invalidated"."""
        self.assertEqual(
            stages_affected_by_subprojects(["projects/hipblaslt/tensilelite"]), set()
        )
        self.assertEqual(stages_affected_by_subprojects([]), set())

    def test_several_subprojects_union_their_stages(self):
        self.assertEqual(
            stages_affected_by_subprojects(["projects/rpp", "projects/rocblas"]),
            {"cv-libs", "math-libs"},
        )


class ArtifactsConsumingTest(unittest.TestCase):
    """The reverse of artifact_deps, against the real BUILD_TOPOLOGY.toml."""

    def test_an_artifact_consumes_itself(self):
        self.assertIn("rdc", artifacts_consuming(["rdc"]))

    def test_a_leaf_artifact_reaches_only_itself(self):
        """Nothing declares rdc as a dependency, so changing it breaks nothing
        downstream."""
        self.assertEqual(artifacts_consuming(["rdc"]), {"rdc"})

    def test_a_dependency_reaches_its_consumers(self):
        """core-hip is depended on widely, so its consumer set is large and
        includes artifacts from stages core-hip does not itself build into."""
        reached = artifacts_consuming(["core-hip"])
        self.assertIn("core-hip", reached)
        self.assertGreater(len(reached), 1)
        self.assertTrue(reached.issuperset(artifacts_consuming(["blas"])))

    def test_transitive_consumers_are_reached(self):
        topology = get_topology()
        direct = {
            name
            for name, artifact in topology.artifacts.items()
            if "core-hip" in artifact.artifact_deps
        }
        # Consumers of those consumers are included too, so the closure is
        # strictly larger than the direct dependents.
        self.assertTrue(artifacts_consuming(["core-hip"]).issuperset(direct))
        self.assertGreater(len(artifacts_consuming(["core-hip"])), len(direct) + 1)

    def test_no_artifacts_reaches_nothing(self):
        self.assertEqual(artifacts_consuming([]), set())


class StagesRequiredForSubprojectsTest(unittest.TestCase):
    """The build scope of a change, against the real BUILD_TOPOLOGY.toml."""

    def test_a_leaf_subproject_requires_itself_and_its_dependencies(self):
        """RDC compiles into dctools-core and is built on compiler-runtime.
        Nothing consumes it, so the scope stops there."""
        self.assertEqual(
            stages_required_for_subprojects(["projects/rdc"]).stages,
            {"compiler-runtime", "dctools-core"},
        )

    def test_dependencies_are_included_unlike_the_invalidation_scope(self):
        """The distinction between the two scopes: RPP does not invalidate
        compiler-runtime, but it cannot be built without it."""
        self.assertNotIn("compiler-runtime", stages_affected_by_subprojects(["rpp"]))
        self.assertIn(
            "compiler-runtime", stages_required_for_subprojects(["rpp"]).stages
        )

    def test_consumers_are_included_unlike_the_invalidation_scope(self):
        """The reason this function exists. A HIP change invalidates only the
        stage that compiles it, but obliges a caller to build every stage that
        consumes it -- here, all of them."""
        self.assertEqual(len(stages_affected_by_subprojects(["projects/hip"])), 1)
        self.assertEqual(
            stages_required_for_subprojects(["projects/hip"]).stages,
            get_topology().get_all_stage_names(),
        )

    def test_a_narrower_fan_out_does_not_require_every_stage(self):
        """Fan-out is not all-or-nothing. amdsmi reaches more than a leaf but
        fewer than everything, which is the scope a hand-maintained
        "build everything" list cannot express."""
        scope = stages_required_for_subprojects(["projects/amdsmi"]).stages
        leaf = stages_required_for_subprojects(["projects/rdc"]).stages
        self.assertGreater(len(scope), len(leaf))
        self.assertLess(len(scope), len(get_topology().get_all_stage_names()))

    def test_unresolvable_subprojects_are_reported_not_dropped(self):
        """A caller cannot distinguish "narrow scope" from "we did not
        understand half the diff" unless the misses are reported."""
        scope = stages_required_for_subprojects(["projects/rdc", "projects/nope"])
        self.assertEqual(scope.unresolved, ("projects/nope",))
        self.assertEqual(scope.stages, {"compiler-runtime", "dctools-core"})

    def test_nothing_resolvable_yields_an_empty_scope(self):
        scope = stages_required_for_subprojects(["projects/nope"])
        self.assertEqual(scope.stages, frozenset())
        self.assertEqual(scope.artifacts, frozenset())
        self.assertEqual(scope.unresolved, ("projects/nope",))

    def test_no_subprojects_yields_an_empty_scope(self):
        scope = stages_required_for_subprojects([])
        self.assertEqual(scope.stages, frozenset())
        self.assertEqual(scope.unresolved, ())

    def test_several_subprojects_union_their_scopes(self):
        combined = stages_required_for_subprojects(
            ["projects/rdc", "projects/rpp"]
        ).stages
        self.assertEqual(
            combined,
            stages_required_for_subprojects(["projects/rdc"]).stages
            | stages_required_for_subprojects(["projects/rpp"]).stages,
        )


class SubprojectsEnabledOnPlatformTest(unittest.TestCase):
    """Platform gating, against the real BUILD_TOPOLOGY.toml."""

    def test_a_linux_only_subproject_is_not_enabled_on_windows(self):
        self.assertFalse(subprojects_enabled_on_platform(["projects/rdc"], "windows"))

    def test_a_cross_platform_subproject_is_enabled_on_windows(self):
        self.assertTrue(subprojects_enabled_on_platform(["projects/hip"], "windows"))

    def test_one_enabled_subproject_is_enough(self):
        self.assertTrue(
            subprojects_enabled_on_platform(["projects/rdc", "projects/hip"], "windows")
        )

    def test_an_unresolvable_subproject_keeps_the_platform(self):
        """Skipping a platform on a guess trades coverage for build time, so an
        unknown project is never read as evidence the platform is unneeded."""
        self.assertTrue(subprojects_enabled_on_platform(["projects/nope"], "windows"))

    def test_no_subprojects_does_not_enable_a_platform(self):
        self.assertFalse(subprojects_enabled_on_platform([], "windows"))
if __name__ == "__main__":
    unittest.main()
