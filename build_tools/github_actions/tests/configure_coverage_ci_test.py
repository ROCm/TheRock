# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
sys.path.insert(0, os.fspath(Path(__file__).parent.parent.parent))

import configure_coverage_ci
import fetch_test_configurations
import install_rocm_code_coverage_build
from _therock_utils.artifact_builder import ArtifactDescriptor, ComponentScanner
from _therock_utils.build_topology import get_topology
from configure_coverage_ci import (
    COVERAGE_PROJECTS,
    GROUP_CMAKE_OPTIONS,
    CoverageProject,
)

THEROCK_ROOT = Path(__file__).resolve().parents[3]


class CoverageProjectsTest(unittest.TestCase):
    def test_names_are_subprojects_in_a_coverage_group(self):
        cmake_lists = (THEROCK_ROOT / "CMakeLists.txt").read_text()
        subprojects = set()
        for group in ["LIBRARIES", "SYSTEMS"]:
            match = re.search(
                rf"set\(THEROCK_COVERAGE_ROCM_{group}_PROJECTS\s([^)]*)\)", cmake_lists
            )
            subprojects.update(match.group(1).split())
        for name, project in COVERAGE_PROJECTS.items():
            with self.subTest(project=name):
                self.assertIn(project.build_project or name, subprojects)

    def test_projects_have_tests(self):
        for name, project in COVERAGE_PROJECTS.items():
            for component in project.test_components or (name.lower(),):
                with self.subTest(project=name, component=component):
                    self.assertIn(component, fetch_test_configurations.test_matrix)
                    job_name = fetch_test_configurations.test_matrix[component][
                        "job_name"
                    ]
                    self.assertIn(
                        job_name, install_rocm_code_coverage_build.COMPONENT_MAP
                    )

    def test_report_artifacts_are_built_by_math_libs(self):
        producers = get_topology().get_artifact_to_producer_stages()
        outputs = configure_coverage_ci.build_outputs(
            list(COVERAGE_PROJECTS), ["gfx94X-dcgpu"]
        )
        for job in json.loads(outputs["coverage_matrix"]):
            for arg in job["fetch_artifact_args"].split():
                if arg == "--tests":
                    continue
                artifact = arg.removeprefix("--")
                with self.subTest(project=job["project_name"], artifact=artifact):
                    self.assertIn("math-libs", producers.get(artifact, []))

    def test_stinkytofu_test_binding_is_not_a_runtime_artifact(self):
        desc = ArtifactDescriptor.load_toml_file(
            THEROCK_ROOT / "math-libs/BLAS/artifact-blas.toml", artifact_name="blas"
        )
        # Without the lib exclusion, the default shared-object glob claims
        # the Python test extension before the test component sees it.
        binding = "bin/stinkytofu/stinkytofu/_stinkytofu.abi3.so"
        with tempfile.TemporaryDirectory() as workdir:
            root = Path(workdir)
            path = root / "math-libs/BLAS/hipBLASLt/stage" / binding
            path.parent.mkdir(parents=True)
            path.touch()
            scanner = ComponentScanner(root, desc)
            self.assertEqual(scanner.path_owners[binding][0], "test")


class GroupCmakeOptionsTest(unittest.TestCase):
    def test_options_are_declared_in_cmake_lists(self):
        cmake_lists = (THEROCK_ROOT / "CMakeLists.txt").read_text()
        for option in GROUP_CMAKE_OPTIONS.values():
            name = re.fullmatch(r"-D(\w+)=ON", option).group(1)
            with self.subTest(option=name):
                self.assertRegex(cmake_lists, rf"\boption\(\s*{name}\s")


class InstallCoverageArtifactsTest(unittest.TestCase):
    def test_both_tensilelite_jobs_install_the_same_coverage_objects(self):
        installer = install_rocm_code_coverage_build
        out = Path("build")
        for component in ("tensilelite", "tensilelite-common"):
            with (
                self.subTest(component=component),
                mock.patch.object(installer, "install_from_artifacts_main"),
                mock.patch.object(
                    installer, "download_replacement_artifacts", return_value=out
                ) as download,
                mock.patch.object(
                    installer, "replace_instrumented_libraries"
                ) as replace,
            ):
                installer.main(
                    [
                        "--code-coverage-run-id=1",
                        f"--replace-{component}",
                        "--output-dir=build",
                    ]
                )
                self.assertEqual(list(download.call_args.args[1]), ["blas"])
                replace.assert_called_once_with({"blas": ["tensilelite"]}, out, out)


class ParseProjectsTest(unittest.TestCase):
    def test_empty_selects_every_project(self):
        self.assertEqual(
            configure_coverage_ci.parse_projects(" , "), list(COVERAGE_PROJECTS)
        )

    def test_names_are_case_insensitive_and_deduplicated(self):
        self.assertEqual(
            configure_coverage_ci.parse_projects("hipDNN, HIPDNN,hipdnn"), ["hipDNN"]
        )

    def test_unknown_project_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "rocprim"):
            configure_coverage_ci.parse_projects("hipdnn,rocprim")


class ParseAmdgpuFamiliesTest(unittest.TestCase):
    def test_empty_uses_default(self):
        self.assertEqual(
            configure_coverage_ci.parse_amdgpu_families(""), ["gfx94X-dcgpu"]
        )

    def test_splits_and_strips(self):
        self.assertEqual(
            configure_coverage_ci.parse_amdgpu_families(" gfx94X-dcgpu ,gfx950-dcgpu,"),
            ["gfx94X-dcgpu", "gfx950-dcgpu"],
        )


class ParseGroupCmakeOptionsTest(unittest.TestCase):
    def test_unset_and_false_select_nothing(self):
        self.assertEqual(
            configure_coverage_ci.parse_group_cmake_options(
                {"COVERAGE_ROCM_SYSTEMS_ALL": "false"}
            ),
            [],
        )

    def test_true_selects_matching_options_in_declared_order(self):
        self.assertEqual(
            configure_coverage_ci.parse_group_cmake_options(
                {"COVERAGE_ALL": "true", "COVERAGE_ROCM_LIBRARIES_ALL": "true"}
            ),
            [
                "-DTHEROCK_COVERAGE_ROCM_LIBRARIES_ALL=ON",
                "-DTHEROCK_COVERAGE_ALL=ON",
                "-DHIPCCL_ENABLE_COVERAGE=OFF",
            ],
        )

    def test_hipccl_is_turned_off_with_the_groups_that_include_it(self):
        for env_var, turned_off in [
            ("COVERAGE_ROCM_LIBRARIES_ALL", True),
            ("COVERAGE_ROCM_SYSTEMS_ALL", False),
            ("COVERAGE_ALL", True),
        ]:
            with self.subTest(env_var=env_var):
                options = configure_coverage_ci.parse_group_cmake_options(
                    {env_var: "true"}
                )
                self.assertEqual("-DHIPCCL_ENABLE_COVERAGE=OFF" in options, turned_off)


class BuildOutputsTest(unittest.TestCase):
    def test_stinkytofu_uses_hipblaslt_build_and_installed_tests(self):
        projects = configure_coverage_ci.parse_projects("StinkyTofu")
        outputs = configure_coverage_ci.build_outputs(
            projects, ["gfx94X-dcgpu", "gfx950-dcgpu"]
        )
        self.assertEqual(
            outputs["coverage_cmake_options"], "-DHIPBLASLT_ENABLE_COVERAGE=ON"
        )
        (job,) = json.loads(outputs["coverage_matrix"])
        self.assertEqual(job["project_name"], "stinkytofu")
        self.assertEqual(job["test_component"], "stinkytofu")
        self.assertEqual(job["amdgpu_families"], "gfx94X-dcgpu")
        self.assertEqual(job["fetch_artifact_args"], "--blas --tests")
        self.assertIn("bin/stinkytofu/unit_tests", job["object_globs"].split(","))
        self.assertNotIn("lib/libhipblaslt.so", job["object_globs"])

    def test_stinkytofu_report_excludes_build_generated_sources(self):
        project = COVERAGE_PROJECTS["stinkytofu"]
        build_dir = (
            "/__w/TheRock/TheRock/build/math-libs/BLAS/hipBLASLt/build/"
            "tensilelite/rocisa/stinkytofu"
        )
        source_dir = "/__w/TheRock/TheRock/rocm-libraries/shared/stinkytofu"
        for path in (
            f"{build_dir}/LogicalIRPatterns.inc",
            f"{build_dir}/hardware/generated/GfxLogicalMaps.cpp",
            f"{source_dir}/tests/UnitTests.cpp",
            f"{source_dir}/examples/plugins/ExamplePlugin.cpp",
            f"{build_dir}/_deps/gtest-src/src/gtest.cc",
        ):
            with self.subTest(path=path):
                self.assertRegex(path, project.ignore_filename_regex)
        self.assertNotRegex(
            f"{source_dir}/src/transforms/logical/LogicalPeepholePass.cpp",
            project.ignore_filename_regex,
        )

    def test_one_report_job_per_project_and_family(self):
        outputs = configure_coverage_ci.build_outputs(
            ["hipDNN"], ["gfx94X-dcgpu", "gfx950-dcgpu"]
        )

        self.assertEqual(
            json.loads(outputs["coverage_matrix"]),
            [
                {
                    "project_name": "hipdnn",
                    "test_component": "hipdnn",
                    "object_globs": "lib/libhipdnn_backend.so*",
                    "ignore_filename_regex": "",
                    "fetch_artifact_args": "--hipdnn",
                    "amdgpu_families": family,
                }
                for family in ["gfx94X-dcgpu", "gfx950-dcgpu"]
            ],
        )
        self.assertEqual(outputs["dist_amdgpu_families"], "gfx94X-dcgpu;gfx950-dcgpu")
        self.assertEqual(
            json.loads(outputs["families_matrix_json"]),
            [{"amdgpu_family": "gfx94X-dcgpu"}, {"amdgpu_family": "gfx950-dcgpu"}],
        )
        self.assertEqual(
            outputs["coverage_cmake_options"], "-DHIPDNN_ENABLE_COVERAGE=ON"
        )

    def test_settings_follow_from_the_subproject_name(self):
        with (
            mock.patch.dict(
                COVERAGE_PROJECTS,
                {
                    "rocSOLVER": CoverageProject(
                        ("lib/librocsolver.so*", "bin/rocsolver-bench")
                    )
                },
            ),
            mock.patch.dict(
                fetch_test_configurations.test_matrix,
                {"rocsolver": {"fetch_artifact_args": "--solver --tests --blas"}},
            ),
        ):
            outputs = configure_coverage_ci.build_outputs(
                ["hipDNN", "rocSOLVER"], ["gfx94X-dcgpu"]
            )

        self.assertEqual(
            outputs["coverage_cmake_options"],
            "-DHIPDNN_ENABLE_COVERAGE=ON -DROCSOLVER_ENABLE_COVERAGE=ON",
        )
        self.assertEqual(
            json.loads(outputs["coverage_matrix"])[1],
            {
                "project_name": "rocsolver",
                "test_component": "rocsolver",
                "object_globs": "lib/librocsolver.so*,bin/rocsolver-bench",
                "ignore_filename_regex": "",
                "fetch_artifact_args": "--solver --blas",
                "amdgpu_families": "gfx94X-dcgpu",
            },
        )

    def test_tensilelite_uses_hipblaslt_build_with_separate_report(self):
        projects = configure_coverage_ci.parse_projects("TensileLite")
        outputs = configure_coverage_ci.build_outputs(projects, ["gfx94X-dcgpu"])
        self.assertEqual(
            outputs["coverage_cmake_options"], "-DHIPBLASLT_ENABLE_COVERAGE=ON"
        )
        self.assertEqual(
            json.loads(outputs["coverage_matrix"]),
            [
                {
                    "project_name": "tensilelite",
                    "test_component": "tensilelite,tensilelite-common",
                    "object_globs": "lib/libtensilelite-host.so*,"
                    "libexec/hipblaslt/tensilelite/tensilelite-client,"
                    "bin/hipblaslt-tensilelite/cpu-gemm-driver,"
                    "bin/hipblaslt-tensilelite/tensilelite-tests",
                    "ignore_filename_regex": "",
                    "fetch_artifact_args": "--blas --tests",
                    "amdgpu_families": "gfx94X-dcgpu",
                }
            ],
        )
        both = configure_coverage_ci.build_outputs(
            ["hipBLASLt", *projects], ["gfx94X-dcgpu"]
        )
        self.assertEqual(
            both["coverage_cmake_options"], outputs["coverage_cmake_options"]
        )
        self.assertEqual(
            [job["project_name"] for job in json.loads(both["coverage_matrix"])],
            ["hipblaslt", "tensilelite"],
        )

    def test_tensilelite_skips_unvalidated_families(self):
        projects = ["tensilelite"]
        supported, unsupported = "gfx94X-dcgpu", "gfx110X-dgpu"
        with mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
            outputs = configure_coverage_ci.build_outputs(
                projects, [unsupported, supported]
            )
        self.assertIn(
            f"Skipping tensilelite coverage on {unsupported}", stderr.getvalue()
        )
        self.assertEqual(
            json.loads(outputs["families_matrix_json"]), [{"amdgpu_family": supported}]
        )
        self.assertEqual(
            [job["amdgpu_families"] for job in json.loads(outputs["coverage_matrix"])],
            [supported],
        )
        with self.assertRaisesRegex(ValueError, "No coverage projects"):
            configure_coverage_ci.build_outputs(projects, [unsupported])

    def test_group_options_add_cmake_options_but_not_report_jobs(self):
        outputs = configure_coverage_ci.build_outputs(
            ["hipDNN"], ["gfx94X-dcgpu"], ["-DTHEROCK_COVERAGE_ROCM_LIBRARIES_ALL=ON"]
        )

        self.assertEqual(
            outputs["coverage_cmake_options"],
            "-DHIPDNN_ENABLE_COVERAGE=ON -DTHEROCK_COVERAGE_ROCM_LIBRARIES_ALL=ON",
        )
        self.assertEqual(len(json.loads(outputs["coverage_matrix"])), 1)


class MainTest(unittest.TestCase):
    def test_selected_hipblaslt_uses_blas_artifacts_and_requested_source(self):
        sha = "0123456789abcdef0123456789abcdef01234567"
        env = {
            "PROJECTS_TO_TEST": "hipblaslt",
            "AMDGPU_FAMILIES": "gfx94X-dcgpu",
            "ROCM_LIBRARIES_SHA": sha,
        }
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
                self.assertEqual(configure_coverage_ci.main(["--print"]), 0)
        outputs = json.loads(stdout.getvalue())

        self.assertEqual(
            outputs["coverage_cmake_options"], "-DHIPBLASLT_ENABLE_COVERAGE=ON"
        )
        self.assertEqual(
            json.loads(outputs["coverage_matrix"]),
            [
                {
                    "project_name": "hipblaslt",
                    "test_component": "hipblaslt",
                    "object_globs": "lib/libhipblaslt.so*",
                    "ignore_filename_regex": r"(^|/)projects/hipblaslt/tensilelite/",
                    "fetch_artifact_args": "--blas",
                    "amdgpu_families": "gfx94X-dcgpu",
                }
            ],
        )
        source = json.loads(outputs["external_repo_config"])
        self.assertEqual(source["repository"], "ROCm/rocm-libraries")
        self.assertEqual(source["submodule_path"], "rocm-libraries")
        self.assertEqual(source["ref"], sha)
        self.assertEqual(source["extra_cmake_options"], "")

    def test_symbolic_rocm_libraries_ref_is_rejected(self):
        env = {"PROJECTS_TO_TEST": "hipblaslt", "ROCM_LIBRARIES_SHA": "develop"}
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
                self.assertEqual(configure_coverage_ci.main(["--print"]), 1)
        self.assertIn("must be a full Git commit SHA", stderr.getvalue())

    def test_writes_github_outputs(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "github_output"
            output_path.touch()
            env = {
                "GITHUB_OUTPUT": os.fspath(output_path),
                "PROJECTS_TO_TEST": "hipdnn",
                "AMDGPU_FAMILIES": "gfx94X-dcgpu",
            }
            with mock.patch.dict(os.environ, env):
                self.assertEqual(configure_coverage_ci.main([]), 0)
            written = output_path.read_text()

        for name in [
            "coverage_matrix",
            "dist_amdgpu_families",
            "families_matrix_json",
            "coverage_cmake_options",
        ]:
            self.assertIn(f"{name}=", written)
        self.assertIn("coverage_cmake_options=-DHIPDNN_ENABLE_COVERAGE=ON", written)
        self.assertIn("external_repo_config=\n", written)

    def test_group_env_vars_add_group_options(self):
        env = {
            "PROJECTS_TO_TEST": "hipdnn",
            "COVERAGE_ROCM_LIBRARIES_ALL": "true",
            "COVERAGE_ROCM_SYSTEMS_ALL": "true",
            "COVERAGE_ALL": "false",
        }
        with mock.patch.dict(os.environ, env):
            with mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
                self.assertEqual(configure_coverage_ci.main(["--print"]), 0)

        self.assertEqual(
            json.loads(stdout.getvalue())["coverage_cmake_options"],
            "-DHIPDNN_ENABLE_COVERAGE=ON"
            " -DTHEROCK_COVERAGE_ROCM_LIBRARIES_ALL=ON"
            " -DTHEROCK_COVERAGE_ROCM_SYSTEMS_ALL=ON"
            " -DHIPCCL_ENABLE_COVERAGE=OFF",
        )

    def test_unknown_project_fails(self):
        with mock.patch.dict(os.environ, {"PROJECTS_TO_TEST": "nope"}):
            with mock.patch("sys.stderr"):
                self.assertEqual(configure_coverage_ci.main(["--print"]), 1)


if __name__ == "__main__":
    unittest.main()
