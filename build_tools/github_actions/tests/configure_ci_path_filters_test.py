# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import call, patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

from configure_ci_path_filters import (
    _get_pr_files_via_api,
    determine_changed_projects,
    find_matched_subtrees,
    get_ci_workflow_filenames,
    get_jobs_for_changes,
    get_git_commit_hash,
    get_git_modified_paths,
    is_ci_run_required,
    is_external_repo_ci_only_change,
)
from workflow_utils import get_transitive_workflow_uses


class TestIsCIRunRequired(unittest.TestCase):
    def test_run_ci_if_source_file_edited(self):
        paths = ["source_file.h"]
        run_ci = is_ci_run_required(paths)
        self.assertTrue(run_ci)

    def test_dont_run_ci_if_only_markdown_files_edited(self):
        paths = ["README.md", "build_tools/README.md"]
        run_ci = is_ci_run_required(paths)
        self.assertFalse(run_ci)

    def test_dont_run_ci_if_only_experimental_files_edited(self):
        paths = ["experimental/file.h"]
        run_ci = is_ci_run_required(paths)
        self.assertFalse(run_ci)

    def test_dont_run_ci_if_only_uccl_files_edited(self):
        self.assertFalse(
            is_ci_run_required(["external-builds/uccl/build_prod_wheels.py"])
        )

    def test_dont_run_ci_if_only_skipped_files_edited(self):
        paths = [
            "build_tools/scan_tools/gitleaks.toml",
            "build_tools/scan_tools/bandit.yaml",
            "build_tools/scan_tools/trivy.yaml",
            "build_tools/scan_tools/zizmor.yaml",
        ]
        run_ci = is_ci_run_required(paths)
        self.assertFalse(run_ci)

    def test_dont_run_ci_for_path_filter_only_changes(self):
        paths = ["build_tools/github_actions/configure_ci_path_filters.py"]
        self.assertFalse(is_ci_run_required(paths))

    def test_run_ci_if_related_workflow_file_edited(self):
        paths = [".github/workflows/multi_arch_ci.yml"]
        run_ci = is_ci_run_required(paths)
        self.assertTrue(run_ci)

        paths = [".github/workflows/multi_arch_build_portable_linux_artifacts.yml"]
        run_ci = is_ci_run_required(paths)
        self.assertTrue(run_ci)

        paths = [".github/workflows/multi_arch_build_native_linux_packages.yml"]
        run_ci = is_ci_run_required(paths)
        self.assertTrue(run_ci)

    def test_run_ci_for_windows_driver_workflow_and_validation(self):
        for path in (
            ".github/workflows/multi_arch_ci_windows_driver.yml",
            "cmake/tests/validate_windows_driver.py",
        ):
            with self.subTest(path=path):
                self.assertTrue(is_ci_run_required([path]))

    def test_dont_run_ci_if_unrelated_workflow_file_edited(self):
        paths = [".github/workflows/pre-commit.yml"]
        run_ci = is_ci_run_required(paths)
        self.assertFalse(run_ci)

    def test_run_ci_if_source_file_and_unrelated_workflow_file_edited(self):
        paths = ["source_file.h", ".github/workflows/pre-commit.yml"]
        run_ci = is_ci_run_required(paths)
        self.assertTrue(run_ci)

    def test_dont_run_ci_for_unit_test_only_changes(self):
        # These directories are exercised separately by unit_tests.yml.
        unit_test_paths = [
            "build_tools/tests/example_test.py",
            "build_tools/github_actions/tests/example_test.py",
            "build_tools/packaging/tests/example_test.py",
            "build_tools/packaging/archives/tests/example_test.py",
            "build_tools/packaging/linux/tests/example_test.py",
            "build_tools/packaging/python/tests/example_test.py",
            "build_tools/packaging/windows/tests/example_test.py",
            "build_tools/third_party/s3_management/tests/example_test.py",
            "external-builds/pytorch/tests/example_test.py",
            "test_tools/tests/example_test.py",
            "cmake/tests/windows_driver_artifacts_test.py",
            "cmake/tests/therock_fingerprint_test_utils.py",
        ]

        for path in unit_test_paths:
            with self.subTest(path=path):
                self.assertFalse(is_ci_run_required([path]))

    def test_run_ci_for_source_and_unit_test_changes(self):
        # Exclusions for skipping unit tests do not take priority over
        # inclusions for modifying script files.
        paths = [
            "build_tools/packaging/archives/build_tarballs.py",
            "build_tools/packaging/archives/tests/build_tarballs_test.py",
        ]
        self.assertTrue(is_ci_run_required(paths))

    def test_run_ci_for_tests_exercising_built_packages(self):
        integration_test_paths = [
            # Tests for ROCm subprojects.
            "build_tools/github_actions/test_executable_scripts/test_example.py",
            # Install tests for packages (run on CI after building packages)
            "build_tools/packaging/python/templates/example_test.py",
            "build_tools/packaging/linux/example_test.py",
            # Integration tests for ROCm (run on CI after building artifacts)
            "tests/test_rocm_sanity.py",
        ]

        for path in integration_test_paths:
            with self.subTest(path=path):
                self.assertTrue(is_ci_run_required([path]))

    def test_external_repo_patterns_do_not_apply_therock_workflow_allowlist(self):
        self.assertTrue(
            is_ci_run_required(
                [".github/workflows/pre-commit.yml"],
                skip_patterns=["*.md"],
                repo_name="rocm-libraries",
            )
        )


class TestGetJobsForChanges(unittest.TestCase):
    def test_pytorch_changes_select_pytorch(self):
        paths = [
            "external-builds/pytorch/skip_tests/generic.py",
            ".github/workflows/multi_arch_build_windows_pytorch_wheels_ci.yml",
            "build_tools/github_actions/write_pytorch_versions.py",
        ]
        self.assertEqual(get_jobs_for_changes(paths), {"pytorch"})

    def test_jax_changes_select_jax(self):
        paths = [
            "external-builds/jax/install_jax_wheels.py",
            ".github/workflows/test_multi_arch_linux_jax_wheels.yml",
            "build_tools/github_actions/configure_jax_release_matrix.py",
        ]
        self.assertEqual(get_jobs_for_changes(paths), {"jax"})

    def test_pytorch_and_jax_changes_select_both_frameworks(self):
        paths = [
            "external-builds/pytorch/skip_tests/generic.py",
            "external-builds/jax/install_jax_wheels.py",
        ]
        self.assertEqual(get_jobs_for_changes(paths), {"pytorch", "jax"})

    def test_unmapped_changes_affect_rocm_without_losing_other_matches(self):
        paths = [
            "external-builds/pytorch/build_prod_wheels.py",
            "build_tools/github_actions/amdgpu_family_matrix.py",
        ]
        self.assertEqual(get_jobs_for_changes(paths), {"pytorch", "rocm"})

    def test_skippable_changes_do_not_add_affected_jobs(self):
        paths = [
            "external-builds/pytorch/build_prod_wheels.py",
            "docs/development/ci_overview.md",
            "external-builds/uccl/build_prod_wheels.py",
            "external-builds/pytorch/tests/repo_management_test.py",
            "build_tools/github_actions/tests/configure_pytorch_release_matrix_test.py",
            "build_tools/github_actions/tests/configure_jax_release_matrix_test.py",
            ".github/workflows/pre-commit.yml",
        ]
        self.assertEqual(get_jobs_for_changes(paths), {"pytorch"})

    def test_release_only_workflows_do_not_select_frameworks(self):
        self.assertEqual(
            get_jobs_for_changes(
                [".github/workflows/multi_arch_build_windows_pytorch_wheels.yml"]
            ),
            set(),
        )

    def test_no_relevant_changes_affect_no_jobs(self):
        for paths in ([], ["README.md"]):
            with self.subTest(paths=paths):
                self.assertEqual(get_jobs_for_changes(paths), set())

    def test_unavailable_diff_affects_all_job_groups(self):
        self.assertEqual(
            get_jobs_for_changes(None),
            {
                "rocm",
                "rocm_python",
                "rocm_native_linux",
                "rocm_native_windows",
                "pytorch",
                "jax",
            },
        )

    def test_python_packaging_changes_select_rocm_python(self):
        paths = ["build_tools/packaging/python/templates/rocm/setup.py"]
        self.assertEqual(get_jobs_for_changes(paths), {"rocm_python"})

    def test_native_linux_packaging_changes_select_rocm_native_linux(self):
        paths = ["build_tools/packaging/linux/build_package.py"]
        self.assertEqual(get_jobs_for_changes(paths), {"rocm_native_linux"})

    def test_native_windows_packaging_changes_select_rocm_native_windows(self):
        paths = ["build_tools/packaging/windows/generate_msi_wxs.py"]
        self.assertEqual(get_jobs_for_changes(paths), {"rocm_native_windows"})

    def test_packaging_workflow_changes_accumulate_with_framework_changes(self):
        paths = [
            "external-builds/pytorch/build_prod_wheels.py",
            ".github/workflows/build_windows_python_packages.yml",
            ".github/workflows/multi_arch_build_native_linux_packages.yml",
            ".github/workflows/multi_arch_build_native_windows_packages.yml",
        ]
        self.assertEqual(
            get_jobs_for_changes(paths),
            {"pytorch", "rocm_python", "rocm_native_linux", "rocm_native_windows"},
        )

    def test_shared_packaging_code_affects_rocm(self):
        self.assertEqual(
            get_jobs_for_changes(["build_tools/packaging/archives/compress.py"]),
            {"rocm"},
        )


class TestGetGitModifiedPaths(unittest.TestCase):
    @patch("configure_ci_path_filters.subprocess.run")
    def test_missing_base_sha_is_fetched_before_diffing(self, mock_run):
        base_sha = "f5c168058a7ceaa0f179cc36784b491a11a3adc7"
        fetched = False

        def run_side_effect(args, **kwargs):
            nonlocal fetched
            if args[:2] == ["git", "cat-file"]:
                return subprocess.CompletedProcess(args=args, returncode=1)
            if args[:2] == ["git", "diff"]:
                if not fetched:
                    raise subprocess.CalledProcessError(128, args)
                return subprocess.CompletedProcess(
                    args=args,
                    returncode=0,
                    stdout="compiler/amd-llvm\ncompiler/spirv-llvm-translator\n",
                )
            if args[:2] == ["git", "fetch"]:
                fetched = True
                return subprocess.CompletedProcess(
                    args=args,
                    returncode=0,
                    stdout="",
                )
            self.fail(f"Unexpected subprocess.run call: {args!r}")

        mock_run.side_effect = run_side_effect

        self.assertEqual(
            get_git_modified_paths(base_sha),
            ["compiler/amd-llvm", "compiler/spirv-llvm-translator"],
        )

    @patch("configure_ci_path_filters.subprocess.run")
    def test_diff_failure_for_available_base_sha_is_not_treated_as_missing(
        self, mock_run
    ):
        base_sha = "f5c168058a7ceaa0f179cc36784b491a11a3adc7"

        def run_side_effect(args, **kwargs):
            if args[:2] == ["git", "cat-file"]:
                return subprocess.CompletedProcess(args=args, returncode=0)
            if args[:2] == ["git", "diff"]:
                raise subprocess.CalledProcessError(128, args)
            self.fail(f"Unexpected subprocess.run call: {args!r}")

        mock_run.side_effect = run_side_effect

        with self.assertRaises(subprocess.CalledProcessError):
            get_git_modified_paths(base_sha)


@patch("time.sleep")
@patch("configure_ci_path_filters.subprocess.run")
class TestPrFilePagination(unittest.TestCase):
    @staticmethod
    def page(start, count):
        files = [{"filename": f"file-{i}"} for i in range(start, start + count)]
        return subprocess.CompletedProcess(["gh"], 0, stdout=json.dumps(files))

    @staticmethod
    def diff_timeout():
        return subprocess.CalledProcessError(
            1,
            ["gh"],
            stderr="gh: Sorry, this diff is taking too long to generate. (HTTP 422)",
        )

    def test_success_keeps_maximum_page_size(self, run, sleep):
        run.side_effect = [self.page(0, 100), self.page(100, 1)]
        paths = _get_pr_files_via_api("org/repo", 7)
        self.assertEqual(paths, [f"file-{i}" for i in range(101)])
        self.assertEqual(
            run.call_args.args[0][-1],
            "repos/org/repo/pulls/7/files?per_page=100&page=2",
        )
        sleep.assert_not_called()

    def test_diff_timeout_restarts_with_smaller_pages(self, run, sleep):
        run.side_effect = [
            self.page(0, 100),
            self.diff_timeout(),
            self.diff_timeout(),
            *(self.page(i, 25) for i in range(0, 100, 25)),
            self.page(100, 1),
        ]
        paths = _get_pr_files_via_api("org/repo", 7)
        self.assertEqual(paths, [f"file-{i}" for i in range(101)])
        url = "repos/org/repo/pulls/7/files"
        self.assertEqual(
            [request.args[0][-1] for request in run.call_args_list],
            [
                f"{url}?per_page=100&page=1",
                f"{url}?per_page=100&page=2",
                f"{url}?per_page=50&page=1",
                *(f"{url}?per_page=25&page={page}" for page in range(1, 6)),
            ],
        )
        self.assertEqual(sleep.call_args_list, [call(2), call(4)])

    def test_unrelated_422_keeps_page_size(self, run, sleep):
        run.side_effect = [
            subprocess.CalledProcessError(
                1, ["gh"], stderr="Validation Failed (HTTP 422)"
            ),
            self.page(0, 1),
        ]
        self.assertEqual(_get_pr_files_via_api("org/repo", 7), ["file-0"])
        self.assertEqual(run.call_args_list[0], run.call_args_list[1])

    def test_exhausted_retries_stop_at_25_files(self, run, sleep):
        run.side_effect = self.diff_timeout()
        self.assertIsNone(_get_pr_files_via_api("org/repo", 7, max_retries=4))
        self.assertEqual(run.call_count, 4)
        self.assertEqual(
            run.call_args.args[0][-1], "repos/org/repo/pulls/7/files?per_page=25&page=1"
        )

    def test_smaller_pages_preserve_truncation_guard(self, run, sleep):
        run.side_effect = [
            self.diff_timeout(),
            self.diff_timeout(),
            *(self.page(i, 25) for i in range(0, 3000, 25)),
        ]
        self.assertIsNone(_get_pr_files_via_api("org/repo", 7))
        self.assertEqual(run.call_count, 122)


class TestGetGitCommitHash(unittest.TestCase):
    @patch("configure_ci_path_filters.subprocess.run")
    def test_get_git_commit_hash_resolves_ref(self, mock_run):
        mock_run.return_value = subprocess.CompletedProcess(
            args=["git", "rev-parse", "--verify", "HEAD^{commit}"],
            returncode=0,
            stdout="0123456789abcdef0123456789abcdef01234567\n",
        )

        self.assertEqual(
            get_git_commit_hash("HEAD"),
            "0123456789abcdef0123456789abcdef01234567",
        )
        mock_run.assert_called_once_with(
            ["git", "rev-parse", "--verify", "HEAD^{commit}"],
            stdout=subprocess.PIPE,
            check=True,
            text=True,
            timeout=60,
        )

    @patch("configure_ci_path_filters.subprocess.run")
    def test_get_git_commit_hash_fetches_missing_sha_before_resolving(self, mock_run):
        base_sha = "f5c168058a7ceaa0f179cc36784b491a11a3adc7"
        fetched = False

        def run_side_effect(args, **kwargs):
            nonlocal fetched
            if args[:2] == ["git", "cat-file"]:
                return subprocess.CompletedProcess(args=args, returncode=1)
            if args[:2] == ["git", "fetch"]:
                fetched = True
                return subprocess.CompletedProcess(
                    args=args,
                    returncode=0,
                    stdout="",
                )
            if args[:2] == ["git", "rev-parse"]:
                if not fetched:
                    raise subprocess.CalledProcessError(128, args)
                return subprocess.CompletedProcess(
                    args=args,
                    returncode=0,
                    stdout=f"{base_sha}\n",
                )
            self.fail(f"Unexpected subprocess.run call: {args!r}")

        mock_run.side_effect = run_side_effect

        self.assertEqual(get_git_commit_hash(base_sha), base_sha)


class TestGetCIWorkflowFilenames(unittest.TestCase):
    def test_ci_workflow_filenames_cover_all_transitive_uses(self):
        """CI workflow filenames in skip-ci-config.toml must exactly match
        the set of workflows transitively called by the CI entry workflows.

        This is a change-detector test that can be removed if
        ci_workflows.filenames is computed dynamically instead of
        maintained by hand.

        If this test fails, update ci_workflows.filenames in
        build_tools/github_actions/skip-ci-config.toml to match the actual
        workflow tree.
        """
        ci_workflow_filenames = get_ci_workflow_filenames()
        all_used = get_transitive_workflow_uses(
            [
                "multi_arch_ci.yml",
                "multi_arch_ci_asan_debug.yml",
                "multi_arch_ci_host_asan.yml",
                "multi_arch_ci_windows_driver.yml",
            ]
        )
        missing = all_used - ci_workflow_filenames
        stale = ci_workflow_filenames - all_used
        errors = []
        if missing:
            errors.append(
                "Missing (add to ci_workflows.filenames in skip-ci-config.toml):\n"
                + "\n".join(f"  - {f}" for f in sorted(missing))
            )
        if stale:
            errors.append(
                "Stale (remove from ci_workflows.filenames in skip-ci-config.toml):\n"
                + "\n".join(f"  - {f}" for f in sorted(stale))
            )
        if errors:
            self.fail("\n".join(errors))


class IsExternalRepoCIOnlyChangeTest(unittest.TestCase):
    def test_diffs_confined_to_ci_plumbing(self):
        """One path per EXTERNAL_REPO_CI_PATTERNS family, each alone."""
        for path in (
            ".github/workflows/therock-multi-arch-ci.yml",
            ".github/actions/ci-env/action.yml",
            ".github/scripts/therock_ref.py",
            ".github/scripts/get_changed_projects.py",
            ".github/repos-config.json",
            "shared/ctest/TestCategories.cmake",
        ):
            with self.subTest(path=path):
                self.assertTrue(is_external_repo_ci_only_change([path]))

    def test_diffs_that_are_not_ci_only(self):
        """Source, unrelated workflows, and CI-affecting-but-not-CI-only mixes.

        The mixed cases are what the all() quantifier buys: matching one CI
        pattern is not license to drop a source edit to quick depth. The
        shared/ctest pair is modeled on ROCm/rocm-libraries@10dc0c5.
        """
        for case, paths in {
            "library source": ["projects/rocblas/src/rocblas.cpp"],
            "workflow not calling TheRock": [".github/workflows/close-stale-prs.yml"],
            "caller workflow mixed with source": [
                "projects/rocblas/src/rocblas.cpp",
                ".github/workflows/therock-ci.yml",
            ],
            "shared/ctest mixed with project cmake": [
                "projects/hipdnn/cmake/Tests.cmake",
                "shared/ctest/tests/CMakeLists.txt",
            ],
        }.items():
            with self.subTest(case=case):
                self.assertFalse(is_external_repo_ci_only_change(paths))

    def test_skippable_paths_are_ignored(self):
        """Docs are noise: they neither defeat nor constitute a CI-only change."""
        self.assertTrue(
            is_external_repo_ci_only_change(
                [".github/workflows/therock-ci.yml", "README.md"],
                skip_patterns=["*.md"],
            )
        )
        self.assertFalse(
            is_external_repo_ci_only_change(["README.md"], skip_patterns=["*.md"])
        )

    def test_missing_or_empty_diff_is_not_a_ci_only_change(self):
        self.assertFalse(is_external_repo_ci_only_change(None))
        self.assertFalse(is_external_repo_ci_only_change([]))


class FindMatchedSubtreesTest(unittest.TestCase):
    # A nested subtree must stay distinct from its parent; a fixed 2-segment
    # truncation would collapse both to projects/hipblaslt.
    PREFIXES = {"projects/hipblaslt", "projects/hipblaslt/tensilelite"}

    def test_each_path_attributes_to_its_longest_prefix(self):
        for case, (paths, expected) in {
            "nested wins over parent": (
                ["projects/hipblaslt/tensilelite/Tensile/KernelWriter.py"],
                ["projects/hipblaslt/tensilelite"],
            ),
            "parent-only change skips nested": (
                ["projects/hipblaslt/library/src/Handle.cpp"],
                ["projects/hipblaslt"],
            ),
            "mixed changes attribute independently": (
                [
                    "projects/hipblaslt/tensilelite/Tensile/KernelWriter.py",
                    "projects/hipblaslt/library/src/Handle.cpp",
                ],
                ["projects/hipblaslt", "projects/hipblaslt/tensilelite"],
            ),
            "unregistered paths match nothing": (
                ["projects/unknown/file.cpp", "random/file.txt", "README.md"],
                [],
            ),
        }.items():
            with self.subTest(case=case):
                self.assertEqual(find_matched_subtrees(paths, self.PREFIXES), expected)


class DetermineChangedProjectsTest(unittest.TestCase):
    """An empty result means "could not narrow", i.e. test every project."""

    PREFIXES = {"projects/rocblas", "projects/hipblas"}

    def scope(self, paths, prefixes=None):
        return determine_changed_projects(
            paths,
            self.PREFIXES if prefixes is None else prefixes,
            skip_patterns=["*.md"],
        )

    def test_source_change_narrows_to_its_project(self):
        self.assertEqual(
            self.scope(["projects/rocblas/src/rocblas.cpp", "README.md"]),
            ["projects/rocblas"],
        )

    def test_caller_workflow_riding_along_narrows_to_the_components(self):
        """A workflow edit defers to the components changed beside it.

        Alone the workflow covers every project, but only because
        is_external_repo_ci_only_change() makes that run quick. A component
        change restores standard depth, where full coverage is far too
        expensive to buy a workflow edit a breadth it only earns when cheap.
        """
        for case, paths in {
            "workflow": [
                ".github/workflows/therock-ci.yml",
                "projects/rocblas/src/rocblas.cpp",
                "README.md",
            ],
            # ci-env pins the TheRock ref, image and runners rather than
            # selecting tests, so it defers the same way.
            "ci-env action": [
                ".github/actions/ci-env/action.yml",
                "projects/rocblas/src/rocblas.cpp",
            ],
            "both": [
                ".github/workflows/therock-ci.yml",
                ".github/actions/ci-env/action.yml",
                "projects/rocblas/src/rocblas.cpp",
            ],
        }.items():
            with self.subTest(case=case):
                self.assertEqual(self.scope(paths), ["projects/rocblas"])

    def test_unnarrowable_diffs_test_every_project(self):
        for case, (paths, prefixes) in {
            "caller workflow alone": ([".github/workflows/therock-ci.yml"], None),
            "ci-env action alone": ([".github/actions/ci-env/action.yml"], None),
            "shared CTest logic": (["shared/ctest/categories.yaml"], None),
            # Test-selection plumbing rewrites the scope a component change
            # would narrow to, so unlike a caller workflow it keeps full
            # coverage even with that change beside it.
            "test-selection plumbing plus source": (
                ["shared/ctest/categories.yaml", "projects/rocblas/src/x.cpp"],
                None,
            ),
            "caller workflow plus unattributable path": (
                [".github/workflows/therock-ci.yml", "tools/rocm-build/helper.py"],
                None,
            ),
            "source plus unattributable path": (
                ["projects/rocblas/src/x.cpp", "tools/rocm-build/helper.py"],
                None,
            ),
            "no configured subtrees": (["projects/rocblas/src/x.cpp"], set()),
            "docs only": (["README.md"], None),
            "no diff available": (None, None),
            "empty diff": ([], None),
        }.items():
            with self.subTest(case=case):
                self.assertEqual(self.scope(paths, prefixes), [])


if __name__ == "__main__":
    unittest.main()
