# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Test matrix behavior with fake policies, then validate the real configuration.

Synthetic release configs exercise generation, Python-version filtering, and
release-type selection without tying expectations to the changing support
tables. Separate unmocked tests check that real default build configurations
resolve their refs, generate nonempty matrices without duplicate rows, and use
release wheels for CI and prerelease builds. BKC release types intentionally
produce empty matrices and are tested separately.
"""

import os
import sys
import unittest
from itertools import product
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))

import configure_jax_release_matrix as m
from workflow_utils import (
    WORKFLOWS_DIR,
    get_matrix_references,
    get_workflow_call_inputs,
    get_workflow_job,
    load_workflow,
)


# Fake old/new/tip refs exercise defaults, overrides, and increasing Python
# exclusions without depending on the current supported JAX releases.
FAKE_JAX_REF_CONFIGS = {
    "rocm-jaxlib-vFAKE-old": {
        "jax_ref": "rocm-jaxlib-vFAKE-old",
        "jax_repository": "example/fake-jax",
        "gfx_arch": "fake-device-all",
    },
    "rocm-jaxlib-vFAKE-new": {
        "jax_ref": "rocm-jaxlib-vFAKE-new",
        "jax_repository": "example/fake-jax",
        "gfx_arch": "fake-device-all",
        "exclude_python_versions": ["3.11"],
    },
    "fake-tip": {
        "jax_ref": "fake-upstream-main",
        "jax_repository": "example/fake-upstream-jax",
        "rocm_jax_ref": "fake-infra",
        "gfx_arch": "fake-device-all",
        "jax_label": "fake-tip-label",
        "wheel_type": "nightly",
        "publish_release_types": ["dev", "nightly"],
        "run_tests": False,
        "exclude_python_versions": ["3.11", "3.12"],
    },
}

FAKE_CI_JAX_REFS = {"linux": ["rocm-jaxlib-vFAKE-new"]}
FAKE_STABLE_JAX_REFS = {
    "linux": ["rocm-jaxlib-vFAKE-old", "rocm-jaxlib-vFAKE-new"],
}
FAKE_RELEASE_JAX_REFS = {
    "linux": ["rocm-jaxlib-vFAKE-old", "rocm-jaxlib-vFAKE-new", "fake-tip"],
}


@mock.patch.multiple(
    m,
    JAX_REF_CONFIGS=FAKE_JAX_REF_CONFIGS,
    CI_JAX_REFS=FAKE_CI_JAX_REFS,
    RELEASE_STABLE_JAX_REFS=FAKE_STABLE_JAX_REFS,
    RELEASE_JAX_REFS=FAKE_RELEASE_JAX_REFS,
    RELEASE_PYTHON_VERSIONS=["3.11", "3.12", "3.13"],
    CI_PYTHON_VERSIONS={"linux": ["3.12"]},
)
class ConfigureJaxReleaseMatrixTest(unittest.TestCase):
    def test_default_matrix_includes_multiple_python_versions_and_refs(self):
        matrix = m.generate_jax_matrix_for_release_type(
            release_type="dev",
            platform="linux",
        )

        python_versions = {row["python_version"] for row in matrix}
        jax_refs = {row["jax_ref"] for row in matrix}

        self.assertGreater(len(matrix), 1)
        self.assertGreater(len(python_versions), 1)
        self.assertGreater(len(jax_refs), 1)
        self.assertEqual(
            set(matrix[0]),
            {
                "python_version",
                "jax_ref",
                "jax_label",
                "jax_repository",
                "rocm_jax_ref",
                "build_image",
                "gfx_arch",
                "wheel_type",
                "publish",
                "run_tests",
                "trigger_xla_tests",
            },
        )

    def test_explicit_python_version_narrows_matrix(self):
        matrix = m.generate_jax_matrix_for_release_type(
            release_type="dev",
            platform="linux",
            python_versions=["3.12"],
        )

        self.assertGreater(len(matrix), 1)
        self.assertEqual(
            {row["python_version"] for row in matrix},
            {"3.12"},
        )

    def test_generate_jax_matrix_uses_requested_refs_only(self):
        matrix = m.generate_jax_matrix(
            release_type="dev",
            jax_refs=["rocm-jaxlib-vFAKE-old"],
            python_versions=["3.12"],
        )

        self.assertEqual(len(matrix), 1)
        self.assertEqual(matrix[0]["python_version"], "3.12")
        self.assertEqual(matrix[0]["jax_ref"], "rocm-jaxlib-vFAKE-old")
        self.assertEqual(matrix[0]["jax_label"], "FAKE-old")
        self.assertEqual(matrix[0]["jax_repository"], "example/fake-jax")
        self.assertEqual(matrix[0]["rocm_jax_ref"], "rocm-jaxlib-vFAKE-old")
        self.assertEqual(matrix[0]["gfx_arch"], "fake-device-all")
        self.assertEqual(matrix[0]["wheel_type"], "release")

    def test_release_refs_check_out_rocm_jax_at_the_jax_ref(self):
        # A config with no rocm_jax_ref keeps both checkouts on the same ref.
        matrix = m.generate_jax_matrix_for_release_type(
            release_type="prerelease",
            platform="linux",
        )

        self.assertGreater(len(matrix), 0)
        for row in matrix:
            self.assertEqual(row["rocm_jax_ref"], row["jax_ref"])

    def test_every_row_builds_in_the_same_pinned_image(self):
        # One image for every ref, named explicitly in each row, so no ref
        # falls back to an image the workflow picks on its own.
        for release_type in set(m.RELEASE_TYPES) - {"dev-bkc", "nightly-bkc"}:
            with self.subTest(release_type=release_type):
                matrix = m.generate_jax_matrix_for_release_type(
                    release_type=release_type,
                    platform="linux",
                )
                self.assertGreater(len(matrix), 0)
                self.assertEqual(
                    {row["build_image"] for row in matrix}, {m.JAX_BUILD_IMAGE}
                )
        self.assertIn("@sha256:", m.JAX_BUILD_IMAGE)

    def test_jax_main_ref_builds_upstream_with_rocm_jax_default_branch(self):
        # Upstream main has no rocm-jax ref of the same name, so the tip config
        # pins the rocm-jax checkout separately and names its own label.
        matrix = m.generate_jax_matrix(
            release_type="dev",
            jax_refs=["fake-tip"],
            python_versions=["3.11", "3.13"],
        )

        self.assertEqual(len(matrix), 1)
        self.assertEqual(matrix[0]["python_version"], "3.13")
        self.assertEqual(matrix[0]["jax_ref"], "fake-upstream-main")
        self.assertEqual(matrix[0]["jax_label"], "fake-tip-label")
        self.assertEqual(matrix[0]["jax_repository"], "example/fake-upstream-jax")
        self.assertEqual(matrix[0]["rocm_jax_ref"], "fake-infra")
        self.assertEqual(matrix[0]["wheel_type"], "nightly")

    def test_tip_publishes_on_dev_and_nightly_without_testing(self):
        # Tip publishes to rocm/jax/whl-next before the aggregate whl-next
        # routes its jax and jaxlib, which its tests install from. Every pinned
        # ref publishes and tests.
        for release_type in ("dev", "nightly"):
            with self.subTest(release_type=release_type):
                matrix = m.generate_jax_matrix_for_release_type(
                    release_type=release_type, platform="linux"
                )
                rows = {row["jax_ref"]: row for row in matrix}
                tip = rows.pop("fake-upstream-main")
                self.assertIs(tip["publish"], True)
                self.assertIs(tip["run_tests"], False)
                self.assertTrue(rows)
                for row in rows.values():
                    self.assertIs(row["publish"], True)
                    self.assertIs(row["run_tests"], True)

    def test_tip_publishes_only_on_its_release_types(self):
        # Outside dev and nightly, a row that lists publish_release_types builds
        # only. bkc release runs build no JAX today, but publishing there fails,
        # so the tip must stay off bkc if that changes.
        for release_type in set(m.RELEASE_TYPES) - {"dev", "nightly"}:
            with self.subTest(release_type=release_type):
                tip = m.generate_jax_matrix(
                    release_type=release_type,
                    jax_refs=["fake-tip"],
                    python_versions=["3.13"],
                )
                self.assertEqual(len(tip), 1)
                self.assertIs(tip[0]["publish"], False)
                self.assertIs(tip[0]["run_tests"], False)

    def test_release_types_select_default_refs(self):
        cases = {
            "ci": ["rocm-jaxlib-vFAKE-new"],
            "prerelease": ["rocm-jaxlib-vFAKE-old", "rocm-jaxlib-vFAKE-new"],
            "dev": [
                "rocm-jaxlib-vFAKE-old",
                "rocm-jaxlib-vFAKE-new",
                "fake-upstream-main",
            ],
            "nightly": [
                "rocm-jaxlib-vFAKE-old",
                "rocm-jaxlib-vFAKE-new",
                "fake-upstream-main",
            ],
        }
        # 3.13 is supported by every fake ref, isolating release-type selection
        # from the exclusion behavior tested separately below.
        for release_type, refs in cases.items():
            with self.subTest(release_type=release_type):
                matrix = m.generate_jax_matrix_for_release_type(
                    release_type=release_type,
                    platform="linux",
                    python_versions=["3.13"],
                )
                self.assertEqual([row["jax_ref"] for row in matrix], refs)

    def test_explicit_refs_get_all_default_python_versions(self):
        matrix = m.generate_jax_matrix_for_release_type(
            release_type="dev", platform="linux", jax_refs=["rocm-jaxlib-vFAKE-old"]
        )
        self.assertEqual(
            [(row["python_version"], row["jax_ref"]) for row in matrix],
            list(product(["3.11", "3.12", "3.13"], ["rocm-jaxlib-vFAKE-old"])),
        )

    def test_explicit_ref_and_python_version_override_ci_defaults(self):
        matrix = m.generate_jax_matrix_for_release_type(
            release_type="ci",
            platform="linux",
            jax_refs=["fake-tip"],
            python_versions=["3.13"],
        )
        self.assertEqual(len(matrix), 1)
        self.assertEqual(matrix[0]["jax_ref"], "fake-upstream-main")
        self.assertEqual(matrix[0]["python_version"], "3.13")

    def test_all_requested_combinations_excluded_produces_no_rows(self):
        matrix = m.generate_jax_matrix_for_release_type(
            release_type="dev",
            platform="linux",
            jax_refs=["fake-tip"],
            python_versions=["3.11", "3.12"],
        )
        self.assertEqual(matrix, [])

    def test_unknown_platform_raises(self):
        with self.assertRaises(ValueError):
            m.generate_jax_matrix_for_release_type(
                release_type="dev", platform="unknown"
            )

    def test_release_refs_build_release_wheels(self):
        # Configs without wheel_type default to release wheels; the fake tip
        # explicitly opts into nightly wheels.
        matrix = m.generate_jax_matrix_for_release_type(
            release_type="prerelease",
            platform="linux",
        )

        self.assertGreater(len(matrix), 0)
        for row in matrix:
            self.assertEqual(row["wheel_type"], "release")

    def test_bkc_releases_have_empty_matrices(self):
        # BKC releases skip JAX builds, including when inputs select a version.
        for release_type in ("dev-bkc", "nightly-bkc"):
            with self.subTest(release_type=release_type):
                self.assertEqual(
                    m.generate_jax_matrix_for_release_type(
                        release_type=release_type,
                        platform="linux",
                    ),
                    [],
                )
                self.assertEqual(
                    m.generate_jax_matrix_for_release_type(
                        release_type=release_type,
                        platform="linux",
                        python_versions=["3.12"],
                        jax_refs=["rocm-jaxlib-vFAKE-old"],
                    ),
                    [],
                )

    def test_generated_rows_cover_workflow_matrix_inputs(self):
        # workflow file like:
        #
        #   matrix:
        #     include: ${{ fromJSON(needs.setup_matrix.outputs.jax_matrix) }}
        #
        # Then it passes values to the build workflow using expressions like:
        #   with:
        #     test_amdgpu_family: ${{ inputs.test_amdgpu_family }}
        #     python_version: ${{ matrix.python_version }}
        #     jax_ref: ${{ matrix.jax_ref }}
        #
        # This test checks that all `${{ matrix. }}` values are produced for
        # every row in the generated matrix. It intentionally does not check
        # that every generated key is consumed by each workflow; if we want to
        # enforce exact schemas, do that with generator-local tests.
        matrix = m.generate_jax_matrix_for_release_type(
            release_type="dev",
            platform="linux",
            python_versions=["3.12"],
        )
        self.assertGreater(len(matrix), 0)

        # Both matrix consumers: the release entry point and the CI entry point.
        for workflow_name in [
            "multi_arch_release_linux_jax_wheels.yml",
            "multi_arch_ci_linux.yml",
        ]:
            with self.subTest(workflow=workflow_name):
                workflow = load_workflow(WORKFLOWS_DIR / workflow_name)
                job = get_workflow_job(workflow, "build_jax_wheels")
                matrix_references = get_matrix_references(job["with"])
                self.assertGreater(len(matrix_references), 0)

                for row in matrix:
                    # This checks the row schema, not whether values are
                    # truthy. Empty values are allowed, such as gfx_arch=""
                    # for native JAX builds. Undefined values are not: if the
                    # workflow reads `matrix.unknown`, this test fails until
                    # the generator emits that key for every row.
                    self.assertEqual(matrix_references - set(row), set())

    def test_build_workflows_accept_generated_row_keys(self):
        # Both build workflows must accept any row the generator can emit, so
        # a ref config can be moved between the CI and release defaults (or
        # dispatched to either build workflow) without a workflow change. Every
        # row key except jax_label, which only names the calling job, is an
        # input on each build workflow; the callers forward what they need.
        matrix = m.generate_jax_matrix(
            release_type="dev",
            jax_refs=["rocm-jaxlib-vFAKE-new", "fake-tip"],
            python_versions=["3.13"],
        )
        self.assertEqual(len(matrix), 2)
        row_keys = set().union(*(set(row) for row in matrix)) - {"jax_label"}
        self.assertIn("wheel_type", row_keys)

        for workflow_name in [
            "multi_arch_build_linux_jax_wheels.yml",
            "multi_arch_build_linux_jax_wheels_ci.yml",
        ]:
            with self.subTest(workflow=workflow_name):
                workflow = load_workflow(WORKFLOWS_DIR / workflow_name)
                self.assertEqual(row_keys - get_workflow_call_inputs(workflow), set())

    def test_ref_excluded_python_versions_are_filtered(self):
        # The old ref has no exclusions, the new ref excludes one version, and
        # tip excludes two. Filtering must preserve all other combinations.
        matrix = m.generate_jax_matrix_for_release_type(
            release_type="dev",
            platform="linux",
        )
        combos = {(row["python_version"], row["jax_ref"]) for row in matrix}

        self.assertEqual(
            combos,
            {
                ("3.11", "rocm-jaxlib-vFAKE-old"),
                ("3.12", "rocm-jaxlib-vFAKE-old"),
                ("3.13", "rocm-jaxlib-vFAKE-old"),
                ("3.12", "rocm-jaxlib-vFAKE-new"),
                ("3.13", "rocm-jaxlib-vFAKE-new"),
                ("3.13", "fake-upstream-main"),
            },
        )

    def test_ci_uses_default_ref_and_python_version(self):
        matrix = m.generate_jax_matrix_for_release_type(
            release_type="ci", platform="linux"
        )
        self.assertEqual(
            [(row["python_version"], row["jax_ref"]) for row in matrix],
            [("3.12", "rocm-jaxlib-vFAKE-new")],
        )

    def test_asan_releases_build_only_the_ci_ref_and_python(self):
        for build_variant in m.ASAN_BUILD_VARIANTS:
            with self.subTest(build_variant=build_variant):
                matrix = m.generate_jax_matrix_for_release_type(
                    release_type="nightly",
                    platform="linux",
                    build_variant=build_variant,
                )
                self.assertEqual(
                    [(row["python_version"], row["jax_ref"]) for row in matrix],
                    [("3.12", "rocm-jaxlib-vFAKE-new")],
                )

    def test_unknown_build_variant_raises(self):
        with self.assertRaises(ValueError):
            m.generate_jax_matrix_for_release_type(
                release_type="nightly",
                platform="linux",
                build_variant="tsan",
            )

    def test_unknown_release_type_raises(self):
        with self.assertRaises(ValueError):
            m.generate_jax_matrix_for_release_type(
                release_type="unknown",
                platform="linux",
            )

    def test_unknown_jax_ref_raises(self):
        with self.assertRaises(ValueError):
            m.generate_jax_matrix_for_release_type(
                release_type="ci",
                platform="linux",
                jax_refs=["unknown-jax-ref"],
            )


class ConfiguredJaxReleaseMatrixTest(unittest.TestCase):
    def test_ci_and_prerelease_only_build_pinned_refs(self):
        for platform in m.CI_JAX_REFS:
            refs = [*m.CI_JAX_REFS[platform], *m.RELEASE_STABLE_JAX_REFS[platform]]
            for ref in refs:
                with self.subTest(platform=platform, ref=ref):
                    self.assertEqual(
                        m.JAX_REF_CONFIGS[ref].get("wheel_type", "release"), "release"
                    )

    def test_current_policy_generates_nonempty_matrices_without_duplicate_rows(self):
        # Keep dangling refs and duplicate entries detectable when the live
        # configuration changes, without maintaining a second release list.
        for platform in m.CI_JAX_REFS:
            for release_type in m.RELEASE_TYPES:
                if release_type.endswith("-bkc"):
                    continue
                with self.subTest(platform=platform, release_type=release_type):
                    matrix = m.generate_jax_matrix_for_release_type(
                        release_type=release_type, platform=platform
                    )
                    self.assertTrue(matrix)
                    combinations = {
                        (row["python_version"], row["jax_ref"]) for row in matrix
                    }
                    self.assertEqual(len(matrix), len(combinations))

    def test_exactly_one_row_triggers_xla_tests(self):
        # test_xla rides along on exactly one representative cell
        # (XLA_TEST_PYTHON_VERSION, XLA_TEST_JAX_REF) per release type, so a
        # release run pays for the XLA bazel suite once rather than once per
        # (python_version, jax_ref) combination.
        for release_type in set(m.RELEASE_TYPES) - {"ci", "dev-bkc", "nightly-bkc"}:
            with self.subTest(release_type=release_type):
                matrix = m.generate_jax_matrix_for_release_type(
                    release_type=release_type,
                    platform="linux",
                )
                flagged = [row for row in matrix if row["trigger_xla_tests"]]
                self.assertEqual(len(flagged), 1)
                self.assertEqual(
                    (flagged[0]["python_version"], flagged[0]["jax_ref"]),
                    (m.XLA_TEST_PYTHON_VERSION, m.XLA_TEST_JAX_REF),
                )

    def test_trigger_xla_tests_false_when_representative_cell_is_excluded(self):
        # A caller that narrows the matrix away from the representative cell
        # gets no XLA signal at all, rather than a KeyError or a wrong row.
        other_ref = next(ref for ref in m.JAX_REF_CONFIGS if ref != m.XLA_TEST_JAX_REF)
        matrix = m.generate_jax_matrix(
            release_type="dev",
            jax_refs=[other_ref],
            python_versions=[m.XLA_TEST_PYTHON_VERSION],
        )

        self.assertGreater(len(matrix), 0)
        self.assertFalse(any(row["trigger_xla_tests"] for row in matrix))


if __name__ == "__main__":
    unittest.main()
