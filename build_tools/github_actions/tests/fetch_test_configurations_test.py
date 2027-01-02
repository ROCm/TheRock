# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT


from pathlib import Path
import os
import shlex
import sys
import json
import unittest
from unittest.mock import patch

# Add repo root to PYTHONPATH
sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
# install_rocm_from_artifacts.py lives in build_tools/.
sys.path.insert(0, os.fspath(Path(__file__).parent.parent.parent))
# determine_rocm_test_dependencies.py lives in test_tools/.
sys.path.insert(0, os.fspath(Path(__file__).parents[3] / "test_tools"))

import configure_multi_arch_ci
import determine_rocm_test_dependencies
import fetch_test_configurations
import install_rocm_from_artifacts


def _monorepo_projects_to_test(*superrepos):
    """The PROJECTS_TO_TEST a monorepo-bump run hands this script.

    Computed from the real consumer graph rather than hardcoded, so the scope
    this exercises is the one CI would actually produce.
    """
    selected = determine_rocm_test_dependencies.get_superrepo_subprojects_to_test(
        list(superrepos)
    )
    return ",".join(
        sorted(determine_rocm_test_dependencies._to_ci_test_selectors(selected))
    )


def _projects_to_test(*changed):
    """The PROJECTS_TO_TEST a run scoped to these changed projects hands down."""
    selected = determine_rocm_test_dependencies.get_subprojects_to_test(list(changed))
    return ",".join(
        sorted(determine_rocm_test_dependencies._to_ci_test_selectors(selected))
    )


def _skip_stages_for(*build_stages):
    """The SKIP_STAGES a build limited to build_stages hands down."""
    return ",".join(
        s
        for s in fetch_test_configurations.get_topology().build_stages
        if s not in build_stages
    )


def _stage_allowlist(*build_stages):
    """The components those build stages can test."""
    return fetch_test_configurations.components_for_stages(list(build_stages))


def _families(family="gfx94x", prefix="linux-mi300", **pools):
    """One family with an 8-GPU pool and a 2-GPU pool, for get_all_families fakes."""
    return {
        family: {
            "linux": {
                "test-runs-on-multi-gpu": f"{prefix}-mgpu",
                "test-runs-on-2gpu": f"{prefix}-2gpu",
                **pools,
            }
        }
    }


class FetchTestConfigurationsTest(unittest.TestCase):
    def setUp(self):
        # Save environment so tests don't leak state
        self._orig_env = os.environ.copy()
        # Save sys.argv so tests don't leak state
        self._orig_argv = sys.argv.copy()
        # Save module-level attributes that tests may change
        self._orig_get_all_families = (
            fetch_test_configurations.get_all_families_for_trigger_types
        )
        # Snapshot the matrix keys so tests can inject temporary jobs and have
        # them removed in tearDown.
        self._orig_test_matrix_keys = set(fetch_test_configurations.test_matrix.keys())

        os.environ["AMDGPU_FAMILIES"] = "gfx94X-dcgpu"
        os.environ["TEST_TYPE"] = "full"
        os.environ["TEST_LABELS"] = "[]"
        os.environ["PROJECTS_TO_TEST"] = "*"
        os.environ["SKIP_STAGES"] = ""
        os.environ.pop("AMDGPU_TARGETS", None)
        # Not a manual run unless a test says so (see _manual_test_runs_on).
        os.environ.pop("GITHUB_EVENT_NAME", None)
        os.environ.pop("GITHUB_ACTOR", None)

        # Default to linux platform
        sys.argv = ["fetch_test_configurations.py", "--platform=linux"]

        # Capture gha_set_output instead of writing to GitHub
        self.gha_output = {}

        def fake_gha_set_output(payload):
            self.gha_output.update(payload)

        fetch_test_configurations.gha_set_output = fake_gha_set_output

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._orig_env)
        sys.argv = self._orig_argv
        # Restore module-level attributes
        fetch_test_configurations.get_all_families_for_trigger_types = (
            self._orig_get_all_families
        )
        # Remove any temporary jobs injected by a test.
        for key in list(fetch_test_configurations.test_matrix.keys()):
            if key not in self._orig_test_matrix_keys:
                del fetch_test_configurations.test_matrix[key]

    def _get_test_config(self):
        self.assertIn("test_config", self.gha_output)
        return json.loads(self.gha_output["test_config"])

    def _get_components(self):
        return self._get_test_config()["components"]

    def _get_sanity(self):
        return self._get_test_config()["sanity_component"]

    # -----------------------
    # Basic selection tests
    # -----------------------

    def test_linux_jobs_selected(self):
        fetch_test_configurations.run()
        components = self._get_components()

        self.assertGreater(len(components), 0)
        for job in components:
            self.assertIn("linux", job["platform"])

    def test_windows_jobs_selected(self):
        sys.argv = ["fetch_test_configurations.py", "--platform=windows"]
        # Use gfx110x for Windows since gfx94x doesn't have a Windows test runner
        os.environ["AMDGPU_FAMILIES"] = "gfx110X-all"

        fetch_test_configurations.run()
        components = self._get_components()

        self.assertGreater(len(components), 0)
        for job in components:
            self.assertIn("windows", job["platform"])

    def test_internal_only_keys_are_not_emitted(self):
        # These only drive filtering inside compute_test_configurations(), but
        # are repeated on every component in a payload the workflows pass
        # around, so they are stripped before being handed back.
        fetch_test_configurations.run()
        components = self._get_components()
        components.append(self._get_sanity())
        self.assertGreater(len(components), 1)

        for job in components:
            leaked = fetch_test_configurations._INTERNAL_ONLY_KEYS & job.keys()
            self.assertEqual(leaked, set(), f"{job['job_name']} leaked {leaked}")
            # Keys the workflows read must survive the stripping. Multi-GPU
            # components carry multi_gpu_runner in place of test_runner, which
            # is the fallback test_artifacts.yml already encodes.
            self.assertTrue(
                job.keys() & {"test_runner", "multi_gpu_runner"},
                f"{job['job_name']} has no runner key",
            )
            self.assertIn("platform", job)

    def test_rocprofiler_sdk_submits_to_cdash(self):
        config = fetch_test_configurations.test_matrix["rocprofiler-sdk"]
        self.assertIn("--enable-cdash", config["test_script"])

    def test_single_project_filter(self):
        os.environ["PROJECTS_TO_TEST"] = "hipblas"

        fetch_test_configurations.run()
        components = self._get_components()

        self.assertEqual(len(components), 1)
        self.assertEqual(components[0]["job_name"], "hipblas")

    def test_explicit_test_label_adds_to_the_scope(self):
        # A TheRock PR that only bumps rocm-libraries scopes the matrix away from
        # rocm-systems, where RCCL lives, so the graph-derived selection leaves
        # rccl out. An explicit test:rccl label is a maintainer asking for that
        # job anyway, and it must still be scheduled -- *alongside* the scope,
        # not instead of it. Asking for one more component says nothing about
        # the components the diff actually touched.
        # https://github.com/ROCm/TheRock/pull/10434#discussion_r4832525004
        projects = _monorepo_projects_to_test("rocm-libraries")
        self.assertNotIn("rccl", projects.split(","))

        os.environ["PROJECTS_TO_TEST"] = projects
        os.environ["TEST_LABELS"] = json.dumps(["test:rccl"])

        fetch_test_configurations.run()

        jobs = {c["job_name"] for c in self._get_components()}
        self.assertIn("rccl", jobs)
        self.assertIn("rocblas", jobs)

    def test_out_of_scope_label_does_not_subtract_the_scope(self):
        # The regression this pins: a test:* label used to replace the scope
        # rather than add to it, so test:rccl on a rocBLAS change dropped
        # rocBLAS's own suites and left the run reporting green on nothing.
        scope = _projects_to_test("rocblas")
        self.assertNotIn("rccl", scope.split(","))

        os.environ["PROJECTS_TO_TEST"] = scope
        os.environ["TEST_LABELS"] = json.dumps(["test:rccl"])

        fetch_test_configurations.run()
        jobs = {c["job_name"] for c in self._get_components()}

        os.environ["TEST_LABELS"] = "[]"
        self.gha_output.clear()
        fetch_test_configurations.run()
        unlabelled = {c["job_name"] for c in self._get_components()}

        self.assertEqual(jobs, unlabelled | {"rccl"})

    def test_label_inside_the_scope_does_not_shrink_it(self):
        # test:rocblas on a rocblas change says nothing the diff did not already
        # say, so it must not collapse the suites that change selects down to
        # one. Contrast test_label_without_a_scope_is_the_whole_selection, where
        # there is no scope and so the label decides on its own.
        scope = _projects_to_test("rocblas")
        self.assertIn("rocblas", scope.split(","))

        os.environ["PROJECTS_TO_TEST"] = scope
        os.environ["TEST_LABELS"] = json.dumps(["test:rocblas"])

        fetch_test_configurations.run()

        # rocblas-multi-gpu comes with rocblas (its base_project) on the full tier.
        self.assertEqual(
            {c["job_name"] for c in self._get_components()},
            set(scope.split(",")) | {"rocblas-multi-gpu"},
        )

    def test_label_without_a_scope_is_the_whole_selection(self):
        # With no changed_projects there is no diff-derived scope to defer to,
        # so the label alone decides.
        os.environ["PROJECTS_TO_TEST"] = "*"
        os.environ["TEST_LABELS"] = json.dumps(["test:rocblas"])

        fetch_test_configurations.run()

        # rocblas-multi-gpu comes with rocblas (its base_project) on the full tier.
        self.assertEqual(
            {c["job_name"] for c in self._get_components()},
            {"rocblas", "rocblas-multi-gpu"},
        )

    def test_ci_control_labels_are_not_component_selectors(self):
        # "test:" used to be stripped before ci:* labels were dropped, so the
        # architecture control ci:test:gfx94x read as the component "gfx94x" --
        # and with no scope the labels are the whole selection, so it emptied
        # the matrix and left sanity to carry the run green.
        # https://github.com/ROCm/TheRock/pull/10434#discussion_r4881432694
        os.environ["PROJECTS_TO_TEST"] = "*"
        fetch_test_configurations.run()
        unlabelled = {c["job_name"] for c in self._get_components()}
        self.assertGreater(len(unlabelled), 1)

        for labels, expected in [
            (["ci:test:gfx94x"], unlabelled),
            (["ci:build:gfx94x", "ci:test:gfx94x"], unlabelled),
            (["ci:run-multi-gpu"], unlabelled),
            # Dropping the control label leaves the real one the selection.
            # rocblas-multi-gpu comes with rocblas (its base_project) here.
            (["ci:test:gfx94x", "test:rocblas"], {"rocblas", "rocblas-multi-gpu"}),
        ]:
            with self.subTest(labels=labels):
                self.gha_output.clear()
                os.environ["TEST_LABELS"] = json.dumps(labels)
                fetch_test_configurations.run()
                self.assertEqual(
                    {c["job_name"] for c in self._get_components()}, expected
                )

    def test_unrelated_skipped_stage_keeps_available_components(self):
        # wsl-rocdxg builds none of these, so skipping it must select what
        # skipping nothing selects. These six had no stage attributed, so any
        # non-empty SKIP_STAGES dropped them from the availability gate.
        # https://github.com/ROCm/TheRock/pull/10434#discussion_r4881441658
        for projects in [
            "libhipcxx_amdclang,libhipcxx_hiprtc",
            "tensilelite,tensilelite-common",
            "hipdnn_install,hipdnn-cudnn-samples",
        ]:
            for skipped in ["", "wsl-rocdxg"]:
                with self.subTest(projects=projects, skipped=skipped):
                    self.gha_output.clear()
                    os.environ["PROJECTS_TO_TEST"] = projects
                    os.environ["SKIP_STAGES"] = skipped
                    fetch_test_configurations.run()
                    self.assertEqual(
                        {c["job_name"] for c in self._get_components()},
                        set(projects.split(",")),
                    )

    def test_stage_allowlist_does_not_widen_project_scope(self):
        # A partial build's allowlist covers every component of the stages it
        # ran: math-libs produces 20, but a rocblas diff only reaches 7 of them
        # through the graph. The allowlist is a ceiling, so the other 13 stay
        # out -- they share a build stage with rocblas, not a dependency on it.
        # https://github.com/ROCm/TheRock/pull/10434#discussion_r4847531564
        os.environ["PROJECTS_TO_TEST"] = _projects_to_test("rocblas")
        os.environ["SKIP_STAGES"] = _skip_stages_for("math-libs")

        fetch_test_configurations.run()
        jobs = {c["job_name"] for c in self._get_components()}

        self.assertIn("rocblas", jobs)
        for unrelated in ["rocfft", "rocrand", "rocprim", "hipcub", "rocthrust"]:
            self.assertIn(unrelated, _stage_allowlist("math-libs"))
            self.assertNotIn(unrelated, jobs)

    def test_stage_allowlist_drops_unbuilt_consumers(self):
        # The graph runs downstream to consumers while build_stages is the
        # upstream closure, so the scope can name components the build never
        # produced: a rocdecode change pulls in rocprofiler-sdk, which
        # compiler-runtime builds and a media-libs-only build does not.
        scope = _projects_to_test("rocdecode")
        self.assertIn("rocprofiler-sdk", scope.split(","))
        self.assertNotIn("rocprofiler-sdk", _stage_allowlist("media-libs"))

        os.environ["PROJECTS_TO_TEST"] = scope
        os.environ["SKIP_STAGES"] = _skip_stages_for("media-libs")

        fetch_test_configurations.run()
        jobs = {c["job_name"] for c in self._get_components()}

        self.assertEqual(jobs, {"rocdecode"})

    def test_stage_allowlist_bounds_an_explicit_label(self):
        # A test:* label adds to the project scope but cannot reach past the
        # allowlist: no label conjures artifacts the build never produced. rccl
        # is built by comm-libs, so a math-libs build has nothing to run it
        # against. The label drops out and the scope it was added to survives --
        # an unsatisfiable request must not cost the run its real coverage.
        os.environ["PROJECTS_TO_TEST"] = "rocblas"
        os.environ["TEST_LABELS"] = json.dumps(["test:rccl"])
        os.environ["SKIP_STAGES"] = _skip_stages_for("math-libs")

        fetch_test_configurations.run()

        # rocblas-multi-gpu comes with rocblas (its base_project) on the full tier.
        self.assertEqual(
            {c["job_name"] for c in self._get_components()},
            {"rocblas", "rocblas-multi-gpu"},
        )

    def test_group_label_runs_every_member_its_stage_built(self):
        # test:rocgdb selects no job by that name: it expands to rocgdb-cpu and
        # rocgdb-gpu, both built by debug-tools. Setup validates the label the
        # same way, so the two sides agree on what the label means.
        # https://github.com/ROCm/TheRock/pull/10434#pullrequestreview-6264937419
        allowlist = _stage_allowlist("debug-tools")
        self.assertNotIn("rocgdb", allowlist)

        os.environ["PROJECTS_TO_TEST"] = "rocblas"
        os.environ["TEST_LABELS"] = json.dumps(["test:rocgdb"])
        os.environ["SKIP_STAGES"] = _skip_stages_for("debug-tools")

        fetch_test_configurations.run()

        self.assertEqual(
            {c["job_name"] for c in self._get_components()},
            {"rocgdb-cpu", "rocgdb-gpu"},
        )

    def test_sanity_follows_skipped_stages(self):
        # The same stage allowlist must apply to sanity even when project and
        # label filters select unrelated component tests.
        for platform, family in [("linux", "gfx94X-dcgpu"), ("windows", "gfx110X-all")]:
            # Skipping math-libs also takes hipblas's own artifacts with it, so
            # that row expects no component rather than hipblas.
            for skipped, sanity_runs, components in [
                ("", True, ["hipblas"]),
                ("emulation", True, ["hipblas"]),
                ("compiler-runtime", False, ["hipblas"]),
                ("compiler-runtime,math-libs", False, []),
            ]:
                with self.subTest(platform=platform, skipped=skipped):
                    sys.argv = [
                        "fetch_test_configurations.py",
                        f"--platform={platform}",
                    ]
                    os.environ.update(
                        AMDGPU_FAMILIES=family,
                        SKIP_STAGES=skipped,
                        PROJECTS_TO_TEST="hipblas",
                        TEST_LABELS='["test:hipblas"]',
                    )
                    fetch_test_configurations.run()
                    sanity = self._get_sanity()
                    self.assertEqual(sanity is not None, sanity_runs)
                    if sanity_runs:
                        self.assertEqual(sanity["job_name"], "sanity")
                        self.assertTrue(sanity["test_runner"])
                    self.assertEqual(
                        [c["job_name"] for c in self._get_components()], components
                    )

    def test_component_follows_configured_skipped_stages(self):
        os.environ["PROJECTS_TO_TEST"] = "hipblas,rocblas"
        with patch.dict(
            fetch_test_configurations.test_matrix["hipblas"],
            {"skip_stages": ["math-libs", "primitives"]},
        ):
            # rocblas-multi-gpu comes with rocblas (its base_project) on the full tier.
            rocblas = {"rocblas", "rocblas-multi-gpu"}
            # math-libs builds rocblas too, so skipping it leaves nothing to
            # run; the rows isolating this mechanism skip a stage that builds
            # neither component.
            for skipped, expected in [
                ("", {"hipblas"} | rocblas),
                ("emulation", {"hipblas"} | rocblas),
                ("math-libs", set()),
                ("primitives", rocblas),
                ("emulation,primitives", rocblas),
            ]:
                with self.subTest(skipped=skipped):
                    os.environ["SKIP_STAGES"] = skipped
                    fetch_test_configurations.run()
                    self.assertEqual(
                        {c["job_name"] for c in self._get_components()}, expected
                    )

    def test_test_labels_filter(self):
        os.environ["TEST_LABELS"] = json.dumps(["rocblas", "hipblas"])

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        # rocblas-multi-gpu comes with rocblas (its base_project) on the full tier.
        self.assertEqual(names, {"rocblas", "rocblas-multi-gpu", "hipblas"})

    # -----------------------
    # TEST_LABELS handling
    # -----------------------

    def test_empty_test_labels_env_is_handled(self):
        # Regression test: json.loads("") used to crash
        os.environ["TEST_LABELS"] = ""

        # Should not raise
        fetch_test_configurations.run()
        components = self._get_components()

        self.assertGreater(len(components), 0)

    def test_missing_test_labels_env_is_handled(self):
        # Regression test: missing TEST_LABELS should behave like []
        if "TEST_LABELS" in os.environ:
            del os.environ["TEST_LABELS"]

        # Should not raise
        fetch_test_configurations.run()
        components = self._get_components()

        self.assertGreater(len(components), 0)

    # -----------------------
    # kpack debug opt-out
    # -----------------------

    def test_kpack_debug_opt_out_passed_through(self):
        # A component opts out of kpack debug logs by setting
        # "rocm_kpack_debug": "0" on its test_matrix entry. fetch_test_configurations
        # passes the field through verbatim; the "1" default and the debug-re-run
        # override both live in the workflow YAML, not here.
        self._inject_job("kpack-opt-out", rocm_kpack_debug="0")

        fetch_test_configurations.run()
        components = self._get_components()

        job = next(j for j in components if j["job_name"] == "kpack-opt-out")
        self.assertEqual(job["rocm_kpack_debug"], "0")

    def test_kpack_debug_absent_when_not_set(self):
        # When a component omits "rocm_kpack_debug", the field is not emitted and
        # the workflow applies its "1" default via fromJSON(...).rocm_kpack_debug.
        self._inject_job("kpack-default")

        fetch_test_configurations.run()
        components = self._get_components()

        job = next(j for j in components if j["job_name"] == "kpack-default")
        self.assertNotIn("rocm_kpack_debug", job)

    # -----------------------
    # Sharding behavior
    # -----------------------

    def test_full_test_uses_all_shards(self):
        fetch_test_configurations.run()
        components = self._get_components()

        hipblaslt = next(j for j in components if j["job_name"] == "hipblaslt")
        self.assertEqual(hipblaslt["total_shards"], 6)
        self.assertEqual(hipblaslt["shard_arr"], [1, 2, 3, 4, 5, 6])

    def test_quick_test_forces_single_shard(self):
        os.environ["TEST_TYPE"] = "quick"

        fetch_test_configurations.run()
        components = self._get_components()

        for job in components:
            self.assertEqual(job["total_shards"], 1)
            self.assertEqual(job["shard_arr"], [1])

    def test_platform_specific_shards(self):
        os.environ["PROJECTS_TO_TEST"] = "hipblaslt"
        fetch_test_configurations.run()
        components = self._get_components()
        hipblaslt_linux = components[0]

        # Use gfx110x for Windows since gfx94x doesn't have a Windows test runner
        os.environ["AMDGPU_FAMILIES"] = "gfx110X-all"
        sys.argv = ["fetch_test_configurations.py", "--platform=windows"]
        fetch_test_configurations.run()
        components = self._get_components()
        hipblaslt_windows = components[0]

        self.assertNotEqual(
            hipblaslt_linux["total_shards"], hipblaslt_windows["total_shards"]
        )

    # -----------------------
    # tensilelite ctest-stage gating (AIHPBLAS-4410)
    # -----------------------

    def test_tensilelite_standard_appends_ctest_stage(self):
        """TEST_TYPE=standard should append the ctest stage and extend the timeout."""
        os.environ["PROJECTS_TO_TEST"] = "tensilelite"
        os.environ["TEST_TYPE"] = "standard"

        fetch_test_configurations.run()
        components = self._get_components()

        tensilelite = next(j for j in components if j["job_name"] == "tensilelite")
        self.assertIn(
            "TEST_COMPONENT=hipblaslt-tensilelite", tensilelite["test_script"]
        )
        self.assertIn("test_runner.py", tensilelite["test_script"])
        self.assertEqual(tensilelite["timeout_minutes"], 30)

    def test_tensilelite_quick_omits_ctest_stage(self):
        """TEST_TYPE=quick should not append the ctest stage or extend the timeout."""
        os.environ["PROJECTS_TO_TEST"] = "tensilelite"
        os.environ["TEST_TYPE"] = "quick"

        fetch_test_configurations.run()
        components = self._get_components()

        tensilelite = next(j for j in components if j["job_name"] == "tensilelite")
        self.assertNotIn(
            "TEST_COMPONENT=hipblaslt-tensilelite", tensilelite["test_script"]
        )
        self.assertEqual(tensilelite["timeout_minutes"], 15)

    # -----------------------
    # tensilelite-common (Tensile/Tests/common on real hardware)
    # -----------------------

    def test_tensilelite_common_runs_only_on_opted_in_families(self):
        """Families without skip-gfxNNNN coverage would run every config, so the job is opt-in."""
        os.environ["PROJECTS_TO_TEST"] = "tensilelite-common"
        expected = {
            "gfx90a": True,
            "gfx94X-dcgpu": True,
            "gfx950-dcgpu": True,
            "gfx120X-all": True,
            "gfx110X-all": False,
            "gfx1151": False,
            "gfx1150": False,
        }
        for family, selected in expected.items():
            with self.subTest(family=family):
                os.environ["AMDGPU_FAMILIES"] = family
                self.assertEqual(
                    "tensilelite-common" in self._selected_names(), selected
                )

    def test_tensilelite_common_pins_hw_common_category(self):
        """The job must run hw-common at every tier, without the tensilelite ctest stage."""
        os.environ["PROJECTS_TO_TEST"] = "tensilelite-common"
        for test_type in ("quick", "standard", "comprehensive", "full"):
            with self.subTest(test_type=test_type):
                os.environ["TEST_TYPE"] = test_type
                fetch_test_configurations.run()
                job = next(
                    j
                    for j in self._get_components()
                    if j["job_name"] == "tensilelite-common"
                )
                self.assertTrue(
                    job["test_script"].startswith("TEST_CATEGORY=hw-common ")
                )
                self.assertIn("pytest_runner.py", job["test_script"])
                self.assertNotIn(
                    "TEST_COMPONENT=hipblaslt-tensilelite", job["test_script"]
                )
                self.assertEqual(job["timeout_minutes"], 180)

    def test_tensilelite_label_selects_unit_and_common_jobs(self):
        os.environ["TEST_LABELS"] = json.dumps(["test:tensilelite"])
        names = self._selected_names()
        self.assertIn("tensilelite", names)
        self.assertIn("tensilelite-common", names)

    def test_tensilelite_common_label_selects_only_common_job(self):
        os.environ["TEST_LABELS"] = json.dumps(["test:tensilelite-common"])
        self.assertEqual(self._selected_names(), {"tensilelite-common"})

    # -----------------------
    # Exclude-family logic
    # -----------------------

    def test_exclude_family_skips_job(self):
        os.environ["AMDGPU_FAMILIES"] = "gfx1150"

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        self.assertNotIn("rocroller", names)

    # -----------------------
    # include_family / exclude_family matching
    # -----------------------

    def _inject_job(self, name, **extra):
        """Register a temporary linux job and target only it via PROJECTS_TO_TEST."""
        os.environ["PROJECTS_TO_TEST"] = name
        fetch_test_configurations.test_matrix[name] = {
            "job_name": name,
            "platform": ["linux"],
            "total_shards_dict": {"linux": 1},
            **extra,
        }

    def _selected_names(self):
        fetch_test_configurations.run()
        return {job["job_name"] for job in self._get_components()}

    def test_family_matches_by_group_string(self):
        self.assertTrue(
            fetch_test_configurations._family_matches(
                ["gfx94X-dcgpu"], "gfx94X-dcgpu", ["gfx942"]
            )
        )

    def test_family_matches_by_gfx_target(self):
        self.assertTrue(
            fetch_test_configurations._family_matches(
                ["gfx942"], "gfx94X-dcgpu", ["gfx942"]
            )
        )

    def test_family_matches_returns_false_when_absent(self):
        self.assertFalse(
            fetch_test_configurations._family_matches(
                ["gfx1100"], "gfx94X-dcgpu", ["gfx942"]
            )
        )

    def test_family_matches_empty_list_is_false(self):
        self.assertFalse(
            fetch_test_configurations._family_matches([], "gfx94X-dcgpu", ["gfx942"])
        )

    def test_include_family_matches_by_gfx_target(self):
        self._inject_job("inc-match", include_family={"linux": ["gfx942"]})
        self.assertIn("inc-match", self._selected_names())

    def test_include_family_matches_by_group_string(self):
        self._inject_job("inc-group", include_family={"linux": ["gfx94X-dcgpu"]})
        self.assertIn("inc-group", self._selected_names())

    def test_include_family_skips_when_not_listed(self):
        self._inject_job("inc-miss", include_family={"linux": ["gfx1100"]})
        self.assertNotIn("inc-miss", self._selected_names())

    def test_include_family_for_other_platform_does_not_gate(self):
        # An include list scoped to a different platform must not gate this one.
        self._inject_job("inc-otherplat", include_family={"windows": ["gfx1100"]})
        self.assertIn("inc-otherplat", self._selected_names())

    def test_no_include_or_exclude_runs(self):
        self._inject_job("plain")
        self.assertIn("plain", self._selected_names())

    def test_fetch_artifact_args_are_accepted_by_installer(self):
        # test_component.yml passes fetch_artifact_args to install_rocm_from_artifacts.py. A flag
        # it does not know (a typo, or an artifact flag that was removed) is an argparse error
        # that fails the job at runtime, after the build was already paid for.
        for name, component in fetch_test_configurations.test_matrix.items():
            with self.subTest(component=name):
                args = shlex.split(component.get("fetch_artifact_args", ""))
                with patch.object(install_rocm_from_artifacts, "run") as run:
                    install_rocm_from_artifacts.main(
                        ["--run-id", "1", "--amdgpu-family", "gfx94X-dcgpu", *args]
                    )
                run.assert_called_once()

    def test_include_and_exclude_both_match_excludes_wins(self):
        self._inject_job(
            "inc-exc",
            include_family={"linux": ["gfx942"]},
            exclude_family={"linux": ["gfx942"]},
        )
        self.assertNotIn("inc-exc", self._selected_names())

    def test_include_matches_and_exclude_does_not(self):
        self._inject_job(
            "inc-noexc",
            include_family={"linux": ["gfx942"]},
            exclude_family={"linux": ["gfx1100"]},
        )
        self.assertIn("inc-noexc", self._selected_names())

    def test_amdgpu_targets_override_static_targets(self):
        # The caller's targets (after its family overrides) win over the matrix.
        self._inject_job("exc-static", exclude_family={"linux": ["gfx942"]})
        os.environ["AMDGPU_TARGETS"] = "gfx950"
        self.assertIn("exc-static", self._selected_names())
        self.assertEqual(self._get_test_config()["amdgpu_targets"], "gfx950")

    def test_empty_amdgpu_targets_falls_back_to_static_targets(self):
        self._inject_job("exc-blank", exclude_family={"linux": ["gfx942"]})
        os.environ["AMDGPU_TARGETS"] = ""
        self.assertNotIn("exc-blank", self._selected_names())
        self.assertEqual(self._get_test_config()["amdgpu_targets"], "gfx942")

    def test_empty_amdgpu_targets_emits_empty_when_family_has_no_static_targets(self):
        os.environ["AMDGPU_FAMILIES"] = "gfx1150"
        os.environ["AMDGPU_TARGETS"] = ""
        fetch_test_configurations.run()
        self.assertEqual(self._get_test_config()["amdgpu_targets"], "")

    # setUp's AMDGPU_FAMILIES is gfx94X-dcgpu; CI passes its one target.
    def test_gfx94x_dcgpu_target_matches_exclude(self):
        os.environ["AMDGPU_TARGETS"] = "gfx942"
        self._inject_job("exc-942", exclude_family={"linux": ["gfx942"]})
        self.assertNotIn("exc-942", self._selected_names())

    def test_gfx94x_dcgpu_target_matches_include(self):
        os.environ["AMDGPU_TARGETS"] = "gfx942"
        self._inject_job("inc-942", include_family={"linux": ["gfx942"]})
        self.assertIn("inc-942", self._selected_names())

    def test_gfx94x_dcgpu_other_target_does_not_match(self):
        os.environ["AMDGPU_TARGETS"] = "gfx942"
        self._inject_job("exc-950", exclude_family={"linux": ["gfx950"]})
        self.assertIn("exc-950", self._selected_names())

    def test_gfx110x_all_any_target_matches(self):
        os.environ["AMDGPU_FAMILIES"] = "gfx110X-all"
        os.environ["AMDGPU_TARGETS"] = "gfx1100,gfx1101,gfx1102,gfx1103"
        self._inject_job("exc-1101", exclude_family={"linux": ["gfx1101"]})
        self.assertNotIn("exc-1101", self._selected_names())

    def test_gfx110x_all_family_string_matches(self):
        os.environ["AMDGPU_FAMILIES"] = "gfx110X-all"
        os.environ["AMDGPU_TARGETS"] = "gfx1100,gfx1101,gfx1102,gfx1103"
        self._inject_job("inc-family", include_family={"linux": ["gfx110X-all"]})
        self.assertIn("inc-family", self._selected_names())

    def test_gfx110x_all_narrowed_targets_skip_other_targets(self):
        # A caller that overrides the family down to one target no longer matches the others.
        os.environ["AMDGPU_FAMILIES"] = "gfx110X-all"
        os.environ["AMDGPU_TARGETS"] = "gfx1100"
        self._inject_job("exc-1101", exclude_family={"linux": ["gfx1101"]})
        self.assertIn("exc-1101", self._selected_names())

    def test_gfx125x_hipblaslt_and_tensilelite_excluded_for_gfx1250(self):
        os.environ["AMDGPU_FAMILIES"] = "gfx125X-dcgpu"
        for targets in (None, "gfx1250"):
            with self.subTest(targets=targets):
                if targets is None:
                    os.environ.pop("AMDGPU_TARGETS", None)
                else:
                    os.environ["AMDGPU_TARGETS"] = targets
                names = self._selected_names()
                self.assertNotIn("hipblaslt", names)
                self.assertNotIn("tensilelite", names)
                self.assertNotIn("tensilelite-common", names)

    def test_gfx125x_hipblaslt_and_tensilelite_run_for_gfx1250_strict(self):
        os.environ["AMDGPU_FAMILIES"] = "gfx125X-dcgpu"
        os.environ["AMDGPU_TARGETS"] = "gfx1250-strict"
        names = self._selected_names()
        self.assertIn("hipblaslt", names)
        self.assertIn("tensilelite", names)
        self.assertIn("tensilelite-common", names)

    # -----------------------
    # test_types tier gating
    # -----------------------

    def test_test_types_excludes_disallowed_tier(self):
        # A component that opts out of the quick tier is not scheduled on quick.
        os.environ["TEST_TYPE"] = "quick"
        self._inject_job("tt-gated", test_types=["standard", "comprehensive", "full"])
        self.assertNotIn("tt-gated", self._selected_names())

    def test_test_types_includes_allowed_tier(self):
        # The same component runs on a tier that is in its list.
        os.environ["TEST_TYPE"] = "standard"
        self._inject_job("tt-gated", test_types=["standard", "comprehensive", "full"])
        self.assertIn("tt-gated", self._selected_names())

    def test_test_types_omitted_runs_on_all_tiers(self):
        # Without "test_types", a component runs on every tier, including quick.
        os.environ["TEST_TYPE"] = "quick"
        self._inject_job("tt-ungated")
        self.assertIn("tt-ungated", self._selected_names())

    def test_miopen_dbsync_declares_non_quick_tiers(self):
        # miopen-dbsync is a slow specialist check gated to standard/comprehensive/full.
        config = fetch_test_configurations.test_matrix["miopen-dbsync"]
        self.assertEqual(config["test_types"], ["standard", "comprehensive", "full"])

    def test_miopen_dbsync_excluded_on_quick(self):
        # Integration: the real entry is not scheduled on the quick tier.
        os.environ["PROJECTS_TO_TEST"] = "miopen-dbsync"
        os.environ["TEST_TYPE"] = "quick"
        self.assertNotIn("miopen-dbsync", self._selected_names())

    def _dbsync_job(self, families, gated_gpu, gfx_target, family_test_type=None):
        """Run selection for miopen-dbsync on `families`; return its job or None."""
        os.environ["PROJECTS_TO_TEST"] = "miopen-dbsync"
        os.environ["AMDGPU_FAMILIES"] = families
        if gated_gpu:
            # configure_multi_arch_ci blanked the GPU runner (e.g. tests_on_trigger).
            os.environ["TEST_RUNS_ON"] = ""
        target = families.split("-")[0].lower()
        # gfx_target is the family's fetch-gfx-targets, one target or a list.
        targets = [gfx_target] if isinstance(gfx_target, str) else list(gfx_target)
        platform_info = {
            "test-runs-on": "" if gated_gpu else "some-gpu-runner",
            "fetch-gfx-targets": targets,
        }
        if family_test_type:
            platform_info["test_type_for_family"] = family_test_type
        fetch_test_configurations.get_all_families_for_trigger_types = lambda _: {
            target: {"linux": platform_info}
        }
        fetch_test_configurations.run()
        jobs = [j for j in self._get_components() if j["job_name"] == "miopen-dbsync"]
        return jobs[0] if jobs else None

    def test_miopen_dbsync_include_family_covers_cdna_and_gfx1250(self):
        config = fetch_test_configurations.test_matrix["miopen-dbsync"]
        self.assertLessEqual(
            {"gfx942", "gfx950", "gfx90a", "gfx125X-dcgpu"},
            set(config["include_family"]["linux"]),
        )

    def test_miopen_dbsync_declares_only_gfx1250_advisory(self):
        config = fetch_test_configurations.test_matrix["miopen-dbsync"]
        self.assertEqual(config["expect_failure"], {"linux": ["gfx125X-dcgpu"]})

    def test_miopen_dbsync_gfx1250_scheduled_on_cpu_runner_when_gpu_gated(self):
        # gfx125X GPU tests are gated on presubmit and its family caps GPU jobs at
        # quick. This CPU-runner job still runs, at the requested tier.
        os.environ["TEST_TYPE"] = "standard"
        job = self._dbsync_job("gfx125X-dcgpu", True, "gfx1250", "quick")
        self.assertIsNotNone(job)
        self.assertTrue(job["linux_cpu_runner"])
        self.assertTrue(job["test_runner"])
        self.assertEqual(job["test_type"], "standard")

    def test_miopen_dbsync_gfx1250_is_advisory(self):
        job = self._dbsync_job("gfx125X-dcgpu", True, "gfx1250", "quick")
        self.assertIs(job["expect_failure"], True)

    def test_miopen_dbsync_gfx1250_scheduled_on_cpu_runner_when_gpu_tests_run(self):
        # The workflows pass the requested tier, and the family's quick cap only
        # applies to GPU-runner jobs, so this CPU-runner job also runs on nightly.
        os.environ["TEST_TYPE"] = "comprehensive"
        job = self._dbsync_job("gfx125X-dcgpu", False, "gfx1250", "quick")
        self.assertIsNotNone(job)
        self.assertTrue(job["linux_cpu_runner"])
        self.assertEqual(job["test_type"], "comprehensive")

    def test_miopen_dbsync_gfx1250_excluded_when_quick_is_requested(self):
        os.environ["TEST_TYPE"] = "quick"
        self.assertIsNone(self._dbsync_job("gfx125X-dcgpu", False, "gfx1250", "quick"))

    def test_miopen_dbsync_gfx90a_scheduled_on_cpu_runner_when_gpu_gated(self):
        job = self._dbsync_job("gfx90a", True, "gfx90a")
        self.assertIsNotNone(job)
        self.assertTrue(job["linux_cpu_runner"])
        self.assertTrue(job["test_runner"])

    def test_miopen_dbsync_gfx90a_is_blocking(self):
        job = self._dbsync_job("gfx90a", True, "gfx90a")
        self.assertIsNotNone(job)
        self.assertFalse(job.get("expect_failure"))

    def test_miopen_dbsync_gfx950_scheduled_on_cpu_runner_when_gpu_gated(self):
        job = self._dbsync_job("gfx950-dcgpu", True, "gfx950")
        self.assertIsNotNone(job)
        self.assertTrue(job["linux_cpu_runner"])
        self.assertTrue(job["test_runner"])

    def test_miopen_dbsync_gfx950_is_blocking(self):
        job = self._dbsync_job("gfx950-dcgpu", True, "gfx950")
        self.assertIsNotNone(job)
        self.assertFalse(job.get("expect_failure"))

    def test_miopen_dbsync_gfx942_stays_blocking(self):
        job = self._dbsync_job("gfx94X-dcgpu", False, "gfx942")
        self.assertIsNotNone(job)
        self.assertFalse(job.get("expect_failure"))

    def test_miopen_dbsync_excluded_on_other_families(self):
        self.assertIsNone(self._dbsync_job("gfx999X-all", False, "gfx9994"))

    # -----------------------
    # miopen-dbsync include_family selection, with made-up targets
    # -----------------------

    # patch.dict swaps include_family on the real entry for made-up targets. The
    # runner, platform and tier settings stay the real ones, and the tests do not
    # depend on which real targets the production list holds.
    _FAKE_DBSYNC_FAMILY = "gfx999X-all"
    _FAKE_DBSYNC_TARGETS = ["gfx9991", "gfx9992", "gfx9993"]
    _FAKE_DBSYNC_INCLUDE = {"linux": ["gfx9991", "gfx9992"]}

    def test_miopen_dbsync_selected_when_a_family_target_is_listed(self):
        with patch.dict(
            fetch_test_configurations.test_matrix["miopen-dbsync"],
            {"include_family": self._FAKE_DBSYNC_INCLUDE},
        ):
            job = self._dbsync_job(
                self._FAKE_DBSYNC_FAMILY, False, self._FAKE_DBSYNC_TARGETS
            )
        self.assertIsNotNone(job)
        self.assertTrue(job["linux_cpu_runner"])

    def test_miopen_dbsync_selected_when_the_family_is_a_listed_target(self):
        # CI can pass one target as AMDGPU_FAMILIES, with no family entry to expand.
        os.environ["PROJECTS_TO_TEST"] = "miopen-dbsync"
        for target in self._FAKE_DBSYNC_INCLUDE["linux"]:
            with self.subTest(target=target):
                os.environ["AMDGPU_FAMILIES"] = target
                with patch.dict(
                    fetch_test_configurations.test_matrix["miopen-dbsync"],
                    {"include_family": self._FAKE_DBSYNC_INCLUDE},
                ):
                    self.assertIn("miopen-dbsync", self._selected_names())

    def test_miopen_dbsync_not_selected_when_no_target_is_listed(self):
        with patch.dict(
            fetch_test_configurations.test_matrix["miopen-dbsync"],
            {"include_family": self._FAKE_DBSYNC_INCLUDE},
        ):
            self.assertIsNone(
                self._dbsync_job(self._FAKE_DBSYNC_FAMILY, False, ["gfx9993"])
            )
            self.assertIsNone(self._dbsync_job("gfx9993", False, "gfx9993"))

    def test_miopen_dbsync_scheduled_on_cpu_runner_when_gpu_gated(self):
        # A family whose GPU runner is blanked must still get the CPU-only component.
        with patch.dict(
            fetch_test_configurations.test_matrix["miopen-dbsync"],
            {"include_family": self._FAKE_DBSYNC_INCLUDE},
        ):
            job = self._dbsync_job(
                self._FAKE_DBSYNC_FAMILY, True, self._FAKE_DBSYNC_TARGETS
            )
        self.assertIsNotNone(job)
        self.assertTrue(job["linux_cpu_runner"])
        self.assertTrue(job["test_runner"])

    def test_miopen_dbsync_not_selected_on_windows(self):
        # The component is linux-only, so a listed target does not schedule it on Windows.
        sys.argv = ["fetch_test_configurations.py", "--platform=windows"]
        os.environ["PROJECTS_TO_TEST"] = "miopen-dbsync"
        os.environ["AMDGPU_FAMILIES"] = self._FAKE_DBSYNC_FAMILY
        self.assertNotIn("miopen-dbsync", self._selected_names())

    def test_miopen_dbsync_not_scheduled_on_asan_builds(self):
        # StaticFDBSync is compiled out under ASAN, so the job must not be scheduled.
        for build_variant in ("asan", "host-asan", "asan-debug", "host-asan-debug"):
            for families, gfx_target in (
                ("gfx94X-dcgpu", "gfx942"),
                ("gfx950-dcgpu", "gfx950"),
            ):
                with self.subTest(build_variant=build_variant, families=families):
                    os.environ["BUILD_VARIANT"] = build_variant
                    self.assertIsNone(self._dbsync_job(families, False, gfx_target))

    def test_miopen_dbsync_still_scheduled_on_non_asan_builds(self):
        for build_variant in (None, "release", "tsan"):
            with self.subTest(build_variant=build_variant):
                if build_variant is None:
                    os.environ.pop("BUILD_VARIANT", None)
                else:
                    os.environ["BUILD_VARIANT"] = build_variant
                self.assertIsNotNone(self._dbsync_job("gfx94X-dcgpu", False, "gfx942"))

    def test_hipblaslt_rocjitsu_race_is_advisory_on_quick_cpu_only(self):
        os.environ.update(
            PROJECTS_TO_TEST="*",
            TEST_LABELS='["test:hipblaslt"]',
            TEST_TYPE="quick",
            TEST_RUNS_ON="",
            TEST_RUNS_ON_CPU="linux-cpu-test-runner",
        )
        for families, gfx_target in (
            ("gfx94X-dcgpu", "gfx942"),
            ("gfx950-dcgpu", "gfx950"),
        ):
            with self.subTest(families=families):
                os.environ.update(AMDGPU_FAMILIES=families, AMDGPU_TARGETS=gfx_target)
                fetch_test_configurations.run()
                jobs = self._get_components()
                self.assertEqual(
                    [job["job_name"] for job in jobs], ["hipblaslt-rocjitsu-race"]
                )
                job = jobs[0]
                self.assertTrue(job["linux_cpu_runner"])
                self.assertEqual(job["test_runner"], "linux-cpu-test-runner")
                self.assertTrue(job["expect_failure"])

    def test_hipblaslt_rocjitsu_race_requires_both_build_stages(self):
        os.environ.update(PROJECTS_TO_TEST="hipblaslt", AMDGPU_TARGETS="gfx942")
        self.assertIn("hipblaslt-rocjitsu-race", self._selected_names())
        for stage in ("emulation", "math-libs"):
            with self.subTest(stage=stage), patch.dict(os.environ, SKIP_STAGES=stage):
                self.assertNotIn("hipblaslt-rocjitsu-race", self._selected_names())

    def test_hipblaslt_rocjitsu_race_label_selects_race_check(self):
        os.environ.update(
            AMDGPU_TARGETS="gfx942",
            TEST_LABELS='["test:hipblaslt-rocjitsu-race"]',
            TEST_RUNS_ON="linux-gpu-test-runner",
            TEST_RUNS_ON_CPU="linux-cpu-test-runner",
        )
        for scope, expected in (
            ("*", {"hipblaslt-rocjitsu-race"}),
            ("hipblas", {"hipblas", "hipblaslt-rocjitsu-race"}),
        ):
            with self.subTest(scope=scope), patch.dict(
                os.environ, PROJECTS_TO_TEST=scope
            ):
                self.assertEqual(self._selected_names(), expected)

    def test_hipblaslt_solution_indices_is_advisory_nightly_on_cpu_runner(self):
        os.environ.update(
            TEST_TYPE="comprehensive",
            TEST_RUNS_ON="",
            TEST_RUNS_ON_CPU="linux-cpu-test-runner",
            AMDGPU_FAMILIES="gfx950-dcgpu",
            AMDGPU_TARGETS="gfx950",
        )
        fetch_test_configurations.run()
        self.assertEqual(self._get_test_config()["amdgpu_targets"], "gfx950")
        jobs = [
            job
            for job in self._get_components()
            if job["job_name"] == "hipblaslt-solution-indices"
        ]
        self.assertEqual(len(jobs), 1)
        job = jobs[0]
        self.assertTrue(job["linux_cpu_runner"])
        self.assertEqual(job["test_runner"], "linux-cpu-test-runner")
        self.assertTrue(job["expect_failure"])
        self.assertEqual(job["shard_arr"], [1, 2, 3, 4])

        os.environ.update(AMDGPU_FAMILIES="gfx94X-dcgpu", AMDGPU_TARGETS="gfx942")
        self.assertNotIn("hipblaslt-solution-indices", self._selected_names())

    def test_hipblaslt_solution_indices_resolves_blank_amdgpu_targets(self):
        os.environ.update(
            TEST_TYPE="comprehensive",
            TEST_RUNS_ON="",
            TEST_RUNS_ON_CPU="linux-cpu-test-runner",
            AMDGPU_TARGETS="",
        )
        for families, expected_target, expected_scheduled in (
            ("gfx950-dcgpu", "gfx950", True),
            ("gfx94X-dcgpu", "gfx942", False),
        ):
            with self.subTest(families=families):
                os.environ["AMDGPU_FAMILIES"] = families
                fetch_test_configurations.run()
                self.assertEqual(
                    self._get_test_config()["amdgpu_targets"], expected_target
                )
                if expected_scheduled:
                    self.assertIn("hipblaslt-solution-indices", self._selected_names())
                else:
                    self.assertNotIn(
                        "hipblaslt-solution-indices", self._selected_names()
                    )

    def test_hipblaslt_solution_indices_skips_quick_and_standard(self):
        # A full sweep is too slow for quick and standard PR tiers.
        os.environ.update(AMDGPU_FAMILIES="gfx950-dcgpu", AMDGPU_TARGETS="gfx950")
        for test_type in ("quick", "standard"):
            with self.subTest(test_type=test_type):
                os.environ["TEST_TYPE"] = test_type
                self.assertNotIn("hipblaslt-solution-indices", self._selected_names())
        for test_type in ("comprehensive", "full"):
            with self.subTest(test_type=test_type):
                os.environ["TEST_TYPE"] = test_type
                self.assertIn("hipblaslt-solution-indices", self._selected_names())

    def test_hipblaslt_solution_indices_requires_both_build_stages(self):
        os.environ.update(
            TEST_TYPE="comprehensive",
            AMDGPU_FAMILIES="gfx950-dcgpu",
            AMDGPU_TARGETS="gfx950",
        )
        self.assertIn("hipblaslt-solution-indices", self._selected_names())
        for stage in ("emulation", "math-libs"):
            with self.subTest(stage=stage), patch.dict(os.environ, SKIP_STAGES=stage):
                self.assertNotIn("hipblaslt-solution-indices", self._selected_names())

    def test_hipblaslt_solution_indices_can_be_selected_in_a_partial_build(self):
        os.environ.update(
            TEST_TYPE="comprehensive",
            AMDGPU_FAMILIES="gfx950-dcgpu",
            AMDGPU_TARGETS="gfx950",
            SKIP_STAGES="debug-tools",
        )
        with patch.dict(os.environ, PROJECTS_TO_TEST="hipblaslt"):
            self.assertIn("hipblaslt-solution-indices", self._selected_names())
        with patch.dict(os.environ, TEST_LABELS='["test:hipblaslt-solution-indices"]'):
            self.assertEqual(self._selected_names(), {"hipblaslt-solution-indices"})

    def test_skip_build_variant_only_drops_listed_variants(self):
        self._inject_job("asan-incompatible", skip_build_variant=["asan"])
        os.environ["BUILD_VARIANT"] = "asan"
        self.assertNotIn("asan-incompatible", self._selected_names())
        os.environ["BUILD_VARIANT"] = "release"
        self.assertIn("asan-incompatible", self._selected_names())

    def test_skip_build_variant_is_an_exact_match(self):
        self._inject_job("asan-only-listed", skip_build_variant=["asan"])
        os.environ["BUILD_VARIANT"] = "host-asan"
        self.assertIn("asan-only-listed", self._selected_names())

    def test_asan_build_still_schedules_unflagged_components(self):
        self._inject_job("asan-compatible")
        os.environ["BUILD_VARIANT"] = "asan"
        self.assertIn("asan-compatible", self._selected_names())

    def test_asan_build_with_project_filter_keeps_only_unflagged_components(self):
        os.environ["PROJECTS_TO_TEST"] = "miopen-dbsync,rocblas"
        os.environ["BUILD_VARIANT"] = "asan"
        names = self._selected_names()
        self.assertIn("rocblas", names)
        self.assertNotIn("miopen-dbsync", names)

    def test_gpu_components_not_scheduled_on_gated_gfx950(self):
        # The CPU lane must not leak GPU-requiring components onto gated gfx950.
        os.environ["PROJECTS_TO_TEST"] = "miopen-dbsync,rocblas"
        os.environ["AMDGPU_FAMILIES"] = "gfx950-dcgpu"
        os.environ["TEST_RUNS_ON"] = ""
        fetch_test_configurations.get_all_families_for_trigger_types = lambda _: {
            "gfx950": {"linux": {"test-runs-on": "", "fetch-gfx-targets": ["gfx950"]}}
        }
        names = self._selected_names()
        self.assertIn("miopen-dbsync", names)
        self.assertNotIn("rocblas", names)

    # -----------------------
    # expect_failure (per-family advisory jobs)
    # -----------------------

    def _job_by_name(self, name):
        """Run selection and return the emitted job dict for `name`, or None."""
        fetch_test_configurations.run()
        jobs = [j for j in self._get_components() if j["job_name"] == name]
        return jobs[0] if jobs else None

    def test_expect_failure_matches_by_gfx_target(self):
        # Default AMDGPU_FAMILIES is the gfx94X-dcgpu group; "gfx942" is one of its
        # fetch-gfx-targets, so the target form matches -- same as include_family.
        self._inject_job("xf-target", expect_failure={"linux": ["gfx942"]})
        self.assertIs(self._job_by_name("xf-target")["expect_failure"], True)

    def test_expect_failure_matches_by_group_string(self):
        self._inject_job("xf-group", expect_failure={"linux": ["gfx94X-dcgpu"]})
        self.assertIs(self._job_by_name("xf-group")["expect_failure"], True)

    def test_expect_failure_does_not_match_other_family(self):
        # The job is still scheduled; it is just blocking rather than advisory.
        self._inject_job("xf-other", expect_failure={"linux": ["gfx1100"]})
        job = self._job_by_name("xf-other")
        self.assertIsNotNone(job)
        self.assertIs(job["expect_failure"], False)

    def test_expect_failure_is_scoped_per_platform(self):
        # A windows-only declaration does not make the linux job advisory.
        self._inject_job("xf-otherplat", expect_failure={"windows": ["gfx942"]})
        self.assertIs(self._job_by_name("xf-otherplat")["expect_failure"], False)

    def test_expect_failure_omitted_leaves_job_blocking(self):
        # Components that never opt in do not carry the key at all.
        self._inject_job("xf-absent")
        self.assertNotIn("expect_failure", self._job_by_name("xf-absent"))

    def test_expect_failure_is_always_emitted_as_a_bool(self):
        # test_component.yml compares with `== true`, so the declaration map must
        # never survive into the emitted component JSON.
        for name, decl in [
            ("xf-bool-hit", {"linux": ["gfx942"]}),
            ("xf-bool-miss", {"linux": ["gfx1100"]}),
        ]:
            with self.subTest(job=name):
                self._inject_job(name, expect_failure=decl)
                self.assertIsInstance(self._job_by_name(name)["expect_failure"], bool)

    def test_expect_failure_does_not_mutate_test_matrix(self):
        # The boolean is written to the merged copy, so the declaration survives
        # for the next run rather than being consumed by the first one.
        self._inject_job("xf-repeat", expect_failure={"linux": ["gfx942"]})
        self.assertIs(self._job_by_name("xf-repeat")["expect_failure"], True)
        self.assertIs(self._job_by_name("xf-repeat")["expect_failure"], True)
        self.assertEqual(
            fetch_test_configurations.test_matrix["xf-repeat"]["expect_failure"],
            {"linux": ["gfx942"]},
        )

    # -----------------------
    # Multi-GPU logic (RCCL)
    # -----------------------

    def test_multi_gpu_job_included_when_supported(self):
        def fake_get_all_families(_):
            return _families()

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        rccl = next(j for j in components if j["job_name"] == "rccl")
        self.assertEqual(rccl["multi_gpu_runner"], "linux-mi300-2gpu")
        rocshmem = next(j for j in components if j["job_name"] == "rocshmem")
        self.assertEqual(rocshmem["multi_gpu_runner"], "linux-mi300-mgpu")

    def test_multi_gpu_sandbox_runner_selection(self):
        """ASan routes a 2-GPU job to the family's multi-GPU sandbox runner.

        Driven end to end because the family's sandbox key has to survive
        MULTI_GPU_RUNNER_KEYS forwarding to be selectable at all, which a unit
        test on the resolver cannot catch. rccl asks for the "2gpu" pool;
        rocshmem uses the default pool and must never be diverted, since the
        sandbox machines are too small for it.

        A None value in the family patch drops that key; a None expectation
        means rccl is excluded entirely.
        """
        sandbox = "linux-mi300-2gpu-sandbox"
        regular = "linux-mi300-2gpu"
        weighted = [{"label": "lbl-weighted", "count": 2}]
        key = "multi-gpu-sandbox"
        cases = [
            # (why, build_variant, family patch, expected rccl runner)
            ("asan takes the sandbox", "asan", {key: sandbox}, sandbox),
            ("asan-debug too", "asan-debug", {key: sandbox}, sandbox),
            ("release stays off it", "release", {key: sandbox}, regular),
            ("none configured", "asan", {}, regular),
            # Withheld pools are blanked, not removed, by the family matrix.
            ("blank label means none", "asan", {key: ""}, regular),
            # "-labels" otherwise outranks the plain key.
            (
                "sandbox beats weighted labels",
                "asan",
                {key: sandbox, "2gpu-labels": weighted},
                sandbox,
            ),
            # Falling back to the 8-GPU pool would eat a whole node.
            ("no tier to fall back to", "asan", {"2gpu": None}, None),
        ]
        for why, build_variant, patch_keys, expected in cases:
            with self.subTest(why=why, build_variant=build_variant):
                os.environ["BUILD_VARIANT"] = build_variant
                families = _families(
                    **{f"test-runs-on-{k}": v for k, v in patch_keys.items()}
                )
                linux = families["gfx94x"]["linux"]
                for key in [k for k, v in linux.items() if v is None]:
                    del linux[key]
                fetch_test_configurations.get_all_families_for_trigger_types = (
                    lambda _, f=families: f
                )

                fetch_test_configurations.run()
                components = self._get_components()

                rccl = next(
                    (j for j in components if j["job_name"] == "rccl"),
                    None,
                )
                self.assertEqual(rccl and rccl["multi_gpu_runner"], expected)
                # The default pool is not opt-in, so rocshmem never moves.
                rocshmem = next(j for j in components if j["job_name"] == "rocshmem")
                self.assertEqual(rocshmem["multi_gpu_runner"], "linux-mi300-mgpu")

    def test_multi_gpu_job_uses_count_labels_when_available(self):
        """When test-runs-on-multi-gpu-labels is present, select_weighted_label is used."""

        def fake_get_all_families(_):
            return {
                "gfx94x": {
                    "linux": {
                        "test-runs-on": "linux-gfx942-default",
                        "test-runs-on-labels": [
                            {"label": "linux-gfx942-a", "count": 5},
                            {"label": "linux-gfx942-b", "count": 5},
                        ],
                        "test-runs-on-multi-gpu": "linux-mi300-mgpu-default",
                        "test-runs-on-multi-gpu-labels": [
                            {"label": "linux-mi300-mgpu-a", "count": 5},
                            {"label": "linux-mi300-mgpu-b", "count": 5},
                        ],
                    }
                }
            }

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        # Mock select_weighted_label to verify it's called and return known labels
        original_select_weighted_label = fetch_test_configurations.select_weighted_label
        selected_labels = []

        def fake_select_weighted_label(labels_config, context_name):
            selected_labels.append((labels_config, context_name))
            # Return different labels based on whether it's multi-gpu
            if "multi-gpu" in context_name:
                return "linux-mi300-mgpu-a"
            return "linux-gfx942-a"

        fetch_test_configurations.select_weighted_label = fake_select_weighted_label

        try:
            fetch_test_configurations.run()
            components = self._get_components()

            rocshmem = next(j for j in components if j["job_name"] == "rocshmem")
            self.assertEqual(rocshmem["multi_gpu_runner"], "linux-mi300-mgpu-a")
            # Verify select_weighted_label was called for the default-pool jobs,
            # each using a "<job_name>-multi-gpu" context.
            multi_gpu_calls = [c for c in selected_labels if "multi-gpu" in c[1]]
            multi_gpu_contexts = {c[1] for c in multi_gpu_calls}
            self.assertIn("rocshmem-multi-gpu", multi_gpu_contexts)
            # rccl asks for the 2gpu pool, which this family does not have.
            self.assertNotIn("rccl", {j["job_name"] for j in components})
        finally:
            fetch_test_configurations.select_weighted_label = (
                original_select_weighted_label
            )

    def test_multi_gpu_pool_excluded_when_family_lacks_that_pool(self):
        """A family with no matching pool skips the component, never falling back.

        gfx950 has 8-GPU runners but no 2-GPU pool, so rccl must be dropped
        rather than scheduled onto a whole 8-GPU node. Components that want the
        default pool (rocshmem) are unaffected.
        """

        def fake_get_all_families(_):
            return {
                "gfx94x": {
                    "linux": {
                        "test-runs-on": "linux-gfx942-default",
                        "test-runs-on-multi-gpu": "linux-mi300-8gpu",
                    }
                }
            }

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        job_names = {j["job_name"] for j in components}
        self.assertNotIn("rccl", job_names)
        rocshmem = next(j for j in components if j["job_name"] == "rocshmem")
        self.assertEqual(rocshmem["multi_gpu_runner"], "linux-mi300-8gpu")

    def test_multi_gpu_job_excluded_when_not_supported(self):
        os.environ["AMDGPU_FAMILIES"] = "gfx90a"

        def fake_get_all_families(_):
            return {}

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        self.assertNotIn("rccl", names)

    def test_fft_multi_gpu_jobs_included_for_full(self):
        """hipfft/rocfft multi-GPU split jobs are scheduled on multi-GPU runners
        for the full tier when the family supports it."""

        def fake_get_all_families(_):
            return _families()

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        self.assertIn("hipfft-multi-gpu", names)
        self.assertIn("rocfft-multi-gpu", names)
        for name in ("hipfft-multi-gpu", "rocfft-multi-gpu"):
            job = next(j for j in components if j["job_name"] == name)
            self.assertEqual(job["multi_gpu_runner"], "linux-mi300-mgpu")

    def test_fft_multi_gpu_selected_via_base_project_label(self):
        """`test:hipfft`/`test:rocfft` labels select the multi-GPU variants too,
        since they declare base_project even though they have no label of their own."""
        os.environ["TEST_LABELS"] = json.dumps(["test:hipfft", "test:rocfft"])

        def fake_get_all_families(_):
            return _families()

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        self.assertIn("hipfft-multi-gpu", names)
        self.assertIn("rocfft-multi-gpu", names)

    def test_fft_multi_gpu_selected_via_projects_to_test(self):
        """PROJECTS_TO_TEST=hipfft selects the hipfft multi-GPU variant too."""
        os.environ["PROJECTS_TO_TEST"] = "hipfft"

        def fake_get_all_families(_):
            return {
                "gfx94x": {
                    "linux": {
                        "test-runs-on": "linux-mi300-1gpu",
                        "test-runs-on-multi-gpu": "linux-mi300-mgpu",
                    }
                }
            }

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        self.assertIn("hipfft", names)
        self.assertIn("hipfft-multi-gpu", names)
        self.assertNotIn("rocfft-multi-gpu", names)

    def test_fft_multi_gpu_jobs_excluded_for_quick(self):
        """The FFT multi-GPU split jobs only run for comprehensive/full tiers, so
        they are skipped for quick (but the single-GPU fft jobs still run)."""
        os.environ["TEST_TYPE"] = "quick"

        def fake_get_all_families(_):
            return {
                "gfx94x": {
                    "linux": {
                        "test-runs-on": "linux-mi300-1gpu",
                        "test-runs-on-multi-gpu": "linux-mi300-mgpu",
                    }
                }
            }

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        self.assertNotIn("hipfft-multi-gpu", names)
        self.assertNotIn("rocfft-multi-gpu", names)
        self.assertIn("hipfft", names)
        self.assertIn("rocfft", names)

    def test_rocblas_multi_gpu_selected_on_gfx94x(self):
        """`test:rocblas` selects the rocblas multi-GPU split job through its
        base_project, and the job runs on the family's 2-GPU runner."""
        os.environ["TEST_LABELS"] = json.dumps(["test:rocblas"])

        def fake_get_all_families(_):
            return _families(**{"test-runs-on": "linux-mi300-1gpu"})

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        self.assertIn("rocblas", names)
        job = next(j for j in components if j["job_name"] == "rocblas-multi-gpu")
        self.assertEqual(job["multi_gpu_runner"], "linux-mi300-2gpu")

    def test_rocblas_multi_gpu_skipped_outside_gfx94x(self):
        """The rocblas multi-GPU job runs on gfx94X only, so gfx950 skips it even
        though it has a multi-GPU pool and runs the FFT multi-GPU jobs."""
        os.environ["AMDGPU_FAMILIES"] = "gfx950-dcgpu"

        def fake_get_all_families(_):
            return _families(family="gfx950", prefix="linux-gfx950")

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        names = {job["job_name"] for job in self._get_components()}
        self.assertNotIn("rocblas-multi-gpu", names)
        self.assertIn("rocfft-multi-gpu", names)

    def test_multi_gpu_job_excluded_for_quick_tests(self):
        """Multi-GPU tests are skipped on quick runs (temporary capacity constraint)."""
        os.environ["TEST_TYPE"] = "quick"

        def fake_get_all_families(_):
            return _families()

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        # Multi-GPU jobs like rccl/rocshmem should be excluded for quick runs
        self.assertNotIn("rccl", names)
        self.assertNotIn("rocshmem", names)
        self.assertNotIn("rocblas-multi-gpu", names)

    def test_multi_gpu_job_included_for_standard_tests(self):
        """Multi-GPU tests run on standard (and higher) tiers."""
        os.environ["TEST_TYPE"] = "standard"

        def fake_get_all_families(_):
            return _families()

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        # rccl, rocshmem and rocblas-multi-gpu run on the standard tier
        self.assertIn("rccl", names)
        self.assertIn("rocshmem", names)
        self.assertIn("rocblas-multi-gpu", names)

    # -----------------------
    # ci:run-multi-gpu label forcing
    # -----------------------

    def test_enable_multi_gpu_by_label_label_overrides_quick_exclusion(self):
        """ci:run-multi-gpu label should include multi-GPU tests even on quick runs."""
        os.environ["TEST_TYPE"] = "quick"
        os.environ["TEST_LABELS"] = json.dumps(["ci:run-multi-gpu"])

        def fake_get_all_families(_):
            return _families()

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        # Multi-GPU jobs should be included despite quick test type
        self.assertIn("rccl", names)
        self.assertIn("rocshmem", names)

    def test_enable_multi_gpu_by_label_label_enables_unsupported_family(self):
        """ci:run-multi-gpu should force multi-GPU tests even for families without config."""
        os.environ["AMDGPU_FAMILIES"] = "gfx1150"  # Family not in rccl's multi_gpu list
        os.environ["TEST_LABELS"] = json.dumps(["ci:run-multi-gpu"])

        def fake_get_all_families(_):
            # Only gfx1150 has runner config, but rccl only lists gfx94X/gfx950 in multi_gpu
            return _families(family="gfx1150", prefix="linux-gfx1150")

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        # Multi-GPU jobs should be included via force flag
        self.assertIn("rccl", names)
        self.assertIn("rocshmem", names)

    def test_enable_multi_gpu_by_label_label_excluded_when_no_runner(self):
        """ci:run-multi-gpu should not include multi-GPU tests if no runner is configured."""
        os.environ["AMDGPU_FAMILIES"] = "gfx90a"
        os.environ["TEST_LABELS"] = json.dumps(["ci:run-multi-gpu"])

        def fake_get_all_families(_):
            # No multi-GPU runner configured for this family
            return {"gfx90a": {"linux": {"test-runs-on": "linux-gfx90a-runner"}}}

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        # Multi-GPU jobs should still be excluded - no runner available
        self.assertNotIn("rccl", names)
        self.assertNotIn("rocshmem", names)

    def test_enable_multi_gpu_by_label_combined_with_test_labels(self):
        """ci:run-multi-gpu should work alongside test:* labels."""
        os.environ["TEST_TYPE"] = "quick"
        os.environ["TEST_LABELS"] = json.dumps(["ci:run-multi-gpu", "test:rccl"])

        def fake_get_all_families(_):
            return _families()

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        # rccl should be included (test:rccl selects it, ci:run-multi-gpu enables it)
        self.assertIn("rccl", names)
        # rocshmem not selected by test:rccl label
        self.assertNotIn("rocshmem", names)

    # -----------------------
    # Output contract
    # -----------------------

    def test_additional_requirements_files_are_preserved_in_output(self):
        requirements_files = [
            "share/example/requirements.txt",
            "share/example/requirements-test.txt",
        ]
        self._inject_job(
            "custom-requirements",
            additional_requirements_files=requirements_files,
        )

        fetch_test_configurations.run()
        components = self._get_components()

        self.assertEqual(len(components), 1)
        self.assertEqual(
            components[0]["additional_requirements_files"], requirements_files
        )

    def test_windows_hip_tests_emits_pal_and_rocr_entries(self):
        """On Windows, hip-tests runs with both PAL and ROCR backends."""
        sys.argv = ["fetch_test_configurations.py", "--platform=windows"]
        # Use gfx110x for Windows since gfx94x doesn't have a Windows test runner
        os.environ["AMDGPU_FAMILIES"] = "gfx110X-all"
        os.environ["TEST_LABELS"] = json.dumps(["hip-tests"])

        fetch_test_configurations.run()
        components = self._get_components()

        hip_jobs = [j for j in components if "hip-tests" in j["job_name"]]
        self.assertEqual(
            len(hip_jobs), 2, "Expected hip-tests (PAL) and hip-tests (ROCR)"
        )
        names = {j["job_name"] for j in hip_jobs}
        self.assertEqual(names, {"hip-tests (PAL)", "hip-tests (ROCR)"})

        pal = next(j for j in hip_jobs if j["job_name"] == "hip-tests (PAL)")
        self.assertNotIn("expect_failure", pal)
        self.assertEqual(pal["total_shards"], 4)
        self.assertEqual(pal["shard_arr"], [1, 2, 3, 4])

        rocr = next(j for j in hip_jobs if j["job_name"] == "hip-tests (ROCR)")
        self.assertEqual(rocr["total_shards"], 4)
        self.assertEqual(rocr["shard_arr"], [1, 2, 3, 4])

    def test_windows_hip_tests_quick_uses_single_shard(self):
        """On Windows with test_type=quick, PAL/ROCR each use 1 shard."""
        sys.argv = ["fetch_test_configurations.py", "--platform=windows"]
        os.environ["TEST_LABELS"] = json.dumps(["hip-tests"])
        os.environ["TEST_TYPE"] = "quick"

        fetch_test_configurations.run()
        components = self._get_components()

        hip_jobs = [j for j in components if "hip-tests" in j["job_name"]]
        for job in hip_jobs:
            self.assertEqual(job["total_shards"], 1)
            self.assertEqual(job["shard_arr"], [1])

    def test_platform_is_emitted(self):
        fetch_test_configurations.run()
        self.assertEqual(self._get_test_config()["platform"], "linux")

    def test_container_images_are_sha256_pinned(self):
        # Check the full matrix, including jobs filtered out for a given run.
        # Entries without an override use the workflow's default image.
        for job_name, config in fetch_test_configurations.test_matrix.items():
            if "container_image" not in config:
                continue
            with self.subTest(job=job_name):
                self.assertRegex(
                    config["container_image"],
                    r"^[^@\s]+@sha256:[0-9a-f]{64}\Z",
                    "Container image overrides must use a full SHA-256 digest pin",
                )

    def test_container_options_on_windows_is_string_not_list(self):
        # Regression: a list value here caused
        # `options: ${{ fromJSON(...).container_options }}` in test_component.yml
        # to evaluate to a YAML sequence, failing template parsing.
        job = {
            "container_options": [
                "--cap-add SYS_MODULE",
                "-v /lib/modules:/lib/modules",
            ]
        }
        out = fetch_test_configurations._build_container_options(job, "windows")
        self.assertIsInstance(out["container_options"], str)

    def test_container_options_on_linux_is_joined_string(self):
        job = {"container_options": ["--cap-add=SYS_PTRACE"]}
        out = fetch_test_configurations._build_container_options(job, "linux")
        self.assertIsInstance(out["container_options"], str)
        self.assertIn("--cap-add=SYS_PTRACE", out["container_options"])

    def test_container_options_drop_root_on_apptainer_label(self):
        job = {
            "test_runner": "linux-gfx950-1gpu-crusoe-rocm",
            "container_options": [
                "--cap-add SYS_MODULE",
                "--cap-add=SYS_PTRACE",
                "--cap-add=PERFMON",
            ],
        }
        out = fetch_test_configurations._build_container_options(
            job, "linux", "gfx950-dcgpu"
        )
        self.assertNotIn("--user 0:0", out["container_options"])
        self.assertNotIn("--cap-add", out["container_options"])
        self.assertIn("--device /dev/kfd", out["container_options"])

    def test_container_options_keep_root_on_docker_label_same_family(self):
        job = {
            "test_runner": "linux-gfx950-1gpu-ccs-ossci-rocm",
            "container_options": ["--cap-add SYS_MODULE", "--cap-add=SYS_PTRACE"],
        }
        out = fetch_test_configurations._build_container_options(
            job, "linux", "gfx950-dcgpu"
        )
        self.assertIn("--user 0:0", out["container_options"])
        self.assertIn("--cap-add SYS_MODULE", out["container_options"])
        self.assertIn("--cap-add=SYS_PTRACE", out["container_options"])

    def test_container_options_drop_root_on_apptainer_family(self):
        job = {
            "test_runner": "linux-mi455-gpu-rocm",
            "container_options": ["--cap-add=SYS_PTRACE"],
        }
        out = fetch_test_configurations._build_container_options(
            job, "linux", "gfx125X-dcgpu"
        )
        self.assertNotIn("--user 0:0", out["container_options"])
        self.assertNotIn("--cap-add", out["container_options"])

    def test_container_options_keep_root_on_cpu_runner_apptainer_family(self):
        job = {
            "test_runner": "azure-linux-scale-rocm",
            "linux_cpu_runner": True,
            "container_options": ["--cap-add=SYS_PTRACE"],
        }
        out = fetch_test_configurations._build_container_options(
            job, "linux", "gfx125X-dcgpu"
        )
        self.assertIn("--user 0:0", out["container_options"])
        self.assertIn("--cap-add=SYS_PTRACE", out["container_options"])

    def test_container_options_use_multi_gpu_runner_label(self):
        job = {
            "test_runner": "linux-gfx950-1gpu-ccs-ossci-rocm",
            "multi_gpu_runner": "linux-gfx950-8gpu-crusoe-rocm",
        }
        out = fetch_test_configurations._build_container_options(
            job, "linux", "gfx950-dcgpu"
        )
        self.assertNotIn("--user 0:0", out["container_options"])

    def _run_gfx950_with_pool(self, test_runs_on, labels=("test:hip-tests",)):
        os.environ["AMDGPU_FAMILIES"] = "gfx950-dcgpu"
        os.environ["TEST_RUNS_ON"] = test_runs_on
        os.environ["TEST_LABELS"] = json.dumps(list(labels))
        fetch_test_configurations.get_all_families_for_trigger_types = lambda _: {
            "gfx950": {
                "linux": {
                    "test-runs-on": "linux-gfx950-1gpu-ccs-ossci-rocm",
                    "test-runs-on-labels": [
                        {"label": "linux-gfx950-1gpu-ccs-ossci-rocm", "weight": 1}
                    ],
                }
            }
        }
        fetch_test_configurations.run()
        return {job["job_name"]: job for job in self._get_components()}

    def test_workflow_runner_outside_label_pool_is_used_as_is(self):
        hip = self._run_gfx950_with_pool("linux-gfx950-1gpu-crusoe-rocm")["hip-tests"]
        self.assertEqual(hip["test_runner"], "linux-gfx950-1gpu-crusoe-rocm")
        self.assertNotIn("--user 0:0", hip["container_options"])

    def test_default_workflow_runner_keeps_docker_options(self):
        hip = self._run_gfx950_with_pool("linux-gfx950-1gpu-ccs-ossci-rocm")[
            "hip-tests"
        ]
        self.assertEqual(hip["test_runner"], "linux-gfx950-1gpu-ccs-ossci-rocm")
        self.assertIn("--user 0:0", hip["container_options"])

    def test_kernel_runner_outside_label_pool_is_not_replaced(self):
        os.environ["AMDGPU_FAMILIES"] = "gfx1151"
        os.environ["TEST_RUNS_ON"] = "linux-strix-halo-gpu-rocm-oem"
        os.environ["TEST_LABELS"] = json.dumps(["test:hip-tests"])
        fetch_test_configurations.get_all_families_for_trigger_types = lambda _: {
            "gfx1151": {
                "linux": {
                    "test-runs-on": "linux-gfx1151-gpu-rocm",
                    "test-runs-on-labels": [
                        {"label": "linux-gfx1151-gpu-rocm", "count": 8}
                    ],
                }
            }
        }
        fetch_test_configurations.run()
        hip = {job["job_name"]: job for job in self._get_components()}["hip-tests"]
        self.assertEqual(hip["test_runner"], "linux-strix-halo-gpu-rocm-oem")

    def test_profiler_stays_on_the_apptainer_1gpu_label(self):
        jobs = self._run_gfx950_with_pool(
            "linux-gfx950-1gpu-crusoe-rocm",
            ["test:hip-tests", "test:rocgdb-gpu", "test:rocprofiler-sdk"],
        )
        prof = jobs["rocprofiler-sdk"]
        self.assertEqual(prof["test_runner"], "linux-gfx950-1gpu-crusoe-rocm")
        self.assertNotIn("whole_node", prof)
        self.assertNotIn("multi_gpu_runner", prof)
        self.assertNotIn("--cap-add", prof["container_options"])
        self.assertIn("-e ROCPROFILER_KR_MIN_SNAP_GBPS=2", prof["container_options"])
        for name in ("hip-tests", "rocgdb-gpu"):
            self.assertNotIn(
                "ROCPROFILER_KR_MIN_SNAP_GBPS", jobs[name]["container_options"]
            )

    def test_profiler_on_docker_label_has_no_apptainer_options(self):
        jobs = self._run_gfx950_with_pool(
            "linux-gfx950-1gpu-ccs-ossci-rocm", ["test:rocprofiler-sdk"]
        )
        self.assertNotIn(
            "ROCPROFILER_KR_MIN_SNAP_GBPS", jobs["rocprofiler-sdk"]["container_options"]
        )

    def _run_gfx950_with_crusoe_in_pool(
        self,
        test_runs_on,
        labels,
        drawn,
        *,
        manual_actor=None,
        test_type=None,
        apptainer_label="linux-gfx950-1gpu-crusoe-rocm",
    ):
        os.environ["AMDGPU_FAMILIES"] = "gfx950-dcgpu"
        os.environ["TEST_RUNS_ON"] = test_runs_on
        os.environ["TEST_LABELS"] = json.dumps(labels)
        if test_type:
            os.environ["TEST_TYPE"] = test_type
        if manual_actor:
            os.environ["GITHUB_EVENT_NAME"] = "workflow_dispatch"
            os.environ["GITHUB_ACTOR"] = manual_actor
        fetch_test_configurations.get_all_families_for_trigger_types = lambda _: {
            "gfx950": {
                "linux": {
                    "test-runs-on": "linux-gfx950-1gpu-ccs-ossci-rocm",
                    "test-runs-on-labels": [
                        {"label": "linux-gfx950-1gpu-ccs-ossci-rocm", "count": 9},
                    ],
                    "test-runs-on-apptainer-labels": [
                        {"label": apptainer_label, "count": 3},
                    ],
                    "test-runs-on-multi-gpu": "linux-gfx950-8gpu-ccs-ossci-rocm",
                    "test-runs-on-multi-gpu-labels": [
                        {"label": "linux-gfx950-8gpu-ccs-ossci-rocm", "count": 2},
                    ],
                    "test-runs-on-multi-gpu-apptainer-labels": [
                        {"label": "linux-gfx950-8gpu-crusoe-rocm", "count": 4},
                    ],
                }
            }
        }
        self.drawn_from = []

        def draw(pool, _name):
            self.drawn_from.append([entry["label"] for entry in pool])
            return drawn

        with patch.object(
            fetch_test_configurations, "select_weighted_label", side_effect=draw
        ):
            fetch_test_configurations.run()
        return {job["job_name"]: job for job in self._get_components()}

    def test_manual_run_on_the_default_runner_keeps_every_gpu_job_on_it(self):
        # test_artifacts.yml runs these jobs on test_runs_on, so no pool draw.
        jobs = self._run_gfx950_with_crusoe_in_pool(
            "linux-gfx950-1gpu-ccs-ossci-rocm",
            ["test:hip-tests", "test:rocprofiler-sdk"],
            drawn="linux-gfx950-1gpu-crusoe-rocm",
            manual_actor="someone",
        )
        self.assertEqual(self.drawn_from, [])
        for name in ("hip-tests", "rocprofiler-sdk"):
            self.assertEqual(
                jobs[name]["test_runner"], "linux-gfx950-1gpu-ccs-ossci-rocm"
            )
            self.assertIn("--user 0:0", jobs[name]["container_options"])
            self.assertNotIn("whole_node", jobs[name])

    def test_manual_run_on_the_apptainer_8gpu_label_sets_its_options(self):
        jobs = self._run_gfx950_with_crusoe_in_pool(
            "linux-gfx950-8gpu-crusoe-rocm",
            ["test:rocshmem"],
            drawn="linux-gfx950-8gpu-ccs-ossci-rocm",
            manual_actor="someone",
            test_type="standard",
        )
        rocshmem = jobs["rocshmem"]
        self.assertEqual(rocshmem["multi_gpu_runner"], "linux-gfx950-8gpu-crusoe-rocm")
        self.assertNotIn("--user 0:0", rocshmem["container_options"])

    def test_manual_run_on_the_apptainer_1gpu_label_moves_multi_gpu_to_whole_node(
        self,
    ):
        jobs = self._run_gfx950_with_crusoe_in_pool(
            "linux-gfx950-1gpu-crusoe-rocm",
            ["test:rocshmem"],
            drawn="linux-gfx950-8gpu-ccs-ossci-rocm",
            manual_actor="someone",
            test_type="standard",
        )
        rocshmem = jobs["rocshmem"]
        self.assertEqual(rocshmem["multi_gpu_runner"], "linux-gfx950-8gpu-crusoe-rocm")
        self.assertTrue(rocshmem["whole_node"])
        self.assertNotIn("--user 0:0", rocshmem["container_options"])

    def test_bot_dispatch_still_draws_from_the_pool(self):
        # test_artifacts.yml rule 1 skips github-actions actors.
        jobs = self._run_gfx950_with_crusoe_in_pool(
            "linux-gfx950-1gpu-ccs-ossci-rocm",
            ["test:rocprim"],
            drawn="linux-gfx950-1gpu-crusoe-rocm",
            manual_actor="github-actions[bot]",
        )
        self.assertIn(
            ["linux-gfx950-1gpu-ccs-ossci-rocm", "linux-gfx950-1gpu-crusoe-rocm"],
            self.drawn_from,
        )
        self.assertEqual(
            jobs["rocprim"]["test_runner"], "linux-gfx950-1gpu-crusoe-rocm"
        )
        self.assertNotIn("--user 0:0", jobs["rocprim"]["container_options"])

    def test_library_entry_point_ignores_the_ambient_environment(self):
        """compute_test_configurations() is a function of its arguments alone.

        The dispatch context is the one thing the entry point does not take from
        the caller's own inputs, so it is the one that can leak: an importing
        caller must not be pinned to a runner just because CI happened to export
        GITHUB_EVENT_NAME / GITHUB_ACTOR / TEST_RUNS_ON into its process.
        """
        kwargs = dict(
            platform="linux",
            amdgpu_families="gfx950-dcgpu",
            test_type="full",
            test_runs_on="linux-caller-supplied-runner",
        )
        clean = fetch_test_configurations.compute_test_configurations(**kwargs)

        os.environ["GITHUB_EVENT_NAME"] = "workflow_dispatch"
        os.environ["GITHUB_ACTOR"] = "someone"
        os.environ["TEST_RUNS_ON"] = "linux-ambient-runner"
        self.assertEqual(
            fetch_test_configurations.compute_test_configurations(**kwargs), clean
        )

    def test_explicit_dispatch_context_still_pins_every_gpu_job(self):
        """The counterpart: passed in, the context must do what the env used to."""
        kwargs = dict(
            platform="linux",
            amdgpu_families="gfx950-dcgpu",
            test_type="full",
            test_runs_on="linux-caller-supplied-runner",
        )
        pinned = fetch_test_configurations.compute_test_configurations(
            **kwargs, event_name="workflow_dispatch", actor="someone"
        )
        multi_gpu = [c for c in pinned["components"] if "multi_gpu_runner" in c]
        self.assertTrue(multi_gpu, "expected at least one multi-GPU job to pin")
        for component in multi_gpu:
            self.assertEqual(
                component["multi_gpu_runner"], "linux-caller-supplied-runner"
            )

    def test_excluded_job_is_drawn_without_the_apptainer_labels(self):
        self._run_gfx950_with_crusoe_in_pool(
            "linux-gfx950-1gpu-ccs-ossci-rocm",
            [
                "test:rocprim",
                "test:libhipcxx_amdclang",
                "test:hip-tests",
                "test:rocprofiler-systems",
                "test:amdsmi",
            ],
            drawn="linux-gfx950-1gpu-ccs-ossci-rocm",
        )
        self.assertEqual(self.drawn_from.count(["linux-gfx950-1gpu-ccs-ossci-rocm"]), 4)
        self.assertIn(
            ["linux-gfx950-1gpu-ccs-ossci-rocm", "linux-gfx950-1gpu-crusoe-rocm"],
            self.drawn_from,
        )

    def test_excluded_job_still_draws_other_apptainer_labels(self):
        self._run_gfx950_with_crusoe_in_pool(
            "linux-gfx950-1gpu-ccs-ossci-rocm",
            ["test:libhipcxx_amdclang"],
            drawn="linux-gfx950-1gpu-ccs-ossci-rocm",
            apptainer_label="linux-gfx950-1gpu-newcsp-rocm",
        )
        self.assertIn(
            ["linux-gfx950-1gpu-ccs-ossci-rocm", "linux-gfx950-1gpu-newcsp-rocm"],
            self.drawn_from,
        )

    def test_manual_run_keeps_an_excluded_job_on_the_apptainer_label(self):
        jobs = self._run_gfx950_with_crusoe_in_pool(
            "linux-gfx950-1gpu-crusoe-rocm",
            ["test:libhipcxx_amdclang"],
            drawn="linux-gfx950-1gpu-ccs-ossci-rocm",
            manual_actor="someone",
        )
        self.assertEqual(
            jobs["libhipcxx_amdclang"]["test_runner"], "linux-gfx950-1gpu-crusoe-rocm"
        )

    def test_labels_of_the_config_apptainer_pool_get_apptainer_options(self):
        jobs = self._run_gfx950_with_crusoe_in_pool(
            "linux-gfx950-1gpu-ccs-ossci-rocm",
            ["test:rocprim"],
            drawn="linux-gfx950-1gpu-newcsp-rocm",
            apptainer_label="linux-gfx950-1gpu-newcsp-rocm",
        )
        self.assertNotIn("--user 0:0", jobs["rocprim"]["container_options"])

    def test_apptainer_pool_widens_the_component_label_pool(self):
        self._run_gfx950_with_crusoe_in_pool(
            "linux-gfx950-1gpu-ccs-ossci-rocm",
            ["test:rocprim"],
            drawn="linux-gfx950-1gpu-ccs-ossci-rocm",
        )
        self.assertIn(
            ["linux-gfx950-1gpu-ccs-ossci-rocm", "linux-gfx950-1gpu-crusoe-rocm"],
            self.drawn_from,
        )

    def test_pool_member_that_is_not_the_default_is_used_as_is(self):
        jobs = self._run_gfx950_with_crusoe_in_pool(
            "linux-gfx950-1gpu-crusoe-rocm",
            ["test:hip-tests"],
            drawn="linux-gfx950-1gpu-ccs-ossci-rocm",
        )
        self.assertEqual(
            jobs["hip-tests"]["test_runner"], "linux-gfx950-1gpu-crusoe-rocm"
        )

    def test_pool_draw_of_the_crusoe_label_keeps_profiler_on_1gpu(self):
        jobs = self._run_gfx950_with_crusoe_in_pool(
            "linux-gfx950-1gpu-ccs-ossci-rocm",
            ["test:rocprim", "test:rocprofiler-sdk"],
            drawn="linux-gfx950-1gpu-crusoe-rocm",
        )
        prof = jobs["rocprofiler-sdk"]
        self.assertEqual(prof["test_runner"], "linux-gfx950-1gpu-crusoe-rocm")
        self.assertNotIn("whole_node", prof)
        self.assertNotIn("multi_gpu_runner", prof)
        self.assertIn("-e ROCPROFILER_KR_MIN_SNAP_GBPS=2", prof["container_options"])
        self.assertEqual(
            jobs["rocprim"]["test_runner"], "linux-gfx950-1gpu-crusoe-rocm"
        )
        self.assertNotIn("--user 0:0", jobs["rocprim"]["container_options"])

    def test_pool_draw_of_ossci_leaves_profiler_on_docker(self):
        jobs = self._run_gfx950_with_crusoe_in_pool(
            "linux-gfx950-1gpu-ccs-ossci-rocm",
            ["test:rocprofiler-sdk"],
            drawn="linux-gfx950-1gpu-ccs-ossci-rocm",
        )
        prof = jobs["rocprofiler-sdk"]
        self.assertEqual(prof["test_runner"], "linux-gfx950-1gpu-ccs-ossci-rocm")
        self.assertNotIn("whole_node", prof)
        self.assertIn("--user 0:0", prof["container_options"])

    def test_apptainer_job_options_follow_the_8gpu_label_too(self):
        out = fetch_test_configurations._build_container_options(
            {
                "job_name": "rocprofiler-sdk",
                "test_runner": "linux-gfx950-8gpu-crusoe-rocm",
            },
            "linux",
            "gfx950-dcgpu",
        )
        self.assertIn("-e ROCPROFILER_KR_MIN_SNAP_GBPS=2", out["container_options"])

    # -----------------------
    # WSL platform (the Linux build on a WSL-hosted runner, passed as TEST_RUNS_ON)
    # -----------------------

    _WSL_RUNNER = "wsl-gfx1101-gpu-rocm"

    def _run_wsl(self, labels, family="gfx110X-all", family_key="gfx110x"):
        sys.argv = ["fetch_test_configurations.py", "--platform=wsl"]
        os.environ["AMDGPU_FAMILIES"] = family
        os.environ["TEST_RUNS_ON"] = self._WSL_RUNNER
        os.environ["TEST_LABELS"] = json.dumps(labels)
        fetch_test_configurations.get_all_families_for_trigger_types = lambda _: {
            family_key: {
                "linux": {
                    "test-runs-on": "linux-gfx110X-gpu-rocm",
                    "test-runs-on-labels": [
                        {"label": "linux-gfx110X-gpu-rocm", "weight": 1}
                    ],
                    "test-runs-on-wsl": self._WSL_RUNNER,
                }
            }
        }
        fetch_test_configurations.run()
        return {job["job_name"]: job for job in self._get_components()}

    def test_wsl_selects_components_listing_wsl(self):
        jobs = self._run_wsl(["test:hip-tests", "test:rocrtst", "test:rocblas"])

        self.assertEqual(set(jobs), {"hip-tests", "rocrtst"})
        self.assertEqual(self._get_test_config()["platform"], "wsl")
        self.assertIsNone(self._get_sanity())

        hip = jobs["hip-tests"]
        self.assertEqual(hip["test_runner"], self._WSL_RUNNER)
        self.assertTrue(hip["expect_failure"])
        self.assertIn("--device /dev/dxg", hip["container_options"])
        self.assertNotIn("/dev/kfd", hip["container_options"])
        self.assertEqual(hip["shard_arr"], [1, 2, 3, 4])

    def test_wsl_quick_runs_one_shard(self):
        os.environ["TEST_TYPE"] = "quick"
        hip = self._run_wsl(["test:hip-tests"])["hip-tests"]

        self.assertEqual(hip["shard_arr"], [1])
        self.assertEqual(hip["test_type"], "quick")

    def test_wsl_is_expect_failure_for_new_families(self):
        for family, family_key in (("gfx1151", "gfx1151"), ("gfx120X-all", "gfx120x")):
            with self.subTest(family=family):
                jobs = self._run_wsl(
                    ["test:hip-tests", "test:rocrtst"], family, family_key
                )
                self.assertEqual(set(jobs), {"hip-tests", "rocrtst"})
                for job in jobs.values():
                    self.assertTrue(job["expect_failure"], job["job_name"])

    def test_linux_jobs_are_not_expect_failure(self):
        fetch_test_configurations.run()
        for job in self._get_components():
            # Advisory by design while the emulator checks are new.
            if job["job_name"] in (
                "hipblaslt-rocjitsu-race",
                "hipblaslt-solution-indices",
            ):
                continue
            self.assertFalse(job.get("expect_failure"), job["job_name"])

    def test_native_gfx110x_wsl_components_are_not_expect_failure(self):
        """The "wsl" xfail entry must not leak into the native Linux jobs."""
        os.environ["AMDGPU_FAMILIES"] = "gfx110X-all"
        os.environ["TEST_LABELS"] = json.dumps(["test:hip-tests", "test:rocrtst"])
        fetch_test_configurations.get_all_families_for_trigger_types = lambda _: {
            "gfx110x": {"linux": {"test-runs-on": "linux-gfx110X-gpu-rocm"}}
        }
        fetch_test_configurations.run()
        jobs = {job["job_name"]: job for job in self._get_components()}
        self.assertEqual(set(jobs), {"hip-tests", "rocrtst"})
        for job in jobs.values():
            self.assertFalse(job["expect_failure"], job["job_name"])

    # -----------------------
    # ASAN sandbox runner selection
    # -----------------------

    def test_asan_family_builds_use_sandbox_runner(self):
        """ASAN-family builds should use test-runs-on-sandbox when available.

        Covers "asan", "host-asan", and their "-debug" (RelWithDebInfo +
        line-number debug info) counterparts — all route to the sandbox
        runner, not the regular runner pool.
        """
        for build_variant in ("asan", "host-asan", "asan-debug", "host-asan-debug"):
            with self.subTest(build_variant=build_variant):
                os.environ["BUILD_VARIANT"] = build_variant
                os.environ["PROJECTS_TO_TEST"] = "hipblas"

                def fake_get_all_families(_):
                    return {
                        "gfx94x": {
                            "linux": {
                                "test-runs-on": "linux-gfx942-prod",
                                "test-runs-on-sandbox": "linux-sandbox-runner",
                            }
                        }
                    }

                fetch_test_configurations.get_all_families_for_trigger_types = (
                    fake_get_all_families
                )

                fetch_test_configurations.run()
                components = self._get_components()

                hipblas = next(j for j in components if j["job_name"] == "hipblas")
                self.assertEqual(hipblas["test_runner"], "linux-sandbox-runner")

    def test_release_build_uses_count_runner(self):
        """Release builds should use count-based runner labels, not sandbox."""
        os.environ["BUILD_VARIANT"] = "release"
        os.environ["PROJECTS_TO_TEST"] = "rocblas"

        def fake_get_all_families(_):
            return {
                "gfx94x": {
                    "linux": {
                        "test-runs-on": "linux-gfx942-default",
                        "test-runs-on-labels": [
                            {"label": "linux-gfx942-count-runner", "count": 10},
                        ],
                        "test-runs-on-sandbox": "linux-sandbox-runner",
                    }
                }
            }

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        # Mock select_weighted_label to return a known value
        original_select_weighted_label = fetch_test_configurations.select_weighted_label

        def fake_select_weighted_label(labels_config, context_name):
            return "linux-gfx942-count-runner"

        fetch_test_configurations.select_weighted_label = fake_select_weighted_label

        try:
            fetch_test_configurations.run()
            components = self._get_components()

            rocblas = next(j for j in components if j["job_name"] == "rocblas")
            self.assertEqual(rocblas["test_runner"], "linux-gfx942-count-runner")
        finally:
            fetch_test_configurations.select_weighted_label = (
                original_select_weighted_label
            )

    def test_asan_build_without_sandbox_uses_default_runner(self):
        """ASAN builds without sandbox config should fall back to default runner."""
        os.environ["BUILD_VARIANT"] = "asan"
        os.environ["PROJECTS_TO_TEST"] = "hipblas"

        def fake_get_all_families(_):
            return {
                "gfx94x": {
                    "linux": {
                        "test-runs-on": "linux-gfx942-default",
                        # No test-runs-on-sandbox defined
                    }
                }
            }

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        hipblas = next(j for j in components if j["job_name"] == "hipblas")
        self.assertEqual(hipblas["test_runner"], "linux-gfx942-default")

    def test_gfx950_presubmit_selects_race_check_alongside_project_tests(self):
        # Libraries supplies both a changed-project filter and a family label.
        os.environ.update(
            AMDGPU_FAMILIES="gfx950-dcgpu",
            AMDGPU_TARGETS="gfx950",
            PROJECTS_TO_TEST="hipblaslt,tensilelite,tensilelite-common",
            TEST_LABELS='["test:hipblaslt"]',
            TEST_TYPE="quick",
            TEST_RUNS_ON="linux-gpu-test-runner",
        )
        self.assertEqual(
            self._selected_names(),
            {
                "hipblaslt",
                "hipblaslt-rocjitsu-race",
                "tensilelite",
                "tensilelite-common",
            },
        )

    # -----------------------
    # TEST_LABEL_GROUPS expansion
    # -----------------------

    def test_all_rocgdb_label_selects_cpu_and_gpu_jobs(self):
        """test:rocgdb should expand to rocgdb-cpu and rocgdb-gpu."""
        with patch.dict(os.environ, {"TEST_LABELS": json.dumps(["test:rocgdb"])}):
            fetch_test_configurations.run()
            components = self._get_components()

        names = {job["job_name"] for job in components}
        self.assertIn("rocgdb-cpu", names)
        self.assertIn("rocgdb-gpu", names)

    def test_all_rocgdb_label_excludes_unrelated_jobs(self):
        """test:rocgdb should not include jobs outside the rocgdb group."""
        with patch.dict(os.environ, {"TEST_LABELS": json.dumps(["test:rocgdb"])}):
            fetch_test_configurations.run()
            components = self._get_components()

        names = {job["job_name"] for job in components}
        self.assertNotIn("rocblas", names)
        self.assertNotIn("hipblas", names)

    def test_group_label_and_individual_label_combine(self):
        """A group label and a plain label together should union their jobs."""
        with patch.dict(
            os.environ,
            {"TEST_LABELS": json.dumps(["test:rocgdb", "test:rocblas"])},
        ):
            fetch_test_configurations.run()
            components = self._get_components()

        names = {job["job_name"] for job in components}
        self.assertIn("rocgdb-cpu", names)
        self.assertIn("rocgdb-gpu", names)
        self.assertIn("rocblas", names)

    def test_unknown_group_label_is_treated_as_literal(self):
        """A test: label not in TEST_LABEL_GROUPS should fall through as a literal key."""
        with patch.dict(os.environ, {"TEST_LABELS": json.dumps(["test:rocblas"])}):
            fetch_test_configurations.run()
            components = self._get_components()

        names = {job["job_name"] for job in components}
        self.assertIn("rocblas", names)
        self.assertNotIn("rocgdb-cpu", names)
        self.assertNotIn("rocgdb-gpu", names)

    def test_group_label_and_individual_member_label_do_not_duplicate(self):
        """Passing test:rocgdb alongside an explicit member label should not produce duplicate jobs."""
        with patch.dict(
            os.environ,
            {
                "TEST_LABELS": json.dumps(
                    [
                        "test:rocgdb",
                        "test:rocgdb-cpu",
                        "test:rocgdb-gpu",
                    ]
                )
            },
        ):
            fetch_test_configurations.run()
            components = self._get_components()

        job_names = [job["job_name"] for job in components]
        self.assertEqual(job_names.count("rocgdb-cpu"), 1)
        self.assertEqual(job_names.count("rocgdb-gpu"), 1)

    # -----------------------
    # mesa-fork labels
    # -----------------------

    def test_rocdecode_label_selects_rocdecode_job(self):
        """test:rocdecode should select the rocdecode job."""
        with patch.dict(os.environ, {"TEST_LABELS": json.dumps(["test:rocdecode"])}):
            fetch_test_configurations.run()
            components = self._get_components()

        names = {job["job_name"] for job in components}
        self.assertIn("rocdecode", names)
        self.assertNotIn("rocjpeg", names)

    def test_rocjpeg_label_selects_rocjpeg_job(self):
        """test:rocjpeg should select the rocjpeg job."""
        with patch.dict(os.environ, {"TEST_LABELS": json.dumps(["test:rocjpeg"])}):
            fetch_test_configurations.run()
            components = self._get_components()

        names = {job["job_name"] for job in components}
        self.assertIn("rocjpeg", names)
        self.assertNotIn("rocdecode", names)

    def test_rocdecode_and_rocjpeg_labels_together(self):
        """test:rocdecode and test:rocjpeg together should select both jobs."""
        with patch.dict(
            os.environ,
            {"TEST_LABELS": json.dumps(["test:rocdecode", "test:rocjpeg"])},
        ):
            fetch_test_configurations.run()
            components = self._get_components()

        names = {job["job_name"] for job in components}
        self.assertIn("rocdecode", names)
        self.assertIn("rocjpeg", names)

    # -----------------------
    # CPU-only components when GPU is gated
    # -----------------------

    def test_cpu_only_components_run_without_gpu_runner(self):
        """CPU-only components (linux_cpu_runner=True) run even without GPU runner."""
        os.environ["TEST_LABELS"] = json.dumps(["test:rocgdb-cpu"])

        def fake_get_all_families(_):
            # No test-runs-on or test-runs-on-labels defined - GPU runner not available
            return {"gfx94x": {"linux": {}}}

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        # rocgdb-cpu has linux_cpu_runner=True, should be included
        self.assertIn("rocgdb-cpu", names)

    def test_gpu_components_excluded_without_gpu_runner(self):
        """GPU-requiring components are excluded when no GPU runner is available."""
        os.environ["TEST_LABELS"] = json.dumps(["test:rocblas"])

        def fake_get_all_families(_):
            # No test-runs-on or test-runs-on-labels defined - GPU runner not available
            return {"gfx94x": {"linux": {}}}

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        names = {job["job_name"] for job in components}
        # rocblas requires GPU, should be excluded when no runner available
        self.assertNotIn("rocblas", names)

    def test_multi_gpu_excluded_when_gpu_tests_gated(self):
        """Multi-GPU tests excluded when TEST_RUNS_ON is empty (trigger gating)."""
        os.environ["TEST_RUNS_ON"] = ""

        def fake_get_all_families(_):
            return {
                "gfx94x": {
                    "linux": {
                        "test-runs-on": "linux-gfx942-prod",
                        "test-runs-on-multi-gpu": "linux-mi300-mgpu",
                    }
                }
            }

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        names = {job["job_name"] for job in self._get_components()}
        self.assertNotIn("rccl", names)
        self.assertNotIn("rocshmem", names)

    # -----------------------
    # test_type_for_family enforcement
    # -----------------------

    def test_test_type_for_family_strict_override(self):
        """test_type_for_family strictly overrides TEST_TYPE env var."""
        os.environ["TEST_TYPE"] = "full"
        os.environ["PROJECTS_TO_TEST"] = "hipblaslt"

        def fake_get_all_families(_):
            return {
                "gfx94x": {
                    "linux": {
                        "test-runs-on": "linux-gfx942-prod",
                        "test_type_for_family": "quick",
                        "fetch-gfx-targets": ["gfx942"],
                    }
                }
            }

        fetch_test_configurations.get_all_families_for_trigger_types = (
            fake_get_all_families
        )

        fetch_test_configurations.run()
        components = self._get_components()

        hipblaslt = next(j for j in components if j["job_name"] == "hipblaslt")
        self.assertEqual(hipblaslt["test_type"], "quick")
        self.assertEqual(hipblaslt["total_shards"], 1)  # quick uses single shard

    def _inject_on_quick_family(self, name, **extra):
        """Select one injected job on a family whose test_type_for_family is quick."""
        os.environ["TEST_TYPE"] = "standard"
        self._inject_job(name, **extra)
        fetch_test_configurations.get_all_families_for_trigger_types = lambda _: {
            "gfx94x": {
                "linux": {
                    "test-runs-on": "some-gpu-runner",
                    "test-runs-on-multi-gpu": "some-mgpu-runner",
                    "fetch-gfx-targets": ["gfx942"],
                    "test_type_for_family": "quick",
                }
            }
        }
        return self._job_by_name(name)

    def test_test_type_for_family_skips_cpu_runner_jobs(self):
        job = self._inject_on_quick_family("tt-cpu", linux_cpu_runner=True)
        self.assertEqual(job["test_type"], "standard")

    def test_test_type_for_family_keeps_cpu_runner_job_shards(self):
        job = self._inject_on_quick_family(
            "tt-cpu-shards", linux_cpu_runner=True, total_shards_dict={"linux": 2}
        )
        self.assertEqual(job["shard_arr"], [1, 2])

    def test_test_type_for_family_leaves_cpu_runner_tier_gate_open(self):
        job = self._inject_on_quick_family(
            "tt-cpu-tiered", linux_cpu_runner=True, test_types=["standard"]
        )
        self.assertIsNotNone(job)

    def test_test_type_for_family_still_gates_gpu_runner_jobs(self):
        self.assertIsNone(
            self._inject_on_quick_family("tt-gpu-tiered", test_types=["standard"])
        )

    def test_test_type_for_family_still_caps_multi_gpu_jobs(self):
        # A multi_gpu job takes a multi-GPU runner even with linux_cpu_runner set,
        # and multi-GPU jobs are skipped on quick.
        job = self._inject_on_quick_family(
            "tt-mgpu", linux_cpu_runner=True, multi_gpu={"linux": ["gfx94X-dcgpu"]}
        )
        self.assertIsNone(job)

    def test_test_type_for_family_splits_gpu_and_cpu_runner_jobs(self):
        """One run on a quick family caps GPU-runner jobs and keeps CPU-runner jobs.

        A family with a GPU runner and a CPU runner gets quick on the former and
        the requested tier on the latter.
        """
        os.environ["TEST_TYPE"] = "comprehensive"
        os.environ["TEST_RUNS_ON_CPU"] = "some-cpu-runner"
        self._inject_job("tt-split-gpu")
        self._inject_job("tt-split-cpu", linux_cpu_runner=True)
        os.environ["PROJECTS_TO_TEST"] = "tt-split-gpu,tt-split-cpu"
        fetch_test_configurations.get_all_families_for_trigger_types = lambda _: {
            "gfx94x": {
                "linux": {
                    "test-runs-on": "some-gpu-runner",
                    "fetch-gfx-targets": ["gfx942"],
                    "test_type_for_family": "quick",
                }
            }
        }

        fetch_test_configurations.run()
        jobs = {j["job_name"]: j for j in self._get_components()}

        self.assertEqual(set(jobs), {"tt-split-gpu", "tt-split-cpu"})
        self.assertEqual(jobs["tt-split-gpu"]["test_type"], "quick")
        self.assertEqual(jobs["tt-split-gpu"]["test_runner"], "some-gpu-runner")
        self.assertEqual(jobs["tt-split-cpu"]["test_type"], "comprehensive")
        self.assertEqual(jobs["tt-split-cpu"]["test_runner"], "some-cpu-runner")

    def test_gfx125x_family_caps_only_gpu_runner_jobs(self):
        """gfx125X-dcgpu's matrix entry caps its GPU-runner jobs at standard only."""
        os.environ["AMDGPU_FAMILIES"] = "gfx125X-dcgpu"
        os.environ["TEST_TYPE"] = "comprehensive"
        os.environ["TEST_RUNS_ON"] = "some-gpu-runner"
        os.environ["TEST_RUNS_ON_CPU"] = "some-cpu-runner"

        fetch_test_configurations.run()
        jobs = {j["job_name"]: j for j in self._get_components()}

        # hipfile is a CPU-runner job, so it keeps the requested tier.
        self.assertEqual(jobs["hipfile"]["test_runner"], "some-cpu-runner")
        self.assertEqual(jobs["hipfile"]["test_type"], "comprehensive")
        gpu_jobs = [j for j in jobs.values() if j["test_runner"] != "some-cpu-runner"]
        self.assertGreater(len(gpu_jobs), 0)
        self.assertEqual({j["test_type"] for j in gpu_jobs}, {"standard"})


class JobTestTypeTest(unittest.TestCase):
    """Tests for _job_test_type()."""

    _tier = staticmethod(fetch_test_configurations._job_test_type)

    def test_no_family_cap_keeps_requested(self):
        self.assertEqual(self._tier({}, "full", None), "full")

    def test_family_cap_applies_to_gpu_runner_job(self):
        self.assertEqual(self._tier({}, "full", "quick"), "quick")

    def test_family_cap_skips_cpu_runner_job(self):
        config = {"linux_cpu_runner": True}
        self.assertEqual(self._tier(config, "full", "quick"), "full")

    def test_family_cap_applies_to_multi_gpu_job(self):
        config = {"linux_cpu_runner": True, "multi_gpu": {"linux": ["gfx94X-dcgpu"]}}
        self.assertEqual(self._tier(config, "full", "quick"), "quick")


class StageTestComponentsTest(unittest.TestCase):
    """Guards the stage -> test component mapping against drifting from reality.

    Most of the mapping is derived from the build topology, but
    TEST_ONLY_TARGET_STAGES is hand-maintained. These assertions fail on a stale
    entry rather than silently dropping test coverage for it.
    """

    def test_every_mapped_stage_is_a_real_build_stage(self):
        real = fetch_test_configurations.get_topology().build_stages
        for stage in fetch_test_configurations._stage_test_components():
            self.assertIn(stage, real, f"{stage!r} is not a build stage")

    def test_declared_stages_are_real_build_stages(self):
        real = fetch_test_configurations.get_topology().build_stages
        for target, stage in fetch_test_configurations.TEST_ONLY_TARGET_STAGES.items():
            self.assertIn(stage, real, f"{target!r} declares unknown stage {stage!r}")

    def test_declared_targets_are_real_test_jobs(self):
        # A declaration for a job that does not exist is dead weight that reads
        # as coverage.
        selectors = {
            selector
            for key, entry in fetch_test_configurations.test_matrix.items()
            for selector in (key, entry.get("base_project", key))
        }
        for target in fetch_test_configurations.TEST_ONLY_TARGET_STAGES:
            self.assertIn(target, selectors, f"{target!r} is not a test job")

    def test_every_selector_is_attributed_to_a_stage(self):
        # Totality, not just validity: the assertions above only check entries
        # that exist. A missing one drops its job from every partial build,
        # however unrelated the skipped stage. Keyed as the availability gate
        # keys it -- a split job is reached through base_project, not its name.
        # https://github.com/ROCm/TheRock/pull/10434#discussion_r4881441658
        mapped = {
            target
            for targets in fetch_test_configurations._stage_test_components().values()
            for target in targets
        }
        unmapped = {
            entry.get("base_project", key)
            for key, entry in fetch_test_configurations.test_matrix.items()
        } - mapped
        self.assertEqual(
            unmapped, fetch_test_configurations.UNATTRIBUTED_TEST_SELECTORS
        )

    def test_declarations_do_not_shadow_the_topology(self):
        # Hand-declaring a target the topology can already place lets the two
        # disagree. Declare only targets that have no artifact of their own.
        topology = fetch_test_configurations.get_topology()
        aliases = topology.get_alias_to_artifact_map()
        for target in fetch_test_configurations.TEST_ONLY_TARGET_STAGES:
            artifact = aliases.get(target.lower())
            placed = topology.get_stage_for_artifact(artifact) if artifact else None
            self.assertIsNone(
                placed, f"{target!r} is placed by the topology ({placed}); drop it"
            )


class ParseTestLabelsTest(unittest.TestCase):
    """Tests for _parse_test_labels()."""

    _parse = staticmethod(fetch_test_configurations._parse_test_labels)

    # -- empty / default --
    def test_empty_string(self):
        self.assertEqual(self._parse(""), [])

    def test_empty_list_literal(self):
        self.assertEqual(self._parse("[]"), [])

    def test_whitespace_only(self):
        self.assertEqual(self._parse("   "), [])

    # -- comma-separated (recommended for manual dispatch) --
    def test_single_label(self):
        self.assertEqual(self._parse("test:rocblas"), ["test:rocblas"])

    def test_comma_separated(self):
        self.assertEqual(
            self._parse("test:rocblas,test:hipblas"),
            ["test:rocblas", "test:hipblas"],
        )

    def test_comma_separated_with_spaces(self):
        self.assertEqual(
            self._parse("test:rocblas, test:hipblas"),
            ["test:rocblas", "test:hipblas"],
        )

    def test_comma_separated_ci_label(self):
        self.assertEqual(
            self._parse("test:rocblas,ci:run-multi-gpu"),
            ["test:rocblas", "ci:run-multi-gpu"],
        )

    # -- Python list literal (backwards compat) --
    def test_python_list_single(self):
        self.assertEqual(self._parse('["test:rocblas"]'), ["test:rocblas"])

    def test_python_list_multiple(self):
        self.assertEqual(
            self._parse('["test:rocblas", "test:hipblas"]'),
            ["test:rocblas", "test:hipblas"],
        )

    # -- error cases --
    def test_malformed_list_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self._parse("[tensilelite]")
        self.assertIn("could not be parsed", str(ctx.exception))

    def test_malformed_list_error_message_shows_formats(self):
        with self.assertRaises(ValueError) as ctx:
            self._parse("[bad]")
        msg = str(ctx.exception)
        self.assertIn("comma-separated", msg)
        self.assertIn("Python list literal", msg)


class SelectMultiGpuRunnerTest(unittest.TestCase):
    """Edge cases for _select_multi_gpu_runner, the pool -> runner-label resolver.

    Mistakes here are expensive in both directions: resolving to the default pool
    when a smaller one was asked for silently eats scarce 8-GPU capacity, and
    resolving to a smaller pool for a job that needs 8 GPUs makes it fail or skip
    tests. The no-fallback rule is therefore pinned from both sides.
    """

    DEFAULT = "test-runs-on-multi-gpu"

    def _select(self, pool, pools, job_name="job"):
        return fetch_test_configurations._select_multi_gpu_runner(
            job_name=job_name, pool=pool, pools=pools
        )

    def test_resolves_requested_pool(self):
        pools = {self.DEFAULT: "lbl-8gpu"}
        for name in fetch_test_configurations.MULTI_GPU_POOL_NAMES:
            pools[f"test-runs-on-{name}"] = f"lbl-{name}"
        # None means the default pool; every named pool must also resolve, which
        # guards MULTI_GPU_POOL_NAMES drifting from MULTI_GPU_RUNNER_KEYS.
        for pool in (None, *fetch_test_configurations.MULTI_GPU_POOL_NAMES):
            with self.subTest(pool=pool):
                expected = "lbl-8gpu" if pool is None else f"lbl-{pool}"
                self.assertEqual(self._select(pool, pools), expected)

    def test_pools_never_fall_back_to_each_other(self):
        """A missing pool yields "", so the caller skips the job."""
        cases = [
            # (pool, pools, why)
            ("2gpu", {self.DEFAULT: "lbl-8gpu"}, "named -> default would eat 8-GPU"),
            (None, {"test-runs-on-2gpu": "x"}, "default -> named would starve a job"),
            ("4gpu", {"test-runs-on-2gpu": "x"}, "named -> other named"),
            (None, {}, "nothing configured"),
            ("2gpu", {}, "nothing configured"),
        ]
        for pool, pools, why in cases:
            with self.subTest(pool=pool, why=why):
                self.assertEqual(self._select(pool, pools), "")

    def test_labels_variant_preferred_and_context_named_per_pool(self):
        seen = {}

        def fake_select(labels_config, context_name):
            seen[context_name] = labels_config
            return labels_config[0]["label"]

        labels = [{"label": "lbl-weighted", "count": 1}]
        with patch.object(
            fetch_test_configurations, "select_weighted_label", fake_select
        ):
            got = self._select(
                "2gpu",
                {"test-runs-on-2gpu": "lbl-plain", "test-runs-on-2gpu-labels": labels},
                job_name="rccl",
            )
            self._select(None, {f"{self.DEFAULT}-labels": labels}, job_name="rocshmem")
        self.assertEqual(got, "lbl-weighted")  # beats the plain key
        self.assertEqual(sorted(seen), ["rccl-2gpu", "rocshmem-multi-gpu"])

    def test_empty_labels_list_falls_through_to_plain_key(self):
        """An empty list is not a usable pool, so the plain label still applies."""
        empty = {"test-runs-on-2gpu-labels": []}
        self.assertEqual(self._select("2gpu", {**empty, "test-runs-on-2gpu": "p"}), "p")
        self.assertEqual(self._select("2gpu", empty), "")

    def test_sandbox_key_is_forwarded_and_names_a_known_pool(self):
        """MULTI_GPU_RUNNER_KEYS is hand-maintained, so the key can be forgotten.

        A key that is missing here, or named differently from the one the CI
        config publishes, fails silently: the family's label never reaches the
        test matrix and ASan jobs quietly keep using the shared pool.
        """
        self.assertIn(
            "test-runs-on-multi-gpu-sandbox",
            fetch_test_configurations.MULTI_GPU_RUNNER_KEYS,
        )
        # The tier the sandbox machines are sized for must stay requestable.
        self.assertIn("2gpu", fetch_test_configurations.MULTI_GPU_POOL_NAMES)

    def test_unknown_pool_raises(self):
        """Typos fail loudly instead of silently dropping the component.

        "2gpu-labels" is the regression case: it is a real config key, so
        validating against the key list let it through and returned the weighted
        list itself instead of a label string.
        """
        for bad in ("2-gpu", "8gpu", "2GPU", "multi-gpu", "", "2gpu-labels"):
            with self.subTest(pool=bad):
                with self.assertRaises(ValueError) as ctx:
                    self._select(bad, {"test-runs-on-2gpu-labels": [{"label": "l"}]})
                self.assertIn("unknown multi_gpu_pool", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
