# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the committed-graph test-selection tool.

These tests target the CURRENT design (committed consumer graph + hand-maintained
``test_policies.toml`` + hop-distance selection), NOT the superseded dynamic
build-stage-cut / BUILD_TOPOLOGY-override design.

Every test except those in ``TestRealCommittedPolicies`` is hermetic: it builds a
self-contained ``--therock-dir`` on disk
carrying

  * ``test_tools/therock_consumer_graph.json`` — the committed consumer graph the
    tool loads script-relative (or under ``--therock-dir/test_tools/``), and
  * ``test_tools/test_policies.toml`` — the hand-maintained policy file
    (``[component.<name>]`` tables with ``level`` / ``test_include`` /
    ``test_exclude``).

``TestRealCommittedPolicies`` is the exception: it runs the tool against the repo's
real committed graph and policy, to guard the shipped policy entries (a fixture
cannot notice a deleted entry). The fixture graph below is small and
purpose-built to exercise each selection rule, including the amdsmi -> rdc
cross-stage regression case and the finding-#8 (no build/ dir) case.
"""

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

THEROCK_DIR = Path(__file__).parent.parent.parent
SCRIPT = Path(__file__).parent.parent / "determine_rocm_test_dependencies.py"

sys.path.insert(0, str(THEROCK_DIR / "test_tools"))

from determine_rocm_test_dependencies import (  # noqa: E402
    _normalize_changed_project,
    explain_component,
    get_subprojects_to_test,
    get_superrepo_subprojects_to_test,
    list_subprojects,
    load_superrepo_map,
    validate_policies,
)

# ---------------------------------------------------------------------------
# Fixture graph (reverse / consumer edges only, all lowercase). The
# rocroller -> hipblaslt -> miopen chain exercises direct (level 4) vs transitive
# (level 3) walks; amdsmi -> rdc is a direct edge; rocm-core reaches a broad
# closure.
#
#   amdsmi     -> [rdc, hipblaslt]
#   rocroller  -> [hipblaslt]
#   hipblaslt  -> [miopen, rocblas]    (miopen is indirect from rocroller)
#   miopen     -> []
#   rocblas    -> []
#   rdc        -> []
#   rocm-core  -> [amdsmi, rocroller]
#   rocgdb     -> []
#   amd-dbgapi -> [rocgdb]
# ---------------------------------------------------------------------------
_GRAPH = {
    "amdsmi": {"consumers": ["rdc", "hipblaslt"]},
    "rocroller": {"consumers": ["hipblaslt"]},
    "hipblaslt": {"consumers": ["miopen", "rocblas"]},
    "miopen": {"consumers": []},
    "rocblas": {"consumers": []},
    "rdc": {"consumers": []},
    "rocm-core": {"consumers": ["amdsmi", "rocroller"]},
    "rocgdb": {"consumers": []},
    "amd-dbgapi": {"consumers": ["rocgdb"]},
}

# Stands in for a live build_superrepo_map() parse, mirroring the real split:
# rocm-libraries is a leaf, rocm-systems reaches everything, and rocgdb is
# deliberately unattributed (separately submoduled upstream).
_SUPERREPO_MAP = {
    "amdsmi": ["rocm-systems"],
    "amd-dbgapi": ["rocm-systems"],
    "rdc": ["rocm-systems"],
    "rocm-core": ["rocm-systems"],
    "hipblaslt": ["rocm-libraries"],
    "miopen": ["rocm-libraries"],
    "rocblas": ["rocm-libraries"],
    "rocroller": ["rocm-libraries"],
}

# Hand-maintained policy fixture.
#   * rocm-core at level 3 -> transitive closure (the level-honored case).
#   * amdsmi test_include adds hip-tests (a test-only value NOT in the graph,
#     proving include values need not be graph keys) and test_exclude prunes
#     rocblas (non-vacuous: the level-3 walk from amdsmi would otherwise reach it
#     via hipblaslt).
#   * rocgdb test_include adds rocgdb-cpu (another test-only, non-graph value).
#   * amd-dbgapi keyed with no body -> defaults (level 4, no include/exclude).
_POLICIES = """\
[component.rocm-core]
level = 3

[component.amdsmi]
level = 3
test_include = ["hip-tests"]
test_exclude = ["rocblas"]

[component.rocgdb]
test_include = ["rocgdb-cpu"]

[component.amd-dbgapi]
"""


def _write_fixture(root: Path, graph: dict | None = None, policies: str | None = None):
    """Populate ``root/test_tools/`` with a graph + policy file."""
    test_tools = root / "test_tools"
    test_tools.mkdir(parents=True, exist_ok=True)
    (test_tools / "therock_consumer_graph.json").write_text(
        json.dumps(_GRAPH if graph is None else graph, indent=2, sort_keys=True) + "\n"
    )
    (test_tools / "test_policies.toml").write_text(
        _POLICIES if policies is None else policies
    )


def _make_fixture(graph: dict | None = None, policies: str | None = None) -> Path:
    """Create a hermetic --therock-dir fixture; return its path."""
    root = Path(tempfile.mkdtemp())
    _write_fixture(root, graph, policies)
    return root


class _FixtureTestCase(unittest.TestCase):
    """Base class managing a hermetic fixture dir per test."""

    def setUp(self) -> None:
        self.root = _make_fixture()

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Hop-distance selection: level 5 = self, level 4 = self+direct, level 3 = all.
# ---------------------------------------------------------------------------
class TestHopDistanceSelection(_FixtureTestCase):
    def test_level_5_selects_self_only(self) -> None:
        result = get_subprojects_to_test(["hipblaslt"], self.root, level=5)
        self.assertEqual(result, {"hipblaslt"})

    def test_level_4_selects_self_plus_direct_consumers(self) -> None:
        # hipblaslt -> {miopen, rocblas} directly; NOT their consumers (none here,
        # but rocroller must not appear — it is upstream, not a consumer).
        result = get_subprojects_to_test(["hipblaslt"], self.root, level=4)
        self.assertEqual(result, {"hipblaslt", "miopen", "rocblas"})

    def test_level_4_stops_at_one_hop(self) -> None:
        # rocroller -> hipblaslt (direct). miopen/rocblas are INDIRECT (via
        # hipblaslt) so a level-4 walk must NOT reach them.
        result = get_subprojects_to_test(["rocroller"], self.root, level=4)
        self.assertEqual(result, {"rocroller", "hipblaslt"})
        self.assertNotIn("miopen", result)

    def test_level_3_selects_transitive_closure(self) -> None:
        # rocroller -> hipblaslt -> {miopen, rocblas}. Level 3 reaches all of them.
        result = get_subprojects_to_test(["rocroller"], self.root, level=3)
        self.assertEqual(result, {"rocroller", "hipblaslt", "miopen", "rocblas"})

    def test_default_level_equals_level_4(self) -> None:
        # No policy table for hipblaslt -> default level 4.
        default = get_subprojects_to_test(["hipblaslt"], self.root)
        explicit = get_subprojects_to_test(["hipblaslt"], self.root, level=4)
        self.assertEqual(default, explicit)

    def test_levels_1_and_2_walk_transitively_like_level_3(self) -> None:
        # Levels 1 and 2 are stricter tiers with no separate test-tier output
        # yet, so they walk transitively (same depth as level 3). This
        # keeps the accepted range [1, 5] and the engine in agreement — a level
        # the validator blesses is never silently coerced to the default.
        transitive = get_subprojects_to_test(["rocroller"], self.root, level=3)
        self.assertEqual(
            get_subprojects_to_test(["rocroller"], self.root, level=2), transitive
        )
        self.assertEqual(
            get_subprojects_to_test(["rocroller"], self.root, level=1), transitive
        )


# ---------------------------------------------------------------------------
# A direct consumer is selected regardless of build stage (amdsmi -> rdc).
# ---------------------------------------------------------------------------
class TestAmdsmiRdcRegression(_FixtureTestCase):
    def test_amdsmi_selects_rdc_at_level_4(self) -> None:
        result = get_subprojects_to_test(["amdsmi"], self.root, level=4)
        self.assertIn("rdc", result)

    def test_amdsmi_selects_rdc_at_default_level(self) -> None:
        result = get_subprojects_to_test(["amdsmi"], self.root)
        self.assertIn("rdc", result)

    def test_rdc_is_a_direct_consumer_not_transitive(self) -> None:
        # rdc is reached at one hop, not via a transitive walk.
        one_hop = get_subprojects_to_test(["amdsmi"], self.root, level=4)
        self.assertIn("rdc", one_hop)


# ---------------------------------------------------------------------------
# Policy `level` honored: the changed component's own table sets the walk depth.
# ---------------------------------------------------------------------------
class TestPolicyLevelHonored(_FixtureTestCase):
    def test_level_3_component_walks_transitively(self) -> None:
        # rocm-core is level=3 in the policy -> transitive closure over the graph.
        result = get_subprojects_to_test(["rocm-core"], self.root)
        self.assertEqual(
            result,
            {
                "rocm-core",
                "amdsmi",
                "rocroller",
                "rdc",
                "hipblaslt",
                "miopen",
                "rocblas",
            },
        )

    def test_default_component_walks_one_hop(self) -> None:
        # rocroller has no policy table -> default level 4 -> one hop only.
        result = get_subprojects_to_test(["rocroller"], self.root)
        self.assertEqual(result, {"rocroller", "hipblaslt"})

    def test_cli_level_overrides_policy_level(self) -> None:
        # rocm-core policy is level 3, but --level 5 must win (self only).
        result = get_subprojects_to_test(["rocm-core"], self.root, level=5)
        self.assertEqual(result, {"rocm-core"})


# ---------------------------------------------------------------------------
# test_include additive (incl. a test-only value not in the graph).
# ---------------------------------------------------------------------------
class TestIncludeAdditive(_FixtureTestCase):
    def test_include_adds_test_only_value_absent_from_graph(self) -> None:
        # amdsmi's test_include = ["hip-tests"]; hip-tests is NOT a graph key,
        # proving include values need not be graph keys.
        self.assertNotIn("hip-tests", _GRAPH)
        result = get_subprojects_to_test(["amdsmi"], self.root)
        self.assertIn("hip-tests", result)

    def test_include_is_unioned_onto_walk(self) -> None:
        # The walk result is preserved AND the include is added.
        result = get_subprojects_to_test(["amdsmi"], self.root)
        self.assertIn("amdsmi", result)  # self (from walk)
        self.assertIn("rdc", result)  # direct consumer (from walk)
        self.assertIn("hip-tests", result)  # from include


# ---------------------------------------------------------------------------
# test_exclude subtractive-LAST + order-independent + non-vacuous.
# ---------------------------------------------------------------------------
class TestExcludeSubtractiveLast(_FixtureTestCase):
    def test_exclude_prunes_a_project_the_walk_would_select(self) -> None:
        # amdsmi is level=3; the transitive walk reaches rocblas (via hipblaslt),
        # but test_exclude=["rocblas"] prunes it LAST. Non-vacuous: hipblaslt (the
        # path to rocblas) IS still selected, so only rocblas was removed.
        result = get_subprojects_to_test(["amdsmi"], self.root)
        self.assertIn("hipblaslt", result)
        self.assertNotIn("rocblas", result)

    def test_exclude_order_independent(self) -> None:
        # amdsmi excludes rocblas. When amdsmi AND rocblas change together,
        # rocblas is added by TWO paths (self-selection of the changed project
        # `rocblas`, and amdsmi's transitive walk), yet exclude — applied LAST in
        # one pass — must still win regardless of input order.
        ab = get_subprojects_to_test(["amdsmi", "rocblas"], self.root)
        ba = get_subprojects_to_test(["rocblas", "amdsmi"], self.root)
        self.assertEqual(ab, ba)
        self.assertNotIn("rocblas", ab)
        # hipblaslt still present, proving only rocblas was pruned.
        self.assertIn("hipblaslt", ab)


# ---------------------------------------------------------------------------
# Name normalization + projects/ prefix strip + comma-split input (CLI).
# ---------------------------------------------------------------------------
class TestNameNormalization(_FixtureTestCase):
    def test_case_insensitive_input(self) -> None:
        result = get_subprojects_to_test(["AMDSMI"], self.root, level=4)
        self.assertIn("amdsmi", result)
        self.assertIn("rdc", result)

    def test_hyphenated_name(self) -> None:
        result = get_subprojects_to_test(["amd-dbgapi"], self.root, level=4)
        self.assertIn("amd-dbgapi", result)
        self.assertIn("rocgdb", result)

    def test_mixed_case_hyphenated_normalized(self) -> None:
        result = get_subprojects_to_test(["Amd-DbgApi"], self.root, level=4)
        self.assertIn("amd-dbgapi", result)
        self.assertIn("rocgdb", result)

    def test_prim_subtrees_alias_to_hipccl(self) -> None:
        # rocPRIM/hipCUB/rocThrust are built via the unified hipCCL superbuild,
        # so their standalone subtrees must resolve to the hipccl graph node
        # instead of stripping to non-existent rocprim/hipcub/rocthrust keys.
        for subtree in (
            "projects/rocprim",
            "projects/hipcub",
            "projects/rocthrust",
            "projects/hipccl",
        ):
            self.assertEqual(_normalize_changed_project(subtree), ["hipccl"])


class TestCliInputParsing(_FixtureTestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--therock-dir", str(self.root), *args],
            capture_output=True,
            text=True,
        )

    def test_projects_prefix_stripped(self) -> None:
        proc = self._run("--changed-projects", "projects/amdsmi", "--level", "4")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        projects = json.loads(proc.stdout.strip())
        self.assertIn("amdsmi", projects)
        self.assertIn("rdc", projects)

    def test_nested_tensilelite_prefix_mapped(self) -> None:
        # TensileLite is vendored inside hipBLASLt, so rocm-libraries change
        # detection reports the nested subtree path. Without an alias this
        # resolved to the non-existent graph key "hipblaslt/tensilelite" and
        # selected nothing, letting TensileLite changes merge untested
        # (rocm-libraries#11518, reverted by rocm-libraries#12022).
        # Declares the synthetic node the real test_policies.toml also declares,
        # so the walk past the alias is exercised rather than stubbed out.
        root = _make_fixture(
            policies='[synthetic.tensilelite]\nconsumers = ["hipblaslt"]\n'
        )
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--therock-dir",
                    str(root),
                    "--changed-projects",
                    "projects/hipblaslt/tensilelite",
                    "--level",
                    "4",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(
                set(json.loads(proc.stdout.strip())),
                {"tensilelite", "tensilelite-common", "hipblaslt"},
            )
            # Clean stderr is part of the assertion: the regression was a
            # warning plus an empty selection, not a non-zero exit.
            self.assertEqual(proc.stderr, "")
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_shared_rocroller_prefix_mapped(self) -> None:
        proc = self._run("--changed-projects", "shared/rocroller", "--level", "4")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        projects = json.loads(proc.stdout.strip())
        self.assertIn("rocroller", projects)
        self.assertIn("hipblaslt", projects)

    def test_shared_blas_prefixes_mapped(self) -> None:
        # tensilelite has no node in `graph` itself -- it is declared as a
        # synthetic subproject below (empty consumers here; the real transitive
        # reach through hipblaslt/rocblas/hipblas is covered by
        # TestSyntheticSubprojects, not by this alias-expansion test).
        graph = {
            "hipblas": {"consumers": []},
            "hipblaslt": {"consumers": []},
            "origami": {"consumers": []},
            "rocblas": {"consumers": []},
            "rocroller": {"consumers": []},
        }
        policies = "[synthetic.tensilelite]\nconsumers = []\n"
        root = _make_fixture(graph=graph, policies=policies)
        try:
            cases = {
                "shared/mxdatagenerator": {
                    "hipblas",
                    "hipblaslt",
                    "rocblas",
                    "rocroller",
                    "tensilelite",
                    "tensilelite-common",
                },
                # origami/stinkytofu intentionally list only the literal
                # alias-seed names: tensilelite is a synthetic node with
                # level=3 in the REAL test_policies.toml, so its own walk
                # reaches hipblaslt/rocblas/hipblas transitively without
                # hand-duplicating them here. This --level 5 (self-only) check
                # only exercises alias expansion, so it sees just the literal
                # alias contents plus the CI selector fan-out of tensilelite.
                "shared/origami": {"origami", "tensilelite", "tensilelite-common"},
                "shared/stinkytofu": {"tensilelite", "tensilelite-common"},
                "shared/tensile": {"hipblas", "rocblas"},
            }
            for changed_project, expected in cases.items():
                with self.subTest(changed_project=changed_project):
                    proc = subprocess.run(
                        [
                            sys.executable,
                            str(SCRIPT),
                            "--therock-dir",
                            str(root),
                            "--changed-projects",
                            changed_project,
                            "--level",
                            "5",
                        ],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertEqual(set(json.loads(proc.stdout.strip())), expected)
                    self.assertEqual(proc.stderr, "")
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_dnn_provider_prefixes_mapped(self) -> None:
        graph = {
            "hipdnn_integration_tests": {
                "consumers": [
                    "hipblasltprovider",
                    "hipkernelprovider",
                    "miopenprovider",
                ]
            },
            "hipblasltprovider": {"consumers": []},
            "hipkernelprovider": {"consumers": []},
            "miopenprovider": {"consumers": []},
        }
        root = _make_fixture(graph=graph, policies="")
        try:
            cases = {
                "dnn-providers/hipblaslt-provider": "hipblasltprovider",
                "dnn-providers/hip-kernel-provider": "hipkernelprovider",
                "dnn-providers/miopen-provider": "miopenprovider",
            }
            for changed_project, expected in cases.items():
                with self.subTest(changed_project=changed_project):
                    proc = subprocess.run(
                        [
                            sys.executable,
                            str(SCRIPT),
                            "--therock-dir",
                            str(root),
                            "--changed-projects",
                            changed_project,
                            "--level",
                            "4",
                        ],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertEqual(json.loads(proc.stdout.strip()), [expected])

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--therock-dir",
                    str(root),
                    "--changed-projects",
                    "dnn-providers/integration-tests",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(
                json.loads(proc.stdout.strip()),
                [
                    "hipblasltprovider",
                    "hipdnn-integration-tests",
                    "hipkernelprovider",
                    "miopenprovider",
                ],
            )
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_dnn_provider_cmake_prefix_maps_to_integration_tests(self) -> None:
        graph = {
            "hipdnn_integration_tests": {
                "consumers": [
                    "hipblasltprovider",
                    "hipkernelprovider",
                    "miopenprovider",
                ]
            },
            "hipblasltprovider": {"consumers": []},
            "hipkernelprovider": {"consumers": []},
            "miopenprovider": {"consumers": []},
        }
        root = _make_fixture(graph=graph, policies="")
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--therock-dir",
                    str(root),
                    "--changed-projects",
                    "dnn-providers/cmake",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(
                json.loads(proc.stdout.strip()),
                [
                    "hipblasltprovider",
                    "hipdnn-integration-tests",
                    "hipkernelprovider",
                    "miopenprovider",
                ],
            )
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_composablekernel_prefix_mapped(self) -> None:
        graph = {"composable_kernel": {"consumers": []}}
        root = _make_fixture(graph=graph, policies="")
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--therock-dir",
                    str(root),
                    "--changed-projects",
                    "projects/composablekernel",
                    "--level",
                    "5",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout.strip()), ["composable_kernel"])
            self.assertEqual(proc.stderr, "")
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_rocm_systems_prefixes_mapped(self) -> None:
        graph = {
            "amd-dbgapi": {"consumers": []},
            "hip-clr": {"consumers": []},
            "mirage": {"consumers": []},
            "rdc": {"consumers": []},
            "rocjitsu": {"consumers": []},
            "rocm-kpack": {"consumers": []},
            "rocm_smi_lib": {"consumers": []},
            "rocprofiler-sdk": {"consumers": []},
        }
        root = _make_fixture(graph=graph, policies="")
        try:
            # clr/hip/hipother share the hip-clr key, but only clr and
            # amdgpu-windows-interop inject ocltst; hip/hipother select hip-clr alone.
            cases = {
                "emulation/mirage": ["mirage"],
                "emulation/rocjitsu": ["rocjitsu"],
                "projects/clr": ["hip-clr", "ocltst"],
                "projects/cuid": ["rdc"],
                "projects/hip": ["hip-clr"],
                "projects/hipother": ["hip-clr"],
                "projects/rocdbgapi": ["amd-dbgapi"],
                "projects/rocm-smi-lib": ["rocm_smi_lib"],
                "projects/rocprofiler": ["rocprofiler-sdk"],
                "shared/amdgpu-windows-interop": ["hip-clr", "ocltst"],
                "shared/kpack": ["rocm-kpack"],
                "shared/machine-readable-isa": ["rocjitsu"],
            }
            for changed_project, expected in cases.items():
                with self.subTest(changed_project=changed_project):
                    proc = subprocess.run(
                        [
                            sys.executable,
                            str(SCRIPT),
                            "--therock-dir",
                            str(root),
                            "--changed-projects",
                            changed_project,
                            "--level",
                            "4",
                        ],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertEqual(
                        sorted(json.loads(proc.stdout.strip())), sorted(expected)
                    )
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_comma_separated_input(self) -> None:
        proc = self._run("--changed-projects", "amdsmi,rocroller", "--level", "4")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        projects = json.loads(proc.stdout.strip())
        self.assertIn("amdsmi", projects)
        self.assertIn("rdc", projects)  # amdsmi direct consumer
        self.assertIn("rocroller", projects)
        self.assertIn("hipblaslt", projects)  # rocroller direct consumer

    def test_rocgdb_graph_node_expands_to_runnable_test_jobs(self) -> None:
        proc = self._run("--changed-projects", "amd-dbgapi", "--level", "4")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        projects = set(json.loads(proc.stdout.strip()))
        self.assertNotIn("rocgdb", projects)
        self.assertTrue({"rocgdb-cpu", "rocgdb-gpu"}.issubset(projects))

    def test_hipblaslt_change_selects_neither_tensilelite_job(self) -> None:
        # The fan-out keys on the tensilelite graph key, so a hipBLASLt-only
        # change (which does not retest tensilelite) must not pull in the
        # common GEMM suite either.
        root = _make_fixture(
            policies='[synthetic.tensilelite]\nconsumers = ["hipblaslt"]\n'
        )
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--therock-dir",
                    str(root),
                    "--changed-projects",
                    "projects/hipblaslt",
                    "--level",
                    "4",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            projects = set(json.loads(proc.stdout.strip()))
            self.assertIn("hipblaslt", projects)
            self.assertNotIn("tensilelite", projects)
            self.assertNotIn("tensilelite-common", projects)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_unmapped_external_namespace_fails(self) -> None:
        proc = self._run("--changed-projects", "shared/not-aliased", "--level", "4")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("no entry in _EXTERNAL_SUBTREE_ALIASES", proc.stderr)

    def test_empty_changed_projects_outputs_wildcard(self) -> None:
        proc = self._run()
        self.assertEqual(proc.stdout.strip(), "*")

    def test_empty_flag_outputs_wildcard(self) -> None:
        proc = self._run("--changed-projects")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "*")

    def test_format_list(self) -> None:
        proc = self._run(
            "--changed-projects", "amdsmi", "--level", "4", "--format", "list"
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = proc.stdout.strip().splitlines()
        self.assertIn("amdsmi", lines)
        self.assertIn("rdc", lines)


# ---------------------------------------------------------------------------
# Synthetic subprojects: [synthetic.<name>] promotes a project with no CMake
# target (e.g. TensileLite) into an ordinary consumer-graph node, merged in by
# _load_consumer_graph. Once merged it walks, validates, and lists exactly like
# a real graph node -- these tests exercise that mechanism directly, using a
# small graph modeling tensilelite -> hipblaslt -> rocblas -> hipblas so the
# transitive reach can be checked end to end (mirrors the real repo's shape
# without depending on its size or drifting with it).
# ---------------------------------------------------------------------------
_SYNTHETIC_GRAPH = {
    "hipblaslt": {"consumers": ["rocblas"]},
    "rocblas": {"consumers": ["hipblas"]},
    "hipblas": {"consumers": []},
    "hipsparselt": {"consumers": []},
}
_SYNTHETIC_POLICIES = """\
[synthetic.tensilelite]
consumers = ["hipblaslt", "hipsparselt"]

[component.tensilelite]
level = 3

[component.hipblaslt]
test_include = ["hipblas"]
"""


class TestSyntheticSubprojects(unittest.TestCase):
    def setUp(self) -> None:
        self.root = _make_fixture(graph=_SYNTHETIC_GRAPH, policies=_SYNTHETIC_POLICIES)

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_synthetic_node_appears_in_list_subprojects(self) -> None:
        # Merged in by _load_consumer_graph, so it is a known subproject just
        # like any CMake-derived one.
        self.assertIn("tensilelite", list_subprojects(self.root))

    def test_tensilelite_change_ripples_transitively(self) -> None:
        # tensilelite (level=3, unbounded) -> synthetic edge to
        # {hipblaslt, hipsparselt} -> continues into the REAL graph edges
        # transitively: hipblaslt -> rocblas -> hipblas.
        result = get_subprojects_to_test(["tensilelite"], self.root)
        self.assertEqual(
            result,
            {"tensilelite", "hipblaslt", "hipsparselt", "rocblas", "hipblas"},
        )

    def test_tensilelite_change_does_not_warn_unrecognized(self) -> None:
        # A synthetic node is a known graph key -- no "unrecognized project"
        # warning, unlike a bare test-only string with no declaration.
        buf = io.StringIO()
        with redirect_stderr(buf):
            get_subprojects_to_test(["tensilelite"], self.root)
        self.assertEqual(buf.getvalue(), "")

    def test_hipblaslt_change_does_not_retest_tensilelite(self) -> None:
        # The asymmetric coupling this mechanism exists for: hipblaslt-proper
        # changes must NOT force a tensilelite retest (only the reverse).
        result = get_subprojects_to_test(["hipblaslt"], self.root, level=4)
        self.assertNotIn("tensilelite", result)
        # The real missing edge (hipblaslt -> hipblas) is still patched via
        # test_include, independent of the synthetic mechanism.
        self.assertIn("hipblas", result)

    def test_validate_policies_passes_with_synthetic_table(self) -> None:
        ok, messages = validate_policies(self.root)
        self.assertTrue(ok, "\n".join(messages))
        self.assertTrue(any("synthetic subproject" in m for m in messages))

    def test_validate_policies_catches_bad_synthetic_consumer(self) -> None:
        # A synthetic consumer naming a nonexistent project is almost always a
        # typo: it would silently select nothing beyond itself.
        bad = _SYNTHETIC_POLICIES.replace(
            'consumers = ["hipblaslt", "hipsparselt"]',
            'consumers = ["hipblaslt", "not-a-real-project"]',
        )
        root = _make_fixture(graph=_SYNTHETIC_GRAPH, policies=bad)
        try:
            ok, messages = validate_policies(root)
            self.assertFalse(ok)
            self.assertIn("not-a-real-project", "\n".join(messages))
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_synthetic_merge_is_additive_not_overwriting(self) -> None:
        # If a synthetic name ever collides with a real graph node, the merge
        # must union consumers rather than silently drop the real edge.
        graph = {**_SYNTHETIC_GRAPH, "hipblaslt": {"consumers": ["rocblas"]}}
        policies = '[synthetic.hipblaslt]\nconsumers = ["hipsparselt"]\n'
        root = _make_fixture(graph=graph, policies=policies)
        try:
            result = get_subprojects_to_test(["hipblaslt"], root, level=4)
            self.assertIn("rocblas", result)  # the pre-existing real edge
            self.assertIn("hipsparselt", result)  # the added synthetic edge
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_synthetic_consumers_must_be_a_list(self) -> None:
        # consumers = "hipblaslt" (a bare string, not a list) would otherwise
        # silently iterate characters instead of failing loudly.
        bad = '[synthetic.tensilelite]\nconsumers = "hipblaslt"\n'
        root = _make_fixture(graph=_SYNTHETIC_GRAPH, policies=bad)
        try:
            with self.assertRaisesRegex(ValueError, "must be a list of strings"):
                get_subprojects_to_test(["tensilelite"], root)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_synthetic_consumers_must_be_strings(self) -> None:
        bad = "[synthetic.tensilelite]\nconsumers = [1, 2]\n"
        root = _make_fixture(graph=_SYNTHETIC_GRAPH, policies=bad)
        try:
            with self.assertRaisesRegex(ValueError, "must be a list of strings"):
                get_subprojects_to_test(["tensilelite"], root)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_synthetic_entry_must_be_a_table(self) -> None:
        bad = '[synthetic]\ntensilelite = "not-a-table"\n'
        root = _make_fixture(graph=_SYNTHETIC_GRAPH, policies=bad)
        try:
            with self.assertRaisesRegex(ValueError, "must be a table"):
                get_subprojects_to_test(["tensilelite"], root)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_graph_node_with_non_list_consumers_raises_on_merge(self) -> None:
        # A corrupt/future-schema graph node ("consumers": null or similar)
        # must fail loudly at merge time, not with a confusing TypeError --
        # exercised via a synthetic name colliding with that corrupt node
        # (the merge only ever touches the node named by the synthetic table).
        graph = {**_SYNTHETIC_GRAPH, "hipblaslt": {"consumers": None}}
        policies = '[synthetic.hipblaslt]\nconsumers = ["hipsparselt"]\n'
        root = _make_fixture(graph=graph, policies=policies)
        try:
            with self.assertRaisesRegex(ValueError, "non-list 'consumers'"):
                get_subprojects_to_test(["hipblaslt"], root)
        finally:
            shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Unknown changed project warns and selects only itself.
# ---------------------------------------------------------------------------
class TestUnknownProject(_FixtureTestCase):
    def test_unknown_project_selects_only_itself(self) -> None:
        buf = io.StringIO()
        with redirect_stderr(buf):
            result = get_subprojects_to_test(["nonexistent-lib"], self.root)
        self.assertEqual(result, {"nonexistent-lib"})
        self.assertIn("unrecognized project", buf.getvalue())

    def test_unknown_project_warns_via_cli(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--therock-dir",
                str(self.root),
                "--changed-projects",
                "totallybogus",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Warning: unrecognized project", proc.stderr)
        self.assertIn("totallybogus", proc.stderr)


# ---------------------------------------------------------------------------
# --gha-output writes projects_to_test=... to $GITHUB_OUTPUT.
# ---------------------------------------------------------------------------
class TestGhaOutput(_FixtureTestCase):
    def test_gha_output_format(self) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", delete=False, suffix=".txt"
        ) as handle:
            output_file = handle.name
        try:
            env = os.environ.copy()
            env["GITHUB_OUTPUT"] = output_file
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--therock-dir",
                    str(self.root),
                    "--changed-projects",
                    "amdsmi",
                    "--level",
                    "4",
                    "--gha-output",
                ],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            content = Path(output_file).read_text()
            self.assertIn("projects_to_test=", content)
            self.assertIn("amdsmi", content)
            self.assertIn("rdc", content)
            self.assertIn(",", content)  # comma-separated, not space
        finally:
            os.unlink(output_file)


# ---------------------------------------------------------------------------
# --validate-policies: passes on valid fixture; fails on bogus KEY; does NOT
# fail on include VALUE absent from graph (the corrected rule).
# ---------------------------------------------------------------------------
class TestValidatePolicies(_FixtureTestCase):
    def test_valid_fixture_passes(self) -> None:
        ok, messages = validate_policies(self.root)
        self.assertTrue(ok, "\n".join(messages))
        self.assertTrue(any(m.startswith("OK:") for m in messages))

    def test_test_only_include_value_does_not_fail(self) -> None:
        # hip-tests / rocgdb-cpu are test-only include VALUES absent from the
        # graph. Per the corrected rule they must NOT fail validation; they are
        # noted informationally.
        ok, messages = validate_policies(self.root)
        self.assertTrue(ok)
        joined = "\n".join(messages)
        self.assertIn("hip-tests", joined)
        self.assertIn("rocgdb-cpu", joined)

    def test_bogus_component_key_fails(self) -> None:
        bogus = _POLICIES + "\n[component.does-not-exist]\n"
        root = _make_fixture(policies=bogus)
        try:
            ok, messages = validate_policies(root)
            self.assertFalse(ok)
            joined = "\n".join(messages)
            self.assertIn("does-not-exist", joined)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_out_of_range_level_fails(self) -> None:
        bad = _POLICIES + "\n[component.miopen]\nlevel = 9\n"
        root = _make_fixture(policies=bad)
        try:
            ok, messages = validate_policies(root)
            self.assertFalse(ok)
            self.assertIn("outside [1, 5]", "\n".join(messages))
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_level_2_is_accepted(self) -> None:
        # Level 2 is within the engine's implemented range (_LEVEL_TO_DEPTH), so
        # validation must accept it — the accepted range is derived from the
        # engine, never a hardcoded literal that could drift from it.
        good = _POLICIES + "\n[component.miopen]\nlevel = 2\n"
        root = _make_fixture(policies=good)
        try:
            ok, messages = validate_policies(root)
            self.assertTrue(ok, "\n".join(messages))
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_non_integer_level_rejected_cleanly(self) -> None:
        # A float/string level is a typo. _load_policies raises a clear ValueError
        # instead of truncating (4.9 -> 4) or emitting a raw int() traceback.
        bad = _POLICIES + "\n[component.miopen]\nlevel = 4.9\n"
        root = _make_fixture(policies=bad)
        try:
            with self.assertRaises(ValueError) as ctx:
                validate_policies(root)
            self.assertIn("non-integer level", str(ctx.exception))
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_validate_cli_passes(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--therock-dir",
                str(self.root),
                "--validate-policies",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("OK:", proc.stdout)

    def test_validate_cli_fails_on_bogus_key(self) -> None:
        bogus = _POLICIES + "\n[component.does-not-exist]\n"
        root = _make_fixture(policies=bogus)
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--therock-dir",
                    str(root),
                    "--validate-policies",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("does-not-exist", proc.stderr)
        finally:
            shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Whole-superrepo bumps: a key drops only when the map puts it in another
# monorepo AND no consumer edge reaches it, so the rocm-libraries/rocm-systems
# asymmetry comes from the graph rather than a hardcoded rule.
# ---------------------------------------------------------------------------
class TestSuperrepoSelection(_FixtureTestCase):
    def _select(self, superrepo: str) -> set:
        return get_superrepo_subprojects_to_test(
            [superrepo], self.root, superrepo_map=_SUPERREPO_MAP
        )

    def test_leaf_superrepo_drops_the_other_one(self) -> None:
        # Nothing in rocm-systems consumes rocm-libraries, so every
        # rocm-systems key drops out. rocgdb is unattributed, so it stays.
        self.assertEqual(
            self._select("rocm-libraries"),
            {"hipblaslt", "miopen", "rocblas", "rocroller", "rocgdb"},
        )

    def test_upstream_superrepo_reaches_everything(self) -> None:
        # Every graph node, plus amdsmi's policy test_include (see below).
        self.assertEqual(self._select("rocm-systems"), set(_GRAPH) | {"hip-tests"})

    def test_unattributed_keys_are_never_dropped(self) -> None:
        # rocgdb has no entry in the map: absent is unknown, not unaffected.
        self.assertNotIn("rocgdb", _SUPERREPO_MAP)
        self.assertIn("rocgdb", self._select("rocm-libraries"))

    def test_policy_includes_survive_a_whole_repo_bump(self) -> None:
        # test_policies.toml encodes couplings the graph cannot prove, so a
        # whole-repo bump owes at least the union of what its own components
        # would have included. amdsmi is a rocm-systems component and pulls in
        # hip-tests, which is not a graph node and so arrives only this way.
        self.assertEqual(_SUPERREPO_MAP["amdsmi"], ["rocm-systems"])
        self.assertNotIn("hip-tests", _GRAPH)
        self.assertIn("hip-tests", self._select("rocm-systems"))
        # ...but not for a bump of the repo that component does not live in.
        self.assertNotIn("hip-tests", self._select("rocm-libraries"))

    def test_policy_excludes_do_not_narrow_a_whole_repo_bump(self) -> None:
        # amdsmi excludes rocblas, but that is keyed on an amdsmi-only change.
        # Applying it to a bump of all of rocm-systems would drop a test some
        # other component in that bump may well need.
        self.assertEqual(_POLICIES.count('test_exclude = ["rocblas"]'), 1)
        self.assertIn("rocblas", self._select("rocm-systems"))

    def test_project_token_still_takes_the_graph_walk(self) -> None:
        # A project path is not a superrepo bump: the graph walk runs instead
        # and never touches the superrepo map.
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--therock-dir",
                str(self.root),
                "--changed-projects",
                "projects/rocroller",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(
            set(json.loads(proc.stdout.strip())), {"rocroller", "hipblaslt"}
        )


# ---------------------------------------------------------------------------
# The real committed test_policies.toml validates against the real committed
# graph, so a stale policy key is caught.
# ---------------------------------------------------------------------------
class TestRealCommittedPolicies(unittest.TestCase):
    _DEBUGGER_TESTS = {
        "rocgdb-cpu",
        "rocgdb-gpu",
        "rocr-debug-agent",
    }

    def _select_for_external_project(self, project: str) -> set[str]:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--therock-dir",
                str(THEROCK_DIR),
                "--changed-projects",
                project,
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return set(json.loads(proc.stdout.strip()))

    def test_committed_policies_validate_against_committed_graph(self) -> None:
        ok, messages = validate_policies(THEROCK_DIR)
        self.assertTrue(ok, "\n".join(messages))

    def test_enable_external_source_subprojects_are_attributed(self) -> None:
        """Every therock_enable_external_source() subproject must be attributed.

        These are named by variable rather than written literally, which is what
        the analyzer used to fail to resolve -- leaving the key absent, and
        absent fails open into every monorepo bump. That is how a rocm-libraries
        bump ended up running the debugger. Derive the expected owner from the
        CMake itself so a newly added call cannot regress it silently.
        """
        calls = re.findall(
            r'therock_enable_external_source\(\s*"([^"]+)"\s+"([^"]+)"',
            (THEROCK_DIR / "CMakeLists.txt").read_text(),
        )
        self.assertTrue(calls, "no therock_enable_external_source() calls parsed")
        superrepo_map = load_superrepo_map(THEROCK_DIR)
        for name, default_source_dir in calls:
            with self.subTest(name=name):
                self.assertIn(
                    name,
                    superrepo_map,
                    f"{name}'s source did not resolve, so every monorepo bump "
                    "will test it",
                )
                # Owner must be the monorepo the default source dir points into,
                # or none at all when it points outside both.
                expected = [
                    repo
                    for repo in ("rocm-libraries", "rocm-systems")
                    if repo.upper().replace("-", "_") in default_source_dir.upper()
                ]
                self.assertEqual(
                    superrepo_map[name],
                    expected,
                    f"{name} resolves to {default_source_dir!r}",
                )

    def test_rocgdb_is_owned_by_no_monorepo(self) -> None:
        # rocgdb is its own submodule under debug-tools/, so no monorepo owns it
        # and a rocm-libraries bump can drop it. An empty list is a positive
        # "nobody owns this"; being absent would instead mean "unknown" and keep
        # it in every bump.
        superrepo_map = load_superrepo_map(THEROCK_DIR)
        self.assertIn("rocgdb", superrepo_map)
        self.assertEqual(superrepo_map["rocgdb"], [])

    def test_rocdbgapi_selects_all_runnable_debugger_tests(self) -> None:
        selected = self._select_for_external_project("projects/rocdbgapi")
        self.assertTrue(self._DEBUGGER_TESTS.issubset(selected))
        self.assertNotIn("rocgdb", selected)

    def test_clr_selects_all_runnable_debugger_tests(self) -> None:
        selected = self._select_for_external_project("projects/clr")
        self.assertTrue(self._DEBUGGER_TESTS.issubset(selected))
        self.assertNotIn("rocgdb", selected)

    def test_rocm_libraries_bump_drops_rocm_systems_tests(self) -> None:
        selected = self._select_for_external_project("rocm-libraries")
        self.assertIn("rocblas", selected)
        self.assertIn("miopen", selected)
        # tensilelite is synthetic, so it has no source to attribute and stays.
        self.assertIn("tensilelite", selected)
        # libhipcxx is owned by no monorepo and drops, but libhipcxx_tests is
        # genuinely reachable from rocm-libraries; its alias is what keeps the
        # real jobs in the run.
        self.assertIn("libhipcxx_amdclang", selected)
        self.assertNotIn("libhipcxx_tests", selected)
        for component in ("hip-tests", "rccl", "rocprofiler-sdk", "amdsmi"):
            self.assertNotIn(component, selected)

    def test_rocm_systems_bump_runs_everything(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--therock-dir",
                str(THEROCK_DIR),
                "--changed-projects",
                "rocm-systems",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "*")

    def test_mixing_a_monorepo_with_project_paths_is_rejected(self) -> None:
        # The two token kinds select by different mechanisms. Walking the
        # monorepo name as if it were a project would contribute nothing and
        # silently narrow the run, so refuse rather than guess.
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--therock-dir",
                str(THEROCK_DIR),
                "--changed-projects",
                "rocm-libraries,projects/rocblas",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("mixes monorepo names", proc.stderr)


# ---------------------------------------------------------------------------
# Selection emits an explicit component list, so a test job the selection
# vocabulary cannot name is a job that silently never runs.
# ---------------------------------------------------------------------------
class TestTestMatrixIsSelectable(unittest.TestCase):
    def test_every_test_job_is_selectable(self) -> None:
        sys.path.insert(0, str(THEROCK_DIR / "build_tools" / "github_actions"))
        import determine_rocm_test_dependencies as drtd
        from fetch_test_configurations import test_matrix

        # What fetch_test_configurations.py matches PROJECTS_TO_TEST against.
        selection_keys = {
            test_matrix[key].get("base_project", key) for key in test_matrix
        }
        # What selection can emit: a graph key, or an alias it maps one to.
        emittable = set(drtd._load_consumer_graph(THEROCK_DIR)) | {
            name for names in drtd._CI_TEST_SELECTOR_ALIASES.values() for name in names
        }
        # sanity is special-cased in the matrix filter and never selected by name.
        unreachable = selection_keys - emittable - {"sanity"}
        self.assertEqual(
            unreachable,
            set(),
            f"test jobs no selection can name, so they never run: "
            f"{sorted(unreachable)}. Add a _CI_TEST_SELECTOR_ALIASES entry "
            f"mapping each to its consumer-graph key.",
        )


# ---------------------------------------------------------------------------
# Identifier-space contract: function inputs must be consumer-graph keys. The
# CLI accepts external-repo subtree identifiers and normalizes known forms before
# calling into the graph selection logic.
# ---------------------------------------------------------------------------
class TestIdentifierSpaceContract(_FixtureTestCase):
    def test_graph_key_input_resolves(self) -> None:
        selected = get_subprojects_to_test(["amdsmi"], self.root, level=4)
        self.assertIn("amdsmi", selected)
        self.assertIn("rdc", selected)

    def test_unmapped_project_prefix_strips_to_name(self) -> None:
        # Unknown `projects/` paths still fall back to stripping the prefix; if
        # the result is not a graph key, selection warns and returns that name.
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--therock-dir",
                str(self.root),
                "--changed-projects",
                "projects/not-a-graph-key",
                "--level",
                "4",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        selected = set(json.loads(proc.stdout.strip()))
        self.assertEqual(selected, {"not-a-graph-key"})
        self.assertIn("unrecognized", proc.stderr.lower())

    def test_shared_prefix_not_stripped(self) -> None:
        # Direct function callers pass graph keys. CLI-only aliases such as
        # `shared/rocroller` are not normalized here.
        buf = io.StringIO()
        with redirect_stderr(buf):
            selected = get_subprojects_to_test(["shared/rocroller"], self.root, level=4)
        self.assertNotIn("hipblaslt", selected)  # rocroller's real consumer
        self.assertIn("unrecognized", buf.getvalue().lower())

    def test_graph_keys_use_underscores_not_matrix_hyphens(self) -> None:
        # Selection returns graph keys (underscore-form), not the hyphenated CI
        # matrix keys. CLI output translates the skew for GitHub Actions.
        graph = {
            "miopen": {"consumers": ["hipdnn_integration_tests"]},
            "hipdnn_integration_tests": {"consumers": []},
        }
        root = _make_fixture(graph=graph, policies="[component.miopen]\n")
        try:
            selected = get_subprojects_to_test(["miopen"], root, level=4)
            self.assertIn("hipdnn_integration_tests", selected)
            self.assertNotIn("hipdnn-integration-tests", selected)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_cli_outputs_matrix_selector_aliases(self) -> None:
        graph = {
            "miopen": {"consumers": ["hipdnn_integration_tests"]},
            "hipdnn_integration_tests": {"consumers": []},
        }
        root = _make_fixture(graph=graph, policies="")
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--therock-dir",
                    str(root),
                    "--changed-projects",
                    "miopen",
                    "--level",
                    "4",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            selected = set(json.loads(proc.stdout.strip()))
            self.assertIn("hipdnn-integration-tests", selected)
            self.assertNotIn("hipdnn_integration_tests", selected)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_cli_hipdnn_selects_cudnn_corpus(self) -> None:
        graph = {"hipdnn": {"consumers": []}}
        root = _make_fixture(graph=graph, policies="")
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--therock-dir",
                    str(root),
                    "--changed-projects",
                    "projects/hipdnn",
                    "--level",
                    "4",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            selected = set(json.loads(proc.stdout.strip()))
            self.assertEqual(
                selected, {"hipdnn", "hipdnn-cudnn-samples", "hipdnn_install"}
            )
        finally:
            shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# --explain: names level, walk set, includes (test-only marked), excludes, final
# set — and the final set matches the actual selection (explain can't drift).
# ---------------------------------------------------------------------------
class TestExplain(_FixtureTestCase):
    def test_explain_reports_level_walk_include_exclude_final(self) -> None:
        text = explain_component("amdsmi", self.root)
        self.assertIn("Explain: amdsmi", text)
        self.assertIn("level:", text)
        self.assertIn("graph walk:", text)
        self.assertIn("test_include:", text)
        self.assertIn("test_exclude:", text)
        self.assertIn("final:", text)

    def test_explain_marks_test_only_include(self) -> None:
        text = explain_component("amdsmi", self.root)
        # hip-tests is not a graph key -> marked (test-only).
        self.assertIn("hip-tests (test-only)", text)

    def test_explain_names_exclude(self) -> None:
        text = explain_component("amdsmi", self.root)
        # test_exclude=["rocblas"] appears in the excludes line.
        exclude_line = [line for line in text.splitlines() if "test_exclude:" in line][
            0
        ]
        self.assertIn("rocblas", exclude_line)

    def test_explain_final_matches_selection(self) -> None:
        # The `final:` line must equal get_subprojects_to_test — explain cannot
        # drift from real selection.
        text = explain_component("amdsmi", self.root)
        final_line = [line for line in text.splitlines() if "final:" in line][0]
        final_set = {
            s.strip() for s in final_line.split("final:")[1].split(",") if s.strip()
        }
        selection = get_subprojects_to_test(["amdsmi"], self.root)
        self.assertEqual(final_set, selection)

    def test_cli_selects_miopen_dbsync_with_miopen(self) -> None:
        graph = {"miopen": {"consumers": []}}
        root = _make_fixture(graph=graph, policies="")
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--therock-dir",
                    str(root),
                    "--changed-projects",
                    "miopen",
                    "--level",
                    "4",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            selected = set(json.loads(proc.stdout.strip()))
            self.assertEqual(selected, {"miopen", "miopen-dbsync"})
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_explain_reports_ci_selector_aliases(self) -> None:
        graph = {
            "miopen": {"consumers": ["hipdnn_integration_tests"]},
            "hipdnn_integration_tests": {"consumers": []},
        }
        root = _make_fixture(graph=graph, policies="")
        try:
            text = explain_component("miopen", root)
            self.assertIn("final:", text)
            self.assertIn("hipdnn_integration_tests", text)
            self.assertIn("ci selectors:", text)
            self.assertIn("hipdnn-integration-tests", text)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_explain_reports_level_3_walk_depth(self) -> None:
        text = explain_component("rocm-core", self.root)
        self.assertIn("level:\t3", text)
        self.assertIn("unbounded", text)


# ---------------------------------------------------------------------------
# --list-subprojects works with NO build/ dir (finding #8): committed graph is
# read from --therock-dir/test_tools/, not build/.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# ci:no-downstream-test: auto-detected from GITHUB_EVENT_PATH PR labels,
# overrides walk level to 5 (self only).  Also testable via --level 5 CLI.
# ---------------------------------------------------------------------------
class TestNoDownstreamTestLabel(_FixtureTestCase):
    """Verify ci:no-downstream-test label selects only changed projects."""

    def _run(self, *args: str, env: dict | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--therock-dir", str(self.root), *args],
            capture_output=True,
            text=True,
            env=env,
        )

    def _make_event_file(self, labels: list[str]) -> str:
        """Create a temporary GitHub event payload with the given PR labels."""
        event = {
            "pull_request": {
                "labels": [{"name": lbl, "id": i} for i, lbl in enumerate(labels)]
            }
        }
        handle = tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".json")
        json.dump(event, handle)
        handle.close()
        return handle.name

    def _env_with_event(self, labels: list[str]) -> tuple[dict, str]:
        """Return (env_dict, event_file_path) with GITHUB_EVENT_PATH set."""
        event_file = self._make_event_file(labels)
        env = os.environ.copy()
        env["GITHUB_EVENT_PATH"] = event_file
        return env, event_file

    # -- CLI --level 5 tests (explicit override) --

    def test_level_5_cli_self_only(self) -> None:
        """--level 5 selects only the changed project, no consumers."""
        proc = self._run("--changed-projects", "rocroller", "--level", "5")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        projects = json.loads(proc.stdout.strip())
        self.assertEqual(set(projects), {"rocroller"})

    def test_level_5_cli_vs_default(self) -> None:
        """--level 5 is strictly smaller than default (level 4) selection."""
        proc_5 = self._run("--changed-projects", "rocroller", "--level", "5")
        proc_default = self._run("--changed-projects", "rocroller")
        self.assertEqual(proc_5.returncode, 0, proc_5.stderr)
        self.assertEqual(proc_default.returncode, 0, proc_default.stderr)
        set_5 = set(json.loads(proc_5.stdout.strip()))
        set_default = set(json.loads(proc_default.stdout.strip()))
        self.assertTrue(
            set_5 < set_default, f"{set_5} should be a strict subset of {set_default}"
        )

    def test_level_5_multiple_projects(self) -> None:
        """--level 5 with multiple changed projects returns only those projects (plus policy includes)."""
        proc = self._run("--changed-projects", "rocroller,amdsmi", "--level", "5")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        projects = json.loads(proc.stdout.strip())
        # amdsmi has test_include=["hip-tests"] in the fixture policy, so
        # hip-tests is still included even at level 5. But no consumers
        # (rdc, hipblaslt) should appear.
        self.assertEqual(set(projects), {"rocroller", "amdsmi", "hip-tests"})
        self.assertNotIn("rdc", projects)
        self.assertNotIn("hipblaslt", projects)

    # -- PR label auto-detection via GITHUB_EVENT_PATH --

    def test_pr_label_auto_detects_self_only(self) -> None:
        """ci:no-downstream-test in PR labels auto-selects level 5."""
        env, event_file = self._env_with_event(["ci:no-downstream-test"])
        try:
            proc = self._run("--changed-projects", "rocroller", env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            projects = json.loads(proc.stdout.strip())
            self.assertEqual(set(projects), {"rocroller"})
            self.assertIn("ci:no-downstream-test label detected", proc.stderr)
        finally:
            os.unlink(event_file)

    def test_pr_label_excludes_downstream(self) -> None:
        """ci:no-downstream-test excludes downstream consumers."""
        env, event_file = self._env_with_event(["ci:no-downstream-test"])
        try:
            # Without label: amdsmi → {amdsmi, rdc, hipblaslt, ...}
            proc_default = self._run("--changed-projects", "amdsmi")
            default_projects = set(json.loads(proc_default.stdout.strip()))
            self.assertIn("rdc", default_projects)

            # With label: amdsmi only (plus policy includes)
            proc_label = self._run("--changed-projects", "amdsmi", env=env)
            self.assertEqual(proc_label.returncode, 0, proc_label.stderr)
            label_projects = set(json.loads(proc_label.stdout.strip()))
            self.assertNotIn("rdc", label_projects)
            self.assertNotIn("hipblaslt", label_projects)
        finally:
            os.unlink(event_file)

    def test_pr_label_no_effect_without_projects(self) -> None:
        """ci:no-downstream-test with no changed projects still returns all."""
        env, event_file = self._env_with_event(["ci:no-downstream-test"])
        try:
            proc = self._run("--changed-projects", "", env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), "*")
        finally:
            os.unlink(event_file)

    def test_label_overrides_explicit_level(self) -> None:
        """ci:no-downstream-test label takes precedence over explicit --level."""
        env, event_file = self._env_with_event(["ci:no-downstream-test"])
        try:
            # --level 4 would include consumers, but label forces level 5
            proc = self._run("--changed-projects", "rocroller", "--level", "4", env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            projects = set(json.loads(proc.stdout.strip()))
            self.assertNotIn("hipblaslt", projects)
            self.assertEqual(projects, {"rocroller"})
            self.assertIn("ci:no-downstream-test label detected", proc.stderr)
        finally:
            os.unlink(event_file)

    def test_no_event_path_falls_back_to_default(self) -> None:
        """Without GITHUB_EVENT_PATH, default level is used (no crash)."""
        env = os.environ.copy()
        env.pop("GITHUB_EVENT_PATH", None)
        proc = self._run("--changed-projects", "rocroller", env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        projects = set(json.loads(proc.stdout.strip()))
        # Default level 4: includes direct consumers
        self.assertIn("hipblaslt", projects)


class TestListSubprojectsNoBuildDir(_FixtureTestCase):
    def test_no_build_dir_present(self) -> None:
        # The fixture root has NO build/ directory — assert it stays that way.
        self.assertFalse((self.root / "build").exists())

    def test_list_names_from_clean_therock_dir(self) -> None:
        names = list_subprojects(self.root, show_deps=False)
        self.assertEqual(set(names), set(_GRAPH.keys()))

    def test_list_with_deps(self) -> None:
        deps = list_subprojects(self.root, show_deps=True)
        self.assertIn("rdc", deps["amdsmi"])
        self.assertEqual(deps["rdc"], "empty")

    def test_list_subprojects_cli_no_build_dir(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--therock-dir",
                str(self.root),
                "--list-subprojects",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        names = json.loads(proc.stdout)
        self.assertEqual(set(names), set(_GRAPH.keys()))


if __name__ == "__main__":
    unittest.main()
