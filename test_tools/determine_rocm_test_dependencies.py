# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
Compute subproject test dependencies from the consumer graph.

The consumer graph is a flat reverse-dependency map,
{ subproject: { consumers: [...] } }, produced by therock_emit_consumer_graph()
and read from disk by this tool. Each subproject's `consumers` are the projects
that directly depend on it.

Algorithm
---------
1. Load the consumer graph, merging in any synthetic subprojects declared in
   test_policies.toml's `[synthetic.<name>]` tables -- projects with no CMake
   target (e.g. TensileLite) but real test couplings the graph cannot express.
   Once merged, a synthetic subproject is an ordinary node: same BFS walk, same
   validation, no special-casing elsewhere in this module.
2. For each changed subproject, walk its `consumers` edges to a depth set by the
   component's policy level (see the level ladder below).
3. UNION the per-subproject walk results across all changed subprojects.
4. Apply include/exclude policy: union in `test_include`, then subtract
   `test_exclude` last so the result is order-independent.

Level ladder (walk depth over consumer edges)
---------------------------------------------
* Level 5 -> depth 0: self only.
* Level 4 -> depth 1: self + direct consumers (one hop). The default.
* Level 3 -> unbounded: self + transitive consumers (full BFS closure).

The per-component level, plus test_include/test_exclude, come from the
hand-maintained `test_tools/test_policies.toml`. A component with no table there
uses the default level 4 (depth 1) with no include/exclude. See the schema
reference in docs/rfcs/RFC0013-Consumer-Based-Test-Selection.md.

When `--changed-projects` names only monorepos (e.g. `rocm-libraries`) there is
nothing to walk from, so `get_superrepo_subprojects_to_test()` selects
everything the bump could reach instead. See its docstring.

Example
-------
$ python test_tools/determine_rocm_test_dependencies.py --changed-projects rocSPARSE
["hipsparse", "rocsolver", "rocsparse"]
"""

import argparse
import json
import sys
import tomllib
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build_tools"))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "build_tools" / "github_actions")
)
from github_actions_api import gha_get_pr_labels, gha_set_output
from _therock_utils.external_repo_config import EXTERNAL_MONOREPO_ROOTS

# Level -> BFS walk depth over `consumers` edges:
#   depth 0    = self only
#   depth 1    = self + direct consumers
#   unbounded  = self + transitive consumers (full closure)
# Levels 1 and 2 currently alias to level 3 (transitive).
# TODO: distinguish them via a per-project test-tier output (e.g. full-QA/nightly).
_DEFAULT_LEVEL = 4
_LEVEL_TO_DEPTH: dict[int, int | None] = {5: 0, 4: 1, 3: None, 2: None, 1: None}

# Walk depth -> (label, human description), used to render --explain.
_DEPTH_DESCRIPTION: dict[int | None, tuple[str, str]] = {
    0: ("0", "self only"),
    1: ("1", "self + direct consumers"),
    None: ("unbounded", "self + transitive consumers"),
}

_CONSUMER_GRAPH_NAME = "therock_consumer_graph.json"
_TEST_POLICIES_NAME = "test_policies.toml"

# The committed graph and policy live next to this tool in test_tools/. Reading
# them script-relative lets selection work from a clean checkout with no build/.
_TEST_TOOLS_DIR = Path(__file__).resolve().parent

_EXTERNAL_SUBTREE_ALIASES = {
    "emulation/mirage": ["mirage"],
    "emulation/rocjitsu": ["rocjitsu"],
    "shared/rocroller": ["rocroller"],
    # ocltst rides only with CLR, so inject it here, not on a hip-clr alias.
    "shared/amdgpu-windows-interop": ["hip-clr", "ocltst"],
    # rocm-systems shared/* components that are not subtree-synced repos.
    # machine-readable-isa ships the ISA data consumed by the rocjitsu
    # emulation stack; kpack is the ROCm packaging tool (rocm-kpack).
    "shared/kpack": ["rocm-kpack"],
    "shared/machine-readable-isa": ["rocjitsu"],
    # rocPRIM is built inside the unified hipCCL superbuild, so walk from the
    # hipccl graph node; the hipccl selector alias maps it to the prim test jobs.
    "shared/primbench": ["hipccl", "rocrand"],
    # The standalone projects/{rocprim,hipcub,rocthrust} trees still exist but
    # are built via the unified hipCCL superbuild, so edits there select hipccl.
    "projects/rocprim": ["hipccl"],
    "projects/hipcub": ["hipccl"],
    "projects/rocthrust": ["hipccl"],
    # The unified hipCCL superbuild itself (projects/hipccl/hipccl3). hipccl is
    # a valid graph node, so edits here select the rocprim/hipcub/rocthrust test
    # jobs via _CI_TEST_SELECTOR_ALIASES["hipccl"].
    "projects/hipccl": ["hipccl"],
    "shared/mxdatagenerator": [
        "hipblas",
        "hipblaslt",
        "rocblas",
        "rocroller",
        "tensilelite",
    ],
    # hipblaslt/rocblas/hipblas are reachable transitively from "tensilelite"
    # itself: TensileLite is a synthetic consumer-graph node (see
    # _load_synthetic_subprojects below) with level 3 (unbounded) in
    # test_policies.toml, so they don't need to be hand-listed here too.
    "shared/origami": ["origami", "tensilelite"],
    "shared/stinkytofu": ["tensilelite"],
    "shared/tensile": ["hipblas", "rocblas"],
    "dnn-providers/cmake": ["hipdnn_integration_tests"],
    "dnn-providers/hipblaslt-provider": ["hipblasltprovider"],
    "dnn-providers/hip-kernel-provider": ["hipkernelprovider"],
    "dnn-providers/integration-tests": ["hipdnn_integration_tests"],
    "dnn-providers/miopen-provider": ["miopenprovider"],
    "projects/clr": ["hip-clr", "ocltst"],
    "projects/composablekernel": ["composable_kernel"],
    "projects/cuid": ["rdc"],
    "projects/hip": ["hip-clr"],
    # TensileLite is vendored inside hipBLASLt rather than being its own
    # subtree, so rocm-libraries change detection reports the nested path
    # "projects/hipblaslt/tensilelite" (see rocm-libraries#11785). Without an
    # alias that string falls through to the `projects/` strip, yields the
    # non-existent graph key "hipblaslt/tensilelite", and selects no tests at
    # all. "tensilelite" is a synthetic level-3 node, so this also pulls in
    # hipblaslt/rocblas/hipblas transitively.
    "projects/hipblaslt/tensilelite": ["tensilelite"],
    "projects/hipother": ["hip-clr"],
    "projects/rocdbgapi": ["amd-dbgapi"],
    "projects/rocm-smi-lib": ["rocm_smi_lib"],
    "projects/rocprofiler": ["rocprofiler-sdk"],
}

_EXTERNAL_ONLY_NAMESPACES = ("shared/", "dnn-providers/", "emulation/")

_CI_TEST_SELECTOR_ALIASES = {
    # The cuDNN sample corpus is the only CI for hipDNN's cuDNN compatibility
    # layer, so every hipDNN change selects it alongside hipDNN's own tests.
    # hipdnn_install is a differently-named job, as in the group below.
    "hipdnn": ["hipdnn", "hipdnn-cudnn-samples", "hipdnn_install"],
    "hipdnn_integration_tests": ["hipdnn-integration-tests"],
    "hipdnn_samples": ["hipdnn-samples"],
    # Test-matrix jobs whose graph key has a different name. Selection emits an
    # explicit list, so without these the jobs are dropped silently;
    # test_every_test_job_is_selectable guards the set.
    "hipthreads": ["hipthreads", "hipthreads_examples"],
    "libhipcxx": ["libhipcxx", "libhipcxx_amdclang", "libhipcxx_hiprtc"],
    # Reachable from rocm-libraries (its jobs fetch `--libhipcxx --tests`, which
    # pulls the prim stack) while libhipcxx itself is owned by no monorepo and
    # drops. Without this the run selects a name no job answers to.
    "libhipcxx_tests": ["libhipcxx_amdclang", "libhipcxx_hiprtc"],
    "miopen": ["miopen", "miopen-dbsync"],
    "rocgdb": ["rocgdb-cpu", "rocgdb-gpu"],
    # The common GEMM suite is its own CI job. Aliasing here, rather than a
    # test_include on [component.tensilelite], selects it wherever the
    # tensilelite key lands in the result, not only when tensilelite itself
    # is the changed project.
    "tensilelite": ["tensilelite", "tensilelite-common"],
    # rocPRIM, hipCUB and rocThrust build as one subproject (hipccl) but still
    # run as three separate test jobs against the shared prim artifact.
    "hipccl": ["rocprim", "hipcub", "rocthrust"],
    "hipccl_tests": ["rocprim", "hipcub", "rocthrust"],
    # Non-graph token from the CLR input aliases; self-map keeps it emittable.
    "ocltst": ["ocltst"],
}


def _test_tools_file(name: str, therock_dir: Path | None) -> Path:
    """Resolve a committed file under test_tools/.

    Defaults to the copy committed next to this tool. A `--therock-dir` override
    points at that directory's test_tools/ copy instead, so callers can select
    against an alternate checkout.
    """
    if therock_dir is None:
        return _TEST_TOOLS_DIR / name
    return Path(therock_dir) / "test_tools" / name


def _consumer_graph_path(therock_dir: Path | None) -> Path:
    """Resolve the committed consumer graph path (test_tools/<graph>.json)."""
    return _test_tools_file(_CONSUMER_GRAPH_NAME, therock_dir)


def _load_consumer_graph(therock_dir: Path | None = None) -> dict:
    """Load the committed consumer graph JSON, plus synthetic subprojects.

    Read directly from test_tools/ — no configure, no source fetch. Freshness is
    enforced by the test_consumer_graph_drift.yml CI job.

    Synthetic subprojects declared in test_policies.toml's `[synthetic.<name>]`
    tables (see `_load_synthetic_subprojects`) are merged in here as ordinary
    nodes, so every caller of this function -- the BFS walk, the "unrecognized
    project" check, `validate_policies()`, `list_subprojects()` -- sees them
    exactly like any CMake-derived project, with no special-casing elsewhere in
    this module. The merge is additive (union of consumers) so it cannot
    silently drop a real edge if a synthetic name ever collides with one added
    to the real graph later.
    """
    graph_path = _consumer_graph_path(therock_dir)
    if not graph_path.exists():
        raise FileNotFoundError(
            f"Consumer graph not found at {graph_path}.\n"
            "It is a committed, generated artifact. If it is missing, regenerate "
            "it with a configure (`cmake -B build -GNinja -DTHEROCK_ENABLE_ALL=ON "
            "...`) and copy build/therock_consumer_graph.json to "
            "test_tools/therock_consumer_graph.json."
        )
    graph = json.loads(graph_path.read_text())

    for name, consumers in _load_synthetic_subprojects(therock_dir).items():
        node = graph.setdefault(name, {})
        existing = node.get("consumers", [])
        if not isinstance(existing, list):
            raise ValueError(
                f"{graph_path}: node '{name}' has non-list 'consumers' "
                f"({existing!r}); cannot merge synthetic edges into it."
            )
        node["consumers"] = existing + [c for c in consumers if c not in existing]

    return graph


def load_superrepo_map(therock_dir: Path | None = None) -> dict[str, list[str]]:
    """Derive { graph key -> external monorepo(s) } from the super-project CMake.

    Parsed on demand (no configure, no submodules, ~0.5s) so attribution cannot
    go stale against the CMake it describes. An empty list means no monorepo
    owns the key (third-party, separately submoduled such as amd-llvm/rocgdb);
    absent means nothing resolved (synthetic nodes such as tensilelite) and is
    *unknown*, not *unaffected*. Callers test membership, not truthiness.

    Requires the `cmake-parser` dependency (see requirements-test.txt); raises
    ImportError if it is missing rather than guessing at an attribution.
    """
    # Imported here, not at module scope: this is the only path that needs the
    # parser, so every other caller stays dependency-free.
    from _therock_utils.cmake_consumer_graph import RepositoryAnalyzer

    root = Path(therock_dir) if therock_dir is not None else _TEST_TOOLS_DIR.parent
    return RepositoryAnalyzer(root).analyze().build_superrepo_map()


def _test_policies_path(therock_dir: Path | None) -> Path:
    """Resolve the hand-maintained test-policy path (test_tools/<policies>.toml)."""
    return _test_tools_file(_TEST_POLICIES_NAME, therock_dir)


def _load_policies(therock_dir: Path | None = None) -> dict[str, dict]:
    """Return per-component policy overrides { subproject -> policy }.

    Reads test_tools/test_policies.toml. Each `[component.<name>]` table becomes a
    normalized, lowercased policy
    { "level": int, "test_include": [...], "test_exclude": [...] } (missing level
    -> 4, missing lists -> []). The file is committed and must be present; a
    missing file is an error. Schema: RFC0013-Consumer-Based-Test-Selection.md.
    """
    policies_path = _test_policies_path(therock_dir)
    if not policies_path.exists():
        raise FileNotFoundError(
            f"Test policy file not found at {policies_path}.\n"
            "It is a committed file expected to be present in every checkout."
        )

    raw = tomllib.loads(policies_path.read_text())
    components = raw.get("component", {})
    if not isinstance(components, dict):
        raise ValueError(
            "test_policies.toml: [component] must be a table of "
            "[component.<name>] entries, not "
            f"{type(components).__name__}"
        )

    policies: dict[str, dict] = {}
    for name, body in components.items():
        level = body.get("level", _DEFAULT_LEVEL)
        # Reject non-int levels (bool is an int subclass, so exclude it too).
        if not isinstance(level, int) or isinstance(level, bool):
            raise ValueError(
                f"test_policies.toml: component '{name}' has non-integer level "
                f"{level!r}; level must be an integer in [1, 5]"
            )
        policies[name.lower()] = {
            "level": level,
            "test_include": [c.lower() for c in body.get("test_include", [])],
            "test_exclude": [c.lower() for c in body.get("test_exclude", [])],
        }
    return policies


def _load_synthetic_subprojects(
    therock_dir: Path | None = None,
) -> dict[str, list[str]]:
    """Return { name: [consumers] } for `[synthetic.<name>]` tables.

    Synthetic subprojects have no CMake target (no consumer-graph node) but have
    real test couplings the graph cannot express -- e.g. TensileLite, a kernel
    generator + YAML corpus bundled inside hipblaslt (and a variant inside
    hipsparselt) with no build target of its own. Declaring one here promotes it
    into a normal graph node (merged in by `_load_consumer_graph`), so it
    participates in the same BFS walk as every CMake-derived project. `consumers`
    values are validated by `validate_policies()` against the merged graph, same
    as any other cross-reference in this file.
    """
    policies_path = _test_policies_path(therock_dir)
    if not policies_path.exists():
        raise FileNotFoundError(
            f"Test policy file not found at {policies_path}.\n"
            "It is a committed file expected to be present in every checkout."
        )
    raw = tomllib.loads(policies_path.read_text())
    synthetic = raw.get("synthetic", {})
    if not isinstance(synthetic, dict):
        raise ValueError(
            "test_policies.toml: [synthetic] must be a table of "
            "[synthetic.<name>] entries, not "
            f"{type(synthetic).__name__}"
        )
    result: dict[str, list[str]] = {}
    for name, body in synthetic.items():
        if not isinstance(body, dict):
            raise ValueError(
                f"test_policies.toml: [synthetic.{name}] must be a table, not "
                f"{type(body).__name__}"
            )
        consumers = body.get("consumers", [])
        if not isinstance(consumers, list) or not all(
            isinstance(c, str) for c in consumers
        ):
            raise ValueError(
                f"test_policies.toml: [synthetic.{name}] consumers must be a "
                f"list of strings, not {consumers!r}"
            )
        result[name.lower()] = [c.lower() for c in consumers]
    return result


def _level_for(policies: dict[str, dict], proj: str) -> int:
    """Return the walk level for a component, defaulting to level 4."""
    return policies.get(proj, {}).get("level", _DEFAULT_LEVEL)


def _walk_consumers(graph: dict, start: str, max_depth: int | None) -> set[str]:
    """BFS over `consumers` edges from `start`, bounded by `max_depth`.

    depth 0 = {start}; depth 1 = start + direct consumers; max_depth None =
    unbounded transitive closure. Always includes `start` itself (so max_depth 0
    yields {start} via the loop's depth guard). Build stage is never consulted.
    """
    seen = {start}
    queue: deque[tuple[str, int]] = deque([(start, 0)])
    while queue:
        node, depth = queue.popleft()
        if max_depth is not None and depth >= max_depth:
            continue
        for consumer in graph.get(node, {}).get("consumers", []):
            if consumer not in seen:
                seen.add(consumer)
                queue.append((consumer, depth + 1))
    return seen


def _apply_policies(
    result: set[str], changed: list[str], policies: dict[str, dict]
) -> set[str]:
    """Apply include (union) then exclude (subtract) for all changed projects.

    Include/exclude are keyed on the changed subproject. Excludes are applied in
    a second pass, after all includes, so exclude is order-independent: an
    exclude for one changed project is not silently undone by another changed
    project unioning the same consumer.
    """
    for proj in changed:
        result.update(policies.get(proj, {}).get("test_include", []))
    for proj in changed:
        result.difference_update(policies.get(proj, {}).get("test_exclude", []))
    return result


def get_subprojects_to_test(
    changed_subprojects: list[str],
    therock_dir: Path | None = None,
    level: int | None = None,
) -> set[str]:
    """Return the set of subproject names (lowercase) to test.

    For each changed subproject, walk its `consumers` edges by hop distance to
    the depth set by its policy level, union across changed subprojects, then
    apply test_include (union) and test_exclude (subtract, last).

    `level` overrides the per-component level for ALL changed subprojects (used
    for CLI/testing). When None, each component's level comes from its policy in
    test_policies.toml (default 4).

    When `therock_dir` is None the committed graph next to this tool is used, so
    selection works from a clean checkout with no build/ directory.

    Inputs and outputs are consumer-graph keys (the lowercased subproject names in
    therock_consumer_graph.json). This function only lowercases; the CLI handles
    the external-repo subtree identifiers it receives from GitHub Actions by
    stripping a leading `projects/` and mapping known non-project subtree paths
    to graph keys. Callers holding other identifiers must map them to graph keys
    first — notably, subtree paths like `projects/clr` (-> `hip-clr`). The CLI
    output path translates graph keys that have different CI test selector names.
    """
    graph = _load_consumer_graph(therock_dir)
    policies = _load_policies(therock_dir)

    changed_lower = [p.lower() for p in changed_subprojects]

    # Warn on unrecognized projects (typo guard). `known` includes synthetic
    # subprojects (merged into the graph) and selector tokens like ocltst.
    known = set(graph.keys()) | set(_CI_TEST_SELECTOR_ALIASES)
    unknown = [p for p in changed_lower if p not in known]
    if unknown:
        print(
            f"Warning: unrecognized project(s) {unknown}; "
            "no tests will be selected for them",
            file=sys.stderr,
        )

    result: set[str] = set()
    for proj in changed_lower:
        proj_level = level if level is not None else _level_for(policies, proj)
        max_depth = _LEVEL_TO_DEPTH.get(proj_level, _LEVEL_TO_DEPTH[_DEFAULT_LEVEL])
        result |= _walk_consumers(graph, proj, max_depth)

    return _apply_policies(result, changed_lower, policies)


def get_superrepo_subprojects_to_test(
    superrepos: list[str],
    therock_dir: Path | None = None,
    superrepo_map: dict[str, list[str]] | None = None,
) -> set[str]:
    """Return the graph keys to test for a bump of whole monorepo(s).

    Such a bump carries no project-level detail, so start from everything and
    drop only what the graph proves it cannot reach: a key goes only if it is
    attributed solely to monorepos that were *not* bumped, and no consumer edge
    reaches it. A key no monorepo owns is attributed too, so it can also drop;
    only keys the map could not resolve stay unconditionally.

    The asymmetry CI wants therefore comes from the graph, not a hardcoded rule:
    nothing in rocm-systems consumes rocm-libraries (an invariant asserted by
    build_tools/tests/cmake_consumer_graph_test.py), so a rocm-libraries bump
    drops all of rocm-systems while a rocm-systems bump drops nothing.

    `superrepo_map` defaults to a live parse of `therock_dir`.
    """
    graph = _load_consumer_graph(therock_dir)
    if superrepo_map is None:
        superrepo_map = load_superrepo_map(therock_dir)
    bumped = set(superrepos)

    # Intersection, not containment: a key straddling both monorepos is owned by
    # a bump of either, so it is walked from and never dropped.
    own = [
        k for k, repos in superrepo_map.items() if bumped & set(repos) and k in graph
    ]
    # Unbounded, so this covers every per-component walk level a policy could set.
    reachable = set().union(*(_walk_consumers(graph, k, None) for k in own), set())
    # Membership, not truthiness: an empty list is droppable, absent is not.
    selected = {key for key in graph if key in reachable or key not in superrepo_map}

    # Policies encode couplings the graph cannot prove, so a whole-repo bump owes
    # at least the union of what its own components would have included. Excludes
    # are keyed on a single changed project and would narrow unsoundly here, so
    # only includes apply.
    policies = _load_policies(therock_dir)
    for key in own:
        selected.update(policies.get(key, {}).get("test_include", []))
    return selected


def explain_component(component: str, therock_dir: Path | None = None) -> str:
    """Return a human-readable derivation of one component's test selection.

    Shows, for `component`, the fully resolved selection and how it was reached:
    the effective policy `level` and resulting walk depth, the graph-walk (BFS)
    result at that depth, the `test_include` values unioned in (marking any that
    are test-only, i.e. not graph keys), the `test_exclude` values subtracted,
    and the final selection set. Output is sorted/deterministic.

    The final set is computed by calling the real selection function
    (`get_subprojects_to_test`) so `--explain` can never drift from what selection
    actually computes. The graph-walk line is shown separately for insight into
    how that final set was reached, and the CI selector line shows the final
    names emitted to GitHub Actions after output-only selector translation.
    """
    graph = _load_consumer_graph(therock_dir)
    policies = _load_policies(therock_dir)

    comp = component.lower()
    known = set(graph.keys())

    level = _level_for(policies, comp)
    max_depth = _LEVEL_TO_DEPTH.get(level, _LEVEL_TO_DEPTH[_DEFAULT_LEVEL])
    depth_label, depth_desc = _DEPTH_DESCRIPTION[max_depth]

    include = policies.get(comp, {}).get("test_include", [])
    exclude = policies.get(comp, {}).get("test_exclude", [])

    walk = _walk_consumers(graph, comp, max_depth)
    # Call the real selection so the final set cannot drift from CI.
    final = get_subprojects_to_test([comp], therock_dir)

    lines: list[str] = []
    lines.append(f"Explain: {comp}")
    if comp not in known:
        lines.append(
            f"\tWARNING: '{comp}' is not a consumer-graph key; walk is self-only."
        )
    lines.append(f"\tlevel:\t{level} (walk depth {depth_label}: {depth_desc})")
    lines.append("\tgraph walk:\t" + ", ".join(sorted(walk)))
    if include:
        marked = [f"{v} (test-only)" if v not in known else v for v in sorted(include)]
        lines.append("\ttest_include:\t" + ", ".join(marked))
    else:
        lines.append("\ttest_include:\t(none)")
    if exclude:
        lines.append("\ttest_exclude:\t" + ", ".join(sorted(exclude)))
    else:
        lines.append("\ttest_exclude:\t(none)")
    ci_selectors = _to_ci_test_selectors(final)
    lines.append("\tfinal:\t" + ", ".join(sorted(final)))
    if ci_selectors != final:
        lines.append("\tci selectors:\t" + ", ".join(sorted(ci_selectors)))
    return "\n".join(lines)


def validate_policies(therock_dir: Path | None = None) -> tuple[bool, list[str]]:
    """Validate test_policies.toml against the committed consumer graph.

    Referential-integrity check (RFC0013 "CI integration"): needs only the two
    committed files, no configure/fetch. Returns (ok, messages).

    FAILS (ok is False) if:
      * any `[component.<name>]` KEY is not a consumer-graph key — a stale /
        renamed / removed component that could never fire the selection. Each
        offending key is listed. (`graph_keys` includes synthetic subprojects,
        since `_load_consumer_graph` merges them in, so `[component.tensilelite]`
        validates like any real component.)
      * any `level` is not an implemented level (a key of `_LEVEL_TO_DEPTH`).
        The range is derived from the engine, so validation can never bless a
        level the walk would silently coerce to the default.
      * any `[synthetic.<name>]`'s `consumers` value is not itself a
        consumer-graph key (real or another synthetic name) — almost always a
        typo, since a synthetic edge to a nonexistent project silently walks
        nowhere.

    Does NOT fail on `test_include` / `test_exclude` VALUES absent from the graph:
    those are legitimately test-only targets (ctest suites / tool targets like
    rocgdb-cpu, hipinfo) the graph cannot express. Such values are collected into
    an informational note only (never a failure).
    """
    graph = _load_consumer_graph(therock_dir)
    policies = _load_policies(therock_dir)
    synthetic = _load_synthetic_subprojects(therock_dir)
    graph_keys = set(graph.keys())

    errors: list[str] = []
    stale_keys = sorted(k for k in policies if k not in graph_keys)
    for key in stale_keys:
        errors.append(
            f"stale component key '{key}': not a consumer-graph key "
            "(renamed/removed component? it can never trigger selection)"
        )

    for name, consumers in sorted(synthetic.items()):
        for consumer in consumers:
            if consumer not in graph_keys:
                errors.append(
                    f"synthetic subproject '{name}': consumer '{consumer}' is not "
                    "a consumer-graph key (real or synthetic) -- typo?"
                )

    valid_levels = sorted(_LEVEL_TO_DEPTH)
    lo, hi = valid_levels[0], valid_levels[-1]
    bad_levels: list[str] = []
    test_only_values: set[str] = set()
    for name, body in sorted(policies.items()):
        level = body.get("level", _DEFAULT_LEVEL)
        if level not in _LEVEL_TO_DEPTH:
            bad_levels.append(
                f"component '{name}': level {level} is outside [{lo}, {hi}]"
            )
        for value in body.get("test_include", []) + body.get("test_exclude", []):
            if value not in graph_keys:
                test_only_values.add(value)
    errors.extend(bad_levels)

    messages: list[str] = []
    if errors:
        messages.append("::error::test_policies.toml validation failed:")
        messages.extend(f"  - {e}" for e in errors)
        return False, messages

    note = ""
    if test_only_values:
        note = (
            f"; {len(test_only_values)} test-only value(s) noted (not graph keys): "
            + ", ".join(sorted(test_only_values))
        )
    synthetic_note = ""
    if synthetic:
        synthetic_note = (
            f"; {len(synthetic)} synthetic subproject(s) merged in: "
            + ", ".join(sorted(synthetic))
        )
    messages.append(
        f"OK: {len(policies)} component key(s) validated against "
        f"{len(graph_keys)} graph node(s){note}{synthetic_note}"
    )
    return True, messages


def list_subprojects(therock_dir: Path | None = None, show_deps: bool = False):
    """List all subprojects known to the consumer graph.

    When `therock_dir` is None the committed graph next to this tool is read, so
    this works from a clean checkout with no build/ directory (finding #8).
    """
    graph = _load_consumer_graph(therock_dir)

    if show_deps:
        return {
            name: (entry["consumers"] if entry.get("consumers") else "empty")
            for name, entry in sorted(graph.items())
        }
    return sorted(graph.keys())


def _normalize_changed_project(project: str) -> list[str]:
    """Normalize CI subtree identifiers to consumer-graph keys for the CLI."""
    project_lower = project.lower()
    if project_lower in _EXTERNAL_SUBTREE_ALIASES:
        return _EXTERNAL_SUBTREE_ALIASES[project_lower]
    if project_lower.startswith(_EXTERNAL_ONLY_NAMESPACES):
        raise ValueError(
            f"'{project}' has no entry in _EXTERNAL_SUBTREE_ALIASES. Add one "
            "before merging; this namespace has no valid self-select fallback."
        )
    return [project_lower.removeprefix("projects/")]


def _to_ci_test_selectors(projects: set[str]) -> set[str]:
    """Translate graph keys to CI test-matrix selector names for CLI output."""
    result: set[str] = set()
    for project in projects:
        result.update(_CI_TEST_SELECTOR_ALIASES.get(project, [project]))
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Compute subproject test dependencies from the consumer graph"
    )
    parser.add_argument(
        "--therock-dir",
        type=str,
        default=None,
        help="TheRock directory. When omitted, the committed consumer graph next "
        "to this tool (test_tools/therock_consumer_graph.json) is used, so this "
        "works from a clean checkout with no build/ directory.",
    )
    parser.add_argument(
        "--changed-projects",
        type=str,
        nargs="*",
        metavar="PROJECT",
        help="Project(s) that changed. Accepts space- or comma-separated list. "
        "Supports graph keys, 'projects/<name>', and known external subtree "
        "paths such as 'shared/rocroller'. A list of bare monorepo names "
        "('rocm-libraries') instead means a whole-superrepo bump.",
    )
    parser.add_argument(
        "--level",
        type=int,
        choices=sorted(_LEVEL_TO_DEPTH),
        help="Override the walk level for all changed projects (default: each "
        "component's policy level, or 4). 5=self, 4=direct, 3=transitive.",
    )
    parser.add_argument(
        "--explain",
        type=str,
        metavar="COMPONENT",
        help="Print the fully resolved test selection for COMPONENT and how it "
        "was derived (level, graph walk, includes/excludes, final set), using "
        "the same resolution code path as real selection.",
    )
    parser.add_argument(
        "--validate-policies",
        action="store_true",
        help="Validate test_policies.toml against the committed consumer graph "
        "(each component key must be a graph key; levels must be in [1, 5]). "
        "Needs only the committed files; exits non-zero on any violation.",
    )
    parser.add_argument(
        "--list-subprojects", action="store_true", help="List all known subprojects"
    )
    parser.add_argument(
        "--show-deps",
        action="store_true",
        help="With --list-subprojects, show consumers (or 'empty' if none)",
    )
    parser.add_argument(
        "--format",
        choices=["json", "list"],
        default="json",
        help="Output format: json (default) or list (newline-separated)",
    )
    parser.add_argument(
        "--gha-output",
        action="store_true",
        help="Write projects_to_test to GITHUB_OUTPUT",
    )

    args = parser.parse_args()
    therock_dir = Path(args.therock_dir).resolve() if args.therock_dir else None

    if args.validate_policies:
        ok, messages = validate_policies(therock_dir)
        if not ok:
            raise SystemExit("\n".join(messages))
        for line in messages:
            print(line)
        return

    if args.explain:
        print(explain_component(args.explain, therock_dir))
        return

    if args.list_subprojects:
        result = list_subprojects(therock_dir, show_deps=args.show_deps)
        print(json.dumps(result, indent=2))
        return

    # Parse and normalize changed_projects
    changed = args.changed_projects
    if changed:
        flattened = []
        for item in changed:
            flattened.extend(p.strip() for p in item.split(",") if p.strip())
        changed = flattened

    changed = [p.lower() for p in changed or []]

    # A bare monorepo name means "this whole monorepo was bumped".
    superrepos = [p for p in changed if p in EXTERNAL_MONOREPO_ROOTS]
    if superrepos and len(superrepos) != len(changed):
        # The two kinds of token select by different mechanisms and cannot be
        # combined; silently walking the monorepo name would contribute nothing.
        raise SystemExit(
            f"--changed-projects mixes monorepo names {sorted(superrepos)} with "
            f"project paths {sorted(set(changed) - set(superrepos))}; pass one kind"
        )

    result: set[str] | None = None
    if superrepos:
        # A submodule bump, or an external-repo run that reported no projects.
        superrepo_map = load_superrepo_map(therock_dir)
        result = get_superrepo_subprojects_to_test(
            superrepos, therock_dir, superrepo_map
        )
        # Keys no monorepo owns carry no test jobs, so dropping them does not
        # narrow the run and the selection is still unscoped. "*" also tells
        # fetch_test_configurations.py no scope was computed, which is what lets
        # a `test:` label be the whole selection rather than widen it.
        monorepo_owned = {
            key for key in _load_consumer_graph(therock_dir) if superrepo_map.get(key)
        }
        if result >= monorepo_owned:
            # Nothing was dropped, so keep "*" rather than an explicit list an
            # alias gap could silently shorten.
            result = None
    elif changed:
        normalized = []
        for project in changed:
            try:
                normalized.extend(_normalize_changed_project(project))
            except ValueError as e:
                raise SystemExit(str(e)) from e

        # ci:no-downstream-test PR label overrides walk level to 5 (self only),
        # so only the changed projects are tested without walking their downstream
        # consumers.  The label takes precedence over any --level CLI arg.
        level = args.level
        if "ci:no-downstream-test" in gha_get_pr_labels():
            level = 5
            print(
                "ci:no-downstream-test label detected, using level 5 (self only)",
                file=sys.stderr,
            )

        result = get_subprojects_to_test(normalized, therock_dir, level=level)

    # Nothing to scope by → all tests.
    if result is None:
        if args.gha_output:
            gha_set_output({"projects_to_test": "*"})
        else:
            print("*")
        return

    ci_test_selectors = _to_ci_test_selectors(result)
    projects_to_test = ",".join(sorted(ci_test_selectors))

    if args.gha_output:
        gha_set_output({"projects_to_test": projects_to_test})
    elif args.format == "json":
        print(json.dumps(sorted(ci_test_selectors)))
    else:
        for item in sorted(ci_test_selectors):
            print(item)


if __name__ == "__main__":
    main()
