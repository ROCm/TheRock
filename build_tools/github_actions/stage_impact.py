# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Stage-impact analysis for TheRock CI/CD pipeline.

This module takes a set of changed repository paths (or submodule roots) and
uses BUILD_TOPOLOGY metadata to determine which build stages are impacted.

It is intentionally conservative:
- Changes to build tooling, workflow files, or the topology file itself force
  a full CI fallback.
- Otherwise, changed paths are mapped to top-level submodule names, then to
  source sets, artifact groups, and build stages.

Granular Artifact Analysis:
For monorepo submodules like rocm-libraries, this module also supports
artifact-level impact analysis. When enabled, it can identify specific
artifacts (e.g., "blas", "fft") that are impacted by changes, allowing
unaffected artifacts within the same stage to be reused from a baseline run.

Two scopes, for two kinds of caller:
- stages_affected_by_subprojects() reports what a change *invalidates*, for a
  caller with a baseline deciding which stages it may still copy.
- stages_required_for_subprojects() reports what a change *obliges you to
  build*, for a caller choosing which stages to run at all. It includes the
  consumers of the change, which the invalidation scope deliberately omits.

"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from _therock_utils.build_topology import BuildTopology, SourceSet, get_topology


@dataclass(frozen=True)
class StageImpactRuleSet:
    """Rules that determine when to fall back to full CI.

    These rules are intentionally conservative. Any matching input should cause
    the analyzer to stop short of partial reuse unless a future caller explicitly
    opts into a broader policy.
    """

    full_ci_prefixes: Tuple[str, ...] = (
        ".github/",
        "build_tools/",
        "docs/",
        "scripts/",
    )
    full_ci_exact_paths: Tuple[str, ...] = (
        "BUILD_TOPOLOGY.toml",
        "CMakeLists.txt",
    )


@dataclass(frozen=True)
class StageImpactResult:
    """Result of stage-impact analysis.

    Fields:
        changed_inputs: Normalized changed paths or submodule names.
        matched_source_sets: Source sets matched from the changed inputs.
        impacted_artifact_groups: Artifact groups directly impacted.
        rebuild_stages: Stages that must rebuild.
        copy_stages: Stages that can be reused/copied.
        full_rebuild_required: Whether conservative fallback was triggered.
        reasons: Why full CI or a broader rebuild was selected.
        unmatched_inputs: Inputs that could not be mapped to a source set.
        impacted_artifacts: Specific artifacts that are impacted (granular analysis).
        reusable_artifacts: Artifacts that can be reused from baseline (granular analysis).
        artifact_level_analysis: True if granular artifact analysis was performed.
    """

    changed_inputs: Tuple[str, ...]
    matched_source_sets: Tuple[str, ...]
    impacted_artifact_groups: Tuple[str, ...]
    rebuild_stages: Tuple[str, ...]
    copy_stages: Tuple[str, ...]
    full_rebuild_required: bool
    reasons: Tuple[str, ...] = ()
    unmatched_inputs: Tuple[str, ...] = ()
    # Granular artifact-level analysis fields
    impacted_artifacts: Tuple[str, ...] = ()
    reusable_artifacts: Tuple[str, ...] = ()
    artifact_level_analysis: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "changed_inputs": self.changed_inputs,
            "matched_source_sets": self.matched_source_sets,
            "impacted_artifact_groups": self.impacted_artifact_groups,
            "rebuild_stages": self.rebuild_stages,
            "copy_stages": self.copy_stages,
            "full_rebuild_required": self.full_rebuild_required,
            "reasons": self.reasons,
            "unmatched_inputs": self.unmatched_inputs,
            "impacted_artifacts": self.impacted_artifacts,
            "reusable_artifacts": self.reusable_artifacts,
            "artifact_level_analysis": self.artifact_level_analysis,
        }


class StageImpactAnalyzer:
    """Analyze changed inputs and compute impacted build stages."""

    def __init__(
        self, topology: BuildTopology, rules: Optional[StageImpactRuleSet] = None
    ):
        self.topology = topology
        self.rules = rules or StageImpactRuleSet()

    def analyze(
        self, changed_inputs: Sequence[str], platform: Optional[str] = None
    ) -> StageImpactResult:
        """Analyze a set of changed paths or submodule roots.

        Args:
            changed_inputs: Repository-relative paths or submodule root names.
            platform: Optional platform filter (e.g. "linux", "windows").

        Returns:
            A deterministic summary of impacted source sets and build stages.
        """
        normalized_inputs = tuple(
            self._normalize_input(item)
            for item in changed_inputs
            if item and item.strip()
        )

        reasons: List[str] = []
        unmatched_inputs: List[str] = []
        full_rebuild_required = False

        for item in normalized_inputs:
            if self._requires_full_ci(item):
                full_rebuild_required = True
                reasons.append(f"'{item}' matches a conservative full-CI trigger")
                continue

        matched_source_sets = self._resolve_source_sets(
            normalized_inputs, platform=platform, unmatched_inputs=unmatched_inputs
        )

        if not matched_source_sets and not full_rebuild_required:
            full_rebuild_required = True
            reasons.append("No changed input could be mapped to a known source set")

        impacted_artifact_groups = self._resolve_artifact_groups(matched_source_sets)
        impacted_stages = self._resolve_stages(impacted_artifact_groups)

        # Conservative downstream expansion: if a stage is impacted, any stage
        # that consumes its produced artifact groups is also impacted.
        impacted_stages = self._expand_downstream_stages(impacted_stages)

        # If we cannot confidently narrow scope, prefer full CI.
        if full_rebuild_required:
            rebuild_stages = tuple(self.topology.build_stages.keys())
            copy_stages: Tuple[str, ...] = ()
        else:
            rebuild_set = set(impacted_stages)
            rebuild_stages = tuple(sorted(rebuild_set))
            copy_stages = tuple(
                stage_name
                for stage_name in sorted(self.topology.build_stages.keys())
                if stage_name not in rebuild_set
            )

        # Granular artifact-level analysis for monorepo submodules
        impacted_artifacts: Tuple[str, ...] = ()
        reusable_artifacts: Tuple[str, ...] = ()
        artifact_level_analysis = False

        if not full_rebuild_required and self._can_do_artifact_analysis(
            normalized_inputs, matched_source_sets
        ):
            impacted_set, conservative = self._resolve_impacted_artifacts(
                normalized_inputs
            )
            if not conservative and impacted_set:
                # Get all artifacts in the impacted stages
                stage_artifacts = self._get_stage_artifacts(impacted_stages)
                reusable_set = stage_artifacts - impacted_set
                impacted_artifacts = tuple(sorted(impacted_set))
                reusable_artifacts = tuple(sorted(reusable_set))
                artifact_level_analysis = True

        return StageImpactResult(
            changed_inputs=normalized_inputs,
            matched_source_sets=tuple(sorted(matched_source_sets)),
            impacted_artifact_groups=tuple(sorted(impacted_artifact_groups)),
            rebuild_stages=rebuild_stages,
            copy_stages=copy_stages,
            full_rebuild_required=full_rebuild_required,
            reasons=tuple(reasons),
            unmatched_inputs=tuple(sorted(set(unmatched_inputs))),
            impacted_artifacts=impacted_artifacts,
            reusable_artifacts=reusable_artifacts,
            artifact_level_analysis=artifact_level_analysis,
        )

    def _normalize_input(self, item: str) -> str:
        return item.strip().lstrip("./")

    def _requires_full_ci(self, item: str) -> bool:
        if item in self.rules.full_ci_exact_paths:
            return True

        return any(
            item == prefix.rstrip("/") or item.startswith(prefix)
            for prefix in self.rules.full_ci_prefixes
        )

    def _resolve_source_sets(
        self,
        changed_inputs: Sequence[str],
        platform: Optional[str],
        unmatched_inputs: List[str],
    ) -> Set[str]:
        matched_source_sets: Set[str] = set()

        for item in changed_inputs:
            if self._requires_full_ci(item):
                continue

            source_set = self._resolve_source_set(item, platform=platform)
            if source_set is None:
                unmatched_inputs.append(item)
                continue
            matched_source_sets.add(source_set.name)

        return matched_source_sets

    def _resolve_source_set(
        self, item: str, platform: Optional[str]
    ) -> Optional[SourceSet]:
        """Resolve a changed input to a source set.

        We support two forms:
        - explicit submodule root names (e.g. "rocm-libraries")
        - paths inside a submodule checkout (e.g. "rocm-libraries/projects/rocPRIM/foo.cpp")
        """
        # First try the whole item as a submodule root.
        source_set = self.topology.get_source_set_for_submodule(item, platform=platform)
        if source_set is not None:
            return source_set

        source_set = self.topology.get_source_set_for_path(item, platform=platform)
        if source_set is not None:
            return source_set

        # Then try each path component as a possible submodule root.
        for part in PurePosixPath(item).parts:
            source_set = self.topology.get_source_set_for_submodule(
                part,
                platform=platform,
            )
            if source_set is not None:
                return source_set

        return None

    def _resolve_artifact_groups(self, source_set_names: Set[str]) -> Set[str]:
        source_set_to_groups = self.topology.get_source_set_to_artifact_groups()
        groups: Set[str] = set()
        for source_set_name in source_set_names:
            groups.update(source_set_to_groups.get(source_set_name, []))
        return groups

    def _resolve_stages(self, artifact_groups: Set[str]) -> Set[str]:
        stages_by_group = self.topology.get_artifact_group_to_build_stages()
        impacted_stages: Set[str] = set()

        # Direct impact: any stage that builds a touched artifact group.
        for group_name in artifact_groups:
            impacted_stages.update(stages_by_group.get(group_name, []))

        return impacted_stages

    def _expand_downstream_stages(self, initial_stages: Set[str]) -> Set[str]:
        """Expand impacted stages through stage-level artifact dependencies.

        If a stage produces artifacts consumed by another stage, the consumer is
        conservatively considered impacted too.
        """
        if not initial_stages:
            return set()

        produced_by_stage = {
            stage_name: self.topology.get_produced_artifacts(stage_name)
            for stage_name in self.topology.build_stages
        }

        # Map artifact -> consumer stages.
        artifact_to_consumer_stages: Dict[str, Set[str]] = {}
        for stage_name in self.topology.build_stages:
            stage = self.topology.build_stages[stage_name]
            for group_name in stage.artifact_groups:
                for artifact in self.topology.get_artifacts_in_group(group_name):
                    for dep_name in artifact.artifact_deps:
                        artifact_to_consumer_stages.setdefault(dep_name, set()).add(
                            stage_name
                        )

        expanded = set(initial_stages)
        worklist = list(initial_stages)

        while worklist:
            stage_name = worklist.pop()
            for artifact_name in produced_by_stage.get(stage_name, set()):
                for consumer_stage in artifact_to_consumer_stages.get(
                    artifact_name, set()
                ):
                    if consumer_stage not in expanded:
                        expanded.add(consumer_stage)
                        worklist.append(consumer_stage)

        return expanded

    def _can_do_artifact_analysis(
        self, normalized_inputs: Sequence[str], matched_source_sets: Set[str]
    ) -> bool:
        """Check if granular artifact-level analysis is possible.

        Granular analysis is supported for source sets that have artifacts
        with source_paths mappings defined in BUILD_TOPOLOGY.toml.
        """
        # Get source sets that support granular analysis
        granular_source_sets = set(self.topology.get_source_sets_with_source_paths())

        # Check if any matched source set supports granular analysis
        if not matched_source_sets.intersection(granular_source_sets):
            return False

        # Check if any inputs are in source sets with source_paths
        for source_set in granular_source_sets:
            if any(
                item.startswith(f"{source_set}/") or item == source_set
                for item in normalized_inputs
            ):
                return True

        return False

    def _resolve_impacted_artifacts(
        self, normalized_inputs: Sequence[str]
    ) -> Tuple[Set[str], bool]:
        """Map changed paths to specific artifacts.

        Returns (impacted_artifacts, is_conservative) where is_conservative
        is True if any path triggered a fallback to rebuilding all artifacts.
        """
        impacted: Set[str] = set()
        is_conservative = False

        # Get source sets that support granular analysis
        granular_source_sets = set(self.topology.get_source_sets_with_source_paths())

        for path in normalized_inputs:
            submodule, subpath = self.topology.parse_changed_path(path)
            if submodule is None or submodule not in granular_source_sets:
                continue

            # get_artifacts_for_path handles both project and shared paths:
            # - For project paths, returns the single artifact that owns the path
            # - For shared paths, returns all artifacts that declare this shared_dep
            artifacts = self.topology.get_artifacts_for_path(subpath)
            if artifacts:
                impacted.update(artifacts)
            else:
                # Path affects all artifacts in this source set
                is_conservative = True
                impacted.update(
                    self.topology.get_all_artifacts_for_source_set(submodule)
                )

        return (impacted, is_conservative)

    def _get_stage_artifacts(self, stage_names: Set[str]) -> Set[str]:
        """Get all artifacts produced by a set of stages."""
        artifacts: Set[str] = set()
        for stage_name in stage_names:
            stage = self.topology.build_stages.get(stage_name)
            if stage is None:
                continue
            for group_name in stage.artifact_groups:
                for artifact in self.topology.get_artifacts_in_group(group_name):
                    artifacts.add(artifact.name)
        return artifacts


def analyze_stage_impact(
    changed_inputs: Sequence[str],
    topology: Optional[BuildTopology] = None,
    platform: Optional[str] = None,
    rules: Optional[StageImpactRuleSet] = None,
) -> StageImpactResult:
    """Convenience helper for one-shot stage-impact analysis."""
    if topology is None:
        topology = get_topology()

    analyzer = StageImpactAnalyzer(topology=topology, rules=rules)
    return analyzer.analyze(changed_inputs=changed_inputs, platform=platform)


def analyze_artifact_impact_from_projects(
    changed_projects: Sequence[str],
    topology: Optional[BuildTopology] = None,
) -> Tuple[List[str], List[str]]:
    """Compute rebuild/reusable artifacts from external repo changed_projects.

    Maps project paths (e.g., "projects/rocprim") to artifact names (e.g., "prim")
    using BUILD_TOPOLOGY.toml source_paths mappings. This enables granular CI
    artifact reuse: when only specific source paths change in an external repo,
    only affected artifacts rebuild while others reuse baseline artifacts.

    Args:
        changed_projects: List of changed project paths from external repo
            (e.g., ["projects/rocprim", "projects/hipcub"]).
        topology: BuildTopology instance (loaded from BUILD_TOPOLOGY.toml if None).

    Returns:
        (rebuild_artifacts, reusable_artifacts) tuple of sorted artifact name lists.
    """
    if topology is None:
        topology = get_topology()

    # Collect artifacts with source_paths mappings (derived from topology)
    granular_source_sets = set(topology.get_source_sets_with_source_paths())
    all_stage_artifacts: Set[str] = set()
    for stage in topology.get_build_stages():
        for group_name in stage.artifact_groups:
            group = topology.artifact_groups.get(group_name)
            if group and set(group.source_sets) & granular_source_sets:
                for artifact in topology.get_artifacts_in_group(group_name):
                    if artifact.source_paths:
                        all_stage_artifacts.add(artifact.name)

    # Map changed projects to artifacts
    rebuild_artifacts: Set[str] = set()
    alias_map = topology.get_alias_to_artifact_map()
    for project in changed_projects:
        normalized = project.split("/")[-1].lower()
        if normalized in alias_map:
            rebuild_artifacts.add(alias_map[normalized])

    # Artifacts not in rebuild set are reusable
    reusable_artifacts = all_stage_artifacts - rebuild_artifacts

    return sorted(rebuild_artifacts), sorted(reusable_artifacts)


def stages_affected_by_subprojects(
    changed_projects: Sequence[str],
    topology: Optional[BuildTopology] = None,
) -> Set[str]:
    """Build stages that compile the artifacts the given subprojects produce.

    Producing stages only, not their dependency closure: a changed subproject
    invalidates the stage that compiles it, while the stages it builds on top
    of are unaffected. "projects/rpp" resolves to the rpp artifact and so to
    cv-libs; it does not drag in compiler-runtime.

    Subprojects that produce no artifact resolve to nothing, so a caller must
    treat an empty result as "no stage is known to be invalidated" rather than
    "no stage is invalidated".
    """
    if topology is None:
        topology = get_topology()

    rebuild_artifacts, _ = analyze_artifact_impact_from_projects(
        changed_projects, topology
    )
    return {
        stage
        for stage in (
            topology.get_stage_for_artifact(artifact) for artifact in rebuild_artifacts
        )
        if stage
    }


# ---------------------------------------------------------------------------
# Forward scope: which stages a change obliges a caller to build
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubprojectBuildScope:
    """The stages a change to a set of subprojects obliges a caller to build.

    Fields:
        stages: Stages to build. Empty only when nothing resolved.
        artifacts: Artifacts in scope -- the changed ones and their consumers.
        unresolved: Project names that mapped to no artifact. A caller that
            cannot afford to under-build should treat a non-empty value as
            "scope unknown" and build everything, because the stages field
            describes only the projects that did resolve.
    """

    stages: FrozenSet[str]
    artifacts: FrozenSet[str]
    unresolved: Tuple[str, ...]


def artifacts_consuming(
    artifact_names: Sequence[str],
    topology: Optional[BuildTopology] = None,
) -> Set[str]:
    """Artifacts that transitively consume the given ones, including them.

    The reverse of ``artifact_deps``. Where the dependency direction answers
    "what must exist before I can build this", this answers "what might break
    if I change this" -- the two halves of a change's blast radius.
    """
    if topology is None:
        topology = get_topology()

    consumers: Dict[str, Set[str]] = {}
    for name, artifact in topology.artifacts.items():
        for dependency in artifact.artifact_deps:
            consumers.setdefault(dependency, set()).add(name)

    reached: Set[str] = set(artifact_names)
    pending: List[str] = list(reached)
    while pending:
        for consumer in consumers.get(pending.pop(), ()):
            if consumer not in reached:
                reached.add(consumer)
                pending.append(consumer)
    return reached


def stages_required_for_subprojects(
    changed_projects: Sequence[str],
    topology: Optional[BuildTopology] = None,
) -> SubprojectBuildScope:
    """Stages a caller must build to validate a change to these subprojects.

    The companion to stages_affected_by_subprojects(), answering the question a
    caller without a baseline has to ask. That function reports the stages a
    change *invalidates*, which is what you need in order to decide what not to
    copy from a baseline run. A caller choosing which stages to run outright has
    no copy to suppress; it must build the changed subproject, everything that
    consumes it, and everything all of those are built on top of. Reporting only
    the producing stage would skip every consumer, so a change to a widely
    depended-on artifact would build and test none of what it could break.

    Composed from both directions of the artifact graph: consumers via
    artifacts_consuming(), then dependencies via
    BuildTopology.get_stages_for_artifacts(). The result is an allowlist, so
    over-inclusion costs build time while under-inclusion costs coverage, and
    get_stages_for_artifacts() resolves dependencies per stage rather than per
    artifact, which errs toward the former.
    """
    if topology is None:
        topology = get_topology()

    alias_map = topology.get_alias_to_artifact_map()
    seeds: Set[str] = set()
    unresolved: List[str] = []
    for project in changed_projects:
        normalized = project.split("/")[-1].lower()
        artifact = alias_map.get(normalized)
        if artifact:
            seeds.add(artifact)
        else:
            unresolved.append(project)

    if not seeds:
        return SubprojectBuildScope(
            stages=frozenset(),
            artifacts=frozenset(),
            unresolved=tuple(unresolved),
        )

    in_scope = artifacts_consuming(sorted(seeds), topology)
    return SubprojectBuildScope(
        stages=frozenset(topology.get_stages_for_artifacts(sorted(in_scope))),
        artifacts=frozenset(in_scope),
        unresolved=tuple(unresolved),
    )


def subprojects_enabled_on_platform(
    changed_projects: Sequence[str],
    platform: str,
    topology: Optional[BuildTopology] = None,
) -> bool:
    """Whether any of these subprojects builds on the given platform.

    False means a caller can skip that platform's build entirely. Unresolvable
    projects return True: an unknown project is not evidence that a platform is
    unnecessary, and skipping a platform is not a decision to make on a guess.
    """
    if topology is None:
        topology = get_topology()

    alias_map = topology.get_alias_to_artifact_map()
    for project in changed_projects:
        artifact_name = alias_map.get(project.split("/")[-1].lower())
        if artifact_name is None:
            return True
        artifact = topology.artifacts.get(artifact_name)
        if artifact is None or not topology.is_artifact_disabled_on_platform(
            artifact, platform
        ):
            return True
    return False
