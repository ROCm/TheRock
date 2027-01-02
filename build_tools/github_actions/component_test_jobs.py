# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Component-owned CI test-job manifests (`ci_jobs.toml`).

A component in a submodule (e.g. `rocm-libraries`) can split its single
TheRock test job into per-subsystem jobs by committing a `ci_jobs.toml`
manifest and pointing its `test_matrix` entry in `fetch_test_configurations.py`
at it via `jobs_manifest = {"submodule": ..., "path": ...}`.

At matrix-configuration time, `load_manifest()` fetches the manifest at the
exact submodule commit recorded in the build's `therock_manifest.json` so
config and test binaries stay lockstepped. When running outside CI or when the
fetch fails (network/404), `load_manifest()` returns `None` and the component
falls back to its single unsplit job. A fetched manifest that fails schema or
policy validation raises `ManifestError` loudly.

Supported test executables are checked fail-closed via `SUPPORTED_RUNNERS` so
a manifest can never silently run the full suite in every split job on a runner
that ignores group filter environment variables.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import re
import shlex
import sys
import tomllib
import urllib.error
import subprocess
import urllib.request

# build_tools/ for _therock_utils and build_tools/github_actions/ for sibling modules.
sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))
sys.path.insert(0, os.fspath(Path(__file__).resolve().parent.parent))
from _therock_utils.workflow_outputs import WorkflowOutputRoot
from detect_external_repo_config import SUBMODULE_PATHS

SCHEMA_VERSION = 1

TIERS = ("quick", "standard", "comprehensive", "full")
PLATFORMS = ("linux", "windows", "wsl")
SHARD_MODES = ("auto", "ctest", "gtest")

# Budgets enforced at parse time across every (tier, platform) combination.
MAX_SHARDS_PER_JOB = 4
MAX_SHARDS_PER_COMPONENT = 12
MAX_QUICK_SHARDS_PER_JOB = 1
MAX_QUICK_TIMEOUT_MINUTES = 5
MAX_TIMEOUT_MINUTES = 360

DEFAULT_SHARDS = 1
DEFAULT_TIMEOUT_MINUTES = 30
DEFAULT_TIMEOUT_MINUTES_BY_TIER: dict[str, int] = {
    "quick": MAX_QUICK_TIMEOUT_MINUTES,
    "standard": DEFAULT_TIMEOUT_MINUTES,
    "comprehensive": DEFAULT_TIMEOUT_MINUTES,
    "full": DEFAULT_TIMEOUT_MINUTES,
}

# Portable subset of regex syntax shared by Python `re` and CTest/CMake KWSys
# regexes (no lookarounds, non-greedy quantifiers, or shorthand classes).
_PORTABLE_LABEL_REGEX = re.compile(r"^[A-Za-z0-9_.\-^$]+$")
_PYTEST_MARKER_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_GROUP_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")

# Runners known to honor the manifest group filter environment contract.
# Scripts not listed here are rejected fail-closed during expand_jobs().
SUPPORTED_RUNNERS: dict[str, str] = {
    "test_runner.py": "ctest",
    "test_hipkernelprovider.py": "ctest",
    "pytest_runner.py": "pytest",
}

_SHELL_CHAIN_TOKENS = frozenset({"&&", "||", ";", "|"})

_HTTP_TIMEOUT_SECONDS = 15


class ManifestError(ValueError):
    """Raised when a component's ci_jobs.toml violates the schema or policies."""


# Nested tier/platform map:
#   int | {tier: int | {platform: int}}
TierPlatformInt = int | dict[str, int | dict[str, int]]


@dataclass(frozen=True)
class FamilyExclusion:
    platform: str
    families: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class JobSpec:
    name: str
    shards: TierPlatformInt | None = None
    timeout_minutes: TierPlatformInt | None = None
    shard_mode: str | None = None
    labels: tuple[str, ...] = ()
    test_types: tuple[str, ...] = ()
    allow_empty: bool = False
    exclude_family: tuple[FamilyExclusion, ...] = ()


@dataclass(frozen=True)
class ManifestDefaults:
    shards: TierPlatformInt | None = None
    timeout_minutes: TierPlatformInt | None = None
    shard_mode: str | None = None


@dataclass(frozen=True)
class JobsManifest:
    schema: int
    defaults: ManifestDefaults
    remainder: JobSpec
    groups: tuple[JobSpec, ...] = field(default_factory=tuple)


def override_env_var(component_name: str) -> str:
    """Env var allowing a local file path to override manifest fetching."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", component_name).upper()
    return f"TEST_JOBS_MANIFEST_{slug}"


def _check_keys(table: dict, allowed: set[str], where: str) -> None:
    unknown = set(table) - allowed
    if unknown:
        raise ManifestError(f"{where}: unknown key(s): {', '.join(sorted(unknown))}")


def _check_int_in_range(value: object, *, low: int, high: int, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{where}: expected integer, got {value!r}")
    if not low <= value <= high:
        raise ManifestError(f"{where}: value {value} is outside [{low}, {high}]")
    return value


def _parse_tier_platform_int(
    raw: object, *, low: int, high: int, where: str
) -> TierPlatformInt | None:
    if raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool):
        return _check_int_in_range(raw, low=low, high=high, where=where)
    if not isinstance(raw, dict):
        raise ManifestError(
            f"{where}: expected integer or tier table, got {type(raw).__name__}"
        )
    _check_keys(raw, set(TIERS), where)
    parsed: dict[str, int | dict[str, int]] = {}
    for tier, tier_val in raw.items():
        tier_where = f"{where}.{tier}"
        if isinstance(tier_val, dict):
            _check_keys(tier_val, set(PLATFORMS), tier_where)
            parsed[tier] = {
                plat: _check_int_in_range(
                    pval, low=low, high=high, where=f"{tier_where}.{plat}"
                )
                for plat, pval in tier_val.items()
            }
        else:
            parsed[tier] = _check_int_in_range(
                tier_val, low=low, high=high, where=tier_where
            )
    return parsed


def _parse_shard_mode(raw: object, where: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or raw not in SHARD_MODES:
        raise ManifestError(
            f"{where}: must be one of {', '.join(SHARD_MODES)}, got {raw!r}"
        )
    return raw


def _parse_exclusions(raw: object, where: str) -> tuple[FamilyExclusion, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ManifestError(f"{where}: expected array of tables")
    result: list[FamilyExclusion] = []
    for idx, entry in enumerate(raw):
        entry_where = f"{where}[{idx}]"
        if not isinstance(entry, dict):
            raise ManifestError(f"{entry_where}: expected table")
        _check_keys(entry, {"platform", "families", "reason"}, entry_where)
        plat = entry.get("platform")
        if plat not in PLATFORMS:
            raise ManifestError(
                f"{entry_where}.platform: must be one of {', '.join(PLATFORMS)}, "
                f"got {plat!r}"
            )
        families = entry.get("families")
        if (
            not isinstance(families, list)
            or not families
            or not all(isinstance(f, str) and f.strip() for f in families)
        ):
            raise ManifestError(
                f"{entry_where}.families: must be a non-empty list of strings"
            )
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ManifestError(f"{entry_where}.reason: non-empty reason is required")
        result.append(
            FamilyExclusion(
                platform=plat,
                families=tuple(f.strip() for f in families),
                reason=reason.strip(),
            )
        )
    return tuple(result)


def _resolve(spec: TierPlatformInt | None, tier: str, platform: str) -> int | None:
    if spec is None:
        return None
    if isinstance(spec, int):
        return spec
    tier_val = spec.get(tier)
    if tier_val is None:
        return None
    if isinstance(tier_val, int):
        return tier_val
    return tier_val.get(platform)


def job_shards(manifest: JobsManifest, job: JobSpec, tier: str, platform: str) -> int:
    for spec in (job.shards, manifest.defaults.shards):
        resolved = _resolve(spec, tier, platform)
        if resolved is not None:
            return resolved
    return DEFAULT_SHARDS


def job_timeout_minutes(
    manifest: JobsManifest, job: JobSpec, tier: str, platform: str
) -> int:
    for spec in (job.timeout_minutes, manifest.defaults.timeout_minutes):
        resolved = _resolve(spec, tier, platform)
        if resolved is not None:
            return resolved
    return DEFAULT_TIMEOUT_MINUTES_BY_TIER.get(tier, DEFAULT_TIMEOUT_MINUTES)


def job_shard_mode(manifest: JobsManifest, job: JobSpec) -> str | None:
    return (
        job.shard_mode if job.shard_mode is not None else manifest.defaults.shard_mode
    )


def _validate_budgets(manifest: JobsManifest) -> None:
    """Enforce shard and quick-tier timeout ceilings across every (tier, platform)."""
    for tier in TIERS:
        for platform in PLATFORMS:
            active_jobs = [manifest.remainder] + [
                g for g in manifest.groups if not g.test_types or tier in g.test_types
            ]
            total_shards = 0
            for job in active_jobs:
                shards = job_shards(manifest, job, tier, platform)
                if tier == "quick" and shards > MAX_QUICK_SHARDS_PER_JOB:
                    raise ManifestError(
                        f"job {job.name!r} on quick/{platform}: shards={shards} "
                        f"exceeds quick cap of {MAX_QUICK_SHARDS_PER_JOB}"
                    )
                timeout = job_timeout_minutes(manifest, job, tier, platform)
                if tier == "quick" and timeout > MAX_QUICK_TIMEOUT_MINUTES:
                    raise ManifestError(
                        f"job {job.name!r} on quick/{platform}: "
                        f"timeout_minutes={timeout} exceeds quick cap of "
                        f"{MAX_QUICK_TIMEOUT_MINUTES} minutes "
                        "(see docs/development/test_filtering.md)"
                    )
                total_shards += shards
            if total_shards > MAX_SHARDS_PER_COMPONENT:
                raise ManifestError(
                    f"total shards ({total_shards}) on {tier}/{platform} "
                    f"exceeds per-component cap of {MAX_SHARDS_PER_COMPONENT}"
                )


def parse_manifest(text: str) -> JobsManifest:
    """Parse and validate a `ci_jobs.toml` document."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ManifestError(f"invalid TOML: {e}") from e

    _check_keys(data, {"schema", "defaults", "remainder", "group"}, "manifest")

    schema = data.get("schema")
    if schema != SCHEMA_VERSION:
        raise ManifestError(
            f"manifest.schema: expected {SCHEMA_VERSION}, got {schema!r}"
        )

    raw_defaults = data.get("defaults", {})
    if not isinstance(raw_defaults, dict):
        raise ManifestError("defaults: expected table")
    _check_keys(raw_defaults, {"shards", "timeout_minutes", "shard_mode"}, "defaults")
    defaults = ManifestDefaults(
        shards=_parse_tier_platform_int(
            raw_defaults.get("shards"),
            low=1,
            high=MAX_SHARDS_PER_JOB,
            where="defaults.shards",
        ),
        timeout_minutes=_parse_tier_platform_int(
            raw_defaults.get("timeout_minutes"),
            low=1,
            high=MAX_TIMEOUT_MINUTES,
            where="defaults.timeout_minutes",
        ),
        shard_mode=_parse_shard_mode(
            raw_defaults.get("shard_mode"), "defaults.shard_mode"
        ),
    )

    raw_remainder = data.get("remainder", {})
    if not isinstance(raw_remainder, dict):
        raise ManifestError("remainder: expected table")
    _check_keys(
        raw_remainder,
        {"name", "shards", "timeout_minutes", "shard_mode", "allow_empty"},
        "remainder",
    )
    remainder_name = raw_remainder.get("name", "unit")
    if not isinstance(remainder_name, str) or not _GROUP_NAME_RE.match(remainder_name):
        raise ManifestError(
            f"remainder.name: invalid name {remainder_name!r} "
            "(must match ^[a-z0-9][a-z0-9-]*$)"
        )
    remainder_allow_empty = raw_remainder.get("allow_empty", False)
    if not isinstance(remainder_allow_empty, bool):
        raise ManifestError("remainder.allow_empty: expected boolean")
    remainder = JobSpec(
        name=remainder_name,
        shards=_parse_tier_platform_int(
            raw_remainder.get("shards"),
            low=1,
            high=MAX_SHARDS_PER_JOB,
            where="remainder.shards",
        ),
        timeout_minutes=_parse_tier_platform_int(
            raw_remainder.get("timeout_minutes"),
            low=1,
            high=MAX_TIMEOUT_MINUTES,
            where="remainder.timeout_minutes",
        ),
        shard_mode=_parse_shard_mode(
            raw_remainder.get("shard_mode"), "remainder.shard_mode"
        ),
        allow_empty=remainder_allow_empty,
    )

    raw_groups = data.get("group")
    if not isinstance(raw_groups, list) or not raw_groups:
        raise ManifestError("manifest: must declare at least one [[group]]")

    seen_names = {remainder.name}
    groups: list[JobSpec] = []
    for idx, raw_group in enumerate(raw_groups):
        where = f"group[{idx}]"
        if not isinstance(raw_group, dict):
            raise ManifestError(f"{where}: expected table")
        _check_keys(
            raw_group,
            {
                "name",
                "labels",
                "shards",
                "timeout_minutes",
                "shard_mode",
                "test_types",
                "allow_empty",
                "exclude_family",
            },
            where,
        )
        name = raw_group.get("name")
        if not isinstance(name, str) or not _GROUP_NAME_RE.match(name):
            raise ManifestError(
                f"{where}.name: invalid name {name!r} "
                "(must match ^[a-z0-9][a-z0-9-]*$)"
            )
        if name in seen_names:
            raise ManifestError(f"{where}.name: duplicate job name {name!r}")
        seen_names.add(name)

        labels = raw_group.get("labels")
        if (
            not isinstance(labels, list)
            or not labels
            or not all(isinstance(p, str) and p for p in labels)
        ):
            raise ManifestError(
                f"{where}.labels: must be a non-empty list of label regexes"
            )
        for pattern in labels:
            if not _PORTABLE_LABEL_REGEX.match(pattern):
                raise ManifestError(
                    f"{where}.labels: pattern {pattern!r} must use only "
                    "portable regex characters [A-Za-z0-9_.-^$]"
                )
            try:
                re.compile(pattern)
            except re.error as e:
                raise ManifestError(
                    f"{where}.labels: invalid regex {pattern!r}: {e}"
                ) from e

        raw_test_types = raw_group.get("test_types")
        test_types: tuple[str, ...] = ()
        if raw_test_types is not None:
            if (
                not isinstance(raw_test_types, list)
                or not raw_test_types
                or not all(t in TIERS for t in raw_test_types)
            ):
                raise ManifestError(
                    f"{where}.test_types: must be a non-empty subset of "
                    f"{list(TIERS)}, got {raw_test_types!r}"
                )
            test_types = tuple(dict.fromkeys(raw_test_types))

        allow_empty = raw_group.get("allow_empty", False)
        if not isinstance(allow_empty, bool):
            raise ManifestError(f"{where}.allow_empty: expected boolean")

        groups.append(
            JobSpec(
                name=name,
                labels=tuple(labels),
                shards=_parse_tier_platform_int(
                    raw_group.get("shards"),
                    low=1,
                    high=MAX_SHARDS_PER_JOB,
                    where=f"{where}.shards",
                ),
                timeout_minutes=_parse_tier_platform_int(
                    raw_group.get("timeout_minutes"),
                    low=1,
                    high=MAX_TIMEOUT_MINUTES,
                    where=f"{where}.timeout_minutes",
                ),
                shard_mode=_parse_shard_mode(
                    raw_group.get("shard_mode"), f"{where}.shard_mode"
                ),
                test_types=test_types,
                allow_empty=allow_empty,
                exclude_family=_parse_exclusions(
                    raw_group.get("exclude_family"), f"{where}.exclude_family"
                ),
            )
        )

    manifest = JobsManifest(
        schema=schema,
        defaults=defaults,
        remainder=remainder,
        groups=tuple(groups),
    )
    _validate_budgets(manifest)
    return manifest


def detect_runner_kind(test_script: str) -> str:
    """Identify the runner kind for `test_script`, or raise ManifestError.

    Fail closed on chained shell commands (`&&`, `;`, `|`) and on scripts not
    registered in `SUPPORTED_RUNNERS`, so a manifest can never silently run an
    unfiltered suite across every split job.
    """
    tokens = shlex.split(test_script)
    if any(tok in _SHELL_CHAIN_TOKENS for tok in tokens):
        raise ManifestError(
            f"test_script {test_script!r} chains multiple commands; "
            "jobs_manifest requires a single supported runner invocation"
        )
    for tok in tokens:
        kind = SUPPORTED_RUNNERS.get(Path(tok).name)
        if kind is not None:
            return kind
    raise ManifestError(
        f"test_script {test_script!r} does not invoke a runner supported by "
        f"jobs_manifest (supported: {', '.join(sorted(SUPPORTED_RUNNERS))})"
    )


def _pytest_markers_from_labels(labels: tuple[str, ...], where: str) -> list[str]:
    """Translate exact/anchored manifest label patterns to pytest marker names."""
    markers: list[str] = []
    for pattern in labels:
        bare = pattern.removeprefix("^").removesuffix("$")
        if not bare or not _PYTEST_MARKER_RE.match(bare):
            raise ManifestError(
                f"{where}: pytest runner requires exact marker names "
                f"(matching ^[A-Za-z0-9_-]+$, optionally anchored with ^...$), "
                f"got {pattern!r}"
            )
        markers.append(bare)
    return markers


def _prepend_env(env: dict[str, str], test_script: str) -> str:
    assignments = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    return f"{assignments} {test_script}" if assignments else test_script


def _is_group_excluded(
    group: JobSpec,
    platform: str,
    is_excluded: Callable[[tuple[str, ...]], bool],
) -> bool:
    for excl in group.exclude_family:
        if excl.platform == platform and is_excluded(excl.families):
            return True
    return False


def expand_jobs(
    base: dict,
    manifest: JobsManifest,
    *,
    platform: str,
    test_type: str,
    is_excluded: Callable[[tuple[str, ...]], bool],
) -> list[dict]:
    """Expand one component job dict into remainder + group job dicts."""
    runner_kind = detect_runner_kind(base["test_script"])
    base_name = base["job_name"]
    base_project = base.get("base_project", base_name)

    all_group_patterns = [p for g in manifest.groups for p in g.labels]

    # Pre-validate pytest markers for every group up front so errors surface
    # even on tiers where a group is inactive.
    group_pytest_markers: dict[str, list[str]] = {}
    if runner_kind == "pytest":
        for group in manifest.groups:
            group_pytest_markers[group.name] = _pytest_markers_from_labels(
                group.labels, f"group {group.name!r}"
            )

    def _emit_job(
        spec: JobSpec,
        *,
        is_remainder: bool,
        sibling_groups: list[JobSpec],
    ) -> dict:
        shards = job_shards(manifest, spec, test_type, platform)
        timeout = job_timeout_minutes(manifest, spec, test_type, platform)
        env: dict[str, str] = {"TEST_COMPONENT": base_name}

        if runner_kind == "ctest":
            shard_mode = job_shard_mode(manifest, spec)
            if shard_mode:
                env["TEST_SHARD_MODE"] = shard_mode
            if is_remainder:
                if all_group_patterns:
                    env["CTEST_LABEL_EXCLUDE_REGEX"] = "|".join(all_group_patterns)
            else:
                env["CTEST_LABEL_INCLUDE_REGEX"] = "|".join(spec.labels)
                sibling_patterns = [p for g in sibling_groups for p in g.labels]
                if sibling_patterns:
                    env["CTEST_LABEL_DISJOINT_REGEX"] = "|".join(sibling_patterns)
            if spec.allow_empty:
                env["CTEST_ALLOW_EMPTY"] = "1"
        else:  # pytest
            if is_remainder:
                all_markers = list(
                    dict.fromkeys(
                        m for g in manifest.groups for m in group_pytest_markers[g.name]
                    )
                )
                if all_markers:
                    env["PYTEST_GROUP_EXCLUDE_MARKERS"] = ",".join(all_markers)
            else:
                env["PYTEST_GROUP_INCLUDE_MARKERS"] = ",".join(
                    group_pytest_markers[spec.name]
                )
                sibling_markers = list(
                    dict.fromkeys(
                        m for g in sibling_groups for m in group_pytest_markers[g.name]
                    )
                )
                if sibling_markers:
                    env["PYTEST_GROUP_DISJOINT_MARKERS"] = ",".join(sibling_markers)
            if spec.allow_empty:
                env["PYTEST_ALLOW_EMPTY"] = "1"

        job = dict(base)
        job["job_name"] = f"{base_name}-{spec.name}"
        job["base_project"] = base_project
        job["total_shards"] = shards
        job["shard_arr"] = list(range(1, shards + 1))
        job["timeout_minutes"] = timeout
        job["test_script"] = _prepend_env(env, base["test_script"])
        return job

    jobs: list[dict] = [
        _emit_job(manifest.remainder, is_remainder=True, sibling_groups=[])
    ]
    for group in manifest.groups:
        if group.test_types and test_type not in group.test_types:
            logging.info(
                f"Skipping manifest group {base_name}-{group.name}: "
                f"test_type {test_type!r} not in {list(group.test_types)}"
            )
            continue
        if _is_group_excluded(group, platform, is_excluded):
            logging.info(
                f"Skipping manifest group {base_name}-{group.name}: "
                f"excluded for platform {platform!r}"
            )
            continue
        siblings = [g for g in manifest.groups if g.name != group.name]
        jobs.append(_emit_job(group, is_remainder=False, sibling_groups=siblings))

    return jobs


def _http_get(url: str, *, headers: dict[str, str] | None = None) -> bytes:
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_SECONDS) as resp:
        return resp.read()


def _raw_github_url(submodule_url: str, pin_sha: str, rel_path: str) -> str:
    url = submodule_url.rstrip("/")
    if url.endswith(".git"):
        url = url[:-4]
    prefix = "https://github.com/"
    if not url.startswith(prefix):
        raise ValueError(f"Unsupported submodule_url {submodule_url!r}")
    owner_repo = url[len(prefix) :]
    clean_path = rel_path.lstrip("/")
    return f"https://raw.githubusercontent.com/{owner_repo}/{pin_sha}/{clean_path}"


def _resolve_external_repo_raw_url(
    spec: dict[str, str],
    *,
    github_repository: str | None,
    github_sha: str | None,
) -> str | None:
    """Return raw GitHub URL when the calling workflow repo IS the target submodule."""
    if not github_repository or not github_sha:
        return None
    repo_name = github_repository.rsplit("/", 1)[-1].lower()
    if SUBMODULE_PATHS.get(repo_name) != spec["submodule"]:
        return None
    clean_path = spec["path"].lstrip("/")
    return f"https://raw.githubusercontent.com/{github_repository}/{github_sha}/{clean_path}"


def _resolve_local_gitlink_raw_url(
    spec: dict[str, str],
    *,
    repo_dir: Path | None = None,
) -> str:
    """Resolve a submodule's pinned commit and URL from the checked-out TheRock repo."""
    root = repo_dir or Path(__file__).resolve().parents[2]
    submodule_path = spec["submodule"]

    tree = subprocess.run(
        ["git", "ls-tree", "HEAD", "--", submodule_path],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    parts = tree.split()
    if len(parts) < 3 or parts[0] != "160000" or parts[1] != "commit":
        raise LookupError(
            f"Submodule gitlink {submodule_path!r} not found in local HEAD: {tree!r}"
        )
    pin_sha = parts[2]

    gitmodules = root / ".gitmodules"
    paths_out = subprocess.run(
        [
            "git",
            "config",
            "--file",
            str(gitmodules),
            "--get-regexp",
            r"^submodule\..*\.path$",
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    sub_key = None
    for line in paths_out:
        key, _, val = line.partition(" ")
        if val.strip() == submodule_path:
            sub_key = key.removesuffix(".path")
            break
    if not sub_key:
        raise LookupError(
            f"Submodule path {submodule_path!r} not found in {gitmodules}"
        )
    submodule_url = subprocess.run(
        ["git", "config", "--file", str(gitmodules), "--get", f"{sub_key}.url"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return _raw_github_url(submodule_url, pin_sha, spec["path"])


def _github_auth_headers() -> dict[str, str]:
    token = os.getenv("GITHUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def fetch_manifest_text(
    spec: dict[str, str],
    *,
    run_id: str,
    platform: str,
    artifact_group: str | None,
    github_repository: str | None = None,
    github_sha: str | None = None,
    current_run_id: str | None = None,
) -> str:
    """Fetch a component's ci_jobs.toml at the built submodule commit.

    Resolution order:
      1. External-repo direct fetch: when testing the current run's own
         artifacts and `github_repository` IS the target submodule (e.g.
         `ROCm/rocm-libraries` calling TheRock's multi-arch workflow), read
         `spec["path"]` at `github_sha` directly. Prebuilt-stage runs in
         external repos do not upload `therock_manifest.json` (and any baseline
         manifest would carry the stale baseline SHA, not the PR commit).
      2. S3 `therock_manifest.json`: read the submodule's `pin_sha` recorded by
         `run_id`'s build artifacts (covers full TheRock builds and standalone
         `test_artifacts.yml` runs targeting an earlier `artifact_run_id`).
      3. Local gitlink fallback: when testing the current run's own artifacts
         and S3 has no `therock_manifest.json` (e.g. a TheRock PR reusing
         prebuilt `compiler-runtime`), read the submodule's `pin_sha` and URL
         from the checked-out TheRock repo.
    """
    headers = _github_auth_headers()
    is_current_run = not current_run_id or run_id == current_run_id

    if is_current_run:
        ext_url = _resolve_external_repo_raw_url(
            spec, github_repository=github_repository, github_sha=github_sha
        )
        if ext_url:
            logging.info(f"Fetching jobs manifest from external repo commit: {ext_url}")
            return _http_get(ext_url, headers=headers).decode("utf-8")

    # Workflow artifacts are indexed under "linux" for WSL runs.
    artifact_platform = "linux" if platform == "wsl" else platform
    root = WorkflowOutputRoot.from_workflow_run(
        run_id=run_id,
        platform=artifact_platform,
        github_repository=github_repository,
        lookup_workflow_run=True,
    )
    candidate_urls = [root.manifest_root().https_url]
    if artifact_group:
        candidate_urls.append(root.manifest(artifact_group).https_url)

    therock_manifest = None
    last_err: Exception | None = None
    for url in candidate_urls:
        try:
            therock_manifest = json.loads(_http_get(url).decode("utf-8"))
            break
        except (urllib.error.URLError, OSError, ValueError) as e:
            last_err = e

    if therock_manifest is not None:
        submodule_name = spec["submodule"]
        submodules = therock_manifest.get("submodules", [])
        match = next(
            (s for s in submodules if s.get("submodule_path") == submodule_name),
            None,
        )
        if not match or not match.get("pin_sha") or not match.get("submodule_url"):
            raise LookupError(
                f"Submodule {submodule_name!r} with pin_sha not found in therock_manifest.json"
            )
        raw_url = _raw_github_url(
            match["submodule_url"], match["pin_sha"], spec["path"]
        )
        return _http_get(raw_url, headers=headers).decode("utf-8")

    s3_err = OSError(
        f"Could not fetch therock_manifest.json from {candidate_urls}: {last_err}"
    )
    if is_current_run:
        try:
            gitlink_url = _resolve_local_gitlink_raw_url(spec)
            logging.info(
                f"therock_manifest.json unavailable on S3; fetching jobs manifest "
                f"from local submodule gitlink: {gitlink_url}"
            )
            return _http_get(gitlink_url, headers=headers).decode("utf-8")
        except (
            subprocess.SubprocessError,
            urllib.error.URLError,
            OSError,
            LookupError,
            ValueError,
        ) as git_err:
            raise OSError(
                f"{s3_err}; local gitlink fallback failed: {git_err}"
            ) from git_err

    raise s3_err


def load_manifest(
    component_name: str,
    spec: dict[str, str],
    *,
    platform: str,
    artifact_run_id: str | None = None,
    artifact_group: str | None = None,
    github_repository: str | None = None,
    github_sha: str | None = None,
    current_run_id: str | None = None,
) -> JobsManifest | None:
    """Load and validate a component's JobsManifest, or return None on fallback.

    Resolution order:
      1. Local file override via `TEST_JOBS_MANIFEST_<COMPONENT>` env var
         (invalid content raises ManifestError).
      2. If `artifact_run_id` is absent/empty (outside CI), return None without
         making network requests.
      3. Fetch from GitHub at the built submodule commit (external repo
         GITHUB_SHA, S3 `therock_manifest.json`, or local gitlink fallback).
         Fetch/HTTP/404 errors log a warning and return None (fallback to
         unsplit job); an invalid manifest raises ManifestError.
    """
    override_path = os.getenv(override_env_var(component_name), "").strip()
    if override_path:
        logging.info(
            f"Loading jobs manifest for {component_name} from override {override_path}"
        )
        return parse_manifest(Path(override_path).read_text(encoding="utf-8"))

    run_id = (artifact_run_id or "").strip()
    if not run_id:
        return None

    try:
        text = fetch_manifest_text(
            spec,
            run_id=run_id,
            platform=platform,
            artifact_group=artifact_group,
            github_repository=github_repository,
            github_sha=github_sha,
            current_run_id=current_run_id,
        )
    except (urllib.error.URLError, OSError, LookupError, ValueError) as e:
        logging.warning(
            f"Falling back to single unsplit job for {component_name}: "
            f"could not fetch manifest {spec}: {e}"
        )
        return None

    return parse_manifest(text)
