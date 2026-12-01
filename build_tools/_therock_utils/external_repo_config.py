# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Source selection and caller build options for TheRock CI.

Data flow:
    1. A caller supplies the external_repo JSON input. For one repository, use
       top-level "repository", "submodule_path", and "ref" fields:

           {
               "repository": "ROCm/rocm-libraries",
               "submodule_path": "rocm-libraries",
               "ref": "aaaaaaa...",
               "extra_cmake_options": "-DTHEROCK_FLAG_HIPKERNELPROVIDER_ENABLE_ROCKE=ON"
           }

       For multiple repositories, use "repositories", with build options
       alongside the list:

           {
               "repositories": [
                   {"repository": "ROCm/llvm-project", "ref": "aaaaaaa..."},
                   {"repository": "ROCm/HIPIFY", "ref": "bbbbbbb..."}
               ],
               "extra_cmake_options": "-DFOO=ON"
           }

       "submodule_path" is optional when "repository" is supplied: TheRock
       obtains the path from .gitmodules. The top-level source fields and
       "repositories" can also be used together. Each "ref" selects the commit
       to build, including the merge SHA for PRs. SHAs are abbreviated here;
       active overrides require full commit SHAs. Empty list refs leave the
       corresponding TheRock submodule pin unchanged.

    2. Early in CI setup, github_actions/detect_external_repo_config.py reads
       that input and emits a config_json output describing the repositories
       to build and the caller's build options. "extra_cmake_options",
       "projects", and "family_overrides" propagate from the input, with
       defaults of "", "", and {} when omitted. For the single-repository
       example above, the output is:

           {
               "repositories": [{
                   "repository": "ROCm/rocm-libraries",
                   "ref": "aaaaaaa..."
               }],
               "extra_cmake_options": "-DTHEROCK_FLAG_HIPKERNELPROVIDER_ENABLE_ROCKE=ON",
               "projects": "",
               "family_overrides": {}
           }

    3. Build workflows pass config_json as EXTERNAL_REPO_CONFIG. Source fetching
       checks out the selected commits at their .gitmodules paths; manifest
       generation records those source selections. Each consumer also receives
       the caller build options it needs.

parse_external_repo() reads the caller input and returns source selections plus
caller diff coordinates such as event_name, base_sha/head_sha, and pr_number.

parse_and_validate_external_repo_config() reads EXTERNAL_REPO_CONFIG and returns
the requested sources with submodule paths and caller build options. It accepts
both the top-level source fields and a "repositories" list.
"""

import configparser
import json
import logging
from pathlib import Path
import typing
from dataclasses import dataclass, field, fields


def repository_paths(gitmodules_path: Path | None = None) -> dict[str, str]:
    """Map lowercase repository names to paths from TheRock's .gitmodules.

    For example, the returned mapping includes:

        {
            "llvm-project": "compiler/amd-llvm",
            "hipify": "compiler/hipify",
            "rocm-libraries": "rocm-libraries",
            "rocgdb": "debug-tools/rocgdb/source",
        }
    """
    if gitmodules_path is None:
        gitmodules_path = Path(__file__).resolve().parents[2] / ".gitmodules"
    modules = configparser.ConfigParser(interpolation=None)
    with gitmodules_path.open(encoding="utf-8") as stream:
        modules.read_file(stream)
    paths = {}
    for section in modules.sections():
        name = modules[section]["url"].rstrip("/").rsplit("/", 1)[-1]
        name = name.removesuffix(".git").lower()
        if name in paths:
            raise ValueError(f"Ambiguous submodule repository: {name}")
        paths[name] = modules[section]["path"]
    return paths


def resolve_repository_path(repository: str) -> str:
    """Resolve a repository name to its .gitmodules path, ignoring case.

    For example:

        >>> resolve_repository_path("ROCm/llvm-project")
        'compiler/amd-llvm'
        >>> resolve_repository_path("HIPIFY")
        'compiler/hipify'
        >>> resolve_repository_path("ROCm/rocgdb")
        'debug-tools/rocgdb/source'

    The owner is identifying metadata; checkout remotes still come from
    .gitmodules. Unknown repository names raise ValueError.
    """
    if not isinstance(repository, str) or not repository.strip():
        raise ValueError("A repository name or owner/repo is required")
    name = repository.rsplit("/", 1)[-1].lower()
    paths = repository_paths()
    if name not in paths:
        raise ValueError(f"Unknown external repository: {name}")
    return paths[name]


def normalize_repositories(config: dict) -> list[dict]:
    """Merge top-level source fields and repositories, ignoring empty list refs.

    This only normalizes the schema. resolve_repositories() adds submodule
    paths and checks for conflicting pins after all identities are resolved.

    For example, this input combines both forms (SHAs abbreviated):

        {
            "repository": "ROCm/rocm-systems",
            "ref": "aaaaaaa...",
            "repositories": [
                {"repository": "ROCm/HIPIFY", "ref": "bbbbbbb..."},
                {"repository": "ROCm/llvm-project", "ref": ""}
            ]
        }

    The result is one list, with the empty LLVM override omitted:

        [
            {"repository": "ROCm/rocm-systems", "ref": "aaaaaaa..."},
            {"repository": "ROCm/HIPIFY", "ref": "bbbbbbb..."}
        ]

    Sources can also use a path directly, for example
    {"submodule_path": "compiler/hipify", "ref": "bbbbbbb..."}.
    """
    entries = config.get("repositories", [])
    if not isinstance(entries, list):
        raise ValueError("'repositories' must be a list")
    sources = []

    # Keep the existing top-level form strict: its source must have a ref.
    if "repository" in config or "submodule_path" in config:
        source = {
            key: config[key]
            for key in ("repository", "submodule_path", "ref")
            if key in config
        }
        _validate_source(source)
        sources.append(source)

    # List entries can use empty workflow inputs to leave a gitlink unchanged.
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each repositories entry must be a JSON object")
        if entry.get("ref") == "":
            continue
        _validate_source(entry)
        sources.append(dict(entry))

    return sources


def _validate_source(source: dict) -> None:
    """Require repository/ref or submodule_path/ref strings for a source."""
    identity = "repository" if "repository" in source else "submodule_path"
    for key in (identity, "ref"):
        value = source.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"'{key}' must be a non-empty string")


def resolve_repositories(config: dict) -> list[dict]:
    """Add paths to normalized sources, for example HIPIFY -> compiler/hipify.

    {"repository": "ROCm/HIPIFY", "ref": "bbbbbbb..."} becomes
    {"repository": "ROCm/HIPIFY", "ref": "bbbbbbb...", "submodule_path": "compiler/hipify"}.
    Existing submodule_path fields must agree with .gitmodules.
    Identical pins are deduplicated by path; conflicting pins raise ValueError.
    """
    sources_by_path = {}
    for source in normalize_repositories(config):
        if "repository" in source:
            path = resolve_repository_path(source["repository"])
            if source.get("submodule_path", path) != path:
                raise ValueError(
                    f"Repository {source['repository']!r} does not match submodule_path {source['submodule_path']!r}"
                )
            source["submodule_path"] = path

        # Compare actual checkout targets, including aliases and path-based inputs.
        path = source["submodule_path"]
        if path in sources_by_path and sources_by_path[path]["ref"] != source["ref"]:
            raise ValueError(f"Conflicting refs for {path}")
        sources_by_path.setdefault(path, source)
    return list(sources_by_path.values())


@dataclass
class ExternalRepoInput:
    """Source selections and CI metadata from the external_repo input.

    The repositories list contains all requested sources, including any
    top-level repository/ref selection.

    Fields:
        repository: "owner/name" of the calling repo (e.g. "ROCm/rocm-libraries").
        ref: Ref of the calling repo to check out.
        event_name: Caller's github.event_name; "schedule"/"workflow_dispatch" have
            no diff.
        base_sha: Base commit SHA for computing the diff.
        head_sha: Head commit SHA for computing the diff.
        pr_number: Pull request number in the calling repo.
        base_ref: Fallback base for the local git-diff path.
        skip_ci_config: Path to the caller's skip-CI TOML.
        family_overrides: Per-family overrides; consumed by setup_multi_arch.yml.
        repositories: Sources requested for this run, each with repository/ref.
    """

    repository: str = ""
    ref: str | None = None
    event_name: str = ""
    base_sha: str | None = None
    head_sha: str | None = None
    pr_number: int | None = None
    base_ref: str | None = None
    skip_ci_config: str | None = None
    family_overrides: dict | None = None
    repositories: list[dict] = field(default_factory=list)

    # Expected types for each field, used by __post_init__ for validation.
    _FIELD_TYPES: typing.ClassVar[dict[str, tuple[type, ...]]] = {
        "repository": (str,),
        "ref": (str,),
        "event_name": (str,),
        "base_sha": (str,),
        "head_sha": (str,),
        "pr_number": (int,),
        "base_ref": (str,),
        "skip_ci_config": (str,),
        "family_overrides": (dict,),
        "repositories": (list,),
    }

    def __post_init__(self):
        if not isinstance(self.repository, str) or (
            self.repository and "/" not in self.repository
        ):
            raise ValueError(
                f"external_repo.repository must be 'owner/name', "
                f"got {self.repository!r}"
            )
        for f in fields(self):
            if f.name.startswith("_"):
                continue
            value = getattr(self, f.name)
            if value is None:
                continue
            expected = self._FIELD_TYPES.get(f.name)
            if expected and not isinstance(value, expected):
                raise ValueError(
                    f"external_repo.{f.name}: expected "
                    f"{'/'.join(t.__name__ for t in expected)}, "
                    f"got {type(value).__name__}: {value!r}"
                )

    @property
    def repo_name(self) -> str:
        """Short repo name (the part after the slash)."""
        return self.repository.split("/")[-1]

    @property
    def has_additional_sources(self) -> bool:
        """Whether selected sources extend beyond the caller's repository."""
        return any(
            source["repository"].lower() != self.repository.lower()
            for source in self.repositories
        )


def parse_external_repo(raw: str) -> ExternalRepoInput:
    """Parse and validate the external_repo JSON blob.

    Accepts repository/ref, repositories, or both, alongside caller CI metadata.
    Empty list refs leave the corresponding submodule pin unchanged.
    Raises ValueError for malformed fields; source consumers check path
    resolution and conflicting pins through resolve_repositories().
    """
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as e:
        raise ValueError(f"Invalid external_repo JSON: {raw!r}") from e

    if not isinstance(data, dict):
        raise ValueError(
            f"external_repo must be a JSON object, got: {type(data).__name__}"
        )

    if "repositories" not in data and not data.get("repository"):
        raise ValueError("external_repo requires 'repository' or 'repositories'")
    source_config = data
    if data.get("ref") is None or data.get("ref") == "":
        # Caller metadata can name a repository without selecting a source pin.
        source_config = {
            key: value for key, value in data.items() if key != "repository"
        }
    repositories = normalize_repositories(source_config)
    for entry in repositories:
        if "/" not in entry["repository"]:
            raise ValueError("external_repo.repository must be 'owner/name'")
    data["repositories"] = repositories

    # Coerce pr_number from string to int (callers may interpolate via ${{ }}).
    pr_number = data.get("pr_number")
    if isinstance(pr_number, str):
        try:
            data["pr_number"] = int(pr_number)
        except ValueError:
            raise ValueError(
                f"external_repo.pr_number: cannot convert {pr_number!r} to int"
            )

    known_fields = {
        f.name for f in fields(ExternalRepoInput) if not f.name.startswith("_")
    }
    filtered = {k: v for k, v in data.items() if k in known_fields}
    unknown = set(data.keys()) - known_fields
    if unknown:
        logging.getLogger(__name__).debug(
            "Ignoring unknown external_repo fields: %s", sorted(unknown)
        )

    try:
        return ExternalRepoInput(**filtered)
    except TypeError as e:
        raise ValueError(f"Invalid external_repo payload: {e}") from e


def parse_and_validate_external_repo_config(raw: str | None) -> dict | None:
    """Decode and validate a serialized EXTERNAL_REPO_CONFIG value.

    ``raw`` is JSON text, typically supplied through the environment. None or an
    empty string returns None. Both repository/ref and repositories inputs
    are accepted, for example:

        {"repository": "ROCm/rocm-systems", "ref": "0123456789abcdef0123456789abcdef01234567"}
        {"repositories": [{"repository": "ROCm/HIPIFY", "ref": "0123456789abcdef0123456789abcdef01234567"}]}

    Each returned source includes its submodule_path from .gitmodules. Inputs
    may also supply submodule_path explicitly. Other top-level build options
    are preserved.

    Malformed JSON raises json.JSONDecodeError; invalid fields raise ValueError.
    Path-only configs are checked against .gitmodules by source consumers.
    Commit format and reachability are checked during source fetching.
    """
    if not raw:
        return None
    config = json.loads(raw)
    if not isinstance(config, dict):
        raise ValueError("EXTERNAL_REPO_CONFIG must be a JSON object")
    if not {"repositories", "repository", "submodule_path"} & config.keys():
        raise ValueError(
            "EXTERNAL_REPO_CONFIG 'submodule_path' must be a non-empty string"
        )
    return {
        **{
            key: value
            for key, value in config.items()
            if key not in {"repository", "ref", "submodule_path"}
        },
        "repositories": resolve_repositories(config),
    }
