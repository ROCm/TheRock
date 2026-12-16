#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

r"""Plan reuse of prebuilt artifacts using a static, prototype cache index.

This is a prototype of the fingerprint-based artifact cache
(https://github.com/ROCm/TheRock/issues/8651). It plans reuse and copies the
reusable artifacts into the current run's artifact location. It does not skip
compilation or restore build stages.

The record subcommand reads a CI run's artifact fingerprints (.fprint) and
archive checksums (.sha256sum) and saves them, with the archive locations, in a
static JSON index. The lookup subcommand compares configure-time fingerprints
with that index and writes a build or populate plan. The populate subcommand
copies the artifact groups that hit in a plan into the current run.

Artifacts are selected with include/exclude regular expressions in the same way
as fetch_artifacts.py. Patterns are searched in "<name>_<component>_<target>"
(for example "amd-llvm_lib_generic"). With no include pattern only "amd-llvm"
artifacts are used; pass "." to select every artifact.

Examples (run from the repository root):

    Add a CI run's amd-llvm artifacts to the index:
        python build_tools/artifact_cache/artifact_cache.py record \
            --run-id 43936062480 \
            --platform linux

    Add everything except debug components:
        python build_tools/artifact_cache/artifact_cache.py record \
            --run-id 43936062480 \
            --platform linux \
            . --exclude _dbg_

    Look for artifacts matching the current build's fingerprints:
        python build_tools/artifact_cache/artifact_cache.py lookup \
            --fingerprints-dir build/artifacts \
            --platform linux \
            --output build/artifact-cache-plan.json

    Copy the hits into the current run's artifact location:
        python build_tools/artifact_cache/artifact_cache.py populate \
            --plan build/artifact-cache-plan.json \
            --output build/artifact-cache-result.json

All commands use build_tools/artifact_cache/prototype_artifact_cache_index.json
by default. Use --index to select another file.

Artifacts are read through the artifact backend in _therock_utils, so set
THEROCK_LOCAL_STAGING_DIR to record from a local directory instead of S3.

A lookup hit is a candidate for reuse. Populate checks that every archive,
checksum, and fingerprint file exists at the location recorded in the index and
that the checksum and fingerprint match the index, then copies them into the
current run. Only these small files are read; archives are copied within S3,
never downloaded.
"""

import argparse
from collections.abc import Callable
import concurrent.futures
from dataclasses import asdict, dataclass
import json
import os
import platform as platform_module
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple, TextIO, TypeVar
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname

from boto3.exceptions import Boto3Error
from botocore.client import BaseClient
from botocore.exceptions import BotoCoreError, ClientError

# Add build_tools to the path for sibling package imports.
sys.path.insert(0, os.fspath(Path(__file__).resolve().parent.parent))

from _therock_utils.artifact_backend import (
    ARTIFACT_EXTENSIONS,
    ArtifactBackend,
    LocalDirectoryBackend,
    S3Backend,
    create_backend_from_env,
)
from _therock_utils.artifacts import ArtifactName
from artifact_manager import _create_source_backend, _delay_for_retry
from fetch_artifacts import filter_artifacts

# Errors a transfer can raise: file system errors for a local backend, and for
# S3 `botocore` errors plus `boto3`'s own, such as `S3UploadFailedError`, which
# S3 uploads raise instead of `ClientError`.
TRANSFER_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    BotoCoreError,
    ClientError,
    Boto3Error,
)

SCHEMA_VERSION = 2
PLAN_VERSION = 1
RESULT_VERSION = 1
INDEX_STATUS = "prototype"
DEFAULT_INCLUDES = ("amd-llvm",)
DEFAULT_REPOSITORY = "ROCm/TheRock"
DEFAULT_INDEX = Path(__file__).with_name("prototype_artifact_cache_index.json")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
NAME_PART = re.compile(r"[^_\s/\\:]+\Z")
REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z")
RUN_ID = re.compile(r"[0-9]+\Z")
# Host of a public S3 URL: `<bucket>.s3.amazonaws.com`, optionally with a region.
S3_HOST = re.compile(
    r"(?P<bucket>[a-z0-9][a-z0-9.-]*)\.s3(\.[a-z0-9-]+)?\.amazonaws\.com\Z"
)
T = TypeVar("T")


def log(message: str, *, file: TextIO | None = None) -> None:
    """Print one line tagged with `[artifact-cache]`, to find it in CI logs."""
    print(f"[artifact-cache] {message}", file=file, flush=True)


class CacheError(ValueError):
    """An expected failure: invalid input, index, or CI run metadata."""


class ArtifactId(NamedTuple):
    """Identity of one artifact: matches ArtifactName in _therock_utils."""

    name: str
    component: str
    target: str

    @property
    def stem(self) -> str:
        return f"{self.name}_{self.component}_{self.target}"


class GroupKey(NamedTuple):
    """The components of one artifact on one platform share one fingerprint."""

    platform: str
    name: str
    target: str


class CacheKey(NamedTuple):
    platform: str
    artifact: ArtifactId
    fingerprint: str


@dataclass
class Provenance:
    repository: str
    run_id: str


@dataclass
class Output:
    key: str  # Archive filename, e.g. amd-llvm_lib_generic.tar.zst
    uri: str  # Where to get the archive.
    checksum_uri: str  # Where to get the archive's `.sha256sum` file.
    digest: str  # SHA-256 of the archive, as lowercase hex.


@dataclass
class CacheEntry:
    platform: str
    name: str
    component: str
    target: str
    fingerprint: str
    fingerprint_uri: str  # Where to get the `.fprint` file.
    provenance: Provenance
    outputs: list[Output]
    # THEROCK_FPRINT_EPOCH the producer used. The epoch is already part of the
    # fingerprint; recording it makes a bump easy to see and to check.
    epoch: str | None = None

    @property
    def artifact(self) -> ArtifactId:
        return ArtifactId(name=self.name, component=self.component, target=self.target)

    @property
    def group(self) -> GroupKey:
        return GroupKey(platform=self.platform, name=self.name, target=self.target)

    @property
    def key(self) -> CacheKey:
        return CacheKey(
            platform=self.platform, artifact=self.artifact, fingerprint=self.fingerprint
        )


@dataclass
class CacheIndex:
    schema_version: int
    status: str
    entries: list[CacheEntry]


@dataclass
class ArtifactMatch:
    name: str
    component: str
    target: str
    status: str
    reason: str
    fingerprint: str | None = None
    provenance: Provenance | None = None
    outputs: list[Output] | None = None


@dataclass
class LookupPlan:
    plan_version: int
    platform: str
    status: str
    action: str
    reason: str
    includes: list[str]
    excludes: list[str]
    artifacts: list[ArtifactMatch]


@dataclass
class PopulateGroup:
    """The outcome for all components of one artifact (same name and target)."""

    name: str
    target: str
    status: str  # "reused", "failed", or "skipped"
    reason: str
    artifacts: list[str]


@dataclass
class PopulateResult:
    result_version: int
    platform: str
    destination: str
    status: str  # "reused" (every group), "partial", or "none"
    groups: list[PopulateGroup]


@dataclass
class SkippedArtifact:
    artifact: str
    reason: str


@dataclass
class CollectedRun:
    entries: list[CacheEntry]
    skipped: list[SkippedArtifact]


@dataclass
class RecordSummary:
    added: int = 0
    replaced: int = 0
    unchanged: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.added or self.replaced)


def require(condition: bool, message: str) -> None:
    """Raise a clear error when a required condition is not met."""
    if not condition:
        raise CacheError(message)


def text_field(value: object, name: str) -> str:
    """Check that a field is nonempty text without surrounding whitespace."""
    if not isinstance(value, str) or not value.strip():
        raise CacheError(f"{name} must be a nonempty string")
    require(value == value.strip(), f"{name} must not have surrounding whitespace")
    return value


def name_part(value: object, name: str) -> str:
    """Check a name, component, or target.

    It becomes part of a file name, so it must not contain underscores, path
    separators, or a colon, and must not be `.` or `..`.
    """
    text = text_field(value, name)
    require(
        NAME_PART.match(text) is not None and text not in (".", ".."),
        f"{name} is not a valid artifact part",
    )
    return text


def check_run_id(run_id: str) -> None:
    """Check that a CI run ID is numeric."""
    require(RUN_ID.match(run_id) is not None, "run-id must be numeric")


def digest(value: object, name: str) -> str:
    """Check that a value has the format of a lowercase SHA-256 hash."""
    if not isinstance(value, str) or SHA256.match(value) is None:
        raise CacheError(f"{name} must be a lowercase SHA-256 digest")
    return value


def artifact_id_from_name(parsed: ArtifactName) -> ArtifactId:
    """Convert the repo's ArtifactName, whose target is called target_family."""
    return ArtifactId(
        name=parsed.name, component=parsed.component, target=parsed.target_family
    )


def fingerprint_key(artifact: ArtifactId) -> str:
    """Return the name of an artifact's `.fprint` file."""
    return artifact.stem + ".fprint"


def archive_names(artifact: ArtifactId) -> tuple[str, ...]:
    return tuple(artifact.stem + suffix for suffix in ARTIFACT_EXTENSIONS)


def check_location(location: str, name: str) -> None:
    """Check that a recorded file location is a supported absolute URL.

    Locations are recorded in full, so they do not depend on how CI lays out its
    artifacts when they are read.
    """
    uri = urlsplit(location)
    require(
        uri.scheme in ("s3", "https", "file"),
        f"{name} must be an s3://, https://, or file:// location",
    )
    require(
        not uri.query and not uri.fragment and not uri.username and not uri.password,
        f"{name} must not contain credentials, a query, or a fragment",
    )
    require(
        (
            bool(uri.netloc)
            if uri.scheme != "file"
            else uri.netloc in ("", "localhost") and uri.path.startswith("/")
        ),
        f"{name} must identify an absolute location",
    )


def check_output(output: Output, artifact: ArtifactId) -> None:
    """Check that an output is a supported archive with absolute locations."""
    for part in artifact:
        name_part(part, "artifact name part")
    require(output.key in archive_names(artifact), "Output key must match its artifact")
    # The key names the archive in the destination; its recorded location may
    # use any name.
    check_location(output.uri, "output uri")
    check_location(output.checksum_uri, "output checksum_uri")


def to_json(value: CacheIndex | LookupPlan | PopulateResult) -> dict[str, object]:
    """Convert an index, plan, or result to JSON data, omitting unset optional fields."""

    def drop_none(item: object) -> object:
        if isinstance(item, dict):
            return {k: drop_none(v) for k, v in item.items() if v is not None}
        if isinstance(item, list):
            return [drop_none(v) for v in item]
        return item

    return drop_none(asdict(value))


def load_index(path: Path) -> CacheIndex:
    """Read the index and check its fields while constructing typed entries."""
    index_data = json.loads(path.read_text(encoding="utf-8"))
    try:
        require(
            type(index_data["schema_version"]) is int
            and index_data["schema_version"] == SCHEMA_VERSION,
            "Unsupported index schema_version",
        )
        require(isinstance(index_data["entries"], list), "Index entries must be a list")
        entries: list[CacheEntry] = []
        for entry_data in index_data["entries"]:
            provenance_data = entry_data["provenance"]
            epoch = entry_data.get("epoch")
            entry = CacheEntry(
                platform=text_field(entry_data["platform"], "platform"),
                name=name_part(entry_data["name"], "name"),
                component=name_part(entry_data["component"], "component"),
                target=name_part(entry_data["target"], "target"),
                fingerprint=digest(entry_data["fingerprint"], "fingerprint"),
                fingerprint_uri=text_field(
                    entry_data["fingerprint_uri"], "fingerprint_uri"
                ),
                epoch=None if epoch is None else text_field(epoch, "epoch"),
                provenance=Provenance(
                    repository=text_field(
                        provenance_data["repository"], "provenance.repository"
                    ),
                    run_id=text_field(provenance_data["run_id"], "provenance.run_id"),
                ),
                outputs=[
                    Output(
                        key=text_field(output["key"], "output.key"),
                        uri=text_field(output["uri"], "output.uri"),
                        checksum_uri=text_field(
                            output["checksum_uri"], "output.checksum_uri"
                        ),
                        digest=digest(output["digest"], "output.digest"),
                    )
                    for output in entry_data["outputs"]
                ],
            )
            require(entry.outputs, "An entry needs at least one output")
            check_location(entry.fingerprint_uri, "fingerprint_uri")
            for output in entry.outputs:
                check_output(output, entry.artifact)
            entries.append(entry)
        require(
            len({entry.key for entry in entries}) == len(entries),
            "Index contains duplicate cache keys",
        )
        return CacheIndex(
            schema_version=SCHEMA_VERSION,
            status=text_field(index_data.get("status", INDEX_STATUS), "status"),
            entries=entries,
        )
    except (KeyError, TypeError) as error:
        raise CacheError(f"Invalid index structure in {path}: {error}") from error


def write_json(path: Path, value: CacheIndex | LookupPlan | PopulateResult) -> None:
    """Replace a report/index only after its complete content has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=path.name + ".",
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            json.dump(to_json(value), output_file, indent=2)
            output_file.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def select_artifacts(
    artifacts: set[ArtifactId], includes: list[str], excludes: list[str]
) -> list[ArtifactId]:
    """Apply include/exclude patterns, as fetch_artifacts.py does, to artifacts."""
    by_stem = {artifact.stem: artifact for artifact in artifacts}
    selected = filter_artifacts(set(by_stem), includes, excludes)
    return sorted(by_stem[stem] for stem in selected)


def read_local_fingerprints(fingerprints_dir: Path) -> dict[ArtifactId, str | None]:
    """Read *.fprint files. A value of None marks an unreadable fingerprint."""
    fingerprints: dict[ArtifactId, str | None] = {}
    for fingerprint_path in sorted(fingerprints_dir.glob("*.fprint")):
        # ArtifactName understands archive names, so give it one.
        parsed = ArtifactName.from_filename(
            fingerprint_path.stem + ARTIFACT_EXTENSIONS[0]
        )
        if parsed is None:
            continue
        artifact = artifact_id_from_name(parsed)
        try:
            fingerprints[artifact] = digest(
                fingerprint_path.read_text(encoding="utf-8").strip(),
                fingerprint_path.name,
            )
        except (UnicodeError, CacheError):
            fingerprints[artifact] = None
    return fingerprints


def lookup_artifacts_by_fingerprint(
    index: CacheIndex,
    fingerprints_dir: Path,
    platform: str,
    includes: list[str],
    excludes: list[str],
    epoch: str | None = None,
) -> LookupPlan:
    """Compare the current build's fingerprints with the static cache index.

    Only artifacts the build produces are checked. Those are the selected
    .fprint files in fingerprints_dir and, for each (name, target) group with
    such a file, the selected index entries for the same group on the platform.
    An indexed component with no local fingerprint is a miss, but a group with
    no local fingerprint files at all is not part of the plan. Match each
    artifact by name, component, target, fingerprint, and platform.

    All components of one group must match together: the group shares one
    fingerprint, and a partly cached group is never reused. So every artifact in
    a group with a miss, or with differing fingerprints, is a miss. A miss for
    one group does not change the result of another. Artifacts that have no
    .fprint file, such as split per-target artifacts, never appear in the plan.

    Missing or malformed fingerprints count as cache misses. Other file-read
    errors are raised to the caller. This function returns a plan without
    downloading or building artifacts.
    """
    text_field(platform, "platform")
    local = read_local_fingerprints(fingerprints_dir)
    entries_by_key = {entry.key: entry for entry in index.entries}
    selected_local = select_artifacts(set(local), includes, excludes)
    local_groups = {(artifact.name, artifact.target) for artifact in selected_local}
    indexed = {
        entry.artifact
        for entry in index.entries
        if entry.platform == platform and (entry.name, entry.target) in local_groups
    }
    matches: list[ArtifactMatch] = []
    for artifact in select_artifacts({*selected_local, *indexed}, includes, excludes):
        match = ArtifactMatch(
            name=artifact.name,
            component=artifact.component,
            target=artifact.target,
            status="miss",
            reason="missing_expected_fingerprint",
        )
        matches.append(match)
        if artifact not in local:
            continue
        match.fingerprint = local[artifact]
        if match.fingerprint is None:
            match.reason = "invalid_expected_fingerprint"
            continue
        entry = entries_by_key.get(
            CacheKey(
                platform=platform, artifact=artifact, fingerprint=match.fingerprint
            )
        )
        if entry is None:
            match.reason = "no_matching_index_entry"
        elif epoch is not None and entry.epoch not in (None, epoch):
            match.reason = "epoch_mismatch"
        else:
            match.status, match.reason = "hit", "matching_index_entry"
            match.provenance, match.outputs = entry.provenance, entry.outputs

    # Every component of an artifact shares one aggregate fingerprint. Differing
    # fingerprints mean the files are left over from different configurations.
    groups: dict[tuple[str, str], list[ArtifactMatch]] = {}
    for match in matches:
        groups.setdefault((match.name, match.target), []).append(match)
    for group in groups.values():
        fingerprints = {m.fingerprint for m in group if m.fingerprint is not None}
        reason = None
        if len(fingerprints) > 1:
            reason = "inconsistent_group_fingerprints"
        elif any(m.status == "miss" for m in group):
            reason = "incomplete_group"
        if reason is not None:
            for match in group:
                if match.status == "hit":
                    match.status, match.reason = "miss", reason
                    match.provenance = match.outputs = None

    complete_hit = bool(matches) and all(m.status == "hit" for m in matches)
    if not local:
        reason = "no_local_fingerprints"
    elif not matches:
        reason = "no_artifacts_selected"
    else:
        reason = "complete_index_match" if complete_hit else "incomplete_index_match"
    return LookupPlan(
        plan_version=PLAN_VERSION,
        platform=platform,
        status="hit" if complete_hit else "miss",
        action="populate" if complete_hit else "build",
        reason=reason,
        includes=includes,
        excludes=excludes,
        artifacts=matches,
    )


def archive_uri(backend: ArtifactBackend, archive: str) -> str:
    """Return the full location to record for a file of a run in a backend."""
    if isinstance(backend, S3Backend):
        return backend.output_root.artifact(archive).https_url
    if isinstance(backend, LocalDirectoryBackend):
        return (backend.base_path / archive).resolve().as_uri()
    raise CacheError(f"Cannot record locations for {type(backend).__name__}")


def parse_checksum(text: str, label: str, archive: str) -> str:
    """Read the SHA-256 from `.sha256sum` content: `<hash>` or `<hash> [*]<name>`."""
    fields = text.strip().split()
    require(bool(fields), f"Empty checksum file: {label}")
    checksum, *filenames = fields
    require(len(filenames) <= 1, f"Invalid checksum file: {label}")
    for filename in filenames:
        require(
            filename.removeprefix("*") == archive,
            f"Checksum filename mismatch: {label}",
        )
    return digest(checksum, label)


def read_checksum(path: Path, archive: str) -> str:
    """Read the SHA-256 from a `.sha256sum` file."""
    return parse_checksum(path.read_text(encoding="utf-8"), path.name, archive)


def collect_ci_run_entries(
    backend: ArtifactBackend,
    platform: str,
    repository: str,
    run_id: str,
    includes: list[str],
    excludes: list[str],
    epoch: str | None = None,
) -> CollectedRun:
    """Read the selected artifacts' fingerprints and checksums from a CI run.

    Only the small .fprint and .sha256sum files are downloaded, never the
    archives. An artifact without a fingerprint is skipped and reported, because
    some artifacts have none. A fingerprint without a checksum, or an invalid
    file, raises an error.
    """
    archives: dict[ArtifactId, str] = {}
    # Visit preferred archive suffixes first so they win if a run has several.
    for filename in sorted(
        backend.list_artifacts(),
        key=lambda f: (not f.endswith(ARTIFACT_EXTENSIONS[0]), f),
    ):
        parsed = ArtifactName.from_filename(filename)
        if parsed is not None:
            archives.setdefault(artifact_id_from_name(parsed), filename)
    entries: list[CacheEntry] = []
    skipped: list[SkippedArtifact] = []
    with tempfile.TemporaryDirectory(prefix="therock-cache-metadata-") as temp_dir:
        for artifact in select_artifacts(set(archives), includes, excludes):
            archive = archives[artifact]
            fingerprint_name = fingerprint_key(artifact)
            checksum_key = archive + ".sha256sum"
            if not backend.artifact_exists(fingerprint_name):
                skipped.append(
                    SkippedArtifact(artifact=artifact.stem, reason="no_fingerprint")
                )
                continue
            require(
                backend.artifact_exists(checksum_key),
                f"{artifact.stem} has a fingerprint but no checksum file {checksum_key}",
            )
            paths = {}
            for key in (fingerprint_name, checksum_key):
                paths[key] = Path(temp_dir) / key
                backend.download_artifact(key, paths[key])
            entry = CacheEntry(
                platform=platform,
                name=artifact.name,
                component=artifact.component,
                target=artifact.target,
                fingerprint=digest(
                    paths[fingerprint_name].read_text(encoding="utf-8").strip(),
                    fingerprint_name,
                ),
                fingerprint_uri=archive_uri(backend, fingerprint_name),
                epoch=epoch,
                provenance=Provenance(repository=repository, run_id=run_id),
                outputs=[
                    Output(
                        key=archive,
                        uri=archive_uri(backend, archive),
                        checksum_uri=archive_uri(backend, checksum_key),
                        digest=read_checksum(paths[checksum_key], archive),
                    )
                ],
            )
            check_output(entry.outputs[0], artifact)
            entries.append(entry)
    return CollectedRun(entries=entries, skipped=skipped)


def record_artifacts_from_ci_run(
    index: CacheIndex, new_entries: list[CacheEntry]
) -> tuple[CacheIndex, RecordSummary]:
    """Merge a CI run's entries into the index.

    An entry replaces the entry with the same platform, name, component, and
    target when its fingerprint differs. A matching fingerprint keeps the
    existing entry and its original provenance. Other entries are untouched.

    Components of one (platform, name, target) must share a fingerprint, in the
    new entries and in the merged result, so record all components of an
    artifact together. Return an updated index for the caller to save, leaving
    the supplied index unchanged.
    """
    for entry in new_entries:
        require(
            REPOSITORY.match(entry.provenance.repository) is not None,
            "repository must be owner/repository",
        )
        check_run_id(entry.provenance.run_id)
    summary = RecordSummary()
    kept = list(index.entries)
    to_add: list[CacheEntry] = []
    for entry in new_entries:
        same_artifact = [
            e
            for e in kept
            if (e.platform, e.artifact) == (entry.platform, entry.artifact)
        ]
        if any(e.fingerprint == entry.fingerprint for e in same_artifact):
            summary.unchanged += 1
            kept = [e for e in kept if e not in same_artifact or e.key == entry.key]
            continue
        kept = [e for e in kept if e not in same_artifact]
        to_add.append(entry)
        if same_artifact:
            summary.replaced += 1
        else:
            summary.added += 1
    merged = [*kept, *to_add]
    for group in {entry.group for entry in new_entries}:
        fingerprints = {e.fingerprint for e in merged if e.group == group}
        require(
            len(fingerprints) <= 1,
            f"Components of {group.name} ({group.target}) on {group.platform} "
            "would have different fingerprints; record all components together",
        )
    return (
        CacheIndex(schema_version=SCHEMA_VERSION, status=index.status, entries=merged),
        summary,
    )


def load_plan(path: Path) -> LookupPlan:
    """Read a lookup plan, keeping what populate needs.

    Locations and checksums are not taken from the plan: populate reads them
    from the index, so a stale or edited plan cannot redirect a copy.
    """
    plan_data = json.loads(path.read_text(encoding="utf-8"))
    try:
        require(
            type(plan_data["plan_version"]) is int
            and plan_data["plan_version"] == PLAN_VERSION,
            "Unsupported plan_version",
        )
        require(
            isinstance(plan_data["artifacts"], list), "Plan artifacts must be a list"
        )
        matches: list[ArtifactMatch] = []
        for match_data in plan_data["artifacts"]:
            status = text_field(match_data["status"], "status")
            require(status in ("hit", "miss"), f"Unsupported artifact status: {status}")
            fingerprint = match_data.get("fingerprint")
            require(
                status == "miss" or fingerprint is not None,
                "A hit in the plan must have a fingerprint",
            )
            matches.append(
                ArtifactMatch(
                    name=name_part(match_data["name"], "name"),
                    component=name_part(match_data["component"], "component"),
                    target=name_part(match_data["target"], "target"),
                    status=status,
                    reason=text_field(match_data["reason"], "reason"),
                    fingerprint=(
                        None
                        if fingerprint is None
                        else digest(fingerprint, "fingerprint")
                    ),
                )
            )
        complete_hit = bool(matches) and all(m.status == "hit" for m in matches)
        require(
            plan_data["status"] == ("hit" if complete_hit else "miss")
            and plan_data["action"] == ("populate" if complete_hit else "build"),
            "Plan summary disagrees with its artifact results",
        )
        return LookupPlan(
            plan_version=PLAN_VERSION,
            platform=text_field(plan_data["platform"], "platform"),
            status=text_field(plan_data["status"], "status"),
            action=text_field(plan_data["action"], "action"),
            reason=text_field(plan_data["reason"], "reason"),
            includes=list(plan_data.get("includes", [])),
            excludes=list(plan_data.get("excludes", [])),
            artifacts=matches,
        )
    except (KeyError, TypeError) as error:
        raise CacheError(f"Invalid plan structure in {path}: {error}") from error


class FileLocation(NamedTuple):
    """A file populate reads or copies: an S3 object, or a local file (tests)."""

    bucket: str = ""
    key: str = ""
    path: Path | None = None

    def __str__(self) -> str:
        if self.path is not None:
            return str(self.path)
        return f"s3://{self.bucket}/{self.key}"


class FileCopy(NamedTuple):
    source: FileLocation
    destination: FileLocation


@dataclass
class EntryFiles:
    """Where the files of one index entry come from and go to."""

    entry: CacheEntry
    # One archive and one checksum per output, in the order of `entry.outputs`.
    archives: list[FileCopy]
    checksums: list[FileCopy]
    fingerprint: FileCopy


def parse_location(location: str) -> FileLocation | None:
    """Return where a recorded URL points, or `None` if populate cannot copy it.

    Accepts `s3://<bucket>/<key>`, the public form
    `https://<bucket>.s3[.<region>].amazonaws.com/<key>`, and `file://` paths.
    The key is used as recorded: nothing about the CI layout is assumed.
    """
    # TODO(#8651): Support sources that are not in S3 (any other `https://` URL)
    # by downloading and uploading them, if the cache database records such
    # locations. Until then they fail with `unsupported_location`.
    uri = urlsplit(location)
    if uri.scheme == "file":
        return FileLocation(path=Path(url2pathname(uri.path)))
    if uri.scheme == "s3":
        bucket = uri.netloc
    else:
        host = S3_HOST.match(uri.netloc) if uri.scheme == "https" else None
        bucket = host["bucket"] if host else ""
    key = unquote(uri.path.lstrip("/"))
    if not bucket or not key:
        return None
    return FileLocation(bucket=bucket, key=key)


def destination_location(destination: ArtifactBackend, name: str) -> FileLocation:
    """Return where a file named `name` goes in the current run."""
    if isinstance(destination, S3Backend):
        return FileLocation(
            bucket=destination.bucket, key=f"{destination.s3_prefix}/{name}"
        )
    if isinstance(destination, LocalDirectoryBackend):
        return FileLocation(path=destination.base_path / name)
    raise CacheError(f"Cannot populate into {type(destination).__name__}")


def is_missing(error: Exception) -> bool:
    """Return whether a transfer failed because the source file does not exist."""
    if isinstance(error, FileNotFoundError):
        return True
    if isinstance(error, ClientError):
        code = error.response.get("Error", {}).get("Code")
        return code in ("404", "NoSuchKey", "NotFound")
    return False


def with_retries(operation: Callable[[], T]) -> T:
    """Run a transfer, retrying transient errors; a missing file is not retried."""
    attempts = 3
    base_delay_seconds = 2
    for attempt in range(attempts - 1):
        try:
            return operation()
        except TRANSFER_ERRORS as error:
            if is_missing(error):
                raise
            _delay_for_retry(base_delay_seconds * 2**attempt)
    return operation()


def file_exists(location: FileLocation, s3_client: BaseClient | None) -> bool:
    if location.path is not None:
        return location.path.is_file()
    try:
        s3_client.head_object(Bucket=location.bucket, Key=location.key)
    except ClientError as error:
        if is_missing(error):
            return False
        raise
    return True


def read_text(location: FileLocation, s3_client: BaseClient | None) -> str:
    """Read a small file: a checksum or a fingerprint.

    Content that is not UTF-8 is kept as replacement characters, so it fails
    the comparison with the index instead of raising.
    """
    if location.path is not None:
        data = location.path.read_bytes()
    else:
        response = s3_client.get_object(Bucket=location.bucket, Key=location.key)
        data = response["Body"].read()
    return data.decode("utf-8", errors="replace")


def copy_file(copy: FileCopy, s3_client: BaseClient | None) -> None:
    """Copy one file. In S3 this is a copy within S3; nothing is downloaded."""
    if copy.destination.path is not None:
        copy.destination.path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(copy.source.path, copy.destination.path)
    else:
        s3_client.copy(
            CopySource={"Bucket": copy.source.bucket, "Key": copy.source.key},
            Bucket=copy.destination.bucket,
            Key=copy.destination.key,
        )


def checksum_matches(text: str, output: Output) -> bool:
    try:
        return parse_checksum(text, output.checksum_uri, output.key) == output.digest
    except CacheError:
        # A checksum file that cannot be parsed is not a match.
        return False


def fingerprint_matches(text: str, entry: CacheEntry) -> bool:
    try:
        return digest(text.strip(), entry.fingerprint_uri) == entry.fingerprint
    except CacheError:
        return False


def find_source_problem(files: EntryFiles, s3_client: BaseClient | None) -> str | None:
    """Check an entry's files at their recorded locations.

    Return `"unavailable"`, `"checksum_mismatch"`, `"fingerprint_mismatch"`, or
    `None` when every archive exists and the checksum and fingerprint files
    match the index. Only the small checksum and fingerprint files are read.
    """
    try:
        for output, archive, checksum in zip(
            files.entry.outputs, files.archives, files.checksums
        ):
            if not with_retries(lambda: file_exists(archive.source, s3_client)):
                return "unavailable"
            text = with_retries(lambda: read_text(checksum.source, s3_client))
            if not checksum_matches(text, output):
                return "checksum_mismatch"
        text = with_retries(lambda: read_text(files.fingerprint.source, s3_client))
    except TRANSFER_ERRORS:
        return "unavailable"
    if not fingerprint_matches(text, files.entry):
        return "fingerprint_mismatch"
    return None


def select_group_entries(
    group: GroupKey, matches: list[ArtifactMatch], index: CacheIndex
) -> list[CacheEntry] | str:
    """Return the index entries of a hit group, or why the group is skipped.

    A group is all components with one name and target. It is reused as a whole
    or not at all, so every component must hit with one fingerprint, and the
    plan must name every component the index has for that fingerprint.
    """
    if any(match.status != "hit" for match in matches):
        return "group_not_a_hit"
    fingerprints = {match.fingerprint for match in matches}
    if len(fingerprints) != 1:
        return "inconsistent_group_fingerprints"
    (fingerprint,) = fingerprints

    entries_by_key = {entry.key: entry for entry in index.entries}
    entries: list[CacheEntry] = []
    for match in matches:
        key = CacheKey(
            platform=group.platform,
            artifact=ArtifactId(
                name=match.name, component=match.component, target=match.target
            ),
            fingerprint=fingerprint,
        )
        require(
            key in entries_by_key,
            f"{key.artifact.stem} is a hit in the plan but is not in the index; "
            "run lookup again with this index",
        )
        entries.append(entries_by_key[key])

    expected_components = {
        entry.component
        for entry in index.entries
        if entry.group == group and entry.fingerprint == fingerprint
    }
    if {entry.component for entry in entries} != expected_components:
        return "incomplete_group"
    return entries


def plan_file_copy(
    location: str, destination: ArtifactBackend, name: str
) -> FileCopy | None:
    """Return the copy of one recorded file, or `None` if it is unsupported.

    The destination name is the standard artifact file name, because fetch
    looks files up by name in the current run.
    """
    source = parse_location(location)
    if source is None:
        return None
    target = destination_location(destination, name)
    require(
        (source.path is None) == (target.path is None),
        f"Cannot copy from {location} to {target}; "
        "set THEROCK_LOCAL_STAGING_DIR for both or for neither",
    )
    same = (
        source.path.resolve() == target.path.resolve()
        if source.path is not None
        else source == target
    )
    require(not same, "Destination must differ from every source location")
    return FileCopy(source=source, destination=target)


def plan_entry_files(
    entry: CacheEntry, destination: ArtifactBackend
) -> EntryFiles | None:
    """List an entry's copies, or return `None` if a location is unsupported."""
    archives = [
        plan_file_copy(location=output.uri, destination=destination, name=output.key)
        for output in entry.outputs
    ]
    checksums = [
        plan_file_copy(
            location=output.checksum_uri,
            destination=destination,
            name=output.key + ".sha256sum",
        )
        for output in entry.outputs
    ]
    fingerprint = plan_file_copy(
        location=entry.fingerprint_uri,
        destination=destination,
        name=fingerprint_key(entry.artifact),
    )
    if fingerprint is None or None in archives or None in checksums:
        return None
    return EntryFiles(
        entry=entry, archives=archives, checksums=checksums, fingerprint=fingerprint
    )


def populate_artifacts_from_plan(
    plan: LookupPlan,
    index: CacheIndex,
    destination: ArtifactBackend,
    s3_client: BaseClient | None = None,
) -> PopulateResult:
    """Copy the artifact groups that hit in a plan into the destination.

    Each file is copied from the location recorded in the index, so hits can
    come from any number of CI runs without creating anything per run. One S3
    client is used for every transfer, the destination's unless one is given.

    The work runs in three phases, each over all groups in parallel:

    1. Check every hit group's sources (only checksum and fingerprint files are
       read).
    2. Copy the archives and checksums of the groups that passed.
    3. Copy the fingerprints of the groups whose archives were all copied, so a
       fingerprint in the destination means its archives are there.

    Groups that missed are skipped and left for the build. A group that cannot
    be fully copied is reported as failed, and nothing else depends on its files
    being present: callers must use the returned result, because a backend
    cannot delete a partial copy.
    """
    plan_groups: dict[GroupKey, list[ArtifactMatch]] = {}
    for match in plan.artifacts:
        group = GroupKey(platform=plan.platform, name=match.name, target=match.target)
        plan_groups.setdefault(group, []).append(match)

    outcomes: dict[GroupKey, tuple[str, str]] = {}
    work: dict[GroupKey, list[EntryFiles]] = {}
    for group, matches in plan_groups.items():
        selected = select_group_entries(group, matches, index)
        if isinstance(selected, str):
            outcomes[group] = ("skipped", selected)
            continue
        files = [plan_entry_files(entry, destination) for entry in selected]
        if None in files:
            outcomes[group] = ("failed", "unsupported_location")
        else:
            work[group] = files

    if work and s3_client is None and isinstance(destination, S3Backend):
        s3_client = destination.s3_client

    def check(group: GroupKey) -> str | None:
        for files in work[group]:
            problem = find_source_problem(files, s3_client)
            if problem is not None:
                return problem
        return None

    def copy(file_copy: FileCopy) -> bool:
        try:
            with_retries(lambda: copy_file(file_copy, s3_client))
        except TRANSFER_ERRORS as error:
            log(f"  !! Failed to copy {file_copy.source}: {error}", file=sys.stderr)
            return False
        return True

    # Files checked or copied at the same time.
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:

        def copy_all(copies: list[tuple[GroupKey, FileCopy]]) -> set[GroupKey]:
            """Copy files of several groups; return the groups with a failure."""
            copied = executor.map(copy, [file_copy for _, file_copy in copies])
            return {group for (group, _), ok in zip(copies, copied) if not ok}

        # 1. Check the sources of every hit group.
        verified: list[GroupKey] = []
        for group, problem in zip(work, executor.map(check, work)):
            if problem is None:
                verified.append(group)
            else:
                outcomes[group] = ("failed", f"source_{problem}")
        # 2. Archives and checksums of the verified groups.
        failed = copy_all(
            [
                (group, file_copy)
                for group in verified
                for files in work[group]
                for file_copy in files.archives + files.checksums
            ]
        )
        # 3. Fingerprints of the groups whose archives were all copied.
        failed |= copy_all(
            [
                (group, files.fingerprint)
                for group in verified
                if group not in failed
                for files in work[group]
            ]
        )

    for group in verified:
        outcomes[group] = (
            ("failed", "copy_failed")
            if group in failed
            else ("reused", "all_files_copied")
        )

    groups = [
        PopulateGroup(
            name=group.name,
            target=group.target,
            status=outcomes[group][0],
            reason=outcomes[group][1],
            artifacts=sorted(
                ArtifactId(name=m.name, component=m.component, target=m.target).stem
                for m in matches
            ),
        )
        for group, matches in plan_groups.items()
    ]
    reused = sum(group.status == "reused" for group in groups)
    if groups and reused == len(groups):
        status = "reused"
    elif reused:
        status = "partial"
    else:
        status = "none"
    return PopulateResult(
        result_version=RESULT_VERSION,
        platform=plan.platform,
        destination=destination.base_uri,
        status=status,
        groups=groups,
    )


def add_index_argument(parser: argparse.ArgumentParser) -> None:
    """Add the --index option shared by every subcommand."""
    parser.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX,
        help="Index file to use (default: prototype_artifact_cache_index.json)",
    )


def add_selection_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the arguments shared by record and lookup."""
    parser.add_argument(
        "include",
        nargs="*",
        help="Regular expressions of artifacts to include; one must match "
        f"(default: {' '.join(DEFAULT_INCLUDES)}; use '.' for all artifacts)",
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        help="Regular expressions of artifacts to exclude",
    )
    add_index_argument(parser)
    parser.add_argument(
        "--platform",
        choices=["linux", "windows"],
        default=os.getenv("THEROCK_PLATFORM", platform_module.system().lower()),
        help="Platform of the artifacts (default: THEROCK_PLATFORM or this platform)",
    )
    parser.add_argument(
        "--epoch",
        help="THEROCK_FPRINT_EPOCH to record, or to require when it is recorded",
    )


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Define and read command-line options."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    lookup_parser = subparsers.add_parser(
        "lookup", help="Write a hit/miss plan for the selected artifacts"
    )
    lookup_parser.add_argument(
        "--fingerprints-dir",
        type=Path,
        required=True,
        help="Directory with the build's .fprint files, e.g. build/artifacts",
    )
    lookup_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Where to write the reuse plan (JSON)",
    )
    add_selection_arguments(lookup_parser)
    lookup_parser.set_defaults(func=run_lookup)
    record_parser = subparsers.add_parser(
        "record", help="Import a CI run's fingerprints and checksums"
    )
    record_parser.add_argument(
        "--run-id", required=True, help="GitHub Actions workflow run ID to read"
    )
    record_parser.add_argument(
        "--run-github-repo",
        type=str,
        default=None,
        help="GitHub repository for --run-id in 'owner/repo' format (e.g. "
        f"'{DEFAULT_REPOSITORY}'). Defaults to GITHUB_REPOSITORY env var or "
        f"'{DEFAULT_REPOSITORY}'",
    )
    record_parser.add_argument(
        "--verbose",
        action="store_true",
        help="List every skipped artifact instead of only counting them",
    )
    add_selection_arguments(record_parser)
    record_parser.set_defaults(func=run_record)
    populate_parser = subparsers.add_parser(
        "populate", help="Copy the artifacts that hit in a plan into this run"
    )
    populate_parser.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="Plan written by lookup",
    )
    populate_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Where to write the result (JSON)",
    )
    populate_parser.add_argument(
        "--run-id",
        type=str,
        default=os.getenv("THEROCK_RUN_ID", os.getenv("GITHUB_RUN_ID", "local")),
        help="Run whose artifact location receives the copies (default: "
        "THEROCK_RUN_ID, GITHUB_RUN_ID, or 'local')",
    )
    add_index_argument(populate_parser)
    populate_parser.set_defaults(func=run_populate)
    return parser.parse_args(argv)


def run_record(args: argparse.Namespace) -> None:
    """Record the selected artifacts and report what changed."""
    check_run_id(args.run_id)
    index = (
        load_index(args.index)
        if args.index.exists()
        else CacheIndex(schema_version=SCHEMA_VERSION, status=INDEX_STATUS, entries=[])
    )
    repository = (
        args.run_github_repo or os.getenv("GITHUB_REPOSITORY") or DEFAULT_REPOSITORY
    )
    backend = _create_source_backend(
        platform=args.platform,
        source_run_id=args.run_id,
        source_repository=repository,
        local_staging_dir=None,
    )
    collected = collect_ci_run_entries(
        backend=backend,
        platform=args.platform,
        repository=repository,
        run_id=args.run_id,
        includes=args.include or list(DEFAULT_INCLUDES),
        excludes=args.exclude or [],
        epoch=args.epoch,
    )
    require(
        collected.entries, f"No artifacts with fingerprints found in run {args.run_id}"
    )
    updated_index, summary = record_artifacts_from_ci_run(
        index=index, new_entries=collected.entries
    )
    if args.verbose:
        for skipped in collected.skipped:
            log(f"Skipped {skipped.artifact}: {skipped.reason}")
    elif collected.skipped:
        reasons = sorted({skipped.reason for skipped in collected.skipped})
        log(
            f"Skipped {len(collected.skipped)} artifacts ({', '.join(reasons)}); "
            "use --verbose to list them"
        )
    if summary.changed:
        write_json(args.index, updated_index)
    log(
        f"Run {args.run_id} ({args.platform}): {summary.added} added, "
        f"{summary.replaced} replaced, {summary.unchanged} already indexed"
        + ("" if summary.changed else "; index unchanged")
    )


def run_lookup(args: argparse.Namespace) -> None:
    """Replace the reuse plan and report cache hits and misses."""
    require(
        args.output.resolve() != args.index.resolve(),
        "Plan output must not overwrite the index",
    )
    # Remove an old plan first: an unsuccessful lookup must not leave an
    # earlier hit in place for another step to consume.
    args.output.unlink(missing_ok=True)
    index = load_index(args.index)
    plan = lookup_artifacts_by_fingerprint(
        index=index,
        fingerprints_dir=args.fingerprints_dir,
        platform=args.platform,
        includes=args.include or list(DEFAULT_INCLUDES),
        excludes=args.exclude or [],
        epoch=args.epoch,
    )
    write_json(args.output, plan)
    hit_count = sum(match.status == "hit" for match in plan.artifacts)
    log(f"{plan.status.upper()} ({hit_count}/{len(plan.artifacts)} artifacts)")
    if not plan.artifacts:
        log(f"  No selected fingerprints in {args.fingerprints_dir}: {plan.reason}")
    for match in plan.artifacts:
        artifact = ArtifactId(
            name=match.name, component=match.component, target=match.target
        )
        source = f", run {match.provenance.run_id}" if match.provenance else ""
        log(f"  {artifact.stem}: {match.status.upper()} ({match.reason}{source})")
    log(f"Action: {plan.action}. Plan: {args.output}")


def run_populate(args: argparse.Namespace) -> None:
    """Replace the result and report which artifact groups were reused."""
    protected = {args.plan.resolve(), args.index.resolve()}
    require(
        args.output.resolve() not in protected,
        "Result output must not overwrite the plan or the index",
    )
    # Remove an old result first: a failed populate must not leave an earlier
    # `"reused"` in place for another step to consume.
    args.output.unlink(missing_ok=True)
    plan = load_plan(args.plan)
    index = load_index(args.index)
    destination = create_backend_from_env(run_id=args.run_id, platform=plan.platform)
    result = populate_artifacts_from_plan(
        plan=plan,
        index=index,
        destination=destination,
    )
    write_json(args.output, result)
    reused = sum(group.status == "reused" for group in result.groups)
    log(
        f"{result.status.upper()} ({reused}/{len(result.groups)} artifact groups) "
        f"in {result.destination}"
    )
    for group in result.groups:
        log(f"  {group.name}_{group.target}: {group.status.upper()} ({group.reason})")
    log(f"Result: {args.output}")


def main(argv: list[str] | None = None) -> int:
    """Run the selected command and return its exit status, reporting errors."""
    args = parse_arguments(argv)
    try:
        args.func(args)
        return 0  # Both cache hits and ordinary misses are successful queries.
    except (CacheError, json.JSONDecodeError, OSError, UnicodeError) as error:
        log(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
