#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Two-hop staging and S3 collection for machine-readable test outputs (#10152).

Architecture
------------
1. **Shard side (``test_component.yml``, ``permissions: contents: read``):**
   - ``prepare`` creates an empty per-job directory (``$RUNNER_TEMP/therock-test-outputs``)
     and exports ``THEROCK_TEST_OUTPUT_DIR`` via ``$GITHUB_ENV``. Component test
     runners translate this into component-owned variables (e.g.
     ``HIPDNN_TEST_OUTPUT_DIR``) so GPU test containers need no AWS/OIDC tokens.
   - ``stage`` runs after the test step (pass or fail). If the test wrote at
     least one regular file, ``stage`` writes ``provenance.json`` and emits
     ``has_outputs=true`` plus a run-unique ``artifact_name`` to ``$GITHUB_OUTPUT``
     for ``actions/upload-artifact``. Otherwise ``has_outputs=false`` is emitted
     and no artifact is uploaded.

2. **Collector side (``test_artifacts.yml``, ``id-token: write`` on CPU runner):**
   - ``pattern`` computes the ``actions/download-artifact`` glob for this
     ``(artifact_group, amdgpu_family, test_platform, attempt)`` invocation.
   - ``check-collected`` scans the downloaded artifacts directory for staged
     ``provenance.json`` files and sets ``has_shards=true/false`` so runs with no
     opted-in outputs skip ``boto3`` install and AWS credential setup.
   - ``collect`` validates every staged shard (rejecting symlinks and invalid
     path segments), binds ``run_id``, ``test_run_id``, ``release_type``, ``artifact_group``,
     ``amdgpu_family``, ``test_platform``, and ``attempt`` from trusted workflow
     inputs (confining writes to ``{prefix}/logs/tests/{group}/{family}/{platform}/...``),
     uploads each shard to S3 via ``WorkflowOutputRoot`` + ``StorageBackend``,
     and writes a combined summary table to ``$GITHUB_STEP_SUMMARY``.
"""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

THEROCK_DIR = Path(__file__).resolve().parent.parent.parent

# Add build_tools and github_actions to path for sibling imports.
sys.path.insert(0, os.fspath(THEROCK_DIR / "build_tools"))
sys.path.insert(0, os.fspath(THEROCK_DIR / "build_tools" / "github_actions"))

from _therock_utils.storage_backend import StorageBackend, create_storage_backend
from _therock_utils.workflow_outputs import WorkflowOutputRoot, _validate_path_segment
from github_actions_api import gha_append_step_summary, gha_set_env, gha_set_output

DEFAULT_SUBDIR_NAME = "therock-test-outputs"
ARTIFACT_NAME_PREFIX = "therock-test-outputs"
MAX_GHA_ARTIFACT_NAME_LEN = 240
PROVENANCE_FILENAME = "provenance.json"
PROVENANCE_SCHEMA_VERSION = 1
VALID_TEST_PLATFORMS = frozenset({"linux", "windows", "wsl"})
_UNSAFE_ARTIFACT_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def log(*args: object) -> None:
    print(*args)
    sys.stdout.flush()


@dataclass(frozen=True)
class TestOutputMetadata:
    """Provenance and path-routing metadata for one test job shard."""

    artifact_run_id: str
    test_run_id: str
    run_attempt: int
    repository: str
    sha: str
    ref: str
    release_type: str
    build_variant: str
    build_platform: str
    artifact_group: str
    amdgpu_family: str
    amdgpu_targets: str
    test_platform: str
    component: str
    test_type: str
    shard_index: int
    total_shards: int
    test_outcome: str


@dataclass(frozen=True)
class TrustedCollectorContext:
    """Trusted workflow-level parameters enforced by the S3 collector job."""

    artifact_run_id: str
    test_run_id: str
    run_attempt: int
    repository: str
    release_type: str
    build_platform: str
    artifact_group: str
    amdgpu_family: str
    test_platform: str


@dataclass(frozen=True)
class UploadedShardResult:
    """Summary of one shard uploaded to S3 by the collector."""

    component: str
    test_type: str
    shard_index: int
    total_shards: int
    file_count: int
    index_url: str


def resolve_build_platform(test_platform: str) -> str:
    """Map test runner platform ('linux', 'windows', 'wsl') to build prefix platform.

    WSL test jobs run against the Linux build's S3 prefix (``{run_id}-linux``)
    while recording ``wsl`` as their ``test_platform`` path segment.
    """
    normalized = test_platform.strip().lower()
    if normalized not in VALID_TEST_PLATFORMS:
        raise ValueError(
            f"Unsupported test_platform={test_platform!r}; "
            f"expected one of {sorted(VALID_TEST_PLATFORMS)}"
        )
    return "windows" if normalized == "windows" else "linux"


def _sanitize_artifact_token(value: str) -> str:
    cleaned = _UNSAFE_ARTIFACT_CHARS.sub("_", value.strip()).strip("_")
    if not cleaned:
        raise ValueError(f"Artifact name token became empty from {value!r}")
    return cleaned


def build_gha_artifact_family_prefix(
    *,
    artifact_group: str,
    amdgpu_family: str,
    test_platform: str,
    attempt: int,
) -> str:
    """Match only shards produced in this attempt, including on partial reruns."""
    resolved_family = _sanitize_artifact_token(amdgpu_family)
    resolved_group = _sanitize_artifact_token(artifact_group.strip() or amdgpu_family)
    resolved_platform = _sanitize_artifact_token(test_platform.strip().lower())
    return (
        f"{ARTIFACT_NAME_PREFIX}--{resolved_group}--"
        f"{resolved_family}--{resolved_platform}--attempt-{attempt}"
    )


def build_gha_artifact_name(
    *,
    artifact_group: str,
    amdgpu_family: str,
    test_platform: str,
    attempt: int,
    component: str,
    test_type: str,
    shard_index: int,
) -> str:
    """Build a GitHub Actions artifact name unique across a multi-arch CI run."""
    prefix = build_gha_artifact_family_prefix(
        artifact_group=artifact_group,
        amdgpu_family=amdgpu_family,
        test_platform=test_platform,
        attempt=attempt,
    )
    comp = _sanitize_artifact_token(component)
    tier = _sanitize_artifact_token(test_type.strip().lower() or "quick")
    name = f"{prefix}--{comp}--{tier}--shard-{shard_index}"
    if len(name) > MAX_GHA_ARTIFACT_NAME_LEN:
        raise ValueError(
            f"Generated artifact name exceeds {MAX_GHA_ARTIFACT_NAME_LEN} chars: {name!r}"
        )
    return name


def prepare_output_dir(output_dir: Path | None = None) -> Path:
    """Create a clean empty test output directory and export THEROCK_TEST_OUTPUT_DIR."""
    if output_dir is not None:
        target = output_dir.resolve()
    else:
        runner_temp = os.environ.get("RUNNER_TEMP", "")
        base_dir = Path(runner_temp) if runner_temp else Path(tempfile.gettempdir())
        target = (base_dir / DEFAULT_SUBDIR_NAME).resolve()

    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    gha_set_env({"THEROCK_TEST_OUTPUT_DIR": target})
    log(f"[INFO] Prepared empty test output directory: {target}")
    return target


def _ensure_no_symlinks(root_dir: Path) -> None:
    """Fail fast if *root_dir* or any entry inside it is a symbolic link."""
    if root_dir.is_symlink():
        raise ValueError(f"Refusing symlinked test output directory: {root_dir}")
    for current_root, dirnames, filenames in os.walk(root_dir, followlinks=False):
        current = Path(current_root)
        for name in [*dirnames, *filenames]:
            candidate = current / name
            if candidate.is_symlink():
                raise ValueError(
                    f"Refusing symlink inside test output directory: {candidate}"
                )


def list_test_output_files(input_dir: Path) -> list[Path]:
    """Return sorted regular files under *input_dir*, excluding root provenance.json."""
    if not input_dir.exists() or not input_dir.is_dir():
        return []
    _ensure_no_symlinks(input_dir)
    provenance_path = input_dir / PROVENANCE_FILENAME
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path != provenance_path
    )


def write_provenance_file(
    input_dir: Path,
    metadata: TestOutputMetadata,
    relative_files: list[str],
) -> Path:
    """Write ``provenance.json`` describing the run and shard path levels."""
    payload = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "artifact_run_id": metadata.artifact_run_id,
        "test_run_id": metadata.test_run_id,
        "run_attempt": metadata.run_attempt,
        "repository": metadata.repository,
        "sha": metadata.sha,
        "ref": metadata.ref,
        "release_type": metadata.release_type,
        "build_variant": metadata.build_variant,
        "build_platform": metadata.build_platform,
        "artifact_group": metadata.artifact_group,
        "amdgpu_family": metadata.amdgpu_family,
        "amdgpu_targets": metadata.amdgpu_targets,
        "test_platform": metadata.test_platform,
        "component": metadata.component,
        "test_type": metadata.test_type,
        "shard_index": metadata.shard_index,
        "total_shards": metadata.total_shards,
        "test_outcome": metadata.test_outcome,
        "files": relative_files,
    }
    provenance_path = input_dir / PROVENANCE_FILENAME
    provenance_path.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return provenance_path


def stage_shard_outputs(
    input_dir: Path,
    metadata: TestOutputMetadata,
) -> str | None:
    """Validate test-written files, write provenance.json, and emit GITHUB_OUTPUT.

    Returns:
        The GitHub Actions artifact name when files exist, else None.
    """
    files = list_test_output_files(input_dir)
    if not files:
        log(f"[INFO] No test output files found in {input_dir}. Skipping staging.")
        gha_set_output(
            {
                "has_outputs": "false",
                "file_count": "0",
                "artifact_name": "",
            }
        )
        return None

    rel_files = [p.relative_to(input_dir).as_posix() for p in files]
    write_provenance_file(input_dir, metadata, rel_files)
    artifact_name = build_gha_artifact_name(
        artifact_group=metadata.artifact_group,
        amdgpu_family=metadata.amdgpu_family,
        test_platform=metadata.test_platform,
        attempt=metadata.run_attempt,
        component=metadata.component,
        test_type=metadata.test_type,
        shard_index=metadata.shard_index,
    )
    log(
        f"[INFO] Staged {len(rel_files)} test output file(s) (+ {PROVENANCE_FILENAME}) "
        f"for artifact '{artifact_name}': {rel_files}"
    )
    gha_set_output(
        {
            "has_outputs": "true",
            "file_count": str(len(rel_files)),
            "artifact_name": artifact_name,
        }
    )
    return artifact_name


def discover_staged_shard_dirs(artifacts_dir: Path) -> list[Path]:
    """Find every downloaded shard directory containing a ``provenance.json``.

    Handles both multi-artifact extraction (``<artifacts_dir>/<name>/provenance.json``)
    and lone-artifact flat extraction (``<artifacts_dir>/provenance.json``).
    """
    if artifacts_dir.is_symlink():
        raise ValueError(f"Refusing symlinked artifacts directory: {artifacts_dir}")
    if not artifacts_dir.is_dir():
        return []

    # Only the artifact root contains routing metadata. Nested files with the
    # same name are component data. Validate links per shard before reading.
    def has_manifest(directory: Path) -> bool:
        manifest = directory / PROVENANCE_FILENAME
        return manifest.is_symlink() or manifest.is_file()

    if has_manifest(artifacts_dir):
        return [artifacts_dir]
    return sorted(
        child
        for child in artifacts_dir.iterdir()
        if child.is_symlink() or (child.is_dir() and has_manifest(child))
    )


def check_collected_dirs(artifacts_dir: Path) -> int:
    """Count staged shards in *artifacts_dir* and write ``has_shards`` to GITHUB_OUTPUT."""
    shard_dirs = discover_staged_shard_dirs(artifacts_dir)
    has_shards = len(shard_dirs) > 0
    log(f"[INFO] Found {len(shard_dirs)} staged shard(s) under {artifacts_dir}")
    gha_set_output(
        {
            "has_shards": "true" if has_shards else "false",
            "shard_count": str(len(shard_dirs)),
        }
    )
    return len(shard_dirs)


def _reconcile_shard_metadata(
    raw_provenance: dict[str, object],
    trusted: TrustedCollectorContext,
) -> TestOutputMetadata:
    """Validate shard provenance and enforce trusted workflow-level S3 routing fields."""
    if raw_provenance.get("schema_version") != PROVENANCE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported provenance schema_version={raw_provenance.get('schema_version')!r}"
        )

    if (
        raw_provenance.get("test_run_id") != trusted.test_run_id
        or raw_provenance.get("run_attempt") != trusted.run_attempt
    ):
        raise ValueError("Shard belongs to a different test run or attempt")

    component = _validate_path_segment(
        "component", str(raw_provenance.get("component", "")).strip()
    )
    test_type = _validate_path_segment(
        "test_type", str(raw_provenance.get("test_type", "")).strip().lower()
    )

    raw_shard = raw_provenance.get("shard_index")
    raw_total = raw_provenance.get("total_shards")
    if not isinstance(raw_shard, int) or isinstance(raw_shard, bool) or raw_shard < 1:
        raise ValueError(f"Invalid shard_index in provenance.json: {raw_shard!r}")
    if not isinstance(raw_total, int) or isinstance(raw_total, bool) or raw_total < 1:
        raise ValueError(f"Invalid total_shards in provenance.json: {raw_total!r}")

    return TestOutputMetadata(
        artifact_run_id=trusted.artifact_run_id,
        test_run_id=trusted.test_run_id,
        run_attempt=trusted.run_attempt,
        repository=trusted.repository,
        sha=str(raw_provenance.get("sha", "")).strip(),
        ref=str(raw_provenance.get("ref", "")).strip(),
        release_type=trusted.release_type,
        build_variant=str(raw_provenance.get("build_variant", "release")).strip()
        or "release",
        build_platform=trusted.build_platform,
        artifact_group=trusted.artifact_group,
        amdgpu_family=trusted.amdgpu_family,
        amdgpu_targets=str(raw_provenance.get("amdgpu_targets", "")).strip(),
        test_platform=trusted.test_platform,
        component=component,
        test_type=test_type,
        shard_index=raw_shard,
        total_shards=raw_total,
        test_outcome=str(raw_provenance.get("test_outcome", "unknown")).strip()
        or "unknown",
    )


def collect_and_upload_test_outputs(
    artifacts_dir: Path,
    trusted: TrustedCollectorContext,
    output_root: WorkflowOutputRoot,
    backend: StorageBackend,
    *,
    write_step_summary: bool = True,
) -> list[UploadedShardResult]:
    """Validate and upload all staged shards under *artifacts_dir* to S3."""
    shard_dirs = discover_staged_shard_dirs(artifacts_dir)
    if not shard_dirs:
        log(f"[INFO] No staged shards found in {artifacts_dir}. Nothing to upload.")
        return []

    # Validate before uploading so that two artifacts claiming the same
    # destination cannot overwrite each other. Neither claimant is trusted.
    prepared: dict[
        tuple[str, str, int], tuple[Path, TestOutputMetadata, int] | None
    ] = {}
    invalid = 0
    for shard_dir in shard_dirs:
        try:
            # Reject symlinks (including the manifest itself) before reading it.
            files = list_test_output_files(shard_dir)
            prov_path = shard_dir / PROVENANCE_FILENAME
            raw = json.loads(prov_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError(f"Expected JSON object in {prov_path}")
            metadata = _reconcile_shard_metadata(raw, trusted)
            if not files:
                log(f"[WARN] Shard {shard_dir} has no test output files; skipping.")
                continue

            key = (metadata.component, metadata.test_type, metadata.shard_index)
            if key in prepared:
                if prepared[key] is not None:
                    invalid += 1
                prepared[key] = None
                raise ValueError(
                    f"Duplicate staged shard {key!r}; rejecting all copies"
                )

            rel_files = [p.relative_to(shard_dir).as_posix() for p in files]
            write_provenance_file(shard_dir, metadata, rel_files)
            prepared[key] = (shard_dir, metadata, len(files))
        except (OSError, ValueError, RecursionError) as exc:
            invalid += 1
            log(f"[ERROR] Invalid test output shard {shard_dir.name!r}: {exc!r}")

    uploaded: list[UploadedShardResult] = []
    upload_failures = 0
    for shard in prepared.values():
        if shard is None:
            continue
        shard_dir, metadata, file_count = shard
        dest = output_root.test_outputs_dir(
            artifact_group=metadata.artifact_group,
            amdgpu_family=metadata.amdgpu_family,
            test_platform=metadata.test_platform,
            component=metadata.component,
            test_type=metadata.test_type,
            test_run_id=metadata.test_run_id,
            attempt=metadata.run_attempt,
            shard=metadata.shard_index,
        )
        index_url = output_root.test_outputs_index(
            artifact_group=metadata.artifact_group,
            amdgpu_family=metadata.amdgpu_family,
            test_platform=metadata.test_platform,
            component=metadata.component,
            test_type=metadata.test_type,
            test_run_id=metadata.test_run_id,
            attempt=metadata.run_attempt,
            shard=metadata.shard_index,
        ).https_url

        log(
            f"[INFO] Uploading {file_count} file(s) (+ {PROVENANCE_FILENAME}) "
            f"for {metadata.component} shard {metadata.shard_index}/{metadata.total_shards} "
            f"to {dest.s3_uri}"
        )
        try:
            count = backend.upload_directory(shard_dir, dest)
        except (OSError, RuntimeError, ValueError) as exc:
            upload_failures += 1
            log(f"[ERROR] Upload failed for {shard_dir.name!r}: {exc!r}")
            continue
        log(f"[INFO] Uploaded {count} file(s) → {index_url}")
        uploaded.append(
            UploadedShardResult(
                component=metadata.component,
                test_type=metadata.test_type,
                shard_index=metadata.shard_index,
                total_shards=metadata.total_shards,
                file_count=file_count,
                index_url=index_url,
            )
        )

    if write_step_summary and uploaded:
        lines = [
            f"### Uploaded Test Outputs (`{trusted.amdgpu_family}`, `{trusted.test_platform}`)",
            "",
            "| Component | Tier | Shard | Files | S3 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for item in uploaded:
            lines.append(
                f"| `{item.component}` | `{item.test_type}` | "
                f"{item.shard_index}/{item.total_shards} | {item.file_count} | "
                f"[index.html]({item.index_url}) |"
            )
        gha_append_step_summary("\n".join(lines) + "\n")

    # Report failures only after publishing links to all successful siblings.
    if upload_failures:
        raise RuntimeError(
            f"{upload_failures} shard upload(s) failed; {invalid} invalid"
        )
    if invalid:
        raise ValueError(f"Rejected {invalid} invalid test output shard(s)")
    return uploaded


def _build_stage_metadata_from_args(args: argparse.Namespace) -> TestOutputMetadata:
    test_platform = args.test_platform.strip().lower()
    build_platform = resolve_build_platform(test_platform)
    amdgpu_family = _validate_path_segment("amdgpu_family", args.amdgpu_family.strip())
    component = _validate_path_segment("component", args.component.strip())
    artifact_group = _validate_path_segment(
        "artifact_group", args.artifact_group.strip() or amdgpu_family
    )
    test_type = _validate_path_segment(
        "test_type", args.test_type.strip().lower() or "quick"
    )
    test_run_id = args.test_run_id.strip() or args.run_id.strip()

    if args.attempt < 1:
        raise ValueError(f"--attempt must be >= 1, got {args.attempt}")
    if args.shard < 1:
        raise ValueError(f"--shard must be >= 1, got {args.shard}")
    if args.total_shards < 1:
        raise ValueError(f"--total-shards must be >= 1, got {args.total_shards}")

    return TestOutputMetadata(
        artifact_run_id=args.run_id.strip(),
        test_run_id=test_run_id,
        run_attempt=args.attempt,
        repository=args.repository.strip(),
        sha=args.sha.strip(),
        ref=args.ref.strip(),
        release_type=args.release_type.strip() or "ci",
        build_variant=args.build_variant.strip() or "release",
        build_platform=build_platform,
        artifact_group=artifact_group,
        amdgpu_family=amdgpu_family,
        amdgpu_targets=args.amdgpu_targets.strip(),
        test_platform=test_platform,
        component=component,
        test_type=test_type,
        shard_index=args.shard,
        total_shards=args.total_shards,
        test_outcome=args.test_outcome.strip() or "unknown",
    )


def _build_trusted_context_from_args(
    args: argparse.Namespace,
) -> TrustedCollectorContext:
    test_platform = args.test_platform.strip().lower()
    build_platform = resolve_build_platform(test_platform)
    amdgpu_family = _validate_path_segment("amdgpu_family", args.amdgpu_family.strip())
    artifact_group = _validate_path_segment(
        "artifact_group", args.artifact_group.strip() or amdgpu_family
    )
    run_id = _validate_path_segment("run_id", args.run_id.strip())
    test_run_id = _validate_path_segment(
        "test_run_id", args.test_run_id.strip() or run_id
    )
    if args.attempt < 1:
        raise ValueError(f"--attempt must be >= 1, got {args.attempt}")

    return TrustedCollectorContext(
        artifact_run_id=run_id,
        test_run_id=test_run_id,
        run_attempt=args.attempt,
        repository=args.repository.strip() or "ROCm/TheRock",
        release_type=args.release_type.strip() or "ci",
        build_platform=build_platform,
        artifact_group=artifact_group,
        amdgpu_family=amdgpu_family,
        test_platform=test_platform,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Two-hop staging and S3 collection for machine-readable test outputs."
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    prepare_parser = subparsers.add_parser(
        "prepare",
        help="Create an empty per-job test output directory and set THEROCK_TEST_OUTPUT_DIR.",
    )
    prepare_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Explicit directory path to create (default: $RUNNER_TEMP/{DEFAULT_SUBDIR_NAME}).",
    )

    stage_parser = subparsers.add_parser(
        "stage",
        help="Write provenance.json when test outputs exist and emit GHA artifact outputs.",
    )
    stage_parser.add_argument("--input-dir", type=Path, required=True)
    stage_parser.add_argument(
        "--run-id",
        type=str,
        default=os.environ.get("ARTIFACT_RUN_ID")
        or os.environ.get("GITHUB_RUN_ID", ""),
    )
    stage_parser.add_argument(
        "--test-run-id",
        type=str,
        default=os.environ.get("GITHUB_RUN_ID", ""),
    )
    stage_parser.add_argument(
        "--release-type",
        type=str,
        default=os.environ.get("RELEASE_TYPE", "ci"),
    )
    stage_parser.add_argument(
        "--repository",
        type=str,
        default=os.environ.get("GITHUB_REPOSITORY", "ROCm/TheRock"),
    )
    stage_parser.add_argument(
        "--sha",
        type=str,
        default=os.environ.get("GITHUB_SHA", ""),
    )
    stage_parser.add_argument(
        "--ref",
        type=str,
        default=os.environ.get("GITHUB_REF", ""),
    )
    stage_parser.add_argument(
        "--artifact-group",
        type=str,
        default=os.environ.get("ARTIFACT_GROUP", ""),
    )
    stage_parser.add_argument(
        "--amdgpu-family",
        type=str,
        default=os.environ.get("AMDGPU_FAMILIES", ""),
    )
    stage_parser.add_argument(
        "--amdgpu-targets",
        type=str,
        default=os.environ.get("AMDGPU_TARGETS", ""),
    )
    stage_parser.add_argument(
        "--build-variant",
        type=str,
        default=os.environ.get("BUILD_VARIANT", "release"),
    )
    stage_parser.add_argument("--test-platform", type=str, required=True)
    stage_parser.add_argument(
        "--component",
        type=str,
        default=os.environ.get("TEST_COMPONENT", ""),
    )
    stage_parser.add_argument(
        "--test-type",
        type=str,
        default=os.environ.get("TEST_TYPE", "quick"),
    )
    stage_parser.add_argument(
        "--attempt",
        type=int,
        default=int(os.environ.get("GITHUB_RUN_ATTEMPT", "1") or "1"),
    )
    stage_parser.add_argument(
        "--shard",
        type=int,
        default=int(os.environ.get("SHARD_INDEX", "1") or "1"),
    )
    stage_parser.add_argument(
        "--total-shards",
        type=int,
        default=int(os.environ.get("TOTAL_SHARDS", "1") or "1"),
    )
    stage_parser.add_argument("--test-outcome", type=str, default="unknown")

    pattern_parser = subparsers.add_parser(
        "pattern",
        help="Emit the actions/download-artifact pattern for one family/platform.",
    )
    pattern_parser.add_argument("--artifact-group", type=str, default="")
    pattern_parser.add_argument("--amdgpu-family", type=str, required=True)
    pattern_parser.add_argument("--test-platform", type=str, required=True)
    pattern_parser.add_argument(
        "--attempt",
        type=int,
        default=int(os.environ.get("GITHUB_RUN_ATTEMPT", "1") or "1"),
    )

    check_collected_parser = subparsers.add_parser(
        "check-collected",
        help="Check whether downloaded artifacts contain any staged shards.",
    )
    check_collected_parser.add_argument("--artifacts-dir", type=Path, required=True)

    collect_parser = subparsers.add_parser(
        "collect",
        help="Validate staged shard artifacts and upload them to S3.",
    )
    collect_parser.add_argument("--artifacts-dir", type=Path, required=True)
    collect_parser.add_argument(
        "--run-id",
        type=str,
        default=os.environ.get("ARTIFACT_RUN_ID")
        or os.environ.get("GITHUB_RUN_ID", ""),
    )
    collect_parser.add_argument(
        "--test-run-id",
        type=str,
        default=os.environ.get("GITHUB_RUN_ID", ""),
    )
    collect_parser.add_argument(
        "--release-type",
        type=str,
        default=os.environ.get("RELEASE_TYPE", "ci"),
    )
    collect_parser.add_argument(
        "--repository",
        type=str,
        default=os.environ.get("GITHUB_REPOSITORY", "ROCm/TheRock"),
    )
    collect_parser.add_argument("--artifact-group", type=str, default="")
    collect_parser.add_argument("--amdgpu-family", type=str, required=True)
    collect_parser.add_argument("--test-platform", type=str, required=True)
    collect_parser.add_argument(
        "--attempt",
        type=int,
        default=int(os.environ.get("GITHUB_RUN_ATTEMPT", "1") or "1"),
    )
    collect_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Write to local staging directory instead of S3 (for local testing).",
    )
    collect_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log what would be uploaded without writing to S3.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "prepare":
        prepare_output_dir(args.output_dir)
        return 0

    if args.subcommand == "stage":
        if not args.run_id.strip():
            parser.error(
                "--run-id is required (or set $ARTIFACT_RUN_ID / $GITHUB_RUN_ID)"
            )
        metadata = _build_stage_metadata_from_args(args)
        stage_shard_outputs(args.input_dir, metadata)
        return 0

    if args.subcommand == "pattern":
        family_prefix = build_gha_artifact_family_prefix(
            artifact_group=args.artifact_group,
            amdgpu_family=args.amdgpu_family,
            test_platform=args.test_platform,
            attempt=args.attempt,
        )
        pattern = f"{family_prefix}--*"
        gha_set_output({"artifact_pattern": pattern})
        return 0

    if args.subcommand == "check-collected":
        check_collected_dirs(args.artifacts_dir)
        return 0

    if not args.run_id.strip():
        parser.error("--run-id is required (or set $ARTIFACT_RUN_ID / $GITHUB_RUN_ID)")

    trusted = _build_trusted_context_from_args(args)
    output_root = (
        WorkflowOutputRoot.for_local(
            run_id=trusted.artifact_run_id,
            platform=trusted.build_platform,
        )
        if args.output_dir is not None
        else WorkflowOutputRoot.from_workflow_run(
            run_id=trusted.artifact_run_id,
            platform=trusted.build_platform,
            github_repository=trusted.repository,
            release_type=trusted.release_type,
        )
    )
    backend = create_storage_backend(staging_dir=args.output_dir, dry_run=args.dry_run)
    collect_and_upload_test_outputs(
        artifacts_dir=args.artifacts_dir,
        trusted=trusted,
        output_root=output_root,
        backend=backend,
        write_step_summary=(args.output_dir is None and not args.dry_run),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
