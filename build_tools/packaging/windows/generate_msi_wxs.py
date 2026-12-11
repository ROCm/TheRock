#!/usr/bin/env python3
"""Generate WiX v4 .wxs files for ROCm Windows MSI installers.

Uses artifact archives (or a local build's artifact directories) as the source
of truth for which files each MSI package should include.  The artifact
manifest embedded in each archive already encodes the correct file set, so no
separate TOML descriptor or glob patterns are needed at generation time.

Usage
-----
List available packages:
    python generate_msi_wxs.py --list

Generate from CI artifacts (recommended):
    python generate_msi_wxs.py --package runtime --run-id <run-id>

Generate from a local build:
    python generate_msi_wxs.py --package runtime --build-root build/

The generated .wxs is compiled into an MSI by running:
    wix build <name>.wxs -arch x64 -o <name>.msi

The resulting MSI requires no user interaction (no UI sequences are defined),
making it suitable for scripted or enterprise deployments:
    msiexec /i <name>.msi /qn

Installation location
---------------------
The default install path is:
    C:\\Program Files\\AMD\\ROCm\\core-{major}.{minor}\\

Override at build time via --install-root, --product-dir, --version-dir.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
import uuid

# Only constructs XML; does not parse input.
import xml.etree.ElementTree as ET  # nosec B405
from dataclasses import dataclass, field
from pathlib import Path

from packaging.version import InvalidVersion, Version

# Add build_tools/ to sys.path so _therock_utils can be imported.
BUILD_TOOLS_DIR = Path(__file__).resolve().parent.parent.parent
if str(BUILD_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(BUILD_TOOLS_DIR))

from _therock_utils.artifacts import ArtifactCatalog, ArtifactName


# ---------------------------------------------------------------------------
# Package definitions
# ---------------------------------------------------------------------------


@dataclass
class PackageDef:
    """Definition of one distributable MSI package."""

    # Display name shown in Add/Remove Programs.
    product_name: str

    # Artifact names to include (matched against ArtifactName.name, e.g. "core-hip").
    artifacts: list[str]

    # Default output filename stem (without extension).
    output_stem: str

    # Versioned install subdirectory name. Formatted with the placeholders
    # {version} (X.Y.Z), {major}, and {minor}.
    install_subdir: str

    # Base namespace GUID for this package. The actual MSI UpgradeCode is derived
    # per-major.minor as uuid5(upgrade_code, "major.minor") (see upgrade_code_for),
    # so e.g. 10.2 and 10.3 get distinct UpgradeCodes and install side by side,
    # while builds within one major.minor share an UpgradeCode and upgrade in
    # place. This base GUID is a namespace, never emitted as an UpgradeCode
    # directly; it must never change.
    upgrade_code: str

    # WiX Feature Id and Title for the primary feature.
    feature_id: str
    feature_title: str

    # One-line description for --list output.
    description: str

    # Per-artifact file include overrides. Keys are artifact names; values are
    # glob patterns passed to ArtifactCatalog as includes, restricting which
    # files are collected from that artifact. Artifacts not listed are
    # collected without restriction.
    per_artifact_includes: dict[str, list[str]] = None

    # DLL filenames to install into the Windows System32 directory as an
    # opt-in (LEGACY_SYSTEM32_INSTALL=1) "legacy install" feature (for
    # applications that load ROCm DLLs from System32 rather than PATH). Current
    # runtime DLLs are
    # resolved from the extracted artifacts; the legacy driver-supplied DLLs
    # (amdhip64_6.dll, amd_comgr_2.dll) come from the rocm-systems source
    # checkout (see resolve_legacy_dlls). This script does not fetch any of
    # them. Empty means the package emits no System32 install feature.
    legacy_system32_dlls: list[str] = None

    def __post_init__(self):
        if self.per_artifact_includes is None:
            self.per_artifact_includes = {}
        if self.legacy_system32_dlls is None:
            self.legacy_system32_dlls = []


# Keys are the --package selector values.
PACKAGES: dict[str, PackageDef] = {
    "runtime": PackageDef(
        description="ROCm runtime redistributable (HIP runtime + amd_comgr.dll)",
        product_name="AMD ROCm Runtime",
        artifacts=[
            "core-hip",  # HIP runtime DLLs (amdhip64_7, hiprtc*) — lib component only
            "core-kpack",  # Kernel package support (rocm_kpack.dll)
            "amd-llvm",  # comgr only — see per_artifact_includes
        ],
        output_stem="amdrocm-runtime",
        install_subdir="core-{major}.{minor}",
        upgrade_code="C3D4E5F6-A7B8-9012-CDEF-123456789012",
        feature_id="ROCmRuntime",
        feature_title="AMD ROCm Runtime",
        per_artifact_includes={
            "amd-llvm": ["bin/amd_comgr.dll"],
        },
        legacy_system32_dlls=[
            "amdhip64_6.dll",  # ROCm 6.x HIP compat runtime (from AMD driver)
            "amdhip64_7.dll",  # current HIP runtime
            "amd_comgr.dll",  # code object manager
            "amd_comgr_2.dll",  # comgr v2 compat (from AMD driver)
            "rocm_kpack.dll",  # kernel package support
        ],
    ),
    "core": PackageDef(
        description="ROCm core runtime redistributable (ROCR, HIP, AMDsmi, OpenCL)",
        product_name="AMD ROCm Core Runtime",
        artifacts=[
            "core-runtime",  # ROCR-Runtime + rocminfo
            "core-hip",  # HIP runtime DLLs (amdhip64_7, hiprtc*) — lib component only
            "core-kpack",  # Kernel package support (rocm_kpack.dll)
            "core-hipinfo",  # Windows-only: bin/hipInfo*
            "core-amdsmi",  # AMD System Management Interface
            "core-ocl-icd",  # OpenCL ICD loader (bin/OpenCL.dll on Windows)
        ],
        output_stem="amdrocm-core",
        install_subdir="core-{major}.{minor}",
        upgrade_code="A1B2C3D4-E5F6-7890-ABCD-EF1234567890",
        feature_id="ROCmCore",
        feature_title="AMD ROCm Core Runtime",
    ),
}


# Only collect the lib component. On Windows, DLLs live in bin/ which the
# artifact TOML classifies as "run", but the run component also contains dev
# tools (hipcc_cmake_linker_helper, hipdemangleatp, hrr-playback.exe) that
# don't belong in a runtime redistributable. The lib component contains the
# actual DLLs (amdhip64_7.dll, hiprtc*.dll) plus lib/ and share/ metadata.
PACKAGE_COMPONENTS: set[str] = {"lib"}

STANDARD_DIR_TOKENS: set[str] = {
    "ProgramFilesFolder",
    "ProgramFiles64Folder",
    "SystemFolder",
    "System64Folder",
    "WindowsFolder",
    "TempFolder",
    "DesktopFolder",
    "AppDataFolder",
    "LocalAppDataFolder",
    "CommonAppDataFolder",
}

# The only install root whose protection (admin-write-only ACL) we can vouch for
# at generate time. Adding a directory to the machine PATH is only safe when that
# directory is not writable by a lower-privileged user — otherwise the entry
# becomes a DLL/exe planting slot (CWE-427). ProgramFiles64Folder is the default
# and is admin-only by default ACL; custom --install-root values (absolute paths,
# or user-writable tokens like TempFolder/LocalAppDataFolder) have an unknown or
# user-writable ACL, so the PATH entry is skipped for them. See
# add_path_registration.
PROTECTED_DEFAULT_ROOT = "ProgramFiles64Folder"


# ---------------------------------------------------------------------------
# Artifact download, extraction, and file collection
# ---------------------------------------------------------------------------


def fetch_artifacts(
    run_id: str,
    dest_dir: Path,
    run_github_repo: str | None = None,
) -> Path:
    """Fetch generic (host) artifacts for a CI run into dest_dir/artifacts.

    Delegates to build_tools/artifact_manager.py (the shared artifact-fetch
    tool, as build_tarballs.py does) rather than reimplementing download and
    extraction. It resolves the S3 bucket from the run id, downloads the generic
    (host) lib-component artifacts, and extracts each archive to
        dest_dir/artifacts/{name}_{component}_{family}/
    with an artifact_manifest.txt that ArtifactCatalog reads. The package's
    ArtifactCatalog filter selects only the artifacts it needs from that set.

    Downloads and extractions are cached under dest_dir so repeat runs reuse
    them. Returns the dest_dir/artifacts directory.
    """
    # Cache the downloaded .tar.zst archives (the expensive part) across runs.
    # extract mode re-extracts each run; artifact_manager only supports its
    # extraction cache in --flatten mode, which is not the per-artifact layout
    # ArtifactCatalog reads.
    download_cache = dest_dir / "_downloads"
    # Only the lib component is packaged today (PACKAGE_COMPONENTS); exclude the
    # rest so the fetch stays small. Additional components can be pulled in once
    # more MSI packages are scoped.
    exclude_components = sorted(
        {"run", "dev", "dbg", "sys", "doc", "test"} - PACKAGE_COMPONENTS
    )
    cmd = [
        sys.executable,
        str(BUILD_TOOLS_DIR / "artifact_manager.py"),
        "fetch",
        f"--run-id={run_id}",
        # MSI packaging is Windows-only; never fetch other platforms' artifacts.
        "--platform=windows",
        "--stage=all",
        "--generic-only",
        f"--exclude-components={','.join(exclude_components)}",
        f"--output-dir={dest_dir}",
        f"--download-cache-dir={download_cache}",
    ]
    if run_github_repo:
        cmd.append(f"--run-github-repo={run_github_repo}")
    print(f"Fetching artifacts for run {run_id} (windows) ...")
    subprocess.run(cmd, check=True)
    return dest_dir / "artifacts"


def collect_files_from_catalog(
    artifact_dir: Path,
    pkg_def: "PackageDef",
) -> list[tuple[Path, Path]]:
    """Return a sorted, deduplicated list of (install_rel, source) pairs.

    Reads artifact_manifest.txt files from extracted artifact subdirectories
    in artifact_dir, filters to the package's artifact names and the packaged
    components (PACKAGE_COMPONENTS), and enumerates files directly.

    install_rel: flat path relative to the install root (e.g. bin/amdhip64.dll)
    source:      absolute path to the file on disk (for WiX Source=)
    """
    if not artifact_dir.is_dir():
        print(
            f"Warning: artifact directory not found: {artifact_dir}\n"
            "Run a Windows build or provide --run-id.",
            file=sys.stderr,
        )
        return []

    artifact_set = set(pkg_def.artifacts)
    overrides = pkg_def.per_artifact_includes  # {artifact_name: [glob, ...]}

    # Artifacts with per-artifact include overrides get their own catalog so
    # the include patterns are scoped to just those artifacts.
    # All other artifacts share a single unrestricted catalog.
    restricted = {name for name in artifact_set if name in overrides}
    unrestricted = artifact_set - restricted

    seen: dict[str, Path] = {}

    def _collect_catalog(catalog: "ArtifactCatalog") -> None:
        for relpath, direntry in catalog.pm.matches():
            if direntry.is_dir():
                continue
            if relpath not in seen:
                seen[relpath] = Path(direntry.path)

    if unrestricted:

        def _filter_unrestricted(name: ArtifactName) -> bool:
            return name.name in unrestricted and name.component in PACKAGE_COMPONENTS

        catalog = ArtifactCatalog(artifact_dir, filter=_filter_unrestricted)
        _collect_catalog(catalog)

    for artifact_name in restricted:
        includes = overrides[artifact_name]

        def _filter_restricted(name: ArtifactName, _a=artifact_name) -> bool:
            return name.name == _a and name.component in PACKAGE_COMPONENTS

        catalog = ArtifactCatalog(
            artifact_dir, filter=_filter_restricted, includes=includes
        )
        _collect_catalog(catalog)

    if not seen:
        print(
            f"Warning: no matching artifacts found in {artifact_dir}",
            file=sys.stderr,
        )
        return []

    return sorted((Path(r), s) for r, s in seen.items())


def resolve_legacy_dlls(
    artifact_dir: Path,
    dll_names: list[str],
    repo_root: Path,
) -> list[tuple[str, Path]]:
    """Resolve the System32 install feature's DLLs to concrete source paths.

    Each name is searched for (by basename) first among the extracted
    artifacts in artifact_dir, then in the rocm-systems source checkout at
    shared/amdgpu-windows-interop/legacy/. The current runtime DLLs
    (amdhip64_7.dll, amd_comgr.dll, rocm_kpack.dll) come from the artifacts;
    only the legacy driver-supplied DLLs (amdhip64_6.dll, amd_comgr_2.dll) live
    in that source dir, where the build's DVC pull materializes them — this
    script does not fetch them; their presence is a prerequisite for including
    them in the MSI.

    Returns a list of (dll_name, source_path). Their presence is a
    prerequisite, so a DLL that cannot be found in either location is a fatal
    error (the MSI must not silently ship without its declared System32 DLLs).
    """
    if not dll_names:
        return []

    legacy_fallback = (
        repo_root / "rocm-systems" / "shared" / "amdgpu-windows-interop" / "legacy"
    )
    resolved: list[tuple[str, Path]] = []
    for name in dll_names:
        found: Path | None = None
        if artifact_dir.is_dir():
            for candidate in artifact_dir.rglob(name):
                if candidate.is_file():
                    found = candidate
                    break
        if found is None:
            fallback = legacy_fallback / name
            if fallback.is_file():
                found = fallback
        if found is None:
            raise FileNotFoundError(
                f"System32 DLL not found: {name} "
                f"(searched {artifact_dir} and {legacy_fallback}). "
                "These DLLs are a prerequisite; ensure the artifacts and the "
                "rocm-systems DVC files are present (e.g. run fetch_sources.py "
                "--dvc-projects rocm-systems)."
            )
        resolved.append((name, found))
    return resolved


# ---------------------------------------------------------------------------
# Stable WiX element ID generation
# ---------------------------------------------------------------------------


def make_id(path: Path, prefix: str) -> str:
    """Return a stable, WiX-legal element ID derived from a relative file path.

    WiX v4 requires alphanumeric or underscore characters only, max 72 chars.
    Only ASCII alphanumerics are kept; every other character (dashes, spaces,
    dots, non-ASCII/unicode letters) is replaced with an underscore.  An
    8-hex-digit SHA-256 digest of the normalized path is appended to prevent
    collisions after sanitization (e.g. foo-bar vs foo_bar, or café vs cafe,
    would otherwise collide).  The digest is deterministic across runs.
    """
    safe = "".join(
        c if (c.isascii() and c.isalnum()) or c == "_" else "_"
        for c in str(path).replace("\\", "/")
    )
    h = hashlib.sha256(str(path).encode()).hexdigest()[:8]
    return f"{prefix}_{safe}"[:55] + f"_{h}"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _read_rocm_version(repo_root: Path) -> str:
    version_file = repo_root / "version.json"
    try:
        data = json.loads(version_file.read_text())
        return data["rocm-version"]
    except (OSError, KeyError, json.JSONDecodeError):
        return "7.0.0"


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).parent
    repo_root = script_dir.parent.parent.parent
    default_build = repo_root / "build"
    default_version = _read_rocm_version(repo_root)

    parser = argparse.ArgumentParser(
        description="Generate WiX v4 .wxs files for ROCm Windows MSI installers.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--package",
        metavar="NAME",
        choices=list(PACKAGES),
        help="Package to generate. Use --list to see available packages.",
    )
    parser.add_argument(
        "--packages",
        metavar="NAME[,NAME...]",
        default=None,
        help=(
            "Comma-separated list of packages to generate in one invocation "
            "(e.g. 'runtime,core'). Choices are the same as --package. "
            "Mutually exclusive with --package. With more than one package, "
            "--output-dir is required (--output names a single file)."
        ),
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available package names and exit.",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Path to a directory of already-extracted artifacts. When set, "
            "the generator uses these artifacts directly and skips any fetch "
            "(--run-id and --build-root are ignored). Use this when the "
            "workflow fetches artifacts in a dedicated step before calling "
            "the generator."
        ),
    )
    parser.add_argument(
        "--run-id",
        default=None,
        metavar="RUN_ID",
        help=(
            "GitHub Actions run id to fetch artifacts from. When set, artifacts "
            "are fetched via build_tools/artifact_manager.py into "
            "--artifacts-cache-dir and used instead of --build-root. The S3 "
            "bucket is resolved from the run id; public artifacts need no "
            "credentials. Example: 27315369389"
        ),
    )
    parser.add_argument(
        "--run-github-repo",
        default=None,
        metavar="OWNER/REPO",
        help=(
            "Repository that owns --run-id (for fork runs). " "Default: ROCm/TheRock."
        ),
    )
    parser.add_argument(
        "--artifacts-cache-dir",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Directory for downloaded and extracted artifacts when using "
            "--run-id. Defaults to <script-dir>/artifact-cache. "
            "Reuse this dir across runs to avoid re-downloading."
        ),
    )
    parser.add_argument(
        "--build-root",
        type=Path,
        default=default_build,
        metavar="PATH",
        help=(
            "CMake build directory. Artifacts are read from <build-root>/artifacts/. "
            f"Default: {default_build}. Ignored when --run-id is set."
        ),
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=repo_root,
        metavar="PATH",
        help=(
            "TheRock repo root. Used to locate the rocm-systems source checkout "
            "for the legacy driver DLLs (shared/amdgpu-windows-interop/legacy). "
            f"Default: {repo_root}."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Destination path for the generated .wxs file. Names a single file, "
            "so it cannot be combined with --output-dir or multiple packages. "
            "Default: <script-dir>/<output-stem>-<version>.wxs"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Directory to write generated .wxs files into, each named "
            "<output-stem>-<version>.wxs from the package definition and "
            "--display-version (so callers need not compute the filename). "
            "Mutually exclusive with --output; required "
            "when generating more than one package."
        ),
    )
    parser.add_argument(
        "--install-root",
        default="ProgramFiles64Folder",
        metavar="ROOT",
        help=(
            "Where to root the install tree. Accepts a Windows Installer "
            "standard-directory token (e.g. ProgramFiles64Folder) or an "
            "absolute path (e.g. C:\\AMD). Default: ProgramFiles64Folder "
            "(64-bit C:\\Program Files; ProgramFilesFolder is the 32-bit "
            "C:\\Program Files (x86) and is wrong for x64 ROCm)."
        ),
    )
    parser.add_argument(
        "--product-dir",
        default="AMD",
        metavar="NAME",
        help="First subdirectory under --install-root. Default: AMD",
    )
    parser.add_argument(
        "--version-dir",
        default="ROCm",
        metavar="NAME",
        help="Second subdirectory under --product-dir. Default: ROCm",
    )
    parser.add_argument(
        "--package-version",
        default=default_version,
        metavar="X.Y.Z",
        help=(f"MSI version string. Default: {default_version} (from version.json)"),
    )
    parser.add_argument(
        "--display-version",
        default=default_version,
        metavar="X.Y.Z",
        help=(
            "Human-facing ROCm version (e.g. 10.3.0rc1 or 10.3.0.dev0+<sha>). "
            "Names the output file; only its release segment X.Y.Z is written "
            "inside the MSI (summary, Add/Remove Programs comments, discovery "
            f"registry key). Default: {default_version} (from version.json). "
            "Unlike --package-version it need not be a numeric MSI version."
        ),
    )

    args = parser.parse_args()

    if args.list:
        print("Available packages:")
        for name, pkg in PACKAGES.items():
            print(f"  {name:<20} {pkg.description}")
        sys.exit(0)

    # --package and --packages are mutually exclusive; exactly one is required.
    if args.package and args.packages:
        parser.error("use either --package or --packages, not both")
    if not args.package and not args.packages:
        parser.error("--package or --packages is required (use --list to see options)")

    # Normalize to a validated, de-duplicated list preserving first-seen order.
    if args.packages:
        names = [p.strip() for p in args.packages.split(",") if p.strip()]
        if not names:
            parser.error("--packages was empty")
        invalid = [n for n in names if n not in PACKAGES]
        if invalid:
            parser.error(
                f"invalid package(s): {', '.join(invalid)} "
                f"(choose from {', '.join(PACKAGES)})"
            )
        seen: set[str] = set()
        args.package_list = [n for n in names if not (n in seen or seen.add(n))]
    else:
        args.package_list = [args.package]

    # --output names a single file: it cannot combine with --output-dir or with
    # more than one package.
    if args.output is not None and args.output_dir is not None:
        parser.error("--output and --output-dir are mutually exclusive")
    if args.output is not None and len(args.package_list) > 1:
        parser.error(
            "--output takes a single file; use --output-dir with multiple packages"
        )

    if args.artifacts_cache_dir is None:
        args.artifacts_cache_dir = script_dir / "artifact-cache"

    # Where build_all() writes when neither --output nor --output-dir is given.
    args.default_output_dir = script_dir

    return args


# ---------------------------------------------------------------------------
# WXS builder
# ---------------------------------------------------------------------------

# WiX v4 schema namespace. Every generated element is Clark-notation qualified
# with it (ElementTree's convention for namespaced tags).
WXS_NS = "http://wixtoolset.org/schemas/v4/wxs"


def _tag(name: str) -> str:
    """Return the namespace-qualified form of a WiX element name."""
    return f"{{{WXS_NS}}}{name}"


def _stable_guid(*parts: str) -> str:
    """Return a deterministic upper-case GUID derived from the given parts.

    Using uuid5 over a fixed namespace keeps component GUIDs stable across runs
    for the same logical identity, which Windows Installer requires for correct
    upgrade and repair behavior.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "/".join(parts))).upper()


def discovery_registry_key(major: str, minor: str) -> str:
    """Return the shared SDK-discovery registry subkey for a ROCm major.minor.

    The single source of truth for the per-version, package-agnostic key
    ``Software\\AMD\\ROCm\\{major}.{minor}`` written by add_discovery_registry
    (Windows packaging RFC, #3973). Consumers that need to locate ROCm (e.g.
    the install test) import this so the written and read key cannot drift
    apart.
    """
    return f"Software\\AMD\\ROCm\\{major}.{minor}"


def parse_major_minor(version: str) -> tuple[str, str]:
    """Return ``(major, minor)`` from a dotted version like ``10.2.0``.

    Raises ``ValueError`` on a version without at least major and minor
    components. The MSI install path and discovery key are both scoped to
    ``major.minor``, so consumers (the generator and the install test) share
    this parse to stay consistent.
    """
    parts = version.split(".")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise ValueError(f"version must be at least major.minor (got {version!r})")
    return parts[0], parts[1]


def upgrade_code_for(package: PackageDef, version: str) -> str:
    """Return the per-major.minor MSI UpgradeCode for ``package`` at ``version``.

    Derived deterministically as uuid5(package base GUID, "major.minor"), so a
    given major.minor always maps to the same UpgradeCode (builds upgrade in
    place) while different major.minor values map to different UpgradeCodes
    (distinct products that coexist, e.g. ROCm 10.2 alongside 10.3). Formatted
    uppercase inside braces, as WiX expects.
    """
    major, minor = parse_major_minor(version)
    namespace = uuid.UUID(package.upgrade_code)
    derived = uuid.uuid5(namespace, f"{major}.{minor}")
    return "{" + str(derived).upper() + "}"


def msi_file_version(display_version: str) -> str:
    """Return a filename-safe version string from a display version.

    PEP 440 local identifiers (the ``+<sha>`` suffix) contain characters that
    can confuse msiexec path parsing. For dev builds this converts
    ``10.3.0.dev0+57fb8b55d6ed...`` to ``10.3.0.dev-57fb8b55`` (short SHA,
    dash-separated). Release and nightly versions are returned unchanged.
    """
    if "+" not in display_version:
        return display_version
    base, local = display_version.split("+", 1)
    # Strip trailing numeric suffix from the pre-release tag (e.g. .dev0 -> .dev)
    base = re.sub(r"\.dev\d+$", ".dev", base)
    return f"{base}-{local[:8]}"


def base_version(display_version: str) -> str:
    """Return the release segment (``X.Y.Z``) of a ROCm display version.

    Strips pre-release, dev, and local tags: ``10.3.0rc1``, ``10.3.0a20261202``
    and ``10.3.0.dev0+<sha>`` all give ``10.3.0``. Besides the numeric
    ProductVersion this is the only version string written INSIDE the MSI, so a
    release candidate and the release promoted from it are byte-identical and
    promotion is a filename rename. The flavour lives in the filename only (see
    msi_file_version). Raises ValueError for a string that is not PEP 440.
    """
    try:
        return Version(display_version).base_version
    except InvalidVersion as e:
        raise ValueError(
            f"display version is not a PEP 440 version: {display_version!r}"
        ) from e


def expected_msi_filename(package: str, version: str) -> str:
    """Return the MSI filename the generator writes for ``package``.

    The generator names each package's output ``<output_stem>-<version>.msi``;
    the install test and download script import this so they look for the same
    filename the build produced, without duplicating the stem-to-filename rule.
    """
    try:
        return f"{PACKAGES[package].output_stem}-{msi_file_version(version)}.msi"
    except KeyError as e:
        raise ValueError(
            f"unknown package {package!r}; choose from {', '.join(PACKAGES)}"
        ) from e


def install_subdir_for(package: str, version: str) -> str:
    """Return the versioned install subdirectory name for ``package``.

    Expands the package's ``install_subdir`` template (e.g. ``core-{major}.{minor}``)
    the same way resolve_install_layout does, so the install test derives the
    install location from the same rule the generator uses.
    """
    major, minor = parse_major_minor(version)
    return PACKAGES[package].install_subdir.format(
        version=version, major=major, minor=minor
    )


@dataclass
class PackageInputs:
    """Everything gathered from disk before any WiX XML is emitted.

    files:       (install_rel, source) payload pairs for the primary feature.
    legacy_dlls: (dll_name, source) pairs for the legacy System32 feature.
    """

    package: PackageDef
    version: str
    display_version: str
    files: list[tuple[Path, Path]]
    legacy_dlls: list[tuple[str, Path]]


@dataclass
class InstallLayout:
    """Resolved install location, split into the pieces WiX needs.

    subdir_name is the final versioned path segment (e.g. "core-7.15"); major
    and minor are the parsed version components used to expand registry keys.
    """

    install_root: str
    product_dir: str
    version_dir: str
    version: str
    display_version: str
    subdir_name: str
    major: str
    minor: str

    @property
    def uses_standard_dir(self) -> bool:
        """True when install_root is a Windows Installer standard-directory token."""
        return self.install_root in STANDARD_DIR_TOKENS

    @property
    def display_path(self) -> str:
        """Human-readable install path for logging."""
        return (
            f"[{self.install_root}]\\{self.product_dir}"
            f"\\{self.version_dir}\\{self.subdir_name}\\"
        )


@dataclass
class WixDocument:
    """A WiX document under construction.

    Holds the <Wix> root, the <Package> element, and the leaf <Directory
    Id="InstallDir"> that payload components hang off of. `directory_cache`
    deduplicates on-demand payload subdirectories by their POSIX path.
    """

    root: ET.Element
    package: ET.Element
    install_dir: ET.Element = None
    directory_cache: dict[str, ET.Element] = field(default_factory=dict)


def resolve_artifact_dir(args: argparse.Namespace) -> Path:
    """Return the directory of extracted artifacts for the selected source.

    Resolution order:
      1. --artifact-dir: caller already fetched; use as-is (no network I/O).
      2. --run-id: fetch from S3 via artifact_manager.py.
      3. --build-root: local CMake build tree.

    Callers that build several packages should resolve this once and reuse it.
    """
    if getattr(args, "artifact_dir", None) is not None:
        return args.artifact_dir
    if args.run_id:
        return fetch_artifacts(
            run_id=args.run_id,
            dest_dir=args.artifacts_cache_dir,
            run_github_repo=args.run_github_repo,
        )
    # Local build: artifacts live at build/artifacts/{name}_{component}_generic/
    return args.build_root / "artifacts"


def resolve_package_inputs(
    args: argparse.Namespace, artifact_dir: Path | None = None
) -> PackageInputs:
    """Gather artifacts and payload/legacy file lists for the selected package.

    ``artifact_dir`` is the extracted-artifacts directory; when omitted it is
    resolved from ``args`` (which fetches when --run-id is set). Legacy System32
    DLLs are read from wherever they already exist (the extracted artifacts, or
    the rocm-systems source checkout for the driver-supplied ones) — this script
    never fetches them; see resolve_legacy_dlls().
    """
    package = PACKAGES[args.package]

    if artifact_dir is None:
        artifact_dir = resolve_artifact_dir(args)

    return PackageInputs(
        package=package,
        version=args.package_version,
        display_version=args.display_version,
        files=collect_files_from_catalog(artifact_dir, package),
        legacy_dlls=resolve_legacy_dlls(
            artifact_dir,
            package.legacy_system32_dlls,
            repo_root=args.repo_root,
        ),
    )


def resolve_install_layout(args: argparse.Namespace, version: str) -> InstallLayout:
    """Resolve the install location and versioned subdirectory name."""
    major, minor = parse_major_minor(version)
    package = PACKAGES[args.package]
    subdir_name = package.install_subdir.format(
        version=version, major=major, minor=minor
    )
    return InstallLayout(
        install_root=args.install_root,
        product_dir=args.product_dir,
        version_dir=args.version_dir,
        version=version,
        display_version=getattr(args, "display_version", version),
        subdir_name=subdir_name,
        major=major,
        minor=minor,
    )


def create_wix_document(
    package: PackageDef, version: str, display_version: str
) -> WixDocument:
    """Create the <Wix>/<Package> skeleton with summary, upgrade, and properties.

    Emits everything that precedes the directory tree: SummaryInformation,
    MajorUpgrade, MediaTemplate, the three control Properties, and the
    INSTALLFOLDER redirect.

    ``version`` is the numeric MSI ProductVersion (major.minor.<build-date>.0);
    ``display_version`` is the human-facing ROCm version (e.g. 10.2.0rc1). Only
    its release segment (base_version, e.g. 10.2.0) is written into the package,
    so the contents do not depend on the release flavour; the flavour is carried
    by the filename alone.
    """
    root = ET.Element(_tag("Wix"))
    pkg = ET.SubElement(
        root,
        _tag("Package"),
        Name=package.product_name,
        Version=version,
        Manufacturer="Advanced Micro Devices, Inc.",
        # Per-major.minor UpgradeCode: 10.2 and 10.3 are distinct products that
        # coexist; builds within one major.minor share this code and upgrade in
        # place. See upgrade_code_for.
        UpgradeCode=upgrade_code_for(package, version),
        Language="1033",
        Codepage="1252",
        InstallerVersion="500",
        Compressed="yes",
    )
    # NOTE: package architecture is set at compile time via `wix build -arch
    # x64`, not here (WiX v4 has no Package/@Platform attribute). x64 is
    # required so SystemFolder resolves to C:\Windows\System32 rather than the
    # WOW64-redirected SysWOW64, and so the 64-bit DLLs install correctly.
    release_version = base_version(display_version)
    ET.SubElement(
        pkg,
        _tag("SummaryInformation"),
        Keywords="ROCm AMD GPU",
        Description=f"{package.product_name} {release_version}",
    )
    # Add/Remove Programs always shows ProductVersion (the dated build number)
    # as the version; Windows Installer has no property that overrides that
    # field. ARPCOMMENTS is the one free-text field it does display, so record
    # the release version there alongside the build number.
    ET.SubElement(
        pkg,
        _tag("Property"),
        Id="ARPCOMMENTS",
        Value=f"ROCm {release_version} (build {version})",
    )
    # Record the resolved install directory as InstallLocation in the Uninstall
    # key. Scheduled before InstallValidate so it runs after CostFinalize and
    # after the INSTALLFOLDER redirect below has been applied.
    ET.SubElement(
        pkg,
        _tag("SetProperty"),
        Id="ARPINSTALLLOCATION",
        Value="[InstallDir]",
        Before="InstallValidate",
        Sequence="execute",
    )
    # AllowSameVersionUpgrades: two builds on the same day share the third
    # ProductVersion field (the date). Without this, Windows Installer would let
    # the second install side by side rather than replacing the first; with it,
    # the later build replaces the earlier one.
    ET.SubElement(
        pkg,
        _tag("MajorUpgrade"),
        AllowSameVersionUpgrades="yes",
        DowngradeErrorMessage=f"A newer version of {package.product_name} is already installed.",
    )
    ET.SubElement(pkg, _tag("MediaTemplate"), EmbedCab="yes")
    # Long path support is on by default; set ENABLE_LONG_PATHS=0 to disable.
    ET.SubElement(
        pkg, _tag("Property"), Id="ENABLE_LONG_PATHS", Value="1", Secure="yes"
    )
    ET.SubElement(pkg, _tag("Property"), Id="INSTALLFOLDER", Secure="yes")
    # Legacy System32 install is off by default; set LEGACY_SYSTEM32_INSTALL=1 to enable.
    # The current runtime DLLs are already installed under the install dir's bin/
    # and reachable via PATH, so copying them into System32 is opt-in for apps
    # that load ROCm DLLs from System32 rather than PATH.
    ET.SubElement(
        pkg, _tag("Property"), Id="LEGACY_SYSTEM32_INSTALL", Value="0", Secure="yes"
    )
    # When INSTALLFOLDER is set on the command line, redirect InstallDir to it.
    # Runs in both UI and execute sequences so repair/modify picks it up too.
    ET.SubElement(
        pkg,
        _tag("SetDirectory"),
        Id="InstallDir",
        Value="[INSTALLFOLDER]",
        Sequence="both",
        Condition="INSTALLFOLDER",
    )
    return WixDocument(root=root, package=pkg)


def add_install_directory_tree(doc: WixDocument, layout: InstallLayout) -> None:
    """Build the install directory tree and record its leaf on the document.

    Sets doc.install_dir to the <Directory Id="InstallDir"> that payload
    components attach to.
    """
    if layout.uses_standard_dir:
        parent = ET.SubElement(
            doc.package, _tag("StandardDirectory"), Id=layout.install_root
        )
    else:
        target_dir = ET.SubElement(
            doc.package, _tag("Directory"), Id="TARGETDIR", Name="SourceDir"
        )
        parent = ET.SubElement(
            target_dir,
            _tag("Directory"),
            Id="CustomInstallRoot",
            Name=layout.install_root,
        )

    rocm_dir = ET.SubElement(
        parent, _tag("Directory"), Id="ROCmDir", Name=layout.product_dir
    )
    version_dir = ET.SubElement(
        rocm_dir, _tag("Directory"), Id="ROCmVerDir", Name=layout.version_dir
    )
    doc.install_dir = ET.SubElement(
        version_dir, _tag("Directory"), Id="InstallDir", Name=layout.subdir_name
    )


def add_primary_feature(doc: WixDocument, package: PackageDef) -> ET.Element:
    """Create and return the package's primary <Feature>."""
    return ET.SubElement(
        doc.package,
        _tag("Feature"),
        Id=package.feature_id,
        Title=package.feature_title,
        Level="1",
    )


def _get_or_create_directory(doc: WixDocument, install_rel: Path) -> ET.Element:
    """Return the <Directory> for a payload file's parent, creating ancestors.

    Intermediate directories are created once and cached by their POSIX path so
    that repeated file paths reuse the same directory elements.
    """
    parent = doc.install_dir
    accumulated = Path()
    for part in install_rel.parent.parts:
        accumulated = accumulated / part
        dir_key = accumulated.as_posix()
        cached = doc.directory_cache.get(dir_key)
        if cached is None:
            dir_id = "Dir_" + "".join(
                c if c.isascii() and c.isalnum() else "_" for c in dir_key
            )
            cached = ET.SubElement(parent, _tag("Directory"), Id=dir_id, Name=part)
            doc.directory_cache[dir_key] = cached
        parent = cached
    return parent


def add_payload_components(
    doc: WixDocument, feature: ET.Element, files: list[tuple[Path, Path]]
) -> None:
    """Emit one <Component>/<File> per payload file under the install tree."""
    for install_rel, source in files:
        parent = _get_or_create_directory(doc, install_rel)
        comp_id = make_id(install_rel, "c")
        component = ET.SubElement(
            parent,
            _tag("Component"),
            Id=comp_id,
            Guid=_stable_guid(str(install_rel)),
        )
        ET.SubElement(
            component,
            _tag("File"),
            Id=make_id(install_rel, "f"),
            Source=str(source.resolve()),
            Name=source.name,
            KeyPath="yes",
        )
        ET.SubElement(feature, _tag("ComponentRef"), Id=comp_id)


def add_path_registration(
    doc: WixDocument,
    feature: ET.Element,
    package: PackageDef,
    layout: InstallLayout,
    files: list[tuple[Path, Path]],
) -> None:
    """Add the machine PATH entry for the package's bin directory.

    No-op when the package installs nothing under bin/, since there would be
    nothing worth adding to PATH. The PATH entry is package-specific (each
    package owns its own PATH modification), so the component GUID is derived
    from the package feature id. The SDK-discovery registry key is written
    separately by add_discovery_registry (shared across packages).

    The machine PATH entry is only emitted when installing to the default,
    admin-protected root (PROTECTED_DEFAULT_ROOT). A custom --install-root may be
    a user-writable location, and putting a user-writable directory on the machine
    PATH is a DLL/exe planting risk (CWE-427), so the PATH entry is skipped there;
    discovery should use the SDK-discovery registry key instead.
    """
    installs_to_bin = any(install_rel.parts[0] == "bin" for install_rel, _ in files)
    if not installs_to_bin:
        return

    if layout.install_root != PROTECTED_DEFAULT_ROOT:
        print(
            f"Note: install root {layout.install_root!r} is not the default "
            f"protected root ({PROTECTED_DEFAULT_ROOT}); skipping the machine PATH "
            "entry (its ACL is unknown/user-writable). Consumers should locate "
            "ROCm via the SDK-discovery registry key instead.",
            file=sys.stderr,
        )
        return

    component = ET.SubElement(
        doc.install_dir,
        _tag("Component"),
        Id="EnvPath",
        Guid=_stable_guid(f"ROCm_{package.feature_id}_PATH_component"),
    )
    ET.SubElement(
        component,
        _tag("Environment"),
        Id="ROCmBinPath",
        Name="PATH",
        Value="[InstallDir]bin",
        Permanent="no",
        Part="last",
        Action="set",
        System="yes",
    )
    ET.SubElement(feature, _tag("ComponentRef"), Id="EnvPath")


def add_discovery_registry(
    doc: WixDocument, feature: ET.Element, layout: InstallLayout
) -> None:
    """Add the shared SDK-discovery registry key: Software\\AMD\\ROCm\\{X.Y}.

    Writes ``InstallDir`` and ``Version`` under a per-version, package-agnostic
    key so tools and build systems can locate ROCm without knowing which MSI
    packages are installed. This follows the Windows packaging requirements
    RFC (#3973), which specifies a shared per-version discovery key.

    ROCm ships multiple MSI packages (runtime, core, ...) that coexist under one
    ``{major}.{minor}`` install directory, so every package writes this same key
    with identical values. The component GUID is therefore derived only from the
    version (not the package), so Windows Installer ref-counts it across
    packages: it is created once and removed only when the last package at that
    version uninstalls. The per-package ProductCode is intentionally NOT written
    here — each MSI already registers its own ProductCode in the standard
    ``HKLM\\...\\Uninstall\\{ProductCode}`` hive (used by Add/Remove Programs),
    so duplicating it here would be redundant and reintroduce the multi-package
    collision this shared key avoids.

    ``Bitness="always64"`` keeps the key in the native 64-bit registry view
    (an x64 package would otherwise land it under WOW6432Node), where x64
    consumers expect it.
    """
    discovery_key = discovery_registry_key(layout.major, layout.minor)
    component = ET.SubElement(
        doc.install_dir,
        _tag("Component"),
        Id="RocmDiscovery",
        Guid=_stable_guid("ROCm_discovery", f"{layout.major}.{layout.minor}"),
        Bitness="always64",
    )
    ET.SubElement(
        component,
        _tag("RegistryValue"),
        Root="HKLM",
        Key=discovery_key,
        Name="InstallDir",
        Value="[InstallDir]",
        Type="string",
        KeyPath="yes",
    )
    ET.SubElement(
        component,
        _tag("RegistryValue"),
        Root="HKLM",
        Key=discovery_key,
        # The marketing version (e.g. 10.2.0), not the dated MSI ProductVersion:
        # tools discovering ROCm via this key want the human-facing version.
        Name="Version",
        # Release segment only (10.3.0, never 10.3.0rc1): the key must not
        # depend on the release flavour. See base_version.
        Value=base_version(layout.display_version),
        Type="string",
    )
    ET.SubElement(feature, _tag("ComponentRef"), Id="RocmDiscovery")


def add_long_paths_feature(doc: WixDocument, package: PackageDef) -> None:
    """Add the optional LongPathsEnabled feature (on unless ENABLE_LONG_PATHS=0).

    A pre-existing value is preserved: the component installs (and therefore
    uninstalls) only when the key was not already set to 1 by the user or
    another installer.
    """
    # Read the pre-existing LongPathsEnabled value before install. WiX raw
    # integer registry searches return values as "#<decimal>", so a pre-set
    # value of 1 appears as "#1". In WiX v4 the RegistrySearch nests inside the
    # Property it populates (AppSearch), not as a sibling of it.
    preexisting_prop = ET.SubElement(
        doc.package, _tag("Property"), Id="LONGPATHS_PREEXISTING", Value="0"
    )
    ET.SubElement(
        preexisting_prop,
        _tag("RegistrySearch"),
        Id="LongPathsPreExistingSearch",
        Root="HKLM",
        Key="SYSTEM\\CurrentControlSet\\Control\\FileSystem",
        Name="LongPathsEnabled",
        Type="raw",
    )
    # The component installs (and therefore uninstalls) only when the key was
    # not already set to 1. In WiX v4 the install condition is an attribute on
    # the Component, not a child <Condition> element (which was v3 syntax).
    component = ET.SubElement(
        doc.install_dir,
        _tag("Component"),
        Id="LongPathsEnable",
        Guid=_stable_guid(f"ROCm_{package.feature_id}_LongPaths_component"),
        Condition='NOT LONGPATHS_PREEXISTING = "#1"',
    )
    ET.SubElement(
        component,
        _tag("RegistryValue"),
        Root="HKLM",
        Key="SYSTEM\\CurrentControlSet\\Control\\FileSystem",
        Name="LongPathsEnabled",
        Value="1",
        Type="integer",
        KeyPath="yes",
    )
    feature = ET.SubElement(
        doc.package,
        _tag("Feature"),
        Id="LongPaths",
        Title="Enable Long Paths",
        Level="1",
    )
    # Turn the feature off when ENABLE_LONG_PATHS=0. Default property value
    # is "1", so the feature is enabled unless explicitly disabled. Guarded by
    # NOT Installed so the override only applies on first install; see the
    # Level-condition rule in add_legacy_system32_feature.
    ET.SubElement(
        feature,
        _tag("Level"),
        Value="0",
        Condition='NOT Installed AND ENABLE_LONG_PATHS = "0"',
    )
    ET.SubElement(feature, _tag("ComponentRef"), Id="LongPathsEnable")


def _get_or_create_system64_dir(doc: WixDocument) -> ET.Element:
    """Return the shared System64Folder <StandardDirectory>, creating it once.

    System64Folder is the real C:\\Windows\\System32 in an x64 package;
    SystemFolder resolves to the WOW64-redirected SysWOW64 regardless of package
    architecture, which is not what we want for 64-bit DLLs. Both the legacy
    install feature and the cleanup feature target it, and WiX rejects a second
    StandardDirectory with the same Id, so it is cached on the document.
    """
    cached = doc.directory_cache.get("System64Folder")
    if cached is None:
        cached = ET.SubElement(
            doc.package, _tag("StandardDirectory"), Id="System64Folder"
        )
        doc.directory_cache["System64Folder"] = cached
    return cached


def add_legacy_system32_feature(
    doc: WixDocument, legacy_dlls: list[tuple[str, Path]]
) -> None:
    """Add the opt-in legacy System32 DLL feature plus its cleanup counterpart.

    The two features are mutually exclusive, keyed off LEGACY_SYSTEM32_INSTALL (default
    "0"):
      - LegacyInstall (Level 0 by default; raised to 1 when LEGACY_SYSTEM32_INSTALL=1)
        copies the DLLs into System32.
      - LegacyCleanup (Level 1 by default; dropped to 0 when LEGACY_SYSTEM32_INSTALL=1)
        removes those same DLL names from System32 on both install and
        uninstall, so a default (non-legacy) install scrubs stale copies left by
        an AMD driver, an older ROCm installer, or a prior LEGACY_SYSTEM32_INSTALL=1
        install that would otherwise shadow the runtime shipped under bin/.

    No file is both installed and removed by a single install because exactly one
    of the two features is active for any given LEGACY_SYSTEM32_INSTALL value.

    Level-condition rule: Windows Installer re-evaluates feature <Level>
    conditions on every transaction (uninstall, repair, major upgrade), where
    the command-line property is absent and so holds its default. A condition
    that RAISES a level must therefore stay true once the product is Installed,
    and one that LOWERS a level must become false once Installed. Otherwise the
    feature falls back to Level 0 during uninstall, REMOVE=ALL skips level-0
    features, its components are orphaned, and the product stays registered in
    Add/Remove Programs with the install directory already gone.

    No-op when the package declares no legacy DLLs.
    """
    if not legacy_dlls:
        return

    system_dir = _get_or_create_system64_dir(doc)
    feature = ET.SubElement(
        doc.package,
        _tag("Feature"),
        Id="LegacyInstall",
        Title="Legacy System32 DLLs",
        Level="0",
    )
    # Turn the feature on when LEGACY_SYSTEM32_INSTALL=1. Default feature Level is 0
    # (not installed) and the default property value is "0", so System32 copies
    # are opt-in and installed only when explicitly requested. "Installed OR"
    # keeps the feature at Level 1 on uninstall/repair/upgrade, when the property
    # is not on the command line, so REMOVE=ALL removes it and the product is
    # fully unregistered (see the Level-condition rule in the docstring).
    ET.SubElement(
        feature,
        _tag("Level"),
        Value="1",
        Condition='Installed OR LEGACY_SYSTEM32_INSTALL = "1"',
    )
    for dll_name, source in legacy_dlls:
        install_rel = Path("System32") / dll_name
        comp_id = make_id(install_rel, "c")
        component = ET.SubElement(
            system_dir,
            _tag("Component"),
            Id=comp_id,
            Guid=_stable_guid("System32", dll_name),
        )
        ET.SubElement(
            component,
            _tag("File"),
            Id=make_id(install_rel, "f"),
            Source=str(source.resolve()),
            Name=dll_name,
            KeyPath="yes",
        )
        ET.SubElement(feature, _tag("ComponentRef"), Id=comp_id)

    add_legacy_system32_cleanup_feature(doc, system_dir, legacy_dlls)


def add_legacy_system32_cleanup_feature(
    doc: WixDocument,
    system_dir: ET.Element,
    legacy_dlls: list[tuple[str, Path]],
) -> None:
    """Remove the declared legacy DLL names from System32 on a non-legacy install.

    Uses declarative WiX <RemoveFile On="both"> (delete on install and
    uninstall) rather than a shell CustomAction. The removals live in one
    component whose keypath is an HKLM registry marker (System32 is not under the
    install tree, so a file keypath there would be wrong); the component is
    gated by the LegacyCleanup feature, which is off when LEGACY_SYSTEM32_INSTALL=1.
    """
    feature = ET.SubElement(
        doc.package,
        _tag("Feature"),
        Id="LegacyCleanup",
        Title="Remove Legacy System32 DLLs",
        Level="1",
    )
    # Mirror image of LegacyInstall: drop this feature to Level 0 when the user
    # opted into the System32 install, so the same install never both places and
    # removes a DLL. "NOT Installed AND" limits the override to first install,
    # so passing LEGACY_SYSTEM32_INSTALL=1 on a later uninstall cannot orphan an
    # installed cleanup feature (see the Level-condition rule above).
    ET.SubElement(
        feature,
        _tag("Level"),
        Value="0",
        Condition='NOT Installed AND LEGACY_SYSTEM32_INSTALL = "1"',
    )

    component = ET.SubElement(
        system_dir,
        _tag("Component"),
        Id="LegacyCleanup",
        Guid=_stable_guid("System32", "LegacyCleanup"),
    )
    # System32 holds no install-owned file to anchor the keypath, so use an
    # HKLM registry marker (the EnvPath/LongPaths convention for non-file
    # components).
    ET.SubElement(
        component,
        _tag("RegistryValue"),
        Root="HKLM",
        Key="Software\\AMD\\ROCm\\LegacyCleanup",
        Name="Performed",
        Value="1",
        Type="integer",
        KeyPath="yes",
    )
    for dll_name, _ in legacy_dlls:
        ET.SubElement(
            component,
            _tag("RemoveFile"),
            Id=make_id(Path("System32Cleanup") / dll_name, "rf"),
            Name=dll_name,
            On="both",
        )
    ET.SubElement(feature, _tag("ComponentRef"), Id="LegacyCleanup")


def write_wxs(root: ET.Element, output_path: Path) -> None:
    """Serialize the WiX document to output_path with a stable XML declaration."""
    ET.register_namespace("", WXS_NS)
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(b'<?xml version="1.0" encoding="UTF-8"?>\n')
        tree.write(f, encoding="utf-8", xml_declaration=False)


def build_wxs(args: argparse.Namespace, artifact_dir: Path | None = None) -> None:
    """Generate a WiX v4 .wxs source file for the selected package.

    ``artifact_dir`` is threaded through to resolve_package_inputs so a caller
    building several packages can fetch the (package-independent) artifacts once
    and reuse the extracted directory.
    """
    inputs = resolve_package_inputs(args, artifact_dir)
    layout = resolve_install_layout(args, inputs.version)

    doc = create_wix_document(inputs.package, inputs.version, inputs.display_version)
    add_install_directory_tree(doc, layout)
    feature = add_primary_feature(doc, inputs.package)
    add_payload_components(doc, feature, inputs.files)
    add_path_registration(doc, feature, inputs.package, layout, inputs.files)
    add_discovery_registry(doc, feature, layout)
    add_long_paths_feature(doc, inputs.package)
    add_legacy_system32_feature(doc, inputs.legacy_dlls)

    write_wxs(doc.root, args.output)

    print(f"Package:  {inputs.package.product_name}")
    print(f"Version:  {inputs.version}  (display: {inputs.display_version})")
    print(f"Install:  {layout.display_path}")
    print(f"Files:    {len(inputs.files)}")
    for install_rel, source in inputs.files:
        print(f"  {install_rel}  <-  {source.name}")
    if inputs.legacy_dlls:
        print(f"Legacy System32 DLLs ({len(inputs.legacy_dlls)}):")
        for dll_name, source in inputs.legacy_dlls:
            print(f"  {dll_name}  <-  {source}")
    print(f"Written:  {args.output}")


def build_all(args: argparse.Namespace) -> None:
    """Generate one .wxs per requested package.

    Resolves (and, for --run-id, fetches) the artifacts once — the fetch is not
    package-specific — then loops over args.package_list, writing each package's
    .wxs to its resolved output path.
    """
    print(f"Building packages: {', '.join(args.package_list)}")
    artifact_dir = resolve_artifact_dir(args)
    explicit_output = args.output  # Set only for single-package --output.
    for pkg_name in args.package_list:
        args.package = pkg_name
        if explicit_output is not None:
            args.output = explicit_output
        else:
            out_dir = (
                args.output_dir
                if args.output_dir is not None
                else args.default_output_dir
            )
            stem = f"{PACKAGES[pkg_name].output_stem}-{msi_file_version(args.display_version)}"
            args.output = out_dir / f"{stem}.wxs"
        build_wxs(args, artifact_dir)


if __name__ == "__main__":
    build_all(parse_args())
