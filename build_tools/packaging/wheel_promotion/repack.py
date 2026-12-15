# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Rewrites the version inside RC wheels and rocm sdists and repacks them (rc -> release)."""

import importlib.util
import pathlib
import re
import tarfile
import tempfile
from collections.abc import Callable, Iterable

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version
from pkginfo import Wheel

# change_wheel_version lives outside the build_tools packages, so it is loaded by path.
build_tools_dir = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "third_party_change_wheel_version",
    build_tools_dir
    / "third_party"
    / "change_wheel_version"
    / "change_wheel_version.py",
)
change_wheel_version = importlib.util.module_from_spec(spec)
spec.loader.exec_module(change_wheel_version)

# The JAX plugin/pjrt wheels embed the ROCm major version in their package name, so they are matched by pattern.
JAX_ROCM_PACKAGE_PATTERN = re.compile(r"^jax_rocm\d+_(plugin|pjrt)$")

# Needs a digit before it, so only the rc segment of a version is matched.
RC_RE = re.compile(r"(?<=\d)rc\d*")


def replace_version(text: str, old: str, new: str) -> str:
    """Replaces whole version strings only, e.g. 10.2.0rc2 -> 10.2.0 but 10.2.0rc21 is left alone."""
    return re.sub(rf"(?<![\d.]){re.escape(old)}(?!\d)", lambda _: new, text)


def rewrite_lines(
    files: Iterable[pathlib.Path], rewrite_line: Callable[[str], str]
) -> None:
    """Rewrites each file in place, line by line.

    Plain file I/O: fileinput's inplace mode redirects the process-wide sys.stdout, which corrupts files when promotions run in threads.
    """
    for path in files:
        with open(path, encoding="utf-8") as f:
            rewritten = [rewrite_line(line) for line in f]
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(rewritten)


def is_torch_package_name(package_name: str) -> bool:
    """Return True for torch-family packages eligible for ROCm dep floating."""
    normalized = canonicalize_name(package_name)
    # apex and triton stay in this set; it is a no-op until they have ROCm-specific Requires-Dist lines.
    return normalized in {
        "torch",
        "torchvision",
        "torchaudio",
        "triton",
        "apex",
    } or normalized.startswith(
        (
            "amd-torch-device-",
            "amd-torchvision-device-",
        )
    )


def is_floating_rocm_dependency_name(package_name: str) -> bool:
    """Return True for ROCm package deps that may float in torch metadata.

    `rocm-bootstrap` intentionally stays out of this set. It is not part of the
    stable ROCm SDK dependency line that should float at patch level.
    """
    normalized = canonicalize_name(package_name)
    return (
        normalized == "rocm"
        or normalized.startswith("rocm-sdk-")
        or normalized == "rocm-profiler"
    )


def stable_minor_spec(version_str: str) -> str | None:
    """Return a stable patch-floating specifier like `7.13.*`, or None."""
    version = Version(version_str)
    if version.is_prerelease or version.is_devrelease or version.local is not None:
        return None
    if len(version.release) < 2:
        raise ValueError(f"Stable version {version_str!r} must include major and minor")
    return f"{version.release[0]}.{version.release[1]}.*"


def stable_patch_compatible_spec(version_str: str) -> str | None:
    """Return a forward patch-compatible specifier like `~=7.13.1`, or None."""
    version = Version(version_str)
    if version.is_prerelease or version.is_devrelease or version.local is not None:
        return None
    if len(version.release) < 3:
        raise ValueError(
            f"Stable version {version_str!r} must include major, minor, and patch"
        )
    return f"~={version}"


_REQUIRES_DIST_NAME_RE = re.compile(
    r"^(?P<prefix>Requires-Dist:\s*)(?P<name>[A-Za-z0-9_.-]+)(?P<tail>.*)$"
)


def rewrite_metadata_rocm_line(
    line: str,
    old_rocm_version: str,
    new_rocm_version: str,
    *,
    float_rocm_dependency_patch: bool,
) -> str:
    """Rewrite one METADATA line for ROCm version promotion.

    Summary lines and non-floating requirements use exact replacement. When
    `float_rocm_dependency_patch` is set, only existing exact `==<stable version>`
    pins on ROCm dependency names are converted to `~=X.Y.Z`. This allows later
    patches on the same minor line without permitting a downgrade below the
    version against which the wheel was built.
    """
    rewritten = replace_version(line, old_rocm_version, new_rocm_version)
    if not float_rocm_dependency_patch or not rewritten.startswith("Requires-Dist"):
        return rewritten

    requires_match = _REQUIRES_DIST_NAME_RE.match(rewritten)
    if not requires_match:
        raise ValueError(f"Malformed Requires-Dist line: {line!r}")
    requirement_text = requires_match.group("name") + requires_match.group("tail")
    try:
        requirement = Requirement(requirement_text)
    except InvalidRequirement as e:
        raise ValueError(f"Malformed Requires-Dist requirement: {line!r}") from e

    if not is_floating_rocm_dependency_name(requirement.name):
        return rewritten

    specifiers = list(requirement.specifier)
    if len(specifiers) != 1:
        return rewritten
    specifier = specifiers[0]
    if specifier.operator != "==" or "*" in specifier.version:
        return rewritten

    exact_version = specifier.version
    try:
        compatible_spec = stable_patch_compatible_spec(exact_version)
    except InvalidVersion:
        return rewritten
    if compatible_spec is None:
        return rewritten

    compatible_version = compatible_spec.removeprefix("~=")
    tail = requires_match.group("tail")
    tail = re.sub(
        rf"==(?P<space>\s*){re.escape(exact_version)}(?P<boundary>\b)",
        rf"~=\g<space>{compatible_version}\g<boundary>",
        tail,
        count=1,
    )
    tail_start, tail_end = requires_match.span("tail")
    return rewritten[:tail_start] + tail + rewritten[tail_end:]


def rewrite_rocm_init_check_version(
    line: str, old_rocm_version: str, new_rocm_version: str
) -> str:
    """Rewrite torch _rocm_init.py stable check to a ROCm major/minor wildcard."""
    minor_spec = stable_minor_spec(new_rocm_version)
    if minor_spec is None:
        return replace_version(line, old_rocm_version, new_rocm_version)
    return replace_version(line, old_rocm_version, minor_spec)


def update_metadata_rocm_requires_dist(
    new_dir_path: pathlib.Path,
    package_name_no_version: str,
    old_version: str,
    old_rocm_version: str,
    new_rocm_version: str,
    *,
    new_version: Version,
    float_rocm_dependency_patch: bool = False,
) -> None:
    """Update ROCm references in METADATA Summary and Requires-Dist fields."""
    metadata_path = (
        new_dir_path / f"{package_name_no_version}-{old_version}.dist-info" / "METADATA"
    )
    if metadata_path.exists():
        print(f"      {metadata_path}")

        def rewrite_line(line: str) -> str:
            if line.startswith("Requires-Dist:"):
                # Pins on this wheel's own full version, e.g. amd-torch-device-gfx1100 == 2.14.0+rocm10.0.0rc4, are replaced as a whole.
                line = replace_version(line, str(old_version), str(new_version))
            lower_line = line.casefold()
            if line.startswith("Summary:") and (
                "therock" in lower_line or "rocm" in lower_line
            ):
                return rewrite_metadata_rocm_line(
                    line,
                    old_rocm_version,
                    new_rocm_version,
                    float_rocm_dependency_patch=False,
                )
            if line.startswith("Requires-Dist") and "rocm" in lower_line:
                return rewrite_metadata_rocm_line(
                    line,
                    old_rocm_version,
                    new_rocm_version,
                    float_rocm_dependency_patch=float_rocm_dependency_patch,
                )
            return line

        rewrite_lines([metadata_path], rewrite_line)


def compute_new_version_str(version_str: str) -> str | None:
    """Returns the version without its rc segment, or None if there is no rc to strip.

    e.g. `10.1.0rc0` -> `10.1.0`, `2.10.0+rocm10.1.0rc0` -> `2.10.0+rocm10.1.0`, `10.1.0` -> None.
    """
    new_version_str = RC_RE.sub("", version_str)
    return None if new_version_str == version_str else new_version_str


def wheel_change_extra_files(
    new_dir_path: pathlib.Path,
    old_version: Version,
    new_version: Version,
) -> None:
    if old_version == new_version:
        print("    No version change requested; skipping version-string updates")
        return

    # extract "rocm_sdk_core" from /tmp/tmp3swrl25j/wheel/rocm_sdk_core-7.10.0
    package_name_no_version = new_dir_path.name.split(str(new_version))[0][:-1]

    # correct capitalization and hyphenation
    # of interest for amdgpu arch: wheels are all lower case
    # (e.g.  rocm_sdk_libraries_gfx94x_dcgpu-7.10.0rc1-py3-none-linux_x86_64.whl)
    # but inside we have to match to rocm_sdk_libraries_gfx94X-dcgpu/ with a capital "X-dcgpu" instead of "x_dcgpu"
    if "gfx" in package_name_no_version:
        files = list(new_dir_path.glob("*gfx*"))
        for file in files:
            if len(file.name) == len(package_name_no_version):
                package_name_no_version = file.name

    # "rocm" rather than "+rocm": triton versions are `+git<sha>.rocm<ver>`.
    old_rocm_version = (
        str(old_version)
        if "rocm" not in str(old_version)
        else str(old_version).split("rocm")[-1]
    )
    new_rocm_version = (
        str(new_version)
        if "rocm" not in str(new_version)
        else str(new_version).split("rocm")[-1]
    )
    float_rocm_dependency_patch = is_torch_package_name(package_name_no_version)

    print("    Changing ROCm-specific files that contain the version")

    # Every wheel gets its METADATA Summary / Requires-Dist rocm refs rewritten (a no-op for triton, apex).
    update_metadata_rocm_requires_dist(
        new_dir_path,
        package_name_no_version,
        old_version,
        old_rocm_version,
        new_rocm_version,
        new_version=new_version,
        float_rocm_dependency_patch=float_rocm_dependency_patch,
    )
    # Per-arch device wheels have no other files with the version, so the METADATA rewrite above is all they need.
    if "device_gfx" in new_dir_path.name:
        return
    if JAX_ROCM_PACKAGE_PATTERN.match(package_name_no_version):
        return

    files_to_float: list[pathlib.Path] = []

    # rocm packages needing extra handling
    if new_dir_path.name.startswith("rocm"):
        files_to_change = [
            new_dir_path / package_name_no_version / "_dist_info.py",
        ]

        if new_dir_path.name.startswith("rocm_sdk_core"):
            files_to_change.append(
                new_dir_path
                / "_rocm_sdk_core"
                / "share"
                / "therock"
                / "therock_manifest.json"
            )
    # only torch and NOT triton, torchaudio, torchvision
    elif "torch" == package_name_no_version:
        files_to_change = [
            new_dir_path / package_name_no_version / "version.py",
        ]
        files_to_float = [
            new_dir_path / package_name_no_version / "_rocm_init.py",
        ]
    elif "apex" in package_name_no_version:
        files_to_change = [
            new_dir_path / package_name_no_version / "git_version_info_installed.py",
        ]
    else:
        # we have multiple packages that have a version.py that needs updating
        need_change_version_py = ["torchaudio", "torchvision", "jaxlib"]
        if any(pkg in package_name_no_version for pkg in need_change_version_py):
            files_to_change = [
                new_dir_path / package_name_no_version / "version.py",
            ]
        else:
            # no additional (rocm-specific) files needed to be changed that contain the version
            # currently applying to: triton
            return

    def rewrite_exact(line: str) -> str:
        line = replace_version(line, str(old_version), str(new_version))
        return replace_version(line, old_rocm_version, new_rocm_version)

    def rewrite_float_version(line: str) -> str:
        return rewrite_rocm_init_check_version(line, old_rocm_version, new_rocm_version)

    rewrite_groups = [
        (files_to_change, rewrite_exact),
        (files_to_float, rewrite_float_version),
    ]
    for files, rewrite_line in rewrite_groups:
        if not files:
            continue
        for f in files:
            print(f"      {f}")
        rewrite_lines(files, rewrite_line)

    print("    ...done")


def promoted_wheel_version(version: Version) -> tuple[str, str | None] | None:
    """Returns the (base, local) version a wheel gets when promoted, or None if there is nothing to promote."""
    if version.local:  # torch packages
        new_local_version = compute_new_version_str(str(version.local))
        if new_local_version is None:
            return None
        return str(version.public), new_local_version
    # rocm packages
    promoted = compute_new_version_str(str(version))
    if promoted is None:
        return None
    return Version(promoted).public, Version(promoted).local


def promote_wheel(filename: pathlib.Path) -> bool:
    print(f"Promoting whl from rc to final: {filename}")

    original_wheel = Wheel(filename)
    original_version = Version(original_wheel.version)
    if original_version != Version(filename.name.split("-")[1]):
        raise ValueError(
            f"{filename.name} has version {original_version} in its METADATA, which differs from its filename"
        )

    print(f"  Detected version: {original_version}")

    promoted = promoted_wheel_version(original_version)
    if promoted is None:
        print(
            f"  [WARNING] {original_version} has no rc marker, nothing to promote. Skipping!"
        )
        return False
    new_base_version, new_local_version = promoted

    print(f"  New base version: {new_base_version}")
    print(f"  New local version: {new_local_version}")

    print("  Starting to execute version change")
    new_wheel_path = change_wheel_version.change_wheel_version(
        filename,
        new_base_version,
        new_local_version,
        callback_func=wheel_change_extra_files,
    )
    print("  Version change done")

    new_wheel = Wheel(new_wheel_path)
    new_version = Version(new_wheel.version)
    expected = Version(
        f"{new_base_version}+{new_local_version}"
        if new_local_version
        else new_base_version
    )
    if new_version != expected:
        raise ValueError(
            f"Repacked {new_wheel_path} has version {new_version}, expected {expected}"
        )
    print(f"New wheel has {new_version} and path is {new_wheel_path}")
    return True


def promote_targz_sdist(filename: pathlib.Path) -> bool:
    print(f"Found tar.gz: {filename}")

    base_dir = filename.parent
    package_name = filename.name.removesuffix(".tar.gz")  # removes .tar.gz

    with tempfile.TemporaryDirectory(prefix=package_name + "-") as tmp_dir:
        print(f"  Extracting tar file to {tmp_dir}", end="")

        tmp_path = pathlib.Path(tmp_dir)

        targz = tarfile.open(filename)
        # PEP 706 filter refuses absolute paths and `..` traversal in the downloaded sdist (needs Python 3.12+).
        targz.extractall(tmp_path, filter="data")
        targz.close()
        print(" ...done")

        version = None
        with (tmp_path / package_name / "PKG-INFO").open("r") as info:
            for line in info.readlines():
                if line.startswith("Version:"):
                    version = Version(line.removeprefix("Version:").strip())

        if version is None:
            raise ValueError(f"No version found in {filename}/PKG-INFO.")

        print(f"  Detected version: {version}")

        new_version_str = compute_new_version_str(str(version))
        if new_version_str is None:
            print(
                f"  [WARNING] {version} has no rc marker, nothing to promote. Skipping!"
            )
            return False

        print(
            f"  Editing files to change version from {version} to {new_version_str}",
            end="",
        )
        files_to_change = [
            tmp_path / package_name / "src" / "rocm.egg-info" / "requires.txt",
            tmp_path / package_name / "src" / "rocm.egg-info" / "PKG-INFO",
            tmp_path / package_name / "src" / "rocm_sdk" / "_dist_info.py",
            tmp_path / package_name / "PKG-INFO",
        ]
        rewrite_lines(
            files_to_change,
            lambda line: replace_version(line, str(version), new_version_str),
        )
        print(" ...done")

        print("  Creating new archive for it", end="")
        # Rename temporary directory to package name with promoted version
        package_name_no_version = package_name.removesuffix(str(version))
        new_archive_name = package_name_no_version + new_version_str
        if new_archive_name != package_name:
            (tmp_path / package_name).rename(tmp_path / new_archive_name)

        print(f" {new_archive_name}", end="")

        with tarfile.open(f"{base_dir}/{new_archive_name}.tar.gz", "w|gz") as tar:
            tar.add(tmp_path / f"{new_archive_name}", arcname=new_archive_name)

        print(" ...done")
        print(
            f"\nRepacked {package_name} as release {base_dir}/{new_archive_name}.tar.gz"
        )
        return True
