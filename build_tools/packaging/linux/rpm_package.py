#!/usr/bin/env python3

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""RPM package creation functions for ROCm packaging."""

import os
import re
import platform
import subprocess
import sys
from dataclasses import replace
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pathlib import Path

from packaging_utils import *
from _therock_utils.log_utils import TheRockLogger

logger = TheRockLogger(__name__)

# Setup paths
SCRIPT_DIR = Path(__file__).resolve().parent

# Directories under /etc owned by the OS (filesystem, glibc). Packages install
# files into them but must not own the directories themselves.
SYSTEM_ETC_DIRS = frozenset({"/etc", "/etc/ld.so.conf.d"})


def list_etc_entries(staging_dir):
    """List the %files entries for the /etc files staged in staging_dir.

    Parameters:
    staging_dir : Directory staged by stage_etc_files

    Returns: %dir lines for package-specific directories (never
    SYSTEM_ETC_DIRS) followed by the files. The files are plain package
    files, not %config: they are generated and not meant to be edited.
    """
    staging_dir = Path(staging_dir)
    dirs, files = set(), []
    for path in staging_dir.rglob("*"):
        system_path = "/etc/" + path.relative_to(staging_dir).as_posix()
        if path.is_dir() and not path.is_symlink():
            dirs.add(system_path)
        else:
            files.append(system_path)
    return [f"%dir {d}" for d in sorted(dirs - SYSTEM_ETC_DIRS)] + sorted(files)


def create_nonversioned_rpm_package(pkg_name, config: PackageConfig) -> list[str]:
    """Create a non-versioned RPM meta package (.rpm).

    Builds a minimal RPM binary package whose payload is empty and whose primary
    purpose is to express dependencies. The package name does not embed a version

    Parameters:
    pkg_name : Name of the package to be created
    config: Configuration object containing package metadata

    Returns:
    list[str]: List of created package filenames, empty if package was skipped
    """
    logger.debug("create_nonversioned_rpm_package")
    # Create immutable config copy with versioned_pkg=False
    build_config = replace(config, versioned_pkg=False)

    # Use updated package name for build directory to avoid collisions between variants
    updated_pkg_name = update_package_name(pkg_name, build_config)
    package_dir = Path(build_config.dest_dir) / build_config.pkg_type / updated_pkg_name
    specfile = package_dir / "specfile"
    if not generate_spec_file(pkg_name, specfile, build_config):
        return []
    package_with_rpmbuild(specfile)

    # Move packages to destination
    output_list = move_packages_to_destination(updated_pkg_name, build_config)
    return output_list


def create_versioned_rpm_package(pkg_name, config: PackageConfig) -> list[str]:
    """Create a versioned RPM package (.rpm).

    This function automates the process of building a RPM package by:
    1) Generating the spec file with appropriate fields (Package,
       Version, Architecture, Maintainer, Description, and dependencies).
    2) Invoking `rpmbuild` to assemble the final `.rpm` file.

    Parameters:
    pkg_name : Name of the package to be created
    config: Configuration object containing package metadata

    Returns:
    list[str]: List of created package filenames, empty if package was skipped
               (e.g., when no artifacts exist for the target architecture)
    """
    logger.debug("create_versioned_rpm_package")
    # Explicitly ensure versioned_pkg=True
    build_config = replace(config, versioned_pkg=True)

    # Use updated package name for build directory to avoid collisions between variants
    # Each variant (host, device, meta) gets its own build directory
    updated_pkg_name = update_package_name(pkg_name, build_config)
    package_dir = Path(build_config.dest_dir) / build_config.pkg_type / updated_pkg_name
    specfile = package_dir / "specfile"
    if not generate_spec_file(pkg_name, specfile, build_config):
        return []
    package_with_rpmbuild(specfile)

    # Move packages to destination
    output_list = move_packages_to_destination(updated_pkg_name, build_config)
    return output_list


def generate_spec_file(pkg_name, specfile, config: PackageConfig):
    """Generate an RPM spec file.

    Parameters:
    pkg_name : Package name
    specfile: Path where the generated spec file should be saved
    config: Configuration object containing package metadata

    Returns: True if spec file was generated, False if package should be skipped
    """
    logger.debug("generate_spec_file")
    os.makedirs(os.path.dirname(specfile), exist_ok=True)

    pkg_info = get_package_info(pkg_name)  # Raises ValueError if not found
    version = f"{config.rocm_version}"
    is_meta = is_meta_package(pkg_info)

    # Initialize optional fields
    provides = obsoletes = conflicts = ""
    rpmrecommends = rpmsuggests = ""
    sourcedir_list = []
    rpm_scripts = []
    # amdrocm-debugger: Exclude libpython requires only (provides are not an issue).
    # Multiple Python-version-specific binaries are included; the wrapper script
    # automatically selects the binary matching the system's Python version.
    exclude_libpython_requires = pkg_name == "amdrocm-debugger"

    if config.versioned_pkg:
        # Get -> Filter -> Transform
        rpmrecommends = process_secondary_dependencies(
            pkg_info, "RPMRecommends", config
        )
        rpmsuggests = process_secondary_dependencies(pkg_info, "RPMSuggests", config)
        requires = process_versioned_dependencies(pkg_info, "RPMRequires", config)

        dir_list = filter_components_fromartifactory(
            pkg_name,
            config.artifacts_dir,
            config.gfx_arch,
            target_members=package_target_members(config),
        )
        sourcedir_list.extend(dir_list)

        # Filter out non-existing directories (log filtered paths to aid debugging
        # build configuration issues where expected directories weren't created)
        filtered_out = [path for path in sourcedir_list if not path.is_dir()]
        if filtered_out:
            logger.debug(f"Filtered out non-existent directories: {filtered_out}")
        sourcedir_list = [path for path in sourcedir_list if path.is_dir()]

        # GFX_META is a versioned meta package (empty content, just dependencies)
        is_gfx_meta = config.gfx_arch == GFX_META

        # Skip if we have no artifacts for non-meta packages
        if not sourcedir_list and not is_meta and not is_gfx_meta:
            logger.info(
                f"{pkg_name}: Empty sourcedir_list and not a meta package, skipping"
            )
            return False

        if is_postinstallscripts_available(pkg_info):
            rpm_scripts = generate_rpm_postscripts(pkg_info, config)

    else:
        # Get -> Transform -> Join (no transform needed for RPM)
        provides = process_name_field(pkg_info, "Provides")
        obsoletes = process_name_field(pkg_info, "Obsoletes")
        conflicts = process_name_field(pkg_info, "Conflicts")
        # Non-versioned package requires versioned package itself
        requires = process_nonversioned_dependencies(pkg_info, config)

    pkg_name = update_package_name(pkg_name, config)

    # For opted-in packages, etc/ files install at the system /etc rather than
    # the prefix. They are staged next to the specfile and listed individually
    # so the package never owns OS directories.
    etc_staging_dir = Path(specfile).parent / "etc_staging"
    etc_files = []
    if is_etc_install_enabled(pkg_info) and stage_etc_files(
        sourcedir_list, etc_staging_dir, version, config.version_suffix
    ):
        etc_files = list_etc_entries(etc_staging_dir)

    env = Environment(
        loader=FileSystemLoader(str(SCRIPT_DIR)),
        autoescape=select_autoescape(
            enabled_extensions=("html", "htm", "xml"),
            default_for_string=True,
            default=False,
        ),
    )
    template = env.get_template("template/rpm_specfile.j2")
    context = {
        "pkg_name": pkg_name,
        "version": version,
        "release": config.version_suffix,
        "build_arch": config.arch or pkg_info.get("BuildArch", platform.machine()),
        "description_short": pkg_info.get("Description_Short"),
        "description_long": pkg_info.get("Description_Long"),
        "group": pkg_info.get("Group"),
        "pkg_license": pkg_info.get("License"),
        "vendor": pkg_info.get("Vendor"),
        "install_prefix": config.install_prefix,
        "requires": requires,
        "provides": provides,
        "obsoletes": obsoletes,
        "conflicts": conflicts,
        "rpmrecommends": rpmrecommends,
        "rpmsuggests": rpmsuggests,
        "disable_rpm_strip": True,
        "sourcedir_list": sourcedir_list,
        "rpm_scripts": rpm_scripts,
        "exclude_libpython_requires": exclude_libpython_requires,
        "etc_staging_dir": etc_staging_dir,
        "etc_files": etc_files,
    }

    with open(specfile, "w", encoding="utf-8") as f:
        f.write(template.render(context))

    return True


def generate_rpm_postscripts(pkg_info, config: PackageConfig):
    """Generate RPM %post and %preun sections.

    Parameters:
    pkg_info: Package details parsed from a JSON file
    config: Configuration object containing package metadata

    Returns: Dictionary containing rendered RPM script sections.
    """

    pkg_name = pkg_info.get("Package")
    if not pkg_name:
        raise ValueError("Package metadata does not contain a valid 'Package' name")

    alternatives_binaries = load_alternatives_binaries()
    json_pkg_config = alternatives_binaries.get(pkg_name)

    if json_pkg_config is None:
        raise ValueError(
            f"No alternatives configuration found for RPM package " f"{pkg_name!r}"
        )

    parts = config.rocm_version.split(".")

    if len(parts) < 3:
        raise ValueError(
            f"Version string '{config.rocm_version}' does not have "
            "major.minor.patch versions"
        )

    version_major_match = re.match(r"^\d+", parts[0])
    version_minor_match = re.match(r"^\d+", parts[1])
    version_patch_match = re.match(r"^\d+", parts[2])

    if not all(
        (
            version_major_match,
            version_minor_match,
            version_patch_match,
        )
    ):
        raise ValueError(f"Unable to parse version string '{config.rocm_version}'")

    env = Environment(
        loader=FileSystemLoader(str(SCRIPT_DIR)),
        autoescape=select_autoescape(
            enabled_extensions=("html", "htm", "xml"),
            default_for_string=True,
            default=False,
        ),
    )

    rpm_sections = {
        "preinst": "%pre",
        "postinst": "%post",
        "prerm": "%preun",
        "postrm": "%postun",
    }

    scripts = json_pkg_config["scripts"]
    binaries = json_pkg_config["binaries"]
    core_symlinks = is_key_defined(json_pkg_config, "core_symlinks")
    llvm_symlinks = is_key_defined(json_pkg_config, "llvm_symlinks")
    enable_ldconfig = is_key_defined(json_pkg_config, "enable_ldconfig")

    unsupported_scripts = set(scripts) - set(rpm_sections)
    if unsupported_scripts:
        raise ValueError(
            f"Unsupported RPM maintainer scripts for package "
            f"{pkg_name!r}: {sorted(unsupported_scripts)}"
        )

    context = {
        "install_prefix": config.install_prefix,
        "version_major": int(version_major_match.group()),
        "version_minor": int(version_minor_match.group()),
        "version_patch": int(version_patch_match.group()),
        "target": "rpm",
        "package_name": pkg_name,
        "binaries": binaries,
        "core_symlinks": core_symlinks,
        "llvm_symlinks": llvm_symlinks,
        "enable_ldconfig": enable_ldconfig,
    }

    rpm_script_sections = {}

    for script in scripts:
        rpm_section = rpm_sections[script]
        template_name = f"template/scripts/amdrocm-{script}.j2"
        template = env.get_template(template_name)
        rpm_script_sections[rpm_section] = template.render(context)

    return rpm_script_sections


def package_with_rpmbuild(spec_file):
    """Generate a RPM package using `rpmbuild`

    Parameters:
    spec_file: Path to the RPM spec file

    Returns: None
    """
    logger.debug("package_with_rpmbuild")
    # Build the command
    cmd = [
        "rpmbuild",
        "-bb",
        spec_file,
        "--define",
        f"_topdir {spec_file.parent}",
    ]

    # Execute the command
    try:
        subprocess.run(cmd, check=True)
        logger.info(f"RPM Package built successfully: {spec_file.parent.name}\n")
    except subprocess.CalledProcessError as e:
        logger.error(f"Error building RPM package: {spec_file.parent.name}: {e}")
        sys.exit(e.returncode)
