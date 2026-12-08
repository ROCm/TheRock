# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Builds artifacts from a descriptor.

See `artifacts` for a general description of artifacts and utilities for processing
them once built.
"""

import os
from pathlib import Path
import platform

from _therock_utils.pattern_match import PatternMatcher, MatchPredicate
from _therock_utils.artifacts import _identical_entries


class ComponentDefaults:
    """Defaults for to apply to artifact merging by component name."""

    ALL: dict[str, "ComponentDefaults"] = {}

    def __init__(self, name: str = "", includes=(), excludes=(), extends=()):
        self.includes = list(includes)
        self.excludes = list(excludes)
        self.extends = list(extends)
        if name:
            if name in ComponentDefaults.ALL:
                raise KeyError(f"ComponentDefaults {name} already defined")
            ComponentDefaults.ALL[name] = self

    @staticmethod
    def get(name: str) -> "ComponentDefaults":
        return ComponentDefaults.ALL.get(name) or ComponentDefaults(name)


# Component extends chain (each component skips files claimed by predecessors):
#
#   lib → run → dbg → dev → sys → doc → test
#
# Artifact TOML descriptors should list components in this order so that
# the file layout mirrors the processing priority.
#
# See docs/development/artifacts.md for full documentation.

# Split debug info (THEROCK_SPLIT_DEBUG_INFO) emits files under a top-level
# .build-id/ tree. These are reserved for the 'dbg' component: no other
# component may claim them, or they would be shipped inside the runtime artifact
# and 'dbg' would silently be empty. This is applied unconditionally in
# ComponentBasedirDescriptor rather than as a component default, because a
# descriptor using `default_patterns = false` would otherwise opt out of it and
# sweep up the whole tree (see base/aux-overlay). A descriptor that genuinely
# needs these files elsewhere can still force_include them.
DEBUG_INFO_RESERVED_PATTERN = ".build-id/**"

# Lib components include shared libraries, dlls and any assets needed for use
# of shared libraries at runtime. Files are included by name pattern and
# descriptors should include/exclude non-standard variations.
ComponentDefaults(
    "lib",
    includes=[
        "**/*.dll",
        "**/*.dylib",
        "**/*.dylib.*",
        "**/*.so",
        "**/*.so.*",
    ],
    excludes=[],
)

# Run components layer on top of 'lib' components and also include executables
# and tools that are not needed by library consumers. Descriptors should
# explicitly include "bin" directory contents as needed.
# WARNING: 'run' has no default includes, so a bare entry like
#   [components.run."some/stage"]
# acts as a catch-all that claims ALL files not matched by 'lib'. This prevents
# later components (dev, sys, doc, test) from claiming files in that stage dir.
# (.build-id/** is excluded unconditionally so that 'dbg' is never starved by
# such a catch-all.)
# Always use explicit includes on run, or omit it for stage dirs where dev/test
# content is expected.
ComponentDefaults("run", extends=["lib"])

# Debug components collect all platform-specific debug file patterns.
ComponentDefaults(
    "dbg",
    includes=[
        # Linux build-id based debug files.
        ".build-id/**/*.debug",
    ],
    extends=["run"],
)

# Dev components include static libraries, build-time configuration files
# (cmake, pkgconfig, modulefiles), and headers. Descriptors should explicitly
# include header or package file sub-trees that do not have an explicit "cmake"
# or "include" path component in them.
ComponentDefaults(
    "dev",
    includes=[
        "**/*.a",
        "**/*.lib",
        "**/cmake/**",
        "**/include/**",
        "**/share/modulefiles/**",
        "**/pkgconfig/**",
    ],
    excludes=[],
    extends=["dbg"],
)

# Sys components collect system-level configuration files that must be
# installed into OS-managed directories outside the ROCm prefix (ldconfig
# drop-ins, OpenCL ICD registrations, systemd units). Installers copy these
# into the corresponding system paths. Documentation under usr/ is left for
# 'doc', which follows 'sys' in the extends chain.
ComponentDefaults(
    "sys",
    includes=[
        "**/etc/**",
        "**/usr/**",
    ],
    excludes=["**/share/doc/**"],
    extends=["dev"],
)

# Doc components collect documentation files (typically under share/doc/).
ComponentDefaults("doc", includes=["**/share/doc/**"], extends=["sys"])

# Test components are last in the extends chain. Descriptors that want specific
# files in test (instead of run) must exclude those files from run.
# Like 'run', this has no default includes and so also acts as a catch-all.
ComponentDefaults("test", extends=["doc"])


class ArtifactDescriptor:
    """An artifact descriptor is typically loaded from a TOML file with records like:

        "components" : dict of covered component names
            "{component_name}": dict of build/ relative paths to materialize
                "{stage_directory}":
                    "default_patterns": bool (default True) whether component default
                        patterns are used
                    "include": str or list[str] of include patterns
                    "exclude": str or list[str] of exclude patterns
                    "force_include": str or list[str] of include patterns that if
                        matched, force inclusion, regardless of whether they match
                        an exclude pattern.
                    "optional": if true and the directory does not exist, it
                      is not an error. Use for optionally built projects. This
                      can also be either a string or array of strings, which
                      are interpreted as a platform name. If the case-insensitive
                      `platform.system()` equals one of them, then it is
                      considered optional.
    Most sections can typically be blank because by default they use
    component specific include/exclude patterns (see `COMPONENT_DEFAULTS` above)
    that cover most common cases. Local deviations must be added explicitly
    in the descriptor.
    """

    ALLOWED_KEYS = set(
        [
            "components",
            "options",
        ]
    )

    def __init__(self, record: dict, *, artifact_name: str):
        if not artifact_name:
            raise ValueError("artifact_name is required")
        _check_allowed_keys(record, ArtifactDescriptor.ALLOWED_KEYS)
        self.artifact_name = artifact_name
        self.components: dict[str, "ComponentDescriptor"] = {}

        # Handle options.
        try:
            options_record = record["options"]
        except KeyError:
            options_record = {}
        if not isinstance(options_record, dict):
            raise ValueError("Expected 'options' to be a table")
        self.options = OptionsDescriptor(options_record)

        # Populate components record.
        try:
            components_record = record["components"]
        except KeyError:
            # No components.
            pass
        else:
            if not isinstance(components_record, dict):
                raise ValueError(f"Expected 'components' to be a table")
            for name, component_record in components_record.items():
                component = ComponentDescriptor(
                    name, component_record, artifact_name=artifact_name
                )
                self.components[name] = component

        # Add an empty component for each default component, since they form a
        # chain of extensions that must exist.
        for default_name in ComponentDefaults.ALL.keys():
            if default_name not in self.components:
                self.components[default_name] = ComponentDescriptor(
                    default_name, {}, artifact_name=artifact_name
                )

        self._inject_debug_basedirs(artifact_name=artifact_name)

    def _inject_debug_basedirs(self, *, artifact_name: str):
        """Mirrors every binary-bearing basedir into the 'dbg' component.

        Split debug info (THEROCK_SPLIT_DEBUG_INFO) emits .build-id/**/*.debug
        into the stage dir of any subproject that links a shared library or
        executable. A descriptor that declares 'lib'/'run' for a stage dir but
        not 'dbg' would leave those files unclaimed, which is a hard error in
        verify(). Rather than requiring every descriptor to repeat a 'dbg'
        stanza, synthesize one so that the default pattern applies.
        """
        dbg = self.components["dbg"]
        for source_name in ("lib", "run"):
            source = self.components.get(source_name)
            if source is None:
                continue
            for basedir_relpath, source_bd in source.basedirs.items():
                if basedir_relpath in dbg.basedirs:
                    continue
                injected = ComponentBasedirDescriptor(
                    dbg, basedir_relpath, {}, artifact_name=artifact_name
                )
                # A stage dir that is optional for lib/run (e.g. platform
                # specific) must stay optional for dbg, or verify() would fail
                # on "marked non-optional but does not exist".
                injected.optional = source_bd.optional
                dbg.basedirs[basedir_relpath] = injected

    @staticmethod
    def load_toml_file(p: Path, *, artifact_name: str) -> "ArtifactDescriptor":
        try:
            import tomllib
        except ModuleNotFoundError:
            # Python <= 3.10 compatibility (requires install of 'tomli' package)
            import tomli as tomllib
        with open(p, "rb") as f:
            kwdict = tomllib.load(f)
        try:
            return ArtifactDescriptor(kwdict or {}, artifact_name=artifact_name)
        except ValueError as e:
            raise ValueError(f"{str(e)} (while loading descriptor from {p})")
        except Exception as e:
            raise ValueError(f"Error while loading descriptor from {p}") from e


class OptionsDescriptor:
    ALLOWED_KEYS = set(["unmatched_include", "unmatched_exclude"])

    def __init__(self, record: dict):
        _check_allowed_keys(record, OptionsDescriptor.ALLOWED_KEYS)
        unmatched_include = _dup_list_or_str(record.get("unmatched_include"))
        unmatched_exclude = _dup_list_or_str(record.get("unmatched_exclude"))
        self.unmatched_pattern = MatchPredicate(unmatched_include, unmatched_exclude)


class ComponentDescriptor:
    ALLOWED_KEYS = set(["extends"])

    def __init__(self, name, record: dict, *, artifact_name: str):
        self.name = name
        self.artifact_name = artifact_name
        self.basedirs: dict[str, ComponentBasedirDescriptor] = {}
        # All dict-valued fields are basedir_records. Others are fields.
        basedir_records: dict[str, dict] = {}
        fields = {}
        for key, value in record.items():
            if isinstance(value, dict):
                basedir_records[key] = value
            else:
                fields[key] = value
        _check_allowed_keys(fields, ComponentDescriptor.ALLOWED_KEYS)

        # Resolve extends if explicit or get it from defaults.
        optional_extends = fields.get("extends")
        if optional_extends is None:
            self.extends = list(self.defaults.extends)
        else:
            self.extends = _dup_list_or_str(optional_extends)

        # Instantiate all children.
        for basedir_relpath, basedir_record in basedir_records.items():
            self.basedirs[basedir_relpath] = ComponentBasedirDescriptor(
                self, basedir_relpath, basedir_record, artifact_name=artifact_name
            )

    @staticmethod
    def empty(self, name: str) -> "ComponentDescriptor":
        return ComponentDescriptor(name, {})

    @property
    def defaults(self) -> ComponentDefaults:
        found = ComponentDefaults.ALL.get(self.name)
        if not found:
            return ComponentDefaults()
        return found


class ComponentBasedirDescriptor:
    ALLOWED_KEYS = set(
        [
            "default_patterns",
            "exclude",
            "force_include",
            "include",
            "optional",
        ]
    )

    def __init__(
        self,
        component: ComponentDescriptor,
        basedir_relpath: str,
        record: dict,
        *,
        artifact_name: str,
    ):
        _check_allowed_keys(record, ComponentBasedirDescriptor.ALLOWED_KEYS)
        self.basedir_relpath = basedir_relpath
        self.optional = _evaluate_optional(record.get("optional"))
        use_default_patterns = record.get("default_patterns", True)
        defaults = component.defaults

        includes = _dup_list_or_str(record.get("include"))
        if use_default_patterns:
            includes.extend(defaults.includes)

        excludes = _dup_list_or_str(record.get("exclude"))
        if use_default_patterns:
            excludes.extend(defaults.excludes)
        # Reserve the split debug info tree for 'dbg'. This is deliberately not
        # conditional on use_default_patterns: the components that would claim
        # it are the catch-alls ('run', 'test') and descriptors that opt out of
        # default patterns entirely, which are exactly the cases that must not
        # silently absorb debug files.
        if component.name != "dbg":
            excludes.append(DEBUG_INFO_RESERVED_PATTERN)
        force_includes = _dup_list_or_str(record.get("force_include"))

        # Add kpack patterns to force_includes so they don't interfere with
        # the normal include pattern matching. If added to includes, they would
        # cause files to be excluded when includes is otherwise empty.
        force_includes.append(f".kpack/{artifact_name}_{component.name}.kpm")
        force_includes.append(f".kpack/{artifact_name}_{component.name}_*.kpack")

        self.predicate = MatchPredicate(
            includes=includes,
            excludes=excludes,
            force_includes=force_includes,
        )


class ComponentContents:
    def __init__(self, cd: ComponentDescriptor):
        self.component_descriptor = cd
        # We poke any files that we want in this component directly into this
        # pattern matcher.
        self.basedir_contents: dict[str, PatternMatcher] = dict()

    def write_artifact(self, destdir: Path):
        for basedir_relpath, pm in self.basedir_contents.items():
            pm.copy_to(
                destdir=destdir,
                destprefix=basedir_relpath + "/",
                remove_dest=False,
                always_copy=True,
            )
        # Write a manifest containing relative paths of all base directories.
        manifest_path = destdir / "artifact_manifest.txt"
        manifest_path.write_text("\n".join(self.basedir_contents.keys()) + "\n")


class ComponentScanner:
    """Takes an ArtifactDescriptor and sorts all files into a component."""

    def __init__(self, root_dir: Path, ad: ArtifactDescriptor):
        self.artifact = ad
        self.root_dir = root_dir

        # Each distinct basedir gets one PatternMatcher, so that we only scan
        # each directory once.
        self.basedir_cache: dict[str, PatternMatcher] = dict()

        # As we resolve a component, store it here.
        self.components: dict[str, ComponentContents] = dict()

        # A flattened path belongs to one component. That component may retain
        # equivalent copies from multiple stages for prebuilt restoration.
        self.path_owners: dict[str, tuple[str, os.DirEntry[str]]] = {}

        # Map of the first stage/relpath pair to the DirEntry that we have seen
        # across all components.
        self.all_entries: dict[tuple[str, str], os.DirEntry[str]] = dict()

        # Set of all stage/relpath pairs that have been consumed by some
        # component. Together with all_entries, this can be used to lint for
        # unmatched paths.
        self.matched_relpaths: set[tuple[str, str]] = set()

        # Any basedirs that were found missing during processing.
        self.missing_basedirs: set[str] = set()

        # Now process each component descriptor in a worklist fashion, populating
        # it when it has no extends that are unresolved.
        worklist: list[ComponentDescriptor] = list(ad.components.values())
        next_worklist: list[ComponentDescriptor] = []
        forward_progress = True
        while worklist:
            # Error if we did not make forward progress.
            if not forward_progress:
                illegal_names = ", ".join(
                    [f"{cd.name} -> {'|'.join(cd.extends)}" for cd in worklist]
                )
                raise ValueError(
                    f"The following components have non existing or circular extends: "
                    f"{illegal_names}"
                )
            forward_progress = False

            # Make one pass over the worklist.
            for cd in worklist:
                # If all extends have been populated, then we can process.
                extends = self._resolve_extends(cd.extends)
                if extends is None:
                    # Indicates that one or more extends are not yet resolved.
                    # Will try again on the next pass.
                    next_worklist.append(cd)
                    continue

                self._populate_component(cd)
                forward_progress = True

            # Swap worklist.
            worklist = next_worklist
            next_worklist = []

    def verify(self):
        for component in self.components.values():
            # Check for non-optional but empty.
            for basedir, pm in component.basedir_contents.items():
                bd_desc = component.component_descriptor.basedirs[basedir]
                if basedir in self.missing_basedirs and not bd_desc.optional:
                    raise ValueError(
                        f"Directory {basedir} of {component.component_descriptor.name}: "
                        f"marked non-optional but does not exist"
                    )

        # Check for undeclared unmatched.
        unmatched_files = self.unmatched_files
        undeclared_relpaths = set()
        for relpath, direntry in unmatched_files:
            if self.artifact.options.unmatched_pattern.matches(relpath, direntry):
                undeclared_relpaths.add(relpath)
        if undeclared_relpaths:
            raise ValueError(
                f"Unmatched artifact files. To allow these, add an "
                f"options.unmatched_exclude list to the artifact descriptor: "
                f"{', '.join(undeclared_relpaths)}"
            )

    @property
    def unmatched_files(self) -> list[tuple[str, os.DirEntry[str]]]:
        return [
            (relpath, direntry)
            for (basedir, relpath), direntry in self.all_entries.items()
            if (basedir, relpath) not in self.matched_relpaths and not direntry.is_dir()
        ]

    @property
    def all_basedirs(self) -> list[str]:
        return list(self.basedir_cache.keys())

    def _populate_component(self, cd: ComponentDescriptor):
        contents = ComponentContents(cd)

        # Process each basedir.
        for bd in cd.basedirs.values():
            pm = self._get_basedir(bd.basedir_relpath)
            dest_pm = PatternMatcher()
            contents.basedir_contents[bd.basedir_relpath] = dest_pm
            for relpath, direntry in pm.matches():
                entry_key = (bd.basedir_relpath, relpath)
                if entry_key not in self.all_entries:
                    self.all_entries[entry_key] = direntry
                if bd.predicate.matches(relpath, direntry):
                    owner = self.path_owners.get(relpath)
                    if owner is not None:
                        owner_name, previous = owner
                        if previous.path != direntry.path and not _identical_entries(
                            previous, direntry
                        ):
                            raise ValueError(
                                f"Conflicting artifact path {relpath}: "
                                f"{previous.path} and {direntry.path}"
                            )
                        self.matched_relpaths.add(entry_key)
                        if owner_name != cd.name:
                            continue
                    else:
                        self.path_owners[relpath] = (cd.name, direntry)
                    # Match. Add it.
                    self.matched_relpaths.add(entry_key)
                    dest_pm.add_entry(relpath, direntry)

        # Memorize that we have processed this descriptor.
        self.components[cd.name] = contents

    def _resolve_extends(self, extends: list[str]) -> set[ComponentDescriptor] | None:
        cds: set[ComponentDescriptor] = set()
        for name in extends:
            cd = self.components.get(name)
            if cd is None:
                return None
            cds.add(cd)
        return cds

    def _get_basedir(self, basedir: str) -> PatternMatcher:
        pm = self.basedir_cache.get(basedir)
        if pm is None:
            pm = PatternMatcher()
            full_path = self.root_dir / basedir
            if full_path.exists():
                pm.add_basedir(self.root_dir / basedir)
                self.basedir_cache[basedir] = pm
            else:
                self.missing_basedirs.add(basedir)
        return pm


def _check_allowed_keys(record: dict, allowed_keys: set[str]):
    for key in record.keys():
        if key not in allowed_keys:
            raise ValueError(
                f"Descriptor contains illegal key: '{key}' (keys: {record.keys()}) "
                f"(allowed: {allowed_keys})"
            )


def _evaluate_optional(optional_value) -> bool:
    """Returns true if the given value should be considered optional on this platform.

    It can be either a str, list of str, or a truthy value. If a str/list, then it will
    return true if any of the strings match the case insensitive
    `platform.system()`.
    """
    if optional_value is None:
        return False
    if isinstance(optional_value, str):
        optional_value = [optional_value]
    if isinstance(optional_value, list):
        system_name = platform.system().lower()
        for v in optional_value:
            if str(v).lower() == system_name:
                return True
        return False
    return bool(optional_value)


def _dup_list_or_str(v: list[str] | str | None) -> list[str]:
    if not isinstance(v, (list, str, type(None))):
        raise ValueError(f"Expected list, str or None but got: {v}")
    if not v:
        return []
    if isinstance(v, str):
        return [v]
    return [str(it) for it in v]
