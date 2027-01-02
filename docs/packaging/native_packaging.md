# ROCm Native Packaging via TheRock

Given ROCk artifact directories, perform surgery to re-layout them for
distribution as Debian and RPM packages.

This process involves both the reorganization of artifacts and the
execution of package management tools

To configure a system package manager to install ROCm from a public repository,
see [rocm_repo_setup.md](rocm_repo_setup.md).

## General Design

The required packages and their details are stored in a JSON file
named package.json. Packages are generated based on the entries in this file

We generate two types of packages:

- RPM packages: Used for installation on Linux distributions such as
  RHEL, SLES, and AlmaLinux. A spec file is created using the Jinja2 template.
  This spec file is then populated with package details obtained from
  the JSON file. Finally, the package is generated using rpmbuild

- Debian Packages: Used for installation on Ubuntu.
  A Debian changelog, control, install, and rules file are created
  using the Jinja2 template. These files are then populated with the
  package details. The required package contents are copied to the
  debian folder. Finally, the package is generated using dpkg-buildpackage.

The generated packages are moved to the destination directory.

## Workflow

![Building Package](assets/native_packaging.drawio.svg#gh-light-mode-only)
![Building Package (dark)](assets/native_packaging.drawio.svg#gh-dark-mode-only)

## Versioned and Non-Versioned Packages

For each entry in the JSON file, a non-versioned package and
a versioned package will be created.
Each non-versioned package is associated with the corresponding versioned
package. A non-versioned package acts as a meta-package and does not
contain any contents. It always has a dependency on the versioned package.
The versioned package contains the actual package contents and may
depend on other packages.

## Development Packages

The development packages are named with the suffix -devel in package.json.
For the RPM use case, this naming convention is valid. However, for the
Debian use case, the suffix should be -dev. Therefore, for Debian packages,
the names are updated to use -dev.

## RPATH Packages

By default, RUNPATH in binaries and libraries is converted to RPATH during
packaging. This ensures proper library loading behavior. To keep RUNPATH
instead, use the `--runpath-pkg` option.

## Cleanup

By default, the packaging build/staging directory and the artifacts
directory are removed after packaging completes. To keep both around, e.g.
to debug a failed packaging run, use the `--no-clean-build` option.

## Package architecture

By default the architecture of each produced package is derived from the
machine running the packaging build:

- DEB: the Debian architecture reported by `dpkg --print-architecture`
  (for example `amd64`, `ppc64el`, `arm64`).
- RPM: the machine architecture reported by `platform.machine()`
  (for example `x86_64`, `ppc64le`, `aarch64`).

Pass `--arch <uname -m value>` to `build_package.py` to override this and
stamp a specific target architecture instead (for example `--arch x86_64`).
The value uses `uname -m` spelling; for DEB it is mapped to the corresponding
Debian name. This is intended for future cross-compilation flows, where the
build-host architecture differs from the target.

## Fields in package.json

Mandatory fields for a package entry in package.json.

- Package: The name of the package to be created.
- Maintainer: The maintainer of the package.
- Description_Short: A short summary of the package.
- Description_Long: A detailed description of the package.
- Artifact: The ROCk artifact name, excluding the component field and everything that follows it.
- Artifact_Subdir: The ROCk artifact subdirectory from which the package contents are copied.
- Components: Specifies the ROCk artifact components required for the package.
- Homepage: The homepage URL of the package.
- Vendor: The vendor of the package.
- License: The license under which the package is distributed.
- Group: The group or category of the package.
- Priority: The priority level of the package.
- Section: The section under which the package falls.
- Gfxarch: Indicates that the package is associated with a graphics architecture.
- DEBDepends: The list of dependency packages. Applies to Debian packages.
- RPMRequires: The list of dependency packages. Applies to RPM packages.

Optional Fields

- Composite: Indicates that the ROCk package is marked as composite.
- Includes: Used only for composite packages. If the Includes field is present,
- the package is created using the packages listed in Includes. If no Includes
  field is specified, the Components field will be used instead.
- DisablePackaging: Disables the creation of the package.
- Disable_DWZ: Skip DWZ processing. Applies to Debian packages.
- Install_Etc: Installs the package's `etc/` files at the system `/etc` (as regular package files) instead of under the install prefix. Enabled case by case; currently only amdrocm-opencl.
- Provides: Indicates that a package provides the functionality of another package.
- Replaces: Indicates that a package replaces another package.

## S3 Configuration and Package Repository URLs

The following table shows the S3 bucket configuration and public repository URLs for each release type. This configuration is used by `build_tools/packaging/linux/get_s3_config.py`. CI workflows build repository metadata locally with `build_tools/packaging/linux/build_package_repo.py` (after the simulate install test), then upload with `build_tools/packaging/linux/upload_package_repo.py`.

### Current Multi-Arch Release Packages

Final multi-arch release packages are published under the ROCm Core product
hierarchy. This layout starts with ROCm 10.1 nightlies and ROCm 10.0 stable
releases. Earlier releases remain in the
[legacy multi-arch release locations](legacy_multi_arch_releases.md).

The `dev`, `nightly`, and BKC streams retain each run under a
`YYYYMMDD-<run-id>` directory. Prerelease publication updates the fixed `rc`
repository prefix.

| Release type                 | Final bucket                    | S3 prefix                                          | Public repository parent                                        |
| ---------------------------- | ------------------------------- | -------------------------------------------------- | --------------------------------------------------------------- |
| **dev**                      | `therock-repo-amd-dev-core`     | `v5/rocm/core/packages/{deb,rpm}/<date>-<run-id>/` | `https://dev.repo.amd.com/rocm/core/packages/<os-profile>/`     |
| **nightly**                  | `therock-repo-amd-nightly-core` | `v5/rocm/core/packages/{deb,rpm}/<date>-<run-id>/` | `https://nightly.repo.amd.com/rocm/core/packages/<os-profile>/` |
| **prerelease**               | `therock-repo-amd-rc-core`      | `v5/rocm/core/packages/{deb,rpm}/`                 | `https://rc.repo.amd.com/rocm/core/packages/<os-profile>/`      |
| **dev-bkc**, **nightly-bkc** | `therock-repo-amd-bkc-core`     | `v5/rocm/core/packages/{deb,rpm}/<date>-<run-id>/` | `https://bkc.repo.amd.com/rocm/core/packages/<os-profile>/`     |
| **release**                  | Manually promoted               | `v5/rocm/core/packages/{deb,rpm}/`                 | `https://stable.repo.amd.com/rocm/core/packages/<os-profile>/`  |

ASAN package repositories use the parallel `packages-asan` parent. RPM
repository URLs append `x86_64/` below the selected run directory or OS
profile.

### Legacy GFX-Specific Package Publication

The table below documents the legacy per-family publication layout. These URLs
remain valid for historical releases and must not be rewritten to the current
product layout.

| Release Type                       | S3 Bucket                       | S3 Prefix                                                                                                         | DEB Install URL                                                                                                      | RPM Install URL                                                                                                              |
| ---------------------------------- | ------------------------------- | ----------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| **dev**                            | `therock-dev-packages`          | `{pkg_type}/{yyyymmdd}-{artifact_id}`<br>Example: `deb/20260406-12345678`                                         | `https://rocm.devreleases.amd.com/deb/{yyyymmdd}-{artifact_id}`                                                      | `https://rocm.devreleases.amd.com/rpm/{yyyymmdd}-{artifact_id}/x86_64/`                                                      |
| **nightly**                        | `therock-nightly-packages`      | `{pkg_type}/{yyyymmdd}-{artifact_id}`<br>Example: `deb/20260406-12345678`                                         | `https://rocm.nightlies.amd.com/deb/{yyyymmdd}-{artifact_id}`                                                        | `https://rocm.nightlies.amd.com/rpm/{yyyymmdd}-{artifact_id}/x86_64/`                                                        |
| **prerelease**                     | `therock-prerelease-packages`   | `v3/packages/{pkg_type}`<br>Example: `v3/packages/deb`                                                            | `https://rocm.prereleases.amd.com/packages/ubuntu2404`                                                               | `https://rocm.prereleases.amd.com/packages/rhel10/x86_64/`                                                                   |
| **release**                        | `therock-release-packages`      | `v3/packages/{pkg_type}`<br>Example: `v3/packages/deb`                                                            | `https://repo.amd.com/rocm/packages/ubuntu2404`                                                                      | `https://repo.amd.com/rocm/packages/rhel10/x86_64/`                                                                          |
| **ci** (ROCm/TheRock)<br>*DEFAULT* | `therock-ci-artifacts`          | `{artifact_id}-{platform}/packages/{pkg_type}`<br>Example: `12345678-linux/packages/deb`                          | `https://therock-ci-artifacts.s3.us-east-2.amazonaws.com/{artifact_id}-{platform}/packages/deb`                      | `https://therock-ci-artifacts.s3.us-east-2.amazonaws.com/{artifact_id}-{platform}/packages/rpm/x86_64/`                      |
| **ci** (Fork/External)             | `therock-ci-artifacts-external` | `{repo_name}/{artifact_id}-{platform}/packages/{pkg_type}`<br>Example: `someone-fork/12345678-linux/packages/deb` | `https://therock-ci-artifacts-external.s3.us-east-2.amazonaws.com/{repo_name}/{artifact_id}-{platform}/packages/deb` | `https://therock-ci-artifacts-external.s3.us-east-2.amazonaws.com/{repo_name}/{artifact_id}-{platform}/packages/rpm/x86_64/` |

### Multi-Arch Artifact Handoff

Before final publication, multi-arch packages are uploaded to a separate
artifact bucket. For CI builds (default, fork, external), the same bucket and
prefix as GFX-specific packages are used. These artifact locations remain
unchanged by the final `repo.amd.com` product layout.

| Release Type                       | Multi-Arch S3 Bucket            | Multi-Arch S3 Prefix                                                                                              |
| ---------------------------------- | ------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| **dev**                            | `therock-dev-artifacts`         | `{artifact_id}-{platform}/packages/{pkg_type}`<br>Example: `12345678-linux/packages/deb`                          |
| **nightly**                        | `therock-nightly-artifacts`     | `{artifact_id}-{platform}/packages/{pkg_type}`<br>Example: `12345678-linux/packages/deb`                          |
| **prerelease**                     | `therock-prerelease-artifacts`  | `{artifact_id}-{platform}/packages/{pkg_type}`<br>Example: `12345678-linux/packages/deb`                          |
| **release**                        | `therock-release-artifacts`     | `{artifact_id}-{platform}/packages/{pkg_type}`<br>Example: `12345678-linux/packages/deb`                          |
| **ci** (ROCm/TheRock)<br>*DEFAULT* | `therock-ci-artifacts`          | `{artifact_id}-{platform}/packages/{pkg_type}`<br>Example: `12345678-linux/packages/deb`                          |
| **ci** (Fork/External)             | `therock-ci-artifacts-external` | `{repo_name}/{artifact_id}-{platform}/packages/{pkg_type}`<br>Example: `someone-fork/12345678-linux/packages/deb` |

**Notes:**

- RPM repositories always append `/x86_64/` subdirectory for yum/dnf compatibility
- CI install URLs include the `us-east-2` region: `*.s3.us-east-2.amazonaws.com`
- `get_s3_config.py` returns both `s3_bucket`/`s3_prefix` (native packages) and `multi_arch_s3_bucket`/`multi_arch_s3_prefix` (multi-arch artifacts)
- Variables:
  - `{pkg_type}`: Package type (`deb` or `rpm`)
  - `{yyyymmdd}`: Date in YYYYMMDD format
  - `{artifact_id}`: GitHub Actions run ID or custom artifact identifier
  - `{platform}`: Platform name (`linux` or `windows`)
  - `{repo_name}`: Repository name with `/` replaced by `-` (e.g., `ROCm-TheRock`, `someone-fork`)

## Building Packages

The `--target` argument specifies the GFX architecture(s) for which device packages should be built.
If not provided, the script will automatically detect available architectures from the artifact directory.
Architecture-specific packages are split into a host package, one device package per architecture,
and a versioned meta package, alongside the usual non-versioned package; see
[nativepackage_dependency_tree.md](nativepackage_dependency_tree.md).

### Auto-detection (Recommended)

```bash
./build_tools/packaging/linux/build_package.py \
   --artifacts-dir ./ARTIFACTS_DIR \
   --dest-dir ./OUTPUT_PKG \
   --rocm-version 7.1.0 \
   --pkg-type rpm
```

The script will scan the artifact directory and automatically detect GFX architectures
from directory names matching the pattern `{name}_{component}_{target_family}`
(e.g., `blas_lib_gfx1100`, `miopen_lib_gfx942`).

### Explicit Target Specification

```bash
./build_tools/packaging/linux/build_package.py \
   --artifacts-dir ./ARTIFACTS_DIR \
   --target gfx942 gfx1100 \
   --dest-dir ./OUTPUT_PKG \
   --rocm-version 7.1.0 \
   --pkg-type rpm
```

You can specify one or more targets explicitly if needed. Multiple targets can be provided
space-separated, comma-separated, or semicolon-separated.

To install locally built packages

- Directly install the RPM packages by file name:<br>
  rpm -i package_name

- Directly install the Debian packages by file name:<br>
  dpkg -i package_name

### Configuring your Python Project Dependencies

Python version required : python 3.12 or above<br>
Ubuntu(24.04):<br>
apt update<br>
apt install -y python3 python3-venv python3-pip git<br>
apt install -y debhelper<br>
apt install -y rpm<br>
apt install -y llvm-20<br>

# Clone the repository

git clone https://github.com/ROCm/TheRock.git
cd TheRock
python3 -m venv .venv && source .venv/bin/activate<br>
pip install -r build_tools/packaging/linux/requirements.txt<br>

### Usage

RPM package with auto-detected architectures:<br>

```bash
./build_tools/packaging/linux/build_package.py \
   --artifacts-dir ./ARTIFACTS_DIR \
   --dest-dir ./OUTPUT_PKG \
   --rocm-version 7.1.0 \
   --version-suffix build_type \
   --pkg-type rpm
```

RPM package with explicit targets:<br>

```bash
./build_tools/packaging/linux/build_package.py \
   --artifacts-dir ./ARTIFACTS_DIR \
   --target gfx942 gfx1100 \
   --dest-dir ./OUTPUT_PKG \
   --rocm-version 7.1.0 \
   --version-suffix build_type \
   --pkg-type rpm
```

Debian package with auto-detected architectures:<br>

```bash
./build_tools/packaging/linux/build_package.py \
   --artifacts-dir ./ARTIFACTS_DIR \
   --dest-dir ./OUTPUT_PKG \
   --rocm-version 7.1.0 \
   --version-suffix build_type \
   --pkg-type deb
```

Debian package with explicit targets:<br>

```bash
./build_tools/packaging/linux/build_package.py \
   --artifacts-dir ./ARTIFACTS_DIR \
   --target gfx942 gfx1100 \
   --dest-dir ./OUTPUT_PKG \
   --rocm-version 7.1.0 \
   --version-suffix build_type \
   --pkg-type deb
```

Debian package with RUNPATH preserved (skip RPATH conversion):<br>

```bash
./build_tools/packaging/linux/build_package.py \
   --artifacts-dir ./ARTIFACTS_DIR \
   --dest-dir ./OUTPUT_PKG \
   --rocm-version 7.1.0 \
   --pkg-type deb \
   --version-suffix build_type \
   --runpath-pkg
```

### DEB compression

`--deb-compression` selects the DEB payload compression (ignored for RPM):

- `auto` (default): `zstd -9` when the machine has 4 or fewer usable CPUs,
  `xz` otherwise. On 2-CPU CI runners xz dominates packaging time; zstd is
  roughly 4x faster there at the cost of ~16% larger packages.
- `xz`: smallest packages.
- `zstd`: `zstd -9`, fastest.
- Any other value logs a warning and falls back to `auto`.

The resolved choice is logged as `DEB compression: <choice> (...)`.

```bash
./build_tools/packaging/linux/build_package.py \
   --artifacts-dir ./ARTIFACTS_DIR \
   --dest-dir ./OUTPUT_PKG \
   --rocm-version 7.1.0 \
   --pkg-type deb \
   --deb-compression xz
```
