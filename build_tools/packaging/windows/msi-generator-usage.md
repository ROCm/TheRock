# generate_msi_wxs.py — Usage Guide

`build_tools/packaging/windows/generate_msi_wxs.py` reads artifact TOML
descriptors to determine which files each MSI should include, then produces a
WiX v4 `.wxs` source file. Using artifact TOMLs as the source of truth means
the MSI file lists automatically track the build system's own packaging rules
with no separate manifest to maintain.

## Prerequisites

| Requirement                               | Notes                                              |
| ----------------------------------------- | -------------------------------------------------- |
| Python 3.11+                              | `pip install -r requirements.txt` from repo root   |
| [WiX Toolset v4](https://wixtoolset.org/) | `dotnet tool install --global wix --version "4.*"` |
| Built TheRock or a CI run id              | Local build, or artifacts from a CI run            |

## Quick Start

### From a CI run (recommended)

```bat
:: Generate the WiX source from a CI run's artifacts. Artifacts are fetched
:: via build_tools\artifact_manager.py; the S3 bucket is resolved from the run
:: id and public artifacts need no credentials.
python build_tools\packaging\windows\generate_msi_wxs.py ^
    --package runtime ^
    --run-id <run-id>

:: Compile to MSI (x64: SystemFolder -> C:\Windows\System32)
wix build build_tools\packaging\windows\amdrocm-runtime-10.3.0.wxs ^
    -arch x64 ^
    -o build_tools\packaging\windows\amdrocm-runtime-10.3.0.msi
```

### From a local build

```bat
:: Generate (uses build/dist/rocm and build/<component>/stage/ automatically)
python build_tools\packaging\windows\generate_msi_wxs.py --package runtime

:: Compile to MSI (x64: SystemFolder -> C:\Windows\System32)
wix build build_tools\packaging\windows\amdrocm-runtime-10.3.0.wxs ^
    -arch x64 ^
    -o build_tools\packaging\windows\amdrocm-runtime-10.3.0.msi
```

## Available Packages

```bat
python build_tools\packaging\windows\generate_msi_wxs.py --list
```

| Package   | Output stem       | Contents                                                     |
| --------- | ----------------- | ------------------------------------------------------------ |
| `runtime` | `amdrocm-runtime` | HIP runtime + AMD LLVM compiler runtime (comgr, device libs) |
| `core`    | `amdrocm-core`    | HIP + OpenCL + AMD SMI + ROCR-Runtime                        |

Generated files are named `<output stem>-<version>.wxs`, and `wix build` derives
the `.msi` name from the `.wxs` stem. `<version>` is the `--display-version`
value, so a release produces `amdrocm-runtime-10.3.0.wxs`, a release candidate
`amdrocm-runtime-10.3.0rc1.wxs`, and a nightly `amdrocm-runtime-10.3.0a20261202.wxs`.
A developer version such as `10.3.0.dev0+57fb8b55d6ed…` becomes
`amdrocm-runtime-10.3.0.dev-57fb8b55.wxs`: the `+<git-sha>` tag is replaced by
`-<short-sha>` because `+` is unsafe in `msiexec` paths.

## Options

### Package selection

| Flag             | Description                                                  |
| ---------------- | ------------------------------------------------------------ |
| `--package NAME` | Package to generate (required). Use `--list` to see options. |
| `--list`         | Print available package names and descriptions, then exit.   |

### Artifact source

| Flag                         | Default                       | Description                                                                                                                                                 |
| ---------------------------- | ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--run-id RUN_ID`            | *(none)*                      | GitHub Actions run id to fetch artifacts from (via `artifact_manager.py`). The S3 bucket is resolved from the run id; public artifacts need no credentials. |
| `--run-github-repo O/R`      | `ROCm/TheRock`                | Repository that owns `--run-id` (for fork runs).                                                                                                            |
| `--artifacts-cache-dir PATH` | `<script-dir>/artifact-cache` | Cache directory for downloaded and extracted artifacts. Reuse across runs to avoid re-downloading.                                                          |
| `--build-root PATH`          | `build/`                      | CMake build directory containing per-component stage trees (`build/<basedir>/stage/`). Ignored when `--run-id` is set.                                      |
| `--dist-root PATH`           | `build/dist/rocm`             | Merged ROCm distribution tree. Used as the fallback search root when stage dirs are absent, and for resolving `Source=` paths in the generated WXS.         |

### Output

| Flag               | Default                                    | Description                                                                             |
| ------------------ | ------------------------------------------ | --------------------------------------------------------------------------------------- |
| `--output PATH`    | `<script-dir>/<output-stem>-<version>.wxs` | Destination path for the generated `.wxs` file (single package only).                   |
| `--output-dir DIR` | *(none)*                                   | Directory to write `<output-stem>-<version>.wxs` files into; required for `--packages`. |

### Install location

The default install path is assembled as:

```
[install-root] \ [product-dir] \ [version-dir] \ <package-subdir>-<version> \
```

For example: `C:\Program Files\AMD\ROCm\core-7.15\`

| Flag                      | Default                | Description                                                                                                         |
| ------------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `--install-root ROOT`     | `ProgramFiles64Folder` | Root of the install tree. Accepts a Windows Installer standard-directory token or an absolute path (e.g. `C:\AMD`). |
| `--product-dir NAME`      | `AMD`                  | First subdirectory under `--install-root`.                                                                          |
| `--version-dir NAME`      | `ROCm`                 | Second subdirectory under `--product-dir`.                                                                          |
| `--package-version X.Y.Z` | From `version.json`    | MSI version string. Auto-detected from the repo's `version.json`.                                                   |

**Standard-directory tokens** resolve at install time on the target machine:

| Token                              | Resolves to                                          |
| ---------------------------------- | ---------------------------------------------------- |
| `ProgramFiles64Folder` *(default)* | `C:\Program Files\` (64-bit; correct for x64 ROCm)   |
| `ProgramFilesFolder`               | `C:\Program Files (x86)\` (32-bit; not for x64 ROCm) |

**Absolute paths** (e.g. `C:\AMD`) bake a fixed default into the MSI.

### `--repo-root PATH`

Used to locate `artifact-{name}.toml` descriptor files. Defaults to the repo
root inferred from the script location. Override only if running from an
unusual directory.

## How File Collection Works

For each artifact in a package, the generator:

1. Locates `artifact-{name}.toml` under `--repo-root`.
1. For each `run` and `lib` component entry, reads `include`, `exclude`, and
   `force_include` glob patterns.
1. Globs patterns against the artifact's **stage directory**
   (`build_root / basedir`) when available — this is the precise scope used by
   the build system's own artifact builder.
1. Falls back to `--dist-root` when stage dirs are absent (e.g. dist-only
   builds), applying `fallback_excludes` to suppress known noise from other
   artifacts present in the merged tree.
1. When `--run-id` is set, fetches artifacts via `artifact_manager.py` into
   `--artifacts-cache-dir` and uses those extracted trees, bypassing
   `--build-root` entirely.

Files are installed **flat** — `bin/`, `lib/`, and `share/` are direct
children of `InstallDir`, regardless of the `basedir` path in the build tree.

## MSI Install Options

```bat
:: Silent install to default location
msiexec /i amdrocm-runtime-10.3.0.msi /qn

:: Override install directory at install time
msiexec /i amdrocm-runtime-10.3.0.msi /qn INSTALLFOLDER="C:\MyROCm"

:: Enable Windows long-path support
msiexec /i amdrocm-runtime-10.3.0.msi /qn ENABLE_LONG_PATHS=1

:: Silent install with a log file
msiexec /i amdrocm-runtime-10.3.0.msi /qn /l*v "%TEMP%\rocm-install.log"
```

## Registry Entries

| Key                                                | Name               | Value        | Condition                     |
| -------------------------------------------------- | ------------------ | ------------ | ----------------------------- |
| `HKLM\Software\AMD\ROCm\<package>\<version>`       | `InstallDir`       | Install path | Always                        |
| `HKLM\SYSTEM\CurrentControlSet\Control\FileSystem` | `LongPathsEnabled` | `1`          | Only if `ENABLE_LONG_PATHS=1` |

Standard MSI uninstall entries are also written under
`HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\`.

## Upgrade Policy

| Scenario              | Behaviour                                               |
| --------------------- | ------------------------------------------------------- |
| No prior installation | Installs normally                                       |
| Older version present | Old version removed automatically, new version installs |
| Same version present  | Repairs in place                                        |
| Newer version present | Blocked with an error message                           |

## Adding a New Package

Add an entry to the `PACKAGES` dict in `generate_msi_wxs.py`:

```python
"my-package": PackageDef(
    description="One-line description for --list",
    product_name="AMD ROCm My Package",
    artifacts=["artifact-name-1", "artifact-name-2"],
    output_stem="amdrocm-my-package",
    install_subdir="my-package-{version}",
    upgrade_code="<new unique GUID>",        # never reuse an existing GUID
    feature_id="MyPackage",
    feature_title="AMD ROCm My Package",
    registry_key="Software\\AMD\\ROCm\\my-package\\{version}",
),
```

Each package must have a unique `upgrade_code` GUID, `feature_id`, and
`output_stem`.

## Running the Tests

```bat
python -m unittest discover -s build_tools\packaging\windows -p "*_test.py" -v
```
