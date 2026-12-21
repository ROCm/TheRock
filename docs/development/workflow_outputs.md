# CI Workflow Outputs Layout

This document describes the directory layout for outputs produced by TheRock's
CI workflow runs, and the Python modules for computing paths, uploading, and
downloading those outputs.

## Overview

Every CI workflow run produces a set of outputs (build artifacts, logs,
manifests, python packages) that are uploaded to S3. Three modules in
`_therock_utils` handle the path computation and I/O:

| Module             | Role                         | Key types                                                   |
| ------------------ | ---------------------------- | ----------------------------------------------------------- |
| `storage_location` | Backend-agnostic location    | `StorageLocation`                                           |
| `workflow_outputs` | CI path computation (no I/O) | `WorkflowOutputRoot`                                        |
| `storage_backend`  | Upload I/O (write)           | `StorageBackend`, `S3StorageBackend`, `LocalStorageBackend` |
| `artifact_backend` | Download I/O (read)          | `ArtifactBackend`, `S3Backend`, `LocalDirectoryBackend`     |

`StorageLocation` is the bridge between path computation and I/O.
`WorkflowOutputRoot` produces `StorageLocation` instances; backends consume them.

```
WorkflowOutputRoot ──produces──> StorageLocation ──consumed by──> StorageBackend
                                                            ArtifactBackend
```

## S3 Layout

All outputs for a given run live under a common prefix:

```
s3://{bucket}/{external_repo}{run_id}-{platform}/
```

| Component       | Example                         | Description                                                           |
| --------------- | ------------------------------- | --------------------------------------------------------------------- |
| `bucket`        | `therock-ci-artifacts`          | Selected based on repo, fork status, release type                     |
| `external_repo` | `""` or `"githubuser-TheRock/"` | Non-empty for forks and non-TheRock repos (format: `{owner}-{repo}/`) |
| `run_id`        | `12345678901`                   | GitHub Actions workflow run ID                                        |
| `platform`      | `linux` or `windows`            | Build platform                                                        |

### Directory structure

Multi-arch CI (`multi_arch_ci.yml`) splits the build into stages
(compiler-runtime, runtime-tests, math-libs, etc.). Each stage runs as a
separate job and uploads its own logs, organized by stage name and GPU family.

`artifact_group` is the CI matrix variant, composed of a target family plus an
optional variant suffix (e.g., `gfx94X-dcgpu`, `gfx94X-dcgpu-asan`). It is
used as the subdirectory key for logs and manifests. Python packages share
the `python/` directory for each run and platform. Artifact
filenames contain the `target_family` (e.g., `gfx94X`); see
[#3381](https://github.com/ROCm/TheRock/issues/3381) for ongoing work to
propagate artifact group naming consistently.

#### Multi-arch CI layout

Logs are organized by stage, with a subdirectory per GPU family for per-arch
stages. Generic stages (compiler-runtime, runtime-tests, profiler-apps) have no family
subdirectory. Per-arch stages (e.g., math-libs) fan out across GPU
families in parallel, producing identically-named log files (e.g.,
`rocBLAS_build.log`) that are kept separate by the family subdirectory.

```
{prefix}/
    {artifact_name}_{component}_{target_family}.tar.zst
    {artifact_name}_{component}_{target_family}.tar.zst.sha256sum

    logs/{stage_name}/                          (generic stages)
        {subproject}_build.log
        {subproject}_configure.log
        {subproject}_install.log
        ninja_logs.tar.gz

    logs/{stage_name}/{amdgpu_family}/          (per-arch stages)
        {subproject}_build.log
        {subproject}_configure.log
        {subproject}_install.log
        ninja_logs.tar.gz

    logs/packaging/wheels/                      (ROCm Python package builds)
        {package}.log                           (one per package, including success)

    logs/tests/{artifact_group}/{amdgpu_family}/{test_platform}/{component}/{test_type}/run-{test_run_id}/attempt-{attempt}/shard-{shard}/
        provenance.json                         (run IDs, repository/SHA, and shard metadata)
        <component-written files>               (opt-in structured test outputs, e.g. JSON reports)

    packages/deb/                               (APT repository)
        pool/main/
            *.deb
        dists/stable/
            Release
            main/binary-amd64/
                Packages
                Packages.gz

    packages/rpm/                               (DNF/Zypper repository)
        x86_64/
            *.rpm
            repodata/
                repomd.xml
                primary.xml.gz
                ...

    packages/msi/                               (Windows MSI installers)
        *.msi                                   (one per package, e.g. amdrocm-runtime-10.3.0.msi)

    amd-repo-setup/{os_profile}/                (repo setup packages)
        amd-repo-setup*.deb or *.rpm            (the builder's file names, one per build)

    python/
        *.whl                                   (host and per-target wheels)
        *.tar.gz                                (sdists)
        index.html                              (generated server-side)

    tarballs/
        therock-dist-{platform}-{family}-{version}.tar.gz
        therock-dist-{platform}-multiarch-{version}.tar.gz  (KPACK split only)
```

The top-level run ID identifies the build. Under `logs/tests/`, `test_run_id`
identifies the workflow that tested that build. Separate dispatches each start at
attempt 1. A partial rerun publishes only the shards that ran in that attempt.

Example for a run with compiler-runtime + runtime-tests + math-libs stages:

```
12345-linux/
    logs/compiler-runtime/
        amd-llvm_build.log
        amd-llvm_configure.log
        amd-llvm_install.log
        ninja_logs.tar.gz

    logs/runtime-tests/
        hip-tests_build.log
        rocrtst_build.log
        ninja_logs.tar.gz

    logs/math-libs/gfx1151/
        rocBLAS_build.log
        MIOpen_build.log
        ninja_logs.tar.gz

    logs/math-libs/gfx110X-all/
        rocBLAS_build.log
        MIOpen_build.log
        ninja_logs.tar.gz
```

> [!NOTE]
> Index pages for each directory (logs, packages, etc.) are generated
> server-side.

### Bucket selection

The bucket is determined by `_retrieve_bucket_info()` in `workflow_outputs.py`.
See [S3 Buckets](s3_buckets.md) for the full list of buckets and authentication
details.

```
RELEASE_TYPE=dev/nightly/prerelease? ──Yes──> therock-{RELEASE_TYPE}-artifacts
       │
       No (RELEASE_TYPE=ci)
       │
ROCm/TheRock (not fork)? ─────────────Yes──> therock-ci-artifacts
       │
       No
       │
       └──────────────────────────────────> therock-ci-artifacts-external
```

Valid artifact `RELEASE_TYPE` values are `ci`, `dev`, `nightly`, and
`prerelease`.

## Python API

### StorageLocation

A frozen dataclass representing a single file or directory in S3 (or a local
staging directory). Backend-agnostic — usable for CI run outputs, release
artifacts, or any S3 path.

```python
from _therock_utils.storage_location import StorageLocation

loc = StorageLocation(
    bucket="therock-ci-artifacts", relative_path="12345-linux/file.tar.xz"
)
loc.s3_uri  # "s3://therock-ci-artifacts/12345-linux/file.tar.xz"
loc.https_url  # "https://therock-ci-artifacts.s3.amazonaws.com/12345-linux/file.tar.xz"
loc.local_path(Path("/tmp/staging"))  # Path("/tmp/staging/12345-linux/file.tar.xz")
```

### WorkflowOutputRoot

A frozen dataclass that computes `StorageLocation` for every output type.

```python
from _therock_utils.workflow_outputs import WorkflowOutputRoot

# Inside a CI workflow (env vars provide bucket info, no API call)
root = WorkflowOutputRoot.from_workflow_run(run_id="12345", platform="linux")

# Fetching artifacts from another run (API call for fork/cutover detection)
root = WorkflowOutputRoot.from_workflow_run(
    run_id="12345", platform="linux", lookup_workflow_run=True
)

# For local development (no API calls, no env vars needed)
root = WorkflowOutputRoot.for_local(run_id="local", platform="linux")

# Location methods — each returns an StorageLocation
root.root()
root.artifact(filename="blas_lib_gfx94X.tar.xz")
root.artifact_index()
root.log_dir(artifact_group="gfx94X-dcgpu")
root.log_stage_dir(stage_name="math-libs", amdgpu_family="gfx1151")
root.log_stage_dir(stage_name="compiler-runtime")  # generic stage, no family
root.log_file(artifact_group="gfx94X-dcgpu", filename="build.log")
root.log_index(artifact_group="gfx94X-dcgpu")
root.build_observability(artifact_group="gfx94X-dcgpu")
root.test_outputs_root()
root.test_outputs_dir(
    artifact_group="multi-arch-release",
    amdgpu_family="gfx94X-dcgpu",
    test_platform="linux",
    component="hipkernelprovider",
    test_type="standard",
    test_run_id="67890",
    attempt=1,
    shard=1,
)
root.test_outputs_index(
    artifact_group="multi-arch-release",
    amdgpu_family="gfx94X-dcgpu",
    test_platform="linux",
    component="hipkernelprovider",
    test_type="standard",
    test_run_id="67890",
    attempt=1,
    shard=1,
)
root.manifest_dir(artifact_group="gfx94X-dcgpu")
root.manifest(artifact_group="gfx94X-dcgpu")
root.native_linux_packages(
    pkg_type="deb"
)  # {run_id}-linux/packages/deb — APT repo root
root.native_linux_packages(
    pkg_type="rpm"
)  # {run_id}-linux/packages/rpm — DNF/Zypper repo root
root.native_windows_packages(
    pkg_type="msi"
)  # {run_id}-windows/packages/msi — loose .msi installers
root.repo_setup_packages()  # {run_id}-linux/amd-repo-setup — published as a whole
root.repo_setup_package(
    os_profile="ubuntu2404",
    filename="amd-repo-setup_10.1.0~20261105-12345~ubuntu2404_all.deb",
)  # {run_id}-linux/amd-repo-setup/ubuntu2404/amd-repo-setup_10.1.0~20261105-12345~ubuntu2404_all.deb
root.python_packages()
root.tarballs()
```

The `lookup_workflow_run` parameter controls whether `from_workflow_run()` calls
the GitHub API to fetch workflow run metadata (for fork detection and bucket
cutover dating). Most callers running inside their own CI workflow do not need
this — environment variables (`GITHUB_REPOSITORY`, `IS_PR_FROM_FORK`) suffice.
Set `lookup_workflow_run=True` when looking up another repository's workflow
run, e.g. when fetching artifacts.

### StorageBackend

An abstract base class for uploading files to S3 or a local directory.
Use `create_storage_backend()` to get the right implementation.

```python
from _therock_utils.storage_backend import create_storage_backend

backend = create_storage_backend()  # S3 (default)
backend = create_storage_backend(staging_dir=Path("/tmp/out"))  # local directory
backend = create_storage_backend(dry_run=True)  # print only

backend.upload_file(source_path, dest_location)
backend.upload_directory(source_dir, dest_location, include=["*.tar.xz*"])
```

Content-type is inferred from file extension — callers don't need to specify it.

### Adding new output types

To add a new output type:

1. Add a method to `WorkflowOutputRoot` that returns `StorageLocation`
1. Add tests to [`build_tools/tests/workflow_outputs_test.py`](/build_tools/tests/workflow_outputs_test.py)
1. Update this document

## Consumers

### Upload scripts

| File                                                                                        | Uses                                                                                                     |
| ------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| [`post_build_upload.py`](/build_tools/github_actions/post_build_upload.py)                  | `WorkflowOutputRoot` + `StorageBackend` for artifacts, logs, manifests                                   |
| [`upload_package_repo.py`](/build_tools/packaging/linux/upload_package_repo.py)             | `WorkflowOutputRoot.native_linux_packages()` for deb/rpm package repositories                            |
| [`upload_repo_setup_package.py`](/build_tools/packaging/linux/upload_repo_setup_package.py) | `WorkflowOutputRoot.repo_setup_package()` for the amd-repo-setup package                                 |
| [`upload_package_repo.py`](/build_tools/packaging/windows/upload_package_repo.py)           | `WorkflowOutputRoot.native_windows_packages()` for msi installers                                        |
| [`post_stage_upload.py`](/build_tools/github_actions/post_stage_upload.py)                  | `WorkflowOutputRoot` + `StorageBackend` for multi-arch stage logs                                        |
| [`upload_tarballs.py`](/build_tools/github_actions/upload_tarballs.py)                      | `WorkflowOutputRoot` + `StorageBackend` for tarballs                                                     |
| [`upload_python_packages.py`](/build_tools/github_actions/upload_python_packages.py)        | `WorkflowOutputRoot` + `StorageBackend` for Python wheels and sdists                                     |
| [`upload_pytorch_manifest.py`](/build_tools/github_actions/upload_pytorch_manifest.py)      | `WorkflowOutputRoot` + `StorageBackend` for PyTorch manifests                                            |
| [`upload_test_report_script.py`](/build_tools/github_actions/upload_test_report_script.py)  | `WorkflowOutputRoot` for S3 base URI (upload not yet migrated to backend)                                |
| [`upload_test_outputs.py`](/build_tools/github_actions/upload_test_outputs.py)              | `WorkflowOutputRoot` + `StorageBackend` for two-hop staging and S3 collection of structured test outputs |

### Download scripts

| File                                                                        | Uses                                                                           |
| --------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| [`fetch_artifacts.py`](/build_tools/fetch_artifacts.py)                     | `WorkflowOutputRoot.from_workflow_run(lookup_workflow_run=True)` + `S3Backend` |
| [`find_artifacts_for_commit.py`](/build_tools/find_artifacts_for_commit.py) | `WorkflowOutputRoot.from_workflow_run(workflow_run=...)` for bucket/prefix     |
| [`artifact_backend.py`](/build_tools/_therock_utils/artifact_backend.py)    | `WorkflowOutputRoot` for `S3Backend` construction                              |
| [`artifact_manager.py`](/build_tools/artifact_manager.py)                   | Via `create_backend_from_env()`                                                |
