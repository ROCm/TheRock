# Build JAX with ROCm support

This directory provides tooling for building JAX with ROCm Python wheels.

> [!TIP]
> If you want to install our prebuilt JAX packages instead of building them
> from source, see [Installing](#installing) below, or the short version in
> [RELEASES.md](/RELEASES.md#installing-multi-arch-jax-python-packages).

Table of contents:

- [Support status](#support-status)
- [Installing](#installing)
- [Build instructions](#build-instructions)
- [Bazel remote cache](#bazel-remote-cache)
- [Test instructions](#test-instructions)
- [Nightly releases](#nightly-releases)

For JAX development references, see:

- [jax-ml/jax](https://github.com/jax-ml/jax) - upstream JAX
- [ROCm/jax](https://github.com/ROCm/jax) - ROCm's downstream JAX fork, used to
  build the ROCm JAX wheels
- [ROCm/rocm-jax](https://github.com/ROCm/rocm-jax) - infrastructure (e.g.
  Dockerfiles), no longer used to build the JAX wheels
- [JAX developer documentation](https://docs.jax.dev/en/latest/developer.html)

## Support status

### Project and feature support status

| Project / feature        | Linux support | Windows support  |
| ------------------------ | ------------- | ---------------- |
| jaxlib                   | ✅ Supported  | ❌ Not supported |
| `jax_rocm<major>_pjrt`   | ✅ Supported  | ❌ Not supported |
| `jax_rocm<major>_plugin` | ✅ Supported  | ❌ Not supported |

> [!IMPORTANT]
> The plugin and PJRT package names embed the major version of the ROCm release
> they were built against, so the name changes across ROCm releases:
>
> | ROCm release | Package names                          |
> | ------------ | -------------------------------------- |
> | 7.x          | `jax_rocm7_plugin`, `jax_rocm7_pjrt`   |
> | 10.x         | `jax_rocm10_plugin`, `jax_rocm10_pjrt` |
>
> Wheels published from earlier ROCm releases keep their original name, so look
> for `jax_rocm7_*` when installing a historical ROCm 7.x release.
>
> This document writes `jax_rocm<major>_*` where either spelling applies.

### Supported JAX versions

Support for JAX is provided via stable release branches from
[ROCm/jax](https://github.com/ROCm/jax).

| JAX version | Linux                                                                                                   | Windows          |
| ----------- | ------------------------------------------------------------------------------------------------------- | ---------------- |
| 0.12.2      | ✅ Supported via [ROCm/jax `rocm-jaxlib-v0.12.2`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.12.2) | ❌ Not supported |
| 0.12.1      | ✅ Supported via [ROCm/jax `rocm-jaxlib-v0.12.1`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.12.1) | ❌ Not supported |
| 0.12.0      | ✅ Supported via [ROCm/jax `rocm-jaxlib-v0.12.0`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.12.0) | ❌ Not supported |
| 0.11.2      | ✅ Supported via [ROCm/jax `rocm-jaxlib-v0.11.2`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.11.2) | ❌ Not supported |
| 0.11.1      | ✅ Supported via [ROCm/jax `rocm-jaxlib-v0.11.1`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.11.1) | ❌ Not supported |
| 0.11.0      | ✅ Supported via [ROCm/jax `rocm-jaxlib-v0.11.0`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.11.0) | ❌ Not supported |
| 0.10.2      | ✅ Supported via [ROCm/jax `rocm-jaxlib-v0.10.2`](https://github.com/ROCm/jax/tree/rocm-jaxlib-v0.10.2) | ❌ Not supported |

> [!NOTE]
> Python 3.11 is not supported for JAX 0.11.0 and later (dropped upstream).

See also:

- Workflow source code:
  [`multi_arch_build_linux_jax_wheels.yml`](/.github/workflows/multi_arch_build_linux_jax_wheels.yml)

## Installing

JAX 0.12.1 added pip extras that install the ROCm plugin together with the
TheRock `rocm` wheels. `jax` and `jaxlib` still come from PyPI. The plugin and
the `rocm` wheels are not on PyPI, so leave PyPI as the main index and pass
AMD's index as `--extra-index-url`.

| Extra                                                                                      | Installs                                                                                                         |
| ------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| `jax[rocm]`, `jax[rocm7]`                                                                  | `jax-rocm7-plugin[with-rocm,device-all]` at the same JAX version. Device code for every ROCm 7 target.           |
| `jax[rocm10]`                                                                              | The same, for ROCm 10.                                                                                           |
| `jax[rocm7-device-gfx950]`, `jax[rocm10-device-gfx942]`, and the other `device-gfx*` names | One GPU target instead of all of them.                                                                           |
| `jax[rocm7-local]`                                                                         | The ROCm 7 plugin and its PJRT wheel only. For a ROCm that is already on the machine, usually under `/opt/rocm`. |

On a plugin wheel built with these extras, `with-rocm` depends on
`rocm[libraries]` for that ROCm major (`>=7.14,<8`, or `>=10,<11`) and each
`device-*` extra depends on the matching `rocm[device-...]` extra. The plugin's
only unconditional dependency is the matching PJRT wheel, so installing the
plugin by name does not install ROCm.

```bash
# ROCm 10, one GPU.
pip install "jax[rocm10-device-gfx942]" \
    --extra-index-url https://stable.repo.amd.com/rocm/whl-next/

# ROCm 7, one GPU. jax[rocm] is the same extra as jax[rocm7].
pip install "jax[rocm7-device-gfx950]" \
    --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/
```

A nightly ROCm uses `https://nightly.repo.amd.com/rocm/whl-next/` as that
extra index.

JAX 0.10.2 through 0.12.0 predate the extras. On those branches `with-rocm`
still depends on the older `amd_*_instinct` packages, and there is no
`device-*` extra, so install the packages by name. The same commands work for
newer versions, such as 0.12.2:

```bash
pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ \
    "rocm[libraries,device-gfx942]"

pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ \
    "jax_rocm10_plugin==0.12.2" \
    "jax_rocm10_pjrt==0.12.2"

pip install "jax==0.12.2"
```

Pin `jax`, the plugin, and PJRT to the same version. Use `jax_rocm7_*` for a
ROCm 7.x wheel, and replace `device-gfx942` with your GPU. The short form of
both installs is in
[RELEASES.md](/RELEASES.md#installing-multi-arch-jax-python-packages).

## Build instructions

This repository builds the following ROCm-enabled JAX artifacts:

- **`jax_rocm<major>_pjrt`** (PJRT runtime for ROCm)
- **`jax_rocm<major>_plugin`** (JAX runtime plugin for ROCm)

> [!NOTE]
> jaxlib is **not built** for supported JAX versions (0.10.2+); it is installed
> from upstream PyPI (e.g. `pip install jaxlib==0.12.2`). Only
> **`jax_rocm<major>_pjrt`** and **`jax_rocm<major>_plugin`** are built.

### How building with TheRock differs from upstream

The [downstream ROCm/jax](https://github.com/ROCm/jax) build instructions
assume that a stable ROCm version is already installed on the system.

Supported JAX versions (0.10.2+) build against ROCm Python packages installed
from the TheRock multi-arch Python package index.

### Prerequisites

- **OS**: Linux (supported distributions with ROCm)
- **Python**: 3.12 recommended (Python 3.11 is not supported for JAX 0.11.0+)
- **Compiler**: JAX's hermetic Clang toolchain, fetched by Bazel
- **ROCm**: ROCm Python packages from the TheRock multi-arch package index

### Steps

1. Checkout the source repository for your JAX version (replace the ref with the
   version you want to build):

   ```bash
   git clone https://github.com/ROCm/jax.git

   pushd jax
   git checkout rocm-jaxlib-v0.12.2
   popd
   ```

1. Choose your configuration:

   - **JAX version**: e.g. `0.12.2` (see [Supported JAX versions](#supported-jax-versions))
   - **Python version**: e.g. `3.12`
   - **Package index**: the TheRock multi-arch Python package index.

1. Build the JAX wheels (multi-arch package flow).

   From the `ROCm/jax` checkout, build the ROCm plugin and PJRT wheels:

   ```bash
   python build/build.py build --wheels=jax-rocm-plugin,jax-rocm-pjrt \
     --python_version=3.12 \
     --bazel_startup_options=--bazelrc=build/rocm/rocm.bazelrc \
     --bazel_options=--config=rocm_release_wheel \
     --bazel_options=--repo_env=ROCM_PATH=$(rocm-sdk path --root) \
     --bazel_options=--repo_env=ML_WHEEL_TYPE=release \
     --bazel_options=--//jaxlib/tools:jaxlib_git_hash=$(git rev-parse HEAD) \
     --verbose --detailed_timestamped_log --output_path=$(pwd)/dist
   ```

   This is the same flow the GitHub Actions workflow uses:

   - `.github/workflows/multi_arch_build_linux_jax_wheels.yml`

   The workflow installs ROCm Python packages from the configured TheRock
   multi-arch package index before building `jax_rocm<major>_plugin` and
   `jax_rocm<major>_pjrt`, where `<major>` is the ROCm major version being built
   against.

1. Locate built wheels.

   After a successful build, wheels will be available in:

   ```text
   jax/dist/
   ```

For more detailed build options, see the `ROCm/jax` repository and the
`.github/workflows/multi_arch_build_linux_jax_wheels.yml` workflow in TheRock.

## Bazel remote cache

The Linux JAX wheel job compiles with Bazel inside a fresh build container,
so it cannot use the ccache setup that covers TheRock's CMake stages (see
[CCache Troubleshooting](/docs/development/ccache_troubleshooting.md)). PyTorch
wheels use sccache and S3 instead ([cache buckets](/docs/development/s3_buckets.md#cache-buckets)).

Only the CI wheel build uses the cache. Release builds stay uncached until they
have a cache of their own, the way nightly has its own ccache server.

JAX points Bazel at EngFlow (`grpcs://actinolite.cluster.engflow.com`) as a
**cache only**. The build keeps `--config=rocm_release_wheel` and never enables
`rocm_rbe`, so it does not pick up `--remote_executor` and every action still
runs on the runner.

The credential is an EngFlow-issued JWT with the `cache-reader` role, kept on
the runner as `/data/engflow-cache.jwt`, not as a GitHub Actions secret. Fork
pull requests see that file, so they can **read** the cache; EngFlow rejects
writes made with it. `write_jax_bazel_cache_credentials.py` copies it into
`$RUNNER_TEMP` (the workspace is published as artifacts) and the wheel job
mounts that copy read-only at `/data`. Set the repository variable
`JAX_BAZEL_CACHE_CREDENTIALS_DIR` if the runner keeps the token somewhere else.

`configure_jax_bazel_cache.py` runs inside the build container and prints no
Bazel options when the token is missing or the release type is not `ci`; the
build command is then unchanged. A token that is present but empty, malformed
or expired, or a cache that does not answer, fails the job rather than build
uncached. The token reaches Bazel through the same script acting as a
credential helper scoped to the cache host, never on the command line, which
`build.py --verbose` logs.

Only pushes to `main` in ROCm/TheRock upload. Pull requests and manual
dispatches pass `--remote_upload_local_results=false`, but that gate runs on
the client; what a run can write is decided by its token's role on EngFlow.
The `cache-writer` token is never on a runner: those `main` builds assume the
`therock-jax-cache-writer-main` IAM role through GitHub OIDC, fetch the token
from AWS Secrets Manager, stage it for the build container like the reader
token, and delete it after the build. Set `JAX_BAZEL_REMOTE_CACHE_URL`
to point the build at a different cache.

EngFlow entries from `ROCm/jax` CI do not help TheRock: that CI compiles with
`--config=rocm_rbe`, so the action keys differ. TheRock has to populate the
cache itself on postsubmit.

## Test instructions

### Prerequisites

- AMD GPU matching the target `amdgpu_family`
- Python environment with pip
- Access to the JAX wheel package index

### Testing JAX wheels

These steps install the plugin and PJRT by name, which is what CI does. The
pip extras are in [Installing](#installing).

1. Checkout the JAX test repo:

   ```bash
   git clone https://github.com/ROCm/jax.git jax_tests
   pushd jax_tests
   git checkout rocm-jaxlib-v<JAX_VERSION>
   popd
   ```

1. Create a virtual environment:

   ```bash
   python3 -m venv jax_test_env
   source jax_test_env/bin/activate
   ```

1. Install ROCm Python packages:

   ```bash
   pip install \
   --index-url <package_index_url> \
   "rocm[libraries,device-<gfx_arch>]==<rocm_version>"
   ```

1. Install JAX wheels from the package index:

   ```bash
   # Replace <rocm_major> with the ROCm major version of the index you install
   # from, e.g. 7 for a ROCm 7.x release or 10 for a ROCm 10.x release.
   python external-builds/jax/install_jax_wheels.py \
     --index-url <package_index_url> \
     --plugin-package jax_rocm<rocm_major>_plugin \
     --pjrt-package jax_rocm<rocm_major>_pjrt \
     --plugin-version <JAX_VERSION> \
     --pjrt-version <JAX_VERSION> \
     --jax-version <JAX_VERSION>
   ```

1. Install the test requirements, which come from the checkout so that they match
   the release under test:

   ```bash
   python external-builds/jax/install_jax_test_requirements.py \
     --jax-dir jax_tests \
     --python-version 3.12
   ```

1. Run the JAX tests:

   ```bash
   python external-builds/jax/run_jax_tests.py \
     --jax-dir jax_tests \
     --jax-version <JAX_VERSION> \
     --amdgpu-family <amdgpu_family>
   ```

### How the test runner works

[`run_jax_tests.py`](./run_jax_tests.py) is what CI runs, so the command above
reproduces a CI job locally. The suite script in the `ROCm/jax` checkout
(`ci/run_pytest_rocm.sh`) stays the source of truth for how the tests run, and
the runner adds only what is ours:

- The ROCm runtime workarounds this repository needs. Everything else about the
  environment, such as the allocator and the XLA flags, is read back out of the
  suite script so the retry pass below matches the run it checks. A version that
  changes those values, including behind a conditional, needs no change here. If
  the script's environment section cannot be read, because it was renamed, the
  job fails with an error naming what to update, rather than retrying under an
  environment that does not match the run.
- The known-bad tests for the version and GPU family under test, as a pytest
  `-k` expression. These live in [`skip_tests/`](./skip_tests/README.md), which
  also documents how to inspect the expression or run only the skipped tests.
- An optional subset, when `--test-list` names one. CI uses it to get a
  PR-sized run out of the same suite the nightly runs; see
  [`test_selection/`](./test_selection/README.md) for the sizes and the format.
- Two layers of retry, which are not interchangeable:
  - **In-process reruns** (`--in-process-reruns`, default 2) are
    pytest-rerunfailures. They repeat a failed test inside the same worker,
    recovering a crashed worker or a one-off runtime error.
  - **A fresh-process retry** (`--fresh-process-retry`, on by default) is a
    separate pytest run over the tests the suite reported as failed. Some
    failures are sticky: the first one leaves the process in a state where
    every later test fails the same way, which no rerun inside that process can
    clear. Only a new process tells a real failure apart from a poisoned worker,
    which is why this pass decides the result. It only decides it when the
    suite's own pytest sessions ran to the end, which their reported exit codes
    are what say: a session that stopped early leaves the suite failure
    standing, since its report lists only the tests it reached.
- The CPUs the run may use. A container shares the host's kernel, so a job
  holding 25 cores of a shared 8-GPU box still reads 192 cores and sizes every
  thread pool from that: one worker holds 1021 threads, against 16 workers at a
  time. On CI the allocation arrives in `KUBE_CPU_REQUEST`; anywhere else
  `--cpus` says the same thing. The run is pinned to that many CPUs, which
  takes a worker to 107 threads.

Useful flags while debugging:

```bash
# Print the environment and the commands without running anything.
python external-builds/jax/run_jax_tests.py --jax-dir jax_tests --dry-run

# Run only the tests the skip lists would skip.
python external-builds/jax/run_jax_tests.py --jax-dir jax_tests \
  --jax-version 0.10.2 --amdgpu-family gfx94X-dcgpu --debug

# Run the suite alone, with both retry layers off.
python external-builds/jax/run_jax_tests.py --jax-dir jax_tests --no-retries

# Hold the run to 25 cores, as a CI pod would be.
python external-builds/jax/run_jax_tests.py --jax-dir jax_tests --cpus 25

# Run the subset PR CI runs, rather than the whole suite.
python external-builds/jax/run_jax_tests.py --jax-dir jax_tests \
  --test-list external-builds/jax/test_selection/small_tests.txt
```

### Teaching an installed JAX about a new ROCm major version

The plugin wheels carry the ROCm major version in their package name
(`jax_rocm7_plugin`, `jax_rocm10_plugin`), and `jaxlib` looks that name up from a
list of majors that existed when it was released. A newly bumped major is not
found, so the GPU kernel modules resolve to `None` and `jax.devices()` fails with
`'NoneType' object has no attribute ...`.

[`patch_installed_jax_rocm_plugin_names.py`](./patch_installed_jax_rocm_plugin_names.py)
adds the name to the installed `jaxlib`, and to the PJRT shim on wheels that
predate the fix in ROCm/jax:

```bash
python external-builds/jax/patch_installed_jax_rocm_plugin_names.py \
    --plugin-package jax_rocm10_plugin
```

Run it between installing the wheels and running anything that imports `jax`. It
edits the installed files in place, is idempotent, and detects the fixes that
obsolete it, so it becomes a no-op once a `jaxlib` carrying
[jax-ml/jax#39634](https://github.com/jax-ml/jax/pull/39634) is installed. The
ROCm 7 wheels need none of this.

## Nightly releases

### Gating releases with JAX tests

Successful builds publish JAX wheels to the nightly aggregate Python package
index:

<https://nightly.repo.amd.com/rocm/whl-next/>

The published wheels are validated by the JAX test workflow as part of the
nightly release process before being made available for use.

### ASAN wheels

ASAN releases (`multi_arch_release_asan.yml` with `build_jax`) build the plugin
and PJRT of the CI ref with host-only AddressSanitizer, against that release's
ASAN ROCm packages, and publish them untested to `whl-next-asan`. As for
PyTorch, the ASAN ROCm version labels them, e.g.
`0.12.0+rocm10.3.0a20261119-asandebug`.

Every ASAN variant builds the same host-only JAX: JAX compiles for plain gfx
targets, while device ASAN needs `xnack+` ones, and its toolchain keeps
sanitizers out of GPU code. The variant still decides the ROCm libraries
underneath: `asan` and `asan-debug` instrument their device code on gfx90a,
gfx942 and gfx950; `host-asan` and `host-asan-debug` do not.

Run them with ROCm's ASAN runtime and HSA preloaded, and `HSA_XNACK=1` on ASAN
ROCm packages:

```bash
core=$(python -c "import _rocm_sdk_core; print(_rocm_sdk_core.__path__[0])")
LD_PRELOAD="$(echo "$core"/lib/llvm/lib/clang/*/lib/x86_64-unknown-linux-gnu/libclang_rt.asan.so) $core/lib/libhsa-runtime64.so.1" \
HSA_XNACK=1 ASAN_OPTIONS=detect_leaks=0 ASAN_SYMBOLIZER_PATH="$core/lib/llvm/bin/llvm-symbolizer" \
python my_program.py
```

Without HSA in the global scope, the ASAN runtime's `hsa_init` interceptor
crashes `hipInit`.
