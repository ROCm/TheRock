# Build PyTorch with ROCm support

This directory provides tooling for building PyTorch with ROCm Python wheels.

> [!TIP]
> If you want to install our prebuilt PyTorch packages instead of building them
> from source, see [RELEASES.md](/RELEASES.md) instead.

Table of contents:

- [Support status](#support-status)
- [Build instructions](#build-instructions)
- [Running/testing PyTorch](#runningtesting-pytorch)
- [Advanced build instructions](#advanced-build-instructions)
- [Development instructions](#development-instructions)

These build procedures are meant to run as part of ROCm CI and development flows
and thus leave less room for interpretation than in upstream repositories. Some
of this tooling is being migrated upstream as part of
[[RFC] Enable native Windows CI/CD on ROCm](https://github.com/pytorch/pytorch/issues/159520).

This incorporates advice from:

- https://github.com/pytorch/pytorch#from-source
- `.ci/manywheel/build_rocm.sh` and friends

## Support status

### Project and feature support status

The following projects and features are packaged and released through TheRock's
stable, nightly, and dev release channels.

| Project / feature | Linux support | Windows support                                                                             |
| ----------------- | ------------- | ------------------------------------------------------------------------------------------- |
| torch             | ✅ Supported  | ✅ Supported                                                                                |
| ↳ aotriton        | ✅ Supported  | ✅ Supported                                                                                |
| ↳ triton          | ✅ Supported  | 🚧 PyTorch nightly builds - [triton-windows](https://github.com/triton-lang/triton-windows) |
| ↳ FBGEMM GenAI    | ✅ Supported  | ❌ Not supported                                                                            |
| torchaudio        | ✅ Supported  | ✅ Supported                                                                                |
| torchvision       | ✅ Supported  | ✅ Supported                                                                                |
| apex              | ✅ Supported  | ❌ Not supported                                                                            |

The following projects are not currently packaged and released by TheRock, functionality may vary.

| Project       | Linux support        | Windows support  | Notes                                                                     |
| ------------- | -------------------- | ---------------- | ------------------------------------------------------------------------- |
| torch-scatter | ✅ Community support | ❌ Not supported | [ROCm enablement in upstream](https://github.com/rusty1s/pytorch_scatter) |
| torch-sparse  | ✅ Community support | ❌ Not supported | [ROCm enablement in upstream](https://github.com/rusty1s/pytorch_sparse)  |
| torchcodec    | ❌ Not supported     | ❌ Not supported | See Issue [#1490](https://github.com/ROCm/TheRock/issues/1490)            |

### Supported PyTorch versions

We support building various PyTorch versions compatible with the latest ROCm
sources and release packages.

Support for the latest upstream PyTorch code (i.e. `main` or `nightly`) uses the
upstream projects directly, while extended support for older releases is maintained
via backported release branches in https://github.com/ROCm/pytorch. Developers can
also build variations of these versions to suite their own requirements.

> [!NOTE]
> We build "nightly" versions with alpha suffixes. Once
> PyTorch promotes a new release version, we switch from the upstream branches
> to the backported release branches in https://github.com/ROCm/pytorch without
> such version suffixes (e.g. `2.7.0a0`-> `2.7.1`).
>
> Historical builds are archived at https://rocm.nightlies.amd.com according to
> some retention policy.

Each PyTorch version uses a combination of:

- Git repository URLs for each project
- Git "repo hashtags" (branch names, tag names, or commit refs) for each project

See the following table for how each version is supported:

| PyTorch version | Linux                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Windows                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2.16            | ✅ Using downstream ROCm/pytorch fork<br><ul><li>[ROCm/pytorch `release/2.16` branch](https://github.com/ROCm/pytorch/tree/release/2.16)<ul><li>[ROCm/triton](https://github.com/ROCm/triton) - [`ci_commit_pins/triton.txt`](https://github.com/ROCm/pytorch/blob/release/2.16/.ci/docker/ci_commit_pins/triton.txt)</li></ul></li><li>[ROCm/audio](https://github.com/ROCm/audio) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.16/related_commits)</li><li>[ROCm/vision](https://github.com/ROCm/vision) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.16/related_commits)</li><li>[ROCm/apex `release/1.16.0` branch](https://github.com/ROCm/apex/tree/release/1.16.0) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.16/related_commits)</li></ul>             | ✅ Using downstream ROCm/pytorch fork<br><ul><li>[ROCm/pytorch `release/2.16` branch](https://github.com/ROCm/pytorch/tree/release/2.16)</li><li>[ROCm/audio](https://github.com/ROCm/audio) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.16/related_commits)</li><li>[ROCm/vision](https://github.com/ROCm/vision) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.16/related_commits)</li></ul>                                                                                               |
| 2.15            | ✅ Using downstream ROCm/pytorch fork<br><ul><li>[ROCm/pytorch `release/2.15` branch](https://github.com/ROCm/pytorch/tree/release/2.15)<ul><li>[ROCm/triton](https://github.com/ROCm/triton) - [`ci_commit_pins/triton.txt`](https://github.com/ROCm/pytorch/blob/release/2.15/.ci/docker/ci_commit_pins/triton.txt)</li></ul></li><li>[ROCm/audio](https://github.com/ROCm/audio) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.15/related_commits)</li><li>[pytorch/vision](https://github.com/pytorch/vision) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.15/related_commits)</li><li>[ROCm/apex `release/1.15.0` branch](https://github.com/ROCm/apex/tree/release/1.15.0) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.15/related_commits)</li></ul>       | ✅ Using downstream ROCm/pytorch fork<br><ul><li>[ROCm/pytorch `release/2.15` branch](https://github.com/ROCm/pytorch/tree/release/2.15)</li><li>[ROCm/audio](https://github.com/ROCm/audio) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.15/related_commits)</li><li>[pytorch/vision](https://github.com/pytorch/vision) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.15/related_commits)</li></ul>                                                                                         |
| 2.14            | ✅ Using downstream ROCm/pytorch fork<br><ul><li>[ROCm/pytorch `release/2.14` branch](https://github.com/ROCm/pytorch/tree/release/2.14)<ul><li>[ROCm/triton](https://github.com/ROCm/triton) - [`ci_commit_pins/triton.txt`](https://github.com/ROCm/pytorch/blob/release/2.14/.ci/docker/ci_commit_pins/triton.txt)</li></ul></li><li>[pytorch/audio](https://github.com/pytorch/audio) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.14/related_commits)</li><li>[pytorch/vision](https://github.com/pytorch/vision) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.14/related_commits)</li><li>[ROCm/apex `release/1.14.0` branch](https://github.com/ROCm/apex/tree/release/1.14.0) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.14/related_commits)</li></ul> | ✅ Using downstream ROCm/pytorch fork<br><ul><li>[ROCm/pytorch `release/2.14` branch](https://github.com/ROCm/pytorch/tree/release/2.14)</li><li>[pytorch/audio](https://github.com/pytorch/audio) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.14/related_commits)</li><li>[pytorch/vision](https://github.com/pytorch/vision) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.14/related_commits)</li></ul>                                                                                   |
| 2.13            | ✅ Using downstream ROCm/pytorch fork<br><ul><li>[ROCm/pytorch `release/2.13` branch](https://github.com/ROCm/pytorch/tree/release/2.13)<ul><li>[ROCm/triton](https://github.com/ROCm/triton) - [`ci_commit_pins/triton.txt`](https://github.com/ROCm/pytorch/blob/release/2.13/.ci/docker/ci_commit_pins/triton.txt)</li></ul></li><li>[pytorch/audio](https://github.com/pytorch/audio) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.13/related_commits)</li><li>[pytorch/vision](https://github.com/pytorch/vision) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.13/related_commits)</li><li>[ROCm/apex `release/1.13.0` branch](https://github.com/ROCm/apex/tree/release/1.13.0) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.13/related_commits)</li></ul> | ✅ Using downstream ROCm/pytorch fork<br><ul><li>[ROCm/pytorch `release/2.13` branch](https://github.com/ROCm/pytorch/tree/release/2.13)</li><li>[pytorch/audio](https://github.com/pytorch/audio) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.13/related_commits)</li><li>[pytorch/vision](https://github.com/pytorch/vision) - ["rocm related commit"](https://github.com/ROCm/pytorch/blob/release/2.13/related_commits)</li></ul>                                                                                   |
| 2.13 alpha      | ✅ Using upstream pytorch<br><ul><li>[pytorch/pytorch `nightly` branch](https://github.com/pytorch/pytorch/tree/nightly)<ul><li>[ROCm/triton](https://github.com/ROCm/triton) - [`ci_commit_pins/triton.txt`](https://github.com/pytorch/pytorch/blob/nightly/.ci/docker/ci_commit_pins/triton.txt)</li></ul></li><li>[pytorch/audio `nightly` branch](https://github.com/pytorch/audio/tree/nightly)</li><li>[pytorch/vision `nightly` branch](https://github.com/pytorch/vision/tree/nightly)</li><li>[ROCm/apex `master` branch](https://github.com/ROCm/apex/tree/master)</li></ul>                                                                                                                                                                                                                                                              | ✅ Using upstream pytorch<br><ul><li>[pytorch/pytorch `nightly` branch](https://github.com/pytorch/pytorch/tree/nightly)<ul><li>[triton-lang/triton-windows](https://github.com/triton-lang/triton-windows) - [`ci_commit_pins/triton-windows.txt`](https://github.com/pytorch/pytorch/blob/nightly/.github/ci_commit_pins/triton-windows.txt)</li></ul></li><li>[pytorch/audio `nightly` branch](https://github.com/pytorch/audio/tree/nightly)</li><li>[pytorch/vision `nightly` branch](https://github.com/pytorch/vision/tree/nightly)</li></ul> |
| 2.12            | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 2.12 alpha      | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 2.11            | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 2.11 alpha      | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 2.10            | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 2.10 alpha      | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 2.9             | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 2.9 alpha       | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 2.8             | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 2.7             | Previously built                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Unsupported                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |

See also:

- The [Alternative branches and versions](#alternative-branches-and-versions)
  section for detailed information about configurations
- The upstream PyTorch
  [release documentation](https://github.com/pytorch/pytorch/blob/main/RELEASE.md)
- Workflow source code:
  - [`.github/workflows/multi_arch_build_portable_linux_pytorch_wheels.yml`](/.github/workflows/multi_arch_build_portable_linux_pytorch_wheels.yml)
  - [`.github/workflows/multi_arch_build_windows_pytorch_wheels.yml`](/.github/workflows/multi_arch_build_windows_pytorch_wheels.yml)

## Build instructions

See the comments in [`build_prod_wheels.py`](./build_prod_wheels.py) for
detailed instructions. That information is summarized here.

### Prerequisites and setup

You will need a supported Python version (3.11+) on a system for which we build
the `rocm[libraries,devel,device-*]` packages. See the
[`RELEASES.md`: Installing releases using pip](../../RELEASES.md#installing-releases-using-pip)
and [Python Packaging](../../docs/packaging/python_packaging.md) documentation
for more background on these `rocm` packages.

> [!WARNING]
> On Windows, prefer to install Python for the current user only and to a path
> **without spaces** like
> `C:\Users\<username>\AppData\Local\Programs\Python\Python312`.
>
> Several developers have reported issues building torchvision when using
> "Install Python for all users" with a default path like
> `C:\Program Files\Python312` (note the space in "Program Files"). See
> https://github.com/pytorch/vision/issues/9165 for details.

> [!WARNING]
> On Windows, when building with "--enable-pytorch-flash-attention",
> Make sure to use [ninja 1.13.1](https://github.com/ninja-build/ninja/releases/tag/v1.13.1) or above.
>
> NOTE: If you use ccache and face "invalid argument" errors during the aotriton build,
> disable ccache and try again.

### Quickstart

It is highly recommended to use a virtual environment unless working within a
throw-away container or CI environment.

```bash
# On Linux
python -m venv .venv && source .venv/bin/activate

# On Windows
python -m venv .venv && .venv\Scripts\activate.bat
```

Now checkout repositories using their default branches:

- On Linux, use default paths (nested under this folder):

  ```bash
  python pytorch_torch_repo.py checkout
  python pytorch_audio_repo.py checkout
  python pytorch_vision_repo.py checkout
  python pytorch_apex_repo.py checkout
  ```

- On Windows, use shorter paths to avoid command length limits:

  ```batch
  python pytorch_torch_repo.py checkout --checkout-dir C:/b/pytorch
  python pytorch_audio_repo.py checkout --checkout-dir C:/b/audio
  python pytorch_vision_repo.py checkout --checkout-dir C:/b/vision
  ```

Now note the gfx target you want to build for and then...

1. Install `rocm` packages
1. Build PyTorch wheels
1. Install the built PyTorch wheels

...all in one command. See the
[advanced build instructions](#advanced-build-instructions) for ways to
mix/match build steps.

> [!WARNING]
> Pass `--pytorch-rocm-arch` with the gfx target for your development system,
> such as `--pytorch-rocm-arch gfx1100`. If this option is omitted, the build
> uses every target reported by the multi-arch `rocm-sdk` packages (currently
> more than 20 targets). Compiling PyTorch for all of them can take over two
> hours, compared with roughly 30–60 minutes for a single target.

- On Linux:

  ```bash
  python build_prod_wheels.py build \
    --install-rocm --index-url https://nightly.repo.amd.com/rocm/whl-next/ \
    --rocm-extras device-gfx1100 \
    --pytorch-rocm-arch gfx1100 \
    --output-dir $HOME/tmp/pyout
  ```

- On Windows:

  ```batch
  python build_prod_wheels.py build ^
    --install-rocm --index-url https://nightly.repo.amd.com/rocm/whl-next/ ^
    --rocm-extras device-gfx1100 ^
    --pytorch-rocm-arch gfx1100 ^
    --pytorch-dir C:/b/pytorch ^
    --pytorch-audio-dir C:/b/audio ^
    --pytorch-vision-dir C:/b/vision ^
    --output-dir %HOME%/tmp/pyout
  ```

> [!NOTE]
> With a ROCm SDK that installs libhipcxx under `include/hipccl` (hipCCL 3.1 and
> later), the torchaudio and torchvision steps add that directory to `CPATH`.
> Building torchaudio, torchvision or another extension with `hipcc` outside
> `build_prod_wheels.py` needs `CPATH=<rocm>/include/hipccl` too, or rocThrust's
> headers fail with `Could not find libhipcxx!`.

On Windows, these two build steps also append `-DNOMINMAX` to
`HIPCC_COMPILE_FLAGS_APPEND`, preserving existing flags. This temporarily prevents
Windows headers pulled in by libhipcxx from defining `min`/`max` macros that break
hipCUB and rocPRIM during HIP host compilation. See
[issue #10275](https://github.com/ROCm/TheRock/issues/10275); remove this workaround
once the supported SDK/PyTorch versions provide the protection upstream.

## Running/testing PyTorch

### Prerequisites

On Linux we run automated tests under our
[`no_rocm_image_ubuntu24_04.Dockerfile`](/dockerfiles/no_rocm_image_ubuntu24_04.Dockerfile)
container (also
[documented in `dockerfiles/README.md`](/dockerfiles/README.md#no_rocm_image_dockerfile)).
Docker is optional for developers and users. If you want to use our test image,
run it like so:

```bash
sudo docker run -it \
  --device=/dev/kfd --device=/dev/dri \
  --ipc=host --group-add=video --group-add=render --group-add=110 \
  ghcr.io/rocm/no_rocm_image_ubuntu24_04:latest
```

### Running ROCm and PyTorch sanity checks

The simplest tests for a working PyTorch with ROCm install are:

```bash
rocm-sdk test
# Should show passing tests

python -c "import torch; print(torch.cuda.is_available())"
# Should print "True"
```

### Running PyTorch smoketests

We have additional smoketests in [smoke-tests](./smoke-tests/) that run some
sample computations. To run these tests:

```bash
# Basic usage (no wrapper script)
pytest -v smoke-tests

# Wrapper script, passing through some useful pytest args:
python run_pytorch_smoke_tests.py -- \
  --log-cli-level=INFO \
  -v
```

### Running full PyTorch tests

We have a [`run_pytorch_tests.py`](run_pytorch_tests.py) script
which runs PyTorch unit tests using pytest with additional test exclusion
capabilities tailored for AMD ROCm GPUs. See the script for detailed
instructions. Here are a few examples:

```bash
# Install test dependencies
python -m pip install -r pytorch/.ci/docker/requirements-ci.txt

# Basic usage (auto-detect everything, no extra args):
python run_pytorch_tests.py

# Typical usage on CI, passing through some useful pytest args:
python run_pytorch_tests.py -- \
  --continue-on-collection-errors \
  --import-mode=importlib \
  -v

# Custom test selection with pytest -k:
python run_pytorch_tests.py -k "test_nn and not test_dropout"

# Explicit pytorch repo path (for test sources) and GPU family (for filtering)
python run_pytorch_tests.py --pytorch-dir=/tmp/pytorch --amdgpu-family=gfx950

# GPU selection happens in two stages:
#   1. --device-query  decides which GPUs enter the candidate set.
#   2. --gpu-policy    decides how many candidates are made visible to tests.
#
# All GPUs visible at once (for multi-GPU tests):
python run_pytorch_tests.py --device-query all --gpu-policy all

# All GPUs discovered, but only one visible at a time:
python run_pytorch_tests.py --device-query all --gpu-policy single

# One GPU per architecture discovered, all of them visible:
python run_pytorch_tests.py --device-query unique --gpu-policy all

# Multi-GPU run on a single architecture (e.g., use both gfx1201 GPUs on a
# machine where visible devices are {'gfx1100': [0], 'gfx1201': [1, 2]}):
python run_pytorch_tests.py --amdgpu-family=gfx1201 --device-query all --gpu-policy all
```

Tests can also be run by following the ROCm documentation at
https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/3rd-party/pytorch-install.html#testing-the-pytorch-installation.
For example:

```bash
PYTORCH_TEST_WITH_ROCM=1 python pytorch/test/run_test.py --include test_torch
```

## Nightly releases

### Gating releases with Pytorch tests

**Per-family releases** (non-multi-arch): Passing builds upload wheels to the
"v2-staging" directory at https://rocm.nightlies.amd.com/v2-staging/. Only
after passing torch tests are wheels promoted to "v2" at
https://rocm.nightlies.amd.com/v2/. If no runner is available, promotion is
blocked by default. Set `bypass_tests_for_releases=true` for exceptional
cases under [`amdgpu_family_matrix.py`](/build_tools/github_actions/amdgpu_family_matrix.py).

**Multi-arch releases**: Wheels are published to the product bucket and served
through https://nightly.repo.amd.com/rocm/whl-next/ without a staging step.
Tests run post-publish as a signal (visible on
https://therock-hud-dev.amd.com/), not as a gate. This avoids
pip resolution issues that would arise if shared host `torch` wheel and
per-target device wheels were promoted independently. See the discussion on
[#3332](https://github.com/ROCm/TheRock/issues/3332) for details.

## Advanced build instructions

### Building torch with AddressSanitizer

`--build-variant` selects the sanitizer. A variant that contains `asan`
builds the torch wheel with AddressSanitizer. That includes `asan`,
`asan-debug`, `host-asan`, and `host-asan-debug`. `release` does not. Any
other name is an error. It is Linux
x86_64 only. Install an AddressSanitizer build of the `rocm` packages first
(the same `rocm[libraries,devel]` packages as a normal build, from an ASAN
index or find-links page). The variant does not choose the GPU list or the
ROCm version; pass those the same way as a normal build.

Triton, torchaudio, torchvision, and apex are not built. An explicit
`--build-triton`, `--build-pytorch-audio`, `--build-pytorch-vision`, or
`--build-apex` is an error. `--no-build-*` is accepted.

```bash
python build_prod_wheels.py build \
  --install-rocm \
  --find-links "<asan-rocm-find-links>" \
  --rocm-extras device-gfx1100 \
  --pytorch-rocm-arch gfx1100 \
  --build-variant asan \
  --output-dir "$HOME/tmp/pyout"
```

The wheel-build import check preloads the ROCm ASan runtime and then
`libhsa-runtime64.so.1` before `import torch`. That preload is only for the
check. A later `pytorch_smoke_test.py` run on a GPU machine needs the same
two libraries on `LD_PRELOAD`, in that order, and `torch/lib` on
`LD_LIBRARY_PATH`.

### Other ways to install the rocm packages

The `rocm[libraries,devel,device-*]` packages can be installed in multiple ways.
The examples use `device-gfx942`; replace it with the target for your GPU, or
use `device-all` when the environment must support every published target.

- (As above) during the `build_prod_wheels.py build` subcommand

- Using the more tightly scoped `build_prod_wheels.py install-rocm` subcommand:

  ```bash
  build_prod_wheels.py
      --index-url https://nightly.repo.amd.com/rocm/whl-next/ \
      --rocm-extras device-gfx942 \
      install-rocm
  ```

- Manually installing from a release index:

  ```bash
  # From the nightly aggregate index
  python -m pip install \
    --index-url https://nightly.repo.amd.com/rocm/whl-next/ \
    "rocm[libraries,devel,device-gfx942]"

  # OR from the dev aggregate index
  python -m pip install \
    --index-url https://dev.repo.amd.com/rocm/whl-next/ \
    "rocm[libraries,devel,device-gfx942]"
  ```

- Building the rocm Python packages from artifacts fetched from a CI run. Fetch
  the complete artifact set: package construction needs the generic host
  artifacts and every per-ISA device artifact recorded in the build manifest.

  ```bash
  # From the repository root
  RUN_ID="<replace-with-run-id>"
  python ./build_tools/fetch_artifacts.py \
    --run-id=${RUN_ID} \
    --output-dir=${HOME}/.therock/${RUN_ID}/artifacts

  python ./build_tools/build_python_packages.py \
    --artifact-dir=${HOME}/.therock/${RUN_ID}/artifacts \
    --dest-dir=${HOME}/.therock/${RUN_ID}/packages
  ```

- Building the rocm Python packages from artifacts built from source:

  ```bash
  # From the repository root
  cmake --build build --target therock-artifacts

  python ./build_tools/build_python_packages.py \
    --artifact-dir=build/artifacts \
    --dest-dir=build/packages
  ```

### Splitting multi-architecture PyTorch wheels

`build_prod_wheels.py` produces unsplit multi-target PyTorch wheels containing
PyTorch device code for every target in `--pytorch-rocm-arch`. Before
publishing, the TheRock CI/CD workflows use
`rocm_kpack.tools.split_python_wheels` to replace the unsplit `torch` and
`torchvision` wheels with architecture-neutral host wheels and per-ISA
`amd-torch-device-*` and `amd-torchvision-device-*` wheels.

This post-processing is not yet integrated into `build_prod_wheels.py`, and the
kpack packages it requires are not yet published. See the current implementation
in the following workflows:

- [Portable Linux PyTorch wheels](/.github/workflows/multi_arch_build_portable_linux_pytorch_wheels.yml)
- [Windows PyTorch wheels](/.github/workflows/multi_arch_build_windows_pytorch_wheels.yml)

Follow [issue 5656](https://github.com/ROCm/TheRock/issues/5656) for publishing
the required packages, integrating wheel splitting into the build scripts, and
documenting a supported standalone developer workflow.

### Bundling ROCm libraries into a PyTorch "fat wheel"

By default, Python wheels produced by the PyTorch build do not include ROCm
binaries. Instead, they expect those binaries to come from the
`rocm[libraries,devel,device-*]` packages. A "fat wheel" bundles the ROCm
binaries into the same wheel archive to produce a standalone install including
both PyTorch and ROCm, with all necessary patches to shared library / DLL loading
for out of the box operation.

To produce such a fat wheel, see
[`windows_patch_fat_wheel.py`](./windows_patch_fat_wheel.py) and a future
equivalent script for Linux.

## Development instructions

This section covers recommended practices for making changes to PyTorch and
other repositories for use with the build scripts and integration with
version control systems.

If you want to make changes to PyTorch source code, prefer in this order:

1. Contributing to upstream `main` branches
1. Contributing to upstream `release/` branches while within the release window
1. Contributing to downstream `release/` branches in forked repositories

> [!NOTE]
> We used to support applying git patches as part of checkout out PyTorch
> repositories. This system has been removed as ROCm-specific changes are now
> maintained in the https://github.com/ROCm/pytorch/ fork rather than as patch
> files.

### Checking out PyTorch repositories

For release-branch work, prefer the manifest-based flow in
[Checking out using manifests](#checking-out-using-manifests). It records the
exact torch, audio, vision, triton, and apex commits in one JSON file, then
checks out all requested repositories from that file.

Each `pytorch_*_repo.py` script handles checkout and preparation:

1. Clone the repository as needed from `--gitrepo-origin` to the `--repo-name`
   folder under path `--repo`
1. Checkout the `--repo-hashtag` git ref/tag
1. Tag the upstream commit as `THEROCK_UPSTREAM_DIFFBASE`
1. Run 'hipify' on the repository, editing source files and committing the
   changes
1. Tag the hipify commit as `THEROCK_HIPIFY_DIFFBASE`

After running one of the `pytorch_*_repo.py` scripts you should have a
repository with history like this:

```console
$ python pytorch_torch_repo.py checkout --repo-hashtag main
$ cd pytorch
$ git log --oneline

cb53ee6fd45 (HEAD, tag: THEROCK_HIPIFY_DIFFBASE) DO NOT SUBMIT: HIPIFY
96682103026 (tag: THEROCK_UPSTREAM_DIFFBASE, origin/main) Example upstream commit 2
3f5a8e2003f Example upstream commit 1
```

Note the sequence of commits and tags that were created:

- `main` is checked out initially and is tagged `THEROCK_UPSTREAM_DIFFBASE`
- hipify is run and its changes are tagged `THEROCK_HIPIFY_DIFFBASE`

For build workflows that need package metadata such as
`torch.version.git_version` to identify the fetched upstream PyTorch commit,
pass `--no-commit-hipify`. That still runs HIPIFY, but leaves the source tree
dirty instead of creating a local `DO NOT SUBMIT: HIPIFY` commit.

For test-only source checkouts, pass `--no-hipify --no-submodules` to fetch the
PyTorch test files without HIPIFY preprocessing or submodule checkout.

### Alternative branches and versions

#### PyTorch main branches

This checks out the `main` branches from https://github.com/pytorch, tracking
the latest (potentially unstable) code:

- https://github.com/pytorch/pytorch/tree/main
- https://github.com/pytorch/audio/tree/main
- https://github.com/pytorch/vision/tree/main
- https://github.com/ROCm/apex/tree/master

```bash
python pytorch_torch_repo.py checkout --repo-hashtag main
python pytorch_audio_repo.py checkout --repo-hashtag main
python pytorch_vision_repo.py checkout --repo-hashtag main
# Note that triton will be checked out at the PyTorch pin.
python pytorch_triton_repo.py checkout
python pytorch_apex_repo.py checkout --repo-hashtag master
```

#### PyTorch nightly branches

This checks out the `nightly` branches from https://github.com/pytorch,
tracking the latest pytorch.org nightly release:

- https://github.com/pytorch/pytorch/tree/nightly
- https://github.com/pytorch/audio/tree/nightly
- https://github.com/pytorch/vision/tree/nightly
- https://github.com/ROCm/apex/tree/master

```bash
python pytorch_torch_repo.py checkout --repo-hashtag nightly
python pytorch_audio_repo.py checkout --repo-hashtag nightly
python pytorch_vision_repo.py checkout --repo-hashtag nightly
# Note that triton will be checked out at the PyTorch pin.
python pytorch_triton_repo.py checkout
python pytorch_apex_repo.py checkout --repo-hashtag master
```

#### ROCm PyTorch release branches

Because upstream PyTorch freezes at release but AMD needs to keep updating
stable versions for a longer period of time, backport branches are maintained in
the fork at https://github.com/ROCm/pytorch.

> [!TIP]
> You are welcome to maintain your own branches that extend one of AMD's.
> Fork these scripts and change origins/tags/commits/versions as appropriate.

For most work, run these commands from the TheRock repository root to generate
a manifest for the release branch and check out from that manifest:

```bash
python build_tools/github_actions/generate_pytorch_source_manifest.py \
  --rocm-version 7.13.0a20260501 \
  --output external-builds/pytorch/pytorch_manifest.json \
  --pytorch-git-refs release/2.13

python external-builds/pytorch/checkout_from_manifest.py \
  --manifest external-builds/pytorch/pytorch_manifest.json \
  --checkout-root ./external-builds/pytorch
```

The manifest generator creates files like
[`pytorch_manifest_nightly.example.json`](pytorch_manifest_nightly.example.json)
which can then be read by the checkout script.

> [!TIP]
> You can also use the lower-level checkout scripts that individually read the
> `related_commit` pins from the torch repository by running these commands from
> this `external-builds/pytorch/` directory:
>
> ```bash
> python pytorch_torch_repo.py checkout \
>   --gitrepo-origin https://github.com/ROCm/pytorch.git \
>   --repo-hashtag release/2.13
> python pytorch_audio_repo.py checkout --require-related-commit
> python pytorch_vision_repo.py checkout --require-related-commit
> python pytorch_triton_repo.py checkout
> python pytorch_apex_repo.py checkout --require-related-commit
> ```

#### Generating a manifest

```bash
# Single version (writes to an explicit path):
python build_tools/github_actions/generate_pytorch_source_manifest.py \
    --rocm-version 7.13.0a20260501 \
    --output external-builds/pytorch/pytorch_manifest.json \
    --pytorch-git-refs "release/2.13"

# Multiple versions (computed filenames in a directory):
python build_tools/github_actions/generate_pytorch_source_manifest.py \
    --rocm-version 7.13.0a20260501 \
    --manifest-dir external-builds/pytorch/manifests/ \
    --pytorch-git-refs "release/2.13 release/2.14 nightly"

# The target platform defaults to the current host. Pass it explicitly when
# generating a manifest for another platform:
python build_tools/github_actions/generate_pytorch_source_manifest.py \
    --rocm-version 7.13.0a20260501 \
    --platform windows \
    --output manifest.json \
    --pytorch-git-refs "release/2.13"

# Only pytorch (skip audio/vision/triton/apex):
python build_tools/github_actions/generate_pytorch_source_manifest.py \
    --rocm-version 7.13.0a20260501 \
    --output external-builds/pytorch/manifest.json \
    --pytorch-git-refs "release/2.13" \
    --projects pytorch
```

#### Checking out from a manifest

```bash
cd external-builds/pytorch

# Check out all projects at pinned commits:
python checkout_from_manifest.py \
    --manifest manifest.json \
    --checkout-root ./src

# Check out only pytorch:
python checkout_from_manifest.py \
    --manifest manifest.json \
    --checkout-root ./src \
    --projects pytorch

# Skip HIPIFY (e.g. for test-only runs):
python checkout_from_manifest.py \
    --manifest manifest.json \
    --checkout-root ./src \
    --no-hipify
```
