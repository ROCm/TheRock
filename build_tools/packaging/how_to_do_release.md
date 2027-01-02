# How to make a release available

For ROCm 10.x and later, promote release candidates (RCs) from the structured S3 buckets
using the procedure for each artifact type:

- [Promote RC tarballs with a server-side copy](#promoting-rc-tarballs-with-a-server-side-copy-10x-and-later)
- [Promote Python packages](#promoting-python-packages-10x-and-later)

For earlier releases, use the [legacy workflow](#legacy-workflow).

## Promoting RC tarballs with a server-side copy (10.x and later)

`promote_tarballs_s3.py` copies `therock-dist` tarballs from `therock-repo-amd-rc-core`
to `therock-repo-amd-stable-staging-core` without downloading them. It keeps the
`v5/rocm/core/tarball/` and `v5/rocm/core/tarball-asan/` prefixes and removes the RC
suffix from each filename (for example, `therock-dist-linux-gfx110X-all-10.2.0rc2.tar.gz`
becomes `therock-dist-linux-gfx110X-all-10.2.0.tar.gz`). It leaves the RC objects in
place and ignores `unsigned/`.

Prerequisites:

- `pip install -r build_tools/packaging/requirements.txt`
- Configure AWS credentials with these permissions:
  - Dry run, both buckets: `s3:ListBucket`, `s3:GetObject`, `s3:GetObjectVersion`,
    `s3:GetObjectTagging` and `s3:GetObjectVersionTagging`.
  - Dry run, staging: `s3:GetBucketVersioning`.
  - `--execute` also requires `s3:PutObject`, `s3:PutObjectTagging` and `s3:AbortMultipartUpload` on staging.

> [!IMPORTANT]
> Run only one RC tarball promotion per final version at a time. Keep other writers from
> modifying the destination keys while `--execute` runs.

```bash
# Dry run
python build_tools/packaging/promote_tarballs_s3.py --source-version=10.2.0rc2

# Copy the tarballs
python build_tools/packaging/promote_tarballs_s3.py --source-version=10.2.0rc2 --execute
```

To resume, rerun the `--execute` command. The script skips identical copies.

## Promoting Python packages (10.x and later)

`promote_wheels.py` downloads the RC wheels and the `rocm` source distribution from
`therock-repo-amd-rc-<product>`, repacks them with the final version and uploads them to
`therock-repo-amd-stable-staging-<product>`. By default, it uses `v5/rocm/<product>/whl-next/`
in both buckets for `core`, `pytorch` and `jax`. It removes local working files after
processing each package and leaves the RC objects in place.

Prerequisites:

- `pip install -r build_tools/packaging/requirements.txt`
- Use a writable temporary directory with free space for four times the combined size of
  the largest packages processed concurrently (eight by default).
- Configure AWS credentials for each selected product:
  - Dry run: `s3:ListBucket` on both buckets, plus `s3:GetObject` and `s3:GetBucketVersioning` on staging.
  - `--execute` also requires `s3:GetObject` on the RC bucket and `s3:PutObject` and `s3:AbortMultipartUpload` on staging.

> [!IMPORTANT]
> Run only one Python package promotion per final version at a time. Keep other writers
> from modifying the destination keys while `--execute` runs.

```bash
# Dry run
python build_tools/packaging/promote_wheels.py --source-version=10.2.0rc2

# Repack and upload the packages
python build_tools/packaging/promote_wheels.py --source-version=10.2.0rc2 --execute
```

To resume, rerun the `--execute` command. The script skips packages already promoted from the same RC object.

## Legacy workflow

[1. Download prerelease candidates](#1-download-prerelease-candidate) (e.g. 7.10.0rc2), including ROCm and PyTorch packages and tarballs.\
[2. Promote the packages to release](#2-promote-prerelease-candidates-to-release) (7.10.0rc2 → 7.10.0).\
[3. Upload the release packages](#3-upload-release-packages) to the S3 release buckets.\
[4. Regenerate the release bucket indexes](#4-update-index-files-for-the-release-bucket) for ROCm 7.14 and earlier.

## 1. Download prerelease candidate

### Python packages and Tarballs

Need:

- `build_tools/packaging/download_python_packages.py`
- IAM role: read and list bucket access for therock-prerelease-python and therock-prerelease-tarball

By default, the script operates in single-architecture mode using per-arch
directories (e.g., `v3/whl/<arch>/`).

Example: Download all prerelease candidates 7.10.0rc2 to ./promotion/download

```bash
# 1. (Optional) Check which architectures are available
python build_tools/packaging/download_python_packages.py --version=7.10.0rc2 --list-archs

# 2. (Recommended) Check which packages are available and their sizes
#    Make sure you have enough disk space available for what you want to download!
python build_tools/packaging/download_python_packages.py --version=7.10.0rc2 --list-packages-per-arch --include-tarballs

# 3. Download all ROCm/PyTorch packages that need promotion (all architectures)
python build_tools/packaging/download_python_packages.py --version=7.10.0rc2 --output-dir=./promotion/download/ --include-tarballs
```

### Multi-arch packages (flat layout)

Use this mode when packages are stored without per-architecture subdirectories
(e.g., `v4/whl/` layout).

Requirements for multi-arch mode:

- Must use a compatible bucket prefix (e.g., `v4/whl/`)
- Output is a flat directory (no `<arch>/` folders)
- All downloaded wheels are placed under `<output-dir>/wheels/`.

#### List multi-arch packages

```bash
python build_tools/packaging/download_python_packages.py \
  --version=7.10.0rc2 \
  --bucket-prefix=v4/whl/ \
  --multi-arch \
  --list-multi-arch-packages
```

#### Download multi-arch packages

```bash
python build_tools/packaging/download_python_packages.py \
  --version=7.10.0rc2 \
  --bucket-prefix=v4/whl/ \
  --multi-arch \
  --output-dir=./promotion/download/

```

Output structure:

```
<output-dir>/
  wheels/
    *.whl
```

### Structured repo.amd.com packages

Use `--structured` when candidates live in the product-owned (core, pytorch,
jax, ...) repo.amd.com bucket layout:

```text
s3://therock-repo-amd-<stream>-core/v5/rocm/core/whl-next/...
s3://therock-repo-amd-<stream>-pytorch/v5/rocm/pytorch/whl-next/...
s3://therock-repo-amd-<stream>-jax/v5/rocm/jax/whl-next/...
s3://therock-repo-amd-<stream>-core/v5/rocm/core/tarball/...
s3://therock-repo-amd-<stream>-core/v5/rocm/core/tarball-asan/...
```

The local promotion layout remains flat:

```text
<output-dir>/
  wheels/
    *.whl
    rocm-*.tar.gz
  tarball/
    therock-dist-*.tar.gz
  tarball-asan/
    therock-dist-*.tar.gz
```

Download structured `whl-next` packages from the `rc` stream:

```bash
python build_tools/packaging/download_python_packages.py \
  --version=7.13.0rc1 \
  --structured \
  --repo-stream=rc \
  --output-dir=./promotion/download/
```

Include normal ROCm Core tarballs:

```bash
python build_tools/packaging/download_python_packages.py \
  --version=7.13.0rc1 \
  --structured \
  --repo-stream=rc \
  --include-tarballs \
  --tarball-variant=release \
  --output-dir=./promotion/download/
```

Download ASAN tarballs instead:

```bash
python build_tools/packaging/download_python_packages.py \
  --version=7.13.0rc1 \
  --structured \
  --repo-stream=rc \
  --include-tarballs \
  --tarball-variant=asan \
  --output-dir=./promotion/download/
```

Select a single dev PyTorch build. The `dev` stream keeps several PyTorch builds
per ROCm version, so pass the torch, torchaudio, torchvision and triton shas from
the build's "Write PyTorch package version outputs" step; packages from any sha
not listed are dropped. Packages without a sha (e.g. apex) are kept, so narrow
them with `--include-package-glob` if needed:

```bash
python build_tools/packaging/download_python_packages.py \
  --version=10.0.0rc4 \
  --structured \
  --repo-stream=dev \
  --product=pytorch \
  --pytorch-version=2.12 \
  --git-sha=b97872d5,34c52a67,b3d5b111,669b31ac \
  --output-dir=./promotion/download/
```

## 2. Promote prerelease candidates to release

Need:

- `build_tools/packaging/promote_packages.py`

```bash
# TODO this needs a nicer wrapper
# For each architecture (e.g., gfx1151, gfx950-dcgpu, etc.)
for arch in ./promotion/download/*; do
   echo "Promoting packages in $arch"
   python build_tools/packaging/promote_packages.py --input-dir="$arch" --delete-old-on-success
done
```

Or run manually for each arch-subdirectory

```bash
# For python packages (repeat for each arch)
python build_tools/packaging/promote_packages.py --input-dir=./promotion/download/<arch> --delete-old-on-success

# For tarballs
python build_tools/packaging/promote_packages.py --input-dir=./promotion/download/tarball --delete-old-on-success
```

### Promoting nightly (`a`) builds

Nightlies carry an `a<YYYYMMDD>` prerelease segment (e.g. `7.13.0a20260501`).
The promotion source defaults to `rc`; use `--src-version-type=a` to look for
`a<YYYYMMDD>` instead. The destination defaults to `release` (strip the
prerelease entirely) but can be overridden with `--dest-version`.

```bash
# Nightly -> release (e.g. 7.13.0a20260501 -> 7.13.0)
python build_tools/packaging/promote_packages.py \
   --input-dir=./promotion/download/<arch> \
   --src-version-type=a \
   --delete-old-on-success

# Nightly -> RC (e.g. 7.13.0a20260501 -> 7.13.0rc1)
python build_tools/packaging/promote_packages.py \
   --input-dir=./promotion/download/<arch> \
   --src-version-type=a \
   --dest-version=rc1 \
   --delete-old-on-success
```

`--dest-version` accepts `release`, `rc<N>` (e.g. `rc1`, `rc2`), or
`a<YYYYMMDD>` (e.g. `a20260501`). The downstream RC -> release flow above is
unchanged.

### Promoting dev builds

`dev` builds record the source commit in torch, torchaudio and torchvision
local versions (`2.12.0+git1a2b3c4d.rocm10.0.0rc4`). When ROCm itself is a dev
build, its version is `10.2.0.dev0+<sha>` and torch-family wheels built on it
carry `devrocm10.2.0.dev0.<sha>`; builds on a nightly ROCm carry
`rocm10.2.0a<date>`. `--src-version-type=dev` strips the `git<sha>.` prefix, the
dev and nightly ROCm markers, an alpha on the base version (`1.2.3a0+...` ->
`1.2.3+...`) and any rc, in file names and inside
`METADATA`, `version.py`, `_rocm_init.py` and `_dist_info.py`, so everything goes
straight to the final version. Triton keeps its `git<sha>` (its own build adds
it to rc and nightly builds too), so torch's pin on it still resolves.

| Dev version                                         | Release version                       |
| --------------------------------------------------- | ------------------------------------- |
| `torch-2.12.0+git1a2b3c4d.rocm10.0.0rc4`            | `torch-2.12.0+rocm10.0.0`             |
| `1.2.3a0+git1a2b3c4d.rocm10.0.0rc4`                 | `1.2.3+rocm10.0.0`                    |
| `torch-2.12.0+git1a2b3c4d.rocm10.0.0`               | `torch-2.12.0+rocm10.0.0`             |
| `torch-2.12.0+git1a2b3c4d.rocm10.2.0a20261006`      | `torch-2.12.0+rocm10.2.0`             |
| `torch-2.12.0+git1a2b3c4d.devrocm10.2.0.dev0.<sha>` | `torch-2.12.0+rocm10.2.0`             |
| `triton-3.8.0+git669b31ac.devrocm10.2.0.dev0.<sha>` | `triton-3.8.0+git669b31ac.rocm10.2.0` |
| `apex-1.12.0+devrocm10.2.0.dev0.<sha>`              | `apex-1.12.0+rocm10.2.0`              |
| `rocm_sdk_core-10.2.0.dev0+<sha>`                   | `rocm_sdk_core-10.2.0`                |

```bash
python build_tools/packaging/promote_packages.py \
   --input-dir=./promotion/download/<arch> \
   --src-version-type=dev \
   --delete-old-on-success
```

### Multi-arch packages: restricting which gfx targets to ship

Multi-arch aggregator wheels (`rocm`, `torch`, `torchvision`, …) reference
several gfx targets via `Provides-Extra` / `Requires-Dist` entries, and the
download directory may contain per-gfx wheels (`rocm_sdk_device_gfx1010-…`,
`amd_torch_device_gfx1010-…`) for each of those targets.

**Default behavior:** if `--multi-arch-targets` is not passed, no arch filtering
is applied — multi-arch wheels are promoted unchanged with all their gfx targets
intact, and every per-gfx wheel in the input directory is promoted.

If a release should only ship a subset of those archs, pass
`--multi-arch-targets`. This is a positive list: list the target "gfx"
you want to keep, including for aotriton the sub-family kernels like "gfx11":

```bash
# Promote the version AND drop per-gfx wheels / aggregator entries for
# archs not in the keep list.
python build_tools/packaging/promote_packages.py \
   --input-dir=./promotion/download/<multiarch> \
   --multi-arch-targets=gfx1201,gfx1010 \
   --delete-old-on-success
```

Effects of `--multi-arch-targets`:

- Per-gfx wheels for non-kept archs are skipped (and deleted with
  `--delete-old-on-success`).
- Multi-arch aggregator wheels lose `Provides-Extra: device-gfx<N>` /
  `Requires-Dist: ...-gfx<N>` entries for non-kept archs.
- Multi-arch `_dist_info.py` loses matching `AVAILABLE_TARGET_FAMILIES`
  entries; `DEFAULT_TARGET_FAMILY` is repointed at the first kept arch if it
  referenced a dropped one. The same repoint happens for the bare
  `extra == "device"` line in METADATA and the `[device]` section in
  `requires.txt`.
- Single-arch packages are detected automatically and pass through unchanged.

To run *only* the arch trim (no version rewrite — e.g. you already have
release-versioned multi-arch wheels and just want to narrow them), use
`--skip-version-promotion`:

```bash
python build_tools/packaging/promote_packages.py \
   --input-dir=./promotion/download/<multiarch> \
   --skip-version-promotion \
   --multi-arch-targets=gfx1201,gfx1010
```

`--skip-version-promotion` is mutually exclusive with `--src-version-type` /
`--dest-version` and requires `--multi-arch-targets`.

## 3. Upload release packages

Need:

- `build_tools/packaging/upload_release_packages.py`
- IAM role:
  - for testing: write access to therock-testing-bucket
  - for production: write access to therock-release-python and therock-release-tarball
- Same folder structure as created by `download_python_packages.py`:

```
<input-dir>/
   <arch1>/
      package1.whl
      package2.whl
      rocm-*.tar.gz
      ...
   <arch2>/
      package1.whl
      ...
   tarball/  (if --include-tarballs was used)
      therock-dist-linux-<arch1>-<version>.tar.gz
      therock-dist-windows-<arch2>-<version>.tar.gz
      ...
```

```bash
# 1. Run a dry run (default - shows what would be uploaded)
python build_tools/packaging/upload_release_packages.py --input-dir ./promotion/download/ --upload-tarballs

# 2. (Optional) Test upload to therock-testing-bucket
python build_tools/packaging/upload_release_packages.py --input-dir ./promotion/download/ --upload-tarballs --execute

# 3. Upload to production release buckets
python build_tools/packaging/upload_release_packages.py --input-dir ./promotion/download/ --upload-tarballs --execute --use-release-buckets
```

### Upload options:

```bash
# Upload only Python packages (no tarballs)
python build_tools/packaging/upload_release_packages.py --input-dir ./promotion/download/ --execute --use-release-buckets

# Upload only tarballs (no Python packages)
python build_tools/packaging/upload_release_packages.py --input-dir ./promotion/download/ --no-upload-python --upload-tarballs --execute --use-release-buckets
```

### Existing files

Files already in the bucket are skipped (`[SKIP] Already exists: s3://...`) and
the rest are uploaded, so promoted packages that share a name with published ones
(e.g. `apex-1.12.0+rocm10.0.0`) are never replaced, and a failed upload can simply
be re-run. The dry run checks too, so it needs AWS read access (`s3:GetObject` and
`s3:ListBucket`). Pass `--allow-overwrite` to replace existing files; they are
then listed as `[DRY-RUN] Would overwrite: ...` in the dry run.

### Structured repo.amd.com upload

After promoting the flat local `wheels/`, `tarball/`, or `tarball-asan/`
directories, upload back to the product-owned repo.amd.com buckets:

```bash
python build_tools/packaging/upload_release_packages.py \
  --input-dir ./promotion/download/ \
  --structured \
  --repo-stream=rc \
  --upload-tarballs \
  --tarball-variant=release \
  --execute \
  --use-release-buckets
```

For ASAN tarballs:

```bash
python build_tools/packaging/upload_release_packages.py \
  --input-dir ./promotion/download/ \
  --structured \
  --repo-stream=rc \
  --upload-tarballs \
  --tarball-variant=asan \
  --execute \
  --use-release-buckets
```

## 4. Update index files for the release bucket

### Update Python package index

Need:

- `build_tools/third_party/s3_management/manage.py`
- IAM role: read and write access for therock-release-python

```bash
export S3_BUCKET_PY="therock-release-python"

# TODO
```

### Update tarball bucket index

For ROCm 7.14 and earlier, regenerate `index.html` in the release tarball bucket.
For ROCm 10.x and later, the release index is generated server-side.
