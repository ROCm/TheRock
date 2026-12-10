# Manual Git maintenance

Use [automated submodule maintenance](automated_submodule_maintenance.md) for
regular updates to the supported submodules on `main` and for release updates
after upstream cherry-picks have merged. This page covers manual pin and branch
changes, third-party mirrors, and adding submodules.

TheRock currently carries no `amd-mainline` submodule patches. Third-party
compatibility patches remain under `patches/third-party/`. See
[patch policy and recovery](../../patches/README.md) if a checkout carries
submodule patches; keep the recorded pin at the upstream commit before patches.

## Updating a submodule pin

Use a manual update when you need a specific upstream commit or a submodule
outside the bump workflow's selection. Run these commands from TheRock's root
on your working branch. Save local work in TheRock and its submodules first:
[`fetch_sources.py`](../../build_tools/fetch_sources.py) checks out recorded
pins and can replace local submodule checkouts.

For example, to update systems to the latest `develop` commit:

```bash
git submodule update --init rocm-systems
git -C rocm-systems fetch origin develop
git -C rocm-systems checkout --detach FETCH_HEAD
git diff --submodule=log -- rocm-systems
git add rocm-systems
```

For a specific commit, fetch its SHA instead of `develop`, then check out
`FETCH_HEAD` as above. Inspect the upstream comparison before staging the pin.

Stage the pin before validating source fetching so that `fetch_sources.py`
uses the intended submodule commit:

```bash
python build_tools/fetch_sources.py
git diff --cached --submodule=log -- rocm-systems
```

Commit the pin and open a pull request with the upstream comparison and the
reason for the update. Check the relevant build and test results before merging.

For broader manual updates,
[`bump_submodules.py`](../../build_tools/bump_submodules.py) wraps remote
fetching, pin commits, and source-fetch validation. Run it with `--help` for
component selection and optional branch creation and pushing.

## Switching a submodule branch

The branch entry in [`.gitmodules`](../../.gitmodules) controls remote updates
using `git submodule update --remote`, including through
`fetch_sources.py --remote`. Normal source fetching uses the recorded pin.

For example, to switch systems from `develop` to an existing release branch:

```bash
git config --file .gitmodules submodule.rocm-systems.branch release/therock-10.2
git submodule update --init rocm-systems
git -C rocm-systems fetch origin release/therock-10.2
git -C rocm-systems checkout --detach FETCH_HEAD
git add .gitmodules rocm-systems
python build_tools/fetch_sources.py
git diff --cached --submodule=log -- .gitmodules rocm-systems
```

Commit both the branch configuration and the pin, then validate the resulting
pull request in CI. The automated bump workflow chooses its own upstream
branches; see its [branch selection rules](automated_submodule_maintenance.md#scheduled-updates-on-main)
when changing which branch automated updates follow.

## Updating a third-party mirror

Projects in [`third-party/`](../../third-party/) use sources mirrored to AWS.
This serves several purposes:

- **Supply chain integrity**: pinned, checksummed copies prevent sources
  from changing outside of our control.
- **Network performance**: dependencies are served over the same network
  optimized for build machine access, so we're not at the mercy of third party
  web servers.
- **Hermetic builds**: by using a shared code path for all source fetching, we
  can configure the build system to support zero-network-access source builds.

Source fetches are declared like so:

```cmake
therock_subproject_fetch(therock-msgpack-cxx-sources
  CMAKE_PROJECT
  # Originally mirrored from: https://github.com/msgpack/msgpack-c/releases/download/cpp-7.0.0/msgpack-cxx-7.0.0.tar.gz
  URL https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/msgpack-cxx-7.0.0.tar.gz
  URL_HASH SHA256=7504b7af7e7b9002ce529d4f941e1b7fb1fb435768780ce7da4abaac79bb156f
)
```

To update one of these dependencies:

1. Find the version you want to update to, e.g. by choosing the latest release
   from a page like https://github.com/msgpack/msgpack-c/releases

1. Download the source archive, either uploaded as an asset to the release (like
   `https://github.com/msgpack/msgpack-c/releases/download/cpp-7.0.0/msgpack-cxx-7.0.0.tar.gz`)
   or generated from the repository at a tagged commit (like
   `https://github.com/Dobiasd/frugally-deep/archive/refs/tags/v0.15.31.tar.gz`).

1. Compute the SHA256 checksum of the file.

   - On Linux, you can run `sha256sum [NAME NAME]`
   - On Windows, you can run `Get-FileHash [FILE NAME]` from powershell

1. Sign in to AWS and upload the file to
   https://us-east-2.console.aws.amazon.com/s3/buckets/rocm-third-party-deps

1. Update the comment, URL, and URL_HASH in the CMakeLists.txt file

1. Test the build and make any necessary changes to CMake project configuration

## Adding a new submodule

Submodules are tracked in [`.gitmodules`](../../.gitmodules) and are managed by
[`fetch_sources.py`](../../build_tools/fetch_sources.py). See
https://git-scm.com/docs/git-submodule for general instructions.

First check whether the component already belongs to `rocm-systems` or
`rocm-libraries`. Changes inside those repositories are picked up through their
existing submodule pins.

To add a separate repository:

1. Add the submodule using git, replacing the example name, branch, repository,
   and path below:

   ```bash
   git submodule add \
      --name example \
      -b main \
      https://github.com/OWNER/REPO.git \
      path/to/example
   ```

   Inspect the staged pin and `.gitmodules` entry.

1. Add the submodule name to the appropriate source set in
   [`BUILD_TOPOLOGY.toml`](../../BUILD_TOPOLOGY.toml) so stage-based source
   fetching includes it. Update the corresponding default project list in
   `fetch_sources.py` if it also needs to be fetched through the legacy include
   flags. Account for platform-specific restrictions in the source selection.

1. Run source fetching for a stage that uses that source set:

   ```bash
   python build_tools/fetch_sources.py --stage STAGE
   ```

   Replace `STAGE` with the build stage name. Verify that the logs include the
   new submodule and that its source directory is populated.

> [!TIP]
> Now that the source directory is populated, see
> [TheRock Build System Manual: Adding Sub-Projects](./build_system.md#adding-sub-projects)
> to use it from the CMake build system.

<!-- Updated with Codex -->
