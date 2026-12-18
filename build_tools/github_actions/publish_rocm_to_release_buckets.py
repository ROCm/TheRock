#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Publish ROCm release files from an artifacts bucket to release buckets.

These release file types are supported:

- [x] tarballs
- [x] python packages
- [x] native linux packages
- [x] amd-repo-setup packages (linux, when the build uploaded them)
- [x] native windows packages

Example with ``--run-id 12345 --platform linux --release-type dev``:

    tarballs:

    s3://therock-dev-artifacts/12345-linux/tarballs/therock-dist-linux-gfx94X-dcgpu-7.10.0.tar.gz
      -> s3://therock-repo-amd-dev-core/v5/rocm/core/tarball/therock-dist-linux-gfx94X-dcgpu-7.10.0.tar.gz

    python (kpack split enabled, multi-arch, structured):

    s3://therock-dev-artifacts/12345-linux/python/rocm-7.13.0.tar.gz
    s3://therock-dev-artifacts/12345-linux/python/rocm_sdk_core-7.13.0-py3-none-linux_x86_64.whl
    s3://therock-dev-artifacts/12345-linux/python/rocm_sdk_device_gfx1100-7.13.0-py3-none-linux_x86_64.whl
    s3://therock-dev-artifacts/12345-linux/python/rocm_sdk_libraries-7.13.0-py3-none-linux_x86_64.whl
      -> s3://therock-repo-amd-dev-core/v5/rocm/core/whl-next/rocm/rocm-7.13.0.tar.gz
      -> s3://therock-repo-amd-dev-core/v5/rocm/core/whl-next/rocm-sdk-core/rocm_sdk_core-7.13.0-py3-none-linux_x86_64.whl
      -> s3://therock-repo-amd-dev-core/v5/rocm/core/whl-next/rocm-sdk-device-gfx1100/rocm_sdk_device_gfx1100-7.13.0-py3-none-linux_x86_64.whl
      -> s3://therock-repo-amd-dev-core/v5/rocm/core/whl-next/rocm-sdk-libraries/rocm_sdk_libraries-7.13.0-py3-none-linux_x86_64.whl

    native linux packages (dev/nightly):

    s3://therock-dev-artifacts/12345-linux/packages/deb/
      -> s3://therock-repo-amd-dev-core/v5/rocm/core/packages/deb/20250101-12345/
    s3://therock-dev-artifacts/12345-linux/packages/rpm/
      -> s3://therock-repo-amd-dev-core/v5/rocm/core/packages/rpm/20250101-12345/

    native linux packages (prerelease):

    s3://therock-prerelease-artifacts/12345-linux/packages/deb/
      -> s3://therock-repo-amd-rc-core/v5/rocm/core/packages/deb/
    s3://therock-prerelease-artifacts/12345-linux/packages/rpm/
      -> s3://therock-repo-amd-rc-core/v5/rocm/core/packages/rpm/

    amd-repo-setup packages (dev, nightly, prerelease), under the builder's file names:

    s3://therock-nightly-artifacts/12345-linux/amd-repo-setup/ubuntu2404/amd-repo-setup_10.1.0~20261105-12345~ubuntu2404_all.deb
      -> s3://therock-repo-amd-nightly-core/v5/amd-repo-setup/ubuntu2404/amd-repo-setup_10.1.0~20261105-12345~ubuntu2404_all.deb
    s3://therock-prerelease-artifacts/12345-linux/amd-repo-setup/rhel10/amd-repo-setup-10.1.0~rc3-1.rc.el10.noarch.rpm
      -> s3://therock-repo-amd-rc-core/v5/amd-repo-setup/rhel10/amd-repo-setup-10.1.0~rc3-1.rc.el10.noarch.rpm

    native windows packages (dev/nightly), with ``--platform windows``:

    s3://therock-dev-artifacts/12345-windows/packages/msi/
      -> s3://therock-repo-amd-dev-core/v5/rocm/core/windows-installers/win11/20250101-12345/

ASAN build variant:

    For ASAN builds (--build-variant asan), amd-repo-setup packages are skipped
    and all other artifacts are published to separate ASAN-specific paths
    (python packages only with --structured):

    s3://therock-dev-artifacts/12345-linux/tarballs/
      -> s3://therock-repo-amd-dev-core/v5/rocm/core/tarball-asan/

    s3://therock-dev-artifacts/12345-linux/python/rocm_sdk_core-7.13.0-py3-none-linux_x86_64.whl
      -> s3://therock-repo-amd-dev-core/v5/rocm/core/whl-next-asan/rocm-sdk-core/rocm_sdk_core-7.13.0-py3-none-linux_x86_64.whl

    s3://therock-dev-artifacts/12345-linux/packages/deb/
      -> s3://therock-repo-amd-dev-core/v5/rocm/core/packages-asan/deb/20250101-12345/
    s3://therock-dev-artifacts/12345-linux/packages/rpm/
      -> s3://therock-repo-amd-dev-core/v5/rocm/core/packages-asan/rpm/20250101-12345/

Test usage:
    python build_tools/github_actions/publish_rocm_to_release_buckets.py \\
        --run-id 12345 --platform linux --release-type dev --dry-run
"""

import argparse
import datetime
import logging
import os
import platform as platform_module
import sys
from pathlib import Path

_BUILD_TOOLS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BUILD_TOOLS_DIR))

from _therock_utils.s3_buckets import (
    get_product_release_bucket_config,
    get_release_bucket_config,
)
from _therock_utils.storage_backend import StorageBackend, create_storage_backend
from _therock_utils.storage_location import StorageLocation
from _therock_utils.python_package_paths import plan_key_copies
from _therock_utils.python_package_publishing import (
    BUILD_VARIANTS,
    DEFAULT_INDEX_TYPE,
    INDEX_TYPES,
    build_variant_index_suffix,
    get_python_index,
)
from _therock_utils.workflow_outputs import WorkflowOutputRoot

logger = logging.getLogger(__name__)


def _is_asan_variant(build_variant: str) -> bool:
    """True if build_variant is any ASAN-family variant: "asan", "host-asan",
    "asan-debug" (RelWithDebInfo + line-number debug info, see
    amdgpu_family_matrix.py's all_build_variants), or "host-asan-debug".
    Uses the same rule as the python index (build_variant_index_suffix).
    """
    return build_variant_index_suffix(build_variant) == "asan"


def publish_tarballs(
    artifacts_root: WorkflowOutputRoot,
    release_type: str,
    backend: StorageBackend,
    build_variant: str = "release",
) -> int:
    """Copy tarballs from the artifacts bucket to the release tarball bucket.

    Example:
        s3://therock-dev-artifacts/12345-linux/tarballs/
          -> s3://therock-repo-amd-dev-core/v5/rocm/core/tarball/

    ASAN example:
        s3://therock-dev-artifacts/12345-linux/tarballs/
          -> s3://therock-repo-amd-dev-core/v5/rocm/core/tarball-asan/

    Returns:
        Number of tarballs copied.
    """
    source = artifacts_root.tarballs()
    dest_bucket = get_product_release_bucket_config(release_type, "core")
    dest_path = (
        "v5/rocm/core/tarball-asan"
        if _is_asan_variant(build_variant)
        else "v5/rocm/core/tarball"
    )
    if artifacts_root.platform == "windows" and release_type == "prerelease":
        # Keep unsigned tarballs out of the public index until signing is complete.
        dest_path += "/unsigned"
    dest = StorageLocation(dest_bucket.name, dest_path)

    logger.info("Tarballs: %s -> %s", source.s3_uri, dest.s3_uri)
    count = backend.copy_directory(source, dest, include=["*.tar.gz"])
    logger.info("Copied %d tarballs", count)
    if count == 0:
        raise FileNotFoundError(f"No tarballs found at {source.s3_uri}")


def publish_python_packages(
    artifacts_root: WorkflowOutputRoot,
    release_type: str,
    backend: StorageBackend,
    structured: bool = False,
    index: str = "whl-next",
) -> None:
    """Copy python packages from the artifacts bucket to the release python bucket.

    By default, packages are published directly to v4/whl, without a staging
    index:

        s3://therock-dev-artifacts/12345-linux/python/*.whl
          -> s3://therock-dev-python/v4/whl/*.whl

    With ``structured``, packages are copied into product-local directories:

        s3://therock-dev-artifacts/12345-linux/python/rocm_sdk_core-...whl
          -> s3://therock-repo-amd-dev-core/v5/rocm/core/<index>/rocm-sdk-core/rocm_sdk_core-...whl
    """
    source = artifacts_root.python_packages()
    if structured:
        dest_bucket = get_product_release_bucket_config(release_type, "core")
        _publish_python_packages_structured(
            source=source,
            dest_bucket=dest_bucket.name,
            backend=backend,
            index=index,
        )
        return

    dest_bucket = get_release_bucket_config(release_type, "python")

    dest = StorageLocation(dest_bucket.name, "v4/whl")
    logger.info("Python packages: %s -> %s", source.s3_uri, dest.s3_uri)
    count = backend.copy_directory(source, dest, include=["*.whl", "*.tar.gz"])
    logger.info("Copied %d python package files", count)
    if count == 0:
        raise FileNotFoundError(f"No python packages found at {source.s3_uri}")


def _publish_python_packages_structured(
    source: StorageLocation,
    dest_bucket: str,
    backend: StorageBackend,
    index: str,
) -> None:
    """Copy python packages into product-local package directories.

    Lists the flat source prefix, then copies each accepted artifact into
    ``v5/rocm/core/<index>/<normalized-package>/<filename>`` so the structured
    index generator can discover per-package directories.
    """
    source_objects = backend.list_files(source, include=["*.whl", "*.tar.gz", "*.zip"])
    plans = plan_key_copies(
        source_keys=[obj.relative_path for obj in source_objects],
        source_bucket=source.bucket,
        dest_bucket=dest_bucket,
        product="core",
        index=index,
    )
    if not plans:
        raise FileNotFoundError(f"No python packages found at {source.s3_uri}")

    for plan in plans:
        logger.info("Python package: %s -> %s", plan.source.s3_uri, plan.dest.s3_uri)
        backend.copy_file(plan.source, plan.dest)
    logger.info("Copied %d python package files (structured)", len(plans))


def _build_date(value: str) -> str:
    """argparse type for `--build-date`: `YYYYMMDD`, or empty for today."""
    if not value:
        return datetime.date.today().strftime("%Y%m%d")
    try:
        if len(value) != 8 or not (value.isascii() and value.isdigit()):
            raise ValueError
        datetime.datetime.strptime(value, "%Y%m%d")
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be YYYYMMDD, got {value!r}") from None
    return value


def publish_native_linux_packages(
    artifacts_root: WorkflowOutputRoot,
    release_type: str,
    backend: StorageBackend,
    build_variant: str = "release",
    build_date: str | None = None,
) -> None:
    """Copy native Linux packages from the artifacts bucket to the release packages bucket.

    The source packages were uploaded by upload_package_repo.py (called from
    multi_arch_build_native_linux_packages.yml) and already include repodata
    (Packages/Release files for deb, repodata/ for rpm).

    The dated folder uses `build_date`, the run's build date (the nightly
    amd-repo-setup package names the same folder), or today if none is given.

    dev/nightly example:
        s3://therock-dev-artifacts/12345-linux/packages/deb/
          -> s3://therock-repo-amd-dev-core/v5/rocm/core/packages/deb/20250101-12345/
        s3://therock-dev-artifacts/12345-linux/packages/rpm/
          -> s3://therock-repo-amd-dev-core/v5/rocm/core/packages/rpm/20250101-12345/

    prerelease example:
        s3://therock-prerelease-artifacts/12345-linux/packages/deb/
          -> s3://therock-repo-amd-rc-core/v5/rocm/core/packages/deb/
        s3://therock-prerelease-artifacts/12345-linux/packages/rpm/
          -> s3://therock-repo-amd-rc-core/v5/rocm/core/packages/rpm/

    asan example:
        s3://therock-dev-artifacts/12345-linux/packages/deb/
          -> s3://therock-repo-amd-dev-core/v5/rocm/core/packages-asan/deb/20250101-12345/
        s3://therock-dev-artifacts/12345-linux/packages/rpm/
          -> s3://therock-repo-amd-dev-core/v5/rocm/core/packages-asan/rpm/20250101-12345/

    Note (prerelease): This is a plain copy — the repodata already present in the
    packages bucket is overwritten with the repodata from this run. If multiple
    prerelease runs upload packages to the same fixed prefix, earlier packages
    will no longer be referenced by the repodata.
    TODO: Implement a proper repodata merge for the prerelease case, similar to
    the merge logic in upload_package_repo.py (regenerate_repo_metadata_from_s3).
    """
    dest_bucket = get_product_release_bucket_config(release_type, "core")
    today = build_date or datetime.date.today().strftime("%Y%m%d")
    is_asan = _is_asan_variant(build_variant)

    for pkg_type in ["deb", "rpm"]:
        source = artifacts_root.native_linux_packages(pkg_type)

        base_path = "v5/rocm/core/packages-asan" if is_asan else "v5/rocm/core/packages"

        if release_type == "prerelease":
            dest_prefix = f"{base_path}/{pkg_type}"
        else:
            dest_prefix = f"{base_path}/{pkg_type}/{today}-{artifacts_root.run_id}"

        dest = StorageLocation(dest_bucket.name, dest_prefix)
        logger.info(
            "Native %s packages: %s -> %s", pkg_type, source.s3_uri, dest.s3_uri
        )
        count = backend.copy_directory(source, dest)
        logger.info("Copied %d files for %s packages", count, pkg_type)
        if count == 0:
            raise FileNotFoundError(f"No {pkg_type} packages found at {source.s3_uri}")


def publish_repo_setup_packages(
    artifacts_root: WorkflowOutputRoot,
    release_type: str,
    backend: StorageBackend,
    overwrite: bool = False,
    build_date: str | None = None,
) -> None:
    """Copy the amd-repo-setup packages from the artifacts bucket to the release bucket.

    Files already published are left in place unless `overwrite` is set (for
    re-publishing a corrected package by hand). Not every build uploads
    packages, so finding none is only an error when the release workflow says
    this run built them (`REPO_SETUP_PACKAGES_EXPECTED=true`). It's an
    environment variable, not an option, so an older publish script, which
    doesn't know it, still runs.

    Only the packages are copied. The artifacts bucket also has an index.html
    in each folder, which lists only this run's packages.

    Outside prerelease, each package points at the run's dated folder, so only
    packages built on `build_date` (today if none is given) are copied. A rerun
    of all jobs on a later day leaves the earlier attempt's packages in the
    upload folder, and their folder is never published, so they're skipped.
    """
    source = artifacts_root.repo_setup_packages()
    dest_bucket = get_product_release_bucket_config(release_type, "core")
    dest = StorageLocation(dest_bucket.name, "v5/amd-repo-setup")
    logger.info("amd-repo-setup packages: %s -> %s", source.s3_uri, dest.s3_uri)
    include = ["*.deb", "*.rpm"]
    if release_type != "prerelease":
        date = build_date or datetime.date.today().strftime("%Y%m%d")
        # The date follows the "~" in the version: `~<date>-` (nightly),
        # `~dev<date>-` (dev deb) or `~<date>g<sha>-` (dev rpm).
        include = [f"*~{date}*.deb", f"*~dev{date}*.deb", f"*~{date}*.rpm"]
        logger.info("Publishing only amd-repo-setup packages built on %s", date)
    # Check the source, not the copy count: a rerun copies 0 because its
    # packages are already published.
    if os.environ.get("REPO_SETUP_PACKAGES_EXPECTED") == "true":
        if not backend.list_files(source, include=include):
            raise FileNotFoundError(
                f"This run built amd-repo-setup packages, but none are in {source.s3_uri}"
            )
    if overwrite:
        logger.warning("Replacing any amd-repo-setup packages already published")
    count = backend.copy_directory(
        source, dest, include=include, skip_existing=not overwrite
    )
    logger.info("Copied %d amd-repo-setup packages", count)


def publish_native_windows_packages(
    artifacts_root: WorkflowOutputRoot,
    release_type: str,
    backend: StorageBackend,
) -> None:
    """Copy native Windows MSI packages from the artifacts bucket to the release bucket.

    The source MSIs were uploaded by upload_package_repo.py (called from
    multi_arch_build_native_windows_packages.yml) as loose .msi files.

    The destination follows RFC0012: Windows installer artifacts live under
    ``core/windows-installers/<os>/`` with one subfolder per supported Windows
    OS version. The current MSI targets Windows 11, so it is published under
    ``windows-installers/win11/``.

    dev/nightly example:
        s3://therock-dev-artifacts/12345-windows/packages/msi/
          -> s3://therock-repo-amd-dev-core/v5/rocm/core/windows-installers/win11/20250101-12345/

    prerelease example:
        s3://therock-prerelease-artifacts/12345-windows/packages/msi/
          -> s3://therock-repo-amd-rc-core/v5/rocm/core/windows-installers/win11/
    """
    dest_bucket = get_product_release_bucket_config(release_type, "core")
    today = datetime.date.today().strftime("%Y%m%d")

    source = artifacts_root.native_windows_packages("msi")

    base_path = "v5/rocm/core/windows-installers/win11"
    if release_type == "prerelease":
        dest_prefix = base_path
    else:
        dest_prefix = f"{base_path}/{today}-{artifacts_root.run_id}"

    dest = StorageLocation(dest_bucket.name, dest_prefix)
    logger.info("Native msi packages: %s -> %s", source.s3_uri, dest.s3_uri)
    count = backend.copy_directory(source, dest, include=["*.msi"])
    logger.info("Copied %d MSI packages", count)
    if count == 0:
        raise FileNotFoundError(f"No msi packages found at {source.s3_uri}")


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        description="Publish ROCm release files to release buckets"
    )
    parser.add_argument("--run-id", required=True, help="Source workflow run ID")
    parser.add_argument(
        "--platform",
        default=platform_module.system().lower(),
        choices=["linux", "windows"],
        help="Platform (default: current system)",
    )
    parser.add_argument(
        "--release-type",
        required=True,
        choices=["dev", "dev-bkc", "nightly", "nightly-bkc", "prerelease"],
        help="Release type (determines source and destination buckets)",
    )
    parser.add_argument(
        "--structured",
        action="store_true",
        help="Publish python packages into product-local package directories "
        "(v5/rocm/core/<index>/<package>/) instead of the flat v4/whl prefix.",
    )
    parser.add_argument(
        "--index-type",
        default=DEFAULT_INDEX_TYPE,
        choices=INDEX_TYPES,
        help=f"Python index type for structured publishing (default: "
        f"{DEFAULT_INDEX_TYPE}). Combined with --build-variant to select the "
        "v5/rocm/core/<index>/ path segment, e.g. whl-next or whl-next-asan.",
    )
    parser.add_argument(
        "--skip-native-packages",
        action="store_true",
        help="Skip publishing native Linux packages (deb/rpm and "
        "amd-repo-setup packages)",
    )
    parser.add_argument(
        "--overwrite-repo-setup-packages",
        action="store_true",
        help="Replace amd-repo-setup packages that are already published. For "
        "re-publishing a corrected package by hand; by default a published "
        "package is never replaced",
    )
    parser.add_argument(
        "--build-date",
        type=_build_date,
        default="",
        help="Build date (YYYYMMDD) of the dated package folders, shared with the "
        "rest of the run; empty means today",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print plan without copying"
    )
    parser.add_argument(
        "--build-variant",
        default="release",
        choices=BUILD_VARIANTS,
        help="Build variant (default: release). ASAN builds publish python packages "
        "to the whl-next-asan index and native packages to separate paths. "
        "The '-debug' variants "
        "(RelWithDebInfo + line-number debug info) publish to the same paths "
        "as their non-debug counterpart.",
    )
    args = parser.parse_args(argv)
    # Resolve the python index before publishing anything, so an unsupported
    # combination (e.g. a build variant without release paths yet, such as
    # tsan) fails without copying anything.
    try:
        python_index = get_python_index(
            args.index_type, build_variant_index_suffix(args.build_variant)
        )
    except ValueError as e:
        parser.error(str(e))

    artifacts_root = WorkflowOutputRoot.from_workflow_run(
        run_id=args.run_id, platform=args.platform, release_type=args.release_type
    )
    backend = create_storage_backend(dry_run=args.dry_run)
    is_asan = _is_asan_variant(args.build_variant)

    publish_tarballs(artifacts_root, args.release_type, backend, args.build_variant)
    # ASAN python packages require --structured for proper variant isolation
    # (whl-next-asan index). In legacy mode, skip to avoid mixing with standard wheels.
    if is_asan and not args.structured:
        logger.info(
            "Skipping python packages for ASAN build (use --structured for ASAN wheels)"
        )
    else:
        publish_python_packages(
            artifacts_root,
            args.release_type,
            backend,
            structured=args.structured,
            index=python_index,
        )
    if artifacts_root.platform == "linux" and not args.skip_native_packages:
        publish_native_linux_packages(
            artifacts_root,
            args.release_type,
            backend,
            args.build_variant,
            build_date=args.build_date,
        )
        # After the package repositories, which the amd-repo-setup package
        # configures. ASAN builds don't build the package, and their packages
        # go to packages-asan/, which it doesn't configure.
        if not is_asan:
            publish_repo_setup_packages(
                artifacts_root,
                args.release_type,
                backend,
                overwrite=args.overwrite_repo_setup_packages,
                build_date=args.build_date,
            )
        else:
            logger.info("Skipping amd-repo-setup packages for ASAN build variant")
    if artifacts_root.platform == "windows" and not args.skip_native_packages:
        publish_native_windows_packages(artifacts_root, args.release_type, backend)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(sys.argv[1:])
