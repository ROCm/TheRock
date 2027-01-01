# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Custom SDK binding packages; independent of the native SDK wheel group."""

from packaging.utils import canonicalize_name

BINDING_IMPORT_PACKAGES = {"rocm-origami": "origami"}


def binding_import_package(name: str) -> str | None:
    return BINDING_IMPORT_PACKAGES.get(canonicalize_name(name))
