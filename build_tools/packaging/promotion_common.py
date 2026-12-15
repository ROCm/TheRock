# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Small helpers shared by promote_tarballs_s3.py and promote_wheels.py, so neither depends on the other."""

import argparse
import enum
import fnmatch
import sys
from collections.abc import Iterable
from datetime import datetime, timezone

from packaging.version import InvalidVersion, Version

FIRST_SUPPORTED_ROCM_MAJOR = 10
BYTES_PER_MIB = 1024**2
BYTES_PER_GIB = 1024**3


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def is_selected(
    filename: str, include_globs: Iterable[str], exclude_globs: Iterable[str]
) -> bool:
    """True if filename matches an include glob (or there are none) and no exclude glob."""
    include = list(include_globs)
    if include and not any(fnmatch.fnmatchcase(filename, glob) for glob in include):
        return False
    return not any(fnmatch.fnmatchcase(filename, glob) for glob in exclude_globs)


def parse_source_version(version: str) -> str:
    """Returns the promoted version, e.g. 10.2.0rc2 -> 10.2.0."""
    try:
        parsed = Version(version)
    except InvalidVersion as exc:
        raise ValueError(f"Invalid version {version!r}: {exc}") from exc
    is_plain_rc = (
        parsed.pre is not None
        and parsed.pre[0] == "rc"
        and not (parsed.local or parsed.dev is not None or parsed.post is not None)
    )
    if not is_plain_rc:
        raise ValueError(f"{version!r} must be exactly X.Y.ZrcN, e.g. 10.2.0rc2")
    if parsed.major < FIRST_SUPPORTED_ROCM_MAJOR:
        raise ValueError(
            f"{version!r} is not supported; "
            f"only {FIRST_SUPPORTED_ROCM_MAJOR}.x and later"
        )
    return parsed.base_version


def json_value(value):
    """JSON encoder fallback for datetimes and enums in the report."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, enum.Enum):
        return value.value
    raise TypeError(f"Cannot serialize {type(value).__name__}")


class UsageParser(argparse.ArgumentParser):
    def error(self, message):
        # Exit 1 (not argparse's 2), since 2 means "some objects failed".
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def caller_name(session) -> str:
    """Role or user name only, never the full ARN."""
    arn = session.client("sts").get_caller_identity()["Arn"]
    resource = arn.split(":", 5)[-1]
    return "/".join(resource.split("/")[1:]) or resource
