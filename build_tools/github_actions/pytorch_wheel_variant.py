#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Decide how a PyTorch wheel job treats a release build variant.

``asan``, ``asan-debug``, ``host-asan``, and ``host-asan-debug`` build torch
with AddressSanitizer. They build only the companion projects that have been
brought up under the sanitizer and skip the rest. ``release`` and an empty
value keep the normal checkouts, torchvision split, and tests. Any other
name, including ``tsan`` and ``lsan``, is rejected before the PyTorch
checkout starts.
"""

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

# Letters, digits, and . _ + - only, so the value can be written to GITHUB_ENV.
#   host-asan-debug -> accepted
#   asan debug      -> rejected
#   asan\nFOO=bar   -> rejected
_VARIANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")

# Names this wheel job builds. A typo or a sanitizer without a wheel build
# fails here, before the PyTorch checkout, instead of publishing as a release wheel.
_SUPPORTED_VARIANTS = frozenset(
    {
        "release",
        "asan",
        "asan-debug",
        "host-asan",
        "host-asan-debug",
    }
)


# Companion projects, in checkout order, with the build_prod_wheels.py flag
# that builds each one.
_COMPANION_FLAGS = {
    "torchaudio": "--build-pytorch-audio",
    "torchvision": "--build-pytorch-vision",
    "triton": "--build-triton",
    "apex": "--build-apex",
}

# Companions the asan variants build. Keep this in step with
# SanitizerSpec.companions in external-builds/pytorch/setup_pytorch_sanitizer.py,
# which rejects any other explicit companion build. A test compares the two.
_ASAN_COMPANIONS = frozenset({"torchaudio", "torchvision", "triton", "apex"})


@dataclass(frozen=True)
class TorchWheelPlan:
    """What the wheel workflow should do for one build variant."""

    companions: frozenset[str]
    build_variant_arg: str

    @property
    def split_torchvision(self) -> bool:
        return "torchvision" in self.companions

    @property
    def companion_args(self) -> str:
        """Explicit ``--build-*`` flags. A sanitizer build needs them: an unset
        flag is forced off. A normal build builds every checked-out companion."""
        if not self.build_variant_arg:
            return ""
        return " ".join(
            flag for name, flag in _COMPANION_FLAGS.items() if name in self.companions
        )

    @property
    def flash_attention_args(self) -> str:
        """Keep flash attention off in a sanitizer build that builds Triton.

        Building Triton turns flash attention on by default, which brings in
        the aotriton and CK attention backends. They have not been brought up
        under the sanitizer, so the sanitizer build leaves them off.
        """
        if self.build_variant_arg and "triton" in self.companions:
            return "--no-enable-pytorch-flash-attention"
        return ""

    @property
    def versions_args(self) -> str:
        """Arguments that keep write_pytorch_versions.py from requiring a wheel
        this variant does not build."""
        skipped = [name for name in _COMPANION_FLAGS if name not in self.companions]
        if not skipped:
            return ""
        if not self.companions:
            return "--torch-only"
        return "--skip-wheels " + " ".join(skipped)


def plan_for(variant: str) -> TorchWheelPlan:
    """Return the wheel-job plan for ``variant``.

    An empty variant is the normal release build. A value with a space or a
    newline is rejected so it cannot be written into ``GITHUB_ENV``.
    Only ``release`` and the four asan variants are accepted. ``tsan``,
    ``lsan``, and a misspelling raise ``ValueError``.
    """
    variant = variant.strip()
    if variant and _VARIANT_RE.fullmatch(variant) is None:
        raise ValueError(
            f"invalid build variant {variant!r}: "
            "use one word like host-asan-debug, with no spaces or newlines"
        )
    if not variant:
        variant = "release"
    if variant not in _SUPPORTED_VARIANTS:
        supported = ", ".join(sorted(_SUPPORTED_VARIANTS))
        raise ValueError(
            f"unsupported build variant {variant!r}: expected one of {supported}"
        )
    if "asan" in variant:
        return TorchWheelPlan(
            companions=_ASAN_COMPANIONS,
            build_variant_arg=f"--build-variant={variant}",
        )
    return TorchWheelPlan(
        companions=frozenset(_COMPANION_FLAGS),
        build_variant_arg="",
    )


def github_env_lines(plan: TorchWheelPlan) -> list[str]:
    """Environment lines later workflow steps read."""

    def flag(value: bool) -> str:
        return "true" if value else "false"

    lines = [
        f"PYTORCH_BUILD_VARIANT_ARG={plan.build_variant_arg}",
        f"PYTORCH_COMPANION_ARGS={plan.companion_args}",
        f"PYTORCH_FLASH_ATTENTION_ARGS={plan.flash_attention_args}",
        f"PYTORCH_SPLIT_TORCHVISION={flag(plan.split_torchvision)}",
        f"PYTORCH_VERSIONS_ARGS={plan.versions_args}",
    ]
    lines.extend(
        f"PYTORCH_BUILD_{name.upper()}={flag(name in plan.companions)}"
        for name in _COMPANION_FLAGS
    )
    return lines


def write_github_env(plan: TorchWheelPlan, env_file: Path) -> None:
    """Append the plan to a GitHub Actions environment file."""
    with env_file.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(github_env_lines(plan)) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-variant",
        default="release",
        help="Release build variant (release, asan, asan-debug, host-asan, host-asan-debug).",
    )
    args = parser.parse_args(argv)
    try:
        plan = plan_for(args.build_variant)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    for line in github_env_lines(plan):
        print(line)
    env_file = os.environ.get("GITHUB_ENV")
    if not env_file:
        print("GITHUB_ENV is not set", file=sys.stderr)
        return 1
    write_github_env(plan, Path(env_file))
    return 0


if __name__ == "__main__":
    sys.exit(main())
