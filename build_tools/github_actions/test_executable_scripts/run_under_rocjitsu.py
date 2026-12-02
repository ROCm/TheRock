#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run a component's test script on a GPU emulated by rocjitsu.

rj test jobs (platform "rocjitsu" in fetch_test_configurations.py) wrap each
component's test script with this. The rocjitsu launcher, in daemon mode, makes
the script and every process it starts (ctest, test executables) see one
emulated GPU, as configured by a file in share/rocjitsu/configs.

Emulated device memory lives in host RAM, and a test process does not give it
back until it exits. With --batches N, the job's shard runs as N consecutive
sub-shards, each with a fresh emulator and test process: shard k of T becomes
sub-shards k, k+T, ..., k+(N-1)T of N*T, passed to the script through
SHARD_INDEX and TOTAL_SHARDS. Every batch runs; the exit status is nonzero if
any batch failed.

Tests take many times longer on the emulator than on a GPU. --timeout-multiplier
is exported as ROCM_TEST_TIMEOUT_MULTIPLIER, which test runners and tests use to
stretch their timeouts by that factor.

Environment: THEROCK_BIN_DIR (default build/bin), OUTPUT_ARTIFACTS_DIR (default
build), SHARD_INDEX and TOTAL_SHARDS (1-based, default 1).

Example:
    python run_under_rocjitsu.py --config gfx1250_mi455x.json --batches 40 \\
        --timeout-multiplier 20 \\
        --script "python build_tools/github_actions/test_executable_scripts/test_runner.py"
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def sub_shards(
    shard_index: int, total_shards: int, batches: int
) -> list[tuple[int, int]]:
    """The (SHARD_INDEX, TOTAL_SHARDS) pair of each batch of a 1-based shard."""
    return [
        (shard_index + total_shards * batch, total_shards * batches)
        for batch in range(batches)
    ]


def emulator_env(base: dict[str, str], timeout_multiplier: int = 1) -> dict[str, str]:
    """The environment for a process that runs on the emulated GPU.

    HSA_ENABLE_DXG_DETECTION=0 keeps the runtime off the WSL /dev/dxg path,
    which would bypass the emulator's /dev/kfd interposer. HSA_HOTSWAP_ENABLE is
    removed so the HSA hotswap tool never rewrites code objects: rj tests run
    them as built.
    """
    env = dict(base)
    env.pop("HSA_HOTSWAP_ENABLE", None)
    env["HSA_ENABLE_DXG_DETECTION"] = "0"
    env["ROCM_TEST_TIMEOUT_MULTIPLIER"] = str(timeout_multiplier)
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a test script on a GPU emulated by rocjitsu."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="rocjitsu config: a file name in share/rocjitsu/configs, or a path",
    )
    parser.add_argument(
        "--batches",
        type=int,
        default=1,
        help="Run the shard as this many consecutive sub-shards (default: 1)",
    )
    parser.add_argument(
        "--timeout-multiplier",
        type=int,
        default=1,
        help="Export as ROCM_TEST_TIMEOUT_MULTIPLIER, the factor tests stretch "
        "their timeouts by (default: 1)",
    )
    parser.add_argument(
        "--script",
        required=True,
        help="Shell program to run (with bash -c) on the emulated GPU",
    )
    args = parser.parse_args(argv)
    if args.batches < 1:
        parser.error("--batches must be at least 1")
    if args.timeout_multiplier < 1:
        parser.error("--timeout-multiplier must be at least 1")

    bin_dir = Path(os.environ.get("THEROCK_BIN_DIR", "build/bin"))
    artifacts_dir = Path(os.environ.get("OUTPUT_ARTIFACTS_DIR", "build"))
    config = Path(args.config)
    if not config.is_absolute():
        config = artifacts_dir / "share" / "rocjitsu" / "configs" / config
    launcher = bin_dir / "rocjitsu"
    for path in (launcher, config):
        if not path.exists():
            print(f"error: {path} not found", file=sys.stderr)
            return 1

    shard_index = int(os.environ.get("SHARD_INDEX") or 1)
    total_shards = int(os.environ.get("TOTAL_SHARDS") or 1)
    command = [
        str(launcher),
        "--daemon",
        "--config",
        str(config),
        "--",
        "bash",
        "-c",
        args.script,
    ]

    failed = []
    batches = sub_shards(shard_index, total_shards, args.batches)
    for number, (index, total) in enumerate(batches, start=1):
        env = emulator_env(dict(os.environ), args.timeout_multiplier)
        env["SHARD_INDEX"] = str(index)
        env["TOTAL_SHARDS"] = str(total)
        print(
            f"::group::rj batch {number}/{len(batches)}: shard {index} of {total}",
            flush=True,
        )
        returncode = subprocess.run(command, env=env).returncode
        print("::endgroup::", flush=True)
        if returncode != 0:
            print(
                f"error: rj batch {number} (shard {index} of {total}) "
                f"exited with {returncode}",
                file=sys.stderr,
                flush=True,
            )
            failed.append(number)

    if failed:
        print(
            f"error: {len(failed)} of {len(batches)} rj batches failed: {failed}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
