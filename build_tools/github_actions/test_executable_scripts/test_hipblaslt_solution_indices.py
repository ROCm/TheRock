# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Runs one GEMM for every solution index of the built hipBLASLt library under
# rocjitsu, the CPU GPU emulator, with its race detector. hipblaslt-test builds
# and checks each case from the solution's own record; hipBLASLt's driver
# (share/hipblaslt/rocjitsu/run_solution_indices.py) emulates the devices the
# target's library needs, runs batches of consecutive indices in fresh
# processes and records an outcome for every index, surviving crashes and
# hangs. Each shard takes every TOTAL_SHARDS-th index.

import json
import logging
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

# The rocKE FP6 kernels and two FP4 kernels accept only fixed sizes of up to
# 4096 x 4096 x 131584, which take up to 35 minutes each to emulate. Every
# other case needs at most 2^30 multiply-adds.
MAX_MULTIPLY_ADDS = 2**31


def resolve_target(raw_targets: str) -> str:
    """Return the single gfx target from AMDGPU_TARGETS."""
    parts = [part.strip() for part in raw_targets.split(",")]
    if len(parts) != 1 or not parts[0]:
        raise ValueError(
            f"Expected one gfx target in AMDGPU_TARGETS, got {raw_targets!r}"
        )
    return parts[0]


def worker_count() -> int:
    """Return one emulator worker per two CPUs available to this process."""
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    cpus = len(sched_getaffinity(0)) if sched_getaffinity else (os.cpu_count() or 1)
    return max(1, cpus // 2)


def build_command(
    *,
    bin_dir: Path,
    target: str,
    shard_index: int,
    total_shards: int,
    workers: int,
) -> tuple[list[str], Path]:
    """Build the solution-index driver command and output directory."""
    prefix = bin_dir.parent
    out = (
        prefix
        / "solution-index-results"
        / f"{target}-shard{shard_index + 1}of{total_shards}"
    )
    cmd = [
        sys.executable,
        str(prefix / "share" / "hipblaslt" / "rocjitsu" / "run_solution_indices.py"),
        "--rocjitsu",
        str(bin_dir / "rocjitsu"),
        "--client",
        str(bin_dir / "hipblaslt-test"),
        "--library",
        str(prefix / "lib" / "hipblaslt" / "library" / target),
        "--target",
        target,
        "--shard",
        f"{shard_index}/{total_shards}",
        "--workers",
        str(workers),
        "--max-multiply-adds",
        str(MAX_MULTIPLY_ADDS),
        "--out",
        str(out),
    ]
    return cmd, out


def main(env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    logging.basicConfig(level=logging.INFO)

    raw_bin_dir = env.get("THEROCK_BIN_DIR", "").strip()
    if not raw_bin_dir:
        raise ValueError("THEROCK_BIN_DIR must be set")
    bin_dir = Path(raw_bin_dir).resolve()
    shard_index = int(env.get("SHARD_INDEX", "1")) - 1
    total_shards = int(env.get("TOTAL_SHARDS", "1"))
    if total_shards < 1 or not 0 <= shard_index < total_shards:
        raise ValueError(
            f"Invalid shard {shard_index + 1}/{total_shards} "
            f"(expected 1 <= SHARD_INDEX <= TOTAL_SHARDS)"
        )
    # The job sweeps the library of the single gfx target its family tests.
    target = resolve_target(env.get("AMDGPU_TARGETS", ""))
    cmd, out = build_command(
        bin_dir=bin_dir,
        target=target,
        shard_index=shard_index,
        total_shards=total_shards,
        workers=worker_count(),
    )
    logging.info(f"++ Exec [{bin_dir}]$ {shlex.join(cmd)}")
    result = subprocess.run(cmd, cwd=bin_dir)

    # Name every index that did not pass in the job log; results.json keeps the
    # full failure text.
    report = out / "results.json"
    if report.exists():
        results = json.loads(report.read_text())
        for index in sorted(results, key=int):
            outcome = results[index]
            if outcome["outcome"] != "PASSED":
                logging.info(
                    f"index {index} {outcome['outcome']} "
                    f"({outcome.get('reason', '')}): {outcome.get('kernel', '')}"
                )
    else:
        logging.warning(f"No results report found at {report}")
    return result.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
