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
from pathlib import Path

logging.basicConfig(level=logging.INFO)

THEROCK_BIN_DIR = Path(os.environ["THEROCK_BIN_DIR"]).resolve()
PREFIX = THEROCK_BIN_DIR.parent
SHARD_INDEX = int(os.getenv("SHARD_INDEX", "1")) - 1
TOTAL_SHARDS = int(os.getenv("TOTAL_SHARDS", "1"))

# Each emulator process keeps about two cores busy.
WORKERS = max(1, len(os.sched_getaffinity(0)) // 2)

# The rocKE FP6 kernels and two FP4 kernels accept only fixed sizes of up to
# 4096 x 4096 x 131584, which take up to 35 minutes each to emulate. Every
# other case needs at most 2^30 multiply-adds.
MAX_MULTIPLY_ADDS = 2**31

# The job sweeps the library of the single gfx target its family tests.
target = os.environ["AMDGPU_TARGETS"]
if "," in target:
    raise SystemExit(f"Expected one gfx target in AMDGPU_TARGETS, got {target!r}")
out = (
    PREFIX
    / "solution-index-results"
    / f"{target}-shard{SHARD_INDEX + 1}of{TOTAL_SHARDS}"
)
cmd = [
    "python3",
    str(PREFIX / "share" / "hipblaslt" / "rocjitsu" / "run_solution_indices.py"),
    "--rocjitsu",
    str(THEROCK_BIN_DIR / "rocjitsu"),
    "--client",
    str(THEROCK_BIN_DIR / "hipblaslt-test"),
    "--library",
    str(PREFIX / "lib" / "hipblaslt" / "library" / target),
    "--target",
    target,
    "--shard",
    f"{SHARD_INDEX}/{TOTAL_SHARDS}",
    "--workers",
    str(WORKERS),
    "--max-multiply-adds",
    str(MAX_MULTIPLY_ADDS),
    "--out",
    str(out),
]
logging.info(f"++ Exec [{THEROCK_BIN_DIR}]$ {shlex.join(cmd)}")
result = subprocess.run(cmd, cwd=THEROCK_BIN_DIR)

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
raise SystemExit(result.returncode)
