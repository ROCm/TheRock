# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Runs RCCL's CPU-only host unit tests from the packaged artifact tree.

RCCL's test build installs one host-only gtest binary per test file into
bin/micro/, lists them in bin/micro/host_test_binaries.txt, and installs
bin/rccl-UnitTestsHostAll, which runs every listed binary as one gtest suite.
The binaries link no HIP runtime and touch no GPU, so this runs on a CPU-only
runner.

Each binary's console output goes to its own file under the output directory.
The merged JUnit report names the failing suites as "<Binary>/<Suite>", and
this script prints the log of each binary that has a failing suite.
"""

import logging
import os
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

logging.basicConfig(level=logging.INFO)

THEROCK_BIN_DIR = os.getenv("THEROCK_BIN_DIR")
SCRIPT_DIR = Path(__file__).resolve().parent
THEROCK_DIR = SCRIPT_DIR.parent.parent.parent

# The whole suite takes well under a minute, so a binary still running after
# this many seconds is hung rather than slow.
CHILD_TIMEOUT_SECONDS = 300


def _parallelism_from_kube_cpu_request(value: str | None) -> str | None:
    """Binaries to run at once on a Kubernetes runner, or None to let RCCL pick.

    KUBE_CPU_REQUEST (e.g. "4" or "3.5") is the CPU share of the pod, which can
    be far below the processor count RCCL would otherwise detect.
    """
    try:
        cpus = int(float(value or ""))
    except ValueError:
        return None
    return str(cpus) if cpus >= 1 else None


def _failing_binaries(report: Path) -> list[str]:
    """Qualifiers ("<Binary>") of the binaries with a failing suite in report."""
    failing = []
    for suite in ET.parse(report).getroot().iter("testsuite"):
        failures = int(suite.get("failures", "0")) + int(suite.get("errors", "0"))
        qualifier = suite.get("name", "").split("/", 1)[0]
        if failures and qualifier not in failing:
            failing.append(qualifier)
    return failing


def main() -> int:
    if THEROCK_BIN_DIR is None:
        logging.error("env(THEROCK_BIN_DIR) is not set. Set it before running tests.")
        return 1
    bin_dir = Path(THEROCK_BIN_DIR).resolve()
    front_door = bin_dir / "rccl-UnitTestsHostAll"
    manifest = bin_dir / "micro" / "host_test_binaries.txt"
    for required in (front_door, manifest):
        if not required.is_file():
            logging.error(f"Not found: {required}. Was RCCL built with tests?")
            return 1

    output_dir = bin_dir.parent / "rccl-host-tests"
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True)
    report = output_dir / "rccl-host-tests.xml"
    log_dir = output_dir / "logs"

    env = os.environ.copy()
    env["RCCL_HOST_DISPATCH_LOG_DIR"] = str(log_dir)
    env["RCCL_HOST_DISPATCH_CHILD_TIMEOUT"] = str(CHILD_TIMEOUT_SECONDS)
    if "NUM_PARALLEL_HOST_TEST_BINARIES" not in env:
        jobs = _parallelism_from_kube_cpu_request(env.get("KUBE_CPU_REQUEST"))
        if jobs:
            env["NUM_PARALLEL_HOST_TEST_BINARIES"] = jobs

    cmd = [
        str(front_door),
        # The binaries share file-scope state reset in fixtures; shuffling
        # catches order dependence. gtest prints the seed to reproduce it.
        "--gtest_shuffle",
        "--gtest_color=no",
        f"--gtest_output=xml:{report}",
    ]
    logging.info(f"++ Exec [{THEROCK_DIR}]$ {shlex.join(cmd)}")
    result = subprocess.run(cmd, cwd=THEROCK_DIR, env=env, check=False)

    # A rejected argument makes gtest print its help, run nothing and exit 0,
    # so a missing report fails the run whatever the exit code says.
    if not report.is_file():
        logging.error(f"No test report at {report}: no tests ran.")
        return 1

    failing = _failing_binaries(report)
    for qualifier in failing:
        log = log_dir / f"{qualifier}.log"
        print(f"----- {qualifier} log ({log}) -----")
        print(log.read_text(errors="replace") if log.is_file() else "(no log)")
    # Logs go to stdout and the summary below to stderr. Flush so CI, where
    # stdout is block-buffered, shows the logs first.
    sys.stdout.flush()
    if failing:
        logging.error(f"Binaries with failing tests: {', '.join(failing)}")
    if result.returncode != 0 or failing:
        logging.error(f"rccl-UnitTestsHostAll exited with {result.returncode}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
