# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Helpers for running programs on a GPU emulated by rocjitsu.

rocjitsu ships in TheRock's rocjitsu artifact: the bin/rocjitsu launcher, and
emulator configs (one emulated GPU each) in share/rocjitsu/configs.

Run as a script, this prints the HSA GPU agents of the current process (see
print_hsa_gpu_agents); the sanity check runs it under the emulator.
"""

import argparse
import ctypes
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# Default factor to stretch test timeouts by under emulation. One emulator runs a
# test about 18x slower than gfx942 hardware, but batches run only a small slice
# of a suite per test process: hipBLASLt's slowest quick batch took 1014 s against
# a 600 s ctest timeout.
DEFAULT_TIMEOUT_MULTIPLIER = 5

# Targets whose shipping revision is a nonzero ASIC revision. The emulator config
# must emulate that revision.
SHIPPING_REVISION_TARGETS = {"gfx1250"}

# HSA runtime constants (hsa.h, hsa_ext_amd.h) for print_hsa_gpu_agents.
_HSA_AGENT_INFO_NAME = 0
_HSA_AGENT_INFO_DEVICE = 17
_HSA_DEVICE_TYPE_GPU = 1
_HSA_AMD_AGENT_INFO_ASIC_REVISION = 0xA012


@dataclass(frozen=True)
class RocjitsuLauncher:
    """The rocjitsu launcher in an install, and the emulator config it runs."""

    launcher: Path
    config: Path

    @classmethod
    def from_install(cls, bin_dir: Path, config: str) -> "RocjitsuLauncher":
        """A relative config names a file in the install's share/rocjitsu/configs."""
        config_path = Path(config)
        if not config_path.is_absolute():
            config_path = (
                bin_dir.parent / "share" / "rocjitsu" / "configs" / config_path
            )
        return cls(bin_dir / "rocjitsu", config_path)

    def check_installed(self) -> None:
        """Raise FileNotFoundError if the launcher or config is missing."""
        for path in (self.launcher, self.config):
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} not found (is the rocjitsu artifact installed?)"
                )

    def command(self, *argv: str) -> list[str]:
        """argv, and every process it starts, on one emulated GPU (daemon mode)."""
        return [
            str(self.launcher),
            "--daemon",
            "--config",
            str(self.config),
            "--",
            *argv,
        ]


def emulator_env(base: dict[str, str], timeout_multiplier: int = 1) -> dict[str, str]:
    """The environment for a process that runs on the emulated GPU.

    - HSA_ENABLE_DXG_DETECTION=0 keeps the runtime off the WSL /dev/dxg path,
      which would bypass the emulator: under WSL the process would silently use
      the host's real GPU.
    - HSA_HOTSWAP_ENABLE is removed, so emulated tests run code objects as built.
    - ROCM_TEST_EMULATION=1 tells tests and test runners they run on an emulated
      GPU, so they can leave out hardware-only tests.
    - ROCM_TEST_TIMEOUT_MULTIPLIER stretches test timeouts.
    """
    env = dict(base)
    env.pop("HSA_HOTSWAP_ENABLE", None)
    env["HSA_ENABLE_DXG_DETECTION"] = "0"
    env["ROCM_TEST_EMULATION"] = "1"
    env["ROCM_TEST_TIMEOUT_MULTIPLIER"] = str(timeout_multiplier)
    return env


def print_hsa_gpu_agents(hsa_runtime: Path) -> int:
    """Print "<name> <asic_revision>" for each HSA GPU agent, one per line."""
    hsa = ctypes.CDLL(str(hsa_runtime))
    if hsa.hsa_init() != 0:
        print("error: hsa_init failed", file=sys.stderr)
        return 1
    agents: list[int] = []
    callback_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p)

    def collect(handle: int, _data: ctypes.c_void_p) -> int:
        agents.append(handle)
        return 0

    callback = callback_type(collect)
    hsa.hsa_iterate_agents(callback, None)
    for handle in agents:
        agent = ctypes.c_uint64(handle)
        device_type = ctypes.c_uint32()
        hsa.hsa_agent_get_info(agent, _HSA_AGENT_INFO_DEVICE, ctypes.byref(device_type))
        if device_type.value != _HSA_DEVICE_TYPE_GPU:
            continue
        name = ctypes.create_string_buffer(64)
        hsa.hsa_agent_get_info(agent, _HSA_AGENT_INFO_NAME, name)
        revision = ctypes.c_uint32()
        hsa.hsa_agent_get_info(
            agent, _HSA_AMD_AGENT_INFO_ASIC_REVISION, ctypes.byref(revision)
        )
        print(f"{name.value.decode()} {revision.value}")
    hsa.hsa_shut_down()
    return 0


def check_emulated_gpu(
    agents_output: str, expected_targets: list[str]
) -> tuple[bool, str]:
    """Check the GPU agents printed by print_hsa_gpu_agents.

    Returns (ok, message). With expected_targets, one agent must be one of them.
    Agents for SHIPPING_REVISION_TARGETS must report a nonzero ASIC revision.
    """
    agents = []
    for line in agents_output.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1].isdigit():
            agents.append((fields[0], int(fields[1])))
    if not agents:
        return False, "the emulator presented no GPU agent"
    names = [name for name, _ in agents]
    if expected_targets and not any(name in expected_targets for name in names):
        return False, f"emulated GPU agents {names} are not in {expected_targets}"
    for name, revision in agents:
        if name in SHIPPING_REVISION_TARGETS and revision == 0:
            return False, (
                f"emulated {name} reports ASIC revision 0; the rocjitsu config "
                f"must emulate the shipping {name} (nonzero revision)"
            )
    return True, f"emulated GPU agents (name, ASIC revision): {agents}"


def run_sanity_check(
    rocjitsu: RocjitsuLauncher, bin_dir: Path, expected_targets: list[str]
) -> bool:
    """Check that the emulator presents the expected GPU, printing what it finds.

    rocminfo is printed for the log only; the HSA agent query decides the result.
    """
    print(f"=== Sanity check: emulated GPU ({rocjitsu.config.name}) ===", flush=True)
    env = emulator_env(dict(os.environ))
    commands = {
        "rocminfo": [str(bin_dir / "rocminfo")],
        "GPU agents": [
            sys.executable,
            str(Path(__file__).resolve()),
            str(bin_dir.parent / "lib" / "libhsa-runtime64.so"),
        ],
    }
    outputs = {}
    for title, argv in commands.items():
        result = subprocess.run(
            rocjitsu.command(*argv),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            stdin=subprocess.DEVNULL,
        )
        print(f"--- {title} (exit {result.returncode}) ---\n{result.stdout.rstrip()}")
        outputs[title] = result
    agents = outputs["GPU agents"]
    if agents.returncode != 0:
        print("error: querying the emulated GPU agents failed", flush=True)
        return False
    ok, message = check_emulated_gpu(agents.stdout, expected_targets)
    print(message if ok else f"error: {message}", flush=True)
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print the HSA GPU agents.")
    parser.add_argument("libhsa", type=Path, help="Path to libhsa-runtime64.so")
    sys.exit(print_hsa_gpu_agents(parser.parse_args().libhsa))
