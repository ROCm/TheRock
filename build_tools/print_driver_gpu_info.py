#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
Sanity check script for CI runners.

On Linux:
  - run "amd-smi static"
  - run "rocminfo"
  - report the KFD IOCTL version and warn if outside the range required by rocdbgapi (>= 1.13 and < 2.0)

On Linux inside WSL (kernel release contains "microsoft"):
  - as above, except the KFD IOCTL check: WSL has no amdgpu kernel driver and
    no /dev/kfd. The GPU is /dev/dxg, and amd-smi reports the WDDM driver version.

On Windows:
  - run "hipInfo.exe"

With --rocjitsu-config (emulated jobs, Linux build under the rocjitsu GPU emulator on
a CPU runner, so there is no amdgpu driver or amd-smi):
  - run "rocminfo" under the emulator, for the log only
  - check that the emulator presents a GPU agent for one of AMDGPU_TARGETS, and
    that targets in _SHIPPING_REVISION_TARGETS report a nonzero ASIC revision;
    this HSA query, not rocminfo, decides the result
  - fail if HSA_HOTSWAP_ENABLE is set

Driver commands (amd-smi, rocminfo, hipInfo) are run with check=True and will
cause this script to exit non-zero if they fail. The KFD version check also
causes a non-zero exit when the version is below the supported minimum or
cannot be queried. A version above the supported maximum produces a warning
but does not fail.
"""

import argparse
import ctypes
import os
from pathlib import Path
import platform
import shlex
import shutil
import struct
import subprocess
import sys
from typing import List, Optional, Tuple

from _therock_utils.rocjitsu import RocjitsuLauncher, emulator_env


# AMDKFD_IOC_GET_VERSION = _IOR('K', 0x01, struct { u32 major; u32 minor; })
# _IOR: direction=0x80, size=8, type='K'=0x4b, nr=0x01 -> 0x80084b01
_AMDKFD_IOC_GET_VERSION = 0x80084B01
_KFD_DEVICE = "/dev/kfd"
_DXG_DEVICE = "/dev/dxg"
_KFD_VERSION_MIN = (1, 13)
_KFD_VERSION_MAX = (2, 0)  # exclusive

# TODO(#7659): Re-enable once rocminfo is fixed for gfx125X-dcgpu
_ROCMINFO_EXCLUDED_FAMILIES = ["gfx125X-dcgpu"]

# amd-smi does ESMI CPU discovery during init and exits 196 printing nothing when
# it finds none, which is always the case in a non-root Apptainer container with no
# access to /dev/hsmp or /dev/cpu/*/msr -- the GPU itself is fine and reachable.
_AMDSMI_EXCLUDED_FAMILIES = ["gfx125X-dcgpu"]

# Emulated tests must emulate the revision of these targets that ships, which is any
# nonzero ASIC revision.
_SHIPPING_REVISION_TARGETS = {"gfx1250"}

# Constants from the HSA runtime headers, for querying GPU agents through ctypes
# (--print-hsa-gpu-agents) without the HSA Python bindings.
# hsa_agent_info_t HSA_AGENT_INFO_NAME (hsa.h): the agent's name, e.g. "gfx1250".
_HSA_AGENT_INFO_NAME = 0
# hsa_agent_info_t HSA_AGENT_INFO_DEVICE (hsa.h): the agent's hsa_device_type_t.
_HSA_AGENT_INFO_DEVICE = 17
# hsa_device_type_t HSA_DEVICE_TYPE_GPU (hsa.h).
_HSA_DEVICE_TYPE_GPU = 1
# hsa_amd_agent_info_t HSA_AMD_AGENT_INFO_ASIC_REVISION (hsa_ext_amd.h): the
# ASIC revision, checked against _SHIPPING_REVISION_TARGETS.
_HSA_AMD_AGENT_INFO_ASIC_REVISION = 0xA012


def _get_kfd_version() -> Tuple[int, int]:
    # fcntl is a Unix-only stdlib module and is only needed for this Linux
    # KFD ioctl query. Import it lazily so the Windows sanity check does not
    # crash at import time with ModuleNotFoundError: No module named 'fcntl'.
    import fcntl

    fd = os.open(_KFD_DEVICE, os.O_RDWR)
    try:
        buf = bytearray(8)
        fcntl.ioctl(fd, _AMDKFD_IOC_GET_VERSION, buf)
        major, minor = struct.unpack("II", buf)
        return major, minor
    finally:
        os.close(fd)


def log(*args, **kwargs):
    print(*args, **kwargs)
    sys.stdout.flush()


def run_command(args: List[str | Path], cwd: Optional[Path] = None) -> None:
    args = [str(arg) for arg in args]
    if cwd is None:
        cwd = Path.cwd()

    log(f"++ Exec [{cwd}]$ {shlex.join(args)}")

    try:
        proc = subprocess.run(
            args,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
            stdin=subprocess.DEVNULL,
        )
        log(proc.stdout.rstrip())
    except subprocess.CalledProcessError as e:
        # Log the output of the failing command before re-raising, so the job
        # log shows why it failed and not only the exit status.
        if e.stdout:
            log(e.stdout.rstrip())
        raise
    except FileNotFoundError:
        log(f"{args[0]}: command not found")


def run_command_with_search(
    label: str,
    command: str,
    args: List[str],
    extra_command_search_paths: List[Path],
) -> None:
    """
    Run a command, searching in extra paths first, then PATH.

    Example:
        run_command_with_search(
            label="amd-smi static",
            command="amd-smi",
            args=["static"],
            extra_command_search_paths=[bin_dir],
        )
    """
    # Try explicit directories first (e.g. THEROCK_DIR/build/bin)
    for base in extra_command_search_paths:
        candidate = base / command
        if candidate.exists():
            log(f"\n=== {label} ===")
            run_command([candidate] + args)
            return

    # Then fall back to PATH
    resolved = shutil.which(command)
    if resolved:
        log(f"\n=== {label} ===")
        run_command([resolved] + args)
        return

    # Nothing found
    log(f"\n=== {label} ===")
    log(f"{command}: command not found")


def run_sanity(os_name: str) -> int:
    THIS_SCRIPT_DIR = Path(__file__).resolve().parent
    THEROCK_DIR = THIS_SCRIPT_DIR.parent
    bin_dir = Path(os.getenv("THEROCK_BIN_DIR", THEROCK_DIR / "build" / "bin"))

    log("=== Sanity check: driver / GPU info ===")

    if os_name.lower() == "windows":
        # Windows: only hipInfo.exe
        run_command_with_search(
            label="hipInfo.exe",
            command="hipInfo.exe",
            args=[],
            extra_command_search_paths=[bin_dir],
        )
    else:
        # Linux: amd-smi static + rocminfo
        amdgpu_families = os.getenv("AMDGPU_FAMILIES", "")
        skip_amdsmi = any(
            family in amdgpu_families for family in _AMDSMI_EXCLUDED_FAMILIES
        )
        if skip_amdsmi:
            log(f"\n=== amd-smi static ===")
            log(
                f"Skipping amd-smi: disabled for {amdgpu_families} "
                f"(excluded families: {_AMDSMI_EXCLUDED_FAMILIES})"
            )
        else:
            run_command_with_search(
                label="amd-smi static",
                command="amd-smi",
                args=["static"],
                extra_command_search_paths=[bin_dir],
            )
        # Check if rocminfo should be skipped for this GPU family
        skip_rocminfo = any(
            family in amdgpu_families for family in _ROCMINFO_EXCLUDED_FAMILIES
        )
        if skip_rocminfo:
            log(f"\n=== rocminfo ===")
            log(
                f"Skipping rocminfo: disabled for {amdgpu_families} "
                f"(excluded families: {_ROCMINFO_EXCLUDED_FAMILIES}), see #7659"
            )
        else:
            run_command_with_search(
                label="rocminfo",
                command="rocminfo",
                args=[],
                extra_command_search_paths=[bin_dir],
            )
        run_command_with_search(
            label="Kernel version",
            command="uname",
            args=["-r"],
            extra_command_search_paths=[bin_dir],
        )

        # WSL kernel releases look like "6.6.87.2-microsoft-standard-WSL2"
        # (containers share the host kernel).
        if "microsoft" in platform.release().lower():
            log("\n=== GPU-PV (WSL) ===")
            if not os.path.exists(_DXG_DEVICE):
                log(
                    f"error: {_DXG_DEVICE} not found - is the GPU passed through to WSL?"
                )
                return 1
            log(f"{_DXG_DEVICE} present; KFD IOCTL check does not apply under WSL")
            log("\n=== End of sanity check ===")
            return 0

        log("\n=== KFD IOCTL version ===")
        if not os.path.exists(_KFD_DEVICE):
            log(f"error: {_KFD_DEVICE} not found — is the AMDGPU driver loaded?")
            return 1
        try:
            major, minor = _get_kfd_version()
            too_old = (major, minor) < _KFD_VERSION_MIN
            too_new = (major, minor) >= _KFD_VERSION_MAX
            if too_old:
                status = "NOT supported (too old)"
            elif too_new:
                status = "NOT supported (warning: newer than tested range)"
            else:
                status = "supported"
            log(f"KFD IOCTL version: {major}.{minor} ({status})")
            log(
                f"Required range for rocdbgapi: "
                f">= {_KFD_VERSION_MIN[0]}.{_KFD_VERSION_MIN[1]}"
                f" and < {_KFD_VERSION_MAX[0]}.{_KFD_VERSION_MAX[1]}"
            )
            if too_old:
                return 1
        except OSError as e:
            log(f"error: failed to query KFD version: {e}")
            return 1

    log("\n=== End of sanity check ===")
    return 0


def print_hsa_gpu_agents(hsa_runtime: Path) -> int:
    """Print "<name> <asic_revision>" for each HSA GPU agent, one per line."""
    hsa = ctypes.CDLL(str(hsa_runtime))
    if hsa.hsa_init() != 0:
        log("error: hsa_init failed")
        return 1
    agents: List[int] = []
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
    agents_output: str, expected_targets: List[str]
) -> Tuple[bool, str]:
    """Check the GPU agents printed by print_hsa_gpu_agents.

    Returns (ok, message). With expected_targets, one agent must be one of them.
    Agents for _SHIPPING_REVISION_TARGETS must report a nonzero ASIC revision.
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
        if name in _SHIPPING_REVISION_TARGETS and revision == 0:
            return False, (
                f"emulated {name} reports ASIC revision 0; the rocjitsu config "
                f"must emulate the shipping {name} (nonzero revision)"
            )
    return True, f"emulated GPU agents (name, ASIC revision): {agents}"


def run_rocjitsu_sanity(rocjitsu_config: str) -> int:
    THIS_SCRIPT_DIR = Path(__file__).resolve().parent
    THEROCK_DIR = THIS_SCRIPT_DIR.parent
    bin_dir = Path(os.getenv("THEROCK_BIN_DIR", THEROCK_DIR / "build" / "bin"))
    rocjitsu = RocjitsuLauncher.from_install(bin_dir, rocjitsu_config)

    log("=== Sanity check: emulated GPU (rocjitsu) ===")
    hotswap = os.getenv("HSA_HOTSWAP_ENABLE", "")
    if hotswap not in ("", "0"):
        log(f"error: HSA_HOTSWAP_ENABLE={hotswap!r} must not be set in emulated jobs")
        return 1
    for path in rocjitsu.missing():
        log(f"error: {path} not found (is the rocjitsu artifact installed?)")
        return 1

    env = emulator_env(dict(os.environ))

    log(f"\n=== rocminfo (emulated, {rocjitsu.config.name}) ===")
    rocminfo = subprocess.run(
        rocjitsu.command(str(bin_dir / "rocminfo")),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    log(rocminfo.stdout.rstrip())

    log("\n=== Emulated GPU agents ===")
    agents = subprocess.run(
        rocjitsu.command(
            sys.executable,
            str(Path(__file__).resolve()),
            "--print-hsa-gpu-agents",
            str(bin_dir.parent / "lib" / "libhsa-runtime64.so"),
        ),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    log(agents.stdout.rstrip())
    if agents.returncode != 0:
        log(f"error: querying emulated GPU agents failed ({agents.returncode})")
        return 1
    expected = [t for t in os.getenv("AMDGPU_TARGETS", "").split(",") if t]
    ok, message = check_emulated_gpu(agents.stdout, expected)
    log(message if ok else f"error: {message}")
    log("\n=== End of sanity check ===")
    return 0 if ok else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--rocjitsu-config",
        help="rocjitsu config (name in share/rocjitsu/configs, or a path): "
        "check the emulated GPU instead of the driver",
    )
    parser.add_argument(
        "--print-hsa-gpu-agents",
        metavar="LIBHSA",
        type=Path,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)
    if args.print_hsa_gpu_agents:
        return print_hsa_gpu_agents(args.print_hsa_gpu_agents)
    if args.rocjitsu_config:
        return run_rocjitsu_sanity(args.rocjitsu_config)
    detected = platform.system()
    return run_sanity(detected)


if __name__ == "__main__":
    sys.exit(main())
