# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise the standalone rocjitsu embedding library and its memory helper."""

import argparse
import json
import os
import shutil
import sys
from ctypes import (
    CDLL,
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_int,
    c_uint32,
    c_void_p,
    cast,
)
from pathlib import Path
from tempfile import TemporaryDirectory


INTERPOSER_SYMBOLS = (
    "close",
    "ioctl",
    "mmap",
    "munmap",
    "open",
    "open64",
    "realpath",
)


class DlInfo(Structure):
    _fields_ = (
        ("dli_fname", c_char_p),
        ("dli_fbase", c_void_p),
        ("dli_sname", c_char_p),
        ("dli_saddr", c_void_p),
    )


def check_status(operation: str, status: int) -> None:
    if status != 0:
        raise RuntimeError(f"{operation} returned rocjitsu status {status}")


def validate_install(library: Path, config: bytes, expected_gpu_id: str) -> None:
    rocjitsu = CDLL(library.resolve(strict=True), mode=os.RTLD_NOW | os.RTLD_LOCAL)
    loader = CDLL(None)
    loader.dladdr.argtypes = [c_void_p, POINTER(DlInfo)]
    loader.dladdr.restype = c_int

    simulator = DlInfo()
    if not loader.dladdr(
        cast(rocjitsu.rj_vm_create_from_string, c_void_p), byref(simulator)
    ):
        raise RuntimeError(f"could not identify the loaded image for {library}")
    for symbol in INTERPOSER_SYMBOLS:
        provider = DlInfo()
        if not loader.dladdr(
            cast(getattr(rocjitsu, symbol), c_void_p), byref(provider)
        ):
            raise RuntimeError(f"could not identify the provider of {symbol}")
        if provider.dli_fbase == simulator.dli_fbase:
            raise RuntimeError(f"{library} exports a libc {symbol} interposer")

    rocjitsu.rj_vm_config_create_from_string.argtypes = [c_char_p, POINTER(c_void_p)]
    rocjitsu.rj_vm_config_create_from_string.restype = c_int
    rocjitsu.rj_vm_config_gpu_count.argtypes = [c_void_p, POINTER(c_uint32)]
    rocjitsu.rj_vm_config_gpu_count.restype = c_int
    rocjitsu.rj_vm_create_from_config.argtypes = [c_void_p, c_int, POINTER(c_void_p)]
    rocjitsu.rj_vm_create_from_config.restype = c_int
    rocjitsu.rj_vm_config_destroy.argtypes = [c_void_p]
    rocjitsu.rj_vm_config_destroy.restype = None
    rocjitsu.rj_vm_topology_path.argtypes = [c_void_p, POINTER(c_char_p)]
    rocjitsu.rj_vm_topology_path.restype = c_int
    rocjitsu.rj_vm_destroy_checked.argtypes = [c_void_p]
    rocjitsu.rj_vm_destroy_checked.restype = c_int

    config_handle = c_void_p()
    check_status(
        "rj_vm_config_create_from_string",
        rocjitsu.rj_vm_config_create_from_string(config, byref(config_handle)),
    )
    try:
        gpu_count = c_uint32()
        check_status(
            "rj_vm_config_gpu_count",
            rocjitsu.rj_vm_config_gpu_count(config_handle, byref(gpu_count)),
        )
        if gpu_count.value != 1:
            raise RuntimeError(
                f"expected one passively discovered GPU, found {gpu_count.value}"
            )

        vm = c_void_p()
        local_mode = 1  # RJ_VM_MODE_LOCAL from rocjitsu/vm/rj_vm.h
        check_status(
            "rj_vm_create_from_config",
            rocjitsu.rj_vm_create_from_config(config_handle, local_mode, byref(vm)),
        )
    finally:
        rocjitsu.rj_vm_config_destroy(config_handle)

    try:
        topology = c_char_p()
        check_status(
            "rj_vm_topology_path", rocjitsu.rj_vm_topology_path(vm, byref(topology))
        )
        if not topology.value:
            raise RuntimeError("rj_vm_topology_path returned an empty path")
        # The VM can return a directory even if its memory helper failed to
        # populate the topology files. Check the data an embedding host reads.
        gpu_id_file = Path(os.fsdecode(topology.value)) / "nodes/1/gpu_id"
        gpu_id = gpu_id_file.read_text().strip()
        if gpu_id != expected_gpu_id:
            raise RuntimeError(
                f"{gpu_id_file}: expected GPU ID {expected_gpu_id}, read {gpu_id!r}"
            )
    finally:
        check_status("rj_vm_destroy_checked", rocjitsu.rj_vm_destroy_checked(vm))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("install_root", type=Path, help="Installed rocjitsu prefix")
    parser.add_argument("config", type=Path, help="Valid VM configuration fixture")
    parser.add_argument(
        "--dependency-root",
        action="append",
        default=[],
        type=Path,
        help="Installed dependency prefix to merge into the relocated install",
    )
    args = parser.parse_args(argv)
    source_root = args.install_root.resolve(strict=True)
    config = args.config.resolve(strict=True).read_bytes()
    expected_gpu_id = str(json.loads(config)["vm"]["gpu"]["device"]["gpu_id"])

    with TemporaryDirectory() as temporary_dir:
        temporary_root = Path(temporary_dir)
        relocated_root = temporary_root / "relocated"
        shutil.copytree(source_root, relocated_root)
        for dependency_root in args.dependency_root:
            shutil.copytree(
                dependency_root.resolve(strict=True),
                relocated_root,
                dirs_exist_ok=True,
            )
        os.environ["ROCJITSU_RUNTIME_DIR"] = str(temporary_root / "runtime")
        os.chdir(temporary_root)
        validate_install(
            relocated_root / "lib/librocjitsu_embed.so", config, expected_gpu_id
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
