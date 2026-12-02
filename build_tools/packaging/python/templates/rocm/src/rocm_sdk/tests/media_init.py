# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Checks that rocJPEG or rocDecode can create a decoder from the installed packages.

Loading librocjpeg and librocdecode doesn't load libva: both dlopen the
`librocm_sysdeps_va-drm.so.2` bundled in the core package when they create a
decoder, and that libva then loads the bundled VA driver. Creating a decoder on
HIP device 0 runs that whole stack: HIP init, the dlopen, `vaInitialize` with
the bundled driver, and VA config and context creation.

`core_test` runs this module in a child process per library, because both
libraries keep VA state per process:

    python -m rocm_sdk.tests.media_init rocjpeg|rocdecode

Before loading anything, the child drops `ROCM_PATH` and every `LIBVA_*`
variable from its environment. The libraries and the bundled libva fall back to
them to find libva and the VA driver, so another ROCm install or VA driver
named there could otherwise make the check pass.

The child prints one result line and exits with `EXIT_PASS`, `EXIT_SKIP` or
`EXIT_FAIL`. It skips where the check can't run: on platforms other than Linux,
under WSL, with a sanitizer runtime preloaded, when HIP sees no GPU, and when
the library fails on a GPU for which the kernel reports no engine of the kind
the library decodes with. Anything else that goes wrong fails the check.
See https://github.com/ROCm/TheRock/issues/10187.
"""

import argparse
from collections.abc import Callable
import ctypes
import errno
import os
from pathlib import Path
import re
import sys
from typing import NamedTuple

import rocm_sdk

# Exit codes of `main()`. 77 is the "skipped" exit code of Automake and Meson.
EXIT_PASS, EXIT_FAIL, EXIT_SKIP = 0, 1, 77
VERDICTS = {EXIT_PASS: "PASS", EXIT_FAIL: "FAIL", EXIT_SKIP: "SKIP"}
DEVICE_ID = 0
SUCCESS = 0  # hipSuccess, ROCJPEG_STATUS_SUCCESS and ROCDEC_SUCCESS


class CheckSkipped(Exception):
    """Raised when this machine can't run the check."""


class CheckFailed(Exception):
    """Raised when a HIP, rocJPEG or rocDecode call fails."""


class DecoderInitFailed(CheckFailed):
    """Raised when a library can't set up a decoder, which is also what happens
    on a GPU without the engine the library decodes with."""


class RocdecDecodeCaps(ctypes.Structure):
    """`RocdecDecodeCaps` from rocdecode.h."""

    _fields_ = [
        ("device_id", ctypes.c_uint8),
        ("codec_type", ctypes.c_int),
        ("chroma_format", ctypes.c_int),
        ("bit_depth_minus_8", ctypes.c_uint32),
        ("reserved_1", ctypes.c_uint32 * 3),
        ("is_supported", ctypes.c_uint8),
        ("num_decoders", ctypes.c_uint8),
        ("output_format_mask", ctypes.c_uint16),
        ("max_width", ctypes.c_uint32),
        ("max_height", ctypes.c_uint32),
        ("min_width", ctypes.c_uint16),
        ("min_height", ctypes.c_uint16),
        ("reserved_2", ctypes.c_uint32 * 6),
    ]


class RocDecoderCreateInfo(ctypes.Structure):
    """`RocDecoderCreateInfo` from rocdecode.h; rects are left, top, right, bottom."""

    _fields_ = [
        ("device_id", ctypes.c_uint8),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("num_decode_surfaces", ctypes.c_uint32),
        ("codec_type", ctypes.c_int),
        ("chroma_format", ctypes.c_int),
        ("bit_depth_minus_8", ctypes.c_uint32),
        ("intra_decode_only", ctypes.c_uint32),
        ("max_width", ctypes.c_uint32),
        ("max_height", ctypes.c_uint32),
        ("display_rect", ctypes.c_int16 * 4),
        ("output_format", ctypes.c_int),
        ("target_width", ctypes.c_uint32),
        ("target_height", ctypes.c_uint32),
        ("num_output_surfaces", ctypes.c_uint32),
        ("target_rect", ctypes.c_int16 * 4),
        ("reserved_2", ctypes.c_uint32 * 4),
    ]


def environment_skip_reason() -> str | None:
    """Returns why this process's platform or environment can't run the check."""
    if sys.platform != "linux":
        return (
            f"Linux only (sys.platform is {sys.platform}): rocJPEG isn't built on "
            "Windows, and this check doesn't handle rocDecode's Windows layout "
            "(vaon12) yet"
        )
    if Path("/dev/dxg").exists():
        return (
            "WSL: rocJPEG and rocDecode decode through an amdgpu DRM render "
            "node, which WSL doesn't have"
        )
    # LD_PRELOAD entries are separated by colons or spaces.
    for entry in re.split(r"[:\s]+", os.environ.get("LD_PRELOAD", "")):
        if re.match(r"lib(clang_rt\.)?(a|hwa|t|m)san", Path(entry).name):
            return (
                f"{Path(entry).name} is preloaded, and the sanitizer's dlopen "
                "interceptor aborts on the RTLD_DEEPBIND dlopen that rocJPEG "
                "and rocDecode load libva with"
            )
    return None


def drop_environment_overrides() -> list[str]:
    """Removes the variables that could point the libraries at another ROCm
    install or VA driver from this process's environment, and returns their
    names. Must run before any ROCm library is loaded."""
    dropped = [
        name for name in os.environ if name == "ROCM_PATH" or name.startswith("LIBVA_")
    ]
    for name in dropped:
        del os.environ[name]
    # rocJPEG logs why VA-API init failed at its error level, hidden by default.
    os.environ.setdefault("ROCJPEG_LOG_LEVEL", "1")
    return dropped


def result_message(output: str, exit_code: int | None, library: str) -> str | None:
    """Returns the message of the result line that `main()` printed for
    `exit_code` in a child's output, or `None` if there is none."""
    if exit_code not in VERDICTS:
        return None
    prefix = f"{VERDICTS[exit_code]} {library}: "
    for line in reversed(output.splitlines()):
        if line.startswith(prefix):
            return line[len(prefix) :]
    return None


def load_library(shortname: str) -> ctypes.CDLL:
    return ctypes.CDLL(str(rocm_sdk.find_libraries(shortname)[0]))


def sysdeps_dir(library: str) -> Path:
    """Returns the directory of the libva, VA driver and libdrm a library loads."""
    return rocm_sdk.find_libraries(library)[0].parent / "rocm_sysdeps" / "lib"


def count_hip_devices() -> int:
    """Returns how many GPUs HIP sees. Raises `CheckSkipped` if it sees none."""
    hip = load_library("amdhip64")
    hip.hipGetErrorName.restype = ctypes.c_char_p
    count = ctypes.c_int(0)
    error = hip.hipGetDeviceCount(ctypes.byref(count))
    error_name = hip.hipGetErrorName(error).decode()
    hip_error_no_device = 100
    if error == hip_error_no_device or (error == SUCCESS and count.value == 0):
        raise CheckSkipped(
            f"HIP sees no GPU: hipGetDeviceCount returned {error_name} and "
            f"{count.value} devices"
        )
    if error != SUCCESS:
        raise CheckFailed(f"hipGetDeviceCount returned {error_name}")
    return count.value


def device_render_nodes() -> list[Path]:
    """Returns the DRM render nodes of HIP device `DEVICE_ID`'s GPU."""
    hip = load_library("amdhip64")
    bus_id = ctypes.create_string_buffer(64)
    if hip.hipDeviceGetPCIBusId(bus_id, len(bus_id), DEVICE_ID) != SUCCESS:
        return []
    # Compute partitions of one GPU are PCI functions of the same device, as in
    # rocJPEG's and rocDecode's own render node lookup.
    device = bus_id.value.decode().lower().rpartition(".")[0]
    sysfs_nodes = Path("/sys/bus/pci/devices").glob(f"{device}.*/drm/renderD*")
    return sorted(Path("/dev/dri", node.name) for node in sysfs_nodes)


def query_engine_count(drm: ctypes.CDLL, node: Path, amdgpu_hw_ip: int) -> int | None:
    """Returns how many engines of type `amdgpu_hw_ip` the kernel reports on an
    amdgpu render node, or `None` if it can't be asked."""
    fd = os.open(node, os.O_RDWR | os.O_CLOEXEC)
    try:
        major, minor, device = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_void_p()
        # libdrm_amdgpu calls return 0 or a negative errno.
        status = drm.amdgpu_device_initialize(
            fd, ctypes.byref(major), ctypes.byref(minor), ctypes.byref(device)
        )
        if status != 0:
            return None
        count = ctypes.c_uint32(0)
        status = drm.amdgpu_query_hw_ip_count(device, amdgpu_hw_ip, ctypes.byref(count))
        drm.amdgpu_device_deinitialize(device)
    finally:
        os.close(fd)
    # The kernel returns -EINVAL when the GPU has no IP block of that type.
    if status == -errno.EINVAL:
        return 0
    return count.value if status == 0 else None


def count_engines(library: str, amdgpu_hw_ip: int) -> dict[str, int | None]:
    """Returns the kernel's count of `amdgpu_hw_ip` engines for each render
    node of HIP device `DEVICE_ID`'s GPU, by node name.

    Uses the libdrm_amdgpu bundled for the library, which the library has
    already loaded.
    """
    drm = ctypes.CDLL(str(sysdeps_dir(library) / "librocm_sysdeps_drm_amdgpu.so.1"))
    uint32_p = ctypes.POINTER(ctypes.c_uint32)
    drm.amdgpu_device_initialize.argtypes = [
        ctypes.c_int,
        uint32_p,
        uint32_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    drm.amdgpu_query_hw_ip_count.argtypes = [ctypes.c_void_p, ctypes.c_uint, uint32_p]
    drm.amdgpu_device_deinitialize.argtypes = [ctypes.c_void_p]
    counts = {}
    for node in device_render_nodes():
        try:
            counts[node.name] = query_engine_count(drm, node, amdgpu_hw_ip)
        except OSError:
            counts[node.name] = None
    return counts


def check_rocjpeg() -> str:
    """Creates and destroys a rocJPEG hardware decoder."""
    lib = load_library("rocjpeg")
    handle_p = ctypes.POINTER(ctypes.c_void_p)
    lib.rocJpegCreate.argtypes = [ctypes.c_int, ctypes.c_int, handle_p]
    lib.rocJpegDestroy.argtypes = [ctypes.c_void_p]
    lib.rocJpegGetErrorName.restype = ctypes.c_char_p

    backend_hardware = 0  # ROCJPEG_BACKEND_HARDWARE
    handle = ctypes.c_void_p()
    status = lib.rocJpegCreate(backend_hardware, DEVICE_ID, ctypes.byref(handle))
    status_name = lib.rocJpegGetErrorName(status).decode()
    # Printed before rocJpegDestroy, so the log has it if destroy crashes.
    print(f"rocJpegCreate: {status_name}", flush=True)
    if status != SUCCESS:
        # No rocJpegDestroy: after a failed create it can crash on an
        # uninitialized VA context ID (ROCm/rocm-systems#17289), and this
        # process exits next anyway.
        raise DecoderInitFailed(f"rocJpegCreate returned {status_name}")
    status = lib.rocJpegDestroy(handle)
    if status != SUCCESS:
        status_name = lib.rocJpegGetErrorName(status).decode()
        raise CheckFailed(f"rocJpegDestroy returned {status_name}")
    return f"created and destroyed a hardware decoder on HIP device {DEVICE_ID}"


def check_rocdecode() -> str:
    """Queries decoder caps, then creates and destroys a rocDecode decoder."""
    # Sizes in rocdecode.h, to catch mistakes when editing the mirrors.
    for struct, size in ((RocdecDecodeCaps, 68), (RocDecoderCreateInfo, 88)):
        if ctypes.sizeof(struct) != size:
            raise TypeError(
                f"{struct.__name__} mirror is {ctypes.sizeof(struct)} bytes, "
                f"but rocdecode.h's is {size}"
            )
    lib = load_library("rocdecode")
    lib.rocDecGetDecoderCaps.argtypes = [ctypes.POINTER(RocdecDecodeCaps)]
    lib.rocDecCreateDecoder.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(RocDecoderCreateInfo),
    ]
    lib.rocDecDestroyDecoder.argtypes = [ctypes.c_void_p]
    lib.rocDecGetErrorName.restype = ctypes.c_char_p

    def error_name(status: int) -> str:
        return lib.rocDecGetErrorName(status).decode()

    # rocDecVideoCodec, rocDecVideoChromaFormat and rocDecVideoSurfaceFormat values.
    codecs = {"HEVC": 4, "AVC": 3, "AV1": 5, "VP9": 7}
    chroma_420 = 1
    nv12 = 0
    supported: dict[str, RocdecDecodeCaps] = {}
    for name, codec in codecs.items():
        caps = RocdecDecodeCaps(
            device_id=DEVICE_ID, codec_type=codec, chroma_format=chroma_420
        )
        status = lib.rocDecGetDecoderCaps(ctypes.byref(caps))
        # Stop at the first error: later queries can return SUCCESS with
        # is_supported=0 after a failed VA-API init, which hides the failure.
        if status != SUCCESS:
            raise DecoderInitFailed(
                f"rocDecGetDecoderCaps({name}) returned {error_name(status)}"
            )
        if caps.is_supported and caps.output_format_mask & (1 << nv12):
            supported[name] = caps
    if not supported:
        raise DecoderInitFailed(
            f"rocDecGetDecoderCaps reports no 8-bit 4:2:0 decode to NV12 for "
            f"{', '.join(codecs)} on HIP device {DEVICE_ID}"
        )

    # The first supported codec, at 1280x720 clamped to its size limits.
    name, caps = next(iter(supported.items()))
    width = max(caps.min_width, min(caps.max_width, 1280))
    height = max(caps.min_height, min(caps.max_height, 720))
    info = RocDecoderCreateInfo(
        device_id=DEVICE_ID,
        width=width,
        height=height,
        num_decode_surfaces=4,
        codec_type=caps.codec_type,
        chroma_format=chroma_420,
        max_width=width,
        max_height=height,
        output_format=nv12,
    )
    handle = ctypes.c_void_p()
    create_status = lib.rocDecCreateDecoder(ctypes.byref(handle), ctypes.byref(info))
    created = (
        f"rocDecCreateDecoder({name} {width}x{height}) returned "
        f"{error_name(create_status)}"
    )
    # A failed create can still return a handle, so destroy any handle first.
    destroy_status = lib.rocDecDestroyDecoder(handle) if handle.value else None
    if create_status != SUCCESS:
        raise DecoderInitFailed(created)
    if destroy_status is None:
        raise CheckFailed(f"{created} but no decoder handle")
    if destroy_status != SUCCESS:
        raise CheckFailed(f"rocDecDestroyDecoder returned {error_name(destroy_status)}")
    return (
        f"created and destroyed a {name} {width}x{height} decoder on HIP device "
        f"{DEVICE_ID} (8-bit 4:2:0 to NV12: {', '.join(supported)})"
    )


class LibraryCheck(NamedTuple):
    """How to check a library, and the kernel engine type it decodes with."""

    run: Callable[[], str]
    engine: str
    amdgpu_hw_ip: int  # An `AMDGPU_HW_IP_*` value from libdrm's amdgpu_drm.h.


CHECKS = {
    "rocjpeg": LibraryCheck(check_rocjpeg, "VCN JPEG", amdgpu_hw_ip=8),  # VCN_JPEG
    "rocdecode": LibraryCheck(check_rocdecode, "VCN decode", amdgpu_hw_ip=6),  # VCN_DEC
}


def run_check(library: str) -> str:
    """Checks one library in this process and says what passed.

    Raises `CheckSkipped` if this machine can't run the check, and
    `CheckFailed` if the library fails it.
    """
    reason = environment_skip_reason()
    if reason:
        raise CheckSkipped(reason)
    device_count = count_hip_devices()
    check = CHECKS[library]
    try:
        result = check.run()
    except DecoderInitFailed as e:
        # Status codes can't tell a GPU without the engine from a broken VA-API
        # stack, so ask the kernel which engines HIP device 0's GPU has.
        counts = count_engines(library, check.amdgpu_hw_ip)
        if counts and all(count == 0 for count in counts.values()):
            raise CheckSkipped(
                f"HIP device {DEVICE_ID} has no {check.engine} engine: the kernel "
                f"reports none on {', '.join(counts)} ({e})"
            ) from e
        found = ", ".join(
            f"{node}: {'query failed' if count is None else count}"
            for node, count in counts.items()
        )
        raise CheckFailed(
            f"{e}. Kernel {check.engine} engine count on HIP device {DEVICE_ID}'s "
            f"render nodes: {found or 'no render node found'}. The VA-API stack in "
            f"{sysdeps_dir(library)} most likely failed to initialize; the log "
            "above says which step failed"
        ) from e
    return f"{result}; HIP sees {device_count} GPU(s)"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rocm_sdk.tests.media_init",
        description=(
            "Checks that rocJPEG or rocDecode can create a decoder from the "
            "installed packages. Exits with 0 (pass), 77 (skip) or 1 (fail)."
        ),
    )
    parser.add_argument("library", choices=list(CHECKS))
    args = parser.parse_args(argv)
    dropped = drop_environment_overrides()
    try:
        exit_code, message = EXIT_PASS, run_check(args.library)
    except CheckSkipped as e:
        exit_code, message = EXIT_SKIP, str(e)
    except CheckFailed as e:
        exit_code, message = EXIT_FAIL, str(e)
    if dropped:
        message += f" (ignored {', '.join(sorted(dropped))} from the environment)"
    print(f"{VERDICTS[exit_code]} {args.library}: {message}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
