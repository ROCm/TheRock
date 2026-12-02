#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Checks that rocJPEG and rocDecode initialize from the installed ROCm wheels.

`rocm-sdk test` only loads librocjpeg and librocdecode. Neither links libva:
both dlopen the bundled `librocm_sysdeps_va-drm.so.2` at runtime, and the
bundled libva then loads the bundled VA driver. This check creates a rocJPEG
hardware decoder and a rocDecode video decoder on HIP device 0, which runs that
whole stack: HIP init, the dlopen, `vaInitialize` with the bundled driver, and
VA config and context creation.

Each library is checked in its own child process, because both keep VA state
per process. The child's environment drops `ROCM_PATH`, every `LIBVA_*`
variable and the `LD_LIBRARY_PATH` entries outside the Python installation, so
a ROCm install or VA driver named in the environment can't make the check pass.

Linux only. Meant for CI on GPU runners, so no GPU is a failure, not a skip.
See https://github.com/ROCm/TheRock/issues/10187.
"""

import argparse
import ctypes
import os
import signal
import subprocess
import sys
from pathlib import Path

import rocm_sdk

DEVICE_ID = 0
CHILD_TIMEOUT_SECONDS = 60
SUCCESS = 0  # hipSuccess, ROCJPEG_STATUS_SUCCESS and ROCDEC_SUCCESS
ROCJPEG_STATUS_HW_JPEG_DECODER_NOT_SUPPORTED = -10
# Decoder size to create, clamped to the limits rocDecGetDecoderCaps reports.
DECODER_WIDTH, DECODER_HEIGHT = 1280, 720


class InitCheckError(RuntimeError):
    """Raised when a HIP, rocJPEG or rocDecode call fails."""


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


# Sizes of these structs in rocdecode.h, to catch mistakes when editing the mirrors.
STRUCT_SIZES = {RocdecDecodeCaps: 68, RocDecoderCreateInfo: 88}


def load_library(shortname: str) -> ctypes.CDLL:
    return ctypes.CDLL(str(rocm_sdk.find_libraries(shortname)[0]))


def va_init_hint(shortname: str) -> str:
    """Says where to look when a library fails to initialize VA-API."""
    sysdeps = rocm_sdk.find_libraries(shortname)[0].parent / "rocm_sysdeps" / "lib"
    return (
        f"HIP sees the GPU, so the VA-API stack in {sysdeps} most likely failed "
        "to initialize; the log above says which step failed"
    )


def count_hip_devices() -> int:
    """Returns how many GPUs HIP sees, and raises if it sees none."""
    hip = load_library("amdhip64")
    hip.hipGetErrorName.restype = ctypes.c_char_p
    count = ctypes.c_int(0)
    error = hip.hipGetDeviceCount(ctypes.byref(count))
    if error != SUCCESS or count.value == 0:
        raise InitCheckError(
            f"no GPU visible to HIP: hipGetDeviceCount returned "
            f"{hip.hipGetErrorName(error).decode()} and {count.value} devices. "
            "Run on a GPU runner, in a container with /dev/kfd and /dev/dri, and "
            "check that HIP_VISIBLE_DEVICES or ROCR_VISIBLE_DEVICES don't hide it."
        )
    return count.value


def check_rocjpeg() -> str:
    """Creates and destroys a rocJPEG hardware decoder handle."""
    lib = load_library("rocjpeg")
    handle_p = ctypes.POINTER(ctypes.c_void_p)
    lib.rocJpegCreate.argtypes = [ctypes.c_int, ctypes.c_int, handle_p]
    lib.rocJpegDestroy.argtypes = [ctypes.c_void_p]
    lib.rocJpegGetErrorName.restype = ctypes.c_char_p

    backend_hardware = 0  # ROCJPEG_BACKEND_HARDWARE
    handle = ctypes.c_void_p()
    status = lib.rocJpegCreate(backend_hardware, DEVICE_ID, ctypes.byref(handle))
    status_name = lib.rocJpegGetErrorName(status).decode()
    print(f"rocJpegCreate: {status_name}", flush=True)
    if status != SUCCESS:
        # No rocJpegDestroy: after a failed create it can crash on an
        # uninitialized VA context id (ROCm/rocm-systems#17289), and this
        # process exits next anyway.
        if status == ROCJPEG_STATUS_HW_JPEG_DECODER_NOT_SUPPORTED:
            hint = "The GPU reports no hardware JPEG decoder"
        else:
            hint = va_init_hint("rocjpeg")
        raise InitCheckError(f"rocJpegCreate returned {status_name}. {hint}.")
    status = lib.rocJpegDestroy(handle)
    if status != SUCCESS:
        status_name = lib.rocJpegGetErrorName(status).decode()
        raise InitCheckError(f"rocJpegDestroy returned {status_name}")
    return f"created and destroyed a hardware decoder on HIP device {DEVICE_ID}"


def check_rocdecode() -> str:
    """Queries decoder caps, then creates and destroys a rocDecode decoder."""
    for struct, size in STRUCT_SIZES.items():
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
            raise InitCheckError(
                f"rocDecGetDecoderCaps({name}) returned {error_name(status)}. "
                f"{va_init_hint('rocdecode')}."
            )
        if caps.is_supported and caps.output_format_mask & (1 << nv12):
            supported[name] = caps
    if not supported:
        raise InitCheckError(
            f"HIP device {DEVICE_ID} reports no {', '.join(codecs)} 8-bit 4:2:0 "
            "decode to NV12; check that the runner's GPU has a VCN decoder"
        )

    name, caps = next(iter(supported.items()))
    width = max(caps.min_width, min(caps.max_width, DECODER_WIDTH))
    height = max(caps.min_height, min(caps.max_height, DECODER_HEIGHT))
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
    if not handle.value:
        raise InitCheckError(f"{created} and no handle")
    # A failed create can still return a handle, so destroy it before checking.
    destroy_status = lib.rocDecDestroyDecoder(handle)
    if create_status != SUCCESS:
        raise InitCheckError(created)
    if destroy_status != SUCCESS:
        raise InitCheckError(
            f"rocDecDestroyDecoder returned {error_name(destroy_status)}"
        )
    return (
        f"created and destroyed a {name} {width}x{height} decoder on HIP device "
        f"{DEVICE_ID} (8-bit 4:2:0 to NV12: {', '.join(supported)})"
    )


CHECKS = {"rocjpeg": check_rocjpeg, "rocdecode": check_rocdecode}


def child_environment() -> dict[str, str]:
    """Returns this process's environment without what could point the
    libraries at another ROCm install or VA driver.

    LD_LIBRARY_PATH entries inside the Python installation stay, because
    actions/setup-python's interpreters load their shared libpython from there.
    """
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in ("ROCM_PATH", "LD_LIBRARY_PATH")
        and not name.startswith("LIBVA_")
    }
    python_root = Path(sys.base_prefix).resolve()
    kept = [
        entry
        for entry in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
        if entry and Path(entry).resolve().is_relative_to(python_root)
    ]
    if kept:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(kept)
    # rocJPEG logs why VA-API init failed at its error level, hidden by default.
    env.setdefault("ROCJPEG_LOG_LEVEL", "1")
    return env


def run_child(library: str) -> bool:
    """Checks one library in a fresh child process and prints PASS or FAIL.

    The child writes straight to this process's stdout and stderr, so its
    library logs and result appear in order above the verdict.
    """
    env = child_environment()
    script = str(Path(__file__).resolve())
    print(f"--- {library}", flush=True)
    try:
        returncode = subprocess.run(
            [sys.executable, "-I", "-B", script, "--child", library],
            env=env,
            stdin=subprocess.DEVNULL,
            timeout=CHILD_TIMEOUT_SECONDS,
        ).returncode
    except subprocess.TimeoutExpired:
        print(f"FAIL {library}: timed out after {CHILD_TIMEOUT_SECONDS} s", flush=True)
        return False
    if returncode == 0:
        print(f"PASS {library}", flush=True)
        return True
    if returncode < 0:
        signum = -returncode
        outcome = f"killed by signal {signum} ({signal.strsignal(signum)})"
    else:
        outcome = f"exit code {returncode}"
    print(f"FAIL {library}: {outcome}; see the output above", flush=True)
    return False


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    # Internal: the parent runs each library's check in a child with --child.
    parser.add_argument("--child", choices=list(CHECKS), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if sys.platform != "linux":
        parser.error("this check runs on Linux only")
    if not args.child:
        passed = [run_child(library) for library in CHECKS]
        return 0 if all(passed) else 1
    try:
        device_count = count_hip_devices()
        print(f"{CHECKS[args.child]()}; HIP sees {device_count} GPU(s)", flush=True)
    except InitCheckError as e:
        print(f"{args.child}: {e}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
