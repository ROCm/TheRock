# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Builds and runs hipThreads example apps against pre-built TheRock artifacts.

Unlike test_hipthreads.py (which runs the lit unit-test suite), this script
exercises the public consumer path: it configures each example with
find_package(hipthreads) / find_package(rocthrust) against the packaged ROCm
artifact, builds it, runs it, and checks for a clean exit plus an expected
output marker. This catches breakage in the installed CMake package and headers
that the unit tests do not.

The example sources are packaged in the `test` artifact (HIPTHREADS_COPY_TO_BUILD
copies the source tree, including examples/, into the build dir which the test
artifact globs as hipthreads/**/*).
"""

import ctypes
import json
import logging
import os
import platform
import shlex
import subprocess
from pathlib import Path

from libhipcxx_utils import (
    get_gpu_architecture_portable,
    prepend_env_path,
)

THEROCK_BIN_DIR = os.getenv("THEROCK_BIN_DIR")
OUTPUT_ARTIFACTS_DIR = os.getenv("OUTPUT_ARTIFACTS_DIR")
SCRIPT_DIR = Path(__file__).resolve().parent
THEROCK_DIR = SCRIPT_DIR.parent.parent.parent

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# Each example: where it lives under <artifacts>/hipthreads/examples, the binary
# name produced, the argv to run it with, and a substring expected on stdout.
# stdout is captured to a file (the raytracer emits a multi-million-line PPM) and
# scanned for the marker.
EXAMPLES = [
    {
        "name": "saxpy",
        "subdir": "saxpy/step3-simdize",
        "binary": "saxpy",
        "args": [],
        "marker": "Time to run saxpy(",
    },
    {
        "name": "inOneWeekend",
        "subdir": "InOneWeekendRaytracer/step4-simdize",
        "binary": "inOneWeekend",
        "args": [],
        "marker": "P3",
    },
    {
        # Pass an explicit matrix path so spmm runs ONE tiny matrix instead of its
        # default pair (the other default matrices are LFS files that CI does not
        # `git lfs pull`). test_general.mtx is committed as plain text (exempted
        # from the *.mtx LFS rule in .gitattributes); the path is relative to the
        # example dir, which is run_example's cwd.
        "name": "spmm",
        "subdir": "sparse-mat-mul/step3-hipthread-port",
        "binary": "spmm",
        "args": ["../data/test_general.mtx"],
        "marker": "Time(",
    },
]

# Per-example wall-clock cap. The examples run at full benchmark sizes, so keep this
# comfortably under the job timeout in fetch_test_configurations.py.
RUN_TIMEOUT_SECONDS = 1800

IS_WINDOWS = platform.system() == "Windows"
EXE_SUFFIX = ".exe" if IS_WINDOWS else ""


def set_dll_directory(path: str | None) -> None:
    """Add a DLL search dir ahead of System32.

    PATH can't override a stale amdhip64_7.dll in System32; SetDllDirectoryW can,
    without copying DLLs into the artifact (TheRock#7132). None restores default.
    """
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.SetDllDirectoryW.argtypes = [ctypes.c_wchar_p]
    kernel32.SetDllDirectoryW.restype = ctypes.c_bool
    if not kernel32.SetDllDirectoryW(path):
        raise ctypes.WinError(ctypes.get_last_error())


def load_rocm_version() -> str:
    """Loads the rocm-version from the repository's version.json file."""
    version_file = THEROCK_DIR / "version.json"
    logging.info(f"Loading ROCm version from: {version_file}")
    with open(version_file, "rt") as f:
        loaded_file = json.load(f)
        return loaded_file["rocm-version"]


def build_environment() -> dict:
    """Returns an environment dict configured for hipcc + ROCm from the artifact."""
    environ_vars = os.environ.copy()

    environ_vars["ROCM_PATH"] = str(OUTPUT_ARTIFACTS_PATH)
    environ_vars["HIP_DEVICE_LIB_PATH"] = str(
        OUTPUT_ARTIFACTS_PATH / "lib/llvm/amdgcn/bitcode/"
    )
    environ_vars["HIP_PATH"] = str(OUTPUT_ARTIFACTS_PATH)
    environ_vars["CMAKE_PREFIX_PATH"] = str(OUTPUT_ARTIFACTS_PATH)
    environ_vars["HIP_PLATFORM"] = "amd"
    environ_vars["ROCM_VERSION"] = str(ROCM_VERSION)
    environ_vars["CMAKE_GENERATOR"] = "Ninja"

    prepend_env_path(environ_vars, "PATH", str(THEROCK_BIN_PATH))
    if IS_WINDOWS:
        # ROCm DLLs live in bin/ on Windows; PATH is also the DLL search path.
        prepend_env_path(environ_vars, "PATH", str(OUTPUT_ARTIFACTS_PATH / "bin"))
    else:
        prepend_env_path(
            environ_vars, "LD_LIBRARY_PATH", str(OUTPUT_ARTIFACTS_PATH / "lib")
        )
    return environ_vars


def configure_and_build(example: dict, gpu_arch: str, environ_vars: dict) -> Path:
    """Configures + builds one example; returns the built binary path.

    NOTE: This compiles on the (GPU) test runner rather than in the build stage.
    Normally these wrappers should only run pre-built binaries, but the hipThreads
    artifact is TARGET_NEUTRAL: libhipthreads.a is arch-independent, whereas an
    example executable embeds device code for a specific gfx arch. Pre-building the
    examples would therefore make the artifact target-specific (per-arch binaries).
    Tracked for future releases: once hipThreads ships a shared library, move example
    compilation into the build stage as a target-specific test artifact.
    """
    source_dir = EXAMPLES_ROOT / example["subdir"]
    if not source_dir.exists():
        raise FileNotFoundError(f"Example source dir not found: {source_dir}")

    build_dir = source_dir / "build"
    llvm_bin = OUTPUT_ARTIFACTS_PATH / "lib" / "llvm" / "bin"
    clang = llvm_bin / f"clang{EXE_SUFFIX}"
    clangxx = llvm_bin / f"clang++{EXE_SUFFIX}"

    configure_cmd = [
        "cmake",
        "-B",
        str(build_dir),
        "-S",
        str(source_dir),
        "-GNinja",
        f"-DCMAKE_PREFIX_PATH={OUTPUT_ARTIFACTS_PATH}",
        # The examples are project(... LANGUAGES CXX HIP). Pin BOTH the CXX and
        # HIP compilers to the ROCm clang from the artifact. Otherwise CMake
        # picks the system C++ compiler for CXX (e.g. clang-18 at /usr/bin/c++)
        # while HIP uses ROCm clang, and the final link fails looking for the
        # system toolchain's compiler-rt (libclang_rt.builtins) which isn't
        # installed in the CI container.
        f"-DCMAKE_C_COMPILER={clang.as_posix()}",
        f"-DCMAKE_CXX_COMPILER={clangxx.as_posix()}",
        f"-DCMAKE_HIP_COMPILER={clangxx.as_posix()}",
        f"-DCMAKE_HIP_ARCHITECTURES={gpu_arch}",
        # The packaged hipthreads.lib is built Release (dynamic CRT, msvcrt,
        # _ITERATOR_DEBUG_LEVEL=0). Pin the examples to Release too: without an
        # explicit build type the Windows/Ninja default links the debug CRT
        # (msvcrtd, _ITERATOR_DEBUG_LEVEL=2) and lld-link /failifmismatch aborts.
        # Matches the documented per-example Windows build command.
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if IS_WINDOWS:
        # clang needs the MSVC resource compiler for the CXX language on Windows.
        configure_cmd.append("-DCMAKE_RC_COMPILER=rc.exe")
    logging.info(f"++ Configure [{example['name']}]$ {shlex.join(configure_cmd)}")
    subprocess.run(configure_cmd, check=True, env=environ_vars)

    build_cmd = ["cmake", "--build", str(build_dir)]
    logging.info(f"++ Build [{example['name']}]$ {shlex.join(build_cmd)}")
    subprocess.run(build_cmd, check=True, env=environ_vars)

    binary = build_dir / "bin" / f"{example['binary']}{EXE_SUFFIX}"
    if not binary.exists():
        raise FileNotFoundError(f"Built binary not found: {binary}")

    return binary


def run_example(example: dict, binary: Path, environ_vars: dict) -> None:
    """Runs one example; requires exit 0 and the expected output marker."""
    build_dir = binary.parent.parent
    stdout_path = build_dir / f"{example['name']}.stdout.log"

    cmd = [str(binary), *example["args"]]
    logging.info(f"++ Run [{example['name']}]$ {shlex.join(cmd)}")
    with open(stdout_path, "wt") as stdout_file:
        # cwd = source dir so any relative paths in the example resolve as it
        # expects when run from its own directory.
        result = subprocess.run(
            cmd,
            cwd=EXAMPLES_ROOT / example["subdir"],
            stdout=stdout_file,
            stderr=subprocess.STDOUT,
            env=environ_vars,
            timeout=RUN_TIMEOUT_SECONDS,
        )

    if result.returncode != 0:
        logging.error(f"{example['name']} exited with code {result.returncode}")
        _dump_tail(stdout_path)
        raise subprocess.CalledProcessError(result.returncode, cmd)

    marker = example["marker"]
    if not _file_contains(stdout_path, marker):
        logging.error(f"{example['name']} output missing marker {marker!r}")
        _dump_tail(stdout_path)
        raise RuntimeError(f"{example['name']}: expected marker {marker!r} not found")

    logging.info(f"PASS: {example['name']} (exit 0, found marker {marker!r})")


# ---------------------------------------------------------------------------
# TEMP DEBUG for rocm-libraries#16625 (inOneWeekend SIGSEGV on gfx120X desktop
# runners). Not for merge.
# ---------------------------------------------------------------------------

SEGV_PROBE_SRC = r"""
#define _GNU_SOURCE
#include <execinfo.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char maps_buf[8 << 20];

static void dump_maps_near(unsigned long addr) {
    int fd = open("/proc/self/maps", O_RDONLY);
    if (fd < 0) return;
    size_t len = 0; ssize_t r;
    while (len < sizeof(maps_buf) - 1 &&
           (r = read(fd, maps_buf + len, sizeof(maps_buf) - 1 - len)) > 0) len += r;
    close(fd);
    maps_buf[len] = 0;
    const unsigned long win = 64ul << 20;
    int total = 0, containing = 0;
    char out[512];
    for (char *line = maps_buf; line && *line;) {
        char *nl = strchr(line, '\n');
        if (nl) *nl = 0;
        unsigned long lo = strtoul(line, NULL, 16);
        char *dash = strchr(line, '-');
        unsigned long hi = dash ? strtoul(dash + 1, NULL, 16) : lo;
        total++;
        int in = addr >= lo && addr < hi;
        containing |= in;
        if (in || (addr + win > lo && addr < hi + win)) {
            int n = snprintf(out, sizeof out, "[segv-probe] %s %s\n", in ? "HIT " : "near", line);
            write(2, out, n);
        }
        line = nl ? nl + 1 : NULL;
    }
    int n = snprintf(out, sizeof out, "[segv-probe] maps: %d entries, fault addr %s mapped\n",
                     total, containing ? "IS" : "is NOT");
    write(2, out, n);
}

static void handler(int sig, siginfo_t *si, void *uc) {
    (void)uc;
    char buf[256];
    int n = snprintf(buf, sizeof buf, "\n[segv-probe] pid %d tid %ld signal %d si_code %d si_addr %p\n",
                     getpid(), (long)gettid(), sig, si->si_code, si->si_addr);
    write(2, buf, n);
    void *bt[64];
    int k = backtrace(bt, 64);
    backtrace_symbols_fd(bt, k, 2);
    if (sig != SIGABRT) dump_maps_near((unsigned long)si->si_addr);
    signal(sig, SIG_DFL);
    raise(sig);
}

__attribute__((constructor)) static void install(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO | SA_RESETHAND;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    sigaction(SIGABRT, &sa, NULL);
}
"""


def _sh(cmd: str) -> None:
    """Runs a diagnostic shell command and logs its output; never fails."""
    try:
        out = subprocess.run(
            ["bash", "-c", cmd], capture_output=True, text=True, timeout=120
        )
        text = (out.stdout + out.stderr).strip()
    except Exception as e:  # noqa: BLE001 - diagnostics must not abort the job
        text = f"<failed: {e}>"
    logging.info(f"[diag] $ {cmd}\n{text}")


def dump_runner_facts(environ_vars: dict) -> None:
    rocminfo = OUTPUT_ARTIFACTS_PATH / "bin" / "rocminfo"
    for cmd in [
        "hostname; uname -a; cat /proc/cmdline",
        "cat /sys/module/amdgpu/version 2>/dev/null; modinfo -F version amdgpu 2>/dev/null",
        "grep -m1 'model name' /proc/cpuinfo; nproc; free -g | head -2; ulimit -a",
        "env | grep -E '^(ROCR|HIP|HSA|GPU|AMD|DEBUG_CLR|KUBE)' | sort",
        # BAR sizes without lspci: resource file is 'start end flags' per BAR.
        "for c in /sys/class/drm/card*; do [[ $c =~ card[0-9]+$ ]] || continue; d=$c/device; echo \"== $d $(cat $d/vendor) $(cat $d/device) rev $(cat $d/revision 2>/dev/null)\";"
        " i=0; while read s e f; do if (( e > s )); then echo \"  BAR$i size $(( (e - s + 1) >> 20 )) MiB\"; fi; i=$((i+1)); done < $d/resource;"
        " for f in mem_info_vram_total mem_info_vis_vram_total mem_info_gtt_total; do echo \"  $f $(cat $d/$f 2>/dev/null)\"; done; done",
        "lspci -nn 2>/dev/null | grep -iE 'vga|display'",
        f"{rocminfo} 2>&1 | grep -E '^\\s+(Name|Marketing Name|Uuid|Compute Unit):' | head -20",
        "cat /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null | grep -E 'gfx_target_version|simd_count|local_mem_size|drm_render_minor'",
    ]:
        _sh(cmd)


def build_segv_probe(environ_vars: dict) -> Path | None:
    out_dir = OUTPUT_ARTIFACTS_PATH / "hipthreads" / "debug16625"
    out_dir.mkdir(parents=True, exist_ok=True)
    src = out_dir / "segv_probe.c"
    lib = out_dir / "libsegv_probe.so"
    src.write_text(SEGV_PROBE_SRC)
    clang = OUTPUT_ARTIFACTS_PATH / "lib" / "llvm" / "bin" / "clang"
    res = subprocess.run(
        [str(clang), "-O1", "-g", "-shared", "-fPIC", "-o", str(lib), str(src)],
        capture_output=True,
        text=True,
        env=environ_vars,
    )
    if res.returncode != 0:
        logging.warning(f"[diag] segv probe build failed:\n{res.stdout}{res.stderr}")
        return None
    return lib


DEBUG_RUN_TIMEOUT_SECONDS = 120


def run_variant(example: dict, binary: Path, env: dict, tag: str, log_filter=None):
    """Runs one example variant; returns (rc, marker_found). Never raises."""
    log_path = binary.parent.parent / f"{example['name']}.{tag}.log"
    cmd = [str(binary), *example["args"]]
    logging.info(f"++ Run [{example['name']}:{tag}]$ {shlex.join(cmd)}")
    with open(log_path, "wt") as f:
        proc = subprocess.Popen(
            cmd,
            cwd=EXAMPLES_ROOT / example["subdir"],
            stdout=f,
            stderr=subprocess.STDOUT,
            env=env,
        )
        try:
            rc = proc.wait(timeout=DEBUG_RUN_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            logging.error(
                f"[diag] {example['name']}:{tag} HUNG > {DEBUG_RUN_TIMEOUT_SECONDS}s, "
                f"pid {proc.pid}; collecting stacks"
            )
            _sh(f"cat /proc/{proc.pid}/status | grep -E 'State|Threads'; "
                f"for t in /proc/{proc.pid}/task/*; do echo \"$t $(cat $t/comm) $(cat $t/wchan 2>/dev/null)\"; cat $t/stack 2>/dev/null | head -12; done")
            _sh(f"command -v gdb && timeout 90 gdb -p {proc.pid} -batch -nx "
                f"-ex 'set pagination off' -ex 'thread apply all bt 20' 2>&1 | tail -200 "
                f"|| echo 'no gdb'")
            proc.send_signal(6)  # SIGABRT -> probe prints a backtrace
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            rc = "timeout"
    found = rc == 0 and _file_contains(log_path, example["marker"])
    logging.info(f"[diag] {example['name']}:{tag} rc={rc} marker={found}")
    if rc != 0:
        # The raytracer writes a multi-million-line PPM to stdout; only show
        # non-pixel lines (probe output, runtime errors, HSA fault reports).
        with open(log_path, "rt", errors="replace") as lf:
            lines = [
                l for l in lf
                if not l[:1].isdigit() or "[segv-probe]" in l
            ]
        if log_filter:
            lines = log_filter(lines)
        logging.error(
            f"---- {example['name']}:{tag} non-PPM output (last 300) ----\n"
            + "".join(lines[-300:])
        )
    return rc, found


def debug_example(example: dict, binary: Path, environ_vars: dict, probe) -> list:
    """Runs the debug variants for one example; returns [(name:tag, rc, ok)]."""

    def env_with(**kw):
        e = dict(environ_vars)
        if probe:
            e["LD_PRELOAD"] = str(probe)
        e.update({k: str(v) for k, v in kw.items()})
        return e

    def amd_log_filter(lines):
        keep = [l for l in lines if "Signal pool" in l or "ROCclr version" in l]
        return keep + ["...\n"] + lines[-300:]

    variants = [
        ("default-1", env_with(), None),
        ("default-2", env_with(), None),
        ("default-3", env_with(), None),
        ("devsignals0-1", env_with(DEBUG_CLR_DEV_SIGNALS=0), None),
        ("devsignals0-2", env_with(DEBUG_CLR_DEV_SIGNALS=0), None),
        ("amdlog4", env_with(AMD_LOG_LEVEL=4), amd_log_filter),
    ]
    if example["name"] != "inOneWeekend":
        variants = [v for v in variants if v[0] in ("default-1", "devsignals0-1")]
    results = []
    hung = False
    for tag, env, filt in variants:
        if hung and tag.startswith("default"):
            continue  # one hang per example is enough; keep the job under its timeout
        rc, found = run_variant(example, binary, env, tag, filt)
        hung |= rc == "timeout"
        results.append((f"{example['name']}:{tag}", rc, found))
    return results


def _file_contains(path: Path, needle: str) -> bool:
    with open(path, "rt", errors="replace") as f:
        for line in f:
            if needle in line:
                return True
    return False


def _dump_tail(path: Path, lines: int = 40) -> None:
    try:
        with open(path, "rt", errors="replace") as f:
            tail = f.readlines()[-lines:]
        logging.error("---- last output ----\n%s", "".join(tail))
    except OSError:
        pass


if OUTPUT_ARTIFACTS_DIR is None or THEROCK_BIN_DIR is None:
    raise EnvironmentError("OUTPUT_ARTIFACTS_DIR and THEROCK_BIN_DIR must both be set.")

OUTPUT_ARTIFACTS_PATH = Path(OUTPUT_ARTIFACTS_DIR).resolve()
THEROCK_BIN_PATH = Path(THEROCK_BIN_DIR).resolve()
EXAMPLES_ROOT = OUTPUT_ARTIFACTS_PATH / "hipthreads" / "examples"

ROCM_VERSION = load_rocm_version()
logging.info(f"ROCm version: {ROCM_VERSION}")

# offload-arch must resolve a CONCRETE arch (e.g. gfx1100) for
# -DCMAKE_HIP_ARCHITECTURES. The AMDGPU_FAMILIES env var is unsuitable here: for
# the gfx110X testers it holds the wildcard family "gfx110X-all", which is not a
# compilable target. So we probe offload-arch like libhipcxx does. On Windows
# offload-arch.exe loads ROCm DLLs from PATH, which is also the DLL search path,
# so prepend the artifact bin/ dir before probing (see TheRock #2019, mirrored in
# test_sanity.py) or detection returns None.
if IS_WINDOWS:
    os.environ["PATH"] = (
        str(OUTPUT_ARTIFACTS_PATH / "bin") + os.pathsep + os.environ.get("PATH", "")
    )
    # Select the artifact HIP runtime ahead of System32 for every child we spawn
    # (offload-arch, cmake/clang, the examples). See set_dll_directory.
    set_dll_directory(str(OUTPUT_ARTIFACTS_PATH / "bin"))

gpu_arch = get_gpu_architecture_portable(OUTPUT_ARTIFACTS_DIR)
if not gpu_arch:
    # offload-arch can transiently fail (e.g. "no ROCm-capable device detected");
    # fall back to the first concrete target from AMDGPU_TARGETS, which CI sets to
    # a comma-separated list of compilable arches (e.g. gfx1100,gfx1101,...).
    amdgpu_targets = os.getenv("AMDGPU_TARGETS", "")
    gpu_arch = amdgpu_targets.split(",")[0].strip()
    if gpu_arch:
        logging.warning(
            f"offload-arch probe failed; using AMDGPU_TARGETS[0]={gpu_arch}"
        )
logging.info(f"++ Detected GPU architecture: {gpu_arch}")
if not gpu_arch:
    raise RuntimeError(
        "Could not detect GPU architecture (offload-arch and AMDGPU_TARGETS both empty)."
    )

if not EXAMPLES_ROOT.exists():
    raise FileNotFoundError(
        f"Examples not found at {EXAMPLES_ROOT}. The hipthreads test artifact "
        "must be fetched (HIPTHREADS_COPY_TO_BUILD packages examples/)."
    )

environ_vars = build_environment()
logging.info(f"ROCM_PATH: {environ_vars['ROCM_PATH']}")
logging.info(f"EXAMPLES_ROOT: {EXAMPLES_ROOT}")

if IS_WINDOWS:
    for example in EXAMPLES:
        binary = configure_and_build(example, gpu_arch, environ_vars)
        run_example(example, binary, environ_vars)
else:
    # TEMP #16625: build everything first, run inOneWeekend first (saxpy was
    # seen hanging on CS-RORDMZ-DT83), never fail fast, summarize at the end.
    dump_runner_facts(environ_vars)
    probe = build_segv_probe(environ_vars)
    binaries = {e["name"]: configure_and_build(e, gpu_arch, environ_vars) for e in EXAMPLES}
    order = sorted(EXAMPLES, key=lambda e: e["name"] != "inOneWeekend")
    all_results = []
    for example in order:
        all_results += debug_example(example, binaries[example["name"]], environ_vars, probe)
    logging.info(
        "[diag] ===== summary =====\n"
        + "\n".join(f"  {t:28s} rc={rc!s:8s} marker={m}" for t, rc, m in all_results)
    )
    if not all(m for t, _, m in all_results if ":default" in t):
        raise RuntimeError("default runs failed (see [diag] output)")

logging.info("All hipThreads example apps built and ran successfully.")
