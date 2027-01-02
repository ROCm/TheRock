#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Checks that OpenBLAS does not waste CPU time when several threads call it.

OpenBLAS runs one multithreaded call at a time. Callers that wait for their turn,
and the idle OpenMP workers of earlier callers, must sleep: if they spin, they
take CPUs from the call that runs, and a few concurrent callers are 30x slower
or worse. See patches/third-party/host-blas.

The checks measure CPU time used while there is nothing to compute, not speed,
so a busy machine cannot make them fail.
"""

import argparse
import ctypes
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

ROW_MAJOR = 101
NO_TRANS = 111
SIZE = 1024  # Large enough for OpenBLAS to use several threads, in dgemv too.
WAIT_SECONDS = 1.0
IDLE_SECONDS = 0.1  # Shorter than libomp's default spin time of 200 ms.
MAX_CPU_FRACTION = 0.2

DOJOB = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
THREADS_CALLBACK = ctypes.CFUNCTYPE(
    None,
    ctypes.c_int,
    DOJOB,
    ctypes.c_int,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_int,
)


class OpenBlas:
    """The few OpenBLAS functions the checks need."""

    def __init__(self, library: Path) -> None:
        self._lib = ctypes.CDLL(str(library))
        self._lib.openblas_set_num_threads.argtypes = [ctypes.c_int]
        self._lib.openblas_set_threads_callback_function.argtypes = [ctypes.c_void_p]
        # blasint is 4 or 8 bytes wide, depending on the build. Small values
        # passed as 8 bytes are right for both on the 64-bit Linux ABIs.
        blasint, double, pointer = ctypes.c_int64, ctypes.c_double, ctypes.c_void_p
        self._lib.cblas_dgemm.argtypes = (
            [ctypes.c_int] * 3
            + [blasint] * 3
            + [double, pointer, blasint, pointer, blasint]
            + [double, pointer, blasint]
        )
        self._lib.cblas_dgemv.argtypes = (
            [ctypes.c_int] * 2
            + [blasint] * 2
            + [double, pointer, blasint, pointer, blasint]
            + [double, pointer, blasint]
        )

    def set_num_threads(self, count: int) -> None:
        self._lib.openblas_set_num_threads(count)

    def set_threads_callback(self, callback: object | None) -> None:
        self._lib.openblas_set_threads_callback_function(
            ctypes.cast(callback, ctypes.c_void_p) if callback else None
        )

    def dgemm(self) -> None:
        """Multiplies two matrices of ones and checks the product."""
        ones = (ctypes.c_double * (SIZE * SIZE))(*([1.0] * (SIZE * SIZE)))
        out = (ctypes.c_double * (SIZE * SIZE))()
        # fmt: off
        self._lib.cblas_dgemm(
            ROW_MAJOR, NO_TRANS, NO_TRANS, SIZE, SIZE, SIZE,
            1.0, ones, SIZE, ones, SIZE, 0.0, out, SIZE,
        )
        # fmt: on
        if out[0] != SIZE or out[SIZE * SIZE - 1] != SIZE:
            raise AssertionError(f"dgemm: got {out[0]}, expected {SIZE}")

    def dgemv(self) -> None:
        """Multiplies a matrix of ones with a vector of ones."""
        ones = (ctypes.c_double * (SIZE * SIZE))(*([1.0] * (SIZE * SIZE)))
        out = (ctypes.c_double * SIZE)()
        # fmt: off
        self._lib.cblas_dgemv(
            ROW_MAJOR, NO_TRANS, SIZE, SIZE,
            1.0, ones, SIZE, ones, 1, 0.0, out, 1,
        )
        # fmt: on
        if out[0] != SIZE or out[SIZE - 1] != SIZE:
            raise AssertionError(f"dgemv: got {out[0]}, expected {SIZE}")


def measure_waiting_caller(blas: OpenBlas, call: Callable[[], None]) -> float:
    """Returns the CPU seconds `call` uses while another call holds OpenBLAS.

    A threads callback keeps the first call inside OpenBLAS for WAIT_SECONDS
    without using any CPU, so what is left is the second caller's waiting.
    """
    held = threading.Event()
    release = threading.Event()

    @THREADS_CALLBACK
    def run_jobs(
        _sync: int, dojob: DOJOB, count: int, size: int, data: int, arg: int
    ) -> None:
        if not held.is_set():
            held.set()
            release.wait()
        # The jobs of one product wait for each other, so they need a thread each.
        jobs = [
            threading.Thread(target=dojob, args=(i, data + i * size, arg))
            for i in range(count)
        ]
        for job in jobs:
            job.start()
        for job in jobs:
            job.join()

    errors: list[Exception] = []

    def run(work: Callable[[], None]) -> None:
        try:
            work()
        except Exception as error:
            errors.append(error)

    blas.set_num_threads(2)
    blas.set_threads_callback(run_jobs)
    holder = threading.Thread(target=run, args=(blas.dgemm,))
    holder.start()
    if not held.wait(timeout=60):
        raise AssertionError("the first dgemm did not run its jobs in parallel")
    waiter = threading.Thread(target=run, args=(call,))
    waiter.start()
    # Let the second caller prepare its operands and reach the wait.
    time.sleep(WAIT_SECONDS)
    before = time.process_time()
    time.sleep(WAIT_SECONDS)
    used = time.process_time() - before
    still_waiting = waiter.is_alive()
    release.set()
    holder.join()
    waiter.join()
    blas.set_threads_callback(None)
    if errors:
        raise errors[0]
    if not still_waiting:
        raise AssertionError("the second call did not wait for the first one")
    return used


def measure_idle_workers(blas: OpenBlas) -> float:
    """Returns the CPU seconds idle workers use after two threads took turns."""
    blas.set_num_threads(4)
    turn = threading.Barrier(2)
    done = threading.Event()

    def other_caller() -> None:
        for _ in range(2):
            blas.dgemm()
            turn.wait()
            turn.wait()
        done.wait()  # Its OpenMP workers belong to this thread: keep it alive.

    other = threading.Thread(target=other_caller)
    other.start()
    for _ in range(2):
        turn.wait()
        blas.dgemm()
        turn.wait()
    before = time.process_time()
    time.sleep(IDLE_SECONDS)
    used = time.process_time() - before
    done.set()
    other.join()
    return used


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("library", type=Path, help="OpenBLAS shared library to check")
    args = parser.parse_args(argv)
    blas = OpenBlas(args.library)

    results = [
        ("idle workers", measure_idle_workers(blas), IDLE_SECONDS),
        ("waiting dgemm", measure_waiting_caller(blas, blas.dgemm), WAIT_SECONDS),
        ("waiting dgemv", measure_waiting_caller(blas, blas.dgemv), WAIT_SECONDS),
    ]
    failed = False
    for name, used, elapsed in results:
        ok = used <= MAX_CPU_FRACTION * elapsed
        failed |= not ok
        print(
            f"{'ok  ' if ok else 'FAIL'} {name}: {used:.3f} s of CPU time "
            f"in {elapsed:.1f} s with nothing to compute"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
