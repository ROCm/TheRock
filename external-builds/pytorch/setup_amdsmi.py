#!/usr/bin/env python
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Make the amdsmi Python module from rocm-sdk-core importable.

rocm-sdk-core ships the amdsmi Python module under ``share/amd_smi`` but does
not put it on ``sys.path``. Without it, torch falls back to HIP-initializing
device counting, which breaks ``test_cuda_nvml_based_avail``. This mirrors
upstream PyTorch's ``.ci/docker/common/install_amdsmi.sh``.

Run it with the Python environment that has rocm-sdk-core installed::

    python external-builds/pytorch/setup_amdsmi.py
"""

import importlib
import subprocess
import sys
import sysconfig
from pathlib import Path


def write_amdsmi_pth(site_packages: Path) -> Path:
    """Write ``amdsmi.pth`` into ``site_packages`` pointing at rocm-sdk-core's
    ``share/amd_smi`` and return its path."""
    from rocm_sdk._dist_info import ALL_PACKAGES

    core = importlib.import_module(ALL_PACKAGES["core"].get_py_package_name())
    amdsmi_dir = Path(core.__file__).parent / "share" / "amd_smi"
    pth_file = site_packages / "amdsmi.pth"
    pth_file.write_text(f"{amdsmi_dir}\n")
    return pth_file


def main() -> None:
    pth_file = write_amdsmi_pth(Path(sysconfig.get_paths()["purelib"]))
    print(f"Wrote {pth_file}: {pth_file.read_text().strip()}", flush=True)
    # .pth files are only read at interpreter startup, so check in a new process.
    subprocess.run(
        [sys.executable, "-c", "import amdsmi; print(amdsmi.__file__)"], check=True
    )


if __name__ == "__main__":
    main()
