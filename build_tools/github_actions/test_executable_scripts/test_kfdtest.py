#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Runs kfdtest through its run_kfdtest.sh on the GPU allocated to this job.

kfdtest opens /dev/kfd itself and ignores ROCR_VISIBLE_DEVICES, so the GPU is
passed with -n. That is libhsakmt's node id, which counts only the KFD nodes
this process can open. Behind a per-GPU device cgroup it differs from the sysfs
node run_kfdtest.sh reads the ASIC name from, so the kfdtest.exclude list is
passed with -p too: "core" on the quick tier, the GPU's own list otherwise.
"""

import errno
import logging
import os
import shlex
import subprocess
from pathlib import Path

logging.basicConfig(level=logging.INFO)

THEROCK_BIN_DIR = Path(os.getenv("THEROCK_BIN_DIR")).resolve()
KFD_NODES = Path("/sys/devices/virtual/kfd/kfd/topology/nodes")


def read_properties(node):
    lines = (node / "properties").read_text().splitlines()
    return dict(line.split() for line in lines)


def get_kfd_nodes():
    """The KFD nodes libhsakmt numbers, in its order."""
    nodes = []
    for node in sorted(KFD_NODES.iterdir(), key=lambda path: int(path.name)):
        try:
            if int((node / "gpu_id").read_text()):
                minor = read_properties(node)["drm_render_minor"]
                os.close(os.open(f"/dev/dri/renderD{minor}", os.O_RDWR))
        except OSError as e:
            if e.errno not in (errno.ENOENT, errno.EPERM):
                raise
            continue
        nodes.append(node)
    return nodes


def get_test_list(node):
    """The node's kfdtest.exclude list name, derived as run_kfdtest.sh does."""
    name = (node / "name").read_text().strip()
    if name != "ip discovery":
        return name
    version = int(read_properties(node)["gfx_target_version"])
    return f"gfx{version // 10000}{version // 100 % 100:x}{version % 100:x}"


nodes = get_kfd_nodes()
gpus = [node for node in nodes if int(read_properties(node)["simd_count"])]
visible = (os.getenv("ROCR_VISIBLE_DEVICES") or "0").split(",")
# kfdtest's multi-GPU tests use every GPU it can open, not just the -n one.
if len(gpus) > len(visible):
    raise RuntimeError(
        f"kfdtest can reach {len(gpus)} GPUs but ROCR_VISIBLE_DEVICES allocates "
        f"{len(visible)}"
    )
gpu = gpus[int(visible[0])]

test_type = os.getenv("TEST_TYPE", "standard")
test_list = "core" if test_type == "quick" else get_test_list(gpu)

cmd = [
    str(THEROCK_BIN_DIR / "run_kfdtest.sh"),
    "-n",
    str(nodes.index(gpu)),
    "-p",
    test_list,
]
logging.info(f"GPU {visible[0]} is KFD topology node {gpu.name}")
logging.info(f"++ Exec [{THEROCK_BIN_DIR}]$ {shlex.join(cmd)}")
subprocess.run(cmd, cwd=THEROCK_BIN_DIR, check=True)
