# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Runs torchvision's GPU tensor-transform tests against the installed wheels.

The tests come from a torchvision source checkout at the commit the installed
torchvision wheel was built from, which pytorch_vision_repo.py checks out into
./pytorch_vision by default. The CUDA-device cases (pytest -k cuda) of
test_functional_tensor.py and test_transforms_tensor.py run on one GPU, minus
the known failures in skip_tests/torchvision_generic.py.

Usage examples:

    # Check out the test sources the installed wheel was built from:
    python pytorch_vision_repo.py checkout --depth 1 --no-hipify --no-submodules \\
        --repo-hashtag "$(python -c 'import torchvision; print(torchvision.version.git_version)')"

    # Run the tests on the first GPU of a family:
    python run_torchvision_tests.py --amdgpu-family gfx94X-dcgpu

    # Pass extra pytest arguments after "--":
    python run_torchvision_tests.py -- -x
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

from pytorch_utils import configure_gpu_visibility, reconcile_agent_visibility_env

THIS_SCRIPT_DIR = Path(__file__).resolve().parent

# Qualified import: JAX also publishes a top-level skip_tests package.
sys.path.insert(0, str(THIS_SCRIPT_DIR.parent))
from pytorch.skip_tests.torchvision_generic import skip_tests

# Relative to the checkout's test/ directory, which is where pytest runs: from
# the checkout root, "import torchvision" loads the uncompiled source tree
# instead of the installed wheel.
TEST_FILES = ["test_functional_tensor.py", "test_transforms_tensor.py"]

# The tensor-transform tests only use torch ops, so this is what runs
# torchvision's own compiled GPU code.
PREFLIGHT_SCRIPT = """
import torch, torchvision
print(f"torchvision {torchvision.__version__} from {torchvision.__file__}")
boxes = torch.tensor([[0.0, 0.0, 2.0, 2.0], [0.0, 0.0, 2.0, 1.9]], device="cuda")
keep = torchvision.ops.nms(boxes, torch.tensor([0.9, 0.8], device="cuda"), 0.5)
assert keep.tolist() == [0], keep
"""


def skipped_tests(archs: list[str]) -> list[str]:
    """Names from the "common" section and from sections matching any arch."""
    names = set()
    for section, modules in skip_tests.items():
        if section == "common" or any(section in arch for arch in archs):
            for tests in modules.values():
                names.update(tests)
    return sorted(names)


def keyword_expression(archs: list[str]) -> str:
    """The pytest -k expression: the CUDA cases minus the skipped tests."""
    return " and ".join(["cuda"] + [f"not {name}" for name in skipped_tests(archs)])


def build_pytest_cmd(archs: list[str], passthrough_args: list[str]) -> list[str]:
    return [
        sys.executable,
        "-m",
        "pytest",
        *TEST_FILES,
        "-k",
        keyword_expression(archs),
        *passthrough_args,
    ]


def cmd_arguments(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    # Extract passthrough pytest args after "--"
    try:
        rest_pos = argv.index("--")
    except ValueError:
        passthrough_args = []
    else:
        passthrough_args = argv[rest_pos + 1 :]
        argv = argv[:rest_pos]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--amdgpu-family",
        type=str,
        default=os.getenv("AMDGPU_FAMILY", ""),
        help='AMDGPU family string (e.g. "gfx94X-dcgpu", "gfx110X-all"). '
        "Falls back to AMDGPU_FAMILY env var, then auto-detection.",
    )
    parser.add_argument(
        "--vision-dir",
        type=Path,
        default=THIS_SCRIPT_DIR / "pytorch_vision",
        help="Path to the torchvision source checkout (must contain test/).",
    )
    args = parser.parse_args(argv)

    if not (args.vision_dir / "test").is_dir():
        parser.error(f"Directory at '{args.vision_dir / 'test'}' does not exist.")

    return args, passthrough_args


def main(argv: list[str]) -> int:
    args, passthrough_args = cmd_arguments(argv)
    test_dir = args.vision_dir / "test"

    reconcile_agent_visibility_env()
    selected_archs = configure_gpu_visibility(
        args.amdgpu_family, device_query="unique", gpu_policy="single"
    )

    preflight = subprocess.run([sys.executable, "-c", PREFLIGHT_SCRIPT], cwd=test_dir)
    if preflight.returncode != 0:
        print("[ERROR] torchvision could not run nms on the GPU, see above.")
        return preflight.returncode

    cmd = build_pytest_cmd(selected_archs, passthrough_args)
    print(f"Executing: {shlex.join(cmd)}")
    result = subprocess.run(cmd, cwd=test_dir)
    print(f"pytest finished with return code: {result.returncode}")
    return result.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
