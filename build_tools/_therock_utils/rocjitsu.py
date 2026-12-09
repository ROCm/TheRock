# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Running programs on a GPU emulated by rocjitsu, from an installed rocjitsu artifact."""

from dataclasses import dataclass
from pathlib import Path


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

    def missing(self) -> list[Path]:
        """The launcher and config files that do not exist."""
        return [path for path in (self.launcher, self.config) if not path.exists()]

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


def emulator_env(
    base: dict[str, str], timeout_multiplier: int | None = None
) -> dict[str, str]:
    """The environment for a process that runs on the emulated GPU.

    HSA_ENABLE_DXG_DETECTION=0 keeps the runtime off the WSL /dev/dxg path,
    which would bypass the emulator's /dev/kfd interposer: under WSL the process
    would silently use the host's real GPU. HSA_HOTSWAP_ENABLE is removed so the
    HSA hotswap tool never rewrites code objects: emulated tests run them as
    built. ROCM_TEST_EMULATION=1 tells tests and test runners they run on an
    emulated GPU, so they can leave out hardware-only tests. A
    timeout_multiplier is exported as ROCM_TEST_TIMEOUT_MULTIPLIER.
    """
    env = dict(base)
    env.pop("HSA_HOTSWAP_ENABLE", None)
    env["HSA_ENABLE_DXG_DETECTION"] = "0"
    env["ROCM_TEST_EMULATION"] = "1"
    if timeout_multiplier is not None:
        env["ROCM_TEST_TIMEOUT_MULTIPLIER"] = str(timeout_multiplier)
    return env
