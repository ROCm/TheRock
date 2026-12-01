# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest

PLUGIN = "_therock_utils.pytest_git_config_plugin"


# Not `-p` in addopts: pytest < 8.4 imports those before applying `pythonpath`.
# Skip under other configs, which lack the `pythonpath` this import needs.
def pytest_configure(config: pytest.Config) -> None:
    if config.inipath != Path(__file__).with_name("pyproject.toml"):
        return
    if not config.pluginmanager.has_plugin(PLUGIN):
        from _therock_utils import pytest_git_config_plugin

        config.pluginmanager.register(pytest_git_config_plugin, PLUGIN)
