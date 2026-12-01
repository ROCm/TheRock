# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Load here rather than with `-p` in pyproject.toml addopts: pytest < 8.4 imports
# `-p` plugins before applying `pythonpath`, and PyTorch CI pins pytest 7.3.2.
pytest_plugins = ["_therock_utils.pytest_git_config_plugin"]
