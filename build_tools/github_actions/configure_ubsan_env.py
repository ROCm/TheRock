#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from github_actions_api import gha_set_env

if __name__ == "__main__":
    gha_set_env({"UBSAN_OPTIONS": "halt_on_error=1"})
