# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Isolate Git configuration across TheRock's pytest suites."""

import os

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Isolate fixture repositories from host Git settings and identities."""
    monkeypatch = pytest.MonkeyPatch()
    config.add_cleanup(monkeypatch.undo)

    # Drop inherited repository paths, template directories, and config overrides
    # that could redirect fixture commands or re-enable host settings.
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)

    # Ignore machine-wide Git settings so tests behave consistently across hosts.
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    # Ignore user Git settings, including author identities, hooks, and commit
    # signing that may require access to a hardware key.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)

    # Ignore host attributes and excludes files, including Git's default paths
    # that are read even without system or global configuration.
    monkeypatch.setenv("GIT_ATTR_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "2")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.attributesFile")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_KEY_1", "core.excludesFile")
    monkeypatch.setenv("GIT_CONFIG_VALUE_1", os.devnull)

    # Supply both identities so fixture commits do not inherit identity variables
    # or derive names and email addresses from the host account. Tests that need
    # specific identities can override these environment variables.
    monkeypatch.setenv("GIT_AUTHOR_NAME", "TheRock Tests")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "test@example.com")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "TheRock Tests")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "test@example.com")
