"""Suite-wide guards that keep tests offline and away from the live desktop."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _never_launch_real_linux_mcp(monkeypatch):
    """Fail loudly if a test would spawn the real desktop MCP server.

    The server can observe and control the user's live desktop. Tests that
    exercise the client patch ``stdio_client`` themselves (which overrides
    this guard); anything else reaching it is a bug in the test or the code.
    """
    import src.tools.linux_mcp_client as linux_mcp_client

    def refuse(_params):
        raise AssertionError(
            "Test attempted to launch the real Linux desktop MCP server; "
            "patch src.tools.linux_mcp_client.stdio_client instead."
        )

    monkeypatch.setattr(linux_mcp_client, "stdio_client", refuse)


@pytest.fixture(autouse=True)
def _linux_mcp_project_location_is_host_independent(monkeypatch):
    """The default server path is a per-host install location; tests never need it."""
    from src.tools.linux_mcp_client import LinuxMCPClient

    monkeypatch.setattr(LinuxMCPClient, "_missing_project_directory", lambda _self: None)


@pytest.fixture(autouse=True)
def _keybind_discovery_never_reads_this_host(monkeypatch):
    """Tests must not query the real compositor or the developer's ~/.config."""
    import src.llm.brain as brain
    import src.tools.keybinds as keybinds

    monkeypatch.setattr(keybinds, "_live_hyprland_binds", lambda: None)
    monkeypatch.setattr(brain, "main_modifier_hint", lambda: "")
