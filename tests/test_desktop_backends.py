import os
import json
import pytest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.tools.desktop import (
    detect_desktop_environment,
    get_active_backend,
    is_capability_supported,
    is_tool_enabled,
    get_active_capabilities,
    focus_window,
    workspace_control,
    close_application,
    list_windows,
    swap_windows,
    capture_screenshot,
    execute_desktop_macro,
    list_desktop_macros,
    configure_desktop_macros,
    configure_disabled_capabilities,
    screenshot_delay_for_focused_window,
    KdePlasmaBackend,
    NiriBackend,
    GnomeBackend,
    CosmicBackend,
    HyprlandBackend,
    SwayBackend,
    GenericDesktopBackend,
    I3Backend,
)


@pytest.fixture(autouse=True)
def isolate_backend_tests_from_live_desktop(monkeypatch):
    monkeypatch.setattr("src.tools.desktop.ensure_gui_environment", lambda: None)


@pytest.mark.parametrize(("application", "expected"), [
    ("Firefox", 3.0),
    ("Zen Browser", 3.0),
    ("SHENZHEN I/O", 0.25),
    ("Zenith Image Editor", 0.25),
    ("Edgecase Editor", 0.25),
])
def test_configured_screenshot_delay_can_use_expected_application(application, expected):
    assert screenshot_delay_for_focused_window(0.25, 3.0, application) == expected


def test_kde_plasma_capabilities_and_disabling(monkeypatch):
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    monkeypatch.delenv("SWAYSOCK", raising=False)
    monkeypatch.delenv("I3SOCK", raising=False)
    monkeypatch.delenv("NIRI_SOCKET", raising=False)
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "KDE")
    monkeypatch.setenv("KDE_SESSION_VERSION", "6")

    backend = get_active_backend(refresh_env=False)
    assert isinstance(backend, KdePlasmaBackend)

    # Window swap should be DISABLED on KDE Plasma
    assert backend.supports("window_swap") is False
    assert is_capability_supported("window_swap") is False
    assert is_tool_enabled("swap_windows") is False

    # Focus, move, switch, close, screenshot, macros should be ENABLED
    assert backend.supports("window_focus") is True
    assert backend.supports("workspace_switch") is True
    assert backend.supports("window_move") is True
    assert backend.supports("window_close") is True
    assert backend.supports("screenshot") is True
    assert backend.supports("desktop_macro") is True

    # Calling swap_windows on KDE returns disabled/unsupported message
    swap_res = swap_windows("Firefox", "Terminal")
    assert "not supported on kde_plasma" in swap_res.lower() or "not supported on kde" in swap_res.lower()


def test_installed_i3_cli_does_not_override_another_x11_session(monkeypatch):
    monkeypatch.delenv("I3SOCK", raising=False)
    monkeypatch.delenv("SWAYSOCK", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    monkeypatch.delenv("NIRI_SOCKET", raising=False)
    monkeypatch.delenv("KDE_SESSION_VERSION", raising=False)
    monkeypatch.setenv("DISPLAY", ":99")
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "Openbox")
    monkeypatch.setenv("DESKTOP_SESSION", "openbox")

    with patch("src.tools.desktop.ensure_gui_environment"), patch(
        "src.tools.desktop.shutil.which",
        side_effect=lambda name: "/usr/bin/i3-msg" if name == "i3-msg" else None,
    ):
        backend = get_active_backend(refresh_env=False)

    assert isinstance(backend, GenericDesktopBackend)


def test_i3_session_still_selects_i3_backend(monkeypatch):
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    monkeypatch.delenv("SWAYSOCK", raising=False)
    monkeypatch.delenv("NIRI_SOCKET", raising=False)
    monkeypatch.delenv("KDE_SESSION_VERSION", raising=False)
    monkeypatch.setenv("I3SOCK", "/run/user/1000/i3.sock")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "i3")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    with patch("src.tools.desktop.ensure_gui_environment"), patch(
        "src.tools.desktop.shutil.which",
        side_effect=lambda name: "/usr/bin/i3-msg" if name == "i3-msg" else None,
    ):
        backend = get_active_backend(refresh_env=False)

    assert isinstance(backend, I3Backend)


def test_installed_wayland_tools_do_not_override_unknown_session(monkeypatch):
    for name in (
        "HYPRLAND_INSTANCE_SIGNATURE", "SWAYSOCK", "I3SOCK", "NIRI_SOCKET",
        "KDE_SESSION_VERSION", "KDE_FULL_SESSION", "DESKTOP_SESSION",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-test")
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "Unknown")

    installed_tools = {"hyprctl", "swaymsg", "kdotool", "cosmic-comp"}
    with patch("src.tools.desktop.shutil.which", side_effect=lambda name: f"/usr/bin/{name}" if name in installed_tools else None):
        backend = get_active_backend(refresh_env=False)

    assert isinstance(backend, GenericDesktopBackend)


def test_kde_plasma_focus_window(monkeypatch):
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    monkeypatch.delenv("SWAYSOCK", raising=False)
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "KDE")
    monkeypatch.setenv("KDE_SESSION_VERSION", "6")

    # 1. With kdotool
    with patch("shutil.which", side_effect=lambda x: "/usr/bin/kdotool" if x == "kdotool" else None), \
         patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        res = focus_window("Firefox")
        assert "Focused window matching 'Firefox' via kdotool" in res
        assert mock_run.call_args[0][0] == ["kdotool", "search", "--name", "Firefox", "windowactivate"]

    # 2. Fallback to wmctrl
    with patch("shutil.which", side_effect=lambda x: "/usr/bin/wmctrl" if x == "wmctrl" else None), \
         patch("subprocess.run") as mock_run:
        def run_side_effect(cmd, *args, **kwargs):
            if cmd == ["wmctrl", "-l", "-x"]:
                return MagicMock(returncode=0, stdout="0x123 0 firefox.Firefox myhost Firefox Browser\n", stderr="")
            elif cmd == ["wmctrl", "-i", "-a", "0x123"]:
                return MagicMock(returncode=0, stdout="", stderr="")
            return MagicMock(returncode=1, stdout="", stderr="")
        mock_run.side_effect = run_side_effect
        res = focus_window("Firefox")
        assert "Focused 'Firefox Browser' in KDE Plasma" in res


def test_kde_plasma_workspace_control(monkeypatch):
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    monkeypatch.delenv("SWAYSOCK", raising=False)
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "KDE")
    monkeypatch.setenv("KDE_SESSION_VERSION", "6")

    # Switch desktop via qdbus6
    with patch("shutil.which", side_effect=lambda x: "/usr/bin/qdbus6" if x in ["qdbus6", "qdbus"] else None), \
         patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        res = workspace_control("switch", "3")
        assert "Switched to virtual desktop 3 in KDE Plasma" in res
        mock_run.assert_called_with(["/usr/bin/qdbus6", "org.kde.KWin", "/KWin", "setCurrentDesktop", "3"], capture_output=True, text=True, timeout=2)

    # Next / Previous desktop
    with patch("shutil.which", side_effect=lambda x: "/usr/bin/qdbus6" if x in ["qdbus6", "qdbus"] else None), \
         patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        res_next = workspace_control("switch", "next")
        assert "Switched to next desktop in KDE Plasma" in res_next
        res_prev = workspace_control("switch", "previous")
        assert "Switched to previous desktop in KDE Plasma" in res_prev

    # Move targeted window via kdotool
    with patch("shutil.which", side_effect=lambda x: "/usr/bin/kdotool" if x == "kdotool" else None), \
         patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        res_move = workspace_control("move", "2", "Spotify")
        assert "Moved 'Spotify' to desktop 2 in KDE Plasma" in res_move

    # Move active window via qdbus6 shortcut
    with patch("shutil.which", side_effect=lambda x: "/usr/bin/qdbus6" if x in ["qdbus6", "qdbus"] else None), \
         patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        res_move_act = workspace_control("move", "2")
        assert "Moved active window to desktop 2 in KDE Plasma" in res_move_act


def test_kde_plasma_close_application(monkeypatch):
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "KDE")
    monkeypatch.setenv("KDE_SESSION_VERSION", "6")

    # Close active window via shortcut
    with patch("shutil.which", side_effect=lambda x: "/usr/bin/qdbus6" if x in ["qdbus6", "qdbus"] else None), \
         patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        res_act = close_application("this window")
        assert "Closed active window in KDE Plasma" in res_act

    # Close targeted window via kdotool
    with patch("shutil.which", side_effect=lambda x: "/usr/bin/kdotool" if x == "kdotool" else None), \
         patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        res_tgt = close_application("Firefox")
        assert "Closed window matching 'Firefox' in KDE Plasma" in res_tgt


def test_kde_plasma_default_macros(monkeypatch):
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "KDE")
    monkeypatch.setenv("KDE_SESSION_VERSION", "6")

    macros = list_desktop_macros()
    assert "overview" in macros
    assert "show_desktop" in macros
    assert "grid" in macros
    assert "night_mode" in macros
    assert "lock" in macros

    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        res = execute_desktop_macro("overview")
        assert "Triggered desktop macro 'overview'" in res


def test_user_defined_macros():
    configure_desktop_macros({
        "my_custom_split": "echo 'custom split action'",
        "work_setup": ["echo 'step1'", "echo 'step2'"]
    })

    macros = list_desktop_macros()
    assert "my_custom_split" in macros
    assert "work_setup" in macros

    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        res = execute_desktop_macro("my_custom_split")
        assert "Triggered desktop macro 'my_custom_split'" in res


def test_niri_environment_and_operations(monkeypatch):
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    monkeypatch.delenv("SWAYSOCK", raising=False)
    monkeypatch.setenv("NIRI_SOCKET", "/run/user/1000/niri.sock")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")

    with patch("shutil.which", side_effect=lambda x: "/usr/bin/niri" if x == "niri" else None):
        backend = get_active_backend(refresh_env=False)
        assert isinstance(backend, NiriBackend)
        assert backend.supports("window_swap") is True
        assert backend.supports("window_focus") is True

    # Focus window in Niri
    mock_niri_windows = json.dumps([
        {"id": 10, "app_id": "org.mozilla.firefox", "title": "Mozilla Firefox", "workspace_id": 1, "is_focused": False},
        {"id": 20, "app_id": "Alacritty", "title": "term", "workspace_id": 2, "is_focused": True}
    ])
    with patch("shutil.which", side_effect=lambda x: "/usr/bin/niri" if x == "niri" else None), \
         patch("subprocess.run") as mock_run:
        def niri_side_effect(cmd, *args, **kwargs):
            if cmd == ["niri", "msg", "-j", "windows"]:
                return MagicMock(returncode=0, stdout=mock_niri_windows, stderr="")
            elif cmd == ["niri", "msg", "action", "focus-window", "--id", "10"]:
                return MagicMock(returncode=0, stdout="", stderr="")
            return MagicMock(returncode=0, stdout="", stderr="")
        mock_run.side_effect = niri_side_effect

        res = focus_window("Firefox")
        assert "Focused 'Mozilla Firefox' in Niri" in res

    # Switch workspace in Niri
    with patch("shutil.which", side_effect=lambda x: "/usr/bin/niri" if x == "niri" else None), \
         patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        res_ws = workspace_control("switch", "2")
        assert "Switched to workspace 2 in Niri" in res_ws


def test_gnome_and_cosmic_swap_disabled(monkeypatch):
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    monkeypatch.delenv("SWAYSOCK", raising=False)

    # GNOME
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "GNOME")
    backend_gnome = GnomeBackend()
    assert backend_gnome.supports("window_swap") is False
    assert "not supported on gnome" in backend_gnome.swap_windows("A", "B").lower()

    # COSMIC
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "COSMIC")
    backend_cosmic = CosmicBackend()
    assert backend_cosmic.supports("window_swap") is False
    assert "not supported on cosmic" in backend_cosmic.swap_windows("A", "B").lower()


@pytest.mark.asyncio
async def test_brain_omits_unsupported_tools_on_kde(monkeypatch):
    from src.llm.brain import AdamBrain

    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    monkeypatch.delenv("SWAYSOCK", raising=False)
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "KDE")
    monkeypatch.setenv("KDE_SESSION_VERSION", "6")

    config = SimpleNamespace(
        llm=SimpleNamespace(
            provider="local",
            local_model="qwen3.5:4b",
            cloud_model="",
            ollama_host="http://localhost:11434",
            temperature=0.3,
            num_ctx=16384,
            think="low",
        ),
        execution=SimpleNamespace(downloads_dir="~/Downloads", workspace_dir="~/workspace")
    )
    brain = AdamBrain(config=config, supervisor=None, probe=None, confirmation_mgr=None, tts_engine=MagicMock())

    tools = brain.get_tools()
    tool_names = [getattr(t, "name", None) or t.get("name") for t in tools]

    # swap_windows must NOT be in tools for KDE
    assert "swap_windows" not in tool_names
    # focus_window, workspace_control, desktop_macro MUST be in tools
    assert "focus_window" in tool_names
    assert "workspace_control" in tool_names
    assert "desktop_macro" in tool_names


@pytest.mark.asyncio
async def test_brain_includes_swap_windows_on_hyprland(monkeypatch):
    from src.llm.brain import AdamBrain

    monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", "sig_123")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "Hyprland")

    config = SimpleNamespace(
        llm=SimpleNamespace(
            provider="local",
            local_model="qwen3.5:4b",
            cloud_model="",
            ollama_host="http://localhost:11434",
            temperature=0.3,
            num_ctx=16384,
            think="low",
        ),
        execution=SimpleNamespace(downloads_dir="~/Downloads", workspace_dir="~/workspace")
    )
    with patch("shutil.which", return_value="/usr/bin/hyprctl"):
        brain = AdamBrain(config=config, supervisor=None, probe=None, confirmation_mgr=None, tts_engine=MagicMock())
        tools = brain.get_tools()
        tool_names = [getattr(t, "name", None) or t.get("name") for t in tools]

        # swap_windows MUST be in tools for Hyprland
        assert "swap_windows" in tool_names
        assert "desktop_macro" in tool_names


def test_default_browser_configuration_and_resolution():
    from src.tools.desktop import (
        configure_default_browser,
        get_default_browser,
        _resolve_application_entry,
        APPLICATION_ALIASES,
        WINDOW_ALIASES,
    )

    configure_default_browser("microsoft-edge-stable")
    assert get_default_browser() == "microsoft-edge-stable"
    assert "microsoft-edge-stable" in APPLICATION_ALIASES["browser"]
    assert "microsoft-edge" in WINDOW_ALIASES["browser"]

    mock_apps = {
        "firefox": {"name": "Firefox", "exec": "/usr/bin/firefox", "desktop_id": "firefox.desktop"},
        "microsoft edge": {"name": "Microsoft Edge", "exec": "/usr/bin/microsoft-edge-stable", "desktop_id": "microsoft-edge.desktop"}
    }
    resolved = _resolve_application_entry("browser", mock_apps)
    assert resolved is not None
    assert "/usr/bin/microsoft-edge-stable" in resolved["exec"]

    # Test dynamic switch to firefox
    configure_default_browser("firefox")
    assert get_default_browser() == "firefox"
    resolved_ff = _resolve_application_entry("browser", mock_apps)
    assert resolved_ff is not None
    assert "/usr/bin/firefox" in resolved_ff["exec"]

    # Revert back to microsoft-edge-stable
    configure_default_browser("microsoft-edge-stable")


def test_desktop_config_loads_default_browser(tmp_path):
    from src.tools.desktop import load_desktop_config, get_default_browser

    cfg_file = tmp_path / "test_config.yaml"
    cfg_file.write_text("""
desktop:
  default_browser: "microsoft-edge-stable"
""")
    load_desktop_config(str(cfg_file))
    assert get_default_browser() == "microsoft-edge-stable"


def test_open_in_browser_search_and_url():
    from src.tools.desktop import open_in_browser

    with patch("src.tools.desktop.launch_application") as mock_launch:
        mock_launch.return_value = "Launched browser."

        # Search query
        open_in_browser("Santal 33")
        mock_launch.assert_called_with("browser", args="https://www.google.com/search?q=Santal+33")

        # Full URL
        open_in_browser("https://github.com")
        mock_launch.assert_called_with("browser", args="https://github.com")

        # Domain
        open_in_browser("youtube.com")
        mock_launch.assert_called_with("browser", args="https://youtube.com")

        # Empty
        open_in_browser("")
        mock_launch.assert_called_with("browser")


def test_launch_application_args_cannot_inject_shell_commands(monkeypatch):
    """Compositor `exec` runs one shell string; LLM args must be argv words, not live syntax."""
    import shlex
    import subprocess as sp
    import src.tools.desktop as d

    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("SWAYSOCK", raising=False)
    monkeypatch.delenv("I3SOCK", raising=False)
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    monkeypatch.setattr(
        d.shutil, "which",
        lambda name, *a, **k: f"/usr/bin/{name}" if name in ("hyprctl",) else None,
    )
    monkeypatch.setattr(d, "_scan_desktop_entries", lambda: {})
    monkeypatch.setattr(d, "_resolve_application_entry", lambda *a, **k: None)
    # Force the legacy hyprlang path so the payload is the raw exec argv element.
    monkeypatch.setitem(d._HYPRLAND_LUA_DISPATCH, "/usr/bin/hyprctl", False)

    captured = []

    def fake_run(cmd, *a, **k):
        captured.append(list(cmd))
        return sp.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(sp, "run", fake_run)

    attack = 'evil.example/";touch /tmp/ADAM_PWNED;#'
    d.launch_application("microsoft-edge-stable", args=attack)

    # legacy path: ['hyprctl', 'dispatch', 'exec', <shell string>]
    exec_paths = [c for c in captured if len(c) >= 4 and c[:3] == ["/usr/bin/hyprctl", "dispatch", "exec"]]
    assert exec_paths, f"no hyprctl exec dispatch captured: {captured}"
    payload = exec_paths[-1][3]

    # The compositor feeds this string to /bin/sh -c. After the fix every argument
    # must be one shell word; pre-fix the unbalanced quote makes shlex.split raise
    # or `touch /tmp/ADAM_PWNED` becomes live shell syntax.
    try:
        words = shlex.split(payload)
    except ValueError:
        pytest.fail(f"args reached the compositor as broken shell syntax: {payload!r}")
    assert words == ["microsoft-edge-stable", 'evil.example/";touch', "/tmp/ADAM_PWNED;#"], (
        f"args were not confined to argv words: {words}"
    )

    # Legit multi-flag args still reach the app as separate words.
    captured.clear()
    monkeypatch.setattr(d, "_resolve_application_entry", lambda *a, **k: None)
    d.launch_application("microsoft-edge-stable", args="--new-window https://example.com")
    payload2 = [c for c in captured if len(c) >= 4 and c[:3] == ["/usr/bin/hyprctl", "dispatch", "exec"]][-1][3]
    assert shlex.split(payload2) == [
        "microsoft-edge-stable", "--new-window", "https://example.com",
    ], f"legit args mangled: {payload2!r}"


def test_close_browser_tab():
    from src.tools.desktop import close_browser_tab

    states = iter([
        {"id": "edge-1", "class": "microsoft-edge", "title": "Video - Personal - Microsoft Edge"},
        {"id": "edge-1", "class": "microsoft-edge", "title": "Home - Personal - Microsoft Edge"},
    ])
    with patch("src.tools.desktop.focus_window", return_value="Focused Microsoft Edge") as mock_focus, \
         patch("src.tools.desktop._active_window_metadata", side_effect=lambda: next(states)), \
         patch("src.tools.desktop._send_browser_shortcut", return_value=(True, "")) as mock_key:
        res = close_browser_tab("browser")
        assert "verified the active tab changed" in res
        mock_focus.assert_called_with("browser")
        mock_key.assert_called_once_with("w")


def test_close_browser_tab_finds_matching_title_before_closing():
    from src.tools.desktop import close_browser_tab

    states = iter([
        {"id": "edge-1", "class": "microsoft-edge", "title": "Music - Personal - Microsoft Edge and 2 more pages"},
        {"id": "edge-1", "class": "microsoft-edge", "title": "Hugging Face - Personal - Microsoft Edge and 2 more pages"},
        {"id": "edge-1", "class": "microsoft-edge", "title": "Docs - Personal - Microsoft Edge and 1 more pages"},
    ])
    with patch("src.tools.desktop.focus_window", return_value="Focused Microsoft Edge"), \
         patch("src.tools.desktop._active_window_metadata", side_effect=lambda: next(states)), \
         patch("src.tools.desktop._send_browser_shortcut", return_value=(True, "")) as mock_key:
        res = close_browser_tab("edge", title_contains="hugging face")
    assert "Closed browser tab 'Hugging Face'" in res
    assert [call.args[0] for call in mock_key.call_args_list] == ["Tab", "w"]


def test_close_browser_tab_closes_all_matching_tabs_with_verification():
    from src.tools.desktop import close_browser_tab

    states = iter([
        {"id": "edge-1", "class": "microsoft-edge", "title": "Music - Personal - Microsoft Edge and 3 more pages"},
        {"id": "edge-1", "class": "microsoft-edge", "title": "Hugging Face A - Personal - Microsoft Edge and 3 more pages"},
        {"id": "edge-1", "class": "microsoft-edge", "title": "Hugging Face B - Personal - Microsoft Edge and 2 more pages"},
        {"id": "edge-1", "class": "microsoft-edge", "title": "Music - Personal - Microsoft Edge and 1 more pages"},
        {"id": "edge-1", "class": "microsoft-edge", "title": "Music - Personal - Microsoft Edge and 1 more pages"},
    ])
    with patch("src.tools.desktop.focus_window", return_value="Focused Microsoft Edge"), \
         patch("src.tools.desktop._active_window_metadata", side_effect=lambda: next(states)), \
         patch("src.tools.desktop._send_browser_shortcut", return_value=(True, "")) as mock_key:
        res = close_browser_tab("edge", title_contains="hugging face", all_matches=True)
    assert "Closed and verified 2 tab(s)" in res
    assert [call.args[0] for call in mock_key.call_args_list] == ["Tab", "w", "w", "Tab"]


def test_close_browser_tab_retries_when_first_shortcut_does_not_change_title():
    from src.tools.desktop import close_browser_tab

    same = {"id": "edge-1", "class": "microsoft-edge", "title": "Music - Personal - Microsoft Edge"}
    next_tab = {"id": "edge-1", "class": "microsoft-edge", "title": "Home - Personal - Microsoft Edge"}
    states = iter([same, same, next_tab])
    with patch("src.tools.desktop.focus_window", return_value="Focused Microsoft Edge"), \
         patch("src.tools.desktop._active_window_metadata", side_effect=lambda: next(states)), \
         patch("src.tools.desktop._send_browser_shortcut", return_value=(True, "")) as mock_key, \
         patch("src.tools.desktop.time.sleep"):
        result = close_browser_tab("edge")

    assert "verified the active tab changed" in result
    assert [call.args[0] for call in mock_key.call_args_list] == ["w", "w"]


def test_close_browser_tab_does_not_claim_success_after_two_ineffective_shortcuts():
    from src.tools.desktop import close_browser_tab

    same = {"id": "edge-1", "class": "microsoft-edge", "title": "Music - Personal - Microsoft Edge"}
    states = iter([same, same, same])
    with patch("src.tools.desktop.focus_window", return_value="Focused Microsoft Edge"), \
         patch("src.tools.desktop._active_window_metadata", side_effect=lambda: next(states)), \
         patch("src.tools.desktop._send_browser_shortcut", return_value=(True, "")) as mock_key, \
         patch("src.tools.desktop.time.sleep"):
        result = close_browser_tab("edge")

    assert "sent twice" in result
    assert mock_key.call_count == 2


def test_hyprland_screenshot_uses_focused_output_name(monkeypatch):
    from types import SimpleNamespace

    screenshot = b"\x89PNG\r\n\x1a\nfixture"
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command == ["hyprctl", "activewindow", "-j"]:
            return SimpleNamespace(returncode=0, stdout='{"monitor":1}', stderr=b"")
        if command == ["hyprctl", "monitors", "-j"]:
            return SimpleNamespace(returncode=0, stdout='[{"id":1,"name":"DP-5","x":0,"y":0,"width":2560,"height":1440}]', stderr=b"")
        if command == ["grim", "-l", "1", "-o", "DP-5", "-"]:
            return SimpleNamespace(returncode=0, stdout=screenshot, stderr=b"")
        raise AssertionError(f"Unexpected screenshot command: {command}")

    monkeypatch.setattr("src.tools.desktop.subprocess.run", run)
    image = HyprlandBackend().capture_screenshot()

    assert image == screenshot
    assert calls[-1] == ["grim", "-l", "1", "-o", "DP-5", "-"]


def test_hyprland_screenshot_timeout_explains_permission_check(monkeypatch):
    from types import SimpleNamespace
    import subprocess

    def run(command, **kwargs):
        if command == ["hyprctl", "activewindow", "-j"]:
            return SimpleNamespace(returncode=0, stdout='{"monitor":1}', stderr=b"")
        if command == ["hyprctl", "monitors", "-j"]:
            return SimpleNamespace(
                returncode=0,
                stdout='[{"id":1,"name":"DP-5","x":0,"y":0,"width":1920,"height":1080}]',
                stderr=b"",
            )
        if command == ["grim", "-l", "1", "-o", "DP-5", "-"]:
            raise subprocess.TimeoutExpired(command, timeout=3)
        raise AssertionError(f"Unexpected screenshot command: {command}")

    monkeypatch.setattr("src.tools.desktop.subprocess.run", run)

    with pytest.raises(RuntimeError, match="Check that Hyprland allows grim screen capture"):
        HyprlandBackend().capture_screenshot()


def test_hyprland_screenshot_fails_fast_when_focused_monitor_is_off(monkeypatch):
    from types import SimpleNamespace

    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command == ["hyprctl", "activewindow", "-j"]:
            return SimpleNamespace(returncode=0, stdout='{"monitor":1}', stderr=b"")
        if command == ["hyprctl", "monitors", "-j"]:
            return SimpleNamespace(
                returncode=0,
                stdout='[{"id":1,"name":"DP-5","x":0,"y":0,"width":1920,"height":1080,"dpmsStatus":false}]',
                stderr=b"",
            )
        raise AssertionError(f"Capture must not run for a powered-off display: {command}")

    monkeypatch.setattr("src.tools.desktop.subprocess.run", run)

    with pytest.raises(RuntimeError, match=r"powered off \(DPMS\)"):
        HyprlandBackend().capture_screenshot()
    assert not any(command[0] == "grim" for command in calls)


@pytest.mark.parametrize(
    "backend_cls,expect",
    [
        (HyprlandBackend, "Closed processes matching 'stuckapp'."),
        (SwayBackend, "Closed processes matching 'stuckapp'."),
        (I3Backend, "Closed processes matching 'stuckapp'."),
        (NiriBackend, "Closed processes matching 'stuckapp'."),
        (KdePlasmaBackend, "Closed processes matching 'stuckapp'."),
        (GnomeBackend, "Closed processes matching 'stuckapp'."),
        (CosmicBackend, "Closed processes matching 'stuckapp'."),
        (GenericDesktopBackend, "Closed processes matching 'stuckapp'."),
    ],
)
def test_close_application_pkill_fallback_is_bounded(backend_cls, expect, monkeypatch):
    # close_application dispatches under the shared _DESKTOP_ACTION_LOCK
    # (brain.py:5706). pkill scans every /proc/<pid>, so one wedged process
    # blocks it forever and starves every desktop tool. Every backend must cap
    # the pkill fallback with a timeout and must still return a message.
    import subprocess as sp
    import src.tools.desktop as desktop

    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        if command[0] == "pkill":
            raise sp.TimeoutExpired(cmd=command[0], timeout=kwargs.get("timeout"))
        # Compositor helpers all miss so the pkill fallback runs.
        return MagicMock(returncode=1, stdout="", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    # wmctrl's "closed window" branch returns without checking exit status, so
    # deny it to force every backend down the pkill fallback path.
    monkeypatch.setattr(desktop.shutil, "which", lambda cmd: None if cmd == "wmctrl" else f"/usr/bin/{cmd}")
    monkeypatch.setattr(desktop, "_hyprland_dispatch", lambda *a, **k: MagicMock(returncode=1, stdout="", stderr=""))

    result = backend_cls().close_application("stuckapp")
    assert result == expect

    pkills = [(c, k) for c, k in calls if c[0] == "pkill"]
    assert pkills, "no pkill fallback ran"
    for command, kwargs in pkills:
        assert command[:2] == ["pkill", "-f"]
        assert kwargs.get("timeout"), f"{backend_cls.__name__} pkill had no timeout"


@pytest.mark.parametrize(
    "backend_cls",
    [
        HyprlandBackend,
        SwayBackend,
        I3Backend,
        NiriBackend,
        KdePlasmaBackend,
        GnomeBackend,
        CosmicBackend,
        GenericDesktopBackend,
    ],
)
@pytest.mark.parametrize("target", ["it", "", "   ", "It", "THE ACTIVE WINDOW"])
def test_close_application_pronoun_never_broadsens_pkill(backend_cls, target, monkeypatch):
    # close_application's compositor paths translate pronouns ("it", "this
    # window", empty target) into the ACTIVE window. When that path misses, the
    # pkill fallback used to forward the *raw* pronoun: `pkill -f "it"` matches
    # any process whose full command line contains "it" (52 on this host,
    # including dbus-broker and docker-init), and `pkill -f ""` matches every
    # process (680 here, everything but PID 1). A single "close this window"
    # whose compositor call failed would SIGTERM the desktop session and Adam's
    # own dependencies. The fallback must never run without a specific target.
    import src.tools.desktop as desktop

    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        if command[0] == "pkill":
            raise AssertionError(
                f"pkill broadened to pattern {command[-1]!r}: would signal unrelated processes"
            )
        # Compositor helpers all miss so the fallback path is exercised.
        return MagicMock(returncode=1, stdout="", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    monkeypatch.setattr(desktop.shutil, "which", lambda cmd: None if cmd == "wmctrl" else f"/usr/bin/{cmd}")
    monkeypatch.setattr(desktop, "_hyprland_dispatch", lambda *a, **k: MagicMock(returncode=1, stdout="", stderr=""))

    result = backend_cls().close_application(target)
    # Honest failure instead of a machine-wide SIGTERM: no pkill may fire and
    # the reply must not claim processes were closed.
    assert "Closed processes matching" not in result, result
    assert not any(command[0] == "pkill" for command in calls)


@pytest.mark.parametrize(
    "backend_cls", [HyprlandBackend, SwayBackend, GenericDesktopBackend]
)
@pytest.mark.parametrize("target", ["it", "", "   ", "It", "THE ACTIVE WINDOW"])
def test_close_application_pronoun_never_fuzzy_closes_wrong_window(backend_cls, target, monkeypatch):
    # A pronoun ("it", empty, "the active window") means the ACTIVE window.
    # These backends, after their active-window attempt, fed the RAW pronoun to
    # _find_best_window, which substring-matches: target "it" matches every
    # window whose class/title contains those letters (kitty, "Document
    # Writer.txt", ...), so one failed "close this window" closed an unrelated
    # window instead. A pronoun must never reach the fuzzy window matcher.
    import src.tools.desktop as desktop

    calls = []
    dispatches = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        if command[:3] == ["swaymsg", "-t", "get_tree"]:
            # One unrelated window that a raw "it" substring-matches.
            return MagicMock(
                returncode=0,
                stdout=json.dumps({
                    "type": "root", "nodes": [{
                        "type": "workspace", "name": "1", "nodes": [{
                            "type": "con", "id": 4242, "app_id": "kitty",
                            "name": "Document Writer.txt", "focused": False,
                        }],
                    }],
                }),
                stderr="",
            )
        if command[:2] == ["hyprctl", "clients"]:
            return MagicMock(
                returncode=0,
                stdout=json.dumps([
                    {"address": "0xdeadbeef", "class": "kitty", "title": "Document Writer.txt"},
                ]),
                stderr="",
            )
        if command[:2] == ["wmctrl", "-l"]:
            return MagicMock(
                returncode=0,
                stdout="0x00a00001  0 host kitty   Document Writer.txt\n",
                stderr="",
            )
        return MagicMock(returncode=1, stdout="", stderr="")

    def fake_dispatch(legacy_dispatch, legacy_args="", *, lua_expression, environ=None):
        dispatches.append((legacy_dispatch, legacy_args))
        return MagicMock(returncode=1, stdout="", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    monkeypatch.setattr(desktop.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")
    monkeypatch.setattr(desktop, "_hyprland_dispatch", fake_dispatch)

    result = backend_cls().close_application(target)

    close_targets = []
    for command, _ in calls:
        joined = " ".join(command)
        if "con_id" in joined and "kill" in joined:
            close_targets.append(command)
        elif command[:3] == ["wmctrl", "-i", "-c"]:
            close_targets.append(command)
    close_targets += [d for d in dispatches if d[0] == "closewindow"]
    assert not close_targets, (
        f"{backend_cls.__name__}.close_application({target!r}) fuzzy-closed an unrelated window: {close_targets}"
    )
    assert "Closed window for" not in result, result


@pytest.mark.parametrize("target", ["it", "", "   ", "It", "THE ACTIVE WINDOW"])
def test_i3_close_application_never_sends_window_class_kill(target, monkeypatch):
    # i3 translates pronoun/empty targets into `i3-msg kill` for the active
    # window. When that call fails, the old code fell through to
    # `i3-msg '[class="(?i).*<target>.*"] kill'`: with an empty target the
    # regex is (?i).*.* and matches EVERY window, closing them all; with "it"
    # it matches every window whose class contains "it" (kitty, ...), and the
    # reply then claimed success. A failed active-window close must never
    # broaden into a class-criteria kill.
    import src.tools.desktop as desktop

    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return MagicMock(returncode=1, stdout="", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    monkeypatch.setattr(desktop.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    result = desktop.I3Backend().close_application(target)

    assert not any(
        command[:1] == ["i3-msg"] and len(command) > 1 and "[class=" in command[1]
        for command in calls
    ), f"i3 close_application({target!r}) sent a class-criteria kill: {calls}"
    assert not any(command[0] == "pkill" for command in calls)
    assert "Closed window matching" not in result and "Closed processes matching" not in result, result


@pytest.mark.parametrize("slot", ["one", "two"])
@pytest.mark.parametrize("target", ["it", "this window", "the active window", "app"])
def test_i3_swap_windows_pronoun_never_broadens_criteria(slot, target, monkeypatch):
    # i3 applies a multi-match criteria to EVERY matching container on both
    # sides: swap_windows("it", "firefox") sent
    # [class="(?i).*it.*"] swap container with class "(?i).*firefox.*",
    # dragging every kitty-like window into the swap. A pronoun names the
    # active window, not a class pattern -- refuse instead of guessing.
    import src.tools.desktop as desktop

    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)

    args = [target, "firefox"] if slot == "one" else ["firefox", target]
    result = desktop.I3Backend().swap_windows(*args)

    criteria = [
        command for command in calls
        if command[:1] == ["i3-msg"] and len(command) > 1 and ("[class=" in command[1] or "[title=" in command[1])
    ]
    assert not criteria, f"i3 swap{slot}({target!r}) broadened the criteria across all matching windows: {criteria}"
    assert "Swapped" not in result, result


def test_i3_swap_windows_named_targets_still_swap(monkeypatch):
    import src.tools.desktop as desktop

    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)

    result = desktop.I3Backend().swap_windows("firefox", "kitty")

    assert any(
        command[:1] == ["i3-msg"] and "firefox" in command[1] and "kitty" in command[1]
        for command in calls
    ), calls
    assert result == "Swapped 'firefox' and 'kitty' in i3."


@pytest.mark.parametrize("target", ["it", "this window", "the active window", "app", ""])
def test_kde_generic_gnome_focus_pronoun_never_searches_every_window(target, monkeypatch):
    # KDE/Generic fall through to `kdotool/xdotool search --name <t>
    # windowactivate` and GNOME to `wmctrl -a <t>`. Every one of those
    # commands acts on EVERY window matching the (substring) name pattern:
    # a pronoun target ("it") activates every window containing "it", and
    # wmctrl -a "" activates every window on the session. Pronoun targets
    # name no application -- they must never drive a broad search.
    import src.tools.desktop as desktop

    monkeypatch.setenv("DISPLAY", ":0")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return MagicMock(returncode=0, stdout="", stderr="")

    def which_all(cmd):
        return f"/usr/bin/{cmd}"

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    monkeypatch.setattr(desktop.shutil, "which", which_all)

    for backend_cls, label in (
        (desktop.KdePlasmaBackend, "kdotool"),
        (desktop.GenericDesktopBackend, "xdotool"),
        (desktop.GnomeBackend, "wmctrl"),
    ):
        calls.clear()
        result = backend_cls().focus_window(target)
        broad = [
            command for command in calls
            if (label == "kdotool" and command[:2] == ["kdotool", "search"] and "windowactivate" in command)
            or (label == "xdotool" and command[:2] == ["xdotool", "search"] and "windowactivate" in command)
            or (label == "wmctrl" and command[:2] == ["wmctrl", "-a"])
        ]
        assert not broad, f"{label} focus({target!r}) broadcast a broad search across all matching windows: {broad}"
        if "Focused" in result:
            # A success claim is only honest if it activated the *active*
            # window via a single-window command, not a search.
            assert "active window" in result, f"{label} claimed broad focus for pronoun target {target!r}: {result}"
            singles = [
                command for command in calls
                if command[:2] in (["kdotool", "getactivewindow"], ["xdotool", "getactivewindow"])
            ]
            assert singles, f"{label} claimed focus without a single-window command: {calls}"


def test_gnome_generic_focus_named_target_still_matches(monkeypatch):
    # The pronoun guard must not break named focus: a named target still
    # gets the normal per-name match.
    import src.tools.desktop as desktop

    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if command == ["wmctrl", "-l", "-x"]:
            return MagicMock(
                returncode=0,
                stdout="0x123 0 firefox.Firefox myhost Firefox Browser\n",
                stderr="",
            )
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    monkeypatch.setattr(desktop.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    result = desktop.GnomeBackend().focus_window("firefox")
    assert result == "Focused 'firefox' in GNOME.", result

    calls.clear()
    result = desktop.GenericDesktopBackend().focus_window("firefox")
    assert "Focused" in result and "Firefox Browser" in result, result


@pytest.mark.parametrize("target", ["it", "this window", "the active window", "app"])
def test_i3_focus_window_pronoun_never_wildcard_focuses(target, monkeypatch):
    # i3 applies a multi-match criteria to EVERY matching container:
    # focus_window("it") sent [class="(?i).*it.*"] focus, cycling focus
    # through every window whose class contains "it" (kitty, ...) and
    # claiming "Focused window matching 'it' in i3." A pronoun names the
    # active window, not a class pattern.
    import src.tools.desktop as desktop

    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)

    result = desktop.I3Backend().focus_window(target)

    criteria = [
        command for command in calls
        if command[:1] == ["i3-msg"] and len(command) > 1
        and ("[class=" in command[1] or "[title=" in command[1])
    ]
    assert not criteria, f"i3 focus({target!r}) broadcast wildcard criteria: {criteria}"
    assert ["i3-msg", "focus"] in calls, calls
    assert "Focused the active window" in result, result


def test_i3_focus_window_named_target_still_uses_class_criteria(monkeypatch):
    import src.tools.desktop as desktop

    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)

    result = desktop.I3Backend().focus_window("firefox")

    assert any(
        command[:1] == ["i3-msg"] and "[class=" in command[1] and "firefox" in command[1]
        for command in calls
    ), calls
    assert result == "Focused window matching 'firefox' in i3."


@pytest.mark.parametrize("target", ["it", "this window", "the active window", "app", ""])
def test_sway_focus_window_pronoun_never_wildcard_focuses(target, monkeypatch):
    # The sway tree path is pronoun-guarded, but the fallbacks interpolated
    # the raw target into [app_id="(?i).*….*"]/ [class="(?i).*….*"] focus:
    # every matching window got focused (empty target = every window on the
    # session) while the reply claimed "Focused window matching 'it' in Sway."
    import src.tools.desktop as desktop

    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)

    result = desktop.SwayBackend().focus_window(target)

    criteria = [
        command for command in calls
        if command[:1] == ["swaymsg"] and len(command) > 1
        and ("[app_id=" in command[1] or "[class=" in command[1])
    ]
    assert not criteria, f"sway focus({target!r}) broadcast wildcard criteria: {criteria}"
    assert ["swaymsg", "focus"] in calls, calls
    assert "Focused the active window" in result, result


def test_sway_focus_window_named_target_still_uses_criteria(monkeypatch):
    import src.tools.desktop as desktop

    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)

    result = desktop.SwayBackend().focus_window("firefox")

    assert any(
        command[:1] == ["swaymsg"] and "[app_id=" in command[1] and "firefox" in command[1]
        for command in calls
    ), calls
    assert result == "Focused window matching 'firefox' in Sway."


@pytest.mark.parametrize("target", ["it", "this window", "the active window", "app"])
def test_i3_workspace_move_pronoun_moves_active_window_not_every_match(target, monkeypatch):
    # The schema says the move target may be a title/class, and an omitted
    # target moves the *active* window. A pronoun ("it", "this window") is not
    # a class, but the i3 path interpolated it into a criteria string:
    # `i3-msg '[class="(?i).*it.*"] move container to workspace 2'` relocates
    # EVERY window whose class contains those letters (kitty, "pidgin", ...),
    # scattering the user's layout from one "move this window" request.
    import src.tools.desktop as desktop

    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    monkeypatch.setattr(desktop.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    result = desktop.I3Backend().workspace_control("move", "2", target)

    criteria_moves = [
        command for command in calls
        if command[:1] == ["i3-msg"] and "[class=" in " ".join(command) and "move container" in " ".join(command)
    ]
    assert not criteria_moves, f"i3 move({target!r}) broadened across all matching windows: {criteria_moves}"
    assert any(
        command == ["i3-msg", "move", "container", "to", "workspace", "2"] for command in calls
    ), f"expected the active-window move for pronoun target {target!r}: {calls}"
    assert "Moved active window" in result, result


def test_i3_workspace_move_named_target_still_uses_class_criteria(monkeypatch):
    # The pronoun guard must not break named moves.
    import src.tools.desktop as desktop

    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    monkeypatch.setattr(desktop.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    result = desktop.I3Backend().workspace_control("move", "3", "firefox")

    assert any(
        command[:1] == ["i3-msg"] and "firefox" in " ".join(command) and "move container" in " ".join(command)
        for command in calls
    ), calls
    assert result == "Moved window matching 'firefox' to workspace 3 in i3."


def test_i3_close_application_specific_target_still_uses_class_kill(monkeypatch):
    # The guard must not break normal closes: a named target still gets the
    # i3 class-criteria kill and its success reply.
    import src.tools.desktop as desktop

    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return MagicMock(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    monkeypatch.setattr(desktop.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    result = desktop.I3Backend().close_application("firefox")

    criteria = [
        command for command in calls
        if command[:1] == ["i3-msg"] and len(command) > 1 and "[class=" in command[1]
    ]
    assert criteria and "firefox" in criteria[0][1], calls
    assert result == "Closed window matching 'firefox' in i3."
