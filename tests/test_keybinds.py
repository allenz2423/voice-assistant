"""Keybinding discovery reports the user's real modifier instead of assuming Super."""

from __future__ import annotations

import pytest

import src.tools.keybinds as keybinds
from src.tools.keybinds import (
    decode_modmask,
    get_keybinds,
    main_modifier_hint,
    parse_hyprland_conf,
    parse_hyprland_lua,
    parse_sway_config,
)

HYPR_LUA = '''
local terminal = "alacritty"
local menu = "hyprlauncher"
local mainMod = "ALT" -- LAlt in the original config

hl.bind(mainMod .. " + Q",         hl.dsp.exec_cmd(terminal))
hl.bind(mainMod .. " + BackSpace", hl.dsp.window.close())
hl.bind(mainMod .. " + R",         hl.dsp.exec_cmd(menu))
hl.bind("SUPER + SHIFT + S",       hl.dsp.exec_cmd("~/.local/bin/shot.sh"))
-- hl.bind(mainMod .. " + X", hl.dsp.exec_cmd("commented out"))

for i = 1, 10 do
    local key = tostring(i % 10) -- 10 maps to key 0
    hl.bind(mainMod .. " + " .. key,         hl.dsp.focus({ workspace = i }))
    hl.bind(mainMod .. " + SHIFT + " .. key, hl.dsp.window.move({ workspace = i }))
end
'''

HYPR_CONF = '''
$terminal = kitty
$mainMod = SUPER
bind = $mainMod, Q, exec, $terminal
bind = $mainMod SHIFT, 1, movetoworkspace, 1
bindm = $mainMod, mouse:272, movewindow
'''

SWAY_CONFIG = '''
set $mod Mod1
set $term foot
bindsym $mod+Return exec $term
bindsym --release $mod+Shift+q kill
'''


def test_modmask_decoding_matches_hyprland_bits():
    assert decode_modmask(8) == ["ALT"]
    assert decode_modmask(9) == ["ALT", "SHIFT"]
    assert decode_modmask(64) == ["SUPER"]
    assert decode_modmask(65) == ["SUPER", "SHIFT"]
    assert decode_modmask(0) == []


def test_lua_config_resolves_alt_variables_and_workspace_loop():
    main_mod, binds = parse_hyprland_lua(HYPR_LUA)
    assert main_mod == "ALT"
    by_combo = {bind.combo: bind.action for bind in binds}
    assert by_combo["ALT + Q"] == 'exec_cmd(terminal="alacritty")'
    assert by_combo["ALT + BackSpace"] == "window.close()"
    assert by_combo["SUPER + SHIFT + S"] == 'exec_cmd("~/.local/bin/shot.sh")'
    assert by_combo["ALT + 3"] == "focus({ workspace = 3 })"
    assert by_combo["ALT + SHIFT + 3"] == "window.move({ workspace = 3 })"
    assert by_combo["ALT + 0"] == "focus({ workspace = 10 })"
    assert "ALT + X" not in by_combo  # commented-out binds are ignored


def test_classic_hyprland_conf_and_sway_configs():
    main_mod, binds = parse_hyprland_conf(HYPR_CONF)
    assert main_mod == "SUPER"
    assert {bind.combo: bind.action for bind in binds}["SUPER + Q"] == "exec kitty"

    main_mod, binds = parse_sway_config(SWAY_CONFIG)
    assert main_mod == "ALT"
    by_combo = {bind.combo: bind.action for bind in binds}
    assert by_combo["ALT + Return"] == "exec foot"
    assert by_combo["ALT + SHIFT + q"] == "kill"


@pytest.fixture
def hypr_home(tmp_path, monkeypatch):
    config = tmp_path / "hypr"
    config.mkdir()
    (config / "hyprland.lua").write_text(HYPR_LUA)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    return tmp_path


def _live(*binds):
    return [
        {"modmask": mask, "key": key, "dispatcher": dispatcher, "arg": "", "description": "", "mouse": mouse}
        for mask, key, dispatcher, mouse in binds
    ]


def test_live_bindings_decide_the_modifier_and_fill_unparsed_binds(hypr_home, monkeypatch):
    monkeypatch.setattr(keybinds, "_live_hyprland_binds", lambda: _live(
        (8, "Q", "__lua", False),
        (9, "3", "__lua", False),
        (8, "F12", "__lua", False),          # not in the config text: still listed
        (64, "mouse:272", "movewindow", True),
    ))
    report = get_keybinds()
    assert report.splitlines()[0] == "Compositor: Hyprland. Main modifier: ALT (Left Alt, not Super)."
    assert "ALT + Q -> exec_cmd(terminal=\"alacritty\")" in report
    assert "ALT + F12 -> (defined in config logic)" in report
    assert "SUPER + mouse:272 -> mouse: movewindow" in report


def test_query_filters_by_action_or_variable_name(hypr_home, monkeypatch):
    monkeypatch.setattr(keybinds, "_live_hyprland_binds", lambda: _live((8, "Q", "__lua", False)))
    report = get_keybinds("terminal")
    assert "ALT + Q -> exec_cmd(terminal=\"alacritty\")" in report
    assert "BackSpace" not in report
    assert "No binding matches" in get_keybinds("does-not-exist")


def test_live_modifier_overrides_a_stale_config(hypr_home, monkeypatch):
    monkeypatch.setattr(keybinds, "_live_hyprland_binds", lambda: _live((64, "Q", "__lua", False)))
    report = get_keybinds()
    assert "Main modifier: SUPER" in report
    assert "config names ALT but live bindings use SUPER" in report


def test_modifier_hint_for_ambient_desktop_context(hypr_home, monkeypatch):
    monkeypatch.setattr(keybinds, "_live_hyprland_binds", lambda: _live((8, "Q", "__lua", False)))
    hint = main_modifier_hint()
    assert "main modifier is ALT (Left Alt), not Super" in hint


def test_no_desktop_config_is_reported_plainly(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(keybinds, "_live_hyprland_binds", lambda: None)
    assert "No supported keybinding source" in get_keybinds()
    assert main_modifier_hint() == ""
