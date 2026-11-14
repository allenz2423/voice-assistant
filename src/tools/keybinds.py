"""Read the user's real desktop keybindings instead of guessing them.

Models tend to assume Super is the main modifier. This module reports what the
compositor actually uses: live bindings from Hyprland (``hyprctl binds -j``)
for the true modifiers, and the config file for what each binding does (live
Lua bindings only expose an opaque ``__lua`` dispatcher). sway/i3 configs are
parsed directly. Everything here is read-only.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# Hyprland/xkb modifier mask bits.
_MOD_BITS = (
    (64, "SUPER"),
    (4, "CTRL"),
    (8, "ALT"),
    (1, "SHIFT"),
    (2, "CAPS"),
    (16, "MOD2"),
    (32, "MOD3"),
    (128, "MOD5"),
)
_MOD_ALIASES = {
    "super": "SUPER", "mod4": "SUPER", "win": "SUPER", "windows": "SUPER", "meta": "SUPER", "logo": "SUPER",
    "alt": "ALT", "mod1": "ALT", "lalt": "ALT", "alt_l": "ALT",
    "ctrl": "CTRL", "control": "CTRL", "shift": "SHIFT",
}
MAX_LISTED_BINDS = 80


@dataclass(frozen=True)
class Keybind:
    combo: str
    action: str
    source: str = ""


def decode_modmask(mask: int) -> list[str]:
    """Hyprland modmask -> ordered modifier names (e.g. 9 -> ["ALT", "SHIFT"])."""
    return [name for bit, name in _MOD_BITS if int(mask) & bit]


def _normalize_mods(text: str) -> list[str]:
    mods = []
    for part in re.split(r"[\s+_]+", text.strip()):
        if part:
            mods.append(_MOD_ALIASES.get(part.casefold(), part.upper()))
    return mods


def _combo_key(combo: str) -> frozenset[str]:
    return frozenset(part.strip().casefold() for part in combo.split("+") if part.strip())


def _config_home() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")


# ---------------------------------------------------------------- Hyprland

def _live_hyprland_binds() -> list[dict] | None:
    if not shutil.which("hyprctl") or not os.environ.get("HYPRLAND_INSTANCE_SIGNATURE"):
        return None
    try:
        result = subprocess.run(
            ["hyprctl", "binds", "-j"], capture_output=True, text=True, timeout=3
        )
        data = json.loads(result.stdout or "[]")
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return data if isinstance(data, list) else None


def _lua_string_vars(text: str) -> dict[str, str]:
    return {
        name: value
        for name, value in re.findall(
            r"^\s*local\s+([A-Za-z_]\w*)\s*=\s*[\"']([^\"']*)[\"']", text, re.MULTILINE
        )
    }


def _eval_lua_concat(expression: str, variables: dict[str, str]) -> str:
    parts = []
    for piece in expression.split(".."):
        piece = piece.strip()
        literal = re.fullmatch(r"[\"'](.*)[\"']", piece)
        if literal:
            parts.append(literal.group(1))
        elif piece in variables:
            parts.append(variables[piece])
        else:
            parts.append(piece)
    return "".join(parts)


def _expand_simple_lua_loops(text: str) -> str:
    """Unroll ``for i = a, b do ... end`` blocks of binds (e.g. workspace keys).

    Supports the common ``local key = i % 10`` / ``tostring(i)`` idiom; anything
    more complex is left as-is and falls back to live bindings.
    """
    pattern = re.compile(
        r"^[ \t]*for\s+(\w+)\s*=\s*(\d+)\s*,\s*(\d+)\s+do\s*\n(.*?)^[ \t]*end\b",
        re.MULTILINE | re.DOTALL,
    )

    def unroll(match: re.Match) -> str:
        var, start, stop, body = match.group(1), int(match.group(2)), int(match.group(3)), match.group(4)
        if stop - start > 50:
            return match.group(0)
        key_def = re.search(r"local\s+(\w+)\s*=\s*(.+)", body)
        out = []
        for value in range(start, stop + 1):
            chunk = body
            if key_def:
                expr = re.sub(r"--.*$", "", key_def.group(2)).strip()
                wrapped = re.fullmatch(r"tostring\(\s*(.+?)\s*\)", expr)
                if wrapped:
                    expr = wrapped.group(1)
                modulo = re.fullmatch(rf"{var}\s*%\s*(\d+)", expr)
                if modulo:
                    key_value = value % int(modulo.group(1))
                elif expr == var:
                    key_value = value
                else:
                    return match.group(0)
                chunk = re.sub(rf"\b{key_def.group(1)}\b(?!\s*=)", f'"{key_value}"', chunk)
                chunk = chunk.replace(key_def.group(0), "")
            chunk = re.sub(rf"\b{var}\b", str(value), chunk)
            out.append(chunk)
        return "".join(out)

    return pattern.sub(unroll, text)


def parse_hyprland_lua(text: str) -> tuple[str | None, list[Keybind]]:
    """Return (main modifier, binds) from a Hyprland Lua config."""
    text = _expand_simple_lua_loops(text)
    variables = _lua_string_vars(text)
    main_mod = variables.get("mainMod") or variables.get("mod")
    binds: list[Keybind] = []
    for line in text.splitlines():
        code = re.sub(r"--.*$", "", line).strip()
        match = re.match(r"hl\.bind[a-z]*\(\s*(.+?)\s*,\s*(hl\..+)\)\s*$", code)
        if not match:
            continue
        combo_raw = _eval_lua_concat(match.group(1), variables)
        mods, _, key = combo_raw.rpartition("+")
        combo = " + ".join([*_normalize_mods(mods), key.strip()]) if mods else key.strip()
        action = re.sub(r"^hl\.(?:dsp\.)?", "", match.group(2).strip())
        action = re.sub(
            r"\b([A-Za-z_]\w*)\b(?=\s*[,)])",
            # Keep the variable name so "terminal" and "alacritty" both match.
            lambda m: f'{m.group(1)}="{variables[m.group(1)]}"' if m.group(1) in variables else m.group(1),
            action,
        )
        binds.append(Keybind(combo=combo, action=action))
    return (" + ".join(_normalize_mods(main_mod)) if main_mod else None), binds


def parse_hyprland_conf(text: str) -> tuple[str | None, list[Keybind]]:
    """Return (main modifier, binds) from a classic hyprland.conf."""
    variables = {
        name: value.strip()
        for name, value in re.findall(r"^\s*\$(\w+)\s*=\s*(.+?)\s*(?:#.*)?$", text, re.MULTILINE)
    }

    def expand(value: str) -> str:
        return re.sub(r"\$(\w+)", lambda m: variables.get(m.group(1), m.group(0)), value)

    binds: list[Keybind] = []
    for mods, key, rest in re.findall(
        r"^\s*bind[a-z]*\s*=\s*([^,]*),\s*([^,]+),\s*(.+?)\s*(?:#.*)?$", text, re.MULTILINE
    ):
        modifiers = _normalize_mods(expand(mods))
        combo = " + ".join([*modifiers, key.strip()]) if modifiers else key.strip()
        dispatcher, _, argument = (part.strip() for part in rest.partition(","))
        binds.append(Keybind(combo=combo, action=f"{dispatcher} {expand(argument)}".strip()))
    main_mod = variables.get("mainMod")
    return (" + ".join(_normalize_mods(main_mod)) if main_mod else None), binds


def _hyprland_report(query: str) -> str | None:
    live = _live_hyprland_binds()
    config_dir = _config_home() / "hypr"
    config_path = next(
        (path for path in (config_dir / "hyprland.lua", config_dir / "hyprland.conf") if path.is_file()),
        None,
    )
    if live is None and config_path is None:
        return None

    config_mod, binds = None, []
    if config_path is not None:
        try:
            text = config_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        parser = parse_hyprland_lua if config_path.suffix == ".lua" else parse_hyprland_conf
        config_mod, binds = parser(text)

    live_mod = None
    if live:
        masks = Counter(
            int(item.get("modmask", 0)) for item in live
            if isinstance(item, dict) and int(item.get("modmask", 0) or 0)
        )
        if masks:
            # The base modifier shared by most bindings (e.g. 8 and 9 -> ALT).
            names = Counter()
            for mask, count in masks.items():
                for name in decode_modmask(mask):
                    if name != "SHIFT":
                        names[name] += count
            if names:
                live_mod = names.most_common(1)[0][0]
        # Live bindings the config parse could not attribute (for example ones
        # generated in Lua loops) are still real; list them by their keys.
        known = {_combo_key(bind.combo) for bind in binds}
        for item in live:
            if not isinstance(item, dict):
                continue
            combo = " + ".join([*decode_modmask(int(item.get("modmask", 0) or 0)), str(item.get("key", ""))])
            if _combo_key(combo) in known:
                continue
            description = str(item.get("description") or "").strip()
            dispatcher = str(item.get("dispatcher", ""))
            if description:
                action = description
            elif dispatcher == "__lua":
                action = "(defined in config logic)"
            else:
                action = f"{dispatcher} {item.get('arg', '')}".strip()
            if item.get("mouse"):
                action = f"mouse: {action}"
            known.add(_combo_key(combo))
            binds.append(Keybind(combo=combo, action=action))

    main_mod = live_mod or config_mod
    header = [f"Compositor: Hyprland. Main modifier: {main_mod or 'unknown'}"
              + (" (Left Alt, not Super)." if main_mod == "ALT" else ".")]
    if live_mod and config_mod and live_mod != config_mod:
        header.append(f"Note: the config names {config_mod} but live bindings use {live_mod}; live wins.")
    sources = []
    if live is not None:
        sources.append("live hyprctl bindings")
    if config_path is not None:
        sources.append(str(config_path).replace(str(Path.home()), "~", 1))
    header.append("Sources: " + ", ".join(sources) + ".")
    return _format(header, binds, query)


# ------------------------------------------------------------- sway / i3

def parse_sway_config(text: str) -> tuple[str | None, list[Keybind]]:
    variables = dict(re.findall(r"^\s*set\s+\$(\w+)\s+(\S+)", text, re.MULTILINE))

    def expand(value: str) -> str:
        return re.sub(r"\$(\w+)", lambda m: variables.get(m.group(1), m.group(0)), value)

    binds = []
    for flags_combo, action in re.findall(r"^\s*bindsym\s+((?:--\S+\s+)*\S+)\s+(.+?)\s*$", text, re.MULTILINE):
        combo_text = expand(flags_combo.split()[-1])
        *mods, key = combo_text.split("+")
        combo = " + ".join([*_normalize_mods(" ".join(mods)), key]) if mods else key
        binds.append(Keybind(combo=combo, action=expand(action)))
    main_mod = variables.get("mod")
    return (" + ".join(_normalize_mods(main_mod)) if main_mod else None), binds


def _sway_like_report(query: str) -> str | None:
    for name, path in (("sway", _config_home() / "sway/config"), ("i3", _config_home() / "i3/config")):
        if path.is_file():
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            main_mod, binds = parse_sway_config(text)
            header = [
                f"Compositor: {name}. Main modifier: {main_mod or 'unknown'}.",
                f"Source: {str(path).replace(str(Path.home()), '~', 1)}.",
            ]
            return _format(header, binds, query)
    return None


# ------------------------------------------------------------------ shared

def _format(header: list[str], binds: list[Keybind], query: str) -> str:
    query = str(query or "").strip().casefold()
    selected = [
        bind for bind in binds
        if not query or query in bind.combo.casefold() or query in bind.action.casefold()
    ]
    lines = list(header)
    if query and not selected:
        lines.append(f"No binding matches {query!r}; {len(binds)} bindings were found.")
    for bind in selected[:MAX_LISTED_BINDS]:
        lines.append(f"{bind.combo} -> {bind.action}")
    if len(selected) > MAX_LISTED_BINDS:
        lines.append(f"[{len(selected) - MAX_LISTED_BINDS} more; pass a query to narrow the list]")
    return "\n".join(lines)


def get_keybinds(query: str = "") -> str:
    """Report the desktop's main modifier and keybindings, optionally filtered."""
    for report in (_hyprland_report, _sway_like_report):
        result = report(query)
        if result:
            return result
    return (
        "No supported keybinding source was found (Hyprland, sway, or i3). "
        f"Desktop configs normally live under {_config_home()}; read them with read_file."
    )


def main_modifier_hint() -> str:
    """One-line modifier hint for ambient desktop context ("" when unknown)."""
    try:
        first = get_keybinds("\u0000").splitlines()[0]
    except Exception:
        return ""
    match = re.search(r"Main modifier: ([A-Z+ ]+)", first)
    if not match or match.group(1).strip() == "unknown":
        return ""
    modifier = match.group(1).strip().rstrip(".")
    extra = " (Left Alt), not Super" if modifier == "ALT" else ""
    return f"Keyboard: the desktop's main modifier is {modifier}{extra}; use get_keybinds for exact shortcuts."
