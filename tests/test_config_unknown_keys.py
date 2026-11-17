"""Typos in config.yaml currently vanish without a trace."""

import pytest

from src.config import load_config


def test_load_config_reports_unknown_nested_key(tmp_path, capsys):
    # A mistyped key (extra 'a' in vad_silence_duration) is dropped by pydantic's
    # default ignore-extra behavior: the user changes the silence window, Adam
    # keeps using 1.25s, and no log line mentions why.
    path = tmp_path / "config.yaml"
    path.write_text(
        "audio:\n"
        "  vad_silence_duuration: 2.5\n"
        "  vad_command_silence_duration: 3.0\n"
        "wake:\n"
        "  threshld: 0.9\n",
        encoding="utf-8",
    )
    cfg = load_config(str(path))
    assert cfg.audio.vad_command_silence_duration == 3.0  # valid sibling still applies
    err = capsys.readouterr().err
    assert "audio.vad_silence_duuration" in err, "unknown config key vanished silently"
    assert "wake.threshld" in err


def test_load_config_reports_unknown_section(tmp_path, capsys):
    path = tmp_path / "config.yaml"
    path.write_text("auddio:\n  vad_silence_duration: 2.0\n", encoding="utf-8")
    load_config(str(path))
    err = capsys.readouterr().err
    assert "auddio" in err, "an entire mistyped section vanished silently"


def test_shipped_example_config_contains_no_unknown_keys(tmp_path, capsys):
    """config.yaml.example is the schema's user-facing twin; a key it documents
    must be one the schema actually accepts (custom_tools is loaded separately
    by CustomToolManager and is allowed)."""
    import shutil

    example = tmp_path / "config.yaml"
    shutil.copyfile("config.yaml.example", example)
    load_config(str(example))
    err = capsys.readouterr().err
    assert "unknown config key" not in err, f"example config advertises dead keys:\n{err}"
