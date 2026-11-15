"""create_reminder must accept timezone-aware ISO times.

The model-authored `when` argument routinely carries an offset
("2027-06-01T09:00:00+00:00" / trailing Z). create_reminder parsed it into an
aware datetime, normalized with astimezone(), then compared it against a naive
datetime.now() — a TypeError that escapes the dispatch (no try/except at the
create_reminder call site) and kills the tool round instead of answering.

These tests monkeypatch _available/_run so they never require or execute the
real `remind` binary.
"""

import subprocess
from datetime import datetime, timedelta, timezone

from src.tools.reminders import ReminderManager


def _stub_manager(tmp_path, monkeypatch):
    manager = ReminderManager(tmp_path)
    monkeypatch.setattr(manager, "_available", lambda: True)

    def fake_run(*args, input_text=None):
        return subprocess.CompletedProcess(args=list(args), returncode=0, stdout="", stderr="")

    monkeypatch.setattr(manager, "_run", fake_run)
    return manager


def test_create_reminder_accepts_utc_offset_time(tmp_path, monkeypatch):
    manager = _stub_manager(tmp_path, monkeypatch)
    future = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat(timespec="minutes")
    assert "+00:00" in future
    result = manager.create_reminder("Dentist", future)
    assert "Reminder set" in result, result
    assert manager.adam_file.exists()
    assert "Dentist" in manager.adam_file.read_text(encoding="utf-8")


def test_create_reminder_past_offset_time_reports_already_passed(tmp_path, monkeypatch):
    manager = _stub_manager(tmp_path, monkeypatch)
    result = manager.create_reminder("Old thing", "2000-01-01T12:00:00+00:00")
    assert "already passed" in result, result
    assert not manager.adam_file.exists()
