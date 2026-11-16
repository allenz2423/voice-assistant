from datetime import datetime, timedelta

import pytest

from src.tools.reminders import ReminderManager


pytestmark = pytest.mark.skipif(
    __import__("shutil").which("remind") is None,
    reason="Remind system package is required",
)


def _future_local_time(days=2):
    return (datetime.now().astimezone() + timedelta(days=days)).replace(tzinfo=None, hour=9, minute=15, second=0, microsecond=0)


def test_create_list_cancel_reminder_and_preserve_user_config(tmp_path):
    (tmp_path / "personal.rem").write_text(
        "REM 1 Jan 2099 MSG User-owned event\n", encoding="utf-8"
    )
    manager = ReminderManager(tmp_path)
    result = manager.create_reminder(
        "Pick up groceries", _future_local_time().isoformat(timespec="minutes")
    )
    assert "ID " in result
    reminder_id = result.rsplit("ID ", 1)[1].rstrip(" ).")

    listing = manager.list_reminders()
    assert "Pick up groceries" in listing
    assert "User-owned event" in listing

    assert "Cancelled" in manager.cancel_reminder(reminder_id)
    assert "Pick up groceries" not in manager.list_reminders()
    assert "User-owned event" in manager.list_reminders()


@pytest.mark.parametrize("repeat", ["daily", "weekly", "monthly", "yearly"])
def test_create_recurring_reminder(tmp_path, repeat):
    manager = ReminderManager(tmp_path)
    result = manager.create_reminder(
        "Recurring task", _future_local_time().isoformat(timespec="minutes"), repeat
    )
    assert "Reminder set" in result
    assert "Recurring task" in manager.list_reminders()


def test_invalid_reminder_does_not_write(tmp_path):
    manager = ReminderManager(tmp_path)
    result = manager.create_reminder("", "not a date")
    assert "message" in result.lower()
    assert not manager.adam_file.exists()


def test_cancel_reminder_rewrite_survives_interrupted_write(tmp_path, monkeypatch):
    # cancel_reminder rewrote the whole adam.rem with Path.write_text, which
    # truncates the target before any bytes land: a daemon killed inside that
    # window left a 0-byte file and destroyed every other Adam reminder.
    manager = ReminderManager(tmp_path)
    manager.adam_file.write_text(
        "# ADAM-ID:aaa11111\nREM Wednesday AT 09:00 MSG Keep me\n"
        "# ADAM-ID:bbb22222\nREM Thursday AT 10:00 MSG Cancel me\n",
        encoding="utf-8",
    )

    real_write_text = type(manager.adam_file).write_text

    def interrupting_write_text(self, data, *args, **kwargs):
        # Emulate the process being killed after truncate, before the payload.
        real_write_text(self, "", *args, **kwargs)
        raise OSError("Simulated crash mid-rewrite")

    monkeypatch.setattr(type(manager.adam_file), "write_text", interrupting_write_text)
    try:
        manager.cancel_reminder("bbb22222")
    except OSError:
        pass

    # Torn-free contract: an interrupted rewrite leaves adam.rem either fully
    # intact or fully replaced — never truncated. Pre-fix this read back as ''.
    content = manager.adam_file.read_text(encoding="utf-8")
    assert "Keep me" in content, "interrupted rewrite destroyed the surviving reminder"
    assert not list(tmp_path.glob("*.tmp")), "leftover temp file"

    monkeypatch.undo()
    assert "Cancelled" in manager.cancel_reminder("bbb22222")
    remaining = manager.adam_file.read_text(encoding="utf-8")
    assert "Keep me" in remaining and "Cancel me" not in remaining
