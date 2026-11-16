import os
import time
from datetime import datetime, timedelta

import pytest

from src.tools.noctalia_calendar import NoctaliaCalendar


def future_local_time():
    return (datetime.now().astimezone() + timedelta(days=2)).replace(
        hour=9, minute=15, second=0, microsecond=0
    )


@pytest.fixture
def ny_timezone():
    """Pin a DST-observing zone for one test, then fully restore the process."""
    original = os.environ.get("TZ")
    os.environ["TZ"] = "America/New_York"
    time.tzset()
    yield
    if original is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = original
    time.tzset()


def test_event_after_dst_transition_keeps_requested_wall_clock(ny_timezone, tmp_path):
    """A naive time past a DST boundary must not shift by the offset delta.

    `_parse_when` stamped *today's fixed UTC offset* onto naive input, so the
    2027-03-15 09:00 standup (EDT started 2027-03-14) was converted to
    10:00 local and written to the watched vdir an hour late.
    """
    manager = NoctaliaCalendar(tmp_path / "adam")
    result = manager.create_event("Standup", "2027-03-15T09:00", alarm_minutes=0)
    event_id = result.rsplit("Event ID ", 1)[1]
    content = (manager.collection / f"{event_id}.ics").read_text(encoding="utf-8")
    assert "DTSTART:20270315T090000" in content
    assert "9:00 AM" in manager.list_events()


def test_create_list_cancel_vdir_event(tmp_path):
    manager = NoctaliaCalendar(tmp_path / "calendars" / "adam")
    result = manager.create_event(
        "Pick up groceries, please",
        future_local_time().isoformat(timespec="minutes"),
        alarm_minutes=5,
    )
    event_id = result.rsplit("Event ID ", 1)[1]
    event_file = manager.collection / f"{event_id}.ics"
    content = event_file.read_text(encoding="utf-8")
    assert "BEGIN:VCALENDAR" in content
    assert "TRIGGER:-PT5M" in content
    assert "SUMMARY:Pick up groceries\\, please" in content
    assert "Pick up groceries, please" in manager.list_events()

    assert "Removed event" in manager.cancel_event(event_id)
    assert not event_file.exists()
    assert "no upcoming adam events" in manager.list_events().lower()


def test_recurring_event_and_at_start_alarm(tmp_path):
    manager = NoctaliaCalendar(tmp_path / "adam")
    result = manager.create_event(
        "Weekly check-in",
        future_local_time().isoformat(timespec="minutes"),
        alarm_minutes=0,
        repeat="weekly",
    )
    event_id = result.rsplit("Event ID ", 1)[1]
    content = (manager.collection / f"{event_id}.ics").read_text(encoding="utf-8")
    assert "RRULE:FREQ=WEEKLY" in content
    assert "TRIGGER:PT0S" in content


def test_cancel_rejects_unowned_or_invalid_id():
    assert "provide the event ID" in NoctaliaCalendar().cancel_event("personal-event")
