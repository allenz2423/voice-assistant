"""Offline tests for the Google Calendar tools (api_request is always patched)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import os
import time

import pytest

from src.tools import google_account, google_calendar as gc


@pytest.fixture
def calls(monkeypatch):
    recorded: list[dict] = []
    responses: list = []

    def fake(method, url, *, params=None, json=None, timeout=20):
        recorded.append({"method": method, "url": url, "params": params, "json": json})
        if responses:
            item = responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return {}

    monkeypatch.setattr(google_account, "api_request", fake)
    monkeypatch.setattr(gc, "local_tz_name", lambda localtime=None: "America/New_York")
    recorded_obj = type("Calls", (), {})()
    recorded_obj.log = recorded
    recorded_obj.queue = responses
    return recorded_obj


def test_parse_when_variants():
    assert gc.parse_when("2026-11-20") == date(2026, 11, 20)
    local = gc.parse_when("2026-11-20 14:30")
    assert isinstance(local, datetime) and local.tzinfo is not None
    assert (local.hour, local.minute) == (14, 30)
    utc = gc.parse_when("2026-11-20T14:30:00Z")
    assert utc.utcoffset() == timedelta(0)
    with pytest.raises(ValueError):
        gc.parse_when("next tuesday")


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


def test_parse_when_across_dst_transition_keeps_wall_clock(ny_timezone):
    """Naive times past a DST boundary must keep their wall clock and correct offset.

    parse_when stamped today's fixed offset (-05:00 in winter), so a spring
    event kept hour 09:00 but carried the wrong absolute instant, and
    _parse_api_time rendered an already-correct EDT API timestamp an hour off.
    """
    spring = gc.parse_when("2027-03-15 09:00")  # day after US DST start
    assert (spring.hour, spring.minute) == (9, 0)
    assert spring.utcoffset() == timedelta(hours=-4)
    shown = gc._parse_api_time({"dateTime": "2027-03-15T09:00:00-04:00"})
    assert (shown.hour, shown.minute) == (9, 0)


def test_local_tz_name_from_symlink(tmp_path, monkeypatch):
    monkeypatch.delenv("TZ", raising=False)
    zone = tmp_path / "usr" / "share" / "zoneinfo" / "Europe" / "Paris"
    zone.parent.mkdir(parents=True)
    zone.write_bytes(b"TZif")
    link = tmp_path / "localtime"
    link.symlink_to(zone)
    assert gc.local_tz_name(link) == "Europe/Paris"
    plain = tmp_path / "plain"
    plain.write_bytes(b"TZif")
    assert gc.local_tz_name(plain) == ""


def test_list_events_formats(calls):
    calls.queue.append(
        {
            "items": [
                {
                    "id": "e1",
                    "summary": "Standup",
                    "start": {"dateTime": "2026-11-16T09:00:00-05:00"},
                    "end": {"dateTime": "2026-11-16T09:15:00-05:00"},
                    "location": "Room 4",
                },
                {"id": "e2", "summary": "Holiday", "start": {"date": "2026-11-26"}, "end": {"date": "2026-11-27"}},
                {"id": "e3", "status": "cancelled", "summary": "Gone"},
            ]
        }
    )
    out = gc.list_events(days=14, query="team", limit=5)
    assert "2 event(s)" in out
    assert "Standup" in out and "Room 4" in out and "[id e1]" in out
    assert "Holiday — all day Thu Nov 26" in out and "to" not in out.split("Holiday")[1].split("[")[0]
    assert "Gone" not in out
    req = calls.log[0]
    assert req["method"] == "GET" and req["url"].endswith("/calendars/primary/events")
    assert req["params"]["q"] == "team" and req["params"]["maxResults"] == 5
    assert req["params"]["singleEvents"] == "true" and req["params"]["timeZone"] == "America/New_York"


def test_list_events_empty(calls):
    calls.queue.append({"items": []})
    assert "No events" in gc.list_events(days=1)


def test_create_event_quick_add(calls):
    calls.queue.append({"id": "q1", "summary": "Dinner", "start": {"dateTime": "2026-11-14T19:00:00-05:00"},
                        "end": {"dateTime": "2026-11-14T20:00:00-05:00"}})
    out = gc.create_event(text="Dinner with Ann tomorrow 7pm")
    assert out.startswith("Created Dinner")
    req = calls.log[0]
    assert req["method"] == "POST" and req["url"].endswith("/events/quickAdd")
    assert req["params"] == {"text": "Dinner with Ann tomorrow 7pm"}


def test_create_event_timed_defaults_one_hour(calls):
    calls.queue.append({"id": "n1", "summary": "Dentist"})
    out = gc.create_event(title="Dentist", start="2026-11-20 14:30", location="Main St")
    assert "Created Dentist" in out
    body = calls.log[0]["json"]
    start = datetime.fromisoformat(body["start"]["dateTime"])
    end = datetime.fromisoformat(body["end"]["dateTime"])
    assert end - start == timedelta(hours=1)
    assert (start.hour, start.minute) == (14, 30)
    assert body["start"]["timeZone"] == "America/New_York"
    assert body["location"] == "Main St" and "description" not in body


def test_create_event_all_day(calls):
    calls.queue.append({"id": "a1"})
    gc.create_event(title="Trip", start="2026-12-01")
    body = calls.log[0]["json"]
    assert body["start"] == {"date": "2026-12-01"} and body["end"] == {"date": "2026-12-02"}


def test_create_event_validation(calls):
    assert "title and a start" in gc.create_event(title="x")
    assert "after the start" in gc.create_event(title="x", start="2026-11-20 10:00", end="2026-11-20 09:00")
    assert "both" in gc.create_event(title="x", start="2026-11-20", end="2026-11-20 09:00")
    assert calls.log == []


def test_update_event_patches_only_given_fields(calls):
    calls.queue.append({"id": "e/1", "summary": "Renamed"})
    out = gc.update_event("e/1", title="Renamed", calendar_id="team@group.calendar.google.com")
    assert "Updated Renamed" in out
    req = calls.log[0]
    assert req["method"] == "PATCH"
    assert req["json"] == {"summary": "Renamed"}
    assert req["url"].endswith("/calendars/team%40group.calendar.google.com/events/e%2F1")


def test_update_event_requires_changes(calls):
    assert "Nothing to update" in gc.update_event("e1")
    assert calls.log == []


def test_delete_event(calls):
    out = gc.delete_event("e1")
    assert out == "Deleted event e1."
    assert calls.log[0]["method"] == "DELETE" and calls.log[0]["url"].endswith("/events/e1")


def test_auth_required_message(calls):
    calls.queue.append(google_account.GoogleAuthRequired())
    out = gc.list_events()
    assert google_account.AUTH_COMMAND in out and "not connected" in out.lower()


def test_api_error_message(calls):
    calls.queue.append(google_account.GoogleAPIError("Not found: x", 404))
    assert gc.delete_event("e1").startswith("Google Calendar request failed")
