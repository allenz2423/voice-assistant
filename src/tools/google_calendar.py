"""Google Calendar tools over Adam's own Google authorization.

Plain synchronous functions returning short, spoken-friendly strings. All HTTP
goes through ``google_account.api_request`` (looked up at call time so tests
can patch it).
"""

from __future__ import annotations

import os
import re
import urllib.parse
from datetime import date, datetime, timedelta
from functools import wraps
from pathlib import Path
from typing import Any, Callable

from src.tools import google_account

CALENDAR_API = "https://www.googleapis.com/calendar/v3"

_LOCALTIME = Path("/etc/localtime")


def local_tz_name(localtime: Path | None = None) -> str:
    """IANA zone name from $TZ or the /etc/localtime symlink, else ''."""
    env = (os.environ.get("TZ") or "").lstrip(":")
    if env and "/" in env and not env.startswith("/"):
        return env
    link = localtime or _LOCALTIME
    try:
        target = os.path.realpath(link) if link.is_symlink() else ""
    except OSError:
        return ""
    marker = "zoneinfo/"
    if marker in target:
        name = target.split(marker, 1)[1]
        for prefix in ("posix/", "right/"):
            if name.startswith(prefix):
                name = name[len(prefix):]
        return name
    return ""


def _google_errors(func: Callable[..., str]) -> Callable[..., str]:
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> str:
        try:
            return func(*args, **kwargs)
        except google_account.GoogleAuthRequired as exc:
            return (
                f"Google Calendar is not connected: {exc} "
                f"(Ask the user to run `{google_account.AUTH_COMMAND}`.)"
            )
        except google_account.GoogleAPIError as exc:
            return f"Google Calendar request failed: {exc}"

    return wrapper


def _cal_url(calendar_id: str, suffix: str = "") -> str:
    cid = urllib.parse.quote((calendar_id or "primary").strip() or "primary", safe="")
    return f"{CALENDAR_API}/calendars/{cid}/events{suffix}"


def _event_url(calendar_id: str, event_id: str) -> str:
    return _cal_url(calendar_id, "/" + urllib.parse.quote(event_id.strip(), safe=""))


def parse_when(value: str) -> datetime | date:
    """Parse ISO 8601, 'YYYY-MM-DD HH:MM' (local) or 'YYYY-MM-DD' (all-day)."""
    text = (value or "").strip()
    if not text:
        raise ValueError("empty time")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return date.fromisoformat(text)
    text = re.sub(r"[Zz]$", "+00:00", text)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(
            f"Could not understand the time '{value}'. Use ISO 8601, 'YYYY-MM-DD HH:MM', or 'YYYY-MM-DD'."
        ) from None
    if parsed.tzinfo is None:
        # Naive input is a local wall-clock time: astimezone() resolves the
        # offset for that date through OS timezone rules. Stamping today's
        # snapshot offset shifts any date across a DST boundary by the delta.
        parsed = parsed.astimezone()
    return parsed


def _time_field(value: datetime | date) -> dict[str, str]:
    if isinstance(value, datetime):
        field = {"dateTime": value.isoformat()}
        name = local_tz_name()
        if name:
            field["timeZone"] = name
        return field
    return {"date": value.isoformat()}


def _parse_api_time(field: dict[str, Any] | None) -> datetime | date | None:
    if not field:
        return None
    if field.get("dateTime"):
        try:
            return datetime.fromisoformat(re.sub(r"Z$", "+00:00", str(field["dateTime"]))).astimezone()
        except ValueError:
            return None
    if field.get("date"):
        try:
            return date.fromisoformat(str(field["date"]))
        except ValueError:
            return None
    return None


def _fmt(value: datetime | date | None, *, end: bool = False) -> str:
    if value is None:
        return "?"
    if isinstance(value, datetime):
        return value.strftime("%a %b %d %H:%M")
    if end:  # all-day end dates are exclusive
        value = value - timedelta(days=1)
    return value.strftime("%a %b %d")


def _describe(event: dict[str, Any]) -> str:
    start = _parse_api_time(event.get("start"))
    end = _parse_api_time(event.get("end"))
    title = event.get("summary") or "(untitled)"
    if isinstance(start, date) and not isinstance(start, datetime):
        last = _fmt(end, end=True) if end else _fmt(start)
        when = f"all day {_fmt(start)}" + (f" to {last}" if last != _fmt(start) else "")
    else:
        if isinstance(start, datetime) and isinstance(end, datetime) and start.date() == end.date():
            when = f"{_fmt(start)} to {end.strftime('%H:%M')}"
        else:
            when = f"{_fmt(start)} to {_fmt(end)}"
    text = f"{title} — {when}"
    if event.get("location"):
        text += f" at {event['location']}"
    return text + f" [id {event.get('id', '?')}]"


@_google_errors
def list_events(days: int = 7, query: str = "", limit: int = 20, calendar_id: str = "primary") -> str:
    """List upcoming events within the next ``days`` days."""
    days = max(1, min(int(days or 7), 366))
    limit = max(1, min(int(limit or 20), 100))
    now = datetime.now().astimezone()
    params: dict[str, Any] = {
        "timeMin": now.isoformat(),
        "timeMax": (now + timedelta(days=days)).isoformat(),
        "singleEvents": "true",
        "orderBy": "startTime",
        "maxResults": limit,
    }
    if (query or "").strip():
        params["q"] = query.strip()
    tz_name = local_tz_name()
    if tz_name:
        params["timeZone"] = tz_name
    data = google_account.api_request("GET", _cal_url(calendar_id), params=params)
    items = [item for item in (data.get("items") or []) if item.get("status") != "cancelled"][:limit]
    span = "today" if days == 1 else f"the next {days} days"
    if not items:
        return f"No events matching '{query.strip()}' in {span}." if query.strip() else f"No events in {span}."
    lines = [f"{len(items)} event(s) in {span}:"]
    lines.extend(f"{i}. {_describe(item)}" for i, item in enumerate(items, 1))
    return "\n".join(lines)


def _resolve_range(start: str, end: str) -> tuple[datetime | date, datetime | date]:
    begin = parse_when(start)
    if end.strip():
        finish = parse_when(end)
        if isinstance(begin, datetime) != isinstance(finish, datetime):
            raise ValueError("Start and end must both be all-day dates or both be times.")
        if finish <= begin:  # type: ignore[operator]
            raise ValueError("The end must be after the start.")
    elif isinstance(begin, datetime):
        finish = begin + timedelta(hours=1)
    else:
        finish = begin + timedelta(days=1)
    return begin, finish


@_google_errors
def create_event(
    title: str = "",
    start: str = "",
    end: str = "",
    description: str = "",
    location: str = "",
    text: str = "",
    calendar_id: str = "primary",
) -> str:
    """Create an event from natural ``text`` (quickAdd) or explicit fields."""
    if (text or "").strip():
        event = google_account.api_request(
            "POST", _cal_url(calendar_id, "/quickAdd"), params={"text": text.strip()}
        )
        return "Created " + _describe(event) + "."
    if not (title or "").strip() or not (start or "").strip():
        return "To create an event I need a title and a start time (or a natural-language description)."
    try:
        begin, finish = _resolve_range(start, end or "")
    except ValueError as exc:
        return str(exc)
    body: dict[str, Any] = {
        "summary": title.strip(),
        "start": _time_field(begin),
        "end": _time_field(finish),
    }
    if (description or "").strip():
        body["description"] = description.strip()
    if (location or "").strip():
        body["location"] = location.strip()
    event = google_account.api_request("POST", _cal_url(calendar_id), json=body)
    return "Created " + _describe(event) + "."


@_google_errors
def update_event(
    event_id: str,
    title: str = "",
    start: str = "",
    end: str = "",
    description: str = "",
    location: str = "",
    calendar_id: str = "primary",
) -> str:
    """Patch only the provided fields of an existing event."""
    event_id = (event_id or "").strip()
    if not event_id:
        return "An event id is required to update an event."
    body: dict[str, Any] = {}
    if (title or "").strip():
        body["summary"] = title.strip()
    if (description or "").strip():
        body["description"] = description.strip()
    if (location or "").strip():
        body["location"] = location.strip()
    try:
        if (start or "").strip():
            begin, finish = _resolve_range(start, end or "")
            body["start"] = _time_field(begin)
            body["end"] = _time_field(finish)
        elif (end or "").strip():
            body["end"] = _time_field(parse_when(end))
    except ValueError as exc:
        return str(exc)
    if not body:
        return "Nothing to update: give a new title, time, description, or location."
    event = google_account.api_request("PATCH", _event_url(calendar_id, event_id), json=body)
    return "Updated " + _describe(event) + "."


@_google_errors
def delete_event(event_id: str, calendar_id: str = "primary") -> str:
    """Delete one event."""
    event_id = (event_id or "").strip()
    if not event_id:
        return "An event id is required to delete an event."
    google_account.api_request("DELETE", _event_url(calendar_id, event_id))
    return f"Deleted event {event_id}."
