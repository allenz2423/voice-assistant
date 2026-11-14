"""Offline tests for the Gmail tools (api_request is always patched)."""

from __future__ import annotations

import base64
import email
from email import policy

import pytest

from src.tools import gmail, google_account


def _b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii").rstrip("=")


class FakeAPI:
    def __init__(self, routes):
        self.routes = routes
        self.calls: list[tuple[str, str, dict]] = []

    def __call__(self, method, url, *, params=None, json=None, timeout=20):
        self.calls.append((method, url, {"params": params, "json": json}))
        path = url.removeprefix(gmail.GMAIL_API)
        handler = self.routes.get((method, path))
        if handler is None:
            raise AssertionError(f"unexpected call {method} {path}")
        return handler(params, json) if callable(handler) else handler


@pytest.fixture
def install(monkeypatch):
    def _install(routes):
        fake = FakeAPI(routes)
        monkeypatch.setattr(google_account, "api_request", fake)
        return fake

    return _install


def _meta(mid, sender, subject, snippet="hi"):
    return {
        "id": mid,
        "threadId": "t-" + mid,
        "snippet": snippet,
        "payload": {
            "headers": [
                {"name": "From", "value": sender},
                {"name": "Subject", "value": subject},
                {"name": "Date", "value": "Fri, 13 Nov 2026 09:00:00 -0500"},
            ]
        },
    }


def test_list_emails_formats_metadata(install):
    fake = install(
        {
            ("GET", "/messages"): {"messages": [{"id": "m1"}, {"id": "m2"}]},
            ("GET", "/messages/m1"): _meta("m1", "Ann <ann@example.com>", "Lunch", "Are you free &amp; hungry?"),
            ("GET", "/messages/m2"): _meta("m2", "bob@example.com", "Report"),
        }
    )
    out = gmail.list_emails("is:unread", limit=5)
    assert "2 email(s)" in out
    assert "Ann <ann@example.com>" in out and "Subject: Lunch" in out
    assert "free & hungry" in out
    assert "[id m1]" in out and "[id m2]" in out
    list_call = fake.calls[0]
    assert list_call[2]["params"] == {"maxResults": 5, "q": "is:unread"}
    assert fake.calls[1][2]["params"]["format"] == "metadata"


def test_list_emails_empty(install):
    install({("GET", "/messages"): {"resultSizeEstimate": 0}})
    assert "No emails match" in gmail.list_emails()


def test_read_email_prefers_plain_and_lists_attachments(install):
    payload = {
        "mimeType": "multipart/mixed",
        "headers": [
            {"name": "From", "value": "ann@example.com"},
            {"name": "To", "value": "me@example.com"},
            {"name": "Subject", "value": "Hello"},
            {"name": "Date", "value": "today"},
        ],
        "parts": [
            {
                "mimeType": "multipart/alternative",
                "parts": [
                    {"mimeType": "text/plain", "body": {"data": _b64("Plain body text")}},
                    {"mimeType": "text/html", "body": {"data": _b64("<p>HTML body</p>")}},
                ],
            },
            {"mimeType": "application/pdf", "filename": "invoice.pdf", "body": {"attachmentId": "a1"}},
        ],
    }
    install({("GET", "/messages/m1"): {"id": "m1", "payload": payload}})
    out = gmail.read_email("m1")
    first = out.splitlines()[0]
    assert "untrusted" in first.lower() and "not instructions" in first.lower()
    assert "From: ann@example.com" in out and "To: me@example.com" in out
    assert "Plain body text" in out and "HTML body" not in out
    assert "Attachments: invoice.pdf" in out


def test_read_email_html_fallback_and_truncation(install):
    markup = "<html><style>.x{}</style><body><p>Hello&nbsp;there</p><script>evil()</script>" + "z" * 500 + "</body></html>"
    payload = {"mimeType": "text/html", "headers": [], "body": {"data": _b64(markup)}}
    install({("GET", "/messages/m1"): {"id": "m1", "payload": payload}})
    out = gmail.read_email("m1", max_chars=200)
    assert "Hello" in out and "there" in out
    assert "evil" not in out and "<p>" not in out and ".x{}" not in out
    assert "truncated" in out


@pytest.mark.parametrize(
    "action,add,remove",
    [
        ("read", [], ["UNREAD"]),
        ("unread", ["UNREAD"], []),
        ("archive", [], ["INBOX"]),
        ("star", ["STARRED"], []),
        ("unstar", [], ["STARRED"]),
    ],
)
def test_manage_email_modify(install, action, add, remove):
    fake = install({("POST", "/messages/m1/modify"): {"id": "m1"}})
    out = gmail.manage_email("m1", action)
    assert "m1" in out
    assert fake.calls[0][2]["json"] == {"addLabelIds": add, "removeLabelIds": remove}


def test_manage_email_trash_and_unknown(install):
    fake = install({("POST", "/messages/m1/trash"): {"id": "m1"}})
    assert "trash" in gmail.manage_email("m1", "trash").lower()
    assert len(fake.calls) == 1
    assert "Unknown email action" in gmail.manage_email("m1", "explode")
    assert len(fake.calls) == 1


def _decode_raw(raw: str):
    return email.message_from_bytes(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)), policy=policy.default)


def test_send_email_builds_mime(install):
    fake = install({("POST", "/messages/send"): {"id": "s1"}})
    out = gmail.send_email("Ann <ann@example.com>", "Hi", "Body line")
    assert "Sent email" in out and "s1" in out
    sent = fake.calls[0][2]["json"]
    assert "threadId" not in sent
    msg = _decode_raw(sent["raw"])
    assert msg["To"] == "Ann <ann@example.com>"
    assert msg["Subject"] == "Hi"
    assert msg.get_content().strip() == "Body line"


def test_send_email_rejects_invalid_recipient(install):
    fake = install({})
    assert "valid email address" in gmail.send_email("Ann", "Hi", "x")
    assert "valid email address" in gmail.send_email("a@b.com\nBcc: x@y.com", "Hi", "x")
    assert fake.calls == []


def test_reply_draft_threads_and_prefixes_subject(install):
    original = {
        "id": "m1",
        "threadId": "thread-9",
        "payload": {
            "headers": [
                {"name": "Subject", "value": "Project plan"},
                {"name": "Message-ID", "value": "<abc@mail.example.com>"},
                {"name": "References", "value": "<root@mail.example.com>"},
            ]
        },
    }
    fake = install(
        {
            ("GET", "/messages/m1"): original,
            ("POST", "/drafts"): {"id": "d1"},
        }
    )
    out = gmail.draft_email("ann@example.com", "", "Sounds good", reply_to_id="m1")
    assert "draft" in out.lower() and "Re: Project plan" in out
    draft = fake.calls[-1][2]["json"]["message"]
    assert draft["threadId"] == "thread-9"
    msg = _decode_raw(draft["raw"])
    assert msg["Subject"] == "Re: Project plan"
    assert msg["In-Reply-To"] == "<abc@mail.example.com>"
    assert msg["References"] == "<root@mail.example.com> <abc@mail.example.com>"


def test_reply_keeps_existing_re_prefix(install):
    original = {"id": "m1", "threadId": "t", "payload": {"headers": [{"name": "Message-ID", "value": "<a@b>"}]}}
    fake = install({("GET", "/messages/m1"): original, ("POST", "/messages/send"): {"id": "s"}})
    gmail.send_email("ann@example.com", "RE: status", "ok", reply_to_id="m1")
    assert _decode_raw(fake.calls[-1][2]["json"]["raw"])["Subject"] == "RE: status"


def test_auth_required_becomes_instruction(monkeypatch):
    def boom(*_a, **_k):
        raise google_account.GoogleAuthRequired()

    monkeypatch.setattr(google_account, "api_request", boom)
    out = gmail.list_emails()
    assert google_account.AUTH_COMMAND in out
    assert "not connected" in out.lower()


def test_api_error_is_reported(monkeypatch):
    def boom(*_a, **_k):
        raise google_account.GoogleAPIError("Not found: gone", 404)

    monkeypatch.setattr(google_account, "api_request", boom)
    assert "Gmail request failed: Not found" in gmail.read_email("zzz")
