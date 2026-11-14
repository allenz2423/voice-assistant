"""Offline tests for Adam's Google token handling (HTTP seam always patched)."""

from __future__ import annotations

import json
import stat
import time

import httpx
import pytest

from src.tools import google_account as ga


@pytest.fixture
def token_file(tmp_path, monkeypatch):
    path = tmp_path / "adam" / "google-token.json"
    monkeypatch.setattr(ga, "TOKEN_PATH", path)
    monkeypatch.setattr(ga, "GCALCLI_OAUTH_PATH", tmp_path / "no-gcalcli")
    return path


@pytest.fixture
def http(monkeypatch):
    calls: list[dict] = []
    queue: list[httpx.Response] = []

    def fake(method, url, **kwargs):
        calls.append({"method": method, "url": url, **kwargs})
        if not queue:
            raise AssertionError(f"unexpected HTTP {method} {url}")
        return queue.pop(0)

    monkeypatch.setattr(ga, "_http", fake)
    return calls, queue


def _resp(status, body=None):
    req = httpx.Request("GET", "https://example.invalid")
    if body is None:
        return httpx.Response(status, request=req)
    return httpx.Response(status, json=body, request=req)


def _write_token(path, **overrides):
    data = {
        "client_id": "cid",
        "client_secret": "csecret",
        "refresh_token": "rtok",
        "access_token": "old-access",
        "expiry": time.time() + 3600,
    }
    data.update(overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_valid_token_used_without_refresh(token_file, http):
    calls, _queue = http
    _write_token(token_file)
    assert ga.access_token() == "old-access"
    assert calls == []


def test_expired_token_refreshes_and_persists(token_file, http):
    calls, queue = http
    _write_token(token_file, expiry=time.time() - 10)
    queue.append(_resp(200, {"access_token": "new-access", "expires_in": 3600}))
    assert ga.access_token() == "new-access"
    assert calls[0]["url"] == ga.TOKEN_ENDPOINT
    assert calls[0]["data"]["grant_type"] == "refresh_token"
    assert calls[0]["data"]["refresh_token"] == "rtok"
    saved = json.loads(token_file.read_text())
    assert saved["access_token"] == "new-access" and saved["refresh_token"] == "rtok"
    assert saved["expiry"] > time.time() + 3000
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600


def test_revoked_refresh_requires_auth(token_file, http):
    _calls, queue = http
    _write_token(token_file, expiry=0)
    queue.append(_resp(400, {"error": "invalid_grant", "error_description": "Token has been revoked."}))
    with pytest.raises(ga.GoogleAuthRequired) as info:
        ga.access_token()
    assert ga.AUTH_COMMAND in str(info.value)
    assert "csecret" not in str(info.value) and "rtok" not in str(info.value)


def test_missing_token_requires_auth(token_file, http):
    with pytest.raises(ga.GoogleAuthRequired) as info:
        ga.api_request("GET", "https://www.googleapis.com/x")
    assert ga.AUTH_COMMAND in str(info.value)
    assert http[0] == []


def test_api_request_retries_once_after_401(token_file, http):
    calls, queue = http
    _write_token(token_file)
    queue.extend(
        [
            _resp(401, {"error": {"message": "Invalid Credentials"}}),
            _resp(200, {"access_token": "fresh", "expires_in": 3600}),
            _resp(200, {"ok": True}),
        ]
    )
    assert ga.api_request("GET", "https://www.googleapis.com/x", params={"a": 1}) == {"ok": True}
    assert calls[0]["headers"]["Authorization"] == "Bearer old-access"
    assert calls[1]["url"] == ga.TOKEN_ENDPOINT
    assert calls[2]["headers"]["Authorization"] == "Bearer fresh"
    assert calls[2]["params"] == {"a": 1}


def test_api_request_second_401_requires_auth(token_file, http):
    _calls, queue = http
    _write_token(token_file)
    queue.extend(
        [
            _resp(401, {"error": {"message": "Invalid"}}),
            _resp(200, {"access_token": "fresh", "expires_in": 3600}),
            _resp(401, {"error": {"message": "Invalid"}}),
        ]
    )
    with pytest.raises(ga.GoogleAuthRequired):
        ga.api_request("GET", "https://www.googleapis.com/x")


def test_api_request_errors_and_empty_body(token_file, http):
    _calls, queue = http
    _write_token(token_file)
    queue.append(_resp(204))
    assert ga.api_request("DELETE", "https://www.googleapis.com/x") == {}
    queue.append(_resp(403, {"error": {"message": "Request had insufficient authentication scopes."}}))
    with pytest.raises(ga.GoogleAuthRequired):
        ga.api_request("GET", "https://www.googleapis.com/x")
    queue.append(_resp(404, {"error": {"message": "Not Found"}}))
    with pytest.raises(ga.GoogleAPIError) as info:
        ga.api_request("GET", "https://www.googleapis.com/x")
    assert info.value.status == 404


def test_corrupt_token_file_requires_auth(token_file, http):
    token_file.parent.mkdir(parents=True)
    token_file.write_text("{not json")
    with pytest.raises(ga.GoogleAuthRequired):
        ga.access_token()


def test_gcalcli_client_missing_requires_auth(token_file):
    with pytest.raises(ga.GoogleAuthRequired):
        ga.load_gcalcli_client()
