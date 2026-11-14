"""Adam-owned Google sign-in and authenticated REST helper.

One installed-app OAuth grant covers Google Calendar and Gmail. The OAuth
client id/secret are imported once from gcalcli's existing authorization so
no new Google Cloud project is needed. Tokens live in a 0600 JSON file and are
never printed or logged.

Sign in (opens a browser for consent):

    uv run python -m src.tools.google_account auth
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import httpx

AUTH_COMMAND = "uv run python -m src.tools.google_account auth"

SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/gmail.send",
)

AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"

TOKEN_PATH = Path.home() / ".local" / "share" / "adam" / "google-token.json"
GCALCLI_OAUTH_PATH = Path.home() / ".local" / "share" / "gcalcli" / "oauth"
SYSTEM_PYTHON = "/usr/bin/python"

# Refresh this many seconds before the recorded expiry.
_EXPIRY_SKEW_S = 60
_AUTH_WAIT_S = 300
_TOKEN_TIMEOUT_S = 20

_lock = threading.Lock()


class GoogleAuthRequired(RuntimeError):
    """No usable Google authorization; the user must sign in again."""

    def __init__(self, reason: str = "Google account is not connected.") -> None:
        super().__init__(f"{reason} Run `{AUTH_COMMAND}` in the Adam project directory to sign in.")


class GoogleAPIError(RuntimeError):
    """A Google API call failed (message never includes credentials)."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------------------
# Token storage
# ---------------------------------------------------------------------------

def _load_token() -> dict[str, Any] | None:
    path = TOKEN_PATH
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise GoogleAuthRequired(f"Cannot read the Google token file ({exc.__class__.__name__}).") from None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        raise GoogleAuthRequired("The Google token file is corrupt.") from None
    return data if isinstance(data, dict) else None


def _save_token(data: dict[str, Any]) -> None:
    path = TOKEN_PATH
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    fd, tmp = tempfile.mkstemp(prefix=".google-token.", dir=str(path.parent))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.chmod(path, 0o600)


# ---------------------------------------------------------------------------
# HTTP (single seam so tests can patch it)
# ---------------------------------------------------------------------------

def _http(method: str, url: str, **kwargs: Any) -> httpx.Response:
    return httpx.request(method, url, **kwargs)


def _error_detail(response: httpx.Response) -> str:
    """Extract Google's human-readable error, never echoing request credentials."""
    try:
        body = response.json()
    except ValueError:
        text = (response.text or "").strip()
        return text[:200] or response.reason_phrase or "unknown error"
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        return str(err.get("message") or err.get("status") or "unknown error")[:300]
    if isinstance(err, str):
        desc = body.get("error_description")
        return f"{err}: {desc}" if desc else err
    return "unknown error"


# ---------------------------------------------------------------------------
# Client credentials from gcalcli
# ---------------------------------------------------------------------------

_GCALCLI_EXTRACT = r"""
import json, pickle, sys
with open(sys.argv[1], "rb") as handle:
    creds = pickle.load(handle)
cid = getattr(creds, "client_id", None)
csec = getattr(creds, "client_secret", None)
if not cid or not csec:
    sys.exit(3)
sys.stdout.write(json.dumps({"client_id": cid, "client_secret": csec}))
"""


def load_gcalcli_client(path: Path | None = None, python: str | None = None) -> tuple[str, str]:
    """Return gcalcli's OAuth (client_id, client_secret) via the system Python.

    The values travel over a captured pipe only; nothing is printed.
    """
    src = Path(path or GCALCLI_OAUTH_PATH)
    if not src.is_file():
        raise GoogleAuthRequired(f"gcalcli authorization not found at {src}; cannot import an OAuth client.")
    interpreter = python or SYSTEM_PYTHON
    if not shutil.which(interpreter) and not Path(interpreter).exists():
        raise GoogleAuthRequired(f"{interpreter} is not available to read gcalcli's authorization.")
    try:
        proc = subprocess.run(
            [interpreter, "-I", "-c", _GCALCLI_EXTRACT, str(src)],
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GoogleAuthRequired(f"Could not read gcalcli's authorization ({exc.__class__.__name__}).") from None
    if proc.returncode != 0:
        raise GoogleAuthRequired(
            f"Could not read gcalcli's authorization (system Python exited {proc.returncode})."
        )
    try:
        data = json.loads(proc.stdout.decode("utf-8"))
        return str(data["client_id"]), str(data["client_secret"])
    except (ValueError, KeyError, UnicodeDecodeError):
        raise GoogleAuthRequired("gcalcli's authorization did not contain an OAuth client.") from None


# ---------------------------------------------------------------------------
# Interactive authorization (installed-app loopback + PKCE)
# ---------------------------------------------------------------------------

def _pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)[:96]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    return verifier, challenge


def build_auth_url(client_id: str, redirect_uri: str, state: str, challenge: str, scopes=SCOPES) -> str:
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(scopes),
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "access_type": "offline",
        "prompt": "consent",
    }
    return f"{AUTH_ENDPOINT}?{urllib.parse.urlencode(params)}"


def _open_url(url: str) -> bool:
    opener = shutil.which("xdg-open")
    if opener:
        try:
            subprocess.Popen(
                [opener, url],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return True
        except OSError:
            pass
    try:
        return bool(webbrowser.open(url))
    except Exception:
        return False


def _wait_for_code(server: HTTPServer, expected_state: str, deadline: float) -> str:
    result: dict[str, str] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib API
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            if "state" not in query and "code" not in query and "error" not in query:
                self.send_response(404)
                self.end_headers()
                return
            state = (query.get("state") or [""])[0]
            if not secrets.compare_digest(state, expected_state):
                result["error"] = "state mismatch"
            elif "error" in query:
                result["error"] = (query.get("error") or ["denied"])[0]
            else:
                result["code"] = (query.get("code") or [""])[0]
            ok = "code" in result and result["code"]
            body = (
                "Adam is connected to your Google account. You can close this tab."
                if ok
                else "Google sign-in failed. You can close this tab and try again."
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: Any) -> None:  # keep codes out of logs
            return

    server.RequestHandlerClass = Handler
    server.timeout = 1.0
    while not result and time.monotonic() < deadline:
        server.handle_request()
    if "code" in result and result["code"]:
        return result["code"]
    if "error" in result:
        raise GoogleAuthRequired(f"Google sign-in failed ({result['error']}).")
    raise GoogleAuthRequired("Timed out waiting for Google sign-in.")


def authorize(open_browser: bool = True) -> str:
    """Run the interactive consent flow and store a refresh token. Returns a status line."""
    client_id, client_secret = load_gcalcli_client()
    verifier, challenge = _pkce_pair()
    state = secrets.token_urlsafe(24)

    server = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    try:
        redirect_uri = f"http://127.0.0.1:{server.server_address[1]}/"
        url = build_auth_url(client_id, redirect_uri, state, challenge)
        opened = open_browser and _open_url(url)
        if opened:
            print("Opened your browser for Google sign-in. Waiting for consent...", file=sys.stderr)
        else:
            print("Open this URL in a browser to connect Adam to Google:\n", file=sys.stderr)
            print(url, file=sys.stderr)
        code = _wait_for_code(server, state, time.monotonic() + _AUTH_WAIT_S)
    finally:
        server.server_close()

    try:
        response = _http(
            "POST",
            TOKEN_ENDPOINT,
            data={
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
                "code_verifier": verifier,
            },
            timeout=_TOKEN_TIMEOUT_S,
        )
    except httpx.HTTPError as exc:
        raise GoogleAPIError(f"Could not reach Google to finish sign-in ({exc.__class__.__name__}).") from None
    if response.status_code != 200:
        raise GoogleAuthRequired(f"Google rejected the sign-in code ({_error_detail(response)}).")
    payload = response.json()
    refresh_token = payload.get("refresh_token")
    if not refresh_token:
        raise GoogleAuthRequired("Google did not return a refresh token.")
    granted = str(payload.get("scope") or " ".join(SCOPES)).split()
    token = {
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": refresh_token,
        "scopes": granted,
        "access_token": payload.get("access_token", ""),
        "expiry": time.time() + float(payload.get("expires_in", 0) or 0),
    }
    with _lock:
        _save_token(token)
    missing = [scope for scope in SCOPES if scope not in granted]
    if missing:
        return "Connected to Google, but these permissions were not granted: " + ", ".join(missing)
    return "Connected to Google: Calendar and Gmail access granted."


# ---------------------------------------------------------------------------
# Access tokens and API requests
# ---------------------------------------------------------------------------

def _refresh(token: dict[str, Any]) -> dict[str, Any]:
    for key in ("client_id", "client_secret", "refresh_token"):
        if not token.get(key):
            raise GoogleAuthRequired("The stored Google authorization is incomplete.")
    try:
        response = _http(
            "POST",
            TOKEN_ENDPOINT,
            data={
                "client_id": token["client_id"],
                "client_secret": token["client_secret"],
                "refresh_token": token["refresh_token"],
                "grant_type": "refresh_token",
            },
            timeout=_TOKEN_TIMEOUT_S,
        )
    except httpx.HTTPError as exc:
        raise GoogleAPIError(f"Could not reach Google to refresh access ({exc.__class__.__name__}).") from None
    if response.status_code in (400, 401):
        raise GoogleAuthRequired(f"Google authorization expired or was revoked ({_error_detail(response)}).")
    if response.status_code != 200:
        raise GoogleAPIError(
            f"Google token refresh failed with HTTP {response.status_code} ({_error_detail(response)}).",
            response.status_code,
        )
    payload = response.json()
    access = payload.get("access_token")
    if not access:
        raise GoogleAuthRequired("Google returned no access token on refresh.")
    updated = dict(token)
    updated["access_token"] = access
    updated["expiry"] = time.time() + float(payload.get("expires_in", 3600) or 3600)
    if payload.get("refresh_token"):
        updated["refresh_token"] = payload["refresh_token"]
    if payload.get("scope"):
        updated["scopes"] = str(payload["scope"]).split()
    _save_token(updated)
    return updated


def access_token(force_refresh: bool = False) -> str:
    """Return a valid access token, refreshing it when expired."""
    with _lock:
        token = _load_token()
        if not token or not token.get("refresh_token"):
            raise GoogleAuthRequired()
        expiry = float(token.get("expiry") or 0)
        if not force_refresh and token.get("access_token") and expiry - _EXPIRY_SKEW_S > time.time():
            return str(token["access_token"])
        return str(_refresh(token)["access_token"])


def api_request(
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json: Any = None,
    timeout: float = 20,
) -> dict:
    """Call a Google REST endpoint with bearer auth; retry once after a 401."""
    token = access_token()
    for attempt in (0, 1):
        try:
            response = _http(
                method.upper(),
                url,
                params=params,
                json=json,
                headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
                timeout=timeout,
            )
        except httpx.TimeoutException:
            raise GoogleAPIError(f"Google did not respond within {timeout:g} seconds.") from None
        except httpx.HTTPError as exc:
            raise GoogleAPIError(f"Could not reach Google ({exc.__class__.__name__}).") from None
        if response.status_code == 401 and attempt == 0:
            token = access_token(force_refresh=True)
            continue
        break
    status = response.status_code
    if status == 401:
        raise GoogleAuthRequired("Google rejected Adam's access token.")
    if status == 403:
        detail = _error_detail(response)
        if "insufficient" in detail.lower() or "scope" in detail.lower():
            raise GoogleAuthRequired(f"Adam lacks permission for this Google feature ({detail}).")
        raise GoogleAPIError(f"Google refused the request: {detail}", status)
    if status == 404:
        raise GoogleAPIError(f"Not found: {_error_detail(response)}", status)
    if status >= 400:
        raise GoogleAPIError(f"Google API error {status}: {_error_detail(response)}", status)
    if status == 204 or not response.content:
        return {}
    try:
        data = response.json()
    except ValueError:
        raise GoogleAPIError("Google returned a response that was not JSON.", status) from None
    return data if isinstance(data, dict) else {"items": data}


def _main(argv: list[str]) -> int:
    if len(argv) < 1 or argv[0] not in {"auth", "status"}:
        print(f"usage: {AUTH_COMMAND} [--no-browser]\n       uv run python -m src.tools.google_account status")
        return 2
    try:
        if argv[0] == "auth":
            print(authorize(open_browser="--no-browser" not in argv))
        else:
            token = _load_token()
            if not token or not token.get("refresh_token"):
                print(f"Not connected. Run `{AUTH_COMMAND}`.")
                return 1
            print("Connected. Scopes: " + ", ".join(token.get("scopes") or []))
    except (GoogleAuthRequired, GoogleAPIError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
