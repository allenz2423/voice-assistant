"""Play music in the Spotify desktop app without API keys.

A web search finds an ``open.spotify.com`` link for the request, which is turned
into a ``spotify:`` URI and handed to Spotify over MPRIS (``playerctl open``).
When nothing suitable is found, Spotify's own search view is opened instead.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from html import unescape

from src.tools import web

KINDS = ("track", "album", "playlist", "artist")
PLAYER = "spotify"
LAUNCH_WAIT_SECONDS = 10.0
POLL_INTERVAL = 0.5
_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"
_SPOTIFY_URL_RE = re.compile(
    r"open\.spotify\.com/(?:intl-[A-Za-z-]+/)?(?:embed/)?(track|album|playlist|artist)/([0-9A-Za-z]{22})(?![0-9A-Za-z])"
)
_RESULT_LINK_RE = re.compile(
    r"<a[^>]*class=\"result__a\"[^>]*href=\"([^\"]+)\"[^>]*>(.*?)</a>", re.DOTALL | re.IGNORECASE
)


def _search_results(search: str) -> list[tuple[str, str]]:
    """Return (url, title) pairs from DuckDuckGo's HTML endpoint, the same source web.web_search uses.

    ``web.web_search`` only returns snippet text, so links are read here directly.
    """
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(search)
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=6) as response:
            html = response.read(400000).decode("utf-8", errors="replace")
    except Exception:
        return []
    results = []
    for href, title_html in _RESULT_LINK_RE.findall(html):
        href = unescape(href)
        parsed = urllib.parse.urlparse(href)
        target = urllib.parse.parse_qs(parsed.query).get("uddg", [href])[0]
        title = unescape(re.sub(r"<[^>]+>", "", title_html)).strip()
        results.append((target, title))
    return results


def _clean_title(title: str) -> str:
    title = re.sub(r"\s*[|\-–]\s*Spotify\s*$", "", title or "").strip()
    return " ".join(title.split())


def find_spotify_uri(query: str, kind: str = "track") -> tuple[str, str] | None:
    """Return (spotify URI, title) for the best search hit, or None."""
    search = f"site:open.spotify.com/{kind} {query}"
    for url, title in _search_results(search):
        match = _SPOTIFY_URL_RE.search(url)
        if match and match.group(1) == kind:
            return f"spotify:{kind}:{match.group(2)}", _clean_title(title)
    # Fallback: the project's general web search sometimes includes raw links in its text.
    try:
        text = web.web_search(search)
    except Exception:
        text = ""
    for match in _SPOTIFY_URL_RE.finditer(text or ""):
        if match.group(1) == kind:
            return f"spotify:{kind}:{match.group(2)}", ""
    return None


def _players() -> list[str]:
    try:
        result = subprocess.run(["playerctl", "-l"], capture_output=True, text=True, timeout=3, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]


def _spotify_player_name() -> str | None:
    for name in _players():
        if name == PLAYER or name.startswith(PLAYER + "."):
            return name
    return None


def _ensure_spotify_running() -> str | None:
    """Return Spotify's MPRIS player name, launching Spotify if needed."""
    name = _spotify_player_name()
    if name:
        return name
    executable = shutil.which("spotify")
    if not executable:
        return None
    try:
        subprocess.Popen(
            [executable],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        return None
    deadline = time.monotonic() + LAUNCH_WAIT_SECONDS
    while time.monotonic() < deadline:
        time.sleep(POLL_INTERVAL)
        name = _spotify_player_name()
        if name:
            return name
    return None


def _open_spotify_search(query: str) -> bool:
    opener = shutil.which("xdg-open")
    if not opener:
        return False
    try:
        subprocess.Popen(
            [opener, "spotify:search:" + urllib.parse.quote(query)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        return False
    return True


def play_music(query: str, kind: str = "track") -> str:
    """Play a track, album, playlist, or artist in Spotify."""
    text = " ".join(str(query or "").split())
    if not text:
        return "Tell me what you'd like to hear."
    if len(text) > 200:
        return "That request is too long; please shorten it."
    kind = str(kind or "track").strip().lower()
    if kind not in KINDS:
        return "Kind must be track, album, playlist, or artist."
    if not shutil.which("playerctl"):
        return "playerctl is not installed, so I can't control Spotify."

    found = find_spotify_uri(text, kind)
    if found is None:
        if _open_spotify_search(text):
            return f"I couldn't find an exact Spotify link for {text}, so I opened Spotify search; pick a result to play it."
        return f"I couldn't find {text} on Spotify."

    uri, title = found
    player = _ensure_spotify_running()
    if not player:
        return "Spotify didn't start, so I couldn't play anything."
    try:
        result = subprocess.run(
            ["playerctl", "-p", player, "open", uri], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return "Spotify didn't respond to the play request."
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        return f"Spotify couldn't play that{': ' + detail[-1] if detail else '.'}"
    label = title or text
    return f"Playing {label} on Spotify." if kind == "track" else f"Playing the {kind} {label} on Spotify."
