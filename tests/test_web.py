import socket
import urllib.request
from io import BytesIO
from unittest.mock import MagicMock, patch
import pytest

from src.tools.web import fetch_webpage, web_search, _search_google_news


def test_fetch_webpage_clean_text():
    html_sample = """
    <!DOCTYPE html>
    <html>
    <head><title>Test Page</title><style>body { color: red; }</style></head>
    <body>
        <nav><a href="/home">Home</a></nav>
        <header><h1>Site Header</h1></header>
        <main>
            <h2>Main Article Title</h2>
            <p>This is the first paragraph with <b>bold text</b> and <a href="#">a link</a>.</p>
            <p>Second paragraph with &amp; entity &quot;quotes&quot;.</p>
        </main>
        <footer><p>Copyright 2026</p></footer>
        <script>console.log("ignore me");</script>
    </body>
    </html>
    """

    mock_resp = MagicMock()
    mock_resp.headers = MagicMock()
    mock_resp.headers.get.return_value = "text/html; charset=utf-8"
    mock_resp.headers.get_content_charset.return_value = "utf-8"
    mock_resp.read.return_value = html_sample.encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    opener = MagicMock()
    opener.open.return_value = mock_resp
    with patch("src.tools.web._build_opener", return_value=opener):
        res = fetch_webpage("https://example.com/article")
        assert "Main Article Title" in res
        assert "This is the first paragraph with bold text and a link." in res
        assert 'Second paragraph with & entity "quotes".' in res
        assert "console.log" not in res
        assert "color: red" not in res
        assert "Site Header" not in res
        assert "Copyright" not in res


def test_fetch_webpage_truncation():
    long_html = "<html><body>" + "<p>Word </p>" * 200 + "</body></html>"

    mock_resp = MagicMock()
    mock_resp.headers = MagicMock()
    mock_resp.headers.get.return_value = "text/html"
    mock_resp.headers.get_content_charset.return_value = "utf-8"
    mock_resp.read.return_value = long_html.encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp

    opener = MagicMock()
    opener.open.return_value = mock_resp
    with patch("src.tools.web._build_opener", return_value=opener):
        res = fetch_webpage("https://example.com", max_chars=100)
        assert len(res) <= 150  # 100 chars + truncation notice
        assert "[Content truncated]" in res


class _RecordingOpener:
    """Stand-in opener that records which URLs actually reached the network."""

    def __init__(self):
        self.urls = []

    def open(self, url, timeout=None):
        self.urls.append(getattr(url, "full_url", str(url)))
        resp = MagicMock()
        resp.headers = MagicMock()
        resp.headers.get.return_value = "text/plain; charset=utf-8"
        resp.headers.get_content_charset.return_value = "utf-8"
        resp.read.return_value = b"SECRET-ROLE=leaked-metadata"
        resp.__enter__.return_value = resp
        return resp


@pytest.mark.parametrize("target", [
    "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
    "http://127.0.0.1:11434/api/tags",
    "http://localhost:8765/status",
    "http://[::1]/",
    "http://2130706433/",
    "http://0/",
    "http://192.168.1.1/",
    "http://10.0.0.5/admin",
    "http://172.16.3.1/",
    "http://fe80::1/",
    "file:///etc/passwd",
])
def test_fetch_webpage_refuses_internal_targets_without_connecting(target, monkeypatch):
    opener = _RecordingOpener()
    monkeypatch.setattr("src.tools.web._build_opener", lambda: opener)
    result = fetch_webpage(target)
    assert opener.urls == [], f"internal target reached the network: {opener.urls}"
    assert "Could not fetch webpage" in result


def test_fetch_webpage_refuses_hostname_resolving_to_loopback(monkeypatch):
    import socket
    opener = _RecordingOpener()
    monkeypatch.setattr("src.tools.web._build_opener", lambda: opener)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("127.0.0.1", 0))])
    result = fetch_webpage("http://internal.example/secrets")
    assert opener.urls == []
    assert "Could not fetch webpage" in result


def test_fetch_webpage_allows_public_target(monkeypatch):
    import socket
    opener = _RecordingOpener()
    monkeypatch.setattr("src.tools.web._build_opener", lambda: opener)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 0))])
    result = fetch_webpage("https://example.com/article")
    assert opener.urls == ["https://example.com/article"]
    assert "leaked-metadata" in result


def test_fetch_webpage_revalidates_redirect_target(monkeypatch):
    import socket
    import urllib.error
    import urllib.request as urlopen_module
    from email.message import Message
    from src.tools.web import _ValidatingRedirectHandler

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 0))])
    handler = _ValidatingRedirectHandler()
    req = urlopen_module.Request("https://public.example/start")
    headers = Message()
    with pytest.raises(urllib.error.HTTPError):
        handler.redirect_request(req, None, 302, "Found", headers, "http://169.254.169.254/latest/meta-data/")
    # Public hops still pass through to the real redirect logic.
    allowed = handler.redirect_request(req, None, 302, "Found", headers, "https://public.example/page")
    assert allowed is not None and allowed.full_url == "https://public.example/page"


def test_fetch_webpage_empty():
    assert "Please provide a valid URL" in fetch_webpage("")


@pytest.mark.parametrize("url", [
    "http://rebind.example/latest/meta-data/",
    "https://rebind.example/latest/meta-data/",
])
def test_fetch_webpage_refuses_dns_rebinding_at_connect_time(url, monkeypatch):
    """A host that flips to loopback between validation and connect must not be dialed.

    Pre-flight `_validate_public_url` resolves the host (answer 1: public) and
    passes; the stdlib connection resolves it AGAIN at connect time (answer 2:
    127.0.0.1) — classic DNS rebinding: the gate saw a public site, the socket
    reaches the local Ollama/sidecar port. The opener must validate inside the
    connection itself and dial only the validated address.
    """
    connects: list[tuple] = []
    answers = [
        ("93.184.216.34", 0),   # gate resolution: public
        ("127.0.0.1", 0),       # connect-time resolution: rebinding attack
    ]

    def fake_getaddrinfo(host, port, *_args, **_kwargs):
        address = answers.pop(0) if answers else ("93.184.216.34", 0)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address[0], port or 80))]

    class _RefusingSocket:
        def settimeout(self, _timeout):
            pass

        def connect(self, sockaddr):
            connects.append(sockaddr)
            raise ConnectionRefusedError("no service listening (test)")

        def close(self):
            pass

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(socket, "socket", lambda *args, **kwargs: _RefusingSocket())

    result = fetch_webpage(url)

    assert connects == [], f"opener dialed the connect-time rebinding answer: {connects}"
    assert "Could not fetch webpage" in result


def test_validating_connection_dials_only_the_validated_address(monkeypatch):
    """TLS must stay bound to the hostname while the socket is pinned to the checked IP.

    Pinning the connection to the validated address only counts as a fix if
    certificate/SNI hostname verification is untouched; dialing the literal IP
    with `server_hostname` set to the IP would break HTTPS verification.
    """
    from src.tools.web import _ValidatingHTTPSConnection

    connects: list[tuple] = []
    wrapped: dict = {}

    class _Socket:
        def settimeout(self, _timeout):
            pass

        def setsockopt(self, *args):
            pass

        def connect(self, sockaddr):
            connects.append(sockaddr)

        def close(self):
            pass

    class _Context:
        def wrap_socket(self, sock, server_hostname=None):
            wrapped["server_hostname"] = server_hostname
            return sock

    monkeypatch.setattr(
        socket, "getaddrinfo",
        lambda host, port, *_a, **_k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))],
    )
    monkeypatch.setattr(socket, "socket", lambda *args, **kwargs: _Socket())

    connection = _ValidatingHTTPSConnection("example.com", 443)
    connection._context = _Context()
    connection.connect()

    assert connects == [("93.184.216.34", 443)], connects
    assert wrapped["server_hostname"] == "example.com", (
        "cert verification would run against the pinned IP, not the hostname"
    )


def test_search_google_news_parsing():
    rss_sample = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
    <channel>
        <title>Google News</title>
        <item>
            <title>AMD Announces Next-Gen Architecture - TechNews</title>
            <pubDate>Sun, 27 Sep 2026 14:00:00 GMT</pubDate>
            <link>https://news.example.com/1</link>
        </item>
        <item>
            <title>Radeon Performance Update - GPUWorld</title>
            <pubDate>Sat, 26 Sep 2026 10:00:00 GMT</pubDate>
            <link>https://news.example.com/2</link>
        </item>
    </channel>
    </rss>"""

    mock_resp = MagicMock()
    mock_resp.read.return_value = rss_sample
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        res = _search_google_news("AMD news")
        assert res is not None
        assert "AMD Announces Next-Gen Architecture" in res
        assert "Radeon Performance Update" in res


def test_web_search_routes_to_news():
    with patch("src.tools.web._search_google_news", return_value="Recent news headlines:\n- AMD Launch") as mock_news:
        res = web_search("what happened recently with AMD?")
        assert "AMD Launch" in res
        mock_news.assert_called_once()
