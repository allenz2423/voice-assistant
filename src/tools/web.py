"""Web search and webpage fetching tools."""

import http.client
import ipaddress
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from html import unescape
from typing import Optional


def _search_google_news(query: str) -> Optional[str]:
    """Fetches real-time news headlines via Google News RSS."""
    try:
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=en-US&gl=US&ceid=US:en"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"}
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            xml_data = resp.read()

        root = ET.fromstring(xml_data)
        items = root.findall(".//item")
        if not items:
            return None

        headlines = []
        for item in items[:5]:
            t = item.find("title")
            title = t.text if t is not None else ""
            d = item.find("pubDate")
            date = d.text if d is not None else ""
            if title:
                # Format: Title - Source (Date)
                clean_date = date[:16].strip() if date else ""
                suffix = f" ({clean_date})" if clean_date else ""
                headlines.append(f"- {title}{suffix}")

        if headlines:
            return "Recent news headlines:\n" + "\n".join(headlines)
    except Exception:
        pass
    return None


_INTERNAL_TARGET = "internal or non-web address"


def _address_is_public(raw: str) -> bool:
    """True only for routable unicast addresses (no loopback/RFC1918/CGNAT/multicast/reserved)."""
    try:
        address = ipaddress.ip_address(raw.strip("[]"))
    except ValueError:
        return False
    return bool(
        address.is_global
        and not address.is_multicast
        and not address.is_reserved
        and not address.is_unspecified
    )


def _validate_public_url(url: str) -> str:
    """Reject SSRF-shaped URLs: non-http(s) schemes and any host resolving to a private address.

    fetch_webpage answers model-chosen URLs, and page text fed back into context is
    untrusted (prompt-injected content can name a new URL), so metadata endpoints
    (169.254.169.254), loopback model/sidecar ports, and LAN admin hosts must never
    be requested. Also covers glibc's integer/short-form literals (2130706433, 0x7f.1)
    by validating the parsed address itself.
    """
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(_INTERNAL_TARGET)
    try:
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        raise ValueError(_INTERNAL_TARGET) from None
    if not hostname:
        raise ValueError(_INTERNAL_TARGET)
    try:
        ipaddress.ip_address(hostname.strip("[]"))
    except ValueError:
        pass
    else:
        # Literal IP: validate directly; never trust system resolution.
        if not _address_is_public(hostname):
            raise ValueError(_INTERNAL_TARGET)
        return url
    # Hostname (decimal/octal encodings included): resolve and check every answer so
    # a public-looking alias cannot point at an internal service.
    try:
        infos = socket.getaddrinfo(hostname, port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError):
        raise ValueError(_INTERNAL_TARGET) from None
    for info in infos:
        if not _address_is_public(str(info[4][0])):
            raise ValueError(_INTERNAL_TARGET)
    return url


class _ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-run the SSRF gate on every redirect hop (a public URL can bounce internal)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            _validate_public_url(newurl)
        except ValueError:
            raise urllib.error.HTTPError(req.full_url, code, f"redirect to {_INTERNAL_TARGET}", headers, fp) from None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _ValidatingConnectMixin:
    """Re-validate DNS at connect time and dial only the validated address.

    `_validate_public_url` resolves the host before the request, but the
    stdlib connection resolves it AGAIN when it connects: a short-TTL domain
    can answer a public address for the gate and 127.0.0.1 (or
    169.254.169.254) for the actual socket — DNS rebinding. Validating inside
    connect() and dialing the exact validated address makes gate and
    connection share one resolution. HTTPS keeps SNI and certificate checks
    bound to the hostname.
    """

    def connect(self) -> None:
        try:
            infos = socket.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM)
        except (socket.gaierror, UnicodeError):
            raise ValueError(_INTERNAL_TARGET) from None
        if not infos or not all(_address_is_public(str(info[4][0])) for info in infos):
            raise ValueError(_INTERNAL_TARGET)
        # Every resolved address is dialed in order so a happy-eyeballs host
        # that answers IPv6-first with a dead v6 record still connects,
        # exactly like the stock connection would — but only to checked IPs.
        last_error: OSError | None = None
        for family, socktype, proto, _canon, sockaddr in infos:
            try:
                sock = socket.socket(family, socktype, proto)
            except OSError as exc:
                last_error = exc
                continue
            try:
                if self.timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                    sock.settimeout(self.timeout)
                sock.connect(sockaddr)
            except OSError as exc:
                last_error = exc
                sock.close()
                continue
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            self.sock = sock
            break
        if self.sock is None:
            if last_error is not None:
                raise last_error
            raise OSError(f"could not reach {self.host}")
        if self._tunnel_host:
            self._tunnel()


class _ValidatingHTTPConnection(_ValidatingConnectMixin, http.client.HTTPConnection):
    pass


class _ValidatingHTTPSConnection(_ValidatingConnectMixin, http.client.HTTPSConnection):
    def connect(self) -> None:
        _ValidatingConnectMixin.connect(self)
        self.sock = self._context.wrap_socket(
            self.sock, server_hostname=self._tunnel_host or self.host
        )


class _ValidatingHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_ValidatingHTTPConnection, req)


class _ValidatingHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_ValidatingHTTPSConnection, req, context=self._context)


def _build_opener() -> urllib.request.OpenerDirector:
    # proxy=None keeps system HTTP_PROXY from being used as a DNS-free redirect
    # pivot into internal ranges; validation runs on the literal URL instead.
    # The custom connection classes re-validate DNS inside connect() and dial
    # only the validated address, closing the gate-vs-socket rebinding window.
    return urllib.request.build_opener(
        _ValidatingRedirectHandler(),
        _ValidatingHTTPHandler(),
        _ValidatingHTTPSHandler(),
        urllib.request.ProxyHandler({}),
    )


def fetch_webpage(url: str, max_chars: int = 2500) -> str:
    """Fetches and extracts clean, readable text from any webpage URL.

    Args:
        url: The web address to fetch (e.g. 'https://en.wikipedia.org/wiki/AMD' or 'theverge.com/article').
        max_chars: Maximum characters of text to return (default: 2500).
    """
    clean_url = (url or "").strip()
    if not clean_url:
        return "Please provide a valid URL."
    if not clean_url.startswith(("http://", "https://")):
        clean_url = "https://" + clean_url

    try:
        _validate_public_url(clean_url)
    except ValueError as exc:
        return f"Could not fetch webpage {clean_url}: refused {exc}"

    try:
        req = urllib.request.Request(
            clean_url,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.5",
            }
        )
        with _build_opener().open(req, timeout=7) as resp:
            content_type = resp.headers.get("Content-Type", "")
            if any(b in content_type for b in ["pdf", "image", "audio", "video", "octet-stream"]):
                return f"Cannot read binary content from {clean_url} (type: {content_type})."
            raw_data = resp.read(200000)  # Read up to 200KB of HTML
            charset = resp.headers.get_content_charset() or "utf-8"
            html = raw_data.decode(charset, errors="replace")

        # Strip scripts, styles, metadata, svgs, forms, navs, headers, footers
        clean = re.sub(
            r"<(script|style|svg|noscript|nav|header|footer|aside|form|meta)[^>]*>.*?</\1>",
            " ",
            html,
            flags=re.DOTALL | re.IGNORECASE,
        )
        # Convert paragraph/break tags into newlines
        clean = re.sub(r"<(br|p|div|h[1-6]|li|tr)[^>]*>", "\n", clean, flags=re.IGNORECASE)
        # Strip all remaining tags
        clean = re.sub(r"<[^>]+>", " ", clean)
        # Decode HTML entities
        clean = unescape(clean)
        # Collapse excessive whitespace while preserving paragraph breaks
        lines = []
        for raw_line in clean.splitlines():
            l = re.sub(r"[ \t]+", " ", raw_line).strip()
            l = re.sub(r"\s+([.,;:!?])", r"\1", l)
            if l:
                lines.append(l)
        text = "\n".join(lines)

        if not text:
            return f"No readable text content found at {clean_url}."

        truncated = text[:max_chars].strip()
        if len(text) > max_chars:
            truncated += "...\n[Content truncated]"
        return truncated
    except Exception as e:
        return f"Could not fetch webpage {clean_url}: {e}"


def web_search(query: str) -> str:
    """Searches the web via Google News RSS, Wikipedia REST API, and DuckDuckGo."""
    q = (query or "").strip()
    if not q:
        return "Please provide a search query."

    q_lower = q.lower()
    is_news_query = any(k in q_lower for k in ["news", "happened", "recent", "today", "yesterday", "announced", "latest", "update"])

    # 1. If asking for news/recent events, prioritize Google News RSS
    if is_news_query:
        news_res = _search_google_news(q)
        if news_res:
            return news_res

    # 2. Try Wikipedia summary API for direct concepts / entities / people
    try:
        clean_q = re.sub(r"^(who is|who was|what is|what are|tell me about|define)\s+", "", q, flags=re.IGNORECASE).strip("? ")
        encoded = urllib.parse.quote(clean_q.replace(" ", "_"))
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
        req = urllib.request.Request(url, headers={"User-Agent": "AdamAssistant/1.0 (https://github.com/adam/voice-assistant)"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            extract = data.get("extract")
            if extract and len(extract) > 40 and not data.get("type") == "disambiguation":
                return extract[:800]
    except Exception:
        pass

    # 3. Try DuckDuckGo HTML Lite
    try:
        ddg_url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(q)
        req = urllib.request.Request(ddg_url, headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"
        })
        with urllib.request.urlopen(req, timeout=4) as resp:
            if resp.status == 200:
                html = resp.read().decode("utf-8", errors="replace")
                snippets = re.findall(r"<a class=\"result__snippet[^>]*>(.*?)</a>", html, re.DOTALL)
                if snippets:
                    clean_snippets = []
                    for s in snippets[:3]:
                        cleaned = re.sub(r"<[^>]+>", "", s)
                        clean_snippets.append(unescape(cleaned).strip())
                    return " ".join(clean_snippets)[:800]
    except Exception:
        pass

    # 4. Fallback to Google News RSS even for general queries
    news_fallback = _search_google_news(q)
    if news_fallback:
        return news_fallback

    return f"No results found for query '{query}'."
