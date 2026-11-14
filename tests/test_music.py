import subprocess

import pytest

import src.tools.music as music

TRACK_ID = "4u7EnebtmKWzUH433cf5Qv"


@pytest.fixture
def host(monkeypatch):
    """Fake playerctl/spotify host: records commands, never touches the real desktop."""
    state = {"players": ["spotify"], "runs": [], "popens": [], "results": [], "web": ""}

    monkeypatch.setattr(
        music.shutil, "which", lambda name: f"/usr/bin/{name}" if name in {"playerctl", "spotify", "xdg-open"} else None
    )

    def fake_run(argv, **kwargs):
        state["runs"].append(argv)
        if argv[:2] == ["playerctl", "-l"]:
            return subprocess.CompletedProcess(argv, 0, "\n".join(state["players"]) + "\n", "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    def fake_popen(argv, **kwargs):
        state["popens"].append(argv)
        if argv[0].endswith("spotify"):
            state["players"] = ["firefox", "spotify"]
        return object()

    monkeypatch.setattr(music.subprocess, "run", fake_run)
    monkeypatch.setattr(music.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(music.time, "sleep", lambda _s: None)
    monkeypatch.setattr(music, "_search_results", lambda q: state["results"])
    monkeypatch.setattr(music.web, "web_search", lambda q: state["web"])
    return state


def test_plays_first_matching_track_via_mpris(host):
    host["results"] = [
        ("https://open.spotify.com/album/1GbtB4zTqAsyfZEsm1RZfx", "An album | Spotify"),
        (f"https://open.spotify.com/track/{TRACK_ID}?si=abc", "Bohemian Rhapsody - song and lyrics by Queen | Spotify"),
    ]
    result = music.play_music("bohemian rhapsody")
    assert ["playerctl", "-p", "spotify", "open", f"spotify:track:{TRACK_ID}"] in host["runs"]
    assert result == "Playing Bohemian Rhapsody - song and lyrics by Queen on Spotify."
    assert host["popens"] == []


def test_search_query_targets_kind(monkeypatch, host):
    seen = []
    monkeypatch.setattr(music, "_search_results", lambda q: seen.append(q) or [])
    music.find_spotify_uri("discover weekly", "playlist")
    assert seen == ["site:open.spotify.com/playlist discover weekly"]


def test_intl_and_album_urls(host):
    host["results"] = [("https://open.spotify.com/intl-de/album/1GbtB4zTqAsyfZEsm1RZfx", "A Night at the Opera")]
    result = music.play_music("a night at the opera", kind="album")
    assert host["runs"][-1] == ["playerctl", "-p", "spotify", "open", "spotify:album:1GbtB4zTqAsyfZEsm1RZfx"]
    assert "album A Night at the Opera" in result


def test_falls_back_to_web_search_text(host):
    host["web"] = f"Listen at https://open.spotify.com/track/{TRACK_ID} today"
    result = music.play_music("some song")
    assert host["runs"][-1][-1] == f"spotify:track:{TRACK_ID}"
    assert result == "Playing some song on Spotify."


def test_launches_spotify_when_not_running(host):
    host["players"] = ["firefox"]
    host["results"] = [(f"https://open.spotify.com/track/{TRACK_ID}", "Song")]
    result = music.play_music("song")
    assert host["popens"] == [["/usr/bin/spotify"]]
    assert host["runs"][-1][:3] == ["playerctl", "-p", "spotify"]
    assert result.startswith("Playing")


def test_reports_when_spotify_never_appears(host, monkeypatch):
    host["players"] = []
    host["results"] = [(f"https://open.spotify.com/track/{TRACK_ID}", "Song")]
    monkeypatch.setattr(music.subprocess, "Popen", lambda argv, **kw: host["popens"].append(argv))
    clock = iter(range(0, 1000))
    monkeypatch.setattr(music.time, "monotonic", lambda: next(clock))
    assert "didn't start" in music.play_music("song")


def test_no_url_opens_spotify_search(host):
    result = music.play_music("obscure thing")
    assert host["popens"] == [["/usr/bin/xdg-open", "spotify:search:obscure%20thing"]]
    assert "pick a result" in result
    assert not any(run[:3] == ["playerctl", "-p", "spotify"] for run in host["runs"])


def test_rejects_bad_kind_and_empty_query(host):
    assert "Kind must be" in music.play_music("x", kind="podcast")
    assert "what you'd like" in music.play_music("  ")
    assert host["runs"] == []


def test_wrong_kind_links_are_ignored(host):
    host["results"] = [("https://open.spotify.com/artist/1dfeR4HaWDbWqFHLkxsg1d", "Queen")]
    assert music.find_spotify_uri("queen", "track") is None


def test_search_results_decodes_duckduckgo_redirect_links(monkeypatch):
    html = (
        '<div><a rel="nofollow" class="result__a" '
        'href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fopen.spotify.com%2Ftrack%2F'
        + TRACK_ID
        + '&amp;rut=abc">Bohemian Rhapsody - song by <b>Queen</b> | Spotify</a></div>'
    )

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, _n=-1):
            return html.encode()

    monkeypatch.setattr(music.urllib.request, "urlopen", lambda req, timeout: FakeResponse())
    results = music._search_results("site:open.spotify.com/track bohemian rhapsody")
    assert results == [(f"https://open.spotify.com/track/{TRACK_ID}", "Bohemian Rhapsody - song by Queen | Spotify")]
    monkeypatch.setattr(music, "_search_results", lambda q: results)
    monkeypatch.setattr(music.web, "web_search", lambda q: "")
    assert music.find_spotify_uri("bohemian rhapsody") == (
        f"spotify:track:{TRACK_ID}",
        "Bohemian Rhapsody - song by Queen",
    )
