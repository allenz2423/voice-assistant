import math
import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.config import LLMConfig
from src.llm.provider import _request_timeout_seconds


def test_text_and_vision_requests_get_separate_bounded_defaults():
    config = LLMConfig()
    assert _request_timeout_seconds(config, has_image=False) == 45.0
    assert _request_timeout_seconds(config, has_image=True) == 90.0


def test_request_timeout_uses_configured_value_and_hard_ceiling():
    config = SimpleNamespace(request_timeout_seconds=20, vision_request_timeout_seconds=300)
    assert _request_timeout_seconds(config, has_image=False) == 20.0
    assert _request_timeout_seconds(config, has_image=True) == 120.0


@pytest.mark.parametrize("value", [None, "invalid", math.inf, -math.inf, math.nan])
def test_invalid_request_timeout_falls_back_to_a_bounded_default(value):
    config = SimpleNamespace(request_timeout_seconds=value)
    assert _request_timeout_seconds(config, has_image=False) == 45.0


def test_config_rejects_unbounded_provider_timeouts():
    with pytest.raises(ValidationError):
        LLMConfig(vision_request_timeout_seconds=600)


def test_openai_compatible_requests_apply_text_and_vision_timeouts(monkeypatch):
    import aiohttp
    import src.llm.provider as provider_module

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def json(self):
            return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    sessions = []

    class FakeSession:
        def __init__(self, *, timeout):
            self.timeout = timeout
            sessions.append(self)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        def post(self, *_args, **_kwargs):
            return FakeResponse()

    monkeypatch.setattr(aiohttp, "ClientSession", FakeSession)
    config = SimpleNamespace(llm=LLMConfig(
        provider="custom",
        api_base="https://provider.example/v1",
        cloud_model="vendor/model",
        request_timeout_seconds=17,
        vision_request_timeout_seconds=73,
    ))
    client = provider_module.UniversalLLMClient(config)

    async def run_requests():
        await client.chat([{"role": "user", "content": "text"}], tools=[])
        await client.chat([{"role": "user", "content": "visual", "images": [b"not-an-image"]}], tools=[])

    asyncio.run(run_requests())

    assert [session.timeout.total for session in sessions] == [17, 73]

@pytest.mark.parametrize("provider,expected_json", [
    ("anthropic", {"content": [{"type": "text", "text": "ok"}]}),
    ("gemini", {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}),
])
def test_anthropic_and_gemini_requests_apply_configured_timeouts(monkeypatch, provider, expected_json):
    import aiohttp
    import src.llm.provider as provider_module

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def json(self):
            return expected_json

    sessions = []

    class FakeSession:
        def __init__(self, *, timeout):
            self.timeout = timeout
            sessions.append(self)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        def post(self, *_args, **_kwargs):
            return FakeResponse()

    monkeypatch.setattr(aiohttp, "ClientSession", FakeSession)
    config = SimpleNamespace(llm=LLMConfig(
        provider=provider,
        api_key="test-key",
        request_timeout_seconds=17,
        vision_request_timeout_seconds=73,
    ))
    client = provider_module.UniversalLLMClient(config)

    async def run_requests():
        await client.chat([{"role": "user", "content": "text"}], tools=[])
        await client.chat([{"role": "user", "content": "visual", "images": [b"not-an-image"]}], tools=[])

    asyncio.run(run_requests())

    assert [session.timeout.total for session in sessions] == [17, 73]

@pytest.mark.asyncio
async def test_gemini_api_key_never_reaches_the_url_or_the_log(monkeypatch, capsys):
    # The Gemini REST API accepts x-goog-api-key. Putting the key in the URL
    # query leaks it: aiohttp's ContentTypeError/ClientResponseError messages
    # embed the full request URL, and the request handler logs the exception.
    import aiohttp
    from multidict import CIMultiDict, CIMultiDictProxy
    from yarl import URL
    from src.llm.provider import UniversalLLMClient

    sent = []

    class Response:
        status = 200
        headers = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def json(self):
            # A gateway answering text/html instead of JSON is exactly what
            # raises ContentTypeError in production, and its message carries
            # the request URL.
            info = aiohttp.RequestInfo(
                URL(sent[-1]["url"]), "POST", CIMultiDictProxy(CIMultiDict())
            )
            raise aiohttp.ContentTypeError(info, CIMultiDictProxy(CIMultiDict()))

    class Session:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        def post(self, url, **kwargs):
            sent.append({"url": url, **kwargs})
            return Response()

    monkeypatch.setattr(aiohttp, "ClientSession", Session)
    client = UniversalLLMClient(SimpleNamespace(
        llm=LLMConfig(provider="gemini", api_key="SECRET-GEMINI-KEY")
    ))

    result = await client.chat([{"role": "user", "content": "what is on my screen"}], tools=[])

    output = capsys.readouterr()
    assert sent, "no request was attempted"
    assert "SECRET-GEMINI-KEY" not in sent[0]["url"], "API key travels in the request URL"
    assert (sent[0]["headers"] or {}).get("x-goog-api-key") == "SECRET-GEMINI-KEY", (
        "the key must still authenticate, via the documented header"
    )
    logged = output.out + output.err
    assert "SECRET-GEMINI-KEY" not in logged, "the API key was written to the log"
    # The failure path must not print exception text at all: aiohttp messages
    # embed the request URL, so any secret the provider echoes back would leak
    # with it. The URL path appears in the log only via str(e).
    assert "generateContent" not in logged, (
        f"exception text (URL-bearing) reached the log: {logged!r}"
    )
    assert isinstance(result, dict) and result.get("role") == "assistant"


@pytest.mark.asyncio
async def test_ollama_vision_failure_returns_fallback_instead_of_raising(monkeypatch):
    # _chat_ollama's emergency fallback receives messages[-1]["content"], which
    # is a PARTS LIST on vision turns. re.search() then raised TypeError out of
    # the except block itself: a failed screenshot turn crashed instead of
    # returning the fallback answer every other provider path returns.
    import src.llm.provider as provider_module
    from src.llm.provider import UniversalLLMClient

    class Boom:
        async def chat(self, **_kwargs):
            raise RuntimeError("connection refused")

    monkeypatch.setattr(provider_module.ollama, "AsyncClient", lambda **_kw: Boom())
    client = UniversalLLMClient(SimpleNamespace(llm=LLMConfig(provider="local")))

    result = await client.chat(
        [{"role": "user", "content": [{"type": "text", "text": "transcode this video"}],
          "images": [b"not-an-image"]}],
        tools=[],
    )

    assert isinstance(result, dict)
    assert result.get("role") == "assistant"
    # Either the offline transcode shortcut fired, or the honest provider-error
    # apology did; both are dicts the brain already handles.
    assert result.get("provider_error") or result.get("tool_calls")


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
async def test_provider_error_bodies_are_bounded_in_the_log(monkeypatch, capsys, provider):
    # The OpenAI-compatible path refuses to log provider response bodies
    # ("gateways can echo request data"), but the Anthropic and Gemini paths
    # printed the full error body. A proxy HTML page or a body echoing the
    # request (system prompt, tool results) floods the journal.
    import aiohttp

    body = "upstream rejected this turn " + "X" * 100_000 + " " + "Y" * 100_000

    class Response:
        status = 400
        headers = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def text(self):
            return body

        async def json(self):  # pragma: no cover - status != 200 short-circuits
            return {}

    class Session:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        def post(self, *_args, **_kwargs):
            return Response()

    monkeypatch.setattr(aiohttp, "ClientSession", Session)
    client = provider_client(provider)

    result = await client.chat([{"role": "user", "content": "hello"}], tools=[])

    output = capsys.readouterr()
    logged = output.out + output.err
    assert "400" in logged, "the status code must still be reported"
    assert "X" * 50 not in logged and "Y" * 50 not in logged, (
        f"the whole provider error body was dumped to the log ({len(logged)} chars)"
    )
    # Each provider logs at most one bounded line per attempt; 4 attempts total.
    assert len(logged) < 4000, f"log flooding: {len(logged)} chars from error bodies"
    assert isinstance(result, dict) and result.get("role") == "assistant"


def provider_client(provider):
    from src.llm.provider import UniversalLLMClient

    return UniversalLLMClient(SimpleNamespace(
        llm=LLMConfig(provider=provider, api_key="test-key")
    ))


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['json', 'shape', 'choices', 'message', '429', 'provider429', 'timeout', 'payload'])
async def test_provider_failure_recovers_with_three_retries_and_preserves_progress(monkeypatch, failure):
    import aiohttp
    from unittest.mock import AsyncMock
    from src.llm.provider import UniversalLLMClient
    requests = []

    class Response:
        headers = {}
        def __init__(self, attempt):
            self.attempt = attempt
            self.status = 429 if failure == '429' and attempt < 4 else 200
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return False
        async def json(self):
            if self.attempt == 4:
                return {'choices': [{'message': {'content': 'Recovered', 'tool_calls': []}}]}
            if failure == 'json': raise ValueError('malformed JSON')
            if failure == 'timeout': raise asyncio.TimeoutError()
            if failure == 'payload': raise aiohttp.ClientPayloadError('truncated body')
            if failure == 'shape': return []
            if failure == 'choices': return {'choices': []}
            if failure == 'provider429': return {'error': {'code': 429}}
            return {'choices': [{'message': None}]}

    class Session:
        def __init__(self, **_kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *_args): return False
        def post(self, *_args, **kwargs):
            requests.append(kwargs['json'])
            return Response(len(requests))

    monkeypatch.setattr(aiohttp, 'ClientSession', Session)
    sleep = AsyncMock()
    monkeypatch.setattr('src.llm.provider.asyncio.sleep', sleep)
    client = UniversalLLMClient(SimpleNamespace(llm=LLMConfig(provider='custom', api_base='https://example.test/v1')))
    messages = [{'role': 'user', 'content': 'Continue the task'},
                {'role': 'assistant', 'tool_calls': [{'id':'done', 'type':'function', 'function':{'name':'read_file', 'arguments':'{}'}}]},
                {'role':'tool', 'tool_call_id':'done', 'content':'Already inspected the file'}]
    result = await client.chat(messages, tools=[])
    assert result['content'] == 'Recovered'
    assert len(requests) == 4
    assert sleep.await_count == 3
    assert all(any(m.get('tool_call_id') == 'done' for m in r['messages']) for r in requests)
    assert len(messages) == 3
    if failure not in {'429', 'provider429', 'timeout', 'payload'}:
        assert 'do not repeat completed actions' in requests[-1]['messages'][-1]['content']
    else:
        assert requests[-1]['messages'] == requests[0]['messages']


@pytest.mark.asyncio
async def test_provider_retries_stop_at_three_and_do_not_retry_permanent_errors(monkeypatch):
    from unittest.mock import AsyncMock
    from src.llm.provider import UniversalLLMClient
    from src.telemetry.events import subscribe_events
    client = UniversalLLMClient(SimpleNamespace(llm=LLMConfig()))
    monkeypatch.setattr('src.llm.provider.asyncio.sleep', AsyncMock())
    request = AsyncMock(side_effect=lambda *args: {'provider_error':True, '_retry_status':429})
    events = []
    unsubscribe = subscribe_events(events.append)
    try:
        result = await client._chat_with_retries(request, [], [], None, None)
    finally:
        unsubscribe()
    assert result['provider_error'] is True
    assert request.await_count == 4
    retries = [event for event in events if event['event'] == 'llm.retrying']
    assert [event['attributes']['attempt'] for event in retries] == [1, 2, 3]
    assert all(event['attributes']['max_attempts'] == 3 for event in retries)
    permanent = AsyncMock(return_value={'provider_error':True})
    await client._chat_with_retries(permanent, [], [], None, None)
    assert permanent.await_count == 1
    cancelled = AsyncMock(side_effect=asyncio.CancelledError)
    with pytest.raises(asyncio.CancelledError):
        await client._chat_with_retries(cancelled, [], [], None, None)
    assert cancelled.await_count == 1


@pytest.mark.asyncio
async def test_reasoning_disabled_retry_sends_explicit_openrouter_override(monkeypatch):
    import aiohttp
    from src.llm.provider import UniversalLLMClient

    requests = []

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def json(self):
            return {"choices": [{"message": {"content": "I can't adjust that setting."}}]}

    class Session:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        def post(self, _url, *, json, **_kwargs):
            requests.append(json)
            return Response()

    monkeypatch.setattr(aiohttp, "ClientSession", Session)
    client = UniversalLLMClient(SimpleNamespace(llm=LLMConfig(
        provider="custom",
        api_base="https://openrouter.ai/api/v1",
        cloud_model="deepseek/deepseek-v4.1-flash",
        think=True,
    )))

    result = await client.chat_without_reasoning(
        [{"role": "user", "content": "Turn the volume up"}],
        tools=[],
    )

    assert result["content"] == "I can't adjust that setting."
    assert requests[0]["reasoning"] == {"enabled": False}


def test_local_ollama_requests_are_bounded_by_configured_timeouts(monkeypatch):
    import src.llm.provider as provider_module

    cancelled = []

    class HangingClient:
        def __init__(self, *, host):
            self.host = host

        async def chat(self, **_kwargs):
            try:
                await asyncio.sleep(3600)  # wedged daemon: model load stuck
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

    monkeypatch.setattr(provider_module.ollama, "AsyncClient", HangingClient)
    config = SimpleNamespace(llm=LLMConfig(
        provider="local",
        local_model="some/model",
        request_timeout_seconds=1,
        vision_request_timeout_seconds=2,
    ))
    client = provider_module.UniversalLLMClient(config)

    async def run_requests():
        text = await client.chat([{"role": "user", "content": "text"}], tools=[])
        vision = await client.chat(
            [{"role": "user", "content": "visual", "images": [b"not-an-image"]}], tools=[]
        )
        return text, vision

    # Pre-fix there is no request timeout at all: a wedged Ollama daemon hangs
    # the voice turn forever, so this outer cap fails the test instead.
    text, vision = asyncio.run(asyncio.wait_for(run_requests(), timeout=6))

    assert text.get("provider_error") is True and text["tool_calls"] == []
    assert vision.get("provider_error") is True
    assert len(cancelled) == 2
