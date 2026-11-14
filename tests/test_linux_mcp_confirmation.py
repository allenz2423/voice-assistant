"""Voice confirmation for server-gated Linux MCP actions and confirm-marked custom tools."""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

import src.tools.linux_mcp_client as linux_mcp_module
from src.config import LinuxMCPConfig
from src.llm.brain import AdamBrain
from src.tools.linux_mcp_client import (
    LinuxMCPClient,
    LinuxMCPToolResult,
    TOOL_PREFIX,
)

RESTART = f"{TOOL_PREFIX}manage_service"
BOOL_SCHEMA = {
    "type": "object",
    "properties": {"confirm": {"type": "boolean", "description": "Confirm this exact service action"}},
    "required": ["confirm"],
}
PHRASE_SCHEMA = {
    "type": "object",
    "properties": {
        "confirm": {"type": "boolean"},
        "confirmation_phrase": {"type": "string"},
    },
    "required": ["confirm", "confirmation_phrase"],
}


class GatedServer:
    """Fake server whose tool elicits confirmation before acting."""

    def __init__(self, schema=None, prompt="Confirm systemctl restart nginx in user scope?"):
        self.schema = schema or BOOL_SCHEMA
        self.prompt = prompt
        self.actions: list[dict] = []
        self.elicit = None

    def session_factory(self):
        server = self

        class Session:
            def __init__(self, _read, _write, elicitation_callback=None):
                server.elicit = elicitation_callback

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc):
                return False

            async def initialize(self):
                return SimpleNamespace(instructions="")

            async def list_tools(self):
                return SimpleNamespace(tools=[SimpleNamespace(
                    name="manage_service",
                    description="Start, stop, or restart a service.",
                    inputSchema={"type": "object", "properties": {
                        "action": {"type": "string"}, "unit": {"type": "string"},
                    }, "required": ["action", "unit"]},
                )])

            async def call_tool(self, name, arguments):
                answer = await server.elicit(None, SimpleNamespace(
                    mode="form", message=server.prompt, requested_schema=server.schema,
                ))
                if answer.action != "accept" or not (answer.content or {}).get("confirm"):
                    return SimpleNamespace(
                        content=[{"type": "text", "text": '{"success": false, "message": "Not confirmed."}'}],
                        structuredContent={"success": False, "message": "Not confirmed.", "user_confirmed": False},
                        isError=False,
                    )
                server.actions.append(dict(arguments))
                return SimpleNamespace(
                    content=[{"type": "text", "text": '{"success": true, "message": "Restarted nginx."}'}],
                    structuredContent={"success": True, "message": "Restarted nginx.", "user_confirmed": True},
                    isError=False,
                )

        return Session


@asynccontextmanager
async def _fake_stdio(_params):
    yield object(), object()


async def _client(monkeypatch, server: GatedServer) -> LinuxMCPClient:
    monkeypatch.setattr(linux_mcp_module, "stdio_client", _fake_stdio)
    monkeypatch.setattr(linux_mcp_module, "ClientSession", server.session_factory())
    client = LinuxMCPClient(LinuxMCPConfig(enabled=True, command="unused"))
    await client.start()
    return client


ARGS = {"action": "restart", "unit": "nginx"}


@pytest.mark.asyncio
async def test_unapproved_gated_action_is_declined_and_captured(monkeypatch):
    server = GatedServer()
    client = await _client(monkeypatch, server)
    try:
        result = await client.call_tool(RESTART, ARGS)
        assert result.status == "confirmation_required"
        assert result.dispatched is False
        assert server.actions == []
        request = result.confirmation
        assert request.exposed_name == RESTART
        assert request.arguments == ARGS
        assert request.message == server.prompt
        assert request.voice_answerable is True
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_approval_runs_exact_call_once(monkeypatch):
    server = GatedServer()
    client = await _client(monkeypatch, server)
    try:
        request = (await client.call_tool(RESTART, ARGS)).confirmation
        client.approve_once(request)

        result = await client.call_tool(RESTART, ARGS)
        assert result.status == "ok"
        assert server.actions == [ARGS]

        # One use only: the same call asks again.
        again = await client.call_tool(RESTART, ARGS)
        assert again.status == "confirmation_required"
        assert server.actions == [ARGS]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_approval_does_not_transfer_to_other_arguments_or_prompts(monkeypatch):
    server = GatedServer()
    client = await _client(monkeypatch, server)
    try:
        request = (await client.call_tool(RESTART, ARGS)).confirmation
        client.approve_once(request)

        other = await client.call_tool(RESTART, {"action": "stop", "unit": "nginx"})
        assert other.status == "confirmation_required"

        # The server's prompt changed (e.g. live state changed): the old "yes" no longer applies.
        server.prompt = "Confirm systemctl restart nginx in system scope?"
        changed = await client.call_tool(RESTART, ARGS)
        assert changed.status == "confirmation_required"
        assert server.actions == []
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_approval_expires(monkeypatch):
    server = GatedServer()
    client = await _client(monkeypatch, server)
    try:
        request = (await client.call_tool(RESTART, ARGS)).confirmation
        clock = [1000.0]
        monkeypatch.setattr(linux_mcp_module.time, "monotonic", lambda: clock[0])
        client.approve_once(request)
        clock[0] += linux_mcp_module.CONFIRMATION_APPROVAL_TTL_SECONDS + 1
        result = await client.call_tool(RESTART, ARGS)
        assert result.status == "confirmation_required"
        assert server.actions == []
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_typed_phrase_confirmation_is_never_answered_by_voice(monkeypatch):
    server = GatedServer(schema=PHRASE_SCHEMA, prompt="Type RUN 1a2b to run: rm -rf ~/tmp")
    client = await _client(monkeypatch, server)
    try:
        result = await client.call_tool(RESTART, ARGS)
        assert result.status == "confirmation_required"
        assert result.confirmation.voice_answerable is False
        assert "typed confirmation" in result.message
        with pytest.raises(ValueError):
            client.approve_once(result.confirmation)
        assert server.actions == []
    finally:
        await client.close()


class _RecordingConfirmation:
    def __init__(self):
        self.requests: list[tuple[dict, str]] = []
        self.pending_action = None

    async def request_confirmation(self, action_payload, prompt_text):
        self.requests.append((action_payload, prompt_text))
        self.pending_action = action_payload


def _brain_with(client) -> AdamBrain:
    brain = object.__new__(AdamBrain)
    brain.speculative_router = None
    brain.linux_mcp_client = client
    brain._pending_screenshot = None
    brain._is_interrupted = False
    brain.confirmation = _RecordingConfirmation()
    brain.custom_tool_mgr = SimpleNamespace(has_tool=lambda _name: False)
    return brain


@pytest.mark.asyncio
async def test_brain_asks_by_voice_then_reruns_exact_call_on_yes(monkeypatch):
    server = GatedServer()
    client = await _client(monkeypatch, server)
    brain = _brain_with(client)
    try:
        paused = await brain._execute_tool(RESTART, dict(ARGS))
        assert isinstance(paused, LinuxMCPToolResult)
        assert paused.status == "confirmation_required"
        assert server.actions == []

        action, prompt = brain.confirmation.requests[0]
        assert action["type"] == "linux_mcp_tool"
        assert action["details"] == server.prompt
        assert "restart" in action["summary"] and "nginx" in action["summary"]
        assert prompt == server.prompt

        # The daemon calls this after the user says "yes".
        spoken = await brain.run_confirmed_linux_mcp_action(action)
        assert spoken == "Restarted nginx."
        assert server.actions == [ARGS]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_confirmed_action_respects_original_tool_scope(monkeypatch):
    server = GatedServer()
    client = await _client(monkeypatch, server)
    brain = _brain_with(client)
    try:
        await brain._execute_tool(RESTART, dict(ARGS))
        action, _prompt = brain.confirmation.requests[0]
        action["_allowed_tools"] = ["get_system_status"]
        spoken = await brain.run_confirmed_linux_mcp_action(action)
        assert "did not run" in spoken
        assert server.actions == []
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_custom_tool_marked_confirm_never_runs_unconfirmed():
    from src.tools.custom import CustomToolManager

    manager = object.__new__(CustomToolManager)
    ran = []
    manager.tools = {"wipe_cache": SimpleNamespace(
        name="wipe_cache", confirm=True, waiting_message=None, success_message=None,
    )}

    async def fake_python(*_args, **_kwargs):
        ran.append(True)
        return "wiped"

    manager._execute_python_tool = fake_python
    manager._execute_yaml_tool = fake_python
    result = await manager.execute("wipe_cache", {})
    assert "requires the user's confirmation" in result
    assert ran == []

    assert await manager.execute("wipe_cache", {}, confirmed=True) == "wiped"
    assert ran == [True]


@pytest.mark.asyncio
async def test_brain_asks_before_custom_confirm_tool_and_runs_it_on_yes():
    brain = object.__new__(AdamBrain)
    brain.speculative_router = None
    brain.linux_mcp_client = AdamBrain.linux_mcp_client
    brain._is_interrupted = False
    brain.confirmation = _RecordingConfirmation()
    brain.arbiter = None
    brain.tts = None
    executed = []

    async def execute(name, args, arbiter=None, tts=None, confirmation=None, confirmed=False):
        executed.append((name, args, confirmed))
        return "Display turned off."

    brain.custom_tool_mgr = SimpleNamespace(
        has_tool=lambda name: name == "turn_off_display",
        tools={"turn_off_display": SimpleNamespace(confirm=True, background=False)},
        execute=execute,
    )

    paused = await brain._execute_tool("turn_off_display", {"seconds": 5})
    assert paused.status == "confirmation_required"
    assert executed == []
    action, prompt = brain.confirmation.requests[0]
    assert action["type"] == "custom_tool"
    assert prompt == "Are you sure you want to run turn off display?"

    spoken = await brain.run_confirmed_custom_tool(action)
    assert spoken == "Display turned off."
    assert executed == [("turn_off_display", {"seconds": 5}, True)]


@pytest.mark.asyncio
async def test_turn_pauses_after_gated_action_requests_confirmation(monkeypatch):
    import src.llm.brain as brain_module

    server = GatedServer()
    monkeypatch.setattr(linux_mcp_module, "stdio_client", _fake_stdio)
    monkeypatch.setattr(linux_mcp_module, "ClientSession", server.session_factory())
    monkeypatch.setattr(brain_module, "is_tool_enabled", lambda _name: True)

    class Model:
        provider = "custom"

        def __init__(self):
            self.calls = 0

        async def chat(self, messages, tools=None, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                return {"content": "", "tool_calls": [{"id": "svc-1", "function": {
                    "name": RESTART, "arguments": dict(ARGS)}}]}
            return {"content": "Restarted nginx.", "tool_calls": []}

        def format_tool_response(self, tool_call_id, tool_name, result):
            return {"role": "tool", "tool_call_id": tool_call_id, "name": tool_name, "content": result}

    class TTS:
        pending_barge_in_text = None
        engine = "silent"

        def __init__(self):
            self.spoken = []

        async def speak_async(self, text):
            self.spoken.append(text)

    config = SimpleNamespace(
        llm=SimpleNamespace(
            provider="custom", local_model="m", cloud_model="m",
            ollama_host="http://127.0.0.1:11434", api_base="https://example.invalid/v1",
            api_key="", temperature=0, num_ctx=8192, max_tool_rounds=4,
        ),
        linux_mcp=LinuxMCPConfig(enabled=True, command="unused"),
    )
    tts = TTS()
    brain = AdamBrain(config, None, None, None, tts)
    brain.llm_client = Model()
    brain.skill_manager.get_matched_skill_context = lambda _query: None
    brain.confirmation = _RecordingConfirmation()
    monkeypatch.setattr(brain_module, "get_open_windows_prompt_context", lambda: "Desktop")
    try:
        await brain.start_mcp()
        await brain.process_user_utterance("Restart the nginx user service")
        assert brain.llm_client.calls == 1, "the turn must stop and wait for the user's answer"
        assert server.actions == []
        assert len(brain.confirmation.requests) == 1
        assert "Restarted nginx." not in tts.spoken
    finally:
        await brain.aclose()
