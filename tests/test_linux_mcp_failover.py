"""End-to-end Linux MCP failover: connect, lose the server, fall back, reconnect.

Only the stdio transport is faked. The real LinuxMCPClient owner task, the real
AdamBrain tool assembly, and real model turns are exercised so the test checks
which tools the model is actually offered at each stage.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import anyio
import pytest

import src.llm.brain as brain_module
import src.tools.linux_mcp_client as linux_mcp_module
from src.config import LinuxMCPConfig
from src.llm.brain import AdamBrain
from src.tools.linux_mcp_client import TOOL_PREFIX

MCP_LIST_WINDOWS = f"{TOOL_PREFIX}list_windows"


class FakeServer:
    """One fake MCP server process; `alive=False` simulates it exiting."""

    def __init__(self, generation: int):
        self.generation = generation
        self.alive = True
        self.calls: list[tuple[str, dict]] = []
        self.closed = False


class FakeTransport:
    def __init__(self):
        self.servers: list[FakeServer] = []

    @property
    def current(self) -> FakeServer:
        return self.servers[-1]

    def stdio_client(self, _params):
        transport = self

        @asynccontextmanager
        async def _client():
            server = FakeServer(len(transport.servers) + 1)
            transport.servers.append(server)
            try:
                yield server, server
            finally:
                server.closed = True

        return _client()

    @staticmethod
    def client_session(server: FakeServer, _write, **_kwargs):
        class Session:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc):
                return False

            async def initialize(self):
                return SimpleNamespace(instructions=f"server generation {server.generation}")

            async def list_tools(self):
                return SimpleNamespace(tools=[SimpleNamespace(
                    name="list_windows",
                    description="List observed Linux windows.",
                    inputSchema={"type": "object", "properties": {}, "required": []},
                )])

            async def call_tool(self, name, arguments):
                if not server.alive:
                    raise anyio.BrokenResourceError()
                server.calls.append((name, arguments))
                return SimpleNamespace(
                    content=[{"type": "text", "text": "Firefox; Terminal"}],
                    structuredContent={"success": True, "windows": ["Firefox", "Terminal"]},
                    isError=False,
                )

        return Session()


class ScriptedModel:
    """Model that records offered tools and replays scripted responses."""

    provider = "custom"

    def __init__(self):
        self.offered: list[set[str]] = []
        self.script: list[dict] = []

    async def chat(self, messages, tools=None, **_kwargs):
        self.offered.append({tool.name for tool in (tools or [])})
        if self.script:
            return self.script.pop(0)
        return {"content": "Done.", "tool_calls": []}

    def format_tool_response(self, tool_call_id, tool_name, result):
        return {"role": "tool", "tool_call_id": tool_call_id, "name": tool_name, "content": result}


class SilentTTS:
    pending_barge_in_text = None

    async def speak_async(self, _text):
        return None


@pytest.fixture
def transport(monkeypatch):
    fake = FakeTransport()
    monkeypatch.setattr(linux_mcp_module, "stdio_client", fake.stdio_client)
    monkeypatch.setattr(linux_mcp_module, "ClientSession", fake.client_session)
    monkeypatch.setattr(brain_module, "is_tool_enabled", lambda _name: True)
    monkeypatch.setattr(brain_module, "get_open_windows_prompt_context", lambda: "Built-in desktop view")
    return fake


def _brain() -> AdamBrain:
    config = SimpleNamespace(
        llm=SimpleNamespace(
            provider="custom", local_model="m", cloud_model="m",
            ollama_host="http://127.0.0.1:11434", api_base="https://example.invalid/v1",
            api_key="", temperature=0, num_ctx=8192, max_tool_rounds=4,
        ),
        linux_mcp=LinuxMCPConfig(enabled=True, command="unused"),
    )
    brain = AdamBrain(config, None, None, None, SilentTTS())
    brain.llm_client = ScriptedModel()
    brain.skill_manager.get_matched_skill_context = lambda _query: None
    return brain


def _tool_names(brain: AdamBrain) -> set[str]:
    return {tool.name for tool in brain.get_tools()}


@pytest.mark.asyncio
async def test_mcp_failure_falls_back_to_builtins_and_reconnects(transport):
    brain = _brain()
    try:
        # 1. Connected: MCP desktop tools replace Adam's duplicate built-ins.
        await brain.start_mcp()
        assert brain.linux_mcp_client.connected
        names = _tool_names(brain)
        assert MCP_LIST_WINDOWS in names
        assert "list_windows" not in names
        assert "computer_control" not in names
        assert "Linux desktop MCP is connected" in brain.system_prompt

        # A real turn dispatches to the live server.
        brain.llm_client.script = [
            {"content": "", "tool_calls": [{"id": "c1", "function": {
                "name": MCP_LIST_WINDOWS, "arguments": {}}}]},
            {"content": "Firefox and Terminal are open.", "tool_calls": []},
        ]
        await brain.process_user_utterance("List my open windows")
        assert transport.current.calls == [("list_windows", {})]
        assert MCP_LIST_WINDOWS in brain.llm_client.offered[0]

        # 2. The server process dies; the next MCP call fails inside a turn.
        first_server = transport.current
        first_server.alive = False
        brain.llm_client.offered.clear()
        brain.llm_client.script = [
            {"content": "", "tool_calls": [{"id": "c2", "function": {
                "name": MCP_LIST_WINDOWS, "arguments": {}}}]},
            {"content": "I could not reach the desktop service.", "tool_calls": []},
        ]
        await brain.process_user_utterance("List my open windows again")

        # The turn survived, the client noticed, and built-ins are back.
        assert not brain.linux_mcp_client.connected
        names = _tool_names(brain)
        assert MCP_LIST_WINDOWS not in names
        assert "list_windows" in names
        await asyncio.sleep(0)
        assert first_server.closed, "dead session's transport must be torn down by its owner task"

        # Reconnect is rate-limited: the failure just happened, so no new server yet.
        brain.llm_client.offered.clear()
        await brain.process_user_utterance("What windows are open?")
        assert len(transport.servers) == 1
        assert all(MCP_LIST_WINDOWS not in offered for offered in brain.llm_client.offered)
        assert any("list_windows" in offered for offered in brain.llm_client.offered)
        assert "Linux desktop MCP is connected" not in brain.system_prompt

        # 3. After the retry interval, the next turn starts a background reconnect.
        brain._linux_mcp_last_attempt -= brain_module.LINUX_MCP_RECONNECT_INTERVAL_SECONDS + 1
        await brain.process_user_utterance("Thanks")
        await brain._linux_mcp_reconnect_task
        assert brain.linux_mcp_client.connected
        assert len(transport.servers) == 2
        assert brain.linux_mcp_client.raw_instructions == "server generation 2"

        # The following turn is offered MCP tools again and reaches the new server.
        names = _tool_names(brain)
        assert MCP_LIST_WINDOWS in names
        assert "list_windows" not in names
        brain.llm_client.offered.clear()
        brain.llm_client.script = [
            {"content": "", "tool_calls": [{"id": "c3", "function": {
                "name": MCP_LIST_WINDOWS, "arguments": {}}}]},
            {"content": "Firefox and Terminal are open.", "tool_calls": []},
        ]
        await brain.process_user_utterance("List my open windows")
        assert MCP_LIST_WINDOWS in brain.llm_client.offered[0]
        assert transport.current.calls == [("list_windows", {})]
        assert "Linux desktop MCP is connected" in brain.system_prompt
    finally:
        await brain.aclose()

    assert all(server.closed for server in transport.servers)
    assert not brain.linux_mcp_client.connected


@pytest.mark.asyncio
async def test_failed_reconnect_keeps_builtins_and_retries_later(transport, monkeypatch):
    brain = _brain()
    try:
        await brain.start_mcp()
        transport.current.alive = False
        with pytest.raises(anyio.BrokenResourceError):
            await brain._execute_tool(MCP_LIST_WINDOWS, {})
        assert not brain.linux_mcp_client.connected

        # The server cannot be restarted right now.
        def refusing_stdio_client(_params):
            @asynccontextmanager
            async def _client():
                raise FileNotFoundError("linux-mcp")
                yield  # pragma: no cover

            return _client()

        monkeypatch.setattr(linux_mcp_module, "stdio_client", refusing_stdio_client)
        brain._linux_mcp_last_attempt -= brain_module.LINUX_MCP_RECONNECT_INTERVAL_SECONDS + 1
        brain._maybe_reconnect_linux_mcp()
        await brain._linux_mcp_reconnect_task  # start_mcp logs and swallows the failure
        assert not brain.linux_mcp_client.connected
        assert "list_windows" in _tool_names(brain)

        # A second attempt inside the interval is suppressed.
        task = brain._linux_mcp_reconnect_task
        brain._maybe_reconnect_linux_mcp()
        assert brain._linux_mcp_reconnect_task is task

        # Once the server is available again, a later retry succeeds.
        monkeypatch.setattr(linux_mcp_module, "stdio_client", transport.stdio_client)
        brain._linux_mcp_last_attempt -= brain_module.LINUX_MCP_RECONNECT_INTERVAL_SECONDS + 1
        brain._maybe_reconnect_linux_mcp()
        await brain._linux_mcp_reconnect_task
        assert brain.linux_mcp_client.connected
        assert MCP_LIST_WINDOWS in _tool_names(brain)
    finally:
        await brain.aclose()
