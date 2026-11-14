from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import src.tools.linux_mcp_client as linux_mcp_module
import src.llm.brain as brain_module
from src.config import LinuxMCPConfig, load_config
from src.llm.brain import AdamBrain
from src.llm.tools import CanonicalTool
from src.tools.linux_mcp_client import LinuxMCPClient, LinuxMCPToolResult, TOOL_PREFIX

# Captured at import, before tests/conftest.py bypasses it for host independence.
_REAL_MISSING_PROJECT_CHECK = LinuxMCPClient._missing_project_directory


class FakeSession:
    def __init__(self, _read_stream, _write_stream, **_kwargs):
        self.closed = False
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc_info):
        self.closed = True

    async def initialize(self):
        return SimpleNamespace(instructions="Use fresh one-use observation tokens.")

    async def list_tools(self):
        return SimpleNamespace(tools=[
            SimpleNamespace(
                name="capture_screenshot",
                description="Capture the focused window.",
                inputSchema={
                    "type": "object",
                    "properties": {"scope": {"type": "string", "enum": ["window", "desktop"]}},
                    "required": [],
                },
            )
        ])

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return SimpleNamespace(
            content=[
                {"type": "text", "text": '{"success": true, "message": "Captured."}'},
                {
                    "type": "image",
                    "data": base64.b64encode(b"png-data").decode("ascii"),
                    "mimeType": "image/png",
                },
            ],
            structuredContent={"success": True, "message": "Captured."},
            isError=False,
        )


@pytest.mark.asyncio
async def test_client_namespaces_tools_calls_and_closes_session(monkeypatch):
    session_holder = {}

    @asynccontextmanager
    async def fake_stdio_client(_params):
        yield object(), object()

    def fake_client_session(read_stream, write_stream, **_kwargs):
        session = FakeSession(read_stream, write_stream)
        session_holder["session"] = session
        return session

    monkeypatch.setattr(linux_mcp_module, "stdio_client", fake_stdio_client)
    monkeypatch.setattr(linux_mcp_module, "ClientSession", fake_client_session)

    client = LinuxMCPClient(LinuxMCPConfig(enabled=True, command="unused"))
    tools = await client.start()

    assert [tool.name for tool in tools] == [f"{TOOL_PREFIX}capture_screenshot"]
    assert tools[0].parameters["additionalProperties"] is False
    assert client.instructions == "Use fresh one-use observation tokens."

    result = await client.call_tool(
        f"{TOOL_PREFIX}capture_screenshot",
        {"scope": "window"},
    )
    assert result == LinuxMCPToolResult(
        message='{"success": true, "message": "Captured."}',
        status="ok",
        dispatched=None,
        image=b"png-data",
    )
    assert session_holder["session"].calls == [("capture_screenshot", {"scope": "window"})]

    await client.close()
    assert not client.connected
    assert session_holder["session"].closed


@pytest.mark.asyncio
async def test_client_reports_failed_mcp_action(monkeypatch):
    @asynccontextmanager
    async def fake_stdio_client(_params):
        yield object(), object()

    class FailedActionSession(FakeSession):
        async def call_tool(self, name, arguments):
            return SimpleNamespace(
                content=[{"type": "text", "text": '{"success": false, "message": "Stale token."}'}],
                structuredContent={"success": False, "message": "Stale token."},
                isError=False,
            )

    monkeypatch.setattr(linux_mcp_module, "stdio_client", fake_stdio_client)
    monkeypatch.setattr(linux_mcp_module, "ClientSession", FailedActionSession)

    client = LinuxMCPClient(LinuxMCPConfig(enabled=True, command="unused"))
    await client.start()
    result = await client.call_tool(f"{TOOL_PREFIX}capture_screenshot", {"scope": "window"})
    assert result.status == "failed"
    assert result.image is None
    await client.close()


def test_remote_tool_schema_requires_object_inputs():
    with pytest.raises(ValueError, match="must describe an object"):
        LinuxMCPClient._schema_for_tool(
            SimpleNamespace(inputSchema={"type": "string"})
        )


def test_linux_mcp_config_defaults_to_the_external_server_and_is_off_until_configured():
    config = LinuxMCPConfig()
    assert config.enabled is False
    assert config.command == "uv"
    assert config.args == ["run", "--project", "~/linux-mcp-general-purpose", "--no-sync", "linux-mcp"]
    # Voice-sized default selection through the server's own startup filters.
    assert "networking" in config.env["LINUX_MCP_DISABLE_CATEGORIES"]
    assert "desktop" not in config.env["LINUX_MCP_DISABLE_CATEGORIES"]
    assert "manage_fan_control" in config.env["LINUX_MCP_DISABLE_TOOLS"]


def test_server_parameters_expand_home_in_project_and_cwd(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    params = LinuxMCPClient(LinuxMCPConfig())._server_parameters()
    assert params.args[2] == str(tmp_path / "linux-mcp-general-purpose")
    assert params.cwd == str(tmp_path / "linux-mcp-general-purpose")


def test_server_environment_passes_desktop_access_without_adam_secrets(monkeypatch):
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-test")
    monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", "hypr-test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "must-not-cross-process-boundary")
    monkeypatch.setenv("PYTHONPATH", "/unrelated/python/path")
    monkeypatch.setenv("VIRTUAL_ENV", "/adam/environment")

    client = LinuxMCPClient(LinuxMCPConfig(env={"LINUX_MCP_TEST_SETTING": "configured"}))
    env = client._server_parameters().env

    assert env["WAYLAND_DISPLAY"] == "wayland-test"
    assert env["HYPRLAND_INSTANCE_SIGNATURE"] == "hypr-test"
    assert env["LINUX_MCP_TEST_SETTING"] == "configured"
    assert "OPENROUTER_API_KEY" not in env
    assert "PYTHONPATH" not in env
    assert "VIRTUAL_ENV" not in env


def test_example_configuration_exposes_linux_mcp():
    config = load_config("config.yaml.example")
    assert config.linux_mcp.enabled is False
    assert config.linux_mcp.command == "uv"


def test_connected_linux_mcp_replaces_duplicate_adam_desktop_tools(monkeypatch):
    remote_tool = CanonicalTool(
        name=f"{TOOL_PREFIX}list_windows",
        description="List observed Linux windows.",
        parameters={"type": "object", "properties": {}, "required": []},
    )
    brain = object.__new__(AdamBrain)
    brain.linux_mcp_client = SimpleNamespace(connected=True, get_tools=lambda: [remote_tool])
    brain.computer_controller = SimpleNamespace(available=True)
    brain.desktop_computer_agent = None
    brain.browser_navigator = None
    brain.ocr_only = False
    brain.custom_tool_mgr = SimpleNamespace(get_canonical_tools=lambda: [])
    monkeypatch.setattr(brain_module, "is_tool_enabled", lambda _name: True)

    names = {tool.name for tool in brain.get_tools()}
    assert f"{TOOL_PREFIX}list_windows" in names
    assert "list_windows" not in names
    assert "computer_control" not in names
    assert "browser_navigation" not in names


def test_dedicated_desktop_requests_filter_unrelated_linux_mcp_tools():
    from src.llm.brain import _filter_tools_for_dedicated_desktop_navigation

    tools = [
        SimpleNamespace(name=f"{TOOL_PREFIX}get_session_capabilities"),
        SimpleNamespace(name=f"{TOOL_PREFIX}list_windows"),
        SimpleNamespace(name=f"{TOOL_PREFIX}focus_window"),
        SimpleNamespace(name=f"{TOOL_PREFIX}pointer_action"),
        SimpleNamespace(name=f"{TOOL_PREFIX}keyboard_action"),
        SimpleNamespace(name=f"{TOOL_PREFIX}read_clipboard"),
        SimpleNamespace(name=f"{TOOL_PREFIX}write_clipboard"),
        SimpleNamespace(name=f"{TOOL_PREFIX}send_notification"),
        SimpleNamespace(name=f"{TOOL_PREFIX}launch_app"),
    ]

    selected = _filter_tools_for_dedicated_desktop_navigation(
        tools, "Click the OK button in the dialog, then confirm it closed."
    )

    assert [tool.name for tool in selected] == [
        f"{TOOL_PREFIX}get_session_capabilities",
        f"{TOOL_PREFIX}list_windows",
        f"{TOOL_PREFIX}focus_window",
        f"{TOOL_PREFIX}pointer_action",
        f"{TOOL_PREFIX}keyboard_action",
    ]


def test_self_contained_app_task_exposes_linux_mcp_interaction_tools_only():
    from src.llm.brain import _filter_tools_for_dedicated_desktop_navigation

    tools = [
        SimpleNamespace(name=f"{TOOL_PREFIX}get_session_capabilities"),
        SimpleNamespace(name=f"{TOOL_PREFIX}list_windows"),
        SimpleNamespace(name=f"{TOOL_PREFIX}list_desktop_apps"),
        SimpleNamespace(name=f"{TOOL_PREFIX}launch_app"),
        SimpleNamespace(name=f"{TOOL_PREFIX}capture_screenshot"),
        SimpleNamespace(name=f"{TOOL_PREFIX}inspect_accessibility_tree"),
        SimpleNamespace(name=f"{TOOL_PREFIX}pointer_action"),
        SimpleNamespace(name=f"{TOOL_PREFIX}keyboard_action"),
        SimpleNamespace(name=f"{TOOL_PREFIX}read_clipboard"),
        SimpleNamespace(name=f"{TOOL_PREFIX}send_notification"),
        SimpleNamespace(name="browser_navigation"),
    ]

    selected = _filter_tools_for_dedicated_desktop_navigation(
        tools, "Launch SHENZHEN I/O and beat one level."
    )

    assert [tool.name for tool in selected] == [
        f"{TOOL_PREFIX}get_session_capabilities",
        f"{TOOL_PREFIX}list_windows",
        f"{TOOL_PREFIX}list_desktop_apps",
        f"{TOOL_PREFIX}launch_app",
        f"{TOOL_PREFIX}capture_screenshot",
        f"{TOOL_PREFIX}inspect_accessibility_tree",
        f"{TOOL_PREFIX}pointer_action",
        f"{TOOL_PREFIX}keyboard_action",
    ]


@pytest.mark.asyncio
async def test_brain_routes_remote_tool_and_forwards_screenshot():
    result = LinuxMCPToolResult(message="Screenshot captured.", image=b"png-data")

    class ConnectedClient:
        def has_tool(self, name):
            return name == f"{TOOL_PREFIX}capture_screenshot"

        async def call_tool(self, name, arguments):
            assert name == f"{TOOL_PREFIX}capture_screenshot"
            assert arguments == {"scope": "window"}
            return result

    brain = object.__new__(AdamBrain)
    brain.speculative_router = None
    brain.linux_mcp_client = ConnectedClient()
    brain._pending_screenshot = None

    output = await brain._execute_tool_impl(
        f"{TOOL_PREFIX}capture_screenshot",
        {"scope": "window"},
    )

    assert output is result
    assert brain._pending_screenshot == b"png-data"


@pytest.mark.asyncio
async def test_adam_turn_keeps_mcp_guidance_and_calls_namespaced_tool():
    class SilentTTS:
        pending_barge_in_text = None

        async def speak_async(self, _text):
            return None

    class DummyModel:
        def __init__(self):
            self.responses = [
                {"content": "", "tool_calls": [{
                    "id": "capabilities-1",
                    "function": {
                        "name": f"{TOOL_PREFIX}get_session_capabilities",
                        "arguments": {},
                    },
                }]},
                {"content": "The session reports Wayland on Hyprland.", "tool_calls": []},
            ]
            self.requests = []
            self.request_tools = []

        async def chat(self, messages, tools=None, **_kwargs):
            self.requests.append([dict(message) for message in messages])
            self.request_tools.append(tools)
            return self.responses.pop(0)

        def format_tool_response(self, tool_call_id, tool_name, result):
            return {
                "role": "tool", "tool_call_id": tool_call_id,
                "name": tool_name, "content": result,
            }

    remote_tool = CanonicalTool(
        name=f"{TOOL_PREFIX}get_session_capabilities",
        description="Inspect desktop session capabilities.",
        parameters={"type": "object", "properties": {}, "required": []},
    )

    class ConnectedClient:
        enabled = True
        connected = True
        instructions = "Use exact targets and fresh one-use observation tokens."

        def __init__(self):
            self.calls = []

        def get_tools(self):
            return [remote_tool]

        def has_tool(self, name):
            return name == remote_tool.name

        async def call_tool(self, name, arguments):
            self.calls.append((name, arguments))
            return LinuxMCPToolResult(
                message='{"session_type":"wayland","desktop_name":"Hyprland"}',
            )

    config = load_config("config.yaml.example")
    dummy_model = DummyModel()
    connected_client = ConnectedClient()
    custom_tools = SimpleNamespace(
        get_canonical_tools=lambda: [],
        has_tool=lambda _name: False,
        tools={},
    )
    memory = SimpleNamespace(retrieve_context=lambda _text: None)

    with (
        patch("src.llm.brain.CustomToolManager", return_value=custom_tools),
        patch("src.llm.brain.UniversalLLMClient", return_value=SimpleNamespace()),
    ):
        brain = AdamBrain(config, None, None, None, SilentTTS(), memory_mgr=memory)
    brain.linux_mcp_client = connected_client
    brain.llm_client = dummy_model

    await brain.process_user_utterance("Check desktop session capabilities.")

    first_system_prompt = dummy_model.requests[0][0]["content"]
    assert "Linux desktop MCP is connected" in first_system_prompt
    assert "fresh one-use observation token" in first_system_prompt
    assert "overrides the general Web URL-navigation rule above" in first_system_prompt
    assert "Do not call `open_in_browser`, browser DOM tools, or shell" in first_system_prompt
    assert connected_client.calls == [(remote_tool.name, {})]
    assert any(tool.name == remote_tool.name for tool in dummy_model.request_tools[0])


@pytest.mark.asyncio
async def test_transport_failure_disconnects_and_restores_builtin_tools(monkeypatch):
    @asynccontextmanager
    async def fake_stdio_client(_params):
        yield object(), object()

    class BrokenPipeSession(FakeSession):
        async def call_tool(self, name, arguments):
            raise BrokenPipeError("server exited")

    monkeypatch.setattr(linux_mcp_module, "stdio_client", fake_stdio_client)
    monkeypatch.setattr(linux_mcp_module, "ClientSession", BrokenPipeSession)

    client = LinuxMCPClient(LinuxMCPConfig(enabled=True, command="unused"))
    await client.start()
    assert client.connected

    with pytest.raises(BrokenPipeError):
        await client.call_tool(f"{TOOL_PREFIX}capture_screenshot", {"scope": "window"})

    assert not client.connected
    assert client.get_tools() == []
    await client.close()


@pytest.mark.asyncio
async def test_protocol_error_keeps_session_connected(monkeypatch):
    from mcp.shared.exceptions import MCPError

    @asynccontextmanager
    async def fake_stdio_client(_params):
        yield object(), object()

    class RejectingSession(FakeSession):
        async def call_tool(self, name, arguments):
            raise MCPError(-32602, "Invalid params")

    monkeypatch.setattr(linux_mcp_module, "stdio_client", fake_stdio_client)
    monkeypatch.setattr(linux_mcp_module, "ClientSession", RejectingSession)

    client = LinuxMCPClient(LinuxMCPConfig(enabled=True, command="unused"))
    await client.start()
    with pytest.raises(MCPError):
        await client.call_tool(f"{TOOL_PREFIX}capture_screenshot", {"scope": "window"})
    assert client.connected
    await client.close()


@pytest.mark.asyncio
async def test_session_ending_on_its_own_marks_client_disconnected(monkeypatch):
    import asyncio

    server_exit = asyncio.Event()

    @asynccontextmanager
    async def fake_stdio_client(_params):
        yield object(), object()

    class ExitingSession(FakeSession):
        async def __aenter__(self):
            return self

    monkeypatch.setattr(linux_mcp_module, "stdio_client", fake_stdio_client)
    monkeypatch.setattr(linux_mcp_module, "ClientSession", ExitingSession)

    client = LinuxMCPClient(LinuxMCPConfig(enabled=True, command="unused"))
    await client.start()
    assert client.connected

    # Simulate the owner task dying (e.g. the stdio transport raising).
    client._owner_task.cancel()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not client.connected
    await client.close()


@pytest.mark.asyncio
async def test_missing_project_directory_fails_fast(tmp_path, monkeypatch):
    # conftest bypasses this check suite-wide; restore the real one here.
    monkeypatch.setattr(LinuxMCPClient, "_missing_project_directory", _REAL_MISSING_PROJECT_CHECK)
    client = LinuxMCPClient(LinuxMCPConfig(
        enabled=True,
        command="unused",
        args=["run", "--project", "does-not-exist", "linux-mcp"],
        cwd=str(tmp_path),
    ))
    with pytest.raises(FileNotFoundError):
        await client.start()
    assert not client.connected


@pytest.mark.asyncio
async def test_lost_mcp_connection_reconnects_in_background_with_rate_limit():
    import asyncio

    starts = []

    class DisconnectedClient:
        enabled = True
        connected = False

    brain = object.__new__(AdamBrain)
    brain.linux_mcp_client = DisconnectedClient()

    async def fake_start_mcp():
        starts.append(1)

    brain.start_mcp = fake_start_mcp

    # A brain whose host never called start_mcp() must never spawn the server.
    brain._maybe_reconnect_linux_mcp()
    await asyncio.sleep(0)
    assert starts == []

    # After an opted-in startup attempt, a retry runs once per interval.
    brain._linux_mcp_last_attempt = (
        brain_module.time.monotonic() - brain_module.LINUX_MCP_RECONNECT_INTERVAL_SECONDS - 1
    )
    brain._maybe_reconnect_linux_mcp()
    await asyncio.sleep(0)
    brain._maybe_reconnect_linux_mcp()  # Within the retry interval: no second attempt.
    await asyncio.sleep(0)
    assert starts == [1]


def test_partially_constructed_brain_sees_disabled_mcp_client():
    brain = object.__new__(AdamBrain)
    assert brain.linux_mcp_client.enabled is False
    assert brain.linux_mcp_client.connected is False
    assert brain.linux_mcp_client.has_tool(f"{TOOL_PREFIX}capture_screenshot") is False
    assert brain.linux_mcp_client.get_tools() == []
    # The shared fallback must never be started or mutated by a brain.
    brain._maybe_reconnect_linux_mcp()
    assert getattr(brain, "_linux_mcp_reconnect_task", None) is None


def test_constructed_brain_owns_its_client():
    config = SimpleNamespace(llm=SimpleNamespace(
        provider="custom", local_model="m", cloud_model="m",
        ollama_host="http://127.0.0.1:11434", api_base="https://example.invalid/v1",
        api_key="", temperature=0, num_ctx=8192,
    ), linux_mcp=LinuxMCPConfig(enabled=False))
    brain = AdamBrain(config, None, None, None, SimpleNamespace(speak_async=None))
    assert brain.linux_mcp_client is not AdamBrain.linux_mcp_client


def test_server_instructions_keep_only_exposed_tools_and_desktop_rules():
    from src.tools.linux_mcp_client import MAX_INSTRUCTION_CHARS, relevant_server_instructions

    raw = (
        "Linux host and desktop MCP. "
        "manage_apparmor_profile changes one loaded AppArmor profile after confirmation. "
        "Container tools use local Docker sockets. "
        "signal_process requires a fresh identity token. "
        "Observe the desktop first and pass its fresh snapshot token to every mutation. "
        "Pointer and keyboard input use XDG RemoteDesktop consent."
    )
    kept = relevant_server_instructions(raw, {"signal_process", "observe_desktop"})
    assert "signal_process requires" in kept
    assert "Observe the desktop first" in kept
    assert "Pointer and keyboard input" in kept
    assert "AppArmor" not in kept
    assert "Docker" not in kept

    long = " ".join(["Observe the desktop window first."] * 500)
    assert len(relevant_server_instructions(long, set())) <= MAX_INSTRUCTION_CHARS + 2


def test_connected_linux_mcp_keeps_adam_launcher_for_browsers(monkeypatch):
    """The MCP app catalog omits browsers, so "Open Firefox" needs Adam's launcher."""
    remote_tool = CanonicalTool(
        name=f"{TOOL_PREFIX}launch_app",
        description="Launch a desktop application by exact ID.",
        parameters={"type": "object", "properties": {}, "required": []},
    )
    brain = object.__new__(AdamBrain)
    brain.linux_mcp_client = SimpleNamespace(connected=True, get_tools=lambda: [remote_tool])
    brain.computer_controller = SimpleNamespace(available=True)
    brain.desktop_computer_agent = None
    brain.browser_navigator = None
    brain.ocr_only = False
    brain.custom_tool_mgr = SimpleNamespace(get_canonical_tools=lambda: [])
    monkeypatch.setattr(brain_module, "is_tool_enabled", lambda _name: True)

    names = {tool.name for tool in brain.get_tools()}
    assert "launch_application" in names
    assert f"{TOOL_PREFIX}launch_app" in names
    assert "list_applications" not in names


def test_linux_mcp_guidance_routes_browser_launches_to_adam():
    brain = object.__new__(AdamBrain)
    brain.linux_mcp_client = SimpleNamespace(connected=True, instructions="")
    guidance = brain._with_linux_mcp_guidance("Base prompt.")
    assert "omits web browsers" in guidance
    assert "`launch_application`" in guidance
