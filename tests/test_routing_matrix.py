"""Everyday utterances routed through real Brain turns.

Each case runs ``process_user_utterance`` with a recording model and checks what
the model is actually offered: no tools (plain conversation), a narrow tool set,
or the broad tool set. These pin down regressions where a routing regex quietly
strands a common request (for example, a file read offered only desktop tools).
"""

from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

from src.llm.brain import AdamBrain

NO_TOOLS = "no-tools"
BROAD = "broad"


class _RecordingModel:
    provider = "custom"

    def __init__(self):
        self.offered: list[str] | None = None
        self.prompt = ""

    async def chat(self, messages, tools=None, **_kwargs):
        if self.offered is None:
            self.offered = [tool.name for tool in (tools or [])]
            self.prompt = "\n".join(
                str(message.get("content", "")) for message in messages if message.get("role") == "user"
            )
        return {"content": "Okay.", "tool_calls": []}

    def format_tool_response(self, tool_call_id, tool_name, result):
        return {"role": "tool", "tool_call_id": tool_call_id, "name": tool_name, "content": result}


class _SilentTTS:
    engine = "silent"
    pending_barge_in_text = None

    async def speak_async(self, _text):
        return None


async def _offered_tools(utterance: str) -> tuple[list[str] | None, str]:
    config = SimpleNamespace(llm=SimpleNamespace(
        provider="custom", local_model="m", cloud_model="m",
        ollama_host="http://127.0.0.1:11434", api_base="https://example.invalid/v1",
        api_key="", temperature=0, num_ctx=8192, max_tool_rounds=4,
    ))
    brain = AdamBrain(
        config, None, None, None, _SilentTTS(),
        memory_mgr=SimpleNamespace(retrieve_context=lambda _query: None),
    )
    model = _RecordingModel()
    brain.llm_client = model
    brain.skill_manager.get_matched_skill_context = lambda _query: None

    async def no_op_tool(_name, _args):
        return "ok"

    brain._execute_tool = no_op_tool
    # Routing must not depend on the host's live desktop. Dedicated desktop
    # requests capture a fresh screenshot before the first model turn; a
    # powered-off display (DPMS) makes that capture fail and the turn ends
    # with the "wake the display" message before any tool is offered.
    fixture_png = io.BytesIO()
    Image.new("RGB", (4, 4), color="white").save(fixture_png, format="PNG")
    with patch("src.llm.brain.get_open_windows_prompt_context", return_value="Focused window: Editor"), \
         patch("src.tools.computer_control.capture_screenshot_with_origin", return_value=fixture_png.getvalue()):
        await brain.process_user_utterance(utterance)
    return model.offered, model.prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(("utterance", "expected"), [
    # Plain conversation: answered without tools or desktop state.
    ("Tell me a joke.", NO_TOOLS),
    ("Thanks, that's all.", NO_TOOLS),
    ("What's the capital of France?", NO_TOOLS),
    ("Explain how a transformer works.", NO_TOOLS),
    ("What is running water?", NO_TOOLS),
    # Questions about live app state must be checked, not guessed.
    ("Is Firefox running?", BROAD),
    ("Are any terminals open?", BROAD),
    # Everyday actions keep the broad tool set.
    ("Open Spotify.", BROAD),
    ("Close Firefox.", BROAD),
    ("Pause the music.", BROAD),
    ("Set a timer for 10 minutes.", BROAD),
    ("Remind me at 5pm to call mom.", BROAD),
    ("What's the weather tomorrow?", BROAD),
    ("Search the web for rust async runtimes.", BROAD),
    ("Enter fixture in the current app.", BROAD),
    ("Close that program.", BROAD),
    ("Check CPU usage and open Firefox.", BROAD),
    # A filesystem path is file work, never desktop-only tools.
    ("Read ~/notes.txt.", BROAD),
    ("Read the file ~/notes.txt", BROAD),
    ("Summarize /etc/hostname", BROAD),
    # Acting on a process needs action tools, not only telemetry.
    ("Kill the process using the most CPU.", BROAD),
    # Keybinding and config questions must reach the tools, never guess.
    ("What's my keybind to open a terminal?", BROAD),
    ("What's my mod key?", BROAD),
    ("Which key launches rofi?", BROAD),
    ("Read my Hyprland config", BROAD),
    ("What shortcut closes a window?", BROAD),
    # Email, calendar, packages, notifications, music, and file edits reach tools.
    ("Read my emails", BROAD),
    ("Do I have any new email?", BROAD),
    ("Check my inbox", BROAD),
    ("Move my dentist appointment to Friday", BROAD),
    ("Install VLC", BROAD),
    ("Update my system", BROAD),
    ("What notifications did I miss?", BROAD),
    ("Play Bohemian Rhapsody", BROAD),
    ("Delete ~/Downloads/old.zip", BROAD),
    # Telemetry questions get the dedicated tools only.
    ("How much RAM is free?", ["get_system_status"]),
    ("What's my CPU usage?", ["get_system_status"]),
    ("Why is my CPU usage so high?", ["get_system_status"]),
    ("What's the battery level?", ["get_system_status"]),
    ("Which app is using the most memory?", ["get_system_status", "list_processes"]),
    ("Show me the top processes.", ["get_system_status", "list_processes"]),
    ("My RAM is filling up; what's doing that?", ["get_system_status", "list_processes"]),
])
async def test_everyday_utterance_routing(utterance, expected):
    offered, _prompt = await _offered_tools(utterance)
    assert offered is not None, f"{utterance!r} never reached the model"
    if expected == NO_TOOLS:
        assert offered == [], f"{utterance!r} should be plain conversation, got {offered}"
    elif expected == BROAD:
        assert len(offered) > 10, f"{utterance!r} was narrowed to {offered}"
    else:
        assert offered == expected, f"{utterance!r}: expected {expected}, got {offered}"


@pytest.mark.asyncio
async def test_file_read_is_offered_read_file():
    offered, _prompt = await _offered_tools("Read ~/notes.txt.")
    assert "read_file" in offered


@pytest.mark.asyncio
async def test_process_kill_is_offered_an_action_tool():
    offered, _prompt = await _offered_tools("Kill the process using the most CPU.")
    assert "kill_process" in offered or "run_bash_command" in offered


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["Tell me a joke.", "Thanks, that's all."])
async def test_plain_conversation_carries_no_desktop_state(utterance):
    _offered, prompt = await _offered_tools(utterance)
    assert "[Current Desktop Context]" not in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", [
    "What's my keybind to open a terminal?",
    "Which key launches rofi?",
    "Click the submit button",
])
async def test_keybind_lookup_is_available(utterance):
    offered, _prompt = await _offered_tools(utterance)
    assert "get_keybinds" in offered


@pytest.mark.asyncio
async def test_system_prompt_forbids_assuming_super():
    from src.llm.brain import AdamBrain

    assert "Never assume Super/Windows is the main modifier" in AdamBrain._build_system_prompt(
        _prompt_brain()
    )


def _prompt_brain():
    config = SimpleNamespace(llm=SimpleNamespace(
        provider="custom", local_model="m", cloud_model="m",
        ollama_host="http://127.0.0.1:11434", api_base="https://example.invalid/v1",
        api_key="", temperature=0, num_ctx=8192, max_tool_rounds=4,
    ))
    return AdamBrain(config, None, None, None, _SilentTTS())
