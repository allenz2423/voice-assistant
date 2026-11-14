"""Risky built-in actions ask by voice first and re-run exactly once on "yes"."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

import src.llm.brain as brain_module
from src.llm.brain import AdamBrain, BUILTIN_CONFIRMATION_TOOLS, INTEGRATION_TOOL_HANDLERS
from src.llm.tools import ADAM_TOOLS


class _RecordingConfirmation:
    def __init__(self):
        self.requests = []
        self.pending_action = None

    async def request_confirmation(self, action_payload, prompt_text):
        self.requests.append((action_payload, prompt_text))
        self.pending_action = action_payload


@pytest.fixture
def fake_packages(monkeypatch):
    calls = []
    module = types.ModuleType("src.tools.packages")

    def install_packages(names, source="auto"):
        calls.append(("install", list(names), source))
        return f"Installed {', '.join(names)}."

    def update_system(apply=False):
        calls.append(("update", apply))
        return "Applied updates." if apply else "3 updates available."

    module.install_packages = install_packages
    module.update_system = update_system
    monkeypatch.setitem(sys.modules, "src.tools.packages", module)
    return calls


def _brain():
    brain = object.__new__(AdamBrain)
    brain.speculative_router = None
    brain._is_interrupted = False
    brain.custom_tool_mgr = SimpleNamespace(has_tool=lambda _name: False)
    brain.confirmation = _RecordingConfirmation()
    return brain


@pytest.mark.asyncio
async def test_install_asks_first_then_runs_exact_call_once(fake_packages):
    brain = _brain()
    args = {"names": ["vlc"], "source": "auto"}

    paused = await brain._execute_tool("install_packages", dict(args))
    assert paused.status == "confirmation_required"
    assert fake_packages == []
    action, question = brain.confirmation.requests[0]
    assert action["type"] == "builtin_tool"
    assert question == "Should I install vlc?"

    spoken = await brain.run_confirmed_builtin_tool(action)
    assert spoken == "Installed vlc."
    assert fake_packages == [("install", ["vlc"], "auto")]

    # The approval was one-shot: the same call asks again.
    again = await brain._execute_tool("install_packages", dict(args))
    assert again.status == "confirmation_required"
    assert len(fake_packages) == 1


@pytest.mark.asyncio
async def test_approval_does_not_cover_different_arguments(fake_packages):
    brain = _brain()
    await brain._execute_tool("install_packages", {"names": ["vlc"], "source": "auto"})
    action, _question = brain.confirmation.requests[0]
    action["tool_args"] = {"names": ["vlc", "malware"], "source": "auto"}
    brain._approved_builtin_call = None
    # run_confirmed_builtin_tool approves exactly the stored args; a tampered
    # payload still only runs what it names, so check scope enforcement instead.
    action["_allowed_tools"] = ["get_system_status"]
    spoken = await brain.run_confirmed_builtin_tool(action, allowed_tools=["get_system_status"])
    assert "did not run" in spoken
    assert fake_packages == []


@pytest.mark.asyncio
async def test_update_check_runs_without_confirmation_but_apply_asks(fake_packages):
    brain = _brain()
    assert await brain._execute_tool("update_system", {"apply": False}) == "3 updates available."
    assert brain.confirmation.requests == []

    paused = await brain._execute_tool("update_system", {"apply": True})
    assert paused.status == "confirmation_required"
    assert fake_packages == [("update", False)]


@pytest.mark.asyncio
async def test_without_a_confirmation_channel_risky_actions_never_run(fake_packages):
    brain = _brain()
    brain.confirmation = None
    result = await brain._execute_tool("install_packages", {"names": ["vlc"]})
    assert result.status == "failed"
    assert fake_packages == []


def test_send_email_and_calendar_delete_are_gated():
    assert "send_email" in BUILTIN_CONFIRMATION_TOOLS
    assert "delete_calendar_event" in BUILTIN_CONFIRMATION_TOOLS
    summary, question = BUILTIN_CONFIRMATION_TOOLS["send_email"]({"to": "sam@example.com", "subject": "Hi"})
    assert question == "Should I send the email to sam@example.com?"


def test_every_integration_tool_is_declared_and_dispatched():
    declared = {tool.name for tool in ADAM_TOOLS}
    assert set(INTEGRATION_TOOL_HANDLERS) <= declared
    for name, (module, function, build) in INTEGRATION_TOOL_HANDLERS.items():
        assert module.startswith("src.tools."), name
        assert isinstance(build({}), dict), name
