"""Ambient desktop context is cached instead of observed on every turn."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import src.llm.brain as brain_module
from src.llm.brain import AdamBrain


def _brain(max_age: float = 20.0):
    brain = object.__new__(AdamBrain)
    brain.config = SimpleNamespace(
        computer_context=SimpleNamespace(desktop_context_max_age_seconds=max_age)
    )
    brain.linux_mcp_client = SimpleNamespace(connected=False)
    return brain


@pytest.fixture
def fetch_counter(monkeypatch):
    calls = []

    def fake_context():
        calls.append(1)
        return f"Focused window: Editor (observation {len(calls)})"

    monkeypatch.setattr(brain_module, "get_open_windows_prompt_context", fake_context)
    return calls


@pytest.mark.asyncio
async def test_fresh_summary_is_reused_across_turns(fetch_counter):
    brain = _brain()
    first = await brain._get_ambient_desktop_state()
    second = await brain._get_ambient_desktop_state()
    assert first == second == "Focused window: Editor (observation 1)"
    assert len(fetch_counter) == 1


@pytest.mark.asyncio
async def test_desktop_action_invalidates_summary(fetch_counter):
    brain = _brain()
    await brain._get_ambient_desktop_state()

    async def fake_impl(name, args):
        return "ok"

    brain._execute_tool_impl = fake_impl
    await brain._execute_tool("focus_window", {"target": "Browser"})

    refreshed = await brain._get_ambient_desktop_state()
    assert refreshed == "Focused window: Editor (observation 2)"


@pytest.mark.asyncio
async def test_read_only_tool_keeps_summary(fetch_counter):
    brain = _brain()
    await brain._get_ambient_desktop_state()

    async def fake_impl(name, args):
        return "ok"

    brain._execute_tool_impl = fake_impl
    await brain._execute_tool("get_system_status", {})
    await brain._get_ambient_desktop_state()
    assert len(fetch_counter) == 1


@pytest.mark.asyncio
async def test_stale_summary_is_served_while_refreshing(fetch_counter):
    brain = _brain(max_age=10.0)
    await brain._get_ambient_desktop_state()
    timestamp, text = brain._desktop_context_cache
    brain._desktop_context_cache = (timestamp - 15.0, text)

    served = await brain._get_ambient_desktop_state()
    assert served == "Focused window: Editor (observation 1)"
    await brain._desktop_context_refresh_task
    assert brain._desktop_context_cache[1] == "Focused window: Editor (observation 2)"


@pytest.mark.asyncio
async def test_zero_max_age_observes_every_turn(fetch_counter):
    brain = _brain(max_age=0.0)
    await brain._get_ambient_desktop_state()
    await brain._get_ambient_desktop_state()
    assert len(fetch_counter) == 2


@pytest.mark.asyncio
async def test_failed_observation_is_not_cached(monkeypatch):
    def broken():
        raise RuntimeError("compositor unavailable")

    monkeypatch.setattr(brain_module, "get_open_windows_prompt_context", broken)
    brain = _brain()
    state = await brain._get_ambient_desktop_state()
    assert state.startswith("Unavailable:")
    assert getattr(brain, "_desktop_context_cache", None) is None



class _RecordingModel:
    provider = "custom"

    def __init__(self):
        self.prompts: list[str] = []

    async def chat(self, messages, tools=None, **_kwargs):
        self.prompts.append("\n".join(
            str(message.get("content", "")) for message in messages if message.get("role") == "user"
        ))
        return {"content": "Okay.", "tool_calls": []}

    def format_tool_response(self, tool_call_id, tool_name, result):
        return {"role": "tool", "tool_call_id": tool_call_id, "name": tool_name, "content": result}


class _SilentTTS:
    pending_barge_in_text = None

    async def speak_async(self, _text):
        return None


def _real_brain(memory=None):
    config = SimpleNamespace(llm=SimpleNamespace(
        provider="custom", local_model="m", cloud_model="m",
        ollama_host="http://127.0.0.1:11434", api_base="https://example.invalid/v1",
        api_key="", temperature=0, num_ctx=8192, max_tool_rounds=4,
    ))
    brain = AdamBrain(config, None, None, None, _SilentTTS(), memory_mgr=memory)
    brain.llm_client = _RecordingModel()
    brain.skill_manager.get_matched_skill_context = lambda _query: None
    return brain


@pytest.mark.asyncio
@pytest.mark.parametrize("utterance", ["Tell me a joke.", "Thanks, that's all."])
async def test_unrelated_chat_omits_desktop_state_even_with_warm_cache(fetch_counter, utterance):
    brain = _real_brain()
    brain._desktop_context_cache = (brain_module.time.monotonic(), "Focused window: Secret Doc")
    await brain.process_user_utterance(utterance)
    prompt = brain.llm_client.prompts[-1]
    assert "[Current Desktop Context]" not in prompt
    assert "Secret Doc" not in prompt
    assert fetch_counter == []


@pytest.mark.asyncio
async def test_memory_recall_omits_desktop_state_even_with_warm_cache(fetch_counter):
    memory = SimpleNamespace(retrieve_context=lambda _query: "Favorite food: rigatoni.")
    brain = _real_brain(memory)
    brain._desktop_context_cache = (brain_module.time.monotonic(), "Focused window: Secret Doc")
    await brain.process_user_utterance("What's my favorite food?")
    prompt = brain.llm_client.prompts[-1]
    assert "rigatoni" in prompt
    assert "[Current Desktop Context]" not in prompt
    assert "Secret Doc" not in prompt
    assert fetch_counter == []


@pytest.mark.asyncio
async def test_desktop_request_keeps_desktop_state(fetch_counter):
    brain = _real_brain()
    await brain.process_user_utterance("Which window is focused right now?")
    prompt = brain.llm_client.prompts[0]
    assert "[Current Desktop Context]" in prompt
    assert "Focused window: Editor (observation 1)" in prompt
    assert len(fetch_counter) == 1

    # A second desktop turn inside the max age reuses the snapshot.
    await brain.process_user_utterance("And which workspace am I on?")
    assert "Focused window: Editor (observation 1)" in brain.llm_client.prompts[-1]
    assert len(fetch_counter) == 1
