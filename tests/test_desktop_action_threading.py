"""Concurrency guarantees for desktop helpers that now run in worker threads."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

import src.llm.brain as brain_module
import src.tools.desktop as desktop_module
from src.llm.brain import AdamBrain


class OverlapRecorder:
    """Fake desktop helpers that record whether two ever ran at once."""

    def __init__(self, duration: float = 0.15):
        self.duration = duration
        self.active = 0
        self.max_active = 0
        self.order: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def helper(self, label: str):
        def run(*_args, **_kwargs):
            with self._lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                self.order.append(("start", label))
            time.sleep(self.duration)
            with self._lock:
                self.active -= 1
                self.order.append(("end", label))
            return f"{label} done"
        return run


def _brain() -> AdamBrain:
    brain = object.__new__(AdamBrain)
    brain.speculative_router = None
    brain.custom_tool_mgr = SimpleNamespace(has_tool=lambda _name: False)
    brain._is_interrupted = False
    return brain


@pytest.mark.asyncio
async def test_interrupted_desktop_action_does_not_overlap_the_next_one(monkeypatch):
    recorder = OverlapRecorder()
    monkeypatch.setattr(brain_module, "close_application", recorder.helper("close"))
    monkeypatch.setattr(brain_module, "workspace_control", recorder.helper("workspace"))
    brain = _brain()

    first = asyncio.create_task(brain._execute_tool("close_application", {"app_name": "Editor"}))
    await asyncio.sleep(0.03)  # The helper thread is now running.
    first.cancel()  # A barge-in cancels the await, but cannot stop the thread.
    with pytest.raises(asyncio.CancelledError):
        await first

    result = await brain._execute_tool("workspace_control", {"action": "switch", "workspace": "2"})

    assert result == "workspace done"
    assert recorder.max_active == 1
    assert recorder.order == [
        ("start", "close"), ("end", "close"), ("start", "workspace"), ("end", "workspace"),
    ]


@pytest.mark.asyncio
async def test_desktop_action_keeps_event_loop_responsive(monkeypatch):
    recorder = OverlapRecorder(duration=0.2)
    monkeypatch.setattr(brain_module, "focus_window", recorder.helper("focus"))
    brain = _brain()

    ticks = 0

    async def heartbeat():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    beat = asyncio.create_task(heartbeat())
    try:
        await brain._execute_tool("focus_window", {"target": "Browser", "screenshot": False})
    finally:
        beat.cancel()
    # Before the move to threads the loop was frozen for the whole call (0 ticks).
    assert ticks >= 5


@pytest.mark.asyncio
async def test_read_only_helpers_are_not_serialized_behind_actions(monkeypatch):
    recorder = OverlapRecorder(duration=0.2)
    monkeypatch.setattr(brain_module, "close_application", recorder.helper("close"))
    listed = threading.Event()
    monkeypatch.setattr(brain_module, "list_windows", lambda: listed.set() or "Editor")
    brain = _brain()

    action = asyncio.create_task(brain._execute_tool("close_application", {"app_name": "Editor"}))
    await asyncio.sleep(0.03)
    started = time.perf_counter()
    assert await brain._execute_tool("list_windows", {}) == "Editor"
    assert time.perf_counter() - started < 0.15, "a read must not wait for the action lock"
    await action


def test_gui_environment_discovery_is_serialized_across_threads(monkeypatch):
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/nonexistent-adam-test-runtime")

    state = {"active": 0, "max": 0}
    guard = threading.Lock()

    def fake_run(*_args, **_kwargs):
        with guard:
            state["active"] += 1
            state["max"] = max(state["max"], state["active"])
        time.sleep(0.05)
        with guard:
            state["active"] -= 1
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(desktop_module.subprocess, "run", fake_run)
    threads = [threading.Thread(target=desktop_module.ensure_gui_environment) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert state["max"] == 1


def test_controller_input_shares_the_desktop_action_lock():
    from src.tools.computer_control import DESKTOP_ACTION_LOCK, ComputerController

    assert brain_module._DESKTOP_ACTION_LOCK is DESKTOP_ACTION_LOCK

    # A helper thread holding the lock blocks controller input until it finishes.
    order: list[str] = []
    holding = threading.Event()

    def helper():
        with DESKTOP_ACTION_LOCK:
            holding.set()
            time.sleep(0.1)
            order.append("helper-end")

    def controller_input():
        holding.wait()
        with DESKTOP_ACTION_LOCK:
            order.append("controller-start")

    threads = [threading.Thread(target=helper), threading.Thread(target=controller_input)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert order == ["helper-end", "controller-start"]


@pytest.mark.asyncio
async def test_cancelled_desktop_task_stops_its_worker_thread(monkeypatch):
    """`desktop_task` runs many actions; cancelling the await must stop the thread."""
    region = SimpleNamespace(ref="O1", text="Open panel")

    class Agent:
        # Bounded so a missing cancellation channel still lets the thread exit.
        limit = 300

        def __init__(self):
            self.cancel_event = None
            self.started = threading.Event()
            self.actions = 0

        def run(self, goal, text_to_enter="", max_steps=None, cancel_event=None):
            self.cancel_event = cancel_event
            self.started.set()
            while self.actions < self.limit and (cancel_event is None or not cancel_event.is_set()):
                self.actions += 1
                time.sleep(0.01)
            return f"stopped after {self.actions} actions"

    agent = Agent()
    brain = _brain()
    brain.desktop_computer_agent = agent
    brain._pending_screenshot = None

    task = asyncio.create_task(brain._execute_tool("desktop_task", {"goal": "Open the panel"}))
    await asyncio.to_thread(agent.started.wait)  # Worker thread is inside the loop.
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline and not (agent.cancel_event and agent.cancel_event.is_set()):
        await asyncio.sleep(0.01)
    assert agent.cancel_event is not None, "brain passed no cancellation channel to desktop_task"
    assert agent.cancel_event.is_set(), "cancelling the await left the desktop_task thread running"
    actions_after_cancel = agent.actions
    time.sleep(0.05)
    assert agent.actions - actions_after_cancel <= 1, "worker kept dispatching after cancellation"
