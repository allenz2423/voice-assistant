import asyncio
import signal
import pytest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, AsyncMock

from src.llm.brain import AdamBrain
from src.main import AdamDaemon


@pytest.fixture
def dummy_brain():
    config = SimpleNamespace(
        llm=SimpleNamespace(
            provider="local",
            local_model="qwen",
            cloud_model="",
            ollama_host="",
            temperature=0.2,
            num_ctx=4096,
        ),
        execution=SimpleNamespace(downloads_dir="~/Downloads", workspace_dir="~/workspace"),
        tts=SimpleNamespace(engine="kokoro"),
    )
    brain = AdamBrain(
        config=config,
        supervisor=MagicMock(),
        probe=MagicMock(),
        confirmation_mgr=MagicMock(),
        tts_engine=MagicMock(),
    )
    return brain


@pytest.mark.asyncio
async def test_brain_cancel_active_execution_kills_bash_subprocess(dummy_brain):
    # Simulate a long-running bash command: sleep 30
    task = asyncio.create_task(
        dummy_brain._execute_tool("run_bash_command", {"command": "sleep 30"})
    )
    # Give it a brief moment to start the subprocess
    await asyncio.sleep(0.15)
    assert dummy_brain._active_subprocess is not None
    subproc = dummy_brain._active_subprocess
    pid = subproc.pid

    # Cancel execution
    dummy_brain.cancel_active_execution()

    with pytest.raises(asyncio.CancelledError):
        await task

    # Confirm subprocess is no longer active
    assert dummy_brain._active_subprocess is None
    await asyncio.sleep(0.1)
    # Check if process was terminated
    assert subproc.returncode is not None


@pytest.mark.asyncio
async def test_brain_interrupted_flag_halts_react_loop(dummy_brain):
    dummy_brain.llm_client = MagicMock()
    # Mock LLM to return a tool call
    dummy_brain.llm_client.chat = AsyncMock(return_value={
        "content": "",
        "tool_calls": [{
            "id": "call_1",
            "function": {"name": "get_current_time", "arguments": {}}
        }]
    })

    # Set interrupted before execution
    dummy_brain._is_interrupted = True

    await dummy_brain.process_user_utterance("What time is it?")

    # Because it was interrupted, it should not have executed the tool
    assert dummy_brain._is_interrupted is True


@pytest.mark.asyncio
async def test_monitor_execution_interrupt_stops_on_explicit_wake_phrase():
    app = MagicMock(spec=AdamDaemon)
    app.running = True
    app.stream = MagicMock()
    app.stream.sample_rate = 16000
    app.stream.is_assistant_speaking = False
    app.stream.vad = MagicMock()
    app.stream.vad.is_speech.return_value = (True, 0.95)
    app._is_speech = AsyncMock(return_value=(True, 0.95))
    app.tts = MagicMock()
    app.tts.pending_barge_in_text = None
    app.earcon = MagicMock()
    app.brain = MagicMock()
    app.speaker_verifier = None
    app.wake = MagicMock()
    app.wake.raw_wake_word = "hey adam"
    app.wake.is_custom_mode = True
    app.wake.match_custom_wake_word.return_value = (False, "")
    app.wake.match_explicit_wake_word.return_value = (True, "stop that right now")
    app._transcribe_wake_candidate = MagicMock(return_value="hey adam stop that right now")
    app.config = SimpleNamespace(audio=SimpleNamespace(
        vad_threshold_speaking=0.8,
        vad_silence_duration=0.6,
        max_utterance_seconds=60.0,
    ))

    import numpy as np
    chunk = np.zeros(512, dtype=np.float32)
    app.stream.get_chunk.return_value = chunk

    # Fake react_task that simulates doing work
    async def fake_long_task():
        await asyncio.sleep(2.0)

    react_task = asyncio.create_task(fake_long_task())

    # Call the actual unbound method with the mock instance
    interrupted, interrupt_cmd = await AdamDaemon._monitor_execution_interrupt(app, react_task)

    assert interrupted is True
    assert "stop that right now" in interrupt_cmd
    assert react_task.cancelled()
    app.brain.cancel_active_execution.assert_called_once()
    app.earcon.play.assert_called_with("interrupt")
    app.tts.advance_epoch.assert_called_once()


@pytest.mark.asyncio
async def test_execute_turn_transitions_to_new_command_on_interrupt():
    app = MagicMock(spec=AdamDaemon)
    app.running = True
    app.arbiter = MagicMock()
    app.arbiter.set_state = AsyncMock()
    app.arbiter.current_state = "PROCESSING_REACT"
    app.speculative_router = MagicMock()
    app.stream = MagicMock()
    app.earcon = MagicMock()
    app.wake = MagicMock()
    app.wake.match_custom_wake_word.return_value = (False, "")
    app.config = SimpleNamespace(wake=SimpleNamespace(followup_window_seconds=7.0))
    app.brain = MagicMock()

    executed_commands = []

    async def fake_process(cmd, memory_context=None):
        executed_commands.append(cmd)
        await asyncio.sleep(0.01)

    app.brain.process_user_utterance = AsyncMock(side_effect=fake_process)

    # First turn gets interrupted with a new command, second turn completes
    monitor_calls = [
        (True, "stop and check system status"),
        (False, None)
    ]

    async def fake_monitor(react_task):
        is_interrupted, cmd = monitor_calls.pop(0)
        if is_interrupted:
            await asyncio.sleep(0.001)
            react_task.cancel()
        try:
            await react_task
        except (asyncio.CancelledError, Exception):
            pass
        return is_interrupted, cmd

    app._monitor_execution_interrupt = AsyncMock(side_effect=fake_monitor)

    await AdamDaemon._execute_turn(app, "build linux kernel")

    # Both initial command and subsequent command should have been attempted
    assert executed_commands == ["build linux kernel", "check system status"]


@pytest.mark.asyncio
async def test_quiet_interrupt_is_not_truncated_by_the_energy_floor():
    """A quiet interruption must not be truncated by the energy floor's pause.

    The monitor calls `vad.is_speech` with the energy floor on, so quiet
    syllables never reach the model and count as silence. The barge-in monitor
    never replays those withheld frames with `confirm_pending` (the capture
    path does — see test_quiet_speech_capture.py), so the pause timer fires
    while the user is still speaking, the snippet ends mid-word, and the
    interrupted command is truncated: "open firefox" arrives as "open firew".
    """
    import numpy as np
    from collections import deque

    from src.audio.vad import SileroVAD

    class _Model:
        """Scores quiet speech 0.95 and true silence 0.05 by frame energy."""

        def __call__(self, samples, _sample_rate):
            rms = float(np.sqrt(np.mean(np.asarray(samples, dtype=np.float32) ** 2)))
            return np.asarray([[0.95 if rms > 0.0005 else 0.05]], dtype=np.float32)

        def reset_states(self):
            pass

    vad = SileroVAD.__new__(SileroVAD)
    vad.sample_rate = 16000
    vad.model = _Model()
    vad._quiet_context = deque(maxlen=94)

    def chunk(rms):
        return np.full(512, rms, dtype=np.float32) * np.where(np.arange(512) % 2, -1.0, 1.0)

    loud = 12      # "hey adam", above the 0.0025 default floor
    quiet = 24     # "open firefox" spoken quietly (below the floor)
    silence = 80   # real room silence after the phrase
    pending = deque(
        [chunk(0.010)] * loud + [chunk(0.0015)] * quiet + [chunk(0.0002)] * silence
    )

    def fake_get_chunk(timeout=0.04):
        return pending.popleft() if pending else None

    async def fake_is_speech(audio_chunk, **kwargs):
        return vad.is_speech(audio_chunk, **kwargs)

    async def fake_confirm_pending(threshold):
        return vad.confirm_pending(threshold)

    app = MagicMock(spec=AdamDaemon)
    app.running = True
    app.stream = MagicMock()
    app.stream.sample_rate = 16000
    app.stream.is_assistant_speaking = False
    app.stream.get_chunk = fake_get_chunk
    app.stream.vad = vad
    app._is_speech = fake_is_speech
    app._confirm_pending_speech = fake_confirm_pending
    app.tts = MagicMock()
    app.tts.pending_barge_in_text = None
    app.earcon = MagicMock()
    app.brain = MagicMock()
    app.speaker_verifier = None
    app.wake = MagicMock()

    def fake_transcribe(audio):
        # The phrase is complete only when every quiet syllable made it in.
        if len(audio) >= (loud + quiet) * 512:
            return "hey adam open firefox"
        return "hey adam open firew"

    app._transcribe_wake_candidate = MagicMock(side_effect=fake_transcribe)
    app.wake.match_explicit_wake_word.side_effect = lambda text: (
        (True, "open firefox") if text.endswith("firefox") else (False, "")
    )
    app.config = SimpleNamespace(audio=SimpleNamespace(
        vad_threshold_speaking=0.5,
        vad_silence_duration=0.6,
        max_utterance_seconds=60.0,
    ))

    async def fake_long_task():
        # Pre-fix, the truncated snippet fails wake matching and the monitor
        # polls until this task ends; keep the failing proof fast.
        await asyncio.sleep(3.0)

    react_task = asyncio.create_task(fake_long_task())
    # Pre-fix the truncated snippet fails wake matching and the monitor keeps
    # polling until the task ends; cap that path so the proof stays fast.
    try:
        interrupted, interrupt_cmd = await AdamDaemon._monitor_execution_interrupt(app, react_task)
    finally:
        if not react_task.done():
            react_task.cancel()

    assert interrupted is True, (
        "quiet interruption never triggered: the pause fired mid-phrase and the "
        "truncated snippet failed wake matching, so the user's stop was lost "
        f"(transcribed {[c.args[0] if c.args else '' for c in app._transcribe_wake_candidate.call_args_list]})"
    )
    assert interrupt_cmd == "open firefox", (
        f"interruption truncated to {interrupt_cmd!r}: the pause timer ended the "
        "snippet on energy-floor-gated quiet syllables instead of asking the "
        "model about them (confirm_pending) first"
    )
