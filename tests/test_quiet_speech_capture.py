"""Reproduction for mid-word capture truncation on a quiet microphone.

Ground truth (the user's own heard-capture WAVs): speech at 0.001-0.007 RMS was
cut off mid-word because the capture's energy floor is anchored to *loudspeaker*
output (`ref_monitor.speaker_rms * 0.40`). Frames below the floor never reached
Silero, and the gate's `reset_states()` wiped the context that lets Silero score
quiet trailing syllables (0.87-0.99 in-stream versus 0.03-0.10 in isolation), so
the endpoint timer expired while the user was still speaking.
"""

import queue
import threading
from collections import deque

import numpy as np
import pytest

from src.audio import stream as stream_module
from src.audio.stream import AudioStreamManager
from src.audio.vad import SileroVAD


class _ContextualModel:
    """Deterministic stand-in for Silero: scored audio is only confidently
    speech once continuous context has accumulated, exactly like the real
    model's hidden state."""

    def __init__(self):
        self.context = 0
        self.inference_calls = 0
        self.reset_calls = 0

    def __call__(self, samples, _sample_rate):
        self.inference_calls += 1
        rms = float(np.sqrt(np.mean(np.asarray(samples, dtype=np.float32) ** 2)))
        if rms <= 0.001:
            self.context += 1
            return np.asarray([[0.05]], dtype=np.float32)
        # Quiet speech is only recognized as speech when context is preserved.
        prob = 0.95 if self.context >= 4 else 0.10
        self.context += 1
        return np.asarray([[prob]], dtype=np.float32)

    def reset_states(self):
        self.reset_calls += 1
        self.context = 0


def _vad(model=None):
    vad = SileroVAD.__new__(SileroVAD)
    vad.sample_rate = 16000
    vad.model = model or _ContextualModel()
    vad._quiet_context = deque(maxlen=8)
    return vad


def _chunk(rms):
    """32 ms chunk with a deterministic RMS (alternating sign, constant magnitude)."""
    return np.full(512, rms, dtype=np.float32) * np.where(np.arange(512) % 2, -1.0, 1.0)


class _LoudSpeakerMonitor:
    """Desktop audio reference that pins the dynamic energy floor at 0.008."""

    is_active = True
    speaker_rms = 0.02

    @staticmethod
    def is_speaker_echo(_audio, threshold=0.35):
        return False, 0.0


def _fake_clock(monkeypatch, stream, chunks):
    """Consume chunks at a fixed 32 ms pace so wall-clock timing is deterministic."""
    clock = {"t": 0.0}

    class _Clock:
        @staticmethod
        def time():
            return clock["t"]

        @staticmethod
        def sleep(seconds):
            clock["t"] += seconds

    monkeypatch.setattr(stream_module, "time", _Clock)

    pending = list(chunks)

    def fake_get_chunk(timeout=0.1):
        clock["t"] += 0.032
        if not pending:
            clock["t"] += max(0.0, timeout)
            return None
        return pending.pop(0)

    monkeypatch.setattr(stream, "get_chunk", fake_get_chunk)
    return stream


def _capture(monkeypatch, chunks, vad, silence_duration=0.3):
    stream = AudioStreamManager.__new__(AudioStreamManager)
    stream.running = True
    stream.sample_rate = 16000
    stream.chunk_size = 512
    stream.quench_until = 0.0
    stream.is_assistant_speaking = False
    stream.ref_monitor = _LoudSpeakerMonitor()
    stream.audio_queue = queue.Queue()
    stream._recent_audio_seconds = 5.0
    stream._recent_audio_chunks = deque()
    stream._recent_audio_samples = 0
    stream._recent_audio_lock = threading.Lock()
    stream._audio_tap = None
    stream.flush = lambda: None
    stream.vad = vad
    return _fake_clock(monkeypatch, stream, chunks).record_utterance(
        silence_duration=silence_duration,
        max_duration=60.0,
        idle_threshold=0.45,
        speaking_threshold=0.88,
    )


def test_quiet_speech_below_the_floor_does_not_end_the_capture(monkeypatch):
    """Loud desktop audio must not let a quiet speaker's sentence end the capture."""
    loud = [_chunk(0.010) for _ in range(8)]     # above the 0.008 floor
    quiet = [_chunk(0.0015) for _ in range(16)]  # below floor; model says speech
    silence = [_chunk(0.0002) for _ in range(40)]  # below floor; model says silence

    audio = _capture(monkeypatch, loud + quiet + silence, _vad())

    spoken = (len(loud) + len(quiet)) * 512
    assert len(audio) >= spoken, (
        "capture ended while the model still scored the quiet tail as speech: "
        f"kept {len(audio)} samples, expected at least {spoken}"
    )
    # The endpoint must still fire once the model agrees the sentence is over.
    assert len(audio) < spoken + len(silence) * 512, (
        "capture ignored the model's silence verdict and ran to max_duration"
    )


def test_energy_gate_keeps_model_context_across_quiet_frames():
    """The floor may skip inference, but it must not reset the stateful model."""
    model = _ContextualModel()
    vad = _vad(model)

    for index in range(6):
        expected = index >= 4  # model needs accumulated context before confident
        assert vad.is_speech(_chunk(0.010), threshold=0.45)[0] is expected
    context_after_loud_speech = model.context

    # Quiet syllables sit below the floor: withheld, not scored, and the model
    # must not be reset in the middle of a sentence.
    for _ in range(5):
        assert vad.is_speech(_chunk(0.0015), threshold=0.45, energy_floor=0.008)[0] is False
    assert model.reset_calls == 0
    assert model.context == context_after_loud_speech

    # Asking the model about the withheld frames scores them as speech *because*
    # the context survived; a reset would have scored them 0.10.
    assert vad.confirm_pending(0.45) is True
    assert vad.confirm_pending(0.45) is False  # nothing withheld any more


def test_quiet_silence_still_ends_the_capture(monkeypatch):
    """The model override must not keep capturing genuine silence open."""
    model = _ContextualModel()
    loud = [_chunk(0.010) for _ in range(8)]
    silence = [_chunk(0.0002) for _ in range(40)]

    audio = _capture(monkeypatch, loud + silence, _vad(model))

    assert len(audio) < (len(loud) + len(silence)) * 512, "genuine silence never ended capture"
    assert len(audio) >= len(loud) * 512


def _manager_with_recent(levels):
    stream = AudioStreamManager.__new__(AudioStreamManager)
    stream.sample_rate = 16000
    stream.chunk_size = 512
    stream.ref_monitor = _LoudSpeakerMonitor()
    stream._recent_audio_seconds = 5.0
    stream._recent_audio_chunks = deque(_chunk(rms) for rms in levels)
    stream._recent_audio_samples = sum(len(c) for c in stream._recent_audio_chunks)
    stream._recent_audio_lock = threading.Lock()
    return stream


def test_energy_floor_never_exceeds_the_microphones_own_speech_level():
    """A loud desktop must not raise the VAD floor above a quiet user's voice.

    Their mic speech sits at 0.004-0.006 RMS; a loudspeaker-anchored floor of
    0.008-0.022 gates every frame as silence and the capture ends at the
    endpoint timer mid-word (the 0.96-1.04 s wake-check fragments and the
    truncated 0.80 s/2.00 s commands in the heard-capture archive).
    """
    stream = _manager_with_recent(levels=[0.005] * 20)
    assert stream.ref_monitor.speaker_rms * 0.40 == 0.008
    floor = stream.speech_energy_floor()
    assert floor <= 0.005, f"floor {floor} exceeds the user's own speech RMS"


def test_energy_floor_still_tracks_loud_desktop_when_mic_is_quiet():
    """With no recent microphone speech the desktop-anchored floor still applies."""
    stream = _manager_with_recent(levels=[0.0002] * 20)
    assert stream.speech_energy_floor() == 0.008


@pytest.mark.parametrize(
    "model_name,field_name",
    [
        ("AudioConfig", "vad_silence_duration"),
        ("AudioConfig", "vad_command_silence_duration"),
        ("MeetingConfig", "silence_duration"),
    ],
)
def test_quiet_context_ring_covers_the_widest_endpoint_silence_window(model_name, field_name):
    """Every withheld frame inside the endpoint timer must be replayable.

    The semantic endpointer widens the capture's silence window to 1.75 s for
    dangling phrases ("close the..."), and either configured window can be the
    one `record_utterance` actually applies (`silence_duration =
    max(silence_duration, configured, new_silence)`; `main.py
    ._capture_silence_duration` feeds the base value into every standby,
    follow-up, and enrollment capture). The meeting segmenter builds its own
    SileroVAD (`meeting.py:_write_and_segment_audio_inner`) and applies
    `meeting.silence_duration` the same way, splitting on
    `silence_samples >= silence_duration * sample_rate` after a
    `confirm_pending` replay. The quiet-context ring must retain at least as
    much withheld audio as the widest schema cap of *every* silence window:
    otherwise the quiet trailing syllables that *started* the silence timer are
    evicted before `confirm_pending` asks the model about them, and the capture
    ends mid-sentence — the exact bug the ring exists to prevent.
    """
    from src.audio.endpoint import SemanticEndpointer
    from src.audio.vad import SileroVAD
    from src import config as config_module

    model_class = getattr(config_module, model_name)
    caps = [
        c.le for c in model_class.model_fields[field_name].metadata
        if getattr(c, "le", None) is not None
    ]
    assert caps, (
        f"{model_name}.{field_name} is schema-unbounded: any value flows into "
        "an endpoint timer sized on the quiet-context ring, so a configured "
        "window larger than the ring silently drops withheld frames before "
        "confirm_pending replays them and quiet speech is cut off mid-word"
    )
    config_cap = max(caps)
    widest_window = max(SemanticEndpointer.DEFAULT_INCOMPLETE_SILENCE, config_cap)
    assert widest_window > 0, "expected a configured maximum silence window"

    vad = SileroVAD(sample_rate=16000, chunk_samples=512)
    ring_seconds = vad._quiet_context.maxlen * 512 / 16000
    assert ring_seconds >= widest_window, (
        f"quiet-context ring holds {ring_seconds:.2f}s of withheld audio but the "
        f"endpoint silence window can reach {widest_window:.2f}s: frames older "
        "than the ring are dropped before confirm_pending replays them, so quiet "
        "trailing syllables are never scored and the capture ends mid-sentence."
    )


def test_long_silence_window_replays_every_withheld_frame(monkeypatch):
    """A 1.75 s endpoint window must replay the full quiet tail, not just its tail.

    Silero scores a sentence's quiet trailing syllable as speech (0.87-0.99)
    only if it reaches inference. With a 1.75 s window and a 1.47 s ring, the
    oldest withheld frames — the quiet syllable that *started* the silence
    timer — are evicted before `confirm_pending` asks the model anything, so
    the endpoint only ever sees its own silence and cuts the speaker off.
    """
    from src.audio.vad import SileroVAD

    class _RecordingModel(_ContextualModel):
        def __init__(self):
            super().__init__()
            self.scored_rms: list[float] = []

        def __call__(self, samples, sample_rate):
            self.scored_rms.append(float(np.sqrt(np.mean(np.asarray(samples, dtype=np.float32) ** 2))))
            return super().__call__(samples, sample_rate)

    model = _RecordingModel()
    vad = _vad(model)
    # Size the ring like production does, from the same constant and chunk size.
    vad._quiet_context = deque(
        maxlen=max(8, min(256, int(SileroVAD._QUIET_CONTEXT_SECONDS * 16000 / 512) + 1))
    )

    loud = [_chunk(0.010) for _ in range(8)]            # above the floor: speech
    quiet_tail = [_chunk(0.0015) for _ in range(6)]     # below floor; model: speech
    silence = [_chunk(0.0002) for _ in range(200)]      # below floor; model: silence

    stream = AudioStreamManager.__new__(AudioStreamManager)
    stream.running = True
    stream.sample_rate = 16000
    stream.chunk_size = 512
    stream.quench_until = 0.0
    stream.is_assistant_speaking = False
    stream.ref_monitor = _LoudSpeakerMonitor()
    stream.audio_queue = queue.Queue()
    stream._recent_audio_seconds = 5.0
    stream._recent_audio_chunks = deque()
    stream._recent_audio_samples = 0
    stream._recent_audio_lock = threading.Lock()
    stream._audio_tap = None
    stream.flush = lambda: None
    stream.vad = vad
    _fake_clock(monkeypatch, stream, loud + quiet_tail + silence)

    stream.record_utterance(
        silence_duration=1.75,  # SemanticEndpointer's INCOMPLETE window
        max_duration=60.0,
        idle_threshold=0.45,
        speaking_threshold=0.88,
    )

    scored_tail = sum(1 for rms in model.scored_rms if abs(rms - 0.0015) < 1e-9)
    assert scored_tail == len(quiet_tail), (
        f"the endpoint cut the capture after scoring {scored_tail}/{len(quiet_tail)} "
        "quiet trailing frames: frames older than the quiet-context ring were dropped "
        "before confirm_pending could ask the model about them"
    )
