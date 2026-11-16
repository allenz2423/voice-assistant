from types import SimpleNamespace
from collections import deque
import threading

import numpy as np

from src.audio.stream import AudioStreamManager
from src.config import AudioConfig
from src.main import AdamDaemon


def test_command_endpoint_override_does_not_shorten_wake_capture():
    daemon = AdamDaemon.__new__(AdamDaemon)
    daemon.config = SimpleNamespace(audio=AudioConfig(
        vad_silence_duration=0.8,
        vad_command_silence_duration=0.6,
    ))

    assert daemon._capture_silence_duration(command=False) == 0.8
    assert daemon._capture_silence_duration(command=True) == 0.6


def test_command_endpoint_without_override_preserves_existing_duration():
    daemon = AdamDaemon.__new__(AdamDaemon)
    daemon.config = SimpleNamespace(audio=AudioConfig(vad_silence_duration=0.8))

    assert daemon._capture_silence_duration(command=True) == 0.8


def test_audio_capture_finishes_two_80ms_chunks_earlier_at_600ms(monkeypatch):
    def capture(silence_duration):
        stream = AudioStreamManager.__new__(AudioStreamManager)
        stream.running = True
        stream.quench_until = 0.0
        stream.sample_rate = 16000
        stream.chunk_size = 1280
        stream.is_assistant_speaking = False
        stream.ref_monitor = None
        stream._recent_audio_chunks = deque()
        stream._recent_audio_samples = 0
        stream._recent_audio_lock = threading.Lock()
        stream.flush = lambda: None

        voiced = np.ones(stream.chunk_size, dtype=np.float32)
        quiet = np.zeros(stream.chunk_size, dtype=np.float32)
        chunks = iter([voiced, *([quiet] * 32)])
        stream.get_chunk = lambda timeout: next(chunks, None)
        stream.vad = SimpleNamespace(
            reset=lambda: None,
            is_speech=lambda audio, **_kwargs: (bool(np.max(np.abs(audio))), 0.95),
            confirm_pending=lambda threshold=0.25: False,
        )

        now = [0.0]

        def fake_time():
            now[0] += 0.04
            return now[0]

        monkeypatch.setattr("src.audio.stream.time.time", fake_time)
        monkeypatch.setattr("src.audio.stream.emit_event", lambda *_args, **_kwargs: None)
        return stream.record_utterance(silence_duration=silence_duration, max_duration=5.0)

    command_audio = capture(0.6)
    wake_audio = capture(0.8)

    assert len(wake_audio) - len(command_audio) == 2 * 1280
