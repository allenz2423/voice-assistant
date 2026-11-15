import threading
from collections import deque

import numpy as np

from src.audio.stream import AudioStreamManager


def test_recent_audio_keeps_five_second_tail_and_can_exclude_current_chunk():
    stream = AudioStreamManager.__new__(AudioStreamManager)
    stream.sample_rate = 4
    stream._recent_audio_seconds = 2.0
    stream._recent_audio_chunks = deque()
    stream._recent_audio_samples = 0
    stream._recent_audio_lock = threading.Lock()

    stream._remember_recent_audio(np.array([0, 1, 2, 3], dtype=np.float32))
    stream._remember_recent_audio(np.array([4, 5, 6, 7], dtype=np.float32))
    stream._remember_recent_audio(np.array([8, 9], dtype=np.float32))

    np.testing.assert_array_equal(
        stream.get_recent_audio(duration_s=1.0, exclude_latest_samples=2),
        np.array([4, 5, 6, 7], dtype=np.float32),
    )


def test_record_utterance_returns_promptly_when_stream_stops():
    """After AudioStreamManager.stop(), capture must not spin to max_duration."""
    stream = AudioStreamManager.__new__(AudioStreamManager)
    import queue as queue_module
    import threading as _threading
    import time as _time

    stream.running = True
    stream.sample_rate = 16000
    stream.chunk_size = 512
    stream.quench_until = 0.0
    stream.ref_monitor = None
    stream.is_assistant_speaking = False
    stream.audio_queue = queue_module.Queue()
    stream.vad = type("V", (), {"reset": lambda self: None, "is_speech": lambda self, c, **kw: (False, 0.0)})()
    stream._recent_audio_seconds = 2.0
    stream._recent_audio_chunks = deque()
    stream._recent_audio_samples = 0
    stream._recent_audio_lock = _threading.Lock()
    stream._audio_tap = None
    stream.flush = lambda: None

    worker = threading.Thread(
        target=lambda: setattr(stream, "_capture_result", stream.record_utterance(max_duration=30.0)),
        daemon=True,
    )
    worker.start()
    _time.sleep(0.3)
    stream.running = False  # what AudioStreamManager.stop() does first
    worker.join(3.0)
    assert not worker.is_alive(), "record_utterance kept spinning after the stream stopped"
    assert stream._capture_result is not None
    assert len(stream._capture_result) == 0
