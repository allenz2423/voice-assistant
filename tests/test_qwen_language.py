import threading
from types import SimpleNamespace

import numpy as np

from src.stt.transcriber import Qwen3Transcriber


def test_qwen_ignores_unsupported_language_hint_and_uses_auto_detection():
    calls = []

    class Session:
        def run(self, audio, *, language=None):
            calls.append((audio, language))
            return SimpleNamespace(text="Hello there.")

    class Model:
        def __init__(self):
            self.session_count = 0

        def session(self):
            self.session_count += 1
            return Session()

    transcriber = Qwen3Transcriber.__new__(Qwen3Transcriber)
    transcriber.model = Model()
    transcriber._session_lock = threading.Lock()
    transcriber._session = None
    transcriber.language = "English"

    audio = np.ones(1600, dtype=np.float32)
    assert transcriber.transcribe(audio) == "Hello there."
    assert calls == [(audio, None)]
    assert transcriber.model.session_count == 1


def test_qwen_can_use_automatic_language_detection():
    calls = []

    class Session:
        def run(self, _audio, *, language=None):
            calls.append(language)
            return SimpleNamespace(text="Transcript")

    class Model:
        def __init__(self):
            self.session_count = 0

        def session(self):
            self.session_count += 1
            return Session()

    transcriber = Qwen3Transcriber.__new__(Qwen3Transcriber)
    transcriber.model = Model()
    transcriber._session_lock = threading.Lock()
    transcriber._session = None
    transcriber.language = ""

    assert transcriber.transcribe(np.ones(1600, dtype=np.float32)) == "Transcript"
    assert calls == [None]
    assert transcriber.model.session_count == 1


def test_qwen_reuses_the_session_between_successful_transcriptions():
    class Session:
        def run(self, _audio):
            return SimpleNamespace(text="same session")

    class Model:
        def __init__(self):
            self.session_count = 0

        def session(self):
            self.session_count += 1
            return Session()

    transcriber = Qwen3Transcriber.__new__(Qwen3Transcriber)
    transcriber.model = Model()
    transcriber._session_lock = threading.Lock()
    transcriber._session = None

    audio = np.ones(1600, dtype=np.float32)
    assert transcriber.transcribe(audio) == "same session"
    assert transcriber.transcribe(audio) == "same session"
    assert transcriber.model.session_count == 1


def test_qwen_retries_truncated_output_in_overlapping_chunks():
    class OutputTruncated(RuntimeError):
        pass

    class Session:
        def __init__(self, model):
            self.model = model
            self.closed = False

        def run(self, audio):
            self.model.calls.append(len(audio))
            if len(audio) > int(Qwen3Transcriber.FALLBACK_CHUNK_SECONDS * 16000):
                error = OutputTruncated("generation limit")
                error.partial_result = SimpleNamespace(text="untrustworthy partial text")
                raise error
            if len(self.model.calls) == 2:
                return SimpleNamespace(text="turn on the living room")
            return SimpleNamespace(text="room lights please")

        def close(self):
            self.closed = True

    class Model:
        def __init__(self):
            self.calls = []
            self.sessions = []

        def session(self):
            session = Session(self)
            self.sessions.append(session)
            return session

    transcriber = Qwen3Transcriber.__new__(Qwen3Transcriber)
    transcriber.model = Model()
    transcriber._session_lock = threading.Lock()
    transcriber._session = None
    transcriber._output_truncated_error = OutputTruncated

    transcript = transcriber.transcribe(np.ones(7 * 16000, dtype=np.float32))

    assert transcript == "turn on the living room lights please"
    assert len(transcriber.model.calls) == 3
    assert len(transcriber.model.sessions) == 2
    assert transcriber.model.sessions[0].closed
