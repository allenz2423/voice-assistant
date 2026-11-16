"""Regression: heard-capture transcript sidecars must survive an interrupted write.

`_log_heard_transcript` rewrote the whole JSON sidecar with a single
`write_text`, which truncates the target *before* any bytes land. A process
death in that window (systemd restart during a speech turn) leaves a 0-byte
file and every transcript already logged for that capture is lost — two
such 0-byte sidecars exist in the live heard-capture archive.
"""

from pathlib import Path

import numpy as np
import pytest

from src.main import AdamDaemon


class _StreamStub:
    sample_rate = 16000


def _assistant():
    assistant = AdamDaemon.__new__(AdamDaemon)
    assistant.stream = _StreamStub()
    return assistant


def _fake_write_text(self, data, encoding=None, errors=None):
    """Emulate a process killed after truncate but before the content lands."""
    self.write_bytes(b"")
    raise OSError("simulated crash during write")


def test_transcript_append_is_atomic_against_interrupted_write(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    assistant = _assistant()

    capture_id = AdamDaemon._save_heard_capture(assistant, np.zeros(8000, dtype=np.float32))
    assert capture_id
    AdamDaemon._log_heard_transcript(assistant, capture_id, "first stage", "transcribe")

    sidecar = tmp_path / "adam" / "heard-captures" / f"heard-{capture_id}.json"
    original = sidecar.read_text(encoding="utf-8")
    assert "first stage" in original

    monkeypatch.setattr(Path, "write_text", _fake_write_text)
    AdamDaemon._log_heard_transcript(assistant, capture_id, "second stage", "final")

    assert sidecar.read_text(encoding="utf-8") == original, (
        "interrupted rewrite destroyed previously logged transcripts"
    )


def test_transcripts_append_and_no_temp_files_remain(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    assistant = _assistant()

    capture_id = AdamDaemon._save_heard_capture(assistant, np.zeros(8000, dtype=np.float32))
    AdamDaemon._log_heard_transcript(assistant, capture_id, "one", "transcribe")
    AdamDaemon._log_heard_transcript(assistant, capture_id, "two", "final")

    capture_dir = tmp_path / "adam" / "heard-captures"
    sidecar = capture_dir / f"heard-{capture_id}.json"
    content = sidecar.read_text(encoding="utf-8")
    assert '"one"' in content and '"two"' in content
    assert not list(capture_dir.glob("*.tmp"))
    import json

    stages = [entry["stage"] for entry in json.loads(content)["transcripts"]]
    assert stages == ["transcribe", "final"]
