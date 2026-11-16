"""Optional OmniParser screenshot region detection for computer control."""

from __future__ import annotations

import atexit
import io
import json
import os
import struct
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from src.tools.desktop_timing import log_duration, log_elapsed, timed_stage


class OmniParserScreenshotGrounder:
    """Runs the detector in its isolated optional runtime as a persistent resident process."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        device: str = "cuda",
        gpu_uuid: str = "",
        python_path: str = "~/.local/share/adam/omniparser-runtime/bin/python",
        model_path: str = "~/.local/share/adam/models/omniparser-yolov8n.pt",
        confidence_threshold: float = 0.05,
        max_regions: int = 60,
        timeout_seconds: float = 15.0,
        startup_timeout_seconds: float = 30.0,
        worker_path: str | Path | None = None,
        preload: bool = False,
    ) -> None:
        self.enabled = enabled
        self.device = device
        self.gpu_uuid = gpu_uuid.strip()
        self.python_path = Path(python_path).expanduser()
        self.model_path = Path(model_path).expanduser()
        self.confidence_threshold = confidence_threshold
        self.max_regions = max_regions
        self.timeout_seconds = timeout_seconds
        self.startup_timeout_seconds = startup_timeout_seconds
        self.worker_path = Path(worker_path) if worker_path else (
            Path(__file__).resolve().parents[2] / "tools" / "omniparser_infer.py"
        )
        self._process: subprocess.Popen | None = None
        self._lock = threading.RLock()
        atexit.register(self.close)
        if preload and self.enabled:
            self.load()

    def _read_bounded(
        self, proc: subprocess.Popen, read, *, limit: float, stage: str
    ) -> bytes:
        """Bound every worker pipe read.

        The grounder runs while the shared desktop action lock is held
        (``ComputerController._serialized``), so an unbounded pipe read against
        a wedged detector would park every desktop tool. Killing the worker
        closes its pipes, which releases the blocked reader thread."""
        outcome: list[bytes] = []

        def drain() -> None:
            try:
                outcome.append(bytes(read()))
            except Exception:
                outcome.append(b"")

        reader = threading.Thread(target=drain, daemon=True, name="adam-omniparser-reader")
        reader.start()
        reader.join(timeout=max(0.05, limit))
        if reader.is_alive():
            proc.kill()
            reader.join(timeout=0.5)  # kill closes the pipes; the drain exits on error
            raise RuntimeError(f"OmniParser worker {stage} timed out after {limit:.1f}s.")
        return outcome[0] if outcome else b""

    def _write_bounded(
        self, proc: subprocess.Popen, payload: bytes, *, limit: float, stage: str
    ) -> None:
        """Bound the request write too.

        The image payload exceeds the 64 KiB pipe buffer, so a wedged worker
        (stuck CUDA init, same case the read bound guards) makes an unbounded
        ``stdin.write`` park the caller forever while it holds the shared
        desktop action lock. Killing the worker closes the read end, which
        turns the blocked write into a BrokenPipeError and releases the thread."""
        outcome: list[Exception | None] = []

        def push() -> None:
            try:
                view = memoryview(payload)
                offset = 0
                while offset < len(view):
                    step = min(1 << 16, len(view) - offset)
                    proc.stdin.write(view[offset:offset + step])
                    proc.stdin.flush()
                    offset += step
            except Exception as exc:
                outcome.append(exc)

        writer = threading.Thread(target=push, daemon=True, name="adam-omniparser-writer")
        writer.start()
        writer.join(timeout=max(0.05, limit))
        if writer.is_alive():
            proc.kill()
            writer.join(timeout=0.5)  # kill closes the pipe; the write raises
            raise RuntimeError(f"OmniParser worker {stage} timed out after {limit:.1f}s.")
        if outcome:
            raise outcome[0]

    def _ensure_worker(self) -> subprocess.Popen:
        if self._process is not None and self._process.poll() is None:
            return self._process
        startup_started = time.perf_counter()
        self.close()
        if not self.python_path.is_file():
            raise RuntimeError(f"OmniParser runtime not installed at {self.python_path}.")
        if not self.model_path.is_file():
            raise RuntimeError(f"OmniParser detector weights not found at {self.model_path}.")
        env = os.environ.copy()
        if self.device == "cuda":
            if not self.gpu_uuid:
                raise RuntimeError("Set computer_vision.gpu_uuid to the NVIDIA GPU Adam may use.")
            env["CUDA_VISIBLE_DEVICES"] = self.gpu_uuid
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""

        proc = subprocess.Popen(
            [
                str(self.python_path), str(self.worker_path), str(self.model_path),
                self.device, str(self.confidence_threshold), "--server",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            raw = self._read_bounded(
                proc, proc.stdout.readline,
                limit=self.startup_timeout_seconds, stage="startup read",
            ) if proc.stdout else b""
            line = raw.decode("utf-8", errors="replace").strip()
            if line != "READY":
                err = self._read_bounded(
                    proc, proc.stderr.read,
                    limit=self.startup_timeout_seconds, stage="startup error read",
                ).decode("utf-8", errors="replace").strip() if proc.stderr else ""
                proc.kill()
                raise RuntimeError(err[-500:] or f"OmniParser worker failed to start (got {line!r}).")
        except Exception:
            log_duration("omniparser.worker_start", startup_started, status="error")
            proc.kill()
            raise
        self._process = proc
        log_duration("omniparser.worker_start", startup_started)
        print(f"[Vision] OmniParser resident worker ready on {self.device} ({self.gpu_uuid or 'CPU'}).", flush=True)
        return self._process

    def load(self) -> None:
        """Preload the resident OmniParser worker into memory/device."""
        if not self.enabled:
            return
        with self._lock:
            self._ensure_worker()

    def close(self) -> None:
        """Shut down the resident worker process."""
        with self._lock:
            if self._process is not None:
                proc = self._process
                self._process = None
                try:
                    if proc.poll() is None:
                        if proc.stdin:
                            # Bounded: a wedged worker that stopped draining
                            # stdin makes even this 4-byte marker write block
                            # forever, and close() holds self._lock, so every
                            # later desktop action would be parked behind it.
                            try:
                                self._write_bounded(
                                    proc, struct.pack(">I", 0),
                                    limit=1.0, stage="shutdown write",
                                )
                            except Exception:
                                pass
                        proc.terminate()
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                except Exception:
                    pass

    def _run(self, image: bytes) -> list[dict[str, Any]]:
        with self._lock:
            last_err = None
            for attempt in range(2):
                try:
                    proc = self._ensure_worker()
                    assert proc.stdin is not None and proc.stdout is not None
                    write_started = time.perf_counter()
                    self._write_bounded(
                        proc, struct.pack(">I", len(image)) + image,
                        limit=self.timeout_seconds, stage="request write",
                    )
                    log_duration("omniparser.request_write", write_started, image_bytes=len(image))

                    response_started = time.perf_counter()
                    raw = self._read_bounded(
                        proc, proc.stdout.readline,
                        limit=self.timeout_seconds, stage="response read",
                    )
                    line = raw.decode("utf-8", errors="replace").strip()
                    log_duration("omniparser.worker_response_wait", response_started)
                    if not line:
                        raise RuntimeError("OmniParser worker exited or returned empty response.")
                    result = json.loads(line)
                    if "error" in result:
                        raise RuntimeError(f"OmniParser inference failed: {result['error']}")
                    timings = result.get("timings_ms", {})
                    for stage in ("decode", "inference", "postprocess"):
                        elapsed_ms = timings.get(stage)
                        if isinstance(elapsed_ms, (int, float)):
                            log_elapsed(f"omniparser.worker.{stage}", elapsed_ms)
                    regions = result["regions"]
                    log_elapsed("omniparser.worker_roundtrip", (time.perf_counter() - write_started) * 1000,
                                region_count=len(regions))
                    return regions[: self.max_regions]
                except Exception as exc:
                    last_err = exc
                    self.close()
            raise RuntimeError(f"OmniParser resident worker error: {last_err}") from last_err

    def annotate(self, image: bytes) -> tuple[bytes, str]:
        """Return the screenshot overlaid with numbered boxes and pixel centers."""
        if not self.enabled:
            return image, ""
        with timed_stage("omniparser.annotate"):
            regions = self._run(image)
        if not regions:
            return image, "OmniParser found no candidate clickable regions."

        overlay_started = time.perf_counter()
        screenshot = Image.open(io.BytesIO(image)).convert("RGB")
        draw = ImageDraw.Draw(screenshot)
        lines = [
            f"OmniParser candidate regions ({len(regions)} shown; IDs match the red screenshot labels). "
            "Boxes have no text labels; use visible UI text to choose the right one:"
        ]
        for region_id, region in enumerate(regions, start=1):
            x1, y1, x2, y2 = region["box"]
            cx, cy = region.get("center") or [round((x1 + x2) / 2), round((y1 + y2) / 2)]
            score = region.get("score") or region.get("confidence", 0.0)
            label = f"{region_id}"
            draw.rectangle((x1, y1, x2, y2), outline=(255, 45, 35), width=2)
            text_box = draw.textbbox((x1, y1), label)
            draw.rectangle(text_box, fill=(255, 45, 35))
            draw.text((x1, y1), label, fill=(255, 255, 255))
            lines.append(
                f"#{region_id} center=({cx},{cy}) box=({x1:g},{y1:g},{x2:g},{y2:g}) "
                f"confidence={score:.2f}"
            )

        encoded = io.BytesIO()
        screenshot.save(encoded, format="PNG")
        log_duration("omniparser.overlay_encode", overlay_started, region_count=len(regions))
        return encoded.getvalue(), "\n".join(lines)
