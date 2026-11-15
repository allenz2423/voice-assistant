"""Small, privacy-conscious JSONL event sink for latency diagnostics.

The sink is disabled unless explicitly enabled in application config. Event
attributes must be operational metadata; transcript and request payloads are
never valid attributes.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
from contextlib import contextmanager
import json
import math
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable


_trace_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "adam_telemetry_trace_id", default=None
)
_speech_role: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "adam_telemetry_speech_role", default=None
)
_SPEECH_ROLES = frozenset({"acknowledgment", "progress", "final"})
_writer_lock = threading.Lock()
_writer: "EventWriter | None" = None
_event_listeners: set[Callable[[dict[str, Any]], None]] = set()


def subscribe_events(listener: Callable[[dict[str, Any]], None]) -> Callable[[], None]:
    """Subscribe to operational metadata in memory, independently of disk logging."""
    with _writer_lock:
        _event_listeners.add(listener)

    def unsubscribe():
        with _writer_lock:
            _event_listeners.discard(listener)

    return unsubscribe

_SENSITIVE_KEY_PARTS = (
    "transcript", "prompt", "text", "audio", "image", "argument", "result",
    "content", "secret", "api_key", "credential", "authorization",
)
_USAGE_KEYS = {
    "input_tokens", "output_tokens", "total_tokens", "cached_input_tokens",
    "cache_write_tokens", "cost", "cost_usd", "credit_cost", "credits",
    "provider_reported_cost", "reasoning_tokens", "currency",
}


def get_trace_id() -> str | None:
    """Return the correlation ID active in this async context, if any."""
    return _trace_id.get()


def new_span_id() -> str:
    """Create an opaque span ID for matching start and completion events."""
    return str(uuid.uuid4())


def set_trace_id(trace_id: str | None):
    """Set the active trace ID; retain the token and pass it to reset_trace_id."""
    return _trace_id.set(trace_id)


def reset_trace_id(token) -> None:
    """Restore the trace context that was active before ``set_trace_id``."""
    _trace_id.reset(token)


@contextmanager
def speech_role_scope(role: str):
    """Mark TTS playback purpose without retaining the speech content."""
    if not isinstance(role, str) or role not in _SPEECH_ROLES:
        raise ValueError(f"unsupported speech role: {role!r}")
    token = _speech_role.set(role)
    try:
        yield
    finally:
        _speech_role.reset(token)


def get_speech_role() -> str | None:
    """Return the purpose label active for playback in this async context."""
    return _speech_role.get()


def _safe_attributes(attributes: dict[str, Any] | None) -> dict[str, Any]:
    if not attributes:
        return {}

    safe: dict[str, Any] = {}
    for raw_key, value in attributes.items():
        key = str(raw_key)[:64]
        key_lower = key.lower()
        if key_lower == "usage" and isinstance(value, dict):
            usage = {}
            for usage_key, usage_value in value.items():
                normalized = str(usage_key)[:64].lower()
                if (
                    normalized in _USAGE_KEYS
                    and (
                        (isinstance(usage_value, (int, float))
                         and not isinstance(usage_value, bool)
                         and (not isinstance(usage_value, float) or math.isfinite(usage_value)))
                        or (normalized == "currency" and isinstance(usage_value, str)
                            and len(usage_value) <= 24 and usage_value.isascii())
                    )
                ):
                    usage[normalized] = usage_value
            if usage:
                safe["usage"] = usage
            continue
        if any(part in key_lower for part in _SENSITIVE_KEY_PARTS) or "token" in key_lower:
            continue
        if isinstance(value, float) and not math.isfinite(value):
            continue
        if isinstance(value, bool) or value is None or isinstance(value, (int, float)):
            safe[key] = value
        elif isinstance(value, str):
            safe[key] = value[:160]
    return safe


class EventWriter:
    """Append schema-versioned event rows to a local JSONL file.

    From inside an asyncio loop the file write is handed to the loop's default
    executor (joined when ``asyncio.run`` exits), so a slow or wedged telemetry
    mount — NFS hard mount, dead FUSE, pulled USB — cannot freeze the event
    loop or the audio pipeline. In-flight writes are capped; overflow events
    are dropped and counted. Off-loop callers (capture worker, CLI tools) keep
    the synchronous read-after-emit behaviour.
    """

    def __init__(
        self,
        enabled: bool = False,
        path: str = "~/.local/state/adam/telemetry/events.jsonl",
        max_bytes: int = 5_000_000,
        max_files: int = 5,
    ):
        self.enabled = bool(enabled)
        self.path = Path(os.path.expandvars(os.path.expanduser(str(path))))
        self.max_bytes = max(0, int(max_bytes))
        self.max_files = max(1, int(max_files))
        # _lock serializes file writes (held across I/O, executor threads only);
        # _state_lock guards bookkeeping and is never held during I/O, so the
        # event-loop path only ever takes the short lock.
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._queue: list[bytes] = []
        self._queued_since = 0.0
        self._drain_future: concurrent.futures.Future | None = None
        self.dropped_events = 0
        self._dropped_reported = False
        self._failure_reported = False
        self._last_failure_report_monotonic = 0.0

    _MAX_QUEUED_WRITES = 128
    _STALL_SECONDS = 0.5
    _FAILURE_REPORT_INTERVAL_SECONDS = 60.0

    def _drain(self) -> None:
        """Write queued payloads FIFO; runs on the loop's default executor."""
        while True:
            with self._state_lock:
                if not self._queue:
                    self._drain_future = None
                    return
                batch = self._queue
                self._queue = []
            for payload in batch:
                self._write(payload)

    def flush(self, timeout: float = 5.0) -> None:
        """Wait for queued writes; used at shutdown and by tests."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            with self._state_lock:
                future = self._drain_future
            if future is None:
                return
            try:
                future.result(timeout=max(0.0, deadline - time.monotonic()))
            except concurrent.futures.TimeoutError:
                return
            except Exception:
                # The failure was already reported where the write ran.
                pass

    def _report_failure(self, exc: BaseException) -> None:
        now = time.monotonic()
        with self._state_lock:
            if (
                self._failure_reported
                and now - self._last_failure_report_monotonic < self._FAILURE_REPORT_INTERVAL_SECONDS
            ):
                return
            self._failure_reported = True
            self._last_failure_report_monotonic = now
        print(f"[Telemetry] Event write failed ({type(exc).__name__}).", file=sys.stderr, flush=True)

    def _report_dropped_locked(self) -> None:
        # Caller must hold self._state_lock (threading.Lock is not reentrant).
        if self._dropped_reported:
            return
        self._dropped_reported = True
        print("[Telemetry] Event sink stalled; dropping further queued events.", file=sys.stderr, flush=True)

    def _rotate_if_needed(self) -> None:
        if self.max_bytes <= 0:
            return
        try:
            if self.path.stat().st_size < self.max_bytes:
                return
        except OSError:
            return
        oldest = self.path.with_name(f"{self.path.name}.{self.max_files}")
        try:
            oldest.unlink(missing_ok=True)
        except OSError:
            pass
        for index in range(self.max_files - 1, 0, -1):
            source = self.path.with_name(f"{self.path.name}.{index}")
            if source.exists():
                source.replace(self.path.with_name(f"{self.path.name}.{index + 1}"))
        try:
            self.path.replace(self.path.with_name(f"{self.path.name}.1"))
        except OSError:
            pass

    def _write(self, payload: bytes) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with self._lock:
                self._rotate_if_needed()
                descriptor = os.open(self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
                try:
                    os.fchmod(descriptor, 0o600)
                    remaining = memoryview(payload)
                    while remaining:
                        written = os.write(descriptor, remaining)
                        if written <= 0:
                            raise OSError("short JSONL event write")
                        remaining = remaining[written:]
                finally:
                    os.close(descriptor)
        except (OSError, TypeError, ValueError) as exc:
            self._report_failure(exc)

    def emit(
        self,
        event: str,
        *,
        trace_id: str | None = None,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        status: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        component: str | None = None,
        attempt: int | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if not self.enabled:
            return None

        row: dict[str, Any] = {
            "schema_version": 1,
            "trace_id": trace_id or get_trace_id() or str(uuid.uuid4()),
            "span_id": span_id or str(uuid.uuid4()),
            "parent_span_id": parent_span_id,
            "event": str(event)[:96],
            "clock_ns": time.monotonic_ns(),
            "status": status,
            "provider": provider[:80] if isinstance(provider, str) else None,
            "model": model[:120] if isinstance(model, str) else None,
            "component": component[:80] if isinstance(component, str) else None,
            "attempt": attempt,
            "attributes": _safe_attributes(attributes),
        }
        try:
            encoded = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            self._report_failure(exc)
            return None
        payload = (encoded + "\n").encode("utf-8")
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            # A wedged mount must not freeze the event loop: hand the payload
            # to one FIFO drain worker on the default executor (joined when
            # asyncio.run exits) and shed only once that sink genuinely stalls
            # or overflows — fast bursts are never dropped, file order holds.
            with self._state_lock:
                backlog_age = time.monotonic() - self._queued_since if self._queue else 0.0
                if len(self._queue) >= self._MAX_QUEUED_WRITES or backlog_age > self._STALL_SECONDS:
                    self.dropped_events += 1
                    self._report_dropped_locked()
                    return row
                self._queue.append(payload)
                spawn_inline = False
                if self._drain_future is None:
                    self._queued_since = time.monotonic()
                    try:
                        self._drain_future = loop.run_in_executor(None, self._drain)
                    except RuntimeError:
                        spawn_inline = True
            if spawn_inline:
                # Loop shutting down: drain inline so nothing is lost.
                self._drain()
            return row
        self._write(payload)
        return row


def configure_telemetry(config) -> EventWriter:
    """Install the process-wide event writer from ``TelemetryConfig`` or equivalent."""
    global _writer
    _writer = EventWriter(
        enabled=getattr(config, "enabled", False),
        path=getattr(config, "path", "~/.local/state/adam/telemetry/events.jsonl"),
        max_bytes=getattr(config, "max_bytes", 5_000_000),
        max_files=getattr(config, "max_files", 5),
    )
    return _writer


def emit_event(event: str, **kwargs) -> dict[str, Any] | None:
    """Emit one event through the configured writer; safe before configuration."""
    writer = _writer
    row = writer.emit(event, **kwargs) if writer is not None else None
    with _writer_lock:
        listeners = tuple(_event_listeners)
    if listeners:
        live_row = {
            "event": str(event)[:96], "span_id": kwargs.get("span_id"),
            "status": kwargs.get("status"), "clock_ns": time.monotonic_ns(),
            "attributes": _safe_attributes(kwargs.get("attributes")),
        }
        for listener in listeners:
            try:
                listener(live_row)
            except Exception:
                # A display subscriber must never prevent execution.
                pass
    return row
