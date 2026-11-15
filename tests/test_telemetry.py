import json
from types import SimpleNamespace

import src.telemetry.events as telemetry
from src.telemetry.events import EventWriter
from src.llm.provider import _openrouter_usage_fields


def test_llm_config_rejects_conflicting_tool_free_reasoning_options():
    import pytest
    from src.config import LLMConfig

    with pytest.raises(ValueError, match="cannot both be configured"):
        LLMConfig(
            disable_reasoning_for_tool_free=True,
            tool_free_reasoning_effort="low",
        )


def test_event_writer_is_disabled_until_configured(tmp_path):
    path = tmp_path / "events.jsonl"
    writer = EventWriter(path=str(path))

    assert writer.emit("turn.started") is None
    assert not path.exists()


def test_event_writer_filters_sensitive_fields_and_restricts_permissions(tmp_path):
    path = tmp_path / "nested" / "events.jsonl"
    writer = EventWriter(enabled=True, path=str(path))
    row = writer.emit(
        "llm.completed",
        trace_id="trace-a",
        span_id="span-a",
        attributes={
            "safe_count": 3,
            "transcript": "private sentinel",
            "authorization": "Bearer fake-key",
            "usage": {
                "input_tokens": 12,
                "provider_reported_cost": 0.02,
                "currency": "credits",
                "unreviewed_field": 1,
            },
        },
    )

    assert row["trace_id"] == "trace-a"
    assert row["attributes"] == {
        "safe_count": 3,
        "usage": {
            "input_tokens": 12,
            "provider_reported_cost": 0.02,
            "currency": "credits",
        },
    }
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
    raw = path.read_text()
    assert "private sentinel" not in raw
    assert "fake-key" not in raw
    assert json.loads(raw)["clock_ns"] > 0


def test_configured_writer_uses_current_trace_context(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"
    monkeypatch.setattr(telemetry, "_writer", None)
    writer = telemetry.configure_telemetry(SimpleNamespace(enabled=True, path=str(path)))
    token = telemetry.set_trace_id("trace-context")
    try:
        event = telemetry.emit_event("stt.started", status="started")
    finally:
        telemetry.reset_trace_id(token)
    assert event["trace_id"] == "trace-context"
    assert writer.enabled


def test_openrouter_usage_maps_only_finite_nonnegative_documented_fields():
    usage, status = _openrouter_usage_fields({
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "total_tokens": 14,
            "prompt_tokens_details": {"cached_tokens": 3, "cache_write_tokens": 1},
            "cost": 0.004,
            "private": "do not retain",
        },
    })
    assert status == "available"
    assert usage == {
        "input_tokens": 10,
        "output_tokens": 4,
        "total_tokens": 14,
        "cached_input_tokens": 3,
        "cache_write_tokens": 1,
        "provider_reported_cost": 0.004,
        "currency": "credits",
    }

    empty, status = _openrouter_usage_fields({
        "usage": {"prompt_tokens": -1, "completion_tokens": float("nan"), "cost": True},
    })
    assert empty == {}
    assert status == "missing"


def test_openrouter_request_emits_correlated_content_free_events(tmp_path, monkeypatch):
    import aiohttp
    import asyncio
    import src.llm.provider as provider_module

    response_data = {
        "id": "request-123",
        "model": "vendor/model",
        "choices": [{"message": {"role": "assistant", "content": "Hello."}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7, "cost": 0.001},
    }

    class FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return response_data

    class FakeSession:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            self.payload = kwargs.get("json")
            return FakeResponse()

    sessions = []
    original_session_init = FakeSession.__init__

    def record_session(self, **kwargs):
        original_session_init(self, **kwargs)
        sessions.append(self)

    FakeSession.__init__ = record_session

    monkeypatch.setattr(aiohttp, "ClientSession", FakeSession)
    monkeypatch.setattr(telemetry, "_writer", None)
    telemetry.configure_telemetry(SimpleNamespace(enabled=True, path=str(tmp_path / "events.jsonl")))
    token = telemetry.set_trace_id("trace-provider")
    try:
        config = SimpleNamespace(llm=SimpleNamespace(
            provider="custom", local_model="local", cloud_model="requested/model",
            ollama_host="http://localhost:11434", api_base="https://openrouter.ai/api/v1",
            api_key="fake-key", temperature=0.0, num_ctx=4096, think=True,
            disable_reasoning_for_tool_free=True,
            provider_only=["route"], allow_provider_fallbacks=False,
        ))
        result = asyncio.run(provider_module.UniversalLLMClient(config).chat(
            [{"role": "user", "content": "sentinel-private-prompt"}], tools=[],
            max_tokens=384,
        ))
    finally:
        telemetry.reset_trace_id(token)

    assert result["content"] == "Hello."
    assert sessions[0].payload["max_tokens"] == 384
    assert sessions[0].payload["reasoning"] == {"enabled": False}
    assert sessions[0].payload["provider"] == {
        "only": ["route"],
        "allow_fallbacks": False,
        "require_parameters": True,
    }
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [row["event"] for row in rows] == ["llm.request_started", "llm.completed"]
    assert {row["trace_id"] for row in rows} == {"trace-provider"}
    assert rows[0]["span_id"] == rows[1]["span_id"]
    assert rows[1]["status"] == "ok"
    assert rows[1]["attributes"]["usage"]["currency"] == "credits"
    assert rows[1]["attributes"]["provider_request_id"] == "request-123"
    assert "sentinel-private-prompt" not in (tmp_path / "events.jsonl").read_text()
    assert "fake-key" not in (tmp_path / "events.jsonl").read_text()


def test_openrouter_keeps_reasoning_available_when_tools_are_present(monkeypatch):
    import aiohttp
    import asyncio
    import src.llm.provider as provider_module

    class FakeResponse:
        status = 200
        headers = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return {"choices": [{"message": {"content": "Done."}}]}

    class FakeSession:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            self.payload = kwargs.get("json")
            payloads.append(self.payload)
            return FakeResponse()

    payloads = []
    monkeypatch.setattr(aiohttp, "ClientSession", FakeSession)
    config = SimpleNamespace(llm=SimpleNamespace(
        provider="custom", local_model="local", cloud_model="requested/model",
        ollama_host="http://localhost:11434", api_base="https://openrouter.ai/api/v1",
        api_key="fake-key", temperature=0.0, num_ctx=4096, think=True,
        disable_reasoning_for_tool_free=True,
        provider_only=[], allow_provider_fallbacks=False,
    ))
    tool = SimpleNamespace(to_openai=lambda: {"type": "function", "function": {"name": "test"}})

    asyncio.run(provider_module.UniversalLLMClient(config).chat(
        [{"role": "user", "content": "Do the task"}], tools=[tool]
    ))

    assert "reasoning_effort" not in payloads[0]
    assert payloads[0]["reasoning"] == {"enabled": True}
    assert payloads[0]["provider"] == {"allow_fallbacks": False}


def test_openrouter_uses_configured_effort_only_for_tool_free_calls(monkeypatch):
    import aiohttp
    import asyncio
    import src.llm.provider as provider_module

    class FakeResponse:
        status = 200
        headers = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return {"choices": [{"message": {"content": "Entropy measures disorder."}}]}

    payloads = []

    class FakeSession:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            payloads.append(kwargs.get("json"))
            return FakeResponse()

    monkeypatch.setattr(aiohttp, "ClientSession", FakeSession)
    config = SimpleNamespace(llm=SimpleNamespace(
        provider="custom", local_model="local", cloud_model="requested/model",
        ollama_host="http://localhost:11434", api_base="https://openrouter.ai/api/v1",
        api_key="fake-key", temperature=0.0, num_ctx=4096, think=True,
        disable_reasoning_for_tool_free=False,
        tool_free_reasoning_effort="none",
        provider_only=[], allow_provider_fallbacks=False,
    ))

    asyncio.run(provider_module.UniversalLLMClient(config).chat(
        [{"role": "user", "content": "Explain entropy."}], tools=[]
    ))
    assert payloads[0]["reasoning"] == {"effort": "none"}
    assert payloads[0]["provider"]["require_parameters"] is True
    assert payloads[0]["provider"]["allow_fallbacks"] is False
    assert "only" not in payloads[0]["provider"]


def test_openrouter_timeout_with_missing_usage_returns_fallback_without_logging_crash(monkeypatch):
    import aiohttp
    import asyncio
    import src.llm.provider as provider_module

    class TimeoutResponse:
        async def __aenter__(self):
            raise asyncio.TimeoutError

        async def __aexit__(self, *args):
            return False

    class TimeoutSession:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            return TimeoutResponse()

    monkeypatch.setattr(aiohttp, "ClientSession", TimeoutSession)
    config = SimpleNamespace(llm=SimpleNamespace(
        provider="custom", local_model="local", cloud_model="requested/model",
        ollama_host="http://localhost:11434", api_base="https://openrouter.ai/api/v1",
        api_key="fake-key", temperature=0.0, num_ctx=4096, think=False,
        provider_only=[], allow_provider_fallbacks=False,
    ))

    result = asyncio.run(provider_module.UniversalLLMClient(config).chat(
        [{"role": "user", "content": "read my screen"}], tools=[]
    ))

    assert result["provider_error"] is True
    assert "couldn't reach the language model" in result["content"]


def test_power_parsers_keep_na_unavailable_and_reject_nonfinite_values():
    from tools.measure_power import _parse_float, _parse_int

    assert _parse_float("N/A") is None
    assert _parse_float("not supported") is None
    assert _parse_float("nan") is None
    assert _parse_float("inf") is None
    assert _parse_float("12.5") == 12.5
    assert _parse_int("12") == 12
    assert _parse_int("12.5") is None


def test_rapl_query_timestamps_each_energy_counter_read(monkeypatch):
    import tools.measure_power as power

    clock_ns = [1_000]

    class FakePath:
        def __init__(self, path):
            self.path = str(path)
            self.name = self.path.rsplit("/", 1)[-1]

        def __truediv__(self, part):
            return FakePath(f"{self.path}/{part}")

        def exists(self):
            return self.path == "/sys/class/powercap/intel-rapl"

        def glob(self, pattern):
            assert pattern == "intel-rapl:*"
            return [FakePath(f"{self.path}/intel-rapl:0")]

    def read_text(path):
        if path.name == "name":
            return "package-0", None
        if path.name == "energy_uj":
            clock_ns[0] += 5
            return "1234", None
        if path.name == "max_energy_range_uj":
            clock_ns[0] += 50
            return "1000000", None
        raise AssertionError(f"Unexpected RAPL path: {path.path}")

    monkeypatch.setattr(power, "Path", FakePath)
    monkeypatch.setattr(power, "_read_text", read_text)
    monkeypatch.setattr(power.time, "monotonic_ns", lambda: clock_ns[0])

    result = power.query_rapl_energy()

    assert result["status"] == "ok"
    assert result["sample_clock_ns_by_zone"] == {"intel-rapl:0": 1_005}


def test_power_sampler_uses_rapl_read_timestamps_for_average_power(tmp_path, monkeypatch):
    import pytest
    import tools.measure_power as power

    clock_ns = [0]
    rapl_call = 0

    def query_rapl_energy():
        nonlocal rapl_call
        before_read_ns, after_read_ns = (
            (500_000_000, 100_000_000)
            if rapl_call == 0
            else (200_000_000, 800_000_000)
        )
        clock_ns[0] += before_read_ns
        read_clock_ns = clock_ns[0]
        rapl_call += 1
        clock_ns[0] += after_read_ns
        return {
            "status": "ok",
            "error": None,
            "zones": [{
                "id": "intel-rapl:0", "name": "package-0",
                "energy_uj": read_clock_ns // 1_000,
                "max_energy_range_uj": 10_000_000,
                "status": "ok", "errors": [],
            }],
            "sample_clock_ns_by_zone": {"intel-rapl:0": read_clock_ns},
        }

    monkeypatch.setattr(power.time, "monotonic_ns", lambda: clock_ns[0])
    monkeypatch.setattr(power.time, "sleep", lambda seconds: clock_ns.__setitem__(
        0, clock_ns[0] + round(seconds * 1_000_000_000)
    ))
    monkeypatch.setattr(power, "_utc_now", lambda: "2026-10-05T00:00:00Z")
    monkeypatch.setattr(power, "query_nvidia_version", lambda: {"status": "unavailable"})
    monkeypatch.setattr(power, "query_nvidia_smi", lambda: {
        "status": "unavailable", "error": "not available", "devices": [],
    })
    monkeypatch.setattr(power, "query_laptop_battery", lambda: {
        "status": "unavailable", "error": "not available", "devices": [],
    })
    monkeypatch.setattr(power, "query_rapl_energy", query_rapl_energy)

    trace = power.run_benchmark(1.5, 1.0, str(tmp_path / "power.json"))

    assert len(trace["samples"]) == 2
    interval = trace["samples"][1]["rapl_intervals"][0]
    assert interval["start_clock_ns"] == 500_000_000
    assert interval["end_clock_ns"] == 1_200_000_000
    assert interval["elapsed_sec"] == pytest.approx(0.7)
    assert interval["average_power_w"] == pytest.approx(1.0)


def test_power_sampler_completes_sample_started_before_duration_deadline(monkeypatch):
    import tools.measure_power as power

    clock_ns = [0]

    def query_rapl_energy():
        # Simulate a source query that starts in the window and returns after it.
        clock_ns[0] += 20_000_000
        return {"status": "unavailable", "error": "not available", "zones": []}

    monkeypatch.setattr(power.time, "monotonic_ns", lambda: clock_ns[0])
    monkeypatch.setattr(power.time, "sleep", lambda seconds: clock_ns.__setitem__(
        0, clock_ns[0] + round(seconds * 1_000_000_000)
    ))
    monkeypatch.setattr(power, "_utc_now", lambda: "2026-10-05T00:00:00Z")
    monkeypatch.setattr(power, "query_nvidia_version", lambda: {"status": "unavailable"})
    monkeypatch.setattr(power, "query_nvidia_smi", lambda: {
        "status": "unavailable", "error": "not available", "devices": [],
    })
    monkeypatch.setattr(power, "query_laptop_battery", lambda: {
        "status": "unavailable", "error": "not available", "devices": [],
    })
    monkeypatch.setattr(power, "query_rapl_energy", query_rapl_energy)

    trace = power.run_benchmark(0.01, 1.0)

    assert len(trace["samples"]) == 1
    assert trace["samples"][0]["clock_ns"] < 10_000_000
    assert trace["metadata"]["ended_clock_ns"] > 10_000_000


def test_partial_rapl_sample_breaks_continuity_only_for_unavailable_zone(monkeypatch):
    import pytest
    import tools.measure_power as power

    clock_ns = [0]
    rapl_samples = iter((
        ("ok", (100, "ok"), (100, "ok")),
        ("partial", (150, "ok"), (None, "partial")),
        ("ok", (200, "ok"), (500, "ok")),
    ))

    def query_rapl_energy():
        status, package, dram = next(rapl_samples)
        timestamp = clock_ns[0]
        zones = []
        for zone_id, name, (energy, zone_status) in (
            ("intel-rapl:0", "package-0", package),
            ("intel-rapl:0:0", "dram", dram),
        ):
            zones.append({
                "id": zone_id, "name": name, "energy_uj": energy,
                "max_energy_range_uj": 1000,
                "status": zone_status, "errors": [],
            })
        return {
            "status": status, "error": None, "zones": zones,
            "sample_clock_ns_by_zone": {zone["id"]: timestamp for zone in zones},
        }

    monkeypatch.setattr(power.time, "monotonic_ns", lambda: clock_ns[0])
    monkeypatch.setattr(power.time, "sleep", lambda seconds: clock_ns.__setitem__(
        0, clock_ns[0] + round(seconds * 1_000_000_000)
    ))
    monkeypatch.setattr(power, "_utc_now", lambda: "2026-10-05T00:00:00Z")
    monkeypatch.setattr(power, "query_nvidia_version", lambda: {"status": "unavailable"})
    monkeypatch.setattr(power, "query_nvidia_smi", lambda: {
        "status": "unavailable", "error": "not available", "devices": [],
    })
    monkeypatch.setattr(power, "query_laptop_battery", lambda: {
        "status": "unavailable", "error": "not available", "devices": [],
    })
    monkeypatch.setattr(power, "query_rapl_energy", query_rapl_energy)

    trace = power.run_benchmark(0.03, 0.01)

    assert len(trace["samples"]) == 3
    recovered = trace["samples"][2]["rapl_intervals"]
    assert recovered[0]["status"] == "ok"
    assert recovered[0]["energy_delta_uj"] == 50
    assert recovered[0]["average_power_w"] == pytest.approx(0.005)
    assert recovered[1]["status"] == "unavailable"
    assert recovered[1]["error"] == "no prior valid sample for this zone"
    assert recovered[1]["average_power_w"] is None


def test_power_sampler_marks_decreasing_rapl_counter_ambiguous(tmp_path, monkeypatch):
    import tools.measure_power as power

    rapl_reads = iter((990, 10, 20, 30, 40))

    monkeypatch.setattr(power, "query_nvidia_version", lambda: {"status": "unavailable"})
    monkeypatch.setattr(power, "query_nvidia_smi", lambda: {
        "status": "unavailable", "error": "not available", "devices": [],
    })
    monkeypatch.setattr(power, "query_laptop_battery", lambda: {
        "status": "unavailable", "error": "not available", "devices": [],
    })
    monkeypatch.setattr(power, "query_rapl_energy", lambda: {
        "status": "ok", "error": None, "zones": [{
            "id": "intel-rapl:0", "name": "package-0",
            "energy_uj": next(rapl_reads), "max_energy_range_uj": 1000,
            "status": "ok", "errors": [],
        }],
    })

    trace = power.run_benchmark(0.025, 0.005, str(tmp_path / "power.json"))
    assert trace["schema_version"] == power.SCHEMA_VERSION
    assert len(trace["samples"]) >= 2
    interval = trace["samples"][1]["rapl_intervals"][0]
    assert interval["status"] == "ambiguous"
    assert interval["error"] == "counter decreased; wrap versus reset is ambiguous"
    assert interval["energy_delta_uj"] == 20
    assert interval["average_power_w"] is None
    assert (tmp_path / "power.json").stat().st_mode & 0o777 == 0o600


def test_partial_endpoint_callback_applies_analyzer_timeout():
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import numpy as np
    from src.audio.endpoint import EndpointState
    from src.main import AdamDaemon

    async def exercise():
        daemon = AdamDaemon.__new__(AdamDaemon)
        daemon.config = SimpleNamespace(stt=SimpleNamespace(provider="local"))
        daemon.stream = SimpleNamespace(sample_rate=16000)
        daemon.speaker_verifier = None
        daemon._transcribe_stt = lambda _audio, kind="final": "open the browser"
        daemon.endpointer = SimpleNamespace(
            analyze=lambda *_args, **_kwargs: (EndpointState.INCOMPLETE, 0.37)
        )
        daemon.speculative_router = SimpleNamespace(preflight=AsyncMock())
        callback = daemon._create_partial_callback(asyncio.get_running_loop())

        selected_timeout = callback(np.zeros(8000, dtype=np.float32))
        await asyncio.sleep(0)
        return selected_timeout

    assert asyncio.run(exercise()) == 0.37


def test_partial_transcription_can_be_disabled_to_keep_capture_nonblocking():
    from types import SimpleNamespace
    from src.main import AdamDaemon

    daemon = AdamDaemon.__new__(AdamDaemon)
    daemon.config = SimpleNamespace(stt=SimpleNamespace(
        provider="local", partial_transcription_enabled=False,
    ))

    assert daemon._create_partial_callback(None) is None


def test_wake_stage_stt_events_share_capture_trace_and_log_input_timing(
    tmp_path, monkeypatch, capsys
):
    import threading
    from types import SimpleNamespace
    import numpy as np
    from src.main import AdamDaemon

    monkeypatch.setattr(telemetry, "_writer", None)
    telemetry.configure_telemetry(SimpleNamespace(enabled=True, path=str(tmp_path / "stt.jsonl")))
    daemon = AdamDaemon.__new__(AdamDaemon)
    daemon._active_capture_trace_id = "capture-trace"
    daemon.config = SimpleNamespace(stt=SimpleNamespace(
        provider="local", model_size="small.en", cloud_model=""
    ))
    daemon.stream = SimpleNamespace(sample_rate=16000)
    daemon._stt_lock = threading.Lock()
    daemon.stt = SimpleNamespace(transcribe=lambda _audio: "hey adam")

    assert daemon._transcribe_stt(np.zeros(8000, dtype=np.float32), kind="wake") == "hey adam"
    rows = [json.loads(line) for line in (tmp_path / "stt.jsonl").read_text().splitlines()]
    assert [row["event"] for row in rows] == ["stt.started", "stt.completed"]
    assert {row["trace_id"] for row in rows} == {"capture-trace"}
    assert rows[0]["attributes"]["input_seconds"] == 0.5
    assert rows[1]["attributes"]["input_seconds"] == 0.5
    assert rows[1]["attributes"]["lock_wait_ms"] >= 0
    timing_log = capsys.readouterr().out
    assert "input_seconds=0.5" in timing_log
    assert "lock_wait_ms=" in timing_log


def test_status_keeps_cpu_metrics_when_daemon_pid_is_unavailable(monkeypatch):
    """The supplementary PID clause must never drop the CPU load/core report."""
    import io
    from types import SimpleNamespace

    from src.tools import system_telemetry

    proc = {
        "/proc/loadavg": "0.10 0.20 0.30 1/100 4242\n",
        "/proc/cpuinfo": "processor\t: 0\nprocessor\t: 1\n",
        "/proc/meminfo": "MemTotal: 16000000 kB\nMemAvailable: 8000000 kB\n",
    }
    real_open = open

    def fake_open(path, mode="r", *args, **kwargs):
        if str(path) in proc:
            return io.StringIO(proc[str(path)])
        if str(path).startswith("/proc/"):
            raise FileNotFoundError(path)
        return real_open(path, mode, *args, **kwargs)

    def broken_getpid():
        raise OSError("pid unavailable")

    monkeypatch.setattr(system_telemetry, "open", fake_open, raising=False)
    monkeypatch.setattr(system_telemetry, "_read_cpu_counters", lambda: None)
    monkeypatch.setattr(system_telemetry, "shutil", SimpleNamespace(which=lambda _name: None))
    monkeypatch.setattr(system_telemetry, "os", SimpleNamespace(
        statvfs=lambda _path: SimpleNamespace(f_blocks=2, f_frsize=1024**3, f_bavail=1),
        getpid=broken_getpid,
    ))

    status = system_telemetry.get_system_status()
    assert status.startswith("CPU has 2 logical cores with load average 0.10, 0.20, 0.30.")
    assert "PID" not in status


def _slow_write_os(monkeypatch, our_path_str, delay_seconds=0.4, hang_seconds=0.0):
    """Wrap os.open/os.write so only our telemetry fd is delayed."""
    import os as real_os

    state = {"fd": None}
    original_open, original_write = real_os.open, real_os.write

    def fake_open(path, flags, mode=0o777):
        fd = original_open(path, flags, mode)
        if str(path) == our_path_str:
            state["fd"] = fd
        return fd

    def fake_write(fd, data):
        if fd == state["fd"]:
            if hang_seconds:
                import time as _t
                _t.sleep(hang_seconds)
            else:
                import time as _t
                _t.sleep(delay_seconds)
        return original_write(fd, data)

    monkeypatch.setattr(real_os, "open", fake_open)
    monkeypatch.setattr(real_os, "write", fake_write)
    return state


def test_event_writer_does_not_block_the_event_loop(tmp_path, monkeypatch):
    import asyncio
    import time
    from src.telemetry.events import EventWriter

    path = tmp_path / "events.jsonl"
    _slow_write_os(monkeypatch, str(path), delay_seconds=0.4)
    writer = EventWriter(enabled=True, path=str(path))

    async def exercise():
        emit_seconds = []
        for index in range(4):
            start = time.monotonic()
            writer.emit(f"turn.step.{index}", status="ok")
            emit_seconds.append(time.monotonic() - start)
        return sum(emit_seconds)

    total_emit = asyncio.run(exercise())
    assert total_emit < 0.2, f"event loop starved by telemetry I/O (emits took {total_emit:.2f}s)"
    writer.flush(timeout=5.0)
    lines = (tmp_path / "events.jsonl").read_text().splitlines()
    assert len(lines) == 4


def test_hanging_telemetry_writes_drop_instead_of_stalling_the_loop(tmp_path, monkeypatch):
    """A wedged mount must never block the loop, and the backlog must be shed."""
    import asyncio
    import time
    from src.telemetry.events import EventWriter

    path = tmp_path / "events.jsonl"
    _slow_write_os(monkeypatch, str(path), hang_seconds=2.0)
    writer = EventWriter(enabled=True, path=str(path))

    async def exercise():
        worst_emit_seconds = 0.0
        for index in range(12):
            start = time.monotonic()
            writer.emit(f"turn.step.{index}", status="ok")
            worst_emit_seconds = max(worst_emit_seconds, time.monotonic() - start)
            await asyncio.sleep(0.1)  # a spread-out turn, not a single burst
        writer.flush(timeout=0.1)
        return worst_emit_seconds

    worst = asyncio.run(exercise())
    assert worst < 0.1, f"emit blocked the event loop for {worst:.2f}s"
    assert writer.dropped_events > 0, "a stalled sink was neither bounded nor counted"


def test_event_writer_rotates_at_configured_size(tmp_path):
    from src.telemetry.events import EventWriter

    path = tmp_path / "events.jsonl"
    writer = EventWriter(enabled=True, path=str(path), max_bytes=800, max_files=2)
    for index in range(40):
        writer.emit("turn.step", status="ok", attributes={"pad": "x" * 60})
    files = sorted(p.name for p in tmp_path.iterdir())
    assert "events.jsonl.1" in files, f"no rotation happened: {files}"
    assert set(files) <= {"events.jsonl", "events.jsonl.1", "events.jsonl.2"}, files
    assert not (tmp_path / "events.jsonl.3").exists()
    for name in files:
        assert (tmp_path / name).stat().st_mode & 0o777 == 0o600
    total_lines = sum(len((tmp_path / n).read_text().splitlines()) for n in files)
    assert total_lines < 40, "rotation did not discard the oldest events"


def test_write_failure_reporting_recovers_after_reconfigure(tmp_path, monkeypatch, capsys):
    import os as real_os
    from src.telemetry.events import configure_telemetry

    def fake_open(path, flags, mode=0o777):
        raise OSError("synthetic mount failure")

    monkeypatch.setattr(real_os, "open", fake_open)
    first = configure_telemetry(SimpleNamespace(enabled=True, path=str(tmp_path / "events.jsonl")))
    first.emit("turn.step", status="ok")
    first.flush(timeout=2.0)
    assert "Event write failed" in capsys.readouterr().err

    monkeypatch.setattr(real_os, "open", lambda path, flags, mode=0o777: 9)
    monkeypatch.setattr(real_os, "fchmod", lambda fd, mode: None)
    monkeypatch.setattr(real_os, "write", lambda fd, data: len(data))
    monkeypatch.setattr(real_os, "close", lambda fd: None)
    second = configure_telemetry(SimpleNamespace(enabled=True, path=str(tmp_path / "events2.jsonl")))
    second.emit("turn.step", status="ok")
    second.flush(timeout=2.0)
    monkeypatch.setattr(real_os, "open", fake_open)
    second.emit("turn.step", status="ok")
    second.flush(timeout=2.0)
    assert "Event write failed" in capsys.readouterr().err
