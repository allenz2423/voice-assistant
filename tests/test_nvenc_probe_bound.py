"""The NVENC probe must not wait forever on a wedged ffmpeg."""

import asyncio

import pytest

import src.execution.probe as probe_module


class WedgedProcess:
    """A subprocess whose wait() never returns (GPU driver hang on init)."""

    def __init__(self):
        self.killed = False

    async def wait(self):
        await asyncio.Event().wait()

    def kill(self):
        self.killed = True


class ExitNowProcess:
    def __init__(self):
        self.killed = False

    async def wait(self):
        return 0

    def kill(self):
        self.killed = True


@pytest.mark.asyncio
async def test_nvenc_probe_bounds_a_wedged_ffmpeg(monkeypatch):
    # test_nvenc_allocation ended in a bare `await proc.wait()`: an ffmpeg
    # wedged in GPU init (driver/NVENC-API hang) blocked the transcode turn
    # forever on the event loop, starving audio, while every other subprocess
    # in the repo is capped for exactly this reason.
    wedged = []

    async def fake_exec(*_args, **_kwargs):
        proc = WedgedProcess()
        wedged.append(proc)
        return proc

    monkeypatch.setattr(probe_module.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(probe_module, "NVENC_PROBE_TIMEOUT_SECONDS", 0.2, raising=False)

    probe = probe_module.HardwareEncoderProbe()

    # The probe must decide (False) and kill the wedged helper, not hang:
    # pre-fix the bare wait() never returns and the outer guard trips.
    result = await asyncio.wait_for(probe.test_nvenc_allocation(), timeout=12.0)
    assert result is False
    assert wedged and wedged[0].killed, "wedged ffmpeg was left running"

    # Cached as unusable: a second call must not run ffmpeg again.
    calls = []

    async def counting_exec(*_args, **_kwargs):
        calls.append(1)
        return ExitNowProcess()

    monkeypatch.setattr(probe_module.asyncio, "create_subprocess_exec", counting_exec)
    assert await asyncio.wait_for(probe.test_nvenc_allocation(), timeout=1.0) is False
    assert not calls, "cached probe result was ignored"


@pytest.mark.asyncio
async def test_nvenc_probe_still_reports_working_encoder(monkeypatch):
    async def fake_exec(*_args, **_kwargs):
        return ExitNowProcess()

    monkeypatch.setattr(probe_module.asyncio, "create_subprocess_exec", fake_exec)
    probe = probe_module.HardwareEncoderProbe()
    assert await asyncio.wait_for(probe.test_nvenc_allocation(), timeout=5.0) is True
