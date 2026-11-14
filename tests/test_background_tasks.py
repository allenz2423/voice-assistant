from __future__ import annotations

import asyncio
import gc

import pytest

from src.execution import background


@pytest.mark.asyncio
async def test_spawned_task_survives_garbage_collection_and_is_released():
    done = asyncio.Event()

    async def work():
        await asyncio.sleep(0)
        gc.collect()
        done.set()

    background.spawn(work(), name="test-work")
    gc.collect()
    await asyncio.wait_for(done.wait(), timeout=1.0)
    await asyncio.sleep(0)
    assert not any(t.get_name() == "test-work" for t in background._BACKGROUND_TASKS)


@pytest.mark.asyncio
async def test_spawned_task_failure_is_reported(capsys):
    async def fail():
        raise ValueError("boom")

    task = background.spawn(fail(), name="test-fail")
    with pytest.raises(ValueError):
        await task
    await asyncio.sleep(0)
    assert "test-fail failed (ValueError: boom)" in capsys.readouterr().out
