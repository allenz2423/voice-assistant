"""Keep fire-and-forget asyncio tasks alive and surface their failures.

The event loop only holds weak references to tasks, so a task whose handle is
discarded can be garbage-collected before it finishes, and its exception is
otherwise reported only as "Task exception was never retrieved".
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any

_BACKGROUND_TASKS: set[asyncio.Task] = set()


def _on_done(task: asyncio.Task) -> None:
    _BACKGROUND_TASKS.discard(task)
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        print(
            f"[Background] Task {task.get_name()} failed ({type(exc).__name__}: {exc}).",
            flush=True,
        )


def spawn(coro: Coroutine[Any, Any, Any], *, name: str | None = None) -> asyncio.Task:
    """Schedule ``coro`` and hold a strong reference until it completes."""
    task = asyncio.create_task(coro, name=name)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_on_done)
    return task
