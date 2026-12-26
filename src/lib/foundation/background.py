"""Periodic background work of the backend: how a job repeats, and how all jobs start and stop together.

- A job is a coroutine that runs until it is cancelled. Each job's module offers it, `backend.server` lists which ones start
- `repeat` is the loop of a job: it runs at once, then at an interval, and a run that fails is logged and ends nothing
- `BackgroundJobs` holds the running jobs. `stop` cancels them, also midway through a run; what a run handed to a thread
  goes on there
- Knows nothing of the jobs
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine

log = logging.getLogger(__name__)


async def repeat(
    run: Callable[[], Awaitable[object]], every_seconds: float, failure_message: str, retry_seconds: float | None = None
) -> None:
    """Run now and `every_seconds` after each run's end, or `retry_seconds` after one that failed."""
    while True:
        pause_seconds = every_seconds
        try:
            await run()
        except Exception:
            log.exception(failure_message)
            if retry_seconds is not None:
                pause_seconds = retry_seconds
        await asyncio.sleep(pause_seconds)


class BackgroundJobs:
    """The jobs that run for the backend's lifetime."""

    def __init__(self) -> None:
        self._tasks: list[asyncio.Task[None]] = []

    def start(self, name: str, job: Coroutine[Any, Any, None]) -> None:
        self._tasks.append(asyncio.create_task(job, name=name))

    async def stop(self) -> None:
        """Cancel every job and wait until each has ended."""
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
