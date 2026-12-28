"""Periodic background work: how a job repeats, and how all jobs start and stop together."""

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
    """Run now and *every_seconds* after each run's end, until cancelled.

    A run that fails is logged with *failure_message*; the next one then comes after *retry_seconds*, if given.
    """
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
    """Coroutines that run until they are stopped together."""

    def __init__(self) -> None:
        self._tasks: list[asyncio.Task[None]] = []

    def start(self, name: str, job: Coroutine[Any, Any, None]) -> None:
        self._tasks.append(asyncio.create_task(job, name=name))

    async def stop(self) -> None:
        """Cancel every job, also midway through a run, and wait until each has ended. Work handed to a thread goes on."""
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
