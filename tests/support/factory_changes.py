"""Follows the factory's change notices in a test: counts them and tells when they have come to rest."""

import asyncio
from pathlib import Path

import pytest

from lib.factory_client.factory_changes import FactoryChanges, Topics

# How much longer than the window a quiet phase lasts: the watch's batching and its jitter on a busy host.
QUIET_MARGIN_SECONDS = 0.6
PROBE_ATTEMPTS = 20
PROBE_WRITES = 4
PROBE_INTERVAL_SECONDS = 0.05


def write_as_one_event(path: Path, text: str, unwatched_folder: Path) -> None:
    """Move a finished file to *path*. A plain write is two events, which a busy host can spread over two notices."""
    unwatched_file = unwatched_folder / "unwatched"
    unwatched_file.write_text(text)
    unwatched_file.replace(path)


class Notices:
    """Listens to *changes* until closed; `topics` are those of the latest notice."""

    def __init__(self, changes: FactoryChanges) -> None:
        self.count = 0
        self.topics: Topics = None
        self.quiet_seconds = changes.window_seconds + QUIET_MARGIN_SECONDS
        self._noticed = asyncio.Event()
        self._stop = changes.listen(self._notice)

    def _notice(self, topics: Topics) -> None:
        self.count += 1
        self.topics = topics
        self._noticed.set()

    async def comes_within(self, seconds: float) -> bool:
        """Whether a notice comes in the next *seconds*, answered as soon as it does."""
        self._noticed.clear()
        try:
            await asyncio.wait_for(self._noticed.wait(), seconds)
        except TimeoutError:
            return False
        return True

    async def quiet_count(self) -> int:
        """The notices once none came for `quiet_seconds`, counted from zero again afterwards."""
        while await self.comes_within(self.quiet_seconds):
            pass
        counted, self.count = self.count, 0
        return counted

    async def running(self, probe: Path) -> None:
        """Rewrite *probe* until a notice comes, which shows the watch is up, then wait for quiet."""
        for _ in range(PROBE_ATTEMPTS):
            # The watch is mostly up after some hundredths of a second: a few quick writes save a second quiet time.
            for _ in range(PROBE_WRITES):
                probe.write_text("probe")
                await asyncio.sleep(PROBE_INTERVAL_SECONDS)
            if await self.quiet_count():
                return
        pytest.fail(f"{probe} was never noticed")

    def close(self) -> None:
        self._stop()
