"""Locks held across processes: production runs several backend workers, which no lock in memory excludes from each other.

- A lock is known by its name. Its file lies under `state_dir()`, so locking never writes into a user's folder
- The kernel releases a lock with its process: a killed worker leaves none behind
- Lock files stay: deleting one would let two holders lock different files of one name
- Not reentrant: a holder that takes its own lock again waits forever
- `lib.previews.preview_runtime` and `lib.previews.app_slots` lock their state folders themselves
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
import fcntl
import hashlib
from typing import IO, TYPE_CHECKING

from config import state_dir

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

_POLL_SECONDS = 0.05


def _open_lock_file(name: str) -> IO[bytes]:
    folder = state_dir() / "locks"
    folder.mkdir(parents=True, exist_ok=True)
    # Hashed: a name may be a path, too long or with separators.
    return (folder / hashlib.sha256(name.encode()).hexdigest()).open("wb")


@contextmanager
def file_lock(name: str) -> Iterator[None]:
    """Hold the lock *name*. Blocks the thread while another holds it, so never call it on the event loop."""
    with _open_lock_file(name) as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


@asynccontextmanager
async def async_file_lock(name: str, poll_seconds: float = _POLL_SECONDS) -> AsyncIterator[None]:
    """Hold the lock *name* without blocking the event loop while another holds it.

    Polls: a thread waiting in `flock` could not be cancelled and would take the lock for a caller that is gone.
    """
    with _open_lock_file(name) as file:
        while not _try_lock(file):
            await asyncio.sleep(poll_seconds)
        yield


def _try_lock(file: IO[bytes]) -> bool:
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True
