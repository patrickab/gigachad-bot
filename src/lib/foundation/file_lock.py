"""Locks held across processes: production runs several backend workers, which no lock in memory excludes from each other.

- A killed holder leaves no lock behind
- Not reentrant: a holder that takes its own lock again waits forever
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
    from pathlib import Path

_POLL_SECONDS = 0.05


@contextmanager
def file_lock(name: str) -> Iterator[None]:
    """Hold the lock *name*. Blocks the thread while another holds it, so never call it on the event loop."""
    with path_lock(_named_lock_path(name)):
        yield


@asynccontextmanager
async def async_file_lock(name: str, poll_seconds: float = _POLL_SECONDS) -> AsyncIterator[None]:
    """Hold the lock *name* without blocking the event loop while another holds it."""
    with _open_lock_file(_named_lock_path(name)) as file:
        # Polls: a thread waiting in `flock` could not be cancelled and would take the lock for a caller that is gone.
        while not _try_lock(file):
            await asyncio.sleep(poll_seconds)
        yield


@contextmanager
def path_lock(path: Path) -> Iterator[None]:
    """Hold the lock file *path*, made when missing. Blocks the thread while another holds it."""
    with _open_lock_file(path) as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


@contextmanager
def try_path_lock(path: Path) -> Iterator[bool]:
    """Hold the lock file *path* when it is free; yields whether it is held now."""
    with _open_lock_file(path) as file:
        yield _try_lock(file)


def _named_lock_path(name: str) -> Path:
    # Hashed: a name may be a path, too long or with separators.
    return state_dir() / "locks" / hashlib.sha256(name.encode()).hexdigest()


def _open_lock_file(path: Path) -> IO[bytes]:
    # Never deleted: two holders could then lock different files of one path.
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("wb")


def _try_lock(file: IO[bytes]) -> bool:
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True
