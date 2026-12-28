"""A single value cached for a fixed number of seconds."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable


class TtlCache[T]:
    """Holds the last computed value until it is *seconds* old. Threads that miss at the same time each compute."""

    def __init__(self, seconds: float) -> None:
        self._seconds = seconds
        self._entry: tuple[float, T] | None = None

    def get(self, compute: Callable[[], T], *, refresh: bool = False) -> T:
        """The cached value, or a fresh one from *compute* when that is stale or missing or *refresh* is set."""
        entry = self._entry
        if not refresh and entry is not None and time.monotonic() - entry[0] < self._seconds:
            return entry[1]
        value = compute()
        self._entry = (time.monotonic(), value)
        return value

    def clear(self) -> None:
        self._entry = None
