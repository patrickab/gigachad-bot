"""Locks for asyncio code."""

from __future__ import annotations

import asyncio
from weakref import WeakValueDictionary


class KeyedLocks[K]:
    """One `asyncio.Lock` per key, forgotten once nobody holds or waits for it."""

    def __init__(self) -> None:
        self._locks: WeakValueDictionary[K, asyncio.Lock] = WeakValueDictionary()

    def __call__(self, key: K) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = self._locks[key] = asyncio.Lock()
        return lock
