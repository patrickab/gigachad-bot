"""Notices that the factory's state changed on disk, for `WS /api/factory/changes` (contract pi-tab-threads).

The factory board, the task view and the Pi tab's factory panel re-read their lists on such a notice instead of polling.

- Watched: the factory's state folder (records, runner locks, task sessions) and the memory-store targets of its
  symlinks (wave folders), plus the brainstorm logs of the memory stores (`<store root>/*/brainstorm/run/`)
- Not watched, so a later change must not widen it: the factory's `releases` (installed factory builds, tens of
  thousands of folders, no state) and any symlink leading outside the factory folder and the memory store (the
  `*.cwd` links into worktrees: millions of folders)
- Every folder is watched on its own (non-recursive): a recursive watch follows every symlink below it. A folder
  created in the watched set rescans and restarts the watch
- Notices are throttled: the first change opens a window of `WINDOW_SECONDS`, its end notifies every listener once
- One watch per process, shared by every listener: it starts with the first and stops after the last

Works with `backend.routes.factory` (the socket) and `watchfiles` (the watch thread).
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import threading
from typing import TYPE_CHECKING

from watchfiles import Change, watch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

log = logging.getLogger(__name__)

WINDOW_SECONDS = 0.5
# Without any folder to watch yet, or after a watch error, the scan is tried again this often.
RETRY_SECONDS = 5.0
# How long the watch waits for more events before it hands a batch over; the window throttles further.
BATCH_MS = 50

FACTORY_ROOT = Path.home() / ".pi" / "agent" / "factory"
MEMORY_STORE_ROOT = Path.home() / ".pi" / "memory_store"
_SKIPPED_FACTORY_FOLDER = "releases"


@dataclass(frozen=True)
class WatchSet:
    """Real paths of the folders to watch.

    - `reported`: a change of a file in one of them is a notice
    - `structure`: watched only to see a brainstorm log folder appear, their own changes are no notice
    """

    reported: frozenset[str]
    structure: frozenset[str]

    @property
    def folders(self) -> frozenset[str]:
        return self.reported | self.structure


def _is_inside(path: str, roots: tuple[str, ...]) -> bool:
    return any(path == root or path.startswith(root + os.sep) for root in roots)


def _subfolders(folder: str) -> Iterator[os.DirEntry[str]]:
    """The folders in *folder*, symlinked ones included; none when it vanished or cannot be read."""
    try:
        with os.scandir(folder) as entries:
            yield from [entry for entry in entries if entry.is_dir()]
    except OSError:
        return


def _factory_folders(factory_root: str, allowed_roots: tuple[str, ...]) -> set[str]:
    """Every folder below *factory_root* without `releases`, following symlinks only into *allowed_roots*."""
    skipped = os.path.join(factory_root, _SKIPPED_FACTORY_FOLDER)
    found: set[str] = set()
    pending = [factory_root]
    while pending:
        folder = pending.pop()
        if folder in found or folder == skipped:
            continue
        found.add(folder)
        for entry in _subfolders(folder):
            target = os.path.realpath(entry.path)
            if _is_inside(target, allowed_roots):
                pending.append(target)
    return found


def scan(factory_root: Path, memory_store_root: Path) -> WatchSet:
    """The folders to watch now, as real paths; a missing root contributes none."""
    real_factory = os.path.realpath(factory_root)
    real_store = os.path.realpath(memory_store_root)
    allowed_roots = (real_factory, real_store)
    reported = _factory_folders(real_factory, allowed_roots) if os.path.isdir(real_factory) else set()
    structure: set[str] = set()
    if os.path.isdir(real_store):
        structure.add(real_store)
        for repo in _subfolders(real_store):
            structure.add(repo.path)
            brainstorm = os.path.join(repo.path, "brainstorm")
            if os.path.isdir(brainstorm):
                structure.add(brainstorm)
                log_folder = os.path.join(brainstorm, "run")
                if os.path.isdir(log_folder):
                    reported.add(log_folder)
    return WatchSet(reported=frozenset(reported), structure=frozenset(structure - reported))


class FactoryChanges:
    """The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop."""

    def __init__(
        self, factory_root: Path = FACTORY_ROOT, memory_store_root: Path = MEMORY_STORE_ROOT, window_seconds: float = WINDOW_SECONDS,
    ) -> None:
        self._factory_root = factory_root
        self._memory_store_root = memory_store_root
        self._window_seconds = window_seconds
        self._listeners: set[Callable[[], None]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop = threading.Event()
        self._window: asyncio.TimerHandle | None = None

    def listen(self, listener: Callable[[], None]) -> Callable[[], None]:
        """Run *listener* on every notice until the returned function is called; call from the event loop."""
        self._listeners.add(listener)
        if self._loop is None:
            self._start()
        return lambda: self._unlisten(listener)

    def _unlisten(self, listener: Callable[[], None]) -> None:
        self._listeners.discard(listener)
        if self._listeners or self._loop is None:
            return
        self._stop.set()
        if self._window is not None:
            self._window.cancel()
            self._window = None
        self._loop = None

    def _start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop = threading.Event()
        threading.Thread(target=self._watch, args=(self._loop, self._stop), name="factory-changes", daemon=True).start()

    def _watch(self, loop: asyncio.AbstractEventLoop, stop: threading.Event) -> None:
        """Body of the watch thread: watch the scanned folders, rescan when one is added, until *stop* is set."""
        while not stop.is_set():
            watch_set = scan(self._factory_root, self._memory_store_root)
            if not watch_set.folders:
                stop.wait(RETRY_SECONDS)
                continue
            try:
                self._watch_until_added(watch_set, loop, stop)
            except OSError:
                log.warning("Watching the factory's state failed, scanning again in %s s", RETRY_SECONDS, exc_info=True)
                stop.wait(RETRY_SECONDS)

    def _watch_until_added(self, watch_set: WatchSet, loop: asyncio.AbstractEventLoop, stop: threading.Event) -> None:
        """Notify of each batch with a change in a reported folder; return once a folder was added to the watched set."""
        batches = watch(*sorted(watch_set.folders), watch_filter=None, debounce=BATCH_MS, stop_event=stop, recursive=False)
        for batch in batches:
            is_reported = any(os.path.dirname(path) in watch_set.reported for _change, path in batch)
            if is_reported:
                self._post(loop, lambda: self._changed(loop))
            is_folder_added = any(change is Change.added and os.path.isdir(path) for change, path in batch)
            if is_folder_added:
                return

    @staticmethod
    def _post(loop: asyncio.AbstractEventLoop, call: Callable[[], None]) -> None:
        # The loop is closed when the process shuts down under a running watch, nothing is left to tell
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(call)

    def _changed(self, loop: asyncio.AbstractEventLoop) -> None:
        # A watch ended by the last listener leaving may still post: it belongs to no current watch.
        is_current_watch = loop is self._loop
        if self._window is not None or not is_current_watch:
            return
        self._window = self._loop.call_later(self._window_seconds, self._notify)

    def _notify(self) -> None:
        self._window = None
        for listener in list(self._listeners):
            listener()
