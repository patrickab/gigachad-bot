"""Notices that the factory's state changed on disk, for `WS /api/factory/changes` (contract pi-tab-threads).

The factory board, the task view and the Pi tab's factory panel re-read their lists on such a notice instead of polling.

- Watched: the factory's state folder (records, runner locks, task sessions) and the memory-store targets of its
  symlinks (wave folders), plus the brainstorm logs of the memory stores (`<store root>/*/brainstorm/run/`)
- Not watched, so a later change must not widen it: the factory's `releases` (installed factory builds, tens of
  thousands of folders, no state), its `cache` (derived), its `run-facts` (measurements no view reads, written all the
  time) and any symlink leading outside the factory folder and the memory store (the `*.cwd` links into worktrees:
  millions of folders)
- Reading the factory writes temporary files, locks and folds. They are no notice (`_is_silent`): every page answers a
  notice with reads, which would cause the next one. A runner's lock is one: only it tells that a runner died or ended
- Every folder is watched on its own (non-recursive): a recursive watch follows every symlink below it. A folder
  created in the watched set rescans and restarts the watch
- What changes between a scan and the moment its watch stands causes no event. So every started watch first catches up:
  it notifies once and scans again, and starts anew when that scan finds a folder it does not watch
- Notices are throttled: the first change opens a window of `WINDOW_SECONDS`, its end notifies every listener once.
  Agents' session transcripts grow all the time: their writes alone cause at most one notice per
  `TRANSCRIPT_INTERVAL_SECONDS`, and one that waits for it never holds back the notice of another change
- The folders are resolved at every scan (`config.pi_agent_dir`, `config.memory_store_root`), unless given to the watch
- One watch per process, shared by every listener: it starts with the first and stops after the last

Works with `backend.routes.factory` (the socket) and `watchfiles` (the watch thread).
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from functools import partial
import logging
import os
import re
import threading
from typing import TYPE_CHECKING

from watchfiles import Change, watch

from config import memory_store_root, pi_agent_dir

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

log = logging.getLogger(__name__)

WINDOW_SECONDS = 0.5
TRANSCRIPT_INTERVAL_SECONDS = 10.0
# Without any folder to watch yet, or after a watch error, the scan is tried again this often.
RETRY_SECONDS = 5.0
# How long the watch waits for more events before it hands a batch over; the window throttles further.
BATCH_MS = 50
# A new watch that sees no event catches up after this long: `watch` tells only by its first answer that it stands.
IDLE_ANSWER_MS = 200

_SKIPPED_FACTORY_FOLDERS = ("releases", "cache", "run-facts")

# What the factory's log and lock writers leave beside a record; a fold is only a cache of its log, the sizes one of
# the recorded commands, the indexes ones of the task and wave records. A core booking
# (`core-budget/bookings/<id>.json`) is no such file: views show who waits for cores.
_DERIVED_SUFFIXES = (
    ".tmp", ".stale", ".fold", "/core-budget/sizes.json",
    "/tasks/index/records.jsonl", "/waves/index/origins.jsonl", "/waves/index/ended.jsonl",
)
# `hold` is the lock of a taken pi-slot: views show who waits for one, not who holds one.
_LOCK_ENDINGS = (".lock", "/lock", "/hold")
# An id holds no dot, which tells `<id>.lock` from `<id>.start.lock` and `<file name>.lock`.
_RUNNER_LOCK = re.compile(
    r"/(tasks|waves|workspace-lands)/[^/.]+\.lock$"
    r"|\.(full-run|runner)\.lock$"
    r"|/workspace-reviews/[^/]+/runner\.lock$"
    r"|/(scouts|architects)/(.+/)?lock$"
)
# Pi names a session file `<timestamp>_<session id>.jsonl`.
_TRANSCRIPT = re.compile(r"/\d{4}-\d\d-\d\dT[\d-]+Z_[^/]+\.jsonl$")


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


def factory_home() -> Path:
    """The factory's state folder in Pi's agent folder, resolved on every call."""
    return pi_agent_dir() / "factory"


def _is_silent(path: str) -> bool:
    """Whether a change of the file *path* shows in no view: a temporary or derived file, or a lock no runner holds."""
    is_lock = path.endswith(_LOCK_ENDINGS)
    is_other_lock = is_lock and _RUNNER_LOCK.search(path) is None
    return is_other_lock or path.endswith(_DERIVED_SUFFIXES)


def _is_transcript(path: str) -> bool:
    return _TRANSCRIPT.search(path) is not None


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
    """Every folder below *factory_root* but the skipped ones, following symlinks only into *allowed_roots*."""
    skipped = {os.path.join(factory_root, name) for name in _SKIPPED_FACTORY_FOLDERS}
    found: set[str] = set()
    pending = [factory_root]
    while pending:
        folder = pending.pop()
        if folder in found or folder in skipped:
            continue
        found.add(folder)
        for entry in _subfolders(folder):
            target = os.path.realpath(entry.path)
            if _is_inside(target, allowed_roots):
                pending.append(target)
    return found


def scan(factory_root: Path, store_root: Path) -> WatchSet:
    """The folders to watch now, as real paths; a missing root contributes none."""
    real_factory = os.path.realpath(factory_root)
    real_store = os.path.realpath(store_root)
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
        self, factory_root: Path | None = None, store_root: Path | None = None, window_seconds: float = WINDOW_SECONDS,
        transcript_interval_seconds: float = TRANSCRIPT_INTERVAL_SECONDS,
    ) -> None:
        self._factory_root = factory_root
        self._store_root = store_root
        self._window_seconds = window_seconds
        self._transcript_interval_seconds = transcript_interval_seconds
        self._listeners: set[Callable[[], None]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop = threading.Event()
        self._next_notice: asyncio.TimerHandle | None = None
        # Whether the next notice tells of transcript writes, and the loop time before which they alone cause none.
        self._has_transcript_write = False
        self._transcripts_rest_until = 0.0

    def watch_set(self) -> WatchSet:
        """The folders to watch now: below the given roots, else below the machine's."""
        return scan(self._factory_root or factory_home(), self._store_root or memory_store_root())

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
        if self._next_notice is not None:
            self._next_notice.cancel()
            self._next_notice = None
        self._loop = None

    def _start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop = threading.Event()
        self._has_transcript_write = False
        self._transcripts_rest_until = 0.0
        threading.Thread(target=self._watch, args=(self._loop, self._stop), name="factory-changes", daemon=True).start()

    def _watch(self, loop: asyncio.AbstractEventLoop, stop: threading.Event) -> None:
        """Body of the watch thread: watch the scanned folders, rescan when one is added, until *stop* is set."""
        while not stop.is_set():
            watch_set = self.watch_set()
            if not watch_set.folders:
                stop.wait(RETRY_SECONDS)
                continue
            try:
                self._watch_until_added(watch_set, loop, stop)
            except OSError:
                log.warning("Watching the factory's state failed, scanning again in %s s", RETRY_SECONDS, exc_info=True)
                stop.wait(RETRY_SECONDS)

    def _watch_until_added(self, watch_set: WatchSet, loop: asyncio.AbstractEventLoop, stop: threading.Event) -> None:
        """Catch up, then notify of each batch with a change a view shows; return once a folder is missing in the watch."""
        batches = watch(
            *sorted(watch_set.folders), watch_filter=None, debounce=BATCH_MS, stop_event=stop, recursive=False,
            rust_timeout=IDLE_ANSWER_MS, yield_on_timeout=True,
        )
        is_caught_up = False
        for batch in batches:
            if not is_caught_up:
                is_caught_up = True
                self._post(loop, partial(self._changed, loop, has_transcript_write=False, has_other_change=True))
                is_folder_missed = not self.watch_set().folders <= watch_set.folders
                if is_folder_missed:
                    return
            reported = [path for _change, path in batch if os.path.dirname(path) in watch_set.reported and not _is_silent(path)]
            has_transcript_write = any(_is_transcript(path) for path in reported)
            has_other_change = not all(_is_transcript(path) for path in reported)
            if reported:
                self._post(loop, partial(self._changed, loop, has_transcript_write, has_other_change))
            is_folder_added = any(change is Change.added and os.path.isdir(path) for change, path in batch)
            if is_folder_added:
                return

    @staticmethod
    def _post(loop: asyncio.AbstractEventLoop, call: Callable[[], None]) -> None:
        # The loop is closed when the process shuts down under a running watch, nothing is left to tell
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(call)

    def _changed(self, loop: asyncio.AbstractEventLoop, has_transcript_write: bool, has_other_change: bool) -> None:
        """Have the next notice come at the end of the window; for transcript writes alone not before their rest is over."""
        # A watch ended by the last listener leaving may still post: it belongs to no current watch.
        is_current_watch = loop is self._loop
        if not is_current_watch:
            return
        self._has_transcript_write |= has_transcript_write
        due = loop.time() + self._window_seconds
        if not has_other_change:
            due = max(due, self._transcripts_rest_until)
        if self._next_notice is not None:
            if self._next_notice.when() <= due:
                return
            self._next_notice.cancel()
        self._next_notice = loop.call_at(due, self._notify)

    def _notify(self) -> None:
        self._next_notice = None
        if self._has_transcript_write:
            self._has_transcript_write = False
            self._transcripts_rest_until = asyncio.get_running_loop().time() + self._transcript_interval_seconds
        for listener in list(self._listeners):
            listener()
