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
- Every folder is watched on its own (non-recursive): a recursive watch follows every symlink below it. For a folder
  created in the watched set only its subtree is scanned (`scan_below`), and a watch of the widened set replaces the
  running one. A full scan is made only at the start and after an `OSError`
- A watch takes no further paths and collects events until it is closed. So the replaced one is closed only once its
  successor stands, and the folders it saw appear meanwhile are scanned too
- What changes where no watch stands yet causes no event. So every started watch first catches up: it notifies once
  and scans again what it newly watches (the first one: everything), and is replaced when that finds more
- `watch` fails on a missing path, so each watch gets only the folders that still exist, and later scans are compared
  with that set: a folder left out counts as unwatched
- Notices are throttled: the first change opens a window of `WINDOW_SECONDS`, its end notifies every listener once.
  Agents' session transcripts grow all the time: their writes alone cause at most one notice per
  `TRANSCRIPT_INTERVAL_SECONDS`, and one that waits for it never holds back the notice of another change
- An activity marker (`thread-activity/<session id>`, contract thread-activity) counts as a transcript: it tells of
  news of an agent thread, whose own session file lies outside the watched folders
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
    from collections.abc import Callable, Generator, Iterable, Iterator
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
# A memory store's brainstorm log folder is watched without what is below it.
_BRAINSTORM_LOGS = os.path.join(os.sep + "brainstorm", "run")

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
_ACTIVITY_MARKER = re.compile(r"/thread-activity/[^/]+$")


@dataclass(frozen=True)
class WatchSet:
    """Real paths of the folders to watch.

    - `reported`: a change of a file in one of them is a notice
    - `structure`: watched only to see a brainstorm log folder appear, their own changes are no notice
    """

    reported: frozenset[str] = frozenset()
    structure: frozenset[str] = frozenset()

    @property
    def folders(self) -> frozenset[str]:
        return self.reported | self.structure

    def existing(self) -> WatchSet:
        """The folders that still exist."""
        return WatchSet(
            reported=frozenset(filter(os.path.isdir, self.reported)),
            structure=frozenset(filter(os.path.isdir, self.structure)),
        )

    def __or__(self, other: WatchSet) -> WatchSet:
        reported = self.reported | other.reported
        return WatchSet(reported=reported, structure=(self.structure | other.structure) - reported)


def factory_home() -> Path:
    """The factory's state folder in Pi's agent folder, resolved on every call."""
    return pi_agent_dir() / "factory"


def _is_silent(path: str) -> bool:
    """Whether a change of the file *path* shows in no view: a temporary or derived file, or a lock no runner holds."""
    is_lock = path.endswith(_LOCK_ENDINGS)
    is_other_lock = is_lock and _RUNNER_LOCK.search(path) is None
    return is_other_lock or path.endswith(_DERIVED_SUFFIXES)


def _is_transcript_write(path: str) -> bool:
    """Whether a write of *path* only tells that an agent's transcript grew: the file itself or its activity marker."""
    return _TRANSCRIPT.search(path) is not None or _ACTIVITY_MARKER.search(path) is not None


def _is_inside(path: str, roots: tuple[str, ...]) -> bool:
    return any(path == root or path.startswith(root + os.sep) for root in roots)


def _subfolders(folder: str) -> Iterator[os.DirEntry[str]]:
    """The folders in *folder*, symlinked ones included; none when it vanished or cannot be read."""
    try:
        with os.scandir(folder) as entries:
            yield from [entry for entry in entries if entry.is_dir()]
    except OSError:
        return


def _factory_folders(starts: Iterable[str], factory_root: str, allowed_roots: tuple[str, ...]) -> set[str]:
    """Every folder from *starts* down but the skipped ones, following symlinks only into *allowed_roots*."""
    skipped = {os.path.join(factory_root, name) for name in _SKIPPED_FACTORY_FOLDERS}
    found: set[str] = set()
    pending = list(starts)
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


def _store_folders(real_store: str) -> WatchSet:
    """The memory store's own folders to watch: its brainstorm logs and where one can appear."""
    reported: set[str] = set()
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
    return WatchSet(reported=frozenset(reported), structure=frozenset(structure))


def scan_below(starts: Iterable[str], factory_root: Path, store_root: Path) -> WatchSet:
    """The folders to watch at and below the real paths *starts*, and the memory store's own, which are few."""
    real_factory = os.path.realpath(factory_root)
    real_store = os.path.realpath(store_root)
    allowed_roots = (real_factory, real_store)
    walked = [start for start in starts if _is_inside(start, allowed_roots) and os.path.isdir(start)]
    reported = _factory_folders(walked, real_factory, allowed_roots)
    return WatchSet(reported=frozenset(reported)) | _store_folders(real_store)


def scan(factory_root: Path, store_root: Path) -> WatchSet:
    """The folders to watch now, as real paths; a missing root contributes none."""
    return scan_below([os.path.realpath(factory_root)], factory_root, store_root)


def _added_folders(batch: set[tuple[Change, str]]) -> set[str]:
    return {path for change, path in batch if change is Change.added and os.path.isdir(path)}


def _walk_starts(added: set[str], watch_set: WatchSet) -> set[str]:
    """The real paths of the *added* folders whose subtree a full scan would walk."""
    return {
        os.path.realpath(path) for path in added
        if (parent := os.path.dirname(path)) in watch_set.reported and not parent.endswith(_BRAINSTORM_LOGS)
    }


def _unwatched(watch_set: WatchSet, found: WatchSet, added: set[str]) -> frozenset[str]:
    """The folders in *found* a watch of *watch_set* misses: new ones, and *added* ones created again under their path."""
    if not found.folders:
        return frozenset()
    added_again = {os.path.realpath(path) for path in added}
    return (found.folders - watch_set.folders) | (found.folders & added_again)


def _start_watch(watch_set: WatchSet, stop: threading.Event) -> Generator[set[tuple[Change, str]]]:
    """A watch of the folders of *watch_set*, which must exist; it stands once it gave its first batch."""
    return watch(
        *sorted(watch_set.folders), watch_filter=None, debounce=BATCH_MS, stop_event=stop, recursive=False,
        rust_timeout=IDLE_ANSWER_MS, yield_on_timeout=True,
    )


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
        return scan(*self._roots())

    def _roots(self) -> tuple[Path, Path]:
        return self._factory_root or factory_home(), self._store_root or memory_store_root()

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
        """Body of the watch thread: watch the scanned folders and those added to them, until *stop* is set."""
        while not stop.is_set():
            watch_set = self.watch_set()
            if not watch_set.folders:
                stop.wait(RETRY_SECONDS)
                continue
            try:
                self._follow(watch_set, loop, stop)
            except OSError:
                log.warning("Watching the factory's state failed, scanning again in %s s", RETRY_SECONDS, exc_info=True)
                stop.wait(RETRY_SECONDS)

    def _follow(self, watch_set: WatchSet, loop: asyncio.AbstractEventLoop, stop: threading.Event) -> None:
        """Watch the fully scanned *watch_set*, replacing the watch whenever it misses a folder, until *stop* is set."""
        watch_set = watch_set.existing()
        batches = _start_watch(watch_set, stop)
        batch = next(batches, None)
        self._post_catch_up(loop)
        # Any folder may have appeared before the first watch stood.
        found = self.watch_set()
        added: set[str] = set()
        while batch is not None:
            self._post_changes(loop, watch_set, batch)
            added |= _added_folders(batch)
            if added:
                found |= scan_below(_walk_starts(added, watch_set), *self._roots())
            unwatched = _unwatched(watch_set, found, added)
            if not unwatched:
                found, added = WatchSet(), set()
                batch = next(batches, None)
                continue
            watch_set = (watch_set | found).existing()
            replaced, batches = batches, _start_watch(watch_set, stop)
            batch = next(batches, None)
            added = _added_folders(next(replaced, set()))
            replaced.close()
            self._post_catch_up(loop)
            # What was created in the unwatched folders before the new watch stood caused no event.
            found = scan_below(unwatched & found.reported, *self._roots())

    def _post_catch_up(self, loop: asyncio.AbstractEventLoop) -> None:
        self._post(loop, partial(self._changed, loop, has_transcript_write=False, has_other_change=True))

    def _post_changes(
        self, loop: asyncio.AbstractEventLoop, watch_set: WatchSet, batch: set[tuple[Change, str]],
    ) -> None:
        """Post the notice of *batch*, if it holds a change a view shows."""
        reported = [path for _change, path in batch if os.path.dirname(path) in watch_set.reported and not _is_silent(path)]
        if not reported:
            return
        has_transcript_write = any(_is_transcript_write(path) for path in reported)
        has_other_change = not all(_is_transcript_write(path) for path in reported)
        self._post(loop, partial(self._changed, loop, has_transcript_write, has_other_change))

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
