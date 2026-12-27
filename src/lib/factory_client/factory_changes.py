"""Notices that the factory's state changed on disk, for `WS /api/factory/changes` (contract change-topics).

Views of the factory read again on such a notice instead of polling. A notice carries topics, so a view of one subject
(an agent's session, the decided list, the release state) reads only when its own changed; the lists read on every one.

- Topics come from the changed paths alone (`_topics_of`). A path it does not know, and the catch-up of a new watch,
  make a notice without topics, "everything may have changed": a missing topic would freeze a view without any error.
  A new folder or file of the factory home belongs into `_HOME_ENTRY_TOPICS`, else each change of it wakes every view

- Watched: the factory's state folder (records, runner locks, task sessions) and the memory-store targets of its
  symlinks (wave folders), plus the brainstorm logs of the memory stores (`<store root>/*/brainstorm/run/`)
- Not watched, so a later change must not widen it: the factory's `releases` (installed factory builds, tens of
  thousands of folders, no state), its `cache` (derived), its `run-facts` (measurements no view reads, written all the
  time), its `gate-progress` (rewritten every second of a landing, polled with the workspace) and any symlink leading
  outside the factory folder and the memory store (the `*.cwd` links into worktrees:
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
- Notices are throttled: the first change opens a window of `WINDOW_SECONDS`, its end notifies every listener once, with
  the topics of all its changes. Agents' transcripts grow all the time and are not held back further: the clients' list
  reads rest by themselves
- The markers `thread-activity/<session id>` and `thread-news/<session id>` tell of news of an agent thread, whose own
  session file lies outside the watched folders
- The folders are resolved at every scan (`config.pi_agent_dir`, `config.memory_store_root`), unless given to the watch
- One watch per process, shared by every listener: it starts with the first and stops after the last

Works with `backend.routes.factory` (the socket) and `watchfiles` (the watch thread).
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from functools import partial, reduce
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
# Without any folder to watch yet, or after a watch error, the scan is tried again this often.
RETRY_SECONDS = 5.0
# How long the watch waits for more events before it hands a batch over; the window throttles further.
BATCH_MS = 50
# A new watch that sees no event catches up after this long: `watch` tells only by its first answer that it stands.
IDLE_ANSWER_MS = 200

_SKIPPED_FACTORY_FOLDERS = ("releases", "cache", "run-facts", "gate-progress")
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
# The output of a promotion or a land hook, which no view shows.
_UNSHOWN_LOG = re.compile(r"/(promotions|land-hooks)/[^/]+\.log$")

# What tells of an agent's session, its id the one group that matches: Pi's session file `<timestamp>_<session id>.jsonl`,
# the costs of side questions, and the markers.
_SESSION_FILE = re.compile(
    r"/\d{4}-\d\d-\d\dT[\d-]+Z_([^/]+)\.jsonl$"
    r"|/([^/]+)\.btw\.jsonl$"
    r"|/thread-(?:activity|news)/([^/]+)$"
)
# `<id>` or `<id>.<suffix>`, the id of a task or a wave.
_RECORD_NAME = re.compile(r"([0-9a-f-]{36})(?:\..+)?")
_SHORT_WAVE_ID_LENGTH = 8
_SHORT_WAVE_ID = re.compile(r"[0-9a-f-]{8}")
# Known entries of the factory home that no view follows on their own.
_UNFOLLOWED_HOME_ENTRIES = (
    "agent-threads", "agents", "agents.yaml", "app-claims", "architects", "cache", "core-budget", "deps",
    "engine-sessions", "explainers", "gate-progress", "gates-slots", "handoffs", "homes", "landings", "locks", "message-claims.jsonl",
    "message-marks", "messages", "models.yaml", "notified.jsonl", "notified.state.json", "pi-slots", "planner",
    "preview-slots", "proofs", "reading-folders", "releases", "repos", "run-facts", "scouts", "sessions",
    "settings-migration.md", "supervisors", "target-syncs", "test-slots", "threads", "tool-failures.jsonl", "tool-server",
)
# The topic of everything in an entry of the factory home; `tasks`, `waves` and `homes` hold topics of their own.
_HOME_ENTRY_TOPICS = {
    **dict.fromkeys(_UNFOLLOWED_HOME_ENTRIES, "other"),
    **dict.fromkeys(("promotions", "land-hooks"), "release"),
    **dict.fromkeys(("workspaces", "workspace-lands", "workspace-reviews"), "workspace"),
    **dict.fromkeys(("brainstorms", "brainstorm-sessions"), "brainstorm"),
    "decisions": "decisions",
}

# None: everything may have changed.
type Topics = frozenset[str] | None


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
    """Whether a change of *path* shows in no view: a temporary or derived file, an unshown log, a lock no runner holds."""
    is_lock = path.endswith(_LOCK_ENDINGS)
    is_other_lock = is_lock and _RUNNER_LOCK.search(path) is None
    return is_other_lock or path.endswith(_DERIVED_SUFFIXES) or _UNSHOWN_LOG.search(path) is not None


def _is_inside(path: str, roots: tuple[str, ...]) -> bool:
    return any(path == root or path.startswith(root + os.sep) for root in roots)


def _topics_of(path: str, real_factory: str, real_store: str) -> Topics:
    """The topics of a change of the real path *path*, None when it is of no known kind."""
    session_file = _SESSION_FILE.search(path)
    if session_file is not None and session_file.lastindex is not None:
        return frozenset({f"session:{session_file[session_file.lastindex]}"})
    if _is_inside(path, (real_factory,)):
        return _factory_topics(os.path.relpath(path, real_factory).split(os.sep))
    if _is_inside(path, (real_store,)):
        return _store_topics(os.path.relpath(path, real_store).split(os.sep))
    return None


def _factory_topics(parts: list[str]) -> Topics:
    """The topics of the path *parts* below the factory home."""
    entry, *below = parts
    if entry in ("tasks", "waves"):
        return _record_topics(entry, below[0]) if below else None
    if entry == "homes" and (wave_topics := _wave_home_topics(below)):
        return wave_topics
    topic = _HOME_ENTRY_TOPICS.get(entry)
    return None if topic is None else frozenset({topic})


def _record_topics(entry: str, name: str) -> Topics:
    """The topics of *name* in the folder `tasks` or `waves`."""
    if name == "index":
        return frozenset({"other"})
    record = _RECORD_NAME.fullmatch(name)
    if record is None:
        return None
    record_id = record[1]
    topic = f"task:{record_id}" if entry == "tasks" else f"wave:{record_id[:_SHORT_WAVE_ID_LENGTH]}"
    # Whether a promotion may start depends on what runs.
    is_runner_lock = name == f"{record_id}.lock"
    return frozenset({topic, "release"} if is_runner_lock else {topic})


def _store_topics(parts: list[str]) -> Topics:
    """The topics of the path *parts* below the memory store: a wave home or a brainstorm log."""
    if parts[2:4] == ["run", "waves"]:
        return _wave_home_topics(parts[4:]) or None
    if parts[1:3] == ["brainstorm", "run"]:
        return frozenset({"brainstorm"})
    return None


def _wave_home_topics(parts: list[str]) -> frozenset[str]:
    """The wave of `<tag segments>/<short wave id>/...`; a tag segment that looks like an id only adds a topic."""
    return frozenset(f"wave:{part}" for part in parts if _SHORT_WAVE_ID.fullmatch(part))


def _union(one: Topics, other: Topics) -> Topics:
    return None if one is None or other is None else one | other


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
    ) -> None:
        self._factory_root = factory_root
        self._store_root = store_root
        self._window_seconds = window_seconds
        self._listeners: set[Callable[[Topics], None]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop = threading.Event()
        self._next_notice: asyncio.TimerHandle | None = None
        self._next_topics: Topics = frozenset()

    def watch_set(self) -> WatchSet:
        """The folders to watch now: below the given roots, else below the machine's."""
        return scan(*self._roots())

    def _roots(self) -> tuple[Path, Path]:
        return self._factory_root or factory_home(), self._store_root or memory_store_root()

    def listen(self, listener: Callable[[Topics], None]) -> Callable[[], None]:
        """Run *listener* with the topics of every notice until the returned function is called; call from the event loop."""
        self._listeners.add(listener)
        if self._loop is None:
            self._start()
        return lambda: self._unlisten(listener)

    def _unlisten(self, listener: Callable[[Topics], None]) -> None:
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
        self._next_topics = frozenset()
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
        self._post(loop, partial(self._changed, loop, None))

    def _post_changes(
        self, loop: asyncio.AbstractEventLoop, watch_set: WatchSet, batch: set[tuple[Change, str]],
    ) -> None:
        """Post the notice of *batch*, if it holds a change a view shows."""
        reported = [path for _change, path in batch if os.path.dirname(path) in watch_set.reported and not _is_silent(path)]
        if not reported:
            return
        factory_root, store_root = self._roots()
        real_factory, real_store = os.path.realpath(factory_root), os.path.realpath(store_root)
        topics = reduce(_union, (_topics_of(path, real_factory, real_store) for path in reported))
        self._post(loop, partial(self._changed, loop, topics))

    @staticmethod
    def _post(loop: asyncio.AbstractEventLoop, call: Callable[[], None]) -> None:
        # The loop is closed when the process shuts down under a running watch, nothing is left to tell
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(call)

    def _changed(self, loop: asyncio.AbstractEventLoop, topics: Topics) -> None:
        """Add *topics* to the notice at the end of the window, which the first change opens."""
        # A watch ended by the last listener leaving may still post: it belongs to no current watch.
        is_current_watch = loop is self._loop
        if not is_current_watch:
            return
        self._next_topics = _union(self._next_topics, topics)
        if self._next_notice is None:
            self._next_notice = loop.call_later(self._window_seconds, self._notify)

    def _notify(self) -> None:
        self._next_notice = None
        topics, self._next_topics = self._next_topics, frozenset()
        for listener in list(self._listeners):
            listener(topics)
