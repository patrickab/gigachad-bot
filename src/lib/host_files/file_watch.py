"""Live reports of changed files: a replaceable set of files and folders watched with `watchfiles`.

A file is watched through its parent folder (non-recursive), so a save that writes a temp file and renames it over the
target is seen, a watch on the file itself would stay on the replaced inode. Folders are watched recursively without LaTeX
build output, `.git` and `node_modules`. Created, modified, moved-in and deleted files are all reported, once per
debounce window, as the absolute path the caller registered.

Every folder has a watch of its own, which runs on while the set changes around it: starting one walks its whole tree and
holds the GIL, and stopping one drops its unfinished debounce window. A path is therefore reported once, changed or not and a
folder by its own path, when it joins a watch: what was written before that nobody saw.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
import contextlib
from dataclasses import dataclass, field
from functools import partial
import logging
import os
from pathlib import Path
import threading
from typing import TYPE_CHECKING, NamedTuple

from watchfiles import Change, watch

from lib.host_files.latex import is_build_output

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Iterator

    from watchfiles.main import FileChange

log = logging.getLogger(__name__)

DEBOUNCE_MS = 100
# A quiet watch yields an empty batch this often, the first one shows that it runs
QUIET_BATCH_MS = 100
_SKIPPED_FOLDERS = frozenset({".git", "node_modules"})
_EDITOR_SCRATCH_SUFFIXES = (".swp", ".swo", "~")
# Neovim writes this file into a folder to test that it can write there
_EDITOR_SCRATCH_NAMES = frozenset({"4913"})


def _is_editor_scratch(path: Path) -> bool:
    """Whether *path* is a file an editor creates while saving, not a file of the user."""
    return path.name in _EDITOR_SCRATCH_NAMES or path.name.endswith(_EDITOR_SCRATCH_SUFFIXES)


def _reported_in_folder(change: Change, path: str) -> bool:
    """Whether a change below a watched folder is a file to report: no folder, build output, editor scratch or skipped path."""
    target = Path(path)
    if not _SKIPPED_FOLDERS.isdisjoint(target.parts) or is_build_output(target) or _is_editor_scratch(target):
        return False
    return change is Change.deleted or not target.is_dir()


class _WatchedFolder(NamedTuple):
    path: str
    is_recursive: bool


@dataclass(eq=False)
class _FolderWatch:
    """The running watch of one folder and the *followed* paths it reports for, which change while it runs."""

    folder: _WatchedFolder
    followed: frozenset[str]
    ended: asyncio.Future[None]
    stop: threading.Event = field(default_factory=threading.Event)
    is_running: bool = False

    def reports(self, change: Change, path: str) -> bool:
        return _reported_in_folder(change, path) if self.folder.is_recursive else path in self.followed

    def still_follows(self, path: str) -> bool:
        return not self.stop.is_set() and (self.folder.is_recursive or path in self.followed)


def _paths_by_watched_folder(files: set[str], folders: set[str]) -> dict[_WatchedFolder, frozenset[str]]:
    """The folders to watch, each with the followed paths it reports for, every path in exactly one of them."""

    def outermost_folder(path: str) -> str | None:
        """The highest of *folders* that is *path* or holds it."""
        return next((str(parent) for parent in reversed([Path(path), *Path(path).parents]) if str(parent) in folders), None)

    paths: defaultdict[_WatchedFolder, set[str]] = defaultdict(set)
    for folder in folders:
        paths[_WatchedFolder(outermost_folder(folder) or folder, is_recursive=True)].add(folder)
    for file in files - folders:
        around = outermost_folder(file)
        if around and _reported_in_folder(Change.modified, file):
            paths[_WatchedFolder(around, is_recursive=True)].add(file)
        else:
            paths[_WatchedFolder(str(Path(file).parent), is_recursive=False)].add(file)
    return {folder: frozenset(followed) for folder, followed in paths.items()}


def _folders_around_unreadable(root: str) -> list[str]:
    """*root* and the subfolders to name beside it, so that together their watches reach every readable folder.

    The recursive walk of a watch ends at the first unreadable folder. Every folder with an unreadable one somewhere below
    has its subfolders named, so each of them is walked by itself.
    """
    interrupted: set[Path] = set()
    for parent, subfolders, _files in os.walk(root):
        if not all(os.access(os.path.join(parent, name), os.R_OK) for name in subfolders):
            interrupted.update(folder for folder in (Path(parent), *Path(parent).parents) if folder.is_relative_to(root))
    return [root, *sorted(str(entry) for folder in interrupted for entry in folder.iterdir() if os.path.isdir(entry))]


def _batches(folder: _WatchedFolder, stop: threading.Event) -> Iterator[set[FileChange]]:
    """The changes in *folder* until *stop* is set, unfiltered, with an empty batch whenever it is quiet."""
    watch_paths = partial(
        watch,
        watch_filter=None,  # its filter holds back a batch without accepted changes, which would delay the first one
        debounce=DEBOUNCE_MS,
        rust_timeout=QUIET_BATCH_MS,
        yield_on_timeout=True,
        stop_event=stop,
        recursive=folder.is_recursive,
    )
    try:
        yield from watch_paths(folder.path, ignore_permission_denied=False)
    except PermissionError:  # raised only while the watch is set up, before its first batch
        log.warning("Watching %s without the folders in it that may not be read", folder.path)
        yield from watch_paths(*_folders_around_unreadable(folder.path), ignore_permission_denied=True)


class FileWatcher:
    """Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole.

    Every watch blocks a thread of its own, started here and never taken from the event loop's executor or anyio's shared
    pool, which sync routes depend on. A watch ends within a polling step of its folder leaving the set or `close`.
    """

    def __init__(self, on_change: Callable[[str], Awaitable[None]]) -> None:
        self._on_change = on_change
        self._loop = asyncio.get_running_loop()
        self._reports: asyncio.Queue[tuple[_FolderWatch, list[str]]] = asyncio.Queue()
        self._watches: dict[_WatchedFolder, _FolderWatch] = {}
        self._ended: list[asyncio.Future[None]] = []
        self._delivery = asyncio.create_task(self._deliver())

    def replace(self, files: Iterable[Path], folders: Iterable[Path]) -> None:
        """Watch exactly the absolute *files* and *folders* from now on, a path that left the set reports nothing more.

        The folders of the files and the folders themselves must exist, one that vanished later is logged and not watched.
        A file below a watched folder is reported once, by the folder's watch, unless that watch skips it (build output).
        A folder that stays keeps its watch. Every path that is new in a watch is reported once that watch runs, changed or
        not: a new path, and one that moved to another watch because the folders around it changed.
        """
        paths_by_folder = _paths_by_watched_folder({str(file) for file in files}, {str(folder) for folder in folders})
        for folder in self._watches.keys() - paths_by_folder.keys():
            self._watches.pop(folder).stop.set()
        for folder, paths in paths_by_folder.items():
            current = self._watches.get(folder)
            if current is None or current.ended.done():
                self._watches[folder] = self._start(folder, paths)
            else:
                self._follow(current, paths)

    async def close(self) -> None:
        """Stop watching and wait until every watch has ended."""
        for folder_watch in self._watches.values():
            folder_watch.stop.set()
        self._delivery.cancel()
        await asyncio.gather(self._delivery, *self._ended, return_exceptions=True)

    def _start(self, folder: _WatchedFolder, paths: frozenset[str]) -> _FolderWatch:
        folder_watch = _FolderWatch(folder, paths, ended=self._loop.create_future())
        self._ended = [future for future in self._ended if not future.done()] + [folder_watch.ended]
        threading.Thread(target=self._watch, args=(folder_watch,), name="file-watch", daemon=True).start()
        return folder_watch

    def _follow(self, folder_watch: _FolderWatch, paths: frozenset[str]) -> None:
        """Let a started watch report for *paths* from now on, and report the new ones."""
        added = paths - folder_watch.followed
        # Set before `is_running` is read, the watch's thread goes the other way round: one of the two reports the new paths
        folder_watch.followed = paths
        if added and folder_watch.is_running:
            self._reports.put_nowait((folder_watch, sorted(added)))

    def _watch(self, folder_watch: _FolderWatch) -> None:
        """Body of a watch thread: queue the followed paths once it watches, then the changed paths, until it is stopped."""
        folder = folder_watch.folder
        try:
            for batch in _batches(folder, folder_watch.stop):
                paths = {path for change, path in batch if folder_watch.reports(change, path)}
                if not folder_watch.is_running:
                    folder_watch.is_running = True
                    paths |= folder_watch.followed
                if paths:
                    self._post(self._reports.put_nowait, (folder_watch, sorted(paths)))
                if (Change.deleted, folder.path) in batch:
                    return  # nothing more comes, even when the folder is created again: the next `replace` starts a new watch
        except OSError:
            log.warning("Watching %s failed", folder.path, exc_info=True)
        finally:
            self._post(folder_watch.ended.set_result, None)

    def _post(self, call: Callable[..., object], *args: object) -> None:
        # The loop is closed when the process shuts down under a running watch, nothing is left to tell
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(call, *args)

    async def _deliver(self) -> None:
        while True:
            folder_watch, paths = await self._reports.get()
            for path in paths:
                if folder_watch.still_follows(path):
                    await self._on_change(path)
