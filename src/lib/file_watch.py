"""Live reports of changed files: a replaceable set of files and folders watched with `watchfiles`.

A file is watched through its parent folder (non-recursive), so a save that writes a temp file and renames it over the
target is seen, a watch on the file itself would stay on the replaced inode. Folders are watched recursively without LaTeX
build output, `.git` and `node_modules`. Created, modified, moved-in and deleted files are all reported, once per
debounce window, as the absolute path the caller registered. A path that stays watched when the set is replaced is reported
once more, a folder by its own path: the stopped watch drops the changes of its unfinished debounce window.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path
import threading
from typing import TYPE_CHECKING

from watchfiles import Change, watch

from lib.latex import is_build_output

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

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


def _is_below(path: str, folders: Iterable[str]) -> bool:
    """Whether *path* lies inside one of *folders*, at any depth."""
    parents = {str(parent) for parent in Path(path).parents}
    return not parents.isdisjoint(folders)


class FileWatcher:
    """Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole.

    Every watch blocks a thread of its own, started here and never taken from the event loop's executor or anyio's shared
    pool, which sync routes depend on. A watch ends within a polling step of its set being replaced or closed.
    """

    def __init__(self, on_change: Callable[[str], Awaitable[None]]) -> None:
        self._on_change = on_change
        self._loop = asyncio.get_running_loop()
        self._reports: asyncio.Queue[tuple[threading.Event, list[str]]] = asyncio.Queue()
        self._stop = threading.Event()
        self._requested: frozenset[str] = frozenset()
        self._ended: list[asyncio.Future[None]] = []
        self._delivery = asyncio.create_task(self._deliver())

    def replace(self, files: Iterable[Path], folders: Iterable[Path]) -> None:
        """Watch exactly the absolute *files* and *folders* from now on, a path that left the set reports nothing more.

        The folders of the files and the folders themselves must exist, one that vanished later is logged and not watched.
        A file below a watched folder is reported once, by the folder's watch, unless that watch skips it (build output).
        Every path that was in the previous set too is reported once its new watch runs, changed or not.
        """
        self._stop.set()
        stop = self._stop = threading.Event()
        requested_files = {str(file) for file in files}
        watched_folders = {str(folder) for folder in folders}
        requested = frozenset(requested_files | watched_folders)
        kept = requested & self._requested
        self._requested = requested
        watched_files = frozenset(
            path for path in requested_files
            if not (_is_below(path, watched_folders) and _reported_in_folder(Change.modified, path))
        )
        file_folders = {str(Path(file).parent) for file in watched_files}
        if file_folders:
            self._start(stop, file_folders, lambda _change, path: path in watched_files, kept & watched_files, recursive=False)
        if watched_folders:
            self._start(stop, watched_folders, _reported_in_folder, kept - watched_files, recursive=True)

    async def close(self) -> None:
        """Stop watching and wait until every watch has ended."""
        self._stop.set()
        self._delivery.cancel()
        await asyncio.gather(self._delivery, *self._ended, return_exceptions=True)

    def _start(
        self,
        stop: threading.Event,
        folders: set[str],
        accepts: Callable[[Change, str], bool],
        kept: frozenset[str],
        *,
        recursive: bool,
    ) -> None:
        ended = self._loop.create_future()
        self._ended = [future for future in self._ended if not future.done()] + [ended]
        arguments = (stop, folders, accepts, kept, recursive, ended)
        threading.Thread(target=self._watch, args=arguments, name="file-watch", daemon=True).start()

    def _watch(
        self,
        stop: threading.Event,
        folders: set[str],
        accepts: Callable[[Change, str], bool],
        kept: frozenset[str],
        recursive: bool,
        ended: asyncio.Future[None],
    ) -> None:
        """Body of a watch thread: queue the *kept* paths once it watches, then the changed paths, until *stop* is set."""
        # Filtered here, not by `watch`: it holds back a batch without accepted changes, which would delay the kept paths
        batches = watch(
            *sorted(folders),
            watch_filter=None,
            debounce=DEBOUNCE_MS,
            rust_timeout=QUIET_BATCH_MS,
            yield_on_timeout=True,
            stop_event=stop,
            recursive=recursive,
        )
        unreported = kept
        try:
            for batch in batches:
                changed = {path for change, path in batch if accepts(change, path)}
                if paths := sorted(changed | unreported):
                    self._post(self._reports.put_nowait, (stop, paths))
                unreported = frozenset()
        except OSError:
            log.warning("Watching %s failed", sorted(folders), exc_info=True)
        finally:
            self._post(ended.set_result, None)

    def _post(self, call: Callable[..., object], *args: object) -> None:
        # The loop is closed when the process shuts down under a running watch, nothing is left to tell
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(call, *args)

    async def _deliver(self) -> None:
        while True:
            stop, paths = await self._reports.get()
            for path in paths:
                if not stop.is_set():
                    await self._on_change(path)
