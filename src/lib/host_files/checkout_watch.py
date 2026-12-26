"""Live reports of git checkouts whose state changed: files changed, added or removed against HEAD, a commit, a branch switch.

Built for the sidebar, which shows that state of whole repositories. `file_watch` reports single files and walks a folder's
whole tree. Here only the folders git does not ignore are watched, each by itself, plus what git writes on a commit: a
repository with 8,000 folders of dependencies costs a few hundred watches.

- A change on disk only makes the watch ask git. A checkout is reported when git's answer differs from the one before, so
  ignored files and further saves of a changed file report nothing
- Bursts are bundled, and after every look the watch rests: a slow repository is asked less often
- Every checkout is reported once when its watch runs: what changed between the reader's last look and then nobody saw
- While git does not answer (a timeout, a folder that is gone or outside a repository) the watch tries again, ever less often
- A checkout with more than `MAX_FOLDERS` folders is not watched: the user's other programs share the system's limit of watches
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import TYPE_CHECKING

from watchfiles import Change, watch
from watchfiles._rust_notify import WatchfilesRustInternalError

from lib.foundation.git import GitError, git_text, run_git

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

log = logging.getLogger(__name__)

DEBOUNCE_MS = 200
# The rest after a look at git, and how many times as long as the look it lasts at least
REST_SECONDS = 1.0
REST_PER_LOOK = 10
# The wait after a failure, doubled with each further one up to the longest
RETRY_SECONDS = 1.0
LONGEST_RETRY_SECONDS = 60.0
MAX_COUNTED_FAILURES = 10
# Ten times what a large repository has
MAX_FOLDERS = 5000


class _TooManyFolders(Exception):
    """A checkout has more than `MAX_FOLDERS` folders to watch."""


def _listed(checkout: Path, *options: str) -> list[str]:
    listing = git_text(checkout, "ls-files", "--exclude-standard", "-z", *options, errors="surrogateescape")
    return [path for path in listing.split("\0") if path]


def _subfolders(folder: Path) -> list[Path]:
    """The folders in *folder*, none in a repository of its own: git tells of that only that it is there."""
    try:
        entries = list(os.scandir(folder))
    except OSError:  # gone meanwhile, or not readable
        return []
    if any(entry.name == ".git" for entry in entries):
        return []
    return [Path(entry) for entry in entries if entry.is_dir(follow_symlinks=False)]


def _without_ignored(checkout: Path, folders: list[Path]) -> list[Path]:
    paths = "\0".join(map(str, folders))
    answer = run_git(checkout, "check-ignore", "-z", "--stdin", stdin=paths, check=False, errors="surrogateescape")
    if answer.returncode > 1:  # 1: none of them is ignored; above: git answers for none because of one, e.g. in a submodule
        if len(folders) == 1:
            log.debug("Not watching %s: %s", folders[0], answer.stderr.strip())
            return []
        half = len(folders) // 2
        return _without_ignored(checkout, folders[:half]) + _without_ignored(checkout, folders[half:])
    return sorted(set(folders) - {Path(path) for path in answer.stdout.split("\0") if path})


def _untracked_folders(checkout: Path) -> set[Path]:
    """Every folder without a tracked file that git does not ignore, empty ones included: no file names those.

    Asked level by level, so a folder that ignores its own content (an environment of pixi or uv) is not walked.
    """
    level = [checkout / path for path in _listed(checkout, "--others", "--directory") if path.endswith("/")]
    folders = set(level)
    while level := [subfolder for folder in level for subfolder in _subfolders(folder)]:
        level = _without_ignored(checkout, level)
        folders.update(level)
        if len(folders) > MAX_FOLDERS:
            raise _TooManyFolders
    return folders


def _is_utf8(folder: Path) -> bool:
    """Whether watchfiles can watch *folder*: one path it cannot take would end the watch of all."""
    try:
        str(folder).encode()
    except UnicodeEncodeError:
        return False
    return True


def _watched_folders(checkout: Path) -> set[Path]:
    """The folders whose direct entries tell every change of the state of *checkout*."""
    folders = {checkout}
    for path in _listed(checkout, "--cached", "--others"):
        parent = (checkout / path).parent
        while parent not in folders:
            folders.add(parent)
            parent = parent.parent
    folders |= _untracked_folders(checkout)
    git_dir, common_dir = git_text(checkout, "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir").splitlines()
    branches = {Path(parent) for parent, _folders, _files in os.walk(Path(common_dir) / "refs" / "heads")}
    folders |= {Path(git_dir), Path(common_dir)} | branches
    if len(folders) > MAX_FOLDERS:
        raise _TooManyFolders
    return {folder for folder in folders if _is_utf8(folder) and folder.is_dir()}


def _state(checkout: Path) -> str:
    """What a reader shows of *checkout*: its changed files, its commit and the branches it may be ahead of or behind."""
    options = ("--porcelain=v2", "--branch", "--untracked-files=all", "-z")
    status = git_text(checkout, "status", *options, "--", ".", errors="surrogateescape")
    return status + git_text(checkout, "for-each-ref", "refs/heads")


def _moves_folders(change: Change, path: str, watched: set[Path]) -> bool:
    """Whether a change may leave the watched folders wrong: a folder came or went, or what is ignored changed."""
    target = Path(path)
    if target.name == ".gitignore":
        return True
    return target in watched if change is Change.deleted else change is Change.added and target.is_dir()


class _CheckoutWatch:
    """The watch of one checkout in a thread of its own, calling *report* from it until *stop* is set."""

    def __init__(self, checkout: Path, report: Callable[[], None], on_end: Callable[[], None]) -> None:
        self.stop = threading.Event()
        self._checkout = checkout
        self._report = report
        self._on_end = on_end
        self._shown: str | None = None
        self._failures = 0
        threading.Thread(target=self._run, name="checkout-watch", daemon=True).start()

    def _run(self) -> None:
        try:
            while not self.stop.is_set():
                try:
                    self._follow()
                except (GitError, subprocess.TimeoutExpired, OSError, WatchfilesRustInternalError) as error:
                    self._wait_after(error)
        except _TooManyFolders:
            log.warning("Not watching %s: it has more than %s folders", self._checkout, MAX_FOLDERS)
        except Exception:
            log.exception("Watching the checkout %s failed", self._checkout)
        finally:
            self._on_end()

    def _wait_after(self, error: Exception) -> None:
        is_expected = not self._checkout.is_dir() or "not a git repository" in str(error)
        if self._failures == 0 and not is_expected:
            log.warning("Watching the checkout %s failed, trying again: %s", self._checkout, error)
        self.stop.wait(min(RETRY_SECONDS * 2**self._failures, LONGEST_RETRY_SECONDS))
        self._failures = min(self._failures + 1, MAX_COUNTED_FAILURES)

    def _follow(self) -> None:
        """Report changes against the state shown last until the watched folders no longer fit."""
        started = time.monotonic()
        folders = _watched_folders(self._checkout)
        listing_seconds = time.monotonic() - started
        batches = watch(
            *folders, watch_filter=None, debounce=DEBOUNCE_MS, stop_event=self.stop, recursive=False,
            # The first batch, empty when nothing happened, tells that the watch runs
            rust_timeout=DEBOUNCE_MS, yield_on_timeout=True, ignore_permission_denied=True,
        )
        is_first = True
        for batch in batches:
            if not batch and not is_first:
                continue
            started = time.monotonic()
            state = _state(self._checkout)
            if state != self._shown:
                self._shown = state
                self._report()
            fits = not any(_moves_folders(change, path, folders) for change, path in batch)
            if is_first and fits:
                # A folder made after the listing and before the watch ran gave no event
                fits = _watched_folders(self._checkout) == folders
            look_seconds = time.monotonic() - started + (listing_seconds if is_first else 0)
            is_first = False
            self._failures = 0
            self.stop.wait(max(REST_SECONDS, REST_PER_LOOK * look_seconds))
            if not fits:
                return


class CheckoutWatcher:
    """Reports the changed checkouts of one watch set to *on_change*, by the paths the caller gave; `replace` swaps the set."""

    def __init__(self, on_change: Callable[[str], Awaitable[None]]) -> None:
        self._on_change = on_change
        self._loop = asyncio.get_running_loop()
        self._changed: asyncio.Queue[str] = asyncio.Queue()
        self._watches: dict[str, _CheckoutWatch] = {}
        self._ended: list[asyncio.Future[None]] = []
        self._delivery = asyncio.create_task(self._deliver())

    def replace(self, checkouts: Iterable[Path]) -> None:
        """Watch exactly the absolute folders *checkouts* from now on; one that stays keeps its watch."""
        wanted = {str(checkout) for checkout in checkouts}
        for checkout in self._watches.keys() - wanted:
            self._watches.pop(checkout).stop.set()
        for checkout in wanted - self._watches.keys():
            self._watches[checkout] = self._start(checkout)

    async def close(self) -> None:
        """Stop watching and wait until every watch has ended."""
        self.replace(())
        self._delivery.cancel()
        await asyncio.gather(self._delivery, *self._ended, return_exceptions=True)

    def _start(self, checkout: str) -> _CheckoutWatch:
        ended = self._loop.create_future()
        self._ended = [future for future in self._ended if not future.done()] + [ended]
        return _CheckoutWatch(
            Path(checkout),
            report=lambda: self._post(self._changed.put_nowait, checkout),
            on_end=lambda: self._post(ended.set_result, None),
        )

    def _post(self, call: Callable[..., object], *args: object) -> None:
        # The loop is closed when the process shuts down under a running watch, nothing is left to tell
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(call, *args)

    async def _deliver(self) -> None:
        while True:
            checkout = await self._changed.get()
            if checkout in self._watches:
                await self._on_change(checkout)
