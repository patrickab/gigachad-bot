"""Live reports of git checkouts: a changed state (files against HEAD, a commit, a branch switch) or a changed file saved again.

Built for readers that show that state of whole repositories, as the sidebar does, or the changes themselves. `file_watch`
reports single files and walks a folder's whole tree. Here only the folders git does not ignore are watched, each by itself,
plus what git writes on a commit: a repository with 8,000 folders of dependencies costs a few hundred watches.

- A change on disk only makes the watch ask git. A look reports `CHANGED` when git's answer differs from the one before, else
  `SAVED` when the modification time or size of a file git lists as changed does. Ignored files report nothing
- Bursts are bundled, and after every look the watch rests: a slow repository is asked less often
- Every checkout is reported once when its watch runs: what changed between the reader's last look and then nobody saw
- While git does not answer (a timeout, a folder that is gone or outside a repository) the watch tries again, ever less often
- A checkout with more than `MAX_FOLDERS` folders is not watched and reported as `UNWATCHED`, once and last: the user's other
  programs share the system's limit of watches
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from enum import StrEnum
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
    from collections.abc import Awaitable, Callable, Iterable, Iterator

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
# By the kind of an entry of `git status --porcelain=v2`, the space-separated fields before its path
FIELDS_BEFORE_PATH = {"1": 8, "2": 9, "u": 10, "?": 1}
RENAMED_ENTRY = "2"


class CheckoutReport(StrEnum):
    """What the watch tells of a checkout."""

    CHANGED = "changed"
    SAVED = "saved"
    UNWATCHED = "unwatched"


@dataclass(frozen=True)
class _FileStamp:
    modified_ns: int
    size_bytes: int


@dataclass(frozen=True)
class _State:
    """What a reader shows of a checkout."""

    # The changed files, the commit and the branches the checkout may be ahead of or behind, as git words them
    git: str
    # Of each changed file in git's order, None for one that is gone
    file_stamps: tuple[_FileStamp | None, ...]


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


def _changed_paths(status: str) -> Iterator[str]:
    """The paths a `git status --porcelain=v2 -z` lists, relative to the repository's top."""
    entries = iter(status.split("\0"))
    for entry in entries:
        kind = entry[:1]
        if kind in FIELDS_BEFORE_PATH:
            yield entry.split(" ", FIELDS_BEFORE_PATH[kind])[-1]
        if kind == RENAMED_ENTRY:
            next(entries)  # the path it was renamed from, an entry of its own


def _file_stamp(file: Path) -> _FileStamp | None:
    try:
        status = file.lstat()
    except OSError:  # deleted, also meanwhile
        return None
    return _FileStamp(status.st_mtime_ns, status.st_size)


def _repository_top(checkout: Path) -> Path:
    """The work tree *checkout* lies in, found without asking git once more."""
    folder = checkout.resolve()
    for candidate in (folder, *folder.parents):
        if (candidate / ".git").exists():
            return candidate
    # An OSError, so that the watch tries again: the repository went away since git answered
    raise FileNotFoundError(f"No .git in {folder} or above it")


def _state(checkout: Path) -> _State:
    options = ("--porcelain=v2", "--branch", "--untracked-files=all", "-z")
    status = git_text(checkout, "status", *options, "--", ".", errors="surrogateescape")
    branches = git_text(checkout, "for-each-ref", "refs/heads")
    top = _repository_top(checkout)
    file_stamps = tuple(_file_stamp(top / path) for path in _changed_paths(status))
    return _State(status + branches, file_stamps)


def _moves_folders(change: Change, path: str, watched: set[Path]) -> bool:
    """Whether a change may leave the watched folders wrong: a folder came or went, or what is ignored changed."""
    target = Path(path)
    if target.name == ".gitignore":
        return True
    return target in watched if change is Change.deleted else change is Change.added and target.is_dir()


class _CheckoutWatch:
    """The watch of one checkout in a thread of its own, calling *report* from it until *stop* is set."""

    def __init__(self, checkout: Path, report: Callable[[CheckoutReport], None], on_end: Callable[[], None]) -> None:
        self.stop = threading.Event()
        self._checkout = checkout
        self._report = report
        self._on_end = on_end
        self._shown: _State | None = None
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
            self._report(CheckoutReport.UNWATCHED)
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
            if self._shown is None or state.git != self._shown.git:
                self._report(CheckoutReport.CHANGED)
            elif state.file_stamps != self._shown.file_stamps:
                self._report(CheckoutReport.SAVED)
            self._shown = state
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
    """Tells *on_report* of the checkouts of one watch set, by the paths the caller gave; `replace` swaps the set."""

    def __init__(self, on_report: Callable[[str, CheckoutReport], Awaitable[None]]) -> None:
        self._on_report = on_report
        self._loop = asyncio.get_running_loop()
        self._reports: asyncio.Queue[tuple[str, CheckoutReport]] = asyncio.Queue()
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
            report=lambda report: self._post(self._reports.put_nowait, (checkout, report)),
            on_end=lambda: self._post(ended.set_result, None),
        )

    def _post(self, call: Callable[..., object], *args: object) -> None:
        # The loop is closed when the process shuts down under a running watch, nothing is left to tell
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(call, *args)

    async def _deliver(self) -> None:
        while True:
            checkout, report = await self._reports.get()
            if checkout in self._watches:
                await self._on_report(checkout, report)
