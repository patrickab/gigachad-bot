"""Which changes of a git checkout the checkout watch reports, on real repositories and a real watch."""

import asyncio
from collections.abc import AsyncIterator, Callable
import contextlib
import os
from pathlib import Path
import subprocess
import threading

import pytest
from watchfiles._rust_notify import WatchfilesRustInternalError

from lib.foundation.git import GitError
from lib.host_files import checkout_watch
from lib.host_files.checkout_watch import CheckoutReport, CheckoutWatcher

# Longer than the debounce, git's answers and the shortened rest on a busy host: a silence this long means nothing more comes
QUIET_SECONDS = 0.6


@pytest.fixture(autouse=True)
def short_rest(monkeypatch):
    monkeypatch.setattr(checkout_watch, "REST_SECONDS", 0.05)
    monkeypatch.setattr(checkout_watch, "REST_PER_LOOK", 0)
    monkeypatch.setattr(checkout_watch, "LONGEST_RETRY_SECONDS", 0.05)


def git(folder: Path, *args: str) -> None:
    subprocess.run(["git", "-C", folder, "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True)


@pytest.fixture
def checkout(tmp_path) -> Path:
    path = tmp_path / "repo"
    (path / "src").mkdir(parents=True)
    (path / "src" / "a.txt").write_text("a")
    (path / ".gitignore").write_text("node_modules/\n*.log\n")
    (path / "node_modules" / "dependency").mkdir(parents=True)
    git(path, "init", "-b", "main")
    git(path, "add", ".")
    git(path, "commit", "-m", "first")
    return path


Reports = asyncio.Queue[tuple[str, CheckoutReport]]


def reporting_watcher() -> tuple[CheckoutWatcher, Reports]:
    reports: Reports = asyncio.Queue()
    return CheckoutWatcher(lambda path, report: reports.put((path, report))), reports


@contextlib.asynccontextmanager
async def watched(*checkouts: Path) -> AsyncIterator[tuple[CheckoutWatcher, Reports]]:
    """A watcher whose watches run: each has reported its checkout once."""
    watcher, reports = reporting_watcher()
    try:
        watcher.replace(checkouts)
        first = {await asyncio.wait_for(reports.get(), 10) for _ in checkouts}
        assert first == {(str(checkout), CheckoutReport.CHANGED) for checkout in checkouts}
        yield watcher, reports
    finally:
        await watcher.close()


async def reports_after(reports: Reports, change: Callable[[], object]) -> list[CheckoutReport]:
    """What is reported for *change*, until nothing more comes."""
    change()
    reported = []
    with contextlib.suppress(TimeoutError):
        while True:
            _path, report = await asyncio.wait_for(reports.get(), QUIET_SECONDS)
            reported.append(report)
    return reported


async def test_every_change_of_the_git_state_is_reported(checkout):
    changes: dict[str, Callable[[], object]] = {
        "edit": lambda: (checkout / "src" / "a.txt").write_text("changed"),
        "new file": lambda: (checkout / "new.txt").write_text("new"),
        "commit": lambda: (git(checkout, "add", "."), git(checkout, "commit", "-m", "second")),
        "deletion": lambda: (checkout / "new.txt").unlink(),
        "restored": lambda: git(checkout, "checkout", "."),
        "branch switch": lambda: git(checkout, "switch", "-c", "other"),
    }
    async with watched(checkout) as (_watcher, reports):
        unreported = [name for name, change in changes.items() if CheckoutReport.CHANGED not in await reports_after(reports, change)]
    assert unreported == []


async def test_folders_made_later_are_followed(checkout):
    async with watched(checkout) as (_watcher, reports):
        assert await reports_after(reports, lambda: (checkout / "new" / "deep").mkdir(parents=True)) == []  # git knows no empty folder
        assert await reports_after(reports, lambda: (checkout / "new" / "deep" / "a.txt").write_text("a"))
        assert await reports_after(reports, lambda: (checkout / "new" / "deep" / "a.txt").rename(checkout / "new" / "deep" / "b.txt"))


async def test_ignored_files_report_nothing(checkout):
    (checkout / "src" / "a.txt").write_text("changed")
    async with watched(checkout) as (_watcher, reports):
        assert await reports_after(reports, lambda: (checkout / "server.log").write_text("line")) == []
        assert await reports_after(reports, lambda: (checkout / "node_modules" / "dependency" / "x.js").write_text("x")) == []


@pytest.mark.parametrize("name", [b"a.txt", b"untracked.txt", b'with "quotes" and spaces', b"caf\xe9"])
async def test_a_further_save_of_a_changed_file_is_reported_as_saved(checkout, name):
    # Watched below the repository's top, beside a renamed and a deleted file
    source = checkout / "src"
    for tracked in ("old.txt", "gone.txt"):
        (source / tracked).write_text(tracked)
    git(checkout, "add", ".")
    git(checkout, "commit", "-m", "second")
    git(checkout, "mv", "src/old.txt", "src/renamed.txt")
    (source / "gone.txt").unlink()
    changed = source / os.fsdecode(name)
    changed.write_text("changed")
    async with watched(source) as (_watcher, reports):
        assert await reports_after(reports, lambda: changed.write_text("changed again")) == [CheckoutReport.SAVED]


def test_ignored_folders_are_not_watched(checkout):
    # An environment that ignores itself, as pixi and uv make them: git lists its folder as untracked
    (checkout / "environment" / "lib").mkdir(parents=True)
    (checkout / "environment" / ".gitignore").write_text("*")
    (checkout / "new" / "node_modules" / "dependency").mkdir(parents=True)
    folders = checkout_watch._watched_folders(checkout)
    assert {checkout, checkout / "src", checkout / ".git", checkout / ".git" / "refs" / "heads"} <= folders
    assert checkout / "new" in folders
    assert not [folder for folder in folders if {"node_modules", "lib"} & set(folder.parts)]


async def test_a_worktree_reports_its_own_changes_and_commits_in_the_repository_it_belongs_to(checkout, tmp_path):
    worktree = tmp_path / "worktree"
    git(checkout, "worktree", "add", "-b", "side", str(worktree))
    async with watched(worktree) as (_watcher, reports):
        assert await reports_after(reports, lambda: (worktree / "src" / "a.txt").write_text("changed"))
        assert await reports_after(reports, lambda: (git(checkout, "commit", "--allow-empty", "-m", "ahead")))


async def test_a_replaced_set_and_a_folder_without_git_report_nothing_and_no_thread_stays(checkout, tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    async with watched(checkout) as (watcher, reports):
        watcher.replace([plain])
        assert await reports_after(reports, lambda: ((plain / "a.txt").write_text("a"), (checkout / "new.txt").write_text("a"))) == []
    watch_threads = [thread for thread in threading.enumerate() if thread.name == "checkout-watch"]
    for thread in watch_threads:
        thread.join(10)  # it tells of its end just before it ends
    assert not [thread for thread in watch_threads if thread.is_alive()]


async def test_a_watch_goes_on_after_git_failed_and_after_its_folder_was_made_again(checkout, tmp_path, monkeypatch):
    look = checkout_watch._state
    failures = [
        subprocess.TimeoutExpired("git", 10), GitError("index.lock"), OSError("gone"),
        WatchfilesRustInternalError("no file descriptor"),
    ]

    def failing_look(folder: Path) -> str:
        if failures:
            raise failures.pop()
        return look(folder)

    async with watched(checkout) as (_watcher, reports):
        monkeypatch.setattr(checkout_watch, "_state", failing_look)
        (checkout / "src" / "a.txt").write_text("changed")
        await asyncio.wait_for(reports.get(), 10)
        assert failures == []

        checkout.rename(tmp_path / "away")
        await asyncio.sleep(QUIET_SECONDS)
        (tmp_path / "away").rename(checkout)
        (checkout / "new.txt").write_text("a")
        await asyncio.wait_for(reports.get(), 10)


async def test_a_watch_goes_on_after_the_repository_vanished_between_two_questions_to_git(checkout, tmp_path, monkeypatch):
    ask_git, vanished = checkout_watch.git_text, threading.Event()

    def ask_then_vanish(folder: Path, *args: str, **kwargs: str) -> str:
        answer = ask_git(folder, *args, **kwargs)
        if args[0] == "for-each-ref" and not vanished.is_set():
            (checkout / ".git").rename(tmp_path / "away")
            vanished.set()
        return answer

    async with watched(checkout) as (_watcher, reports):
        monkeypatch.setattr(checkout_watch, "git_text", ask_then_vanish)
        (checkout / "src" / "a.txt").write_text("changed")
        assert await asyncio.to_thread(vanished.wait, 10)
        (tmp_path / "away").rename(checkout / ".git")
        assert await asyncio.wait_for(reports.get(), 10) == (str(checkout), CheckoutReport.CHANGED)


async def test_the_watch_rests_between_looks_while_folders_come_and_go(checkout, monkeypatch):
    look, looks = checkout_watch._state, []
    monkeypatch.setattr(checkout_watch, "_state", lambda folder: looks.append(folder) or look(folder))
    async with watched(checkout):
        monkeypatch.setattr(checkout_watch, "REST_SECONDS", 60)
        for number in range(3):
            (checkout / f"folder-{number}").mkdir()
            await asyncio.sleep(QUIET_SECONDS)
        # The first look and one for the folders, after which the watch rests
        assert len(looks) <= 2


async def test_a_folder_made_while_the_watch_starts_is_followed(checkout, monkeypatch):
    start_watch, late = checkout_watch.watch, checkout / "late"

    def watch_after_a_new_folder(*folders, **options):
        late.mkdir(exist_ok=True)
        return start_watch(*folders, **options)

    monkeypatch.setattr(checkout_watch, "watch", watch_after_a_new_folder)
    async with watched(checkout) as (_watcher, reports):
        await asyncio.sleep(QUIET_SECONDS)
        assert await reports_after(reports, lambda: (late / "a.txt").write_text("a"))


async def test_a_checkout_with_too_many_folders_is_told_once_as_unwatched(checkout, monkeypatch, caplog):
    monkeypatch.setattr(checkout_watch, "MAX_FOLDERS", 3)
    watcher, reports = reporting_watcher()
    watcher.replace([checkout])
    assert await reports_after(reports, lambda: None) == [CheckoutReport.UNWATCHED]
    assert await reports_after(reports, lambda: (watcher.replace([checkout]), (checkout / "new.txt").write_text("a"))) == []
    await watcher.close()
    assert "more than 3 folders" in caplog.text


def test_a_repository_inside_leaves_the_folders_beside_it_watched(checkout):
    for name in ("nested", "other"):
        (checkout / name / "inner").mkdir(parents=True)
    git(checkout / "nested", "init")
    git(checkout / "nested", "commit", "--allow-empty", "-m", "first")
    folders = checkout_watch._watched_folders(checkout)
    assert checkout / "other" / "inner" in folders
    assert checkout / "nested" / "inner" not in folders

    git(checkout, "-c", "protocol.file.allow=always", "submodule", "add", "./nested", "nested")
    beside, inside = checkout / "other" / "inner", checkout / "nested" / "inner"
    assert checkout_watch._without_ignored(checkout, [inside, beside]) == [beside]


async def test_a_folder_whose_name_is_not_utf8_leaves_the_others_followed(checkout):
    odd = os.fsdecode(bytes(checkout) + b"/caf\xe9")
    os.mkdir(odd)
    (Path(odd) / "a.txt").write_text("a")
    async with watched(checkout) as (_watcher, reports):
        assert await reports_after(reports, lambda: (checkout / "src" / "a.txt").write_text("changed"))
