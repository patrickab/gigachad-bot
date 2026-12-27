"""Tests of the file watch socket: which changes on disk it reports and which paths it refuses.

"Nothing more is reported" needs no waiting: each watch set holds marker files. A watch reports changes in their order and
one batch sorted by path, so a reported marker (`zz-…`, sorted last) shows that all before it has been reported too.
"""

import asyncio
from collections.abc import AsyncIterator, Iterator, Sequence
import contextlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import threading

import pytest

from backend import websocket_origin
from backend.routes import file_watch as file_watch_route
from backend.routes.deps import get_file_roots
from lib.host_files.file_roots import FileRoots
from lib.host_files.file_watch import FileWatcher
from tests.support.file_roots import mounted_roots
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

# Longer than the debounce plus the watcher's polling step and its jitter on a busy host (up to ~0.3 s),
# so a silence this long means nothing more is coming.
QUIET = 0.8
MARKER_PREFIX = "zz-"
MARKERS_PER_WATCH_SET = 5
MARKER_REWRITE_SECONDS = 0.2


@pytest.fixture(autouse=True)
def trusted_origins(monkeypatch):
    monkeypatch.setattr(websocket_origin, "CORS_ORIGINS", ["*"])


@pytest.fixture
def vault(tmp_path) -> Path:
    path = tmp_path / "vault"
    path.mkdir()
    return path


class Socket:
    """A websocket client of the route's app that runs on the test's loop, so the test sees the tasks the route leaves behind."""

    def __init__(self, roots: FileRoots, *, origin: str | None = "http://localhost:2999") -> None:
        app = route_client(file_watch_route.router, overrides={get_file_roots: roots}).app
        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "scheme": "ws",
            "path": "/api/files/watch",
            "raw_path": b"/api/files/watch",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"origin", origin.encode())] if origin else [],
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
            "subprotocols": [],
        }
        self._marker_numbers = itertools.count()
        self._markers: list[Iterator[Path]] = []
        self._to_app: asyncio.Queue[dict] = asyncio.Queue()
        self._from_app: asyncio.Queue[dict] = asyncio.Queue()
        self._to_app.put_nowait({"type": "websocket.connect"})
        self._app = asyncio.create_task(app(scope, self._to_app.get, self._from_app.put))

    async def __aenter__(self) -> "Socket":
        return self

    async def __aexit__(self, *exception) -> None:
        self._to_app.put_nowait({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(self._app, 5)

    def send(self, text: str) -> None:
        self._to_app.put_nowait({"type": "websocket.receive", "text": text})

    async def next_message(self) -> dict:
        return await asyncio.wait_for(self._from_app.get(), 5)

    async def _next_frame(self) -> dict:
        while (message := await self._from_app.get())["type"] != "websocket.send":
            pass
        return json.loads(message["text"])

    async def collect(self) -> list[dict]:
        """The JSON frames for everything that changed before this call, those of the markers left out."""
        return await self._collect_until_reported({str(next(markers)) for markers in self._markers})

    async def _collect_until_reported(self, missing: set[str]) -> list[dict]:
        frames = []
        async with asyncio.timeout(10):
            while missing:
                for marker in missing:  # once more when its watch was not running yet
                    Path(marker).write_text("marker")
                with contextlib.suppress(TimeoutError):
                    while missing:
                        frame = await asyncio.wait_for(self._next_frame(), MARKER_REWRITE_SECONDS)
                        missing.discard(frame["path"])
                        if not Path(frame["path"]).name.startswith(MARKER_PREFIX):
                            frames.append(frame)
        return frames

    async def watch(
        self, files: Sequence[Path] = (), folders: Sequence[Path] = (), *,
        refused_files: Sequence[Path | str] = (), refused_folders: Sequence[Path | str] = (),
    ) -> list[dict]:
        """Replace the watch set and wait until its watches run, answering what the route sent back."""
        numbers = list(itertools.islice(self._marker_numbers, MARKERS_PER_WATCH_SET))
        # Build output, which the watch of a folder around it skips: only the watch of the files reports it
        file_markers = [files[0].parent / f"{MARKER_PREFIX}{number}.view.pdf" for number in numbers] if files else []
        folder_markers = [[folder / f"{MARKER_PREFIX}{number}.md" for number in numbers] for folder in folders]
        self._markers = [iter(markers) for markers in (file_markers, *folder_markers) if markers]
        watched_files = [str(file) for file in (*refused_files, *files, *file_markers)]
        watched_folders = [str(folder) for folder in (*refused_folders, *folders)]
        self.send(json.dumps({"type": "watch", "files": watched_files, "folders": watched_folders}))
        # Every file is reported once when it is new in the set, so all file markers are awaited: none is left for `collect`
        first_folder_markers = [str(next(iter(markers))) for markers in folder_markers]
        return await self._collect_until_reported({*map(str, file_markers), *first_folder_markers})


def watch_threads() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name == "file-watch"]


async def all_watches_ended() -> None:
    # A stopped thread can take a moment to end on a loaded machine (test suites running side by side).
    for _ in range(50):
        await asyncio.sleep(0.1)
        if not watch_threads():
            break
    assert not watch_threads()


@contextlib.asynccontextmanager
async def running_watcher() -> AsyncIterator[tuple[FileWatcher, asyncio.Queue[str]]]:
    """A watcher without the socket around it, and the queue of the paths it reports."""
    reports: asyncio.Queue[str] = asyncio.Queue()
    watcher = FileWatcher(reports.put)
    try:
        yield watcher, reports
    finally:
        await watcher.close()


async def reported_until(reports: asyncio.Queue[str], expected: set[Path]) -> list[Path]:
    """Take reports until all *expected* paths came and nothing more waits, and answer them in their order."""
    reported: list[Path] = []
    async with asyncio.timeout(10):
        while not expected.issubset(reported) or not reports.empty():
            reported.append(Path(await reports.get()))
    return reported


def changed(frames: list[dict]) -> set[str]:
    return {frame["path"] for frame in frames if frame["type"] == "changed"}


async def test_atomic_save_reports_the_replaced_file(vault):
    note = vault / "note.md"
    note.write_text("one")
    async with Socket(mounted_roots(vault)) as socket:
        await socket.watch(files=[note])

        temporary = vault / ".note.md.tmp"
        temporary.write_text("two")
        os.replace(temporary, note)

        assert changed(await socket.collect()) == {str(note)}
    assert note.read_text() == "two"


async def test_deleted_file_reports_its_path(vault):
    note = vault / "note.md"
    note.write_text("one")
    async with Socket(mounted_roots(vault)) as socket:
        await socket.watch(files=[note])

        note.unlink()

        assert changed(await socket.collect()) == {str(note)}


async def test_file_created_later_is_reported(vault):
    later = vault / "later.md"
    async with Socket(mounted_roots(vault)) as socket:
        await socket.watch(files=[later])

        later.write_text("one")

        assert changed(await socket.collect()) == {str(later)}


async def test_folder_reports_nested_files_but_not_build_output_internals_or_editor_scratch(vault):
    project = vault / "paper"
    (project / "chapters").mkdir(parents=True)
    for internal in (".latex-build", ".git", "node_modules/pkg"):
        (project / internal).mkdir(parents=True)
    (project / "main.tex").write_text(r"\documentclass{article}")
    intro = project / "chapters" / "intro.tex"
    async with Socket(mounted_roots(vault)) as socket:
        await socket.watch(folders=[project])

        intro.write_text("intro")
        (project / "main.aux").write_text("aux")
        (project / "main.view.pdf").write_text("pdf")
        (project / ".latex-build" / "main.pdf").write_text("pdf")
        (project / ".git" / "HEAD").write_text("ref")
        (project / "node_modules" / "pkg" / "index.js").write_text("js")
        (project / "chapters" / "appendix").mkdir()
        for scratch in ("4913", ".intro.tex.swp", ".intro.tex.swo", "intro.tex~"):
            (project / "chapters" / scratch).write_text("scratch")

        assert changed(await socket.collect()) == {str(intro)}


async def test_file_watched_by_itself_and_through_its_folder_is_reported_once(vault):
    project = vault / "paper"
    project.mkdir()
    main = project / "main.tex"
    main.write_text("one")
    async with Socket(mounted_roots(vault)) as socket:
        await socket.watch(files=[main], folders=[project])

        main.write_text("two")

        assert [frame["path"] for frame in await socket.collect() if frame["type"] == "changed"] == [str(main)]


async def test_build_output_watched_as_a_file_is_reported_inside_a_watched_folder(vault):
    project = vault / "paper"
    project.mkdir()
    (project / "main.tex").write_text(r"\documentclass{article}")
    built = project / "main.view.pdf"
    built.write_text("one")
    async with Socket(mounted_roots(vault)) as socket:
        await socket.watch(files=[built], folders=[project])

        built.write_text("two")

        assert changed(await socket.collect()) == {str(built)}


async def test_new_watch_set_replaces_the_old_one(vault):
    old = vault / "old.md"
    new = vault / "new.md"
    async with Socket(mounted_roots(vault)) as socket:
        await socket.watch(files=[old])
        await socket.watch(files=[new])

        old.write_text("changed")
        new.write_text("changed")
        await asyncio.sleep(QUIET)  # the markers tell nothing about a watch of the old set that still runs

        assert changed(await socket.collect()) == {str(new)}


async def test_write_directly_before_a_replace_is_reported_for_the_paths_that_stay(vault):
    kept, left = vault / "kept.md", vault / "left.md"
    kept_folder, left_folder = vault / "kept", vault / "left"
    kept_folder.mkdir()
    left_folder.mkdir()
    async with running_watcher() as (watcher, reports):
        watcher.replace([kept, left], [kept_folder, left_folder])
        await reported_until(reports, {kept, left, kept_folder, left_folder})

        # Nothing is awaited in between, so no report of these writes can be delivered before the set changes
        for written in (kept, left, kept_folder / "main.tex", left_folder / "main.tex"):
            written.write_text("second")
        watcher.replace([kept], [kept_folder])
        await asyncio.sleep(QUIET)

        assert set(await reported_until(reports, set())) == {kept, kept_folder / "main.tex"}


async def test_writes_into_a_followed_folder_during_set_changes_are_all_reported_by_its_running_watch(vault):
    project = vault / "paper"
    project.mkdir()
    async with running_watcher() as (watcher, reports):
        watcher.replace([], [project])
        await reported_until(reports, {project})

        written = [project / f"{number}.tex" for number in range(40)]
        for number, file in enumerate(written):
            file.write_text("text")
            watcher.replace([vault / f"opened-{number}.md"], [project])
            await asyncio.sleep(0.01)

        # The folder's own path would tell of a watch that started again
        assert project not in await reported_until(reports, set(written))


async def test_a_newly_followed_path_is_reported_once(vault):
    first, second, project = vault / "first.md", vault / "second.md", vault / "paper"
    project.mkdir()
    async with running_watcher() as (watcher, reports):
        watcher.replace([first], [])
        await asyncio.sleep(QUIET)
        assert await reported_until(reports, set()) == [first]

        watcher.replace([first, second], [project])
        await asyncio.sleep(QUIET)
        assert sorted(await reported_until(reports, set())) == [project, second]


async def test_a_file_is_reported_when_the_watch_of_a_folder_takes_it_over_and_gives_it_back(vault):
    project = vault / "paper"
    project.mkdir()
    main = project / "main.tex"
    async with running_watcher() as (watcher, reports):
        for folders in ([], [project], []):
            main.write_text("text")
            watcher.replace([main], folders)
            await reported_until(reports, {main, *folders})


async def test_a_set_change_follows_a_deleted_and_recreated_folder_again(vault):
    project = vault / "paper"
    project.mkdir()
    async with running_watcher() as (watcher, reports):
        watcher.replace([], [project])
        await reported_until(reports, {project})
        project.rmdir()
        await reported_until(reports, {project})
        await all_watches_ended()
        project.mkdir()

        watcher.replace([], [project])
        await reported_until(reports, {project})
        (project / "main.tex").write_text("text")

        await reported_until(reports, {project / "main.tex"})


async def test_a_folder_with_unreadable_subfolders_reports_its_other_files(vault):
    project = vault / "paper"
    # Many siblings around them: the order in which a watch walks a folder is up to the file system
    readable = [folder / f"part-{number}" / "deep" for folder in (project, project / "nested") for number in range(10)]
    for folder in readable:
        folder.mkdir(parents=True)
    unreadable = [project / "part-locked", project / "nested" / "part-locked"]
    for folder in unreadable:
        folder.mkdir(mode=0)
    try:
        async with running_watcher() as (watcher, reports):
            watcher.replace([], [project])
            await reported_until(reports, {project})

            folders = {project, *readable, *(folder.parent for folder in readable)}
            written = {folder / "main.tex" for folder in folders}
            for file in written:
                file.write_text("text")

            await reported_until(reports, written)
    finally:
        for folder in unreadable:
            folder.chmod(0o700)


async def test_paths_outside_the_roots_are_refused_and_the_rest_is_watched(vault, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    secret = elsewhere / "secret.md"
    note = vault / "note.md"
    async with Socket(mounted_roots(vault)) as socket:
        answers = await socket.watch(
            files=[note],
            refused_files=[secret, "relative.md", vault / "missing" / "note.md"],
            refused_folders=[elsewhere, vault / "missing", note],
        )

        refused = {answer["path"]: answer["message"] for answer in answers if answer["type"] == "refused"}
        assert set(refused) == {
            str(secret),
            "relative.md",
            str(vault / "missing" / "note.md"),
            str(elsewhere),
            str(vault / "missing"),
            str(note),
        }
        assert "outside file roots" in refused[str(secret)]
        assert "outside file roots" in refused[str(elsewhere)]
        assert all(message for message in refused.values())

        secret.write_text("changed")
        note.write_text("changed")

        assert changed(await socket.collect()) == {str(note)}


async def test_paths_are_reported_as_the_client_named_them(vault, tmp_path):
    link = tmp_path / "link"
    link.symlink_to(vault)
    project = vault / "paper"
    project.mkdir()
    note = vault / "note.md"
    (project / "main.tex").write_text("main")
    async with Socket(mounted_roots(vault)) as socket:
        await socket.watch(files=[link / "note.md"], folders=[link / "paper"])

        note.write_text("changed")
        (project / "main.tex").write_text("changed")

        assert changed(await socket.collect()) == {str(link / "note.md"), str(link / "paper" / "main.tex")}


async def test_a_checkout_is_reported_by_its_git_state_and_one_outside_the_roots_is_refused(vault, tmp_path):
    subprocess.run(["git", "init", str(vault)], check=True, capture_output=True)
    async with Socket(mounted_roots(vault)) as socket:
        await socket.next_message()
        socket.send(json.dumps({"type": "watch", "files": [], "folders": [], "checkouts": [str(vault), str(tmp_path)]}))
        async with asyncio.timeout(10):
            assert await socket._next_frame() == {"type": "refused", "path": str(tmp_path), "message": "Path outside file roots"}
            assert await socket._next_frame() == {"type": "checkout_changed", "path": str(vault)}
            (vault / "new.txt").write_text("new")
            assert await socket._next_frame() == {"type": "checkout_changed", "path": str(vault)}
            (vault / "new.txt").write_text("saved again")
            assert await socket._next_frame() == {"type": "checkout_saved", "path": str(vault)}


@pytest.mark.parametrize("origin", [None, "https://evil.example"])
async def test_untrusted_origin_is_refused(vault, origin):
    async with Socket(mounted_roots(vault), origin=origin) as socket:
        refusal = await socket.next_message()

    assert (refusal["type"], refusal["code"]) == ("websocket.close", 1008)


async def test_closing_the_socket_stops_the_watcher_and_its_threads(vault):
    note = vault / "note.md"
    tasks_before = asyncio.all_tasks()
    async with Socket(mounted_roots(vault)) as socket:
        await socket.watch(files=[note], folders=[vault])
        assert watch_threads()

    assert asyncio.all_tasks() == tasks_before
    await all_watches_ended()
