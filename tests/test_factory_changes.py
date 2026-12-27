"""Factory change notices: `lib.factory_client.factory_changes` and its socket `WS /api/factory/changes`."""

import asyncio
from collections.abc import Callable
from pathlib import Path
import threading
import time
from unittest.mock import Mock

import pytest
from starlette.websockets import WebSocketDisconnect

from backend import websocket_origin
from backend.identity import get_request_identity
from backend.routes.factory import get_factory_changes, router
from lib.factory_client import factory_changes
from lib.factory_client.factory_changes import FactoryChanges, Topics, WatchSet, scan
from tests.support.routes import request_identity, route_client

WINDOW_SECONDS = 0.1
# How much longer than the window a quiet phase lasts: the watch's batching and its jitter on a busy host.
QUIET_MARGIN_SECONDS = 0.6
# The burst's writes are further apart than the watch's batching, so only the window can join them into one notice.
# Its window is much longer than the burst, so a busy host does not stretch the burst past it.
BURST_WRITES = 4
BURST_GAP_SECONDS = 0.12
BURST_WINDOW_SECONDS = 1.0
PROBE_ATTEMPTS = 20
PROBE_WRITES = 4
PROBE_INTERVAL_SECONDS = 0.05
NOTICE_TIMEOUT_SECONDS = 10.0

# A short window for the test that changes many files one after another.
FAST_WINDOW_SECONDS = 0.02

ID = "3b6f0c1a-0d5e-4c55-9a59-0f3f7f1c2d4e"
SESSION_ID = "7c1e04ec-23c9-4fcd-acd3-b1aaaf038310"
TRANSCRIPT = f"2026-01-02T03-04-05-678Z_{SESSION_ID}.jsonl"
# A wave's folder, which is a link into the memory store: its changes come under the target's path.
WAVE_HOME = f"factory/waves/{ID}"
TASK_TOPIC = f"task:{ID}"
WAVE_TOPIC = f"wave:{ID[:8]}"
SESSION_TOPIC = f"session:{SESSION_ID}"
# None: a path of no known kind, whose notice names no topics.
TOPICS_BY_NOTICED_PATH: dict[str, set[str] | None] = {
    f"factory/tasks/{ID}.json": {TASK_TOPIC},
    f"factory/tasks/{ID}.inbox.read": {TASK_TOPIC},
    f"factory/tasks/{ID}.lock": {TASK_TOPIC, "release"},
    "factory/tasks/index/repo.json": {"other"},
    f"factory/waves/{ID}.lock": {WAVE_TOPIC, "release"},
    f"factory/waves/{ID}.changed": {WAVE_TOPIC},
    "factory/waves/index/repo.json": {"other"},
    f"{WAVE_HOME}/wave.jsonl": {WAVE_TOPIC},
    f"{WAVE_HOME}/reviews/thread.json": {WAVE_TOPIC},
    f"{WAVE_HOME}/sessions/{TRANSCRIPT}": {SESSION_TOPIC},
    f"{WAVE_HOME}/orchestrator/{SESSION_ID}.btw.jsonl": {SESSION_TOPIC},
    f"factory/homes/tag/{ID[:8]}/wave.jsonl": {WAVE_TOPIC},
    f"factory/sessions/repo/{TRANSCRIPT}": {SESSION_TOPIC},
    f"factory/thread-activity/{SESSION_ID}": {SESSION_TOPIC},
    f"factory/thread-news/{SESSION_ID}": {SESSION_TOPIC},
    "factory/promotions/last.json": {"release"},
    "factory/promotions/last.runner.lock": {"release"},
    "factory/land-hooks/0a1b.exit": {"release"},
    f"factory/workspaces/{ID}.json": {"workspace"},
    f"factory/workspaces/{ID}.full-run.lock": {"workspace"},
    f"factory/workspace-lands/{ID}.lock": {"workspace"},
    f"factory/workspace-reviews/{ID}/runner.lock": {"workspace"},
    f"factory/decisions/{SESSION_ID}.jsonl": {"decisions"},
    "factory/brainstorms/repo": {"brainstorm"},
    f"factory/brainstorm-sessions/{SESSION_ID}.json": {"brainstorm"},
    "memory_store/repo/brainstorm/run/idea.jsonl": {"brainstorm"},
    f"factory/proofs/{ID}.runner.lock": {"other"},
    f"factory/scouts/session-1/{ID}/lock": {"other"},
    f"factory/scouts/session-1/{ID}/scout.jsonl": {"other"},
    "factory/architects/repo%2Fplan/lock": {"other"},
    f"factory/pi-slots/waiting/12-34-56-{ID}": {"other"},
    f"factory/core-budget/bookings/{ID}.json": {"other"},
    "factory/notified.jsonl": {"other"},
    "factory/new-folder/record.json": None,
    "factory/new-file.json": None,
    "factory/tasks/no-task-id.json": None,
    "factory/waves/no-wave-id.changed": None,
}
SILENT_PATHS = [
    f"factory/tasks/{ID}.json.12.{ID}.tmp",
    f"factory/tasks/{ID}.lock.12.{ID}.stale",
    f"factory/tasks/{ID}.start.lock",
    "factory/waves/index/repo.json.lock",
    f"factory/workspaces/{ID}.lock",
    f"factory/workspaces/{ID}.turns/{ID}.lock",
    f"factory/proofs/repo.{ID}.start.lock",
    "factory/scouts/session-1/queue.lock",
    "factory/pi-slots/pool.lock",
    "factory/pi-slots/1/hold",
    f"factory/core-budget/bookings/{ID}.json.12.{ID}.tmp",
    "factory/core-budget/budget.lock",
    "factory/core-budget/sizes.json",
    "factory/contracts.lock",
    "factory/cache/lists/tasks.json",
    f"factory/run-facts/waves/{ID}.jsonl",
    f"factory/gate-progress/{ID}.json",
    "factory/tasks/index/records.jsonl",
    "factory/waves/index/origins.jsonl",
    "factory/waves/index/ended.jsonl",
    f"{WAVE_HOME}/wave.fold",
    f"{WAVE_HOME}/wave.lock",
    f"{WAVE_HOME}/plan.lock",
    f"{WAVE_HOME}/orchestrator/turn.lock",
    "factory/promotions/last.log",
    "factory/land-hooks/0a1b.log",
    "memory_store/repo/brainstorm/run/idea.lock",
    "memory_store/repo/brainstorm/run/idea.fold",
]


@pytest.fixture
def roots(tmp_path) -> tuple[Path, Path]:
    """A factory folder whose `waves/<ID>` links into a memory store, as the factory keeps its wave folders."""
    factory_root = tmp_path / "factory"
    memory_store_root = tmp_path / "memory_store"
    (factory_root / "tasks").mkdir(parents=True)
    (factory_root / "waves").mkdir()
    wave_folder = memory_store_root / "repo" / "store" / "run" / "waves" / "tag" / ID[:8]
    wave_folder.mkdir(parents=True)
    (memory_store_root / "repo" / "brainstorm" / "run").mkdir(parents=True)
    (tmp_path / WAVE_HOME).symlink_to(wave_folder)
    return factory_root, memory_store_root


def write_as_one_event(path: Path, text: str, unwatched_folder: Path) -> None:
    """Move a finished file to *path*. A plain write is two events, which a busy host can spread over two notices."""
    unwatched_file = unwatched_folder / "unwatched"
    unwatched_file.write_text(text)
    unwatched_file.replace(path)


class Notices:
    """Counts the notices of *changes*, whose own window *window_seconds* must equal: the quiet time follows from it.

    `topics` are those of the latest notice.
    """

    def __init__(self, changes: FactoryChanges, window_seconds: float = WINDOW_SECONDS) -> None:
        self.count = 0
        self.topics: Topics = None
        self._noticed = asyncio.Event()
        self._quiet_seconds = window_seconds + QUIET_MARGIN_SECONDS
        self._stop = changes.listen(self._notice)

    def _notice(self, topics: Topics) -> None:
        self.count += 1
        self.topics = topics
        self._noticed.set()

    async def comes_within(self, seconds: float) -> bool:
        """Whether a notice comes in the next *seconds*, answered as soon as it does."""
        self._noticed.clear()
        try:
            await asyncio.wait_for(self._noticed.wait(), seconds)
        except TimeoutError:
            return False
        return True

    async def quiet_count(self) -> int:
        """The notices once none came for the quiet time, counted from zero again afterwards."""
        while await self.comes_within(self._quiet_seconds):
            pass
        counted, self.count = self.count, 0
        return counted

    async def running(self, probe: Path) -> None:
        """Rewrite *probe* until a notice comes, which shows the watch is up, then wait for quiet.

        The watch is mostly up after some hundredths of a second, so a few quick writes save a second quiet time.
        """
        for _ in range(PROBE_ATTEMPTS):
            for _ in range(PROBE_WRITES):
                probe.write_text("probe")
                await asyncio.sleep(PROBE_INTERVAL_SECONDS)
            if await self.quiet_count():
                return
        pytest.fail(f"{probe} was never noticed")

    def close(self) -> None:
        self._stop()


async def test_records_and_runner_locks_are_noticed_with_their_topics_temporary_files_and_other_locks_not(
    tmp_path, roots,
):
    for path in [*TOPICS_BY_NOTICED_PATH, *SILENT_PATHS]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
    notices = Notices(FactoryChanges(*roots, window_seconds=FAST_WINDOW_SECONDS), FAST_WINDOW_SECONDS)
    try:
        await notices.running(tmp_path / "factory" / "tasks" / "probe.json")

        for path in SILENT_PATHS:
            (tmp_path / path).write_text("{}")
        assert await notices.quiet_count() == 0

        noticed_topics = {}
        for path in TOPICS_BY_NOTICED_PATH:
            write_as_one_event(tmp_path / path, "{}", tmp_path)
            is_noticed = await notices.comes_within(NOTICE_TIMEOUT_SECONDS)
            noticed_topics[path] = notices.topics if is_noticed else "unnoticed"
        assert noticed_topics == TOPICS_BY_NOTICED_PATH
    finally:
        notices.close()


def append_to_transcript(transcript: Path) -> None:
    with transcript.open("a") as file:
        file.write("{}\n")


@pytest.mark.parametrize(
    ("written_path", "write"),
    [(f"waves/{ID}/{TRANSCRIPT}", append_to_transcript), (f"thread-news/{SESSION_ID}", Path.touch)],
    ids=["transcript", "news-marker"],
)
async def test_agent_activity_is_noticed_again_and_again(roots, written_path, write):
    factory_root, _ = roots
    written = factory_root / written_path
    notices = Notices(FactoryChanges(*roots, window_seconds=WINDOW_SECONDS))

    async def keep_writing() -> None:
        while True:
            write(written)
            await asyncio.sleep(0.05)

    await notices.running(factory_root / "tasks" / "probe.json")
    # The marker folder appears only now: the running watch has to find it.
    written.parent.mkdir(exist_ok=True)
    await notices.quiet_count()
    writing = asyncio.create_task(keep_writing())
    try:
        for _ in range(3):
            assert await notices.comes_within(WINDOW_SECONDS + QUIET_MARGIN_SECONDS)
            assert notices.topics == {SESSION_TOPIC}
    finally:
        writing.cancel()
        notices.close()


@pytest.mark.parametrize(
    ("changed_paths", "topics"),
    [
        ([f"tasks/{ID}.json", f"decisions/{SESSION_ID}.jsonl"], {TASK_TOPIC, "decisions"}),
        ([f"tasks/{ID}.json", "new-file.json", f"decisions/{SESSION_ID}.jsonl"], None),
    ],
    ids=["union", "an-unknown-path-among-them"],
)
async def test_changes_of_one_window_are_one_notice_with_all_their_topics(tmp_path, roots, changed_paths, topics):
    factory_root, _ = roots
    (factory_root / "decisions").mkdir()
    notices = Notices(FactoryChanges(*roots, window_seconds=BURST_WINDOW_SECONDS), BURST_WINDOW_SECONDS)
    try:
        await notices.running(factory_root / "tasks" / "probe.json")

        for path in changed_paths:
            write_as_one_event(factory_root / path, "{}", tmp_path)
            await asyncio.sleep(BURST_GAP_SECONDS)

        assert await notices.quiet_count() == 1
        assert notices.topics == topics
    finally:
        notices.close()


async def test_folder_created_later_is_watched(tmp_path, roots):
    factory_root, _ = roots
    notices = Notices(FactoryChanges(*roots, window_seconds=WINDOW_SECONDS))
    try:
        await notices.running(factory_root / "tasks" / "probe.json")
        new_folder = factory_root / "waves" / "w2"
        new_folder.mkdir()
        await notices.quiet_count()

        write_as_one_event(new_folder / "wave.jsonl", "{}", tmp_path)

        assert await notices.quiet_count() == 1
    finally:
        notices.close()


class ChangeBeforeFirstWatch(FactoryChanges):
    """Runs *change* once, after the first scan and before its watch stands."""

    def __init__(self, roots: tuple[Path, Path], change: Callable[[], object]) -> None:
        super().__init__(*roots, window_seconds=WINDOW_SECONDS)
        self._pending_changes = [change]

    def watch_set(self) -> WatchSet:
        found = super().watch_set()
        if self._pending_changes:
            self._pending_changes.pop()()
        return found


async def test_record_written_between_scan_and_running_watch_is_noticed(roots):
    record = roots[0] / "tasks" / "t1.json"
    notices = Notices(ChangeBeforeFirstWatch(roots, lambda: record.write_text("{}")))
    try:
        assert await notices.comes_within(NOTICE_TIMEOUT_SECONDS)
        assert record.exists()
        # The watch tells of its start once and stays quiet from then on.
        await notices.quiet_count()
        assert not await notices.comes_within(WINDOW_SECONDS + QUIET_MARGIN_SECONDS)
    finally:
        notices.close()


async def test_folder_created_between_scan_and_running_watch_is_watched(tmp_path, roots):
    new_folder = roots[0] / "waves" / "w2"
    notices = Notices(ChangeBeforeFirstWatch(roots, new_folder.mkdir))
    try:
        assert await notices.comes_within(NOTICE_TIMEOUT_SECONDS)
        await notices.quiet_count()

        write_as_one_event(new_folder / "wave.jsonl", "{}", tmp_path)

        assert await notices.quiet_count() == 1
    finally:
        notices.close()


class CountedScans(FactoryChanges):
    """Counts the full scans."""

    full_scan_count = 0

    def watch_set(self) -> WatchSet:
        self.full_scan_count += 1
        return super().watch_set()


@pytest.fixture
def before_next_watch(monkeypatch) -> list[Callable[[], object]]:
    """Changes to run once, right before the next watch starts: after its scan, while the old watch still stands."""
    pending: list[Callable[[], object]] = []
    start_watch = factory_changes.watch

    def watch_after_pending_changes(*paths, **options):
        while pending:
            pending.pop(0)()
        return start_watch(*paths, **options)

    monkeypatch.setattr(factory_changes, "watch", watch_after_pending_changes)
    return pending


async def is_each_folder_watched(notices: Notices, folders: list[Path], unwatched_folder: Path) -> bool:
    for folder in folders:
        write_as_one_event(folder / "record.json", "{}", unwatched_folder)
        if await notices.quiet_count() != 1:
            return False
    return True


async def test_added_folders_are_watched_without_a_full_scan_and_nothing_is_missed_meanwhile(
    tmp_path, roots, before_next_watch,
):
    tasks = roots[0] / "tasks"
    (tasks / "deleted").mkdir()
    added = roots[0] / "waves" / "w2"
    nested = added / "nested" / "deeper"
    changes = CountedScans(*roots, window_seconds=WINDOW_SECONDS)
    notices = Notices(changes)
    try:
        await notices.running(tasks / "probe.json")
        full_scans_at_start = changes.full_scan_count
        before_next_watch.extend([
            lambda: (nested / "record.json").write_text("{}"),
            (added / "late").mkdir,
            lambda: (tasks / "record.json").write_text("{}"),
            (tasks / "late").mkdir,
        ])
        (tasks / "deleted").rmdir()

        nested.mkdir(parents=True)

        assert await notices.comes_within(NOTICE_TIMEOUT_SECONDS)
        await notices.quiet_count()
        assert before_next_watch == []
        assert await is_each_folder_watched(notices, [nested, added / "late", tasks / "late"], tmp_path)
        assert changes.full_scan_count == full_scans_at_start
    finally:
        notices.close()


async def test_folder_deleted_and_created_again_is_watched_again(tmp_path, roots):
    folder = roots[0] / "tasks" / "again"
    folder.mkdir()
    notices = Notices(FactoryChanges(*roots, window_seconds=WINDOW_SECONDS))
    try:
        await notices.running(roots[0] / "tasks" / "probe.json")
        folder.rmdir()
        await notices.quiet_count()
        folder.mkdir()
        await notices.quiet_count()

        assert await is_each_folder_watched(notices, [folder], tmp_path)
    finally:
        notices.close()


async def test_folder_created_again_while_the_watch_is_replaced_is_watched_again(tmp_path, roots, before_next_watch):
    parent = roots[0] / "tasks" / "x"
    folder = parent / "y"
    folder.mkdir(parents=True)
    notices = Notices(FactoryChanges(*roots, window_seconds=WINDOW_SECONDS))
    try:
        await notices.running(roots[0] / "tasks" / "probe.json")
        before_next_watch.append(folder.mkdir)
        folder.rmdir()
        parent.rmdir()
        parent.mkdir()
        await notices.quiet_count()

        assert before_next_watch == []
        assert await is_each_folder_watched(notices, [folder], tmp_path)
    finally:
        notices.close()


def test_scan_skips_releases_and_links_leaving_the_roots(tmp_path, roots):
    factory_root, memory_store_root = roots
    (factory_root / "releases" / "current").mkdir(parents=True)
    worktree = tmp_path / "worktree" / "src"
    worktree.mkdir(parents=True)
    (factory_root / "sessions").mkdir()
    (factory_root / "sessions" / "s1.cwd").symlink_to(worktree.parent)

    watched = scan(factory_root, memory_store_root).folders

    assert str((tmp_path / WAVE_HOME).resolve()) in watched
    skipped = (str(factory_root / "releases"), str(tmp_path / "worktree"))
    assert not any(folder.startswith(skipped) for folder in watched)


async def test_burst_of_writes_is_one_notice_per_window(roots):
    factory_root, _ = roots
    notices = Notices(FactoryChanges(*roots, window_seconds=BURST_WINDOW_SECONDS), BURST_WINDOW_SECONDS)
    try:
        await notices.running(factory_root / "tasks" / "probe.json")

        for index in range(BURST_WRITES):
            (factory_root / "tasks" / f"t{index}.json").write_text("{}")
            await asyncio.sleep(BURST_GAP_SECONDS)

        assert await notices.quiet_count() == 1
    finally:
        notices.close()


@pytest.mark.parametrize(
    ("has_host_access", "origin"),
    [(False, "http://localhost:2999"), (True, "http://evil.example")],
    ids=["login-without-host-access", "foreign-origin"],
)
def test_a_refused_socket_closes_without_listening(monkeypatch, has_host_access, origin):
    monkeypatch.setattr(websocket_origin, "CORS_ORIGINS", ["*"])
    # Raising ends a socket that listens after all, which would otherwise wait forever for a notice.
    changes = Mock(listen=Mock(side_effect=AssertionError("a refused socket listens")))
    identity = request_identity(has_host_access=has_host_access)
    client = route_client(router, overrides={get_request_identity: identity, get_factory_changes: changes})

    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/api/factory/changes", headers={"origin": origin}) as socket,
    ):
        socket.receive_json()

    assert changes.mock_calls == []


def test_socket_sends_topics_and_leaves_them_out_when_everything_may_have_changed(roots, monkeypatch):
    monkeypatch.setattr(websocket_origin, "CORS_ORIGINS", ["*"])
    factory_root, memory_store_root = roots
    changes = FactoryChanges(factory_root, memory_store_root, window_seconds=WINDOW_SECONDS)
    client = route_client(router, overrides={get_request_identity: request_identity(), get_factory_changes: changes})
    received = threading.Event()

    def write_until_received() -> None:
        deadline = time.monotonic() + NOTICE_TIMEOUT_SECONDS
        while time.monotonic() < deadline and not received.wait(PROBE_INTERVAL_SECONDS):
            (factory_root / "tasks" / f"{ID}.lock").write_text("{}")

    with client.websocket_connect("/api/factory/changes", headers={"origin": "http://localhost:2999"}) as socket:
        writer = threading.Thread(target=write_until_received)
        writer.start()
        try:
            # The catch-up of the new watch comes first, then the writes alone.
            assert socket.receive_json() == {"type": "factory_changed"}
            assert socket.receive_json() == {"type": "factory_changed", "topics": ["release", TASK_TOPIC]}
        finally:
            received.set()
            writer.join()
