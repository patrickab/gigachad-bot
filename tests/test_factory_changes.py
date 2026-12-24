"""Factory change notices: `lib.factory_changes` and its socket `WS /api/factory/changes`."""

import asyncio
from pathlib import Path
import threading
import time

import pytest

from backend import websocket_origin
from backend.identity import get_request_identity
from backend.routes.factory import get_factory_changes, router
from lib.factory_changes import WINDOW_SECONDS as DEFAULT_WINDOW_SECONDS
from lib.factory_changes import FactoryChanges, scan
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
NOTICE_TIMEOUT_SECONDS = 5.0

# Short windows for the tests that write many files one after another.
FAST_WINDOW_SECONDS = 0.05
FAST_QUIET_SECONDS = 0.4

ID = "3b6f0c1a-0d5e-4c55-9a59-0f3f7f1c2d4e"
TRANSCRIPT = f"2026-01-02T03-04-05-678Z_{ID}.jsonl"
NOTICED_PATHS = [
    f"factory/tasks/{ID}.json",
    f"factory/tasks/{ID}.lock",
    f"factory/waves/{ID}.lock",
    f"factory/waves/{ID}.changed",
    f"factory/workspaces/{ID}.json",
    f"factory/workspaces/{ID}.full-run.lock",
    f"factory/workspace-lands/{ID}.lock",
    f"factory/workspace-reviews/{ID}/runner.lock",
    f"factory/proofs/{ID}.runner.lock",
    f"factory/scouts/session-1/{ID}/lock",
    f"factory/scouts/session-1/{ID}/scout.jsonl",
    "factory/architects/repo%2Fplan/lock",
    f"factory/pi-slots/waiting/12-34-56-{ID}",
    f"factory/core-budget/bookings/{ID}.json",
    "factory/waves/w1/wave.jsonl",
    f"factory/waves/w1/sessions/{TRANSCRIPT}",
    "memory_store/repo/brainstorm/run/idea.jsonl",
]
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
    "factory/waves/w1/wave.fold",
    "factory/waves/w1/wave.lock",
    "factory/waves/w1/plan.lock",
    "factory/waves/w1/orchestrator/turn.lock",
    "memory_store/repo/brainstorm/run/idea.lock",
    "memory_store/repo/brainstorm/run/idea.fold",
]


@pytest.fixture
def roots(tmp_path) -> tuple[Path, Path]:
    """A factory folder whose `waves/w1` links into a memory store, as the factory keeps its wave folders."""
    factory_root = tmp_path / "factory"
    memory_store_root = tmp_path / "memory_store"
    (factory_root / "tasks").mkdir(parents=True)
    (factory_root / "waves").mkdir()
    wave_folder = memory_store_root / "repo" / "store" / "run" / "waves" / "w1"
    wave_folder.mkdir(parents=True)
    (memory_store_root / "repo" / "brainstorm" / "run").mkdir(parents=True)
    (factory_root / "waves" / "w1").symlink_to(wave_folder)
    return factory_root, memory_store_root


class Notices:
    """Counts the notices of *changes*, whose own window *window_seconds* must equal: the quiet time follows from it."""

    def __init__(self, changes: FactoryChanges, window_seconds: float = WINDOW_SECONDS) -> None:
        self.count = 0
        self._noticed = asyncio.Event()
        self._quiet_seconds = window_seconds + QUIET_MARGIN_SECONDS
        self._stop = changes.listen(self._notice)

    def _notice(self) -> None:
        self.count += 1
        self._noticed.set()

    async def quiet_count(self) -> int:
        """The notices once none came for the quiet time, counted from zero again afterwards."""
        while True:
            self._noticed.clear()
            try:
                await asyncio.wait_for(self._noticed.wait(), self._quiet_seconds)
            except TimeoutError:
                counted, self.count = self.count, 0
                return counted

    async def running(self, probe: Path) -> None:
        """Rewrite *probe* until a notice comes, which shows the watch is up, then wait for quiet."""
        for attempt in range(PROBE_ATTEMPTS):
            probe.write_text(f"probe {attempt}")
            if await self.quiet_count():
                return
        pytest.fail(f"{probe} was never noticed")

    async def is_noticed(self) -> bool:
        """Whether a notice comes at once; waits until the ones that follow it are over."""
        self.count = 0
        deadline = time.monotonic() + NOTICE_TIMEOUT_SECONDS
        while self.count == 0 and time.monotonic() < deadline:
            await asyncio.sleep(FAST_WINDOW_SECONDS)
        await asyncio.sleep(FAST_QUIET_SECONDS)
        return self.count > 0

    def close(self) -> None:
        self._stop()


@pytest.mark.parametrize(
    "written", ["factory/tasks/t1.json", "factory/waves/w1/wave.jsonl", "memory_store/repo/brainstorm/run/idea.jsonl"],
)
async def test_write_under_the_factory_folder_is_noticed(tmp_path, roots, written):
    factory_root, _ = roots
    notices = Notices(FactoryChanges(*roots, window_seconds=WINDOW_SECONDS))
    try:
        await notices.running(factory_root / "tasks" / "probe.json")

        (tmp_path / written).write_text("{}")

        assert await notices.quiet_count() == 1
    finally:
        notices.close()


async def test_records_and_runner_locks_are_noticed_temporary_files_and_other_locks_not(tmp_path, roots):
    for path in NOTICED_PATHS + SILENT_PATHS:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
    changes = FactoryChanges(*roots, window_seconds=FAST_WINDOW_SECONDS, transcript_interval_seconds=FAST_WINDOW_SECONDS)
    notices = Notices(changes, FAST_WINDOW_SECONDS)
    try:
        await notices.running(tmp_path / "factory" / "tasks" / "probe.json")

        for path in SILENT_PATHS:
            (tmp_path / path).write_text("{}")
        assert await notices.quiet_count() == 0

        unnoticed = []
        for path in NOTICED_PATHS:
            (tmp_path / path).write_text("{}")
            if not await notices.is_noticed():
                unnoticed.append(path)
        assert unnoticed == []
    finally:
        notices.close()


async def test_transcript_writes_are_noticed_at_once_then_once_per_interval_without_holding_records_back(roots):
    interval_seconds = 4.0
    # Room for the window, the watch's batching and a busy host.
    at_once_seconds = 1.5
    factory_root, _ = roots
    transcript = factory_root / "waves" / "w1" / TRANSCRIPT
    changes = FactoryChanges(*roots, transcript_interval_seconds=interval_seconds)
    notices = Notices(changes, DEFAULT_WINDOW_SECONDS)
    noticed_at: list[float] = []

    async def write_transcript(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            with transcript.open("a") as file:
                file.write("{}\n")
            await asyncio.sleep(0.1)

    try:
        await notices.running(factory_root / "tasks" / "probe.json")
        stop_recording = changes.listen(lambda: noticed_at.append(time.monotonic()))
        began = time.monotonic()

        await write_transcript(at_once_seconds)
        assert len(noticed_at) == 1

        (factory_root / "tasks" / "t1.json").write_text("{}")
        await write_transcript(at_once_seconds)
        assert len(noticed_at) == 2
        assert noticed_at[1] - began < 2 * at_once_seconds

        # The writes stopped long before the interval's end: the last one is still told.
        await asyncio.sleep(interval_seconds + at_once_seconds)
        assert len(noticed_at) == 3
        assert noticed_at[2] - noticed_at[1] >= interval_seconds - 0.1
        stop_recording()
    finally:
        notices.close()


async def test_folder_created_later_is_watched(roots):
    factory_root, _ = roots
    notices = Notices(FactoryChanges(*roots, window_seconds=WINDOW_SECONDS))
    try:
        await notices.running(factory_root / "tasks" / "probe.json")
        new_folder = factory_root / "waves" / "w2"
        new_folder.mkdir()
        await notices.quiet_count()

        (new_folder / "wave.jsonl").write_text("{}")

        assert await notices.quiet_count() == 1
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

    assert str(memory_store_root / "repo" / "store" / "run" / "waves" / "w1") in watched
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


def test_socket_sends_factory_changed(roots, monkeypatch):
    monkeypatch.setattr(websocket_origin, "CORS_ORIGINS", ["*"])
    factory_root, memory_store_root = roots
    changes = FactoryChanges(factory_root, memory_store_root, window_seconds=WINDOW_SECONDS)
    client = route_client(router, overrides={get_request_identity: request_identity(), get_factory_changes: changes})
    received = threading.Event()

    def write_until_received() -> None:
        for attempt in range(PROBE_ATTEMPTS):
            (factory_root / "tasks" / "t1.json").write_text(f"{attempt}")
            if received.wait(WINDOW_SECONDS + QUIET_MARGIN_SECONDS):
                return

    with client.websocket_connect("/api/factory/changes", headers={"origin": "http://localhost:2999"}) as socket:
        writer = threading.Thread(target=write_until_received)
        writer.start()
        try:
            assert socket.receive_json() == {"type": "factory_changed"}
        finally:
            received.set()
            writer.join()
