"""Factory change notices: `lib.factory_changes` and its socket `WS /api/factory/changes`."""

import asyncio
from pathlib import Path
import threading

import pytest

from backend import websocket_origin
from backend.identity import get_request_identity
from backend.routes.factory import get_factory_changes, router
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
    """Counts the notices of a `FactoryChanges` listening on *roots*."""

    def __init__(self, roots: tuple[Path, Path], window_seconds: float = WINDOW_SECONDS) -> None:
        self.count = 0
        self._noticed = asyncio.Event()
        self._quiet_seconds = window_seconds + QUIET_MARGIN_SECONDS
        self._stop = FactoryChanges(*roots, window_seconds=window_seconds).listen(self._notice)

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

    def close(self) -> None:
        self._stop()


@pytest.mark.parametrize(
    "written", ["factory/tasks/t1.json", "factory/waves/w1/wave.jsonl", "memory_store/repo/brainstorm/run/idea.jsonl"],
)
async def test_write_under_the_factory_folder_is_noticed(tmp_path, roots, written):
    factory_root, _ = roots
    notices = Notices(roots)
    try:
        await notices.running(factory_root / "tasks" / "probe.json")

        (tmp_path / written).write_text("{}")

        assert await notices.quiet_count() == 1
    finally:
        notices.close()


async def test_folder_created_later_is_watched(roots):
    factory_root, _ = roots
    notices = Notices(roots)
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
    notices = Notices(roots, BURST_WINDOW_SECONDS)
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
