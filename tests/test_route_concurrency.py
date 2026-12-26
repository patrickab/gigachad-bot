"""Blocking store and file work never stalls the event loop or starves short thread offloads."""

import asyncio
from collections.abc import Callable, Iterator, Mapping
import contextlib
import os
from pathlib import Path
import queue
import threading
from types import SimpleNamespace
from typing import Any, Self

from fastapi import APIRouter
from fastapi.testclient import TestClient
import httpx
import pytest
from starlette.testclient import WebSocketTestSession

from backend import websocket_origin
from backend.identity import get_request_identity
from backend.routes import config, documents, files, jupyter, models, neovim, projects
from backend.routes.deps import (
    get_asset_store,
    get_document_store,
    get_file_roots,
    get_model_provider_store,
    get_project_store,
    get_prompt_store,
)
from backend.server import widen_default_executor
import lib.content.extract_queue as extract_queue
from lib.model_access.model_provider_store import DEFAULT_MODEL_DEFAULTS
from tests.support.routes import request_identity, route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

# Long enough to notice a stalled loop, short enough that a regression fails fast.
_BLOCK_SECONDS = 2
_ORIGIN = {"origin": "http://localhost:2999"}
_ping_router = APIRouter()


@_ping_router.get("/ping")
async def _ping() -> dict[str, bool]:
    return {"ok": True}


class BlockingStore:
    """A store whose every method blocks until released (or timed out), then answers from *results*."""

    def __init__(self, results: dict[str, Any]) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.timed_out = False
        self._results = results

    def __getattr__(self, name: str) -> Any:
        result = self._results[name]

        def method(*_args: Any, **_kwargs: Any) -> Any:
            self.entered.set()
            if not self.release.wait(_BLOCK_SECONDS):
                self.timed_out = True
            return result

        return method


class BlockingRoots(BlockingStore):
    """File roots that reach every path, only their method *blocked* blocks."""

    def __init__(self, blocked: str, file: Path) -> None:
        super().__init__({"contains": True, "resolve": file, "root_of": file.parent, "notebook_directory": file.parent})
        self._blocked = blocked

    def __getattr__(self, name: str) -> Any:
        if name == self._blocked:
            return super().__getattr__(name)
        return lambda *_args: self._results[name]


@pytest.mark.parametrize(
    ("router", "path", "dependency", "results"),
    [
        (config.router, "/api/config", get_model_provider_store, {"load_defaults": {}}),
        (
            models.router,
            "/api/models",
            get_model_provider_store,
            {"load": {}, "load_defaults": DEFAULT_MODEL_DEFAULTS, "load_tab_order": []},
        ),
        (projects.router, "/api/projects", get_project_store, {"list_projects": []}),
        (models.router, "/api/prompts", get_prompt_store, {"prompt_map": {}}),
        (models.router, "/api/prompts/list", get_prompt_store, {"list_prompts": []}),
        (documents.router, "/api/documents/notes", get_document_store, {"list": []}),
    ],
)
async def test_a_blocked_store_read_does_not_stall_other_requests(
    router: APIRouter, path: str, dependency: Any, results: dict[str, Any]
) -> None:
    no_mounts = {get_file_roots: SimpleNamespace(roots=list)}
    await _assert_off_the_loop(router, BlockingStore(results), dependency, "GET", path, overrides=no_mounts)


@pytest.mark.parametrize(
    ("path", "upload", "results"),
    [
        ("/api/files/upload?chat_id=c1", {"file": ("a.txt", b"x", "text/plain")}, {"list": [], "stat": None, "write": None}),
        ("/api/files/parse?chat_id=c1&filenames=a.txt", None, {"read": SimpleNamespace(content=b"x")}),
    ],
)
async def test_a_blocked_chat_upload_store_does_not_stall_other_requests(path: str, upload: Any, results: dict[str, Any]) -> None:
    await _assert_off_the_loop(files.router, BlockingStore(results), get_asset_store, "POST", path, files=upload)


@pytest.mark.parametrize("blocked", ["contains", "notebook_directory"])
async def test_blocked_file_roots_of_a_kernel_request_do_not_stall_other_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, blocked: str
) -> None:
    monkeypatch.setattr(websocket_origin, "CORS_ORIGINS", ["*"])
    notebook = tmp_path / "a.ipynb"
    host = SimpleNamespace(start_kernel=lambda _notebook, name, _folder: {"kernel_id": "k1", "name": name})
    await _assert_off_the_loop(
        jupyter.router,
        BlockingRoots(blocked, notebook),
        get_file_roots,
        "POST",
        "/api/jupyter/kernel",
        overrides={
            jupyter.get_jupyter_host: host,
            get_request_identity: request_identity(has_host_access=True),
        },
        json={"path": str(notebook), "name": "python3"},
        headers=_ORIGIN,
    )


async def _assert_off_the_loop(
    router: APIRouter,
    store: BlockingStore,
    dependency: Any,
    method: str,
    path: str,
    *,
    overrides: Mapping[Callable[..., Any], Any] | None = None,
    **kwargs: Any,
) -> None:
    all_overrides = {dependency: store, get_request_identity: request_identity(has_host_access=False), **(overrides or {})}
    app = route_client(router, _ping_router, overrides=all_overrides).app
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        pending = asyncio.create_task(client.request(method, path, **kwargs))
        assert await asyncio.to_thread(store.entered.wait, _BLOCK_SECONDS)
        assert (await asyncio.wait_for(client.get("/ping"), _BLOCK_SECONDS / 2)).status_code == 200
        store.release.set()
        assert (await pending).status_code == 200
    assert not store.timed_out, f"{path} ran its store call on the event loop"


class RecordingNeovim:
    """Stands in for the Neovim process: records what the route asks of it, in order."""

    calls: queue.Queue[str]

    @classmethod
    def spawn(cls, *_args: Any, **_kwargs: Any) -> Self:
        cls.calls.put("spawn")
        return cls()

    def is_notebook_text(self, _path: str) -> bool:
        return False

    async def connect(self, **_callbacks: Any) -> None:
        pass

    async def read_output(self) -> None:
        await asyncio.Event().wait()

    async def open_file(self, *_args: Any) -> None:
        self.calls.put("open_file")

    async def rename(self, *_args: Any) -> None:
        self.calls.put("rename")

    async def insert_lines(self, _text: str) -> None:
        self.calls.put("insert_lines")

    async def close(self) -> None:
        self.calls.put("close")


@contextlib.contextmanager
def _neovim_socket(monkeypatch: pytest.MonkeyPatch, roots: BlockingRoots) -> Iterator[tuple[TestClient, WebSocketTestSession]]:
    """A client with a `/ping` route and an open session socket on the same event loop."""
    monkeypatch.setattr(websocket_origin, "CORS_ORIGINS", ["*"])
    monkeypatch.setattr(neovim, "is_neovim_installed", lambda: True)
    monkeypatch.setattr(neovim, "NeovimSession", RecordingNeovim)
    monkeypatch.setattr(RecordingNeovim, "calls", queue.Queue(), raising=False)
    overrides = {get_request_identity: request_identity(), get_file_roots: roots}
    with (
        route_client(neovim.router, _ping_router, overrides=overrides) as client,
        client.websocket_connect("/api/neovim/session", headers=_ORIGIN) as socket,
    ):
        yield client, socket
        socket.close()
        # The test client cancels a route that still runs when the socket's block ends
        while RecordingNeovim.calls.get(timeout=_BLOCK_SECONDS) != "close":
            pass


def _assert_answers_while_blocked(client: TestClient, roots: BlockingRoots) -> None:
    assert roots.entered.wait(_BLOCK_SECONDS)
    assert client.get("/ping").status_code == 200
    roots.release.set()
    assert not roots.timed_out, "the file roots were checked on the event loop"


@pytest.mark.parametrize(
    ("blocked", "path", "is_notebook"),
    [("root_of", "/notes/a.md", False), ("resolve", "/notes/a.md", False), ("resolve", "/notes/a.ipynb.py", True)],
)
def test_blocked_file_roots_of_an_opening_neovim_session_do_not_stall_other_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, blocked: str, path: str, is_notebook: bool
) -> None:
    roots = BlockingRoots(blocked, tmp_path / "file")
    with _neovim_socket(monkeypatch, roots) as (client, socket):
        socket.send_json({"path": path, "filename": "a", "content": "", "notebook": is_notebook, "rows": 24, "cols": 80})

        _assert_answers_while_blocked(client, roots)
        assert RecordingNeovim.calls.get(timeout=_BLOCK_SECONDS) == "spawn"


@pytest.mark.parametrize(
    ("frame", "call"),
    [
        ({"type": "open_file", "path": "/notes/b.md"}, "open_file"),
        ({"type": "renamed", "from": "a.md", "path": "/notes/b.md"}, "rename"),
    ],
)
def test_a_neovim_message_waiting_for_the_file_roots_stays_ahead_of_the_next_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, frame: dict[str, str], call: str
) -> None:
    roots = BlockingRoots("resolve", tmp_path / "file")
    with _neovim_socket(monkeypatch, roots) as (client, socket):
        socket.send_json({"path": "a.md", "filename": "a.md", "content": "", "rows": 24, "cols": 80})
        socket.send_json(frame)
        socket.send_json({"type": "insert_lines", "text": "after"})

        _assert_answers_while_blocked(client, roots)
        calls = [RecordingNeovim.calls.get(timeout=_BLOCK_SECONDS) for _ in range(3)]
    assert calls == ["spawn", call, "insert_lines"]


async def test_a_blocked_extraction_store_does_not_stall_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_parse_pdf(pdf_path: Path, output_dir: Path) -> tuple[Path, Path]:
        return pdf_path, output_dir

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", fake_parse_pdf)
    library = BlockingStore({"read": b"%PDF blocked"})
    store = BlockingStore({"store": None})
    extract_queue.enqueue(extract_queue.QueuedPdf("blocked.pdf", "sha256", library.read, store.store))
    await extract_queue.start()
    try:
        for blocked in (library, store):
            assert await asyncio.to_thread(blocked.entered.wait, _BLOCK_SECONDS)
            await asyncio.wait_for(asyncio.sleep(0), _BLOCK_SECONDS / 2)
            blocked.release.set()
    finally:
        library.release.set()
        store.release.set()
        await extract_queue.stop()
    assert not library.timed_out, "the extraction worker read the PDF on the event loop"
    assert not store.timed_out, "the extraction worker ran its store callback on the event loop"


async def test_long_lived_blocking_work_leaves_executor_workers_for_short_calls() -> None:
    widen_default_executor()
    release = threading.Event()
    # More holders than the stdlib default executor has workers, e.g. streaming chats and Neovim sessions.
    holders = [asyncio.create_task(asyncio.to_thread(release.wait, _BLOCK_SECONDS)) for _ in range(min(32, (os.cpu_count() or 1) + 4))]
    try:
        assert await asyncio.wait_for(asyncio.to_thread(lambda: "saved"), _BLOCK_SECONDS / 2) == "saved"
    finally:
        release.set()
        await asyncio.gather(*holders)
