import asyncio
from collections.abc import Callable, Iterator
import contextlib
import os
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

import pytest
import yaml

from lib.factory_client import factory_cli
from lib.factory_client.factory_cli import FactoryCallError, FactoryCliMissing
from lib.foundation.upstream import UpstreamContractError
from lib.previews import preview_cleanup, preview_runtime, workspace_preview
from lib.storage.database_copy import RESERVE_BYTES
from tests.support.database import (
    create_database,
    database_exists,
    database_url_fixture,  # noqa: F401
    drop_database,
    query_rows,
)
from tests.support.factory_workspaces import workspace_answer
from tests.support.processes import free_ports, requires_proc, still_running

PREVIEW_SECTION = {
    "processes": [{"name": "web", "argv": ["sleep", "30"], "ready_url": "http://127.0.0.1:{port.web}/"}],
    "url": "http://127.0.0.1:{port.web}/",
    "database": True,
}


class PreviewServer:
    """The test server's databases of live previews, under a prefix of the test's own."""

    def __init__(self, url: str, prefix: str) -> None:
        self.url = url
        self.prefix = prefix

    def create(self, workspace_id: str) -> None:
        create_database(self.url, f"{self.prefix}{workspace_id}")

    def drop_all(self) -> None:
        for name in self.names():
            drop_database(self.url, name)

    def ids(self) -> set[str]:
        return {name.removeprefix(self.prefix) for name in self.names()}

    def names(self) -> list[str]:
        query = "SELECT datname FROM pg_database WHERE starts_with(datname, %s)"
        return [name for (name,) in query_rows(self.url, query, (self.prefix,))]


@pytest.fixture
def server(database_url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[PreviewServer]:
    # The server may hold the real previews of open workspaces, which a sweep under the real prefix would drop.
    prefix = f"cleanup_{uuid4().hex[:8]}_"
    monkeypatch.setenv("GIGACHAD_PREVIEW_DATABASE_URL", database_url)
    monkeypatch.setattr(preview_runtime, "DATABASE_PREFIX", prefix)
    server = PreviewServer(database_url, f"{prefix}live-")
    yield server
    server.drop_all()


@pytest.fixture
def state_root(scratch_state_home: Path) -> Path:
    root = scratch_state_home / "gigachad-bot" / "factory-previews"
    root.mkdir(parents=True)
    return root


def _answer(*open_ids: str) -> dict[str, Any]:
    return {"version": 1, "workspaces": [workspace_answer(workspace_id) for workspace_id in open_ids]}


def _task_answer(*task_ids: str) -> dict[str, Any]:
    return {"tasks": [{"id": task_id, "state": "done"} for task_id in task_ids]}


def _fake_factory(
    monkeypatch: pytest.MonkeyPatch, answer: Callable[[], Any], task_answer: Callable[[], Any] = _task_answer,
) -> None:
    async def factory_call(action: str, params: dict[str, Any]) -> Any:  # noqa: ANN401 - the core's JSON
        assert params == ({"all": True} if action == "tasks.list" else {})  # without `all`, only recent tasks
        return {"workspaces.list": answer, "tasks.list": task_answer}[action]()

    monkeypatch.setattr(factory_cli, "factory_call", factory_call)


def _select(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workspace_id: str) -> workspace_preview.LiveState:
    monkeypatch.setattr(preview_runtime, "PREVIEW_PORTS", free_ports(5))
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / "factory.yaml").write_text(yaml.safe_dump({"preview": PREVIEW_SECTION}))
    workspace_preview.select(workspace_id, tmp_path / "repo", worktree)
    state = workspace_preview._read(f"live-{workspace_id}")
    assert state is not None
    return state


@requires_proc
def test_an_ended_workspaces_preview_goes_with_its_processes_directory_and_database(server, state_root, tmp_path, monkeypatch):
    workspace_id = str(uuid4())
    state = _select(tmp_path, monkeypatch, workspace_id)
    _fake_factory(monkeypatch, _answer)
    try:
        assert asyncio.run(preview_cleanup.sweep()) == 1

        assert still_running([process.pid for process in state.processes], 5) == []
        assert not (state_root / f"live-{workspace_id}").exists()
        assert not database_exists(server.url, state.database)
    finally:
        workspace_preview.forget(workspace_id)


def _keep_copy(server: PreviewServer, state_root: Path, workspace_id: str, selected_at: float) -> None:
    """A stopped live preview with its complete copy."""
    server.create(workspace_id)
    key = f"live-{workspace_id}"
    (state_root / key).mkdir()
    preview_runtime.write_state(workspace_preview.LiveState(
        task_id=key, boot_id=preview_runtime.current_boot_id(), url="", started_at=selected_at, ready_timeout_s=1, ports={},
        database=preview_runtime.database_name(key), data_dir="", repo="", worktree="", selected_at=selected_at,
        agent_url="", app=False, is_stopped=True, is_database_copied=True, is_copy_complete=True,
    ))


def test_an_ended_workspaces_stopped_preview_loses_its_kept_database(server, state_root, monkeypatch):
    ended_id, open_id = str(uuid4()), str(uuid4())
    for workspace_id in (ended_id, open_id):
        _keep_copy(server, state_root, workspace_id, selected_at=0)
    _fake_factory(monkeypatch, lambda: _answer(open_id))

    asyncio.run(preview_cleanup.sweep())

    assert server.ids() == {open_id}


@pytest.mark.parametrize("is_factory_up", [True, False])
def test_the_cleanup_gives_up_the_oldest_kept_copies_only_while_space_is_short(
    server, state_root, monkeypatch, is_factory_up,
):
    _, middle, newest = ids = [str(uuid4()) for _ in range(3)]
    for selected_at, workspace_id in enumerate(ids):
        _keep_copy(server, state_root, workspace_id, selected_at)

    def answered() -> dict[str, Any]:
        if not is_factory_up:
            raise FactoryCallError("failed", "The factory command timed out.")
        return _answer(*ids)

    def free_disk_bytes() -> int:
        return RESERVE_BYTES - 1 if middle in server.ids() else RESERVE_BYTES

    _fake_factory(monkeypatch, answered)
    monkeypatch.setattr(preview_cleanup, "free_disk_bytes", free_disk_bytes)

    with contextlib.suppress(FactoryCallError):
        asyncio.run(preview_cleanup._stop_idle_and_sweep())

    assert server.ids() == {newest}
    assert [workspace_preview.status(workspace_id).data_notice is None for workspace_id in ids] == [False, False, True]


def _start(state_root: Path, tmp_path: Path, key: str) -> preview_runtime.PreviewState:
    checkout = tmp_path / f"checkout-{key}"
    checkout.mkdir()
    (state_root / key).mkdir()
    config = preview_runtime.PreviewConfig.model_validate(PREVIEW_SECTION)
    paths = {"repo_path": str(checkout)}
    state = preview_runtime.new_state(key, config, paths, with_review_gate=False)
    assert state.database is not None
    preview_runtime.create_empty_database(state.database)
    preview_runtime.start_processes(state, config, checkout, paths, with_review_gate=False)
    return state


def _make_overaged(directory: Path) -> None:
    started_at = time.time() - preview_cleanup.PREVIEW_MAX_AGE_SECONDS - 60
    os.utime(directory, (started_at, started_at))


@requires_proc
def test_previews_of_removed_tasks_and_overaged_previews_end_and_the_others_run_on(server, state_root, tmp_path, monkeypatch):
    monkeypatch.setattr(preview_runtime, "PREVIEW_PORTS", free_ports(20))
    removed_task, listed_task, overaged_task = str(uuid4()), str(uuid4()), str(uuid4())
    overaged_review, fresh_review = f"review-{uuid4()}", f"review-{uuid4()}"
    _fake_factory(monkeypatch, _answer, lambda: _task_answer(listed_task, overaged_task))
    keys = (removed_task, listed_task, overaged_task, overaged_review, fresh_review)
    try:
        states = {key: _start(state_root, tmp_path, key) for key in keys}
        _make_overaged(state_root / overaged_task)
        _make_overaged(state_root / overaged_review)

        assert asyncio.run(preview_cleanup.sweep()) == 3

        for key in (removed_task, overaged_task, overaged_review):
            assert still_running([process.pid for process in states[key].processes], 5) == []
            assert not (state_root / key).exists()
            assert not database_exists(server.url, states[key].database)
        for key in (listed_task, fresh_review):
            assert preview_runtime.ended_process(states[key]) is None
            assert (state_root / key / "state.json").exists()
            assert database_exists(server.url, states[key].database)
    finally:
        for key in keys:
            preview_runtime.stop_preview(key)


@pytest.mark.parametrize("failing_action", ["workspaces.list", "tasks.list"])
def test_no_task_or_review_preview_ends_when_the_factory_cannot_be_asked(server, state_root, monkeypatch, failing_action):
    def failed() -> Any:  # noqa: ANN401 - never answers
        raise FactoryCallError("failed", "The factory command timed out.")

    if failing_action == "workspaces.list":
        _fake_factory(monkeypatch, failed)
    else:
        _fake_factory(monkeypatch, _answer, failed)
    directories = [state_root / str(uuid4()), state_root / f"review-{uuid4()}"]
    for directory in directories:
        directory.mkdir()
        _make_overaged(directory)

    with pytest.raises(FactoryCallError):
        asyncio.run(preview_cleanup.sweep())

    assert all(directory.exists() for directory in directories)


@requires_proc
def test_the_cleanup_looks_for_the_names_live_previews_give_their_databases(database_url, tmp_path, monkeypatch):
    monkeypatch.setenv("GIGACHAD_PREVIEW_DATABASE_URL", database_url)
    workspace_id = f"ws{uuid4().hex[:12]}"
    try:
        state = _select(tmp_path, monkeypatch, workspace_id)

        assert state.database == f"gigachad_preview_{state.task_id}"
        assert state.task_id in preview_runtime.database_keys("live-")
    finally:
        workspace_preview.forget(workspace_id)


def test_only_what_ended_workspaces_left_goes(server, state_root, monkeypatch):
    ended_database, ended_directory, open_id, task_id = (str(uuid4()) for _ in range(4))
    kept_ids = {open_id, "ws-suite", uuid4().hex, f"{uuid4()}-next"}
    for workspace_id in {ended_database, *kept_ids}:
        server.create(workspace_id)
    kept_directories = {f"live-{workspace_id}" for workspace_id in kept_ids} | {task_id, f"review-{uuid4()}"}
    for name in {f"live-{ended_directory}", *kept_directories}:
        (state_root / name).mkdir()
    _fake_factory(monkeypatch, lambda: _answer(open_id), lambda: _task_answer(task_id))

    asyncio.run(preview_cleanup.sweep())

    assert server.ids() == kept_ids
    assert {entry.name for entry in state_root.iterdir() if entry.is_dir()} == kept_directories


@pytest.mark.parametrize("content", [b"{", b"\xff"], ids=["unparsable", "undecodable"])
def test_an_unreadable_state_does_not_keep_an_ended_workspaces_preview(server, state_root, monkeypatch, content):
    workspace_id = str(uuid4())
    server.create(workspace_id)
    directory = state_root / f"live-{workspace_id}"
    directory.mkdir()
    (directory / "state.json").write_bytes(content)
    _fake_factory(monkeypatch, _answer)

    assert asyncio.run(preview_cleanup.sweep()) == 1

    assert server.ids() == set()
    assert not directory.exists()


@pytest.mark.parametrize(
    "answer",
    [
        FactoryCallError("refused", "The factory is stopping."),
        FactoryCliMissing("The factory is not installed."),
        None,
        [],
        {"version": 1},
        {"version": 1, "workspaces": None},
        {"version": 1, "workspaces": [{"state": "open"}]},
        {"version": 1, "workspaces": [{"id": "0876eaf6-0000-4000-8000-000000000000"}]},
        _answer("0876eaf6"),
    ],
    ids=str,
)
def test_a_failed_or_malformed_answer_drops_nothing(server, state_root, monkeypatch, answer):
    workspace_id = str(uuid4())
    server.create(workspace_id)
    (state_root / f"live-{workspace_id}").mkdir()

    def answered() -> Any:  # noqa: ANN401 - also what the core never answers
        if isinstance(answer, Exception):
            raise answer
        return answer

    _fake_factory(monkeypatch, answered)

    with pytest.raises((FactoryCallError, FactoryCliMissing, UpstreamContractError, ValueError)):
        asyncio.run(preview_cleanup.sweep())

    assert server.ids() == {workspace_id}
    assert (state_root / f"live-{workspace_id}").exists()


def test_a_workspace_opened_while_the_sweep_runs_keeps_its_preview(server, state_root, monkeypatch):
    ended_id, opened_id = str(uuid4()), str(uuid4())
    server.create(ended_id)

    def answer_before_the_workspace_opens() -> dict[str, Any]:
        answer = _answer()
        server.create(opened_id)
        (state_root / f"live-{opened_id}").mkdir()
        return answer

    _fake_factory(monkeypatch, answer_before_the_workspace_opens)

    asyncio.run(preview_cleanup.sweep())

    assert server.ids() == {opened_id}
    assert (state_root / f"live-{opened_id}").exists()


def test_a_drop_that_fails_stops_no_other_and_is_tried_again(server, state_root, monkeypatch):
    failing_id, other_id = sorted([str(uuid4()), str(uuid4())])
    for workspace_id in (failing_id, other_id):
        server.create(workspace_id)
    _fake_factory(monkeypatch, _answer)

    def stop_preview(key: str) -> None:
        if key == f"live-{failing_id}":
            raise preview_runtime.PreviewError("The preview database could not be dropped")

    with monkeypatch.context() as failing:
        failing.setattr(preview_cleanup, "stop_preview", stop_preview)
        asyncio.run(preview_cleanup.sweep())
    assert server.ids() == {failing_id}

    asyncio.run(preview_cleanup.sweep())
    assert server.ids() == set()
