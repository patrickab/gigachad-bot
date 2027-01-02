"""Tests how agent threads work in factory workspaces, from start to deletion: turns, follow-ups and what agents are told."""

import asyncio
from contextlib import nullcontext
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from uuid import UUID

from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb
import pytest

from backend.identity import get_request_identity
from backend.routes import thread_workspace, threads, tool_server
from lib.factory_client import factory_changes, factory_cli, factory_workspaces
from lib.factory_client.factory_cli import FactoryCallError
from lib.factory_client.factory_workspaces import WorkspaceReview
from lib.foundation.upstream import UpstreamContractError
from lib.previews import workspace_preview
from lib.previews.preview_runtime import PreviewError
from lib.previews.workspace_preview import WorkspacePreview
from lib.threads import (
    engine,
    thread_sends,
    thread_workspaces,
    workspace_follow_up_store,
    workspace_follow_ups,
    workspace_reviews,
)
from lib.threads.thread_configs import ThreadConfigs
from lib.threads.thread_owners import ThreadOwners
from lib.threads.thread_ui_parts import ThreadUiParts
from lib.threads.workspace_reviews import FixReport, NoReviewToAnswer
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.factory_workspaces import workspace_answer
from tests.support.genai_host import AUTHORIZED, genai_host_token_fixture  # noqa: F401
from tests.support.git import git
from tests.support.routes import request_identity, route_client, route_pool_fixture  # noqa: F401
from tests.support.threads import (
    idle_all_threads_events_fixture,  # noqa: F401
    install_engine,
    repository_store_fixture,  # noqa: F401
    thread_summary,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

pytestmark = pytest.mark.usefixtures("clean_database")

WORKSPACE_ID = "ws-1"
AGENT_URL = "http://127.0.0.1:8150"
CONFLICT = {"files": ["b.py", "a.py"], "target": "master"}
RESOLVED = {
    "harness": "pi",
    "model": "anthropic/opus",
    "thinking": None,
    "serverTools": {},
    "provenance": [],
    "layers": [],
    "version": "v",
}


class FakeFactory:
    """The factory CLI's `workspaces.*` actions over one workspace."""

    def __init__(self, repo: Path, worktree: Path) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.reopened = 0
        self.fresh_folder = worktree.parent / "fresh"
        self.open_refusal: FactoryCallError | None = None
        self.is_off = False
        self.is_workspace_known = True
        self.release_refusals: list[FactoryCallError] = []  # one per call, before it succeeds
        self.conflict: dict[str, Any] | None = None
        self.sync_refusal: FactoryCallError | None = None
        self.view = workspace_answer(WORKSPACE_ID, repo=str(repo), path=str(worktree), base="abc")

    def actions(self) -> list[str]:
        return [action for action, _ in self.calls]

    def end(self, state: str) -> None:
        last_land = {"ok": True, "commit": "c0ffee"} if state == "landed" else None
        self.view |= {"state": state, "path": None, "lastLand": last_land}

    async def call(self, action: str, params: dict[str, Any], origin: str | None = None) -> Any:
        self.calls.append((action, params))
        if action == "workspaces.open":
            if "from" in params and not self.is_workspace_known:
                raise FactoryCallError("not_found", f"No workspace {params['from']}")
            if self.open_refusal is not None and not (self.is_off and "from" in params):
                raise self.open_refusal
            self.view["owner"] = params["owner"]
            if self.view["state"] in ("landed", "released"):
                self.reopened += 1
                fresh = {"id": f"ws-{self.reopened + 1}", "branch": f"ws/fresh-{self.reopened}", "path": str(self.fresh_folder)}
                self.view |= fresh | {"state": "open", "lastLand": None}
        elif action == "workspaces.targets":
            return {"current": "work", "branches": ["work", "master"]}
        elif action in ("workspaces.get", "workspaces.release") and not self.is_workspace_known:
            raise FactoryCallError("not_found", f"No workspace {params['id']}")
        elif action == "workspaces.sync":
            if self.sync_refusal is not None:
                raise self.sync_refusal
            return {"merged": 1, "base": "abd", "conflict": self.conflict, "reinstalled": []}
        elif action == "workspaces.release":
            if self.release_refusals:
                raise self.release_refusals.pop(0)
            self.end("released")
        elif action == "workspaces.land":
            self.view["state"] = "landing"
        elif action == "workspaces.review":
            self.view |= {"state": "open", "review": {"state": "done", "verdict": "approve", "findings": []}}
        elif action == "workspaces.rename":
            self.view["branch"] = params["branch"]
        return dict(self.view)


class FakeEngine:
    def __init__(self) -> None:
        self.created: list[tuple[str, Any]] = []
        self.sent: list[str] = []
        self.injected: list[str] = []
        self.added: list[str] = []
        self.inject_failure: Exception | None = None
        self.status: engine.ThreadStatus = "idle"
        self.running_threads: set[str] = set()  # besides all of them with `status`
        self.interrupted: list[str] = []
        self.with_subagents: set[str] = set()
        self.worktree = True
        self.create_failure: Exception | None = None
        self.move_failure: Exception | None = None
        self.is_outdated = False
        self.on_move: "Callable[[str], None]" = lambda _thread_id: None
        self.send_failure: Exception | None = None
        self.sent_keys: set[str] = set()
        self.asked_keys: list[str] = []
        self.on_send_once: Callable[[], Awaitable[None]] | None = None
        self.delete_refusal: Exception | None = None
        self.deleted: list[str] = []
        self.cwd_by_thread: dict[str, str] = {}
        self.reading: set[str] = set()

    async def resolve(self, cwd, role, deviations=None, agent=None) -> engine.Resolution:
        return engine.Resolution.model_validate(RESOLVED | {"worktree": self.worktree})

    async def create_thread(self, cwd, deviations, role=engine.CODING_ROLE, title=None, agent=None) -> engine.ThreadSummary:
        if self.create_failure is not None:
            raise self.create_failure
        thread_id = f"thread-{len(self.created)}"
        self.created.append((str(cwd), deviations))
        self.cwd_by_thread[thread_id] = str(cwd)
        return thread_summary(thread_id, cwd=str(cwd))

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        status = "running" if thread_id in self.running_threads else self.status
        is_read_only = thread_id in self.reading
        return thread_summary(thread_id, cwd=self.cwd_by_thread[thread_id], status=status, is_read_only=is_read_only)

    async def interrupt(self, thread_id: str) -> None:
        self.interrupted.append(thread_id)
        self.running_threads.discard(thread_id)

    async def threads_with_subagents(self) -> set[str]:
        return self.with_subagents

    async def cancel_subagents(self, thread_id: str) -> None:
        self.with_subagents.discard(thread_id)

    async def fork(self, thread_id: str, checkpoint_id: str) -> engine.ThreadSummary:
        fork_id = f"{thread_id}-fork"
        self.cwd_by_thread[fork_id] = self.cwd_by_thread[thread_id]
        return thread_summary(fork_id, cwd=self.cwd_by_thread[thread_id])

    async def list_sessions(self) -> list[engine.ThreadSummary]:
        return [thread_summary("busy", cwd="/w", status="running"), thread_summary("idle", cwd="/w")]

    async def move_thread(self, thread_id: str, folder: Path, *, read_only: bool = False) -> engine.ThreadSummary:
        assert self.status == "idle" and thread_id not in self.running_threads, "a running thread was moved"
        if self.move_failure is not None:
            raise self.move_failure
        if self.is_outdated:
            raise engine.EngineOutdated("no method")
        self.on_move(thread_id)
        self.cwd_by_thread[thread_id] = str(folder)
        self.reading = self.reading | {thread_id} if read_only else self.reading - {thread_id}
        return await self.get_thread(thread_id)

    def place_of(self, thread_id: str) -> tuple[str, bool]:
        """The thread's folder and whether it is read-only there."""
        return self.cwd_by_thread[thread_id], thread_id in self.reading

    async def checkpoints(self, thread_id: str) -> list[engine.Checkpoint]:
        return [engine.Checkpoint(id="cp-1", turn="t1", at="2026-11-19T10:06:00Z")]

    async def send(self, thread_id, text, images, mode) -> None:
        if self.send_failure is not None:
            raise self.send_failure
        self.sent.append(text)

    async def send_once(self, thread_id, text, images, message_key) -> engine.SentOnce:
        if self.on_send_once is not None:
            await self.on_send_once()
        self.sent_keys.add(message_key)
        self.sent.append(text)
        return engine.SentOnce(turn="turn", is_repeat=False)

    async def sent_turn(self, thread_id, message_key) -> str | None:
        self.asked_keys.append(message_key)
        return "turn" if message_key in self.sent_keys else None

    async def inject(self, thread_id, text, summary, outcome="info", *, key: str | None = None) -> str:
        if self.inject_failure is not None:
            raise self.inject_failure
        self.injected.append(text)
        return "turn"

    async def add_context(self, thread_id, text, summary, outcome="info") -> None:
        if self.inject_failure is not None:
            raise self.inject_failure
        self.added.append(text)

    async def turn_outcome(self, thread_id, turn_id) -> engine.TurnOutcome:
        return engine.TurnOutcome("completed")

    async def latest_turn(self, thread_id) -> str:
        return "turn"

    async def pending_messages(self, thread_id) -> list[engine.PendingMessage]:
        return []

    async def command(self, thread_id, name, args) -> None:
        pass

    async def set_model(self, thread_id, model) -> None:
        pass

    async def set_archived(self, thread_id, archived) -> None:
        pass

    async def require_deletable(self, thread_id) -> None:
        if self.delete_refusal is not None:
            raise self.delete_refusal

    async def delete_thread(self, thread_id) -> None:
        self.deleted.append(thread_id)


class FakePreview:
    def __init__(self) -> None:
        self.forgotten: list[str] = []
        self.prepare_failure: Exception | None = None
        self.copies_data = False

    def prepare(self, workspace_id: str, repo: Path, worktree: Path) -> WorkspacePreview:
        if self.prepare_failure is not None:
            raise self.prepare_failure
        return WorkspacePreview(
            state="starting", url=None, agent_url=AGENT_URL, error=None, app=False, copies_data=self.copies_data,
        )

    def select(self, workspace_id: str, repo: Path, worktree: Path, fresh_data: bool = False) -> WorkspacePreview:
        return self.prepare(workspace_id, repo, worktree)

    def status(self, workspace_id: str) -> WorkspacePreview | None:
        return None

    def forget(self, workspace_id: str) -> None:
        self.forgotten.append(workspace_id)


@pytest.fixture
def folders(tmp_path, monkeypatch) -> tuple[Path, Path]:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo, worktree = tmp_path / "repo", tmp_path / "worktree"
    repo.mkdir()
    worktree.mkdir()
    return repo, worktree


@pytest.fixture
def factory(folders, monkeypatch) -> FakeFactory:
    fake = FakeFactory(*folders)
    monkeypatch.setattr(factory_cli, "factory_call", fake.call)
    return fake


@pytest.fixture
def fake_engine(monkeypatch) -> FakeEngine:
    fake = FakeEngine()
    install_engine(monkeypatch, fake)
    return fake


@pytest.fixture
def preview(monkeypatch) -> FakePreview:
    fake = FakePreview()
    for name in ("prepare", "select", "status", "forget"):
        monkeypatch.setattr(workspace_preview, name, getattr(fake, name))
    return fake


@pytest.fixture
def user(pool) -> UUID:
    return create_user(pool)


@pytest.fixture
def client(user, factory, fake_engine, preview):
    identity = request_identity(user_id=user)
    return route_client(threads.router, thread_workspace.router, overrides={get_request_identity: identity})


def _start(client, folders) -> str:
    repo, _ = folders
    response = client.post("/api/threads", json={"cwd": str(repo), "title": "work"})
    assert response.status_code == 200, response.text
    return response.json()["threadId"]


def _context_file(pool, thread_id: str) -> Path:
    [context_file] = ThreadConfigs(pool).get(thread_id).deviations.context_files
    return Path(context_file)


def _notices(pool, thread_id: str) -> list[Any]:
    return [part.content for part in ThreadUiParts(pool).parts(thread_id) if part.tool == thread_workspaces.NOTICE_TOOL]


def test_a_worktree_start_runs_the_thread_in_the_workspace_folder_with_its_context_line(client, folders, fake_engine, factory, user):
    repo, worktree = folders

    thread_id = _start(client, folders)

    [(cwd, deviations)] = fake_engine.created
    assert cwd == str(worktree)
    [context_file] = deviations.context_files
    assert AGENT_URL in Path(context_file).read_text()
    assert not Path(context_file).is_relative_to(worktree)
    assert factory.calls[0] == ("workspaces.open", {"repo": str(repo), "title": "work", "owner": str(user)})
    assert client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"]["id"] == WORKSPACE_ID


@pytest.mark.parametrize(
    ("has_workspace", "fresh_data", "opened"),
    [
        (True, True, {"error": None, "notice": "data replaced"}),
        (False, True, {"error": workspace_preview.NOT_THE_PREVIEW, "notice": None}),
        (False, False, {"error": None, "notice": None}),
    ],
)
def test_the_browser_tools_open_passes_on_fresh_data_and_answers_the_data_notice(
    client, folders, pool, monkeypatch, genai_host_token, has_workspace, fresh_data, opened,
):
    thread_id = _start(client, folders) if has_workspace else "plain"
    asked_fresh_data: list[bool] = []
    ready = WorkspacePreview(
        state="ready", url=None, agent_url=AGENT_URL, error=None, app=False, data_notice="data replaced",
    )
    monkeypatch.setattr(workspace_preview, "open_for_agent", lambda *arguments: asked_fresh_data.append(arguments[-1]))
    monkeypatch.setattr(workspace_preview, "status", lambda _workspace_id: ready)
    monkeypatch.setattr(tool_server, "get_postgres_pool", lambda: pool)

    response = route_client(tool_server.router).post(
        f"/api/internal/tools/threads/{thread_id}/workspace/preview/open",
        json={"url": AGENT_URL, "fresh_data": fresh_data}, headers=AUTHORIZED,
    )

    assert response.json() == opened
    assert asked_fresh_data == ([fresh_data] if has_workspace else [])


def _changes(client, versions: dict[str, str | None]) -> dict[str, Any]:
    response = client.post("/api/threads/workspaces", json={"versions": versions})
    assert response.status_code == 200, response.text
    return response.json()


def test_the_shared_read_answers_only_states_that_differ_from_the_held_ones(client, folders, factory, pool, user):
    thread_id = _start(client, folders)
    ThreadOwners(pool, user).register("plain")
    first = _changes(client, {thread_id: None, "plain": None})["changed"]
    held = {each: change["version"] for each, change in first.items()}
    assert first[thread_id]["state"] == client.get(f"/api/threads/{thread_id}/workspace").json()
    assert first["plain"]["state"] == {"workspace": None, "preview": None}

    assert _changes(client, held) == {"changed": {}, "failed": {}, "late": []}

    factory.view["branch"] = "ws/renamed"
    second = _changes(client, held)["changed"]
    assert second.keys() == {thread_id}
    assert second[thread_id]["state"]["workspace"]["branch"] == "ws/renamed"


@pytest.mark.parametrize(
    ("failure", "entry"),
    [
        pytest.param(FactoryCallError("failed", "no answer"), {"failed": {"broken": "no answer"}, "late": []}, id="refusal"),
        pytest.param(RuntimeError("a fault"), {"failed": {"broken": "a fault"}, "late": []}, id="unexpected"),
        pytest.param(None, {"failed": {}, "late": ["broken"]}, id="hanging"),
    ],
)
def test_a_thread_that_fails_or_hangs_in_the_shared_read_leaves_the_others(client, folders, pool, user, monkeypatch, failure, entry):
    thread_id = _start(client, folders)
    ThreadOwners(pool, user).register("broken")
    read = thread_workspaces.reconciled_workspace_of

    async def read_or_fail(pool, each: str) -> Any:
        if each != "broken":
            return await read(pool, each)
        if failure is None:
            await asyncio.Event().wait()
        raise failure

    monkeypatch.setattr(thread_workspaces, "reconciled_workspace_of", read_or_fail)

    answer = _changes(client, {"broken": None, thread_id: None})

    assert answer.pop("changed").keys() == {thread_id}
    assert answer == entry


def test_the_state_tells_uncommitted_changes_as_they_come_and_go(client, folders):
    _, worktree = folders
    git(worktree, "init", "-q")
    (worktree / ".gitignore").write_text("cache\n")
    git(worktree, "add", ".")
    git(worktree, "commit", "-qm", "start")
    thread_id = _start(client, folders)

    def has_changes() -> bool:
        return client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"]["has_uncommitted_changes"]

    (worktree / "cache").touch()
    assert not has_changes()
    (worktree / "new.py").touch()
    assert has_changes()
    git(worktree, "add", ".")
    assert has_changes()
    git(worktree, "commit", "-qm", "work")
    assert not has_changes()


def test_unmerged_work_is_listed_until_it_lands_also_after_the_release(client, folders, factory):
    repo, worktree = folders
    git(repo, "init", "-q", "-b", "master")
    git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    worktree.rmdir()
    git(repo, "worktree", "add", "-q", "-b", "ws/work", str(worktree))
    thread_id = _start(client, folders)

    def unmerged() -> list[str]:
        return client.get("/api/threads/unmerged").json()

    def is_shown_unmerged() -> bool:
        return client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"]["has_unmerged_work"]

    assert unmerged() == []
    assert not is_shown_unmerged()
    (worktree / "new.py").write_text("work")
    assert unmerged() == [thread_id]
    git(worktree, "add", ".")
    git(worktree, "commit", "-qm", "work")
    assert unmerged() == [thread_id]
    assert client.get("/api/threads/unmerged", params={"threadId": thread_id}).json() == [thread_id]
    assert client.get("/api/threads/unmerged", params={"threadId": "another"}).json() == []
    assert is_shown_unmerged()
    git(repo, "worktree", "remove", str(worktree))
    factory.end("released")
    assert is_shown_unmerged()
    assert unmerged() == [thread_id]
    git(repo, "merge", "-q", "--squash", "ws/work")
    git(repo, "commit", "-qm", "landed as one commit")
    assert not is_shown_unmerged()
    assert unmerged() == []


def test_a_landed_workspace_whose_branch_was_kept_is_still_unmerged(client, folders, factory):
    repo, _ = folders
    git(repo, "init", "-q", "-b", "master")
    git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    git(repo, "checkout", "-q", "-b", "ws/work")
    (repo / "late.py").write_text("edited during the landing")
    git(repo, "add", "late.py")
    git(repo, "commit", "-qm", "late edit")
    git(repo, "checkout", "-q", "master")
    thread_id = _start(client, folders)
    factory.end("landed")
    def is_shown_unmerged() -> bool:
        return client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"]["has_unmerged_work"]

    assert is_shown_unmerged()
    assert client.get("/api/threads/unmerged").json() == [thread_id]
    git(repo, "branch", "-D", "ws/work")
    assert not is_shown_unmerged()
    assert client.get("/api/threads/unmerged").json() == []


def test_unmerged_work_is_found_after_a_rename_behind_the_apps_back(client, folders, factory):
    repo, worktree = folders
    git(repo, "init", "-q", "-b", "master")
    git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    worktree.rmdir()
    git(repo, "worktree", "add", "-q", "-b", "ws/work", str(worktree))
    thread_id = _start(client, folders)
    (worktree / "new.py").write_text("work")
    git(worktree, "add", ".")
    git(worktree, "commit", "-qm", "work")
    git(repo, "branch", "-m", "ws/work", "fix/the-form")
    factory.view["branch"] = "fix/the-form"

    client.get(f"/api/threads/{thread_id}/workspace")

    assert client.get("/api/threads/unmerged").json() == [thread_id]


def test_a_branch_name_that_is_not_utf_8_fails_no_answer(client, folders):
    repo, _ = folders
    git(repo, "init", "-q", "-b", "master")
    git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    git(repo, "branch", os.fsdecode(b"caf\xe9"))
    thread_id = _start(client, folders)

    assert client.get("/api/threads/unmerged").json() == [thread_id]


def test_a_repository_git_cannot_read_shows_the_workspace_as_unmerged(client, folders):
    thread_id = _start(client, folders)  # the folders are no git repository

    assert client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"]["has_unmerged_work"]


def test_a_repository_git_cannot_read_counts_as_unmerged_and_hides_no_other(pool, folders, user):
    repo, _ = folders
    git(repo, "init", "-q", "-b", "master")
    git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    git(repo, "branch", "ws/work")
    with pool.connection() as connection:
        for thread_id, path, branch, ended in (
            ("gone", "/nowhere", "ws/work", "released"),
            ("gone-landed", "/nowhere", "ws/work", "landed"),
            ("merged", str(repo), "ws/work", "released"),
            ("no-target", str(repo), "master", "released"),
        ):
            connection.execute("INSERT INTO agent_threads (thread_id, user_id) VALUES (%s, %s)", (thread_id, user))
            connection.execute(
                "INSERT INTO thread_workspaces (thread_id, workspace_id, is_opener, ended_state, title, repo, branch, target)"
                " VALUES (%s, %s, true, %s, 'work', %s, %s, %s)",
                (thread_id, thread_id, ended, path, branch, "deleted" if thread_id == "no-target" else "master"),
            )

    every_thread = ["gone", "gone-landed", "merged", "no-target"]
    assert thread_workspaces.unmerged_threads(pool, every_thread) == {"gone", "no-target"}
    assert thread_workspaces.unmerged_threads(pool, ["merged", "no-target"]) == {"no-target"}


def test_a_thread_that_does_not_start_releases_its_workspace(client, folders, fake_engine, factory, preview):
    fake_engine.create_failure = engine.EngineRejected(400, "bad role")

    assert client.post("/api/threads", json={"cwd": str(folders[0])}).status_code == 400

    assert factory.actions() == ["workspaces.open", "workspaces.release"]
    assert preview.forgotten == [WORKSPACE_ID]


def test_a_thread_whose_preview_gets_no_port_answers_503_with_the_reason(client, folders, fake_engine, factory, preview):
    preview.prepare_failure = PreviewError("No free preview port for backend in 8100-8199")

    response = client.post("/api/threads", json={"cwd": str(folders[0])})

    assert (response.status_code, response.json()) == (503, {"detail": "No free preview port for backend in 8100-8199"})
    assert (fake_engine.created, factory.actions()) == ([], ["workspaces.open", "workspaces.release"])


def test_a_folder_in_no_registered_repository_starts_the_thread_there(client, folders, fake_engine, factory):
    factory.open_refusal = FactoryCallError("not_found", "not a registered repository")

    thread_id = _start(client, folders)

    assert fake_engine.created == [(str(folders[0]), fake_engine.created[0][1])]
    assert fake_engine.created[0][1].context_files is None
    assert client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"] is None


@pytest.mark.parametrize("reason", ["unconfigured", "off"])
def test_a_repository_without_worktrees_starts_the_thread_in_its_checkout(client, folders, fake_engine, factory, reason):
    factory.open_refusal = FactoryCallError("refused", "no worktree here", {"noWorktree": reason})

    _start(client, folders)

    assert [cwd for cwd, _ in fake_engine.created] == [str(folders[0])]


def test_the_branches_say_why_a_session_gets_no_worktree(folders, monkeypatch):
    async def call(_action, _params):
        return {"current": None, "branches": [], "noWorktree": "off"}

    async def not_registered(_action, _params):
        raise FactoryCallError("not_found", "not registered")

    monkeypatch.setattr(factory_cli, "factory_call", call)
    assert asyncio.run(thread_workspaces.workspace_targets(folders[0])).no_worktree == "off"
    monkeypatch.setattr(factory_cli, "factory_call", not_registered)
    monkeypatch.setattr(thread_workspaces, "remembered_main_checkout", lambda folder: folder)
    marker = folders[0] / ".git"
    marker.mkdir(exist_ok=True)
    assert asyncio.run(thread_workspaces.workspace_targets(folders[0])).no_worktree == "unconfigured"
    # A submodule's marker is a file
    monkeypatch.setattr(thread_workspaces, "remembered_main_checkout", lambda folder: folder / "submodule")
    (folders[0] / "submodule").mkdir()
    (folders[0] / "submodule" / ".git").write_text("gitdir: elsewhere")
    assert asyncio.run(thread_workspaces.workspace_targets(folders[0])) is None
    monkeypatch.setattr(thread_workspaces, "remembered_main_checkout", lambda _folder: None)
    assert asyncio.run(thread_workspaces.workspace_targets(folders[0])) is None


def test_a_busy_factory_fails_the_start(client, folders, fake_engine, factory):
    factory.open_refusal = FactoryCallError("busy", "no free slot")

    response = client.post("/api/threads", json={"cwd": str(folders[0])})

    assert response.status_code == 409
    assert response.json()["detail"]["message"] == "no free slot"
    assert fake_engine.created == []


def test_a_send_syncs_first_and_tells_each_new_conflict_once(client, folders, fake_engine, factory):
    thread_id = _start(client, folders)
    factory.view["behind"] = 1

    def send() -> list[str]:
        """The context the agent got before the message."""
        fake_engine.added.clear()
        assert client.post(f"/api/threads/{thread_id}/send", json={"text": "go"}).status_code == 204
        return list(fake_engine.added)

    factory.conflict = CONFLICT
    first = send()
    repeated = send()
    factory.conflict = None
    resolved = send()
    factory.conflict = {"files": ["a.py", "b.py"], "target": "master"}
    recurred = send()

    assert factory.actions()[-2:] == ["workspaces.get", "workspaces.sync"]
    assert len(first) == 1 and "`a.py`, `b.py`" in first[0]
    assert (repeated, resolved) == ([], [])
    assert set(fake_engine.sent) == {"go"}
    assert recurred == first


def test_a_send_syncs_only_a_workspace_that_is_behind_or_in_conflict(client, folders, fake_engine, factory):
    thread_id = _start(client, folders)

    def send() -> tuple[list[str], int]:
        """The context the agent got before the message and how often its workspace was synced for it."""
        earlier = len(factory.calls)
        fake_engine.added.clear()
        assert client.post(f"/api/threads/{thread_id}/send", json={"text": "go"}).status_code == 204
        return list(fake_engine.added), factory.actions()[earlier:].count("workspaces.sync")

    factory.conflict = CONFLICT
    factory.view["behind"] = 1
    behind = send()
    factory.view["behind"] = 0
    up_to_date = send()
    factory.view["behind"] = 1
    behind_again = send()
    factory.view |= {"behind": 0, "conflict": CONFLICT}
    in_conflict = send()

    assert up_to_date == ([], 0)
    assert behind[0][0].startswith("This worktree conflicts with") and behind[1] == 1
    assert behind_again == behind
    assert in_conflict == ([], 1)


def test_a_message_reaches_the_agent_with_the_reason_when_the_target_was_rewritten(client, folders, fake_engine, factory):
    thread_id = _start(client, folders)
    factory.view |= {"base": "", "behind": 1}
    refusal = "the branch shares no commit with its target"
    factory.sync_refusal = FactoryCallError("refused", refusal, {"unrelatedHistory": True})
    fake_engine.added.clear()

    response = client.post(f"/api/threads/{thread_id}/send", json={"text": "move your commits over"})

    assert response.status_code == 204
    assert fake_engine.sent[-1] == "move your commits over"
    assert len(fake_engine.added) == 1 and refusal in fake_engine.added[0]


def test_no_sync_while_the_thread_runs(client, folders, fake_engine, factory):
    thread_id = _start(client, folders)
    fake_engine.status = "running"
    factory.view["behind"] = 1
    factory.conflict = CONFLICT

    response = client.post(f"/api/threads/{thread_id}/send", json={"text": "steer", "mode": "steer"})

    assert response.status_code == 204
    assert "workspaces.sync" not in factory.actions()
    assert fake_engine.sent == ["steer"]


def test_answers_given_after_a_reopening_are_stored_with_the_review_they_belong_to(client, folders, factory, pool):
    thread_id, other_thread_id = _start(client, folders), _start(client, folders)
    finding = {"id": "f1", "severity": "medium", "file": "a.py", "line": 1, "claim": "Wrong", "failing_scenario": None, "fix": None}
    review = WorkspaceReview.model_validate({"state": "done", "verdict": "changes", "findings": [finding], "has_brief": True})
    answer = {"finding": "f1", "answer": "fixed", "reason": "Done"}
    report = FixReport.model_validate({"summary": "Fixed it.", "findings": [answer]})
    workspace_reviews.record_start(pool, "ws-of-another", other_thread_id)
    workspace_reviews.record_end(pool, "ws-of-another", review)
    with pytest.raises(NoReviewToAnswer):
        asyncio.run(thread_workspaces.report_fixes(pool, thread_id, report))
    workspace_reviews.record_start(pool, WORKSPACE_ID, thread_id)
    workspace_reviews.record_end(pool, WORKSPACE_ID, review)
    factory.end("released")
    assert _send(client, thread_id, "go on").status_code == 204
    assert factory.view["id"] != WORKSPACE_ID

    asyncio.run(thread_workspaces.report_fixes(pool, thread_id, report))

    [settled] = workspace_reviews.findings_to_settle(pool, WORKSPACE_ID)
    assert (settled.answer, settled.reason) == ("fixed", "Done")
    with pytest.raises(NoReviewToAnswer):
        asyncio.run(thread_workspaces.report_fixes(pool, thread_id, report))


@pytest.mark.parametrize("ended_state", ["landed", "released"])
def test_an_ended_workspace_is_told_once_and_takes_commands_only_after_a_landing(
    client, folders, factory, preview, pool, ended_state
):
    thread_id = _start(client, folders)
    context_file = _context_file(pool, thread_id)
    factory.end(ended_state)

    async def read_concurrently() -> None:
        await asyncio.gather(*(thread_workspaces.reconciled_workspace_of(pool, thread_id) for _ in range(4)))

    asyncio.run(read_concurrently())
    state = client.get(f"/api/threads/{thread_id}/workspace").json()

    assert state["workspace"]["state"] == ended_state
    assert state["preview"] is None
    assert len(_notices(pool, thread_id)) == 1
    assert preview.forgotten == [WORKSPACE_ID]
    assert not context_file.exists()
    shell = client.post(f"/api/threads/{thread_id}/shell", json={"command": "pwd", "context": False})
    command = client.post(f"/api/threads/{thread_id}/command", json={"name": "compact"})
    if ended_state == "released":
        assert (shell.status_code, command.status_code) == (409, 409)
    else:
        assert (shell.json()["output"].strip(), command.status_code) == (str(folders[0]), 204)


def test_a_targets_answer_of_an_unknown_shape_is_a_broken_upstream_contract(folders, monkeypatch):
    async def answer_without_branches(*_args: object) -> dict[str, str]:
        return {"current": "work"}

    monkeypatch.setattr(factory_cli, "factory_call", answer_without_branches)

    with pytest.raises(UpstreamContractError):
        asyncio.run(factory_workspaces.list_targets(folders[0]))


def test_a_workspace_of_an_older_release_lacks_only_what_that_release_does_not_answer(client, folders, factory):
    thread_id = _start(client, folders)
    # Without `fullRun`, `startCommit` and the conflict's `since` and `toldFiles`
    factory.view |= {"state": "conflict", "conflict": CONFLICT}

    answer = client.get(f"/api/threads/{thread_id}/workspace")

    assert answer.status_code == 200, answer.text
    workspace = answer.json()["workspace"]
    assert workspace["conflict"] == CONFLICT
    assert (workspace["full_run"], workspace["start_commit"]) == (None, None)


def test_a_full_run_of_an_older_release_has_no_proof(folders, factory):
    factory.view |= {"state": "landed", "fullRun": {"state": "running", "failing": None, "fixTask": None}}

    workspace = asyncio.run(factory_workspaces.get_workspace(WORKSPACE_ID))

    assert workspace.full_run is not None
    assert workspace.full_run.proof is None


@pytest.mark.parametrize(
    ("action", "answer"),
    [
        ("workspaces.get", {"id": WORKSPACE_ID, "title": "without the rest"}),
        ("workspaces.list", {"version": 1}),
        ("workspaces.sync", None),
    ],
)
def test_a_workspace_answer_without_a_required_field_is_a_broken_upstream_contract(monkeypatch, action, answer):
    async def answer_incompletely(*_args: object) -> object:
        return answer

    monkeypatch.setattr(factory_cli, "factory_call", answer_incompletely)
    reads = {
        "workspaces.get": lambda: factory_workspaces.get_workspace(WORKSPACE_ID),
        "workspaces.list": factory_workspaces.list_workspaces,
        "workspaces.sync": lambda: factory_workspaces.sync_workspace(WORKSPACE_ID),
    }

    with pytest.raises(UpstreamContractError):
        asyncio.run(reads[action]())


REVIEW_FINDING = {
    "id": "f1",
    "file": "a.py",
    "line": 1,
    "severity": "high",
    "claim": "x",
    "failing_scenario": "Save twice",
    "fix": "Lock it",
}


@pytest.mark.parametrize(
    ("last_land", "shown_last_land"),
    [
        ({"ok": True, "commit": "c0ffee"}, {"ok": True, "commit": "c0ffee", "reason": None, "detail": None}),
        (
            {"ok": False, "reason": "gates", "detail": "lint failed"},
            {"ok": False, "commit": None, "reason": "gates", "detail": "lint failed"},
        ),
    ],
    ids=["landed", "failed"],
)
@pytest.mark.parametrize(
    ("review", "shown_review"),
    [
        (
            {"state": "running"},
            {"state": "running", "verdict": None, "findings": [], "failure": None, "has_brief": False},
        ),
        (
            {
                "state": "done",
                "verdict": "changes",
                "findings": ["a.py:1 high: x"],
                "typedFindings": [REVIEW_FINDING],
                "failure": None,
                "brief": "secret",
            },
            {
                "state": "done",
                "verdict": "changes",
                "findings": [REVIEW_FINDING | {"unchanged": None}],
                "failure": None,
                "has_brief": True,
            },
        ),
        (
            {"state": "done", "verdict": "changes", "findings": ["it broke"], "typedFindings": [], "failure": "it broke"},
            {"state": "done", "verdict": None, "findings": [], "failure": "it broke", "has_brief": False},
        ),
    ],
    ids=["reviewing", "reviewed", "review-failed"],
)
def test_the_json_of_a_threads_workspace_has_these_fields_and_no_other(
    client, folders, factory, last_land, shown_last_land, review, shown_review
):
    thread_id = _start(client, folders)
    conflict = CONFLICT | {"since": "c0ffee", "toldFiles": ["a.py"]}
    factory.view |= {"startCommit": "abc", "conflict": conflict, "lastLand": last_land, "review": review, "commitMessage": "m"}

    workspace = client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"]

    # The rounds have a contract of their own.
    assert {name: value for name, value in workspace.items() if name != "review_rounds"} == {
        "id": WORKSPACE_ID,
        "title": "work",
        "repo": str(folders[0]),
        "branch": "ws/work",
        "target": "master",
        "path": str(folders[1]),
        "state": "open",
        "behind": 0,
        "start_commit": "abc",
        "conflict": CONFLICT,
        "last_land": shown_last_land,
        "review": shown_review,
        "full_run": None,
        "follow_up": None,
        "has_uncommitted_changes": False,
        "has_unmerged_work": True,  # the folders are no git repository
        "gate_progress": None,
    }
    assert "review_rounds" in workspace


def test_the_end_notice_of_a_landing_names_the_work_that_stayed_on_the_branch(client, folders, factory, pool):
    thread_id = _start(client, folders)
    factory.end("landed")
    detail = "the branch ws/work stays: it holds work that did not land on master"
    factory.view["lastLand"]["detail"] = detail

    client.get(f"/api/threads/{thread_id}/workspace")

    [notice] = _notices(pool, thread_id)
    assert detail in notice


def _send(client, thread_id: str, text: str, message_key: str | None = None):
    return client.post(f"/api/threads/{thread_id}/send", json={"text": text, "message_key": message_key})


def _advance(pool, rounds: int = 1) -> None:
    for _ in range(rounds):
        asyncio.run(workspace_follow_ups.advance(pool))


def _land_after_review(pool, factory, thread_id: str, after_merge: str, *, new_worktree: bool | None = None) -> None:
    """Bring the workspace from the agent's review request to its landing, not noticed yet.

    By default work left goes on in a new worktree.
    """
    new_worktree = bool(after_merge) if new_worktree is None else new_worktree
    asyncio.run(thread_workspaces.start_review(pool, thread_id, "brief", after_merge, new_worktree=new_worktree))
    _advance(pool, rounds=2)
    assert factory.view["state"] == "landing"
    factory.end("landed")


def test_a_landing_wakes_the_agent_for_each_planned_step_in_a_fresh_workspace(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    for step, workspace_id in (("Build the table.", "ws-2"), ("Build the chart.", "ws-3")):
        fake_engine.injected.clear()
        _land_after_review(pool, factory, thread_id, step)
        client.get(f"/api/threads/{thread_id}/workspace")  # the browser may notice the landing first
        fake_engine.inject_failure = engine.EngineUnreached("down")
        _advance(pool, rounds=3)
        fake_engine.inject_failure = None
        _advance(pool, rounds=3)

        approved, woken = fake_engine.injected
        assert "you are woken once it landed" in approved
        assert str(factory.fresh_folder) in woken and woken.endswith(step)
        assert factory.view["id"] == workspace_id
        assert workspace_follow_up_store.pending_follow_ups(pool) == {}
    assert _send(client, thread_id, "nice").status_code == 204
    assert fake_engine.sent == ["nice"]


def test_a_landing_with_nothing_left_has_the_agent_report_from_the_repository(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    _land_after_review(pool, factory, thread_id, "")
    fake_engine.move_failure = engine.EngineUnavailable("down")
    _advance(pool, rounds=3)
    injected_in_the_slot = len(fake_engine.injected)
    fake_engine.move_failure = None
    _advance(pool, rounds=3)

    assert (injected_in_the_slot, len(fake_engine.injected), factory.reopened) == (1, 2, 0)
    assert "summary of what this entire session did" in fake_engine.injected[1]
    assert fake_engine.cwd_by_thread[thread_id] == str(folders[0])
    assert ThreadConfigs(pool).get(thread_id).deviations.context_files == []  # the engine refuses a turn naming a deleted one
    assert workspace_follow_up_store.pending_follow_ups(pool) == {}
    assert _send(client, thread_id, "one more").status_code == 204
    assert ThreadConfigs(pool).get(thread_id).deviations.context_files == []


def test_notes_without_a_new_worktree_reach_the_agent_in_the_repository(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    _land_after_review(pool, factory, thread_id, "Start the waves.", new_worktree=False)
    _advance(pool, rounds=3)

    assert factory.reopened == 0
    assert fake_engine.cwd_by_thread[thread_id] == str(folders[0])
    assert "can read but not change" in fake_engine.injected[1]
    assert fake_engine.injected[1].endswith("Start the waves.")


@pytest.mark.parametrize("after_merge", ["Build the table.", ""], ids=["plan", "report"])
def test_a_message_after_the_landing_takes_the_place_of_the_planned_turn(
    client, folders, fake_engine, factory, pool, after_merge
):
    thread_id = _start(client, folders)
    _land_after_review(pool, factory, thread_id, after_merge)
    assert _send(client, thread_id, "stop here").status_code == 204
    _advance(pool, rounds=3)

    assert (len(fake_engine.injected), len(fake_engine.sent), factory.reopened) == (1, 1, 0)


def test_a_planned_turn_without_a_free_slot_is_left_to_the_user(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    _land_after_review(pool, factory, thread_id, "Build the table.")
    factory.open_refusal = FactoryCallError("busy", "no free pi-slot")
    _advance(pool, rounds=3)
    assert "no free pi-slot" not in _notices(pool, thread_id)[-1]  # the landed workspace may free its own any moment
    _advance(pool, rounds=workspace_follow_ups.MAX_WAKE_TRIES)

    assert "no free pi-slot" in _notices(pool, thread_id)[-1]
    assert (len(fake_engine.injected), workspace_follow_up_store.pending_follow_ups(pool)) == (1, {})


def test_a_landing_that_no_fix_can_help_is_told_when_the_agent_was_to_go_on(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    _land_after_review(pool, factory, thread_id, "Build the table.")
    factory.view |= {"state": "open", "lastLand": {"ok": False, "reason": "moved", "detail": "master moved: land again"}}
    _advance(pool, rounds=2)

    assert "master moved: land again" in _notices(pool, thread_id)[-1]
    assert (len(fake_engine.injected), workspace_follow_up_store.pending_follow_ups(pool)) == (1, {})


@pytest.mark.parametrize("failure", [PreviewError("no free preview port"), OSError("no free preview port")], ids=["preview", "disk"])
def test_a_planned_turn_without_a_preview_opens_one_workspace_only(
    client, folders, fake_engine, factory, pool, preview, failure
):
    thread_id = _start(client, folders)
    _land_after_review(pool, factory, thread_id, "Build the table.")
    preview.prepare_failure = failure
    _advance(pool, rounds=4)

    assert factory.reopened == 1
    assert [notice for notice in _notices(pool, thread_id) if "no free preview port" in notice] == _notices(pool, thread_id)[-1:]
    assert workspace_follow_up_store.pending_follow_ups(pool) == {}


@pytest.mark.parametrize(("after_merge", "opened"), [("Build the table.", 3), ("", 0)], ids=["plan", "report"])
def test_a_thread_that_cannot_be_moved_is_left_to_the_user(
    client, folders, fake_engine, factory, pool, monkeypatch, after_merge, opened
):
    thread_id = _start(client, folders)
    _land_after_review(pool, factory, thread_id, after_merge)
    fake_engine.move_failure = engine.EngineUnavailable("the move broke")
    call = factory.call
    landed_view = dict(factory.view)

    async def call_with_the_landed_view(action, params, origin=None):
        if action == "workspaces.get":  # the released fresh one is not the thread's
            return landed_view
        return await call(action, params, origin)

    monkeypatch.setattr(factory_cli, "factory_call", call_with_the_landed_view)
    _advance(pool, rounds=workspace_follow_ups.MAX_WAKE_TRIES + 5)

    assert factory.actions().count("workspaces.open") == 1 + opened
    assert sum("could not be woken" in notice for notice in _notices(pool, thread_id)) == 1
    assert workspace_follow_up_store.pending_follow_ups(pool) == {}


def test_a_refused_message_that_notices_the_landing_calls_off_the_planned_turn(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    _land_after_review(pool, factory, thread_id, "Build the table.")
    fake_engine.move_failure = engine.EngineUnavailable("down")
    with pytest.raises(engine.EngineUnavailable):
        asyncio.run(thread_sends.send(pool, thread_id, "stop here"))
    fake_engine.move_failure = None
    _advance(pool, rounds=3)

    assert (len(fake_engine.injected), factory.reopened) == (1, 0)


def test_a_refused_message_still_calls_off_the_planned_turn(client, folders, fake_engine, factory, pool, monkeypatch):
    thread_id = _start(client, folders)
    _land_after_review(pool, factory, thread_id, "Build the table.")
    client.get(f"/api/threads/{thread_id}/workspace")
    monkeypatch.setattr(workspace_follow_up_store, "CONTINUATION_WAIT_SECONDS", 0)

    async def send_while_the_session_moves() -> None:
        async with workspace_follow_up_store.continuation_lock(pool, thread_id):
            with pytest.raises(thread_workspaces.WorkspaceEnded):
                await thread_sends.send(pool, thread_id, "stop here")

    asyncio.run(send_while_the_session_moves())
    _advance(pool, rounds=3)

    assert (len(fake_engine.injected), factory.reopened) == (1, 0)


def test_a_repeat_leaves_the_worktree_and_its_waiting_merge_alone(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    assert _send(client, thread_id, "go on", "key-1").status_code == 204
    fake_engine.running_threads = {thread_id}
    asyncio.run(thread_workspaces.land(pool, thread_id))
    fake_engine.running_threads = set()
    factory.view["behind"] = 1
    factory.conflict = CONFLICT
    merge = workspace_follow_up_store.pending_follow_ups(pool)
    calls_before = len(factory.calls)

    assert _send(client, thread_id, "go on", "key-1").status_code == 204

    assert merge[thread_id].step == "waiting"
    assert workspace_follow_up_store.pending_follow_ups(pool) == merge
    assert "workspaces.sync" not in factory.actions()[calls_before:]
    assert (fake_engine.sent, fake_engine.added) == (["go on"], [])


def test_a_repeat_after_the_landing_moves_nothing_and_keeps_the_planned_turn(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    assert _send(client, thread_id, "go on", "key-1").status_code == 204
    _land_after_review(pool, factory, thread_id, "Build the table.")
    client.get(f"/api/threads/{thread_id}/workspace")
    planned = workspace_follow_up_store.pending_follow_ups(pool)
    place = fake_engine.place_of(thread_id)

    assert _send(client, thread_id, "go on", "key-1").status_code == 204

    assert planned[thread_id].kind == "continue"
    assert workspace_follow_up_store.pending_follow_ups(pool) == planned
    assert (fake_engine.place_of(thread_id), factory.reopened) == (place, 0)
    assert (fake_engine.sent, fake_engine.added) == (["go on"], [])


def test_a_new_keyed_message_takes_the_place_of_the_planned_turn(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    _land_after_review(pool, factory, thread_id, "Build the table.")
    client.get(f"/api/threads/{thread_id}/workspace")

    assert _send(client, thread_id, "stop here", "key-1").status_code == 204

    assert workspace_follow_up_store.pending_follow_ups(pool) == {}
    assert fake_engine.sent == ["stop here"]


def test_a_repeat_during_the_first_attempt_waits_for_it_and_changes_nothing(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    planned_turn = workspace_follow_up_store.PendingWake(wake_notes="Build the table.")

    async def send_twice_at_once() -> None:
        first_reached_engine, engine_answers = asyncio.Event(), asyncio.Event()

        async def answer_late() -> None:
            first_reached_engine.set()
            await engine_answers.wait()

        fake_engine.on_send_once = answer_late
        async with asyncio.timeout(10), asyncio.TaskGroup() as sends:
            sends.create_task(thread_sends.send(pool, thread_id, "go on", message_key="key-1"))
            await first_reached_engine.wait()
            with pool.connection() as connection:
                connection.execute(
                    "UPDATE thread_workspaces SET follow_up = %s WHERE thread_id = %s",
                    (Jsonb(planned_turn.model_dump()), thread_id),
                )
            factory.view["behind"] = 1
            asked_before = len(fake_engine.asked_keys)
            repeat = sends.create_task(_refused_repeat(pool, thread_id, "key-1"))
            while len(fake_engine.asked_keys) == asked_before:
                await asyncio.sleep(0.01)
            engine_answers.set()
            await repeat

    asyncio.run(send_twice_at_once())

    assert workspace_follow_up_store.pending_follow_ups(pool) == {thread_id: planned_turn}
    assert "workspaces.sync" not in factory.actions()
    assert (fake_engine.sent, fake_engine.added) == (["go on"], [])


async def _refused_repeat(pool, thread_id: str, message_key: str) -> None:
    with pytest.raises(thread_workspaces.MessageAlreadySent):
        await thread_sends.send(pool, thread_id, "go on", message_key=message_key)


def test_a_message_during_the_merge_reads_the_main_checkout_and_leaves_the_merge_alone(
    client, folders, fake_engine, factory, pool
):
    thread_id = _start(client, folders)
    asyncio.run(thread_workspaces.start_review(pool, thread_id, "brief", "Build the table.", new_worktree=True))
    _advance(pool, rounds=2)
    merge = workspace_follow_up_store.pending_follow_ups(pool)
    calls_before = len(factory.calls)

    assert _send(client, thread_id, "what merges?").status_code == 204
    place = fake_engine.place_of(thread_id)
    context_files = ThreadConfigs(pool).get(thread_id).deviations.context_files
    fake_engine.running_threads = {thread_id}
    assert _send(client, thread_id, "and why?").status_code == 204

    assert (factory.view["state"], merge[thread_id].step) == ("landing", "landing")
    assert workspace_follow_up_store.pending_follow_ups(pool) == merge
    assert (place, context_files) == ((str(folders[0]), True), [])
    assert ["work is still merging" in text for text in fake_engine.added] == [True]
    assert fake_engine.sent == ["what merges?", "and why?"]
    assert set(factory.actions()[calls_before:]) == {"workspaces.get"}


def test_a_question_after_a_landing_opens_no_workspace(client, folders, fake_engine, factory):
    thread_id = _start(client, folders)
    factory.end("landed")

    assert _send(client, thread_id, "what changed?").status_code == 204
    fake_engine.running_threads = {thread_id}
    assert _send(client, thread_id, "and why?").status_code == 204

    assert fake_engine.place_of(thread_id) == (str(folders[0]), True)
    assert factory.reopened == 0
    [note] = fake_engine.added
    assert "landed on `master`" in note and "`request_worktree`" in note
    assert fake_engine.sent == ["what changed?", "and why?"]


def test_a_session_that_reads_again_is_told_again_and_a_refused_note_is_repeated(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    factory.end("landed")
    fake_engine.inject_failure = engine.EngineUnreached("down")
    assert _send(client, thread_id, "refused").status_code != 204
    fake_engine.inject_failure = None
    _send(client, thread_id, "what changed?")
    _request(pool, thread_id)
    _send(client, thread_id, "go on")
    factory.end("landed")
    _send(client, thread_id, "and now?")

    assert fake_engine.sent == ["what changed?", "go on", "and now?"]
    first, moved, second = fake_engine.added
    assert "You now read the main checkout" in first and "You now read the main checkout" in second
    assert "Your old worktree is gone" in moved


def _request(pool, thread_id: str, task: str = "Build the chart.") -> None:
    asyncio.run(thread_workspaces.request_worktree(pool, thread_id, task))


def test_a_request_after_a_landing_wakes_the_agent_once_in_a_fresh_workspace(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    factory.end("landed")
    _send(client, thread_id, "build a chart")
    fake_engine.running_threads = {thread_id}
    _request(pool, thread_id, "Build a table.")
    _request(pool, thread_id)
    _advance(pool, rounds=2)
    reopened_during_the_turn = factory.reopened
    fake_engine.running_threads = set()
    fake_engine.inject_failure = engine.EngineUnreached("down")
    _advance(pool, rounds=2)
    fake_engine.inject_failure = None
    _advance(pool, rounds=3)

    [woken] = fake_engine.injected
    assert (reopened_during_the_turn, factory.reopened) == (0, 1)
    assert fake_engine.place_of(thread_id) == (str(factory.fresh_folder), False)
    assert str(factory.fresh_folder) in woken and woken.endswith("Build the chart.")
    assert _context_file(pool, thread_id).exists()
    assert _send(client, thread_id, "nice").status_code == 204
    assert fake_engine.sent[-1] == "nice"


@pytest.mark.parametrize("has_landed", [True, False], ids=["landed", "failed-for-good"])
def test_a_request_made_during_a_merge_is_carried_out_once_it_ended(
    client, folders, fake_engine, factory, pool, has_landed
):
    thread_id = _start(client, folders)
    client.post(f"/api/threads/{thread_id}/workspace/land")
    _send(client, thread_id, "then build a chart")
    _request(pool, thread_id)
    _advance(pool, rounds=3)
    injected_during_the_merge = list(fake_engine.injected)
    if has_landed:
        factory.end("landed")
    else:
        factory.view |= {"state": "open", "lastLand": {"ok": False, "reason": "moved", "detail": "master moved"}}
    _advance(pool, rounds=4)

    folder = factory.fresh_folder if has_landed else folders[1]
    [woken] = fake_engine.injected
    assert (injected_during_the_merge, factory.reopened) == ([], int(has_landed))
    assert str(folder) in woken and woken.endswith("Build the chart.")
    assert fake_engine.place_of(thread_id) == (str(folder), False)
    assert _context_file(pool, thread_id).exists()


def test_a_message_takes_the_pending_request_along(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    factory.end("landed")
    client.get(f"/api/threads/{thread_id}/workspace")
    _request(pool, thread_id)
    assert _send(client, thread_id, "in blue").status_code == 204
    _advance(pool, rounds=2)

    [context] = fake_engine.added
    assert "Build the chart." in context
    assert fake_engine.sent == ["in blue"]
    assert (factory.reopened, fake_engine.injected) == (1, [])


@pytest.mark.parametrize("is_answering", [False, True], ids=["idle", "answering"])
def test_a_review_click_moves_a_reading_session_back_unless_it_is_answering(
    client, folders, fake_engine, factory, is_answering
):
    thread_id = _start(client, folders)
    asyncio.run(engine.move_thread(thread_id, folders[0], read_only=True))
    fake_engine.running_threads = {thread_id} if is_answering else set()

    response = client.post(f"/api/threads/{thread_id}/workspace/review")

    if is_answering:
        assert (response.status_code, fake_engine.injected) == (409, [])
        assert "Try again" in response.json()["detail"]
    else:
        assert fake_engine.place_of(thread_id) == (str(folders[1]), False)
        assert fake_engine.injected[0].endswith(thread_workspaces.REVIEW_REQUEST)


def test_a_review_click_tells_once_of_a_worktree_that_was_replaced_without_a_turn(client, folders, fake_engine, factory, pool):
    async def replace_worktree(thread_id: str) -> None:
        async with thread_workspaces.place_for_turn(pool, thread_id, "work"):
            pass

    thread_id = _start(client, folders)
    factory.end("released")
    asyncio.run(replace_worktree(thread_id))
    client.post(f"/api/threads/{thread_id}/workspace/review")
    _send(client, thread_id, "and more")

    [review_request] = fake_engine.injected
    assert "Your old worktree is gone" in review_request and str(factory.fresh_folder) in review_request
    assert review_request.endswith(thread_workspaces.REVIEW_REQUEST)
    assert fake_engine.added == []


def test_a_message_after_a_release_continues_in_a_fresh_workspace(client, folders, fake_engine, factory, pool, user):
    thread_id = _start(client, folders)
    released_context = _context_file(pool, thread_id)
    factory.end("released")

    assert _send(client, thread_id, "go on").status_code == 204
    assert _send(client, thread_id, "and more").status_code == 204

    workspace = client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"]
    assert (workspace["id"], workspace["state"], workspace["branch"]) == ("ws-2", "open", "ws/fresh-1")
    assert fake_engine.cwd_by_thread[thread_id] == str(factory.fresh_folder)
    assert factory.view["owner"] == str(user)
    [_, reopened] = [params for action, params in factory.calls if action == "workspaces.open"]
    assert reopened["from"] == WORKSPACE_ID
    context_file = _context_file(pool, thread_id)
    assert context_file != released_context
    assert "ws/fresh-1" in context_file.read_text()
    [note] = fake_engine.added
    assert str(factory.fresh_folder) in note
    assert fake_engine.sent == ["go on", "and more"]
    assert client.post(f"/api/threads/{thread_id}/archive", json={"archived": True}).status_code == 204
    assert factory.calls[-1] == ("workspaces.release", {"id": "ws-2"})


@pytest.mark.parametrize("ended_state", ["landed", "released"])
def test_an_ended_workspace_gives_its_session_back_to_the_repository(client, folders, fake_engine, factory, ended_state):
    repo, worktree = folders
    thread_id = _start(client, folders)
    factory.end(ended_state)
    fake_engine.status = "running"
    client.get(f"/api/threads/{thread_id}/workspace")
    assert fake_engine.cwd_by_thread[thread_id] == str(worktree)

    fake_engine.status = "idle"
    fake_engine.move_failure = engine.EngineUnavailable("down")
    assert client.get(f"/api/threads/{thread_id}/workspace").status_code == 200
    fake_engine.move_failure = None
    client.get(f"/api/threads/{thread_id}/workspace")
    place_after_the_end = fake_engine.place_of(thread_id)
    fake_engine.reading.clear()  # as moved there writable by an older backend
    client.get(f"/api/threads/{thread_id}/workspace")

    assert place_after_the_end == fake_engine.place_of(thread_id) == (str(repo), True)


def test_a_thread_starts_on_the_picked_branch_and_continues_on_it(client, folders, fake_engine, factory):
    repo = str(folders[0])
    offered = client.get("/api/threads/branches", params={"cwd": repo}).json()
    assert offered == {"current": "work", "branches": ["work", "master"], "no_worktree": None}
    factory.view["target"] = "work"
    thread_id = client.post("/api/threads", json={"cwd": repo, "branch": "work"}).json()["threadId"]
    factory.end("released")
    assert _send(client, thread_id, "go on").status_code == 204

    assert [params["target"] for action, params in factory.calls if action == "workspaces.open"] == ["work", "work"]
    fake_engine.worktree = False
    assert client.get("/api/threads/branches", params={"cwd": repo}).json() is None


def test_a_deleted_target_branch_continues_on_the_default_branch(client, folders, fake_engine, factory, monkeypatch):
    repo = str(folders[0])
    factory.view["target"] = "work"
    thread_id = client.post("/api/threads", json={"cwd": repo, "branch": "work"}).json()["threadId"]
    factory.end("released")
    call = factory.call

    async def call_without_target(action, params, origin=None):
        if params.get("target") == "work":
            raise FactoryCallError("not_found", "no local branch work")
        if action == "workspaces.open":
            factory.view["target"] = "master"
        return await call(action, params, origin)

    monkeypatch.setattr(factory_cli, "factory_call", call_without_target)

    assert _send(client, thread_id, "go on").status_code == 204
    assert client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"]["target"] == "master"


def test_a_repository_no_longer_registered_refuses_the_message_with_the_reason(client, folders, fake_engine, factory):
    thread_id = _start(client, folders)
    factory.end("released")
    factory.open_refusal = FactoryCallError("not_found", "not registered")

    refused = _send(client, thread_id, "go on")

    assert refused.status_code == 409
    assert "The factory no longer knows it or" in refused.text


def test_a_message_waits_while_the_session_moves_back(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    factory.end("released")

    async def workspace_of_the_turn() -> thread_workspaces.ThreadWorkspace:
        async with thread_workspaces.place_for_turn(pool, thread_id, "message") as place:
            return place.workspace

    async def send_during_the_move() -> None:
        lock = workspace_follow_up_store.continuation_lock(pool, thread_id)
        async with lock as is_locked:
            assert is_locked
            sending = asyncio.create_task(workspace_of_the_turn())
            await asyncio.sleep(0.3)
            assert not sending.done()
        assert (await sending).id == "ws-2"

    asyncio.run(send_during_the_move())


def test_a_landed_workspace_is_not_gone_on_with(client, folders, factory, pool):
    thread_id = _start(client, folders)
    factory.end("landed")
    client.get(f"/api/threads/{thread_id}/workspace")
    _request(pool, thread_id)
    _advance(pool)

    assert factory.reopened == 1
    assert all("from" not in params for action, params in factory.calls if action == "workspaces.open")


def test_a_landed_session_goes_on_after_worktrees_were_switched_off(client, folders, factory, pool):
    thread_id = _start(client, folders)
    factory.end("landed")
    client.get(f"/api/threads/{thread_id}/workspace")
    factory.is_off = True
    factory.open_refusal = FactoryCallError("refused", "worktree: false", {"noWorktree": "off"})
    _request(pool, thread_id)
    _advance(pool)

    assert factory.reopened == 1
    [*_, reopened] = [params for action, params in factory.calls if action == "workspaces.open"]
    assert (reopened["from"], reopened["target"]) == (WORKSPACE_ID, "master")


PARK_NOTICE = "Your next message continues there."


def _park(pool) -> None:
    asyncio.run(workspace_follow_ups.park_unused(pool))


def test_an_unused_workspace_is_parked_once_and_its_thread_told(client, folders, fake_engine, factory, preview, pool):
    thread_id = _start(client, folders)
    _park(pool)
    _park(pool)

    assert factory.actions().count("workspaces.release") == 1
    assert fake_engine.cwd_by_thread[thread_id] == str(folders[0])
    assert preview.forgotten == [WORKSPACE_ID]
    assert [notice for notice in _notices(pool, thread_id) if PARK_NOTICE in str(notice)] == _notices(pool, thread_id)[-1:]
    assert _send(client, thread_id, "go on").status_code == 204


def _park_after_the_first_read(monkeypatch) -> list[str]:
    """Park the unused workspaces right after a thread's workspace was read, and list the one that was."""
    read_workspace = thread_workspaces.reconciled_workspace_of
    parked = []

    async def park_after_the_read(pool, thread_id):
        workspace = await read_workspace(pool, thread_id)
        if not parked:
            parked.append(workspace.id)
            await workspace_follow_ups.park_unused(pool)
        return workspace

    monkeypatch.setattr(thread_workspaces, "reconciled_workspace_of", park_after_the_read)
    return parked


def test_a_message_that_meets_the_parking_goes_on_in_a_new_workspace(client, folders, fake_engine, factory, pool, monkeypatch):
    thread_id = _start(client, folders)
    parked = _park_after_the_first_read(monkeypatch)
    asyncio.run(thread_sends.send(pool, thread_id, "go on"))

    assert parked == [WORKSPACE_ID]
    assert {"id": WORKSPACE_ID} not in [params for action, params in factory.calls if action == "workspaces.sync"]
    assert fake_engine.cwd_by_thread[thread_id] == str(factory.fresh_folder)
    assert len(fake_engine.sent) == 1


def test_a_review_click_that_meets_the_parking_starts_no_turn(client, folders, fake_engine, factory, pool, monkeypatch):
    thread_id = _start(client, folders)
    parked = _park_after_the_first_read(monkeypatch)
    response = client.post(f"/api/threads/{thread_id}/workspace/review")

    assert (response.status_code, parked) == (409, [WORKSPACE_ID])
    assert "parked" in response.json()["detail"]
    assert thread_workspaces.REVIEW_REQUEST not in fake_engine.injected


def test_a_message_is_refused_while_the_folder_stays_locked(client, folders, fake_engine, factory, pool, monkeypatch):
    thread_id = _start(client, folders)
    monkeypatch.setattr(workspace_follow_up_store, "CONTINUATION_WAIT_SECONDS", 0)

    async def send_during_the_parking() -> None:
        async with workspace_follow_up_store.folder_lock(pool, WORKSPACE_ID):
            with pytest.raises(thread_workspaces.WorkspaceEnded, match="Send again"):
                await thread_sends.send(pool, thread_id, "go on")

    asyncio.run(send_during_the_parking())
    assert fake_engine.sent == []


@pytest.mark.parametrize("use", ["turn", "recent", "conflict", "review", "process", "message"])
def test_a_workspace_in_use_is_not_parked(client, folders, fake_engine, factory, pool, monkeypatch, use):
    _start(client, folders)
    process = None
    if use == "turn":
        fake_engine.status = "running"
    elif use == "recent":
        monkeypatch.setattr(workspace_follow_ups, "PARK_AFTER", timedelta(days=36500))
    elif use in ("conflict", "review"):
        factory.view["state"] = "conflict" if use == "conflict" else "reviewing"
    elif use == "process":
        process = subprocess.Popen(["sleep", "60"], cwd=folders[1])

    async def park() -> None:
        lock = workspace_follow_up_store.awaited_folder_lock(pool, WORKSPACE_ID) if use == "message" else nullcontext()
        async with lock:
            await workspace_follow_ups.park_unused(pool)

    try:
        asyncio.run(park())
    finally:
        if process is not None:
            process.kill()
            process.wait()
    assert "workspaces.release" not in factory.actions()


def test_a_landing_under_a_running_turn_opens_nothing_until_it_ended(client, folders, fake_engine, factory):
    thread_id = _start(client, folders)
    factory.end("landed")
    fake_engine.status = "running"

    assert _send(client, thread_id, "go on").status_code == 409
    assert factory.actions().count("workspaces.open") == 1


def test_a_failed_move_releases_the_fresh_workspace_and_the_next_message_tries_again(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    factory.end("released")
    asyncio.run(thread_workspaces.reconciled_workspace_of(pool, thread_id))
    released_view = dict(factory.view)
    fake_engine.move_failure = engine.EngineUnavailable("down")

    assert _send(client, thread_id, "go on").status_code >= 500
    assert factory.calls[-1] == ("workspaces.release", {"id": "ws-2"})

    factory.view = released_view
    fake_engine.move_failure = None
    assert _send(client, thread_id, "go on").status_code == 204
    assert fake_engine.cwd_by_thread[thread_id] == str(factory.fresh_folder)


def test_an_outdated_engine_refuses_the_message_and_keeps_no_fresh_workspace(client, folders, fake_engine, factory):
    thread_id = _start(client, folders)
    factory.end("released")
    fake_engine.is_outdated = True

    refused = _send(client, thread_id, "go on")

    message = "The engine must be updated before this session can go on, and 1 session is still running"
    assert (refused.status_code, refused.json()["detail"]) == (503, {"code": "engine_outdated", "message": message})
    assert factory.calls[-1] == ("workspaces.release", {"id": "ws-2"})


def test_a_task_told_with_a_refused_send_is_not_told_again(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    factory.end("landed")
    client.get(f"/api/threads/{thread_id}/workspace")
    _request(pool, thread_id)
    fake_engine.send_failure = engine.EngineUnavailable("down")
    assert _send(client, thread_id, "in blue").status_code >= 500
    fake_engine.send_failure = None
    assert _send(client, thread_id, "in blue").status_code == 204
    _advance(pool, rounds=2)

    assert sum("Build the chart." in text for text in fake_engine.added + fake_engine.injected) == 1


def _remove_turn(client: TestClient, monkeypatch: pytest.MonkeyPatch, thread_id: str) -> None:
    async def remove_turn(_thread_id: str, turn: str, *_args: object) -> list[str]:
        return [turn]

    monkeypatch.setattr(engine, "remove_turn", remove_turn)
    body = {"turn": "t1", "restoreFiles": False}
    assert client.post(f"/api/threads/{thread_id}/remove-turn", json=body).status_code == 200


@pytest.mark.parametrize("is_turn_removed", [False, True], ids=["kept", "after a removed turn"])
def test_a_move_back_the_agent_did_not_hear_of_is_told_with_the_next_message(
    client, folders, fake_engine, factory, monkeypatch, is_turn_removed
):
    thread_id = _start(client, folders)
    factory.view["state"] = "landing"
    _send(client, thread_id, "what merges?")
    factory.view["state"] = "open"
    fake_engine.inject_failure = engine.EngineUnreached("down")
    assert _send(client, thread_id, "go on").status_code != 204
    fake_engine.inject_failure = None
    if is_turn_removed:
        _remove_turn(client, monkeypatch, thread_id)
    _send(client, thread_id, "go on")
    _send(client, thread_id, "and more")

    reading, back = fake_engine.added
    assert "You now read the main checkout" in reading and "You are back in your worktree" in back


def test_a_session_is_told_again_that_it_reads_after_a_turn_was_removed(client, folders, fake_engine, factory, monkeypatch):
    thread_id = _start(client, folders)
    factory.end("landed")
    _send(client, thread_id, "what changed?")
    _remove_turn(client, monkeypatch, thread_id)
    _send(client, thread_id, "and why?")

    assert ["You now read the main checkout" in text for text in fake_engine.added] == [True, True]


def test_a_session_is_told_its_new_worktree_again_after_a_turn_was_removed(client, folders, fake_engine, factory, monkeypatch):
    thread_id = _start(client, folders)
    factory.end("released")
    _send(client, thread_id, "go on")
    _remove_turn(client, monkeypatch, thread_id)
    _send(client, thread_id, "go on differently")
    _send(client, thread_id, "and more")

    assert [str(factory.fresh_folder) in text for text in fake_engine.added] == [True, True]
    assert ["another session may work there" in text for text in fake_engine.added] == [True, True]


def test_an_open_conflict_is_told_again_after_a_turn_was_removed(client, folders, fake_engine, factory, monkeypatch):
    thread_id = _start(client, folders)
    factory.view["behind"] = 1
    factory.conflict = CONFLICT
    _send(client, thread_id, "go on")
    _send(client, thread_id, "and more")
    _remove_turn(client, monkeypatch, thread_id)
    _send(client, thread_id, "go on differently")

    assert ["This worktree conflicts with `master`" in text for text in fake_engine.added] == [True, True]


def test_a_session_that_never_left_its_worktree_is_told_nothing_after_a_turn_was_removed(
    client, folders, fake_engine, monkeypatch
):
    thread_id = _start(client, folders)
    _remove_turn(client, monkeypatch, thread_id)
    _send(client, thread_id, "go on")

    assert fake_engine.added == []


def test_the_note_of_the_move_survives_a_refused_send(client, folders, fake_engine, factory):
    thread_id = _start(client, folders)
    factory.end("released")
    fake_engine.send_failure = engine.EngineUnavailable("down")

    assert _send(client, thread_id, "go on").status_code >= 500
    fake_engine.send_failure = None
    assert _send(client, thread_id, "go on").status_code == 204
    assert _send(client, thread_id, "and more").status_code == 204

    # The refused message's context is in the conversation already: it is not given twice.
    [note] = fake_engine.added
    assert str(factory.fresh_folder) in note
    assert fake_engine.sent == ["go on", "and more"]
    assert factory.actions().count("workspaces.open") == 2  # the start and one continuation


def test_a_late_read_of_the_released_workspace_does_not_end_the_fresh_one(
    client, folders, fake_engine, factory, preview, pool, monkeypatch
):
    thread_id = _start(client, folders)
    factory.end("released")
    has_moved = False

    async def answer_after_the_move(action: str, params: dict[str, Any], origin: str | None = None) -> Any:
        nonlocal has_moved
        answer = await factory.call(action, params, origin)
        if action == "workspaces.get" and not has_moved:
            has_moved = True
            await thread_sends.send(pool, thread_id, "go on")
        return answer

    monkeypatch.setattr(factory_cli, "factory_call", answer_after_the_move)
    asyncio.run(thread_workspaces.reconciled_workspace_of(pool, thread_id))
    context_file = _context_file(pool, thread_id)
    notices_before = len(_notices(pool, thread_id))
    factory.end("landed")
    asyncio.run(thread_workspaces.reconciled_workspace_of(pool, thread_id))

    assert notices_before == 2  # the release and the move, each once
    assert len(_notices(pool, thread_id)) == 3
    assert preview.forgotten == [WORKSPACE_ID, "ws-2"]
    assert not context_file.exists()


def test_a_thread_deleted_during_the_move_leaves_no_workspace_open(client, folders, fake_engine, factory, pool):
    thread_id = _start(client, folders)
    factory.end("released")
    client.get(f"/api/threads/{thread_id}/workspace")  # the session is back in the repository: the next move is the fresh one

    def delete_thread(moved_id: str) -> None:
        with pool.connection() as connection:
            connection.execute("DELETE FROM agent_threads WHERE thread_id = %s", (moved_id,))

    fake_engine.on_move = delete_thread

    assert _send(client, thread_id, "go on").status_code == 409
    assert factory.calls[-1] == ("workspaces.release", {"id": "ws-2"})
    assert fake_engine.sent == []


FIX_TASK = {"id": "task-9", "title": "Repair master"}


@pytest.mark.parametrize(
    ("factory_fields", "expected"),
    [
        ({}, None),
        ({"fullRun": None}, None),
        (
            {"fullRun": {"proof": "p1", "state": "running", "failing": None, "fixTask": None}},
            {"state": "running", "failing": None, "fix_task": None, "proof": "p1"},
        ),
        (
            {"fullRun": {"proof": "p1", "state": "failed", "failing": "bash factory/gates.sh", "fixTask": FIX_TASK}},
            {"state": "failed", "failing": "bash factory/gates.sh", "fix_task": FIX_TASK, "proof": "p1"},
        ),
    ],
    ids=["older release", "no merge gates", "running", "failed"],
)
def test_the_full_run_of_a_landed_workspace_reaches_the_thread(client, folders, factory, factory_fields, expected):
    thread_id = _start(client, folders)
    factory.end("landed")
    factory.view |= factory_fields

    workspace = client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"]

    assert (workspace["state"], workspace["full_run"]) == ("landed", expected)


GATE_PROGRESS = {
    "gates": ["lint", "tests"],
    "finished": 1,
    "startedAt": "2026-11-19T10:00:00Z",
    "usualMs": [None, 90000],
    "tookMs": [6000],
    "tests": {"done": 3, "total": 9, "unit": "test files"},
    "status": None,
}


@pytest.mark.parametrize(
    ("run_id", "factory_fields", "is_shown"),
    [
        (WORKSPACE_ID, {"state": "landing"}, True),
        ("p1", {"state": "landed", "fullRun": {"proof": "p1", "state": "running", "failing": None, "fixTask": None}}, True),
        (WORKSPACE_ID, {"state": "open"}, False),
        ("another", {"state": "landing"}, False),
    ],
    ids=["merge", "full run", "left behind by a run that died", "not written yet"],
)
def test_the_progress_of_the_gates_reaches_the_thread_while_they_run(
    client, folders, factory, tmp_path, monkeypatch, run_id, factory_fields, is_shown
):
    monkeypatch.setattr(factory_changes, "factory_home", lambda: tmp_path / "factory")
    file = tmp_path / "factory/gate-progress" / f"{run_id}.json"
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps(GATE_PROGRESS))
    thread_id = _start(client, folders)
    factory.view |= factory_fields

    progress = client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"]["gate_progress"]

    expected = {
        "gates": ["lint", "tests"],
        "finished": 1,
        "started_at": "2026-11-19T10:00:00Z",
        "usual_ms": [None, 90000],
        "took_ms": [6000],
        "tests": {"done": 3, "total": 9, "unit": "test files"},
        "status": None,
    }
    assert progress == (expected if is_shown else None)


def test_a_workspace_the_factory_no_longer_knows_counts_as_released(client, folders, factory, pool):
    thread_id = _start(client, folders)
    factory.is_workspace_known = False

    workspace = client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"]
    send = client.post(f"/api/threads/{thread_id}/send", json={"text": "go"})
    command = client.post(f"/api/threads/{thread_id}/command", json={"name": "compact"})

    assert (workspace["state"], workspace["path"], workspace["branch"]) == ("released", None, "ws/work")
    assert len(_notices(pool, thread_id)) == 1
    assert (send.status_code, command.status_code) == (409, 409)
    assert "released" in send.json()["detail"]


def test_a_fork_shares_the_workspace_and_its_archive_keeps_it(client, folders, factory):
    thread_id = _start(client, folders)

    fork_id = client.post(f"/api/threads/{thread_id}/fork", json={"checkpointId": "cp-1"}).json()["threadId"]
    archived = client.post(f"/api/threads/{fork_id}/archive", json={"archived": True})

    assert client.get(f"/api/threads/{fork_id}/workspace").json()["workspace"]["id"] == WORKSPACE_ID
    assert archived.status_code == 204
    assert "workspaces.release" not in factory.actions()


def test_a_side_question_shares_the_workspace(client, folders):
    thread_id = _start(client, folders)

    side_question_id = client.post(f"/api/threads/{thread_id}/side-questions").json()["threadId"]

    assert client.get(f"/api/threads/{side_question_id}/workspace").json()["workspace"]["id"] == WORKSPACE_ID


def test_a_side_question_of_a_released_workspace_goes_on_in_one_of_its_own(client, folders, factory):
    thread_id = _start(client, folders)
    side_question_id = client.post(f"/api/threads/{thread_id}/side-questions").json()["threadId"]
    factory.end("released")

    response = client.post(f"/api/threads/{side_question_id}/send", json={"text": "go"})

    assert response.status_code == 204
    assert client.get(f"/api/threads/{side_question_id}/workspace").json()["workspace"]["id"] != WORKSPACE_ID
    client.get(f"/api/threads/{thread_id}/workspace")
    assert factory.calls[-1] == ("workspaces.get", {"id": WORKSPACE_ID})  # the thread it was asked on keeps its own


@pytest.mark.parametrize("copies_data", [True, False])
def test_the_context_file_names_the_fresh_data_command_only_for_a_preview_that_copies_data(
    client, folders, preview, pool, copies_data,
):
    preview.copies_data = copies_data

    thread_id = _start(client, folders)

    assert (f"open {AGENT_URL} --fresh-data" in _context_file(pool, thread_id).read_text()) is copies_data


def test_the_preview_of_a_released_session_starts_in_a_fresh_worktree_on_its_branch(client, folders, fake_engine, factory):
    thread_id = _start(client, folders)
    (folders[0] / "factory.yaml").write_text(
        "preview:\n  url: http://127.0.0.1:{port:app}/\n  processes:\n    - {name: app, argv: [serve]}\n"
    )
    factory.end("released")
    offered = client.get(f"/api/threads/{thread_id}/workspace").json()["preview"]

    started = client.post(f"/api/threads/{thread_id}/workspace/preview/select")

    assert offered["state"] == "stopped"
    assert started.status_code == 200, started.text
    assert (started.json()["workspace"]["id"], started.json()["preview"]["state"]) == ("ws-2", "starting")
    [_, reopened] = [params for action, params in factory.calls if action == "workspaces.open"]
    assert reopened["from"] == WORKSPACE_ID
    assert fake_engine.cwd_by_thread[thread_id] == str(factory.fresh_folder)
    assert fake_engine.sent == []


def test_a_preview_that_cannot_be_set_up_answers_its_reason_on_select(client, folders, preview):
    thread_id = _start(client, folders)
    preview.prepare_failure = PreviewError("No free preview port")

    response = client.post(f"/api/threads/{thread_id}/workspace/preview/select")

    assert response.status_code == 503
    assert response.json()["detail"] == "No free preview port"


@pytest.mark.parametrize(("method", "path", "body"), [("POST", "/archive", {"archived": True}), ("DELETE", "", None)])
def test_archive_and_delete_of_the_starting_thread_release_its_workspace(client, folders, factory, preview, method, path, body):
    thread_id = _start(client, folders)

    response = client.request(method, f"/api/threads/{thread_id}{path}", json=body)

    assert response.status_code == 204
    assert "workspaces.release" in factory.actions()
    assert preview.forgotten == [WORKSPACE_ID]


@pytest.mark.parametrize(("method", "path", "body"), [("POST", "/archive", {"archived": True}), ("DELETE", "", None)])
def test_archive_and_delete_are_refused_while_a_fork_works_in_the_workspace(
    client, folders, fake_engine, factory, method, path, body
):
    thread_id = _start(client, folders)
    fork_id = client.post(f"/api/threads/{thread_id}/fork", json={"checkpointId": "cp-1"}).json()["threadId"]
    fake_engine.running_threads = {thread_id, fork_id}

    refused = client.request(method, f"/api/threads/{thread_id}{path}", json=body)
    released_while_working = "workspaces.release" in factory.actions()
    interrupted_while_working = list(fake_engine.interrupted)
    fake_engine.running_threads = set()

    assert (refused.status_code, released_while_working, interrupted_while_working) == (409, False, [])
    assert "an untitled session" in refused.json()["detail"]
    assert client.request(method, f"/api/threads/{thread_id}{path}", json=body).status_code == 204


@pytest.mark.parametrize(("method", "path", "body"), [("POST", "/archive", {"archived": True}), ("DELETE", "", None)])
def test_archive_and_delete_end_the_starting_threads_subagents_before_the_release(
    client, folders, fake_engine, factory, monkeypatch, method, path, body
):
    thread_id = _start(client, folders)
    fake_engine.with_subagents = {thread_id}
    releases_at_cancel = []

    async def cancel_subagents(cancelled_id: str) -> None:
        releases_at_cancel.append(factory.actions().count("workspaces.release"))
        await fake_engine.cancel_subagents(cancelled_id)

    monkeypatch.setattr(engine, "cancel_subagents", cancel_subagents)
    response = client.request(method, f"/api/threads/{thread_id}{path}", json=body)

    assert response.status_code == 204, response.text
    assert (releases_at_cancel, factory.view["state"]) == ([0], "released")


def test_a_delete_the_engine_would_refuse_changes_nothing(client, folders, fake_engine, factory, pool, user):
    thread_id = _start(client, folders)
    side_question_id = client.post(f"/api/threads/{thread_id}/side-questions").json()["threadId"]
    fake_engine.running_threads = {thread_id}
    message = "the session is open in a terminal Pi"
    fake_engine.delete_refusal = engine.EngineRejected(409, message, "conflict")

    refused = client.delete(f"/api/threads/{thread_id}")

    assert (refused.status_code, refused.json()["detail"]) == (409, message)
    assert "workspaces.release" not in factory.actions()
    assert (fake_engine.interrupted, fake_engine.deleted) == ([], [])
    assert ThreadOwners(pool, user).side_questions(thread_id) == [side_question_id]


@pytest.mark.parametrize(("method", "path", "body"), [("POST", "/archive", {"archived": True}), ("DELETE", "", None)])
def test_archive_and_delete_interrupt_the_starting_threads_turn_before_the_release(
    client, folders, fake_engine, factory, monkeypatch, method, path, body
):
    thread_id = _start(client, folders)
    fake_engine.running_threads = {thread_id}
    factory.release_refusals = [FactoryCallError("busy", "the turn's lock is still held")]
    releases_at_interrupt = []

    async def interrupt(interrupted_id: str) -> None:
        releases_at_interrupt.append(factory.actions().count("workspaces.release"))
        await fake_engine.interrupt(interrupted_id)

    monkeypatch.setattr(engine, "interrupt", interrupt)
    response = client.request(method, f"/api/threads/{thread_id}{path}", json=body)

    assert response.status_code == 204, response.text
    assert (fake_engine.interrupted, releases_at_interrupt) == ([thread_id], [0])
    assert factory.view["state"] == "released"


@pytest.mark.parametrize(("method", "path", "body"), [("POST", "/archive", {"archived": True}), ("DELETE", "", None)])
def test_archive_and_delete_still_succeed_for_a_workspace_the_factory_forgot(client, folders, factory, pool, method, path, body):
    thread_id = _start(client, folders)
    context_file = _context_file(pool, thread_id)
    factory.is_workspace_known = False

    response = client.request(method, f"/api/threads/{thread_id}{path}", json=body)

    assert response.status_code == 204
    assert not context_file.exists()


def test_a_model_change_keeps_the_context_file(client, folders, pool):
    thread_id = _start(client, folders)
    context_files = ThreadConfigs(pool).get(thread_id).deviations.context_files

    response = client.put(f"/api/threads/{thread_id}/model", json={"model": {"harness": "pi", "model": "anthropic/haiku"}})

    assert response.status_code == 204
    assert ThreadConfigs(pool).get(thread_id).deviations.context_files == context_files


def test_a_thread_without_worktree_never_reaches_the_factory(client, folders, fake_engine, factory):
    fake_engine.worktree = False
    thread_id = _start(client, folders)

    assert client.post(f"/api/threads/{thread_id}/send", json={"text": "go"}).status_code == 204
    assert client.post(f"/api/threads/{thread_id}/shell", json={"command": "true", "context": False}).status_code == 200
    fork_id = client.post(f"/api/threads/{thread_id}/fork", json={"checkpointId": "cp-1"}).json()["threadId"]
    assert client.post(f"/api/threads/{fork_id}/archive", json={"archived": True}).status_code == 204
    assert client.post(f"/api/threads/{thread_id}/archive", json={"archived": True}).status_code == 204

    assert fake_engine.sent == ["go"]
    assert factory.calls == []


def test_the_diff_answers_the_workspace_code_against_its_branch_point(client, folders, factory):
    repo, worktree = folders
    git(repo, "init", "-q", "-b", "master")
    (repo / "a.txt").write_text("one\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    worktree.rmdir()
    git(repo, "worktree", "add", "-q", "-b", "ws/work", str(worktree))
    (worktree / "feature.txt").write_text("f\n")
    git(worktree, "add", ".")
    git(worktree, "commit", "-qm", "feature")
    (worktree / "a.txt").write_text("two\n")
    thread_id = _start(client, folders)

    response = client.get(f"/api/threads/{thread_id}/workspace/diff")

    assert response.status_code == 200, response.text
    counts = {file["path"]: (file["added"], file["removed"]) for file in response.json()["files"]}
    assert counts == {"a.txt": (1, 1), "feature.txt": (1, 0)}


def test_the_diff_since_the_session_start_also_shows_what_the_target_brought_in(client, folders, factory):
    repo, worktree = folders
    git(repo, "init", "-q", "-b", "master")
    git(repo, "commit", "-qm", "base", "--allow-empty")
    start = git(repo, "rev-parse", "HEAD").strip()
    worktree.rmdir()
    git(repo, "worktree", "add", "-q", "-b", "ws/work", str(worktree))
    (repo / "others.txt").write_text("theirs\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "others")
    git(worktree, "merge", "-q", "master")
    (worktree / "own.txt").write_text("mine\n")
    thread_id = _start(client, folders)

    def files_since(since: str) -> list[str]:
        response = client.get(f"/api/threads/{thread_id}/workspace/diff", params={"since": since})
        assert response.status_code == 200, response.text
        return [file["path"] for file in response.json()["files"]]

    assert client.get(f"/api/threads/{thread_id}/workspace/diff", params={"since": "session"}).status_code == 409
    factory.view["startCommit"] = start
    assert files_since("target") == ["own.txt"]
    assert files_since("session") == ["others.txt", "own.txt"]

    factory.view["startCommit"] = "1" * 40
    gone = client.get(f"/api/threads/{thread_id}/workspace/diff", params={"since": "session"})
    assert gone.status_code == 409
    assert gone.json()["detail"] == "The commit 11111111 this work started on is gone"


@pytest.fixture
def write_record(folders, factory, scratch_pi_agent_dir) -> "Callable[..., None]":
    """Put the workspace on a real repository and write its record file: what the factory answers now, or only `added` on top
    of the last record."""
    repo, _ = folders
    git(repo, "init", "-q", "-b", "master")
    git(repo, "commit", "-q", "--allow-empty", "-m", "base")
    git(repo, "branch", "ws/work")
    record_file = scratch_pi_agent_dir / "factory" / "workspaces" / f"{WORKSPACE_ID}.json"
    record_file.parent.mkdir(parents=True)

    def write(**added: object) -> None:
        record = json.loads(record_file.read_text()) | added if added else factory.view
        written = record_file.with_suffix(".tmp")
        written.write_text(json.dumps(record))
        written.replace(record_file)

    write()
    return write


def _commit_on(repo: Path, branch: str) -> None:
    commit = git(repo, "commit-tree", "-p", branch, "-m", "more", f"{branch}^{{tree}}")
    git(repo, "update-ref", f"refs/heads/{branch}", commit)


@pytest.mark.parametrize("change", ["none", "record", "target", "branch"])
def test_an_open_workspace_is_asked_for_again_only_after_a_change(client, folders, factory, pool, write_record, change):
    thread_id = _start(client, folders)

    def read() -> str:
        return asyncio.run(thread_workspaces.reconciled_workspace_of(pool, thread_id)).title

    titles = [read(), read()]
    calls_unchanged = factory.actions().count("workspaces.get")
    factory.view["title"] = "changed"
    if change == "record":
        write_record()
    elif change in ("target", "branch"):
        _commit_on(folders[0], factory.view[change])
    titles += [read(), read()]

    has_changed = change != "none"
    assert calls_unchanged == 1
    assert factory.actions().count("workspaces.get") == 1 + has_changed
    assert titles == ["work", "work"] + 2 * ["changed" if has_changed else "work"]


@pytest.mark.parametrize(
    ("change", "calls"),
    [
        ("none", []),
        ("announced", []),  # the record rewritten by the agent process, which starts right behind the thread
        ("record", ["workspaces.get"]),
        ("target", ["workspaces.get"]),
        ("earlier work", ["workspaces.get"]),  # on the branch before the open, as in one gone on with
    ],
)
def test_the_first_message_after_an_open_asks_the_factory_only_after_a_change(
    client, folders, factory, write_record, change, calls
):
    factory.view["base"] = git(folders[0], "rev-parse", "master")  # where a fresh workspace's branch and target stand
    if change == "earlier work":
        _commit_on(folders[0], "ws/work")
    thread_id = _start(client, folders)
    factory.calls.clear()
    if change == "announced":
        write_record(announcesTurns=True)
    elif change == "record":
        factory.view["title"] = "changed"
        write_record()
    elif change == "target":
        _commit_on(folders[0], "master")

    assert _send(client, thread_id, "go").status_code == 204

    assert factory.actions() == calls


@pytest.mark.parametrize(
    "job",
    [
        pytest.param({"state": "landing"}, id="landing"),
        pytest.param({"state": "reviewing"}, id="review"),
        pytest.param(
            {"state": "landed", "path": None, "fullRun": {"state": "running", "failing": None, "fixTask": None}}, id="full-run"
        ),
    ],
)
def test_a_job_under_way_is_asked_for_every_30_seconds_without_a_change(
    client, folders, factory, pool, write_record, monkeypatch, job
):
    thread_id = _start(client, folders)
    factory.view |= job
    write_record()
    started_at = time.monotonic()
    calls = []
    for seconds in (0, 29, 30, 59, 60):
        monkeypatch.setattr(factory_workspaces, "time", SimpleNamespace(monotonic=lambda now=started_at + seconds: now))
        asyncio.run(thread_workspaces.reconciled_workspace_of(pool, thread_id))
        calls.append(factory.actions().count("workspaces.get"))

    assert calls == [1, 1, 2, 2, 3]


def test_the_diff_of_a_thread_without_workspace_answers_409(client, folders, fake_engine):
    fake_engine.worktree = False
    thread_id = _start(client, folders)

    assert client.get(f"/api/threads/{thread_id}/workspace/diff").status_code == 409


def test_the_context_file_names_the_commit_message_command_of_its_workspace_also_after_a_rename(client, folders, factory, pool):
    command = f'factory workspaces.commitMessage \'{{"id": "{WORKSPACE_ID}", "message": '
    thread_id = _start(client, folders)
    context = _context_file(pool, thread_id).read_text()
    assert command in context
    assert "whenever the work changes" in context
    assert "automatically" not in context

    client.post(f"/api/threads/{thread_id}/workspace/rename", json={"branch": "fix/the-form"})

    assert command in _context_file(pool, thread_id).read_text()


def test_a_rename_gives_every_thread_of_the_workspace_and_its_context_line_the_new_branch(client, folders, factory, pool):
    thread_id = _start(client, folders)

    response = client.post(f"/api/threads/{thread_id}/workspace/rename", json={"branch": " fix/the-form "})

    assert response.status_code == 200, response.text
    assert response.json()["workspace"]["branch"] == "fix/the-form"
    assert factory.calls[-1] == ("workspaces.rename", {"id": WORKSPACE_ID, "branch": "fix/the-form"})
    assert "`fix/the-form`" in _context_file(pool, thread_id).read_text()
    factory.is_workspace_known = False
    assert client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"]["branch"] == "fix/the-form"
