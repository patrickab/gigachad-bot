"""A workspace thread's life (contract thread-workspaces) over a faked factory CLI, engine and preview module."""

import asyncio
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import thread_workspace, threads
from lib import engine, factory_cli, thread_workspaces, workspace_preview
from lib.factory_cli import FactoryCallError
from lib.factory_preview import PreviewError
from lib.thread_configs import ThreadConfigs
from lib.thread_ui_parts import ThreadUiParts
from lib.workspace_preview import WorkspacePreview
from tests.conftest import create_user, git
from tests.support.routes import route_client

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


def _summary(thread_id: str, cwd: str, status: engine.ThreadStatus = "idle") -> engine.ThreadSummary:
    return engine.ThreadSummary(
        thread_id=thread_id,
        title=None,
        cwd=cwd,
        harness="pi",
        model=engine.ModelRef(harness="pi", model="anthropic/opus"),
        created_at="2026-11-19T10:00:00Z",
        updated_at="2026-11-19T10:00:00Z",
        status=status,
        archived=False,
        pinned=False,
    )


class FakeFactory:
    """The factory CLI's `workspaces.*` actions over one workspace, as contract factory-workspaces shapes them."""

    def __init__(self, repo: Path, worktree: Path) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.open_refusal: FactoryCallError | None = None
        self.is_workspace_known = True
        self.conflict: dict[str, Any] | None = None
        self.view: dict[str, Any] = {
            "id": WORKSPACE_ID,
            "repo": str(repo),
            "title": "work",
            "owner": None,
            "branch": "ws/work",
            "target": "master",
            "path": str(worktree),
            "state": "open",
            "base": "abc",
            "behind": 0,
            "conflict": None,
            "lastLand": None,
            "review": None,
            "createdAt": "2026-11-19T10:00:00Z",
            "lastActiveAt": "2026-11-19T10:00:00Z",
            "releasesAt": None,
            "cost": 0,
        }

    def actions(self) -> list[str]:
        return [action for action, _ in self.calls]

    def end(self, state: str) -> None:
        last_land = {"ok": True, "commit": "c0ffee"} if state == "landed" else None
        self.view |= {"state": state, "path": None, "lastLand": last_land}

    async def call(self, action: str, params: dict[str, Any], origin: str | None = None) -> Any:
        self.calls.append((action, params))
        if action == "workspaces.open":
            if self.open_refusal is not None:
                raise self.open_refusal
            self.view["owner"] = params["owner"]
        elif action in ("workspaces.get", "workspaces.release") and not self.is_workspace_known:
            raise FactoryCallError("not_found", f"No workspace {params['id']}")
        elif action == "workspaces.sync":
            return {"merged": 1, "base": "abd", "conflict": self.conflict, "reinstalled": []}
        elif action == "workspaces.release":
            self.end("released")
        elif action == "workspaces.land":
            self.view["state"] = "landing"
        elif action == "workspaces.rename":
            self.view["branch"] = params["branch"]
        return dict(self.view)


class FakeEngine:
    def __init__(self) -> None:
        self.created: list[tuple[str, Any]] = []
        self.sent: list[str] = []
        self.status: engine.ThreadStatus = "idle"
        self.worktree = True
        self.create_failure: Exception | None = None
        self.cwd_by_thread: dict[str, str] = {}

    async def resolve(self, cwd, role, deviations=None) -> engine.Resolution:
        return engine.Resolution.model_validate(RESOLVED | {"worktree": self.worktree})

    async def create_thread(self, cwd, deviations, role=engine.CODING_ROLE, title=None) -> engine.ThreadSummary:
        if self.create_failure is not None:
            raise self.create_failure
        thread_id = f"thread-{len(self.created)}"
        self.created.append((str(cwd), deviations))
        self.cwd_by_thread[thread_id] = str(cwd)
        return _summary(thread_id, str(cwd))

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        return _summary(thread_id, self.cwd_by_thread[thread_id], self.status)

    async def fork(self, thread_id: str, checkpoint_id: str) -> engine.ThreadSummary:
        fork_id = f"{thread_id}-fork"
        self.cwd_by_thread[fork_id] = self.cwd_by_thread[thread_id]
        return _summary(fork_id, self.cwd_by_thread[thread_id])

    async def checkpoints(self, thread_id: str) -> list[engine.Checkpoint]:
        return [engine.Checkpoint(id="cp-1", turn="t1", at="2026-11-19T10:06:00Z")]

    async def send(self, thread_id, text, images, mode) -> None:
        self.sent.append(text)

    async def command(self, thread_id, name, args) -> None:
        pass

    async def set_model(self, thread_id, model) -> None:
        pass

    async def set_archived(self, thread_id, archived) -> None:
        pass

    async def delete_thread(self, thread_id) -> None:
        pass


class FakePreview:
    def __init__(self) -> None:
        self.forgotten: list[str] = []
        self.select_failure: PreviewError | None = None

    def select(self, workspace_id: str, repo: Path, worktree: Path) -> WorkspacePreview:
        if self.select_failure is not None:
            raise self.select_failure
        return WorkspacePreview(state="starting", url=None, agent_url=AGENT_URL, error=None, app=False)

    def status(self, workspace_id: str) -> WorkspacePreview | None:
        return None

    def forget(self, workspace_id: str) -> None:
        self.forgotten.append(workspace_id)


@pytest.fixture
def pool(postgres_pool, monkeypatch):
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    return postgres_pool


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
    for name in (
        "resolve",
        "create_thread",
        "get_thread",
        "fork",
        "checkpoints",
        "send",
        "command",
        "set_model",
        "set_archived",
        "delete_thread",
    ):
        monkeypatch.setattr(engine, name, getattr(fake, name))
    return fake


@pytest.fixture
def preview(monkeypatch) -> FakePreview:
    fake = FakePreview()
    for name in ("select", "status", "forget"):
        monkeypatch.setattr(workspace_preview, name, getattr(fake, name))
    return fake


@pytest.fixture
def user(pool) -> UUID:
    return create_user(pool)


@pytest.fixture
def client(user, factory, fake_engine, preview):
    identity = RequestIdentity(user, "someone@example.test", None, has_host_access=True)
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


def test_a_thread_that_does_not_start_releases_its_workspace(client, folders, fake_engine, factory, preview):
    fake_engine.create_failure = engine.EngineRejected(400, "bad role")

    assert client.post("/api/threads", json={"cwd": str(folders[0])}).status_code == 400

    assert factory.actions() == ["workspaces.open", "workspaces.release"]
    assert preview.forgotten == [WORKSPACE_ID]


def test_a_folder_in_no_registered_repository_starts_the_thread_there(client, folders, fake_engine, factory):
    factory.open_refusal = FactoryCallError("not_found", "not a registered repository")

    thread_id = _start(client, folders)

    assert fake_engine.created == [(str(folders[0]), fake_engine.created[0][1])]
    assert fake_engine.created[0][1].context_files is None
    assert client.get(f"/api/threads/{thread_id}/workspace").json()["workspace"] is None


def test_a_busy_factory_fails_the_start(client, folders, fake_engine, factory):
    factory.open_refusal = FactoryCallError("busy", "no free slot")

    response = client.post("/api/threads", json={"cwd": str(folders[0])})

    assert response.status_code == 409
    assert response.json()["detail"]["message"] == "no free slot"
    assert fake_engine.created == []


def test_a_send_syncs_first_and_tells_each_new_conflict_once(client, folders, fake_engine, factory):
    thread_id = _start(client, folders)

    def send() -> str:
        assert client.post(f"/api/threads/{thread_id}/send", json={"text": "go"}).status_code == 204
        return fake_engine.sent[-1]

    factory.conflict = CONFLICT
    first = send()
    repeated = send()
    factory.conflict = None
    resolved = send()
    factory.conflict = {"files": ["a.py", "b.py"], "target": "master"}
    recurred = send()

    assert factory.actions()[-2:] == ["workspaces.get", "workspaces.sync"]
    assert "`a.py`, `b.py`" in first and first.endswith("go")
    assert (repeated, resolved) == ("go", "go")
    assert recurred == first


def test_no_sync_while_the_thread_runs(client, folders, fake_engine, factory):
    thread_id = _start(client, folders)
    fake_engine.status = "running"
    factory.conflict = CONFLICT

    response = client.post(f"/api/threads/{thread_id}/send", json={"text": "steer", "mode": "steer"})

    assert response.status_code == 204
    assert "workspaces.sync" not in factory.actions()
    assert fake_engine.sent == ["steer"]


@pytest.mark.parametrize("ended_state", ["landed", "released"])
def test_an_ended_workspace_is_told_once_and_takes_no_further_turns(client, folders, factory, preview, pool, ended_state):
    thread_id = _start(client, folders)
    context_file = _context_file(pool, thread_id)
    factory.end(ended_state)

    async def read_concurrently() -> None:
        await asyncio.gather(*(thread_workspaces.workspace_of(pool, thread_id) for _ in range(4)))

    asyncio.run(read_concurrently())
    state = client.get(f"/api/threads/{thread_id}/workspace").json()

    assert state["workspace"]["state"] == ended_state
    assert state["preview"] is None
    assert len(_notices(pool, thread_id)) == 1
    assert preview.forgotten == [WORKSPACE_ID]
    assert not context_file.exists()
    assert client.post(f"/api/threads/{thread_id}/send", json={"text": "go"}).status_code == 409
    assert client.post(f"/api/threads/{thread_id}/shell", json={"command": "true", "context": False}).status_code == 409


FIX_TASK = {"id": "task-9", "title": "Repair master"}


@pytest.mark.parametrize(
    ("factory_fields", "expected"),
    [
        ({}, None),
        ({"fullRun": None}, None),
        (
            {"fullRun": {"proof": "p1", "state": "running", "failing": None, "fixTask": None}},
            {"state": "running", "failing": None, "fix_task": None},
        ),
        (
            {"fullRun": {"proof": "p1", "state": "failed", "failing": "bash factory/gates.sh", "fixTask": FIX_TASK}},
            {"state": "failed", "failing": "bash factory/gates.sh", "fix_task": FIX_TASK},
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


def test_a_side_question_of_an_ended_workspace_takes_no_turns(client, folders, factory):
    thread_id = _start(client, folders)
    side_question_id = client.post(f"/api/threads/{thread_id}/side-questions").json()["threadId"]
    factory.end("released")

    response = client.post(f"/api/threads/{side_question_id}/send", json={"text": "go"})

    assert response.status_code == 409
    assert "released" in response.json()["detail"]


def test_a_preview_that_cannot_be_set_up_answers_its_reason_on_select(client, folders, preview):
    thread_id = _start(client, folders)
    preview.select_failure = PreviewError("No free preview port")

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


def test_the_diff_of_a_thread_without_workspace_answers_409(client, folders, fake_engine):
    fake_engine.worktree = False
    thread_id = _start(client, folders)

    assert client.get(f"/api/threads/{thread_id}/workspace/diff").status_code == 409


def test_the_context_file_names_the_commit_message_command_of_its_workspace_also_after_a_rename(client, folders, factory, pool):
    command = f'factory workspaces.commitMessage \'{{"id": "{WORKSPACE_ID}", "message": '
    thread_id = _start(client, folders)
    assert command in _context_file(pool, thread_id).read_text()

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
