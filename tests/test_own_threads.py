"""A preview changes only the threads it created, over a recording engine, factory and preview."""

import json
from pathlib import Path
import re
from typing import Any

from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient
import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import thread_workspace, threads
from backend.routes.deps import FOREIGN_THREAD
from backend.server import app
from lib.factory_client import factory_cli
from lib.previews import workspace_preview
from lib.previews.workspace_preview import WorkspacePreview
from lib.threads import engine, thread_shell, user_threads
from lib.threads.thread_configs import Deviations, ThreadConfig, ThreadConfigs
from lib.threads.thread_owners import ThreadOwners
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.factory_workspaces import workspace_answer
from tests.support.routes import route_client, route_pool_fixture  # noqa: F401
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture, thread_summary  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")

OWN = "own"
FOREIGN = "foreign"
ONE_THREAD = "/api/threads/{thread_id}"
# They change the preview's own database and genai-host, or for a foreign thread nothing at all.
ROUTES_OPEN_TO_PREVIEWS = {
    ("POST", f"{ONE_THREAD}/secrets/{{request_id}}"),
    ("POST", f"{ONE_THREAD}/widgets/{{widget_id}}/errors"),
    ("POST", f"{ONE_THREAD}/workspace/preview/select"),
    ("POST", f"{ONE_THREAD}/workspace/preview/keep"),
    ("POST", f"{ONE_THREAD}/workspace/preview/stop"),
}
CHANGING_ROUTES = {
    (method, route.path)
    for route in iter_route_contexts(app.routes)
    if route.path.startswith(ONE_THREAD)
    for method in (route.methods or set()) - {"GET"}
}
VALID_CHANGES = [
    ("POST", "/send", {"text": "go"}),
    ("POST", "/shell", {"command": "true", "context": True}),
    ("POST", "/interrupt", None),
    ("PUT", "/model", {"model": {"harness": "pi", "model": "opus"}}),
    ("PUT", "/pin", {"pinned": True}),
    ("PUT", "/title", {"title": "A name"}),
    ("POST", "/archive", {"archived": True}),
    ("DELETE", "", None),
    ("POST", "/command", {"name": "compact"}),
    ("POST", "/dialogs/d1", {"answer": True}),
    ("POST", "/remove-turn", {"turn": "t1"}),
    ("POST", "/fork", {"checkpointId": "cp-1"}),
    ("POST", "/side-questions", None),
    ("POST", "/workspace/review", None),
    ("POST", "/workspace/land", None),
    ("POST", "/workspace/retry", None),
    ("POST", "/workspace/rename", {"branch": "ws/renamed"}),
]
READS = ["", "/items", "/configuration", "/pending", "/checkpoints", "/ui-parts", "/side-questions", "/workspace"]
CHANGED_TABLES = ("agent_threads", "thread_configs", "thread_workspaces", "thread_ui_parts")


@pytest.fixture
def effects(monkeypatch, tmp_path: Path) -> list[str]:
    """The name of every engine, factory, shell and preview-changing call, in order."""
    calls: list[str] = []

    def fake_engine(name: str, answer: Any = None) -> None:
        async def call(*_args: Any, **_kwargs: Any) -> Any:
            calls.append(name)
            return answer

        monkeypatch.setattr(engine, name, call)

    changes = ("send", "interrupt", "set_model", "set_pinned", "rename_thread", "set_archived", "delete_thread", "command")
    for name in (*changes, "require_deletable", "answer_dialog"):
        fake_engine(name)
    fake_engine("inject", "t1")
    fake_engine("remove_turn", ["t1"])
    fake_engine("fork", thread_summary("forked", cwd=str(tmp_path)))
    fake_engine("checkpoints", [engine.Checkpoint(id="cp-1", turn="t1", at="2026-11-19T10:06:00Z")])
    fake_engine("get_thread", thread_summary(FOREIGN, cwd=str(tmp_path)))
    fake_engine("items", [])
    fake_engine("pending_messages", [])
    fake_engine("list_threads", [])
    fake_engine("threads_with_subagents", set())
    resolution = {"harness": "pi", "model": "sonnet", "thinking": None, "serverTools": {}}
    fake_engine("resolve", engine.Resolution.model_validate(resolution | {"provenance": [], "layers": [], "version": "v"}))

    async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> dict[str, Any]:
        calls.append(action)
        if action == "workspaces.sync":
            return {"merged": 0, "base": "abc", "conflict": None, "reinstalled": []}
        return workspace_answer(params["id"], repo=str(tmp_path / "repo"), path=str(tmp_path))

    monkeypatch.setattr(factory_cli, "factory_call", factory_call)

    run_shell = thread_shell.run_shell

    async def recorded_shell(command: str, cwd: Path, **options: bool) -> Any:
        calls.append("shell")
        return await run_shell(command, cwd, **options)

    monkeypatch.setattr(thread_shell, "run_shell", recorded_shell)

    def preview_status(_workspace_id: str) -> WorkspacePreview:
        return WorkspacePreview(state="stopped", url=None, agent_url="http://127.0.0.1:8150", error=None, app=False)

    def fake_preview_change(name: str) -> None:
        def change(*_args: Any, fresh_data: bool = False) -> WorkspacePreview:
            calls.append(f"preview.{name} fresh" if fresh_data else f"preview.{name}")
            return WorkspacePreview(state="starting", url=None, agent_url="http://127.0.0.1:8150", error=None, app=False)

        monkeypatch.setattr(workspace_preview, name, change)

    monkeypatch.setattr(workspace_preview, "status", preview_status)
    for name in ("select", "keep", "stop"):
        fake_preview_change(name)
    monkeypatch.setattr(workspace_preview, "forget", lambda _workspace_id: calls.append("preview.forget"))
    return calls


@pytest.fixture
def identity(pool, effects, tmp_path: Path) -> RequestIdentity:
    """A user with the own and the foreign thread, each the opener of a factory workspace."""
    user_id = create_user(pool)
    for thread_id in (OWN, FOREIGN):
        ThreadOwners(pool, user_id).register(thread_id)
        ThreadConfigs(pool).create(thread_id, ThreadConfig(role=engine.CODING_ROLE, deviations=Deviations()))
        with pool.connection() as connection:
            connection.execute(
                "INSERT INTO thread_workspaces (thread_id, workspace_id, is_opener, title, repo, branch, target)"
                " VALUES (%s, %s, true, 'work', %s, 'ws/work', 'master')",
                (thread_id, f"ws-{thread_id}", str(tmp_path)),
            )
    return RequestIdentity(user_id, "someone@example.test", None, has_host_access=True)


@pytest.fixture
def client(identity) -> TestClient:
    return route_client(threads.router, thread_workspace.router, overrides={get_request_identity: identity})


@pytest.fixture
def app_client(identity, monkeypatch) -> TestClient:
    """A client of the whole backend, without its background work."""
    monkeypatch.setitem(app.dependency_overrides, get_request_identity, lambda: identity)
    return TestClient(app, base_url="http://localhost")


@pytest.fixture
def own_threads_file(monkeypatch, tmp_path: Path) -> Path:
    """Makes the backend a preview that created only the own thread."""
    path = tmp_path / "own-threads.json"
    path.write_text(json.dumps([OWN]))
    monkeypatch.setenv("GIGACHAD_OWN_THREADS_FILE", str(path))
    return path


def _database_rows(pool) -> dict[str, list[Any]]:
    with pool.connection() as connection:
        return {
            table: connection.execute(f"SELECT row_to_json(t)::text FROM {table} t ORDER BY 1").fetchall()
            for table in CHANGED_TABLES
        }


def _refused_on_the_foreign_thread(client: TestClient, routes: set[tuple[str, str]]) -> set[tuple[str, str]]:
    """Those of *routes* that answer the foreign thread with the refusal."""
    refused = set()
    for method, path in routes:
        address = re.sub(r"\{[^}]+\}", "1", path.replace("{thread_id}", FOREIGN))
        response = client.request(method, address)
        if response.status_code == 409 and response.json()["detail"] == FOREIGN_THREAD:
            refused.add((method, path))
    return refused


def test_every_changing_route_refuses_a_foreign_thread_before_any_effect(app_client, pool, effects, own_threads_file):
    rows_before = _database_rows(pool)
    guarded_routes = CHANGING_ROUTES - ROUTES_OPEN_TO_PREVIEWS

    refused = _refused_on_the_foreign_thread(app_client, guarded_routes)

    assert guarded_routes
    assert refused == guarded_routes
    assert effects == []
    assert _database_rows(pool) == rows_before


def test_the_routes_open_to_previews_refuse_no_foreign_thread(app_client, own_threads_file):
    assert CHANGING_ROUTES >= ROUTES_OPEN_TO_PREVIEWS
    assert _refused_on_the_foreign_thread(app_client, ROUTES_OPEN_TO_PREVIEWS) == set()


@pytest.mark.parametrize(("method", "path", "body"), VALID_CHANGES)
def test_an_own_thread_can_be_changed(client, effects, own_threads_file, method, path, body):
    response = client.request(method, f"/api/threads/{OWN}{path}", json=body)

    assert response.is_success, response.text
    assert effects


@pytest.mark.parametrize("change", ["select", "keep", "stop"])
def test_a_change_of_a_foreign_threads_preview_answers_its_state_and_does_nothing(client, effects, own_threads_file, change):
    state = client.get(f"/api/threads/{FOREIGN}/workspace").json()

    response = client.post(f"/api/threads/{FOREIGN}/workspace/preview/{change}")

    assert response.status_code == 200
    assert response.json() == state
    assert state["preview"]["state"] == "stopped"
    assert f"preview.{change}" not in effects


def test_selecting_the_preview_of_an_own_thread_starts_it(client, own_threads_file):
    response = client.post(f"/api/threads/{OWN}/workspace/preview/select")

    assert response.json()["preview"]["state"] == "starting"


def test_the_select_route_hands_fresh_data_on_for_an_own_thread_only(client, effects, own_threads_file):
    for thread_id in (OWN, FOREIGN):
        client.post(f"/api/threads/{thread_id}/workspace/preview/select?fresh_data=true")

    assert [effect for effect in effects if effect.startswith("preview.")] == ["preview.select fresh"]


@pytest.mark.parametrize(
    "replace_file",
    [
        pytest.param(lambda path: path.write_bytes(b"["), id="invalid json"),
        pytest.param(lambda path: path.write_bytes(b'{"own": true}'), id="no list"),
        pytest.param(lambda path: path.write_bytes(b"[1]"), id="no thread ids"),
        pytest.param(lambda path: path.write_bytes(b"\xff"), id="not utf-8"),
        pytest.param(lambda path: None, id="missing"),
        pytest.param(lambda path: path.mkdir(), id="unreadable"),
    ],
)
def test_a_missing_malformed_or_unreadable_file_refuses_every_thread(client, effects, own_threads_file, replace_file):
    own_threads_file.unlink()
    replace_file(own_threads_file)

    response = client.post(f"/api/threads/{OWN}/send", json={"text": "go"})

    assert response.status_code == 409
    assert effects == []


@pytest.mark.parametrize("path", READS)
def test_a_foreign_thread_can_be_read(client, own_threads_file, path):
    assert client.get(f"/api/threads/{FOREIGN}{path}").status_code == 200


def test_the_shared_workspace_read_answers_no_state_of_another_users_thread(app_client, pool):
    ThreadOwners(pool, create_user(pool)).register("strangers")

    answer = app_client.post("/api/threads/workspaces", json={"versions": {OWN: None, "strangers": None, "unknown": None}}).json()

    assert answer["changed"].keys() == {OWN}
    assert answer["failed"] == {"strangers": "Thread not found", "unknown": "Thread not found"}


@pytest.mark.parametrize("switch", [None, ""])
def test_without_the_switch_every_thread_can_be_sent_to(client, effects, monkeypatch, switch):
    monkeypatch.delenv("GIGACHAD_OWN_THREADS_FILE", raising=False)
    if switch is not None:
        monkeypatch.setenv("GIGACHAD_OWN_THREADS_FILE", switch)

    response = client.post(f"/api/threads/{FOREIGN}/send", json={"text": "go"})

    assert response.status_code == 204
    assert "send" in effects


@pytest.mark.parametrize("session_id", [OWN, "pi-own"], ids=["thread id", "harness session id"])
@pytest.mark.parametrize("source", ["sessions_with_subagents", "threads_with_subagents"], ids=["factory", "own"])
def test_a_thread_with_a_working_subagent_is_found_by_either_id(client, monkeypatch, tmp_path, source, session_id):
    async def list_threads(thread_ids: list[str]) -> list[engine.ThreadSummary]:
        harness_ids = {OWN: "pi-own", FOREIGN: "pi-foreign"}
        return [thread_summary(each, cwd=str(tmp_path), harness_session_id=harness_ids[each]) for each in thread_ids]

    monkeypatch.setattr(engine, "list_threads", list_threads)
    working = {"sessions_with_subagents": set(), "threads_with_subagents": set(), source: {session_id, "pi-of-nobody"}}

    async def threads_with_subagents() -> set[str]:
        return working["threads_with_subagents"]

    monkeypatch.setattr(user_threads, "sessions_with_subagents", lambda: working["sessions_with_subagents"])
    monkeypatch.setattr(engine, "threads_with_subagents", threads_with_subagents)

    assert client.get("/api/threads/subagents").json() == [OWN]
