import json
import os
from types import SimpleNamespace

from fastapi.testclient import TestClient
import httpx
import pytest

from backend.identity import get_request_identity
from backend.routes import models
from backend.routes.deps import get_file_roots, get_thread_imports, get_thread_owners, get_thread_secrets
from backend.routes.pi import router
from lib.foundation import upstream
from lib.model_access import genai_host
from lib.model_access.generated_models import SelectQuestion, Topic, TopicNode, TypedQuestion
from lib.threads import engine, repository_index
from tests.support.file_roots import mounted_roots
from tests.support.routes import request_identity, route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

TOKEN = "secret-token"
TOPIC = {"path": "work", "descriptor": "Work", "pinned": False, "facts": []}
TYPED_QUESTION = {"id": "q1", "message": "The key", "type": "secret", "placeholder": "sk-"}
SELECT_QUESTION = {"id": "q2", "message": "Which account", "type": "select", "options": [{"id": "a", "label": "Work"}]}


@pytest.fixture(autouse=True)
def token_file(tmp_path, monkeypatch):
    path = tmp_path / "genai-host.token"
    path.write_text(f"{TOKEN}\n")
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(path))
    return path


@pytest.fixture
def repositories(tmp_path, monkeypatch):
    root = tmp_path / "git"
    (root / "app" / ".git").mkdir(parents=True)
    (root / "notes").mkdir()
    (tmp_path / "dev" / "tool").mkdir(parents=True)
    (tmp_path / "code" / "proj" / ".git").mkdir(parents=True)
    monkeypatch.setattr(repository_index, "HOME", tmp_path)
    monkeypatch.setattr(repository_index, "DEV_ROOT", tmp_path / "dev")
    monkeypatch.setattr(repository_index, "REPOSITORIES_ROOT", root)
    return root


class FakeHost:
    """Answers `METHOD /path` from `routes`, anything else is a connection failure."""

    def __init__(self, routes: dict[str, tuple[int, object]]) -> None:
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        key = f"{request.method} {request.url.path}"
        if key not in self.routes:
            raise httpx.ConnectError("refused", request=request)
        status, body = self.routes[key]
        return httpx.Response(status) if body is None else httpx.Response(status, content=json.dumps(body).encode())


def _serve(monkeypatch, routes: dict[str, tuple[int, object]]) -> FakeHost:
    host = FakeHost(routes)
    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(host.handle))
    return host


def _client(has_host_access: bool = True, thread_ids: tuple[str, ...] = ()) -> TestClient:
    overrides = {
        get_request_identity: request_identity(has_host_access),
        get_file_roots: mounted_roots(),
        get_thread_owners: SimpleNamespace(listed=lambda: list(thread_ids)),
        get_thread_imports: SimpleNamespace(by_threads=lambda ids: {}, of_originals=lambda ids: []),
        get_thread_secrets: SimpleNamespace(threads_with_open_requests=lambda ids: set()),
    }
    return route_client(router, overrides=overrides)


def _thread(thread_id: str, cwd: str, updated_at: str) -> engine.ThreadSummary:
    return engine.ThreadSummary(
        thread_id=thread_id, title=None, cwd=cwd, harness="pi", model=engine.ModelRef(harness="pi", model="sonnet"),
        created_at=updated_at, updated_at=updated_at, status="idle", archived=False, pinned=False,
    )


def test_urls_follow_the_environment(monkeypatch):
    monkeypatch.setenv("GIGACHAD_GENAI_HOST_URL", "http://127.0.0.1:8311/")
    assert genai_host.base_url() == "http://127.0.0.1:8311"
    assert genai_host.gateway_url() == "http://127.0.0.1:8311/v1"
    assert genai_host.token() == TOKEN


async def test_requests_carry_the_bearer_token(monkeypatch):
    host = _serve(monkeypatch, {"GET /memory/topic": (200, TOPIC)})

    topic = await genai_host.memory_topic("work")

    assert topic.descriptor == "Work"
    assert host.requests[0].headers["authorization"] == f"Bearer {TOKEN}"
    assert "origin" not in host.requests[0].headers


async def test_a_missing_token_file_means_genai_host_is_unavailable(monkeypatch, token_file):
    token_file.unlink()
    _serve(monkeypatch, {"GET /memory/topic": (200, TOPIC)})

    with pytest.raises(genai_host.GenaiHostUnavailable, match="token"):
        await genai_host.memory_topic("work")


async def test_consecutive_calls_share_one_pooled_client(monkeypatch):
    _serve(monkeypatch, {"GET /memory/topic": (200, TOPIC)})

    await genai_host.memory_topic("work")
    first = genai_host._client.built[1]
    await genai_host.memory_topic("work")

    assert genai_host._client.built[1] is first


async def test_a_call_after_the_pool_was_closed_builds_a_new_client(monkeypatch):
    host = _serve(monkeypatch, {"GET /memory/topic": (200, TOPIC)})
    await genai_host.memory_topic("work")
    await upstream.close_clients()

    topic = await genai_host.memory_topic("work")

    assert topic.descriptor == "Work"
    assert len(host.requests) == 2


async def test_a_changed_token_file_is_picked_up(monkeypatch, token_file):
    host = _serve(monkeypatch, {"GET /memory/topic": (200, TOPIC)})
    await genai_host.memory_topic("work")

    token_file.write_text("rotated\n")
    os.utime(token_file, ns=(1, 1))
    await genai_host.memory_topic("work")

    assert host.requests[-1].headers["authorization"] == "Bearer rotated"


def test_the_gateway_token_is_its_own_file(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.delenv("PI_GATEWAY_TOKEN_FILE", raising=False)
    (tmp_path / "gigachad-bot").mkdir()
    (tmp_path / "gigachad-bot" / "pi-gateway.token").write_text("gateway-only\n")
    assert genai_host.gateway_token() == "gateway-only"

    monkeypatch.setenv("PI_GATEWAY_TOKEN_FILE", str(tmp_path / "absent"))
    with pytest.raises(genai_host.GenaiHostUnavailable, match="gateway token"):
        genai_host.gateway_token()


async def test_a_genai_host_that_does_not_answer_is_logged_with_the_call_and_the_exception(monkeypatch, caplog):
    _serve(monkeypatch, {})

    with pytest.raises(genai_host.GenaiHostUnavailable, match=r"does not answer GET /memory/topic after \d+ s \(ConnectError"):
        await genai_host.memory_topic("work")

    assert "GET /memory/topic failed after" in caplog.text
    assert "ConnectError" in caplog.text


def test_repositories_are_listed(monkeypatch, repositories):
    listed = _client().get("/api/pi/repos").json()
    assert [repo["name"] for repo in listed] == ["app", "notes", "tool", "code/proj"]
    home = repositories.parent
    assert (listed[0]["worktrees_path"], listed[3]["worktrees_path"]) == (
        str(home / "git" / "worktrees" / "app"), str(home / "code" / "worktrees" / "proj"),
    )


def test_worktrees_are_not_listed_as_repositories(monkeypatch, repositories):
    (repositories / "worktrees" / "app" / "feature").mkdir(parents=True)
    repository_index.sweep()
    repository_index.add(repositories / "worktrees" / "app" / "feature")

    names = [repo["name"] for repo in _client().get("/api/pi/repos").json()]

    assert names == ["app", "notes", "tool", "code/proj"]


def test_repositories_are_sorted_by_their_most_recently_updated_thread(monkeypatch, repositories):
    threads = {
        "old-app": _thread("old-app", str(repositories / "app"), "2025-01-01T00:00:00Z"),
        "tool": _thread("tool", str(repositories.parent / "dev" / "tool"), "2025-02-01T00:00:00Z"),
        "new-app": _thread("new-app", str(repositories / "app"), "2025-03-01T00:00:00Z"),
    }

    async def list_threads(thread_ids):
        return [threads[thread_id] for thread_id in thread_ids]

    monkeypatch.setattr(engine, "list_threads", list_threads)
    names = [repo["name"] for repo in _client(thread_ids=tuple(threads)).get("/api/pi/repos").json()]

    assert names == ["app", "tool", "notes", "code/proj"]


def test_repositories_keep_the_discovery_order_while_the_engine_is_down(monkeypatch, repositories, caplog):
    async def list_threads(thread_ids):
        raise engine.EngineUnavailable("down")

    monkeypatch.setattr(engine, "list_threads", list_threads)
    names = [repo["name"] for repo in _client(thread_ids=("t1",)).get("/api/pi/repos").json()]

    assert names == ["app", "notes", "tool", "code/proj"]
    assert [record.levelname for record in caplog.records if record.name == "backend.routes.pi"] == ["WARNING"]


def test_logins_without_host_access_are_refused(repositories):
    assert _client(has_host_access=False).get("/api/pi/repos").status_code == 403


async def test_a_changed_shape_is_a_bad_response_naming_the_field(monkeypatch):
    without_facts = {name: value for name, value in TOPIC.items() if name != "facts"}
    _serve(monkeypatch, {"GET /memory/topic": (200, without_facts)})

    with pytest.raises(genai_host.GenaiHostBadResponse, match="facts"):
        await genai_host.memory_topic("work")


async def test_an_unknown_field_is_ignored(monkeypatch):
    _serve(monkeypatch, {"GET /memory/topic": (200, {**TOPIC, "color": "red"})})

    assert await genai_host.memory_topic("work") == Topic(path="work", descriptor="Work", pinned=False, facts=[])


async def test_a_nested_topic_tree_is_read_at_every_level(monkeypatch):
    leaf = {"path": "work/app", "descriptor": "App", "factCount": 2, "pinned": True, "children": []}
    root = {"path": "work", "descriptor": "Work", "factCount": 0, "pinned": False, "children": [leaf]}
    _serve(monkeypatch, {"GET /memory/tree": (200, [root])})

    read_leaf = TopicNode(path="work/app", descriptor="App", fact_count=2, pinned=True, children=[])
    read_root = TopicNode(path="work", descriptor="Work", fact_count=0, pinned=False, children=[read_leaf])
    assert await genai_host.memory_tree(None) == [read_root]


def _sign_in_flow(question: dict[str, object]) -> dict[str, object]:
    absent = dict.fromkeys(("page", "deviceCode", "progress", "error"))
    return {"id": "f1", "login": "anthropic", "state": "running", "question": question, **absent}


@pytest.mark.parametrize(
    ("question", "model"),
    [
        ({**TYPED_QUESTION, "type": "text"}, TypedQuestion),
        (TYPED_QUESTION, TypedQuestion),
        ({**TYPED_QUESTION, "type": "pasted_address"}, TypedQuestion),
        (SELECT_QUESTION, SelectQuestion),
    ],
    ids=["text", "secret", "pasted address", "select"],
)
async def test_each_kind_of_sign_in_question_is_read_as_its_model(monkeypatch, question, model):
    _serve(monkeypatch, {"GET /logins/sign-in/f1": (200, _sign_in_flow(question))})

    assert (await genai_host.login_flow("f1")).question == model.model_validate(question)


async def test_a_changed_option_of_a_select_question_is_named(monkeypatch):
    question = {**SELECT_QUESTION, "options": [{"id": "a"}]}
    _serve(monkeypatch, {"GET /logins/sign-in/f1": (200, _sign_in_flow(question))})

    with pytest.raises(genai_host.GenaiHostBadResponse, match=r"options\.0\.label"):
        await genai_host.login_flow("f1")


async def test_a_refusal_keeps_its_status_and_body(monkeypatch):
    _serve(monkeypatch, {"GET /memory/topic": (409, {"error": "locked"})})

    with pytest.raises(genai_host.GenaiHostRejected) as refused:
        await genai_host.memory_topic("work")

    assert (refused.value.status, str(refused.value), refused.value.body) == (409, "locked", {"error": "locked"})


def _models_client() -> TestClient:
    return route_client(models.router, overrides={get_request_identity: request_identity(False)})


def test_a_preview_answers_its_models_and_takes_a_pick_as_gateway_id(monkeypatch):
    unpicked, picked = {"model": "mistral/cheap", "picked": []}, {"model": "mistral/cheap", "picked": ["anthropic/opus"]}
    host = _serve(monkeypatch, {"GET /preview/models": (200, unpicked), "POST /preview/models": (200, picked)})

    assert _models_client().get("/api/preview-models").json() == unpicked
    assert _models_client().post("/api/preview-models", json={"model": "litellm_proxy/anthropic/opus"}).json() == picked
    assert json.loads(host.requests[-1].content) == {"model": "anthropic/opus"}


def test_outside_a_preview_there_are_no_preview_models(monkeypatch):
    _serve(monkeypatch, {"GET /preview/models": (404, {"error": "not found"})})
    response = _models_client().get("/api/preview-models")
    assert (response.status_code, response.json()) == (200, None)
