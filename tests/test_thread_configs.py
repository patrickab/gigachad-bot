"""Each thread's config record (contract thread-config) through the routes, with engine and resolve faked."""

from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads, tool_server
from lib.threads import engine
from lib.threads.thread_configs import Deviations, ThreadAgent, ThreadConfig, ThreadConfigs
from lib.threads.thread_owners import ThreadOwners
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")

GENAI_HOST_TOKEN = "genai-host-full-token"
AUTHORIZED = {"Authorization": f"Bearer {GENAI_HOST_TOKEN}"}
PARENT = "parent"
CHILD = "child"
PINNED = {"harness": "pi", "model": "anthropic/sonnet", "thinking": "high"}
RESOLVED = {
    "harness": "pi",
    "model": "anthropic/opus",
    "thinking": None,
    "serverTools": {"gigachad": ["search"]},
    "provenance": [
        {"field": "model", "from": {"place": "role", "path": "/roles/coding.role.md", "name": "coding"}},
        {
            "field": "tools",
            "item": "bash",
            "from": {"place": "global", "path": "/home/me/.config/agents/place.md"},
            "hiddenBy": {"place": "project", "path": "/repo/.agents/place.md", "commit": "abc123"},
        },
    ],
    "layers": [{"place": "global", "path": "/home/me/.config/agents/place.md"}],
    "version": "v-1",
}
REVIEWER = ThreadAgent(id="library:pr-review", version="3f2a", name="PR review")
THREAD_LAYER = {"place": "thread"}
RESOLVED_WITH_DEVIATIONS = RESOLVED | {
    "provenance": [{"field": "model", "from": THREAD_LAYER}],
    "layers": [*RESOLVED["layers"], THREAD_LAYER],
}


def _summary(thread_id: str) -> engine.ThreadSummary:
    return engine.ThreadSummary(
        thread_id=thread_id,
        title=None,
        cwd="/repo",
        harness="pi",
        model=engine.ModelRef(harness="pi", model="anthropic/haiku"),
        created_at="2026-11-19T10:00:00Z",
        updated_at="2026-11-19T10:00:00Z",
        status="idle",
        archived=False,
        pinned=False,
    )


class FakeEngine:
    """Creates and forks into `CHILD`; `checkpoints` lists `checkpoint_ids`; `resolve` answers `resolution`."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.checkpoint_ids = ["cp-1"]
        self.resolution: dict[str, Any] = RESOLVED

    async def create_thread(self, cwd, deviations, role=engine.CODING_ROLE, title=None, agent=None) -> engine.ThreadSummary:
        self.calls.append(("create_thread", (str(cwd), deviations, role)))
        return _summary(CHILD)

    async def fork(self, thread_id: str, checkpoint_id: str) -> engine.ThreadSummary:
        self.calls.append(("fork", (thread_id, checkpoint_id)))
        return _summary(CHILD)

    async def checkpoints(self, thread_id: str) -> list[engine.Checkpoint]:
        return [engine.Checkpoint(id=checkpoint_id, turn="t", at="2026-11-19T10:01:00Z") for checkpoint_id in self.checkpoint_ids]

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        return _summary(thread_id)

    async def set_model(self, thread_id: str, model: engine.ModelRef) -> None:
        self.calls.append(("set_model", (thread_id, model)))

    async def resolve(self, cwd: Path, role: str, deviations: Deviations | None = None, agent=None) -> engine.Resolution:
        self.calls.append(("resolve", (str(cwd), role, deviations)))
        return engine.Resolution.model_validate(self.resolution)


@pytest.fixture
def fake(monkeypatch) -> FakeEngine:
    fake = FakeEngine()
    for name in ("create_thread", "fork", "checkpoints", "get_thread", "set_model", "resolve"):
        monkeypatch.setattr(engine, name, getattr(fake, name))
    return fake


@pytest.fixture
def configs(postgres_pool, monkeypatch) -> ThreadConfigs:
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    return ThreadConfigs(postgres_pool)


@pytest.fixture
def user(postgres_pool, configs) -> UUID:
    user_id = create_user(postgres_pool)
    ThreadOwners(postgres_pool, user_id).register(PARENT)
    return user_id


@pytest.fixture
def client(user):
    identity = RequestIdentity(user, "someone@example.test", None, has_host_access=True)
    return route_client(threads.router, overrides={get_request_identity: identity})


@pytest.fixture
def internal(tmp_path, monkeypatch):
    token_file = tmp_path / "genai-host.token"
    token_file.write_text(GENAI_HOST_TOKEN)
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(token_file))
    return route_client(tool_server.router)


@pytest.mark.parametrize(
    ("model", "deviations"),
    [(PINNED, Deviations(**PINNED)), (None, Deviations())],
    ids=["explicit-model", "defaults"],
)
def test_a_new_thread_records_its_explicit_model_or_follows_the_defaults(fake, client, configs, model, deviations):
    body = {"cwd": "/repo"} | ({"model": model} if model else {})

    assert client.post("/api/threads", json=body).status_code == 200

    assert fake.calls == [("resolve", ("/repo", "coding", deviations)), ("create_thread", ("/repo", deviations, "coding"))]
    assert configs.get(CHILD) == ThreadConfig(role="coding", deviations=deviations)


@pytest.mark.parametrize(
    ("recorded", "expected"),
    [
        (Deviations(**PINNED), Deviations(harness="pi", model="anthropic/opus")),
        (Deviations(), Deviations(model="anthropic/opus")),
    ],
    ids=["pinned", "defaults"],
)
def test_the_model_route_pins_model_and_thinking_only(fake, client, configs, recorded, expected):
    configs.create(PARENT, ThreadConfig(role="review", deviations=recorded, agent=REVIEWER))

    response = client.put(f"/api/threads/{PARENT}/model", json={"model": {"harness": "pi", "model": "anthropic/opus"}})

    assert response.status_code == 204
    assert configs.get(PARENT) == ThreadConfig(role="review", deviations=expected, agent=REVIEWER)


@pytest.mark.parametrize(
    ("path", "checkpoint_ids", "engine_call"),
    [
        pytest.param(f"/api/threads/{PARENT}/fork", ["cp-1"], ("fork", (PARENT, "cp-1")), id="fork"),
        pytest.param(f"/api/threads/{PARENT}/side-questions", ["cp-1"], ("fork", (PARENT, "cp-1")), id="side-question"),
        pytest.param(f"/api/threads/{PARENT}/side-questions", [], None, id="side-question-without-checkpoint"),
    ],
)
def test_forks_and_side_questions_copy_the_parents_record(fake, client, configs, path, checkpoint_ids, engine_call):
    parent_config = ThreadConfig(role="review", deviations=Deviations(**PINNED), agent=REVIEWER)
    configs.create(PARENT, parent_config)
    fake.checkpoint_ids = checkpoint_ids

    assert client.post(path, json={"checkpointId": "cp-1"}).status_code == 200

    expected_call = engine_call or ("create_thread", ("/repo", parent_config.deviations, "review"))
    assert [call for call in fake.calls if call[0] in {"fork", "create_thread"}] == [expected_call]
    assert configs.get(CHILD) == parent_config


def test_a_side_question_without_checkpoint_on_a_parent_without_record_is_recorded_as_coding_on_its_model(fake, client, configs):
    fake.checkpoint_ids = []

    assert client.post(f"/api/threads/{PARENT}/side-questions").status_code == 200

    parent_model = Deviations(harness="pi", model="anthropic/haiku")
    assert fake.calls == [("create_thread", ("/repo", parent_model, "coding"))]
    assert configs.get(CHILD) == ThreadConfig(role="coding", deviations=parent_model)


CONTEXT_FILE = "/state/thread-workspaces/parent.md"


def test_the_internal_create_stores_once_then_answers_409(internal, configs, user):
    first = {"role": "coding", "deviations": {"harness": "pi", "model": "anthropic/sonnet", "contextFiles": [CONTEXT_FILE]}}
    second = {"role": "review", "deviations": {}}

    created = internal.post(f"/api/internal/tools/threads/{PARENT}/config", json=first, headers=AUTHORIZED)
    refused = internal.post(f"/api/internal/tools/threads/{PARENT}/config", json=second, headers=AUTHORIZED)
    read = internal.get(f"/api/internal/tools/threads/{PARENT}/config", headers=AUTHORIZED)

    assert (created.status_code, refused.status_code) == (201, 409)
    assert (read.status_code, read.json()) == (200, first | {"agent": None})
    stored = Deviations(harness="pi", model="anthropic/sonnet", context_files=[CONTEXT_FILE])
    assert configs.get(PARENT) == ThreadConfig(role="coding", deviations=stored)


@pytest.mark.parametrize(
    ("deviations", "json"),
    [
        (Deviations(context_files=[CONTEXT_FILE]), {"contextFiles": [CONTEXT_FILE]}),
        (Deviations(model="anthropic/opus"), {"model": "anthropic/opus"}),
    ],
    ids=["context-files", "unset"],
)
def test_context_files_are_stored_as_context_files_and_read_back(postgres_pool, internal, configs, user, deviations, json):
    configs.create(PARENT, ThreadConfig(role="coding", deviations=deviations))

    with postgres_pool.connection() as connection:
        (stored,) = connection.execute("SELECT deviations FROM thread_configs WHERE thread_id = %s", (PARENT,)).fetchone()
    read = internal.get(f"/api/internal/tools/threads/{PARENT}/config", headers=AUTHORIZED)

    assert stored == json
    assert read.json() == {"role": "coding", "deviations": json, "agent": None}
    assert configs.get(PARENT) == ThreadConfig(role="coding", deviations=deviations)


@pytest.mark.parametrize(
    "agent",
    [REVIEWER, ThreadAgent(id="own:reviewer", version=None, name="Reviewer"), None],
    ids=["fixed-version", "read-live", "none"],
)
def test_a_records_agent_is_stored_and_answered_to_genai_host(internal, configs, user, agent):
    config = ThreadConfig(role="coding", deviations=Deviations(), agent=agent)

    configs.create(PARENT, config)

    read = internal.get(f"/api/internal/tools/threads/{PARENT}/config", headers=AUTHORIZED)
    assert configs.get(PARENT) == config
    assert read.json() == {"role": "coding", "deviations": {}, "agent": agent and agent.model_dump()}


def test_the_internal_read_of_an_unknown_thread_answers_404(internal, configs):
    assert internal.get("/api/internal/tools/threads/unknown/config", headers=AUTHORIZED).status_code == 404


@pytest.mark.parametrize(
    "deviations",
    [{"systemPrompt": "be terse"}, {"hide": {"skills": ["review"]}}],
    ids=["top-level", "hidden-kind"],
)
def test_unknown_deviation_keys_are_refused(internal, configs, user, deviations):
    body = {"role": "coding", "deviations": deviations}

    response = internal.post(f"/api/internal/tools/threads/{PARENT}/config", json=body, headers=AUTHORIZED)

    assert response.status_code == 422
    assert configs.get(PARENT) is None


@pytest.mark.parametrize(
    "resolution", [RESOLVED, RESOLVED_WITH_DEVIATIONS], ids=["layers-with-a-path", "thread-layer-without-a-path"]
)
def test_the_configuration_route_answers_the_record_and_its_resolution(fake, client, configs, resolution):
    configs.create(PARENT, ThreadConfig(role="coding", deviations=Deviations(model="anthropic/opus")))
    fake.resolution = resolution

    response = client.get(f"/api/threads/{PARENT}/configuration")

    record = {"role": "coding", "deviations": {"model": "anthropic/opus"}, "agent": None}
    assert response.json() == record | {"issues": []} | resolution
    assert fake.calls == [("resolve", ("/repo", "coding", Deviations(model="anthropic/opus")))]


def test_the_configuration_of_a_thread_without_record_answers_404(fake, client, configs):
    assert client.get(f"/api/threads/{PARENT}/configuration").status_code == 404
    assert fake.calls == []


@pytest.mark.parametrize(
    ("resolution", "model_place"), [(RESOLVED, "role"), (RESOLVED_WITH_DEVIATIONS, "thread")], ids=["role", "thread"]
)
def test_the_defaults_route_answers_what_a_new_thread_resolves_to(fake, client, resolution, model_place):
    fake.resolution = resolution

    response = client.get("/api/threads/defaults", params={"cwd": "/repo", "role": "review"})

    assert response.json() == {"harness": "pi", "model": "anthropic/opus", "thinking": None, "modelPlace": model_place}
    assert fake.calls == [("resolve", ("/repo", "review", None))]
