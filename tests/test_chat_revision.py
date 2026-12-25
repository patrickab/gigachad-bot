"""Both chat saves are guarded by the revision the client read: `PUT /api/chat-histories/...` and `/api/projects/<slug>/tabs/...`."""

from collections.abc import Callable
import json
from typing import Any

from fastapi.testclient import TestClient
import pytest

from backend.routes import histories, projects
from backend.routes.deps import get_chat_store, get_project_store
from lib.chat_store import ChatStore
from lib.postgres_data_store import PostgresDataStore
from lib.project_store import ProjectStore
from lib.storage_namespace import project_json
from tests.support.routes import route_client

SLUG = "proj"
HISTORY_FILE = f"{SLUG}/chat.json"
SAVE_URLS = [f"/api/chat-histories/{HISTORY_FILE}", f"/api/projects/{SLUG}/tabs/chat.json"]

both_saves = pytest.mark.parametrize("url", SAVE_URLS, ids=["history", "project tab"])


@pytest.fixture
def client(data_store: PostgresDataStore) -> TestClient:
    """A client of a login whose project holds one chat with its tab."""
    chat_store = ChatStore(data_store=data_store)
    project_store = ProjectStore(chat_store, rename=lambda *_: None)
    project_store.create_project(SLUG)
    project_store.save_tab(SLUG, "chat.json", chat("first"))
    return route_client(histories.router, projects.router, overrides={get_chat_store: chat_store, get_project_store: project_store})


@pytest.fixture
def stored(data_store: PostgresDataStore) -> Callable[[], tuple[Any, Any]]:
    """Reads the stored chat and the stored project."""
    return lambda: tuple(json.loads(data_store.read_bytes(key)[0]) for key in (f"chat/{HISTORY_FILE}", project_json(SLUG)))


def chat(question: str, *, chat_id: str = "chat-1", **fields: str) -> dict[str, Any]:
    return {"chat_id": chat_id, "title": question, "messages": [{"role": "user", "content": question}], **fields}


def loaded(client: TestClient) -> dict[str, Any]:
    return client.get(f"/api/chat-histories/{HISTORY_FILE}").json()


@both_saves
def test_a_stale_save_answers_412_and_writes_neither_chat_nor_tab(client, stored, url) -> None:
    read_revision = loaded(client)["revision"]
    client.put(url, json=chat("theirs"))
    before = stored()

    response = client.put(url, json=chat("mine", expected_revision=read_revision))

    assert response.status_code == 412
    assert stored() == before


@both_saves
def test_a_save_over_the_current_revision_is_stored_and_answers_the_new_one(client, stored, url) -> None:
    read_revision = loaded(client)["revision"]

    response = client.put(url, json=chat("mine", expected_revision=read_revision))

    assert response.status_code == 200, response.text
    after = loaded(client)
    assert after["messages"] == chat("mine")["messages"]
    assert response.json()["revision"] == after["revision"] != read_revision
    assert "expected_revision" not in stored()[0]


@both_saves
def test_a_save_without_a_revision_overwrites(client, url) -> None:
    client.put(url, json=chat("theirs"))

    response = client.put(url, json=chat("mine"))

    assert response.status_code == 200, response.text
    after = loaded(client)
    assert after["messages"] == chat("mine")["messages"]
    assert response.json()["revision"] == after["revision"]


@both_saves
def test_a_guarded_save_does_not_recreate_a_deleted_chat(client, data_store, url) -> None:
    read_revision = loaded(client)["revision"]
    ChatStore(data_store=data_store).delete(HISTORY_FILE)
    project_before = data_store.read_bytes(project_json(SLUG))

    response = client.put(url, json=chat("mine", expected_revision=read_revision))

    assert response.status_code == 412
    assert not data_store.exists(f"chat/{HISTORY_FILE}")
    assert data_store.read_bytes(project_json(SLUG)) == project_before


@both_saves
@pytest.mark.parametrize("is_guarded", [False, True])
def test_a_name_taken_by_another_chat_stays_409(client, stored, url, is_guarded) -> None:
    guard = {"expected_revision": loaded(client)["revision"]} if is_guarded else {}
    before = stored()

    response = client.put(url, json=chat("other", chat_id="chat-2", **guard))

    assert response.status_code == 409
    assert stored() == before
