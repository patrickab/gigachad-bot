from collections.abc import Callable
import json
from typing import Any

from fastapi.testclient import TestClient
import psycopg
import pytest

from backend.routes import histories, projects
from backend.routes.deps import get_chat_store, get_project_store
from backend.server import app
from lib.content.chat_store import ChatStore, ParentDiverged
from lib.content.project_store import ProjectStore
from lib.content.references import Released
from lib.storage.data_store import StorageConflictError
from lib.storage.postgres_data_store import PostgresDataStore
from lib.storage.storage_namespace import project_json
from tests.support.database import clean_database_fixture, data_store_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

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
    overrides = {get_chat_store: chat_store, get_project_store: project_store}
    routes = route_client(histories.router, projects.router, overrides=overrides)
    routes.app.exception_handlers.update(app.exception_handlers)
    return routes


@pytest.fixture
def stored(data_store: PostgresDataStore) -> Callable[[], tuple[Any, Any]]:
    return lambda: tuple(json.loads(data_store.read_bytes(key)[0]) for key in (f"chat/{HISTORY_FILE}", project_json(SLUG)))


def chat(question: str, *, chat_id: str = "chat-1", **fields: str) -> dict[str, Any]:
    return {"chat_id": chat_id, "title": question, "messages": [{"role": "user", "content": question}], **fields}


def loaded(client: TestClient) -> dict[str, Any]:
    return client.get(f"/api/chat-histories/{HISTORY_FILE}").json()


def test_a_missing_chat_answers_404(client) -> None:
    assert client.get("/api/chat-histories/missing.json").status_code == 404


def test_a_chat_that_cannot_be_read_from_the_database_is_an_error(client, data_store, monkeypatch) -> None:
    def unreachable(_key: str) -> None:
        raise psycopg.OperationalError("connection lost")

    monkeypatch.setattr(data_store, "read_bytes", unreachable)
    answer = TestClient(client.app, raise_server_exceptions=False).get(f"/api/chat-histories/{HISTORY_FILE}")

    assert answer.status_code == 500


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
    ChatStore(data_store=data_store).delete(HISTORY_FILE, released=Released())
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


ROOT = "root.json"


@pytest.fixture
def chats(data_store: PostgresDataStore) -> ChatStore:
    """A store with the chat `root.json` of two turns and a project to move it to."""
    store = ChatStore(data_store=data_store)
    ProjectStore(store, rename=lambda *_: None).create_project(SLUG)
    store.save(ROOT, {"chat_id": "root", "messages": turns("a", "b")})
    return store


@pytest.fixture
def before_next_write(data_store: PostgresDataStore, monkeypatch: pytest.MonkeyPatch) -> Callable[[Callable[[], object]], None]:
    """Has another device act once, right before the next write of the data store."""
    waiting: list[Callable[[], object]] = []

    def after_waiting(write: Callable[..., Any]) -> Callable[..., Any]:
        def run(*args: object, **kwargs: object) -> object:
            while waiting:
                waiting.pop()()
            return write(*args, **kwargs)
        return run

    for name in ("apply", "write_bytes"):
        monkeypatch.setattr(data_store, name, after_waiting(getattr(data_store, name)))
    return waiting.append


def turns(*questions: str) -> list[dict[str, str]]:
    return [
        message for question in questions
        for message in ({"role": "user", "content": question}, {"role": "assistant", "content": f"re {question}"})
    ]


def add_turn(data_store: PostgresDataStore, filename: str, question: str = "theirs") -> None:
    """Another device adds a turn to the chat."""
    store = ChatStore(data_store=data_store)
    store.save(filename, {"messages": store.load(filename)["messages"] + turns(question)})


def questions(store: ChatStore, filename: str) -> list[str]:
    return [message["content"] for message in store.load(filename)["messages"] if message["role"] == "user"]


def test_a_branch_keeps_a_turn_saved_meanwhile_in_its_parent(chats, data_store, before_next_write) -> None:
    before_next_write(lambda: add_turn(data_store, ROOT))

    branched = chats.branch(ROOT, 0)

    assert questions(chats, ROOT) == ["a", "b", "theirs"]
    assert questions(chats, branched["child_file"]) == ["a"]
    assert [child["chat_id"] for child in chats.load(ROOT)["children"]] == [branched["chat_id"]]


def test_two_branches_made_at_once_are_both_kept(chats, data_store, before_next_write) -> None:
    others: list[dict[str, Any]] = []
    before_next_write(lambda: others.append(ChatStore(data_store=data_store).branch(ROOT, 1)))

    mine = chats.branch(ROOT, 0)

    assert {child["chat_id"] for child in chats.load(ROOT)["children"]} == {mine["chat_id"], others[0]["chat_id"]}
    assert (questions(chats, mine["child_file"]), questions(chats, others[0]["child_file"])) == (["a"], ["a", "b"])


def test_a_merge_takes_a_turn_saved_meanwhile_in_the_branch(chats, data_store, before_next_write) -> None:
    child = chats.branch(ROOT, 1)["child_file"]
    before_next_write(lambda: add_turn(data_store, child))

    chats.merge(child, released=Released())

    assert questions(chats, ROOT) == ["a", "b", "theirs"]
    assert chats.load(child) is None


def test_a_merge_is_refused_when_its_parent_went_on_meanwhile(chats, data_store, before_next_write) -> None:
    child = chats.branch(ROOT, 1)["child_file"]
    before_next_write(lambda: add_turn(data_store, ROOT))

    with pytest.raises(ParentDiverged):
        chats.merge(child, released=Released())

    assert questions(chats, ROOT) == ["a", "b", "theirs"]
    assert questions(chats, child) == ["a", "b"]


def test_a_merge_keeps_a_turn_saved_meanwhile_in_a_branch_of_the_merged_one(chats, data_store, before_next_write) -> None:
    child = chats.branch(ROOT, 1)["child_file"]
    grandchild = chats.branch(child, 1)["child_file"]
    before_next_write(lambda: add_turn(data_store, grandchild))

    chats.merge(child, released=Released())

    assert questions(chats, grandchild) == ["a", "b", "theirs"]
    assert chats.load(grandchild)["parent_id"] == "root"


@pytest.mark.parametrize("continued", ["root", "branch"])
def test_a_move_takes_a_turn_saved_meanwhile_along(chats, data_store, before_next_write, continued) -> None:
    files = {"root": ROOT, "branch": chats.branch(ROOT, 1)["child_file"]}
    before_next_write(lambda: add_turn(data_store, files[continued]))

    chats.move(ROOT, SLUG)

    assert questions(chats, f"{SLUG}/{files[continued]}") == ["a", "b", "theirs"]
    assert chats.load(files[continued]) is None


def test_a_move_does_not_replace_a_chat_created_meanwhile_under_its_new_name(chats, data_store, before_next_write) -> None:
    other = {"chat_id": "other", "messages": turns("other")}
    before_next_write(lambda: ChatStore(data_store=data_store).save(f"{SLUG}/{ROOT}", other))

    moved = chats.move(ROOT, SLUG)["new_path"]

    assert questions(chats, f"{SLUG}/{ROOT}") == ["other"]
    assert questions(chats, moved) == ["a", "b"]


@pytest.mark.parametrize("targets", [[SLUG], [SLUG, ""]], ids=["moved", "moved away and back"])
@pytest.mark.parametrize("moved_chat", ["root", "branch"])
def test_a_revision_read_before_a_move_never_matches_a_later_state(chats, data_store, targets, moved_chat) -> None:
    files = {"root": ROOT, "branch": chats.branch(ROOT, 1)["child_file"]}
    for _ in range(3):
        add_turn(data_store, files[moved_chat], "ours")
    read = chats.load(files[moved_chat])

    root = ROOT
    for target in targets:
        root = chats.move(root, target)["new_path"]
    path = f"{root.removesuffix(ROOT)}{files[moved_chat]}"

    # More turns than writes before the move: a count that started again would reach the revision read before it
    for index in range(6):
        add_turn(data_store, path, f"theirs {index}")
        with pytest.raises(StorageConflictError):
            chats.save(path, {"messages": turns("mine"), "expected_revision": read["revision"]})


def test_a_moved_chat_keeps_its_stored_listing_meta(chats, data_store) -> None:
    add_turn(data_store, ROOT)

    chats.move(ROOT, SLUG)

    assert data_store.list_meta(f"chat/{SLUG}")[f"chat/{SLUG}/{ROOT}"]["qa_count"] == 3


def test_deleting_a_branch_keeps_a_turn_saved_meanwhile_in_its_parent(chats, data_store, before_next_write) -> None:
    child = chats.branch(ROOT, 1)["child_file"]
    before_next_write(lambda: add_turn(data_store, ROOT))

    chats.delete(child, released=Released())

    assert questions(chats, ROOT) == ["a", "b", "theirs"]
    assert chats.load(ROOT)["children"] == []


def test_a_deleted_chat_takes_a_branch_made_meanwhile_along(chats, data_store, before_next_write) -> None:
    before_next_write(lambda: ChatStore(data_store=data_store).branch(ROOT, 1))

    chats.cascade_delete(ROOT, released=Released())

    assert chats.list_histories()["files"] == []


def test_a_save_without_messages_keeps_a_turn_saved_meanwhile(chats, data_store, before_next_write) -> None:
    before_next_write(lambda: add_turn(data_store, ROOT))

    chats.save(ROOT, {"title": "Renamed"})

    assert questions(chats, ROOT) == ["a", "b", "theirs"]


unreadable_contents = pytest.mark.parametrize("content", [b"{cut off", b'"text"'], ids=["no JSON", "JSON string"])


def make_unreadable(data_store: PostgresDataStore, filename: str, content: bytes = b"{cut off") -> None:
    """Damage the stored chat, keeping the meta stored beside it, so it is still found by its chat ID."""
    key = f"chat/{filename}"
    data_store.write_bytes(key, content, meta=data_store.list_meta("chat")[key])


def chat_documents(data_store: PostgresDataStore) -> dict[str, bytes]:
    entries = data_store.list("chat", recursive=True)
    return {entry.key: data_store.read_bytes(entry.key)[0] for entry in entries if not entry.is_dir}


@unreadable_contents
@both_saves
@pytest.mark.parametrize("guard", [{}, {"expected_revision": "1"}], ids=["unguarded", "guarded"])
def test_a_save_over_an_unreadable_chat_is_refused(client, data_store, url, content, guard) -> None:
    make_unreadable(data_store, HISTORY_FILE, content)
    before = chat_documents(data_store)

    response = client.put(url, json=chat("mine", tab_name="Renamed", **guard))

    assert response.status_code == 409
    assert response.json()["detail"]
    assert chat_documents(data_store) == before


def assert_move_is_refused(client: TestClient, data_store: PostgresDataStore) -> None:
    before = chat_documents(data_store)

    response = client.post("/api/chat-histories/move", json={"filename": ROOT, "target_dir": SLUG})

    assert response.status_code == 400
    assert response.json()["detail"]
    assert chat_documents(data_store) == before


@unreadable_contents
def test_a_move_of_an_unreadable_chat_is_refused(client, data_store, content) -> None:
    ChatStore(data_store=data_store).save(ROOT, {"chat_id": "root", "messages": turns("a")})
    make_unreadable(data_store, ROOT, content)

    assert_move_is_refused(client, data_store)


@pytest.mark.parametrize("is_already_at_target", [False, True], ids=["moving along", "written again"])
def test_a_move_with_an_unreadable_branch_is_refused(client, data_store, is_already_at_target) -> None:
    store = ChatStore(data_store=data_store)
    store.save(ROOT, {"chat_id": "root", "messages": turns("a")})
    branch = store.branch(ROOT, 0)["child_file"]
    if is_already_at_target:
        branch = store.move(branch, SLUG)["new_path"]
    make_unreadable(data_store, branch)

    assert_move_is_refused(client, data_store)


def test_a_merge_with_an_unreadable_sub_branch_is_refused(chats, data_store) -> None:
    child = chats.branch(ROOT, 1)["child_file"]
    grandchild = chats.branch(child, 1)["child_file"]
    make_unreadable(data_store, grandchild)
    before = chat_documents(data_store)

    with pytest.raises(ValueError, match="cannot be read"):
        chats.merge(child, released=Released())

    assert chat_documents(data_store) == before


@pytest.fixture
def before_next_read(data_store: PostgresDataStore, monkeypatch: pytest.MonkeyPatch) -> Callable[[str, Callable[[], object]], None]:
    """Has another device act once, right before the next read of one chat."""
    waiting: dict[str, Callable[[], object]] = {}
    read_bytes = data_store.read_bytes

    def read_after_waiting(key: str) -> object:
        if action := waiting.pop(key, None):
            action()
        return read_bytes(key)

    monkeypatch.setattr(data_store, "read_bytes", read_after_waiting)
    return lambda filename, action: waiting.update({f"chat/{filename}": action})


def delete_elsewhere(data_store: PostgresDataStore, filename: str) -> Callable[[], object]:
    return lambda: ChatStore(data_store=data_store).delete(filename, released=Released())


def test_a_merge_passes_over_a_sub_branch_deleted_meanwhile(chats, data_store, before_next_read) -> None:
    child = chats.branch(ROOT, 1)["child_file"]
    grandchild = chats.branch(child, 1)["child_file"]
    before_next_read(grandchild, delete_elsewhere(data_store, grandchild))

    chats.merge(child, released=Released())

    assert chats.list_histories()["files"] == [ROOT]


def test_a_move_of_a_chat_deleted_meanwhile_finds_nothing(chats, data_store, before_next_read) -> None:
    before_next_read(ROOT, delete_elsewhere(data_store, ROOT))

    with pytest.raises(FileNotFoundError):
        chats.move(ROOT, SLUG)

    assert chats.list_all() == []


def test_a_move_goes_on_without_a_branch_deleted_meanwhile(chats, data_store, before_next_read) -> None:
    deleted, kept = (chats.branch(ROOT, index)["child_file"] for index in (0, 1))
    before_next_read(deleted, delete_elsewhere(data_store, deleted))

    chats.move(ROOT, SLUG)

    assert {listed["historyFile"] for listed in chats.list_all()} == {f"{SLUG}/{ROOT}", f"{SLUG}/{kept}"}


@pytest.mark.parametrize("delete", [ChatStore.delete, ChatStore.cascade_delete])
def test_an_unreadable_chat_can_be_deleted(chats, data_store, delete) -> None:
    make_unreadable(data_store, ROOT)

    delete(chats, ROOT, released=Released())

    assert not data_store.exists(f"chat/{ROOT}")
