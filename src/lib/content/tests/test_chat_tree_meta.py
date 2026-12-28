import json

import pytest

from lib.content.chat_store import ChatStore, ParentDiverged
from lib.content.project_store import ProjectStore
from lib.content.references import Released
from lib.storage.postgres_data_store import PostgresDataStore
from tests.support.database import clean_database_fixture, data_store_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401


@pytest.fixture
def chat_store(data_store: PostgresDataStore) -> ChatStore:
    return ChatStore(data_store=data_store)


def pair(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": text}, {"role": "assistant", "content": f"re {text}"}]


def stored_meta(data_store: PostgresDataStore, filename: str) -> tuple[dict | None, int]:
    with data_store._scope.connection() as connection:
        return connection.execute(
            "SELECT meta, version FROM documents WHERE user_id = %s AND key = %s", (data_store._scope.user_id, f"chat/{filename}")
        ).fetchone()


def change_count(data_store: PostgresDataStore) -> int:
    with data_store._scope.connection() as connection:
        return connection.execute("SELECT count(*) FROM changes WHERE user_id = %s", (data_store._scope.user_id,)).fetchone()[0]


def write_without_meta(data_store: PostgresDataStore, filename: str, content: bytes) -> None:
    """Overwrite a chat as code older than the meta column does."""
    with data_store._scope.connection() as connection:
        connection.execute(
            "UPDATE documents SET content = %s, version = version + 1 WHERE user_id = %s AND key = %s",
            (content, data_store._scope.user_id, f"chat/{filename}"),
        )


def test_branch_meta_reads_stored_meta_without_chat_bodies(chat_store: ChatStore, data_store: PostgresDataStore, monkeypatch) -> None:
    chat_store.save("root.json", {"messages": pair("a") + pair("b"), "chat_id": "root"})
    branched = chat_store.branch("root.json", 0)
    child, child_id = branched["child_file"], branched["chat_id"]
    meta, version = stored_meta(data_store, "root.json")
    assert meta["version"] == version and meta["qa_count"] == 2

    def no_bodies(*_args, **_kwargs):
        raise AssertionError("branch-meta read chat bodies")

    monkeypatch.setattr(data_store, "read_many", no_bodies)
    monkeypatch.setattr(data_store, "read_bytes", no_bodies)
    assert ChatStore(data_store=data_store).get_branch_meta() == {
        "root.json": {
            "chat_id": "root",
            "parent_id": None,
            "branch_message_idx": None,
            "children": [{"chat_id": child_id, "branch_message_idx": 0}],
            "qa_count": 2,
            "has_parent_diverged": False,
        },
        child: {
            "chat_id": child_id,
            "parent_id": "root",
            "branch_message_idx": 0,
            "children": [],
            "qa_count": 1,
            "has_parent_diverged": True,
        },
    }


def test_missing_meta_is_derived_and_stored_without_a_new_revision(chat_store: ChatStore, data_store: PostgresDataStore) -> None:
    body = {"messages": pair("a"), "chat_id": "legacy", "children": []}
    data_store.write_bytes("chat/legacy.json", json.dumps(body).encode())
    data_store.write_bytes("chat/list.json", json.dumps(pair("x")).encode())
    assert stored_meta(data_store, "legacy.json")[0] is None
    changes = change_count(data_store)

    meta = chat_store.get_branch_meta()
    root = {"parent_id": None, "branch_message_idx": None, "children": [], "qa_count": 1, "has_parent_diverged": False}
    assert meta["legacy.json"] == {"chat_id": "legacy", **root}
    assert meta["list.json"] == {"chat_id": None, **root}

    filled, version = stored_meta(data_store, "legacy.json")
    assert (filled["chat_id"], filled["version"], version) == ("legacy", 1, 1)
    assert change_count(data_store) == changes


def test_meta_left_behind_by_a_writer_that_ignores_it_is_not_used(chat_store: ChatStore, data_store: PostgresDataStore) -> None:
    chat_store.save("chat.json", {"messages": pair("a"), "chat_id": "chat"})
    write_without_meta(data_store, "chat.json", json.dumps({"messages": pair("a") + pair("b"), "chat_id": "renamed"}).encode())

    assert chat_store.get_branch_meta()["chat.json"]["chat_id"] == "renamed"
    assert chat_store.get_branch_meta()["chat.json"]["qa_count"] == 2
    meta, version = stored_meta(data_store, "chat.json")
    assert (meta["chat_id"], meta["version"]) == ("renamed", version)


def test_unreadable_chats_report_empty_meta(chat_store: ChatStore, data_store: PostgresDataStore) -> None:
    data_store.write_bytes("chat/broken.json", b"{not json")
    data_store.write_bytes("chat/scalar.json", b'"text"')
    data_store.write_bytes("chat/bad-messages.json", json.dumps({"messages": ["x"], "chat_id": "bad"}).encode())

    meta = chat_store.get_branch_meta()
    assert meta["broken.json"] == {} and meta["scalar.json"] == {}
    assert meta["bad-messages.json"]["chat_id"] == "bad" and meta["bad-messages.json"]["qa_count"] is None
    assert stored_meta(data_store, "broken.json")[0] is None


@pytest.mark.parametrize("branch_message_idx", [0, 1, 2])
def test_meta_says_a_parent_diverged_exactly_when_the_merge_is_refused_for_it(chat_store: ChatStore, branch_message_idx: int) -> None:
    chat_store.save("root.json", {"messages": pair("a") + pair("b"), "chat_id": "root"})
    child = chat_store.branch("root.json", branch_message_idx)["child_file"]
    has_parent_diverged = chat_store.get_branch_meta()[child]["has_parent_diverged"]

    try:
        chat_store.merge(child, released=Released())
        is_refused = False
    except ParentDiverged:
        is_refused = True

    assert has_parent_diverged == is_refused == (branch_message_idx == 0)


def test_a_move_answers_the_new_path_of_the_chat_and_each_descendant(chat_store: ChatStore) -> None:
    ProjectStore(chat_store, rename=lambda *_: None).create_project("proj")
    chat_store.save("root.json", {"messages": pair("a"), "chat_id": "root"})
    child = chat_store.branch("root.json", 0)["child_file"]
    grandchild = chat_store.branch(child, 0)["child_file"]
    chat_store.save(f"proj/{child}", {"messages": pair("x"), "chat_id": "taken"})
    chat_ids = {path: chat_store.load(path)["chat_id"] for path in ("root.json", child, grandchild)}

    moved = chat_store.move("root.json", "proj")

    assert moved["new_paths"] == {
        "root.json": moved["new_path"],
        child: "proj/root-00-2.json",
        grandchild: f"proj/{grandchild}",
    }
    assert {old: chat_store.load(new)["chat_id"] for old, new in moved["new_paths"].items()} == chat_ids


def test_a_listing_leaves_out_dead_children_and_writes_nothing(chat_store: ChatStore, data_store: PostgresDataStore) -> None:
    chat_store.save("root.json", {"messages": pair("a"), "chat_id": "root"})
    dead = chat_store.branch("root.json", 0)
    living = chat_store.branch("root.json", 0)
    data_store.delete(f"chat/{dead['child_file']}")
    stored_before = data_store.read_bytes("chat/root.json")

    listed = ChatStore(data_store=data_store).get_branch_meta()

    assert [child["chat_id"] for child in listed["root.json"]["children"]] == [living["chat_id"]]
    assert data_store.read_bytes("chat/root.json") == stored_before
