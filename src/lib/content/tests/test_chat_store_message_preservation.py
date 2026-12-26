import pytest

from lib.content.chat_store import ChatStore
from lib.content.project_store import ProjectStore
from tests.support.database import clean_database_fixture, data_store_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401


@pytest.fixture
def chat_store(data_store) -> ChatStore:
    return ChatStore(data_store=data_store)


@pytest.mark.parametrize("messages_field", [{"messages": []}, {}], ids=["empty messages", "no messages field"])
def test_save_without_messages_does_not_erase_existing_messages(chat_store: ChatStore, messages_field: dict[str, list]) -> None:
    """Regression test: a save payload missing/empty `messages` (e.g. from a stale
    client-side closure racing a history load) must not wipe stored conversation
    content, matching the fallback-to-existing behavior every other field already has.
    """
    store = chat_store
    real_messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there"}]
    store.save("chat.json", {"messages": real_messages, "chat_id": "chat-1", "usage": {"total_tokens": 44800}})

    assert store.load("chat.json")["messages"] == real_messages

    # A save arriving without messages and without usage (usage falls back to existing,
    # as observed in the bug report: tokens survive, messages vanish) must preserve messages.
    store.save("chat.json", {**messages_field, "chat_id": "chat-1"})

    loaded = store.load("chat.json")
    assert loaded["messages"] == real_messages
    assert loaded["usage"] == {"total_tokens": 44800}


def test_save_on_new_file_with_no_messages_is_empty(chat_store: ChatStore) -> None:
    store = chat_store
    store.save("new.json", {"chat_id": "chat-2"})

    assert store.load("new.json")["messages"] == []


def test_a_chat_file_refuses_the_content_of_another_chat(chat_store: ChatStore) -> None:
    chat_store.save("chat.json", {"messages": [pair("mine")[0]], "chat_id": "mine"})

    with pytest.raises(ValueError, match="Chat ID mismatch"):
        chat_store.save("chat.json", {"messages": [pair("other")[0]], "chat_id": "other"})

    stored = chat_store.load("chat.json")
    assert (stored["chat_id"], questions(stored)) == ("mine", ["mine"])


def pair(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": text}, {"role": "assistant", "content": f"re {text}"}]


def questions(chat: dict) -> list[str]:
    return [message["content"] for message in chat["messages"] if message["role"] == "user"]


@pytest.mark.parametrize(
    ("parent_after", "child_after", "merged", "grandchild_pair"),
    [
        (["a", "b"], ["a", "b", "c"], ["a", "b", "c"], 2),
        (["a", "b"], ["a", "b2", "c"], ["a", "b", "b2", "c"], 3),
        (["a"], ["a", "b", "c"], ["a", "b", "c"], 2),
    ],
    ids=["child went on", "child asked the branch point again", "parent lost the branch point"],
)
def test_a_merge_keeps_the_messages_of_both_sides_once(
    chat_store: ChatStore, parent_after: list[str], child_after: list[str], merged: list[str], grandchild_pair: int
) -> None:
    """The parent and its child, branched at pair 1, hold the named pairs when they merge. The grandchild is branched at pair "c"."""
    def save(filename: str, texts: list[str]) -> None:
        chat_store.save(filename, {"messages": [message for text in texts for message in pair(text)]})

    chat_store.save("root.json", {"messages": pair("a") + pair("b"), "chat_id": "root"})
    child = chat_store.branch("root.json", 1)["child_file"]
    save("root.json", parent_after)
    save(child, child_after)
    grandchild = chat_store.branch(child, 2)

    chat_store.merge(child)

    parent = chat_store.load("root.json")
    assert parent["messages"] == [message for text in merged for message in pair(text)]
    assert parent["children"] == [{"chat_id": grandchild["chat_id"], "branch_message_idx": grandchild_pair}]
    moved = chat_store.load(grandchild["child_file"])
    assert (moved["parent_id"], moved["branch_message_idx"]) == ("root", grandchild_pair)
    assert chat_store.load(child) is None


def test_histories_are_every_chat_outside_a_project_and_move_only_targets_projects(chat_store: ChatStore) -> None:
    store = chat_store
    store.save("loose.json", {"messages": [{"role": "user", "content": "a"}], "chat_id": "loose"})
    ProjectStore(store, rename=lambda *_: None).create_project("proj")
    store.save("proj/inside.json", {"messages": [{"role": "user", "content": "b"}], "chat_id": "inside"})

    assert store.list_histories() == {"files": ["loose.json"]}

    with pytest.raises(ValueError):
        store.move("loose.json", "not-a-project")

    moved = store.move("loose.json", "proj")["new_path"]
    assert store.list_histories() == {"files": []}
    assert store.move(moved, "")["new_path"] == "loose.json"
    assert store.list_histories() == {"files": ["loose.json"]}


def test_histories_keep_underscore_chats_that_the_other_listings_leave_out(chat_store: ChatStore) -> None:
    chat_store.save("_draft.json", {"chat_id": "draft"})

    assert chat_store.list_histories() == {"files": ["_draft.json"]}
    assert chat_store.list_all() == []
    assert chat_store.get_branch_meta() == {}


def test_pre_tool_search_and_research_fields_round_trip(chat_store: ChatStore) -> None:
    """Chats saved before web search and research became tool calls keep their fields although no renderer reads them."""
    source = {"title": "T", "url": "https://example.com", "content": "c"}
    answer = {
        "role": "assistant",
        "content": "Answer [1]",
        "search_result": {"query": "q", "sources": [source], "images": [], "videos": [], "citationMap": {"1": source}},
        "research_steps": [{"step": "s", "event_type": "e", "details": {}, "timestamp": 1}],
        "research_progress": {"current_depth": 1, "total_depth": 1, "current_breadth": 1, "total_breadth": 1,
                              "current_query": None, "completed_queries": 1, "total_queries": 1},
    }
    messages = [{"role": "user", "content": "q"}, answer]
    chat_store.save("old.json", {"messages": messages, "chat_id": "old"})

    chat_store.save("old.json", {"messages": chat_store.load("old.json")["messages"], "chat_id": "old"})

    assert chat_store.load("old.json")["messages"] == messages
