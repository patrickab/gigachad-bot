"""Saving a project chat writes `project.json` only when its tab is new or relabelled."""

import pytest

from lib.chat_store import ChatStore
from lib.project_store import ProjectStore
from lib.storage_namespace import project_json

SLUG = "proj"
FILENAME = "chat.json"


@pytest.fixture
def projects(data_store) -> ProjectStore:
    store = ProjectStore(ChatStore(data_store=data_store), rename=lambda *_: None)
    store.create_project(SLUG)
    store.save_tab(SLUG, FILENAME, chat("first"))
    return store


def chat(message: str, *, tab_name: str = "Tab", title: str = "Title") -> dict:
    return {"chat_id": "chat-1", "tab_name": tab_name, "title": title, "messages": [{"role": "user", "content": message}]}


def project_revision(data_store):
    return data_store.stat(project_json(SLUG)).revision


def test_saving_a_recorded_tab_stores_the_chat_and_leaves_project_json(projects, data_store) -> None:
    before = project_revision(data_store)

    projects.save_tab(SLUG, FILENAME, chat("second"))

    assert project_revision(data_store) == before
    stored = ChatStore(data_store=data_store).load(f"{SLUG}/{FILENAME}")
    assert [message["content"] for message in stored["messages"]] == ["second"]


@pytest.mark.parametrize(
    ("filename", "labels", "expected_tabs"),
    [
        (FILENAME, {"title": "New title"}, [(FILENAME, "Tab", "New title")]),
        (FILENAME, {"tab_name": "New tab"}, [(FILENAME, "New tab", "Title")]),
        ("other.json", {}, [(FILENAME, "Tab", "Title"), ("other.json", "Tab", "Title")]),
    ],
    ids=["changed title", "changed name", "new tab"],
)
def test_a_new_or_relabelled_tab_is_written(projects, data_store, filename, labels, expected_tabs) -> None:
    before = project_revision(data_store)

    projects.save_tab(SLUG, filename, chat("second", **labels))

    assert project_revision(data_store) != before
    tabs = projects.get_project(SLUG)["tabs"]
    assert [(tab["filename"], tab["name"], tab["title"]) for tab in tabs] == expected_tabs
