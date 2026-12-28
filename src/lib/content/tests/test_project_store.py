import json

import pytest

from lib.content.chat_store import ChatStore
from lib.content.project_store import ProjectStore
from lib.content.references import Released
from lib.storage.data_store import StorageNotFoundError
from lib.storage.storage_namespace import PROJECTS_META, project_json
from tests.support.database import clean_database_fixture, data_store_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401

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


def test_adding_several_files_writes_once_and_lists_them_as_adding_one_by_one_did(projects, data_store, monkeypatch) -> None:
    paths = ["b.md", "listed.md", "a.md", "b.md"]
    projects.create_project("One by one")
    for slug in (SLUG, "one-by-one"):
        projects.add_file(slug, "listed.md", extraction_of="listed.pdf")
    for path in paths:
        projects.add_file("one-by-one", path)
    apply = data_store.apply
    written_keys = []

    def count_then_write(writes, *args, **kwargs):
        written_keys.extend(key for key, *_ in writes)
        return apply(writes, *args, **kwargs)

    monkeypatch.setattr(data_store, "apply", count_then_write)

    projects.add_files(SLUG, paths)

    assert written_keys == [project_json(SLUG)]
    stored = [json.loads(data_store.read_bytes(project_json(slug))[0])["files"] for slug in (SLUG, "one-by-one")]
    assert stored[0] == stored[1]


def write_between_read_and_write(data_store, monkeypatch, competing_write, *, key: str = project_json(SLUG)) -> None:
    """Run *competing_write* right after the next read of *key*, before its reader writes."""
    read_bytes = data_store.read_bytes
    pending = [competing_write]

    def read_then_compete(read_key: str):
        found = read_bytes(read_key)
        if read_key == key and pending:
            pending.pop()()
        return found

    monkeypatch.setattr(data_store, "read_bytes", read_then_compete)


def project_content(projects) -> tuple[list[str], list[str], list[str]]:
    project = projects.get_project(SLUG)
    return [card["title"] for card in project["kanban"]], [tab["filename"] for tab in project["tabs"]], projects.list_files(SLUG)


@pytest.mark.parametrize(
    ("write", "expected"),
    [
        (lambda projects: projects.add_card(SLUG, "mine"), (["theirs", "mine"], [FILENAME], ["theirs.md"])),
        (lambda projects: projects.save_tab(SLUG, "mine.json", chat("mine")), (["theirs"], [FILENAME, "mine.json"], ["theirs.md"])),
        (lambda projects: projects.add_file(SLUG, "mine.md"), (["theirs"], [FILENAME], ["mine.md", "theirs.md"])),
    ],
    ids=["card", "tab", "file"],
)
def test_a_write_keeps_what_another_device_wrote_since_it_read_the_project(projects, data_store, monkeypatch, write, expected) -> None:
    def other_device() -> None:
        projects.add_card(SLUG, "theirs")
        projects.add_file(SLUG, "theirs.md")

    write_between_read_and_write(data_store, monkeypatch, other_device)

    write(projects)

    assert project_content(projects) == expected


def write_while_absent(data_store, monkeypatch, key: str, competing_write) -> None:
    """Run *competing_write* right after the next read that finds no *key*, before its reader writes."""
    read_bytes = data_store.read_bytes
    pending = [competing_write]

    def read_then_compete(read_key: str):
        try:
            return read_bytes(read_key)
        except StorageNotFoundError:
            if read_key == key and pending:
                pending.pop()()
            raise

    monkeypatch.setattr(data_store, "read_bytes", read_then_compete)


def test_two_writers_that_both_create_the_project_file_keep_both_changes(projects, data_store, monkeypatch) -> None:
    data_store.delete(project_json(SLUG))
    write_while_absent(data_store, monkeypatch, project_json(SLUG), lambda: projects.add_card(SLUG, "theirs"))

    projects.add_card(SLUG, "mine")

    assert [card["title"] for card in projects.get_project(SLUG)["kanban"]] == ["theirs", "mine"]


def test_two_writers_that_both_create_the_catalog_keep_both_projects(data_store, monkeypatch) -> None:
    projects = ProjectStore(ChatStore(data_store=data_store), rename=lambda *_: None)
    write_while_absent(data_store, monkeypatch, PROJECTS_META, lambda: projects.create_project("Theirs"))

    projects.create_project("Mine")

    assert [project["name"] for project in projects.list_projects()] == ["Theirs", "Mine"]


def compete_with_the_catalog_write(data_store, monkeypatch, competing_change) -> None:
    """Run *competing_change* right before the next write of the catalog, after its writer read it."""
    apply = data_store.apply
    pending = [competing_change]

    def compete_then_write(writes, *args, **kwargs):
        if pending and any(key == PROJECTS_META for key, *_ in writes):
            pending.pop()()
        return apply(writes, *args, **kwargs)

    monkeypatch.setattr(data_store, "apply", compete_then_write)


def catalog(projects) -> list[tuple[str, str, bool]]:
    return [(project["name"], project["slug"], project["archived"]) for project in projects.list_projects()]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda projects: projects.create_project("New"), [(SLUG, SLUG, False), ("New", "new", False), ("New", "new-2", False)]),
        (lambda projects: projects.update_project(SLUG, name="Proj"), [("Proj", SLUG, False), ("New", "new", False)]),
        (lambda projects: projects.update_project(SLUG, archived=True), [(SLUG, SLUG, True), ("New", "new", False)]),
        (lambda projects: projects.delete_project(SLUG, released=Released()), [("New", "new", False)]),
    ],
    ids=["create under the same name", "rename", "archive", "delete"],
)
def test_a_catalog_change_keeps_a_project_created_since_its_read(projects, data_store, monkeypatch, change, expected) -> None:
    compete_with_the_catalog_write(data_store, monkeypatch, lambda: projects.create_project("New"))

    change(projects)

    assert catalog(projects) == expected


def compete_after_the_catalog_read(data_store, monkeypatch, competing_change) -> None:
    """Run *competing_change* right after the next read of the catalog, before its reader looks at anything else."""
    write_between_read_and_write(data_store, monkeypatch, competing_change, key=PROJECTS_META)


@pytest.mark.parametrize(
    "compete", [compete_after_the_catalog_read, compete_with_the_catalog_write], ids=["after read", "before write"]
)
def test_two_threads_started_in_the_same_new_folder_share_one_project(projects, data_store, monkeypatch, compete) -> None:
    folder = "/repositories/new"
    slugs = []
    compete(data_store, monkeypatch, lambda: slugs.append(projects.ensure_folder_project(folder)))

    slugs.append(projects.ensure_folder_project(folder))

    linked = [project["slug"] for project in projects.list_projects() if project["linked_root"] == folder]
    assert (slugs, linked) == (["new", "new"], ["new"])


def test_the_project_list_answers_the_folder_of_each_project(projects) -> None:
    projects.ensure_folder_project("/work/linked")
    projects.create_project("named")

    listed = projects.list_projects(["/git/linked", "/git/named"])

    assert {project["slug"]: project["folder"] for project in listed} == {
        SLUG: None, "linked": "/work/linked", "named": "/git/named",
    }


def test_changing_a_project_deleted_meanwhile_does_not_bring_it_back(projects, data_store, monkeypatch) -> None:
    compete_with_the_catalog_write(data_store, monkeypatch, lambda: projects.delete_project(SLUG, released=Released()))

    with pytest.raises(FileNotFoundError):
        projects.update_project(SLUG, archived=True)

    assert catalog(projects) == []


def test_deleting_a_chat_keeps_what_another_device_wrote_and_releases_the_chat_once(projects, data_store, monkeypatch) -> None:
    released = Released()
    released_before_commit = []

    def other_device() -> None:
        projects.add_card(SLUG, "theirs")
        projects.add_file(SLUG, "theirs.md")
        projects.save_tab(SLUG, "theirs.json", {**chat("theirs"), "chat_id": "chat-2"})
        released_before_commit.extend(released.chats)

    write_between_read_and_write(data_store, monkeypatch, other_device)
    chats = ChatStore(data_store=data_store)

    chats.delete(f"{SLUG}/{FILENAME}", released=released)

    assert project_content(projects) == (["theirs"], ["theirs.json"], ["theirs.md"])
    assert chats.load(f"{SLUG}/{FILENAME}") is None
    assert (released_before_commit, released.chats) == ([], [("chat-1", SLUG)])
