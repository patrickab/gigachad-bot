"""Tests that renaming a project moves everything stored under it and every reference to it."""

import json
from types import SimpleNamespace
from urllib.parse import quote, unquote
from uuid import uuid4

from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb
import pytest

from backend.identity import RequestIdentity
from backend.routes.deps import get_project_store
import config
from lib.content.architecture_workspace import ArchitectureStore, DirectoryFiles
from lib.content.canvas_store import CanvasMutation, CanvasMutationStore
from lib.content.chat_store import ChatStore
from lib.content.project_rename import (
    CONTENT_NAMESPACES,
    JSON_SUFFIXES,
    REWRITABLE_PARAMS,
    REWRITABLE_SQL,
    TEXT_SUFFIXES,
    PostgresKeyRelocator,
    PostgresProjectRenamer,
    ProjectReferences,
    rewritable,
)
from lib.content.project_store import ProjectStore
from lib.storage import postgres_pool as postgres_pool_module
from lib.storage.asset_store import AssetStore
from lib.storage.changes import UserScope, latest_changes
from lib.storage.data_store import NameTaken, StorageConflictError, StorageNotFoundError
from lib.storage.postgres_data_store import PostgresDataStore
from lib.storage.storage_namespace import WORKBENCH_CHATS
from tests.support.database import CountingScope, clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401


@pytest.fixture(autouse=True)
def workbench_root(tmp_path, monkeypatch):
    """Keep renames away from the real workbench folders."""
    root = tmp_path / "workbench"
    monkeypatch.setattr(config, "WORKBENCH", root)
    return root


def workbench_folders(root):
    """`<root>/latex/old/paper/paper.tex` and `<root>/markdown/old/plan/plan.md`, returning their paths."""
    paper = root / "latex" / "old" / "paper" / "paper.tex"
    plan = root / "markdown" / "old" / "plan" / "plan.md"
    for source in (paper, plan):
        source.parent.mkdir(parents=True)
        source.write_text(source.name, encoding="utf-8")
    return paper, plan


def test_taken_workbench_folder_aborts_before_the_database(workbench_root, postgres_pool, clean_database):
    paper, plan = workbench_folders(workbench_root)
    (workbench_root / "markdown" / "new").mkdir()
    (workbench_root / "markdown" / "new" / "kept.md").write_text("kept", encoding="utf-8")

    def connection():
        raise AssertionError("the database must stay untouched")

    scope = SimpleNamespace(user_id=uuid4(), pool=postgres_pool, connection=connection)
    with pytest.raises(NameTaken):
        PostgresProjectRenamer(scope, has_host_access=True).rename("old", "new", "New")
    assert paper.is_file() and plan.is_file() and not (workbench_root / "latex" / "new").exists()


def test_references_move_owned_links_only():
    refs = ProjectReferences("old", "new")
    assert refs.value({"path": "project/old/document/a.md", "project_slug": "old", "history_file": "old/a.json"}) == {
        "path": "project/new/document/a.md", "project_slug": "new", "history_file": "new/a.json"}
    text = "old oldish project/older/a /home/project/old/a [doc](project/old/document/a.md) memory/project/old/x"
    assert refs.text(text) == "old oldish project/older/a /home/project/old/a [doc](project/new/document/a.md) memory/project/old/x"
    assert refs.value({"path": "/home/project/old/a"}) == {"path": "/home/project/old/a"}
    assert refs.content("model/settings.json", b'{"slug":"old"}') == b'{"slug":"old"}'
    assert refs.content("project/old/document/a.pdf", b"\x00binary old") == b"\x00binary old"
    assert refs.content("note/a.md", b"[x](graph/old/system.c4)") == b"[x](graph/new/system.c4)"


UPLOAD = "chat/c1/image.png"


@pytest.mark.parametrize(("old", "new", "value", "expected"), [
    ("old", "new", f"/api/assets/attachment/project/old/{UPLOAD}", f"/api/assets/attachment/project/new/{UPLOAD}"),
    ("old", "new", f"http://localhost:8001/api/assets/attachment/project/old/{UPLOAD}",
     f"http://localhost:8001/api/assets/attachment/project/new/{UPLOAD}"),
    ("old", "new", f"see ![a](https://host.ts.net/dev/api/assets/attachment/project/old/{UPLOAD}) of old",
     f"see ![a](https://host.ts.net/dev/api/assets/attachment/project/new/{UPLOAD}) of old"),
    ("übung", "prüfung", f"/api/assets/attachment/project/%C3%BCbung/{UPLOAD}",
     f"/api/assets/attachment/project/pr%C3%BCfung/{UPLOAD}"),
    *(("old", "new", unchanged, unchanged) for unchanged in (
        f"/api/assets/attachment/project/older/{UPLOAD}",
        f"https://host.ts.net/api/assets/attachment/project/old-2/{UPLOAD}",
        f"/home/me/api/assets/attachment/project/old/{UPLOAD}",
        f"~/api/assets/attachment/project/old/{UPLOAD}",
    )),
])
def test_a_rename_moves_the_stored_url_of_an_upload(old, new, value, expected):
    refs = ProjectReferences(old, new)
    assert refs.value({"attachments": [{"url": value}], "content": value}) == {"attachments": [{"url": expected}], "content": expected}


@pytest.fixture
def stores(postgres_pool, clean_database):
    user = create_user(postgres_pool)
    docs = PostgresDataStore(UserScope(postgres_pool, user))
    return docs, project_store(docs, UserScope(postgres_pool, user)), AssetStore(UserScope(postgres_pool, user)), user


def project_store(docs, scope):
    return ProjectStore(ChatStore(data_store=docs), rename=PostgresProjectRenamer(scope, has_host_access=True).rename)


def put(docs, key, value):
    docs.write_bytes(key, json.dumps(value).encode())


def get(docs, key):
    return json.loads(docs.read_bytes(key)[0])


def test_rename_cascades_consumers_and_preserves_identity(stores, postgres_pool, tmp_path):
    docs, projects, assets, user = stores
    projects.create_project("Old")
    projects.create_project("Other")
    projects.update_project("old", archived=True)
    mount = tmp_path / "old"
    source = mount / "docs/architecture/system.c4"
    source.parent.mkdir(parents=True)
    source.write_text("model { system = system 'Original' }")
    with postgres_pool.connection() as conn, conn.transaction():
        conn.execute("INSERT INTO vault_roots (user_id, path) VALUES (%s, %s)", (user, str(mount)))
    chats = ChatStore(data_store=docs)
    chats.save("old/main.json", {"chat_id": "parent", "messages": [{"role": "user", "content": "old remains prose"}]})
    branch = chats.branch("old/main.json", 0)["child_file"]
    # Prime the ID index before moving its keys.
    projects._chats._find("parent")
    attachment = {"id": "a", "path": "project/old/document/report.md", "projectSlug": "old"}
    canvas = "project/old/document/board.canvas"
    put(docs, canvas, {"version": 1, "attachments": [attachment]})
    put(docs, "project/other/document/cross.canvas", {"attachments": [attachment]})
    docs.write_bytes("project/old/document/report.md", b"old [self](project/old/document/report.md)")
    docs.write_bytes("graph/old/system.c4", b"model {}")
    put(docs, "chat/other/external.json", {
        "messages": [{"content": "[report](project/old/document/report.md)", "attachments": [{"vaultPath": attachment["path"]}]}],
    })
    put(docs, "model/unrelated.json", {"slug": "old"})
    put(docs, "project/older/document/untouched.json", {"text": "old"})
    asset = assets.write("upload", "attachment/project/old/chat/parent/image.png", b"\x00\xffimage", mime="image/png")
    mutation = uuid4()
    with postgres_pool.connection() as conn, conn.transaction():
        conn.execute(
            "INSERT INTO canvas_mutations (mutation_id,user_id,canvas_key,revision,position,kind,entity,entity_id,value)"
            " VALUES (%s,%s,%s,1,0,'upsert','attachment','a',%s)",
            (mutation, user, canvas, Jsonb(attachment)),
        )
        conn.execute(
            "INSERT INTO share_links (secret_hash,user_id,document_key,asset_path)"
            " VALUES ('canvas',%s,%s,NULL), ('asset',%s,NULL,%s)",
            (user, canvas, user, asset.logical_path),
        )
    before = get(docs, "chat/projects-meta.json")["projects"][0]
    with postgres_pool.connection() as conn:
        last_seq = conn.execute("SELECT max(seq) FROM changes WHERE user_id=%s", (user,)).fetchone()[0]
    assert projects.update_project("old", "New Name") == {"name": "New Name", "slug": "new-name", "archived": True}
    after = get(docs, "chat/projects-meta.json")["projects"][0]
    assert after["createdAt"] == before["createdAt"]
    assert projects.get_project("new-name")["linked_root"] == str(mount)
    with pytest.raises(FileNotFoundError):
        projects.get_project("old")
    assert projects._chats._find("parent") == "chat/new-name/main.json"
    assert chats.load(branch.replace("old/", "new-name/", 1))["parent_id"] == "parent"
    assert get(docs, "project/other/document/cross.canvas")["attachments"][0]["path"] == "project/new-name/document/report.md"
    assert "project/new-name/document/report.md" in get(docs, "chat/other/external.json")["messages"][0]["content"]
    assert docs.read_bytes("graph/new-name/system.c4")[0] == b"model {}"
    assert isinstance(ArchitectureStore.for_project(docs, "new-name", [str(mount)])._files, DirectoryFiles)
    assert source.read_text() == "model { system = system 'Original' }"
    moved = assets.read("attachment/project/new-name/chat/parent/image.png")
    assert moved.id == asset.id
    assert moved.content == asset.content and moved.sha256 == asset.sha256
    with pytest.raises(StorageNotFoundError):
        assets.read(asset.logical_path)
    assert get(docs, "model/unrelated.json") == {"slug": "old"}
    assert get(docs, "project/older/document/untouched.json") == {"text": "old"}
    with postgres_pool.connection() as conn:
        events = conn.execute(
            "SELECT resource_kind, resource_key FROM changes WHERE user_id=%s AND seq>%s", (user, last_seq)
        ).fetchall()
        assert {("document", "chat/old/main.json"), ("document", "chat/new-name/main.json"), ("asset", asset.logical_path)} \
            <= set(events)
        assert conn.execute("SELECT canvas_key,value FROM canvas_mutations WHERE mutation_id=%s", (mutation,)).fetchone() == (
            "project/new-name/document/board.canvas",
            {**attachment, "path": "project/new-name/document/report.md", "projectSlug": "new-name"},
        )
        links = conn.execute("SELECT document_key, asset_path FROM share_links ORDER BY secret_hash").fetchall()
        assert links == [(None, moved.logical_path), ("project/new-name/document/board.canvas", None)]
        assert conn.execute("SELECT path FROM vault_roots WHERE user_id=%s", (user,)).fetchone()[0] == str(mount)


@pytest.mark.parametrize("name", ["Old", "Übung"])
def test_after_a_rename_the_stored_urls_of_a_chat_and_a_canvas_log_load_the_moved_upload(stores, postgres_pool, name):
    docs, projects, assets, user = stores
    slug = projects.create_project(name)["slug"]
    upload = assets.write("upload", f"attachment/project/{slug}/{UPLOAD}", b"image", mime="image/png")
    attachment = {"url": f"http://localhost:8001/api/assets/attachment/project/{quote(slug)}/{UPLOAD}"}
    put(docs, f"chat/{slug}/main.json", {"messages": [{"role": "user", "content": "", "attachments": [attachment]}]})
    put(docs, "note/board.canvas", {"attachments": []})
    insert_mutations(postgres_pool, user, "note/board.canvas", [attachment])

    projects.update_project(slug, "New")

    with postgres_pool.connection() as conn:
        logged = conn.execute("SELECT value FROM canvas_mutations").fetchone()[0]
    for stored in (get(docs, "chat/new/main.json")["messages"][0]["attachments"][0], logged):
        logical_path = unquote(stored["url"].removeprefix("http://localhost:8001/api/assets/"))
        assert assets.read(logical_path).id == upload.id


def test_same_slug_renames_in_place_and_taken_slug_conflicts(stores):
    _, projects, _, _ = stores
    projects.create_project("Old")
    assert projects.update_project("old", "OLD!") == {"name": "OLD!", "slug": "old", "archived": False}
    projects.create_project("New")
    with pytest.raises(NameTaken):
        projects.update_project("old", "new")
    with pytest.raises(ValueError):
        projects.update_project("old", " ")
    assert projects.get_project("old")["name"] == "OLD!"


def test_asset_conflict_rolls_back_every_document_and_change(stores, postgres_pool):
    docs, projects, assets, user = stores
    projects.create_project("Old")
    docs.write_bytes("project/old/document/a.md", b"hello")
    assets.write("upload", "attachment/project/old/chat/id/a.txt", b"source")
    assets.write("upload", "attachment/project/new/chat/id/a.txt", b"destination")
    with postgres_pool.connection() as conn:
        count = conn.execute("SELECT count(*) FROM changes WHERE user_id=%s", (user,)).fetchone()[0]
    with pytest.raises(NameTaken):
        projects.update_project("old", "New", archived=True)
    assert projects.get_project("old")["name"] == "Old"
    assert docs.read_bytes("project/old/document/a.md")[0] == b"hello"
    assert not docs.exists("project/new")
    assert assets.read("attachment/project/old/chat/id/a.txt").content == b"source"
    assert assets.read("attachment/project/new/chat/id/a.txt").content == b"destination"
    with postgres_pool.connection() as conn:
        assert conn.execute("SELECT count(*) FROM changes WHERE user_id=%s", (user,)).fetchone()[0] == count
    assert projects.list_projects()[0]["archived"] is False


@pytest.fixture
def app_client(monkeypatch, postgres_pool, clean_database) -> TestClient:
    from backend.server import app

    login = "alice@example.test"
    monkeypatch.setenv("GIGACHAD_ALLOWED_LOGINS", login)
    monkeypatch.setattr(postgres_pool_module, "_postgres_pool", postgres_pool)
    return TestClient(app, base_url="http://localhost", headers={"Tailscale-User-Login": login})


def test_renaming_a_project_onto_a_taken_name_answers_409(app_client):
    for name in ("Old", "New"):
        created = app_client.post("/api/projects", json={"name": name}).json()
        assert created == {"name": name, "slug": name.lower(), "kanban": [], "tabs": [], "linked_root": None}

    answer = app_client.patch("/api/projects/old", json={"name": "New"})

    assert (answer.status_code, answer.json()) == (409, {"detail": "Project already exists: new"})


def test_renaming_a_document_onto_a_taken_name_answers_409(app_client):
    for name in ("old.md", "new.md"):
        app_client.post("/api/documents/write", json={"slug": "", "name": name, "content": "x"})

    answer = app_client.post("/api/documents/rename", json={"slug": "", "path": "note/old.md", "name": "new.md"})

    assert (answer.status_code, answer.json()) == (409, {"detail": "A document with that name already exists there"})


@pytest.mark.parametrize(("request_of_other_device", "status", "detail"), [
    ({"method": "POST", "url": "/api/documents/write", "json": {"slug": "", "name": "new.md", "content": "theirs"}},
     409, "Destination already exists: note/new.md"),
    ({"method": "DELETE", "url": "/api/documents", "params": {"slug": "", "path": "note/old.md"}},
     412, "note/old.md was moved or deleted on another device; reload before moving it"),
], ids=["name taken", "document gone"])
def test_a_document_rename_that_another_device_overtakes_is_refused(
    app_client, monkeypatch, request_of_other_device, status, detail,
):
    app_client.post("/api/documents/write", json={"slug": "", "name": "old.md", "content": "mine"})
    relocate = PostgresKeyRelocator.relocate

    def overtaken(self, old, new):
        assert app_client.request(**request_of_other_device).status_code == 200
        relocate(self, old, new)

    monkeypatch.setattr(PostgresKeyRelocator, "relocate", overtaken)

    answer = app_client.post("/api/documents/rename", json={"slug": "", "path": "note/old.md", "name": "new.md"})

    assert (answer.status_code, answer.json()) == (status, {"detail": detail})


def test_rename_never_crosses_user_namespace(stores, postgres_pool):
    _, projects, _, _ = stores
    projects.create_project("Old")
    other_user = create_user(postgres_pool)
    other_docs = PostgresDataStore(UserScope(postgres_pool, other_user))
    other_projects = project_store(other_docs, UserScope(postgres_pool, other_user))
    other_projects.create_project("Old")
    other_docs.write_bytes("project/old/document/a.md", b"[old](project/old/document/a.md)")
    projects.update_project("old", "New")
    assert other_projects.get_project("old")["name"] == "Old"
    assert other_docs.read_bytes("project/old/document/a.md")[0] == b"[old](project/old/document/a.md)"
    assert not other_docs.exists("project/new")


def test_rename_moves_workbench_folders_and_rewrites_paths_into_them(stores, workbench_root):
    docs, projects, _, _ = stores
    projects.create_project("Old")
    paper, plan = workbench_folders(workbench_root)
    projects.add_file("old", str(paper))
    projects.add_file("old", str(plan))
    put(docs, WORKBENCH_CHATS, {str(paper): "s1", "/elsewhere.md": "s2"})
    put(docs, "project/old/document/board.canvas", {"attachments": [{"id": "a", "path": str(plan)}]})

    projects.update_project("old", "New")

    moved_paper = workbench_root / "latex" / "new" / "paper" / "paper.tex"
    moved_plan = workbench_root / "markdown" / "new" / "plan" / "plan.md"
    assert moved_paper.is_file() and moved_plan.is_file() and not (workbench_root / "latex" / "old").exists()
    assert sorted(projects.list_files("new")) == sorted([str(moved_paper), str(moved_plan)])
    assert get(docs, WORKBENCH_CHATS) == {
        str(moved_paper): {"active": "s1", "sessions": ["s1"], "moved": ["s1"]}, "/elsewhere.md": "s2",
    }
    assert get(docs, "project/new/document/board.canvas")["attachments"][0]["path"] == str(moved_plan)


def test_database_conflict_moves_workbench_folders_back(stores, workbench_root):
    _docs, projects, assets, _ = stores
    projects.create_project("Old")
    paper, _ = workbench_folders(workbench_root)
    assets.write("upload", "attachment/project/old/chat/id/a.txt", b"source")
    assets.write("upload", "attachment/project/new/chat/id/a.txt", b"destination")
    with pytest.raises(NameTaken):
        projects.update_project("old", "New")
    assert paper.is_file() and not (workbench_root / "latex" / "new").exists()


@pytest.mark.parametrize("new", ["project/other/document/report.pdf", "/mnt/docs/report.pdf"])
def test_relocating_a_document_moves_every_reference_and_only_exact_ones(stores, postgres_pool, new):
    docs, projects, _, user = stores
    projects.create_project("Old")
    projects.create_project("Other")
    old = "project/old/document/report.pdf"
    docs.write_bytes(old, b"%PDF")
    projects.add_file("old", old)
    projects.add_file("other", old)
    put(docs, "chat/old/main.json", {"messages": [{"attachments": [{"vaultPath": old}, {"vaultPath": old + ".bak"}]}]})
    canvas = "project/old/document/board.canvas"
    put(docs, canvas, {"attachments": [{"id": "a", "path": old}]})
    docs.write_bytes("note/links.md", f"[r]({old}) and {old}x".encode())
    mutation = uuid4()
    with postgres_pool.connection() as conn, conn.transaction():
        conn.execute(
            "INSERT INTO canvas_mutations (mutation_id,user_id,canvas_key,revision,position,kind,entity,entity_id,value)"
            " VALUES (%s,%s,%s,1,0,'upsert','attachment','a',%s)", (mutation, user, canvas, Jsonb({"id": "a", "path": old})))

    PostgresKeyRelocator(UserScope(postgres_pool, user)).relocate(old, new)

    assert projects.list_files("old") == projects.list_files("other") == [new]
    assert get(docs, "chat/old/main.json")["messages"][0]["attachments"] == [{"vaultPath": new}, {"vaultPath": old + ".bak"}]
    assert get(docs, canvas)["attachments"][0]["path"] == new
    assert docs.read_bytes("note/links.md")[0] == f"[r]({new}) and {old}x".encode()
    assert not docs.exists(old)
    assert new.startswith("/") or docs.read_bytes(new)[0] == b"%PDF"
    with postgres_pool.connection() as conn:
        value = conn.execute("SELECT value FROM canvas_mutations WHERE mutation_id=%s", (mutation,)).fetchone()[0]
    assert value == {"id": "a", "path": new}


def test_relocating_a_disk_path_repoints_references_without_touching_rows_and_records_where_it_went(stores, postgres_pool):
    docs, projects, _, user = stores
    projects.create_project("Old")
    old, new = "/mnt/docs/a.md", "/mnt/docs/b.md"
    projects.add_file("old", old)
    put(docs, WORKBENCH_CHATS, {old: {"active": "s1", "sessions": ["s1"]}, "/mnt/docs/c.md": "s2"})
    canvas = "note/board.canvas"
    put(docs, canvas, {"attachments": [{"id": "a", "path": old}]})
    mutation = uuid4()
    with postgres_pool.connection() as conn, conn.transaction():
        conn.execute(
            "INSERT INTO canvas_mutations (mutation_id,user_id,canvas_key,revision,position,kind,entity,entity_id,value)"
            " VALUES (%s,%s,%s,1,0,'upsert','attachment','a',%s)", (mutation, user, canvas, Jsonb({"id": "a", "path": old})))

    PostgresKeyRelocator(UserScope(postgres_pool, user)).relocate(old, new)

    assert projects.list_files("old") == [new]
    assert get(docs, WORKBENCH_CHATS) == {new: {"active": "s1", "sessions": ["s1"], "moved": ["s1"]}, "/mnt/docs/c.md": "s2"}
    assert get(docs, canvas)["attachments"][0]["path"] == new
    with postgres_pool.connection() as conn:
        value = conn.execute("SELECT value FROM canvas_mutations WHERE mutation_id=%s", (mutation,)).fetchone()[0]
    assert value == {"id": "a", "path": new}
    moved_to = {row["resource_key"]: row["moved_to"] for row in latest_changes(postgres_pool, user, 0)}
    assert moved_to[old] == new and moved_to[new] is None


def test_relocating_records_where_the_key_went_within_and_across_directories_and_onto_disk(stores, postgres_pool):
    docs, _, _, user = stores
    for key in ("project/old/document/a.md", "project/old/document/c.md", "project/old/document/d.md"):
        docs.write_bytes(key, b"x")
    relocator = PostgresKeyRelocator(UserScope(postgres_pool, user))

    relocator.relocate("project/old/document/a.md", "project/old/document/b.md")
    relocator.relocate("project/old/document/c.md", "project/other/document/c.md")
    relocator.relocate("project/old/document/d.md", "/mnt/docs/d.md")

    moved_to = {row["resource_key"]: row["moved_to"] for row in latest_changes(postgres_pool, user, 0)}
    assert moved_to["project/old/document/a.md"] == "project/old/document/b.md"
    assert moved_to["project/old/document/c.md"] == "project/other/document/c.md"
    assert moved_to["project/old/document/d.md"] == "/mnt/docs/d.md"
    assert "/mnt/docs/d.md" not in moved_to


def test_rename_carries_folder_entries_and_the_sessions_keyed_by_them(stores, workbench_root):
    docs, projects, _, _ = stores
    projects.create_project("Old")
    paper, _ = workbench_folders(workbench_root)
    folder = paper.parent
    (folder / "refs.bib").write_text("@book{a}", encoding="utf-8")
    projects.add_file("old", str(folder))
    projects.set_file_name("old", str(folder), "Thesis")
    put(docs, WORKBENCH_CHATS, {str(folder): {"active": "s1", "sessions": ["s1"]}, str(folder / "refs.bib"): "s2"})

    projects.update_project("old", "New")

    moved = workbench_root / "latex" / "new" / "paper"
    assert (moved / "paper.tex").is_file() and (moved / "refs.bib").is_file() and not folder.exists()
    assert projects.list_named_files("new") == [(str(moved), "Thesis")]
    assert get(docs, WORKBENCH_CHATS) == {
        str(moved): {"active": "s1", "sessions": ["s1"], "moved": ["s1"]},
        str(moved / "refs.bib"): {"active": "s2", "sessions": ["s2"], "moved": ["s2"]},
    }


def link_workbench_folder(docs, projects, paper):
    """Create project `old` with the file `paper` in its list and a workbench chat."""
    projects.create_project("Old")
    projects.add_file("old", str(paper))
    put(docs, WORKBENCH_CHATS, {str(paper): {"active": "s1", "sessions": ["s1"]}})


def assert_still_linked(docs, projects, slug, paper):
    assert paper.is_file()
    assert projects.list_files(slug) == [str(paper)]
    assert get(docs, WORKBENCH_CHATS) == {str(paper): {"active": "s1", "sessions": ["s1"]}}


def test_rename_leaves_the_workbench_folders_another_users_project_shares(stores, postgres_pool, workbench_root):
    docs, projects, _, _ = stores
    other_scope = UserScope(postgres_pool, create_user(postgres_pool))
    other_docs = PostgresDataStore(other_scope)
    other_projects = project_store(other_docs, other_scope)
    paper, _ = workbench_folders(workbench_root)
    link_workbench_folder(docs, projects, paper)
    link_workbench_folder(other_docs, other_projects, paper)

    projects.update_project("old", "New")

    assert_still_linked(docs, projects, "new", paper)
    assert_still_linked(other_docs, other_projects, "old", paper)


def test_rename_leaves_the_workbench_folders_another_users_paths_point_into(stores, postgres_pool, workbench_root):
    docs, projects, _, _ = stores
    other_scope = UserScope(postgres_pool, create_user(postgres_pool))
    other_docs = PostgresDataStore(other_scope)
    other_projects = project_store(other_docs, other_scope)
    paper, _ = workbench_folders(workbench_root)
    link_workbench_folder(docs, projects, paper)
    other_projects.create_project("Old")
    projects.update_project("old", "New")

    other_projects.update_project("old", "Newer")

    assert_still_linked(docs, projects, "new", paper)


def test_rename_without_host_access_leaves_the_workbench_folders(stores, postgres_pool, workbench_root):
    docs, _, _, user = stores
    identity = RequestIdentity(user_id=user, login="guest@example.test", device_id=None, has_host_access=False)
    projects = get_project_store(UserScope(postgres_pool, user), ChatStore(data_store=docs), identity)
    paper, _ = workbench_folders(workbench_root)
    link_workbench_folder(docs, projects, paper)

    projects.update_project("old", "New")

    assert_still_linked(docs, projects, "new", paper)


BINARY = bytes(range(256)) * 4096  # 1 MiB


def insert_mutations(pool, user, canvas, values):
    with pool.connection() as conn, conn.transaction(), conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO canvas_mutations (mutation_id,user_id,canvas_key,revision,position,kind,entity,entity_id,value)"
            " VALUES (%s,%s,%s,1,%s,'upsert','attachment','a',%s)",
            [(uuid4(), user, canvas, position, Jsonb(value)) for position, value in enumerate(values)],
        )


@pytest.mark.parametrize("stored_id", [{"id": "a"}, {}], ids=["stored-id", "derived-id"])
@pytest.mark.parametrize(("action", "canvas_after", "path_after"), [
    (lambda scope: PostgresKeyRelocator(scope).relocate("project/old/document/a.pdf", "project/old/document/b.pdf"),
     "project/old/document/board.canvas", "project/old/document/b.pdf"),
    (lambda scope: PostgresProjectRenamer(scope, has_host_access=True).rename("old", "new", "New"),
     "project/new/document/board.canvas", "project/new/document/a.pdf"),
], ids=["relocate", "rename"])
def test_an_open_canvas_receives_the_new_path_by_replay(stores, postgres_pool, action, canvas_after, path_after, stored_id):
    docs, projects, _, user = stores
    projects.create_project("Old")
    docs.write_bytes("project/old/document/a.pdf", b"%PDF")
    canvas, unrelated = "project/old/document/board.canvas", "note/unrelated.canvas"
    path = "project/old/document/a.pdf"
    put(docs, canvas, {
        "version": 1,
        "frames": [{"id": "f", "kind": "image", "path": path}, {"id": "page", "kind": "page"}],
        "attachments": [{**stored_id, "kind": "pdf", "path": path}],
        "texts": [{"id": "t", "text": f"[a]({path})", "width": 1, "height": 1}],
    })
    # Names the renamed file in prose only, so it is read but shows nothing that changes.
    put(docs, unrelated, {"version": 1, "texts": [{"id": "t", "text": f"x{path}x"}]})
    scope = UserScope(postgres_pool, user)
    store = CanvasMutationStore(scope)
    for key in (canvas, unrelated):
        store.apply(key, [CanvasMutation(uuid4(), "upsert", "stroke", "s", {"points": []})])
    if not stored_id:  # The first batch stored the derived ID; drop it again, as in a canvas never edited since.
        document = get(docs, canvas)
        del document["attachments"][0]["id"]
        put(docs, canvas, document)
    held, received = store.snapshot(canvas)

    action(scope)

    document, revision = store.snapshot(canvas_after)
    [batch] = store.replay(canvas_after, received)
    replayed = {(mutation.entity, mutation.entity_id): mutation.value for mutation in batch.mutations}
    assert revision == batch.revision == received + 1
    assert replayed == {
        ("frame", "f"): {"id": "f", "kind": "image", "path": path_after},
        ("attachment", held["attachments"][0]["id"]): {**held["attachments"][0], "path": path_after},
        ("text", "t"): {**held["texts"][0], "text": f"[a]({path_after})"},
    }
    for entity in ("frame", "attachment", "text"):
        held[f"{entity}s"] = [replayed.get((entity, item["id"]), item) for item in held[f"{entity}s"]]
    assert held == document
    assert store.snapshot(unrelated)[1] == 1


def test_relocate_reads_only_the_rows_it_can_rewrite(stores, postgres_pool):
    docs, projects, _, user = stores
    projects.create_project("P")
    docs.write_bytes("project/p/document/scan.pdf", BINARY)
    for index in range(20):
        put(docs, f"chat/p/{index}.json", {"messages": [{"content": "nothing linked"}]})
    docs.write_bytes("note/x.md", b"x")
    docs.write_bytes("note/links.md", b"[x](note/x.md)")
    canvas = "note/board.canvas"
    put(docs, canvas, {"attachments": [{"id": "a", "path": "note/x.md"}]})
    insert_mutations(postgres_pool, user, canvas, [{"id": "a", "path": "note/x.md"}] + [{"id": "a", "path": "note/other.md"}] * 199)
    scope = CountingScope(postgres_pool, user)

    PostgresKeyRelocator(scope).relocate("note/x.md", "note/y.md")

    assert scope.counts["canvas_mutations rows"] == 1
    assert scope.counts["documents bytes"] < len(BINARY)
    assert docs.read_bytes("note/links.md")[0] == b"[x](note/y.md)"
    assert get(docs, canvas)["attachments"][0]["path"] == "note/y.md"
    with postgres_pool.connection() as conn:
        values = [value for (value,) in conn.execute("SELECT value FROM canvas_mutations ORDER BY position LIMIT 2")]
    assert values == [{"id": "a", "path": "note/y.md"}, {"id": "a", "path": "note/other.md"}]


def test_relocating_a_document_that_is_gone_meanwhile_is_a_conflict_and_changes_nothing(stores, postgres_pool):
    docs, _, _, user = stores
    docs.write_bytes("note/links.md", b"[x](note/x.md)")

    with pytest.raises(StorageConflictError):
        PostgresKeyRelocator(UserScope(postgres_pool, user)).relocate("note/x.md", "note/y.md")

    assert docs.read_bytes("note/links.md")[0] == b"[x](note/x.md)"


def test_project_rename_moves_binary_content_by_key_only(stores, postgres_pool):
    docs, projects, _, user = stores
    projects.create_project("Old")
    docs.write_bytes("project/old/document/a.pdf", BINARY)
    docs.write_bytes("project/old/document/a.md", b"[a](project/old/document/a.pdf)")
    with postgres_pool.connection() as conn:
        last_seq = conn.execute("SELECT max(seq) FROM changes WHERE user_id=%s", (user,)).fetchone()[0]
        digest = conn.execute("SELECT sha256 FROM documents WHERE key = 'project/old/document/a.pdf'").fetchone()[0]
    scope = CountingScope(postgres_pool, user)

    PostgresProjectRenamer(scope, has_host_access=True).rename("old", "new", "New")

    with postgres_pool.connection() as conn:
        assert conn.execute("SELECT content, sha256 FROM documents WHERE key = 'project/new/document/a.pdf'").fetchone() == (
            BINARY, digest)
        changes = conn.execute(
            "SELECT resource_key, operation FROM changes WHERE user_id=%s AND seq>%s ORDER BY seq", (user, last_seq),
        ).fetchall()
    assert changes == [
        ("chat/old/project.json", "move"), ("chat/new/project.json", "move"), ("chat/projects-meta.json", "write"),
        ("project/old/document/a.md", "move"), ("project/new/document/a.md", "move"),
        ("project/old/document/a.pdf", "move"), ("project/new/document/a.pdf", "move"),
    ]
    assert scope.counts["documents bytes"] < len(BINARY)
    assert docs.read_bytes("project/new/document/a.md")[0] == b"[a](project/new/document/a.pdf)"
    assert get(docs, "chat/projects-meta.json")["projects"][0] | {"createdAt": None, "updatedAt": None} == {
        "name": "New", "slug": "new", "createdAt": None, "updatedAt": None}
    assert projects.get_project("new")["name"] == "New"


@pytest.mark.parametrize("action", [
    lambda scope: PostgresKeyRelocator(scope).relocate("project/moving/document/x.md", "project/moving/document/y.md"),
    lambda scope: PostgresProjectRenamer(scope, has_host_access=True).rename("moving", "moved", "Moved"),
], ids=["relocate", "rename"])
def test_unrelated_json_documents_are_not_fetched(stores, postgres_pool, action):
    docs, projects, _, user = stores
    projects.create_project("Moving")
    docs.write_bytes("project/moving/document/x.md", b"x")
    projects.add_file("moving", "project/moving/document/x.md")
    unrelated = {"messages": [{"content": "nothing linked" * 10_000}]}
    for key in ("chat/other/main.json", "note/board.canvas"):
        put(docs, key, unrelated)
    scope = CountingScope(postgres_pool, user)

    action(scope)

    assert 0 < scope.counts["documents bytes"] < 2_000
    assert get(docs, "chat/other/main.json") == get(docs, "note/board.canvas") == unrelated


@pytest.mark.parametrize("name", ['quote".md', "ümlaut.md"])
def test_relocating_rewrites_documents_whose_json_escapes_the_key(stores, postgres_pool, name):
    docs, _, _, user = stores
    old, new = f"note/{name}", "note/renamed.md"
    docs.write_bytes(old, b"x")
    put(docs, "note/board.canvas", {"attachments": [{"id": "a", "path": old}]})
    assert old.encode() not in docs.read_bytes("note/board.canvas")[0]

    PostgresKeyRelocator(UserScope(postgres_pool, user)).relocate(old, new)

    assert get(docs, "note/board.canvas")["attachments"][0]["path"] == new


def test_a_project_whose_own_file_does_not_name_its_slug_is_renamed_completely(stores, postgres_pool, tmp_path):
    docs, projects, _, user = stores
    projects.create_project("Old")
    put(docs, "chat/old/project.json", {"files": ["note/a.md"]})
    put(docs, "chat/old/main.json", {"messages": []})
    mount = tmp_path / "old"
    with postgres_pool.connection() as conn, conn.transaction():
        conn.execute("INSERT INTO vault_roots (user_id, path) VALUES (%s, %s)", (user, str(mount)))

    PostgresProjectRenamer(UserScope(postgres_pool, user), has_host_access=True).rename("old", "new", "New")

    assert get(docs, "chat/new/project.json") == {"files": ["note/a.md"], "linked_root": str(mount)}
    assert get(docs, "chat/new/main.json") == {"messages": []}
    entry = get(docs, "chat/projects-meta.json")["projects"][0]
    assert (entry["slug"], entry["name"]) == ("new", "New")
    assert not docs.exists("chat/old")


def test_forgetting_a_display_name_reads_every_project_once_and_writes_only_where_one_is_set(stores, postgres_pool):
    _, _, _, user = stores
    scope = CountingScope(postgres_pool, user)
    projects = project_store(PostgresDataStore(scope), scope)
    for index in range(20):
        projects.create_project(f"P{index}")
    projects.add_file("p0", "note/a.md")
    projects.set_file_name("p0", "note/a.md", "Shown")
    projects.add_file("p1", "note/a.md")
    scope.counts.clear()

    projects.forget_file_names("note/b.md")

    assert scope.counts["statements"] == 2
    projects.forget_file_names("note/a.md")
    assert projects.list_named_files("p0") == projects.list_named_files("p1") == [("note/a.md", "a.md")]


def test_the_sql_predicate_selects_exactly_the_documents_rewrite_content_may_change(postgres_pool):
    suffixes = (*JSON_SUFFIXES, *TEXT_SUFFIXES, ".pdf", ".yaml", ".json.pdf", "_md", "")
    keys = [f"{namespace}/s/x{suffix}" for namespace in (*CONTENT_NAMESPACES, "model", "pdf-annotation") for suffix in suffixes]
    keys += ["pdf-annotation/x.canvas", "model/x.yaml", "project/s/document/a.pdf", "chat/s/project.json", "chat.json", "note"]
    with postgres_pool.connection() as conn:
        selected = [key for (key,) in conn.execute(
            f"SELECT key FROM unnest(%s::text[]) WITH ORDINALITY AS keys(key, n) WHERE {REWRITABLE_SQL} ORDER BY n",
            (keys, *REWRITABLE_PARAMS),
        )]
    assert selected == [key for key in keys if rewritable(key)]
    assert "chat/s/project.json" in selected and "project/s/document/a.pdf" not in selected


@pytest.mark.parametrize("name", ['quote".md', "back\\slash.md", "tab\t.md", "ümlaut.md"])
def test_relocating_rewrites_mutations_whose_json_text_escapes_the_path(stores, postgres_pool, name):
    docs, _, _, user = stores
    old, new = f"/mnt/docs/{name}", "/mnt/docs/renamed.md"
    canvas = "note/board.canvas"
    put(docs, canvas, {"attachments": []})
    insert_mutations(postgres_pool, user, canvas, [{"id": "a", "path": old}])

    PostgresKeyRelocator(UserScope(postgres_pool, user)).relocate(old, new)

    with postgres_pool.connection() as conn:
        assert conn.execute("SELECT value FROM canvas_mutations").fetchone()[0] == {"id": "a", "path": new}
