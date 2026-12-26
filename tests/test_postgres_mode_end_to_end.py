"""End-to-end gate for Postgres mode: identity, storage, revisions, and the change log.

Exercises the real ASGI app so route wiring, dependencies, and exception handlers are
covered together rather than per module.
"""

from collections.abc import Iterator
import hashlib
import json
import os
import shutil
import subprocess
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from backend.identity import CAPABILITIES_HEADER, HOST_CAPABILITY
from lib.storage.storage_namespace import pdf_annotations
from tests.support.database import clean_database_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.documents import documents_root_fixture, no_enqueue_fixture  # noqa: F401
from tests.support.processes import SRC
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401


@pytest.fixture
def client(database_url, clean_database, monkeypatch):
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", database_url)
    monkeypatch.setenv("GIGACHAD_ALLOWED_LOGINS", "alice@example.test,bob@example.test")
    from lib.storage import postgres_pool

    monkeypatch.setattr(postgres_pool, "_postgres_pool", None)
    from backend.server import app

    # The lifespan is skipped on purpose: it starts the MinerU queue and the LISTEN broker,
    # neither of which this gate needs.
    yield TestClient(app, headers={"Host": "localhost"})
    postgres_pool.close_postgres_pool()


def headers(login: str, device_id: str | None = None, *, host: bool = False) -> dict[str, str]:
    sent = {"Tailscale-User-Login": login}
    if device_id:
        sent["X-Device-Id"] = device_id
    if host:
        sent[CAPABILITIES_HEADER] = json.dumps({HOST_CAPABILITY: [{}]})
    return sent


def test_mounting_host_folders_needs_the_host_capability(client, tmp_path):
    body = {"path": str(tmp_path)}
    assert client.post("/api/fileroots/roots", json=body, headers=headers("alice@example.test")).status_code == 403
    assert client.get("/api/fileroots/browse", headers=headers("alice@example.test")).status_code == 403
    assert client.post("/api/fileroots/roots", json=body, headers=headers("alice@example.test", host=True)).status_code == 200


def test_unidentified_request_is_rejected(client):
    assert client.get("/api/architecture/project").status_code == 401


def test_a_login_neither_sees_nor_changes_the_data_of_another(client):
    alice, bob = headers("alice@example.test", str(uuid4())), headers("bob@example.test", str(uuid4()))
    slug, secret = f"private-{uuid4().hex[:8]}", f"secret-{uuid4().hex}"
    chat = {"messages": [{"role": "user", "content": secret}], "chat_id": "c1"}
    assert client.post("/api/projects", json={"name": slug}, headers=alice).status_code == 200
    assert client.put("/api/chat-histories/private.json", json=chat, headers=alice).status_code == 200
    written = client.post("/api/documents/write", json={"slug": slug, "name": "private.md", "content": secret}, headers=alice)
    note = client.post("/api/documents/write", json={"slug": "", "name": "note.md", "content": secret}, headers=alice)
    paths = [written.json()["path"], note.json()["path"]]

    def owned() -> list[str]:
        answers = [
            client.get("/api/chat-histories/private.json", headers=alice),
            client.get(f"/api/projects/{slug}", headers=alice),
            *(client.get("/api/fileviewer/text", params={"path": path}, headers=alice) for path in paths),
        ]
        assert [answer.status_code for answer in answers] == [200] * 4
        return [answer.text for answer in answers]

    before = owned()

    lists = ["/api/chat-histories", "/api/chat-histories/all", f"/api/chat-histories/search?q={secret}", "/api/projects",
             "/api/documents/all", "/api/documents/notes"]
    for path in lists:
        answer = client.get(path, headers=bob)
        assert answer.status_code == 200, path
        assert not [text for text in (secret, slug, "private.json", "note.md") if text in answer.text.replace(f"q={secret}", "")], path

    refused = [
        client.get("/api/chat-histories/private.json", headers=bob),
        client.get(f"/api/projects/{slug}", headers=bob),
        client.get(f"/api/documents?slug={slug}", headers=bob),
        client.patch(f"/api/projects/{slug}", json={"name": "taken"}, headers=bob),
        client.post("/api/documents/write", json={"slug": slug, "name": "private.md", "content": "bob"}, headers=bob),
    ]
    assert [answer.status_code for answer in refused] == [404] * len(refused), [answer.text for answer in refused]
    assert [client.get("/api/fileviewer/text", params={"path": path}, headers=bob).status_code for path in paths] == [403, 403]

    # The same names are bob's own: what he writes or deletes under them never reaches alice's.
    client.put("/api/chat-histories/private.json", json={"messages": [], "chat_id": "c1"}, headers=bob)
    client.post("/api/documents/write", json={"slug": "", "name": "note.md", "content": "bob"}, headers=bob)
    client.delete("/api/chat-histories/private.json", headers=bob)
    client.delete("/api/documents", params={"slug": "", "path": paths[1]}, headers=bob)
    client.delete(f"/api/projects/{slug}", headers=bob)

    assert owned() == before


@pytest.fixture(scope="module")
def c4_service_url() -> Iterator[str]:
    """This branch's own C4 service on a free port: only LikeC4 itself shows that it accepts the stored edits."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed, the C4 service runs on it")
    if not (SRC.parent / "node_modules/@likec4").is_dir():
        pytest.skip("the packages of the C4 service (node_modules/@likec4) are missing")
    environment = {**os.environ, "C4_SERVICE_HOST": "127.0.0.1", "C4_SERVICE_PORT": "0"}
    with subprocess.Popen([node, SRC / "c4/server.ts"], env=environment, stdout=subprocess.PIPE, text=True) as service:
        try:
            ready_line = service.stdout.readline()
            assert ready_line, "the C4 service ended before it listened, its error is above"
            yield f"http://127.0.0.1:{json.loads(ready_line)['port']}"
        finally:
            service.kill()


@pytest.fixture
def c4_service(c4_service_url, monkeypatch) -> None:
    monkeypatch.setenv("C4_SERVICE_URL", c4_service_url)


def test_architecture_edits_are_gated_by_the_model_and_user_scoped(client, c4_service):
    alice = headers("alice@example.test", str(uuid4()))
    slug = f"arch-{uuid4().hex[:8]}"
    client.post("/api/projects", json={"name": slug}, headers=alice)

    assert client.get(f"/api/architecture/{slug}", headers=alice).json()["model"]["tree"] == []
    system = {"ops": [{"op": "createSystem", "title": "Store"}]}
    created = client.post(f"/api/architecture/{slug}/ops", json=system, headers=alice)
    assert created.json()["created"] == ["store/store.c4"]
    assert f"graph/{slug}/store/store.c4" in client.get(f"/api/documents?slug={slug}", headers=alice).text

    ops = [
        {"op": "addElement", "parent": None, "kind": "system", "title": "Shop"},
        {"op": "addElement", "parent": None, "kind": "system", "title": "Bank"},
        {"op": "addRelation", "source": "shop", "target": "bank", "label": "pays"},
    ]
    edited = client.post(f"/api/architecture/{slug}/ops", json={"ops": ops, "file": "store/store.c4"}, headers=alice)
    assert edited.status_code == 200
    body = edited.json()
    assert body["created"][:2] == ["shop", "bank"]

    # Deleting bank takes the relation naming it along.
    deleted = client.post(
        f"/api/architecture/{slug}/ops",
        json={"ops": [{"op": "delete", "elements": ["bank"], "relations": []}], "file": "store/store.c4"},
        headers=alice,
    )
    assert deleted.status_code == 200
    assert deleted.json()["model"]["errors"] == []
    # Drawn top-level elements sit beside the system.
    assert {e["id"] for e in deleted.json()["model"]["elements"]} == {"store", "shop"}

    source = client.get("/api/fileviewer/text", params={"path": f"graph/{slug}/store/store.c4"}, headers=alice).json()["content"]
    assert "Shop" in source and "bank" not in source

    bob = headers("bob@example.test", str(uuid4()))
    assert client.get(f"/api/architecture/{slug}", headers=bob).status_code == 404
    # Nor can bob start a workspace under a slug that is not one of his projects.
    assert client.post(f"/api/architecture/{slug}/ops", json=system, headers=bob).status_code == 404


def test_systems_modules_and_views_form_one_architecture(client, c4_service):
    alice = headers("alice@example.test", str(uuid4()))
    slug = f"arch-{uuid4().hex[:8]}"
    client.post("/api/projects", json={"name": slug}, headers=alice)
    base = f"/api/architecture/{slug}"

    # Each request parses and lays out the whole workspace, so what belongs together goes in one.
    def apply(*ops: dict) -> dict:
        return client.post(f"{base}/ops", json={"ops": ops}, headers=alice).json()

    # A system is a folder with one C4 system element and its view; the first also declares the kinds.
    # A module extends its system from a file beside it, and shows in the system's view.
    created = apply(
        {"op": "createSystem", "title": "Backend"},
        {"op": "createSystem", "title": "Frontend"},
        {"op": "createModule", "system": "backend", "title": "API"},
    )
    assert created["created"] == ["backend/backend.c4", "frontend/frontend.c4", "backend/api.c4"]
    assert "system" in created["model"]["kinds"]
    assert {entry["path"]: entry["role"] for entry in created["model"]["tree"]} == {
        "backend/api.c4": "module",
        "backend/backend.c4": "system",
        "frontend/frontend.c4": "system",
    }

    # Drawn in frontend's view: the element joins frontend, the connection is stored once beside it.
    ops = [
        {"op": "addElement", "parent": None, "kind": "container", "title": "Web", "layout": {"view": "frontend", "x": 40, "y": 60}},
        {"op": "addRelation", "source": "frontend.web", "target": "backend.api", "label": "calls"},
    ]
    drawn = client.post(f"{base}/ops", json={"ops": ops, "file": "frontend/frontend.c4"}, headers=alice)
    assert drawn.status_code == 200
    views = {view["id"]: view for view in drawn.json()["model"]["views"]}
    assert views["frontend"]["manual"] and views["frontend"]["file"] == "frontend/frontend.c4"
    # backend's view shows the incoming connection, though no backend file mentions it.
    assert [edge["id"] for edge in views["backend"]["edges"]] == ["frontend->backend.api"]
    frontend = client.get("/api/fileviewer/text", params={"path": f"graph/{slug}/frontend/frontend.c4"}, headers=alice).json()
    assert "frontend.web -> backend.api 'calls'" in frontend["content"]

    # A saved view is its own file; adding a whole system writes element includes.
    checkout = apply(
        {"op": "createView", "title": "Checkout"},
        {"op": "includeInView", "view": "checkout", "elements": ["backend"], "descendants": True},
        {"op": "includeInView", "view": "checkout", "elements": ["frontend.web"]},
        {"op": "layout", "view": "checkout", "nodes": {"backend": {"x": 300, "y": 0}}, "edges": {}},
    )
    assert checkout["created"][0] == "views/checkout.c4"
    [view] = [view for view in checkout["model"]["views"] if view["id"] == "checkout"]
    assert {"backend", "frontend.web"} <= {node["id"] for node in view["nodes"]}
    assert next(node for node in view["nodes"] if node["id"] == "backend")["x"] == 300

    # Sources are listed by their path in the workspace; saved layouts are not documents.
    listed = {d["name"] for d in client.get(f"/api/documents?slug={slug}", headers=alice).json()["documents"]}
    assert listed == {"backend/backend.c4", "backend/api.c4", "frontend/frontend.c4", "views/checkout.c4"}

    # The first system declares the element kinds, so it stays while anything still uses them.
    backend = ["backend/backend.c4", "backend/api.c4"]
    refused = client.delete(f"{base}/source", params={"path": backend}, headers=alice)
    assert refused.status_code == 400
    assert refused.json()["detail"].startswith("Cannot delete backend/api.c4, backend/backend.c4: ")

    # Deleting a system takes the view entries naming it along.
    assert client.delete(f"{base}/source", params={"path": "frontend/frontend.c4"}, headers=alice).status_code == 200
    [view] = [view for view in client.get(base, headers=alice).json()["model"]["views"] if view["id"] == "checkout"]
    assert "frontend.web" not in {node["id"] for node in view["nodes"]}

    emptied = client.delete(f"{base}/source", params={"path": ["views/checkout.c4", *backend]}, headers=alice)
    assert emptied.status_code == 200 and emptied.json()["model"]["tree"] == []

    assert client.post(f"{base}/source", json={"path": "../escape.c4"}, headers=alice).status_code == 400


def test_saving_architecture_source_prunes_removed_elements_and_refuses_typos(client, c4_service):
    alice = headers("alice@example.test", str(uuid4()))
    slug = f"arch-{uuid4().hex[:8]}"
    client.post("/api/projects", json={"name": slug}, headers=alice)
    url = f"/api/architecture/{slug}/source"
    source = """specification {
  element system
}
model {
  shop = system 'Shop'
  bank = system 'Bank'
  mail = system 'Mail'
  shop -> bank 'pays'
  shop -> mail 'notifies'
}
"""
    assert client.post(url, json={"path": "shop.c4", "content": source}, headers=alice).status_code == 200

    def save(content: str):
        return client.put(url, json={"path": "shop.c4", "content": content}, headers=alice)

    def stored() -> str:
        return client.get("/api/fileviewer/text", params={"path": f"graph/{slug}/shop.c4"}, headers=alice).json()["content"]

    mistyped = source.replace("shop -> mail", "shop -> mial")
    refused = save(mistyped)
    assert refused.status_code == 400
    assert "shop.c4:9 refers to 'mial'" in refused.json()["detail"]
    assert stored() == source

    # The line is the typed one, also when the uses of a removed element above it would go.
    bank = "  bank = system 'Bank'\n"
    refused = save(mistyped.replace(bank, ""))
    assert "shop.c4:8 refers to 'mial'" in refused.json()["detail"]
    assert stored() == source

    assert save(source.replace(bank, "")).status_code == 200
    assert stored() == source.replace(bank, "").replace("  shop -> bank 'pays'\n", "")


def test_attachment_bytes_round_trip_through_the_asset_route(client):
    device = str(uuid4())
    alice = headers("alice@example.test", device)
    bob = headers("bob@example.test", str(uuid4()))

    uploaded = client.post(
        "/api/files/upload",
        params={"chat_id": "chat-1"},
        files={"file": ("note.txt", b"attachment bytes", "text/plain")},
        headers=alice,
    )
    assert uploaded.status_code == 200
    assert uploaded.json()["name"] == "note.txt"

    logical_path = "attachment/chat/chat-1/note.txt"
    served = client.get(f"/api/assets/{logical_path}", headers=alice)
    assert served.status_code == 200
    assert served.content == b"attachment bytes"
    assert client.get(f"/api/assets/{logical_path}", headers=bob).status_code == 404

    assert client.delete("/api/files/chat/chat-1/att/note.txt", headers=alice).status_code == 200
    assert client.get(f"/api/assets/{logical_path}", headers=alice).status_code == 404


def test_writes_append_a_replayable_change_log(client):
    device = str(uuid4())
    alice = headers("alice@example.test", device)
    slug = f"log-{uuid4().hex[:8]}"
    client.post("/api/projects", json={"name": slug}, headers=alice)
    for name in ("a.md", "b.md"):
        client.post("/api/documents/write", json={"slug": slug, "name": name, "content": name}, headers=alice)

    from lib.storage.postgres_pool import get_postgres_pool

    with get_postgres_pool().connection() as connection:
        rows = connection.execute(
            "SELECT seq, resource_kind, resource_key, device_id FROM changes ORDER BY seq"
        ).fetchall()

    keys = [row[2] for row in rows]
    assert f"project/{slug}/document/a.md" in keys
    assert f"project/{slug}/document/b.md" in keys
    assert {row[1] for row in rows} == {"document"}
    # Echo suppression needs the writing device on every row.
    assert {str(row[3]) for row in rows} == {device}
    # Sequences must be strictly increasing so a client can resume with ?since=<seq>.
    assert [row[0] for row in rows] == sorted(row[0] for row in rows)


def test_document_editors_read_the_stored_copy_not_the_filesystem(client, tmp_path, monkeypatch):
    """A canvas must read back through /api/fileviewer the way its editor reads it.

    The editors load with the file viewer and save with /api/documents/write, so the
    two paths have to agree. While the viewer read the filesystem it handed every
    editor the last on-disk write, and the autosave then persisted that stale copy
    over the current one.
    """
    import lib.content.document_library as lib_docs

    monkeypatch.setattr(lib_docs, "DOCUMENTS", tmp_path)

    alice = headers("alice@example.test", str(uuid4()))
    slug = f"canvas-{uuid4().hex[:8]}"
    assert client.post("/api/projects", json={"name": slug}, headers=alice).status_code == 200

    drawn = (
        '{"version":1,"viewport":{"scale":1,"centerX":0,"centerY":0},'
        '"frames":[],"strokes":[{"id":"s1"}],"texts":[],"attachments":[]}'
    )
    written = client.post(
        "/api/documents/write",
        json={"slug": slug, "name": "notes.canvas", "content": drawn},
        headers=alice,
    )
    assert written.status_code == 200
    key = written.json()["path"]

    # A stale copy on disk (what the migration left behind) must never be served:
    # reading it and autosaving it back is exactly how the newer strokes were lost.
    stale = tmp_path / key
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text('{"version":1,"strokes":[]}')

    read = client.get(f"/api/fileviewer/text?path={key}", headers=alice)
    assert read.status_code == 200
    assert read.json()["content"] == drawn

    # The absolute spelling resolves to the same stored copy.
    absolute = str(stale)
    assert client.get(f"/api/fileviewer/text?path={absolute}", headers=alice).json()["content"] == drawn

    # A second edit reads back as the second edit, never as the first or the file.
    redrawn = drawn.replace('"s1"', '"s2"')
    client.post("/api/documents/write", json={"slug": slug, "name": "notes.canvas", "content": redrawn}, headers=alice)
    assert client.get(f"/api/fileviewer/text?path={absolute}", headers=alice).json()["content"] == redrawn

    # Another user's key namespace is separate, so the same path is not theirs.
    bob = headers("bob@example.test", str(uuid4()))
    assert client.get(f"/api/fileviewer/text?path={key}", headers=bob).status_code in {403, 404}


def test_embedded_canvas_images_come_from_storage(client, tmp_path, monkeypatch):
    """Canvas frames point at absolute paths; /raw must serve the stored bytes.

    Nothing is written to disk here, so a filesystem read could only fail or serve
    an unrelated leftover.
    """
    import lib.content.document_library as lib_docs

    monkeypatch.setattr(lib_docs, "DOCUMENTS", tmp_path)

    alice = headers("alice@example.test", str(uuid4()))
    slug = f"frames-{uuid4().hex[:8]}"
    assert client.post("/api/projects", json={"name": slug}, headers=alice).status_code == 200

    pasted = b"\x89PNG\r\n\x1a\nstored-frame-bytes"
    uploaded = client.post(
        "/api/documents/write-binary",
        params={"slug": slug},
        files={"file": ("pasted-1.png", pasted, "image/png")},
        headers=alice,
    )
    assert uploaded.status_code == 200
    key = uploaded.json()["path"]

    absolute = str(tmp_path / key)
    assert not (tmp_path / key).exists(), "the test must not depend on a disk copy"

    served = client.get(f"/api/fileviewer/raw?path={absolute}", headers=alice)
    assert served.status_code == 200
    assert served.content == pasted
    assert client.get(f"/api/fileviewer/raw?path={key}", headers=alice).content == pasted


def test_pdf_annotations_follow_content_not_path(client, tmp_path):
    """Copies of a PDF share one annotation canvas, reopening keeps its ink, other bytes get their own."""
    alice = headers("alice@example.test", str(uuid4()), host=True)
    assert client.post("/api/fileroots/roots", json={"path": str(tmp_path)}, headers=alice).status_code == 200
    (tmp_path / "paper.pdf").write_bytes(b"%PDF-1.7 paper")
    (tmp_path / "moved").mkdir()
    (tmp_path / "moved" / "renamed.pdf").write_bytes(b"%PDF-1.7 paper")
    (tmp_path / "other.pdf").write_bytes(b"%PDF-1.7 other")

    def annotations(path) -> str:
        opened = client.post("/api/fileviewer/annotations", params={"path": str(path)}, headers=alice)
        assert opened.status_code == 200
        return opened.json()["key"]

    key = annotations(tmp_path / "paper.pdf")
    stroke = {"id": "s1", "page": 1, "points": [[1, 2, 0.5], [3, 4, 0.5]], "color": "#000000", "width": 2}
    mutation = {"mutationId": str(uuid4()), "kind": "upsert", "entity": "stroke", "id": "s1", "value": stroke}
    assert client.post(f"/api/canvases/{key}/mutations", json={"mutations": [mutation]}, headers=alice).status_code == 200

    assert annotations(tmp_path / "moved" / "renamed.pdf") == key
    assert client.get(f"/api/canvases/{key}", headers=alice).json()["document"]["strokes"] == [stroke]
    assert annotations(tmp_path / "other.pdf") != key


def _upload_project_pdf(client, alice, slug: str, content: bytes) -> str:
    """Upload *content* as ``paper.pdf`` into *slug*'s documents and return its key."""
    uploaded = client.post(
        "/api/documents/write-binary", params={"slug": slug}, files={"file": ("paper.pdf", content, "application/pdf")}, headers=alice
    )
    assert uploaded.status_code == 200
    return uploaded.json()["path"]


def _library_pdf(client, alice, tmp_path, monkeypatch, content: bytes) -> str:
    """Sync a mounted PDF into the asset library (``PDFs/paper.pdf``) and return that key.

    The mounted file and its copy in the Nextcloud mirror are deleted, so only the assets table can serve it.
    """
    import lib.content.attachment_materialize as attachment_materialize
    import lib.content.document_library as lib_docs

    mirror, mount = tmp_path / "mirror", tmp_path / "mount"
    mount.mkdir()
    monkeypatch.setattr(lib_docs, "DOCUMENTS", mirror)
    monkeypatch.setattr(attachment_materialize, "DOCUMENTS", mirror)
    monkeypatch.setattr(attachment_materialize.extract_queue, "enqueue", lambda pdf: None)
    slug = f"lib-{uuid4().hex[:8]}"
    assert client.post("/api/projects", json={"name": slug}, headers=alice).status_code == 200
    assert client.post("/api/fileroots/roots", json={"path": str(mount)}, headers=alice).status_code == 200
    (mount / "paper.pdf").write_bytes(content)
    added = client.post("/api/fileroots/add-to-project", json={"slug": slug, "paths": [str(mount / "paper.pdf")]}, headers=alice)
    assert added.status_code == 200
    (mount / "paper.pdf").unlink()
    (mirror / "PDFs" / "paper.pdf").unlink()
    return "PDFs/paper.pdf"


@pytest.mark.parametrize("store", ["documents", "assets"])
def test_stored_pdfs_revalidate_serve_ranges_and_hash_without_changing_keys(
    client, tmp_path, monkeypatch, documents_root, no_enqueue, store
):
    """Reopening an unchanged PDF answers 304, pdf.js gets the byte ranges it asks for, annotation keys stay the bytes' SHA-256."""
    alice = headers("alice@example.test", str(uuid4()), host=True)
    pdf = b"%PDF-1.7 " + bytes(range(256)) * 4
    if store == "documents":
        slug = f"pdf-{uuid4().hex[:8]}"
        assert client.post("/api/projects", json={"name": slug}, headers=alice).status_code == 200
        key = _upload_project_pdf(client, alice, slug, pdf)
    else:
        key = _library_pdf(client, alice, tmp_path, monkeypatch, pdf)

    def raw(**sent: str):
        return client.get("/api/fileviewer/raw", params={"path": key}, headers={**alice, **sent})

    full = raw()
    assert (full.status_code, full.content, full.headers["content-type"]) == (200, pdf, "application/pdf")
    assert full.headers["accept-ranges"] == "bytes" and full.headers["cache-control"] == "private, no-cache"
    etag = full.headers["etag"]

    reopened = raw(**{"If-None-Match": etag})
    assert (reopened.status_code, reopened.content, reopened.headers["etag"]) == (304, b"", etag)
    assert raw(**{"If-None-Match": '"stale"'}).status_code == 200

    head = raw(Range="bytes=2-5")
    assert (head.status_code, head.content, head.headers["content-range"]) == (206, pdf[2:6], f"bytes 2-5/{len(pdf)}")
    assert raw(Range="bytes=-3").content == pdf[-3:]
    assert raw(Range="bytes=1000-").content == pdf[1000:]
    assert raw(Range=f"bytes={len(pdf)}-").status_code == 416
    # Several ranges, or a range of an older version, get the whole current file.
    assert (raw(Range="bytes=0-1,4-5").status_code, raw(Range="bytes=0-1", **{"If-Range": '"stale"'}).status_code) == (200, 200)

    opened = client.post("/api/fileviewer/annotations", params={"path": key}, headers=alice)
    assert opened.json()["key"] == pdf_annotations(hashlib.sha256(pdf).hexdigest())

    if store == "documents":
        assert client.delete("/api/documents", params={"slug": slug, "path": key}, headers=alice).status_code == 200
        _upload_project_pdf(client, alice, slug, pdf + b"v2")
        changed = raw(**{"If-None-Match": etag})
        assert (changed.status_code, changed.content) == (200, pdf + b"v2")
        assert changed.headers["etag"] != etag


def test_an_uploaded_pdf_joins_the_library_and_queues_its_extraction(client, documents_root, no_enqueue):
    alice = headers("alice@example.test", str(uuid4()))
    slug = f"up-{uuid4().hex[:8]}"
    assert client.post("/api/projects", json={"name": slug}, headers=alice).status_code == 200

    _upload_project_pdf(client, alice, slug, b"%PDF-1.7 uploaded")

    assert no_enqueue == ["paper.pdf"]
    assert client.get("/api/fileviewer/raw", params={"path": "PDFs/paper.pdf"}, headers=alice).content == b"%PDF-1.7 uploaded"
    assert (documents_root / "PDFs" / "paper.pdf").read_bytes() == b"%PDF-1.7 uploaded"


def test_a_stored_project_file_moves_into_a_mounted_folder_for_every_project(client, tmp_path, documents_root, no_enqueue):
    alice = headers("alice@example.test", str(uuid4()), host=True)
    first, second, third = (f"mv-{uuid4().hex[:8]}" for _ in range(3))
    for slug in (first, second, third):
        assert client.post("/api/projects", json={"name": slug}, headers=alice).status_code == 200
    mount = tmp_path / "mount"
    (mount / "docs").mkdir(parents=True)
    assert client.post("/api/fileroots/roots", json={"path": str(mount)}, headers=alice).status_code == 200
    key = _upload_project_pdf(client, alice, first, b"%PDF-1.7 moved")
    assert client.post("/api/documents/add", params={"slug": second}, json={"path": key}, headers=alice).status_code == 200

    def move(folder):
        return client.post("/api/documents/move-to-folder", json={"path": key, "folder": str(folder)}, headers=alice)

    missing = move(mount / "missing")
    moved = move(mount / "docs")

    target = mount / "docs" / "paper.pdf"
    assert missing.status_code == 404
    assert (moved.status_code, moved.json()["path"]) == (200, str(target))
    assert target.read_bytes() == b"%PDF-1.7 moved"
    for slug in (first, second):
        listed = client.get("/api/documents", params={"slug": slug}, headers=alice).json()["documents"]
        assert [document["path"] for document in listed] == [str(target)]
    assert client.get("/api/fileviewer/raw", params={"path": key}, headers=alice).status_code == 404

    again = _upload_project_pdf(client, alice, third, b"%PDF-1.7 other")
    conflict = client.post("/api/documents/move-to-folder", json={"path": again, "folder": str(mount / "docs")}, headers=alice)
    assert conflict.status_code == 409
    assert target.read_bytes() == b"%PDF-1.7 moved"
