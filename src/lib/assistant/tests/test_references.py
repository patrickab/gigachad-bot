"""Deletes release derived data (library PDFs, annotation canvases, project files) once unused, and never MinerU output."""

import hashlib
import json
from urllib.parse import quote
from uuid import uuid4

import pytest

from lib.assistant.chat_cleanup import ChatCleanup
from lib.assistant.sandbox_files import SandboxFiles
from lib.content.canvas_store import CanvasMutation, CanvasMutationStore
from lib.content.chat_store import ChatStore
from lib.content.document_service import DocumentScope
from lib.content.project_store import ProjectStore
from lib.content.references import References, Released, annotation_canvas
from lib.storage.asset_store import AssetStore
from lib.storage.json_docs import JsonDocs
from lib.storage.postgres_data_store import PostgresDataStore
from lib.storage.storage_namespace import pdf_annotations, sandbox_asset, sandbox_run
from tests.support.database import (  # noqa: F401
    CountingScope,
    clean_database_fixture,
    data_store_fixture,
    database_url_fixture,
    postgres_pool_fixture,
)

PDF = b"%PDF-1.7 paper"
EMPTY_CANVAS = {"version": 1, "frames": [], "strokes": [], "attachments": [], "texts": []}


class SandboxStub:
    """Records the chats whose sandbox state was deleted."""

    def __init__(self) -> None:
        self.deleted: list[str] = []

    async def delete_chat_state(self, *, chat_id: str) -> None:
        self.deleted.append(chat_id)


class World:
    """One user's stores, wired the way request dependencies wire them."""

    def __init__(self, docs: PostgresDataStore) -> None:
        self.docs = docs
        self.assets = AssetStore(docs._scope)
        self.chats = ChatStore(data_store=docs)
        self.projects = ProjectStore(self.chats, rename=lambda *_: None)
        self.references = References(docs, self.assets)
        self.sandbox = SandboxStub()
        self.cleanup = ChatCleanup(self.references, self.sandbox)

    def library_pdf(self, name: str, content: bytes = PDF) -> str:
        """A library PDF with its MinerU markdown, one image and an annotation canvas, returning the annotation key."""
        stem = name.removesuffix(".pdf")
        self.assets.write("pdf", f"PDFs/{name}", content)
        self.assets.write("mineru_markdown", f"Mineru/{stem}.md", b"# parsed")
        self.assets.write("mineru_image", f"Mineru/images/{stem}/{stem}_0.png", b"png")
        return self.annotation(content)

    def annotation(self, content: bytes) -> str:
        key = pdf_annotations(hashlib.sha256(content).hexdigest())
        self.docs.write_bytes(key, b"")
        return key

    def chat(self, filename: str, chat_id: str, attachments: list[dict]) -> None:
        message = {"role": "user", "content": "q", "attachments": attachments}
        self.chats.save(filename, {"messages": [message], "chat_id": chat_id})

    def canvas(self, key: str, attachments: list[dict] | None = None, frames: list[dict] | None = None) -> str:
        self.docs.write_bytes(key, json.dumps({**EMPTY_CANVAS, "attachments": attachments or [], "frames": frames or []}).encode())
        return key

    def has(self, key: str) -> bool:
        return bool(self.assets.list(key)) or self.docs.is_file(key)

    def library_left(self, name: str) -> bool:
        return self.has(f"PDFs/{name}")

    def mineru_kept(self, name: str) -> bool:
        stem = name.removesuffix(".pdf")
        return self.has(f"Mineru/{stem}.md") and self.has(f"Mineru/images/{stem}/{stem}_0.png")


def uploaded(chat_id: str, name: str, *, slug: str | None = None, mime: str = "text/plain") -> dict:
    """An uploaded attachment as a stored message holds it: an absolute URL of the server and project of upload time."""
    place = f"project/{slug}/chat" if slug else "chat"
    url = f"http://old-host:8001/api/assets/attachment/{place}/{chat_id}/{quote(name)}"
    return {"name": name, "mime": mime, "url": url, "active": True}


def pdf_attachment(name: str) -> dict:
    return {"name": name, "mime": "application/pdf", "url": "", "active": True}


@pytest.fixture
def world(data_store: PostgresDataStore) -> World:
    return World(data_store)


async def test_chat_delete_removes_its_uploads_and_unused_library_data(world: World) -> None:
    annotation = world.library_pdf("paper.pdf")
    world.assets.write("upload", "attachment/chat/c1/paper.pdf", PDF, mime="application/pdf")
    world.assets.write("upload", "attachment/chat/c1/paper.md", b"# parsed", mime="text/markdown")
    world.chat("one.json", "c1", [pdf_attachment("paper.pdf")])

    await world.cleanup.after(lambda released: world.chats.delete("one.json", released=released))

    assert world.assets.list("attachment") == []
    assert not world.library_left("paper.pdf") and world.mineru_kept("paper.pdf")
    assert not world.has(annotation)
    assert world.sandbox.deleted == ["c1"]


async def test_chat_delete_keeps_library_data_another_chat_references(world: World) -> None:
    annotation = world.library_pdf("paper.pdf")
    world.assets.write("upload", "attachment/chat/c1/paper.pdf", PDF, mime="application/pdf")
    world.chat("one.json", "c1", [pdf_attachment("paper.pdf")])
    world.chat("two.json", "c2", [{**pdf_attachment("paper.pdf"), "vaultPath": "PDFs/paper.pdf"}])

    await world.cleanup.after(lambda released: world.chats.delete("one.json", released=released))

    assert world.assets.list("attachment") == []
    assert world.library_left("paper.pdf")
    assert world.has(annotation)


async def test_chat_delete_keeps_the_annotations_of_a_pdf_stored_under_notes(world: World) -> None:
    annotation = world.library_pdf("paper.pdf")
    world.docs.write_bytes("note/reading/Paper.PDF", PDF)
    world.docs.write_bytes("note/reading/paper.md", b"# not a PDF")
    world.chat("one.json", "c1", [pdf_attachment("paper.pdf")])

    await world.cleanup.after(lambda released: world.chats.delete("one.json", released=released))

    assert not world.library_left("paper.pdf")
    assert world.has(annotation)


async def test_cascade_delete_releases_every_branch(world: World) -> None:
    world.library_pdf("paper.pdf")
    world.chat("root.json", "root", [])
    child = world.chats.branch("root.json", 0)
    world.assets.write("upload", f"attachment/chat/{child['chat_id']}/paper.pdf", PDF, mime="application/pdf")
    world.chat(child["child_file"], child["chat_id"], [pdf_attachment("paper.pdf")])

    await world.cleanup.after(lambda released: world.chats.cascade_delete("root.json", released=released))

    assert world.assets.list("attachment") == []
    assert not world.library_left("paper.pdf") and world.mineru_kept("paper.pdf")
    assert sorted(world.sandbox.deleted) == sorted(["root", child["chat_id"]])


async def test_uploads_of_a_merged_branch_stay_until_the_last_chat_showing_them_is_deleted(world: World) -> None:
    world.chat("root.json", "root", [])
    branch = world.chats.branch("root.json", 0)
    branch_id = branch["chat_id"]
    shown = [f"attachment/chat/{branch_id}/{name}" for name in ("my notes.txt", "scan.pdf")]
    for key in (*shown, f"attachment/chat/{branch_id}/unused.txt"):
        world.assets.write("upload", key, b"content")
    question = {"role": "user", "content": "look", "attachments": [
        uploaded(branch_id, "my notes.txt"), uploaded(branch_id, "scan.pdf", mime="application/pdf"),
    ]}
    first_pair = world.chats.load(branch["child_file"])["messages"]
    world.chats.save(branch["child_file"], {"messages": [*first_pair, question]})

    await world.cleanup.after(lambda released: world.chats.merge(branch["child_file"], released=released))

    assert sorted(asset.logical_path for asset in world.assets.list("attachment")) == sorted(shown)
    assert world.references.orphan_uploads() == []

    await world.cleanup.after(lambda released: world.chats.delete("root.json", released=released))

    assert world.assets.list("attachment") == []


@pytest.mark.parametrize("holder", ["branch", "chat of a renamed project", "chat with an attachment without a URL", "unreadable chat"])
async def test_an_upload_stays_while_another_chat_may_show_it(world: World, holder: str) -> None:
    key = "attachment/project/new/chat/c1/a.txt"
    world.assets.write("upload", key, b"a")
    if holder == "unreadable chat":
        world.docs.write_bytes("chat/two.json", b"{cut off")
    else:
        attachment = {
            "branch": uploaded("c1", "a.txt", slug="new"),
            "chat of a renamed project": uploaded("c1", "a.txt", slug="old"),
            "chat with an attachment without a URL": {"name": "a.txt", "mime": "text/plain", "url": ""},
        }[holder]
        world.chat("two.json", "c2", [attachment])

    world.references.release(Released(owned={key}))
    world.references.release(Released(chats=[("c1", "new")]))
    assert world.has(key)

    world.docs.delete("chat/two.json")
    world.references.release(Released(chats=[("c1", "new")]))
    assert not world.has(key)


@pytest.fixture
def sandbox(world: World) -> SandboxFiles:
    """The real sandbox files on the world's stores, cleaning up its deleted chats."""
    files = SandboxFiles(world.docs, world.assets)
    world.cleanup = ChatCleanup(world.references, files)
    return files


def workspace_agent_answer(world: World, chat_id: str) -> tuple[dict, str]:
    """An older chat's answer showing an output of the retired workspace agent, and the output's asset key.

    The run's record also names a workspace snapshot, which no message shows.
    """
    keys = {}
    for name, content in (("plot", b"a plot"), ("workspace", b"a workspace")):
        keys[name] = sandbox_asset(hashlib.sha256(content).hexdigest())
        world.assets.write("sandbox", keys[name], content)
    outputs = [
        {"title": name, "mime_bundle": {"image/png": {"sha256": key.rsplit("/", 1)[1], "asset_path": key}}}
        for name, key in keys.items()
    ]
    JsonDocs(world.docs).write(sandbox_run(chat_id, "t1", "workspace_agent"), {"result": {"outputs": outputs}})
    shown = {"status": "completed", "outputs": [output for output in outputs if output["title"] == "plot"]}
    call = {"id": "t1", "name": "workspace_agent", "status": "done", "sandbox": shown}
    return {"role": "assistant", "content": "a", "toolCalls": [call]}, keys["plot"]


async def test_a_plot_of_a_merged_branch_stays_until_the_last_chat_showing_it_is_deleted(
    world: World, sandbox: SandboxFiles
) -> None:
    world.chat("root.json", "root", [])
    branch = world.chats.branch("root.json", 0)
    answer, plot = workspace_agent_answer(world, branch["chat_id"])
    question = world.chats.load(branch["child_file"])["messages"][0]
    world.chats.save(branch["child_file"], {"messages": [question, answer]})

    await world.cleanup.after(lambda released: world.chats.merge(branch["child_file"], released=released))

    # The workspace snapshot, which no message shows, went with the branch.
    assert [asset.logical_path for asset in world.assets.list("sandbox")] == [plot]

    await world.cleanup.after(lambda released: world.chats.delete("root.json", released=released))

    assert world.assets.list("sandbox") == []


@pytest.mark.parametrize("stored_before_the_field", [False, True])
async def test_a_plot_of_a_deleted_parent_stays_while_its_branch_shows_it(
    world: World, sandbox: SandboxFiles, stored_before_the_field: bool
) -> None:
    answer, plot = workspace_agent_answer(world, "root")
    world.chats.save("root.json", {"messages": [{"role": "user", "content": "q"}, answer], "chat_id": "root"})
    world.chats.branch("root.json", 0)
    if stored_before_the_field:
        with world.docs._scope.connection() as connection:
            connection.execute("UPDATE documents SET meta = meta - 'sandbox_assets' WHERE key LIKE 'chat/%'")

    await world.cleanup.after(lambda released: world.chats.delete("root.json", released=released))

    assert [asset.logical_path for asset in world.assets.list("sandbox")] == [plot]


async def test_a_plot_stays_while_an_unreadable_chat_may_show_it(world: World, sandbox: SandboxFiles) -> None:
    answer, plot = workspace_agent_answer(world, "root")
    world.chats.save("root.json", {"messages": [{"role": "user", "content": "q"}, answer], "chat_id": "root"})
    world.docs.write_bytes("chat/broken.json", b"{cut off")

    await world.cleanup.after(lambda released: world.chats.delete("root.json", released=released))

    assert world.has(plot)


def test_a_removed_attachment_goes_though_its_own_chat_is_not_saved_without_it_yet(world: World) -> None:
    key = "attachment/chat/c1/a.txt"
    world.assets.write("upload", key, b"a")
    world.chat("one.json", "c1", [uploaded("c1", "a.txt")])

    world.references.release(Released(owned={key}))

    assert not world.has(key)


async def test_an_upload_shown_by_a_chat_stored_before_uploads_were_recorded_stays(world: World) -> None:
    shown, unused = "attachment/chat/c1/a.txt", "attachment/chat/c1/b.txt"
    for key in (shown, unused):
        world.assets.write("upload", key, b"a")
    world.chat("one.json", "c1", [uploaded("c1", "a.txt")])
    world.chat("two.json", "c2", [uploaded("c1", "a.txt")])
    with world.docs._scope.connection() as connection:
        connection.execute("UPDATE documents SET meta = meta - 'uploads' WHERE key LIKE 'chat/%'")

    await world.cleanup.after(lambda released: world.chats.delete("one.json", released=released))

    assert world.has(shown) and not world.has(unused)


async def test_a_failed_delete_releases_nothing(world: World) -> None:
    world.library_pdf("paper.pdf")
    world.assets.write("upload", "attachment/chat/c1/paper.pdf", PDF, mime="application/pdf")
    world.chat("one.json", "c1", [pdf_attachment("paper.pdf")])

    def fail(released: Released) -> None:
        released.chat("c1", None, ["PDFs/paper.pdf"])
        raise RuntimeError("store failed")

    with pytest.raises(RuntimeError):
        await world.cleanup.after(fail)

    assert world.has("attachment/chat/c1/paper.pdf")
    assert world.library_left("paper.pdf")
    assert world.sandbox.deleted == []


async def test_project_delete_removes_its_documents_canvases_and_what_only_they_used(world: World) -> None:
    slug = world.projects.create_project("Thesis")["slug"]
    other = world.projects.create_project("Other")["slug"]
    world.library_pdf("paper.pdf")
    project_pdf = f"project/{slug}/document/scan.pdf"
    world.docs.write_bytes(project_pdf, b"%PDF scan")
    scan_annotation = world.annotation(b"%PDF scan")
    pasted = f"project/{slug}/document/pasted-1.png"
    world.docs.write_bytes(pasted, b"png")
    board = world.canvas(f"project/{slug}/document/board.canvas", [{"id": "a", "kind": "pdf", "path": "PDFs/paper.pdf"}],
                         [{"id": "f", "kind": "image", "path": pasted}])
    shared = f"project/{slug}/document/shared.md"
    world.docs.write_bytes(shared, b"shared")
    for key in (project_pdf, board, shared):
        world.projects.add_file(slug, key)
    world.projects.add_file(other, shared)
    world.assets.write("upload", f"attachment/project/{slug}/chat/c1/a.txt", b"a")
    world.chat(f"{slug}/tab.json", "c1", [])

    await world.cleanup.after(lambda released: world.projects.delete_project(slug, released=released))

    assert not any(world.has(key) for key in (project_pdf, scan_annotation, pasted, board))
    assert not world.library_left("paper.pdf") and world.mineru_kept("paper.pdf")
    assert world.has(shared)
    assert world.assets.list("attachment") == []
    assert world.sandbox.deleted == ["c1"]


async def test_project_delete_keeps_a_library_pdf_a_notes_canvas_shows(world: World) -> None:
    slug = world.projects.create_project("Thesis")["slug"]
    annotation = world.library_pdf("paper.pdf")
    world.projects.add_file(slug, "PDFs/paper.pdf")
    world.canvas("note/board.canvas", [{"id": "a", "kind": "pdf", "path": "PDFs/paper.pdf"}])

    await world.cleanup.after(lambda released: world.projects.delete_project(slug, released=released))

    assert world.library_left("paper.pdf")
    assert world.has(annotation)


def test_removing_a_canvas_drops_its_mutation_log_and_the_documents_only_it_showed(world: World) -> None:
    slug = world.projects.create_project("Thesis")["slug"]
    pasted = f"project/{slug}/document/pasted-1.png"
    world.docs.write_bytes(pasted, b"png")
    board = world.canvas(f"project/{slug}/document/board.canvas")
    world.projects.add_file(slug, board)
    frame = {"kind": "image", "x": 0, "y": 0, "width": 10, "path": pasted}
    CanvasMutationStore(world.docs._scope).apply(board, [CanvasMutation(uuid4(), "upsert", "frame", "f", frame)])
    with world.docs._scope.connection() as connection:
        connection.execute("INSERT INTO share_links (secret_hash, user_id, document_key) VALUES (%s, %s, %s)",
                           (b"secret", world.docs._scope.user_id, board))

    scope = DocumentScope(slug)
    scope.unlink(world.projects, board)
    world.references.release(scope.removal(board))

    assert not world.has(board) and not world.has(pasted)
    with world.docs._scope.connection() as connection:
        assert connection.execute("SELECT count(*) FROM canvas_mutations").fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM share_links").fetchone()[0] == 0


def test_removing_a_note_deletes_it_with_its_unused_derived_data(world: World) -> None:
    world.library_pdf("paper.pdf")
    note = world.canvas("note/board.canvas", [{"id": "a", "kind": "pdf", "path": "PDFs/paper.pdf"}])

    world.references.release(DocumentScope("").removal(note))

    assert not world.has(note)
    assert not world.library_left("paper.pdf") and world.mineru_kept("paper.pdf")


async def test_a_referenced_host_pdf_keeps_its_annotations_and_is_never_touched(world: World, tmp_path) -> None:
    host = tmp_path / "paper.pdf"
    host.write_bytes(PDF)
    slug = world.projects.create_project("Thesis")["slug"]
    world.projects.add_file(slug, str(host))
    annotation = world.library_pdf("paper.pdf")
    world.chat("one.json", "c1", [{**pdf_attachment("paper.pdf"), "vaultPath": str(host)}])

    await world.cleanup.after(lambda released: world.chats.delete("one.json", released=released))

    assert world.has(annotation)
    assert world.library_left("paper.pdf")

    scope = DocumentScope(slug)
    scope.unlink(world.projects, str(host))
    world.references.release(scope.removal(str(host)))

    assert not world.has(annotation)
    assert not world.library_left("paper.pdf") and world.mineru_kept("paper.pdf")
    assert host.read_bytes() == PDF


def test_removing_one_upload_releases_its_library_copy_unless_still_attached(world: World) -> None:
    world.library_pdf("paper.pdf")
    world.assets.write("upload", "attachment/chat/c1/paper.pdf", PDF, mime="application/pdf")
    world.assets.write("upload", "attachment/chat/c2/paper.pdf", PDF, mime="application/pdf")

    world.references.release(Released(owned={"attachment/chat/c1/paper.pdf"}))
    assert world.library_left("paper.pdf")

    world.references.release(Released(owned={"attachment/chat/c2/paper.pdf"}))
    assert not world.library_left("paper.pdf") and world.mineru_kept("paper.pdf")


def test_dry_run_lists_existing_orphans_and_deletes_nothing(world: World) -> None:
    orphan_annotation = world.library_pdf("orphan.pdf", b"%PDF orphan")
    kept_annotation = world.library_pdf("kept.pdf")
    world.chat("one.json", "c1", [pdf_attachment("kept.pdf")])
    world.assets.write("upload", "attachment/chat/gone/a.txt", b"a")

    orphans = world.references.orphans()

    assert orphans == sorted(["PDFs/orphan.pdf", orphan_annotation])
    assert kept_annotation not in orphans
    assert [asset.logical_path for asset in world.references.orphan_uploads()] == ["attachment/chat/gone/a.txt"]
    assert world.references.size("PDFs/orphan.pdf") == len(b"%PDF orphan")
    assert world.library_left("orphan.pdf") and world.mineru_kept("orphan.pdf") and world.has(orphan_annotation)


def test_dry_run_lists_sandbox_state_of_unstored_chats(world: World) -> None:
    world.chat("one.json", "c1", [])
    for chat_id in ("c1", "c2"):
        workspace_agent_answer(world, chat_id)

    assert world.references.orphan_sandbox_chats() == ["c2"]


def test_mineru_output_is_never_deleted_even_when_nothing_references_its_pdf(world: World) -> None:
    world.library_pdf("paper.pdf")
    world.assets.write("upload", "attachment/chat/c1/paper.pdf", PDF, mime="application/pdf")

    assert not any(key.startswith("Mineru/") for key in world.references.orphans())
    gone = world.references.release(Released(owned={"attachment/chat/c1/paper.pdf"}, refs={"Mineru/paper.md"}))

    assert "PDFs/paper.pdf" in gone and not any(key.startswith("Mineru/") for key in gone)
    assert world.mineru_kept("paper.pdf")


@pytest.mark.parametrize("change", ["deleted", "rewritten"])
def test_an_annotation_opened_from_the_file_tree_lives_while_a_recorded_host_file_keeps_its_bytes(
    world: World, tmp_path, change: str
) -> None:
    first, second = tmp_path / "paper.pdf", tmp_path / "copy.pdf"
    first.write_bytes(PDF)
    second.write_bytes(PDF)
    sha256 = hashlib.sha256(PDF).hexdigest()
    annotation = annotation_canvas(world.docs, sha256, str(first))
    stroke = {"page": 1, "points": [[1, 2, 0.5]], "color": "#000000", "width": 2}
    CanvasMutationStore(world.docs._scope).apply(annotation, [CanvasMutation(uuid4(), "upsert", "stroke", "s1", stroke)])
    assert annotation_canvas(world.docs, sha256, str(second)) == annotation
    world.assets.write("upload", "attachment/chat/c1/paper.pdf", PDF, mime="application/pdf")

    world.references.release(Released(owned={"attachment/chat/c1/paper.pdf"}))
    assert world.has(annotation) and annotation not in world.references.orphans()

    def change_host(host) -> None:
        if change == "deleted":
            host.unlink()
        else:
            host.write_bytes(PDF + b" edited")

    change_host(first)
    world.references.release(Released(refs={annotation}))
    assert world.has(annotation)

    change_host(second)
    assert world.references.orphans() == [annotation]
    world.references.release(Released(refs={annotation}))
    assert not world.has(annotation)


def test_an_unchanged_host_file_is_hashed_once_across_instances(world: World, tmp_path, monkeypatch) -> None:
    host = tmp_path / "paper.pdf"
    host.write_bytes(PDF)
    annotation = annotation_canvas(world.docs, hashlib.sha256(PDF).hexdigest(), str(host))
    hashed: list[str] = []
    file_digest = hashlib.file_digest

    def counting_file_digest(file, digest: str):
        hashed.append(file.name)
        return file_digest(file, digest)

    monkeypatch.setattr(hashlib, "file_digest", counting_file_digest)

    for _ in range(2):
        References(world.docs, world.assets).release(Released(refs={annotation}))
    assert hashed == [str(host)] and world.has(annotation)

    host.write_bytes(PDF + b" edited")
    References(world.docs, world.assets).release(Released(refs={annotation}))
    assert hashed == [str(host)] * 2 and not world.has(annotation)


def test_chat_meta_lists_attachment_references(world: World) -> None:
    world.chat("one.json", "c1", [pdf_attachment("paper.pdf"), {"name": "n.md", "mime": "text/markdown", "vaultPath": "/x/n.md"}])

    meta = world.chats.tree_metas()["chat/one.json"]

    assert meta["refs"] == ["/x/n.md", "PDFs/paper.pdf"]


async def test_chat_meta_stored_before_refs_existed_is_derived_again(world: World) -> None:
    world.library_pdf("paper.pdf")
    world.chat("one.json", "c1", [])
    world.chat("two.json", "c2", [pdf_attachment("paper.pdf")])
    with world.docs._scope.connection() as connection:
        connection.execute("UPDATE documents SET meta = meta - 'refs' WHERE key LIKE 'chat/%'")

    await world.cleanup.after(lambda released: world.chats.delete("one.json", released=released))
    world.references.release(Released(refs={"PDFs/paper.pdf"}))

    assert world.library_left("paper.pdf")
    assert world.chats.tree_metas()["chat/two.json"]["refs"] == ["PDFs/paper.pdf"]


def test_a_release_over_three_rounds_reads_the_holders_once(world: World) -> None:
    paper_annotation = world.library_pdf("paper.pdf")
    world.library_pdf("kept.pdf", b"%PDF kept")
    scan = "project/p/document/scan.pdf"
    world.docs.write_bytes(scan, b"%PDF scan")
    scan_annotation = world.annotation(b"%PDF scan")
    board = world.canvas("project/p/document/board.canvas", [{"id": "a", "kind": "pdf", "path": "PDFs/paper.pdf"}],
                         [{"id": "f", "kind": "pdf", "path": scan}])
    world.canvas("note/board.canvas", [{"id": "a", "kind": "pdf", "path": "PDFs/kept.pdf"}])
    scope = CountingScope(world.docs._scope.pool, world.docs._scope.user_id)

    gone = References(PostgresDataStore(scope), AssetStore(scope)).release(Released(refs={board}))

    assert gone == sorted([board, "PDFs/paper.pdf", scan, paper_annotation, scan_annotation])
    assert world.library_left("kept.pdf") and world.has(pdf_annotations(hashlib.sha256(b"%PDF kept").hexdigest()))
    assert scope.counts["statements"] <= 47  # 59 while every round read the holders again
