"""Tests of chat uploads and asset routes over the stored assets and their Nextcloud mirror."""

import asyncio
import hashlib
import io
from pathlib import Path

from fastapi import HTTPException
import pytest
from starlette.datastructures import Headers, UploadFile

from backend.identity import get_request_identity
from backend.routes import assets as assets_route
from backend.routes import files
from lib.content import attachments
from lib.content.attachments import ChatUploads
from lib.content.references import References, Released
from lib.storage.postgres_data_store import PostgresDataStore
from tests.support.database import (  # noqa: F401
    asset_store_fixture,
    clean_database_fixture,
    database_url_fixture,
    make_asset_store,
    postgres_pool_fixture,
)
from tests.support.documents import documents_root_fixture  # noqa: F401
from tests.support.routes import request_identity, route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database", "documents_root")


def upload(content: bytes, filename: str, mime: str) -> UploadFile:
    return UploadFile(file=io.BytesIO(content), filename=filename, headers=Headers({"content-type": mime}))


def test_upload_stores_asset_at_database_native_path(asset_store):
    chat_id = "chat-1"

    result = files.upload_file(
        file=upload(b"id,name\n1,a\n", "table.csv", "text/csv"),
        chat_id=chat_id,
        slug=None,
        overwrite=False,
        assets=asset_store,
    )

    assert result.name == "table.csv"
    asset = asset_store.read(f"attachment/chat/{chat_id}/table.csv")
    assert (asset.kind, asset.mime, asset.content) == ("upload", "text/csv", b"id,name\n1,a\n")
    assert result.content == "id,name\n1,a\n"


def test_project_upload_lands_under_the_project_slug(asset_store):
    files.upload_file(
        file=upload(b"%PDF-1.7", "paper.pdf", "application/pdf"),
        chat_id="chat-2",
        slug="my-project",
        overwrite=False,
        assets=asset_store,
    )

    assert asset_store.read("attachment/project/my-project/chat/chat-2/paper.pdf").content == b"%PDF-1.7"


def test_duplicate_filename_is_deduped_not_overwritten(asset_store):
    for body in (b"first", b"second"):
        result = files.upload_file(
            file=upload(body, "notes.txt", "text/plain"),
            chat_id="chat-3",
            slug=None,
            overwrite=False,
            assets=asset_store,
        )

    assert result.name == "notes (1).txt"
    assert asset_store.read("attachment/chat/chat-3/notes.txt").content == b"first"
    assert asset_store.read("attachment/chat/chat-3/notes (1).txt").content == b"second"


def test_overwrite_reuses_the_same_logical_path(asset_store):
    for body in (b"first", b"second"):
        result = files.upload_file(
            file=upload(body, "notes.txt", "text/plain"),
            chat_id="chat-4",
            slug=None,
            overwrite=True,
            assets=asset_store,
        )

    assert result.name == "notes.txt"
    assert [asset.logical_path for asset in asset_store.list("attachment/chat/chat-4")] == [
        "attachment/chat/chat-4/notes.txt"
    ]


def references_of(asset_store) -> References:
    return References(PostgresDataStore(asset_store._scope), asset_store)


def test_delete_removes_only_the_named_upload(asset_store):
    asset_store.write("upload", "attachment/chat/chat-5/paper.pdf", b"%PDF-1.7")
    asset_store.write("upload", "attachment/chat/chat-5/keep.txt", b"keep")

    deleted = files.delete_single_file("chat-5", "paper.pdf", slug=None, assets=asset_store, references=references_of(asset_store))

    assert deleted == {"status": "ok"}
    assert [asset.logical_path for asset in asset_store.list("attachment/chat/chat-5")] == [
        "attachment/chat/chat-5/keep.txt"
    ]


def delete_csv(uploads: ChatUploads, asset_store) -> None:
    uploads.store("data.csv", b"a,b", "text/csv", overwrite=False)
    files.delete_single_file("chat-5", "data.csv", slug=None, assets=asset_store, references=references_of(asset_store))


def overwrite_pdf(uploads: ChatUploads, _asset_store) -> None:
    for content in (b"%PDF-1.7 old", b"%PDF-1.7 new"):
        uploads.store("paper.pdf", content, "application/pdf", overwrite=True)


def parse_pdf_upload(uploads: ChatUploads, _asset_store) -> None:
    uploads.store("paper.pdf", b"%PDF-1.7", "application/pdf", overwrite=False)
    assert asyncio.run(uploads.parse(["paper.pdf"]))[0].parsedMd == "text of the pdf"


@pytest.mark.parametrize(
    ("markdown_name", "change_sibling"),
    [("data.md", delete_csv), ("paper.md", overwrite_pdf), ("paper.md", parse_pdf_upload)],
)
def test_the_users_markdown_outlives_changes_to_an_upload_of_the_same_stem(
    asset_store, monkeypatch, markdown_name, change_sibling
):
    async def extract(pdf: Path, output_dir: Path) -> tuple[Path, Path]:
        images_dir = output_dir / "images"
        images_dir.mkdir(parents=True)
        markdown = output_dir / f"{pdf.stem}.md"
        markdown.write_text("text of the pdf", encoding="utf-8")
        return markdown, images_dir

    monkeypatch.setattr(attachments, "parse_pdf", extract)
    uploads = ChatUploads(asset_store, "chat-5")
    uploads.store(markdown_name, b"my notes", "text/markdown", overwrite=False)

    change_sibling(uploads, asset_store)

    assert asset_store.read(f"attachment/chat/chat-5/{markdown_name}").content == b"my notes"


def test_a_failed_extraction_is_reported(asset_store, monkeypatch):
    async def fail(*_: object) -> None:
        raise RuntimeError("MinerU failed")

    monkeypatch.setattr(attachments, "parse_pdf", fail)
    uploads = ChatUploads(asset_store, "chat-5")
    uploads.store("paper.pdf", b"%PDF-1.7", "application/pdf", overwrite=False)

    result = asyncio.run(uploads.parse(["paper.pdf"]))[0]

    assert (result.parsedMd, result.extractionFailed) == (None, True)


def test_delete_of_a_missing_attachment_is_404(asset_store):
    with pytest.raises(HTTPException) as raised:
        files.delete_single_file("chat-6", "ghost.txt", slug=None, assets=asset_store, references=references_of(asset_store))

    assert raised.value.status_code == 404


def test_releasing_a_deleted_chat_clears_only_that_chats_uploads(asset_store):
    asset_store.write("upload", "attachment/chat/chat-7/a.txt", b"a")
    asset_store.write("upload", "attachment/chat/chat-7/sub/b.txt", b"b")
    asset_store.write("upload", "attachment/chat/chat-70/c.txt", b"c")
    asset_store.write("upload", "attachment/project/proj/chat/chat-7/d.txt", b"d")

    references_of(asset_store).release(Released(chats=[("chat-7", None)]))

    assert [asset.logical_path for asset in asset_store.list()] == [
        "attachment/chat/chat-70/c.txt",
        "attachment/project/proj/chat/chat-7/d.txt",
    ]


def _get_asset(store, path: str):
    """GET *path* (already percent-encoded) from the asset route as the owner of *store*, without host access."""
    overrides = {assets_route.get_asset_store: store, get_request_identity: request_identity(False)}
    return route_client(assets_route.router, overrides=overrides).get(f"/api/assets/{path}")


def test_asset_route_serves_owner_bytes_and_hides_other_users(postgres_pool):
    alice, _ = make_asset_store(postgres_pool, "alice@example.test")
    bob, _ = make_asset_store(postgres_pool, "bob@example.test")
    content = b"\x89PNG\r\n\x1a\nbody"
    alice.write("upload", "attachment/chat/chat-8/photo.png", content, mime="image/png")

    response = _get_asset(alice, "attachment/chat/chat-8/photo.png")

    assert response.content == content
    assert response.headers["content-type"] == "image/png"
    assert response.headers["etag"] == f'"{hashlib.sha256(content).hexdigest()}"'

    for store, path in ((bob, "attachment/chat/chat-8/photo.png"), (alice, "attachment/chat/chat-8/gone.png")):
        assert _get_asset(store, path).status_code == 404


def test_asset_route_rejects_traversal(asset_store):
    # Percent-encoded, because the client resolves a plain `../..` before sending it.
    response = _get_asset(asset_store, "..%2F..%2Fetc%2Fpasswd")

    # The route's own detail: an unmatched route answers "Not Found".
    assert (response.status_code, response.json()) == (404, {"detail": "Asset not found"})


def test_pdf_chat_upload_mirrors_to_nextcloud_immediately(asset_store, documents_root):
    """A PDF must reach Nextcloud on upload, whether or not it is ever sent/parsed
    afterward — deferring the mirror to a successful ``/files/parse`` left an
    uploaded-but-unsent (or unparseable) PDF without any Nextcloud copy."""
    files.upload_file(
        file=upload(b"%PDF-1.7 body", "paper.pdf", "application/pdf"),
        chat_id="chat-9",
        slug=None,
        overwrite=False,
        assets=asset_store,
    )

    asset = asset_store.read("PDFs/paper.pdf")
    assert (asset.kind, asset.content) == ("pdf", b"%PDF-1.7 body")
    assert (documents_root / "PDFs" / "paper.pdf").read_bytes() == b"%PDF-1.7 body"
