"""Files uploaded to a chat are named, parsed and replaced without collisions or stale extracted text."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
from multiprocessing.synchronize import Barrier
from pathlib import Path
from threading import Thread
import time
from uuid import UUID

from psycopg_pool import ConnectionPool
import pytest

from lib.content import attachments
from lib.content.attachments import ChatUploads
from lib.foundation.heavy_jobs import HeavyJobsEnvironmentError
from lib.storage.asset_store import AssetStore
from lib.storage.changes import UserScope
from lib.storage.storage_namespace import library_markdown
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.documents import documents_root_fixture  # noqa: F401
from tests.support.stores import MemoryAssetStore, write_as_the_replacement_arrives

pytestmark = pytest.mark.usefixtures("documents_root")


def test_uploaded_images_are_numbered_img_nn_whatever_their_name() -> None:
    uploads = ChatUploads(MemoryAssetStore(), "chat-1")

    names = [
        uploads.store(filename, b"px", mime, overwrite=False).name
        for filename, mime in (("image.png", "image/png"), ("image.png", "image/png"), ("photo.JPG", "image/jpeg"))
    ]

    assert names == ["img-01.png", "img-02.png", "img-03.jpg"]


def test_uploads_sent_together_each_get_a_name_of_their_own(monkeypatch) -> None:
    assets = MemoryAssetStore()
    write = assets.write

    def slow_write(*args, **kwargs):
        time.sleep(0.01)
        return write(*args, **kwargs)

    monkeypatch.setattr(assets, "write", slow_write)

    def upload(content: bytes) -> str:
        return ChatUploads(assets, "chat-1").store("photo.jpg", content, "image/jpeg", overwrite=False).name

    with ThreadPoolExecutor(3) as pool:
        names = sorted(pool.map(upload, (b"a", b"b", b"c")))

    assert names == ["img-01.jpg", "img-02.jpg", "img-03.jpg"]


def test_a_parse_without_the_heavy_jobs_environment_tells_how_to_install_it(monkeypatch) -> None:
    async def parse_pdf(*_: Path) -> None:
        raise HeavyJobsEnvironmentError("Run uv sync")

    monkeypatch.setattr(attachments, "parse_pdf", parse_pdf)
    uploads = ChatUploads(MemoryAssetStore(), "chat-1")
    uploads.store("paper.pdf", b"%PDF", "application/pdf", overwrite=False)

    [parsed] = asyncio.run(uploads.parse(["paper.pdf"]))

    assert (parsed.extractionFailed, parsed.extractionAdvice) == (True, "Run uv sync")


class SlowAssetStore(AssetStore):
    """Writes late, so that an upload running beside another lists the names before the other's is stored."""

    def write(self, *args, **kwargs):
        time.sleep(0.3)
        return super().write(*args, **kwargs)


def upload_in_worker(both_ready: Barrier, database_url: str, user_id: UUID, content: bytes) -> None:
    with ConnectionPool(database_url, min_size=1, max_size=1) as pool:
        uploads = ChatUploads(SlowAssetStore(UserScope(pool, user_id)), "chat-1")
        both_ready.wait()
        uploads.store("photo.jpg", content, "image/jpeg", overwrite=False)


def test_images_stored_by_two_processes_at_once_are_both_kept(postgres_pool, clean_database, database_url) -> None:
    user_id = create_user(postgres_pool)
    context = multiprocessing.get_context("spawn")
    both_ready = context.Barrier(2, timeout=60)
    workers = [
        context.Process(target=upload_in_worker, args=(both_ready, database_url, user_id, content)) for content in (b"a", b"b")
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    assert [worker.exitcode for worker in workers] == [0, 0]
    stored = AssetStore(UserScope(postgres_pool, user_id)).list()
    assert [Path(asset.logical_path).name for asset in stored] == ["img-01.jpg", "img-02.jpg"]


def test_overwritten_image_and_deduplicated_text_keep_their_names() -> None:
    uploads = ChatUploads(MemoryAssetStore(), "chat-1")

    assert uploads.store("plan.jpg", b"px", "image/jpeg", overwrite=True).name == "plan.jpg"
    assert [uploads.store("notes.txt", b"a", "text/plain", overwrite=False).name for _ in range(2)] == ["notes.txt", "notes (1).txt"]


def test_a_replaced_pdf_loses_the_text_of_the_old_one() -> None:
    assets = MemoryAssetStore()
    uploads = ChatUploads(assets, "chat-1")
    uploads.store("paper.pdf", b"old", "application/pdf", overwrite=False)
    assets.write("mineru_markdown", library_markdown("paper"), b"old text")
    assert asyncio.run(uploads.parse(["paper.pdf"]))[0].parsedMd == "old text"

    ChatUploads(assets, "chat-2").store("paper.pdf", b"old", "application/pdf", overwrite=False)
    assert assets.stat(library_markdown("paper")) is not None

    uploads.store("paper.pdf", b"new", "application/pdf", overwrite=True)
    assert not [asset for asset in assets.list() if asset.content == b"old text"]


def test_a_users_markdown_survives_uploading_a_pdf_of_the_same_stem() -> None:
    assets = MemoryAssetStore()
    uploads = ChatUploads(assets, "chat-1")
    uploads.store("paper.md", b"my notes", "text/markdown", overwrite=False)

    uploads.store("paper.pdf", b"pdf", "application/pdf", overwrite=False)

    assert [asset for asset in assets.list() if asset.content == b"my notes"]


def test_a_parse_never_leaves_its_text_to_another_pdf_of_the_same_name(monkeypatch) -> None:
    assets = MemoryAssetStore()
    old, new = ChatUploads(assets, "chat-1"), ChatUploads(assets, "chat-2")
    during_parse = [lambda: new.store("paper.pdf", b"NEW", "application/pdf", overwrite=False)]

    async def parse_pdf(pdf: Path, output_dir: Path) -> tuple[Path, Path]:
        while during_parse:
            during_parse.pop()()
        output_dir.mkdir(parents=True, exist_ok=True)
        markdown = output_dir / "paper.md"
        markdown.write_bytes(b"text of " + pdf.read_bytes())
        return markdown, output_dir / "images"

    monkeypatch.setattr(attachments, "parse_pdf", parse_pdf)
    old.store("paper.pdf", b"OLD", "application/pdf", overwrite=False)

    def text(uploads: ChatUploads) -> str | None:
        return asyncio.run(uploads.parse(["paper.pdf"]))[0].parsedMd

    # The second upload arrives while the first is parsed, then the first is sent again with the second's text cached.
    assert [text(old), text(new), text(old)] == ["text of OLD", "text of NEW", "text of OLD"]


def test_a_pdf_sent_from_two_chats_at_once_is_parsed_once(monkeypatch) -> None:
    assets = MemoryAssetStore()
    chats = [ChatUploads(assets, "chat-1"), ChatUploads(assets, "chat-2")]
    parses: list[str] = []

    async def parse_pdf(pdf: Path, output_dir: Path) -> tuple[Path, Path]:
        parses.append(pdf.name)
        await asyncio.sleep(0.2)  # long enough for the other chat to look for the stored text
        output_dir.mkdir()
        markdown = output_dir / "paper.md"
        markdown.write_text("text", encoding="utf-8")
        return markdown, output_dir / "images"

    async def send_from_both() -> list[str | None]:
        results = await asyncio.gather(*(chat.parse(["paper.pdf"]) for chat in chats))
        return [result.parsedMd for [result] in results]

    monkeypatch.setattr(attachments, "parse_pdf", parse_pdf)
    for chat in chats:
        chat.store("paper.pdf", b"%PDF", "application/pdf", overwrite=False)

    assert asyncio.run(send_from_both()) == ["text", "text"]
    assert parses == ["paper.pdf"]


def test_a_parse_ending_while_another_chat_replaces_the_pdf_leaves_no_old_text(monkeypatch) -> None:
    assets = MemoryAssetStore()
    old, new = ChatUploads(assets, "chat-1"), ChatUploads(assets, "chat-2")
    old.store("paper.pdf", b"old", "application/pdf", overwrite=False)
    replacement = Thread(target=new.store, args=("paper.pdf", b"new", "application/pdf"), kwargs={"overwrite": False})

    async def parse_pdf(_: Path, output_dir: Path) -> tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        markdown = output_dir / "paper.md"
        markdown.write_bytes(b"old text")
        return markdown, output_dir / "images"

    monkeypatch.setattr(attachments, "parse_pdf", parse_pdf)
    write_as_the_replacement_arrives(monkeypatch, assets, replacement)
    asyncio.run(old.parse(["paper.pdf"]))
    replacement.join()

    assert assets.read("PDFs/paper.pdf").content == b"new"
    assert assets.stat(library_markdown("paper")) is None


def test_a_failed_replacement_leaves_no_text_of_the_old_pdf(monkeypatch) -> None:
    assets = MemoryAssetStore()
    uploads = ChatUploads(assets, "chat-1")
    uploads.store("paper.pdf", b"old", "application/pdf", overwrite=False)
    assets.write("mineru_markdown", library_markdown("paper"), b"old text")
    asyncio.run(uploads.parse(["paper.pdf"]))

    def fail(*_: object) -> None:
        raise OSError("library unavailable")

    with monkeypatch.context() as broken:
        broken.setattr(attachments, "replace_library_pdf", fail)
        with pytest.raises(OSError, match="library unavailable"):
            uploads.store("paper.pdf", b"new", "application/pdf", overwrite=True)
    uploads.store("paper.pdf", b"new", "application/pdf", overwrite=True)

    assert not [asset for asset in assets.list() if asset.content == b"old text"]
