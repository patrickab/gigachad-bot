"""Tests for ``lib.content.attachment_materialize`` — the shared attach/parse core.

A PDF's MinerU markdown is cached once per user in Postgres
(``Mineru/<stem>.md``), not on disk: ``materialize`` must read that row, and
only ever touch the filesystem to write a Nextcloud mirror (a convenience
copy, read back only to restore missing images).
"""

import hashlib
from threading import Thread

import pytest

from lib.content import extract_queue
from lib.content.attachment_materialize import (
    materialize,
    replace_library_pdf,
    store_library_output,
    store_library_pdf,
    sync_library_pdf,
)
from lib.storage.storage_namespace import library_markdown
from tests.support.database import (  # noqa: F401
    asset_store_fixture,
    clean_database_fixture,
    database_url_fixture,
    make_asset_store,
    postgres_pool_fixture,
)
from tests.support.documents import documents_root_fixture, no_enqueue_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database", "documents_root")

PDF_SHA256 = hashlib.sha256(b"%PDF-1.7 body").hexdigest()


def test_store_library_pdf_writes_the_asset_and_mirrors_it(asset_store, documents_root):
    asset = store_library_pdf(asset_store, "paper.pdf", b"%PDF-1.7 body")

    assert (asset.kind, asset.logical_path) == ("pdf", "PDFs/paper.pdf")
    assert asset_store.read("PDFs/paper.pdf").content == b"%PDF-1.7 body"
    assert (documents_root / "PDFs/paper.pdf").read_bytes() == b"%PDF-1.7 body"


def test_store_library_output_writes_markdown_and_matching_images(tmp_path, asset_store, documents_root):
    md_path = tmp_path / "paper.md"
    md_path.write_text("# extracted", encoding="utf-8")
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "paper-1.png").write_bytes(b"\x89PNG image one")
    (images_dir / "paper-2.png").write_bytes(b"\x89PNG image two")
    (images_dir / "other-1.png").write_bytes(b"\x89PNG unrelated stem")
    (images_dir / "paper-v2-1.png").write_bytes(b"\x89PNG stem sharing the prefix")

    store_library_output(asset_store, "paper", md_path, images_dir)

    assert asset_store.read(library_markdown("paper")).content == b"# extracted"
    image_paths = sorted(a.logical_path for a in asset_store.list("Mineru/images/paper"))
    assert image_paths == ["Mineru/images/paper/paper-1.png", "Mineru/images/paper/paper-2.png"]
    assert (documents_root / "Mineru/paper.md").read_text(encoding="utf-8") == "# extracted"
    assert (documents_root / "Mineru/images/paper/paper-1.png").read_bytes() == b"\x89PNG image one"


def test_materialize_cache_hit_returns_the_stored_markdown(asset_store, no_enqueue):
    asset_store.write("mineru_markdown", library_markdown("paper"), b"# cached", mime="text/markdown")

    result = materialize("paper.pdf", PDF_SHA256, asset_store)

    assert result == "# cached"
    assert no_enqueue == []


def test_materialize_cache_miss_enqueues_by_default(asset_store, no_enqueue):
    result = materialize("unseen.pdf", PDF_SHA256, asset_store)

    assert result is None
    assert no_enqueue == ["unseen.pdf"]


def test_materialize_cache_miss_skips_enqueue_when_disabled(asset_store, no_enqueue):
    """``enqueue_on_miss=False`` is the path ``files.parse_attachments`` uses to parse synchronously."""
    result = materialize("sync.pdf", PDF_SHA256, asset_store, enqueue_on_miss=False)

    assert result is None
    assert no_enqueue == []


def test_a_replacement_between_check_and_store_leaves_no_old_text(tmp_path, asset_store, monkeypatch):
    queued: list[extract_queue.QueuedPdf] = []
    monkeypatch.setattr(extract_queue, "enqueue", queued.append)
    store_library_pdf(asset_store, "paper.pdf", b"%PDF-1.7 body")
    materialize("paper.pdf", PDF_SHA256, asset_store)
    md_path = tmp_path / "paper.md"
    md_path.write_text("old text", encoding="utf-8")
    replacement = Thread(target=replace_library_pdf, args=(asset_store, "paper.pdf", b"%PDF new"))
    write = asset_store.write

    def write_as_the_replacement_arrives(kind: str, *args, **kwargs):
        if kind == "mineru_markdown":
            replacement.start()
            replacement.join(timeout=0.5)  # ends early unless the store keeps it out
        return write(kind, *args, **kwargs)

    monkeypatch.setattr(asset_store, "write", write_as_the_replacement_arrives)
    queued[0].store("paper", md_path, tmp_path / "images")
    replacement.join()

    assert asset_store.read("PDFs/paper.pdf").content == b"%PDF new"
    assert asset_store.stat(library_markdown("paper")) is None


def test_a_replaced_pdf_loses_the_nextcloud_copy_of_its_text_but_not_of_its_images(tmp_path, asset_store, documents_root):
    md_path = tmp_path / "paper.md"
    md_path.write_text("old text", encoding="utf-8")
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "paper-1.png").write_bytes(b"\x89PNG image")
    store_library_pdf(asset_store, "paper.pdf", b"%PDF-1.7 body")
    store_library_output(asset_store, "paper", md_path, tmp_path / "images")

    replace_library_pdf(asset_store, "paper.pdf", b"%PDF new")

    assert not (documents_root / "Mineru/paper.md").exists()
    assert (documents_root / "Mineru/images/paper/paper-1.png").exists()


def test_another_library_storing_the_same_pdf_keeps_the_nextcloud_copy_of_its_text(
    tmp_path, asset_store, postgres_pool, documents_root
):
    other_library, _ = make_asset_store(postgres_pool, "bob@example.test")
    md_path = tmp_path / "paper.md"
    md_path.write_text("shared text", encoding="utf-8")
    sync_library_pdf(asset_store, "paper.pdf", b"%PDF-1.7 body")
    store_library_output(asset_store, "paper", md_path, tmp_path / "images")

    sync_library_pdf(other_library, "paper.pdf", b"%PDF-1.7 body")

    assert (documents_root / "Mineru/paper.md").read_text(encoding="utf-8") == "shared text"


def test_materialize_strips_only_the_pdf_suffix(asset_store, no_enqueue):
    """A dotted name like ``paper.v1.pdf`` must not be truncated to ``paper`` under ``Path.stem`` semantics."""
    asset_store.write("mineru_markdown", library_markdown("paper.v1"), b"# v1", mime="text/markdown")

    assert materialize("paper.v1.pdf", PDF_SHA256, asset_store) == "# v1"
