"""Tests for ``lib.content.extract_queue`` — the background MinerU extraction worker.

A waiting PDF holds no bytes: the worker reads the library copy when its turn
comes and spools its own temp file, no disk file needs to exist. A finished
parse is persisted into the requesting user's Postgres library cache; the
on-disk Nextcloud mirror is a write-only convenience copy, never read back.
"""

import asyncio
from pathlib import Path
import threading
import time

import pytest

from lib.content.attachments import AttachResult, attach_host_file, attach_library_pdf, sync_pdf
import lib.content.extract_queue as extract_queue
from lib.foundation.heavy_jobs import HeavyJobsEnvironmentError
from lib.storage.storage_namespace import library_markdown, library_pdf
from tests.support.database import asset_store_fixture, clean_database_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.documents import documents_root_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database", "documents_root")


def _queued_pdf(name: str) -> extract_queue.QueuedPdf:
    return extract_queue.QueuedPdf(name, "sha256", read=lambda: b"%PDF body", store=lambda *_: None)


async def test_worker_persists_a_finished_parse_into_postgres(tmp_path, asset_store, monkeypatch):
    """The worker spools its own temp file — no disk file needs to exist beforehand."""

    async def fake_parse_pdf(pdf_path: Path, output_dir: Path):
        assert pdf_path.read_bytes() == b"%PDF body"
        output_dir.mkdir(parents=True, exist_ok=True)
        images_dir = output_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        md_path = output_dir / f"{pdf_path.stem}.md"
        md_path.write_text("# extracted", encoding="utf-8")
        (images_dir / f"{pdf_path.stem}-1.png").write_bytes(b"\x89PNG")
        return md_path, images_dir

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", fake_parse_pdf)

    assert sync_pdf(asset_store, "report.pdf", b"%PDF body") is None
    await extract_queue.start()
    await extract_queue.stop()

    assert asset_store.read(library_markdown("report")).content == b"# extracted"
    assert [a.logical_path for a in asset_store.list("Mineru/images/report")] == ["Mineru/images/report/report-1.png"]


async def test_worker_survives_a_failed_parse(asset_store, monkeypatch):
    async def failing_parse_pdf(pdf_path: Path, output_dir: Path):
        raise RuntimeError("MinerU exploded")

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", failing_parse_pdf)

    sync_pdf(asset_store, "broken.pdf", b"%PDF body")
    await extract_queue.start()
    await extract_queue.stop()

    assert asset_store.list("Mineru") == []


async def test_a_waiting_pdf_replaced_or_deleted_in_the_library_is_not_parsed(asset_store, monkeypatch):
    parsed = []

    async def fake_parse_pdf(pdf_path: Path, output_dir: Path):
        parsed.append((pdf_path.name, pdf_path.read_bytes()))
        raise RuntimeError("stop here")

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", fake_parse_pdf)

    sync_pdf(asset_store, "replaced.pdf", b"%PDF old")
    sync_pdf(asset_store, "deleted.pdf", b"%PDF gone")
    sync_pdf(asset_store, "replaced.pdf", b"%PDF new")
    asset_store.delete(library_pdf("deleted.pdf"))
    await extract_queue.start()
    await extract_queue.stop()

    assert parsed == [("replaced.pdf", b"%PDF new")]


async def test_a_failed_pdf_is_reported_and_not_extracted_again_until_its_time_is_over(tmp_path, asset_store, monkeypatch):
    """Mounted and library PDFs alike; other bytes under the same name are extracted at once."""
    extracted: list[bytes] = []
    pdf = tmp_path / "damaged.pdf"

    async def failing_parse_pdf(pdf_path: Path, output_dir: Path):
        extracted.append(pdf_path.read_bytes())
        raise RuntimeError("MinerU exploded")

    async def attach_and_drain(content: bytes) -> bool:
        """Attach *content* and let the worker finish, answering whether the attach reported a failure."""
        pdf.write_bytes(content)
        attached = attach_host_file(asset_store, pdf)
        await extract_queue.start()
        await extract_queue.stop()
        return attached.extractionFailed

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", failing_parse_pdf)
    monkeypatch.setattr(extract_queue, "_queue", asyncio.Queue())  # an earlier test's idle worker bound the old one to its loop
    monkeypatch.setattr(extract_queue, "_failed_at", {})

    assert not await attach_and_drain(b"%PDF old")
    assert await attach_and_drain(b"%PDF old")
    assert attach_library_pdf(asset_store, "PDFs/damaged.pdf").extractionFailed
    assert extracted == [b"%PDF old"]

    assert not await attach_and_drain(b"%PDF new")
    assert extracted == [b"%PDF old", b"%PDF new"]

    monkeypatch.setattr(extract_queue, "FAILURE_MEMORY_SECONDS", 0)
    assert not await attach_and_drain(b"%PDF new")
    assert extracted == [b"%PDF old", b"%PDF new", b"%PDF new"]


async def test_a_pdf_that_lacked_the_environment_tells_how_to_install_it_until_it_is_there(tmp_path, asset_store, monkeypatch):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF")
    missing = HeavyJobsEnvironmentError("Run uv sync")

    async def parse_without_environment(*_: Path):
        raise missing

    async def attach_and_drain() -> AttachResult:
        attached = attach_host_file(asset_store, pdf)
        await extract_queue.start()
        await extract_queue.stop()
        return attached

    monkeypatch.setattr(extract_queue, "_queue", asyncio.Queue())  # an earlier test's idle worker bound the old one to its loop
    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", parse_without_environment)
    monkeypatch.setattr(extract_queue.heavy_jobs, "environment_error", lambda: missing)
    await attach_and_drain()
    attached = await attach_and_drain()
    assert (attached.extractionFailed, attached.extractionAdvice) == (True, "Run uv sync")

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", _write_parse)
    monkeypatch.setattr(extract_queue.heavy_jobs, "environment_error", lambda: None)
    assert not (await attach_and_drain()).extractionFailed
    assert (await attach_and_drain()).parsedMd == "# extracted"


async def test_enqueue_from_a_thread_wakes_the_idle_worker(monkeypatch):
    """Sync routes enqueue from threadpool threads; the idle worker must start without other loop activity."""
    parsed = threading.Event()

    async def fake_parse_pdf(pdf_path: Path, output_dir: Path):
        parsed.set()
        raise RuntimeError("stop here")

    def enqueue_and_wait() -> bool:
        time.sleep(0.1)  # the loop is asleep in select
        extract_queue.enqueue(_queued_pdf("thread.pdf"))
        return parsed.wait(timeout=2)

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", fake_parse_pdf)
    await extract_queue.start()
    await asyncio.sleep(0)  # the worker reaches its idle wait on the queue
    try:
        # The loop idles until the thread returns: only the enqueue itself can wake the worker.
        assert await asyncio.get_running_loop().run_in_executor(None, enqueue_and_wait)
    finally:
        await extract_queue.stop()


async def test_the_same_pdf_enqueued_from_two_threads_is_parsed_once(monkeypatch):
    enqueued = asyncio.Event()
    parses = []

    async def fake_parse_pdf(pdf_path: Path, output_dir: Path):
        await enqueued.wait()  # still extracting when the second enqueue arrives
        parses.append(pdf_path.name)
        raise RuntimeError("stop here")

    def enqueue() -> None:
        extract_queue.enqueue(_queued_pdf("twice.pdf"))

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", fake_parse_pdf)
    monkeypatch.setattr(extract_queue, "_queue", asyncio.Queue())  # an earlier test's idle worker bound the old one to its loop
    await extract_queue.start()
    try:
        await asyncio.gather(asyncio.to_thread(enqueue), asyncio.to_thread(enqueue))
        enqueued.set()
    finally:
        await extract_queue.stop()
    assert parses == ["twice.pdf"]


async def _write_parse(pdf_path: Path, output_dir: Path) -> tuple[Path, Path]:
    """A successful MinerU parse without images."""
    output_dir.mkdir()
    md_path = output_dir / f"{pdf_path.stem}.md"
    md_path.write_text("# extracted", encoding="utf-8")
    return md_path, output_dir / "images"


@pytest.mark.parametrize("first_problem", ["none", "pdf gone", "store fails"])
async def test_requests_before_and_during_a_parse_are_all_stored_after_one_parse(first_problem, monkeypatch):
    parses: list[bytes] = []
    stored: list[str] = []

    def request(requester: str, problem: str = "none") -> extract_queue.QueuedPdf:
        def store(stem: str, md_path: Path, images_dir: Path) -> None:
            if problem == "store fails":
                raise RuntimeError("database gone")
            if problem == "none":
                stored.append(f"{requester}: {md_path.read_text(encoding='utf-8')}")

        content = None if problem == "pdf gone" else b"%PDF body"
        return extract_queue.QueuedPdf("shared.pdf", "sha256", read=lambda: content, store=store)

    async def fake_parse_pdf(pdf_path: Path, output_dir: Path):
        parses.append(pdf_path.read_bytes())
        extract_queue.enqueue(request("during"))
        await asyncio.sleep(0)  # the loop admits the request while the parse still runs
        return await _write_parse(pdf_path, output_dir)

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", fake_parse_pdf)
    monkeypatch.setattr(extract_queue, "_queue", asyncio.Queue())  # an earlier test's idle worker bound the old one to its loop
    monkeypatch.setattr(extract_queue, "_failed_at", {})
    extract_queue.enqueue(request("first", first_problem))
    extract_queue.enqueue(request("before"))
    await extract_queue.start()
    await extract_queue.stop()

    assert parses == [b"%PDF body"]
    first_stored = ["first: # extracted"] if first_problem == "none" else []
    assert stored == [*first_stored, "before: # extracted", "during: # extracted"]


async def test_repeated_requests_of_one_library_write_its_markdown_once(asset_store, monkeypatch):
    published: list[str] = []
    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", _write_parse)
    monkeypatch.setattr(extract_queue, "_queue", asyncio.Queue())  # an earlier test's idle worker bound the old one to its loop

    sync_pdf(asset_store, "polled.pdf", b"%PDF body")
    sync_pdf(asset_store, "polled.pdf", b"%PDF body")
    sync_pdf(asset_store, "polled.pdf", b"%PDF body", published.append)
    await extract_queue.start()
    await extract_queue.stop()

    assert published == ["# extracted"]
    assert asset_store.read(library_markdown("polled")).version == 1
