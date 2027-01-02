import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from lib.content import attachments
from lib.content.attachments import AttachResult, ChatUploads, attach_host_file, attach_library_pdf, sync_pdf
import lib.content.extract_queue as extract_queue
from lib.foundation.heavy_jobs import HeavyJobsEnvironmentError
from lib.storage.storage_namespace import library_markdown, library_pdf
from tests.support.database import asset_store_fixture, clean_database_fixture, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.documents import documents_root_fixture  # noqa: F401
from tests.support.stores import MemoryAssetStore

pytestmark = pytest.mark.usefixtures("clean_database", "documents_root")


def _queued_pdf(name: str) -> extract_queue.QueuedPdf:
    return extract_queue.QueuedPdf(name, "sha256", read=lambda: b"%PDF body", publish_stored=lambda: False, store=lambda *_: None)


@asynccontextmanager
async def _running_queue() -> AsyncIterator[extract_queue.ExtractionQueue]:
    """This process's queue. The PDFs still queued at the end are extracted first."""
    queue = await extract_queue.start()
    try:
        yield queue
    finally:
        await extract_queue.stop()


async def _write_parse(pdf_path: Path, output_dir: Path) -> tuple[Path, Path]:
    """A successful MinerU parse without images."""
    output_dir.mkdir()
    md_path = output_dir / f"{pdf_path.stem}.md"
    md_path.write_text("# extracted", encoding="utf-8")
    return md_path, output_dir / "images"


async def test_worker_persists_a_finished_parse_into_postgres(tmp_path, asset_store, monkeypatch):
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

    async with _running_queue():
        assert sync_pdf(asset_store, "report.pdf", b"%PDF body") is None

    assert asset_store.read(library_markdown("report")).content == b"# extracted"
    assert [a.logical_path for a in asset_store.list("Mineru/images/report")] == ["Mineru/images/report/report-1.png"]


async def test_worker_survives_a_failed_parse(asset_store, monkeypatch):
    async def failing_parse_pdf(pdf_path: Path, output_dir: Path):
        raise RuntimeError("MinerU exploded")

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", failing_parse_pdf)

    async with _running_queue():
        sync_pdf(asset_store, "broken.pdf", b"%PDF body")

    assert asset_store.list("Mineru") == []


async def test_a_waiting_pdf_replaced_or_deleted_in_the_library_is_not_parsed(asset_store, monkeypatch):
    parsed = []

    async def fake_parse_pdf(pdf_path: Path, output_dir: Path):
        parsed.append((pdf_path.name, pdf_path.read_bytes()))
        raise RuntimeError("stop here")

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", fake_parse_pdf)

    async with _running_queue():
        sync_pdf(asset_store, "replaced.pdf", b"%PDF old")
        sync_pdf(asset_store, "deleted.pdf", b"%PDF gone")
        sync_pdf(asset_store, "replaced.pdf", b"%PDF new")
        asset_store.delete(library_pdf("deleted.pdf"))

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
        await queue.drain()
        return attached.extractionFailed

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", failing_parse_pdf)

    async with _running_queue() as queue:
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
        await queue.drain()
        return attached

    async with _running_queue() as queue:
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
    parsed = asyncio.Event()

    async def fake_parse_pdf(pdf_path: Path, output_dir: Path):
        parsed.set()
        raise RuntimeError("stop here")

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", fake_parse_pdf)
    # A sleeping loop misses a callback another thread adds without waking it. In debug mode the loop raises instead.
    asyncio.get_running_loop().set_debug(True)
    async with _running_queue():
        await asyncio.sleep(0)  # the worker reaches its idle wait on the queue
        await asyncio.to_thread(extract_queue.enqueue, _queued_pdf("thread.pdf"))
        async with asyncio.timeout(2):
            await parsed.wait()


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
    async with _running_queue():
        await asyncio.gather(asyncio.to_thread(enqueue), asyncio.to_thread(enqueue))
        enqueued.set()
    assert parses == ["twice.pdf"]


async def test_a_pdf_two_workers_get_is_parsed_once_and_stored_for_both(asset_store, monkeypatch):
    requests: list[extract_queue.QueuedPdf] = []
    parses: list[str] = []
    published: list[str] = []

    async def fake_parse_pdf(pdf_path: Path, output_dir: Path):
        parses.append(pdf_path.name)
        return await _write_parse(pdf_path, output_dir)

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", fake_parse_pdf)
    monkeypatch.setattr(extract_queue, "enqueue", requests.append)
    for worker in ("first", "second"):
        sync_pdf(asset_store, "shared.pdf", b"%PDF body", lambda markdown, worker=worker: published.append(f"{worker}: {markdown}"))

    queues = [extract_queue.ExtractionQueue() for _ in requests]
    for queue, request in zip(queues, requests, strict=True):
        queue.enqueue(request)
    await asyncio.gather(*(queue.close() for queue in queues))

    assert parses == ["shared.pdf"]
    assert sorted(published) == ["first: # extracted", "second: # extracted"]
    assert asset_store.read(library_markdown("shared")).version == 1


async def test_two_workers_parse_different_pdfs_one_after_the_other(monkeypatch):
    steps: list[str] = []

    async def fake_parse_pdf(pdf_path: Path, output_dir: Path):
        steps.append("start")
        await asyncio.sleep(0.2)  # long enough for the other worker to start as well, if nothing keeps it out
        steps.append("end")
        return await _write_parse(pdf_path, output_dir)

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", fake_parse_pdf)
    queues = [extract_queue.ExtractionQueue() for _ in range(2)]
    for queue, name in zip(queues, ("one.pdf", "two.pdf"), strict=True):
        queue.enqueue(_queued_pdf(name))
    await asyncio.gather(*(queue.close() for queue in queues))

    assert steps == ["start", "end", "start", "end"]


async def test_a_waiting_chat_is_parsed_next_and_alone_while_two_queues_are_full(monkeypatch):
    steps: list[str] = []
    is_parsing = asyncio.Event()

    async def fake_parse_pdf(pdf_path: Path, output_dir: Path):
        kind = "chat" if pdf_path.name == "chat.pdf" else "queue"
        steps.append(f"{kind} starts")
        is_parsing.set()
        await asyncio.sleep(0.3)  # long enough for the chat and the other queue to wait
        steps.append(f"{kind} ends")
        return await _write_parse(pdf_path, output_dir)

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", fake_parse_pdf)
    monkeypatch.setattr(attachments, "parse_pdf", fake_parse_pdf)
    uploads = ChatUploads(MemoryAssetStore(), "chat-1")
    uploads.store("chat.pdf", b"%PDF chat", "application/pdf", overwrite=False)
    queues = [extract_queue.ExtractionQueue() for _ in range(2)]
    for index, queue in enumerate(queues):
        queue.enqueue(_queued_pdf(f"{index}-first.pdf"))
        queue.enqueue(_queued_pdf(f"{index}-second.pdf"))

    await is_parsing.wait()
    await uploads.parse(["chat.pdf"])
    await asyncio.gather(*(queue.close() for queue in queues))

    assert steps == ["queue starts", "queue ends", "chat starts", "chat ends", *["queue starts", "queue ends"] * 3]


@pytest.mark.parametrize("first_problem", ["none", "pdf gone", "publish fails", "store fails"])
async def test_requests_before_and_during_a_parse_are_all_stored_after_one_parse(first_problem, monkeypatch):
    parses: list[bytes] = []
    stored: list[str] = []

    def request(requester: str, problem: str = "none") -> extract_queue.QueuedPdf:
        def store(stem: str, md_path: Path, images_dir: Path) -> None:
            if problem == "store fails":
                raise RuntimeError("database gone")
            if problem == "none":
                stored.append(f"{requester}: {md_path.read_text(encoding='utf-8')}")

        def publish_stored() -> bool:
            if problem == "publish fails":
                raise FileNotFoundError("project gone")
            return False

        content = None if problem == "pdf gone" else b"%PDF body"
        return extract_queue.QueuedPdf("shared.pdf", "sha256", read=lambda: content, publish_stored=publish_stored, store=store)

    async def fake_parse_pdf(pdf_path: Path, output_dir: Path):
        parses.append(pdf_path.read_bytes())
        extract_queue.enqueue(request("during"))
        await asyncio.sleep(0)  # the loop admits the request while the parse still runs
        return await _write_parse(pdf_path, output_dir)

    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", fake_parse_pdf)
    async with _running_queue():
        extract_queue.enqueue(request("first", first_problem))
        extract_queue.enqueue(request("before"))

    assert parses == [b"%PDF body"]
    first_stored = ["first: # extracted"] if first_problem == "none" else []
    assert stored == [*first_stored, "before: # extracted", "during: # extracted"]


async def test_repeated_requests_of_one_library_write_its_markdown_once(asset_store, monkeypatch):
    published: list[str] = []
    monkeypatch.setattr(extract_queue.mineru, "parse_pdf", _write_parse)

    async with _running_queue():
        sync_pdf(asset_store, "polled.pdf", b"%PDF body")
        sync_pdf(asset_store, "polled.pdf", b"%PDF body")
        sync_pdf(asset_store, "polled.pdf", b"%PDF body", published.append)

    assert published == ["# extracted"]
    assert asset_store.read(library_markdown("polled")).version == 1
