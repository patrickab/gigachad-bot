"""Extracts PDFs to markdown in the background, one at a time on this machine and after a chat that waits for its own.

Between `start` and `stop` one queue per process takes PDFs. One that failed is not tried again for `FAILURE_MEMORY_SECONDS`.
"""

import asyncio
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
import logging
from pathlib import Path
import tempfile
import time
from typing import NamedTuple

from lib.content import mineru
from lib.foundation import heavy_jobs
from lib.foundation.file_lock import async_file_lock

log = logging.getLogger(__name__)

FAILURE_MEMORY_SECONDS = 600
SHUTDOWN_SECONDS = 5
_PARSE_LOCK = "mineru-extraction"
_QUEUE_TURN_LOCK = "mineru-queue-turn"
# Several times the interval at which a waiting chat tries `parse_lock`.
_CHAT_HEAD_START_SECONDS = 0.2


def parse_lock() -> AbstractAsyncContextManager[None]:
    """Lets one PDF be parsed at a time, across processes. Hold it from looking for a stored extraction until the parse is stored."""
    return async_file_lock(_PARSE_LOCK)


class PdfKey(NamedTuple):
    name: str
    sha256: str


@dataclass(frozen=True)
class QueuedPdf:
    """One request to extract a PDF. The callbacks run in a worker thread and must not hold its bytes: it may wait for hours.

    Attributes
    ----------
    read : Callable[[], bytes | None]
        None -> the PDF was replaced or deleted meanwhile
    publish_stored : Callable[[], bool]
        Answers the request with an extraction stored meanwhile, False when there is none.
    store : Callable[[str, Path, Path], None]
        Persists a finished parse: the PDF's stem, the markdown file and the images directory.
    """

    name: str
    sha256: str
    read: Callable[[], bytes | None]
    publish_stored: Callable[[], bool]
    store: Callable[[str, Path, Path], None]

    @property
    def key(self) -> PdfKey:
        return PdfKey(self.name, self.sha256)


@dataclass(frozen=True)
class ExtractionFailure:
    """*advice* tells the user what to do about it, None when the PDF itself could not be extracted."""

    advice: str | None = None


class ExtractionQueue:
    """Extracts the PDFs it is given on the event loop that creates it. Other threads may call `enqueue` and `current_failure`."""

    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._waiting: asyncio.Queue[PdfKey] = asyncio.Queue()
        # The requests of each PDF that waits or is extracted. One may join until the last is stored. Changed on the loop only.
        self._requests: dict[PdfKey, list[QueuedPdf]] = {}
        self._failed_at: dict[PdfKey, float] = {}
        self._lacked_environment: set[PdfKey] = set()
        self._worker = asyncio.create_task(self._work(), name="mineru-extract-worker")

    def enqueue(self, pdf: QueuedPdf) -> None:
        """Queue *pdf*, or join the same PDF when it already waits or is extracted. Skipped when it failed recently."""
        self._loop.call_soon_threadsafe(self._admit, pdf)

    def current_failure(self, key: PdfKey) -> ExtractionFailure | None:
        """Why the PDF has no extraction: it failed recently or still lacks its environment. Blocks: call it in a worker thread."""
        if self._is_failure_remembered(key):
            return ExtractionFailure()
        environment_error = heavy_jobs.environment_error() if key in self._lacked_environment else None
        return ExtractionFailure(advice=str(environment_error)) if environment_error else None

    async def drain(self) -> None:
        """Wait until every PDF queued so far is done."""
        await asyncio.sleep(0)  # admits what other threads queued before this call
        await self._waiting.join()

    async def close(self) -> None:
        """Finish the queued PDFs for up to `SHUTDOWN_SECONDS`, then stop."""
        try:
            async with asyncio.timeout(SHUTDOWN_SECONDS):
                await self.drain()
        except TimeoutError:
            log.info("Stopping with %d PDFs not extracted", len(self._requests))
        finally:
            self._worker.cancel()
        await asyncio.wait([self._worker])

    def _is_failure_remembered(self, key: PdfKey) -> bool:
        failed_at = self._failed_at.get(key)
        return failed_at is not None and time.monotonic() - failed_at < FAILURE_MEMORY_SECONDS

    def _remember_failure(self, key: PdfKey) -> None:
        for known in list(self._failed_at):
            if not self._is_failure_remembered(known):
                del self._failed_at[known]
        self._failed_at[key] = time.monotonic()

    def _admit(self, pdf: QueuedPdf) -> None:
        if pdf.key in self._requests:
            self._requests[pdf.key].append(pdf)
            return
        if self._is_failure_remembered(pdf.key):
            return
        self._requests[pdf.key] = [pdf]
        self._waiting.put_nowait(pdf.key)
        log.info("Queued for extraction: %s (queue depth: %d)", pdf.name, self._waiting.qsize())

    async def _work(self) -> None:
        while True:
            key = await self._waiting.get()
            try:
                # One queue at a time gets in line, and only after a pause: a waiting chat takes the freed parse lock first.
                async with async_file_lock(_QUEUE_TURN_LOCK):
                    await asyncio.sleep(_CHAT_HEAD_START_SECONDS)
                    async with parse_lock():
                        await self._extract(self._requests[key])
                self._lacked_environment.discard(key)
            except heavy_jobs.HeavyJobsEnvironmentError as error:
                log.warning("Background MinerU extraction of %s could not start: %s", key.name, error)
                self._lacked_environment.add(key)
            except Exception:
                log.exception("Background MinerU extraction failed for %s", key.name)
                self._lacked_environment.discard(key)
                self._remember_failure(key)
            finally:
                del self._requests[key]
                self._waiting.task_done()

    async def _extract(self, requests: list[QueuedPdf]) -> None:
        """Answer all *requests* of one PDF with a single parse, or none when it is already stored or gone for each."""
        name = requests[0].name
        with tempfile.TemporaryDirectory() as folder:
            pdf_path = Path(folder) / name
            parse: tuple[Path, Path] | None = None
            for request in requests:  # also visits requests appended while it runs
                if parse is None:
                    if await self._is_settled_by_stored(request):
                        continue
                    if not await asyncio.to_thread(_spool, request, pdf_path):
                        log.info("Skipping extraction of %s: replaced or deleted while it waited", name)
                        continue
                    log.info("Extracting %s via MinerU", name)
                    parse = await mineru.parse_pdf(pdf_path, Path(folder) / "mineru")
                    log.info("Extraction complete: %s", name)
                await self._store(request, *parse)

    async def _is_settled_by_stored(self, request: QueuedPdf) -> bool:
        """Whether *request* needs no parse: a stored extraction answered it, or answering failed, which is remembered."""
        try:
            return await asyncio.to_thread(request.publish_stored)
        except Exception:
            log.exception("Publishing the stored extraction of %s failed for one request", request.name)
            self._remember_failure(request.key)
            return True

    async def _store(self, request: QueuedPdf, md_path: Path, images_dir: Path) -> None:
        """Store the parse for *request*. A failure is remembered, so that the other requests are still stored."""
        try:
            await asyncio.to_thread(request.store, Path(request.name).stem, md_path, images_dir)
        except Exception:
            log.exception("Storing the extraction of %s failed for one request", request.name)
            self._remember_failure(request.key)


def _spool(pdf: QueuedPdf, path: Path) -> bool:
    """Write the PDF to *path*, False when it is gone."""
    content = pdf.read()
    if content is None:
        return False
    path.write_bytes(content)
    return True


_running: ExtractionQueue | None = None


async def start() -> ExtractionQueue:
    """Start the queue of this process, which `enqueue` and `current_failure` use until `stop`."""
    global _running
    _running = ExtractionQueue()
    return _running


async def stop() -> None:
    """Close this process's queue. Does nothing when none runs."""
    global _running
    if _running is None:
        return
    try:
        await _running.close()
    finally:
        _running = None


def enqueue(pdf: QueuedPdf) -> None:
    """`ExtractionQueue.enqueue` of this process's queue. Dropped while none runs, as at shutdown."""
    if _running is None:
        log.info("Not queued for extraction, no queue runs: %s", pdf.name)
        return
    _running.enqueue(pdf)


def current_failure(name: str, sha256: str) -> ExtractionFailure | None:
    """`ExtractionQueue.current_failure` of this process's queue, None while none runs."""
    return None if _running is None else _running.current_failure(PdfKey(name, sha256))
