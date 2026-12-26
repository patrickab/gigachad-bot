"""Background MinerU extraction queue.

Single worker processes PDFs one at a time so MinerU servers don't fight
for resources. A waiting PDF holds no bytes: ``attachment_materialize`` queues it
with the callbacks that read it from the requesting user's library when its turn
comes and persist its finished parse there. A request for a PDF that already waits or
is being extracted joins it: the PDF is parsed once, then stored for every request.

A failure is remembered for a while in this process: an open PDF is attached again
every few seconds, which would otherwise repeat a failing extraction without end.
A missing or outdated environment is no failure of the PDF: it is reported only as long
as it lasts, and every request tries again.
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
import logging
from pathlib import Path
import tempfile
import time

# Bound as a module so tests can replace ``mineru.parse_pdf``.
from lib.content import mineru
from lib.foundation import heavy_jobs

log = logging.getLogger(__name__)

# Reads the queued PDF, None when it was replaced or deleted meanwhile. Runs in a worker thread.
ReadPdf = Callable[[], bytes | None]
# Persists a finished parse, given the PDF stem, the markdown file and the images directory. Runs in a worker thread.
StoreParse = Callable[[str, Path, Path], None]

# Name and content hash of a PDF.
PdfKey = tuple[str, str]

FAILURE_MEMORY_SECONDS = 600


@dataclass(frozen=True)
class QueuedPdf:
    """One request to extract a PDF. The callbacks must not hold its bytes: it may wait for hours."""

    name: str
    sha256: str
    read: ReadPdf
    store: StoreParse

    @property
    def key(self) -> PdfKey:
        return self.name, self.sha256


_queue: asyncio.Queue[PdfKey | None] = asyncio.Queue()
_worker_task: asyncio.Task | None = None
# The worker's loop: sync routes enqueue from threadpool threads, and asyncio.Queue is not thread-safe.
_loop: asyncio.AbstractEventLoop | None = None
# The requests of each PDF queued or extracting. One may join until the last is stored. Loop only.
_pending: dict[PdfKey, list[QueuedPdf]] = {}
# When each PDF's extraction last failed, on the monotonic clock. Written on the loop only, read from any thread.
_failed_at: dict[PdfKey, float] = {}
# PDFs whose last extraction found no usable environment. Written on the loop only, read from any thread.
_lacked_environment: set[PdfKey] = set()


@dataclass(frozen=True)
class ExtractionFailure:
    """*advice* tells the user what to do about it, None when the PDF itself could not be extracted."""

    advice: str | None = None


def _is_failure_remembered(key: PdfKey) -> bool:
    failed_at = _failed_at.get(key)
    return failed_at is not None and time.monotonic() - failed_at < FAILURE_MEMORY_SECONDS


def _remember_failure(key: PdfKey) -> None:
    """Remember that the extraction of *key* failed just now, and forget the failures whose time is over."""
    for known in list(_failed_at):
        if not _is_failure_remembered(known):
            del _failed_at[known]
    _failed_at[key] = time.monotonic()


def current_failure(name: str, sha256: str) -> ExtractionFailure | None:
    """Why this content has no extraction: it failed within the last `FAILURE_MEMORY_SECONDS`, so that `enqueue` skips it,
    or the environment it lacked is still unusable. Blocks on that check: call it from a worker thread."""
    key = name, sha256
    if _is_failure_remembered(key):
        return ExtractionFailure()
    environment_error = heavy_jobs.environment_error() if key in _lacked_environment else None
    return ExtractionFailure(advice=str(environment_error)) if environment_error else None


async def _worker() -> None:
    while True:
        key = await _queue.get()
        if key is None:  # shutdown sentinel from stop()
            _queue.task_done()
            break
        try:
            await _extract(_pending[key])
            _lacked_environment.discard(key)
        except heavy_jobs.HeavyJobsEnvironmentError as error:
            log.warning("Background MinerU extraction of %s could not start: %s", key[0], error)
            _lacked_environment.add(key)
        except Exception:
            log.exception("Background MinerU extraction failed for %s", key[0])
            _lacked_environment.discard(key)
            _remember_failure(key)
        finally:
            del _pending[key]
            _queue.task_done()


async def _extract(requests: list[QueuedPdf]) -> None:
    """Parse the PDF all *requests* ask for once and store it for each, also for those that join meanwhile."""
    name = requests[0].name
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / name
        if not await _spool_first_available(requests, pdf_path):
            log.info("Skipping extraction of %s: replaced or deleted while it waited", name)
            return
        log.info("Extracting %s via MinerU", name)
        md_path, images_dir = await mineru.parse_pdf(pdf_path, Path(tmp) / "mineru")
        for request in requests:  # also visits requests appended while it runs
            try:
                await asyncio.to_thread(request.store, pdf_path.stem, md_path, images_dir)
            except Exception:
                log.exception("Storing the extraction of %s failed for one request", name)
                _remember_failure(request.key)
    log.info("Extraction complete: %s", name)


async def _spool_first_available(requests: list[QueuedPdf], path: Path) -> bool:
    """Write the PDF to *path* from the first request that still has it, False when it is gone for all."""
    for request in requests:  # also visits requests appended while it runs
        if await asyncio.to_thread(_spool, request, path):
            return True
    return False


def _spool(pdf: QueuedPdf, path: Path) -> bool:
    """Write the PDF to *path* for MinerU, False when it is gone."""
    content = pdf.read()
    if content is None:
        return False
    path.write_bytes(content)
    return True


def enqueue(pdf: QueuedPdf) -> None:
    """Queue a PDF for background extraction.

    Joins the extraction of the same name and content when one is queued or running, else skipped when that failed
    recently (`current_failure`).
    """
    if _loop is None:
        _admit(pdf)
    else:
        _loop.call_soon_threadsafe(_admit, pdf)


def _admit(pdf: QueuedPdf) -> None:
    if pdf.key in _pending:
        _pending[pdf.key].append(pdf)
        return
    if _is_failure_remembered(pdf.key):
        return
    _pending[pdf.key] = [pdf]
    _queue.put_nowait(pdf.key)
    log.info("Queued for extraction: %s (queue depth: %d)", pdf.name, _queue.qsize())


async def start() -> None:
    global _loop, _worker_task
    _loop = asyncio.get_running_loop()
    _worker_task = asyncio.create_task(_worker(), name="mineru-extract-worker")


async def stop() -> None:
    global _loop
    _loop = None
    # None is the sentinel that makes _worker exit after draining earlier items.
    _queue.put_nowait(None)
    if _worker_task:
        try:
            await asyncio.wait_for(_worker_task, timeout=5.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            _worker_task.cancel()
