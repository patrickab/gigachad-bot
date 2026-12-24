"""Background MinerU extraction queue.

Single worker processes PDFs one at a time so MinerU servers don't fight
<<<<<<< 65ffc1aed29da5bd1271b4e29bc34334663a4475
for resources. A waiting PDF holds no bytes: ``attachment_materialize`` queues it
with the callbacks that read it from the requesting user's library when its turn
comes and persist its finished parse there.
=======
for resources. Each queued PDF carries the callback that persists its finished
parse (``attachment_materialize`` stores it in the requesting user's library).

A failure is remembered for a while in this process: an open PDF is attached again
every few seconds, which would otherwise repeat a failing extraction without end.
>>>>>>> 267fd9c632b336ea53a44c387076e7206b998f4b
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
import logging
from pathlib import Path
import tempfile
import time

# Bound as a module so tests can replace ``mineru.parse_pdf``.
from lib import mineru

log = logging.getLogger(__name__)

# Reads the queued PDF, None when it was replaced or deleted meanwhile. Runs in a worker thread.
ReadPdf = Callable[[], bytes | None]
# Persists a finished parse, given the PDF stem, the markdown file and the images directory. Runs in a worker thread.
StoreParse = Callable[[str, Path, Path], None]

<<<<<<< 65ffc1aed29da5bd1271b4e29bc34334663a4475

@dataclass(frozen=True)
class QueuedPdf:
    """A PDF to extract. The callbacks must not hold its bytes: it may wait for hours."""

    name: str
    sha256: str
    read: ReadPdf
    store: StoreParse

    @property
    def key(self) -> tuple[str, str]:
        return self.name, self.sha256


_queue: asyncio.Queue[QueuedPdf | None] = asyncio.Queue()
=======
# Name and content hash of a PDF.
PdfKey = tuple[str, str]

FAILURE_MEMORY_SECONDS = 600

_queue: asyncio.Queue[tuple[PdfKey, bytes, StoreParse] | None] = asyncio.Queue()
>>>>>>> 267fd9c632b336ea53a44c387076e7206b998f4b
_worker_task: asyncio.Task | None = None
# The worker's loop: sync routes enqueue from threadpool threads, and asyncio.Queue is not thread-safe.
_loop: asyncio.AbstractEventLoop | None = None
# PDFs queued or extracting: live references re-attach the same PDF on every send. Loop only.
_pending: set[PdfKey] = set()
# When each PDF's extraction last failed, on the monotonic clock. Written on the loop only, read from any thread.
_failed_at: dict[PdfKey, float] = {}


<<<<<<< 65ffc1aed29da5bd1271b4e29bc34334663a4475
=======
def _pdf_key(name: str, content: bytes) -> PdfKey:
    return name, hashlib.sha256(content).hexdigest()


def _is_failure_remembered(key: PdfKey) -> bool:
    failed_at = _failed_at.get(key)
    return failed_at is not None and time.monotonic() - failed_at < FAILURE_MEMORY_SECONDS


def _remember_failure(key: PdfKey) -> None:
    """Remember that the extraction of *key* failed just now, and forget the failures whose time is over."""
    for known in list(_failed_at):
        if not _is_failure_remembered(known):
            del _failed_at[known]
    _failed_at[key] = time.monotonic()


def has_failed(name: str, content: bytes) -> bool:
    """Whether extracting these bytes failed within the last `FAILURE_MEMORY_SECONDS`, so that `enqueue` skips them."""
    return _is_failure_remembered(_pdf_key(name, content))


>>>>>>> 267fd9c632b336ea53a44c387076e7206b998f4b
async def _worker() -> None:
    while True:
        pdf = await _queue.get()
        if pdf is None:  # shutdown sentinel from stop()
            _queue.task_done()
            break
<<<<<<< 65ffc1aed29da5bd1271b4e29bc34334663a4475
=======
        key, content, store = item
        name, _ = key
>>>>>>> 267fd9c632b336ea53a44c387076e7206b998f4b
        try:
            await _extract(pdf)
        except Exception:
<<<<<<< 65ffc1aed29da5bd1271b4e29bc34334663a4475
            log.exception("Background MinerU extraction failed for %s", pdf.name)
        finally:
            _pending.discard(pdf.key)
            _queue.task_done()


async def _extract(pdf: QueuedPdf) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / pdf.name
        if not await asyncio.to_thread(_spool, pdf, pdf_path):
            log.info("Skipping extraction of %s: replaced or deleted while it waited", pdf.name)
            return
        log.info("Extracting %s via MinerU", pdf.name)
        md_path, images_dir = await mineru.parse_pdf(pdf_path, Path(tmp) / "mineru")
        await asyncio.to_thread(pdf.store, pdf_path.stem, md_path, images_dir)
    log.info("Extraction complete: %s", pdf.name)


def _spool(pdf: QueuedPdf, path: Path) -> bool:
    """Write the PDF to *path* for MinerU, False when it is gone."""
    content = pdf.read()
    if content is None:
        return False
    path.write_bytes(content)
    return True


def enqueue(pdf: QueuedPdf) -> None:
    """Queue a PDF for background extraction, unless the same name and content is already queued or extracting."""
    if _loop is None:
        _admit(pdf)
    else:
        _loop.call_soon_threadsafe(_admit, pdf)


def _admit(pdf: QueuedPdf) -> None:
    if pdf.key in _pending:
        return
    _pending.add(pdf.key)
    _queue.put_nowait(pdf)
    log.info("Queued for extraction: %s (queue depth: %d)", pdf.name, _queue.qsize())
=======
            log.exception("Background MinerU extraction failed for %s", name)
            _remember_failure(key)
        finally:
            _pending.discard(key)
            _queue.task_done()


def enqueue(name: str, content: bytes, store: StoreParse) -> None:
    """Queue a PDF for background extraction. *store* persists the parse.

    - Skipped while these bytes are queued or extracting, or when they failed recently (`has_failed`)
    - Hashes *content* on the calling thread, so call it off the event loop
    """
    key = _pdf_key(name, content)
    if _loop is None:
        _admit(key, content, store)
    else:
        _loop.call_soon_threadsafe(_admit, key, content, store)


def _admit(key: PdfKey, content: bytes, store: StoreParse) -> None:
    if key in _pending or _is_failure_remembered(key):
        return
    _pending.add(key)
    _queue.put_nowait((key, content, store))
    log.info("Queued for extraction: %s (queue depth: %d)", key[0], _queue.qsize())
>>>>>>> 267fd9c632b336ea53a44c387076e7206b998f4b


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
