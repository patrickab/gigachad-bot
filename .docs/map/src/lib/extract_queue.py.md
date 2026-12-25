# `src/lib/extract_queue.py`

Background queue that extracts the text and images of PDFs with MinerU, one at a time.

MinerU is the PDF parser; this queue parses one PDF at a time per backend process, so that its parses do not compete for resources, while a chat's parse of its uploads and the queues of other backend workers can run MinerU beside it. Callers queue a PDF by name and content hash, with callbacks that read it from the right user's library when its turn comes and store the finished parse there, and return at once. A request for a PDF already waiting or being extracted joins that extraction. A failed PDF is remembered for ten minutes, because an open PDF is attached again every few seconds and would otherwise repeat a failing extraction without end.

Consumes:
- The MinerU parser, which answers a markdown file and an images folder
- A read callback per request, which answers nothing when the PDF was replaced or deleted while it waited
- A store callback per request, run in a worker thread while the temporary output still exists

Provides:
- Queueing from any thread; the same PDF already queued or extracting is parsed once and stored for every request
- Whether a PDF's extraction failed recently, which also keeps it from being queued
- Start and stop for the backend's lifetime

Invariants:
- From start until stop begins, the queue, the pending requests and writes to the failure memory are touched only on the worker's event loop, since asyncio queues are not thread-safe; before and after that a request queues from its own thread
- No await may stand between the end of the loop that stores the requests and the removal of the PDF from the pending ones: a request joining there would be lost
- A failure is remembered before the PDF leaves the pending requests, so no request in between can queue it again
- The callbacks must not hold the PDF's bytes: it may wait for hours
- The store callback must copy what it keeps: the output folder is deleted once all requests are stored

State:
- Queue, pending requests and failure memory live in this process only: queued PDFs are lost when it ends, and each backend worker tries a failing PDF once itself

Facts:
- Requests are not compared, so an open PDF attached every few seconds adds one each time: the store callback must be cheap when repeated
- The loops over the requests rely on a Python list iteration also visiting items appended while it runs
- Failures and joining go by name and content hash, across users: changed bytes are tried at once
- A store that fails does not keep the other requests from theirs, but the PDF counts as failed for all until its time is over; a read that raises fails the extraction for all requests
- The PDF is read through the first request that still has it; one gone for every request is skipped and not remembered as a failure
- A failed extraction is not retried by the queue itself; the next request after the remembered time tries again
- Stopping waits 5 seconds for the queue to drain, then cancels
- The MinerU module is imported whole so tests can replace its parse function

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/mineru.py`](mineru.py.md)

## Imported by

- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/attachment_materialize.py`](attachment_materialize.py.md)
- [`src/lib/attachments.py`](attachments.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FAILURE_MEMORY_SECONDS`](#interface-FAILURE_MEMORY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/extract_queue.py:33` |
| [`PdfKey`](#interface-PdfKey) | constant | ×0 | ×0 |  | `src/lib/extract_queue.py:31` |
| [`QueuedPdf`](#interface-QueuedPdf) | class | ×0 | ×0 | A PDF to extract. The callbacks must not hold its bytes: it may wait for hours. | `src/lib/extract_queue.py:37-47` |
| [`ReadPdf`](#interface-ReadPdf) | constant | ×0 | ×0 |  | `src/lib/extract_queue.py:26` |
| [`StoreParse`](#interface-StoreParse) | constant | ×0 | ×0 |  | `src/lib/extract_queue.py:28` |
| [`enqueue`](#interface-enqueue) | function | ×0 | ×0 | Queue a PDF for background extraction. | `src/lib/extract_queue.py:115-123` |
| [`has_failed`](#interface-has_failed) | function | ×0 | ×0 | Whether extracting this content failed within the last `FAILURE_MEMORY_SECONDS`, so that `enqueue` skips it. | `src/lib/extract_queue.py:73-75` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/extract_queue.py:23` |
| [`start`](#interface-start) | function | ×0 | ×0 |  | `src/lib/extract_queue.py:134-137` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/extract_queue.py:140-149` |

<a id="interface-FAILURE_MEMORY_SECONDS"></a>

**`FAILURE_MEMORY_SECONDS`** · `src/lib/extract_queue.py:33` · constant · ×0 files · ×0 uses

```python
FAILURE_MEMORY_SECONDS
```

<a id="interface-PdfKey"></a>

**`PdfKey`** · `src/lib/extract_queue.py:31` · constant · ×0 files · ×0 uses

```python
PdfKey
```

<a id="interface-QueuedPdf"></a>

**`QueuedPdf`** · `src/lib/extract_queue.py:37-47` · class · ×0 files · ×0 uses

```python
class QueuedPdf
```

A PDF to extract. The callbacks must not hold its bytes: it may wait for hours.

<a id="interface-ReadPdf"></a>

**`ReadPdf`** · `src/lib/extract_queue.py:26` · constant · ×0 files · ×0 uses

```python
ReadPdf
```

<a id="interface-StoreParse"></a>

**`StoreParse`** · `src/lib/extract_queue.py:28` · constant · ×0 files · ×0 uses

```python
StoreParse
```

<a id="interface-enqueue"></a>

**`enqueue`** · `src/lib/extract_queue.py:115-123` · function · ×0 files · ×0 uses

```python
def enqueue(pdf: QueuedPdf) -> None
```

Queue a PDF for background extraction.

Skipped while the same name and content is queued or extracting, or when it failed recently (`has_failed`).

<a id="interface-has_failed"></a>

**`has_failed`** · `src/lib/extract_queue.py:73-75` · function · ×0 files · ×0 uses

```python
def has_failed(name: str, sha256: str) -> bool
```

Whether extracting this content failed within the last `FAILURE_MEMORY_SECONDS`, so that `enqueue` skips it.

<a id="interface-log"></a>

**`log`** · `src/lib/extract_queue.py:23` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/extract_queue.py:134-137` · function · ×0 files · ×0 uses

```python
async def start() -> None
```

<a id="interface-stop"></a>

**`stop`** · `src/lib/extract_queue.py:140-149` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```
