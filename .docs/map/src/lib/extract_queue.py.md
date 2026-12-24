# `src/lib/extract_queue.py`

Background queue that extracts the text and images of PDFs with MinerU, one at a time.

MinerU is the PDF parser; parsing one PDF at a time keeps its servers from competing for resources. Callers queue a PDF by name and content hash, with callbacks that read it from the right user's library when its turn comes and store the finished parse there, and return at once. A failed PDF is remembered for ten minutes, because an open PDF is attached again every few seconds and would otherwise repeat a failing extraction without end.

Consumes:
- The MinerU parser, which answers a markdown file and an images folder
- A read callback per PDF, which answers nothing when the PDF was replaced or deleted while it waited
- A store callback per PDF, run in a worker thread while the temporary output still exists

Provides:
- Queueing from any thread; the same PDF already queued or extracting is not queued twice
- Whether a PDF's extraction failed recently, which also keeps it from being queued
- Start and stop for the backend's lifetime

Invariants:
- The queue, the pending set and writes to the failure memory happen only on the worker's event loop once it runs, since asyncio queues are not thread-safe
- A failure is remembered before the PDF leaves the pending set, so no request in between can queue it again
- The callbacks must not hold the PDF's bytes: it may wait for hours
- The store callback must copy what it keeps: the output folder is deleted when it returns

State:
- Queue, pending set and failure memory live in this process only: queued PDFs are lost when it ends, and each backend worker tries a failing PDF once itself

Facts:
- Failures and duplicates are recognised by name and content hash: changed bytes are tried at once
- Both hold across users: only the first user's callbacks run, and a failure while reading or storing one user's PDF blocks it for all until its time is over
- A PDF gone or replaced when its turn comes is skipped and not remembered as a failure
- A failed extraction is not retried by the queue itself; the next request after the remembered time tries again
- Stopping waits 5 seconds for the queue to drain, then cancels
- The MinerU module is imported whole so tests can replace its parse function

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/mineru.py`](mineru.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/attachment_materialize.py`](attachment_materialize.py.md)
- [`src/lib/attachments.py`](attachments.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FAILURE_MEMORY_SECONDS`](#interface-FAILURE_MEMORY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/extract_queue.py:30` |
| [`PdfKey`](#interface-PdfKey) | constant | ×0 | ×0 |  | `src/lib/extract_queue.py:28` |
| [`StoreParse`](#interface-StoreParse) | constant | ×0 | ×0 |  | `src/lib/extract_queue.py:25` |
| [`enqueue`](#interface-enqueue) | function | ×0 | ×0 | Queue a PDF for background extraction. *store* persists the parse. | `src/lib/extract_queue.py:88-98` |
| [`has_failed`](#interface-has_failed) | function | ×0 | ×0 | Whether extracting these bytes failed within the last `FAILURE_MEMORY_SECONDS`, so that `enqueue` skips them. | `src/lib/extract_queue.py:59-61` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/extract_queue.py:22` |
| [`start`](#interface-start) | function | ×0 | ×0 |  | `src/lib/extract_queue.py:109-112` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/extract_queue.py:115-124` |

<a id="interface-FAILURE_MEMORY_SECONDS"></a>

**`FAILURE_MEMORY_SECONDS`** · `src/lib/extract_queue.py:30` · constant · ×0 files · ×0 uses

```python
FAILURE_MEMORY_SECONDS
```

<a id="interface-PdfKey"></a>

**`PdfKey`** · `src/lib/extract_queue.py:28` · constant · ×0 files · ×0 uses

```python
PdfKey
```

<a id="interface-StoreParse"></a>

**`StoreParse`** · `src/lib/extract_queue.py:25` · constant · ×0 files · ×0 uses

```python
StoreParse
```

<a id="interface-enqueue"></a>

**`enqueue`** · `src/lib/extract_queue.py:88-98` · function · ×0 files · ×0 uses

```python
def enqueue(name: str, content: bytes, store: StoreParse) -> None
```

Queue a PDF for background extraction. *store* persists the parse.

- Skipped while these bytes are queued or extracting, or when they failed recently (`has_failed`)
- Hashes *content* on the calling thread, so call it off the event loop

<a id="interface-has_failed"></a>

**`has_failed`** · `src/lib/extract_queue.py:59-61` · function · ×0 files · ×0 uses

```python
def has_failed(name: str, content: bytes) -> bool
```

Whether extracting these bytes failed within the last `FAILURE_MEMORY_SECONDS`, so that `enqueue` skips them.

<a id="interface-log"></a>

**`log`** · `src/lib/extract_queue.py:22` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/extract_queue.py:109-112` · function · ×0 files · ×0 uses

```python
async def start() -> None
```

<a id="interface-stop"></a>

**`stop`** · `src/lib/extract_queue.py:115-124` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```
