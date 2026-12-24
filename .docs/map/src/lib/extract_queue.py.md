# `src/lib/extract_queue.py`

Background queue that extracts the text and images of PDFs with MinerU, one at a time.

MinerU is the PDF parser; parsing one PDF at a time keeps its servers from competing for resources. Callers hand in a PDF with a callback that stores the finished parse in the right user's library, and return at once.

Consumes:
- The MinerU parser, which answers a markdown file and an images folder
- A store callback per PDF, run in a worker thread while the temporary output still exists

Provides:
- Queueing from any thread; the same PDF already queued or extracting is not queued twice
- Start and stop for the backend's lifetime

Invariants:
- The queue and the pending set are touched only on the worker's event loop once it runs, since asyncio queues are not thread-safe
- The store callback must copy what it keeps: the output folder is deleted when it returns

State:
- Queue and pending set live in memory only, so queued PDFs are lost when the process ends

Facts:
- A failed extraction is only logged: the queue does not retry it and the requester is not told
- A failure is not remembered: the next request for the same PDF queues it again, so a caller that polls repeats a failing extraction endlessly
- Each queued entry holds the PDF's full bytes in memory until its turn
- Duplicates are recognised by name and content hash, because a live reference attaches the same PDF on every send
- Stopping waits 5 seconds for the queue to drain, then cancels
- The MinerU module is imported whole so tests can replace its parse function

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/mineru.py`](mineru.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/attachment_materialize.py`](attachment_materialize.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StoreParse`](#interface-StoreParse) | constant | ×0 | ×0 |  | `src/lib/extract_queue.py:21` |
| [`enqueue`](#interface-enqueue) | function | ×0 | ×0 | Queue a PDF for background extraction, unless these bytes are already queued or extracting. *store* persists the parse. | `src/lib/extract_queue.py:57-62` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/extract_queue.py:18` |
| [`start`](#interface-start) | function | ×0 | ×0 |  | `src/lib/extract_queue.py:73-76` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/extract_queue.py:79-88` |

<a id="interface-StoreParse"></a>

**`StoreParse`** · `src/lib/extract_queue.py:21` · constant · ×0 files · ×0 uses

```python
StoreParse
```

<a id="interface-enqueue"></a>

**`enqueue`** · `src/lib/extract_queue.py:57-62` · function · ×0 files · ×0 uses

```python
def enqueue(name: str, content: bytes, store: StoreParse) -> None
```

Queue a PDF for background extraction, unless these bytes are already queued or extracting. *store* persists the parse.

<a id="interface-log"></a>

**`log`** · `src/lib/extract_queue.py:18` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/extract_queue.py:73-76` · function · ×0 files · ×0 uses

```python
async def start() -> None
```

<a id="interface-stop"></a>

**`stop`** · `src/lib/extract_queue.py:79-88` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```
