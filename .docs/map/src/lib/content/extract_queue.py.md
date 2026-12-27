# `src/lib/content/extract_queue.py`

Background queue that extracts attached PDFs with MinerU, one at a time in each backend worker.

Consumes:
- MinerU through `lib.content.mineru` and the callbacks that read and store each PDF

Provides:
- Requests for the same name and content join one parse
- A failed PDF is skipped for ten minutes

State:
- Queue, pending requests and remembered failures are module globals of one process

Facts:
- Production runs two backend workers, each with its own queue: exclusivity, joining and failure memory hold per worker
- The queue object is created at import and stays bound to the first event loop that waited on it; tests replace it

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/lib/content/mineru.py`](mineru.py.md)
- [`src/lib/foundation/heavy_jobs.py`](../foundation/heavy_jobs.py.md)

## Imported by

- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/content/attachment_materialize.py`](attachment_materialize.py.md)
- [`src/lib/content/attachments.py`](attachments.py.md)
- [`src/lib/threads/workbench_chats.py`](../threads/workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ExtractionFailure`](#interface-ExtractionFailure) | class | ×0 | ×0 | *advice* tells the user what to do about it, None when the PDF itself could not be extracted. | `src/lib/content/extract_queue.py:67-70` |
| [`FAILURE_MEMORY_SECONDS`](#interface-FAILURE_MEMORY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/content/extract_queue.py:37` |
| [`PdfKey`](#interface-PdfKey) | constant | ×0 | ×0 |  | `src/lib/content/extract_queue.py:35` |
| [`QueuedPdf`](#interface-QueuedPdf) | class | ×0 | ×0 | One request to extract a PDF. The callbacks must not hold its bytes: it may wait for hours. | `src/lib/content/extract_queue.py:41-51` |
| [`ReadPdf`](#interface-ReadPdf) | constant | ×0 | ×0 |  | `src/lib/content/extract_queue.py:30` |
| [`StoreParse`](#interface-StoreParse) | constant | ×0 | ×0 |  | `src/lib/content/extract_queue.py:32` |
| [`current_failure`](#interface-current_failure) | function | ×0 | ×0 | Why this content has no extraction: it failed within the last `FAILURE_MEMORY_SECONDS`, so that `enqueue` skips it, or… | `src/lib/content/extract_queue.py:86-93` |
| [`enqueue`](#interface-enqueue) | function | ×0 | ×0 | Queue a PDF for background extraction. | `src/lib/content/extract_queue.py:153-162` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/content/extract_queue.py:27` |
| [`start`](#interface-start) | function | ×0 | ×0 |  | `src/lib/content/extract_queue.py:176-179` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/content/extract_queue.py:182-191` |

<a id="interface-ExtractionFailure"></a>

**`ExtractionFailure`** · `src/lib/content/extract_queue.py:67-70` · class · ×0 files · ×0 uses

```python
class ExtractionFailure
```

*advice* tells the user what to do about it, None when the PDF itself could not be extracted.

<a id="interface-FAILURE_MEMORY_SECONDS"></a>

**`FAILURE_MEMORY_SECONDS`** · `src/lib/content/extract_queue.py:37` · constant · ×0 files · ×0 uses

```python
FAILURE_MEMORY_SECONDS
```

<a id="interface-PdfKey"></a>

**`PdfKey`** · `src/lib/content/extract_queue.py:35` · constant · ×0 files · ×0 uses

```python
PdfKey
```

<a id="interface-QueuedPdf"></a>

**`QueuedPdf`** · `src/lib/content/extract_queue.py:41-51` · class · ×0 files · ×0 uses

```python
class QueuedPdf
```

One request to extract a PDF. The callbacks must not hold its bytes: it may wait for hours.

<a id="interface-ReadPdf"></a>

**`ReadPdf`** · `src/lib/content/extract_queue.py:30` · constant · ×0 files · ×0 uses

```python
ReadPdf
```

<a id="interface-StoreParse"></a>

**`StoreParse`** · `src/lib/content/extract_queue.py:32` · constant · ×0 files · ×0 uses

```python
StoreParse
```

<a id="interface-current_failure"></a>

**`current_failure`** · `src/lib/content/extract_queue.py:86-93` · function · ×0 files · ×0 uses

```python
def current_failure(name: str, sha256: str) -> ExtractionFailure | None
```

Why this content has no extraction: it failed within the last `FAILURE_MEMORY_SECONDS`, so that `enqueue` skips it,
or the environment it lacked is still unusable. Blocks on that check: call it from a worker thread.

<a id="interface-enqueue"></a>

**`enqueue`** · `src/lib/content/extract_queue.py:153-162` · function · ×0 files · ×0 uses

```python
def enqueue(pdf: QueuedPdf) -> None
```

Queue a PDF for background extraction.

Joins the extraction of the same name and content when one is queued or running, else skipped when that failed
recently (`current_failure`).

<a id="interface-log"></a>

**`log`** · `src/lib/content/extract_queue.py:27` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/content/extract_queue.py:176-179` · function · ×0 files · ×0 uses

```python
async def start() -> None
```

<a id="interface-stop"></a>

**`stop`** · `src/lib/content/extract_queue.py:182-191` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```
