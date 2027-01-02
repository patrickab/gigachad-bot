# `src/lib/content/extract_queue.py`

Background queue that extracts attached PDFs to markdown with MinerU, one at a time.

An extraction takes too long for the request that asks for it. The backend starts one queue per process at startup and stops it at shutdown; each queued request carries its own callbacks to read the PDF and to store the result.

Consumes:
- MinerU through `lib.content.mineru` and the callbacks of each request
- Cross-process file locks

Provides:
- Requests for the same name and content join one parse
- A request whose extraction was stored meanwhile, as by another backend worker, is answered without a parse
- A failed PDF is skipped for ten minutes
- Why a PDF has no extraction, with advice when the parsing environment is unusable
- The lock that lets one PDF be parsed at a time across processes, which a chat parsing its own upload takes too

Invariants:
- Queued callbacks hold no PDF bytes, since a request may wait for hours
- The parse lock is held from looking for a stored extraction until the parse is stored, so that no other holder parses the PDF again

State:
- Queue, pending requests and remembered failures live in the `ExtractionQueue` of one process, lost on restart

Facts:
- A queue asks for the parse lock only while it holds a second turn lock and after a 0.2 s pause, so that a waiting chat takes the freed parse lock first; the pause must stay longer than the interval at which a waiting chat retries that lock
- Production runs two backend workers, each with its own queue: joining and failure memory hold per worker, only the parsing takes turns across them
- A request made while no queue runs, as at shutdown, is dropped and only logged
- Stopping finishes queued PDFs for up to `SHUTDOWN_SECONDS`, then cancels the rest
- A missing environment is not remembered as a failure of the PDF: the next request tries again

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/lib/content/mineru.py`](mineru.py.md)
- [`src/lib/foundation/file_lock.py`](../foundation/file_lock.py.md)
- [`src/lib/foundation/heavy_jobs.py`](../foundation/heavy_jobs.py.md)

## Imported by

- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/content/attachment_materialize.py`](attachment_materialize.py.md)
- [`src/lib/content/attachments.py`](attachments.py.md)
- [`src/lib/threads/workbench_chats.py`](../threads/workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ExtractionFailure`](#interface-ExtractionFailure) | class | ×0 | ×0 | *advice* tells the user what to do about it, None when the PDF itself could not be extracted. | `src/lib/content/extract_queue.py:66-69` |
| [`ExtractionQueue`](#interface-ExtractionQueue) | class | ×0 | ×0 | Extracts the PDFs it is given on the event loop that creates it. Other threads may call `enqueue` and `current_failure`. | `src/lib/content/extract_queue.py:72-185` |
| [`FAILURE_MEMORY_SECONDS`](#interface-FAILURE_MEMORY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/content/extract_queue.py:22` |
| [`PdfKey`](#interface-PdfKey) | class | ×0 | ×0 |  | `src/lib/content/extract_queue.py:35-37` |
| [`QueuedPdf`](#interface-QueuedPdf) | class | ×0 | ×0 | One request to extract a PDF. The callbacks run in a worker thread and must not hold its bytes: it may wait for hours. | `src/lib/content/extract_queue.py:41-62` |
| [`SHUTDOWN_SECONDS`](#interface-SHUTDOWN_SECONDS) | constant | ×0 | ×0 |  | `src/lib/content/extract_queue.py:23` |
| [`current_failure`](#interface-current_failure) | function | ×0 | ×0 | `ExtractionQueue.current_failure` of this process's queue, None while none runs. | `src/lib/content/extract_queue.py:226-228` |
| [`enqueue`](#interface-enqueue) | function | ×0 | ×0 | `ExtractionQueue.enqueue` of this process's queue. Dropped while none runs, as at shutdown. | `src/lib/content/extract_queue.py:218-223` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/content/extract_queue.py:20` |
| [`parse_lock`](#interface-parse_lock) | function | ×0 | ×0 | Lets one PDF be parsed at a time, across processes. Hold it from looking for a stored extraction until the parse is… | `src/lib/content/extract_queue.py:30-32` |
| [`start`](#interface-start) | function | ×0 | ×0 | Start the queue of this process, which `enqueue` and `current_failure` use until `stop`. | `src/lib/content/extract_queue.py:200-204` |
| [`stop`](#interface-stop) | function | ×0 | ×0 | Close this process's queue. Does nothing when none runs. | `src/lib/content/extract_queue.py:207-215` |

<a id="interface-ExtractionFailure"></a>

**`ExtractionFailure`** · `src/lib/content/extract_queue.py:66-69` · class · ×0 files · ×0 uses

```python
class ExtractionFailure
```

*advice* tells the user what to do about it, None when the PDF itself could not be extracted.

<a id="interface-ExtractionQueue"></a>

**`ExtractionQueue`** · `src/lib/content/extract_queue.py:72-185` · class · ×0 files · ×0 uses

```python
class ExtractionQueue
```

Extracts the PDFs it is given on the event loop that creates it. Other threads may call `enqueue` and `current_failure`.

<a id="interface-FAILURE_MEMORY_SECONDS"></a>

**`FAILURE_MEMORY_SECONDS`** · `src/lib/content/extract_queue.py:22` · constant · ×0 files · ×0 uses

```python
FAILURE_MEMORY_SECONDS
```

<a id="interface-PdfKey"></a>

**`PdfKey`** · `src/lib/content/extract_queue.py:35-37` · class · ×0 files · ×0 uses

```python
class PdfKey(NamedTuple)
```

<a id="interface-QueuedPdf"></a>

**`QueuedPdf`** · `src/lib/content/extract_queue.py:41-62` · class · ×0 files · ×0 uses

```python
class QueuedPdf
```

One request to extract a PDF. The callbacks run in a worker thread and must not hold its bytes: it may wait for hours.

Attributes
----------
read : Callable[[], bytes | None]
    None -> the PDF was replaced or deleted meanwhile
publish_stored : Callable[[], bool]
    Answers the request with an extraction stored meanwhile, False when there is none.
store : Callable[[str, Path, Path], None]
    Persists a finished parse: the PDF's stem, the markdown file and the images directory.

<a id="interface-SHUTDOWN_SECONDS"></a>

**`SHUTDOWN_SECONDS`** · `src/lib/content/extract_queue.py:23` · constant · ×0 files · ×0 uses

```python
SHUTDOWN_SECONDS
```

<a id="interface-current_failure"></a>

**`current_failure`** · `src/lib/content/extract_queue.py:226-228` · function · ×0 files · ×0 uses

```python
def current_failure(name: str, sha256: str) -> ExtractionFailure | None
```

`ExtractionQueue.current_failure` of this process's queue, None while none runs.

<a id="interface-enqueue"></a>

**`enqueue`** · `src/lib/content/extract_queue.py:218-223` · function · ×0 files · ×0 uses

```python
def enqueue(pdf: QueuedPdf) -> None
```

`ExtractionQueue.enqueue` of this process's queue. Dropped while none runs, as at shutdown.

<a id="interface-log"></a>

**`log`** · `src/lib/content/extract_queue.py:20` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-parse_lock"></a>

**`parse_lock`** · `src/lib/content/extract_queue.py:30-32` · function · ×0 files · ×0 uses

```python
def parse_lock() -> AbstractAsyncContextManager[None]
```

Lets one PDF be parsed at a time, across processes. Hold it from looking for a stored extraction until the parse is stored.

<a id="interface-start"></a>

**`start`** · `src/lib/content/extract_queue.py:200-204` · function · ×0 files · ×0 uses

```python
async def start() -> ExtractionQueue
```

Start the queue of this process, which `enqueue` and `current_failure` use until `stop`.

<a id="interface-stop"></a>

**`stop`** · `src/lib/content/extract_queue.py:207-215` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

Close this process's queue. Does nothing when none runs.
