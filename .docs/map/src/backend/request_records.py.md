# `src/backend/request_records.py`

Records how the backend performs and runs the hourly jobs that compact and export the stored records.

A middleware measures every HTTP answer and sent WebSocket message, a loop watcher records event loop stalls and lag, and two jobs run `perf.compact` and `perf.factory_export` in low-priority processes.

Consumes:
- The record writer and trace actions of `lib.foundation.perf`
- The page's `x-trace-id` and `x-page` headers

Provides:
- `http.request`, `ws.sent`, `loop.stall` and `sample.loop` records
- An `x-trace-id` header on every HTTP answer
- The long-running tasks the server starts for the loop watcher, compaction and factory export

Invariants:
- The middleware is the outermost one, so that it sees compressed bytes and the refusals of the others
- A record names a route's template, never a path, and holds no content

Facts:
- The route template is read from FastAPI's `effective_route_context` in the scope; without a route it is `(no route)`
- A request's time leaves out awaited model time
- An event stream is recorded at its first byte, without a size
- A large socket message is named `other` unless its `type` leads the JSON, to avoid holding up the event loop
- A failed job run raises with the module's stderr

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/lib/foundation/background.py`](../lib/foundation/background.py.md)
- [`src/lib/foundation/perf.py`](../lib/foundation/perf.py.md)
- [`src/lib/foundation/process_owner.py`](../lib/foundation/process_owner.py.md)

## Imported by

- [`src/backend/server.py`](server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`COMPACT_INTERVAL_SECONDS`](#interface-COMPACT_INTERVAL_SECONDS) | constant | ×0 | ×0 |  | `src/backend/request_records.py:50` |
| [`COMPACT_MODULE`](#interface-COMPACT_MODULE) | constant | ×0 | ×0 |  | `src/backend/request_records.py:49` |
| [`FACTORY_EXPORT_INTERVAL_SECONDS`](#interface-FACTORY_EXPORT_INTERVAL_SECONDS) | constant | ×0 | ×0 |  | `src/backend/request_records.py:52` |
| [`FACTORY_EXPORT_MODULE`](#interface-FACTORY_EXPORT_MODULE) | constant | ×0 | ×0 |  | `src/backend/request_records.py:51` |
| [`LOOP_SAMPLE_SECONDS`](#interface-LOOP_SAMPLE_SECONDS) | constant | ×0 | ×0 |  | `src/backend/request_records.py:46` |
| [`LOOP_STALL_MS`](#interface-LOOP_STALL_MS) | constant | ×0 | ×0 |  | `src/backend/request_records.py:45` |
| [`LOOP_TICK_SECONDS`](#interface-LOOP_TICK_SECONDS) | constant | ×0 | ×0 |  | `src/backend/request_records.py:44` |
| [`MAX_PARSED_MESSAGE_CHARACTERS`](#interface-MAX_PARSED_MESSAGE_CHARACTERS) | constant | ×0 | ×0 |  | `src/backend/request_records.py:32` |
| [`NO_ROUTE`](#interface-NO_ROUTE) | constant | ×0 | ×0 |  | `src/backend/request_records.py:29` |
| [`PAGE_HEADER`](#interface-PAGE_HEADER) | constant | ×0 | ×0 |  | `src/backend/request_records.py:28` |
| [`PROCESS_NAME`](#interface-PROCESS_NAME) | constant | ×0 | ×0 |  | `src/backend/request_records.py:26` |
| [`REPOSITORY`](#interface-REPOSITORY) | constant | ×0 | ×0 |  | `src/backend/request_records.py:48` |
| [`RequestRecordsMiddleware`](#interface-RequestRecordsMiddleware) | class | ×0 | ×0 | Records every HTTP answer and sent WebSocket message, and gives each request a trace, named in its answer. | `src/backend/request_records.py:55-95` |
| [`TRACE_HEADER`](#interface-TRACE_HEADER) | constant | ×0 | ×0 |  | `src/backend/request_records.py:27` |
| [`UNNAMED_MESSAGE`](#interface-UNNAMED_MESSAGE) | constant | ×0 | ×0 |  | `src/backend/request_records.py:30` |
| [`compact_forever`](#interface-compact_forever) | function | ×0 | ×0 | Compact the performance records of past days, now and then regularly. | `src/backend/request_records.py:239-245` |
| [`export_factory_figures_forever`](#interface-export_factory_figures_forever) | function | ×0 | ×0 |  | `src/backend/request_records.py:248-253` |
| [`watch_event_loop`](#interface-watch_event_loop) | function | ×0 | ×0 | Record stalls of the event loop from `LOOP_STALL_MS` on and, regularly, by how much its timers came late. | `src/backend/request_records.py:214-236` |

<a id="interface-COMPACT_INTERVAL_SECONDS"></a>

**`COMPACT_INTERVAL_SECONDS`** · `src/backend/request_records.py:50` · constant · ×0 files · ×0 uses

```python
COMPACT_INTERVAL_SECONDS
```

<a id="interface-COMPACT_MODULE"></a>

**`COMPACT_MODULE`** · `src/backend/request_records.py:49` · constant · ×0 files · ×0 uses

```python
COMPACT_MODULE
```

<a id="interface-FACTORY_EXPORT_INTERVAL_SECONDS"></a>

**`FACTORY_EXPORT_INTERVAL_SECONDS`** · `src/backend/request_records.py:52` · constant · ×0 files · ×0 uses

```python
FACTORY_EXPORT_INTERVAL_SECONDS
```

<a id="interface-FACTORY_EXPORT_MODULE"></a>

**`FACTORY_EXPORT_MODULE`** · `src/backend/request_records.py:51` · constant · ×0 files · ×0 uses

```python
FACTORY_EXPORT_MODULE
```

<a id="interface-LOOP_SAMPLE_SECONDS"></a>

**`LOOP_SAMPLE_SECONDS`** · `src/backend/request_records.py:46` · constant · ×0 files · ×0 uses

```python
LOOP_SAMPLE_SECONDS
```

<a id="interface-LOOP_STALL_MS"></a>

**`LOOP_STALL_MS`** · `src/backend/request_records.py:45` · constant · ×0 files · ×0 uses

```python
LOOP_STALL_MS
```

<a id="interface-LOOP_TICK_SECONDS"></a>

**`LOOP_TICK_SECONDS`** · `src/backend/request_records.py:44` · constant · ×0 files · ×0 uses

```python
LOOP_TICK_SECONDS
```

<a id="interface-MAX_PARSED_MESSAGE_CHARACTERS"></a>

**`MAX_PARSED_MESSAGE_CHARACTERS`** · `src/backend/request_records.py:32` · constant · ×0 files · ×0 uses

```python
MAX_PARSED_MESSAGE_CHARACTERS
```

<a id="interface-NO_ROUTE"></a>

**`NO_ROUTE`** · `src/backend/request_records.py:29` · constant · ×0 files · ×0 uses

```python
NO_ROUTE
```

<a id="interface-PAGE_HEADER"></a>

**`PAGE_HEADER`** · `src/backend/request_records.py:28` · constant · ×0 files · ×0 uses

```python
PAGE_HEADER
```

<a id="interface-PROCESS_NAME"></a>

**`PROCESS_NAME`** · `src/backend/request_records.py:26` · constant · ×0 files · ×0 uses

```python
PROCESS_NAME
```

<a id="interface-REPOSITORY"></a>

**`REPOSITORY`** · `src/backend/request_records.py:48` · constant · ×0 files · ×0 uses

```python
REPOSITORY
```

<a id="interface-RequestRecordsMiddleware"></a>

**`RequestRecordsMiddleware`** · `src/backend/request_records.py:55-95` · class · ×0 files · ×0 uses

```python
class RequestRecordsMiddleware
```

Records every HTTP answer and sent WebSocket message, and gives each request a trace, named in its answer.

It has to be the outermost middleware, so that it sees compressed bytes and the refusals of the others.

<a id="interface-TRACE_HEADER"></a>

**`TRACE_HEADER`** · `src/backend/request_records.py:27` · constant · ×0 files · ×0 uses

```python
TRACE_HEADER
```

<a id="interface-UNNAMED_MESSAGE"></a>

**`UNNAMED_MESSAGE`** · `src/backend/request_records.py:30` · constant · ×0 files · ×0 uses

```python
UNNAMED_MESSAGE
```

<a id="interface-compact_forever"></a>

**`compact_forever`** · `src/backend/request_records.py:239-245` · function · ×0 files · ×0 uses

```python
async def compact_forever() -> None
```

Compact the performance records of past days, now and then regularly.

<a id="interface-export_factory_figures_forever"></a>

**`export_factory_figures_forever`** · `src/backend/request_records.py:248-253` · function · ×0 files · ×0 uses

```python
async def export_factory_figures_forever() -> None
```

<a id="interface-watch_event_loop"></a>

**`watch_event_loop`** · `src/backend/request_records.py:214-236` · function · ×0 files · ×0 uses

```python
async def watch_event_loop() -> None
```

Record stalls of the event loop from `LOOP_STALL_MS` on and, regularly, by how much its timers came late.

A stall's recorded time can be up to one tick longer than the stall.
