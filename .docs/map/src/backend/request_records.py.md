# `src/backend/request_records.py`

Records how the backend performs (requests, socket messages, event loop lag) and starts the records' compaction.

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
| [`COMPACT_COMMAND`](#interface-COMPACT_COMMAND) | constant | ×0 | ×0 |  | `src/backend/request_records.py:55` |
| [`COMPACT_INTERVAL_SECONDS`](#interface-COMPACT_INTERVAL_SECONDS) | constant | ×0 | ×0 |  | `src/backend/request_records.py:56` |
| [`LOOP_SAMPLE_SECONDS`](#interface-LOOP_SAMPLE_SECONDS) | constant | ×0 | ×0 |  | `src/backend/request_records.py:52` |
| [`LOOP_STALL_MS`](#interface-LOOP_STALL_MS) | constant | ×0 | ×0 |  | `src/backend/request_records.py:51` |
| [`LOOP_TICK_SECONDS`](#interface-LOOP_TICK_SECONDS) | constant | ×0 | ×0 |  | `src/backend/request_records.py:50` |
| [`NO_ROUTE`](#interface-NO_ROUTE) | constant | ×0 | ×0 |  | `src/backend/request_records.py:38` |
| [`PAGE_HEADER`](#interface-PAGE_HEADER) | constant | ×0 | ×0 |  | `src/backend/request_records.py:37` |
| [`PROCESS_NAME`](#interface-PROCESS_NAME) | constant | ×0 | ×0 |  | `src/backend/request_records.py:35` |
| [`REPOSITORY`](#interface-REPOSITORY) | constant | ×0 | ×0 |  | `src/backend/request_records.py:54` |
| [`RequestRecordsMiddleware`](#interface-RequestRecordsMiddleware) | class | ×0 | ×0 | Record every HTTP answer, and every message sent over a WebSocket. | `src/backend/request_records.py:59-97` |
| [`TRACE_HEADER`](#interface-TRACE_HEADER) | constant | ×0 | ×0 |  | `src/backend/request_records.py:36` |
| [`compact_forever`](#interface-compact_forever) | function | ×0 | ×0 | Compact the days that have ended, now and then regularly. | `src/backend/request_records.py:224-226` |
| [`watch_event_loop`](#interface-watch_event_loop) | function | ×0 | ×0 | Record every stall of the event loop from `LOOP_STALL_MS` on and samples of its lag, until cancelled. | `src/backend/request_records.py:197-221` |

<a id="interface-COMPACT_COMMAND"></a>

**`COMPACT_COMMAND`** · `src/backend/request_records.py:55` · constant · ×0 files · ×0 uses

```python
COMPACT_COMMAND
```

<a id="interface-COMPACT_INTERVAL_SECONDS"></a>

**`COMPACT_INTERVAL_SECONDS`** · `src/backend/request_records.py:56` · constant · ×0 files · ×0 uses

```python
COMPACT_INTERVAL_SECONDS
```

<a id="interface-LOOP_SAMPLE_SECONDS"></a>

**`LOOP_SAMPLE_SECONDS`** · `src/backend/request_records.py:52` · constant · ×0 files · ×0 uses

```python
LOOP_SAMPLE_SECONDS
```

<a id="interface-LOOP_STALL_MS"></a>

**`LOOP_STALL_MS`** · `src/backend/request_records.py:51` · constant · ×0 files · ×0 uses

```python
LOOP_STALL_MS
```

<a id="interface-LOOP_TICK_SECONDS"></a>

**`LOOP_TICK_SECONDS`** · `src/backend/request_records.py:50` · constant · ×0 files · ×0 uses

```python
LOOP_TICK_SECONDS
```

<a id="interface-NO_ROUTE"></a>

**`NO_ROUTE`** · `src/backend/request_records.py:38` · constant · ×0 files · ×0 uses

```python
NO_ROUTE
```

<a id="interface-PAGE_HEADER"></a>

**`PAGE_HEADER`** · `src/backend/request_records.py:37` · constant · ×0 files · ×0 uses

```python
PAGE_HEADER
```

<a id="interface-PROCESS_NAME"></a>

**`PROCESS_NAME`** · `src/backend/request_records.py:35` · constant · ×0 files · ×0 uses

```python
PROCESS_NAME
```

<a id="interface-REPOSITORY"></a>

**`REPOSITORY`** · `src/backend/request_records.py:54` · constant · ×0 files · ×0 uses

```python
REPOSITORY
```

<a id="interface-RequestRecordsMiddleware"></a>

**`RequestRecordsMiddleware`** · `src/backend/request_records.py:59-97` · class · ×0 files · ×0 uses

```python
class RequestRecordsMiddleware
```

Record every HTTP answer, and every message sent over a WebSocket.

<a id="interface-TRACE_HEADER"></a>

**`TRACE_HEADER`** · `src/backend/request_records.py:36` · constant · ×0 files · ×0 uses

```python
TRACE_HEADER
```

<a id="interface-compact_forever"></a>

**`compact_forever`** · `src/backend/request_records.py:224-226` · function · ×0 files · ×0 uses

```python
async def compact_forever() -> None
```

Compact the days that have ended, now and then regularly.

<a id="interface-watch_event_loop"></a>

**`watch_event_loop`** · `src/backend/request_records.py:197-221` · function · ×0 files · ×0 uses

```python
async def watch_event_loop() -> None
```

Record every stall of the event loop from `LOOP_STALL_MS` on and samples of its lag, until cancelled.

- A stall's `ms` is the time between two ticks: up to one tick more than the stall, so that none of this length is
  missed
- A sample every `LOOP_SAMPLE_SECONDS` tells by how much the ticks since the last one came late
