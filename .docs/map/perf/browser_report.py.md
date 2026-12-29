# `perf/browser_report.py`

Reports what users felt in the web page: waits split by cause, traffic, smoothness, slow inputs and memory.

It is the `--browser` view of `perf.report`, built from the records the web page sends. It splits each wait into page, network, backend, engine and model time by joining it with the server records of the same trace, and compares waits with earlier records.

Consumes:
- Performance records of the areas `browser.*`, `http.request`, `engine.call`, `pi.call`, `session` and `model.*`, joined by trace; page figures lie in each record's `detail`
- Record selection, baseline comparison and text formatting shared with the other reports

Provides:
- The whole browser report as text for a range of days, also against a commit
- The table of the worst waits with time shares per part, which the general bottleneck report shows too

Invariants:
- Browser and server clocks are never compared: only durations from the browser and server records among each other
- The parts of a split wait add up to the wait; an unknown network time (no `request_ms`) is contained in `page`

Facts:
- Server time counts to the innermost part: model before engine before backend; `engine` is engine and Pi calls plus `session` steps of `pi-service-` processes
- Work that wakes an agent process (the `commands` call, process start steps) is ignored unless it lies within a request
- Traffic counts only minutes with a page open, found from marked requests and socket messages regardless of the name filter

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/report_parts.py`](report_parts.py.md)
- [`perf/store.py`](store.py.md)

## Imported by

- [`perf/bench/page.py`](bench/page.py.md)
- [`perf/report.py`](report.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`browser_report`](#interface-browser_report) | function | ×2 | ×2 | Show the waits, traffic, smoothness and memory of the web page from `start` to `end`, both included. | `perf/browser_report.py:91-112` |
| [`interaction_table`](#interface-interaction_table) | function | ×1 | ×1 | Render the interactions with the worst p95 and the shares of their time per part. | `perf/browser_report.py:115-142` |
| [`CAUSES`](#interface-CAUSES) | constant | ×0 | ×0 |  | `perf/browser_report.py:48` |
| [`ENGINE_CALL_AREAS`](#interface-ENGINE_CALL_AREAS) | constant | ×0 | ×0 |  | `perf/browser_report.py:43` |
| [`HTTP_AREA`](#interface-HTTP_AREA) | constant | ×0 | ×0 |  | `perf/browser_report.py:42` |
| [`INPUT_ROWS`](#interface-INPUT_ROWS) | constant | ×0 | ×0 |  | `perf/browser_report.py:39` |
| [`INTERACTION_ROWS`](#interface-INTERACTION_ROWS) | constant | ×0 | ×0 |  | `perf/browser_report.py:35` |
| [`PAGE_AGE_LABELS`](#interface-PAGE_AGE_LABELS) | constant | ×0 | ×0 |  | `perf/browser_report.py:51` |
| [`PAGE_AGE_LIMITS_MINUTES`](#interface-PAGE_AGE_LIMITS_MINUTES) | constant | ×0 | ×0 |  | `perf/browser_report.py:50` |
| [`PARTS`](#interface-PARTS) | constant | ×0 | ×0 |  | `perf/browser_report.py:49` |
| [`PROCESS_START_STEPS`](#interface-PROCESS_START_STEPS) | constant | ×0 | ×0 |  | `perf/browser_report.py:44` |
| [`RECORD_PRECISION_MS`](#interface-RECORD_PRECISION_MS) | constant | ×0 | ×0 |  | `perf/browser_report.py:46` |
| [`ROUTE_ROWS`](#interface-ROUTE_ROWS) | constant | ×0 | ×0 |  | `perf/browser_report.py:36` |
| [`SCRIPTS_PER_SURFACE`](#interface-SCRIPTS_PER_SURFACE) | constant | ×0 | ×0 |  | `perf/browser_report.py:40` |
| [`SOCKET_AREA`](#interface-SOCKET_AREA) | constant | ×0 | ×0 |  | `perf/browser_report.py:47` |
| [`SOCKET_ROWS`](#interface-SOCKET_ROWS) | constant | ×0 | ×0 |  | `perf/browser_report.py:37` |
| [`SURFACE_ROWS`](#interface-SURFACE_ROWS) | constant | ×0 | ×0 |  | `perf/browser_report.py:38` |
| [`ServerRecord`](#interface-ServerRecord) | class | ×0 | ×0 | What a server process did for an interaction: it ended at `end_ms` of the server's clock and took `ms`. | `perf/browser_report.py:54-61` |
| [`WaitSplit`](#interface-WaitSplit) | class | ×0 | ×0 | Where the time of a wait went, in ms; the parts add up to it. `network` None: unknown, and contained in `page`. | `perf/browser_report.py:65-72` |
| [`count_traffic`](#interface-count_traffic) | function | ×0 | ×0 | Count `events` and `bytes` per `area`, `name` (route or message type), `minute` and `cause`. | `perf/browser_report.py:182-190` |
| [`split_interactions`](#interface-split_interactions) | function | ×0 | ×0 | Split each wait among `PARTS`, with the server records of its trace: columns `name`, `ms` and the parts. | `perf/browser_report.py:145-154` |
| [`split_wait`](#interface-split_wait) | function | ×0 | ×0 | Split a wait of `ms`, of which requests were under way for `request_ms` (None: the browser did not tell). | `perf/browser_report.py:157-179` |

<a id="interface-browser_report"></a>

**`browser_report`** · `perf/browser_report.py:91-112` · function · ×2 files · ×2 uses

```python
def browser_report(start: date, end: date, selection: Selection, against_commit: str | None = None) -> str
```

Show the waits, traffic, smoothness and memory of the web page from `start` to `end`, both included.

<a id="interface-interaction_table"></a>

**`interaction_table`** · `perf/browser_report.py:115-142` · function · ×1 files · ×1 uses

```python
def interaction_table(
    title: str, figures: pl.DataFrame, records: pl.LazyFrame, start: date, end: date, row_limit: int, *, has_sizes: bool = False
) -> str
```

Render the interactions with the worst p95 and the shares of their time per part.

`figures`: what `perf.report_parts.compare` gives for the interactions among `records`.

<a id="interface-CAUSES"></a>

**`CAUSES`** · `perf/browser_report.py:48` · constant · ×0 files · ×0 uses

```python
CAUSES
```

<a id="interface-ENGINE_CALL_AREAS"></a>

**`ENGINE_CALL_AREAS`** · `perf/browser_report.py:43` · constant · ×0 files · ×0 uses

```python
ENGINE_CALL_AREAS
```

<a id="interface-HTTP_AREA"></a>

**`HTTP_AREA`** · `perf/browser_report.py:42` · constant · ×0 files · ×0 uses

```python
HTTP_AREA
```

<a id="interface-INPUT_ROWS"></a>

**`INPUT_ROWS`** · `perf/browser_report.py:39` · constant · ×0 files · ×0 uses

```python
INPUT_ROWS
```

<a id="interface-INTERACTION_ROWS"></a>

**`INTERACTION_ROWS`** · `perf/browser_report.py:35` · constant · ×0 files · ×0 uses

```python
INTERACTION_ROWS
```

<a id="interface-PAGE_AGE_LABELS"></a>

**`PAGE_AGE_LABELS`** · `perf/browser_report.py:51` · constant · ×0 files · ×0 uses

```python
PAGE_AGE_LABELS
```

<a id="interface-PAGE_AGE_LIMITS_MINUTES"></a>

**`PAGE_AGE_LIMITS_MINUTES`** · `perf/browser_report.py:50` · constant · ×0 files · ×0 uses

```python
PAGE_AGE_LIMITS_MINUTES
```

<a id="interface-PARTS"></a>

**`PARTS`** · `perf/browser_report.py:49` · constant · ×0 files · ×0 uses

```python
PARTS
```

<a id="interface-PROCESS_START_STEPS"></a>

**`PROCESS_START_STEPS`** · `perf/browser_report.py:44` · constant · ×0 files · ×0 uses

```python
PROCESS_START_STEPS
```

<a id="interface-RECORD_PRECISION_MS"></a>

**`RECORD_PRECISION_MS`** · `perf/browser_report.py:46` · constant · ×0 files · ×0 uses

```python
RECORD_PRECISION_MS
```

<a id="interface-ROUTE_ROWS"></a>

**`ROUTE_ROWS`** · `perf/browser_report.py:36` · constant · ×0 files · ×0 uses

```python
ROUTE_ROWS
```

<a id="interface-SCRIPTS_PER_SURFACE"></a>

**`SCRIPTS_PER_SURFACE`** · `perf/browser_report.py:40` · constant · ×0 files · ×0 uses

```python
SCRIPTS_PER_SURFACE
```

<a id="interface-SOCKET_AREA"></a>

**`SOCKET_AREA`** · `perf/browser_report.py:47` · constant · ×0 files · ×0 uses

```python
SOCKET_AREA
```

<a id="interface-SOCKET_ROWS"></a>

**`SOCKET_ROWS`** · `perf/browser_report.py:37` · constant · ×0 files · ×0 uses

```python
SOCKET_ROWS
```

<a id="interface-SURFACE_ROWS"></a>

**`SURFACE_ROWS`** · `perf/browser_report.py:38` · constant · ×0 files · ×0 uses

```python
SURFACE_ROWS
```

<a id="interface-ServerRecord"></a>

**`ServerRecord`** · `perf/browser_report.py:54-61` · class · ×0 files · ×0 uses

```python
class ServerRecord(NamedTuple)
```

What a server process did for an interaction: it ended at `end_ms` of the server's clock and took `ms`.

<a id="interface-WaitSplit"></a>

**`WaitSplit`** · `perf/browser_report.py:65-72` · class · ×0 files · ×0 uses

```python
class WaitSplit
```

Where the time of a wait went, in ms; the parts add up to it. `network` None: unknown, and contained in `page`.

<a id="interface-count_traffic"></a>

**`count_traffic`** · `perf/browser_report.py:182-190` · function · ×0 files · ×0 uses

```python
def count_traffic(records: pl.LazyFrame) -> pl.DataFrame
```

Count `events` and `bytes` per `area`, `name` (route or message type), `minute` and `cause`.

<a id="interface-split_interactions"></a>

**`split_interactions`** · `perf/browser_report.py:145-154` · function · ×0 files · ×0 uses

```python
def split_interactions(interactions: pl.LazyFrame, server_records: pl.LazyFrame) -> pl.DataFrame
```

Split each wait among `PARTS`, with the server records of its trace: columns `name`, `ms` and the parts.

<a id="interface-split_wait"></a>

**`split_wait`** · `perf/browser_report.py:157-179` · function · ×0 files · ×0 uses

```python
def split_wait(ms: float, request_ms: float | None, server_records: Sequence[ServerRecord]) -> WaitSplit
```

Split a wait of `ms`, of which requests were under way for `request_ms` (None: the browser did not tell).
