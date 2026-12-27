# `src/lib/model_access/usage_report.py`

Counts tokens and cost from every coding harness's session files for the usage dashboard.

Consumes:
- Session files of Pi, OMP, Claude Code and Codex
- PostgreSQL

Provides:
- A periodic refresh of records and daily sums, and the dashboard report

Invariants:
- A change to the parsers or the price table needs `PARSER_VERSION` raised

Facts:
- Cost missing from a file is priced from a built-in table matched by model family name; all gpt, codex and gemini models share one price

## Directory

- [`src/lib/model_access/`](../model_access.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/model_access/pi_session_files.py`](pi_session_files.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/machine_sync/usage_sync.py`](../machine_sync/usage_sync.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Granularity`](#interface-Granularity) | constant | ×0 | ×0 |  | `src/lib/model_access/usage_report.py:53` |
| [`PARSER_VERSION`](#interface-PARSER_VERSION) | constant | ×0 | ×0 |  | `src/lib/model_access/usage_report.py:56` |
| [`RECORD_COLUMNS`](#interface-RECORD_COLUMNS) | constant | ×0 | ×0 |  | `src/lib/model_access/usage_report.py:240-243` |
| [`REFRESH_SECONDS`](#interface-REFRESH_SECONDS) | constant | ×0 | ×0 |  | `src/lib/model_access/usage_report.py:238` |
| [`TimeRange`](#interface-TimeRange) | constant | ×0 | ×0 |  | `src/lib/model_access/usage_report.py:52` |
| [`lock`](#interface-lock) | function | ×0 | ×0 | Hold every other writer of the usage tables off until the transaction ends. | `src/lib/model_access/usage_report.py:307-309` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/model_access/usage_report.py:50` |
| [`refresh`](#interface-refresh) | function | ×0 | ×0 | Read the session files that changed since the last refresh and rebuild the days they touch. Blocking. | `src/lib/model_access/usage_report.py:441-468` |
| [`refresh_forever`](#interface-refresh_forever) | function | ×0 | ×0 |  | `src/lib/model_access/usage_report.py:471-472` |
| [`replace_copies`](#interface-replace_copies) | function | ×0 | ×0 | Replace the copies of these files of another host, or with *is_restart* all of its copies, and rebuild their days. | `src/lib/model_access/usage_report.py:360-380` |
| [`usage_report`](#interface-usage_report) | function | ×0 | ×0 | The dashboard report for `range_`, from `usage_daily` alone. Blocking: call it off the event loop. | `src/lib/model_access/usage_report.py:543-646` |

<a id="interface-Granularity"></a>

**`Granularity`** · `src/lib/model_access/usage_report.py:53` · constant · ×0 files · ×0 uses

```python
Granularity
```

<a id="interface-PARSER_VERSION"></a>

**`PARSER_VERSION`** · `src/lib/model_access/usage_report.py:56` · constant · ×0 files · ×0 uses

```python
PARSER_VERSION
```

<a id="interface-RECORD_COLUMNS"></a>

**`RECORD_COLUMNS`** · `src/lib/model_access/usage_report.py:240-243` · constant · ×0 files · ×0 uses

```python
RECORD_COLUMNS
```

<a id="interface-REFRESH_SECONDS"></a>

**`REFRESH_SECONDS`** · `src/lib/model_access/usage_report.py:238` · constant · ×0 files · ×0 uses

```python
REFRESH_SECONDS
```

<a id="interface-TimeRange"></a>

**`TimeRange`** · `src/lib/model_access/usage_report.py:52` · constant · ×0 files · ×0 uses

```python
TimeRange
```

<a id="interface-lock"></a>

**`lock`** · `src/lib/model_access/usage_report.py:307-309` · function · ×0 files · ×0 uses

```python
def lock(connection: Connection) -> None
```

Hold every other writer of the usage tables off until the transaction ends.

<a id="interface-log"></a>

**`log`** · `src/lib/model_access/usage_report.py:50` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-refresh"></a>

**`refresh`** · `src/lib/model_access/usage_report.py:441-468` · function · ×0 files · ×0 uses

```python
def refresh(pool: ConnectionPool) -> None
```

Read the session files that changed since the last refresh and rebuild the days they touch. Blocking.

- The session folders are walked without a database connection
- One transaction under an advisory lock parses and stores: concurrent refreshes (backend processes, a forced refresh
  during the periodic one) run one after another, and a report never sees records without their daily sums

<a id="interface-refresh_forever"></a>

**`refresh_forever`** · `src/lib/model_access/usage_report.py:471-472` · function · ×0 files · ×0 uses

```python
async def refresh_forever(pool: ConnectionPool) -> None
```

<a id="interface-replace_copies"></a>

**`replace_copies`** · `src/lib/model_access/usage_report.py:360-380` · function · ×0 files · ×0 uses

```python
def replace_copies(connection: Connection, host: str, files: Mapping[str, Sequence[tuple]], *, is_restart: bool) -> None
```

Replace the copies of these files of another host, or with *is_restart* all of its copies, and rebuild their days.

A file without records loses its copy. The caller holds `lock`.

<a id="interface-usage_report"></a>

**`usage_report`** · `src/lib/model_access/usage_report.py:543-646` · function · ×0 files · ×0 uses

```python
def usage_report(
    pool: ConnectionPool, range_: TimeRange, granularity: Granularity, host_names: Mapping[str, str] | None = None
) -> dict[str, Any]
```

The dashboard report for `range_`, from `usage_daily` alone. Blocking: call it off the event loop.

*host_names* names the hosts by tailnet address, this one by ''; a host without a name shows its address.
