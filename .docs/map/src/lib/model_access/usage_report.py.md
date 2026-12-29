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
| [`Granularity`](#interface-Granularity) | constant | ×0 | ×0 |  | `src/lib/model_access/usage_report.py:33` |
| [`PARSER_VERSION`](#interface-PARSER_VERSION) | constant | ×0 | ×0 |  | `src/lib/model_access/usage_report.py:36` |
| [`RECORD_COLUMNS`](#interface-RECORD_COLUMNS) | constant | ×0 | ×0 |  | `src/lib/model_access/usage_report.py:215-218` |
| [`REFRESH_SECONDS`](#interface-REFRESH_SECONDS) | constant | ×0 | ×0 |  | `src/lib/model_access/usage_report.py:213` |
| [`TimeRange`](#interface-TimeRange) | constant | ×0 | ×0 |  | `src/lib/model_access/usage_report.py:32` |
| [`lock`](#interface-lock) | function | ×0 | ×0 | Hold every other writer of the usage tables off until the transaction ends. | `src/lib/model_access/usage_report.py:281-283` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/model_access/usage_report.py:30` |
| [`refresh`](#interface-refresh) | function | ×0 | ×0 | Bring the reports up to date with this host's session files. Blocking; concurrent refreshes take turns. | `src/lib/model_access/usage_report.py:416-437` |
| [`refresh_forever`](#interface-refresh_forever) | function | ×0 | ×0 |  | `src/lib/model_access/usage_report.py:440-441` |
| [`replace_copies`](#interface-replace_copies) | function | ×0 | ×0 | Replace the copies of these files of another host, or with *is_restart* all of its copies. | `src/lib/model_access/usage_report.py:334-355` |
| [`usage_report`](#interface-usage_report) | function | ×0 | ×0 | The dashboard report for *range_*, as of the last refresh. Blocking. | `src/lib/model_access/usage_report.py:494-592` |

<a id="interface-Granularity"></a>

**`Granularity`** · `src/lib/model_access/usage_report.py:33` · constant · ×0 files · ×0 uses

```python
Granularity
```

<a id="interface-PARSER_VERSION"></a>

**`PARSER_VERSION`** · `src/lib/model_access/usage_report.py:36` · constant · ×0 files · ×0 uses

```python
PARSER_VERSION
```

<a id="interface-RECORD_COLUMNS"></a>

**`RECORD_COLUMNS`** · `src/lib/model_access/usage_report.py:215-218` · constant · ×0 files · ×0 uses

```python
RECORD_COLUMNS
```

<a id="interface-REFRESH_SECONDS"></a>

**`REFRESH_SECONDS`** · `src/lib/model_access/usage_report.py:213` · constant · ×0 files · ×0 uses

```python
REFRESH_SECONDS
```

<a id="interface-TimeRange"></a>

**`TimeRange`** · `src/lib/model_access/usage_report.py:32` · constant · ×0 files · ×0 uses

```python
TimeRange
```

<a id="interface-lock"></a>

**`lock`** · `src/lib/model_access/usage_report.py:281-283` · function · ×0 files · ×0 uses

```python
def lock(connection: Connection) -> None
```

Hold every other writer of the usage tables off until the transaction ends.

<a id="interface-log"></a>

**`log`** · `src/lib/model_access/usage_report.py:30` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-refresh"></a>

**`refresh`** · `src/lib/model_access/usage_report.py:416-437` · function · ×0 files · ×0 uses

```python
def refresh(pool: ConnectionPool) -> None
```

Bring the reports up to date with this host's session files. Blocking; concurrent refreshes take turns.

<a id="interface-refresh_forever"></a>

**`refresh_forever`** · `src/lib/model_access/usage_report.py:440-441` · function · ×0 files · ×0 uses

```python
async def refresh_forever(pool: ConnectionPool) -> None
```

<a id="interface-replace_copies"></a>

**`replace_copies`** · `src/lib/model_access/usage_report.py:334-355` · function · ×0 files · ×0 uses

```python
def replace_copies(connection: Connection, host: str, files: Mapping[str, Sequence[tuple]], *, is_restart: bool) -> None
```

Replace the copies of these files of another host, or with *is_restart* all of its copies.

A file without records loses its copy.

<a id="interface-usage_report"></a>

**`usage_report`** · `src/lib/model_access/usage_report.py:494-592` · function · ×0 files · ×0 uses

```python
def usage_report(
    pool: ConnectionPool, range_: TimeRange, granularity: Granularity, host_names: Mapping[str, str] | None = None
) -> dict[str, Any]
```

The dashboard report for *range_*, as of the last refresh. Blocking.

*host_names* names the hosts by tailnet address, this one by ''; a host without a name shows its address.
