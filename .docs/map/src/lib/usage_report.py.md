# `src/lib/usage_report.py`

Collects token usage and cost from all coding agents' session files and builds the usage dashboard's report.

Pi, OMP, Claude Code and Codex each write their sessions to disk in their own format, including sessions run in a terminal. A background job reads the changed files into the database every five minutes and sums them per day; the dashboard's report is then built from the daily sums alone, so it never scans files.

Consumes:
- Session files under the host user's `~/.pi/agent`, `~/.omp`, `~/.claude/projects` and `~/.codex/sessions`; a missing directory is skipped
- The shared session file walker of `pi_session_files.py`, which leaves dependency folders out
- Tables `usage_files`, `usage_records` and `usage_daily`

Provides:
- A usage report per time range by provider, model, day and project, in the shape of ompweb's `UsageReport`, whose dashboard the frontend reuses
- A refresh on demand and a periodic one for the backend's lifetime

Invariants:
- A request copied into several files counts once, by its `entry_key`
- Parsing and storing is one transaction under an advisory lock: refreshes run one after another, and no report sees records without their daily sums
- The stored file list is read before the folders are walked: read afterwards, a file a concurrent refresh stored in between would be taken for a deleted one
- A changed file's stamp is taken again under the lock, right before it is parsed: the walk's own stamp can be outdated by then
- A change to a parser or to the price table needs `PARSER_VERSION` raised: costs are fixed when a file is parsed
- Deleting a file's row in `usage_files` must delete its `usage_records`: nothing here deletes those itself
- The column order of `usage_daily` must match the insert, which names no columns; the report names the ones it reads, in the order of its row type

State:
- Parsed requests and daily sums in PostgreSQL
- Per process: the time of its last refresh

Facts:
- The factory's releases folder below the Pi root is skipped here only; other users of the walker still search it
- The walk holds no database connection; parsing the changed files does
- Every backend process except a preview's refreshes on its own schedule; the advisory lock only serialises them
- A preview reads session files only when a user asks for a refresh; on an empty database that parses all of them
- The scan time a report shows is that of the answering process's own last refresh, or the current time when it had none
- Cost is what the agent wrote into the file when that is above zero, else an estimate from a built-in price table by model family, else unpriced
- Prices match the first family name found in the model's name, so the order of the table matters
- Claude Code repeats a message's usage on every content block's line, and Codex repeats a count without a new request; the parsers drop these repeats
- Codex counts cached tokens within its input, so they are subtracted to keep input and cache read apart
- Days split at the server's local midnight, from `TZ` or `/etc/localtime`, else UTC
- A changed file is parsed again as a whole; lines without a usage marker are skipped unparsed because tool output lines are large
- Records of a session file deleted from disk leave the report at the next refresh
- Refresh and report block, so they belong off the event loop

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/pi_session_files.py`](pi_session_files.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/usage_sync.py`](usage_sync.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Granularity`](#interface-Granularity) | constant | ×0 | ×0 |  | `src/lib/usage_report.py:53` |
| [`PARSER_VERSION`](#interface-PARSER_VERSION) | constant | ×0 | ×0 |  | `src/lib/usage_report.py:56` |
| [`RECORD_COLUMNS`](#interface-RECORD_COLUMNS) | constant | ×0 | ×0 |  | `src/lib/usage_report.py:240-243` |
| [`REFRESH_SECONDS`](#interface-REFRESH_SECONDS) | constant | ×0 | ×0 |  | `src/lib/usage_report.py:238` |
| [`TimeRange`](#interface-TimeRange) | constant | ×0 | ×0 |  | `src/lib/usage_report.py:52` |
| [`lock`](#interface-lock) | function | ×0 | ×0 | Hold every other writer of the usage tables off until the transaction ends. | `src/lib/usage_report.py:307-309` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/usage_report.py:50` |
| [`refresh`](#interface-refresh) | function | ×0 | ×0 | Read the session files that changed since the last refresh and rebuild the days they touch. Blocking. | `src/lib/usage_report.py:441-468` |
| [`replace_copies`](#interface-replace_copies) | function | ×0 | ×0 | Replace the copies of these files of another host, or with *is_restart* all of its copies, and rebuild their days. | `src/lib/usage_report.py:360-380` |
| [`start`](#interface-start) | function | ×0 | ×0 | Refresh now and every `REFRESH_SECONDS` in the background, for the backend's lifetime. | `src/lib/usage_report.py:483-486` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/usage_report.py:489-495` |
| [`usage_report`](#interface-usage_report) | function | ×0 | ×0 | The dashboard report for `range_`, from `usage_daily` alone. Blocking: call it off the event loop. | `src/lib/usage_report.py:566-669` |

<a id="interface-Granularity"></a>

**`Granularity`** · `src/lib/usage_report.py:53` · constant · ×0 files · ×0 uses

```python
Granularity
```

<a id="interface-PARSER_VERSION"></a>

**`PARSER_VERSION`** · `src/lib/usage_report.py:56` · constant · ×0 files · ×0 uses

```python
PARSER_VERSION
```

<a id="interface-RECORD_COLUMNS"></a>

**`RECORD_COLUMNS`** · `src/lib/usage_report.py:240-243` · constant · ×0 files · ×0 uses

```python
RECORD_COLUMNS
```

<a id="interface-REFRESH_SECONDS"></a>

**`REFRESH_SECONDS`** · `src/lib/usage_report.py:238` · constant · ×0 files · ×0 uses

```python
REFRESH_SECONDS
```

<a id="interface-TimeRange"></a>

**`TimeRange`** · `src/lib/usage_report.py:52` · constant · ×0 files · ×0 uses

```python
TimeRange
```

<a id="interface-lock"></a>

**`lock`** · `src/lib/usage_report.py:307-309` · function · ×0 files · ×0 uses

```python
def lock(connection: Connection) -> None
```

Hold every other writer of the usage tables off until the transaction ends.

<a id="interface-log"></a>

**`log`** · `src/lib/usage_report.py:50` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-refresh"></a>

**`refresh`** · `src/lib/usage_report.py:441-468` · function · ×0 files · ×0 uses

```python
def refresh(pool: ConnectionPool) -> None
```

Read the session files that changed since the last refresh and rebuild the days they touch. Blocking.

- The session folders are walked without a database connection
- One transaction under an advisory lock parses and stores: concurrent refreshes (backend processes, a forced refresh
  during the periodic one) run one after another, and a report never sees records without their daily sums

<a id="interface-replace_copies"></a>

**`replace_copies`** · `src/lib/usage_report.py:360-380` · function · ×0 files · ×0 uses

```python
def replace_copies(connection: Connection, host: str, files: Mapping[str, Sequence[tuple]], *, is_restart: bool) -> None
```

Replace the copies of these files of another host, or with *is_restart* all of its copies, and rebuild their days.

A file without records loses its copy. The caller holds `lock`.

<a id="interface-start"></a>

**`start`** · `src/lib/usage_report.py:483-486` · function · ×0 files · ×0 uses

```python
def start(pool: ConnectionPool) -> None
```

Refresh now and every `REFRESH_SECONDS` in the background, for the backend's lifetime.

<a id="interface-stop"></a>

**`stop`** · `src/lib/usage_report.py:489-495` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-usage_report"></a>

**`usage_report`** · `src/lib/usage_report.py:566-669` · function · ×0 files · ×0 uses

```python
def usage_report(
    pool: ConnectionPool, range_: TimeRange, granularity: Granularity, host_names: Mapping[str, str] | None = None
) -> dict[str, Any]
```

The dashboard report for `range_`, from `usage_daily` alone. Blocking: call it off the event loop.

*host_names* names the hosts by tailnet address, this one by ''; a host without a name shows its address.
