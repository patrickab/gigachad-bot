# `src/lib/usage_report.py`

Token and cost usage across every harness's session files, for the usage dashboard.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Granularity`](#interface-Granularity) | constant | ×0 | ×0 |  | `src/lib/usage_report.py:43` |
| [`PARSER_VERSION`](#interface-PARSER_VERSION) | constant | ×0 | ×0 |  | `src/lib/usage_report.py:46` |
| [`REFRESH_SECONDS`](#interface-REFRESH_SECONDS) | constant | ×0 | ×0 |  | `src/lib/usage_report.py:242` |
| [`TimeRange`](#interface-TimeRange) | constant | ×0 | ×0 |  | `src/lib/usage_report.py:42` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/usage_report.py:40` |
| [`refresh`](#interface-refresh) | function | ×0 | ×0 | Read the session files that changed since the last refresh and rebuild the days they touch. Blocking. | `src/lib/usage_report.py:367-386` |
| [`start`](#interface-start) | function | ×0 | ×0 | Refresh now and every `REFRESH_SECONDS` in the background, for the backend's lifetime. | `src/lib/usage_report.py:401-404` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/usage_report.py:407-413` |
| [`usage_report`](#interface-usage_report) | function | ×0 | ×0 | The dashboard report for `range_`, from `usage_daily` alone. Blocking: call it off the event loop. | `src/lib/usage_report.py:483-578` |

<a id="interface-Granularity"></a>

**`Granularity`** · `src/lib/usage_report.py:43` · constant · ×0 files · ×0 uses

```python
Granularity
```

<a id="interface-PARSER_VERSION"></a>

**`PARSER_VERSION`** · `src/lib/usage_report.py:46` · constant · ×0 files · ×0 uses

```python
PARSER_VERSION
```

<a id="interface-REFRESH_SECONDS"></a>

**`REFRESH_SECONDS`** · `src/lib/usage_report.py:242` · constant · ×0 files · ×0 uses

```python
REFRESH_SECONDS
```

<a id="interface-TimeRange"></a>

**`TimeRange`** · `src/lib/usage_report.py:42` · constant · ×0 files · ×0 uses

```python
TimeRange
```

<a id="interface-log"></a>

**`log`** · `src/lib/usage_report.py:40` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-refresh"></a>

**`refresh`** · `src/lib/usage_report.py:367-386` · function · ×0 files · ×0 uses

```python
def refresh(pool: ConnectionPool) -> None
```

Read the session files that changed since the last refresh and rebuild the days they touch. Blocking.

One transaction under an advisory lock: concurrent refreshes (backend processes, a forced refresh during the
periodic one) run one after another, and a report never sees records without their daily sums.

<a id="interface-start"></a>

**`start`** · `src/lib/usage_report.py:401-404` · function · ×0 files · ×0 uses

```python
def start(pool: ConnectionPool) -> None
```

Refresh now and every `REFRESH_SECONDS` in the background, for the backend's lifetime.

<a id="interface-stop"></a>

**`stop`** · `src/lib/usage_report.py:407-413` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-usage_report"></a>

**`usage_report`** · `src/lib/usage_report.py:483-578` · function · ×0 files · ×0 uses

```python
def usage_report(pool: ConnectionPool, range_: TimeRange, granularity: Granularity) -> dict[str, Any]
```

The dashboard report for `range_`, from `usage_daily` alone. Blocking: call it off the event loop.
