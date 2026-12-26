# `src/lib/machine_sync/usage_sync.py`

Token usage of the user's other hosts: each host copies the others' records, so the usage dashboard counts them all.

## Directory

- [`src/lib/machine_sync/`](../machine_sync.md)

## Imports

- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/machine_sync/machines.py`](machines.py.md)
- [`src/lib/model_access/usage_report.py`](../model_access/usage_report.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PULL_SECONDS`](#interface-PULL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/machine_sync/usage_sync.py:30` |
| [`UsageChanges`](#interface-UsageChanges) | class | ×0 | ×0 | The files changed after change `after` up to `change`. `after` is 0 instead of the one asked for when the asking host's… | `src/lib/machine_sync/usage_sync.py:42-50` |
| [`UsageFile`](#interface-UsageFile) | class | ×0 | ×0 | One session file's records, as rows of `usage_report.RECORD_COLUMNS`; none for a file that is gone. | `src/lib/machine_sync/usage_sync.py:35-39` |
| [`changes_after`](#interface-changes_after) | function | ×0 | ×0 | The next batch of this host's own files for a host whose copy reaches change *after* of *feed*. | `src/lib/machine_sync/usage_sync.py:53-78` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/machine_sync/usage_sync.py:28` |
| [`pull_forever`](#interface-pull_forever) | function | ×0 | ×0 | Follow the other hosts' usage. It only reads from them, so the development backend may too. | `src/lib/machine_sync/usage_sync.py:139-144` |
| [`store_changes`](#interface-store_changes) | function | ×0 | ×0 | Take a batch asked for at *position* over; False when another worker moved the copy on meanwhile. | `src/lib/machine_sync/usage_sync.py:88-103` |

<a id="interface-PULL_SECONDS"></a>

**`PULL_SECONDS`** · `src/lib/machine_sync/usage_sync.py:30` · constant · ×0 files · ×0 uses

```python
PULL_SECONDS
```

<a id="interface-UsageChanges"></a>

**`UsageChanges`** · `src/lib/machine_sync/usage_sync.py:42-50` · class · ×0 files · ×0 uses

```python
class UsageChanges(BaseModel)
```

The files changed after change `after` up to `change`. `after` is 0 instead of the one asked for when the asking
host's copy does not continue this feed: it then drops the copy and starts over.

<a id="interface-UsageFile"></a>

**`UsageFile`** · `src/lib/machine_sync/usage_sync.py:35-39` · class · ×0 files · ×0 uses

```python
class UsageFile(BaseModel)
```

One session file's records, as rows of `usage_report.RECORD_COLUMNS`; none for a file that is gone.

<a id="interface-changes_after"></a>

**`changes_after`** · `src/lib/machine_sync/usage_sync.py:53-78` · function · ×0 files · ×0 uses

```python
def changes_after(pool: ConnectionPool, feed: UUID | None, after: int) -> UsageChanges
```

The next batch of this host's own files for a host whose copy reaches change *after* of *feed*.

<a id="interface-log"></a>

**`log`** · `src/lib/machine_sync/usage_sync.py:28` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-pull_forever"></a>

**`pull_forever`** · `src/lib/machine_sync/usage_sync.py:139-144` · function · ×0 files · ×0 uses

```python
async def pull_forever(pool: ConnectionPool) -> None
```

Follow the other hosts' usage. It only reads from them, so the development backend may too.

<a id="interface-store_changes"></a>

**`store_changes`** · `src/lib/machine_sync/usage_sync.py:88-103` · function · ×0 files · ×0 uses

```python
def store_changes(pool: ConnectionPool, host: str, position: tuple[UUID | None, int], changes: UsageChanges) -> bool
```

Take a batch asked for at *position* over; False when another worker moved the copy on meanwhile.
