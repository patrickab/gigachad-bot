# `src/lib/machine_sync/usage_sync.py`

Copies the other hosts' token usage records, so the usage dashboard counts all of the user's machines.

Each host pulls the changes of the others' own records batch by batch and remembers how far it got. A host that is off keeps counting with what it sent last.

Consumes:
- Other hosts' `/api/threads/usage/changes` endpoint
- The usage report's record columns, lock and copy replacement, and the usage tables

Provides:
- Batches of this host's own changed session files for a peer at a given feed and change
- The loop that follows all other hosts; it only reads from them, so the development backend may run it

Invariants:
- The typed record row is positional and must change together with `usage_report.RECORD_COLUMNS`
- A batch is stored only if the copy is still at the position it was asked for, so parallel workers do not apply it twice

State:
- Per host the feed id and change number its copy reaches, in `usage_hosts`

Facts:
- A different feed id or a position ahead of the newest change restarts the copy from zero and drops the old one
- A batch holds up to 500 files; a file without records means it is gone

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
| [`PULL_SECONDS`](#interface-PULL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/machine_sync/usage_sync.py:25` |
| [`UsageChanges`](#interface-UsageChanges) | class | ×0 | ×0 | The files changed after `after` up to `change`. | `src/lib/machine_sync/usage_sync.py:37-47` |
| [`UsageFile`](#interface-UsageFile) | class | ×0 | ×0 | One session file's records, as rows of `usage_report.RECORD_COLUMNS`; none for a file that is gone. | `src/lib/machine_sync/usage_sync.py:30-34` |
| [`changes_after`](#interface-changes_after) | function | ×0 | ×0 | The next batch of this host's own files for a host whose copy reaches change *after* of *feed*. | `src/lib/machine_sync/usage_sync.py:50-75` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/machine_sync/usage_sync.py:23` |
| [`pull_forever`](#interface-pull_forever) | function | ×0 | ×0 | Follow the other hosts' usage. Only reads from them, so the development backend may too. | `src/lib/machine_sync/usage_sync.py:131-136` |
| [`store_changes`](#interface-store_changes) | function | ×0 | ×0 | Store a batch asked for at *position*; False when another worker moved the copy on meanwhile. | `src/lib/machine_sync/usage_sync.py:85-100` |

<a id="interface-PULL_SECONDS"></a>

**`PULL_SECONDS`** · `src/lib/machine_sync/usage_sync.py:25` · constant · ×0 files · ×0 uses

```python
PULL_SECONDS
```

<a id="interface-UsageChanges"></a>

**`UsageChanges`** · `src/lib/machine_sync/usage_sync.py:37-47` · class · ×0 files · ×0 uses

```python
class UsageChanges(BaseModel)
```

The files changed after `after` up to `change`.

`after` is 0 instead of the one asked for when the asking host has to drop its copy and start over.

<a id="interface-UsageFile"></a>

**`UsageFile`** · `src/lib/machine_sync/usage_sync.py:30-34` · class · ×0 files · ×0 uses

```python
class UsageFile(BaseModel)
```

One session file's records, as rows of `usage_report.RECORD_COLUMNS`; none for a file that is gone.

<a id="interface-changes_after"></a>

**`changes_after`** · `src/lib/machine_sync/usage_sync.py:50-75` · function · ×0 files · ×0 uses

```python
def changes_after(pool: ConnectionPool, feed: UUID | None, after: int) -> UsageChanges
```

The next batch of this host's own files for a host whose copy reaches change *after* of *feed*.

<a id="interface-log"></a>

**`log`** · `src/lib/machine_sync/usage_sync.py:23` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-pull_forever"></a>

**`pull_forever`** · `src/lib/machine_sync/usage_sync.py:131-136` · function · ×0 files · ×0 uses

```python
async def pull_forever(pool: ConnectionPool) -> None
```

Follow the other hosts' usage. Only reads from them, so the development backend may too.

<a id="interface-store_changes"></a>

**`store_changes`** · `src/lib/machine_sync/usage_sync.py:85-100` · function · ×0 files · ×0 uses

```python
def store_changes(pool: ConnectionPool, host: str, position: tuple[UUID | None, int], changes: UsageChanges) -> bool
```

Store a batch asked for at *position*; False when another worker moved the copy on meanwhile.
