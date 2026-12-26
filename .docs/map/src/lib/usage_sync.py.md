# `src/lib/usage_sync.py`

Copies the token usage records of the user's other hosts, so the usage dashboard counts every machine.

Each host keeps its own database; this background loop pulls the others' records over HTTPS and also answers which of this host's records changed.

Consumes:
- The other hosts' tailnet addresses from `lib.machines`
- The usage tables of `lib.usage_report`
- The other hosts' `GET /api/threads/usage/changes`

Provides:
- Batches of this host's own usage files changed since a position
- Start and stop of the pull loop for the backend lifespan

Invariants:
- Only this host's own records are handed out, never copies
- A batch is stored only if the copy's position did not move meanwhile, so several backend workers can pull side by side

State:
- Per process: the loop's task and the last failure message per host
- Per other host in `usage_hosts`: the feed and change the copy reaches

Facts:
- An unreachable host is logged once per changed message and tried again on the next round
- It is a plain create_task loop with a sleep: an example of a backend background loop without any leader election

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/machines.py`](machines.py.md)
- [`src/lib/usage_report.py`](usage_report.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PULL_SECONDS`](#interface-PULL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/usage_sync.py:28` |
| [`UsageChanges`](#interface-UsageChanges) | class | ×0 | ×0 | The files changed after change `after` up to `change`. `after` is 0 instead of the one asked for when the asking host's… | `src/lib/usage_sync.py:40-48` |
| [`UsageFile`](#interface-UsageFile) | class | ×0 | ×0 | One session file's records, as rows of `usage_report.RECORD_COLUMNS`; none for a file that is gone. | `src/lib/usage_sync.py:33-37` |
| [`changes_after`](#interface-changes_after) | function | ×0 | ×0 | The next batch of this host's own files for a host whose copy reaches change *after* of *feed*. | `src/lib/usage_sync.py:51-76` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/usage_sync.py:26` |
| [`start`](#interface-start) | function | ×0 | ×0 | Follow the other hosts' usage for the backend's lifetime. It only reads from them, so the development backend may too. | `src/lib/usage_sync.py:146-148` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/usage_sync.py:151-155` |
| [`store_changes`](#interface-store_changes) | function | ×0 | ×0 | Take a batch asked for at *position* over; False when another worker moved the copy on meanwhile. | `src/lib/usage_sync.py:86-101` |

<a id="interface-PULL_SECONDS"></a>

**`PULL_SECONDS`** · `src/lib/usage_sync.py:28` · constant · ×0 files · ×0 uses

```python
PULL_SECONDS
```

<a id="interface-UsageChanges"></a>

**`UsageChanges`** · `src/lib/usage_sync.py:40-48` · class · ×0 files · ×0 uses

```python
class UsageChanges(BaseModel)
```

The files changed after change `after` up to `change`. `after` is 0 instead of the one asked for when the asking
host's copy does not continue this feed: it then drops the copy and starts over.

<a id="interface-UsageFile"></a>

**`UsageFile`** · `src/lib/usage_sync.py:33-37` · class · ×0 files · ×0 uses

```python
class UsageFile(BaseModel)
```

One session file's records, as rows of `usage_report.RECORD_COLUMNS`; none for a file that is gone.

<a id="interface-changes_after"></a>

**`changes_after`** · `src/lib/usage_sync.py:51-76` · function · ×0 files · ×0 uses

```python
def changes_after(pool: ConnectionPool, feed: UUID | None, after: int) -> UsageChanges
```

The next batch of this host's own files for a host whose copy reaches change *after* of *feed*.

<a id="interface-log"></a>

**`log`** · `src/lib/usage_sync.py:26` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/usage_sync.py:146-148` · function · ×0 files · ×0 uses

```python
def start(pool: ConnectionPool) -> None
```

Follow the other hosts' usage for the backend's lifetime. It only reads from them, so the development backend may too.

<a id="interface-stop"></a>

**`stop`** · `src/lib/usage_sync.py:151-155` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-store_changes"></a>

**`store_changes`** · `src/lib/usage_sync.py:86-101` · function · ×0 files · ×0 uses

```python
def store_changes(pool: ConnectionPool, host: str, position: tuple[UUID | None, int], changes: UsageChanges) -> bool
```

Take a batch asked for at *position* over; False when another worker moved the copy on meanwhile.
