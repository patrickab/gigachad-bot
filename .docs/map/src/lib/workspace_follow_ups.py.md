# `src/lib/workspace_follow_ups.py`

Carries on by itself what a review or merge started, by the agent's tools or a click (contract workspace-follow-ups).

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/factory_cli.py`](factory_cli.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CONFLICT_HINT`](#interface-CONFLICT_HINT) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:58-61` |
| [`FIX_REQUEST`](#interface-FIX_REQUEST) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:54-57` |
| [`IsForeignThread`](#interface-IsForeignThread) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:68` |
| [`POLL_SECONDS`](#interface-POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:51` |
| [`advance`](#interface-advance) | function | ×0 | ×0 | Take the next step of every pending follow-up no other round is at. | `src/lib/workspace_follow_ups.py:71-75` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:49` |
| [`start`](#interface-start) | function | ×0 | ×0 | Advance the pending follow-ups in the background, for the backend's lifetime. | `src/lib/workspace_follow_ups.py:336-339` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:342-348` |

<a id="interface-CONFLICT_HINT"></a>

**`CONFLICT_HINT`** · `src/lib/workspace_follow_ups.py:58-61` · constant · ×0 files · ×0 uses

```python
CONFLICT_HINT
```

<a id="interface-FIX_REQUEST"></a>

**`FIX_REQUEST`** · `src/lib/workspace_follow_ups.py:54-57` · constant · ×0 files · ×0 uses

```python
FIX_REQUEST
```

<a id="interface-IsForeignThread"></a>

**`IsForeignThread`** · `src/lib/workspace_follow_ups.py:68` · constant · ×0 files · ×0 uses

```python
IsForeignThread
```

<a id="interface-POLL_SECONDS"></a>

**`POLL_SECONDS`** · `src/lib/workspace_follow_ups.py:51` · constant · ×0 files · ×0 uses

```python
POLL_SECONDS
```

<a id="interface-advance"></a>

**`advance`** · `src/lib/workspace_follow_ups.py:71-75` · function · ×0 files · ×0 uses

```python
async def advance(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None
```

Take the next step of every pending follow-up no other round is at.

<a id="interface-log"></a>

**`log`** · `src/lib/workspace_follow_ups.py:49` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/workspace_follow_ups.py:336-339` · function · ×0 files · ×0 uses

```python
def start(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None
```

Advance the pending follow-ups in the background, for the backend's lifetime.

<a id="interface-stop"></a>

**`stop`** · `src/lib/workspace_follow_ups.py:342-348` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```
