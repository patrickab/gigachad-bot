# `src/lib/workspace_follow_ups.py`

Carries on by itself what a click on Review or Merge started (contract workspace-follow-ups).

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/factory_cli.py`](factory_cli.py.md)
- [`src/lib/thread_sends.py`](thread_sends.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BRIEF_REQUEST`](#interface-BRIEF_REQUEST) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:50-54` |
| [`BRIEF_TIME_LIMIT`](#interface-BRIEF_TIME_LIMIT) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:49` |
| [`FIX_REQUEST`](#interface-FIX_REQUEST) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:55-58` |
| [`IsForeignThread`](#interface-IsForeignThread) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:63` |
| [`POLL_SECONDS`](#interface-POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:47` |
| [`advance`](#interface-advance) | function | ×0 | ×0 | Take the next step of every pending follow-up no other round is at. | `src/lib/workspace_follow_ups.py:66-70` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:45` |
| [`start`](#interface-start) | function | ×0 | ×0 | Advance the pending follow-ups in the background, for the backend's lifetime. | `src/lib/workspace_follow_ups.py:283-286` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:289-295` |

<a id="interface-BRIEF_REQUEST"></a>

**`BRIEF_REQUEST`** · `src/lib/workspace_follow_ups.py:50-54` · constant · ×0 files · ×0 uses

```python
BRIEF_REQUEST
```

<a id="interface-BRIEF_TIME_LIMIT"></a>

**`BRIEF_TIME_LIMIT`** · `src/lib/workspace_follow_ups.py:49` · constant · ×0 files · ×0 uses

```python
BRIEF_TIME_LIMIT
```

<a id="interface-FIX_REQUEST"></a>

**`FIX_REQUEST`** · `src/lib/workspace_follow_ups.py:55-58` · constant · ×0 files · ×0 uses

```python
FIX_REQUEST
```

<a id="interface-IsForeignThread"></a>

**`IsForeignThread`** · `src/lib/workspace_follow_ups.py:63` · constant · ×0 files · ×0 uses

```python
IsForeignThread
```

<a id="interface-POLL_SECONDS"></a>

**`POLL_SECONDS`** · `src/lib/workspace_follow_ups.py:47` · constant · ×0 files · ×0 uses

```python
POLL_SECONDS
```

<a id="interface-advance"></a>

**`advance`** · `src/lib/workspace_follow_ups.py:66-70` · function · ×0 files · ×0 uses

```python
async def advance(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None
```

Take the next step of every pending follow-up no other round is at.

<a id="interface-log"></a>

**`log`** · `src/lib/workspace_follow_ups.py:45` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/workspace_follow_ups.py:283-286` · function · ×0 files · ×0 uses

```python
def start(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None
```

Advance the pending follow-ups in the background, for the backend's lifetime.

<a id="interface-stop"></a>

**`stop`** · `src/lib/workspace_follow_ups.py:289-295` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```
