# `src/lib/workspace_follow_ups.py`

Carries on by itself what a review or merge started, by the agent's tools or a click (contract workspace-follow-ups).

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/factory_cli.py`](factory_cli.py.md)
- [`src/lib/git.py`](git.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CONFLICT_HINT`](#interface-CONFLICT_HINT) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:79-82` |
| [`CONFLICT_ONLY`](#interface-CONFLICT_ONLY) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:68-72` |
| [`FIX_REQUEST`](#interface-FIX_REQUEST) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:75-78` |
| [`FOLLOW_SECONDS`](#interface-FOLLOW_SECONDS) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:67` |
| [`IsForeignThread`](#interface-IsForeignThread) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:95` |
| [`POLL_SECONDS`](#interface-POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:66` |
| [`ReportedTips`](#interface-ReportedTips) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:355` |
| [`advance`](#interface-advance) | function | ×0 | ×0 | Take the next step of every pending follow-up no other round is at. | `src/lib/workspace_follow_ups.py:98-102` |
| [`follow_targets`](#interface-follow_targets) | function | ×0 | ×0 | One round over the open workspaces of this backend's threads. | `src/lib/workspace_follow_ups.py:358-363` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:64` |
| [`report_moved_targets`](#interface-report_moved_targets) | function | ×0 | ×0 | Report each target whose tip is not the last reported one; one that fails is tried again in the next round. | `src/lib/workspace_follow_ups.py:366-380` |
| [`start`](#interface-start) | function | ×0 | ×0 | Advance the pending follow-ups and follow the target branches in the background, for the backend's lifetime. | `src/lib/workspace_follow_ups.py:449-452` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:455-461` |
| [`tell_conflicts`](#interface-tell_conflicts) | function | ×0 | ×0 | Have each idle agent resolve the conflict the factory recorded; a failure leaves the others alone. | `src/lib/workspace_follow_ups.py:383-399` |

<a id="interface-CONFLICT_HINT"></a>

**`CONFLICT_HINT`** · `src/lib/workspace_follow_ups.py:79-82` · constant · ×0 files · ×0 uses

```python
CONFLICT_HINT
```

<a id="interface-CONFLICT_ONLY"></a>

**`CONFLICT_ONLY`** · `src/lib/workspace_follow_ups.py:68-72` · constant · ×0 files · ×0 uses

```python
CONFLICT_ONLY
```

<a id="interface-FIX_REQUEST"></a>

**`FIX_REQUEST`** · `src/lib/workspace_follow_ups.py:75-78` · constant · ×0 files · ×0 uses

```python
FIX_REQUEST
```

<a id="interface-FOLLOW_SECONDS"></a>

**`FOLLOW_SECONDS`** · `src/lib/workspace_follow_ups.py:67` · constant · ×0 files · ×0 uses

```python
FOLLOW_SECONDS
```

<a id="interface-IsForeignThread"></a>

**`IsForeignThread`** · `src/lib/workspace_follow_ups.py:95` · constant · ×0 files · ×0 uses

```python
IsForeignThread
```

<a id="interface-POLL_SECONDS"></a>

**`POLL_SECONDS`** · `src/lib/workspace_follow_ups.py:66` · constant · ×0 files · ×0 uses

```python
POLL_SECONDS
```

<a id="interface-ReportedTips"></a>

**`ReportedTips`** · `src/lib/workspace_follow_ups.py:355` · constant · ×0 files · ×0 uses

```python
ReportedTips
```

<a id="interface-advance"></a>

**`advance`** · `src/lib/workspace_follow_ups.py:98-102` · function · ×0 files · ×0 uses

```python
async def advance(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None
```

Take the next step of every pending follow-up no other round is at.

<a id="interface-follow_targets"></a>

**`follow_targets`** · `src/lib/workspace_follow_ups.py:358-363` · function · ×0 files · ×0 uses

```python
async def follow_targets(pool: ConnectionPool, is_foreign_thread: IsForeignThread, reported: ReportedTips) -> None
```

One round over the open workspaces of this backend's threads.

<a id="interface-log"></a>

**`log`** · `src/lib/workspace_follow_ups.py:64` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-report_moved_targets"></a>

**`report_moved_targets`** · `src/lib/workspace_follow_ups.py:366-380` · function · ×0 files · ×0 uses

```python
async def report_moved_targets(workspaces: list[RestingWorkspace], reported: ReportedTips) -> None
```

Report each target whose tip is not the last reported one; one that fails is tried again in the next round.

<a id="interface-start"></a>

**`start`** · `src/lib/workspace_follow_ups.py:449-452` · function · ×0 files · ×0 uses

```python
def start(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None
```

Advance the pending follow-ups and follow the target branches in the background, for the backend's lifetime.

<a id="interface-stop"></a>

**`stop`** · `src/lib/workspace_follow_ups.py:455-461` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-tell_conflicts"></a>

**`tell_conflicts`** · `src/lib/workspace_follow_ups.py:383-399` · function · ×0 files · ×0 uses

```python
async def tell_conflicts(pool: ConnectionPool, workspaces: list[RestingWorkspace]) -> None
```

Have each idle agent resolve the conflict the factory recorded; a failure leaves the others alone.
