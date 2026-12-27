# `src/lib/threads/workspace_follow_ups.py`

Background rounds that finish reviews and merges of thread workspaces, follow targets and park unused ones.

A follow-up is what the backend still does by itself after a review or merge was asked for: hand the review result to the agent, land the branch, have a failed landing fixed and wake the agent afterwards. Every backend worker runs these rounds; a per-thread lock and conditional updates let one of them take each step.

Consumes:
- The stored follow-ups and worktree requests, the engine client and the factory's workspace actions

Provides:
- Pending review, merge and wake steps carried on without a click
- Reports of moved target branches and conflicts told to the opener's agent
- Release of an open workspace whose threads rested and whose folder no process uses

State:
- Per process: the pause before a failed step is tried again, and the last reported tip per repository and target

Facts:
- The stored kind `fix` is the merge itself, `continue` the wake after a landing
- A step found claimed under the lock belonged to a dead worker and is not repeated
- A step that raised is retried without end with a doubling pause up to 60 s; only the first failure logs a traceback
- A wake is tried at most `MAX_WAKE_TRIES` times; one reason to retry is that the factory reports a landing before it frees the slot
- A preview leaves threads it did not create alone

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/factory_client/factory_cli.py`](../factory_client/factory_cli.py.md)
- [`src/lib/factory_client/factory_workspaces.py`](../factory_client/factory_workspaces.py.md)
- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/previews/preview_runtime.py`](../previews/preview_runtime.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/own_threads.py`](own_threads.py.md)
- [`src/lib/threads/spare_threads.py`](spare_threads.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_up_store.py`](workspace_follow_up_store.py.md)
- [`src/lib/threads/workspace_reviews.py`](workspace_reviews.py.md)

## Imported by

- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CONFLICT_HINT`](#interface-CONFLICT_HINT) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:129-132` |
| [`CONFLICT_ONLY`](#interface-CONFLICT_ONLY) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:100-104` |
| [`FIX_REQUEST`](#interface-FIX_REQUEST) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:125-128` |
| [`FOLLOW_SECONDS`](#interface-FOLLOW_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:94` |
| [`MAX_RETRY_SECONDS`](#interface-MAX_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:93` |
| [`MAX_WAKE_TRIES`](#interface-MAX_WAKE_TRIES) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:98` |
| [`MESSAGE_INTERRUPTED`](#interface-MESSAGE_INTERRUPTED) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:133-136` |
| [`MOVE_FAILURE_TRIES`](#interface-MOVE_FAILURE_TRIES) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:99` |
| [`NOTED_TURN`](#interface-NOTED_TURN) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:116-121` |
| [`PARK_AFTER`](#interface-PARK_AFTER) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:96` |
| [`PARK_SECONDS`](#interface-PARK_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:95` |
| [`PLANNED_TURN`](#interface-PLANNED_TURN) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:105-108` |
| [`POLL_SECONDS`](#interface-POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:92` |
| [`REPORT_TURN`](#interface-REPORT_TURN) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:109-115` |
| [`REQUESTED_TURN`](#interface-REQUESTED_TURN) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:122` |
| [`ReportedTips`](#interface-ReportedTips) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:650` |
| [`advance`](#interface-advance) | function | ×0 | ×0 | Take the next step of every pending follow-up and due worktree request no other round is at. | `src/lib/threads/workspace_follow_ups.py:207-211` |
| [`carry_on_forever`](#interface-carry_on_forever) | function | ×0 | ×0 | Advance the pending follow-ups in overlapping rounds, follow the target branches and park unused workspaces. | `src/lib/threads/workspace_follow_ups.py:785-792` |
| [`follow_targets`](#interface-follow_targets) | function | ×0 | ×0 | One round over the open workspaces of this backend's threads. | `src/lib/threads/workspace_follow_ups.py:653-658` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:90` |
| [`park_unused`](#interface-park_unused) | function | ×0 | ×0 | Give back the slot of every workspace of this backend's threads that nobody uses; a failure leaves the others alone. | `src/lib/threads/workspace_follow_ups.py:730-738` |
| [`report_moved_targets`](#interface-report_moved_targets) | function | ×0 | ×0 | Report each target whose tip is not the last reported one; one that fails is tried again in the next round. | `src/lib/threads/workspace_follow_ups.py:661-675` |
| [`tell_conflicts`](#interface-tell_conflicts) | function | ×0 | ×0 | Have each idle agent resolve the conflict the factory recorded; a failure leaves the others alone. | `src/lib/threads/workspace_follow_ups.py:678-684` |

<a id="interface-CONFLICT_HINT"></a>

**`CONFLICT_HINT`** · `src/lib/threads/workspace_follow_ups.py:129-132` · constant · ×0 files · ×0 uses

```python
CONFLICT_HINT
```

<a id="interface-CONFLICT_ONLY"></a>

**`CONFLICT_ONLY`** · `src/lib/threads/workspace_follow_ups.py:100-104` · constant · ×0 files · ×0 uses

```python
CONFLICT_ONLY
```

<a id="interface-FIX_REQUEST"></a>

**`FIX_REQUEST`** · `src/lib/threads/workspace_follow_ups.py:125-128` · constant · ×0 files · ×0 uses

```python
FIX_REQUEST
```

<a id="interface-FOLLOW_SECONDS"></a>

**`FOLLOW_SECONDS`** · `src/lib/threads/workspace_follow_ups.py:94` · constant · ×0 files · ×0 uses

```python
FOLLOW_SECONDS
```

<a id="interface-MAX_RETRY_SECONDS"></a>

**`MAX_RETRY_SECONDS`** · `src/lib/threads/workspace_follow_ups.py:93` · constant · ×0 files · ×0 uses

```python
MAX_RETRY_SECONDS
```

<a id="interface-MAX_WAKE_TRIES"></a>

**`MAX_WAKE_TRIES`** · `src/lib/threads/workspace_follow_ups.py:98` · constant · ×0 files · ×0 uses

```python
MAX_WAKE_TRIES
```

<a id="interface-MESSAGE_INTERRUPTED"></a>

**`MESSAGE_INTERRUPTED`** · `src/lib/threads/workspace_follow_ups.py:133-136` · constant · ×0 files · ×0 uses

```python
MESSAGE_INTERRUPTED
```

<a id="interface-MOVE_FAILURE_TRIES"></a>

**`MOVE_FAILURE_TRIES`** · `src/lib/threads/workspace_follow_ups.py:99` · constant · ×0 files · ×0 uses

```python
MOVE_FAILURE_TRIES
```

<a id="interface-NOTED_TURN"></a>

**`NOTED_TURN`** · `src/lib/threads/workspace_follow_ups.py:116-121` · constant · ×0 files · ×0 uses

```python
NOTED_TURN
```

<a id="interface-PARK_AFTER"></a>

**`PARK_AFTER`** · `src/lib/threads/workspace_follow_ups.py:96` · constant · ×0 files · ×0 uses

```python
PARK_AFTER
```

<a id="interface-PARK_SECONDS"></a>

**`PARK_SECONDS`** · `src/lib/threads/workspace_follow_ups.py:95` · constant · ×0 files · ×0 uses

```python
PARK_SECONDS
```

<a id="interface-PLANNED_TURN"></a>

**`PLANNED_TURN`** · `src/lib/threads/workspace_follow_ups.py:105-108` · constant · ×0 files · ×0 uses

```python
PLANNED_TURN
```

<a id="interface-POLL_SECONDS"></a>

**`POLL_SECONDS`** · `src/lib/threads/workspace_follow_ups.py:92` · constant · ×0 files · ×0 uses

```python
POLL_SECONDS
```

<a id="interface-REPORT_TURN"></a>

**`REPORT_TURN`** · `src/lib/threads/workspace_follow_ups.py:109-115` · constant · ×0 files · ×0 uses

```python
REPORT_TURN
```

<a id="interface-REQUESTED_TURN"></a>

**`REQUESTED_TURN`** · `src/lib/threads/workspace_follow_ups.py:122` · constant · ×0 files · ×0 uses

```python
REQUESTED_TURN
```

<a id="interface-ReportedTips"></a>

**`ReportedTips`** · `src/lib/threads/workspace_follow_ups.py:650` · constant · ×0 files · ×0 uses

```python
ReportedTips
```

<a id="interface-advance"></a>

**`advance`** · `src/lib/threads/workspace_follow_ups.py:207-211` · function · ×0 files · ×0 uses

```python
async def advance(pool: ConnectionPool) -> None
```

Take the next step of every pending follow-up and due worktree request no other round is at.

<a id="interface-carry_on_forever"></a>

**`carry_on_forever`** · `src/lib/threads/workspace_follow_ups.py:785-792` · function · ×0 files · ×0 uses

```python
async def carry_on_forever(pool: ConnectionPool) -> None
```

Advance the pending follow-ups in overlapping rounds, follow the target branches and park unused workspaces.

<a id="interface-follow_targets"></a>

**`follow_targets`** · `src/lib/threads/workspace_follow_ups.py:653-658` · function · ×0 files · ×0 uses

```python
async def follow_targets(pool: ConnectionPool, reported: ReportedTips) -> None
```

One round over the open workspaces of this backend's threads.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/workspace_follow_ups.py:90` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-park_unused"></a>

**`park_unused`** · `src/lib/threads/workspace_follow_ups.py:730-738` · function · ×0 files · ×0 uses

```python
async def park_unused(pool: ConnectionPool) -> None
```

Give back the slot of every workspace of this backend's threads that nobody uses; a failure leaves the others alone.

<a id="interface-report_moved_targets"></a>

**`report_moved_targets`** · `src/lib/threads/workspace_follow_ups.py:661-675` · function · ×0 files · ×0 uses

```python
async def report_moved_targets(workspaces: list[RestingWorkspace], reported: ReportedTips) -> None
```

Report each target whose tip is not the last reported one; one that fails is tried again in the next round.

<a id="interface-tell_conflicts"></a>

**`tell_conflicts`** · `src/lib/threads/workspace_follow_ups.py:678-684` · function · ×0 files · ×0 uses

```python
async def tell_conflicts(pool: ConnectionPool, workspaces: list[RestingWorkspace]) -> None
```

Have each idle agent resolve the conflict the factory recorded; a failure leaves the others alone.
