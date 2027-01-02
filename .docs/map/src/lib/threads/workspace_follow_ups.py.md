# `src/lib/threads/workspace_follow_ups.py`

Background rounds that finish reviews and merges of thread workspaces, follow targets and park unused ones.

After a review, merge or worktree request was asked for, this is what carries it on without a click: it hands the review result to the agent, lands the branch, has a failed landing fixed and wakes the agent afterwards. It also keeps open workspaces up with their target branches and releases those nobody uses.

Consumes:
- The stored follow-ups and worktree requests with their locks and conditional step changes
- The engine client, the factory's workspace actions and the stored review rounds with their disputed findings
- Spare threads' turn placement to wake an agent in a worktree or in the main checkout
- The folder note of thread_workspaces, put before a review result, fix request or conflict text the agent gets

Provides:
- `carry_on_forever`: follow-ups advanced every 2 s, targets followed every 30 s, unused workspaces parked every 10 min
- A review result given to the agent with every finding by id and what to do next, retried until the engine answers
- Up to two agent fixes of a failed landing before the merge is left to the user
- A merge that fails tells the user why and keeps the wake planned after it for the next merge
- Conflicts the factory recorded told to the idle opener's agent
- Release of an open workspace whose threads rested an hour and whose folder no process uses
- A notice to the user once a step failed 8 times in a row; it is then tried every 5 min

Invariants:
- A text sent without a key that the engine may have taken is not sent again
- A review's result goes under the key `review-result:<workspace>:<request_id>`, so an unanswered try stays in step `telling` and is repeated
- A merge starts only after the awaited turn, if any, completed and no session works in the worktree; a message queued for a thread working there holds it back

State:
- Per process: each failing step's count and retry time by thread, and the last reported tip per repository and target

Facts:
- A wake found in `telling` or a merge in `asking` under the lock belonged to a dead worker and is left to the user; a review in `telling` is handed over again
- A result for a running turn is sent outside the continuation lock: the engine answers only after the turn's current step, and the user's messages must get through meanwhile
- A repeated result into a running turn carries the workspace's recorded conflict instead of merging the target in again
- The engine drops a retried result when it holds the earlier try's text, so a retry that was delivered or went unanswered unmarks as told a conflict with a file not marked told before it, to be told again
- A step that raised is retried without end, the pause doubling up to 60 s until the 8th failure; only the first failure logs a traceback
- A wake has 15 tries: a busy session or factory costs one, most other failures use all at once, an unavailable engine costs 5 or 1
- A review that ends without state `done` ends the follow-up: the agent is told nothing and no merge follows
- The target is merged in before the step `telling`, from which on a held merge is not reinstated
- Threads and openers for which `is_foreign_thread` holds are skipped

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/factory_client/factory_cli.py`](../factory_client/factory_cli.py.md)
- [`src/lib/factory_client/factory_workspaces.py`](../factory_client/factory_workspaces.py.md)
- [`src/lib/factory_client/generated_models.py`](../factory_client/generated_models.py.md)
- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/foundation/git_worktree.py`](../foundation/git_worktree.py.md)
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
| [`CONFLICT_HINT`](#interface-CONFLICT_HINT) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:83-86` |
| [`CONFLICT_ONLY`](#interface-CONFLICT_ONLY) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:54-58` |
| [`FIX_REQUEST`](#interface-FIX_REQUEST) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:79-82` |
| [`FOLLOW_SECONDS`](#interface-FOLLOW_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:49` |
| [`MAX_RETRY_SECONDS`](#interface-MAX_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:46` |
| [`MAX_WAKE_TRIES`](#interface-MAX_WAKE_TRIES) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:52` |
| [`MESSAGE_INTERRUPTED`](#interface-MESSAGE_INTERRUPTED) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:87-90` |
| [`MOVE_FAILURE_TRIES`](#interface-MOVE_FAILURE_TRIES) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:53` |
| [`NOTED_TURN`](#interface-NOTED_TURN) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:70-75` |
| [`PARK_AFTER`](#interface-PARK_AFTER) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:51` |
| [`PARK_SECONDS`](#interface-PARK_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:50` |
| [`PLANNED_TURN`](#interface-PLANNED_TURN) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:59-62` |
| [`POLL_SECONDS`](#interface-POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:45` |
| [`REPORT_TURN`](#interface-REPORT_TURN) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:63-69` |
| [`REQUESTED_TURN`](#interface-REQUESTED_TURN) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:76` |
| [`ReportedTips`](#interface-ReportedTips) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:736` |
| [`STUCK_AFTER_FAILURES`](#interface-STUCK_AFTER_FAILURES) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:47` |
| [`STUCK_RETRY_SECONDS`](#interface-STUCK_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:48` |
| [`advance`](#interface-advance) | function | ×0 | ×0 | Take the next step of every pending follow-up and due worktree request, but for those another round is at. | `src/lib/threads/workspace_follow_ups.py:158-164` |
| [`carry_on_forever`](#interface-carry_on_forever) | function | ×0 | ×0 | Advance the pending follow-ups, follow the target branches and park unused workspaces. | `src/lib/threads/workspace_follow_ups.py:875-883` |
| [`follow_targets`](#interface-follow_targets) | function | ×0 | ×0 | Report moved target branches and have recorded conflicts resolved, for this backend's open workspaces. | `src/lib/threads/workspace_follow_ups.py:739-744` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/workspace_follow_ups.py:43` |
| [`park_unused`](#interface-park_unused) | function | ×0 | ×0 | Give back the slot of every workspace of this backend that rested for `PARK_AFTER`; failures are only logged. | `src/lib/threads/workspace_follow_ups.py:818-826` |
| [`report_moved_targets`](#interface-report_moved_targets) | function | ×0 | ×0 | Tell the factory each target whose tip is not in *reported*, and add it there unless that failed. | `src/lib/threads/workspace_follow_ups.py:747-761` |
| [`tell_conflicts`](#interface-tell_conflicts) | function | ×0 | ×0 | Have each idle agent resolve the conflict the factory recorded; failures are only logged. | `src/lib/threads/workspace_follow_ups.py:764-770` |

<a id="interface-CONFLICT_HINT"></a>

**`CONFLICT_HINT`** · `src/lib/threads/workspace_follow_ups.py:83-86` · constant · ×0 files · ×0 uses

```python
CONFLICT_HINT
```

<a id="interface-CONFLICT_ONLY"></a>

**`CONFLICT_ONLY`** · `src/lib/threads/workspace_follow_ups.py:54-58` · constant · ×0 files · ×0 uses

```python
CONFLICT_ONLY
```

<a id="interface-FIX_REQUEST"></a>

**`FIX_REQUEST`** · `src/lib/threads/workspace_follow_ups.py:79-82` · constant · ×0 files · ×0 uses

```python
FIX_REQUEST
```

<a id="interface-FOLLOW_SECONDS"></a>

**`FOLLOW_SECONDS`** · `src/lib/threads/workspace_follow_ups.py:49` · constant · ×0 files · ×0 uses

```python
FOLLOW_SECONDS
```

<a id="interface-MAX_RETRY_SECONDS"></a>

**`MAX_RETRY_SECONDS`** · `src/lib/threads/workspace_follow_ups.py:46` · constant · ×0 files · ×0 uses

```python
MAX_RETRY_SECONDS
```

<a id="interface-MAX_WAKE_TRIES"></a>

**`MAX_WAKE_TRIES`** · `src/lib/threads/workspace_follow_ups.py:52` · constant · ×0 files · ×0 uses

```python
MAX_WAKE_TRIES
```

<a id="interface-MESSAGE_INTERRUPTED"></a>

**`MESSAGE_INTERRUPTED`** · `src/lib/threads/workspace_follow_ups.py:87-90` · constant · ×0 files · ×0 uses

```python
MESSAGE_INTERRUPTED
```

<a id="interface-MOVE_FAILURE_TRIES"></a>

**`MOVE_FAILURE_TRIES`** · `src/lib/threads/workspace_follow_ups.py:53` · constant · ×0 files · ×0 uses

```python
MOVE_FAILURE_TRIES
```

<a id="interface-NOTED_TURN"></a>

**`NOTED_TURN`** · `src/lib/threads/workspace_follow_ups.py:70-75` · constant · ×0 files · ×0 uses

```python
NOTED_TURN
```

<a id="interface-PARK_AFTER"></a>

**`PARK_AFTER`** · `src/lib/threads/workspace_follow_ups.py:51` · constant · ×0 files · ×0 uses

```python
PARK_AFTER
```

<a id="interface-PARK_SECONDS"></a>

**`PARK_SECONDS`** · `src/lib/threads/workspace_follow_ups.py:50` · constant · ×0 files · ×0 uses

```python
PARK_SECONDS
```

<a id="interface-PLANNED_TURN"></a>

**`PLANNED_TURN`** · `src/lib/threads/workspace_follow_ups.py:59-62` · constant · ×0 files · ×0 uses

```python
PLANNED_TURN
```

<a id="interface-POLL_SECONDS"></a>

**`POLL_SECONDS`** · `src/lib/threads/workspace_follow_ups.py:45` · constant · ×0 files · ×0 uses

```python
POLL_SECONDS
```

<a id="interface-REPORT_TURN"></a>

**`REPORT_TURN`** · `src/lib/threads/workspace_follow_ups.py:63-69` · constant · ×0 files · ×0 uses

```python
REPORT_TURN
```

<a id="interface-REQUESTED_TURN"></a>

**`REQUESTED_TURN`** · `src/lib/threads/workspace_follow_ups.py:76` · constant · ×0 files · ×0 uses

```python
REQUESTED_TURN
```

<a id="interface-ReportedTips"></a>

**`ReportedTips`** · `src/lib/threads/workspace_follow_ups.py:736` · constant · ×0 files · ×0 uses

```python
ReportedTips
```

<a id="interface-STUCK_AFTER_FAILURES"></a>

**`STUCK_AFTER_FAILURES`** · `src/lib/threads/workspace_follow_ups.py:47` · constant · ×0 files · ×0 uses

```python
STUCK_AFTER_FAILURES
```

<a id="interface-STUCK_RETRY_SECONDS"></a>

**`STUCK_RETRY_SECONDS`** · `src/lib/threads/workspace_follow_ups.py:48` · constant · ×0 files · ×0 uses

```python
STUCK_RETRY_SECONDS
```

<a id="interface-advance"></a>

**`advance`** · `src/lib/threads/workspace_follow_ups.py:158-164` · function · ×0 files · ×0 uses

```python
async def advance(pool: ConnectionPool) -> None
```

Take the next step of every pending follow-up and due worktree request, but for those another round is at.

<a id="interface-carry_on_forever"></a>

**`carry_on_forever`** · `src/lib/threads/workspace_follow_ups.py:875-883` · function · ×0 files · ×0 uses

```python
async def carry_on_forever(pool: ConnectionPool) -> None
```

Advance the pending follow-ups, follow the target branches and park unused workspaces.

<a id="interface-follow_targets"></a>

**`follow_targets`** · `src/lib/threads/workspace_follow_ups.py:739-744` · function · ×0 files · ×0 uses

```python
async def follow_targets(pool: ConnectionPool, reported: ReportedTips) -> None
```

Report moved target branches and have recorded conflicts resolved, for this backend's open workspaces.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/workspace_follow_ups.py:43` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-park_unused"></a>

**`park_unused`** · `src/lib/threads/workspace_follow_ups.py:818-826` · function · ×0 files · ×0 uses

```python
async def park_unused(pool: ConnectionPool) -> None
```

Give back the slot of every workspace of this backend that rested for `PARK_AFTER`; failures are only logged.

<a id="interface-report_moved_targets"></a>

**`report_moved_targets`** · `src/lib/threads/workspace_follow_ups.py:747-761` · function · ×0 files · ×0 uses

```python
async def report_moved_targets(workspaces: list[RestingWorkspace], reported: ReportedTips) -> None
```

Tell the factory each target whose tip is not in *reported*, and add it there unless that failed.

<a id="interface-tell_conflicts"></a>

**`tell_conflicts`** · `src/lib/threads/workspace_follow_ups.py:764-770` · function · ×0 files · ×0 uses

```python
async def tell_conflicts(pool: ConnectionPool, workspaces: list[RestingWorkspace]) -> None
```

Have each idle agent resolve the conflict the factory recorded; failures are only logged.
