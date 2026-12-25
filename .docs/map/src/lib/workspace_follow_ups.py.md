# `src/lib/workspace_follow_ups.py`

Background driver that carries an agent workspace's review and merge through to the end without the user stepping in.

A workspace is a separate Git worktree in which a chat thread's agent changes a repository. Once a review or merge is started, this polls the agent factory, hands the review's result or a failed merge back to the agent, starts the merge when the agent's turn is done, and wakes the agent afterwards to go on with planned work, to report, or in a worktree it asked for while it was reading the main checkout. It also reports moved target branches to the factory, has idle agents resolve conflicts a branch sync left, and parks workspaces nobody uses. Without it a review's result would wait for the user to pass it on.

Consumes:
- Pending follow-ups and worktree requests on the thread rows, read and moved only through `lib.thread_workspaces`
- The agent factory's call for reporting moved targets; workspaces are read through `lib.thread_workspaces`, which remembers unchanged answers
- The engine that runs agent threads: injecting context, a thread's status, its last change and how a turn ended
- Linux /proc, to tell whether a process works in a folder about to be parked
- A check from the backend for threads a preview did not create, whose follow-ups and workspaces it leaves alone

Provides:
- A background task for the backend's lifetime: follow-ups every 2 seconds, target branches every 30 seconds, parking every 10 minutes, in every worker
- An approved review is followed by the merge once the agent's turn completed, unless the agent held it for the user
- A review that requests changes goes to the agent to fix and review again, or only to tell the user when the agent held the merge; after the last allowed one the user decides
- A merge that failed on gates or a conflict goes to the agent and is tried again, a limited number of times; then the user is told what still fails
- After a merge that followed a review, the agent is woken, unless a message of the user came first: in a fresh workspace when its review request asked for one, else in the repository's main checkout to report on the whole session, with its notes if it left any
- An agent that asked for a worktree is woken there with its task once its turn, the merge and its own follow-up are done
- An open workspace whose threads all rested for an hour gives its slot back; its work stays on its branch, where the next message goes on

Invariants:
- A step with an effect is claimed in the database before it runs, so it happens at most once across workers and restarts
- Only one worker advances a thread at a time, by a Postgres advisory lock that ends with its process
- A row found in a claimed step under the lock means its worker died there or failed unexpectedly: the effect is never repeated
- A reading session is moved back before it is given work in the worktree, never while its reading turn runs
- A review result or the wake-up after a merge is offered to the agent again only when the failure proves it did not arrive
- Opening the fresh workspace happens before the waking step is claimed, since it can take long and doing it again finds it done
- A workspace is parked only under its folder's lock, so no message starts a turn in it meanwhile, and never with a follow-up, a conflict or a process working in the folder
- A merge that waits for a turn of a thread in the worktree starts only once the asking thread's queue is empty and its latest turn completed too, since a queued message's turn may have been stopped halfway

State:
- Follow-ups and worktree requests live on the threads' database rows and survive a restart
- The last reported tip of each target branch is kept in memory only, so every worker reports each target once after it starts
- The pause of each thread's failing step is kept in memory per worker, so a restart tries it at once

Facts:
- An unexpected exception in a review or merge step before the step is claimed leaves the step as it was; it is tried again without a limit, after a pause that doubles from 4 up to 60 seconds, and only the first failure is logged with a traceback; after the claim the step is settled like one whose worker died
- The pause belongs to the exact stored follow-up: one that moved to another step is taken without waiting
- The pause also holds after the cause is gone, so a merge goes on up to 60 seconds after an outage ended
- The queries for pending work are not paused: they run every 2 seconds also while the database is down, with one log line each
- While a review or landing runs, each round reads the workspace, which starts a factory process only on the first read, after a change, every 30 seconds, or when the workspace's record cannot be read
- The follow-up is read again once a review's result is about to be told: a hold set or lifted until then decides what the text says about the merge
- What the agent receives is injected context, never a user message
- A failed wake-up uses up a budget of 15 tries: a busy factory or session costs one, an unreachable engine five when the wake-up opens a worktree, since each such try opened a real one, else one; any other failure ends it and the user is told
- An engine that is down before anything was opened, a text that provably did not reach the agent, or a turn that still runs, costs no try
- The report turn reads the main checkout and takes no workspace slot
- A sync before telling a review's result is done before the step is claimed, because it can take long and tells the agent nothing
- A request to fix a failed merge that cannot be sent is not retried: the user is told and the merge given up
- While a user's message is sent or taken back (step `answering`) nothing is done as long as the thread's continuation lock is held: the send or take-back resumes the merge itself
- A merge still in `answering` once that lock is free lost its worker: it ends with a notice asking the user to start it again, since the agent may have the message and its turn is unknown
- A turn's outcome, also a failed or interrupted one's, comes only once the thread runs no turn, so a turn's end calls the merge off only then
- While the engine is unreachable a waiting merge keeps waiting; any other failure to read the turn it waits for counts as a failed turn and calls the merge off
- A landing that failed for a reason no fix can help ends here, with a notice to the user only when the agent was to be woken after it; the workspace's last landing shows it either way
- A conflict is told on its own only when no session works in the folder, under the folder's lock, which keeps it apart from a message being sent; a review's result or a fix request takes one along without that check
- Each workspace's conflict is read on its own, so one that cannot be read leaves the others alone; one the factory no longer knows is skipped without a log line
- Processes of other users in a folder are not seen, so they do not keep it from being parked
- Queue and latest turn are not looked at when the merge waits for no turn or the asking thread reads the main checkout: a turn stopped there leaves the merge pending

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/factory_cli.py`](factory_cli.py.md)
- [`src/lib/factory_preview.py`](factory_preview.py.md)
- [`src/lib/git.py`](git.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CONFLICT_HINT`](#interface-CONFLICT_HINT) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:132-135` |
| [`CONFLICT_ONLY`](#interface-CONFLICT_ONLY) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:103-107` |
| [`FIX_REQUEST`](#interface-FIX_REQUEST) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:128-131` |
| [`FOLLOW_SECONDS`](#interface-FOLLOW_SECONDS) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:97` |
| [`IsForeignThread`](#interface-IsForeignThread) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:201` |
| [`MAX_RETRY_SECONDS`](#interface-MAX_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:96` |
| [`MAX_WAKE_TRIES`](#interface-MAX_WAKE_TRIES) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:101` |
| [`MESSAGE_INTERRUPTED`](#interface-MESSAGE_INTERRUPTED) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:136-139` |
| [`MOVE_FAILURE_TRIES`](#interface-MOVE_FAILURE_TRIES) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:102` |
| [`NOTED_TURN`](#interface-NOTED_TURN) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:119-124` |
| [`PARK_AFTER`](#interface-PARK_AFTER) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:99` |
| [`PARK_SECONDS`](#interface-PARK_SECONDS) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:98` |
| [`PLANNED_TURN`](#interface-PLANNED_TURN) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:108-111` |
| [`POLL_SECONDS`](#interface-POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:95` |
| [`REPORT_TURN`](#interface-REPORT_TURN) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:112-118` |
| [`REQUESTED_TURN`](#interface-REQUESTED_TURN) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:125` |
| [`ReportedTips`](#interface-ReportedTips) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:649` |
| [`advance`](#interface-advance) | function | ×0 | ×0 | Take the next step of every pending follow-up and due worktree request no other round is at. | `src/lib/workspace_follow_ups.py:214-218` |
| [`follow_targets`](#interface-follow_targets) | function | ×0 | ×0 | One round over the open workspaces of this backend's threads. | `src/lib/workspace_follow_ups.py:652-657` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:93` |
| [`park_unused`](#interface-park_unused) | function | ×0 | ×0 | Give back the slot of every workspace of this backend's threads that nobody uses; a failure leaves the others alone. | `src/lib/workspace_follow_ups.py:734-742` |
| [`report_moved_targets`](#interface-report_moved_targets) | function | ×0 | ×0 | Report each target whose tip is not the last reported one; one that fails is tried again in the next round. | `src/lib/workspace_follow_ups.py:660-674` |
| [`start`](#interface-start) | function | ×0 | ×0 | Advance the pending follow-ups, follow the target branches and park unused workspaces in the background, for the… | `src/lib/workspace_follow_ups.py:805-809` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:812-818` |
| [`tell_conflicts`](#interface-tell_conflicts) | function | ×0 | ×0 | Have each idle agent resolve the conflict the factory recorded; a failure leaves the others alone. | `src/lib/workspace_follow_ups.py:677-683` |

<a id="interface-CONFLICT_HINT"></a>

**`CONFLICT_HINT`** · `src/lib/workspace_follow_ups.py:132-135` · constant · ×0 files · ×0 uses

```python
CONFLICT_HINT
```

<a id="interface-CONFLICT_ONLY"></a>

**`CONFLICT_ONLY`** · `src/lib/workspace_follow_ups.py:103-107` · constant · ×0 files · ×0 uses

```python
CONFLICT_ONLY
```

<a id="interface-FIX_REQUEST"></a>

**`FIX_REQUEST`** · `src/lib/workspace_follow_ups.py:128-131` · constant · ×0 files · ×0 uses

```python
FIX_REQUEST
```

<a id="interface-FOLLOW_SECONDS"></a>

**`FOLLOW_SECONDS`** · `src/lib/workspace_follow_ups.py:97` · constant · ×0 files · ×0 uses

```python
FOLLOW_SECONDS
```

<a id="interface-IsForeignThread"></a>

**`IsForeignThread`** · `src/lib/workspace_follow_ups.py:201` · constant · ×0 files · ×0 uses

```python
IsForeignThread
```

<a id="interface-MAX_RETRY_SECONDS"></a>

**`MAX_RETRY_SECONDS`** · `src/lib/workspace_follow_ups.py:96` · constant · ×0 files · ×0 uses

```python
MAX_RETRY_SECONDS
```

<a id="interface-MAX_WAKE_TRIES"></a>

**`MAX_WAKE_TRIES`** · `src/lib/workspace_follow_ups.py:101` · constant · ×0 files · ×0 uses

```python
MAX_WAKE_TRIES
```

<a id="interface-MESSAGE_INTERRUPTED"></a>

**`MESSAGE_INTERRUPTED`** · `src/lib/workspace_follow_ups.py:136-139` · constant · ×0 files · ×0 uses

```python
MESSAGE_INTERRUPTED
```

<a id="interface-MOVE_FAILURE_TRIES"></a>

**`MOVE_FAILURE_TRIES`** · `src/lib/workspace_follow_ups.py:102` · constant · ×0 files · ×0 uses

```python
MOVE_FAILURE_TRIES
```

<a id="interface-NOTED_TURN"></a>

**`NOTED_TURN`** · `src/lib/workspace_follow_ups.py:119-124` · constant · ×0 files · ×0 uses

```python
NOTED_TURN
```

<a id="interface-PARK_AFTER"></a>

**`PARK_AFTER`** · `src/lib/workspace_follow_ups.py:99` · constant · ×0 files · ×0 uses

```python
PARK_AFTER
```

<a id="interface-PARK_SECONDS"></a>

**`PARK_SECONDS`** · `src/lib/workspace_follow_ups.py:98` · constant · ×0 files · ×0 uses

```python
PARK_SECONDS
```

<a id="interface-PLANNED_TURN"></a>

**`PLANNED_TURN`** · `src/lib/workspace_follow_ups.py:108-111` · constant · ×0 files · ×0 uses

```python
PLANNED_TURN
```

<a id="interface-POLL_SECONDS"></a>

**`POLL_SECONDS`** · `src/lib/workspace_follow_ups.py:95` · constant · ×0 files · ×0 uses

```python
POLL_SECONDS
```

<a id="interface-REPORT_TURN"></a>

**`REPORT_TURN`** · `src/lib/workspace_follow_ups.py:112-118` · constant · ×0 files · ×0 uses

```python
REPORT_TURN
```

<a id="interface-REQUESTED_TURN"></a>

**`REQUESTED_TURN`** · `src/lib/workspace_follow_ups.py:125` · constant · ×0 files · ×0 uses

```python
REQUESTED_TURN
```

<a id="interface-ReportedTips"></a>

**`ReportedTips`** · `src/lib/workspace_follow_ups.py:649` · constant · ×0 files · ×0 uses

```python
ReportedTips
```

<a id="interface-advance"></a>

**`advance`** · `src/lib/workspace_follow_ups.py:214-218` · function · ×0 files · ×0 uses

```python
async def advance(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None
```

Take the next step of every pending follow-up and due worktree request no other round is at.

<a id="interface-follow_targets"></a>

**`follow_targets`** · `src/lib/workspace_follow_ups.py:652-657` · function · ×0 files · ×0 uses

```python
async def follow_targets(pool: ConnectionPool, is_foreign_thread: IsForeignThread, reported: ReportedTips) -> None
```

One round over the open workspaces of this backend's threads.

<a id="interface-log"></a>

**`log`** · `src/lib/workspace_follow_ups.py:93` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-park_unused"></a>

**`park_unused`** · `src/lib/workspace_follow_ups.py:734-742` · function · ×0 files · ×0 uses

```python
async def park_unused(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None
```

Give back the slot of every workspace of this backend's threads that nobody uses; a failure leaves the others alone.

<a id="interface-report_moved_targets"></a>

**`report_moved_targets`** · `src/lib/workspace_follow_ups.py:660-674` · function · ×0 files · ×0 uses

```python
async def report_moved_targets(workspaces: list[RestingWorkspace], reported: ReportedTips) -> None
```

Report each target whose tip is not the last reported one; one that fails is tried again in the next round.

<a id="interface-start"></a>

**`start`** · `src/lib/workspace_follow_ups.py:805-809` · function · ×0 files · ×0 uses

```python
def start(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None
```

Advance the pending follow-ups, follow the target branches and park unused workspaces in the background, for the backend's
lifetime.

<a id="interface-stop"></a>

**`stop`** · `src/lib/workspace_follow_ups.py:812-818` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-tell_conflicts"></a>

**`tell_conflicts`** · `src/lib/workspace_follow_ups.py:677-683` · function · ×0 files · ×0 uses

```python
async def tell_conflicts(pool: ConnectionPool, workspaces: list[RestingWorkspace]) -> None
```

Have each idle agent resolve the conflict the factory recorded; a failure leaves the others alone.
