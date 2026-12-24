# `src/lib/workspace_follow_ups.py`

Background driver that carries an agent workspace's review and merge through to the end without the user stepping in.

A workspace is a separate Git worktree in which a chat thread's agent changes a repository. Once a review or merge is started, this polls the agent factory, hands the review's result or a failed merge back to the agent, and starts the merge when the agent's turn is done. It also reports moved target branches to the factory and has idle agents resolve conflicts a branch sync left. Without it a review's result would wait for the user to pass it on.

Consumes:
- Pending follow-ups on the thread rows, read and moved only through `lib.thread_workspaces`
- The agent factory's workspace calls for listing workspaces and reporting moved targets
- The engine that runs agent threads: injecting context, a thread's status and how a turn ended
- A check from the backend for threads a preview did not create, whose follow-ups it leaves alone

Provides:
- A background task for the backend's lifetime: follow-ups every 2 seconds, target branches every 30 seconds, in every worker
- An approved review is followed by the merge, unless the user wrote since the review started
- A merge that failed on gates or a conflict goes to the agent and is tried again, a limited number of times; then the user is told what still fails

Invariants:
- A step with an effect is claimed in the database before it runs, so it happens at most once across workers and restarts
- Only one worker advances a thread at a time, by a Postgres advisory lock that ends with its process
- A row found in a claimed step under the lock means its worker died there: the effect is never repeated
- A message is offered to the agent again only when the failure proves it did not arrive

State:
- Follow-ups live on the threads' database rows and survive a restart
- The last reported tip of each target branch is kept in memory only, so every worker reports each target once after it starts

Facts:
- What the agent receives is injected context, never a user message
- A sync before telling a review's result is done before the step is claimed, because it can take long and tells the agent nothing
- While the engine is unreachable a waiting merge keeps waiting; any other failure to read the turn counts as a failed turn and calls the merge off
- A landing that failed for a reason no fix can help ends silently here: the workspace's last landing shows it
- A conflict is told only when all threads of the folder are idle, under the folder's lock, which keeps it apart from a message being sent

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
| [`ReportedTips`](#interface-ReportedTips) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:362` |
| [`advance`](#interface-advance) | function | ×0 | ×0 | Take the next step of every pending follow-up no other round is at. | `src/lib/workspace_follow_ups.py:98-102` |
| [`follow_targets`](#interface-follow_targets) | function | ×0 | ×0 | One round over the open workspaces of this backend's threads. | `src/lib/workspace_follow_ups.py:365-370` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:64` |
| [`report_moved_targets`](#interface-report_moved_targets) | function | ×0 | ×0 | Report each target whose tip is not the last reported one; one that fails is tried again in the next round. | `src/lib/workspace_follow_ups.py:373-387` |
| [`start`](#interface-start) | function | ×0 | ×0 | Advance the pending follow-ups and follow the target branches in the background, for the backend's lifetime. | `src/lib/workspace_follow_ups.py:456-459` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/workspace_follow_ups.py:462-468` |
| [`tell_conflicts`](#interface-tell_conflicts) | function | ×0 | ×0 | Have each idle agent resolve the conflict the factory recorded; a failure leaves the others alone. | `src/lib/workspace_follow_ups.py:390-406` |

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

**`ReportedTips`** · `src/lib/workspace_follow_ups.py:362` · constant · ×0 files · ×0 uses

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

**`follow_targets`** · `src/lib/workspace_follow_ups.py:365-370` · function · ×0 files · ×0 uses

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

**`report_moved_targets`** · `src/lib/workspace_follow_ups.py:373-387` · function · ×0 files · ×0 uses

```python
async def report_moved_targets(workspaces: list[RestingWorkspace], reported: ReportedTips) -> None
```

Report each target whose tip is not the last reported one; one that fails is tried again in the next round.

<a id="interface-start"></a>

**`start`** · `src/lib/workspace_follow_ups.py:456-459` · function · ×0 files · ×0 uses

```python
def start(pool: ConnectionPool, is_foreign_thread: IsForeignThread) -> None
```

Advance the pending follow-ups and follow the target branches in the background, for the backend's lifetime.

<a id="interface-stop"></a>

**`stop`** · `src/lib/workspace_follow_ups.py:462-468` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-tell_conflicts"></a>

**`tell_conflicts`** · `src/lib/workspace_follow_ups.py:390-406` · function · ×0 files · ×0 uses

```python
async def tell_conflicts(pool: ConnectionPool, workspaces: list[RestingWorkspace]) -> None
```

Have each idle agent resolve the conflict the factory recorded; a failure leaves the others alone.
