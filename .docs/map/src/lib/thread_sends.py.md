# `src/lib/thread_sends.py`

Sends a user's message to an agent thread, first adding what the agent must know before its turn.

Between the browser's send and the engine's turn, the app has things to settle: bring the thread's worktree up to date, tell the agent about a merge conflict, a new folder or a called-off merge, hand over output of commands the user ran, and expand a called skill. This module puts these in front of the user's text in a fixed order and makes sure a failed send does not lose them. The thread send route uses it; messages from the backend itself go to the engine directly.

Consumes:
- The thread's factory workspace (its own git worktree) and pending merge, through `lib.thread_workspaces`
- Command output and widget errors waiting for the next send, through `lib.thread_ui_parts` and `lib.thread_shell`
- The engine: the skill library, the thread's status and the send itself

Provides:
- The id of the turn the message started
- A refusal (`WorkspaceEnded`, `MergeUnderway`) when no turn may start in the workspace
- Failures as the engine's and the factory's own exceptions

Invariants:
- An expanded skill comes first in the message: the transcript folds a skill only at a message's start
- The merge is called off before the workspace is looked up, so it can no longer start once the message is on its way
- Sync and send run under the workspace's folder lock, so no other sync starts before the turn does
- The worktree is synced only when the message starts a turn: a merge would change the folder under a running one
- Notes of a called-off merge or a new worktree count as told only after a send succeeded

Facts:
- Pending output and conflict are marked told before the send and put back when it raises an `Exception`; a cancelled request is not covered by that
- An unreadable skill library refuses the send before anything is changed; a skill name the library lacks goes out as typed, since the harness may know it
- Even a refused send counts as the user having a say: it already reset the review count and called off a waiting merge

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/thread_shell.py`](thread_shell.py.md)
- [`src/lib/thread_ui_parts.py`](thread_ui_parts.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MERGE_FOLLOWS`](#interface-MERGE_FOLLOWS) | constant | ×0 | ×0 |  | `src/lib/thread_sends.py:36-39` |
| [`send`](#interface-send) | function | ×0 | ×0 | Send *text* after what the agent was not told yet of its workspace and the pending `!` output; the id of its turn. | `src/lib/thread_sends.py:45-64` |

<a id="interface-MERGE_FOLLOWS"></a>

**`MERGE_FOLLOWS`** · `src/lib/thread_sends.py:36-39` · constant · ×0 files · ×0 uses

```python
MERGE_FOLLOWS
```

<a id="interface-send"></a>

**`send`** · `src/lib/thread_sends.py:45-64` · function · ×0 files · ×0 uses

```python
async def send(
    pool: ConnectionPool,
    thread_id: str,
    text: str,
    images: Iterable[engine.ImageRef] = (),
    mode: engine.SendMode = "prompt",
) -> str
```

Send *text* after what the agent was not told yet of its workspace and the pending `!` output; the id of its turn.
