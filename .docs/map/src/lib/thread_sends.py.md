# `src/lib/thread_sends.py`

Sends a user's message to an agent thread, first adding what the agent must know before its turn.

Between the browser's send and the engine's turn, the app has things to settle: bring the thread's worktree up to date, tell the agent about a merge conflict, a new folder or a merge about to follow, hand over output of commands the user ran, and expand a called skill. This module adds these to the user's text in a fixed order and makes sure a failed send does not lose them. The thread send route uses it; messages from the backend itself go to the engine directly.

Consumes:
- The thread's factory workspace (its own git worktree), pending merge and planned turn, through `lib.thread_workspaces`
- Output waiting for the next send, through `lib.thread_ui_parts` and `lib.thread_shell`
- The engine: the skill library, the thread's status and the send itself

Provides:
- The id of the turn the message started
- A refusal (`WorkspaceEnded`, `MergeUnderway`) when no turn may start in the workspace
- Failures as the engine's and the factory's own exceptions

Invariants:
- An expanded skill comes first in the message: the transcript folds a skill only at a message's start
- A scheduled merge is paused right before the send and always resumed after it: it then waits for the message's turn, or for its earlier turn when the send failed
- The worktree is synced only when the message starts a turn: a merge would change the folder under a running one
- The note of a new worktree counts as told only after a send succeeded
- A user's message takes the place of the turn that would wake the agent after a landing, even when the send is then refused
- The message is sent only under the folder's lock and only while the thread is still bound to that open workspace, else it goes on in the workspace that follows

Facts:
- Order of the text: skill, new worktree, conflict, command output, the user's text, then the note on how to hold a coming merge
- The transcript's text differs from what the user typed: a called skill's name is replaced by its content, so a search for the typed text does not find the message
- The note on a coming merge stands after the user's text, although the header comment says it leads it
- The planned turn is dropped twice, before and after the workspace is read: that read may be the first to notice the landing, which creates the planned turn
- A send that does not get the folder's lock is refused with a request to send again
- Pending output and conflict are marked told before the send and put back when it raises an `Exception`, also when the engine took the message and only its answer was lost; a cancelled request is not covered by that
- An unreadable skill library refuses the send before anything is changed; a skill name the library lacks goes out as typed, since the harness may know it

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
| [`MERGE_FOLLOWS`](#interface-MERGE_FOLLOWS) | constant | ×0 | ×0 |  | `src/lib/thread_sends.py:38-41` |
| [`send`](#interface-send) | function | ×0 | ×0 | Send *text* after what the agent was not told yet of its workspace and the pending `!` output; the id of its turn. | `src/lib/thread_sends.py:47-64` |

<a id="interface-MERGE_FOLLOWS"></a>

**`MERGE_FOLLOWS`** · `src/lib/thread_sends.py:38-41` · constant · ×0 files · ×0 uses

```python
MERGE_FOLLOWS
```

<a id="interface-send"></a>

**`send`** · `src/lib/thread_sends.py:47-64` · function · ×0 files · ×0 uses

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
