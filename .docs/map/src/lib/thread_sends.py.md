# `src/lib/thread_sends.py`

Sends a user's message or harness command to an agent thread, first settling what must happen before its turn.

Between the browser's send and the engine's turn, the app has things to settle: bring the thread's worktree up to date, tell the agent about a merge conflict, a new folder or a merge about to follow, hand over output of commands the user ran, and expand a called skill. This module adds these to the user's text in a fixed order and makes sure a failed send does not lose them. A harness command (such as compacting) only runs in the place the thread's next turn belongs. The thread routes use it; messages from the backend itself go to the engine directly.

Consumes:
- The thread's factory workspace (its own git worktree), pending merge and planned turn, through `lib.thread_workspaces`
- Output waiting for the next send, through `lib.thread_ui_parts` and `lib.thread_shell`
- The engine: the skill library, the thread's status, the send and the command itself

Provides:
- The id of the turn the message started
- A refusal (`WorkspaceEnded`) when no turn may start now
- Failures as the engine's and the factory's own exceptions

Invariants:
- An expanded skill comes first in the message: the transcript folds a skill only at a message's start
- A scheduled merge is paused right before a send into the worktree and always resumed after it: it then waits for the message's turn, or for its earlier turn when the send failed
- The worktree is synced only when the message starts a turn there: a merge would change the folder under a running one
- A message to a reading session leaves the merge and its follow-up untouched
- The note of a new worktree counts as told only after a send succeeded
- A user's message takes the place of the turn that would wake the agent after a landing, even when the send is then refused
- Message and command start their turn while `lib.thread_workspaces` holds the thread in the place it chose
- The agent's worktree request counts as done only after the send that carried it succeeded
- A message whose workspace was parked meanwhile goes on in the one that follows; a command is refused after a release

Facts:
- Order of the text: skill, where the agent works or reads, worktree request, conflict, command output, the user's text, then the note on how to hold a coming merge
- The transcript's text differs from what the user typed: a called skill's name is replaced by its content, so a search for the typed text does not find the message
- The note that a session is back in its open worktree is lost when that send fails: nothing stores it
- A send that does not get the folder's lock is refused with a request to send again
- A pending merge does not wait for a command's turn by id, only for the thread to be idle, so the way that turn ends never calls the merge off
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
| [`take_back`](#interface-take_back) | function | ×0 | ×0 | A message still waiting, taken off the queue, to be changed and sent again: without the merge note `send` adds anew. | `src/lib/thread_sends.py:67-82` |
| [`without_merge_note`](#interface-without_merge_note) | function | ×0 | ×0 | A sent message as the user knows it, without the note on the merge that follows. | `src/lib/thread_sends.py:85-87` |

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

<a id="interface-take_back"></a>

**`take_back`** · `src/lib/thread_sends.py:67-82` · function · ×0 files · ×0 uses

```python
async def take_back(pool: ConnectionPool, thread_id: str, message_id: str) -> engine.TakenBackMessage
```

A message still waiting, taken off the queue, to be changed and sent again: without the merge note `send` adds anew.

The engine ends the message's turn as interrupted, so a merge that waited for it waits for the thread's latest turn.

<a id="interface-without_merge_note"></a>

**`without_merge_note`** · `src/lib/thread_sends.py:85-87` · function · ×0 files · ×0 uses

```python
def without_merge_note(text: str) -> str
```

A sent message as the user knows it, without the note on the merge that follows.
