# `src/lib/thread_sends.py`

Sends a user's message or harness command to an agent thread, first settling what must happen before its turn.

Between the browser's send and the engine's turn, the app has things to settle: bring the thread's worktree up to date, tell the agent about a merge conflict, a new folder or a merge about to follow, hand over output of commands the user ran, and expand a called skill. This module adds these to the user's text in a fixed order and, when the send fails, keeps the command output, the conflict and the note of a new worktree for the next one. A harness command (such as compacting) only runs in the place the thread's next turn belongs. It also takes a message still waiting in the engine's queue back, without the notes on a coming merge or a reading session; a called skill and command output stay in its text. The thread routes use it; messages from the backend itself go to the engine directly.

Consumes:
- The thread's factory workspace (its own git worktree), pending merge and planned turn, through `lib.thread_workspaces`
- Output waiting for the next send, through `lib.thread_ui_parts` and `lib.thread_shell`
- The engine: the skill library, the thread's status, the send and the command itself

Provides:
- The id of the turn the message started or went into
- A refusal (`WorkspaceEnded`) when no turn may start now
- Failures as the engine's and the factory's own exceptions
- A queued message taken back, and the text of queued messages, without the notes on a coming merge or a reading session

Invariants:
- An expanded skill comes first in the message: the transcript folds a skill only at a message's start
- A scheduled merge is paused right before a send into the worktree and resumed after it, also when the send failed, unless the worker dies in between: it then waits for the message's turn, or for its earlier turn when the send failed
- The worktree is synced only when the message starts a turn there: a merge would change the folder under a running one
- A message to a reading session does not pause or delay a merge; the turn planned after a landing is dropped all the same
- The note of a new worktree counts as told only after a send succeeded
- A user's message takes the place of the turn that would wake the agent after a landing, even when the send is then refused
- A take-back holds the thread's continuation lock from before the merge is paused until it is resumed; when a send or move keeps the lock, it is refused with the message still queued
- Message and command start their turn while `lib.thread_workspaces` holds the thread in the place it chose
- The agent's worktree request counts as done only after the send that carried it succeeded
- A message whose workspace was parked meanwhile goes on in the one that follows; a command is refused after a release
- A merge is paused before a queued message is taken back, since the engine ends that message's turn as interrupted; it then waits for the thread's latest turn, or as before when the session is reading

Facts:
- Order of the text: skill, where the agent works or reads, worktree request, conflict, command output, the user's text, then the note on how to hold a coming merge
- The transcript's text differs from what the user typed: a called skill's name is replaced by its content, so a search for the typed text does not find the message
- The note that a session is back in its open worktree is lost when that send fails: nothing stores it
- A send that does not get the folder's lock is refused with a request to send again
- A pending merge does not store a command's turn, but one that waits for a turn also heeds the thread's latest one: a command's turn that did not complete calls it off
- Pending output and conflict are marked told before the send and put back when it raises an `Exception`, also when the engine took the message and only its answer was lost; a cancelled request is not covered by that
- An unreadable skill library refuses the send before anything is changed; a skill name the library lacks goes out as typed, since the harness may know it
- The reading note is cut from a queued message by a pattern of its first and last words: rewording `reading_message` in `lib.thread_workspaces` breaks that

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/thread_shell.py`](thread_shell.py.md)
- [`src/lib/thread_ui_parts.py`](thread_ui_parts.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/thread_feed.py`](../backend/thread_feed.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MERGE_FOLLOWS`](#interface-MERGE_FOLLOWS) | constant | ×0 | ×0 |  | `src/lib/thread_sends.py:49-52` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/thread_sends.py:47` |
| [`run_command`](#interface-run_command) | function | ×0 | ×0 | Run harness command *name* where the thread's next turn belongs; `WorkspaceEnded` after a release. | `src/lib/thread_sends.py:79-82` |
| [`send`](#interface-send) | function | ×0 | ×0 | Send *text* after what the agent was not told yet of its workspace and the pending `!` output; the id of its turn. | `src/lib/thread_sends.py:65-76` |
| [`take_back`](#interface-take_back) | function | ×0 | ×0 | A message still waiting, taken off the queue, to be changed and sent again: without what `send` adds anew. | `src/lib/thread_sends.py:85-95` |
| [`typed_texts`](#interface-typed_texts) | function | ×0 | ×0 | Messages sent to a running turn as the user knows them, without the notes and the `!` output `send` added. | `src/lib/thread_sends.py:131-136` |

<a id="interface-MERGE_FOLLOWS"></a>

**`MERGE_FOLLOWS`** · `src/lib/thread_sends.py:49-52` · constant · ×0 files · ×0 uses

```python
MERGE_FOLLOWS
```

<a id="interface-log"></a>

**`log`** · `src/lib/thread_sends.py:47` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-run_command"></a>

**`run_command`** · `src/lib/thread_sends.py:79-82` · function · ×0 files · ×0 uses

```python
async def run_command(pool: ConnectionPool, thread_id: str, name: str, args: str) -> None
```

Run harness command *name* where the thread's next turn belongs; `WorkspaceEnded` after a release.

<a id="interface-send"></a>

**`send`** · `src/lib/thread_sends.py:65-76` · function · ×0 files · ×0 uses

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

**`take_back`** · `src/lib/thread_sends.py:85-95` · function · ×0 files · ×0 uses

```python
async def take_back(pool: ConnectionPool, thread_id: str, message_id: str) -> engine.TakenBackMessage
```

A message still waiting, taken off the queue, to be changed and sent again: without what `send` adds anew.

The `!` output that went with it goes with the next send, also when the message is dropped.

The engine ends the message's turn as interrupted, so a merge that waited for it waits for the thread's latest turn.
A merge never waits for the message of a reading session, and goes on as it was.
`SessionBusy`, with the message still waiting, while another send is at work.

<a id="interface-typed_texts"></a>

**`typed_texts`** · `src/lib/thread_sends.py:131-136` · function · ×0 files · ×0 uses

```python
async def typed_texts(pool: ConnectionPool, thread_id: str, texts: list[str]) -> list[str]
```

Messages sent to a running turn as the user knows them, without the notes and the `!` output `send` added.
