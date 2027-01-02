# `src/lib/threads/thread_sends.py`

Sends messages and commands to agent threads with what the app adds, and takes waiting messages back.

What the user types is not all the agent needs: this expands a called skill, picks the folder of the turn, syncs the worktree, gives the agent workspace notes and adds pending shell output before the message reaches the engine. It also undoes this for a message still waiting in the engine's queue, whether the user takes it back or stops the turn.

Consumes:
- The engine client, the thread's workspace decisions and the merge that follows by itself
- Stored shell output and widget errors waiting for the next message

Provides:
- The turn id of a sent message
- A send with a message key may be repeated: once the thread holds that message it raises `MessageAlreadySent`
- A harness command run where the next turn belongs
- Taking a queued message back as typed, its shell output and widget errors waiting again for the next one
- A stop that first takes every waiting message off the queue, as the engine would drop it, and answers them with why the stop failed, if it did
- A waiting message's text without the notices the app added
- Restores untold shell output when a send fails

Invariants:
- A scheduled merge is paused around a take-back and resumed, so that it does not read the end of the taken message's turn as the agent's

Facts:
- Workspace notes and the agent's worktree request go as injected context before the message
- The skill block, the shell output and the merge notice are part of the message text; stripping for the user takes out the two notices and leaves the skill block
- The merge is paused right before the send and resumed with the turn id, also when the send fails
- A message key is taken only with mode `prompt`
- The thread is asked for the key before the skill block is built and again under the workspace lock; a repeat that only the send recognises gives back the shell output it took
- A stop does not wait for the workspace lock when nothing waits, and empties the queue without it when another send holds it
- A message the engine refuses to give back at a stop comes as its text without images, and is answered only if the stop succeeded
- A failed stop raises when nothing was taken back, else answers the taken messages with the failure

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/factory_client/factory_workspaces.py`](../factory_client/factory_workspaces.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/spare_threads.py`](spare_threads.py.md)
- [`src/lib/threads/thread_shell.py`](thread_shell.py.md)
- [`src/lib/threads/thread_ui_parts.py`](thread_ui_parts.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_up_store.py`](workspace_follow_up_store.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/thread_feed.py`](../../backend/thread_feed.py.md)
- [`src/lib/threads/child_sessions.py`](child_sessions.py.md)
- [`src/lib/threads/limit_resumes.py`](limit_resumes.py.md)
- [`src/lib/threads/task_scheduler.py`](task_scheduler.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Interruption`](#interface-Interruption) | class | ×0 | ×0 | The messages a stop kept from being dropped, and why the turn goes on if it could not be stopped. | `src/lib/threads/thread_sends.py:48-52` |
| [`MERGE_FOLLOWS`](#interface-MERGE_FOLLOWS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_sends.py:34-38` |
| [`interrupt`](#interface-interrupt) | function | ×0 | ×0 | Take back every waiting message, which the engine would drop, then stop the turn. | `src/lib/threads/thread_sends.py:97-109` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/thread_sends.py:31` |
| [`run_command`](#interface-run_command) | function | ×0 | ×0 | Run a command of the agent program where the thread's next turn belongs. | `src/lib/threads/thread_sends.py:78-84` |
| [`send`](#interface-send) | function | ×0 | ×0 | Send *text* where the thread's next turn belongs; the id of its turn. | `src/lib/threads/thread_sends.py:55-75` |
| [`take_back`](#interface-take_back) | function | ×0 | ×0 | Take a message that still waits off the queue and answer it as typed, to be changed and sent again. | `src/lib/threads/thread_sends.py:87-94` |
| [`typed_text`](#interface-typed_text) | function | ×0 | ×0 | A message sent to a running turn as the user typed it, a skill block aside: without the notices `send` added. | `src/lib/threads/thread_sends.py:185-187` |

<a id="interface-Interruption"></a>

**`Interruption`** · `src/lib/threads/thread_sends.py:48-52` · class · ×0 files · ×0 uses

```python
class Interruption(ContractModel)
```

The messages a stop kept from being dropped, and why the turn goes on if it could not be stopped.

<a id="interface-MERGE_FOLLOWS"></a>

**`MERGE_FOLLOWS`** · `src/lib/threads/thread_sends.py:34-38` · constant · ×0 files · ×0 uses

```python
MERGE_FOLLOWS
```

<a id="interface-interrupt"></a>

**`interrupt`** · `src/lib/threads/thread_sends.py:97-109` · function · ×0 files · ×0 uses

```python
async def interrupt(pool: ConnectionPool, thread_id: str) -> Interruption
```

Take back every waiting message, which the engine would drop, then stop the turn.

One the engine refuses to give back comes as its text alone. A failed stop raises only when nothing was taken back.

<a id="interface-log"></a>

**`log`** · `src/lib/threads/thread_sends.py:31` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-run_command"></a>

**`run_command`** · `src/lib/threads/thread_sends.py:78-84` · function · ×0 files · ×0 uses

```python
async def run_command(pool: ConnectionPool, thread_id: str, name: str, args: str) -> None
```

Run a command of the agent program where the thread's next turn belongs.

`WorkspaceEnded` when the turn cannot start there now: the place is gone or stays in use.

<a id="interface-send"></a>

**`send`** · `src/lib/threads/thread_sends.py:55-75` · function · ×0 files · ×0 uses

```python
async def send(
    pool: ConnectionPool,
    thread_id: str,
    text: str,
    images: Iterable[engine.ImageRef] = (),
    mode: engine.SendMode = "prompt",
    message_key: str | None = None,
) -> str
```

Send *text* where the thread's next turn belongs; the id of its turn.

`WorkspaceEnded` when the turn cannot start there now: the place is gone or stays in use.
With a *message_key*, which only mode `prompt` takes, `MessageAlreadySent` when the thread holds that message.

<a id="interface-take_back"></a>

**`take_back`** · `src/lib/threads/thread_sends.py:87-94` · function · ×0 files · ×0 uses

```python
async def take_back(pool: ConnectionPool, thread_id: str, message_id: str) -> engine.TakenBackMessage
```

Take a message that still waits off the queue and answer it as typed, to be changed and sent again.

The `!` output that went with it goes with the next message. `SessionBusy`, with the message still waiting, while
another send is at work.

<a id="interface-typed_text"></a>

**`typed_text`** · `src/lib/threads/thread_sends.py:185-187` · function · ×0 files · ×0 uses

```python
def typed_text(message: str) -> str
```

A message sent to a running turn as the user typed it, a skill block aside: without the notices `send` added.
