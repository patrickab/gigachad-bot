# `src/lib/threads/thread_sends.py`

Sends a user's message or harness command to a thread after everything the app adds before its turn.

Behind the send and command routes and the task scheduler: it expands skills, picks the folder of the turn, syncs the worktree, gives the agent the workspace notes, adds shell output, then hands the message to the engine.

Consumes:
- The engine client, the thread's workspace decisions, stored shell output and widget errors

Provides:
- The turn id of a sent message
- A send with a message key may be repeated: once the thread holds that message it raises `MessageAlreadySent`
- Taking a queued message back as the user typed it
- Restores untold shell output when the engine refuses a send

Facts:
- Workspace notes and the agent's worktree request go as injected context before the message
- Shell output, the skill block and the merge note are part of the message text, so `typed_texts` and take-back strip them again by comparing with the stored parts
- The merge is paused right before the send and resumed with the turn id, also when the send fails
- A message key is taken only with mode `prompt`
- The thread is asked for the key before the skill block is built and again under the workspace lock; a repeat that only the send recognises gives back the shell output it took

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/factory_client/factory_workspaces.py`](../factory_client/factory_workspaces.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/session_log.py`](session_log.py.md)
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
| [`MERGE_FOLLOWS`](#interface-MERGE_FOLLOWS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_sends.py:34-38` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/thread_sends.py:31` |
| [`run_command`](#interface-run_command) | function | ×0 | ×0 | Run a command of the agent program where the thread's next turn belongs; the id of the turn it starts, if any. | `src/lib/threads/thread_sends.py:85-91` |
| [`send`](#interface-send) | function | ×0 | ×0 | Send *text* where the thread's next turn belongs; the id of its turn. | `src/lib/threads/thread_sends.py:62-82` |
| [`take_back`](#interface-take_back) | function | ×0 | ×0 | Take a message that still waits off the queue and answer it as typed, to be changed and sent again. | `src/lib/threads/thread_sends.py:94-101` |
| [`typed_texts`](#interface-typed_texts) | function | ×0 | ×0 | Messages sent to a running turn as the user typed them, without what `send` added. | `src/lib/threads/thread_sends.py:144-149` |

<a id="interface-MERGE_FOLLOWS"></a>

**`MERGE_FOLLOWS`** · `src/lib/threads/thread_sends.py:34-38` · constant · ×0 files · ×0 uses

```python
MERGE_FOLLOWS
```

<a id="interface-log"></a>

**`log`** · `src/lib/threads/thread_sends.py:31` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-run_command"></a>

**`run_command`** · `src/lib/threads/thread_sends.py:85-91` · function · ×0 files · ×0 uses

```python
async def run_command(pool: ConnectionPool, thread_id: str, name: str, args: str) -> str | None
```

Run a command of the agent program where the thread's next turn belongs; the id of the turn it starts, if any.

`WorkspaceEnded` when the turn cannot start there now: the place is gone or stays in use.

<a id="interface-send"></a>

**`send`** · `src/lib/threads/thread_sends.py:62-82` · function · ×0 files · ×0 uses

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

**`take_back`** · `src/lib/threads/thread_sends.py:94-101` · function · ×0 files · ×0 uses

```python
async def take_back(pool: ConnectionPool, thread_id: str, message_id: str) -> engine.TakenBackMessage
```

Take a message that still waits off the queue and answer it as typed, to be changed and sent again.

The `!` output that went with it goes with the next message. `SessionBusy`, with the message still waiting, while
another send is at work.

<a id="interface-typed_texts"></a>

**`typed_texts`** · `src/lib/threads/thread_sends.py:144-149` · function · ×0 files · ×0 uses

```python
async def typed_texts(pool: ConnectionPool, thread_id: str, texts: list[str]) -> list[str]
```

Messages sent to a running turn as the user typed them, without what `send` added.
