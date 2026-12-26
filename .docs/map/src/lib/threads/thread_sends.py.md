# `src/lib/threads/thread_sends.py`

A user's message or harness command to an agent thread with everything gigachad does before its turn.

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/thread_shell.py`](thread_shell.py.md)
- [`src/lib/threads/thread_ui_parts.py`](thread_ui_parts.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_up_store.py`](workspace_follow_up_store.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/thread_feed.py`](../../backend/thread_feed.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MERGE_FOLLOWS`](#interface-MERGE_FOLLOWS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_sends.py:50-53` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/thread_sends.py:48` |
| [`run_command`](#interface-run_command) | function | ×0 | ×0 | Run harness command *name* where the thread's next turn belongs; `WorkspaceEnded` after a release. | `src/lib/threads/thread_sends.py:80-83` |
| [`send`](#interface-send) | function | ×0 | ×0 | Send *text* after what the agent was not told yet of its workspace and the pending `!` output; the id of its turn. | `src/lib/threads/thread_sends.py:66-77` |
| [`take_back`](#interface-take_back) | function | ×0 | ×0 | A message still waiting, taken off the queue, to be changed and sent again: without what `send` adds anew. | `src/lib/threads/thread_sends.py:86-96` |
| [`typed_texts`](#interface-typed_texts) | function | ×0 | ×0 | Messages sent to a running turn as the user knows them, without the notes and the `!` output `send` added. | `src/lib/threads/thread_sends.py:132-137` |

<a id="interface-MERGE_FOLLOWS"></a>

**`MERGE_FOLLOWS`** · `src/lib/threads/thread_sends.py:50-53` · constant · ×0 files · ×0 uses

```python
MERGE_FOLLOWS
```

<a id="interface-log"></a>

**`log`** · `src/lib/threads/thread_sends.py:48` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-run_command"></a>

**`run_command`** · `src/lib/threads/thread_sends.py:80-83` · function · ×0 files · ×0 uses

```python
async def run_command(pool: ConnectionPool, thread_id: str, name: str, args: str) -> None
```

Run harness command *name* where the thread's next turn belongs; `WorkspaceEnded` after a release.

<a id="interface-send"></a>

**`send`** · `src/lib/threads/thread_sends.py:66-77` · function · ×0 files · ×0 uses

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

**`take_back`** · `src/lib/threads/thread_sends.py:86-96` · function · ×0 files · ×0 uses

```python
async def take_back(pool: ConnectionPool, thread_id: str, message_id: str) -> engine.TakenBackMessage
```

A message still waiting, taken off the queue, to be changed and sent again: without what `send` adds anew.

The `!` output that went with it goes with the next send, also when the message is dropped.

The engine ends the message's turn as interrupted, so a merge that waited for it waits for the thread's latest turn.
A merge never waits for the message of a reading session, and goes on as it was.
`SessionBusy`, with the message still waiting, while another send is at work.

<a id="interface-typed_texts"></a>

**`typed_texts`** · `src/lib/threads/thread_sends.py:132-137` · function · ×0 files · ×0 uses

```python
async def typed_texts(pool: ConnectionPool, thread_id: str, texts: list[str]) -> list[str]
```

Messages sent to a running turn as the user knows them, without the notes and the `!` output `send` added.
