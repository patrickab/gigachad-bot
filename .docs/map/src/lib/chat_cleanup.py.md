# `src/lib/chat_cleanup.py`

Cleans up after deleted chats: their uploads, derived data and sandbox state.

Deleting a chat only removes the chat itself. This wrapper runs the deletion, collects what the deleted chats used, and releases it once the deletion is committed.

Consumes:
- A store call that records the chats and references it deletes in the collector it is given
- The reference tracker, which decides what can go, and the sandbox service

Provides:
- One way to run any chat-deleting operation with its cleanup

Invariants:
- Cleanup runs only after the deletion committed; a failing deletion releases nothing

Facts:
- Sandbox failures are logged and not raised, because the chats are already gone; the reference tracker also logs failures while it releases a deleted chat's uploads and references, so the sandbox cleanup still runs
- Sandbox files the deleted chats showed are released after the chats' sandbox state: a merged branch's records are gone by then, so only the messages name its files

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/references.py`](references.py.md)
- [`src/lib/sandbox_service.py`](sandbox_service.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/histories.py`](../backend/routes/histories.py.md)
- [`src/backend/routes/projects.py`](../backend/routes/projects.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatCleanup`](#interface-ChatCleanup) | class | ×3 | ×6 | Runs a chat-deleting store call, then releases what it deleted and clears each deleted chat's sandbox state. | `src/lib/chat_cleanup.py:13-39` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/chat_cleanup.py:10` |

<a id="interface-ChatCleanup"></a>

**`ChatCleanup`** · `src/lib/chat_cleanup.py:13-39` · class · ×3 files · ×6 uses

```python
class ChatCleanup
```

Runs a chat-deleting store call, then releases what it deleted and clears each deleted chat's sandbox state.

<a id="interface-log"></a>

**`log`** · `src/lib/chat_cleanup.py:10` · constant · ×0 files · ×0 uses

```python
log
```
