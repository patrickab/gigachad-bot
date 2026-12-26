# `src/lib/assistant/chat_cleanup.py`

Release what deleted chats leave behind once a store deletion committed: uploads, derived data, sandbox state.

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/assistant/sandbox_service.py`](sandbox_service.py.md)
- [`src/lib/content/references.py`](../content/references.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/histories.py`](../../backend/routes/histories.py.md)
- [`src/backend/routes/projects.py`](../../backend/routes/projects.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatCleanup`](#interface-ChatCleanup) | class | ×3 | ×6 | Runs a chat-deleting store call, then releases what it deleted and clears each deleted chat's sandbox state. | `src/lib/assistant/chat_cleanup.py:13-39` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/assistant/chat_cleanup.py:10` |

<a id="interface-ChatCleanup"></a>

**`ChatCleanup`** · `src/lib/assistant/chat_cleanup.py:13-39` · class · ×3 files · ×6 uses

```python
class ChatCleanup
```

Runs a chat-deleting store call, then releases what it deleted and clears each deleted chat's sandbox state.

<a id="interface-log"></a>

**`log`** · `src/lib/assistant/chat_cleanup.py:10` · constant · ×0 files · ×0 uses

```python
log
```
