# `src/lib/assistant/chat_cleanup.py`

Cleans up after deleted chats: their uploads, derived data and sandbox files.

A caller hands it the deletion itself, which records what it released; only after that succeeds are the leftovers removed. The backend's routes that delete chats or projects use it.

Consumes:
- The content package's record of released references and their release
- The sandbox file store, to delete assets no chat uses anymore

Provides:
- Running a deletion off the event loop, then cleaning up what it released and returning its result

Invariants:
- A failing deletion cleans up nothing

Facts:
- A failure with sandbox files is only logged, since the chats are gone by then
- A failure releasing references is not caught: the caller gets the error although the chats are already deleted

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/assistant/sandbox_files.py`](sandbox_files.py.md)
- [`src/lib/content/references.py`](../content/references.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/histories.py`](../../backend/routes/histories.py.md)
- [`src/backend/routes/projects.py`](../../backend/routes/projects.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatCleanup`](#interface-ChatCleanup) | class | ×3 | ×6 |  | `src/lib/assistant/chat_cleanup.py:13-31` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/assistant/chat_cleanup.py:10` |

<a id="interface-ChatCleanup"></a>

**`ChatCleanup`** · `src/lib/assistant/chat_cleanup.py:13-31` · class · ×3 files · ×6 uses

```python
class ChatCleanup
```

<a id="interface-log"></a>

**`log`** · `src/lib/assistant/chat_cleanup.py:10` · constant · ×0 files · ×0 uses

```python
log
```
