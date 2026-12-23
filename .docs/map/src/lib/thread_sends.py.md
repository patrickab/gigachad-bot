# `src/lib/thread_sends.py`

A user's message to an agent thread with everything gigachad does before its turn.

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
| [`MERGE_CALLED_OFF`](#interface-MERGE_CALLED_OFF) | constant | ×0 | ×0 |  | `src/lib/thread_sends.py:32-35` |
| [`send`](#interface-send) | function | ×0 | ×0 | Send *text* after what the agent was not told yet of its workspace and the pending `!` output; the id of its turn. | `src/lib/thread_sends.py:38-72` |

<a id="interface-MERGE_CALLED_OFF"></a>

**`MERGE_CALLED_OFF`** · `src/lib/thread_sends.py:32-35` · constant · ×0 files · ×0 uses

```python
MERGE_CALLED_OFF
```

<a id="interface-send"></a>

**`send`** · `src/lib/thread_sends.py:38-72` · function · ×0 files · ×0 uses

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
