# `src/lib/thread_sends.py`

A message to an agent thread with everything gigachad does before its turn: the one way to send for user and backend.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/thread_shell.py`](thread_shell.py.md)
- [`src/lib/thread_ui_parts.py`](thread_ui_parts.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/lib/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`send`](#interface-send) | function | ×0 | ×0 | Send *text* after what the agent was not told yet of its workspace and the pending `!` output; the id of its turn. | `src/lib/thread_sends.py:30-64` |

<a id="interface-send"></a>

**`send`** · `src/lib/thread_sends.py:30-64` · function · ×0 files · ×0 uses

```python
async def send(
    pool: ConnectionPool,
    thread_id: str,
    text: str,
    images: Iterable[engine.ImageRef] = (),
    mode: engine.SendMode = "prompt",
    *,
    continue_after_landing: bool = True,
) -> str
```

Send *text* after what the agent was not told yet of its workspace and the pending `!` output; the id of its turn.

Without *continue_after_landing* a landed workspace refuses the send like a released one.
