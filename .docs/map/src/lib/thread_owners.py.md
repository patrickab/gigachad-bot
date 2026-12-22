# `src/lib/thread_owners.py`

Which user owns which agent thread: the one authoritative record, the `agent_threads` table.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/factory_sessions.py`](factory_sessions.py.md)
- [`src/lib/thread_configs.py`](thread_configs.py.md)
- [`src/lib/thread_imports.py`](thread_imports.py.md)
- [`src/lib/thread_secrets.py`](thread_secrets.py.md)
- [`src/lib/thread_tool_status.py`](thread_tool_status.py.md)
- [`src/lib/thread_ui_parts.py`](thread_ui_parts.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadNotOwned`](#interface-ThreadNotOwned) | class | ×8 | ×14 | The user does not own the thread, or no such thread is registered. | `src/lib/thread_owners.py:29-30` |
| [`ThreadOwners`](#interface-ThreadOwners) | class | ×6 | ×24 | One user's view of thread ownership. | `src/lib/thread_owners.py:33-137` |

<a id="interface-ThreadNotOwned"></a>

**`ThreadNotOwned`** · `src/lib/thread_owners.py:29-30` · class · ×8 files · ×14 uses

```python
class ThreadNotOwned(LookupError)
```

The user does not own the thread, or no such thread is registered.

<a id="interface-ThreadOwners"></a>

**`ThreadOwners`** · `src/lib/thread_owners.py:33-137` · class · ×6 files · ×24 uses

```python
class ThreadOwners
```

One user's view of thread ownership.
