# `src/lib/factory_client/factory_agent_sessions.py`

Finds the files and engine threads the factory recorded for an agent's session. Reads files: call it in a thread.

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imports

- [`src/lib/factory_client/factory_changes.py`](factory_changes.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RecordedSession`](#interface-RecordedSession) | class | ×0 | ×0 |  | `src/lib/factory_client/factory_agent_sessions.py:18-20` |
| [`recorded_session`](#interface-recorded_session) | function | ×0 | ×0 |  | `src/lib/factory_client/factory_agent_sessions.py:23-30` |

<a id="interface-RecordedSession"></a>

**`RecordedSession`** · `src/lib/factory_client/factory_agent_sessions.py:18-20` · class · ×0 files · ×0 uses

```python
class RecordedSession
```

<a id="interface-recorded_session"></a>

**`recorded_session`** · `src/lib/factory_client/factory_agent_sessions.py:23-30` · function · ×0 files · ×0 uses

```python
def recorded_session(session_id: str) -> RecordedSession | None
```
