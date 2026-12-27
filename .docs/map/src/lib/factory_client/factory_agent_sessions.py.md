# `src/lib/factory_client/factory_agent_sessions.py`

Where the factory records an agent's session: its own file and the engine threads it ran as.

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imports

- [`src/lib/factory_client/factory_changes.py`](factory_changes.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RecordedSession`](#interface-RecordedSession) | class | ×0 | ×0 | `own_file` is the session's file in its folder, None when the role writes none or not yet. | `src/lib/factory_client/factory_agent_sessions.py:26-30` |
| [`recorded_session`](#interface-recorded_session) | function | ×0 | ×0 | The factory's session *session_id*, None when no launch records it. | `src/lib/factory_client/factory_agent_sessions.py:33-41` |

<a id="interface-RecordedSession"></a>

**`RecordedSession`** · `src/lib/factory_client/factory_agent_sessions.py:26-30` · class · ×0 files · ×0 uses

```python
class RecordedSession
```

`own_file` is the session's file in its folder, None when the role writes none or not yet.

<a id="interface-recorded_session"></a>

**`recorded_session`** · `src/lib/factory_client/factory_agent_sessions.py:33-41` · function · ×0 files · ×0 uses

```python
def recorded_session(session_id: str) -> RecordedSession | None
```

The factory's session *session_id*, None when no launch records it.
