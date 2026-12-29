# `src/lib/factory_client/factory_agent_sessions.py`

Looks up which session file and engine threads the agent factory recorded for one of its agents' sessions.

Consumes:
- The factory's launch logs `<factory home>/agents/*.jsonl`, each line holding a session's `id` and `dir`
- In a session folder, `thread.json` (thread ids by session id) and the session file `*_<session id>.jsonl`

Provides:
- `recorded_session`: the agent's own session file (None when its role writes none, or not yet) and its thread ids, oldest first; None for an unknown session

State:
- Module-level caches of session folders by id and of the launch log sizes already read, for the life of the process

Facts:
- It reads files, so async code must call it in a thread
- Logs are read again only when a session is unknown, and then only those whose size changed, which relies on them being append-only
- Unparsable lines are skipped as still being written; a parsed line without `session` raises `KeyError`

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
