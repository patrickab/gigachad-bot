# `src/lib/factory_client/factory_supervisors.py`

Finds which sessions started a factory wave or have a factory scout working for them

Consumes:
- The first line of each wave log under the factory home
- The lock files of session subagents under `scouts/`, checked against `/proc`

Provides:
- The set of supervisor session ids
- The set of session ids a subagent works for now

State:
- The origin per wave log, read once per process; a log that cannot be read yet is tried again

Facts:
- Each call lists the `waves` folder and skips entries with a dot in their name, the runner's files: a wave's id has none
- Asking the factory CLI instead takes over a minute
- A lock holds only while a process with its pid and start time lives

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imports

- [`src/lib/factory_client/factory_changes.py`](factory_changes.py.md)
- [`src/lib/foundation/process_owner.py`](../foundation/process_owner.py.md)

## Imported by

- [`src/lib/threads/user_threads.py`](../threads/user_threads.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sessions_with_subagents`](#interface-sessions_with_subagents) | function | ×1 | ×1 | The sessions a scout works for now, not counting those that work for waves, tasks and plans. | `src/lib/factory_client/factory_supervisors.py:31-34` |
| [`supervisor_session_ids`](#interface-supervisor_session_ids) | function | ×1 | ×1 |  | `src/lib/factory_client/factory_supervisors.py:20-28` |

<a id="interface-sessions_with_subagents"></a>

**`sessions_with_subagents`** · `src/lib/factory_client/factory_supervisors.py:31-34` · function · ×1 files · ×1 uses

```python
def sessions_with_subagents() -> set[str]
```

The sessions a scout works for now, not counting those that work for waves, tasks and plans.

<a id="interface-supervisor_session_ids"></a>

**`supervisor_session_ids`** · `src/lib/factory_client/factory_supervisors.py:20-28` · function · ×1 files · ×1 uses

```python
def supervisor_session_ids() -> set[str]
```
