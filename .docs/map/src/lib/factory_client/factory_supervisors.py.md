# `src/lib/factory_client/factory_supervisors.py`

Finds which sessions started a factory wave, which the app marks as supervisors.

Consumes:
- The first line of each wave log under the factory home

Provides:
- The set of supervisor session ids

State:
- The origin per wave log, read once per process

Facts:
- Each call still globs all wave folders

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imports

- [`src/lib/factory_client/factory_changes.py`](factory_changes.py.md)

## Imported by

- [`src/lib/threads/user_threads.py`](../threads/user_threads.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`supervisor_session_ids`](#interface-supervisor_session_ids) | function | ×1 | ×1 | The harness session ids that started a wave; empty without a factory. | `src/lib/factory_client/factory_supervisors.py:24-28` |

<a id="interface-supervisor_session_ids"></a>

**`supervisor_session_ids`** · `src/lib/factory_client/factory_supervisors.py:24-28` · function · ×1 files · ×1 uses

```python
def supervisor_session_ids() -> set[str]
```

The harness session ids that started a wave; empty without a factory.
