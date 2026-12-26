# `src/lib/thread_configs.py`

Stores each agent thread's role and the settings in which it differs from the defaults.

genai-host, the service that runs the agents, combines this record with the role file and the defaults before it passes a message, a command or injected text to a thread that runs no turn. The backend only stores the record and never works out the result itself.

Consumes:
- The thread ownership table: a thread must be registered before its record exists
- harness-bridge's format for thread deviations, of which this is a subset

Provides:
- Creation that never overwrites an existing record and tells whether it stored one
- Pinning a model, and swapping or dropping the context files of one directory
- The record in the form genai-host reads

Invariants:
- This is the only writer of the thread_configs table
- Unknown setting names are refused
- Only settings the thread sets are stored; an empty record follows the defaults

State:
- One row per thread in thread_configs, removed with the thread's ownership row

Facts:
- Thread ownership is not checked here: callers must do it
- Stored JSON uses camelCase names while Python code uses snake_case
- Changing the model keeps the harness, and clears the pinned thinking level when the new choice has none
- Replacing a context file with none only removes the ones under the directory, as after a workspace ended
- Updates to a thread without a record do nothing and raise no error

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/user_threads.py`](user_threads.py.md)
- [`src/lib/workbench/chats.py`](workbench/chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Deviations`](#interface-Deviations) | class | ×5 | ×8 | A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`. | `src/lib/thread_configs.py:41-64` |
| [`ThreadConfig`](#interface-ThreadConfig) | class | ×4 | ×9 | A thread's role (file `roles/&lt;role>.role.md`) and its deviations. | `src/lib/thread_configs.py:67-73` |
| [`ThreadConfigs`](#interface-ThreadConfigs) | class | ×4 | ×10 | The configuration record of every thread; callers check thread ownership themselves. | `src/lib/thread_configs.py:76-137` |
| [`ROLE_NAME_PATTERN`](#interface-ROLE_NAME_PATTERN) | constant | ×1 | ×1 |  | `src/lib/thread_configs.py:29` |
| [`RoleName`](#interface-RoleName) | constant | ×1 | ×1 |  | `src/lib/thread_configs.py:30` |
| [`HiddenItems`](#interface-HiddenItems) | class | ×0 | ×0 | What a thread hides of its resolved definition. | `src/lib/thread_configs.py:33-38` |

<a id="interface-Deviations"></a>

**`Deviations`** · `src/lib/thread_configs.py:41-64` · class · ×5 files · ×8 uses

```python
class Deviations(BaseModel)
```

A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`.

<a id="interface-ThreadConfig"></a>

**`ThreadConfig`** · `src/lib/thread_configs.py:67-73` · class · ×4 files · ×9 uses

```python
class ThreadConfig(BaseModel)
```

A thread's role (file `roles/<role>.role.md`) and its deviations.

<a id="interface-ThreadConfigs"></a>

**`ThreadConfigs`** · `src/lib/thread_configs.py:76-137` · class · ×4 files · ×10 uses

```python
class ThreadConfigs
```

The configuration record of every thread; callers check thread ownership themselves.

<a id="interface-ROLE_NAME_PATTERN"></a>

**`ROLE_NAME_PATTERN`** · `src/lib/thread_configs.py:29` · constant · ×1 files · ×1 uses

```python
ROLE_NAME_PATTERN
```

<a id="interface-RoleName"></a>

**`RoleName`** · `src/lib/thread_configs.py:30` · constant · ×1 files · ×1 uses

```python
RoleName
```

<a id="interface-HiddenItems"></a>

**`HiddenItems`** · `src/lib/thread_configs.py:33-38` · class · ×0 files · ×0 uses

```python
class HiddenItems(BaseModel)
```

What a thread hides of its resolved definition.
