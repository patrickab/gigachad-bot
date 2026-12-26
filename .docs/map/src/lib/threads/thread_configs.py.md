# `src/lib/threads/thread_configs.py`

Each agent thread's configuration record (contract thread-config): its role name and its deviations.

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/threads/user_threads.py`](user_threads.py.md)
- [`src/lib/threads/workbench_chats.py`](workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Deviations`](#interface-Deviations) | class | ×5 | ×8 | A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`. | `src/lib/threads/thread_configs.py:41-64` |
| [`ThreadConfig`](#interface-ThreadConfig) | class | ×4 | ×9 | A thread's role (file `roles/&lt;role>.role.md`) and its deviations. | `src/lib/threads/thread_configs.py:67-73` |
| [`ThreadConfigs`](#interface-ThreadConfigs) | class | ×4 | ×10 | The configuration record of every thread; callers check thread ownership themselves. | `src/lib/threads/thread_configs.py:76-137` |
| [`ROLE_NAME_PATTERN`](#interface-ROLE_NAME_PATTERN) | constant | ×1 | ×1 |  | `src/lib/threads/thread_configs.py:29` |
| [`RoleName`](#interface-RoleName) | constant | ×1 | ×1 |  | `src/lib/threads/thread_configs.py:30` |
| [`HiddenItems`](#interface-HiddenItems) | class | ×0 | ×0 | What a thread hides of its resolved definition. | `src/lib/threads/thread_configs.py:33-38` |

<a id="interface-Deviations"></a>

**`Deviations`** · `src/lib/threads/thread_configs.py:41-64` · class · ×5 files · ×8 uses

```python
class Deviations(BaseModel)
```

A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`.

<a id="interface-ThreadConfig"></a>

**`ThreadConfig`** · `src/lib/threads/thread_configs.py:67-73` · class · ×4 files · ×9 uses

```python
class ThreadConfig(BaseModel)
```

A thread's role (file `roles/<role>.role.md`) and its deviations.

<a id="interface-ThreadConfigs"></a>

**`ThreadConfigs`** · `src/lib/threads/thread_configs.py:76-137` · class · ×4 files · ×10 uses

```python
class ThreadConfigs
```

The configuration record of every thread; callers check thread ownership themselves.

<a id="interface-ROLE_NAME_PATTERN"></a>

**`ROLE_NAME_PATTERN`** · `src/lib/threads/thread_configs.py:29` · constant · ×1 files · ×1 uses

```python
ROLE_NAME_PATTERN
```

<a id="interface-RoleName"></a>

**`RoleName`** · `src/lib/threads/thread_configs.py:30` · constant · ×1 files · ×1 uses

```python
RoleName
```

<a id="interface-HiddenItems"></a>

**`HiddenItems`** · `src/lib/threads/thread_configs.py:33-38` · class · ×0 files · ×0 uses

```python
class HiddenItems(BaseModel)
```

What a thread hides of its resolved definition.
