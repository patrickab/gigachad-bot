# `src/lib/threads/thread_configs.py`

Each agent thread's configuration record (contract thread-config): its role name, its deviations and its agent.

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
- [`src/lib/threads/spare_threads.py`](spare_threads.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/threads/user_threads.py`](user_threads.py.md)
- [`src/lib/threads/workbench_chats.py`](workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Deviations`](#interface-Deviations) | class | ×6 | ×10 | A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`. | `src/lib/threads/thread_configs.py:44-67` |
| [`ThreadConfigs`](#interface-ThreadConfigs) | class | ×5 | ×14 | The configuration record of every thread; callers check thread ownership themselves. | `src/lib/threads/thread_configs.py:104-174` |
| [`AgentRef`](#interface-AgentRef) | class | ×4 | ×8 | harness-bridge's `AgentRef`; `version` None: read live, or, to start with, whatever is current. | `src/lib/threads/thread_configs.py:70-80` |
| [`ThreadConfig`](#interface-ThreadConfig) | class | ×4 | ×10 | A thread's role (file `roles/&lt;role>.role.md`), its agent and its deviations. | `src/lib/threads/thread_configs.py:98-101` |
| [`ROLE_NAME_PATTERN`](#interface-ROLE_NAME_PATTERN) | constant | ×1 | ×1 |  | `src/lib/threads/thread_configs.py:32` |
| [`RoleName`](#interface-RoleName) | constant | ×1 | ×1 |  | `src/lib/threads/thread_configs.py:33` |
| [`ThreadAgent`](#interface-ThreadAgent) | class | ×1 | ×3 | The agent of a thread; `name` as it was at the thread's start. | `src/lib/threads/thread_configs.py:83-86` |
| [`ThreadIdentity`](#interface-ThreadIdentity) | class | ×1 | ×1 | What a thread's summary shows of its record: its role and its agent, None for the role alone. | `src/lib/threads/thread_configs.py:89-95` |
| [`HiddenItems`](#interface-HiddenItems) | class | ×0 | ×0 | What a thread hides of its resolved definition. | `src/lib/threads/thread_configs.py:36-41` |

<a id="interface-Deviations"></a>

**`Deviations`** · `src/lib/threads/thread_configs.py:44-67` · class · ×6 files · ×10 uses

```python
class Deviations(BaseModel)
```

A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`.

<a id="interface-ThreadConfigs"></a>

**`ThreadConfigs`** · `src/lib/threads/thread_configs.py:104-174` · class · ×5 files · ×14 uses

```python
class ThreadConfigs
```

The configuration record of every thread; callers check thread ownership themselves.

<a id="interface-AgentRef"></a>

**`AgentRef`** · `src/lib/threads/thread_configs.py:70-80` · class · ×4 files · ×8 uses

```python
class AgentRef(BaseModel)
```

harness-bridge's `AgentRef`; `version` None: read live, or, to start with, whatever is current.

<a id="interface-ThreadConfig"></a>

**`ThreadConfig`** · `src/lib/threads/thread_configs.py:98-101` · class · ×4 files · ×10 uses

```python
class ThreadConfig(ThreadIdentity)
```

A thread's role (file `roles/<role>.role.md`), its agent and its deviations.

<a id="interface-ROLE_NAME_PATTERN"></a>

**`ROLE_NAME_PATTERN`** · `src/lib/threads/thread_configs.py:32` · constant · ×1 files · ×1 uses

```python
ROLE_NAME_PATTERN
```

<a id="interface-RoleName"></a>

**`RoleName`** · `src/lib/threads/thread_configs.py:33` · constant · ×1 files · ×1 uses

```python
RoleName
```

<a id="interface-ThreadAgent"></a>

**`ThreadAgent`** · `src/lib/threads/thread_configs.py:83-86` · class · ×1 files · ×3 uses

```python
class ThreadAgent(AgentRef)
```

The agent of a thread; `name` as it was at the thread's start.

<a id="interface-ThreadIdentity"></a>

**`ThreadIdentity`** · `src/lib/threads/thread_configs.py:89-95` · class · ×1 files · ×1 uses

```python
class ThreadIdentity(BaseModel)
```

What a thread's summary shows of its record: its role and its agent, None for the role alone.

<a id="interface-HiddenItems"></a>

**`HiddenItems`** · `src/lib/threads/thread_configs.py:36-41` · class · ×0 files · ×0 uses

```python
class HiddenItems(BaseModel)
```

What a thread hides of its resolved definition.
