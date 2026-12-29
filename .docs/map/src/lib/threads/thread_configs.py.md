# `src/lib/threads/thread_configs.py`

Stores each agent thread's role, agent and own changes to the default settings.

Settings a record leaves out follow the defaults of the global, role, project and agent layers, which genai-host resolves anew before each turn.

Consumes:
- The `thread_configs` table

Provides:
- `ThreadConfigs`: read a record, create it once, pin a model or swap the context files of a directory
- `Deviations`: a thread's own settings as stored and sent to genai-host
- `ThreadNotOwned` when a record is created for an unregistered thread

Facts:
- Callers check ownership
- A record's role and agent stay as the thread was started with them
- Pinning a model without a thinking level removes a pinned one; the harness is not changed
- Stored deviations with an unknown key fail validation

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
| [`Deviations`](#interface-Deviations) | class | ×6 | ×10 | A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`. | `src/lib/threads/thread_configs.py:36-59` |
| [`ThreadConfigs`](#interface-ThreadConfigs) | class | ×5 | ×14 | The configuration record of every thread; callers check ownership. | `src/lib/threads/thread_configs.py:96-163` |
| [`AgentRef`](#interface-AgentRef) | class | ×4 | ×8 | An agent in one version; None stands for whatever version is current. | `src/lib/threads/thread_configs.py:62-72` |
| [`ThreadConfig`](#interface-ThreadConfig) | class | ×4 | ×10 | A thread's role (file `roles/&lt;role>.role.md`), its agent and its deviations. | `src/lib/threads/thread_configs.py:90-93` |
| [`ThreadAgent`](#interface-ThreadAgent) | class | ×1 | ×3 | The agent of a thread; `name` as it was at the thread's start. | `src/lib/threads/thread_configs.py:75-78` |
| [`ThreadIdentity`](#interface-ThreadIdentity) | class | ×1 | ×1 | What a thread's summary shows of its record: its role and its agent, None for the role alone. | `src/lib/threads/thread_configs.py:81-87` |
| [`HiddenItems`](#interface-HiddenItems) | class | ×0 | ×0 | What a thread hides of its resolved definition. | `src/lib/threads/thread_configs.py:28-33` |
| [`ROLE_NAME_PATTERN`](#interface-ROLE_NAME_PATTERN) | constant | ×0 | ×0 |  | `src/lib/threads/thread_configs.py:24` |
| [`RoleName`](#interface-RoleName) | constant | ×0 | ×0 |  | `src/lib/threads/thread_configs.py:25` |

<a id="interface-Deviations"></a>

**`Deviations`** · `src/lib/threads/thread_configs.py:36-59` · class · ×6 files · ×10 uses

```python
class Deviations(BaseModel)
```

A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`.

<a id="interface-ThreadConfigs"></a>

**`ThreadConfigs`** · `src/lib/threads/thread_configs.py:96-163` · class · ×5 files · ×14 uses

```python
class ThreadConfigs
```

The configuration record of every thread; callers check ownership.

<a id="interface-AgentRef"></a>

**`AgentRef`** · `src/lib/threads/thread_configs.py:62-72` · class · ×4 files · ×8 uses

```python
class AgentRef(BaseModel)
```

An agent in one version; None stands for whatever version is current.

<a id="interface-ThreadConfig"></a>

**`ThreadConfig`** · `src/lib/threads/thread_configs.py:90-93` · class · ×4 files · ×10 uses

```python
class ThreadConfig(ThreadIdentity)
```

A thread's role (file `roles/<role>.role.md`), its agent and its deviations.

<a id="interface-ThreadAgent"></a>

**`ThreadAgent`** · `src/lib/threads/thread_configs.py:75-78` · class · ×1 files · ×3 uses

```python
class ThreadAgent(AgentRef, json_schema_serialization_defaults_required=True)
```

The agent of a thread; `name` as it was at the thread's start.

<a id="interface-ThreadIdentity"></a>

**`ThreadIdentity`** · `src/lib/threads/thread_configs.py:81-87` · class · ×1 files · ×1 uses

```python
class ThreadIdentity(BaseModel)
```

What a thread's summary shows of its record: its role and its agent, None for the role alone.

<a id="interface-HiddenItems"></a>

**`HiddenItems`** · `src/lib/threads/thread_configs.py:28-33` · class · ×0 files · ×0 uses

```python
class HiddenItems(BaseModel)
```

What a thread hides of its resolved definition.

<a id="interface-ROLE_NAME_PATTERN"></a>

**`ROLE_NAME_PATTERN`** · `src/lib/threads/thread_configs.py:24` · constant · ×0 files · ×0 uses

```python
ROLE_NAME_PATTERN
```

<a id="interface-RoleName"></a>

**`RoleName`** · `src/lib/threads/thread_configs.py:25` · constant · ×0 files · ×0 uses

```python
RoleName
```
