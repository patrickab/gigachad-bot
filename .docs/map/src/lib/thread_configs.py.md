# `src/lib/thread_configs.py`

Each agent thread's configuration record (contract thread-config): its role name and its deviations.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Deviations`](#interface-Deviations) | class | ×4 | ×8 | A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`. | `src/lib/thread_configs.py:41-64` |
| [`ThreadConfig`](#interface-ThreadConfig) | class | ×3 | ×8 | A thread's role (file `roles/&lt;role>.role.md`) and its deviations. | `src/lib/thread_configs.py:67-73` |
| [`ThreadConfigs`](#interface-ThreadConfigs) | class | ×3 | ×6 | The configuration record of every thread; callers check thread ownership themselves. | `src/lib/thread_configs.py:76-137` |
| [`ROLE_NAME_PATTERN`](#interface-ROLE_NAME_PATTERN) | constant | ×1 | ×1 |  | `src/lib/thread_configs.py:29` |
| [`RoleName`](#interface-RoleName) | constant | ×1 | ×1 |  | `src/lib/thread_configs.py:30` |
| [`HiddenItems`](#interface-HiddenItems) | class | ×0 | ×0 | What a thread hides of its resolved definition. | `src/lib/thread_configs.py:33-38` |

<a id="interface-Deviations"></a>

**`Deviations`** · `src/lib/thread_configs.py:41-64` · class · ×4 files · ×8 uses

```python
class Deviations(BaseModel)
```

A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`.

<a id="interface-ThreadConfig"></a>

**`ThreadConfig`** · `src/lib/thread_configs.py:67-73` · class · ×3 files · ×8 uses

```python
class ThreadConfig(BaseModel)
```

A thread's role (file `roles/<role>.role.md`) and its deviations.

<a id="interface-ThreadConfigs"></a>

**`ThreadConfigs`** · `src/lib/thread_configs.py:76-137` · class · ×3 files · ×6 uses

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
