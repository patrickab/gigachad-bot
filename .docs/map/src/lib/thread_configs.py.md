# `src/lib/thread_configs.py`

Each agent thread's configuration record (contract thread-config): its role name and its deviations.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/thread_imports.py`](thread_imports.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Deviations`](#interface-Deviations) | class | ×4 | ×7 | A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`. | `src/lib/thread_configs.py:39-60` |
| [`ThreadConfig`](#interface-ThreadConfig) | class | ×4 | ×7 | A thread's role (file `roles/&lt;role>.role.md`) and its deviations. | `src/lib/thread_configs.py:63-69` |
| [`ThreadConfigs`](#interface-ThreadConfigs) | class | ×2 | ×5 | The configuration record of every thread; callers check thread ownership themselves. | `src/lib/thread_configs.py:72-117` |
| [`ROLE_NAME_PATTERN`](#interface-ROLE_NAME_PATTERN) | constant | ×1 | ×1 |  | `src/lib/thread_configs.py:27` |
| [`RoleName`](#interface-RoleName) | constant | ×1 | ×1 |  | `src/lib/thread_configs.py:28` |
| [`HiddenItems`](#interface-HiddenItems) | class | ×0 | ×0 | What a thread hides of its resolved definition. | `src/lib/thread_configs.py:31-36` |

<a id="interface-Deviations"></a>

**`Deviations`** · `src/lib/thread_configs.py:39-60` · class · ×4 files · ×7 uses

```python
class Deviations(BaseModel)
```

A thread's deviations from the places' defaults, a subset of harness-bridge's `ThreadDeviations`.

<a id="interface-ThreadConfig"></a>

**`ThreadConfig`** · `src/lib/thread_configs.py:63-69` · class · ×4 files · ×7 uses

```python
class ThreadConfig(BaseModel)
```

A thread's role (file `roles/<role>.role.md`) and its deviations.

<a id="interface-ThreadConfigs"></a>

**`ThreadConfigs`** · `src/lib/thread_configs.py:72-117` · class · ×2 files · ×5 uses

```python
class ThreadConfigs
```

The configuration record of every thread; callers check thread ownership themselves.

<a id="interface-ROLE_NAME_PATTERN"></a>

**`ROLE_NAME_PATTERN`** · `src/lib/thread_configs.py:27` · constant · ×1 files · ×1 uses

```python
ROLE_NAME_PATTERN
```

<a id="interface-RoleName"></a>

**`RoleName`** · `src/lib/thread_configs.py:28` · constant · ×1 files · ×1 uses

```python
RoleName
```

<a id="interface-HiddenItems"></a>

**`HiddenItems`** · `src/lib/thread_configs.py:31-36` · class · ×0 files · ×0 uses

```python
class HiddenItems(BaseModel)
```

What a thread hides of its resolved definition.
