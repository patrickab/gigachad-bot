# `src/lib/process_owner.py`

Host processes the backend starts never outlive it: each carries its owner, which stops what is left of them.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/jupyter_service.py`](../backend/jupyter_service.py.md)
- [`src/backend/plugin_service.py`](../backend/plugin_service.py.md)
- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/jupyter.py`](jupyter.py.md)
- [`src/lib/mineru.py`](mineru.py.md)
- [`src/lib/neovim_session.py`](neovim_session.py.md)
- [`src/lib/plugins.py`](plugins.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`owned_environment`](#interface-owned_environment) | function | ×4 | ×4 | *environment* for a child of this process, marked as owned by it. | `src/lib/process_owner.py:41-43` |
| [`stop_owned`](#interface-stop_owned) | function | ×3 | ×3 | SIGKILL what is left of this process's marked children and their descendants, for its end, return their pids. | `src/lib/process_owner.py:102-105` |
| [`reap_orphans`](#interface-reap_orphans) | function | ×2 | ×2 | SIGKILL the processes of this user whose owner no longer runs (left behind by an earlier backend), return their pids. | `src/lib/process_owner.py:108-110` |
| [`OWNER_VARIABLE`](#interface-OWNER_VARIABLE) | constant | ×0 | ×0 |  | `src/lib/process_owner.py:22` |

<a id="interface-owned_environment"></a>

**`owned_environment`** · `src/lib/process_owner.py:41-43` · function · ×4 files · ×4 uses

```python
def owned_environment(environment: Mapping[str, str]) -> dict[str, str]
```

*environment* for a child of this process, marked as owned by it.

<a id="interface-stop_owned"></a>

**`stop_owned`** · `src/lib/process_owner.py:102-105` · function · ×3 files · ×3 uses

```python
def stop_owned() -> list[int]
```

SIGKILL what is left of this process's marked children and their descendants, for its end, return their pids.

<a id="interface-reap_orphans"></a>

**`reap_orphans`** · `src/lib/process_owner.py:108-110` · function · ×2 files · ×2 uses

```python
def reap_orphans() -> list[int]
```

SIGKILL the processes of this user whose owner no longer runs (left behind by an earlier backend), return their pids.

<a id="interface-OWNER_VARIABLE"></a>

**`OWNER_VARIABLE`** · `src/lib/process_owner.py:22` · constant · ×0 files · ×0 uses

```python
OWNER_VARIABLE
```
