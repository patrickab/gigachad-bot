# `src/lib/process_owner.py`

Ends programs the backend started and marked as its own, at its shutdown or at the next start after a crash

The backend starts long-running programs such as notebook servers, Neovim and plugins, and those start others. Each gets a mark in its environment naming the backend process that owns it. At shutdown the backend kills what still carries its own mark, and at startup it kills what an earlier, crashed backend left behind.

Consumes:
- Linux `/proc`: process environments, parents and start times; elsewhere nothing is found or killed

Provides:
- An environment for child processes that carries the owner mark, inherited by their own children
- Killing of this process's leftovers and of processes whose owner no longer runs

Invariants:
- A child is found here later only when it was started with the marked environment; terminal shells and preview processes are started without it
- The owner is a pid plus its start time: a pid alone could be reused and name the wrong process
- The calling process and its ancestors are never killed

State:
- None in memory: ownership lives in the `GIGACHAD_PROCESS_OWNER` variable of the processes themselves

Facts:
- Processes are killed at once with SIGKILL, so anything needing a clean end must be stopped before
- A process handle is opened before the mark is read, so a pid reused in between is never signalled
- Processes of other users are skipped because their environment cannot be read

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
