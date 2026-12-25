# `src/lib/process_owner.py`

Decides what programs the backend starts for a user inherit from it, and ends those it marked as its own

The backend starts programs for the user: terminals, Neovim, notebook servers, plugins, shell commands, the factory's command line tool. They get the backend's environment without its database access and service settings, so an ordinary command never reaches the app's database by accident. Long-running ones also get a mark naming the backend process that owns them: at shutdown the backend kills what still carries its mark, and at startup what an earlier, crashed backend left behind.

Consumes:
- Linux `/proc`: process environments, parents and start times; elsewhere nothing is found or killed
- The variables `run-backend.sh` sets for the backend alone, listed here by name

Provides:
- The environment of every program started for a user: without the backend-only variables and without the backend's virtualenv on PATH
- An environment for child processes that carries the owner mark, inherited by their own children
- Killing of this process's leftovers and of processes whose owner no longer runs

Invariants:
- A variable only the backend may have must be added to the backend-only list here: user programs inherit every other one
- A child is found here later only when it was started with the marked environment; terminal shells, `!` commands, the factory's command line tool and preview processes are started without it
- The owner is a pid plus its start time: a pid alone could be reused and name the wrong process
- The calling process and its ancestors are never killed

State:
- None in memory: ownership lives in the `GIGACHAD_PROCESS_OWNER` variable of the processes themselves

Facts:
- The backend-only list is matched by exact name: another secret in the backend's environment, such as `POSTGRES_PASSWORD_DEV`, is passed on
- Previews do not use the user program environment, they build their own and need the database password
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
