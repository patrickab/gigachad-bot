# `src/lib/foundation/process_owner.py`

Decides what user programs inherit from the backend, ends those it marked as its own, and reads process status.

The backend starts programs for the user: terminals, Neovim, notebook servers, plugins, shell commands, the factory's command line tool. They get the backend's environment without its database access and service settings, so an ordinary command never reaches the app's database by accident; an agent thread's `!` commands get only the allow-listed variables that agents' own shell commands get. Long-running ones also get a mark naming the backend process that owns them: at shutdown the backend kills what still carries its mark, and at startup what an earlier, crashed backend left behind.

Consumes:
- Linux `/proc`: process environments, state, parents and start times; elsewhere nothing is found or killed
- The variables `run-backend.sh` sets for the backend alone, listed here by name
- harness-bridge's allow-list `packages/harness-bridge/src/handedOnEnvironment.json`, read from the repository at each call

Provides:
- The environment of programs started for a user: without the backend-only variables and without the backend's virtualenv on PATH
- The narrower environment for agent threads' `!` commands: of that, only allow-listed names and prefixes, without secret-like prefixed ones
- An environment for child processes that carries the owner mark, inherited by their own children
- Killing of this process's leftovers and of processes whose owner no longer runs
- A process's state, parent, process group and start time, None when there is no such process

Invariants:
- A variable only the backend may have must be added to the backend-only list here: user programs other than `!` commands inherit every other one
- The rule that applies the allow-list is written twice, here and in `handedOnEnvironment.ts`; a change of the rule, unlike one of the listed names, has to be made in both
- A child is found here later only when it was started with the marked environment; terminal shells, `!` commands, the factory's command line tool and preview processes are started without it
- The owner is a pid plus its start time: a pid alone could be reused and name the wrong process
- The calling process and its ancestors are never killed

State:
- None in memory: ownership lives in the `GIGACHAD_PROCESS_OWNER` variable of the processes themselves

Facts:
- The backend-only list is matched by exact name: another secret in the backend's environment, such as `POSTGRES_PASSWORD_DEV`, is passed on to user programs that get the full user environment
- A name listed in the allow-list passes even if it looks secret-like; the secret-like test applies to prefix matches only
- Previews do not use the user program environment, they build their own and need the database password
- Processes are killed at once with SIGKILL, so anything needing a clean end must be stopped before
- A process handle is opened before the mark is read, so a pid reused in between is never signalled
- Processes of other users are skipped because their environment cannot be read

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`src/backend/jupyter_service.py`](../../backend/jupyter_service.py.md)
- [`src/backend/plugin_service.py`](../../backend/plugin_service.py.md)
- [`src/backend/request_records.py`](../../backend/request_records.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/factory_client/factory_cli.py`](../factory_client/factory_cli.py.md)
- [`src/lib/factory_client/factory_supervisors.py`](../factory_client/factory_supervisors.py.md)
- [`src/lib/foundation/heavy_jobs.py`](heavy_jobs.py.md)
- [`src/lib/host_files/latex.py`](../host_files/latex.py.md)
- [`src/lib/host_programs/jupyter.py`](../host_programs/jupyter.py.md)
- [`src/lib/host_programs/neovim_session.py`](../host_programs/neovim_session.py.md)
- [`src/lib/host_programs/plugins.py`](../host_programs/plugins.py.md)
- [`src/lib/host_programs/pty_process.py`](../host_programs/pty_process.py.md)
- [`src/lib/previews/app_slots.py`](../previews/app_slots.py.md)
- [`src/lib/previews/preview_runtime.py`](../previews/preview_runtime.py.md)
- [`src/lib/threads/thread_shell.py`](../threads/thread_shell.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`owned_environment`](#interface-owned_environment) | function | ×6 | ×6 | *environment* for a child of this process, marked so that `stop_owned` and `reap_orphans` find it and its descendants. | `src/lib/foundation/process_owner.py:112-114` |
| [`user_program_environment`](#interface-user_program_environment) | function | ×5 | ×6 | This process's environment without `BACKEND_ONLY_ENV` and without its virtualenv on PATH. | `src/lib/foundation/process_owner.py:80-85` |
| [`process_stat`](#interface-process_stat) | function | ×3 | ×7 | The `ProcessStat` of *pid*, None when there is no such process. | `src/lib/foundation/process_owner.py:60-71` |
| [`stop_owned`](#interface-stop_owned) | function | ×3 | ×3 | SIGKILL what still runs of this process's marked children and their descendants, return their pids. | `src/lib/foundation/process_owner.py:173-176` |
| [`reap_orphans`](#interface-reap_orphans) | function | ×2 | ×2 | SIGKILL this user's marked processes whose owner no longer runs, return their pids. | `src/lib/foundation/process_owner.py:179-181` |
| [`handed_on_environment`](#interface-handed_on_environment) | function | ×1 | ×1 | The part of `user_program_environment` that agents' shell commands get: the listed variables, so no secrets. | `src/lib/foundation/process_owner.py:88-101` |
| [`BACKEND_ONLY_ENV`](#interface-BACKEND_ONLY_ENV) | constant | ×0 | ×0 |  | `src/lib/foundation/process_owner.py:27-44` |
| [`OWNER_VARIABLE`](#interface-OWNER_VARIABLE) | constant | ×0 | ×0 |  | `src/lib/foundation/process_owner.py:21` |
| [`ProcessStat`](#interface-ProcessStat) | class | ×0 | ×0 | What `/proc/&lt;pid>/stat` says of a process: `state` is its letter, `Z` for a zombie. | `src/lib/foundation/process_owner.py:48-57` |

<a id="interface-owned_environment"></a>

**`owned_environment`** · `src/lib/foundation/process_owner.py:112-114` · function · ×6 files · ×6 uses

```python
def owned_environment(environment: Mapping[str, str]) -> dict[str, str]
```

*environment* for a child of this process, marked so that `stop_owned` and `reap_orphans` find it and its descendants.

<a id="interface-user_program_environment"></a>

**`user_program_environment`** · `src/lib/foundation/process_owner.py:80-85` · function · ×5 files · ×6 uses

```python
def user_program_environment() -> dict[str, str]
```

This process's environment without `BACKEND_ONLY_ENV` and without its virtualenv on PATH.

<a id="interface-process_stat"></a>

**`process_stat`** · `src/lib/foundation/process_owner.py:60-71` · function · ×3 files · ×7 uses

```python
def process_stat(pid: int) -> ProcessStat | None
```

The `ProcessStat` of *pid*, None when there is no such process.

<a id="interface-stop_owned"></a>

**`stop_owned`** · `src/lib/foundation/process_owner.py:173-176` · function · ×3 files · ×3 uses

```python
def stop_owned() -> list[int]
```

SIGKILL what still runs of this process's marked children and their descendants, return their pids.

<a id="interface-reap_orphans"></a>

**`reap_orphans`** · `src/lib/foundation/process_owner.py:179-181` · function · ×2 files · ×2 uses

```python
def reap_orphans() -> list[int]
```

SIGKILL this user's marked processes whose owner no longer runs, return their pids.

<a id="interface-handed_on_environment"></a>

**`handed_on_environment`** · `src/lib/foundation/process_owner.py:88-101` · function · ×1 files · ×1 uses

```python
def handed_on_environment() -> dict[str, str]
```

The part of `user_program_environment` that agents' shell commands get: the listed variables, so no secrets.

<a id="interface-BACKEND_ONLY_ENV"></a>

**`BACKEND_ONLY_ENV`** · `src/lib/foundation/process_owner.py:27-44` · constant · ×0 files · ×0 uses

```python
BACKEND_ONLY_ENV
```

<a id="interface-OWNER_VARIABLE"></a>

**`OWNER_VARIABLE`** · `src/lib/foundation/process_owner.py:21` · constant · ×0 files · ×0 uses

```python
OWNER_VARIABLE
```

<a id="interface-ProcessStat"></a>

**`ProcessStat`** · `src/lib/foundation/process_owner.py:48-57` · class · ×0 files · ×0 uses

```python
class ProcessStat
```

What `/proc/<pid>/stat` says of a process: `state` is its letter, `Z` for a zombie.

`start_ticks` (clock ticks after boot) tells it from a later process with the same pid.
