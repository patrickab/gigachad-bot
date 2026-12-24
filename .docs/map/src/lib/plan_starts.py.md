# `src/lib/plan_starts.py`

Background job that has the agent factory start approved plans whose start was missed.

An approved plan of the agent factory, which has coding agents build changes, can miss its start when the machine is off or a process died. The backend runs this job for its lifetime, so such plans start without any chat or client open. At startup and then every five minutes it asks the factory for its registered repositories and has it start the due plans of each.

Consumes:
- The factory's `repos.list` answer: the registered repositories
- The factory's `plans.start` called without a plan: the factory decides what is due, starts it and answers each plan with its error, if any

Provides:
- Start and stop of the job for the backend's lifespan
- One sweep over the registered repositories that goes on when one of them fails

Invariants:
- Sweeps of several backend workers may overlap: this relies on the factory starting a plan only once
- The caller must not start the job in a preview's backend, which would start plans of the user's real repositories; nothing here checks that

State:
- Per process: the background task, and the last failure message of each repository

Facts:
- A repository whose call fails is logged once and again only when its message changes or after a success, so a deleted repository does not fill the log
- That limit covers failed calls only: a due plan whose start failed, and a failed listing of the repositories, are logged on every sweep
- A factory release that refuses `plans.start` without a plan shows up as such a failed call per repository

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/factory_cli.py`](factory_cli.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DuePlan`](#interface-DuePlan) | class | ×0 | ×0 | A plan the factory found due; `error` says why its start failed, None when it started. | `src/lib/plan_starts.py:30-35` |
| [`DuePlans`](#interface-DuePlans) | class | ×0 | ×0 | The factory's `plans.start` answer when no plan is named. | `src/lib/plan_starts.py:38-41` |
| [`RegisteredRepositories`](#interface-RegisteredRepositories) | class | ×0 | ×0 | The factory's `repos.list` answer: primary checkout paths. | `src/lib/plan_starts.py:24-27` |
| [`SWEEP_SECONDS`](#interface-SWEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/plan_starts.py:21` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/plan_starts.py:19` |
| [`start`](#interface-start) | function | ×0 | ×0 | Sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime. | `src/lib/plan_starts.py:93-95` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/plan_starts.py:98-102` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Have the factory start the due plans of every registered repository. | `src/lib/plan_starts.py:48-57` |

<a id="interface-DuePlan"></a>

**`DuePlan`** · `src/lib/plan_starts.py:30-35` · class · ×0 files · ×0 uses

```python
class DuePlan(BaseModel)
```

A plan the factory found due; `error` says why its start failed, None when it started.

<a id="interface-DuePlans"></a>

**`DuePlans`** · `src/lib/plan_starts.py:38-41` · class · ×0 files · ×0 uses

```python
class DuePlans(BaseModel)
```

The factory's `plans.start` answer when no plan is named.

<a id="interface-RegisteredRepositories"></a>

**`RegisteredRepositories`** · `src/lib/plan_starts.py:24-27` · class · ×0 files · ×0 uses

```python
class RegisteredRepositories(BaseModel)
```

The factory's `repos.list` answer: primary checkout paths.

<a id="interface-SWEEP_SECONDS"></a>

**`SWEEP_SECONDS`** · `src/lib/plan_starts.py:21` · constant · ×0 files · ×0 uses

```python
SWEEP_SECONDS
```

<a id="interface-log"></a>

**`log`** · `src/lib/plan_starts.py:19` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/plan_starts.py:93-95` · function · ×0 files · ×0 uses

```python
def start() -> None
```

Sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime.

<a id="interface-stop"></a>

**`stop`** · `src/lib/plan_starts.py:98-102` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/plan_starts.py:48-57` · function · ×0 files · ×0 uses

```python
async def sweep() -> None
```

Have the factory start the due plans of every registered repository.
