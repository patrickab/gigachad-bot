# `src/lib/plan_starts.py`

Background job that has the agent factory resume missed work: approved plans and the explaining of findings.

An approved plan can miss its start, and findings of agents can be left unexplained, when the machine is off or a process died. The backend runs this job for its lifetime, so both go on without any chat or client open. At startup and then every five minutes it has the factory start the due plans of each registered repository and wake its finding explainers.

Consumes:
- The factory's `repos.list` answer: the registered repositories
- The factory's `plans.start` called without a plan: the factory decides what is due, starts it and answers each plan with its error, if any
- The factory's `explainers.wake` without `repo`, once per round; its answer is ignored

Provides:
- A background job for the backend's lifetime
- Rounds that go on when listing the repositories, one repository's plan start or the wake fails

Invariants:
- Sweeps of several backend workers may overlap: this relies on the factory starting a plan only once and on repeated wakes being harmless
- The caller must not start the job in a preview's backend, which would start work on the user's real repositories; nothing here checks that

State:
- Per process: the last failure message of each repository's plan start and of the wake

Facts:
- A failed plan start or wake is logged once and again only when its message changes or after a success
- A due plan whose start failed, and a failed listing of the repositories, are logged on every round
- A factory release that does not know `explainers.wake`, or refuses `plans.start` without a plan, shows up as such a failed call

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/background.py`](background.py.md)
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
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Have the factory start the due plans of every registered repository. | `src/lib/plan_starts.py:48-57` |
| [`sweep_forever`](#interface-sweep_forever) | function | ×0 | ×0 |  | `src/lib/plan_starts.py:106-107` |
| [`sweep_round`](#interface-sweep_round) | function | ×0 | ×0 | One round of the background job. | `src/lib/plan_starts.py:100-103` |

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

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/plan_starts.py:48-57` · function · ×0 files · ×0 uses

```python
async def sweep() -> None
```

Have the factory start the due plans of every registered repository.

<a id="interface-sweep_forever"></a>

**`sweep_forever`** · `src/lib/plan_starts.py:106-107` · function · ×0 files · ×0 uses

```python
async def sweep_forever() -> None
```

<a id="interface-sweep_round"></a>

**`sweep_round`** · `src/lib/plan_starts.py:100-103` · function · ×0 files · ×0 uses

```python
async def sweep_round() -> None
```

One round of the background job.
