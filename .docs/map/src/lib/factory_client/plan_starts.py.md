# `src/lib/factory_client/plan_starts.py`

Background sweep that lets the factory resume missed work: due plans and finding explainers.

Work left behind because the machine was off or a process died goes on without any chat or client open. The factory alone decides what is due; this file only asks it every five minutes, from one backend process of the host at a time.

Consumes:
- The factory actions `repos.list`, `plans.start` and `explainers.wake`
- The cross-process file lock of `foundation/file_lock.py`, under the name `factory-sweep`

Provides:
- The background job `sweep_forever`, which the backend server starts
- One sweeping process at a time among the backends sharing a state folder; a waiting one takes over about a second after the holder ends

Facts:
- `plans.start` is asked only for repositories `repos.list` names as having a brainstorm; for every registered one when an older factory release leaves `with_brainstorm` out
- Each round is one factory process for the repository list, one per repository asked and one for the explainers
- The lock is held for the job's whole life, not per round
- The lock file lies under `state_dir()`, so production and development backends of one user share it
- A failing `plans.start` of a repository or `explainers.wake` warns once, again when its message changes or after a success in between
- A failing `repos.list`, and each due plan that did not start, warns every time
- It is a timer because what it looks for, a died process or a machine that was off, reports no change

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imports

- [`src/lib/factory_client/factory_cli.py`](factory_cli.py.md)
- [`src/lib/factory_client/generated_models.py`](generated_models.py.md)
- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/foundation/file_lock.py`](../foundation/file_lock.py.md)

## Imported by

- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SWEEP_SECONDS`](#interface-SWEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/plan_starts.py:14` |
| [`TAKEOVER_POLL_SECONDS`](#interface-TAKEOVER_POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/plan_starts.py:15` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/factory_client/plan_starts.py:12` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Have the factory start the due plans of every registered repository that can have one. | `src/lib/factory_client/plan_starts.py:23-34` |
| [`sweep_forever`](#interface-sweep_forever) | function | ×0 | ×0 | Sweep round after round, as soon as no other process of the host does. | `src/lib/factory_client/plan_starts.py:72-75` |
| [`sweep_round`](#interface-sweep_round) | function | ×0 | ×0 |  | `src/lib/factory_client/plan_starts.py:67-69` |

<a id="interface-SWEEP_SECONDS"></a>

**`SWEEP_SECONDS`** · `src/lib/factory_client/plan_starts.py:14` · constant · ×0 files · ×0 uses

```python
SWEEP_SECONDS
```

<a id="interface-TAKEOVER_POLL_SECONDS"></a>

**`TAKEOVER_POLL_SECONDS`** · `src/lib/factory_client/plan_starts.py:15` · constant · ×0 files · ×0 uses

```python
TAKEOVER_POLL_SECONDS
```

<a id="interface-log"></a>

**`log`** · `src/lib/factory_client/plan_starts.py:12` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/factory_client/plan_starts.py:23-34` · function · ×0 files · ×0 uses

```python
async def sweep() -> None
```

Have the factory start the due plans of every registered repository that can have one.

<a id="interface-sweep_forever"></a>

**`sweep_forever`** · `src/lib/factory_client/plan_starts.py:72-75` · function · ×0 files · ×0 uses

```python
async def sweep_forever() -> None
```

Sweep round after round, as soon as no other process of the host does.

<a id="interface-sweep_round"></a>

**`sweep_round`** · `src/lib/factory_client/plan_starts.py:67-69` · function · ×0 files · ×0 uses

```python
async def sweep_round() -> None
```
