# `src/lib/factory_client/plan_starts.py`

Background sweep that lets the factory resume missed work: due plans and finding explainers.

Work left behind because the machine was off or a process died goes on without any chat or client open. The factory alone decides what is due; this file only asks it every five minutes.

Consumes:
- The factory actions `repos.list`, `plans.start` and `explainers.wake`

Provides:
- The background job `sweep_forever`, which the backend server starts

Facts:
- Each round is one factory process for the repository list, one per registered repository and one for the explainers
- A failing `plans.start` of a repository or `explainers.wake` warns once, again when its message changes or after a success in between
- A failing `repos.list`, and each due plan that did not start, warns every time
- It is a timer because what it looks for, a died process or a machine that was off, reports no change

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imports

- [`src/lib/factory_client/factory_cli.py`](factory_cli.py.md)
- [`src/lib/factory_client/generated_models.py`](generated_models.py.md)
- [`src/lib/foundation/background.py`](../foundation/background.py.md)

## Imported by

- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SWEEP_SECONDS`](#interface-SWEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_client/plan_starts.py:11` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/factory_client/plan_starts.py:9` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Have the factory start the due plans of every registered repository. | `src/lib/factory_client/plan_starts.py:19-28` |
| [`sweep_forever`](#interface-sweep_forever) | function | ×0 | ×0 |  | `src/lib/factory_client/plan_starts.py:66-67` |
| [`sweep_round`](#interface-sweep_round) | function | ×0 | ×0 |  | `src/lib/factory_client/plan_starts.py:61-63` |

<a id="interface-SWEEP_SECONDS"></a>

**`SWEEP_SECONDS`** · `src/lib/factory_client/plan_starts.py:11` · constant · ×0 files · ×0 uses

```python
SWEEP_SECONDS
```

<a id="interface-log"></a>

**`log`** · `src/lib/factory_client/plan_starts.py:9` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/factory_client/plan_starts.py:19-28` · function · ×0 files · ×0 uses

```python
async def sweep() -> None
```

Have the factory start the due plans of every registered repository.

<a id="interface-sweep_forever"></a>

**`sweep_forever`** · `src/lib/factory_client/plan_starts.py:66-67` · function · ×0 files · ×0 uses

```python
async def sweep_forever() -> None
```

<a id="interface-sweep_round"></a>

**`sweep_round`** · `src/lib/factory_client/plan_starts.py:61-63` · function · ×0 files · ×0 uses

```python
async def sweep_round() -> None
```
