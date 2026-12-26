# `src/lib/previews/preview_cleanup.py`

Background sweeps that stop idle previews and drop those of ended workspaces, removed tasks or old age.

Previews take ports, databases and disk; without this they would pile up. It also gives the warm app slots their upkeep.

Consumes:
- Preview state directories and databases
- The factory's open workspaces and its whole task list

Provides:
- The background jobs `clean_up_forever` and `maintain_app_slots_forever`

Invariants:
- Candidates are collected before the factory is asked, so work made in between is never taken for ended
- A failing listing drops nothing

Facts:
- The preview sweep runs every 10 minutes, app slot upkeep every minute
- When any preview exists a sweep reads every task there is (`tasks.list` with `all`) only to learn which tasks still exist

## Directory

- [`src/lib/previews/`](../previews.md)

## Imports

- [`src/lib/factory_client/factory_cli.py`](../factory_client/factory_cli.py.md)
- [`src/lib/factory_client/factory_workspaces.py`](../factory_client/factory_workspaces.py.md)
- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/previews/app_slots.py`](app_slots.py.md)
- [`src/lib/previews/preview_runtime.py`](preview_runtime.py.md)
- [`src/lib/previews/workspace_preview.py`](workspace_preview.py.md)

## Imported by

- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`APP_SLOTS_SECONDS`](#interface-APP_SLOTS_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_cleanup.py:48` |
| [`ListedTask`](#interface-ListedTask) | class | ×0 | ×0 | An entry of `tasks.list`, of which only the id matters here. | `src/lib/previews/preview_cleanup.py:53-56` |
| [`ListedTasks`](#interface-ListedTasks) | class | ×0 | ×0 | The factory's `tasks.list` answer with `all`: every task there is, not only the unfinished and recent ones. | `src/lib/previews/preview_cleanup.py:59-62` |
| [`PREVIEW_MAX_AGE_SECONDS`](#interface-PREVIEW_MAX_AGE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_cleanup.py:50` |
| [`SWEEP_SECONDS`](#interface-SWEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_cleanup.py:47` |
| [`clean_up_forever`](#interface-clean_up_forever) | function | ×0 | ×0 |  | `src/lib/previews/preview_cleanup.py:156-157` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/previews/preview_cleanup.py:45` |
| [`maintain_app_slots_forever`](#interface-maintain_app_slots_forever) | function | ×0 | ×0 |  | `src/lib/previews/preview_cleanup.py:165-166` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Drop the previews nothing needs any more; the number dropped. One that fails is left for the next sweep. | `src/lib/previews/preview_cleanup.py:65-90` |

<a id="interface-APP_SLOTS_SECONDS"></a>

**`APP_SLOTS_SECONDS`** · `src/lib/previews/preview_cleanup.py:48` · constant · ×0 files · ×0 uses

```python
APP_SLOTS_SECONDS
```

<a id="interface-ListedTask"></a>

**`ListedTask`** · `src/lib/previews/preview_cleanup.py:53-56` · class · ×0 files · ×0 uses

```python
class ListedTask(BaseModel)
```

An entry of `tasks.list`, of which only the id matters here.

<a id="interface-ListedTasks"></a>

**`ListedTasks`** · `src/lib/previews/preview_cleanup.py:59-62` · class · ×0 files · ×0 uses

```python
class ListedTasks(BaseModel)
```

The factory's `tasks.list` answer with `all`: every task there is, not only the unfinished and recent ones.

<a id="interface-PREVIEW_MAX_AGE_SECONDS"></a>

**`PREVIEW_MAX_AGE_SECONDS`** · `src/lib/previews/preview_cleanup.py:50` · constant · ×0 files · ×0 uses

```python
PREVIEW_MAX_AGE_SECONDS
```

<a id="interface-SWEEP_SECONDS"></a>

**`SWEEP_SECONDS`** · `src/lib/previews/preview_cleanup.py:47` · constant · ×0 files · ×0 uses

```python
SWEEP_SECONDS
```

<a id="interface-clean_up_forever"></a>

**`clean_up_forever`** · `src/lib/previews/preview_cleanup.py:156-157` · function · ×0 files · ×0 uses

```python
async def clean_up_forever() -> None
```

<a id="interface-log"></a>

**`log`** · `src/lib/previews/preview_cleanup.py:45` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-maintain_app_slots_forever"></a>

**`maintain_app_slots_forever`** · `src/lib/previews/preview_cleanup.py:165-166` · function · ×0 files · ×0 uses

```python
async def maintain_app_slots_forever() -> None
```

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/previews/preview_cleanup.py:65-90` · function · ×0 files · ×0 uses

```python
async def sweep() -> int
```

Drop the previews nothing needs any more; the number dropped. One that fails is left for the next sweep.
