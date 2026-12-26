# `src/lib/previews/preview_plans.py`

Feed a running preview with the owner's present plans, so that the plan graph is judged in the real app.

## Directory

- [`src/lib/previews/`](../previews.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/previews/preview_runtime.py`](preview_runtime.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BACKEND`](#interface-BACKEND) | constant | ×0 | ×0 |  | `src/lib/previews/preview_plans.py:53` |
| [`BACKEND_TIMEOUT_SECONDS`](#interface-BACKEND_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_plans.py:55` |
| [`FACTORY_CALLERS`](#interface-FACTORY_CALLERS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_plans.py:54` |
| [`FED_FOLDER`](#interface-FED_FOLDER) | constant | ×0 | ×0 |  | `src/lib/previews/preview_plans.py:51` |
| [`FedFolders`](#interface-FedFolders) | class | ×0 | ×0 | Where a preview with the data folder *data_dir* and the memory stores *stores* keeps what it is fed. | `src/lib/previews/preview_plans.py:70-95` |
| [`PlanSource`](#interface-PlanSource) | class | ×0 | ×0 | Whose plans are shown: a repository's brainstorm in *stores*, read by the factory's CLI *command* from *agent_dir*. | `src/lib/previews/preview_plans.py:60-66` |
| [`STAND_IN`](#interface-STAND_IN) | constant | ×0 | ×0 |  | `src/lib/previews/preview_plans.py:49` |
| [`STAND_IN_CONFIG`](#interface-STAND_IN_CONFIG) | constant | ×0 | ×0 |  | `src/lib/previews/preview_plans.py:50` |
| [`feed_preview`](#interface-feed_preview) | function | ×0 | ×0 | Feed the preview at *preview_url* with the plans of *repository*'s brainstorm; what was fed, for a person to read. | `src/lib/previews/preview_plans.py:98-117` |
| [`remove_fed_data`](#interface-remove_fed_data) | function | ×0 | ×0 | Remove all a feeding wrote, the stand-in last: while fed data is there, it guards it. | `src/lib/previews/preview_plans.py:141-148` |
| [`write_fed_data`](#interface-write_fed_data) | function | ×0 | ×0 | Put the stand-in in place, then the copy of *source*'s plans; the number of plans copied. | `src/lib/previews/preview_plans.py:120-138` |

<a id="interface-BACKEND"></a>

**`BACKEND`** · `src/lib/previews/preview_plans.py:53` · constant · ×0 files · ×0 uses

```python
BACKEND
```

<a id="interface-BACKEND_TIMEOUT_SECONDS"></a>

**`BACKEND_TIMEOUT_SECONDS`** · `src/lib/previews/preview_plans.py:55` · constant · ×0 files · ×0 uses

```python
BACKEND_TIMEOUT_SECONDS
```

<a id="interface-FACTORY_CALLERS"></a>

**`FACTORY_CALLERS`** · `src/lib/previews/preview_plans.py:54` · constant · ×0 files · ×0 uses

```python
FACTORY_CALLERS
```

<a id="interface-FED_FOLDER"></a>

**`FED_FOLDER`** · `src/lib/previews/preview_plans.py:51` · constant · ×0 files · ×0 uses

```python
FED_FOLDER
```

<a id="interface-FedFolders"></a>

**`FedFolders`** · `src/lib/previews/preview_plans.py:70-95` · class · ×0 files · ×0 uses

```python
class FedFolders
```

Where a preview with the data folder *data_dir* and the memory stores *stores* keeps what it is fed.

<a id="interface-PlanSource"></a>

**`PlanSource`** · `src/lib/previews/preview_plans.py:60-66` · class · ×0 files · ×0 uses

```python
class PlanSource
```

Whose plans are shown: a repository's brainstorm in *stores*, read by the factory's CLI *command* from *agent_dir*.

<a id="interface-STAND_IN"></a>

**`STAND_IN`** · `src/lib/previews/preview_plans.py:49` · constant · ×0 files · ×0 uses

```python
STAND_IN
```

<a id="interface-STAND_IN_CONFIG"></a>

**`STAND_IN_CONFIG`** · `src/lib/previews/preview_plans.py:50` · constant · ×0 files · ×0 uses

```python
STAND_IN_CONFIG
```

<a id="interface-feed_preview"></a>

**`feed_preview`** · `src/lib/previews/preview_plans.py:98-117` · function · ×0 files · ×0 uses

```python
def feed_preview(preview_url: str, repository: Path) -> str
```

Feed the preview at *preview_url* with the plans of *repository*'s brainstorm; what was fed, for a person to read.

`PreviewError` when no fed state could be reached that keeps the owner's data safe; nothing fed is left then.

<a id="interface-remove_fed_data"></a>

**`remove_fed_data`** · `src/lib/previews/preview_plans.py:141-148` · function · ×0 files · ×0 uses

```python
def remove_fed_data(folders: FedFolders) -> None
```

Remove all a feeding wrote, the stand-in last: while fed data is there, it guards it.

<a id="interface-write_fed_data"></a>

**`write_fed_data`** · `src/lib/previews/preview_plans.py:120-138` · function · ×0 files · ×0 uses

```python
def write_fed_data(source: PlanSource, folders: FedFolders) -> int
```

Put the stand-in in place, then the copy of *source*'s plans; the number of plans copied.
