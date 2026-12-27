# `src/lib/previews/preview_plans.py`

Fills a running preview with a safe copy of the owner's current plans for trying the plan views.

Consumes:
- The owner's factory data and memory stores, this checkout's factory CLI, a running preview

Provides:
- A stand-in factory command that changes only the copy

Invariants:
- Nothing a fed preview does changes the owner's stores, repositories or agents

## Directory

- [`src/lib/previews/`](../previews.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/previews/preview_runtime.py`](preview_runtime.py.md)

## Imported by

- [`factory/preview_sample_plan.py`](../../../factory/preview_sample_plan.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`COPY_ACTIONS`](#interface-COPY_ACTIONS) | constant | ×1 | ×1 |  | `src/lib/previews/preview_plans.py:59` |
| [`FACTORY_CLI`](#interface-FACTORY_CLI) | constant | ×1 | ×1 |  | `src/lib/previews/preview_plans.py:55` |
| [`FedFolders`](#interface-FedFolders) | class | ×1 | ×2 | Where a preview with the data folder *data_dir* and the memory stores *stores* keeps what it is fed. | `src/lib/previews/preview_plans.py:78-108` |
| [`StandInScope`](#interface-StandInScope) | class | ×1 | ×1 | What a stand-in shows and lets a preview change. | `src/lib/previews/preview_plans.py:112-139` |
| [`bun_program`](#interface-bun_program) | function | ×1 | ×1 | The bun program itself on *path*: a version manager's shim needs a PATH the stand-in does not give. | `src/lib/previews/preview_plans.py:244-249` |
| [`install_stand_in`](#interface-install_stand_in) | function | ×1 | ×1 | Write the stand-in for the factory's CLI *command*, its two factory homes, what it runs with, and last the command… | `src/lib/previews/preview_plans.py:252-285` |
| [`remove_fed_data`](#interface-remove_fed_data) | function | ×1 | ×1 | Remove all a feeding wrote, the stand-in last: while fed data is there, it guards it. | `src/lib/previews/preview_plans.py:194-201` |
| [`BACKEND`](#interface-BACKEND) | constant | ×0 | ×0 |  | `src/lib/previews/preview_plans.py:61` |
| [`BACKEND_TIMEOUT_SECONDS`](#interface-BACKEND_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_plans.py:63` |
| [`CHECKOUT`](#interface-CHECKOUT) | constant | ×0 | ×0 |  | `src/lib/previews/preview_plans.py:53` |
| [`FACTORY_CALLERS`](#interface-FACTORY_CALLERS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_plans.py:62` |
| [`FED_FOLDER`](#interface-FED_FOLDER) | constant | ×0 | ×0 |  | `src/lib/previews/preview_plans.py:57` |
| [`PlanSource`](#interface-PlanSource) | class | ×0 | ×0 | Whose plans are shown: a repository's brainstorm in *stores*, read by the factory's CLI *command* from *agent_dir*. | `src/lib/previews/preview_plans.py:68-74` |
| [`STAND_IN`](#interface-STAND_IN) | constant | ×0 | ×0 |  | `src/lib/previews/preview_plans.py:54` |
| [`STAND_IN_CONFIG`](#interface-STAND_IN_CONFIG) | constant | ×0 | ×0 |  | `src/lib/previews/preview_plans.py:56` |
| [`feed_preview`](#interface-feed_preview) | function | ×0 | ×0 | Feed the preview at *preview_url* with the plans of *repository*'s brainstorm; what was fed, for a person to read. | `src/lib/previews/preview_plans.py:142-161` |
| [`write_fed_data`](#interface-write_fed_data) | function | ×0 | ×0 | Put the stand-in in place, then the copy of *source*'s plans; the number of plans copied. | `src/lib/previews/preview_plans.py:164-191` |

<a id="interface-COPY_ACTIONS"></a>

**`COPY_ACTIONS`** · `src/lib/previews/preview_plans.py:59` · constant · ×1 files · ×1 uses

```python
COPY_ACTIONS
```

<a id="interface-FACTORY_CLI"></a>

**`FACTORY_CLI`** · `src/lib/previews/preview_plans.py:55` · constant · ×1 files · ×1 uses

```python
FACTORY_CLI
```

<a id="interface-FedFolders"></a>

**`FedFolders`** · `src/lib/previews/preview_plans.py:78-108` · class · ×1 files · ×2 uses

```python
class FedFolders
```

Where a preview with the data folder *data_dir* and the memory stores *stores* keeps what it is fed.

<a id="interface-StandInScope"></a>

**`StandInScope`** · `src/lib/previews/preview_plans.py:112-139` · class · ×1 files · ×1 uses

```python
class StandInScope
```

What a stand-in shows and lets a preview change.

Attributes
----------
fed_stores : list[str]
    Memory stores of the shown plans, which `remove_fed_data` removes.
changeable_repositories : Path
    The brainstorms of the repositories below it can be changed.
workspace_folders : Path
    A thread can start in a folder below it: the stand-in answers that the repository is not registered.
thread_folder : Path
    The repository whose plans are shown.
copy_actions : tuple[str, ...]
    Actions that run with the factory home that knows no repository.
allows_approval : bool
    A plan can be approved: only where the repositories have no `factory.yaml`, for which the factory refuses its start.
notice : str
    Why every other change is refused, as the user reads it.

<a id="interface-bun_program"></a>

**`bun_program`** · `src/lib/previews/preview_plans.py:244-249` · function · ×1 files · ×1 uses

```python
def bun_program(path: str) -> str
```

The bun program itself on *path*: a version manager's shim needs a PATH the stand-in does not give.

<a id="interface-install_stand_in"></a>

**`install_stand_in`** · `src/lib/previews/preview_plans.py:252-285` · function · ×1 files · ×1 uses

```python
def install_stand_in(command: list[str], folders: FedFolders, scope: StandInScope) -> None
```

Write the stand-in for the factory's CLI *command*, its two factory homes, what it runs with, and last the command itself.

<a id="interface-remove_fed_data"></a>

**`remove_fed_data`** · `src/lib/previews/preview_plans.py:194-201` · function · ×1 files · ×1 uses

```python
def remove_fed_data(folders: FedFolders) -> None
```

Remove all a feeding wrote, the stand-in last: while fed data is there, it guards it.

<a id="interface-BACKEND"></a>

**`BACKEND`** · `src/lib/previews/preview_plans.py:61` · constant · ×0 files · ×0 uses

```python
BACKEND
```

<a id="interface-BACKEND_TIMEOUT_SECONDS"></a>

**`BACKEND_TIMEOUT_SECONDS`** · `src/lib/previews/preview_plans.py:63` · constant · ×0 files · ×0 uses

```python
BACKEND_TIMEOUT_SECONDS
```

<a id="interface-CHECKOUT"></a>

**`CHECKOUT`** · `src/lib/previews/preview_plans.py:53` · constant · ×0 files · ×0 uses

```python
CHECKOUT
```

<a id="interface-FACTORY_CALLERS"></a>

**`FACTORY_CALLERS`** · `src/lib/previews/preview_plans.py:62` · constant · ×0 files · ×0 uses

```python
FACTORY_CALLERS
```

<a id="interface-FED_FOLDER"></a>

**`FED_FOLDER`** · `src/lib/previews/preview_plans.py:57` · constant · ×0 files · ×0 uses

```python
FED_FOLDER
```

<a id="interface-PlanSource"></a>

**`PlanSource`** · `src/lib/previews/preview_plans.py:68-74` · class · ×0 files · ×0 uses

```python
class PlanSource
```

Whose plans are shown: a repository's brainstorm in *stores*, read by the factory's CLI *command* from *agent_dir*.

<a id="interface-STAND_IN"></a>

**`STAND_IN`** · `src/lib/previews/preview_plans.py:54` · constant · ×0 files · ×0 uses

```python
STAND_IN
```

<a id="interface-STAND_IN_CONFIG"></a>

**`STAND_IN_CONFIG`** · `src/lib/previews/preview_plans.py:56` · constant · ×0 files · ×0 uses

```python
STAND_IN_CONFIG
```

<a id="interface-feed_preview"></a>

**`feed_preview`** · `src/lib/previews/preview_plans.py:142-161` · function · ×0 files · ×0 uses

```python
def feed_preview(preview_url: str, repository: Path) -> str
```

Feed the preview at *preview_url* with the plans of *repository*'s brainstorm; what was fed, for a person to read.

`PreviewError` when no fed state could be reached that keeps the owner's data safe; nothing fed is left then.

<a id="interface-write_fed_data"></a>

**`write_fed_data`** · `src/lib/previews/preview_plans.py:164-191` · function · ×0 files · ×0 uses

```python
def write_fed_data(source: PlanSource, folders: FedFolders) -> int
```

Put the stand-in in place, then the copy of *source*'s plans; the number of plans copied.
