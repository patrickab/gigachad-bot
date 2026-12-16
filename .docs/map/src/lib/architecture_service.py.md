# `src/lib/architecture_service.py`

Validated architecture writes: read the workspace, apply through the C4 service, commit, retry on a lost race.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/architecture_workspace.py`](architecture_workspace.py.md)
- [`src/lib/c4_service.py`](c4_service.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/project_store.py`](project_store.py.md)

## Imported by

- [`src/backend/routes/architecture.py`](../backend/routes/architecture.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Change`](#interface-Change) | class | ×1 | ×4 | Operations over the workspace sources, or over ``edit(sources)`` (hand edits, deletions). | `src/lib/architecture_service.py:26-37` |
| [`require_project`](#interface-require_project) | function | ×1 | ×3 | Raise ``ArchitectureNotFound`` unless *slug* is one of the user's projects. | `src/lib/architecture_service.py:40-45` |
| [`apply`](#interface-apply) | function | ×0 | ×0 | Apply *change* and commit the outcome. | `src/lib/architecture_service.py:62-89` |

<a id="interface-Change"></a>

**`Change`** · `src/lib/architecture_service.py:26-37` · class · ×1 files · ×4 uses

```python
class Change
```

Operations over the workspace sources, or over ``edit(sources)`` (hand edits, deletions).

New top-level elements go into *file*. With *strict*, any parse error refuses the
change: hand edits must leave a model the diagram can show. Otherwise operations
only refuse errors they introduce.

<a id="interface-require_project"></a>

**`require_project`** · `src/lib/architecture_service.py:40-45` · function · ×1 files · ×3 uses

```python
def require_project(projects: ProjectStore, slug: str) -> None
```

Raise ``ArchitectureNotFound`` unless *slug* is one of the user's projects.

<a id="interface-apply"></a>

**`apply`** · `src/lib/architecture_service.py:62-89` · function · ×0 files · ×0 uses

```python
async def apply(store: ArchitectureStore, change: Change, *, check_project: Callable[[], None] | None = None) -> ApplyResult
```

Apply *change* and commit the outcome.

With *check_project*, an empty workspace is accepted once that check passes.
